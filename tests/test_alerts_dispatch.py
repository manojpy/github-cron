"""Consolidated alert / dispatch / brain-filter / state tests.

Original file was assembled from several standalone test modules
(test_alert_advisor, test_alert_dispatch_format, test_dispatch_outcome_ordering,
test_resolution_archive_ordering, test_survival_and_brain_filter_msgs,
test_new_gates) plus extra DLQ-replay and one-trade-per-pair cases.
"""

from __future__ import annotations

import asyncio
import fnmatch
import json
import logging
import math
import time
from datetime import datetime, timezone
from types import SimpleNamespace as NS
from typing import Dict, List

import numpy as np
import pytest

import alert_registry
import alerts as A
import autopsy
import elliott_alerts as EA
import feedback
import gates
import mtf_sr
import outcome_storage
import pdhl
import state
import threshold_repair as tr
from alert_advisor import AVOID, TAKE, WATCH, advise_pair
from alerts import AlertPayload, dispatch_combined_alerts
from bot_config import BiasContext, Constants, cfg
from elliott_wave import ComponentScore, WaveSetup
from fetcher import PriceData
from gates import LEGACY_COMMON_SNAPSHOT, candle_spike_pct, candle_spike_veto, mtf_sr_filters_open
from indicators import _exhaustion_risk, calculate_pivot_levels_numpy
from playbook import PLAYBOOK_SCHEMA, playbook_lookup
from state import RedisStateStore
from threshold_engine import (
    KillSwitch,
    build_calibration_curves,
    calibration_gate_decision,
    fill_reconciliation,
    portfolio_heat_check,
)


LOG = logging.getLogger("t")


# ======================================================================
# from test_alert_advisor.py
# ======================================================================
"""Conviction / verdict logic and the per-pair Telegram body."""


DOWN = NS(up_pct=0.20, down_pct=0.47)
UP = NS(up_pct=0.64, down_pct=0.21)
GOOD_VOTES = {
    "base_trend": True, "dynamic_flow_ribbon": True, "gaussian_trend": True,
    "oi_funding": True, "adx": False,
}


def tq(ev=0.04, p=0.5, shadow=True, regime=("trending", 0.40),
       plan=(1.18, 1.76, 2.67, 0.5, 23), **kw):
    t = {"verdict": "LOW", "p_ev_positive": p, "p_ev_positive_ensemble": p,
         "net_ev": ev, "evidence_state": "SHADOW" if shadow else "ACTIONABLE"}
    if regime:
        t["regime_name"], t["regime_wr"] = regime
    if plan:
        t["trade_plan"] = {
            "sl_suggested_pct": plan[0], "tp1_suggested_pct": plan[1],
            "tp2_suggested_pct": plan[2], "tp_first_rate": plan[3], "n": plan[4],
        }
    t.update(kw)
    return t


def adv(tqs, bias="with", votes=GOOD_VOTES, score=24, total=27, **kw):
    return advise_pair(direction="buy", score=score, total=total, required=21,
                       votes=votes, tqs=tqs, bias=bias, **kw)


def test_negative_ev_is_avoid_even_with_weak_evidence():
    a = adv([tq(ev=-0.07)])
    assert a.verdict == AVOID and a.conviction < 50
    assert "negative" in a.why_line


def test_shadow_evidence_can_never_take():
    a = adv([tq(ev=0.9, p=0.9, regime=("trending", 0.8), plan=(1, 2, 3, 0.9, 50))])
    assert a.verdict != TAKE and a.conviction <= 55


def test_proven_edge_with_bias_is_take():
    a = adv([tq(ev=0.9, p=0.82, shadow=False, regime=("trending", 0.64),
                plan=(1.1, 1.65, 2.5, 0.64, 120), size_hint=1.0)])
    assert a.verdict == TAKE and a.conviction >= 70 and a.confidence == "HIGH"
    assert "Size 1.00" in a.size_line


def test_conflicting_signals_downgrade_take_to_watch():
    kw = dict(tqs=[tq(ev=0.9, p=0.82, shadow=False,
                      regime=("trending", 0.64), plan=(1.1, 1.65, 2.5, 0.64, 120))])
    assert adv(**kw).verdict == TAKE
    assert adv(conflicting=True, **kw).verdict == WATCH


def test_blocked_verdict_is_avoid():
    assert adv([tq(ev=0.5, verdict="BLOCKED")]).verdict == AVOID

def test_against_bias_and_oi_failed_is_not_avoid():
    v = dict(GOOD_VOTES, oi_funding=False)
    a = adv(tqs=[tq(ev=0.5, shadow=False, p=0.7)], bias="against", votes=v)
    assert a.verdict == WATCH          # bias no longer forces AVOID; still shows the risk
    assert "against the market bias" in a.risk_line

def test_no_data_never_invents_a_conviction():
    clean = {k: True for k in GOOD_VOTES}
    a = adv([None], bias="with", votes=clean)
    assert a.conviction is None and a.verdict == WATCH and a.risk_label == "Missing"
    b = adv([None], bias="against")
    assert b.conviction is None and b.verdict == WATCH   # bias is informational: no forced AVOID
    assert "against the market bias" in b.risk_line      # …but the counter-trend risk is still shown
    c = adv([None], bias="with", score=17, total=27)          # weak technicals
    assert c.verdict == AVOID and not c.risk_line.startswith(";")


def test_default_plan_when_no_history_and_r_multiples_with_history():
    assert "default plan" in adv([None]).plan_line
    line = adv([tq()]).plan_line
    assert "SL -1.18%" in line and "TP1 +1.76% (1.5R)" in line and "TP2 +2.67% (2.3R)" in line


def test_no_votes_list_in_any_line():
    a = adv([tq()])
    blob = " ".join([a.brain_line, a.edge_line, a.why_line, a.risk_line, a.plan_line])
    assert "Votes" not in blob and "✓" not in blob and "✗" not in blob


def test_bias_alignment():
    assert A._bias_alignment("buy", UP) == "with" and A._bias_alignment("sell", UP) == "against"
    assert A._bias_alignment("sell", DOWN) == "with"
    assert A._bias_alignment("buy", NS(up_pct=0.3, down_pct=0.3)) == "neutral"
    assert A._bias_alignment("buy", None) == "neutral"


def test_price_precision_for_low_priced_pairs():
    # Rules: >=10 → 2dp, >=1 → 3dp, <1 → 4dp
    assert A._format_price(0.0462) == "$0.0462"
    assert A._format_price(0.00731) == "$0.0073"
    assert A._format_price(1.1934) == "$1.193"
    assert A._format_price(10.5) == "$10.50"
    assert A._format_price(108420) == "$108,420.00"


def _msg(**over):
    kw = dict(
        pair="LABUSD", direction="sell", price=0.0462, ts=1790826300, score=24, total=27,
        items=[("🟣▼ PPO Signal DOWN", ""), ("🟠🔴 Gaussian Cross SELL", "")],
        keys=["ppo_signal_down", "gaussian_cross_sell"],
        tq_by_key={"ppo_signal_down": tq(ev=0.04),
                   "gaussian_cross_sell": tq(ev=-0.16, plan=(1.18, 1.27, 2.34, 0.0, 42))},
        votes=GOOD_VOTES, required=21, bias_context=DOWN, logger_pair=LOG,
    )
    kw.update(over)
    return A.build_pair_msg_and_verdict(**kw)[0].replace("\\", "")


def test_message_shape_header_conviction_and_no_votes():
    m = _msg().split("\n")
    assert m[0] == "🟣▼ LABUSD — SELL | $0.0462 - (24/27) 89%"
    assert m[1].startswith("🎯 Conviction ") and m[1].endswith("| ⛔ AVOID")
    assert m[2] == "PPO Signal DOWN, Gaussian Cross SELL"
    assert [x.split(" ")[0] for x in m[3:8]] == ["🧠", "📊", "💡", "⚠️", "🛡"]
    assert "Votes" not in "\n".join(m)

def test_mixed_direction_pair_flags_conflict_and_only_lists_matching_side():
    m = _msg(direction="buy",
             items=[("🟢🔄 Strong Reversal BUY", ""), ("🔴🌀 Fib Pivot Reversal SELL", "")],
             keys=["strong_reversal_buy", "fib_reversal_sell"], tq_by_key={})
    assert "Fib Pivot" not in m.split("\n")[2] and "opposing signal" in m

def test_bad_tq_degrades_instead_of_raising():
    m = _msg(tq_by_key={"ppo_signal_down": {"net_ev": "abc", "trade_plan": {"n": 3}}})
    assert m.startswith("🟣▼ LABUSD") and "🎯 Conviction n/a" in m

def test_formatter_failure_falls_back_to_plain_body(monkeypatch):
    monkeypatch.setattr(A, "advise_pair",
                        lambda **k: (_ for _ in ()).throw(RuntimeError("boom")))
    m = _msg()
    assert "LABUSD" in m and "PPO Signal DOWN" in m and "Conviction" not in m

def test_markdown_v2_special_chars_are_escaped():
    raw = A.build_pair_msg_and_verdict(**{**dict(
        pair="LABUSD", direction="sell", price=0.0462, ts=1790826300, score=24, total=27,
        items=[("🟣▼ PPO Signal DOWN", "")], keys=["ppo_signal_down"], tq_by_key={"ppo_signal_down": tq()},
        votes=GOOD_VOTES, required=21, bias_context=DOWN, logger_pair=LOG)})[0]
    for ch in "().-+|":
        assert raw.count(ch) == raw.count("\\" + ch), ch


# ── bias alignment: follows the dominant bucket and needs a real lead ───────

def _b(up, down, neutral):
    return NS(up_pct=up, down_pct=down, neutral_pct=neutral)


def test_neutral_dominant_bias_is_never_counter_trend():
    # the AAVE 09:30 case: Neutral 37%, up 30%, down 33%
    assert A._bias_alignment("buy", _b(0.30, 0.33, 0.37)) == "neutral"
    assert A._bias_alignment("sell", _b(0.30, 0.33, 0.37)) == "neutral"


def test_thin_lead_is_neutral_and_clear_lead_counts():
    assert A._bias_alignment("buy", _b(0.40, 0.37, 0.23)) == "neutral"      # 3-pt lead
    assert A._bias_alignment("buy", _b(0.53, 0.17, 0.30)) == "with"
    assert A._bias_alignment("sell", _b(0.53, 0.17, 0.30)) == "against"
    assert A._bias_alignment("buy", _b(0.40, 0.37, 0.23), min_edge=0.02) == "with"


# ── unproven-but-strong tier ────────────────────────────────────────────────

CLEAN = {"base_trend": True, "dynamic_flow_ribbon": True, "gaussian_trend": True,
         "oi_funding": True, "adx_strength": False}


def un(bias="neutral", votes=CLEAN, score=26, total=27, **kw):
    return advise_pair(direction="buy", score=score, total=total, required=21,
                       votes=votes, tqs=[None], bias=bias,
                       unproven_take_min_pct=90.0, **kw)


def test_strong_unproven_setup_reads_take_small_size_without_fake_conviction():
    a = un()
    assert a.verdict == TAKE and a.conviction is None
    assert a.label == "✅ TAKE (small size)"
    assert "Size 0.25" in a.size_line and "unproven" in a.size_line
    assert "Risk" == a.risk_label and "weak: trend strength" in a.risk_line


def test_unproven_take_needs_every_condition():
    assert un(score=24, total=27).verdict == WATCH                         # 89% < 90% bar
    assert un(votes=dict(CLEAN, oi_funding=False)).verdict == WATCH        # OI/funding failed
    assert un(conflicting=True).verdict == WATCH                           # opposing signal
    assert un(bias="against", votes=dict(CLEAN, oi_funding=False)).verdict == WATCH
    assert un(bias="against").verdict == TAKE                              # counter-trend, 96%: same as neutral
    assert un(bias="against", score=24, total=27).verdict == WATCH         # counter-trend, 89%

def test_unproven_take_is_off_by_default_and_with_flag_none():
    a = advise_pair(direction="buy", score=26, total=27, required=21, votes=CLEAN,
                    tqs=[None], bias="with")
    assert a.verdict == WATCH and a.label == "🟡 WATCH"


def test_why_line_says_all_high_weight_checks_pass_instead_of_repeating_top3():
    w = {"base_trend": 3.0, "gaussian_trend": 2.0, "adx_strength": 1.0}
    a = un(votes={"base_trend": True, "gaussian_trend": True, "adx_strength": False},
           vote_weights=w)
    assert "All high-weight checks pass" in a.why_line
    b = un(votes={"base_trend": True, "gaussian_trend": False, "adx_strength": True},
           vote_weights=w)
    assert "Supported by" in b.why_line and "All high-weight" not in b.why_line


# ======================================================================
# from test_alert_dispatch_format.py
# ======================================================================
"""Dispatcher: ordering by confluence %, same-underlying note, bias footer."""


def _bias(up, down, neutral):
    n = 30
    return BiasContext(up_count=round(up * n), down_count=round(down * n),
                       neutral_count=round(neutral * n), total_pairs=n,
                       up_pct=up, down_pct=down, neutral_pct=neutral)


# NOTE: renamed from UP/DOWN to avoid shadowing the SimpleNamespace
# UP/DOWN defined in the advisor section above. See file header.
BIAS_UP = _bias(0.6, 0.2, 0.2)
BIAS_DOWN = _bias(0.2, 0.57, 0.23)

@pytest.fixture(autouse=True)
def _no_run_cap(monkeypatch):
    """The dispatch tests assume no per-run cap (config_macd.json sets one);
    the cap itself is covered by test_run_cap_keeps_strongest_and_shadow_tracks_the_rest."""
    monkeypatch.setattr(cfg, "ALERT_MAX_PAIRS_PER_RUN", 0, raising=False)
    monkeypatch.setattr(cfg, "ALERT_MAX_PER_DIRECTION", 0, raising=False)

class _Tg:
    def __init__(self):
        self.sent = []

    async def send(self, msg):
        self.sent.append(msg)
        return True


class _Sdb:
    async def atomic_batch_update(self, c):
        return True

    async def set_last_processed_candle_ts(self, *a):
        return None

    async def release_recent_alert(self, *a):
        return None


def _p(pair, direction, score, total, verdict=None):
    return AlertPayload(pair_name=pair, direction=direction, score=score, total=total,
                        msg_body=f"BODY-{pair}", dedup_keys=["k"], state_changes=[],
                        budget_count=1, ts=1_790_826_300, alert_keys=["ppo_signal_up"],
                        verdict=verdict)


def _send(payloads, bias):
    tg = _Tg()
    asyncio.run(dispatch_combined_alerts(payloads, tg, bias, _Sdb(), [0], asyncio.Lock(), 50,
                                         logging.getLogger("t")))
    return "\n".join(tg.sent)


def _order(text, names):
    return [n for n in sorted(names, key=lambda n: text.index(f"BODY-{n}"))]


def test_orders_by_confluence_percent_not_raw_score():
    # raw score says A(26/30=87%) > B(25/27=93%); percent must put B first
    ps = [_p("AAAUSD", "buy", 26, 30), _p("BBBUSD", "buy", 25, 27),
          _p("CCCUSD", "sell", 28, 29)]
    text = _send(ps, BIAS_UP)
    assert _order(text, ["AAAUSD", "BBBUSD", "CCCUSD"]) == ["BBBUSD", "AAAUSD", "CCCUSD"]


def test_negative_bias_puts_sells_first():
    ps = [_p("AAAUSD", "buy", 26, 30), _p("CCCUSD", "sell", 20, 29)]
    text = _send(ps, BIAS_DOWN)
    assert _order(text, ["AAAUSD", "CCCUSD"]) == ["CCCUSD", "AAAUSD"]


def test_same_underlying_note_only_on_later_same_direction_member():
    ps = [_p("PAXGUSD", "sell", 24, 27), _p("XAUTUSD", "sell", 22, 27),
          _p("ETHUSD", "sell", 20, 27)]
    text = _send(ps, BIAS_DOWN)
    assert text.count("Same underlying as PAXGUSD") == 1
    assert text.index("Same underlying") > text.index("BODY-XAUTUSD")
    assert text.index("Same underlying") < text.index("BODY-ETHUSD")


def test_opposite_directions_of_a_group_are_not_flagged():
    ps = [_p("PAXGUSD", "sell", 24, 27), _p("XAUTUSD", "buy", 22, 27)]
    assert "Same underlying" not in _send(ps, BIAS_DOWN)


def test_footer_has_candle_open_time_and_bias():
    text = _send([_p("AAAUSD", "buy", 24, 27)], BIAS_DOWN)
    assert "⏰" in text and "📆" in text and "▼57% 🟥" in text

def test_basket_note_when_three_same_direction_takes():
    ps = [_p(n, "buy", 26, 27, "TAKE") for n in ("AAAUSD", "BBBUSD", "CCCUSD")] \
         + [_p("DDDUSD", "buy", 20, 27, "WATCH")]
    text = _send(ps, BIAS_UP)
    assert text.count("size them as ONE basket") == 1 and "3 BUY TAKEs" in text

def test_run_cap_keeps_strongest_and_shadow_tracks_the_rest(monkeypatch):
    monkeypatch.setattr(cfg, "ALERT_MAX_PAIRS_PER_RUN", 3, raising=False)
    monkeypatch.setattr(cfg, "ALERT_MAX_PER_DIRECTION", 2, raising=False)
    seen = []

    def _shadow(name):
        async def _rec(reason):
            seen.append((name, reason))
        return _rec

    ps = [_p("AAAUSD", "buy", 26, 27), _p("BBBUSD", "buy", 25, 27), _p("CCCUSD", "buy", 24, 27),
          _p("DDDUSD", "sell", 20, 27), _p("EEEUSD", "sell", 19, 27)]
    for p in ps:
        p.record_shadow = _shadow(p.pair_name)
    text = _send(ps, BIAS_UP)
    names = ("AAAUSD", "BBBUSD", "CCCUSD", "DDDUSD", "EEEUSD")
    assert [n for n in names if f"BODY-{n}" in text] == ["AAAUSD", "BBBUSD", "DDDUSD"]
    assert sorted(seen) == [("CCCUSD", "run_cap"), ("EEEUSD", "run_cap")]

def _veto_call(alert_key, pb, calls, **over):
    async def _rec(sdb, pair, alerts, ts, px, **kw):
        calls.append((pair, [a[2] for a in alerts], kw.get("block_reason")))
    A._record_counterfactual_block, saved = _rec, A._record_counterfactual_block
    try:
        kw = dict(sdb=None, pair_name="ETHUSD", alert=("t", "e", alert_key), pb=pb,
                  session="asian", conf_pct=70.0, adx=18.0, ts_curr=1_790_826_300,
                  close_curr=100.0, confluence_scores=None, gr=None, context=None,
                  logger_pair=LOG)
        kw.update(over)
        return asyncio.run(A._playbook_veto_drops(**kw))
    finally:
        A._record_counterfactual_block = saved


def test_playbook_veto_modes(monkeypatch):
    avoid = {"restrict": "AVOID"}
    calls = []
    monkeypatch.setattr(cfg, "ALERT_VETO_MODE", "off", raising=False)
    assert _veto_call("pivot_up_R1", avoid, calls) is False and calls == []
    monkeypatch.setattr(cfg, "ALERT_VETO_MODE", "shadow", raising=False)
    assert _veto_call("pivot_up_R1", avoid, calls) is False and calls == []
    monkeypatch.setattr(cfg, "ALERT_VETO_MODE", "live", raising=False)
    assert _veto_call("pivot_up_R1", avoid, calls) is True
    assert calls == [("ETHUSD", ["pivot_up_R1"], "playbook_veto")]


def test_playbook_veto_fails_open(monkeypatch):
    monkeypatch.setattr(cfg, "ALERT_VETO_MODE", "live", raising=False)
    calls = []
    assert _veto_call("pivot_up_R1", None, calls) is False
    assert _veto_call("pivot_up_R1", {"restrict": "WATCH"}, calls) is False
    stale = {"schema": PLAYBOOK_SCHEMA, "generated_ts": 1_000,
             "entries": {"pivot_up_R1|buy": {"restrict": "AVOID"}}}
    entry = playbook_lookup(stale, "pivot_up_R1", "buy", now_ts=1_000 + 40 * 3600, max_age_sec=36 * 3600)
    assert entry is None and _veto_call("pivot_up_R1", entry, calls) is False
    fresh = playbook_lookup(stale, "pivot_up_R1", "buy", now_ts=1_000 + 3600, max_age_sec=36 * 3600)
    assert _veto_call("pivot_up_R1", fresh, calls) is True
    assert calls == [("ETHUSD", ["pivot_up_R1"], "playbook_veto")]


def test_playbook_veto_rule_hit_needs_its_flag(monkeypatch):
    monkeypatch.setattr(cfg, "ALERT_VETO_MODE", "live", raising=False)
    pb = {"avoid_rules": [{"rule": [["session", "eq", "asian"]], "text": "session is asian"}]}
    calls = []
    monkeypatch.setattr(cfg, "ALERT_VETO_ON_RULES", False, raising=False)
    assert _veto_call("dynamic_flow_buy", pb, calls) is False
    monkeypatch.setattr(cfg, "ALERT_VETO_ON_RULES", True, raising=False)
    assert _veto_call("dynamic_flow_buy", pb, calls) is True
    assert _veto_call("dynamic_flow_buy", pb, calls, session="ny") is False
    assert calls == [("ETHUSD", ["dynamic_flow_buy"], "playbook_veto")]


def test_playbook_veto_mixed_keys_on_one_pair(monkeypatch):
    monkeypatch.setattr(cfg, "ALERT_VETO_MODE", "live", raising=False)
    calls = []
    kept = [k for k, pb in (("pivot_up_R1", {"restrict": "AVOID"}),
                            ("ppo_signal_up", None),
                            ("fib_reversal_buy", {"restrict": "AVOID"}))
            if not _veto_call(k, pb, calls)]
    assert kept == ["ppo_signal_up"]
    assert [c[1] for c in calls] == [["pivot_up_R1"], ["fib_reversal_buy"]]

def test_no_basket_note_below_threshold_or_for_watch():
    two = [_p("AAAUSD", "buy", 26, 27, "TAKE"), _p("BBBUSD", "buy", 25, 27, "TAKE")]
    assert "basket" not in _send(two, BIAS_UP)
    watch = [_p(n, "buy", 26, 27, "WATCH") for n in ("AAAUSD", "BBBUSD", "CCCUSD")]
    assert "basket" not in _send(watch, BIAS_UP)


# ======================================================================
# from test_dispatch_outcome_ordering.py
# ======================================================================
"""Behavioural tests: outcome + ACTIVE state must follow Telegram delivery.

A failed send must NOT leave a recorded trade or an ACTIVE alert state behind
(phantom trade), and a failing post-send hook must not skip the
candle-processed marker (which would allow a duplicate alert next run).
"""


class FakeTelegram:
    def __init__(self, results):
        self.results = list(results)   # one bool per send() call
        self.sent = []

    async def send(self, msg):
        self.sent.append(msg)
        return self.results.pop(0) if self.results else False


class FakeSdb:
    def __init__(self):
        self.state_batches = []
        self.processed = []
        self.released = []

    async def atomic_batch_update(self, changes):
        self.state_batches.append(list(changes))
        return True

    async def set_last_processed_candle_ts(self, pair, ts):
        self.processed.append((pair, ts))

    async def release_recent_alert(self, pair, key):
        self.released.append((pair, key))


def _payload(pair, calls, *, record_raises=False):
    async def record():
        calls.append(pair)
        if record_raises:
            raise RuntimeError("redis down")

    return AlertPayload(
        pair_name=pair, direction="buy", score=5.0, total=10.0,
        msg_body=f"body {pair}", dedup_keys=["k"],
        state_changes=[(f"{pair}:state", "ACTIVE", None)],
        budget_count=1, ts=1_700_000_000,
        alert_keys=["ppo_cross_up"],
        record_win_rate=record, mark_candle_processed=True,
    )


def _run(payloads, telegram, sdb):
    return asyncio.run(dispatch_combined_alerts(
        payloads, telegram, None, sdb, [0], asyncio.Lock(), 50,
        logging.getLogger("test"),
    ))


def test_send_success_records_and_activates_once():
    calls, sdb = [], FakeSdb()
    n = _run([_payload("ETHUSD", calls)], FakeTelegram([True]), sdb)
    assert n == 1
    assert calls == ["ETHUSD"]
    assert sdb.state_batches == [[("ETHUSD:state", "ACTIVE", None)]]
    assert sdb.processed == [("ETHUSD", 1_700_000_000)]


def test_send_failure_creates_no_phantom_trade():
    calls, sdb = [], FakeSdb()
    # combined send fails, individual fallback send fails too
    n = _run([_payload("ETHUSD", calls)], FakeTelegram([False, False]), sdb)
    assert n == 0
    assert calls == []                 # no outcome recorded
    assert sdb.state_batches == []     # alert state NOT activated
    assert sdb.processed == []


def test_post_send_hook_error_still_marks_candle_processed():
    calls, sdb = [], FakeSdb()
    n = _run([_payload("ETHUSD", calls, record_raises=True)], FakeTelegram([True]), sdb)
    assert n == 1
    assert calls == ["ETHUSD"]
    assert sdb.processed == [("ETHUSD", 1_700_000_000)]


# ── Correction 1: pipeline result inspection ──

def test_atomic_batch_update_rejects_per_command_error():
    sdb = object.__new__(state.RedisStateStore)
    sdb.degraded = False
    sdb.expiry_seconds = 0
    sdb.state_prefix = "pair_state:"

    class _Pipe:
        async def __aenter__(self): return self
        async def __aexit__(self, *a): return False
        def hset(self, *a, **k): return None
        async def execute(self):
            return [1, RuntimeError("WRONGTYPE")]

    class _R:
        def pipeline(self): return _Pipe()

    sdb._redis = _R()
    ok = asyncio.run(sdb.atomic_batch_update(
        updates=[("ETHUSD:a", "ACTIVE", None), ("ETHUSD:b", "ACTIVE", None)],
    ))
    assert ok is False


def test_atomic_batch_update_groups_hdel_count():
    sdb = object.__new__(state.RedisStateStore)
    sdb.degraded = False
    sdb.expiry_seconds = 0
    sdb.state_prefix = "pair_state:"

    class _Pipe:
        def __init__(self): self.queued = []
        async def __aenter__(self): return self
        async def __aexit__(self, *a): return False
        def __getattr__(self, name):
            def _rec(*a, **k): self.queued.append((name, a))
            return _rec
        async def execute(self):
            return [1] * len(self.queued)

    class _R:
        def __init__(self, p): self._p = p
        def pipeline(self): return self._p

    pipe = _Pipe()
    sdb._redis = _R(pipe)
    ok = asyncio.run(sdb.atomic_batch_update(
        updates=[], deletes=["ETHUSD:a", "ETHUSD:b", "ETHUSD:c"],
    ))
    assert ok is True
    assert sum(1 for n, _ in pipe.queued if n == "hdel") == 1

# ======================================================================
# from test_resolution_archive_ordering.py
# ======================================================================
"""Resolved outcomes must reach the file archive BEFORE the Redis pending key
is deleted. If the archive write fails, the pending key must survive."""


class FakePipe:
    def __init__(self, store, log):
        self.store, self.log, self.ops = store, log, []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    def get(self, key):
        self.ops.append(("get", key))

    def __getattr__(self, name):          # hincrby / expire / xadd / delete ...
        def _rec(*args, **kw):
            self.ops.append((name, args))
        return _rec

    async def execute(self):
        self.log.append("redis_execute")
        if any(op[0] == "get" for op in self.ops):
            return ["raw"] * sum(1 for op in self.ops if op[0] == "get")
        if any(op[0] == "delete" for op in self.ops):
            self.store["deleted"] = True
        return []


class FakeRedis:
    def __init__(self, log):
        self.log, self.store = log, {"deleted": False}

    def pipeline(self):
        return FakePipe(self.store, self.log)

    async def mget(self, keys):
        self.log.append("redis_execute")
        return ["raw"] * len(keys)

def _make_store(monkeypatch, log):
    sdb = object.__new__(RedisStateStore)
    sdb.degraded = False
    sdb._redis = FakeRedis(log)
    sdb._run_resolved_total = 0
    sdb._run_archived_total = 0

    async def fake_keys(*a, **k):
        return ["pending:ETHUSD:ppo_cross_up:1700000000"]

    result = {
        "alert_key": "ppo_cross_up", "direction": "buy", "entry_ts": 1_700_000_000,
        "pct_move": 1.5, "win": True, "mae": 0.1, "mfe": 2.0,
        "conf_score": 5.0, "conf_total": 10.0, "conf_votes": {}, "adx_val": 20.0,
    }
    monkeypatch.setattr(sdb, "_fetch_pending_keys", fake_keys)
    monkeypatch.setattr(sdb, "_parse_pending_outcome_row", lambda *a, **k: (result, ""))
    monkeypatch.setattr(cfg, "ENABLE_WIN_RATE_FILTER", True, raising=False)
    monkeypatch.setattr(cfg, "BRAIN_USE_FILE_STORAGE", True, raising=False)
    return sdb


def _resolve(sdb):
    asyncio.run(sdb.resolve_pending_outcomes("ETHUSD", None, 0, logging.getLogger("t")))


def test_archive_written_before_redis_delete(monkeypatch):
    log = []
    sdb = _make_store(monkeypatch, log)
    written = []

    def fake_append(rows, shadow=False):
        log.append("archive_write")
        written.extend(rows)

    monkeypatch.setattr(outcome_storage, "append_outcome_batch", fake_append)
    _resolve(sdb)
    assert log.index("archive_write") < len(log) - 1          # before the write pipeline
    assert log[-1] == "redis_execute" and sdb._redis.store["deleted"] is True
    assert written[0]["_stream_id"] == "ETHUSD:ppo_cross_up:1700000000"


def test_archive_failure_keeps_pending_key(monkeypatch):
    log = []
    sdb = _make_store(monkeypatch, log)

    def boom(rows, shadow=False):
        raise OSError("disk full")

    monkeypatch.setattr(outcome_storage, "append_outcome_batch", boom)
    _resolve(sdb)
    assert sdb._redis.store["deleted"] is False               # pending outcome NOT deleted
    assert sdb._run_resolved_total == 0


# ======================================================================
# from test_survival_and_brain_filter_msgs.py
# ======================================================================
"""#25 survival checklist + #26 BRAIN FILTER Telegram notice
(build_* / _notify_brain_filter)."""


class _Q:
    def __init__(self, ok=True):
        self.sent, self.ok = [], ok

    async def send(self, msg, priority="normal"):
        self.sent.append(msg)
        return self.ok


class _Redis:
    def __init__(self):
        self.keys = set()

    def set(self, key, val, nx=False, ex=None):
        if nx and key in self.keys:
            return None
        self.keys.add(key)
        return True


class _SDB:
    degraded = False

    def __init__(self):
        self._redis = _Redis()

    async def _safe_redis_op(self, fn, timeout, label):
        return fn()


def _notify(q, sdb, key="ppo_cross_buy", gate="calibration gate", tq=None):
    return asyncio.run(A._notify_brain_filter(
        q, sdb, pair_name="BTCUSD", alert_key=key, gate=gate,
        lines=["calibrated WR 38% below 55% floor"], tq=tq, score=22.0, total=30.0,
    ))


def _on(monkeypatch, cap=3):
    monkeypatch.setattr(cfg, "ENABLE_BRAIN_FILTER_TELEGRAM", True, raising=False)
    monkeypatch.setattr(cfg, "BRAIN_FILTER_TELEGRAM_MAX_PER_RUN", cap, raising=False)
    monkeypatch.setattr(A, "_rc", lambda r: r)


TQ = {"verdict": "BLOCKED", "p_ev_positive": 0.41, "net_ev": -0.12,
      "evidence_state": "SHADOW", "n_oos": 38, "drift_warning": True,
      "regime_warning": "ranging regime WR=35%"}

def test_message_has_fields_and_is_markdown_safe():
    msg = A.build_brain_filter_message(
        pair="BTC_USD", alert_key="ppo_cross_buy", gate="calibration gate",
        lines=["x (y)"], tq=TQ, score=22.0, total=30.0,
    )
    for needle in ("BRAIN FILTER", "Signal gates: PASS", "BLOCKED", "evidence SHADOW",
                   "recent WR drift", "ranging regime"):
        assert needle in msg
    assert "P\\(profit\\) 41%" in msg and "netEV \\-0\\.12%" in msg
    assert "BTC\\_USD" in msg and "x \\(y\\)" in msg


def test_off_by_default(monkeypatch):
    monkeypatch.setattr(cfg, "ENABLE_BRAIN_FILTER_TELEGRAM", False, raising=False)
    q = _Q()
    assert _notify(q, _SDB()) is False and q.sent == []


def test_cooldown_dedupes_same_pair_alert_gate(monkeypatch):
    _on(monkeypatch)
    q, sdb = _Q(), _SDB()
    assert _notify(q, sdb) is True
    assert _notify(q, sdb) is False                      # same key inside cooldown
    assert _notify(q, sdb, gate="quality hard block") is True   # different gate
    assert len(q.sent) == 2


def test_per_run_cap(monkeypatch):
    _on(monkeypatch, cap=2)
    q, sdb = _Q(), _SDB()
    results = [_notify(q, sdb, key=f"k{i}") for i in range(4)]
    assert results == [True, True, False, False]


def test_degraded_redis_sends_nothing(monkeypatch):
    _on(monkeypatch)
    q, sdb = _Q(), _SDB()
    sdb.degraded = True
    assert _notify(q, sdb) is False and q.sent == []


def test_never_raises_on_send_failure(monkeypatch):
    _on(monkeypatch)

    class _Boom(_Q):
        async def send(self, msg, priority="normal"):
            raise RuntimeError("telegram down")

    assert _notify(_Boom(), _SDB()) is False


# ======================================================================
# from test_new_gates.py
# ======================================================================


def _row(win, pct=0.5, ts=None, ak="ppo_signal_up", conf=75.0,
         pair="ETHUSD", direction="buy", **kw):
    base = {
        "pair": pair, "alert_key": ak, "direction": direction,
        "score": conf * 0.3, "total": 30.0, "conf_pct": conf,
        "win": win, "pct_move": pct if win else -pct,
        "entry_ts": ts or time.time(),
    }
    base.update(kw)
    return base


def test_kill_switch_streak():
    now = time.time()
    rows = [_row(True, ts=now - 3600 * 5)] + [
        _row(False, ts=now - 600 * i) for i in range(5, -1, -1)
    ]
    ks = KillSwitch(max_consecutive_losses=6, max_drawdown_pct=99.0)
    state = ks.evaluate(rows, now_ts=now)
    assert state["tripped"] and "consecutive" in state["reason"]


def test_kill_switch_drawdown():
    now = time.time()
    rows = [_row(False, pct=1.0, ts=now - 600 * i) for i in range(4)]
    ks = KillSwitch(max_consecutive_losses=99, max_drawdown_pct=3.0)
    assert ks.evaluate(rows, now_ts=now)["tripped"]


def test_kill_switch_neutral_on_wins():
    now = time.time()
    rows = [_row(True, ts=now - 600 * i) for i in range(6)]
    assert not KillSwitch().evaluate(rows, now_ts=now)["tripped"]


def test_portfolio_heat_net_cap():
    opens = [{"pair": f"P{i}", "direction": "buy"} for i in range(3)]
    v = portfolio_heat_check(opens, "P9", "buy", max_concurrent=10, max_net_directional=3)
    assert v["blocked"]
    # a sell reduces the net — must pass
    assert not portfolio_heat_check(
        opens, "P9", "sell", max_concurrent=10, max_net_directional=3
    )["blocked"]


def test_portfolio_heat_concurrent_cap_and_dup():
    opens = [{"pair": f"P{i}", "direction": "buy"} for i in range(6)]
    assert portfolio_heat_check(opens, "PX", "sell", max_concurrent=6)["blocked"]
    assert portfolio_heat_check(opens[:2], "P0", "sell", max_concurrent=6)["blocked"]


def test_calibration_gate_blocks_miscalibrated():
    now = time.time()
    # claims ~75% confluence, actually wins ~15% (2/13 in the 75-80 bucket)
    rows = [_row(i < 4, conf=74.0 + (i % 3), ts=now - i * 60) for i in range(20)]
    calib = build_calibration_curves(rows, bucket_pct=5.0, min_sample=10)
    curve = calib["curves"]["ppo_signal_up"]
    ok, cal_wr, _ = calibration_gate_decision(curve, 75.0, target_wr=0.55, min_sample=10)
    assert not ok and cal_wr < 0.55


def test_calibration_gate_fail_open_on_thin():
    ok, _, reason = calibration_gate_decision({"buckets": []}, 75.0, 0.55)
    assert ok and reason == "no_curve"


def test_fill_reconciliation_estimated_tier():
    now = time.time()
    # wins only move 0.6% but target implies 2.0 × 0.5 = 1.0% → leakage
    rows = [_row(True, pct=0.6, ts=now - i * 60) for i in range(15)]
    fr = fill_reconciliation(rows, rr_target=2.0, stop_pct=0.5, min_sample=10)
    assert fr["valid"] and not fr["measured"]
    assert fr["realized_slippage_per_side"] > 0.0003
    assert fr["ev_overstated_pct_per_trade"] > 0


def test_fill_reconciliation_measured_tier():
    now = time.time()
    rows = [
        _row(True, ts=now - i * 60, direction="buy",
             signal_price=100.0, fill_price=100.08)  # 8bps of buy slippage
        for i in range(12)
    ]
    fr = fill_reconciliation(rows, min_sample=10)
    assert fr["valid"] and fr["measured"]
    assert abs(fr["realized_slippage_per_side"] - 0.0008) < 1e-6


# ======================================================================
# DLQ replay must restore the side effects of a normal send, and the
# button-free heat gate must see delivered TAKE alerts as open positions.
# ======================================================================

def test_dlq_replay_applies_outcomes_and_state_after_delivery(monkeypatch):
    monkeypatch.setattr(cfg, "ENABLE_TELEGRAM_DLQ", True, raising=False)
    monkeypatch.setattr(cfg, "DRY_RUN_MODE", False, raising=False)
    monkeypatch.setattr(cfg, "TELEGRAM_DLQ_MAX_ITEMS_PER_RUN", 5, raising=False)

    class _DlqSdb(FakeSdb):
        degraded = False

        def __init__(self):
            super().__init__()
            self.parked, self.outcomes, self.deleted = {}, [], []

        async def dlq_push(self, pair, message, ts, *, dedup_keys=None, source="",
                           state_changes=None, outcomes=None):
            self.parked[f"k:{pair}"] = {
                "pair": pair, "ts": int(ts), "message": message,
                "dedup_keys": list(dedup_keys or []),
                "state_changes": [list(c) for c in (state_changes or [])],
                "outcomes": list(outcomes or []), "attempts": 0,
            }
            return True

        async def dlq_list(self, limit=10):
            return list(self.parked.items())

        async def dlq_delete(self, key):
            self.deleted.append(key)
            self.parked.pop(key, None)

        async def dlq_save_entry(self, key, entry):
            if key in self.parked:
                self.parked[key] = entry
            return True

        async def record_pending_outcome(self, **kw):
            self.outcomes.append(kw)
            return True

    sdb = _DlqSdb()
    ts = int(time.time())

    async def record(sink=None):
        row = dict(pair="ETHUSD", alert_key="ppo_cross_up", direction="buy",
                   entry_ts=ts, entry_price=100.0)
        if sink is not None:
            sink.append(row)
        else:
            await sdb.record_pending_outcome(**row)

    p = AlertPayload(
        pair_name="ETHUSD", direction="buy", score=5.0, total=10.0, msg_body="body",
        dedup_keys=["k"], state_changes=[("ETHUSD:state", "ACTIVE", None)],
        budget_count=1, ts=ts, alert_keys=["ppo_cross_up"],
        record_win_rate=record, mark_candle_processed=True,
    )
    # Telegram down for the combined send and the individual fallback: alert is parked.
    n = _run([p], FakeTelegram([False, False]), sdb)
    assert n == 0 and sdb.outcomes == [] and sdb.state_batches == []
    assert len(sdb.parked) == 1

    # Telegram back: the replay delivers AND applies the owed outcome + ACTIVE state.
    asyncio.run(A.replay_telegram_dlq(
        sdb, FakeTelegram([True]), logging.getLogger("test")))
    assert [o["pair"] for o in sdb.outcomes] == ["ETHUSD"]
    assert sdb.state_batches == [[("ETHUSD:state", "ACTIVE", None)]]
    assert sdb.parked == {}


# ── Correction 2: NEEDS_REPAIR save failure stops the pass ──

def test_replay_stops_when_repair_marker_write_fails(monkeypatch, caplog):
    monkeypatch.setattr(cfg, "ENABLE_TELEGRAM_DLQ", True, raising=False)
    monkeypatch.setattr(cfg, "DRY_RUN_MODE", False, raising=False)
    monkeypatch.setattr(cfg, "TELEGRAM_DLQ_MAX_ITEMS_PER_RUN", 10, raising=False)
    monkeypatch.setattr(cfg, "TELEGRAM_DLQ_MAX_ATTEMPTS", 1, raising=False)

    class _Sdb:
        degraded = False
        def __init__(self):
            self.parked = {
                "k:AAAUSD": {
                    "pair": "AAAUSD", "ts": 0, "message": "m", "delivered": True,
                    "state_changes": [["AAAUSD:s", "ACTIVE", None]],
                    "outcomes": [], "attempts": 1, "side_tries": 1,
                },
                "k:BBBUSD": {
                    "pair": "BBBUSD", "ts": 0, "message": "m", "delivered": True,
                    "state_changes": [["BBBUSD:s", "ACTIVE", None]],
                    "outcomes": [], "attempts": 1, "side_tries": 1,
                },
            }
            self.sent = []
        async def dlq_list(self, limit=10): return list(self.parked.items())
        async def dlq_save_entry(self, key, entry): return False
        async def dlq_delete(self, key): return True
        async def record_pending_outcome(self, **kw): return True
        async def atomic_batch_update(self, *a, **k): return False

    class _Tg:
        async def send(self, msg): return True

    sdb = _Sdb()
    asyncio.run(A.replay_telegram_dlq(sdb, _Tg(), logging.getLogger("t")))
    # Second entry must not have been processed at all.
    assert "BBBUSD" not in "\n".join(r.message for r in caplog.records)
    assert sdb.parked["k:BBBUSD"]["side_tries"] == 1   # untouched

def test_auto_open_positions_count_only_delivered_takes():
    class _Meta:
        def __init__(self):
            self.d = {}

        async def get_metadata(self, k, timeout=2.0):
            return self.d.get(k)

        async def read_metadata_checked(self, k, timeout=2.0, durable=False):
            return True, self.d.get(k)

        async def set_metadata(self, k, v, timeout=2.0, ttl=None):
            self.d[k] = v

    async def go():
        m, now = _Meta(), time.time()
        ts = int(now) - 900
        await feedback.record_auto_positions(
            m,
            [("BTCUSD", "sell", ts, "TAKE"),
             ("ETHUSD", "sell", ts, "AVOID"),
             ("SOLUSD", "buy", ts, None)],
            verdicts=["TAKE"], max_age_sec=10800, now=now)
        live = await feedback.load_open_positions(m, 10800, now, source="alerts")
        stale = await feedback.load_open_positions(m, 10800, now + 20000, source="alerts")
        taps = await feedback.load_open_positions(m, 10800, now, source="taps")
        return live, stale, taps

    live, stale, taps = asyncio.run(go())
    assert [(p["pair"], p["direction"]) for p in live] == [("BTCUSD", "sell")]
    assert stale == [] and taps == []


# ======================================================================
# one recorded trade per pair until stop/target
# ======================================================================

def _one_trade_price_data(highs, lows):
    n = len(highs)
    ts = np.arange(n, dtype=np.int64) * 900 + 1_000_000
    flat = np.full(n, 100.0)
    return PriceData(ts=ts, open=flat.copy(), high=np.array(highs, float),
                     low=np.array(lows, float), close=flat.copy(), volume=flat.copy())


def _one_trade_row(direction="buy", entry_idx=0):
    return json.dumps({"entry_ts": 1_000_000 + entry_idx * 900, "entry_price": 100.0,
                       "direction": direction})


def _one_trade_store(rows, degraded=False):
    class _P:
        def __init__(self):
            self.keys = []

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        def get(self, k):
            self.keys.append(k)

        async def execute(self):
            return [rows.get(k) for k in self.keys]

    class _R:
        def pipeline(self, transaction=False):
            return _P()

        async def mget(self, keys):
            return [rows.get(k) for k in keys]

    s = object.__new__(state.RedisStateStore)
    s.degraded = degraded
    s._redis = _R()

    async def _keys(*a, **k):
        return list(rows)

    s._fetch_pending_keys = _keys
    return s


def test_early_close_marks_target_stop_and_leaves_open_trades_alone():
    store = object.__new__(state.RedisStateStore)
    f = store._early_close_payload
    # fill at open[1]=100; target 102, stop 99 (defaults 1% risk, 2R)
    quiet = _one_trade_price_data([100, 100.5, 100.5, 100.5], [100, 99.5, 99.5, 99.5])
    assert f(_one_trade_row(), quiet, 3) is None
    up = _one_trade_price_data([100, 100.5, 102.5, 100.5], [100, 99.5, 99.5, 99.5])
    out = json.loads(f(_one_trade_row(), up, 3))
    assert out["closed_reason"] == "target" and out["closed_ts"]
    dn = _one_trade_price_data([100, 100.5, 100.5, 100.5], [100, 99.5, 98.9, 99.5])
    assert json.loads(f(_one_trade_row(), dn, 3))["closed_reason"] == "stop"
    # a sell trade reads the same path the other way round
    deep = _one_trade_price_data([100, 100.5, 100.5, 100.5], [100, 99.5, 97.9, 99.5])
    assert json.loads(f(_one_trade_row("sell"), deep, 3))["closed_reason"] == "target"
    # already closed rows are not rewritten
    assert f(out and json.dumps(out), up, 3) is None
    # the fill candle itself is not closed yet
    assert f(_one_trade_row(), up, 0) is None


def test_get_active_trade_ignores_closed_rows_and_picks_newest():
    base = "outcome_pending:BTCUSD:"
    open_old = _one_trade_row(entry_idx=0)
    open_new = _one_trade_row(entry_idx=2)
    closed = json.dumps({**json.loads(_one_trade_row(entry_idx=5)), "closed_ts": 1})
    rows = {base + "a_key:1000000": open_old, base + "b_key:1001800": open_new,
            base + "c_key:1004500": closed}
    got = asyncio.run(_one_trade_store(rows).get_active_trade("BTCUSD"))
    assert got["alert_key"] == "b_key" and got["entry_ts"] == 1_001_800
    only_closed = {base + "c_key:1004500": closed}
    assert asyncio.run(_one_trade_store(only_closed).get_active_trade("BTCUSD")) is None
    assert asyncio.run(
        _one_trade_store(rows, degraded=True).get_active_trade("BTCUSD")
    ) is None

def test_record_status_line_text():
    line = A._record_status_line(
        "IGNORED", {"pair": "BTCUSD", "direction": "buy", "entry_ts": 1_000_000}
    )
    assert line.startswith("⏭ Ignored") and "BTCUSD buy" in line
    assert A._record_status_line("RECORDED", None) == "📝 Trade Recorded"

# ======================================================================
# pullback-continuation detector
# ======================================================================
def _pb_cfg(**over):
    base = dict(
        PULLBACK_LOOKBACK_CANDLES=24, PULLBACK_IMPULSE_LOOKBACK_CANDLES=24,
        PULLBACK_MIN_IMPULSE_ATR=2.0, PULLBACK_MIN_DEPTH_ATR=0.8,
        PULLBACK_MIN_RETRACE=0.2, PULLBACK_MAX_RETRACE=0.786, PULLBACK_MIN_BARS=2,
        PULLBACK_MAX_AGE_BARS=8, PULLBACK_EXHAUSTION_MIN_VOTES=2,
        PULLBACK_REJECTION_WICK_RATIO=0.4, PULLBACK_TRIGGER_BUFFER_ATR=0.0,
        PULLBACK_CONFIRM_WINDOW_BARS=1,
    )
    base.update(over)
    return NS(**base)

def _pb_series(extra_closes=()):
    closes = list(np.linspace(100, 120, 21)) + [118, 116, 114.5, 113.5, 113.0, 113.8, 114.6, 115.4]
    closes += list(extra_closes)
    c = np.array(closes, float)
    o = np.r_[c[0], c[:-1]]
    h = np.maximum(o, c) + 0.1
    low = np.minimum(o, c) - 0.1
    n = len(c)
    n_tail = n - 26
    ph = np.r_[np.linspace(0, 2, 21), np.linspace(1.8, -1, 5), np.linspace(-0.8, 0.5, n_tail)]
    rsi = np.r_[np.linspace(50, 75, 21), np.linspace(70, 45, 5), np.linspace(47, 55, n_tail)]
    return o, h, low, c, np.arange(n) * 900, np.full(n, 1.0), ph, rsi

def test_pullback_detector_sequence_and_buy_sell_symmetry():
    o, h, low, c, ts, atr, ph, rsi = _pb_series()
    cfg_o = _pb_cfg()
    buy = [A._pullback_continuation_state(o, h, low, c, ts, atr, ph, rsi, i, True, True, cfg_o)[0]
           for i in range(24, 29)]
    sell = [A._pullback_continuation_state(-o, -low, -h, -c, ts, atr, -ph, -rsi, i, False, True, cfg_o)[0]
            for i in range(24, 29)]
    assert buy == ["pullback", "pullback", "exhaustion", "confirmed", "confirmed"]
    assert sell == buy
    assert A._pullback_continuation_state(
        o, h, low, c, ts, atr, ph, rsi, 27, True, False, cfg_o)[0] == "none"

def test_pullback_confirm_window_and_invalidation():
    o, h, low, c, ts, atr, ph, rsi = _pb_series(extra_closes=[115.0])
    strict, wide = _pb_cfg(), _pb_cfg(PULLBACK_CONFIRM_WINDOW_BARS=2)
    i = 29   # bar 29 closes below bar 28's close, so it is not a trigger itself
    ph2, rsi2 = ph.copy(), rsi.copy()
    ph2[i], rsi2[i] = ph[i - 1] + 0.1, rsi[i - 1] + 1.0
    st_strict = A._pullback_continuation_state(o, h, low, c, ts, atr, ph2, rsi2, i, True, True, strict)[0]
    st_wide = A._pullback_continuation_state(o, h, low, c, ts, atr, ph2, rsi2, i, True, True, wide)[0]
    assert st_strict == "exhaustion" and st_wide == "confirmed"
    c2 = c.copy()
    c2[24:27] = [99.0, 98.0, 98.5]   # pullback breaks the impulse start
    o2 = np.r_[c2[0], c2[:-1]]
    h2, l2 = np.maximum(o2, c2) + 0.1, np.minimum(o2, c2) - 0.1

    assert A._pullback_continuation_state(o2, h2, l2, c2, ts, atr, ph, rsi, 26, True, True, strict)[0] == "invalid"

# ======================================================================
# late-trend exhaustion: scorer, helpers, verdict overlay, study
# ======================================================================

# Every threshold the scorer reads is pinned here, so tests never depend on config defaults.
_EX_PIN = dict(
    EXHAUSTION_LOOKBACK_CANDLES=96, EXHAUSTION_RUN_BARS=24, EXHAUSTION_BASELINE_EMA=50,
    EXHAUSTION_SWING_BARS=2, EXHAUSTION_EXT_ATR=3.5, EXHAUSTION_MIN_LEGS=4,
    EXHAUSTION_DIV_MAX_AGE_BARS=30, EXHAUSTION_RSI_DIV_MIN=1.0, EXHAUSTION_MIN_ROOM_R=0.75,
    EXHAUSTION_TOP_WICK_RATIO=0.5, EXHAUSTION_TOP_MAX_AGE_BARS=12, EXHAUSTION_MOM_FADE_BARS=12,
    EXHAUSTION_PROVISIONAL_MOMENTUM=False, EXHAUSTION_VETO_SCORE=4, EXHAUSTION_MIN_CATEGORIES=2,
    OUTCOME_MAE_LOSS_PCT=1.0,
)

def _ex_cfg(**over):
    return cfg.model_copy(update={**_EX_PIN, **over})

def _ex_series(n=140):
    """Staircase up-trend (6 up bars, 6 down bars) with fading momentum."""
    c = [100.0]
    for k in range(1, n):
        c.append(c[-1] + (0.35 if (k // 6) % 2 == 0 else -0.25))
    c = np.array(c)
    o = np.r_[c[0], c[:-1]]
    h, low = np.maximum(o, c) + 0.1, np.minimum(o, c) - 0.1
    atr = np.full(n, 0.3)
    ph = np.array([max(0.5 - 0.02 * k, -1) if (k // 6) % 2 == 0 else -0.2 for k in range(n)])
    rsi = np.array([70 - 0.1 * k for k in range(n)], dtype=float)
    return o, h, low, c, atr, ph, rsi


def _ex_buy(i=119, cfg_o=None, series=None):
    o, h, low, c, atr, ph, rsi = series or _ex_series()
    return _exhaustion_risk(o, h, low, c, atr, ph, rsi, i, True, cfg_o or _ex_cfg())

def test_exhaustion_scorer_votes_and_boundaries():
    score, info = _ex_buy()
    assert info["status"] == "ok" and score == info["score"] > 0
    assert info["ext_atr"] >= 3.5 and info["legs"] >= 4          # fixture property, thresholds pinned above
    assert "EXT_ATR" in info["reasons"] and "LEGS" in info["reasons"]
    # extension vote flips exactly around its threshold
    assert "EXT_ATR" in _ex_buy(cfg_o=_ex_cfg(EXHAUSTION_EXT_ATR=max(1.0, info["ext_atr"] - 0.05)))[1]["reasons"]
    assert "EXT_ATR" not in _ex_buy(cfg_o=_ex_cfg(EXHAUSTION_EXT_ATR=info["ext_atr"] + 0.05))[1]["reasons"]
    # leg-count vote flips at its threshold
    assert "LEGS" in _ex_buy(cfg_o=_ex_cfg(EXHAUSTION_MIN_LEGS=info["legs"]))[1]["reasons"]
    assert "LEGS" not in _ex_buy(cfg_o=_ex_cfg(EXHAUSTION_MIN_LEGS=info["legs"] + 1))[1]["reasons"]
    # veto needs BOTH the score and enough independent categories
    at = _ex_cfg(EXHAUSTION_VETO_SCORE=info["score"], EXHAUSTION_MIN_CATEGORIES=info["cats"])
    assert _ex_buy(cfg_o=at)[1]["veto"] is True
    assert _ex_buy(cfg_o=_ex_cfg(EXHAUSTION_VETO_SCORE=info["score"] + 1,
                                  EXHAUSTION_MIN_CATEGORIES=1))[1]["veto"] is False       # score one short
    assert _ex_buy(cfg_o=_ex_cfg(EXHAUSTION_VETO_SCORE=1,
                                  EXHAUSTION_MIN_CATEGORIES=info["cats"] + 1))[1]["veto"] is False  # one category short
    assert info["score"] <= 6 and info["mom_pts"] <= 2


def test_exhaustion_scorer_buy_sell_symmetry():
    o, h, low, c, atr, ph, rsi = _ex_series()
    for i in (60, 100, 119, 125):
        b = _exhaustion_risk(o, h, low, c, atr, ph, rsi, i, True, _ex_cfg())
        s = _exhaustion_risk(-o, -low, -h, -c, atr, -ph, -rsi, i, False, _ex_cfg())
        assert b == s

def test_exhaustion_scorer_missing_data_fails_open():
    o, h, low, c, atr, ph, rsi = _ex_series()
    assert _exhaustion_risk(o, h, low, c, atr, ph, rsi, 10, True, _ex_cfg())[1]["status"] == "unknown"      # short history
    c_nan = c.copy()
    c_nan[100] = np.nan
    s, info = _exhaustion_risk(o, h, low, c_nan, atr, ph, rsi, 119, True, _ex_cfg())
    assert (s, info["status"], info["veto"]) == (0, "unknown", False)
    atr0 = atr.copy()
    atr0[119] = 0.0
    assert _exhaustion_risk(o, h, low, c, atr0, ph, rsi, 119, True, _ex_cfg())[1]["status"] == "unknown"
    ph_nan = ph.copy()
    ph_nan[:] = np.nan               
    s, info = _exhaustion_risk(o, h, low, c, atr, ph_nan, rsi, 119, True, _ex_cfg())
    assert info["status"] == "ok" and info["ppo_div"] == 0

def test_exhaustion_scorer_never_looks_ahead():
    o, h, low, c, atr, ph, rsi = _ex_series()
    full = _exhaustion_risk(o, h, low, c, atr, ph, rsi, 119, True, _ex_cfg())
    cut = _exhaustion_risk(o[:120], h[:120], low[:120], c[:120], atr[:120], ph[:120], rsi[:120], 119, True, _ex_cfg())
    assert full == cut

def test_exhaustion_rejection_freshness_and_provisional_fade():
    o, h, low, c, atr, ph, rsi = _ex_series()
    _, base = _ex_buy()
    age = base["top_age"]
    assert age >= 1, "series must end after its run extreme (the signal bar cannot be the extreme)"
    h2 = h.copy()
    h2[119 - age] += 1.5                                      # huge upper wick on the run-extreme candle
    fresh = _exhaustion_risk(o, h2, low, c, atr, ph, rsi, 119, True, _ex_cfg())[1]
    assert fresh["rej_wick"] == 1 and "TOP_REJECT" in fresh["reasons"]
    stale = _exhaustion_risk(o, h2, low, c, atr, ph, rsi, 119, True, _ex_cfg(EXHAUSTION_TOP_MAX_AGE_BARS=age - 1))[1]
    assert stale["rej_wick"] == 0
    # fresh run high whose histogram / RSI are already below their own recent peak
    n = 140
    c2 = c.copy()
    c2[130:] = c2[129] + np.arange(1, n - 129) * 0.4
    o2 = np.r_[c2[0], c2[:-1]]
    h3, l3 = np.maximum(o2, c2) + 0.1, np.minimum(o2, c2) - 0.1
    ph3, rsi3 = ph.copy(), rsi.copy()
    ph3[120:128], ph3[130:] = 2.0, 0.3
    rsi3[120:128], rsi3[130:] = 80.0, 70.0
    off = _exhaustion_risk(o2, h3, l3, c2, atr, ph3, rsi3, 139, True, _ex_cfg(EXHAUSTION_PROVISIONAL_MOMENTUM=False))
    on = _exhaustion_risk(o2, h3, l3, c2, atr, ph3, rsi3, 139, True, _ex_cfg(EXHAUSTION_PROVISIONAL_MOMENTUM=True))
    assert off[1]["mom_fade"] == 1 and "MOM_FADE" not in off[1]["reasons"]      # measured, not scored
    assert on[1]["mom_fade"] == 1 and "MOM_FADE" in on[1]["reasons"] and on[0] == off[0] + 1


def _ex_ctx(score=4, cats=2, status="ok"):
    info = {"status": status, "score": score, "cats": cats, "veto": score >= 4 and cats >= 2,
            "reasons": ["EXT_ATR", "LEGS"], "ext_atr": 5.1, "legs": 5, "ppo_div": 0, "rsi_div": 1,
            "room_r": None, "top_wick": 0.2, "top_age": 3, "ext_pts": 2, "mom_pts": 1, "fail_pts": 1,
            "v_ext": 1, "v_legs": 1, "v_room": 0, "rej_wick": 1, "rej_break": 0, "mom_fade": 0}
    return {"exhaustion_info_buy": info, "exhaustion_info_sell": {}}


def test_exhaustion_scope_helpers_and_toggles(monkeypatch):
    monkeypatch.setattr(cfg, "EXHAUSTION_SCOPE", "all", raising=False)
    monkeypatch.setattr(cfg, "EXHAUSTION_EXCLUDE_KEYS", ["ppo_zero_up"], raising=False)
    assert A._exhaustion_applies("pivot_up_r1") and A._exhaustion_applies("strong_reversal_buy")
    assert not A._exhaustion_applies("ppo_zero_up")
    monkeypatch.setattr(cfg, "EXHAUSTION_SCOPE", "hosts", raising=False)
    monkeypatch.setattr(cfg, "EXHAUSTION_EXCLUDE_KEYS", [], raising=False)
    assert A._exhaustion_applies("strong_reversal_buy") and not A._exhaustion_applies("pivot_up_r1")
    monkeypatch.setattr(cfg, "EXHAUSTION_SCOPE", "all", raising=False)
    ctx = _ex_ctx()
    # snapshot stored with trades: flat, numeric, empty when unknown
    f = A.exhaustion_trade_fields(ctx, "buy")
    assert f["exh_score"] == 4 and f["exh_cats"] == 2 and "exh_room_r" not in f and f["exh_rej_wick"] == 1
    assert A.exhaustion_trade_fields(_ex_ctx(status="unknown"), "buy") == {}
    assert A.exhaustion_trade_fields(ctx, "sell") == {}
    # warning line: only at/above the show threshold, never when the filter is off
    monkeypatch.setattr(cfg, "EXHAUSTION_MODE", "shadow", raising=False)
    monkeypatch.setattr(cfg, "EXHAUSTION_SHOW_MIN_SCORE", 3, raising=False)
    assert "Late-trend risk 4/6" in A.exhaustion_message_line(ctx, "buy", ["ppo_signal_up"])
    assert A.exhaustion_message_line(_ex_ctx(score=2), "buy", ["ppo_signal_up"]) is None
    monkeypatch.setattr(cfg, "EXHAUSTION_MODE", "off", raising=False)
    assert A.exhaustion_message_line(ctx, "buy", ["ppo_signal_up"]) is None
    # info handed to the verdict advisor follows both toggles
    monkeypatch.setattr(cfg, "EXHAUSTION_MODE", "shadow", raising=False)
    monkeypatch.setattr(cfg, "EXHAUSTION_VERDICT_MODE", "live", raising=False)
    assert A.exhaustion_info_for_verdict(ctx, "buy", ["ppo_signal_up"]) is ctx["exhaustion_info_buy"]
    monkeypatch.setattr(cfg, "EXHAUSTION_VERDICT_MODE", "off", raising=False)
    assert A.exhaustion_info_for_verdict(ctx, "buy", ["ppo_signal_up"]) is None
    monkeypatch.setattr(cfg, "EXHAUSTION_VERDICT_MODE", "live", raising=False)
    monkeypatch.setattr(cfg, "EXHAUSTION_MODE", "off", raising=False)
    assert A.exhaustion_info_for_verdict(ctx, "buy", ["ppo_signal_up"]) is None

def test_exhaustion_verdict_overlay_live_shadow_off():
    strong = {"net_ev": 0.30, "verdict": "ACTIONABLE", "evidence_state": "ACTIONABLE",
              "regime_wr": 0.7, "p_ev_positive": 0.8}
    base = dict(direction="buy", score=26, total=27, required=21, votes={}, tqs=[strong],
                bias="with", take_min=70, watch_min=50)
    prm = dict(watch_score=3, avoid_score=5, min_cats=2, penalty_per_point=5.0)

    def run(score, cats, mode, status="ok", **over):
        info = {"status": status, "score": score, "cats": cats, "reasons": ["EXT_ATR"]}
        return advise_pair(exhaustion=info, exhaustion_mode=mode, exhaustion_params=prm, **{**base, **over})

    plain = advise_pair(**base)
    assert plain.verdict == TAKE and plain.exh_adj is None
    assert run(2, 2, "live").verdict == TAKE                       # below the watch score
    assert run(3, 1, "live").verdict == TAKE                       # one category is never enough
    w = run(3, 2, "live")
    assert w.verdict == WATCH and w.conviction < 70 and "late-trend exhaustion 3/6" in w.risk_line
    a = run(5, 2, "live")
    assert a.verdict == AVOID and a.conviction < 50 and a.size_line == ""
    s = run(5, 2, "shadow")                                        # shadow: recorded, not applied
    assert (s.verdict, s.conviction) == (plain.verdict, plain.conviction)
    assert s.exh_adj["verdict_to"] == AVOID and s.exh_adj["applied"] is False
    assert run(5, 3, "off").exh_adj is None
    assert run(5, 3, "live", status="unknown").verdict == TAKE     # missing data fails open
    # restrict-only: a verdict that is already AVOID is never raised
    weak = dict(strong, net_ev=-0.2)
    assert run(5, 2, "live", tqs=[weak]).verdict == AVOID
    # no brain history: hard rule still applies, no conviction is invented
    nodata = run(5, 2, "live", tqs=[None])
    assert nodata.verdict == AVOID and nodata.conviction is None

def test_exhaustion_study_population_early_stop_and_configured_cut():
    def row(score, cats, early, net, ts):
        return {"context": {"exh_score": score, "exh_cats": cats}, "entry_ts": ts, "pair": "X",
                "outcome_class": "sl" if net < 0 else "tp",
                "outcome_reason": "stop_hit" if net < 0 else "target_hit",
                "sl_candle": (0 if early else 5) if net < 0 else None, "win": net > 0,
                "realized_cost_pct": 0.1}
    rows = ([row(5, 3, True, -1, k) for k in range(10)] + [row(5, 3, False, 1, k) for k in range(10, 12)]
            + [row(1, 0, False, 1, k) for k in range(12, 40)]
            + [{"context": {}, "entry_ts": 99, "pair": "X", "outcome_reason": "stop_hit"}])   # no snapshot: ignored
    st = autopsy.exhaustion_study(rows, cost_pct=0.1, early_bars=2, min_n=30, veto_score=5)
    assert st["n"] == 40 and st["status"] == "OK" and st["early_rate"] == round(10 / 40, 3)
    cut = next(c for c in st["cuts"] if c["configured"])
    assert cut["score"] == 5 and cut["blocked"] == 12 and cut["early_caught"] == 1.0
    assert cut["winners_lost"] == round(2 / 30, 3) and cut["net_after"] > cut["net_before"]
    # stop after the early window is not an early stop
    late = autopsy.exhaustion_study([row(5, 3, False, -1, 1)] * 3, cost_pct=0.1, early_bars=2, min_n=1)
    assert late["early_rate"] == 0.0

def test_exhaustion_veto_decision_and_shadow_recording(monkeypatch):
    ctx = {"exhaustion_veto_buy": True, "exhaustion_veto_sell": False, **_ex_ctx(score=5, cats=3)}
    monkeypatch.setattr(cfg, "EXHAUSTION_SCOPE", "all", raising=False)
    monkeypatch.setattr(cfg, "EXHAUSTION_EXCLUDE_KEYS", ["tl_break_buy"], raising=False)
    monkeypatch.setattr(cfg, "EXHAUSTION_MODE", "shadow", raising=False)
    assert A.exhaustion_vetoes(ctx, "ppo_signal_up") is False                 # shadow never vetoes
    monkeypatch.setattr(cfg, "EXHAUSTION_MODE", "live", raising=False)
    assert A.exhaustion_vetoes(ctx, "ppo_signal_up") is True                  # live, covered, BUY side vetoed
    assert A.exhaustion_vetoes(ctx, "ppo_signal_down") is False               # SELL side has no veto
    assert A.exhaustion_vetoes(ctx, "tl_break_buy") is False            # excluded key
    monkeypatch.setattr(cfg, "EXHAUSTION_SCOPE", "hosts", raising=False)
    assert A.exhaustion_vetoes(ctx, "ppo_signal_up") is False                 # not a host alert
    assert A.exhaustion_vetoes(ctx, "strong_reversal_buy") is True
    # the vetoed alert is shadow-tracked with its reason and the exhaustion snapshot
    seen = []

    class _Sdb:
        degraded = False

        async def record_shadow_pending_outcome(self, pair, key, direction, ts, price, **kw):
            seen.append((pair, key, direction, kw["context"]))
            return "created"

    monkeypatch.setattr(cfg, "ENABLE_BRAIN", True, raising=False)
    monkeypatch.setattr(cfg, "BRAIN_SHADOW_MODE", True, raising=False)
    asyncio.run(A._record_counterfactual_block(
        _Sdb(), "ETHUSD", [("Strong Reversal", "", "strong_reversal_buy")], 1000, 100.0,
        block_reason="exhaustion_veto", context=ctx, logger_pair=LOG))
    assert len(seen) == 1 and seen[0][1] == "strong_reversal_buy" and seen[0][2] == "buy"
    assert seen[0][3]["rejection_reason"] == "exhaustion_veto" and seen[0][3]["exh_score"] == 5

# ======================================================================
# one recorded trade per pair across Elliott + MACD, candidate-only rows,
# shadow flags, pullback WATCH rules, co-key credit reader
# ======================================================================
"""In-memory Redis stand-in (no fakeredis dependency) for the cross-source tests."""

T_OPEN = int(datetime(2026, 11, 18, 0, 0, tzinfo=timezone.utc).timestamp())   # 05:30 IST


class _MiniPipe:
    def __init__(self, r):
        self.r, self.ops = r, []

    def __getattr__(self, name):
        def rec(*a, **k):
            self.ops.append((name, a, k))
        return rec

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def execute(self):
        return [self.r._op(n, *a, **k) for n, a, k in self.ops]


class _MiniRedis:
    def __init__(self):
        self.d, self.ttl = {}, {}

    def _op(self, name, *a, **k):
        d = self.d
        if name == "get":
            return d.get(a[0])
        if name == "set":
            key, val = a
            if (k.get("nx") and key in d) or (k.get("xx") and key not in d):
                return None
            d[key] = val
            if k.get("ex"):
                self.ttl[key] = k["ex"]
            elif not k.get("keepttl"):
                self.ttl.pop(key, None)
            return True
        if name == "mget":
            return [d.get(x) for x in a[0]]
        if name == "exists":
            return int(a[0] in d)
        if name == "lpush":
            for _v in a[1:]:
                d.setdefault(a[0], []).insert(0, _v)
            return len(d[a[0]])
        if name == "ltrim":
            d[a[0]] = d.get(a[0], [])[a[1]:a[2] + 1]
            return True
        if name == "lrange":
            return d.get(a[0], [])[a[1]:(None if a[2] == -1 else a[2] + 1)]
        if name == "llen":
            return len(d.get(a[0], []))
        if name == "expire":
            self.ttl[a[0]] = a[1]
            return True
        if name == "hincrby":
            h = d.setdefault(a[0], {})
            h[a[1]] = str(int(h.get(a[1], 0)) + int(a[2]))
            return int(h[a[1]])
        if name == "hgetall":
            return dict(d.get(a[0], {}))
        if name == "hset":
            if k.get("mapping"):
                d.setdefault(a[0], {}).update(k["mapping"])
                return len(k["mapping"])
            d.setdefault(a[0], {})[a[1]] = a[2]
            return 1
        if name == "hdel":
            return sum(d.get(a[0], {}).pop(f, None) is not None for f in a[1:])
        if name == "hkeys":
            return list(d.get(a[0], {}))
        if name == "hlen":
            return len(d.get(a[0], {}))
        raise NotImplementedError(name)

    def __getattr__(self, name):
        async def call(*a, **k):
            return self._op(name, *a, **k)
        return call

    def pipeline(self, transaction=False):
        return _MiniPipe(self)

    async def scan_iter(self, match="*", count=0):
        for k in list(self.d):
            if fnmatch.fnmatchcase(k, match):
                yield k


def _mini_store():
    s = object.__new__(state.RedisStateStore)
    s.degraded = False
    s._redis = _MiniRedis()
    s._pending_outcome_keys_by_pair = None
    s._shadow_pending_outcome_keys_by_pair = None
    s._shadow_registered_this_run = {}
    s._recorded_this_run = {}
    s._claim_token = "tok"
    s._close_event_ids = set()
    s.trade_close_events = []
    return s


def _one_trade_cfg(monkeypatch):
    for k, v in dict(
        ENABLE_WIN_RATE_FILTER=True, ENABLE_BRAIN=True, ENABLE_SINGLE_ACTIVE_TRADE=True,
        ENABLE_TRADE_CLOSE_NOTICE=True, ONE_TRADE_ACROSS_SOURCES=True, TRADE_CLOSE_COOLDOWN_CANDLES=3,
        DRY_RUN_MODE=False, CANDIDATE_LOG_MAX_PER_PAIR=300, ENABLE_PULLBACK_CONTINUATION=True,
        PULLBACK_SEND_WATCH=True, TRADE_CLOSE_COOLDOWN_ON_STOP=False,
    ).items():
        monkeypatch.setattr(cfg, k, v, raising=False)


def _wave(pair="XAUTUSD", direction="sell", ts=T_OPEN):
    return WaveSetup(
        family="wave3", direction=direction, status="eligible", reason="", score=93.0, components={},
        labels={}, event_id=f"ev-{pair}-{ts}", structure_id=f"st-{pair}", signal_idx=10, signal_ts=ts,
        entry_price=3833.9, trigger_level=3841.15, entry_distance_atr=1.36, invalidation=3862.83,
        stop=3851.49, targets=(3803.98, 3775.44), rr=1.7, atr=10.0, age_bars=0, htf_bias=1,
        detail={"structure": ComponentScore("structure", 25, 25, "", {})}, features={}, pair=pair)


def _put(sdb, prefix, pair, key, ts, direction, **extra):
    row = {"direction": direction, "entry_ts": ts, "entry_price": 100.0, **extra}
    sdb._redis.d[f"{prefix}{pair}:{key}:{ts}"] = json.dumps(row)

def _candidates(sdb, pair):
    asyncio.run(sdb.flush_candidate_events())
    return [json.loads(x) for x in sdb._redis.d.get(f"{state.RedisKeyPrefix.CANDIDATE_EVENTS}{pair}", [])]

class _TgCapture:
    def __init__(self):
        self.sent = []

    async def send(self, m):
        self.sent.append(m)
        return True


def test_elliott_footer_shows_candle_open_time():
    msg = EA.format_elliott_message([_wave()])
    assert "05:30 IST" in msg and "05:45" not in msg


def test_active_trade_spans_sources_and_the_switch_restores_isolation(monkeypatch):
    _one_trade_cfg(monkeypatch)
    sdb = _mini_store()
    _put(sdb, state.RedisKeyPrefix.OUTCOME_PENDING, "XAUTUSD", "elliott_wave3_sell", T_OPEN, "sell")
    got = asyncio.run(sdb.get_active_trade("XAUTUSD"))
    assert got and got["alert_key"] == "elliott_wave3_sell"          # a MACD alert now sees the Elliott trade
    assert asyncio.run(sdb.get_active_trade("XAUTUSD", elliott=False)) is not None   # default semantics
    monkeypatch.setattr(cfg, "ONE_TRADE_ACROSS_SOURCES", False, raising=False)
    assert asyncio.run(sdb.get_active_trade("XAUTUSD")) is None      # old isolation
    assert asyncio.run(sdb.get_active_trade("XAUTUSD", elliott=True)) is not None
    assert asyncio.run(sdb.get_active_trade("XAUTUSD", elliott=None)) is not None


def test_pair_record_state_open_closed_and_cooldown(monkeypatch):
    _one_trade_cfg(monkeypatch)
    sdb = _mini_store()
    key = f"{state.RedisKeyPrefix.OUTCOME_PENDING}XAUTUSD:elliott_wave3_sell:{T_OPEN}"
    _put(sdb, state.RedisKeyPrefix.OUTCOME_PENDING, "XAUTUSD", "elliott_wave3_sell", T_OPEN, "sell")
    st, det = asyncio.run(sdb.pair_record_state("XAUTUSD", T_OPEN + 900, "sell"))
    assert st == "IGNORED" and det["direction"] == "sell"
    assert asyncio.run(sdb.pair_record_state("XAUTUSD", T_OPEN + 900, "buy"))[0] == "IGNORED"   # either direction
    sdb._redis.d[key] = json.dumps({"direction": "sell", "entry_ts": T_OPEN, "closed_ts": T_OPEN + 1800})
    assert asyncio.run(sdb.pair_record_state("XAUTUSD", T_OPEN + 2700, "sell"))[0] == "RECORDED"
    asyncio.run(sdb._start_trade_cooldown("XAUTUSD", T_OPEN + 1800, LOG, "Recorded", "sell"))
    st, det = asyncio.run(sdb.pair_record_state("XAUTUSD", T_OPEN + 2700, "sell"))
    assert st == "COOLDOWN" and det["until_ts"] > det["hit_ts"]
    assert asyncio.run(sdb.pair_record_state("XAUTUSD", T_OPEN + 2700, "buy"))[0] == "RECORDED"


def test_trade_recorded_this_run_blocks_the_other_source_despite_stale_prescan(monkeypatch):
    _one_trade_cfg(monkeypatch)
    sdb = _mini_store()
    sdb._pending_outcome_keys_by_pair = {}                        # the run-start scan: nothing open
    mkey = sorted(A.BUY_ALERT_KEYS)[0]
    assert asyncio.run(sdb.record_pending_outcome(
        "BTCUSD", mkey, "buy", T_OPEN, 100.0, confluence_score=5.0, confluence_total=10.0)) is True
    st, det = asyncio.run(sdb.pair_record_state("BTCUSD", T_OPEN, "buy"))
    assert st == "IGNORED" and det["alert_key"] == mkey
    assert asyncio.run(sdb.pair_record_state("ETHUSD", T_OPEN, "buy"))[0] == "RECORDED"


def test_elliott_cooldown_honoured_by_recording_and_started_by_an_elliott_target(monkeypatch):
    _one_trade_cfg(monkeypatch)
    sdb = _mini_store()
    row = {"direction": "sell", "entry_ts": T_OPEN, "closed_reason": "target", "closed_candle_ts": T_OPEN + 1800,
           "context": {"elliott_wave_family": "wave3"}}
    asyncio.run(sdb._publish_close_events("XAUTUSD", [row], "Recorded", LOG))
    assert asyncio.run(sdb.in_trade_cooldown("XAUTUSD", T_OPEN + 2700, direction="sell")) == T_OPEN + 1800
    mkey = sorted(A.SELL_ALERT_KEYS)[0]
    # the cooldown now also stops a MACD recording, and an Elliott one
    assert asyncio.run(sdb.record_pending_outcome("XAUTUSD", mkey, "sell", T_OPEN + 2700, 100.0, 5.0, 10.0)) is True
    assert not any(k.startswith(state.RedisKeyPrefix.OUTCOME_PENDING) for k in sdb._redis.d)
    assert asyncio.run(sdb.record_pending_outcome("XAUTUSD", "elliott_wave3_sell", "sell", T_OPEN + 2700, 100.0, 93.0, 100.0)) is True
    assert not any(k.startswith(state.RedisKeyPrefix.OUTCOME_PENDING) for k in sdb._redis.d)
    monkeypatch.setattr(cfg, "ONE_TRADE_ACROSS_SOURCES", False, raising=False)     # old isolation: no cooldown from Elliott
    sdb2 = _mini_store()
    asyncio.run(sdb2._publish_close_events("XAUTUSD", [row], "Recorded", LOG))
    assert asyncio.run(sdb2.in_trade_cooldown("XAUTUSD", T_OPEN + 2700, direction="sell")) is None


def test_elliott_delivers_a_blocked_alert_labelled_and_does_not_record_it(monkeypatch):
    _one_trade_cfg(monkeypatch)
    sdb, tg = _mini_store(), _TgCapture()
    _put(sdb, state.RedisKeyPrefix.OUTCOME_PENDING, "XAUTUSD", "pivot_x", T_OPEN - 900, "sell")
    sel = [("XAUTUSD", _wave("XAUTUSD", "sell")), ("ETHUSD", _wave("ETHUSD", "buy"))]
    verdicts = asyncio.run(EA._one_trade_gate(sdb, sel, LOG))
    stats = {"errors": 0, "delivered": 0}
    got = asyncio.run(EA._deliver(sel, T_OPEN + 900, sdb, tg, LOG, stats, {}, rec_state=verdicts))
    assert len(got) == 2 and stats["delivered"] == 2                       # both are SENT
    assert "Ignored" in tg.sent[0] and "XAUTUSD sell trade open since" in tg.sent[0]
    pend = [k for k in sdb._redis.d if k.startswith(state.RedisKeyPrefix.OUTCOME_PENDING)]
    assert not any("XAUTUSD:elliott" in k for k in pend)                    # blocked pair: not recorded
    assert any("ETHUSD:elliott_wave3_buy" in k for k in pend)               # free pair: recorded
    rows = _candidates(sdb, "XAUTUSD")
    assert rows and rows[0]["reason"] == "ignored_open_trade" and rows[0]["open_key"] == "pivot_x"
    assert rows[0]["entry_price"] == 3833.9 and rows[0]["score"] == 93.0 and rows[0]["total"] == 100.0   # gradable later
    assert _candidates(sdb, "ETHUSD") == []


def test_elliott_one_trade_gate_is_off_when_the_switch_is_off(monkeypatch):
    _one_trade_cfg(monkeypatch)
    monkeypatch.setattr(cfg, "ONE_TRADE_ACROSS_SOURCES", False, raising=False)
    sdb = _mini_store()
    _put(sdb, state.RedisKeyPrefix.OUTCOME_PENDING, "XAUTUSD", "pivot_x", T_OPEN - 900, "sell")
    assert asyncio.run(EA._one_trade_gate(sdb, [("XAUTUSD", _wave())], LOG)) == {}


def test_shadow_overlap_recorded_active_and_skipped_active_rows(monkeypatch):
    _one_trade_cfg(monkeypatch)
    mkey = sorted(A.BUY_ALERT_KEYS)[0]
    sdb = _mini_store()
    sk = f"{state.RedisKeyPrefix.SHADOW_PENDING}SOLUSD:{mkey}:{T_OPEN - 900}"
    sdb._redis.d[sk] = json.dumps({"direction": "buy", "entry_ts": T_OPEN - 900, "entry_price": 100.0, "context": {}})
    sdb._redis.ttl[sk] = 777
    asyncio.run(sdb.record_pending_outcome("SOLUSD", mkey, "buy", T_OPEN, 100.0, 5.0, 10.0))
    assert json.loads(sdb._redis.d[sk])["context"]["overlapped_by_recorded"] is True
    assert sdb._redis.ttl[sk] == 777                                         # TTL untouched (keepttl)
    # a shadow registered while a Recorded trade is open carries recorded_active
    sdb = _mini_store()
    asyncio.run(sdb.record_pending_outcome("ADAUSD", mkey, "buy", T_OPEN, 1.0, 5.0, 10.0))
    res = asyncio.run(sdb.record_shadow_pending_outcome("ADAUSD", mkey, "sell", T_OPEN + 900, 1.0, 5.0, 10.0, None, {}))
    srow = json.loads(sdb._redis.d[f"{state.RedisKeyPrefix.SHADOW_PENDING}ADAUSD:{mkey}:{T_OPEN + 900}"])
    assert res == "created" and srow["context"]["recorded_active"] is True
    # a later shadow while that one is open is skipped, and the skip is logged, not dropped silently
    res2 = asyncio.run(sdb.record_shadow_pending_outcome("ADAUSD", mkey, "sell", T_OPEN + 1800, 1.0, 5.0, 10.0, None, {}))
    ev = _candidates(sdb, "ADAUSD")
    assert res2 == "skipped_active" and ev and ev[0]["reason"] == "skipped_active"
    assert ev[0]["entry_price"] == 1.0 and ev[0]["score"] == 5.0 and ev[0]["total"] == 10.0 and ev[0]["votes_on"] == []
    assert not any(k.endswith(str(T_OPEN + 1800)) for k in sdb._redis.d if k.startswith(state.RedisKeyPrefix.SHADOW_PENDING))
    # candidate rows are capped and can be switched off
    monkeypatch.setattr(cfg, "CANDIDATE_LOG_MAX_PER_PAIR", 2, raising=False)
    for i in range(5):
        asyncio.run(sdb.log_candidate_event("ADAUSD", mkey, "buy", T_OPEN + i, "ignored_open_trade"))
    assert len(_candidates(sdb, "ADAUSD")) == 2
    monkeypatch.setattr(cfg, "CANDIDATE_LOG_MAX_PER_PAIR", 0, raising=False)
    asyncio.run(sdb.log_candidate_event("XRPUSD", mkey, "buy", T_OPEN, "ignored_open_trade"))
    assert _candidates(sdb, "XRPUSD") == []


def test_watch_levels_render_with_price_precision_and_fail_closed():
    assert A._fmt_level(0.0382) == "0.0382" and A._fmt_level(3811.85) == "3,811.85" and A._fmt_level(2.5) == "2.500"
    info = {"depth_atr": 8.2, "retrace": 0.6, "trigger": 0.0371, "invalidation": 0.0392}
    txt = A._pullback_levels_text(info)
    assert "trigger 0.0371" in txt and "invalid beyond 0.0392" in txt and "trigger 0.0 " not in txt
    ok = {"trigger": 0.0371, "invalidation": 0.0392}
    assert A._watch_levels_problem(ok, 0.0379, "sell") is None
    for bad, why in (({"trigger": None, "invalidation": 0.0392}, "trigger missing"),
                     ({"trigger": 0.0371, "invalidation": None}, "invalidation missing"),
                     ({"trigger": 0.0, "invalidation": 0.0}, "positive price"),
                     ({"trigger": 0.0379, "invalidation": 0.0392}, "not below price"),
                     ({"trigger": 0.0371, "invalidation": 0.0370}, "not above price"),
                     ({"trigger": 0.0001, "invalidation": 0.0392}, "50% away")):
        assert why in (A._watch_levels_problem(bad, 0.0379, "sell") or "")
    assert A._watch_levels_problem({"trigger": 0.0382, "invalidation": 0.0370}, 0.0379, "buy") is None
    assert "price unavailable" in A._watch_levels_problem(ok, None, "sell")


def _watch_ctx(trig=0.0371, inv=0.0392, side="sell"):
    return {f"pullback_state_{side}": "exhaustion",
            f"pullback_info_{side}": {"low_ts": T_OPEN, "votes": ["rejection", "rsi_turn"], "trigger": trig,
                                      "invalidation": inv, "depth_atr": 8.2, "retrace": 0.6}}


def _watch_gr(ts=T_OPEN):
    # two flat closed candles: the candle-spike guard measures 0% and passes
    data = NS(ts=np.array([ts - 900, ts], dtype=np.int64),
              close=np.full(2, 0.0379))
    return NS(pair_name="SKYAIUSD", ts_curr=ts, close_curr=0.0379,
              data_15m=data, i15=1)


def test_pullback_watch_rules_by_pair_state(monkeypatch):
    _one_trade_cfg(monkeypatch)
    mkey = sorted(A.BUY_ALERT_KEYS)[0]

    async def claim(*a, **k):
        return True
    # recorded trade open, OPPOSITE direction (Elliott): suppressed, and the log keeps both directions
    A._PULLBACK_WATCH_QUEUE.clear()
    sdb = _mini_store(); sdb.claim_recent_alert = claim
    _put(sdb, state.RedisKeyPrefix.OUTCOME_PENDING, "SKYAIUSD", "elliott_wave3_buy", T_OPEN - 900, "buy")
    assert asyncio.run(A.send_pullback_watch(_watch_ctx(), _watch_gr(), sdb, None, LOG)) == 0
    ev = _candidates(sdb, "SKYAIUSD")
    assert ev[0]["reason"] == "watch_suppressed_open_trade" and ev[0]["same_direction"] is False \
        and ev[0]["open_direction"] == "buy" and not A._PULLBACK_WATCH_QUEUE
    # shadow open: sent
    sdb = _mini_store(); sdb.claim_recent_alert = claim
    _put(sdb, state.RedisKeyPrefix.SHADOW_PENDING, "SKYAIUSD", mkey, T_OPEN - 900, "sell")
    assert asyncio.run(A.send_pullback_watch(_watch_ctx(), _watch_gr(), sdb, None, LOG)) == 1
    block = A._PULLBACK_WATCH_QUEUE[0][2].replace("\\", "")
    assert "trigger 0.0371" in block and "invalid beyond 0.0392" in block and "Cooldown" not in block
    # cooldown: sent, with the cooldown line
    A._PULLBACK_WATCH_QUEUE.clear()
    sdb = _mini_store(); sdb.claim_recent_alert = claim
    asyncio.run(sdb._start_trade_cooldown("SKYAIUSD", T_OPEN - 900, LOG, "Recorded", "sell"))
    assert asyncio.run(A.send_pullback_watch(_watch_ctx(), _watch_gr(), sdb, None, LOG)) == 1
    assert "Cooldown" in A._PULLBACK_WATCH_QUEUE[0][2]
    # nothing open: sent
    A._PULLBACK_WATCH_QUEUE.clear()
    assert asyncio.run(A.send_pullback_watch(_watch_ctx(), _watch_gr(), _wd(claim), None, LOG)) == 1
    A._PULLBACK_WATCH_QUEUE.clear()
    # bad levels: not sent, no claim taken, logged
    taken = []

    async def claim2(*a, **k):
        taken.append(a)
        return True
    sdb = _mini_store(); sdb.claim_recent_alert = claim2
    assert asyncio.run(A.send_pullback_watch(_watch_ctx(None, 0.0392), _watch_gr(), sdb, None, LOG)) == 0
    assert not taken and _candidates(sdb, "SKYAIUSD")[0]["reason"] == "watch_bad_levels"
    A._PULLBACK_WATCH_QUEUE.clear()


def _wd(claim):
    s = _mini_store()
    s.claim_recent_alert = claim
    return s


def test_pullback_watch_flush_rechecks_a_trade_opened_after_queueing(monkeypatch):
    _one_trade_cfg(monkeypatch)
    mkey = sorted(A.BUY_ALERT_KEYS)[0]
    released, tg = [], _TgCapture()

    async def claim(*a, **k):
        return True

    async def release(pair, key):
        released.append((pair, key))
        return True
    A._PULLBACK_WATCH_QUEUE.clear()
    sdb = _mini_store(); sdb.claim_recent_alert = claim; sdb.release_recent_alert = release
    assert asyncio.run(A.send_pullback_watch(_watch_ctx(), _watch_gr(), sdb, None, LOG)) == 1
    asyncio.run(sdb.record_pending_outcome("SKYAIUSD", mkey, "buy", T_OPEN, 0.0379, 5.0, 10.0))   # a trade opens later in the run
    assert asyncio.run(A.flush_pullback_watch(sdb, tg, LOG)) == 0 and not tg.sent
    assert released == [("SKYAIUSD", f"pbwatch_sell_{T_OPEN}")]            # claim given back: it can be sent after the close
    assert _candidates(sdb, "SKYAIUSD")[-1]["reason"] == "watch_suppressed_open_trade"
    # with no open trade the same queue is sent as before
    A._PULLBACK_WATCH_QUEUE.clear()
    sdb = _mini_store(); sdb.claim_recent_alert = claim; sdb.release_recent_alert = release
    asyncio.run(A.send_pullback_watch(_watch_ctx(), _watch_gr(), sdb, None, LOG))
    assert asyncio.run(A.flush_pullback_watch(sdb, tg, LOG)) == 1 and len(tg.sent) == 1


def test_admits_shadow_leaves_out_rows_that_could_not_have_been_followed():
    policy = {"relax_gates": ["confluence_gate"]}
    row = {"alert_key": "x", "context": {"rejection_reason": "confluence_gate"}}
    assert tr._admits_shadow(row, policy, {}) is True                       # an ordinary blocked opportunity
    for flag in ("recorded_active", "cooldown_active"):
        flagged = {**row, "context": {**row["context"], flag: True}}
        assert tr._admits_shadow(flagged, policy, {}) is False              # could not have been followed


def test_cokey_credit_keys_and_reader_merge(monkeypatch):
    _one_trade_cfg(monkeypatch)
    buy = sorted(A.BUY_ALERT_KEYS)
    sell = sorted(A.SELL_ALERT_KEYS)
    primary, b1, b2, s1 = buy[0], buy[1], buy[2], sell[0]
    f = state.RedisStateStore._cokey_credit_keys
    ctx = {"co_fired_keys": [b1, s1, b2, primary, b1, "elliott_wave3_buy", "not_a_key"]}
    assert f(primary, "buy", ctx) == [b1, b2]                       # same direction, deduplicated, no primary/Elliott/unknown
    assert f(primary, "buy", None) == [] and f(primary, "buy", {"co_fired_keys": None}) == []
    monkeypatch.setattr(cfg, "ENABLE_COKEY_STATS_CREDIT", True, raising=False)
    monkeypatch.setattr(cfg, "MIN_WIN_RATE_SAMPLE", 20, raising=False)
    sdb = _mini_store()
    sdb._redis.d[f"alert_stats:ETHUSD:{b1}"] = {"wins": "5", "losses": "14"}
    sdb._redis.d[f"alert_stats_co:ETHUSD:{b1}"] = {"wins": "1", "losses": "0"}
    out = asyncio.run(sdb.batch_get_alert_win_rates("ETHUSD", [b1, b2]))
    assert out[b1] == (6 / 20, 20) and out[b2] == (None, 0)          # 5+1 wins of 20: the credit reaches the minimum sample
    monkeypatch.setattr(cfg, "ENABLE_COKEY_STATS_CREDIT", False, raising=False)
    assert asyncio.run(sdb.batch_get_alert_win_rates("ETHUSD", [b1]))[b1] == (None, 19)   # switch off: own samples only


def test_dedup_summary_reports_delivered_but_unscored_alerts():
    base = {"claims_taken": 1}
    assert "not scored" not in A.format_dedup_summary(dict(base))
    line = A.format_dedup_summary({**base, "unscored_open_trade": 2, "unscored_cooldown": 1})
    assert "delivered but not scored: trade open 2, cooldown 1" in line

# ======================================================================
# graded candidate rows: signals that were sent or seen but never recorded
# ======================================================================
def _cand_cfg(monkeypatch):
    for k, v in dict(ENABLE_BRAIN=True, BRAIN_USE_FILE_STORAGE=False, CANDIDATE_LOG_MAX_PER_PAIR=300, CANDIDATE_RESOLVE_OUTCOMES=True,
                     OUTCOME_MAE_LOSS_PCT=1.0, OUTCOME_RR_TARGET=2.0, OUTCOME_LOOKAHEAD_CANDLES=12,
                     OUTCOME_FILL_DELAY_CANDLES=1, BRAIN_FEE_PCT=0.0006, BRAIN_SLIPPAGE_PCT=0.0003,
                     OUTCOME_COST_MODEL="flat").items():
        monkeypatch.setattr(cfg, k, v, raising=False)


def _cand_candles(n=40, hit_at=8):
    """Flat market at 100; candle `hit_at` spikes to 102.5 (a buy's +2% target, a sell's +1% stop)."""
    t0 = int(time.time()) - 3 * 86400
    ts = np.array([t0 + i * 900 for i in range(n)], dtype=np.int64)
    high = np.full(n, 100.3)
    high[hit_at] = 102.5
    data = PriceData(ts=ts, open=np.full(n, 100.0), high=high, low=np.full(n, 99.8),
                     close=np.full(n, 100.0), volume=np.ones(n))
    return data, int(ts[5])


def _cand_log(sdb, pair, key, direction, ts, reason, **extra):
    asyncio.run(sdb.log_candidate_event(pair, key, direction, ts, reason, extra))


def _cand_grade(sdb, pair, data, i15):
    asyncio.run(sdb.resolve_candidate_outcomes(pair, data, i15, LOG))


def _cand_store(monkeypatch):
    _cand_cfg(monkeypatch)
    data, ets = _cand_candles()
    sdb = _mini_store()
    px = dict(entry_price=100.0, score=20.0, total=30.0, votes_on=["a", "b"])
    _cand_log(sdb, "XAUTUSD", "vwap_buy", "buy", ets, "ignored_open_trade", **px)
    _cand_log(sdb, "XAUTUSD", "vwap_buy", "buy", ets, "ignored_cooldown", **px)       # same alert logged twice
    _cand_log(sdb, "XAUTUSD", "ppo_sell", "sell", ets, "ignored_cooldown", **px)
    _cand_log(sdb, "XAUTUSD", "pullback_watch", "buy", ets, "watch_suppressed_open_trade")   # no entry price
    return sdb, data, ets


def test_candidate_rows_are_graded_once_and_only_after_the_horizon(monkeypatch):
    sdb, data, ets = _cand_store(monkeypatch)
    done = f"{state.RedisKeyPrefix.CANDIDATE_RESOLVED}XAUTUSD"
    _cand_grade(sdb, "XAUTUSD", data, 17)                       # fill candle 6 + 12 = 18: not ready yet
    assert done not in sdb._redis.d
    _cand_grade(sdb, "XAUTUSD", data, 18)
    h = sdb._redis.d[done]
    assert sorted(h) == [f"ppo_sell|{ets}", f"vwap_buy|{ets}"]  # the duplicate and the WATCH row are not graded
    buy, sell = json.loads(h[f"vwap_buy|{ets}"]), json.loads(h[f"ppo_sell|{ets}"])
    assert buy["win"] is True and buy["outcome_reason"] == "target_hit" and buy["net_pnl_pct"] == pytest.approx(1.82)
    assert sell["win"] is False and sell["outcome_reason"] == "stop_hit" and sell["net_pnl_pct"] == pytest.approx(-1.18)
    assert buy["reason"] == "ignored_cooldown" and buy["votes_on"] == ["a", "b"] and buy["score"] == 20.0
    assert sdb._redis.ttl[done] == 30 * 86400
    h[f"vwap_buy|{ets}"] = "MARKER"                              # a re-grade would overwrite this
    before = dict(h)
    _cand_grade(sdb, "XAUTUSD", data, 18)                       # a second pass grades nothing again
    assert sdb._redis.d[done] == before and sdb._redis.d[done][f"vwap_buy|{ets}"] == "MARKER"


def test_candidate_grading_touches_nothing_else_and_can_be_switched_off(monkeypatch):
    sdb, data, ets = _cand_store(monkeypatch)
    _cand_log(sdb, "XAUTUSD", "vwap_buy", "buy", ets + 1, "ignored_open_trade", entry_price=100.0)   # not a candle time
    _cand_grade(sdb, "XAUTUSD", data, 18)
    assert set(sdb._redis.d) == {f"{state.RedisKeyPrefix.CANDIDATE_EVENTS}XAUTUSD",
                                 f"{state.RedisKeyPrefix.CANDIDATE_RESOLVED}XAUTUSD",
                                 f"{state.RedisKeyPrefix.CANDIDATE_STATS}{time.strftime('%Y-%m-%d', time.gmtime())}"}   # no stream, totals or win-rate stats
    done = f"{state.RedisKeyPrefix.CANDIDATE_RESOLVED}XAUTUSD"
    assert f"vwap_buy|{ets + 1}" not in sdb._redis.d[done]
    old = int(time.time()) - 40 * 86400
    sdb._redis.d[done][f"old_key|{old}"] = "{}"
    _cand_grade(sdb, "XAUTUSD", data, 18)
    assert f"old_key|{old}" not in sdb._redis.d[done]            # ids older than 30 days are pruned
    rows = asyncio.run(sdb.load_candidate_resolved())
    assert sorted(r["alert_key"] for r in rows) == ["ppo_sell", "vwap_buy"]
    _cand_log(sdb, "XAUTUSD", "late_buy", "buy", ets + 900, "ignored_cooldown", entry_price=100.0)
    _cand_grade(sdb, "XAUTUSD", data, 19)                        # one candle later: this one is ready too
    assert [r["alert_key"] for r in asyncio.run(sdb.load_candidate_resolved(limit=1))] == ["late_buy"]   # newest first
    sdb.degraded = True
    assert asyncio.run(sdb.load_candidate_resolved()) is None    # a failed read is never "no data"
    sdb.degraded = False

    async def _boom(*a, **k):
        raise RuntimeError("redis down")
        yield                                                    # pragma: no cover
    sdb._redis.scan_iter = _boom
    assert asyncio.run(sdb.load_candidate_resolved()) is None    # an error mid-read is not "no data" either
    off, data2, _e = _cand_store(monkeypatch)
    monkeypatch.setattr(cfg, "CANDIDATE_RESOLVE_OUTCOMES", False, raising=False)
    _cand_grade(off, "XAUTUSD", data2, 18)
    assert f"{state.RedisKeyPrefix.CANDIDATE_RESOLVED}XAUTUSD" not in off._redis.d


def test_candidate_grading_is_capped_per_pass_and_skips_unpriced_rows(monkeypatch):
    sdb, data, ets = _cand_store(monkeypatch)
    for i in range(60):
        _cand_log(sdb, "XAUTUSD", f"k{i}", "buy", ets, "ignored_cooldown", entry_price=100.0)
    _cand_log(sdb, "XAUTUSD", "free_lunch", "buy", ets, "ignored_cooldown", entry_price=0.0)
    done = f"{state.RedisKeyPrefix.CANDIDATE_RESOLVED}XAUTUSD"
    _cand_grade(sdb, "XAUTUSD", data, 18)
    assert len(sdb._redis.d[done]) == 50                         # at most 50 rows per pass
    _cand_grade(sdb, "XAUTUSD", data, 18)
    assert len(sdb._redis.d[done]) == 62                         # the rest (2 + 60 priced rows) follow on the next pass
    assert f"free_lunch|{ets}" not in sdb._redis.d[done]         # a zero entry price is never graded


def test_outcome_resolution_pass_also_grades_candidates(monkeypatch):
    calls = []

    class _Sdb:
        async def resolve_pending_outcomes(self, *a):
            calls.append("real")

        async def resolve_shadow_pending_outcomes(self, *a):
            calls.append("shadow")

        async def resolve_candidate_outcomes(self, *a):
            calls.append("candidate")

    for k, v in dict(ENABLE_WIN_RATE_FILTER=True, ENABLE_BRAIN=True, BRAIN_SHADOW_MODE=True).items():
        monkeypatch.setattr(cfg, k, v, raising=False)
    asyncio.run(gates._resolve_pair_outcomes("X", None, 5, _Sdb(), LOG))
    assert calls == ["real", "shadow", "candidate"]
    calls.clear()
    monkeypatch.setattr(cfg, "BRAIN_SHADOW_MODE", False, raising=False)
    asyncio.run(gates._resolve_pair_outcomes("X", None, 5, _Sdb(), LOG))
    assert calls == ["real", "candidate"]
    calls.clear()
    monkeypatch.setattr(cfg, "ENABLE_WIN_RATE_FILTER", False, raising=False)
    asyncio.run(gates._resolve_pair_outcomes("X", None, 5, _Sdb(), LOG))
    assert calls == []

# ======================================================================
# pair-class pool: Recorded outcomes pooled by group of pairs (Part 6)
# ======================================================================
def _pool_cfg(monkeypatch, days=60):
    monkeypatch.setattr(cfg, "COHORT_POOL_WINDOW_DAYS", days, raising=False)


def _pool_write(sdb, pair, key, wins, losses, entry_ts):
    async def go():
        async with sdb._redis.pipeline() as pipe:
            for i in range(wins + losses):
                sdb._cohort_pool_write(pipe, pair, key, i < wins, entry_ts)
            await pipe.execute()
    asyncio.run(go())


def test_recorded_outcome_also_feeds_the_pair_class_pool(monkeypatch):
    _pool_cfg(monkeypatch)
    log, pipes = [], []
    sdb = _make_store(monkeypatch, log)
    real = sdb._redis.pipeline
    sdb._redis.pipeline = lambda: pipes.append(real()) or pipes[-1]
    _resolve(sdb)
    ops = [op for p in pipes for op in p.ops]
    wk = 1_700_000_000 // 604800
    key = "cohort_pool:large_cap:ppo_cross_up"                    # ETHUSD belongs to the large-cap class
    assert ("hincrby", (key, f"ETHUSD|w|{wk}", 1)) in ops
    assert ("expire", (key, (60 + 14) * 86400)) in ops
    assert not any(op[0] == "hincrby" and str(op[1][0]).startswith("alert_stats_co:") for op in ops)
    pipes.clear()
    _pool_cfg(monkeypatch, days=0)
    sdb2 = _make_store(monkeypatch, [])
    real2 = sdb2._redis.pipeline
    sdb2._redis.pipeline = lambda: pipes.append(real2()) or pipes[-1]
    _resolve(sdb2)
    assert not any(str(op[1][0]).startswith("cohort_pool:") for p in pipes for op in p.ops if op[0] != "get")   # off = no writes


def test_pair_class_prior_leaves_the_asking_pair_out_and_ignores_old_weeks(monkeypatch):
    _pool_cfg(monkeypatch)
    sdb, now = _mini_store(), int(time.time())
    _pool_write(sdb, "ETHUSD", "vwap_buy", 3, 0, now)             # the asking pair itself
    _pool_write(sdb, "BTCUSD", "vwap_buy", 2, 5, now)             # same class, this week
    _pool_write(sdb, "SOLUSD", "vwap_buy", 0, 0, now)
    _pool_write(sdb, "BNBUSD", "vwap_buy", 50, 0, now - 20 * 604800)   # same class but far outside the window
    _pool_write(sdb, "PIPPINUSD", "vwap_buy", 9, 0, now)          # a different class: its own pool
    prior = asyncio.run(sdb.batch_get_cohort_priors("ETHUSD", ["vwap_buy", "ppo_sell"]))
    assert prior["vwap_buy"] == (2 / 7, 7) and prior["ppo_sell"] == (None, 0)     # ETH's 3 wins are not its own prior
    assert asyncio.run(sdb.batch_get_cohort_priors("BTCUSD", ["vwap_buy"]))["vwap_buy"] == (1.0, 3)   # leave-one-out, the other way
    assert asyncio.run(sdb.batch_get_cohort_priors("LABUSD", ["vwap_buy"]))["vwap_buy"] == (1.0, 9)    # low-cap pool
    assert asyncio.run(sdb.batch_get_cohort_priors("SUIUSD", ["vwap_buy"]))["vwap_buy"] == (None, 0)   # mid-cap pool is empty
    assert asyncio.run(sdb.batch_get_cohort_priors("ETHUSD", [])) == {}
    edge = _mini_store()                                            # window = 60 days = 9 weeks: week 9 back is in, week 10 back is out
    _pool_write(edge, "BTCUSD", "k", 4, 0, now - 9 * 604800)
    _pool_write(edge, "SOLUSD", "k", 0, 8, now - 10 * 604800)
    assert asyncio.run(edge.batch_get_cohort_priors("ETHUSD", ["k"]))["k"] == (1.0, 4)
    _pool_cfg(monkeypatch, days=0)
    assert asyncio.run(sdb.batch_get_cohort_priors("ETHUSD", ["vwap_buy"]))["vwap_buy"] == (None, 0)   # off
    _pool_cfg(monkeypatch)
    sdb.degraded = True
    assert asyncio.run(sdb.batch_get_cohort_priors("ETHUSD", ["vwap_buy"]))["vwap_buy"] == (None, 0)
    sdb.degraded = False

    def boom(*a, **k):
        raise RuntimeError("redis down")
    sdb._redis.pipeline = boom
    assert asyncio.run(sdb.batch_get_cohort_priors("ETHUSD", ["vwap_buy"]))["vwap_buy"] == (None, 0)   # a failed read never raises


def test_pair_class_pool_stays_bounded_and_outside_the_totals_reseed(monkeypatch):
    _pool_cfg(monkeypatch, days=60)
    sdb, now = _mini_store(), int(time.time())
    wk = now // 604800
    key = "cohort_pool:large_cap:vwap_buy"
    sdb._redis.d[key] = {f"ETHUSD|w|{wk - 10}": "4", f"ETHUSD|l|{wk - 10}": "2", f"BTCUSD|w|{wk - 10}": "7"}   # 60 days = 9 weeks
    _pool_write(sdb, "ETHUSD", "vwap_buy", 1, 0, now)
    h = sdb._redis.d[key]
    assert f"ETHUSD|w|{wk - 10}" not in h and f"ETHUSD|l|{wk - 10}" not in h    # this pair's week that just left the window is dropped
    assert h[f"BTCUSD|w|{wk - 10}"] == "7" and h[f"ETHUSD|w|{wk}"] == "1"        # another pair's field is not touched here
    assert sdb._redis.ttl[key] == 74 * 86400
    assert not state.RedisKeyPrefix.COHORT_POOL.startswith(state.RedisKeyPrefix.ALERT_STATS)
    assert not any(k.startswith(state.RedisKeyPrefix.ALERT_STATS) for k in sdb._redis.d)


def test_win_rate_filter_helpers_fetch_the_class_prior_and_hand_it_to_the_verdict(monkeypatch):
    calls = []

    class _Sdb:
        async def batch_get_cohort_priors(self, pair, keys, timeout=3.0):
            calls.append((pair, list(keys)))
            return {"vwap_buy": (0.14, 100)}

    for k, v in dict(WIN_RATE_PRIOR_STRENGTH=10.0, WIN_RATE_PRIOR_MIN_POOLED_N=50, COHORT_POOL_WINDOW_DAYS=60,
                     WIN_RATE_FILTER_MIN_PROB=0.20).items():
        monkeypatch.setattr(cfg, k, v, raising=False)
    got = asyncio.run(A._fetch_cohort_priors(_Sdb(), "LABUSD", ["vwap_buy", "ppo_sell"]))
    assert got == {"vwap_buy": (0.14, 100)} and calls == [("LABUSD", ["vwap_buy", "ppo_sell"])]
    curve = {"vwap_buy": {"buckets": [{"n": 100, "observed": 0.56}]}}          # the key wins 56% overall
    blocked = A._pair_key_verdict("vwap_buy", "LABUSD", 0.40, 20, 0.3933, curve, got)
    assert blocked is not None and "14% on other low_cap pairs" in blocked[1]     # LABUSD is a low-cap pair
    assert A._pair_key_verdict("vwap_buy", "LABUSD", 0.40, 20, 0.3933, curve, {}) is None   # no class evidence: curve only
    assert A._pair_key_verdict("ppo_sell", "LABUSD", 0.40, 20, 0.3933, curve, got) is None  # another key: its own (empty) prior
    assert A._pair_key_verdict("vwap_buy", "LABUSD", 0.25, 20, 0.3933, curve, {}) is None     # 5/20 rescued by the key's own curve (56%)...
    assert A._pair_key_verdict("ppo_sell", "LABUSD", 0.25, 20, 0.3933, curve, {}) is not None  # ...but not for a key with no curve
    assert A._pair_key_verdict("vwap_buy", "BTCUSD", 0.40, 20, 0.3933, curve, got)[1].count("other large_cap pairs") == 1
    calls.clear()
    monkeypatch.setattr(cfg, "COHORT_POOL_WINDOW_DAYS", 0, raising=False)
    assert asyncio.run(A._fetch_cohort_priors(_Sdb(), "LABUSD", ["vwap_buy"])) == {} and not calls     # pool off: no read
    monkeypatch.setattr(cfg, "COHORT_POOL_WINDOW_DAYS", 60, raising=False)
    monkeypatch.setattr(cfg, "WIN_RATE_PRIOR_STRENGTH", 0.0, raising=False)
    assert asyncio.run(A._fetch_cohort_priors(_Sdb(), "LABUSD", ["vwap_buy"])) == {} and not calls     # prior off: no read

# ======================================================================
# 15m candle-spike guard: helper, WATCH side-veto, Elliott setups/events,
# Elliott reversal heads-up
# ======================================================================

def _spike_pd(closes, ts_end=T_OPEN):
    """Closed 15m candles ending at ts_end, one bar per close (flat OHLC)."""
    c = np.array(closes, dtype=float)
    n = len(c)
    ts = np.array([ts_end - (n - 1 - k) * 900 for k in range(n)], dtype=np.int64)
    return PriceData(ts=ts, open=c.copy(), high=c.copy(), low=c.copy(),
                     close=c, volume=np.ones(n))


def _spike_cfg(monkeypatch, on=True):
    monkeypatch.setattr(cfg, "ENABLE_CANDLE_SPIKE_GUARD", on, raising=False)
    monkeypatch.setattr(cfg, "CANDLE_SPIKE_GUARD_PCT", 3.0, raising=False)


def test_candle_spike_guard_helper_is_directional(monkeypatch):
    _spike_cfg(monkeypatch)
    up = _spike_pd([100.0, 103.5])                       # +3.5%
    assert candle_spike_veto("X", up, 1, "buy")[0] is True
    assert candle_spike_veto("X", up, 1, "sell")[0] is False
    down = _spike_pd([100.0, 96.4])                      # -3.6%
    assert candle_spike_veto("X", down, 1, "sell")[0] is True
    assert candle_spike_veto("X", down, 1, "buy")[0] is False
    assert candle_spike_veto("X", _spike_pd([100.0, 103.0]), 1, "buy")[0] is False   # exactly +3% passes
    assert candle_spike_veto("X", _spike_pd([100.0]), 0, "buy") == (False, None)     # unmeasurable: fail open
    assert candle_spike_pct(_spike_pd([100.0, 0.0, 101.0]), 2) is None               # bad previous close
    _spike_cfg(monkeypatch, on=False)
    assert candle_spike_veto("X", up, 1, "buy") == (False, None)                     # switch off


def test_pullback_watch_spike_invalidates_only_that_side(monkeypatch):
    _one_trade_cfg(monkeypatch)
    _spike_cfg(monkeypatch)
    taken = []

    async def claim(*a, **k):
        taken.append(a)
        return True

    def gr(closes):
        return NS(pair_name="SKYAIUSD", ts_curr=T_OPEN, close_curr=float(closes[-1]),
                  data_15m=_spike_pd(closes), i15=len(closes) - 1)

    # -5% candle: the SELL WATCH is invalid — nothing queued, claimed or logged
    A._PULLBACK_WATCH_QUEUE.clear()
    sdb = _mini_store(); sdb.claim_recent_alert = claim
    down = gr([0.0379, 0.0360])
    assert asyncio.run(A.send_pullback_watch(_watch_ctx(), down, sdb, None, LOG)) == 0
    assert not taken and not A._PULLBACK_WATCH_QUEUE and _candidates(sdb, "SKYAIUSD") == []
    # same candle, BUY side: a fall does not veto buys → still queued
    A._PULLBACK_WATCH_QUEUE.clear()
    sdb = _mini_store(); sdb.claim_recent_alert = claim
    assert asyncio.run(A.send_pullback_watch(
        _watch_ctx(trig=0.0363, inv=0.0353, side="buy"), down, sdb, None, LOG)) == 1
    A._PULLBACK_WATCH_QUEUE.clear()
    # +3.5% candle: the BUY WATCH is invalid, the SELL side is untouched
    sdb = _mini_store(); sdb.claim_recent_alert = claim
    up = gr([0.0379, 0.03923])
    assert asyncio.run(A.send_pullback_watch(
        _watch_ctx(trig=0.0396, inv=0.0385, side="buy"), up, sdb, None, LOG)) == 0
    assert not A._PULLBACK_WATCH_QUEUE and _candidates(sdb, "SKYAIUSD") == []
    A._PULLBACK_WATCH_QUEUE.clear()
    sdb = _mini_store(); sdb.claim_recent_alert = claim
    assert asyncio.run(A.send_pullback_watch(
        _watch_ctx(trig=0.0389, inv=0.0399), up, sdb, None, LOG)) == 1
    A._PULLBACK_WATCH_QUEUE.clear()


def test_elliott_spike_filter_drops_setups_and_events_per_direction(monkeypatch):
    _spike_cfg(monkeypatch)
    pd = _spike_pd([100.0, 96.0])                        # -4%: SELL invalid, BUY fine
    cache = {"XAUTUSD": (pd, None, None)}
    idx = {"XAUTUSD": 1}
    all_c = [("XAUTUSD", _wave("XAUTUSD", "sell"), True),
             ("XAUTUSD", _wave("XAUTUSD", "buy"), False)]
    events = [("XAUTUSD", NS(direction="sell")), ("XAUTUSD", NS(direction="buy"))]
    kept_c, kept_ev = EA._spike_guard_filter(all_c, events, cache, idx, LOG)
    assert [s.direction for _, s, _ in kept_c] == ["buy"]
    assert [e.direction for _, e in kept_ev] == ["buy"]
    # missing candle data fails open
    kc2, ke2 = EA._spike_guard_filter(all_c, events, {}, idx, LOG)
    assert len(kc2) == 2 and len(ke2) == 2
    # switch off: the very same lists come back (identity, never WaveSetup.__eq__)
    _spike_cfg(monkeypatch, on=False)
    kc, ke = EA._spike_guard_filter(all_c, events, cache, idx, LOG)
    assert kc is all_c and ke is events


def test_elliott_reversal_headsup_respects_spike_guard(monkeypatch):
    _one_trade_cfg(monkeypatch)
    _spike_cfg(monkeypatch)
    monkeypatch.setattr(cfg, "HEADSUP_ICHIMOKU_FILTER", "off", raising=False)
    monkeypatch.setattr(cfg, "ELLIOTT_WAVE_MIN_SCORE", 80.0, raising=False)
    monkeypatch.setattr(cfg, "ELLIOTT_WAVE_MAX_ENTRY_DISTANCE_ATR", 1.5, raising=False)
    monkeypatch.setattr(cfg, "ELLIOTT_WAVE_MIN_RR", 1.5, raising=False)
    calls = []

    async def cap(*a, **k):
        calls.append((a[1], a[2]))                       # (pair, side)
        return True

    monkeypatch.setattr(EA, "queue_stage_reversal_trigger", cap)
    s = WaveSetup(
        family="abc", direction="sell", status="rejected", reason="legacy_gate:trend",
        score=93.0, components={}, labels={}, event_id="ev-abc", structure_id="st-abc",
        signal_idx=1, signal_ts=T_OPEN, entry_price=3833.9, trigger_level=3841.15,
        entry_distance_atr=1.36, invalidation=3862.83, stop=3851.49, targets=(3803.98, 3775.44),
        rr=1.7, atr=10.0, age_bars=0, htf_bias=1,
        detail={"structure": ComponentScore("structure", 25, 25, "", {})}, features={}, pair="XAUTUSD")
    params = EA.params_from_cfg()
    spike = _spike_pd([100.0, 96.0])                     # -4%: SELL heads-up invalid
    asyncio.run(EA._reversal_headsups(
        [("XAUTUSD", s, True)], {"XAUTUSD": (spike, None, None)}, params, _mini_store(), LOG))
    assert calls == []
    calm = _spike_pd([100.0, 99.0])                      # -1%: allowed
    asyncio.run(EA._reversal_headsups(
        [("XAUTUSD", s, True)], {"XAUTUSD": (calm, None, None)}, params, _mini_store(), LOG))
    assert calls == [("XAUTUSD", "sell")]

# ======================================================================
# PPO ±0.11 level cross edge semantics
# ======================================================================
def test_ppo_level_cross_edge_semantics():
    """Boundary semantics of the PPO_CROSS_LEVEL (±0.11) alerts:
    - `prev` exactly at the level counts as 'below' (allows firing).
    - `curr` exactly at the level does NOT fire (strict > / <).
    """
    lvl = Constants.PPO_CROSS_LEVEL
    
    # Fetch the raw definitions
    ppo_up_def = next(d for d in A.ALERT_DEFINITIONS if d.key == "ppo_up")
    ppo_down_def = next(d for d in A.ALERT_DEFINITIONS if d.key == "ppo_down")
    
    # Base context that passes all non-PPO gates
    base_ctx = {
        "buy_common_wick": True,
        "sell_common_wick": True,
        "ppo_gate_curr": 0.0,  # well within PPO_RSI_GUARD limits
    }
    ppo_sig = {"prev": 0.0, "curr": 0.0}
    rsi = {"prev": 50.0, "curr": 50.0}
    
    # --- BUY side (ppo_up) ---
    # 1. Normal cross: fires
    ppo = {"prev": 0.10, "curr": 0.12}
    assert ppo_up_def.check_fn(base_ctx, ppo, ppo_sig, rsi) is True
    
    # 2. prev exactly at level: fires (prev <= lvl is True)
    ppo = {"prev": lvl, "curr": 0.12}
    assert ppo_up_def.check_fn(base_ctx, ppo, ppo_sig, rsi) is True
    
    # 3. curr exactly at level: does NOT fire (curr > lvl is False)
    ppo = {"prev": 0.10, "curr": lvl}
    assert ppo_up_def.check_fn(base_ctx, ppo, ppo_sig, rsi) is False
    
    # 4. Both exactly at level: does NOT fire
    ppo = {"prev": lvl, "curr": lvl}
    assert ppo_up_def.check_fn(base_ctx, ppo, ppo_sig, rsi) is False

    # --- SELL side (ppo_down) ---
    # 1. Normal cross: fires
    ppo = {"prev": -0.10, "curr": -0.12}
    assert ppo_down_def.check_fn(base_ctx, ppo, ppo_sig, rsi) is True
    
    # 2. prev exactly at -level: fires (prev >= -lvl is True)
    ppo = {"prev": -lvl, "curr": -0.12}
    assert ppo_down_def.check_fn(base_ctx, ppo, ppo_sig, rsi) is True
    
    # 3. curr exactly at -level: does NOT fire (curr < -lvl is False)
    ppo = {"prev": -0.10, "curr": -lvl}
    assert ppo_down_def.check_fn(base_ctx, ppo, ppo_sig, rsi) is False
    
    # 4. Both exactly at -level: does NOT fire
    ppo = {"prev": -lvl, "curr": -lvl}
    assert ppo_down_def.check_fn(base_ctx, ppo, ppo_sig, rsi) is False





# ── MTF S/R zones (Pineify "Auto Multi-Timeframe S/R", 15m / 1H / 4H) ─────

def _mtf_zone(bot, top, res, tags=("1H",), touches=1):
    return mtf_sr.Zone(f"1H:{int(bot)}:{'R' if res else 'S'}", float(top), float(bot), res, born_ts=0,
                       touches=touches, tags=tags)

def _mtf_events(closes, zone, lows=None, highs=None, params=None, marks=None):
    c = np.array(closes, float)
    o = np.r_[c[0], c[:-1]]
    l = np.array(lows if lows is not None else c - 0.1, float)
    h = np.array(highs if highs is not None else c + 0.1, float)
    ts = np.arange(len(c), dtype=np.int64) * 900 + 900
    hits = mtf_sr.events(o, c, h, l, ts, np.full(len(c), 1.0), len(c) - 1, [zone], params or mtf_sr.Params(),
                         buy=True, sell=True, marks={} if marks is None else marks)
    return [(x.mode, x.side) for x in hits]

def test_mtf_sr_events_scan_every_zone_not_just_the_drawn_selection():
    params = mtf_sr.Params()
    a = _mtf_zone(99.0, 101.0, True)                                        # mid 100.0
    b = mtf_sr.Zone("1H:2:R", 101.8, 99.8, True, born_ts=0, tags=("1H",))    # mid 100.8
    c = np.array([95.0, 96.0, 103.0])
    ts = np.arange(3, dtype=np.int64) * 900 + 900
    # drawn() at prev close 96 keeps only the nearer zone (0.8 < 1.1 x ATR gap)
    assert [z.zid for z in mtf_sr.drawn([a, b], 96.0, 1.0, params)] == [a.zid]
    o = np.r_[c[0], c[:-1]]
    hits = mtf_sr.events(o, c, c + 0.1, c - 0.1, ts, np.ones(3), 2, [a, b], params,
                         buy=True, sell=True, marks={})
    assert {(x.mode, x.side, x.zid) for x in hits} == {
        ("breakout", "buy", a.zid), ("breakout", "buy", b.zid)}


def test_mtf_sr_events_fire_beyond_the_per_side_display_cap():
    params = mtf_sr.Params()                                                # per_side = 3
    zones = [mtf_sr.Zone(f"1H:{k}:R", 101.0 + 10 * k, 99.0 + 10 * k, True, born_ts=0, tags=("1H",))
             for k in range(4)]                                             # mids 100/110/120/130
    c = np.array([95.0, 96.0, 135.0])
    ts = np.arange(3, dtype=np.int64) * 900 + 900
    assert len(mtf_sr.drawn(zones, 96.0, 1.0, params)) == 3                 # display keeps nearest 3
    o = np.r_[c[0], c[:-1]]
    hits = mtf_sr.events(o, c, c + 0.1, c - 0.1, ts, np.ones(3), 2, zones, params,
                         buy=True, sell=True, marks={})
    assert len(hits) == 4 and all(x.mode == "breakout" and x.side == "buy" for x in hits)

def test_mtf_sr_events_never_see_breaks_before_htf_visibility():
    """A 1H pivot confirmed at 11:00 is visible from the 15m candle closing 11:15. A break
    before that must not become a live break: the dip at bar 49 is a BOUNCE, not a RETEST of a
    break that happened before the zone existed."""
    params = mtf_sr.Params()
    n = 60
    conf_ts, vis_ts = 39600, 40500                     # 11:00 confirmed, 11:15 visible
    c = np.full(n, 100.0)
    c[43] = 112.0                                      # early "break" (prev 100 <= bot)
    c[44:48] = 110.5                                   # back inside, never below bot
    c[48:] = 112.0                                     # real flip cross at 48
    l = c - 0.1
    l[49] = 110.0                                      # retest-shaped dip on candle 49
    h = c + 0.1
    ts = np.arange(n, dtype=np.int64) * 900
    piv = [mtf_sr.Pivot(conf_ts, 0, "1H", True, 110.0, 4.0)]   # zone 109..111
    before, after = mtf_sr.replay(piv, h, l, c, ts, 49, params)
    z = after[0]
    assert z.born_ts == vis_ts                         # born at visibility, not confirmation
    assert mtf_sr._first_index(ts, z.born_ts) == 44    # scan starts at the ingesting candle
    assert not z.res and z.flipped                     # flipped at 48, after visibility
    o = np.r_[c[0], c[:-1]]
    hits = mtf_sr.events(o, c, h, l, ts, np.ones(n), 49, before, params,
                         buy=True, sell=True, marks={})
    assert [(x.mode, x.side) for x in hits] == [("bounce", "buy")]
    assert all(x.break_ts >= vis_ts for x in hits if x.mode == "retest")


@pytest.mark.parametrize("tf,lag", [("15m", 0), ("1H", 900), ("4H", 900)])
def test_mtf_sr_zone_born_ts_is_visibility_not_confirmation(tf, lag):
    n = 80
    c = np.full(n, 100.0)
    h, l = c + 0.5, c - 0.5
    ts = np.arange(n, dtype=np.int64) * 900
    conf = 43200                                       # 12:00, aligned for 1H and 4H
    piv = [mtf_sr.Pivot(conf, 0, tf, True, 110.0, 4.0)]
    _, after = mtf_sr.replay(piv, h, l, c, ts, 79, mtf_sr.Params())
    assert after[0].born_ts == conf + lag

def test_mtf_sr_pivot_appears_only_after_eight_closed_right_candles():
    h = np.full(40, 100.0)
    h[20] = 110.0
    l = np.full(40, 99.0)
    c = np.full(40, 99.5)
    ts = np.arange(40, dtype=np.int64) * 3600
    seen = lambda n: [v for v in mtf_sr.pivots(h[:n], l[:n], c[:n], ts[:n], "1H", mtf_sr.Params())
                      if v.level == 110.0]
    assert seen(28) == []                                        # only seven candles after it
    (v,) = seen(29)
    assert v.res and v.origin_ts == 20 * 3600 and v.conf_ts == 29 * 3600
    atr = mtf_sr.atr_rma(h, l, c, 14)
    assert v.atr == pytest.approx(atr[28])
    # Pine ta.atr: simple average of the first 14 true ranges, then Wilder smoothing.
    assert atr[13] == pytest.approx(1.0) and np.isnan(atr[12])
    assert atr[20] == pytest.approx((1.0 * 13 + 11.0) / 14)

def test_mtf_sr_zone_width_touch_weighted_merge_includes_cross_role():
    params = mtf_sr.Params()
    zones = []
    add = lambda level, res, tf="1H", conf=100: mtf_sr._upsert(
        zones, mtf_sr.Pivot(conf, conf, tf, res, level, 4.0), 0, params)
    add(100.0, True)
    assert (zones[0].bot, zones[0].top) == (99.0, 101.0)         # +/- 0.25 x ATR
    add(106.0, True, "4H")                                       # 6.0 = 1.5 x ATR: still merges
    assert len(zones) == 1 and zones[0].mid == 103.0 and zones[0].touches == 2
    assert zones[0].tags == ("1H", "4H")
    add(103.0, False)                                            # Pine: a pivot low merges into the
    assert len(zones) == 1 and zones[0].res                      # first zone too; role stays resistance
    assert zones[0].mid == 103.0 and zones[0].touches == 3
    for k in range(40):
        add(1000.0 + 50 * k, True, conf=200 + k)
    assert len(zones) == params.per_side * 8


def test_mtf_sr_breakout_is_one_candle_unless_the_timeframe_allows_two():
    r = _mtf_zone(99, 101, True)
    assert _mtf_events([95, 96, 101.5], r) == [("breakout", "buy")]
    assert _mtf_events([95, 99.0, 101.5], r) == [("breakout", "buy")]     # previous close on the edge
    assert _mtf_events([95, 99.5, 101.5], r) == []                        # crept through
    assert _mtf_events([95, 96, 101.0], r) == []                          # close on the far edge
    two = mtf_sr.Params(one_candle_1h=False)
    assert _mtf_events([95, 100, 101.5], r, params=two) == [("breakout", "buy")]
    assert _mtf_events([95, 100, 100, 101.5], r, params=two) == []        # three candles
    for tags in (("15m",), ("15m", "1H"), ("1H", "4H")):                  # 15m strict; 4H still strict
        assert _mtf_events([95, 100, 101.5], _mtf_zone(99, 101, True, tags=tags), params=two) == []
    assert _mtf_events([105, 104, 98.5], _mtf_zone(99, 101, False)) == [("breakout", "sell")]


def test_mtf_sr_retest_once_per_break_and_bounce_needs_rearm():
    s = _mtf_zone(99, 101, False)                                         # already flipped to support
    closes, lows = [95, 102, 103, 102], [95, 101.5, 102.5, 100.9]
    assert _mtf_events(closes, s, lows) == [("retest", "buy")]
    done = {f"{s.zid}|buy": [0, 1800, 99.0, 101.0]}                                    # that break was retested
    assert _mtf_events(closes, s, lows, marks=done) == [("bounce", "buy")]
    # an alert on the previous candle, price never 0.5 ATR away since: silent
    # the zone was renamed since (its founding pivot left the history): still the same break
    assert _mtf_events(closes, s, lows, marks={"1H:1:R|buy": done[f"{s.zid}|buy"]}) == [("bounce", "buy")]
    near = {f"{s.zid}|buy": [2700, 1800, 99.0, 101.0]}
    assert _mtf_events([95, 102, 101.2, 101.2], s, [95, 101.5, 100.9, 100.9], marks=near) == []
    assert _mtf_events([95, 102, 101.2, 101.6, 101.2], s, [95, 101.5, 100.9, 101.2, 100.9],
                       marks=near) == [("bounce", "buy")]
    assert _mtf_events(closes, s, lows, marks=None) != []
    c = np.array(closes, float)
    o = np.r_[c[0], c[:-1]]
    ts = np.arange(len(c), dtype=np.int64) * 900 + 900
    assert mtf_sr.events(o, c, c + 0.1, np.array(lows, float), ts, np.ones(4), 3, [s], mtf_sr.Params(),
                         buy=True, sell=True, marks=None) == []           # unreadable marks

def test_mtf_sr_close_guard_uses_the_far_edge_of_this_and_previous_candle():
    s = _mtf_zone(99, 101, False)
    base = ([105, 104, 103, 102], [105, 104, 103, 100.0])
    assert _mtf_events(base[0], s, base[1]) == [("bounce", "buy")]        # wick below the edge is fine
    assert _mtf_events([105, 104, 103, 102], s, [105, 104, 103, 97.0]) == [("bounce", "buy")]
    assert _mtf_events([105, 104, 99.0, 102], s, [105, 104, 99.0, 99.0]) == [("bounce", "buy")]
    assert _mtf_events([105, 104, 98.9, 102], s, [105, 104, 98.9, 99.0]) == []
    r = _mtf_zone(99, 101, True)
    assert _mtf_events([95, 96, 97, 98], r, highs=[95, 96, 97, 100]) == [("bounce", "sell")]
    assert _mtf_events([95, 96, 101.1, 98], r, highs=[95, 96, 101.2, 100]) == []


def test_mtf_sr_replay_ignores_the_forming_candle_and_flips_on_closes():
    params = mtf_sr.Params()
    n = 60
    c = np.full(n, 100.0)
    c[30:] = 112.0
    h, l = c + 0.5, c - 0.5
    ts = np.arange(n, dtype=np.int64) * 900
    piv = [mtf_sr.Pivot(10 * 900, 900, "1H", True, 110.0, 4.0)]
    before, after = mtf_sr.replay(piv, h, l, c, ts, 30, params)
    assert before[0].res and not after[0].res and after[0].flipped
    h2, l2, c2 = h.copy(), l.copy(), c.copy()
    c2[31:], h2[31:], l2[31:] = 50.0, 51.0, 49.0                         # candles after i
    b2, a2 = mtf_sr.replay(piv, h2, l2, c2, ts, 30, params)
    assert (b2, a2) == (before, after)
    # a chart-TF pivot confirmed at this candle's close is on this candle's zone list, as in the script
    late = [mtf_sr.Pivot(31 * 900, 900, "15m", True, 130.0, 4.0)]
    before, after = mtf_sr.replay(late, h, l, c, ts, 30, params)
    assert len(before) == 1 and len(after) == 1
    # an HTF pivot confirmed at this close arrives on the NEXT 15m candle, as on a live chart
    late_1h = [mtf_sr.Pivot(31 * 900, 900, "1H", True, 130.0, 4.0)]
    before, after = mtf_sr.replay(late_1h, h, l, c, ts, 30, params)
    assert before == [] and after == []
    before, after = mtf_sr.replay(late_1h, h, l, c, ts, 31, params)
    assert len(before) == 1 and len(after) == 1
    # a 1H pivot confirmed at the previous close is there "after" this candle, not "before"
    due_1h = [mtf_sr.Pivot(30 * 900, 900, "1H", True, 130.0, 4.0)]
    before, after = mtf_sr.replay(due_1h, h, l, c, ts, 30, params)
    assert len(before) == 1 and len(after) == 1

def test_mtf_sr_drawn_is_nearest_three_per_side_spaced():
    zones = [_mtf_zone(100 + 10 * k, 101 + 10 * k, True) for k in range(5)]
    zones.append(_mtf_zone(100.2, 101.2, True))                          # inside the minimum gap
    got = mtf_sr.drawn(zones, 90.0, 1.0, mtf_sr.Params())
    assert [z.bot for z in got] == [100.0, 110.0, 120.0]


def test_mtf_sr_cache_payload_round_trip_and_rejects_other_schema():
    piv = [mtf_sr.Pivot(7200, 3600, "4H", False, 1.25, 0.5)]
    assert mtf_sr.pivots_from_json(mtf_sr.pivots_to_json(piv), "4H") == piv
    with pytest.raises(ValueError):
        mtf_sr.pivots_from_json('{"v": 0, "p": []}', "4H")
    with pytest.raises(ValueError):
        mtf_sr.pivots_from_json('{"v": 1, "p": [[1, 1, 1, NaN, 1.0]]}', "4H")


def _mtf_block_setup(monkeypatch, close):
    """One 1H resistance 109..111 (ATR 4) and a flat 15m series ending at `close`."""
    monkeypatch.setattr(cfg, "ENABLE_MTF_SR_ZONE_BLOCK", True)
    monkeypatch.setattr(cfg, "ENABLE_MTF_SR_TF_1H", True)
    monkeypatch.setattr(cfg, "ENABLE_MTF_SR_TF_4H", False)
    monkeypatch.setattr(cfg, "ENABLE_MTF_SR_TF_15M", False)
    monkeypatch.setattr(cfg, "MTF_SR_BLOCK_ATR", 0.25)
    c = np.full(60, 100.0)
    c[-1] = close
    data = NS(open=c, high=c + 0.5, low=c - 0.5, close=c, ts=np.arange(60, dtype=np.int64) * 900)
    mtf_sr.HTF_PIVOTS.clear()
    A.MTF_SR_STATE.clear()
    mtf_sr.HTF_PIVOTS["X"] = {"1H": [mtf_sr.Pivot(900, 0, "1H", True, 110.0, 4.0)]}
    return data


def test_mtf_sr_zone_block_inside_or_next_to_an_opposing_zone(monkeypatch):
    for close, blocked in ((100.0, False), (108.9, True), (110.0, True), (111.5, False)):
        data = _mtf_block_setup(monkeypatch, close)
        assert bool(A.zone_block_reason("X", data, 59, "buy")) is blocked, close
        if close < 111.0:
            assert A.zone_block_reason("X", data, 59, "sell") is None
    data = _mtf_block_setup(monkeypatch, 100.0)
    data.high = data.high.copy()
    data.high[-1] = 109.5                                               # wick into it, close far below
    assert "high" in A.zone_block_reason("X", data, 59, "buy")
    data = _mtf_block_setup(monkeypatch, 110.0)
    monkeypatch.setattr(cfg, "ENABLE_MTF_SR_TF_4H", True)                # 4H pivots missing
    assert A.zone_block_reason("X", data, 59, "buy") is None
    monkeypatch.setattr(cfg, "ENABLE_MTF_SR_ZONE_BLOCK", False)
    assert A.zone_block_reason("X", data, 59, "buy") is None
    mtf_sr.HTF_PIVOTS.clear()
    A.MTF_SR_STATE.clear()


def test_mtf_sr_zone_block_drops_elliott_setups_of_that_side(monkeypatch):
    data = _mtf_block_setup(monkeypatch, 110.0)
    setups = [("X", NS(direction="buy"), True), ("X", NS(direction="sell"), False)]
    events = [("X", NS(direction="buy"))]
    kept, ev = EA._zone_block_filter(setups, events, {"X": (data, None, None)}, {"X": 59}, LOG)
    assert [s.direction for _, s, _p in kept] == ["sell"] and ev == []
    mtf_sr.HTF_PIVOTS.clear()
    A.MTF_SR_STATE.clear()


def test_mtf_sr_event_claim_blocks_a_second_send():
    taken = set()

    class Sdb:
        async def batch_check_recent_alerts(self, pair, names, ts, window_sec=None):
            out = {n: n not in taken for n in names}
            taken.update(names)
            return out

    hit = mtf_sr.Hit("retest", "buy", "1H:1:R", 99.0, 101.0, 1, "1H", True, 2700, 1800)
    alerts = [("t", "x", "mtf_sr_retest_buy"), ("other", "y", "ppo_up")]

    async def run():
        ctx = {"close_curr": 102.0}
        A._mtf_set_hits(ctx, [hit])
        return await A._mtf_claim_events(Sdb(), "X", ctx, list(alerts), 2700), ctx

    (claims, out), _ = asyncio.run(run())
    assert claims == [hit.event_id] and out == alerts
    (claims, out), ctx = asyncio.run(run())
    assert claims == [] and out == [alerts[1]] and not ctx["mtf_sr_retest_buy"]
    ctx = {"close_curr": 102.0, "mtf_sr_marks": {}}
    A._mtf_set_hits(ctx, [hit])
    assert A._mtf_mark_changes("X", ctx, ["ppo_up"]) == []
    (change,) = A._mtf_mark_changes("X", ctx, ["mtf_sr_retest_buy"])
    assert change[0] == "X:MTFSR_MARKS" and mtf_sr.parse_marks(change[1]) == {"1H:1:R|buy": [2700, 1800, hit.lo, hit.hi]}


def test_mtf_sr_filters_need_gaussian_ichimoku_and_cpr_only(monkeypatch):
    monkeypatch.setattr(cfg, "ENABLE_MTF_SR_ALERTS", True)
    snap = {"i15": 5, "cpr_ok": True, "ichimoku_ok_buy": True, "gaussian45_ok_buy": True,
            "ichimoku_ok_sell": False, "gaussian45_ok_sell": True}
    monkeypatch.setitem(LEGACY_COMMON_SNAPSHOT, "X", snap)
    assert mtf_sr_filters_open("X", 5) == (True, False)
    assert mtf_sr_filters_open("X", 6) == (False, False)
    for key in ("cpr_ok", "ichimoku_ok_buy", "gaussian45_ok_buy"):
        monkeypatch.setitem(LEGACY_COMMON_SNAPSHOT, "X", {**snap, key: False})
        assert mtf_sr_filters_open("X", 5)[0] is False, key


def test_mtf_sr_keys_are_registered_and_sr_flip_is_retired():
    keys = {d.key for d in A.ALERT_DEFINITIONS}
    assert alert_registry.MTF_SR_KEYS <= keys
    assert alert_registry.MTF_SR_KEYS <= set(alert_registry.ALERT_KEYS)
    assert alert_registry.is_retired_key("sr_flip_bounce_buy")
    assert alert_registry.is_retired_key("sr_channel_bounce_buy")
    assert not alert_registry.is_retired_key("mtf_sr_bounce_buy")


# ======================================================================
# Traditional daily pivots (deliberate Fib -> Traditional switch)
# Pine "Pivot Points Standard": Type=Traditional, Daily, daily-based values.
# Locks the NEW formula so a future edit cannot silently revert to 0.382/0.618.
# ======================================================================

_PIVOT_DAY = 86400
_PIVOT_Y0 = 1_700_000_000 // _PIVOT_DAY * _PIVOT_DAY      # a UTC midnight = "yesterday 00:00"
_PIVOT_ZERO = {k: 0.0 for k in ("P", "R1", "R2", "R3", "S1", "S2", "S3")}


def _pivot_cfg(monkeypatch):
    """Pin the two config values the pivot day-gate reads (no config-default dependence)."""
    monkeypatch.setattr(cfg, "MIN_CANDLES_PER_DAY", 94, raising=False)
    monkeypatch.setattr(cfg, "DAILY_RESET_BUFFER_SEC", 300, raising=False)


def _pivot_inputs(h=110.0, l=90.0, c=100.0, include_yesterday=True):
    """Daily bars: yesterday (H/L/C given) + today's FORMING bar with absurd
    extremes that must never leak into the levels. 96 closed 15m candles cover
    yesterday so is_previous_day_complete() passes; ref = today 00:06 UTC."""
    y0 = _PIVOT_Y0
    ts15 = (y0 + np.arange(96) * 900).astype(np.int64)
    prev_ts = y0 if include_yesterday else y0 - _PIVOT_DAY
    ts_d = np.array([prev_ts, y0 + _PIVOT_DAY], dtype=np.int64)
    h_d = np.array([h, 999.0])
    l_d = np.array([l, 1.0])
    c_d = np.array([c, 50.0])
    ref = y0 + _PIVOT_DAY + 360
    return h_d, l_d, c_d, ts_d, ts15, ref


def test_pivot_traditional_matches_pine(monkeypatch):
    # H=110 L=90 C=100 -> P=100. Traditional (NOT Classic: Classic R3 would be 140).
    _pivot_cfg(monkeypatch)
    piv = calculate_pivot_levels_numpy(*_pivot_inputs())
    expected = {"P": 100.0, "R1": 110.0, "S1": 90.0,
                "R2": 120.0, "S2": 80.0, "R3": 130.0, "S3": 70.0}
    assert set(piv) == set(expected)
    for k, v in expected.items():
        assert piv[k] == pytest.approx(v, abs=1e-9), f"{k}: got {piv[k]}, want {v}"


def test_pivot_not_fibonacci(monkeypatch):
    # Regression lock: the old 0.382/0.618/1.0 range multipliers must not return.
    _pivot_cfg(monkeypatch)
    piv = calculate_pivot_levels_numpy(*_pivot_inputs())
    p, rng = 100.0, 20.0
    assert abs(piv["R1"] - (p + 0.382 * rng)) > 1.0     # fib 107.64 vs traditional 110
    assert abs(piv["R2"] - (p + 0.618 * rng)) > 1.0     # fib 112.36 vs traditional 120
    assert abs(piv["R3"] - (p + 1.000 * rng)) > 1.0     # fib 120    vs traditional 130
    assert abs(piv["S1"] - (p - 0.382 * rng)) > 1.0
    assert abs(piv["S2"] - (p - 0.618 * rng)) > 1.0
    assert abs(piv["S3"] - (p - 1.000 * rng)) > 1.0


def test_pivot_day_gate_fails_closed_unchanged(monkeypatch):
    # Guards untouched by the formula switch: no yesterday daily bar -> all zeros
    # (never an older day's fallback); <2 daily bars -> all zeros.
    _pivot_cfg(monkeypatch)
    h_d, l_d, c_d, ts_d, ts15, ref = _pivot_inputs(include_yesterday=False)
    assert calculate_pivot_levels_numpy(h_d, l_d, c_d, ts_d, ts15, ref) == _PIVOT_ZERO
    assert calculate_pivot_levels_numpy(h_d[-1:], l_d[-1:], c_d[-1:], ts_d[-1:], ts15, ref) == _PIVOT_ZERO


def test_pivot_nonpositive_levels_still_zeroed(monkeypatch):
    # Traditional S2/S3 can go negative on a wide-range day; the existing
    # non-positive guard keeps zeroing them (that level's alerts stay off).
    _pivot_cfg(monkeypatch)
    piv = calculate_pivot_levels_numpy(*_pivot_inputs(h=110.0, l=10.0, c=100.0))
    assert piv["S2"] == 0.0 and piv["S3"] == 0.0
    assert piv["P"] > 0.0 and piv["R1"] > 0.0 and piv["S1"] > 0.0


"""Parity tests: mtf_sr vs "Auto Multi-Timeframe S/R Zones [Pineify]" (Pine v6).

The reference here is a bar-by-bar transcription of the script's zone engine as it runs on
HISTORICAL chart bars (what a TradingView reload shows). One behaviour is a deliberate,
documented deviation of the bot (module docstring) and is pinned so it cannot drift:

  1. pre-window seed - pivots confirmed before the 15m window in hand are upserted before
     the first candle and take their role from the first close outside them.

Merging is literal Pine: a pivot merges into the FIRST zone within merge x ATR regardless
of role, and the zone keeps its current role.

Everything else must match, including the HTF security timing on a LIVE chart: the script requests
[ph[1], pl[1], atr[1], time[1]] with gaps_off / lookahead_off and gates ingestion on
ta.change(htfTime), so an HTF pivot confirmed on HTF bar j is ingested on the first chart
candle of HTF bar j+1. The breakout / retest / bounce events, marks and
the opposing-zone block are bot extensions with no Pine counterpart and are out of scope.

Pivot plateau ties (>= left, > right) follow the convention documented in _pivot_indices;
TradingView does not officially specify plateau selection, so it is pinned, not "fixed".
"""
# --------------------------------------------------------------------------- Pine reference
def pine_atr(h, l, c, n):
    """ta.atr = ta.rma(ta.tr(true), n): SMA seed, then Wilder recursion."""
    out = [float("nan")] * len(c)
    tr = [h[0] - l[0]] + [max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1]))
                          for i in range(1, len(c))]
    if len(c) < n:
        return out
    v = sum(tr[:n]) / n
    out[n - 1] = v
    for i in range(n, len(c)):
        v = (v * (n - 1) + tr[i]) / n
        out[i] = v
    return out


def pine_pivots(x, left, right):
    """Confirmed pivot centres, oldest first (documented tie rule: >= left, > right)."""
    return [p for p in range(left, len(x) - right)
            if x[p] >= max(x[p - left:p]) and x[p] > max(x[p + 1:p + right + 1])]


def pine_upsert(zones, level, atr, res, tf, bar, params, same_role):
    """f_upsertZone. same_role=False is the literal script; True is the bot's documented rule."""
    if not (atr == atr and atr > 0):
        return
    half, tol = atr * params.width_atr, atr * params.merge_atr
    for z in zones:
        if same_role and z["res"] != res:
            continue
        mid = (z["top"] + z["bot"]) * 0.5
        if abs(level - mid) <= tol:
            nm = (mid * z["touches"] + level) / (z["touches"] + 1)
            z["top"], z["bot"] = nm + half, nm - half
            z["touches"] += 1
            z["last"] = bar
            if tf not in z["tag"]:
                z["tag"] = z["tag"] + "+" + tf
            break
    else:
        zones.append(dict(top=level + half, bot=level - half, touches=1, res=res,
                          flipped=False, tag=tf, last=bar))
    cap = params.per_side * 8
    while len(zones) > cap:
        zones.pop(0)


class PineSim:
    """The script's per-bar engine with live-chart HTF timing: ingestion -> touches -> flips."""
    def __init__(self, h, l, c, ts, params, same_role=False):
        self.p, self.same_role = params, same_role
        n = len(c)
        self.sched: List[List] = [[] for _ in range(n)]
        a15 = pine_atr(h, l, c, params.atr_len)

        def add(k, level, atr, res, tf):
            if atr == atr and atr > 0:
                self.sched[k].append((level, atr, res, tf))

        if mtf_sr.TF_15M in params.timeframes:
            for res, series in ((True, h), (False, [-v for v in l])):
                for p in pine_pivots(series, params.left, params.right):
                    add(p + params.right, h[p] if res else l[p], a15[p + params.right],
                        res, mtf_sr.TF_15M)
        self.htf: Dict[str, tuple] = {}
        for tf, sec in ((mtf_sr.TF_1H, 3600), (mtf_sr.TF_4H, 14400)):
            if tf not in params.timeframes:
                continue
            H, L, C, T, i = [], [], [], [], 0
            m = sec // mtf_sr.BAR_SEC
            while i + m <= n and ts[i] % sec == 0:
                H.append(max(h[i:i + m])); L.append(min(l[i:i + m]))
                C.append(c[i + m - 1]); T.append(ts[i]); i += m
            self.htf[tf] = (H, L, C, T)
            aH = pine_atr(H, L, C, params.atr_len)
            for res, series in ((True, H), (False, [-v for v in L])):
                for p in pine_pivots(series, params.left, params.right):
                    K = p + params.right
                    if not (aH[K] == aH[K] and aH[K] > 0):
                        continue
                    # live chart, [1] offset + ta.change gate: the first candle of HTF bar K+1.
                    target = T[K] + sec
                    k15 = int(np.searchsorted(ts, target))
                    if k15 < n and ts[k15] == target:
                        add(k15, H[p] if res else L[p], aH[K], res, tf)
        rank = {mtf_sr.TF_15M: 0, mtf_sr.TF_1H: 1, mtf_sr.TF_4H: 2}
        for k in range(n):
            self.sched[k].sort(key=lambda e: (rank[e[3]], not e[2]))
        self.zones: List[dict] = []
        self.c: List[float] = []

    def step(self, k, hh, ll, cc):
        for level, atr, res, tf in self.sched[k]:
            pine_upsert(self.zones, level, atr, res, tf, k, self.p, self.same_role)
        prev = self.c[-1] if self.c else None
        for z in self.zones:
            if hh >= z["bot"] and ll <= z["top"] and k > z["last"] + self.p.right:
                z["touches"] += 1
                z["last"] = k
            if z["res"] and cc > z["top"] and prev is not None and prev <= z["top"]:
                z["res"], z["flipped"] = False, True
            elif (not z["res"]) and cc < z["bot"] and prev is not None and prev >= z["bot"]:
                z["res"], z["flipped"] = True, True
        self.c.append(cc)
        return [dict(z) for z in self.zones]


def pine_drawn(zones, close, atr15, params):
    """f_drawSelectedSide(true) then (false): nearest-first, strict-< gap skip, ties -> oldest."""
    gap = atr15 * mtf_sr.GAP_ATR if (atr15 == atr15 and atr15 > 0) else close * 0.003
    out = []
    for want_res in (True, False):
        cand = [z for z in zones
                if z["res"] == want_res and z["touches"] >= params.min_touches
                and ((z["top"] >= close) if want_res else (z["bot"] <= close))]
        used = [False] * len(cand)
        mids: List[float] = []
        picked: List[dict] = []
        while len(picked) < params.per_side:
            best, bd = -1, 1e20
            for j, z in enumerate(cand):
                if not used[j]:
                    d = abs((z["top"] + z["bot"]) * 0.5 - close)
                    if d < bd:
                        bd, best = d, j
            if best == -1:
                break
            used[best] = True
            z = cand[best]
            mid = (z["top"] + z["bot"]) * 0.5
            if any(abs(mid - m) < gap for m in mids):
                continue
            mids.append(mid)
            picked.append(z)
        out += picked
    return out


# --------------------------------------------------------------------------------- helpers
def make_walk(n=600, seed=7, start=1735689600):
    """Seeded 15m random walk starting on a 4H boundary (2025-01-01 00:00 UTC)."""
    rng = np.random.default_rng(seed)
    ts = start + np.arange(n) * mtf_sr.BAR_SEC
    close = 100 + np.cumsum(rng.normal(0, 0.35, n))
    op = np.r_[close[0], close[:-1]]
    hi = np.maximum(op, close) + rng.uniform(0.02, 0.4, n)
    lo = np.minimum(op, close) - rng.uniform(0.02, 0.4, n)
    return hi, lo, close, ts


def all_pivots(h, l, c, ts, params, sim):
    piv = (mtf_sr.pivots(h, l, c, ts, mtf_sr.TF_15M, params)
           if mtf_sr.TF_15M in params.timeframes else [])
    for tf, (H, L, C, T) in sim.htf.items():
        piv += mtf_sr.pivots(np.array(H), np.array(L), np.array(C), np.array(T), tf, params)
    return piv


def assert_zones_equal(bot, pine, where=""):
    assert len(bot) == len(pine), f"{where}: zone count {len(bot)} != {len(pine)}"
    for a, b in zip(bot, pine):
        assert math.isclose(a.top, b["top"], rel_tol=1e-12, abs_tol=1e-9), f"{where}: top"
        assert math.isclose(a.bot, b["bot"], rel_tol=1e-12, abs_tol=1e-9), f"{where}: bot"
        assert (a.touches, a.res, a.flipped, a.last_touch, a.tag) == (
            b["touches"], b["res"], b["flipped"], b["last"], b["tag"]), f"{where}: fields"


# ----------------------------------------------------------------------------------- tests
def test_atr_rma_matches_pine():
    h, l, c, _ = make_walk(n=300, seed=3)
    got = mtf_sr.atr_rma(h, l, c, 14)
    want = pine_atr(h, l, c, 14)
    for i in range(len(c)):
        if math.isnan(want[i]):
            assert math.isnan(got[i])
        else:
            assert math.isclose(got[i], want[i], rel_tol=1e-12, abs_tol=1e-12)


def test_pivot_plateau_tie_rule_is_pinned():
    # Two equal highs inside the window: the LATER one is the pivot (documented convention).
    x = np.array([1.0, 2.0, 5.0, 3.0, 5.0, 2.0, 1.0])
    assert mtf_sr._pivot_indices(x, 2, 2) == [4]
    assert pine_pivots(x.tolist(), 2, 2) == [4]


def test_chart_pivot_ingested_on_confirming_candle():
    h, l, c, ts = make_walk(n=200, seed=5)
    params = mtf_sr.Params(timeframes=(mtf_sr.TF_15M,))
    piv = mtf_sr.pivots(h, l, c, ts, mtf_sr.TF_15M, params)
    v = piv[0]
    k = int(np.searchsorted(ts, v.conf_ts - mtf_sr.BAR_SEC))
    _, after = mtf_sr.replay(piv, h, l, c, ts, k, params)
    assert any(z.tag == mtf_sr.TF_15M for z in after)
    _, before = mtf_sr.replay(piv, h, l, c, ts, k - 1, params)
    assert not before


def test_htf_pivot_visible_on_first_candle_of_the_next_period():
    """The [ph[1], pl[1], atr[1], time[1]] + ta.change(htfTime) timing on a live chart."""
    h, l, c, ts = make_walk(n=400, seed=7)
    for tf in (mtf_sr.TF_1H, mtf_sr.TF_4H):
        params = mtf_sr.Params(timeframes=(tf,))
        sim = PineSim(h, l, c, ts, params)
        H, L, C, T = sim.htf[tf]
        piv = mtf_sr.pivots(np.array(H), np.array(L), np.array(C), np.array(T), tf, params)
        assert piv, f"no {tf} pivots in fixture"
        v = piv[0]
        conf = int(np.searchsorted(ts, v.conf_ts - mtf_sr.BAR_SEC))
        vis = int(np.searchsorted(ts, v.conf_ts))
        assert vis == conf + 1
        _, at_conf = mtf_sr.replay(piv, h, l, c, ts, conf, params)
        assert not any(z.tag == tf for z in at_conf), f"{tf}: visible too early"
        before, after = mtf_sr.replay(piv, h, l, c, ts, vis, params)
        assert any(z.tag == tf for z in before), f"{tf}: events must see it on its first candle"
        assert any(z.tag == tf for z in after), f"{tf}: missing at visibility candle"


def test_merge_math_weighted_mid_width_reset_and_tag():
    params = mtf_sr.Params()
    zones: List[mtf_sr.Zone] = []
    p1 = mtf_sr.Pivot(conf_ts=1000, origin_ts=0, tf=mtf_sr.TF_15M, res=True, level=100.0, atr=2.0)
    mtf_sr._upsert(zones, p1, 5, params)
    z = zones[0]
    assert (z.top, z.bot, z.touches, z.last_touch) == (100.5, 99.5, 1, 5)
    p2 = mtf_sr.Pivot(conf_ts=2000, origin_ts=0, tf=mtf_sr.TF_1H, res=True, level=101.0, atr=4.0)
    mtf_sr._upsert(zones, p2, 9, params)
    # newMid = (100*1 + 101)/2 = 100.5, half-width reset to 4*0.25 = 1.0
    assert (z.top, z.bot, z.touches, z.last_touch) == (101.5, 99.5, 2, 9)
    assert z.tag == "15m+1H"
    p3 = mtf_sr.Pivot(conf_ts=3000, origin_ts=0, tf=mtf_sr.TF_1H, res=True, level=102.0, atr=2.0)
    mtf_sr._upsert(zones, p3, 12, params)
    # newMid = (100.5*2 + 102)/3 = 101.0; tag not duplicated
    assert (z.top, z.bot, z.touches) == (101.5, 100.5, 3)
    assert z.tag == "15m+1H"

def test_cross_role_merge_matches_pine():
    params = mtf_sr.Params()
    zones: List[mtf_sr.Zone] = []
    mtf_sr._upsert(zones, mtf_sr.Pivot(1000, 0, mtf_sr.TF_15M, True, 100.0, 2.0), 0, params)
    mtf_sr._upsert(zones, mtf_sr.Pivot(2000, 0, mtf_sr.TF_15M, False, 100.5, 2.0), 1, params)
    pine: List[dict] = []
    pine_upsert(pine, 100.0, 2.0, True, "15m", 0, params, same_role=False)
    pine_upsert(pine, 100.5, 2.0, False, "15m", 1, params, same_role=False)
    assert len(zones) == len(pine) == 1, "a support pivot merges into the first zone (Pine)"
    z = zones[0]
    assert z.res is True and z.touches == 2 and z.last_touch == 1
    assert math.isclose(z.mid, (pine[0]["top"] + pine[0]["bot"]) * 0.5, rel_tol=1e-12)
    assert z.tag == pine[0]["tag"]

def test_zone_cap_evicts_oldest_first():
    params = mtf_sr.Params(per_side=1)          # cap = 8 total, not per side
    zones: List[mtf_sr.Zone] = []
    for i in range(10):
        mtf_sr._upsert(zones, mtf_sr.Pivot(i * 1000, i, mtf_sr.TF_15M, True, 100.0 + i * 50, 1.0),
                       i, params)
    assert len(zones) == 8
    assert zones[0].born_ts == 2000             # the two oldest were shifted out


def test_touch_cooldown_and_flip_rules():
    # One 15m resistance pivot, then a flat run, then a cross above / back below.
    left = right = 2
    params = mtf_sr.Params(timeframes=(mtf_sr.TF_15M,), left=left, right=right, atr_len=5)
    hi = [10, 11, 15, 11, 10] + [10.0] * 6 + [14.0, 16.5, 16.0, 12.0, 9.0, 10.0]
    lo = [v - 0.6 for v in hi]
    cl = [v - 0.3 for v in hi]
    ts = 1735689600 + np.arange(len(hi)) * mtf_sr.BAR_SEC
    h, l, c = np.array(hi), np.array(lo), np.array(cl)
    sim = PineSim(h, l, c, ts, params)
    piv = mtf_sr.pivots(h, l, c, ts, mtf_sr.TF_15M, params)
    assert len(piv) >= 1 and piv[0].res
    for k in range(len(hi)):
        want = sim.step(k, h[k], l[k], c[k])
        _, after = mtf_sr.replay(piv, h, l, c, ts, k, params)
        assert_zones_equal(after, want, where=f"bar {k}")
    _, after = mtf_sr.replay(piv, h, l, c, ts, len(hi) - 1, params)
    z = after[0]
    assert z.flipped and z.res, "crossed above (flip to support) then below (flip back)"
    # touches: creation bar 4 (cooldown), bar 10 touch (10 > 4+2), bar 11 no (cooldown),
    # bar 13 touch (13 > 10+2)... verified against the reference above; pin the count:
    assert z.touches == sim.zones[0]["touches"]


def test_pivots_already_known_on_the_first_candle_are_never_used():
    h, l, c, ts = make_walk(n=120, seed=9)
    params = mtf_sr.Params(timeframes=(mtf_sr.TF_1H,))

    def pivot(conf_ts):
        return mtf_sr.Pivot(conf_ts=conf_ts, origin_ts=conf_ts - 28800, tf=mtf_sr.TF_1H,
                            res=True, level=float(c[0]) + 0.05, atr=1.0)

    # visible (one 15m candle after confirmation) before or on the first chart candle
    for conf_ts in (int(ts[0]) - 7200, int(ts[0])):
        assert mtf_sr.replay([pivot(conf_ts)], h, l, c, ts, 50, params)[1] == []
    assert len(mtf_sr.replay([pivot(int(ts[0]) + 900)], h, l, c, ts, 50, params)[1]) == 1


def test_mtf_sr_longer_chart_adds_zones_and_keeps_the_bot_index():
    h, l, c, ts = make_walk(n=600, seed=9)
    o = np.r_[c[0], c[:-1]]
    older = (o[:450], h[:450], l[:450], c[:450], ts[:450])          # overlaps the live candles
    recent = (o[400:], h[400:], l[400:], c[400:], ts[400:])
    bars, off = mtf_sr.chart_window(older, recent, 500)
    assert off == 300 and np.array_equal(bars[4], ts[100:])
    assert mtf_sr.chart_window(None, recent, 500)[1] == 0
    assert mtf_sr.chart_window(older, recent, 100)[1] == 0

    params = mtf_sr.Params(timeframes=(mtf_sr.TF_15M,))
    piv = mtf_sr.pivots(bars[1], bars[2], bars[3], bars[4], mtf_sr.TF_15M, params)
    i = len(bars[4]) - 1
    _, zones = mtf_sr.replay(piv, bars[1], bars[2], bars[3], bars[4], i, params)
    moved = mtf_sr.rebase(zones, off)
    for z, y in zip(zones, moved):
        assert [g[0] for g in y.geometry] == [g[0] - off for g in z.geometry]
        assert mtf_sr._geometry_at(y, i - off) == mtf_sr._geometry_at(z, i)


def test_mtf_sr_htf_history_covers_the_chart():
    assert mtf_sr.htf_limit(mtf_sr.TF_1H, 5000) == 1500
    assert mtf_sr.htf_limit(mtf_sr.TF_4H, 5000) == 1000
    assert mtf_sr.htf_limit(mtf_sr.TF_1H, 20000) == 5250
    assert mtf_sr.htf_limit(mtf_sr.TF_4H, 20000) == 1500


def test_event_snapshot_has_this_candles_pivots_and_touches_but_not_its_flips():
    n = 40
    ts = (np.arange(n) * 900 + 1_735_689_600).astype(np.int64)
    c = np.full(n, 99.0)
    c[30] = 103.0                                  # closes up through both zones on candle 30
    h, l = c + 0.2, c - 0.2
    h[30], l[30] = 103.2, 99.0
    params = mtf_sr.Params(timeframes=(mtf_sr.TF_1H,))

    def pivot(k, level, origin):                   # arrives on candle k
        return mtf_sr.Pivot(int(ts[k]), origin, mtf_sr.TF_1H, True, level, 1.0)

    piv = [pivot(10, 100.0, 1), pivot(30, 100.4, 2), pivot(30, 102.0, 3)]
    before, after = mtf_sr.replay(piv, h, l, c, ts, 30, params)
    assert [(z.mid, z.touches, z.res) for z in before] == [(pytest.approx(100.2), 2, True),
                                                          (pytest.approx(102.0), 1, True)]
    assert [z.res for z in after] == [False, False]

    piv = [pivot(10, 100.0, 1)]
    before, after = mtf_sr.replay(piv, h, l, c, ts, 30, params)
    assert (before[0].touches, before[0].res, after[0].res) == (2, True, False)


def test_mtf_sr_older_candles_that_stop_short_are_not_spliced():
    h, l, c, ts = make_walk(n=600, seed=9)
    older = (c[:300], h[:300], l[:300], c[:300], ts[:300])
    recent = (c[400:], h[400:], l[400:], c[400:], ts[400:])
    assert mtf_sr.chart_window(older, recent, 500)[1] == 0


def test_drawn_selection_matches_pine():
    rng = np.random.default_rng(11)
    params = mtf_sr.Params()
    for trial in range(400):
        close = float(rng.uniform(90, 110))
        atr = float(rng.choice([0.0, rng.uniform(0.1, 2.0)]))
        zs, bz = [], []
        for i in range(int(rng.integers(0, 25))):
            mid = close + float(rng.uniform(-8, 8))
            half = float(rng.uniform(0.05, 1.0))
            res = bool(rng.random() < 0.5)
            t = int(rng.integers(1, 6))
            zs.append(dict(top=mid + half, bot=mid - half, res=res, touches=t,
                           flipped=False, tag="15m", last=0))
            bz.append(mtf_sr.Zone(str(i), mid + half, mid - half, res, 0, touches=t))
        if trial % 7 == 0:      # exact distance ties across the close
            zs += [dict(top=close + 3, bot=close + 2, res=True, touches=1, flipped=False, tag="15m", last=0),
                   dict(top=close - 2, bot=close - 3, res=True, touches=1, flipped=False, tag="1H", last=0)]
            bz += [mtf_sr.Zone("a", close + 3, close + 2, True, 0), mtf_sr.Zone("b", close - 2, close - 3, True, 0)]
        got = mtf_sr.drawn(bz, close, atr, params)
        want = pine_drawn(zs, close, atr, params)
        gk = [(round(z.top, 9), round(z.bot, 9), z.res, z.touches) for z in got]
        wk = [(round(z["top"], 9), round(z["bot"], 9), z["res"], z["touches"]) for z in want]
        assert gk == wk, f"trial {trial}"


@pytest.mark.parametrize("seed,n,tfs,left,right,per_side", [
    (7, 500, (mtf_sr.TF_15M, mtf_sr.TF_1H, mtf_sr.TF_4H), 8, 8, 3),
    (11, 500, (mtf_sr.TF_1H, mtf_sr.TF_4H), 8, 8, 3),
    (23, 400, (mtf_sr.TF_15M, mtf_sr.TF_1H, mtf_sr.TF_4H), 3, 3, 5),
])
def test_replay_matches_pine_reference_bar_by_bar(seed, n, tfs, left, right, per_side):
    h, l, c, ts = make_walk(n=n, seed=seed)
    params = mtf_sr.Params(timeframes=tfs, left=left, right=right, per_side=per_side)
    sim = PineSim(h, l, c, ts, params, same_role=False)   # literal Pine merge
    piv = all_pivots(h, l, c, ts, params, sim)
    for k in range(n):
        want = sim.step(k, h[k], l[k], c[k])
        _, after = mtf_sr.replay(piv, h, l, c, ts, k, params)
        assert_zones_equal(after, want, where=f"seed {seed} bar {k}")




# ======================================================================
# MTF S/R zone heads-up triggers (notification only)
# ======================================================================
def _zone(res, bot=99.0, top=101.0, tf="1H"):
    return mtf_sr.Zone(f"{tf}:1:{'R' if res else 'S'}", top, bot, res, born_ts=0, tags=(tf,))


def _trig(prev, o, c, h, l, zone, *, buy=True, sell=False, strong=True, warmup=100.0):
    closes = np.array([warmup, prev, c], float)
    out = mtf_sr.trigger_hits(
        np.array([warmup, prev, o], float), closes, np.array([warmup, prev, h], float),
        np.array([warmup, prev, l], float), np.array([900, 1800, 2700], np.int64), 2, [zone],
        mtf_sr.Params(), buy=buy, sell=sell, strong_buy=strong, strong_sell=strong)
    return [(x.mode, x.side) for x in out]


def test_mtf_trigger_breakout_needs_close_inside_and_a_strong_candle():
    r = _zone(True)
    assert _trig(98.0, 98.5, 100.0, 100.1, 98.4, r, warmup=98.0) == [("breakout", "buy")]
    assert _trig(98.0, 98.5, 100.0, 100.1, 98.4, r, strong=False, warmup=98.0) == []
    assert _trig(98.0, 98.5, 101.5, 101.6, 98.4, r, warmup=98.0) == []      # closed above the zone
    assert _trig(98.0, 100.5, 100.0, 100.6, 98.4, r, warmup=98.0) == []     # red candle
    assert _trig(102.0, 101.5, 100.0, 101.6, 99.9, _zone(False), buy=False, sell=True,
                 warmup=102.0) == [("breakout", "sell")]


def test_mtf_trigger_retest_needs_a_live_break_else_bounce():
    support = _zone(False)
    # earlier close inside, no break on record: a red candle holding the zone is a bounce
    assert _trig(101.4, 101.2, 100.5, 101.3, 99.5, support, warmup=101.4) == [("bounce", "buy")]
    assert _trig(101.4, 101.2, 100.5, 101.3, 98.9, support, warmup=101.4) == []   # wick under
    # broke up from below (98 -> 102), now a red candle back inside holding the zone
    assert _trig(102.0, 101.2, 100.5, 101.3, 99.5, support, warmup=98.0) == [("retest", "buy")]
    assert _trig(101.4, 101.2, 100.5, 101.3, 99.5, _zone(False, tf="15M"), warmup=101.4) == []


def _pin_trigger(monkeypatch, *, relaxed=True, open_trade=None):
    for k, v in (("ENABLE_MTF_SR_ZONE_TRIGGERS", True), ("ENABLE_MTF_SR_ZONE_TRIGGER_BUY", True),
                 ("ENABLE_MTF_SR_ZONE_TRIGGER_SELL", False), ("DRY_RUN_MODE", False)):
        monkeypatch.setattr(cfg, k, v)
    hit = mtf_sr.Hit("breakout", "buy", "1H:1:R", 99.0, 101.0, 1, "1H", False, 2700, 0)
    monkeypatch.setitem(gates.LEGACY_COMMON_SNAPSHOT, "X", {
        "i15": 0, "ts": 2700, "buy_relaxed": relaxed, "sell_relaxed": False,
        "buy_wick_ratio": 0.1, "sell_wick_ratio": 0.9})
    monkeypatch.setattr(A, "candle_spike_veto", lambda *a: (False, ""))
    monkeypatch.setattr(A, "mtf_sr_zone_state", lambda *a: ([], None, None, None))
    monkeypatch.setattr(A, "detect_reversal_candle_pattern_with_context", lambda *a: (False, False, None, 0))
    monkeypatch.setattr(A, "_mtf_mode_on", lambda mode: True)
    monkeypatch.setattr(mtf_sr, "trigger_hits", lambda *a, **k: [hit] if k["buy"] else [])
    one = np.array([100.0])
    data = NS(ts=np.array([2700], np.int64), open=one, high=one, low=one, close=one)
    calls: Dict[str, list] = {"claims": [], "released": []}

    class Sdb:
        degraded = False
        async def get_active_trade(self, pair): return open_trade
        async def get_metadata(self, key): return calls.get(key)
        async def set_metadata(self, key, value, ttl=None): calls[key] = value
        async def release_recent_alert(self, pair, name): calls["released"].append(name)
        async def claim_recent_alert(self, pair, name, ts, window_sec=None):
            new = name not in calls["claims"]
            if new:
                calls["claims"].append(name)
            return new

    A._MTF_TRIGGER_QUEUE.clear()
    return data, Sdb(), calls


def test_mtf_trigger_dedup_resets_at_midnight_utc(monkeypatch):
    data, sdb, calls = _pin_trigger(monkeypatch)
    midnight = 20_000 * 86400

    def send(candle_open):
        data.ts = np.array([candle_open], np.int64)
        gates.LEGACY_COMMON_SNAPSHOT["X"]["ts"] = candle_open
        return asyncio.run(A.send_mtf_sr_triggers("X", data, sdb, LOG))

    assert send(midnight - 1800) == 1           # closes 23:45 UTC
    assert send(midnight - 1800) == 0           # same day
    assert send(midnight - 900) == 1            # closes 00:00 UTC: new day
    assert send(midnight + 85_500 - 900) == 0   # closes 23:45 UTC of that day
    assert send(midnight + 86_400 - 900) == 1
    A._MTF_TRIGGER_QUEUE.clear()


def test_mtf_trigger_queues_once_and_respects_gate_and_open_trade(monkeypatch):
    data, sdb, calls = _pin_trigger(monkeypatch)
    assert asyncio.run(A.send_mtf_sr_triggers("X", data, sdb, LOG)) == 1
    assert "Heads\\-up only" in A._MTF_TRIGGER_QUEUE[0][2]
    assert asyncio.run(A.send_mtf_sr_triggers("X", data, sdb, LOG)) == 0
    for kwargs in ({"relaxed": False}, {"open_trade": {"alert_key": "x"}}):
        data, sdb, calls = _pin_trigger(monkeypatch, **kwargs)
        assert asyncio.run(A.send_mtf_sr_triggers("X", data, sdb, LOG)) == 0 and not calls["claims"]
    A._MTF_TRIGGER_QUEUE.clear()

def test_mtf_trigger_dedup_window_is_one_day(monkeypatch):
    """Heads-up claim keys are kept a day; the real S/R event claims keep their long memory."""
    assert A.MTF_TRIGGER_CLAIM_SEC == 86400
    assert A.MTF_SR_CLAIM_SEC == 16 * 86400
    data, sdb, calls = _pin_trigger(monkeypatch)
    windows: List[int] = []
    ttls: List[int] = []
    _claim, _set = sdb.claim_recent_alert, sdb.set_metadata

    async def claim(pair, name, ts, window_sec=None):
        windows.append(int(window_sec))
        return await _claim(pair, name, ts, window_sec=window_sec)

    async def set_meta(key, value, ttl=None):
        ttls.append(int(ttl))
        return await _set(key, value, ttl=ttl)

    sdb.claim_recent_alert, sdb.set_metadata = claim, set_meta
    assert asyncio.run(A.send_mtf_sr_triggers("X", data, sdb, LOG)) == 1
    assert windows and all(w == 86400 for w in windows)
    assert ttls == [86400]
    A._MTF_TRIGGER_QUEUE.clear()


# ======================================================================
# PDH / PDL breakout + retest
# ======================================================================
_PD_DAY = 20000


def _pd_series(today):
    """Last candle of yesterday, then today's (open, high, low, close) candles."""
    rows = [(99.0, 99.5, 98.5, 99.0)] + list(today)
    o, h, l, c = (np.array([r[k] for r in rows], float) for k in range(4))
    ts = np.array([_PD_DAY * 86400 + 900 * (k - 1) for k in range(len(rows))], np.int64)
    return o, h, l, c, ts


def _pd_scan(today, buy=True):
    o, h, l, c, ts = _pd_series(today)
    if not buy:
        o, h, l, c = 200 - o, 200 - l, 200 - h, 200 - c
    # PDH zone 100.5-101.5; the mirrored prices (200 - x) make PDL zone 98.5-99.5
    levels = pdhl.Levels(_PD_DAY, 101.0, 99.0, 0.5)
    return pdhl.scan(o, h, l, c, ts, len(c) - 1, levels, buy)


_BREAK = (99.0, 102.5, 99.0, 102.0)
_RETEST = (101.8, 102.6, 101.0, 102.5)


def test_pdhl_breakout_then_retest_both_sides():
    for buy in (True, False):
        s = _pd_scan([_BREAK, _RETEST], buy)
        assert s.status == pdhl.WAITING and s.retest and s.breakout_ts == _PD_DAY * 86400
        assert not _pd_scan([_BREAK], buy).retest                  # never on the breakout candle
        assert not _pd_scan([_BREAK, (102.0, 103.0, 101.8, 102.9)], buy).retest   # no zone touch
        assert not _pd_scan([_BREAK, (101.8, 102.6, 101.0, 101.4)], buy).retest   # closed inside


def test_pdhl_wick_through_the_zone_cancels_until_a_fresh_breakout():
    for buy in (True, False):
        pierced = (101.8, 102.0, 100.4, 101.9)
        assert _pd_scan([_BREAK, pierced], buy).status == pdhl.INVALIDATED
        assert not _pd_scan([_BREAK, pierced, _RETEST], buy).retest
        again = _pd_scan([_BREAK, pierced, (101.9, 102.0, 99.9, 100.0), (100.0, 102.2, 99.9, 102.0),
                          _RETEST], buy)
        assert again.status == pdhl.WAITING and again.retest
        edge = _pd_scan([_BREAK, (101.8, 102.0, 100.5, 101.9)], buy)        # low == zone bottom is ok
        assert edge.status == pdhl.WAITING and edge.retest
        # the candle that pierces the zone can itself be the fresh breakout
        both = _pd_scan([_BREAK, (101.8, 102.0, 101.0, 101.2), (101.2, 102.2, 100.0, 102.0), _RETEST], buy)
        assert both.status == pdhl.WAITING and both.retest


def test_pdhl_fails_closed_on_gaps_and_builds_from_yesterday_only():
    o, h, l, c, ts = _pd_series([_BREAK, _RETEST])
    gap = ts.copy()
    gap[-1] += 900
    levels = pdhl.Levels(_PD_DAY, 101.0, 99.0, 0.5)
    assert pdhl.scan(o, h, l, c, gap, 2, levels, True).status == pdhl.UNAVAILABLE
    n = 150
    t = np.arange(_PD_DAY * 86400 - 900 * n, _PD_DAY * 86400, 900, dtype=np.int64)
    flat = np.full(n, 100.0)
    daily = {"timestamp": np.array([(_PD_DAY - 1) * 86400]), "high": np.array([101.0]),
             "low": np.array([99.0])}
    built = pdhl.build_levels(daily, flat + 1, flat - 1, flat, t, _PD_DAY, 0.25)
    assert built == pdhl.Levels(_PD_DAY, 101.0, 99.0, 0.5)
    assert pdhl.levels_from_json(pdhl.levels_to_json(built), _PD_DAY) == built
    with pytest.raises(ValueError):
        pdhl.levels_from_json(pdhl.levels_to_json(built), _PD_DAY + 1)
    assert pdhl.build_levels(daily, flat + 1, flat - 1, flat, t, _PD_DAY + 1, 0.25) is None
    assert pdhl.build_levels(daily, (flat + 1)[:-1], (flat - 1)[:-1], flat[:-1], t[:-1], _PD_DAY, 0.25) is None


def test_pdhl_gate_is_cpr_only_and_claimed_once_a_day(monkeypatch):
    assert alert_registry.PDHL_KEYS <= {d.key for d in A.ALERT_DEFINITIONS} & set(alert_registry.ALERT_KEYS)
    monkeypatch.setattr(cfg, "ENABLE_PDHL_RETEST_ALERTS", True)
    hit = pdhl.Setup(pdhl.WAITING, 900, 0, True)
    monkeypatch.setitem(pdhl.SETUPS, "X", {"ts": 2700, "buy": hit, "sell": pdhl.Setup()})
    snap = {"i15": 5, "ts": 2700, "cpr_ok": True}
    monkeypatch.setitem(gates.LEGACY_COMMON_SNAPSHOT, "X", snap)
    assert gates.pdhl_filters_open("X", 5) == (True, False)
    monkeypatch.setitem(gates.LEGACY_COMMON_SNAPSHOT, "X", {**snap, "cpr_ok": False})
    assert gates.pdhl_filters_open("X", 5) == (False, False)
    taken = set()

    class Sdb:
        async def claim_recent_alert(self, pair, name, ts, window_sec=None):
            new = name not in taken
            taken.add(name)
            return new

    items = [("t", "", "pdh_retest_buy"), ("other", "", "ppo_up")]
    assert asyncio.run(A._pdhl_claim(Sdb(), "X", list(items), 86400)) == (["pdhl:retest:buy:1"], items)
    assert asyncio.run(A._pdhl_claim(Sdb(), "X", list(items), 87300)) == ([], [items[1]])
    assert A._pdhl_fired_changes("X", ["pdh_retest_buy"], 87300) == [("X:PDHL_FIRED_buy", "1", None)]


def test_mtf_sr_pivots_arriving_on_one_candle_keep_the_script_order_across_a_gap():
    ts = np.r_[np.arange(20) * 900, 36000 + np.arange(5) * 900].astype(np.int64)  # gap 17100..36000
    flat = np.full(len(ts), 90.0)
    # the 4H pivot is due at 29700 and the 1H one at 33300; the gap delivers both together
    piv = [mtf_sr.Pivot(28800, 0, mtf_sr.TF_4H, True, 100.0, 2.0),
           mtf_sr.Pivot(32400, 0, mtf_sr.TF_1H, True, 100.0, 2.0)]
    _, after = mtf_sr.replay(piv, flat + 0.1, flat - 0.1, flat, ts, len(ts) - 1, mtf_sr.Params())
    assert [z.tags for z in after] == [(mtf_sr.TF_1H, mtf_sr.TF_4H)]
