from __future__ import annotations
import threshold_engine as engine
import random
import asyncio
import brain as brain_mod
import pytest
import alert_advisor as adv
import time
from threshold_engine import build_calibration_curves, calibration_gate_decision
from types import SimpleNamespace
import state as state_mod
import json
from pathlib import Path

# ======================================================================
# from test_trade_quality_evidence.py
# ======================================================================
"""trade_quality_score: evidence cap, drift flag, ensemble Bayesian input."""


def _ev(n, oos=False, drop=None, hier=None, recent=None):
    d = {"valid": True, "n": n, "p_ev_positive": 0.95, "net_ev": 0.8,
         "ev_p5": 0.1, "wr": 0.7, "oos_validated": oos}
    if drop is not None:
        d["wr_drop_recent"] = drop
    if hier is not None:
        d["hierarchical_wr"] = hier
    if recent is not None:
        d["recent_wr"] = recent
    return d


def _tq__trade_quality_evidence(ev):
    row = {"pair": "BTCUSD", "alert_key": "vwap_buy", "direction": "buy",
           "conf_pct": 80.0, "context": {}}
    return engine.trade_quality_score(row, ev, None, None)


def test_insufficient_evidence_caps_to_low():
    r = _tq__trade_quality_evidence(_ev(10))
    assert r["evidence_state"] == "INSUFFICIENT"
    assert r["verdict"] == "LOW"


def test_shadow_evidence_never_high():
    r = _tq__trade_quality_evidence(_ev(30))
    assert r["evidence_state"] == "SHADOW"
    assert r["verdict"] != "HIGH"


def test_oos_validated_reaches_actionable():
    r = _tq__trade_quality_evidence(_ev(250, oos=True))
    assert r["evidence_state"] == "ACTIONABLE"
    assert r["oos_validated"] is True


def test_drift_warning_flag():
    assert _tq__trade_quality_evidence(_ev(250, drop=0.15))["drift_warning"] is True
    assert _tq__trade_quality_evidence(_ev(250, drop=0.02))["drift_warning"] is False


def test_ensemble_uses_bayesian_and_recent():
    r = _tq__trade_quality_evidence(_ev(250, hier=0.6, recent=0.5))
    comps = r["ensemble_components"]
    assert comps["bayesian"]["value"] == 0.6 and comps["recent"]["value"] == 0.5


# ======================================================================
# from test_regime_gate.py
# ======================================================================
"""Regime-aware live quality gate: sample-gated, OOS-confirmed, restrict-only."""



def _row__regime_gate(key, d, adx, ts, win):
    return {"alert_key": key, "direction": d, "pair": "BTCUSD", "adx_val": adx, "entry_ts": ts,
            "win": win, "outcome_reason": "target_hit" if win else "stop_hit", "tp_first": win}


def _rows__regime_gate(n_bad_trend=120, n_good_range=120, key="ppo_cross_up", d="buy"):
    """Trending (adx 30): ~15% wins. Ranging (adx 10): ~85% wins. Seeded random,
    15-min spaced (uniform outcomes would give zero bootstrap variance)."""
    rng = random.Random(7)
    rows, ts = [], 1_700_000_000
    for i in range(max(n_bad_trend, n_good_range)):
        if i < n_bad_trend:
            rows.append(_row__regime_gate(key, d, 30.0, ts, rng.random() < 0.15))
        if i < n_good_range:
            rows.append(_row__regime_gate(key, d, 10.0, ts + 450, rng.random() < 0.85))
        ts += 900
    return rows


def test_regime_specific_loser_is_blocked_and_winner_untouched():
    out = engine.regime_gate_analysis(_rows__regime_gate())
    assert out["valid"] and out["median_adx"] is not None
    bad = out["segments"]["ppo_cross_up|buy|trending"]
    good = out["segments"]["ppo_cross_up|buy|ranging"]
    assert bad["action"] == "BLOCK" and bad["oos_confirmed_negative"]
    assert good["action"] == "NONE"


def test_thin_samples_are_inert():
    out = engine.regime_gate_analysis(_rows__regime_gate(30, 30))      # below min_n_downgrade=50
    assert out["segments"] == {}
    mid = engine.regime_gate_analysis(_rows__regime_gate(70, 70))      # >=50 but <100: no BLOCK possible
    assert all(s["action"] != "BLOCK" for s in mid["segments"].values())


def test_alert_bad_everywhere_is_not_a_regime_finding():
    rows = _rows__regime_gate(120, 0) + [dict(r, adx_val=10.0, entry_ts=r["entry_ts"] + 450) for r in _rows__regime_gate(120, 0)]
    out = engine.regime_gate_analysis(rows)
    assert all(s["action"] == "NONE" for s in out["segments"].values())


def test_lookup_uses_current_regime_and_ignores_unknown():
    blob = engine.regime_gate_analysis(_rows__regime_gate())
    assert engine.regime_gate_lookup(blob, "ppo_cross_up", "buy", 30.0)["action"] == "BLOCK"
    assert engine.regime_gate_lookup(blob, "ppo_cross_up", "buy", 10.0) is None
    assert engine.regime_gate_lookup(blob, "ppo_cross_up", "buy", None) is None
    assert engine.regime_gate_lookup({}, "ppo_cross_up", "buy", 30.0) is None


def test_apply_is_restrict_only_and_mode_aware():
    seg = {"action": "BLOCK", "regime": "trending", "net_ev": -0.4, "baseline_net_ev": 0.1,
           "p_ev_positive": 0.05, "n": 120}
    r = {"verdict": "HIGH"}
    engine.apply_regime_gate(r, seg, "shadow")
    assert r["verdict"] == "HIGH" and r["regime_gate_shadow"]["action"] == "BLOCK"
    r = {"verdict": "HIGH"}
    engine.apply_regime_gate(r, seg, "off")
    assert r == {"verdict": "HIGH"}
    r = {"verdict": "HIGH"}
    engine.apply_regime_gate(r, seg, "live")
    assert r["verdict"] == "BLOCKED" and r["verdict_before_regime_gate"] == "HIGH"
    assert r["reason"].startswith("regime_gate:")
    down = dict(seg, action="DOWNGRADE")
    for before, after in (("HIGH", "LOW"), ("MEDIUM", "LOW"), ("LOW", "LOW"), ("BLOCKED", "BLOCKED")):
        r = {"verdict": before}
        engine.apply_regime_gate(r, down, "live")
        assert r["verdict"] == after            # never raised, never changed when already lower


def test_trade_quality_score_wires_the_gate():
    ev = {"p_ev_positive": 0.95, "net_ev": 0.6, "ev_p5": 0.1, "n": 300, "oos_validated": True}
    row = {"pair": "BTCUSD", "alert_key": "ppo_cross_up", "direction": "buy",
           "conf_pct": 80.0, "context": {"adx_val": 30.0}}
    base = engine.trade_quality_score(row, ev, None, None)
    assert base["verdict"] in ("HIGH", "MEDIUM")
    seg = {"action": "BLOCK", "regime": "trending", "net_ev": -0.4, "baseline_net_ev": 0.1,
           "p_ev_positive": 0.05, "n": 120}
    gated = engine.trade_quality_score(row, ev, None, None, regime_gate=seg, regime_gate_mode="live")
    assert gated["verdict"] == "BLOCKED" and gated["regime_gate"]["applied"]
    shadow = engine.trade_quality_score(row, ev, None, None, regime_gate=seg, regime_gate_mode="shadow")
    assert shadow["verdict"] == base["verdict"] and "regime_gate_shadow" in shadow


# ── EV cache must be keyed on content, not just (n, first_ts, last_ts) ──

def test_ev_cache_does_not_collide_for_same_size_same_span_row_sets():
    engine.clear_ev_first_cache()
    good = [_row__regime_gate("a", "buy", 20.0, 1_700_000_000 + 900 * i, i % 5 != 0) for i in range(80)]
    bad = [_row__regime_gate("b", "buy", 20.0, 1_700_000_000 + 900 * i, i % 5 == 0) for i in range(80)]
    ev_good = engine.ev_first_objective(good, min_sample=15)
    ev_bad = engine.ev_first_objective(bad, min_sample=15)
    assert ev_good["net_ev"] > 0 > ev_bad["net_ev"]


# ── End to end through BrainEngine.get_trade_quality ──

def _engine_with__regime_gate(blob):
    eng = brain_mod.BrainEngine.__new__(brain_mod.BrainEngine)
    async def load_quality():
        return blob
    async def none_async(*a, **k):
        return None
    eng._load_quality_inputs = load_quality
    eng._load_calibration_curve = none_async
    eng._load_market_state_model = none_async
    eng._load_ml_calibration_curve = none_async
    return eng


def _blob__regime_gate(gate):
    ev = {"p_ev_positive": 0.95, "net_ev": 0.6, "ev_p5": 0.1, "n": 300, "oos_validated": True}
    return {"ev_by_alert": {"ppo_cross_up": ev}, "regime_info": None,
            "hierarchical_leaves": {}, "hierarchical_median_adx": None, "regime_gate": gate}


def _tq__regime_gate(eng, adx):
    return asyncio.run(eng.get_trade_quality(
        "BTCUSD", "ppo_cross_up", "buy", 80.0, adx_val=adx,
    ))


def test_live_verdict_is_blocked_only_in_the_bad_regime(monkeypatch):
    gate = engine.regime_gate_analysis(_rows__regime_gate())
    gate["segments"] = {k: dict(v, action="BLOCK" if v["regime"] == "trending" else "NONE")
                        for k, v in gate["segments"].items()}
    eng = _engine_with__regime_gate(_blob__regime_gate(gate))
    monkeypatch.setattr(brain_mod.cfg, "REGIME_GATE_MODE", "live", raising=False)
    assert _tq__regime_gate(eng, 30.0)["verdict"] == "BLOCKED"
    assert _tq__regime_gate(eng, 30.0)["reason"].startswith("regime_gate:")
    assert _tq__regime_gate(eng, 10.0)["verdict"] in ("HIGH", "MEDIUM")
    assert _tq__regime_gate(eng, None)["verdict"] in ("HIGH", "MEDIUM")      # unknown ADX: gate abstains


def test_shadow_and_off_never_change_the_verdict(monkeypatch):
    gate = engine.regime_gate_analysis(_rows__regime_gate())
    gate["segments"] = {k: dict(v, action="BLOCK") for k, v in gate["segments"].items()}
    eng = _engine_with__regime_gate(_blob__regime_gate(gate))
    monkeypatch.setattr(brain_mod.cfg, "REGIME_GATE_MODE", "shadow", raising=False)
    r = _tq__regime_gate(eng, 30.0)
    assert r["verdict"] in ("HIGH", "MEDIUM") and "regime_gate_shadow" in r
    monkeypatch.setattr(brain_mod.cfg, "REGIME_GATE_MODE", "off", raising=False)
    r = _tq__regime_gate(eng, 30.0)
    assert r["verdict"] in ("HIGH", "MEDIUM") and "regime_gate_shadow" not in r


# ======================================================================
# from test_zone_profiles.py
# ======================================================================
"""Validated TP/SL zones: replay, OOS validation, safety rails, streak promotion."""




@pytest.fixture(autouse=True)
def _fixed_bracket(monkeypatch):
    # fixed bracket: SL 2%, TP 4%
    monkeypatch.setattr(engine.cfg, "OUTCOME_MAE_LOSS_PCT", 2.0, raising=False)
    monkeypatch.setattr(engine.cfg, "OUTCOME_RR_TARGET", 2.0, raising=False)
    engine.clear_ev_first_cache()


def _timeout_rows(n=100, mfe_rng=None, mae_rng=(0.4, 1.6), seed=3, pair="BTCUSD",
                  alert="ppo_cross_up", d="buy", adx=25.0):
    """Trades that never reach the fixed 2%/4% bracket (exit at horizon close).
    By default favourable excursion is inversely related to adverse excursion
    (shallow pullback -> big run), as in real winning setups; pass mfe_rng for
    an independent uniform MFE instead."""
    rng = random.Random(seed)
    rows, ts = [], 1_700_000_000
    for _ in range(n):
        pm = rng.uniform(-0.6, 1.0)
        mae = rng.uniform(*mae_rng)
        mfe = rng.uniform(*mfe_rng) if mfe_rng else max(0.3, 3.5 - 1.3 * (mae - 0.4) + rng.gauss(0, 0.15))
        rows.append({
            "pair": pair, "alert_key": alert, "direction": d, "adx_val": adx, "entry_ts": ts,
            "mae": mae / 100.0, "mfe": mfe / 100.0,
            "pct_move": pm, "net_pnl_pct": pm - 0.18, "win": pm > 0.18,
            "outcome_reason": "no_hit", "tp_first": None,
        })
        ts += 900
    return rows


def test_replay_semantics():
    cost = 0.18
    r = {"direction": "buy", "mae": 0.005, "mfe": 0.03, "pct_move": 0.4}
    assert engine.zone_replay_pnl(r, 1.0, 2.5, cost) == pytest.approx(2.5 - cost)      # target only
    assert engine.zone_replay_pnl(dict(r, mae=0.012), 1.0, 2.5, cost) == pytest.approx(-1.0 - cost)  # both -> stop
    assert engine.zone_replay_pnl(dict(r, mfe=0.01), 1.0, 2.5, cost) == pytest.approx(0.4 - cost)    # timeout, buy
    assert engine.zone_replay_pnl(dict(r, mfe=0.01, direction="sell"), 1.0, 2.5, cost) == pytest.approx(-0.4 - cost)
    assert engine.zone_replay_pnl({"direction": "buy", "mae": None, "mfe": 0.01}, 1.0, 2.5, cost) is None


def test_better_zone_passes_oos_validation():
    out = engine.zone_candidates(_timeout_rows(150))
    c = out["candidates"]["alertdir:ppo_cross_up|buy"]
    assert c["passed"], c["reasons"]
    assert c["delta_ev"] >= 0.05 and c["p_better"] >= 0.80
    assert 1.0 <= c["sl_pct"] <= 4.0 and 2.0 <= c["tp1_pct"] <= 8.0


def test_no_edge_is_not_promoted():
    """Independent MAE/MFE: replayed zone does not beat the fixed bracket."""
    rows = _timeout_rows(100, mfe_rng=(1.6, 3.6))
    c = engine.zone_candidates(rows)["candidates"]["alertdir:ppo_cross_up|buy"]
    assert not c["passed"] and c["delta_ev"] < 0.05


def test_borderline_evidence_waits_for_a_bigger_holdout():
    """At n=100 the 32-row holdout cannot reach the confidence bar, so the gate waits."""
    c = engine.zone_candidates(_timeout_rows(100))["candidates"]["alertdir:ppo_cross_up|buy"]
    assert not c["passed"] and c["reasons"] == ["not_significantly_better"]


def test_thin_samples_make_no_candidates():
    assert engine.zone_candidates(_timeout_rows(40))["candidates"] == {}


def test_safety_rail_rejects_a_too_tight_stop():
    rows = _timeout_rows(100, mfe_rng=(4.1, 4.5), mae_rng=(0.16, 0.25))
    c = engine.zone_candidates(rows)["candidates"]["alertdir:ppo_cross_up|buy"]
    assert not c["passed"] and "sl_outside_deviation_rail" in c["reasons"]


def test_promotion_needs_consecutive_passes_and_failure_demotes():
    cand = {"k": {"bucket": "k", "passed": True, "sl_pct": 1.4, "tp1_pct": 2.8, "tp2_pct": 3.4, "n": 100}}
    promoted, streaks = engine.zone_promote(cand, {}, 2)
    assert promoted == {} and streaks == {"k": 1}
    promoted, streaks = engine.zone_promote(cand, streaks, 2)
    assert "k" in promoted and promoted["k"]["streak"] == 2
    failing = {"k": dict(cand["k"], passed=False)}
    promoted, streaks = engine.zone_promote(failing, streaks, 2)
    assert promoted == {} and streaks == {}                       # demoted, streak reset
    promoted, _ = engine.zone_promote({}, {"k": 5}, 2)           # vanished bucket
    assert promoted == {}


def test_lookup_prefers_most_specific_and_ignores_unknown_regime():
    zones = {
        "alertdir:ppo_cross_up|buy": {"sl_pct": 1.0, "tp1_pct": 2.0, "tp2_pct": 3.0, "n": 100},
        "alertreg:ppo_cross_up|buy|trending": {"sl_pct": 1.1, "tp1_pct": 2.2, "tp2_pct": 3.3, "n": 80},
        "leafreg:BTCUSD|ppo_cross_up|buy|trending": {"sl_pct": 1.2, "tp1_pct": 2.4, "tp2_pct": 3.6, "n": 60},
    }
    blob = {"median_adx": 20.0, "zones": zones}
    z = engine.zone_lookup(blob, "BTCUSD", "ppo_cross_up", "buy", 30.0)
    assert z["bucket"].startswith("leafreg:")
    assert engine.zone_lookup(blob, "ETHUSD", "ppo_cross_up", "buy", 30.0)["bucket"].startswith("alertreg:")
    assert engine.zone_lookup(blob, "ETHUSD", "ppo_cross_up", "buy", 10.0)["bucket"].startswith("alertdir:")
    assert engine.zone_lookup(blob, "BTCUSD", "ppo_cross_up", "buy", None)["bucket"].startswith("alertdir:")
    assert engine.zone_lookup(blob, "BTCUSD", "rsi_up", "buy", 30.0) is None
    assert engine.zone_lookup({}, "BTCUSD", "ppo_cross_up", "buy", 30.0) is None


def test_advisor_prefers_validated_zone_and_labels_it():
    tq = {"trade_plan": {"sl_suggested_pct": 1.0, "tp1_suggested_pct": 2.0, "tp2_suggested_pct": 3.0, "n": 500},
          "trade_zone": {"sl_pct": 1.4, "tp1_pct": 2.8, "tp2_pct": 3.4, "n": 80}}
    plan = adv._plan([tq])
    assert plan["validated"] and plan["sl"] == 1.4
    assert "validated zone" in adv._plan_line(plan, 1.0, 2.0)
    plain = adv._plan([{"trade_plan": tq["trade_plan"]}])
    assert not plain["validated"] and "validated" not in adv._plan_line(plain, 1.0, 2.0)


def _engine_with__zone_profiles(blob):
    eng = brain_mod.BrainEngine.__new__(brain_mod.BrainEngine)

    async def load_quality():
        return blob

    async def none_async(*a, **k):
        return None

    eng._load_quality_inputs = load_quality
    eng._load_calibration_curve = none_async
    eng._load_market_state_model = none_async
    eng._load_ml_calibration_curve = none_async
    return eng


def _blob__zone_profiles():
    ev = {"p_ev_positive": 0.95, "net_ev": 0.6, "ev_p5": 0.1, "n": 300, "oos_validated": True}
    zone = {"median_adx": 20.0, "zones": {
        "alertdir:ppo_cross_up|buy": {"sl_pct": 1.4, "tp1_pct": 2.8, "tp2_pct": 3.4, "n": 100}}}
    return {"ev_by_alert": {"ppo_cross_up": ev}, "regime_info": None, "hierarchical_leaves": {},
            "hierarchical_median_adx": None, "zone_profiles": zone}


def _tq__zone_profiles(eng):
    return asyncio.run(eng.get_trade_quality("BTCUSD", "ppo_cross_up", "buy", 80.0, adx_val=30.0))


def test_dispatch_attaches_zone_only_in_live_mode(monkeypatch):
    eng = _engine_with__zone_profiles(_blob__zone_profiles())
    for mode, expect in (("live", True), ("advisory", False), ("off", False)):
        monkeypatch.setattr(brain_mod.cfg, "ZONE_MODE", mode, raising=False)
        assert ("trade_zone" in _tq__zone_profiles(eng)) is expect


# ======================================================================
# from test_calibration_roundtrip.py
# ======================================================================


def _row__calibration_roundtrip(alert_key: str, conf_pct: float, win: bool) -> dict:
    return {
        "alert_key": alert_key,
        "conf_pct": conf_pct,
        "win": win,
    }


def test_calibration_curve_build_and_gate_roundtrip():
    rows = []

    for i in range(20):
        rows.append(
            _row__calibration_roundtrip(
                "test_buy",
                70.0 + (i % 5),
                i < 10,
            )
        )

    result = build_calibration_curves(
        rows,
        bucket_pct=20.0,
        min_sample=5,
    )

    assert result["curves"]
    assert result["ece_mean"] is not None
    assert result["ece_mean_label"] == "mean_per_alert_ece"
    assert result["built_at"] <= int(time.time())

    curve = result["curves"]["test_buy"]

    ok, calibrated_wr, reason = calibration_gate_decision(
        curve,
        72.0,
        target_wr=0.55,
        min_sample=5,
        slack=0.05,
    )

    assert calibrated_wr is not None
    assert reason in {
        "ok",
        "thin_bucket_fail_open",
        "no_curve",
    }

    assert isinstance(ok, bool)

def test_calibration_gate_out_of_range_fails_open():
    """A conf_pct outside the curve's covered range must fail open,
    not be silently assigned the nearest bucket.

    build_calibration_curves() always emits boundaries spanning the full
    [0, 100] range by construction (first bucket lo=0.0, last bucket
    hi=100.0), so a curve built through it can never actually go
    out-of-range for a conf_pct in [0, 100). The guard exists for the
    scenario the code comments describe: a persisted curve that is
    malformed or whose covered range has gone stale relative to the
    live conf_pct. We construct that curve by hand to exercise it.
    """
    narrow_curve = {
        "buckets": [
            {
                "lo": 60.0, "hi": 80.0,
                "predicted": 0.70, "observed": 0.70,
                "n": 20, "trusted": True,
                "wilson_lo": 0.50, "wilson_hi": 0.85,
            },
        ],
        "ece": 0.0,
        "n": 20,
    }

    # 5.0 is below the curve's only bucket.
    ok, cal_wr, reason = calibration_gate_decision(
        narrow_curve, 5.0, target_wr=0.55, min_sample=5, slack=0.05,
    )
    assert ok is True
    assert reason == "out_of_range_fail_open"
    assert cal_wr is None

    # 99.9 is above the curve's only bucket.
    ok, cal_wr, reason = calibration_gate_decision(
        narrow_curve, 99.9, target_wr=0.55, min_sample=5, slack=0.05,
    )
    assert ok is True
    assert reason == "out_of_range_fail_open"
    assert cal_wr is None

def test_calibration_persistence_roundtrip():
    """... Uses bot_config.json_dumps/json_loads — the same orjson-backed
    helpers brain.py and macd_unified.py actually call — rather than stdlib
    json, so this test keeps matching production if the curve schema ever
    grows a NumPy/datetime field instead of silently drifting from it."""
    from bot_config import json_dumps, json_loads

    rows = [_row__calibration_roundtrip("test_buy", 70.0 + (i % 5), i < 10) for i in range(20)]
    built = build_calibration_curves(rows, bucket_pct=20.0, min_sample=5)

    # brain.py persists the entire `built` dict via json_dumps.
    serialized = json_dumps(built)
    loaded_payload = json_loads(serialized)

    # macd_unified.py does: calibration_curves = payload.get("curves", {}) or {}
    loaded_curves = loaded_payload.get("curves", {}) or {}

    assert "test_buy" in loaded_curves
    assert loaded_payload.get("ece_mean_label") == "mean_per_alert_ece"

    ok, calibrated_wr, reason = calibration_gate_decision(
        loaded_curves["test_buy"],
        72.0,
        target_wr=0.55,
        min_sample=5,
        slack=0.05,
    )

    assert isinstance(ok, bool)
    assert reason in {
        "ok",
        "thin_bucket_fail_open",
        "out_of_range_fail_open",
        "no_curve",
    }


# ======================================================================
# from test_calibration_online_and_ablation.py
# ======================================================================
"""Regression tests: online calibration keeps history + is cursor-safe,
ablation separates informative votes from noise, reasoning chain reads real data."""




def _rows__calibration_online_and_ablation(n, seed, p_win=0.55, ak="ppo_cross_buy"):
    rnd = random.Random(seed)
    return [
        {"alert_key": ak, "conf_pct": rnd.uniform(50, 90), "win": rnd.random() < p_win}
        for _ in range(n)
    ]


# ── online calibration (pure function) ────────────────────────────────
def test_fold_keeps_history_and_adds_rows():
    base = engine.build_calibration_curves(_rows__calibration_online_and_ablation(300, 1), bucket_pct=20, min_sample=15)
    n_before = base["curves"]["ppo_cross_buy"]["n"]
    n_buckets = len(base["curves"]["ppo_cross_buy"]["buckets"])
    built_at = base["built_at"]

    folded = engine.fold_outcomes_into_calibration(base, _rows__calibration_online_and_ablation(20, 2), min_sample=15)

    c = base["curves"]["ppo_cross_buy"]
    assert folded == 20
    assert c["n"] == n_before + 20                    # history retained
    assert len(c["buckets"]) == n_buckets             # boundaries untouched
    assert sum(b["n"] for b in c["buckets"]) == n_before + 20
    assert base["built_at"] == built_at               # age-based rebuild still fires


def test_fold_equals_full_rebuild_on_observed_rate():
    old, new = _rows__calibration_online_and_ablation(300, 1), _rows__calibration_online_and_ablation(40, 2)
    base = engine.build_calibration_curves(old, bucket_pct=20, min_sample=15)
    engine.fold_outcomes_into_calibration(base, new, min_sample=15)
    folded_wins = sum(round(b["observed"] * b["n"]) for b in base["curves"]["ppo_cross_buy"]["buckets"])
    assert abs(folded_wins - sum(r["win"] for r in old + new)) <= len(base["curves"]["ppo_cross_buy"]["buckets"])


def test_fold_ignores_unknown_alert_key_and_out_of_range():
    base = engine.build_calibration_curves(_rows__calibration_online_and_ablation(200, 1), bucket_pct=20, min_sample=15)
    assert engine.fold_outcomes_into_calibration(base, _rows__calibration_online_and_ablation(5, 3, ak="other_key"), 15) == 0


# ── online calibration (cursor flow against a fake Redis) ─────────────
class _FakeRedis:
    def __init__(self):
        self.streams = {"outcome_log_stream": [], "shadow_log_stream": []}
        self.kv = {}
        self._seq = 0
        self.max_deleted = {}

    def add(self, stream, fields):
        self._seq += 1
        self.streams[stream].append((f"{1000 + self._seq}-0", fields))

    async def xrevrange(self, key, count=1):
        return list(reversed(self.streams[key]))[:count]

    async def xrange(self, key, min="-", max="+", count=None):
        def key_of(i):
            ms, seq = i.split("-")
            return (int(ms), int(seq))
        out = [e for e in self.streams[key] if min == "-" or key_of(e[0]) >= key_of(min)]
        return out[:count] if count else out

    # -- retention helpers used by the stream-gap tests ---------------------
    has_xinfo = False

    def trim(self, stream, keep):
        """MAXLEN-style trim: drop the oldest entries, remember the newest dropped ID."""
        dropped, self.streams[stream] = self.streams[stream][:-keep], self.streams[stream][-keep:]
        if dropped:
            self.max_deleted[stream] = dropped[-1][0]

    async def xinfo_stream(self, key):
        if not self.has_xinfo:
            raise AttributeError("XINFO STREAM unsupported")
        s = self.streams[key]
        return {"length": len(s), "first-entry": list(s[0]) if s else None, "last-entry": list(s[-1]) if s else None,
                "max-deleted-entry-id": self.max_deleted.get(key, "0-0")}

    async def get(self, k):
        return self.kv.get(k)

    async def set(self, k, v, ex=None):
        self.kv[k] = v
        return True


class _FakeSDB:
    degraded = False

    def __init__(self, r):
        self._redis = r

    async def _safe_redis_op(self, fn, timeout, label):
        return await fn()


def _outcome(conf, win, ts):
    return {"pair": "BTCUSD", "alert_key": "ppo_cross_buy", "direction": "buy",
            "score": str(conf), "total": "100", "win": "1" if win else "0",
            "pct_move": "0.5", "entry_ts": str(ts)}


def test_cursor_flow_no_double_count(monkeypatch):
    import brain
    from bot_config import cfg, json_loads
    monkeypatch.setattr(brain, "_rc", lambda r: r)
    monkeypatch.setattr(cfg, "ENABLE_CALIBRATION_GATE", True, raising=False)

    r = _FakeRedis()
    now = int(time.time())
    rnd = random.Random(5)
    for i in range(120):
        r.add("outcome_log_stream", _outcome(rnd.uniform(50, 90), rnd.random() < 0.55, now - 100000 + i))

    eng = brain.BaseBrainEngine.__new__(brain.BaseBrainEngine) if hasattr(brain, "BaseBrainEngine") else None
    cls = [c for n, c in vars(brain).items() if isinstance(c, type) and hasattr(c, "maybe_refresh_calibration")][0]
    eng = cls.__new__(cls)
    eng.sdb = _FakeSDB(r)
    eng._calib_cache = None
    eng._calib_cache_ts = 0.0
    import logging
    log = logging.getLogger("t")

    async def scenario():
        await eng.maybe_refresh_calibration(log)                       # full rebuild
        first = json_loads(r.kv[brain.CALIBRATION_CURVES_KEY])
        n0 = first["curves"]["ppo_cross_buy"]["n"]
        assert "stream_cursors" in first

        for i in range(15):                                            # 15 new outcomes
            r.add("outcome_log_stream", _outcome(rnd.uniform(50, 90), rnd.random() < 0.55, now + i))
        await eng.maybe_refresh_calibration(log)                       # fold
        second = json_loads(r.kv[brain.CALIBRATION_CURVES_KEY])
        assert second["curves"]["ppo_cross_buy"]["n"] == n0 + 15
        assert second["built_at"] == first["built_at"]

        await eng.maybe_refresh_calibration(log)                       # nothing new
        third = json_loads(r.kv[brain.CALIBRATION_CURVES_KEY])
        assert third["curves"]["ppo_cross_buy"]["n"] == n0 + 15        # idempotent

    asyncio.run(scenario())


# ── ablation ───────────────────────────────────────────────────────────
def _vote_rows(seed):
    rnd = random.Random(seed)
    rows = []
    for _ in range(400):
        a, b = rnd.random() < 0.5, rnd.random() < 0.5
        rows.append({"win": rnd.random() < (0.75 if a else 0.30),
                     "votes": {"informative": a, "noise": b}})
    return rows


def test_ablation_never_cuts_informative_vote():
    for seed in range(15):
        res = {a["vote"]: a for a in engine.actionable_condition_ablation(
            _vote_rows(seed), min_sample=30, n_permutations=15)}
        assert res["informative"]["action"] == "keep"


def test_ablation_flags_noise_vote_often():
    cuts = sum(
        {a["vote"]: a for a in engine.actionable_condition_ablation(
            _vote_rows(s), min_sample=30, n_permutations=15)}["noise"]["action"] == "reduce_weight"
        for s in range(30)
    )
    assert cuts >= 10


def test_ablation_skips_unmeasurable_votes():
    rows = _vote_rows(1)
    for r in rows:
        r["votes"]["always_on"] = True
    names = {a["vote"] for a in engine.actionable_condition_ablation(rows, min_sample=30)}
    assert "always_on" not in names


# ======================================================================
# from test_weight_path_enforcement.py
# ======================================================================
"""Live CONFLUENCE_WEIGHTS may change only via promotion or rollback."""



class _FakeRedisStateStore:
    _WEIGHT_WRITE_SOURCES = state_mod.RedisStateStore._WEIGHT_WRITE_SOURCES
    degraded = False
    _redis = object()

    def __init__(self):
        self.written = {}

    async def set_metadata(self, key, value, ttl=None):
        self.written[key] = value
        return True

def _call(**kw):
    db = _FakeRedisStateStore()
    ok = asyncio.run(state_mod.RedisStateStore.set_dynamic_weights(db, {"x": 1.0}, **kw))
    return ok, db.written


def test_direct_write_refused_when_enforced(monkeypatch):
    monkeypatch.setattr(state_mod, "cfg", SimpleNamespace(ENFORCE_SINGLE_WEIGHT_PATH=True))
    ok, written = _call()
    assert ok is False and not written


def test_promotion_and_rollback_allowed(monkeypatch):
    monkeypatch.setattr(state_mod, "cfg", SimpleNamespace(ENFORCE_SINGLE_WEIGHT_PATH=True))
    for src in ("promotion", "rollback"):
        ok, written = _call(source=src)
        assert ok is True and "dynamic_weights" in written


def test_direct_write_allowed_when_not_enforced(monkeypatch):
    monkeypatch.setattr(state_mod, "cfg", SimpleNamespace(ENFORCE_SINGLE_WEIGHT_PATH=False))
    ok, _ = _call()
    assert ok is True


# ======================================================================
# from test_e2e_alert_to_brain.py
# ======================================================================
"""Smoke: resolved outcome → JSONL → trade_quality / calibration / ablation."""


def test_alert_pending_resolve_jsonl_brain_quality(tmp_path, monkeypatch):
    """Smoke: resolved outcome → JSONL → trade_quality / calibration / ablation."""
    from outcome_storage import append_outcome_batch, OUTCOME_SCHEMA_VERSION
    import threshold_engine as engine
    import outcome_storage as osmod

    # append_outcome_batch writes under the private module global _OUTCOME_DIR
    # (set at import from cfg). Point it at tmp_path and create subdirs.
    root = str(tmp_path)
    monkeypatch.setattr(osmod, "_OUTCOME_DIR", root)
    for sub in ("outcomes", "shadow", "reports"):
        (tmp_path / sub).mkdir(parents=True, exist_ok=True)

    row = {
        "schema_version": OUTCOME_SCHEMA_VERSION,
        "pair": "BTCUSD",
        "alert_key": "ppo_cross_buy",
        "direction": "buy",
        "entry_ts": int(time.time()) - 3600,
        "entry_price": 50000.0,
        "win": True,
        "conf_pct": 72.0,
        "confluence_score": 22.0,
        "confluence_total": 30.0,
        "mfe": 0.018,
        "mae": 0.004,
        "net_pnl_pct": 0.012,
        "outcome_reason": "target_hit",
        "votes": {"base_trend": True, "ppo_cross": True, "adx": True},
        "adx_val": 28.0,
        "session": "london",
    }
    append_outcome_batch([row], shadow=False)

    files = list(Path(root).rglob("*.jsonl"))
    assert files, "resolved outcome was not written to JSONL"
    written = json.loads(files[0].read_text(encoding="utf-8").strip().splitlines()[0])
    assert written["alert_key"] == "ppo_cross_buy"
    assert written["win"] is True

    tq = engine.trade_quality_score(
        {
            "pair": "BTCUSD",
            "alert_key": "ppo_cross_buy",
            "direction": "buy",
            "conf_pct": 72.0,
        },
        {
            "p_profit": 0.62,
            "expected_return": 0.008,
            "net_ev": 0.006,
        },
        None,
        None,
    )
    assert "verdict" in tq

    calib = engine.build_calibration_curves([row], bucket_pct=20.0, min_sample=1)
    assert "ppo_cross_buy" in calib["curves"]
    assert calib["curves"]["ppo_cross_buy"]["n"] == 1

    # Online update must ADD to the curve built above, never replace it.
    folded = engine.fold_outcomes_into_calibration(calib, [row], min_sample=1)
    assert folded == 1
    assert calib["curves"]["ppo_cross_buy"]["n"] == 2
    assert calib["curves"]["ppo_cross_buy"]["buckets"][0]["observed"] == 1.0

# ======================================================================
# win-rate posterior, break-even target, override proof, playbook age,
# baseline proof for the live ML-EV gate
# ======================================================================
"""Statistical helpers and live-gate preconditions added in the Brain audit."""


def test_prob_wr_at_least_matches_beta_tail_and_edges():
    f = engine.prob_wr_at_least
    # values cross-checked against numerical integration of the Beta(1+w, 1+l) upper tail
    assert abs(f(6, 14, 0.3933) - 0.21824) < 1e-4
    assert abs(f(9, 11, 0.55) - 0.1841) < 1e-4
    assert abs(f(10, 10, 0.55) - 0.3210) < 1e-4
    assert abs(f(5, 5, 0.5) - 0.5) < 1e-9
    assert f(0, 0, 0.55) == 1.0 and f(3, 3, 0.0) == 1.0 and f(3, 3, 1.0) == 0.0   # "no evidence" never blocks
    assert f(-4, -1, 0.5) == 1.0                                                   # negative counts are clamped
    assert f(10, 5, 0.5) > f(9, 6, 0.5) > f(8, 7, 0.5)                             # monotone in wins
    assert f(8, 7, 0.4) > f(8, 7, 0.5) > f(8, 7, 0.6)                              # and in the target
    assert 0.0 <= f(5000, 5000, 0.5) <= 1.0                                        # no overflow at large n


def test_breakeven_and_gate_target(monkeypatch):
    for k, v in dict(OUTCOME_MAE_LOSS_PCT=1.0, OUTCOME_RR_TARGET=2.0, BRAIN_FEE_PCT=0.0006,
                     BRAIN_SLIPPAGE_PCT=0.0003, MIN_WIN_RATE=0.55, GATE_BREAKEVEN_MARGIN=0.05,
                     OUTCOME_BREAKEVEN_WR=None).items():
        monkeypatch.setattr(brain_mod.cfg, k, v, raising=False)
    assert abs(brain_mod.cfg.breakeven_wr() - 0.3933) < 1e-3          # (1 + 0.18R) / (1 + 2R)
    monkeypatch.setattr(brain_mod.cfg, "GATE_TARGET_MODE", "fixed", raising=False)
    assert brain_mod.cfg.gate_target_wr() == 0.55
    monkeypatch.setattr(brain_mod.cfg, "GATE_TARGET_MODE", "breakeven", raising=False)
    assert abs(brain_mod.cfg.gate_target_wr() - (0.3933 + 0.05)) < 1e-3
    monkeypatch.setattr(brain_mod.cfg, "MIN_WIN_RATE", 0.40, raising=False)       # never above the configured floor
    assert brain_mod.cfg.gate_target_wr() == 0.40
    monkeypatch.setattr(brain_mod.cfg, "OUTCOME_RR_TARGET", 3.0, raising=False)   # a wider target lowers break-even
    assert brain_mod.cfg.breakeven_wr() < 0.3933


class _OverrideSdb:
    degraded = False
    _redis = object()

    def __init__(self, wins, losses, acquire=True):
        self.h, self.acquire = {"wins": str(wins), "losses": str(losses)}, acquire

    async def _safe_redis_op(self, fn, timeout, label):
        return self.h if label.startswith("brain_hiconf") else self.acquire


def _override(monkeypatch, wins, losses, proven=True):
    for k, v in dict(BRAIN_REWARDABLE_MIN_CONFLUENCE_PCT=80.0, BRAIN_REWARDABLE_MIN_SHADOW_SAMPLE=10,
                     BRAIN_REWARDABLE_MIN_SHADOW_WR=0.60, BRAIN_REWARDABLE_REQUIRE_PROVEN_EDGE=proven,
                     OUTCOME_MAE_LOSS_PCT=1.0, OUTCOME_RR_TARGET=2.0, BRAIN_FEE_PCT=0.0006,
                     BRAIN_SLIPPAGE_PCT=0.0003, OUTCOME_BREAKEVEN_WR=None).items():
        monkeypatch.setattr(brain_mod.cfg, k, v, raising=False)
    b = object.__new__(brain_mod.BrainCore)
    b.sdb = _OverrideSdb(wins, losses)
    return asyncio.run(b.check_rewardable_override("vwap_buy", 85.0, 100.0))


def test_rewardable_override_needs_a_proven_edge_not_a_point_estimate(monkeypatch):
    assert _override(monkeypatch, 6, 4) is None                  # 60% of 10: Wilson lower bound 31% < 39.3% break-even
    assert _override(monkeypatch, 7, 3)                          # 70% of 10: lower bound 39.7% just clears 39.3%
    out = _override(monkeypatch, 13, 8)                          # 62% of 21: lower bound 40.9% >= 39.3%
    assert out and "shadow WR 62%" in out and "21 tracked" in out
    assert _override(monkeypatch, 6, 4, proven=False)            # switch off: the old point-estimate rule


def test_override_cooldown_and_thin_samples_still_block(monkeypatch):
    assert _override(monkeypatch, 5, 3) is None                  # below the minimum shadow sample
    for k, v in dict(BRAIN_REWARDABLE_MIN_CONFLUENCE_PCT=80.0, BRAIN_REWARDABLE_MIN_SHADOW_SAMPLE=10,
                     BRAIN_REWARDABLE_MIN_SHADOW_WR=0.60, BRAIN_REWARDABLE_REQUIRE_PROVEN_EDGE=True).items():
        monkeypatch.setattr(brain_mod.cfg, k, v, raising=False)
    b = object.__new__(brain_mod.BrainCore)
    b.sdb = _OverrideSdb(13, 8, acquire=False)                   # an override already fired inside the cooldown
    assert asyncio.run(b.check_rewardable_override("vwap_buy", 85.0, 100.0)) is None


def test_playbook_age_and_loader(monkeypatch):
    monkeypatch.setattr(brain_mod.cfg, "PLAYBOOK_MODE", "veto", raising=False)
    b = object.__new__(brain_mod.BrainCore)
    b._playbook_cache = None
    assert b.playbook_age_hours() is None                        # never loaded this run
    b._playbook_cache = {}
    assert b.playbook_age_hours() == float("inf")                # loaded, but no playbook written yet
    b._playbook_cache = {"generated_ts": time.time() - 7200}
    assert 1.99 < b.playbook_age_hours() < 2.01
    monkeypatch.setattr(brain_mod.cfg, "PLAYBOOK_MODE", "off", raising=False)
    assert b.playbook_age_hours() is None                        # playbook not in use: nothing to warn about

    calls = []

    async def fake_load():
        calls.append(1)
        b._playbook_cache = {"generated_ts": time.time() - 3600}
    b._playbook_cache = None
    b._load_playbook_blob = fake_load
    monkeypatch.setattr(brain_mod.cfg, "PLAYBOOK_MODE", "veto", raising=False)
    asyncio.run(b.ensure_playbook_loaded())                      # a quiet run: no alert has loaded it yet
    assert calls == [1] and 0.99 < b.playbook_age_hours() < 1.01
    monkeypatch.setattr(brain_mod.cfg, "PLAYBOOK_MODE", "off", raising=False)
    asyncio.run(b.ensure_playbook_loaded())
    assert calls == [1]                                          # off: no Redis read

    async def boom():
        raise RuntimeError("redis down")
    b._load_playbook_blob = boom
    monkeypatch.setattr(brain_mod.cfg, "PLAYBOOK_MODE", "veto", raising=False)
    asyncio.run(b.ensure_playbook_loaded())                      # never raises


def test_baseline_proof_gates_the_live_ml_model(monkeypatch):
    from brain_helpers import baseline_proof_ok
    cfg_ = brain_mod.cfg
    monkeypatch.setattr(cfg_, "ML_BASELINE_PROOF_MAX_AGE_HOURS", 72.0, raising=False)
    monkeypatch.setattr(cfg_, "ML_REQUIRE_BASELINE_PROOF", True, raising=False)
    now = time.time()
    ok = {"ev_baseline_proof": {"status": "validated", "at": now - 3600}}
    assert baseline_proof_ok(ok) is True
    assert baseline_proof_ok({"ev_baseline_proof": {"status": "not_better", "at": now}}) is False
    assert baseline_proof_ok({"ev_baseline_proof": {"status": "validated", "at": now - 80 * 3600}}) is False   # stale
    assert baseline_proof_ok({"ev_baseline_proof": {"status": "validated", "at": now + 3600}}) is False        # from the future
    assert baseline_proof_ok({"ev_baseline_proof": {"status": "validated"}}) is False                            # no timestamp
    assert baseline_proof_ok({}) is False and baseline_proof_ok(None) is False
    assert baseline_proof_ok({"ev_baseline_proof": {"status": "validated", "at": "garbage"}}) is False
    monkeypatch.setattr(cfg_, "ML_REQUIRE_BASELINE_PROOF", False, raising=False)
    assert baseline_proof_ok(None) is True                      # switch off: the old behaviour

# ======================================================================
# statistical core: action gate, walk-forward purge/embargo, CUSUM, online challenger
# ======================================================================
def _sc_cfg(monkeypatch, **extra):
    """Fixed bracket (1% stop, RR 2, 0.18% round-trip cost) so every figure is hand-checkable."""
    vals = dict(OUTCOME_MAE_LOSS_PCT=1.0, OUTCOME_RR_TARGET=2.0, BRAIN_FEE_PCT=0.0006,
                BRAIN_SLIPPAGE_PCT=0.0003, OUTCOME_LOOKAHEAD_CANDLES=12, OUTCOME_FILL_DELAY_CANDLES=1,
                BRAIN_EV_GATE_P_THRESHOLD=0.85, BRAIN_EV_GATE_P5_FLOOR=-0.10,
                BRAIN_CUSUM_TARGET_WR=0.40, BRAIN_CUSUM_DRIFT_DELTA=0.15, BRAIN_CUSUM_THRESHOLD=8.0,
                CONFLUENCE_MIN_PCT=60.0, CONFLUENCE_MIN_ABS_SCORE=18.0)
    vals.update(extra)
    for k, v in vals.items():
        monkeypatch.setattr(brain_mod.cfg, k, v, raising=False)


def _sc_row(ts, win, score=5.0, pair="BTCUSD", key="vwap_buy", **kw):
    r = {"pair": pair, "alert_key": key, "direction": "buy", "entry_ts": int(ts), "score": score,
         "win": bool(win), "outcome_reason": "target_hit" if win else "stop_hit",
         "pct_move": 2.0 if win else -1.0, "votes": {"a": True}}
    r.update(kw)
    return r


def _sc_book(n=600, p_hi=0.65, p_lo=0.20, step=600, end_ago=10 * 86400, seed=3):
    """n resolved trades ending `end_ago` seconds ago; high scores (>=5) win more often."""
    rnd = random.Random(seed)
    t0 = int(time.time()) - end_ago - n * step
    rows = []
    for i in range(n):
        sc = rnd.uniform(0, 10)
        rows.append(_sc_row(t0 + i * step, rnd.random() < (p_hi if sc >= 5 else p_lo), score=sc))
    return rows


# ── rolling_walk_forward ───────────────────────────────────────────────
def test_walk_forward_needs_enough_rows_and_valid_folds(monkeypatch):
    _sc_cfg(monkeypatch)
    short = engine.rolling_walk_forward(_sc_book(n=50))
    assert short == {"valid": False, "error": "insufficient_data", "n": 50}
    # Every train row's outcome window spills past the cut -> nothing trainable -> no valid fold.
    none = engine.rolling_walk_forward(_sc_book(), lookahead_sec=10 ** 9)
    assert none["valid"] is False and none["error"] == "too_few_valid_folds" and none["n_folds"] == 0


def test_walk_forward_purges_train_and_embargoes_test(monkeypatch):
    import threshold_validation as tv
    _sc_cfg(monkeypatch)
    rows = _sc_book()
    ordered = sorted(rows, key=lambda r: r["entry_ts"])
    fold = len(ordered) // 6
    cuts = [ordered[fold * (i + 1)]["entry_ts"] for i in range(5)]
    look, emb = (1 + 12 + 1) * 900, 900
    seen_train, seen_test = [], []
    real_rec, real_ev = tv.recommend_threshold, tv.ev_and_kelly_for

    def spy_rec(train, **kw):
        seen_train.append(train)
        return real_rec(train, **kw)

    def spy_ev(test, *a, **kw):
        seen_test.append(test)
        return real_ev(test, *a, **kw)

    monkeypatch.setattr(tv, "recommend_threshold", spy_rec)
    monkeypatch.setattr(tv, "ev_and_kelly_for", spy_ev)
    out = tv.rolling_walk_forward(rows, n_folds=5)
    assert out["valid"] and seen_train and seen_test
    for train in seen_train:
        top = max(r["entry_ts"] for r in train)
        cut = min(c for c in cuts if c > top)                    # the fold this train set belongs to
        assert top + look < cut - emb                            # purge: no label reaches into the test period
        assert len(train) < fold * (cuts.index(cut) + 1)         # ...and some rows really were dropped
    for test in seen_test:
        low = min(r["entry_ts"] for r in test)
        cut = max(c for c in cuts if c <= low)
        assert low >= cut + emb                                  # embargo: first 15 minutes of the fold skipped


def test_walk_forward_pass_rate_is_the_share_of_positive_folds(monkeypatch):
    _sc_cfg(monkeypatch)
    good = engine.rolling_walk_forward(_sc_book(), n_folds=5)
    assert good["valid"] and good["oos_ev_mean"] > 0
    assert good["p_ev_positive"] == good["positive_fold_rate"] == 1.0
    # A book that loses after costs (WR 20% < 39.3% break-even) can never reach the 0.70 gate.
    bad = engine.rolling_walk_forward(_sc_book(p_hi=0.2, p_lo=0.2, seed=4), n_folds=5)
    assert (not bad["valid"]) or bad["p_ev_positive"] < 0.70


# ── _action_gate_check ────────────────────────────────────────────────
class _AuditOK:
    def can_run(self, name):
        return True, ""


def _gate(monkeypatch, rows=None, oos=0.90, ev=(0.95, 0.20), **kw):
    """Run the gate with the OOS and EV layers pinned, so each test isolates one layer."""
    import brain_enhanced as be
    _sc_cfg(monkeypatch)
    monkeypatch.setattr(be, "get_audit", lambda: _AuditOK())
    monkeypatch.setattr(engine, "rolling_walk_forward",
                        lambda rows, **k: {"valid": oos is not None, "p_ev_positive": oos})
    monkeypatch.setattr(engine, "ev_first_objective",
                        lambda rows, **k: {"valid": True, "p_ev_positive": ev[0], "ev_p5": ev[1]}
                        if ev else {"valid": False})
    return be.BrainEngineV2._action_gate_check(rows if rows is not None else _sc_book(n=150), **kw)


def test_action_gate_all_layers_pass_on_a_profitable_stable_book(monkeypatch):
    import brain_enhanced as be
    _sc_cfg(monkeypatch)
    monkeypatch.setattr(be, "get_audit", lambda: _AuditOK())
    g = be.BrainEngineV2._action_gate_check(_sc_book(), active_drift_keys=[])   # real OOS + EV, nothing pinned
    layers = ("data_quality", "oos_prediction", "profitability", "stability", "risk", "execution")
    assert {k: g[k] for k in layers} == dict.fromkeys(layers, True)
    assert g["actionable"] is True


def test_action_gate_data_and_oos_layers(monkeypatch):
    assert _gate(monkeypatch)["actionable"] is True                              # baseline for the cases below
    thin = _gate(monkeypatch, rows=_sc_book(n=99))
    assert thin["data_quality"] is False and thin["actionable"] is False         # 99 rows < 100
    assert _gate(monkeypatch, rows=_sc_book(n=100))["data_quality"] is True      # 100 is enough
    assert _gate(monkeypatch, oos=0.70)["oos_prediction"] is True                # boundary is >= 0.70
    low = _gate(monkeypatch, oos=0.69)
    assert low["oos_prediction"] is False and low["actionable"] is False
    assert _gate(monkeypatch, oos=None)["oos_prediction"] is False               # no valid walk-forward = no pass


def test_action_gate_profitability_thresholds(monkeypatch):
    assert _gate(monkeypatch, ev=(0.85, -0.09))["profitability"] is True         # p >= 0.85 and p5 > -0.10
    assert _gate(monkeypatch, ev=(0.84, 0.20))["profitability"] is False
    assert _gate(monkeypatch, ev=(0.95, -0.10))["profitability"] is False        # p5 must be strictly above the floor
    g = _gate(monkeypatch, ev=None)
    assert g["profitability"] is False and g["actionable"] is False              # no valid EV = not profitable


def test_action_gate_stability_prefers_the_persisted_alarm_set(monkeypatch):
    drift = [{"type": "cusum_drift", "alert": "vwap_buy"}]
    assert _gate(monkeypatch, active_drift_keys=["vwap_buy"])["stability"] is False
    # Authoritative: an empty persisted set means "no alarm" even if this report's recs mention drift.
    assert _gate(monkeypatch, active_drift_keys=[], recommendations=drift)["stability"] is True
    # Without the persisted set, fall back to this cycle's recommendation list.
    assert _gate(monkeypatch, recommendations=drift)["stability"] is False
    assert _gate(monkeypatch, recommendations=[{"type": "other"}])["stability"] is True
    assert _gate(monkeypatch)["stability"] is True


def test_action_gate_execution_needs_nonzero_costs(monkeypatch):
    assert _gate(monkeypatch)["execution"] is True
    monkeypatch.setattr(brain_mod.cfg, "BRAIN_FEE_PCT", 0.0, raising=False)
    import brain_enhanced as be
    g = be.BrainEngineV2._action_gate_check(_sc_book(n=150))
    assert g["execution"] is False and g["actionable"] is False


def test_action_gate_risk_trips_on_recent_streak_and_fails_closed_on_error(monkeypatch):
    now = int(time.time())
    book = _sc_book(n=150) + [_sc_row(now - 3600 + i * 60, False) for i in range(6)]   # 6 straight losses, last hour
    g = _gate(monkeypatch, rows=book)
    assert g["risk"] is False and g["risk_consecutive_losses"] == 6 and g["actionable"] is False
    assert _gate(monkeypatch)["risk"] is True                                          # old book: nothing in the window

    class _Boom:
        def __init__(self, **kw):
            pass

        def evaluate(self, rows):
            raise RuntimeError("redis down")

    monkeypatch.setattr(engine, "KillSwitch", _Boom)
    import brain_enhanced as be
    g = be.BrainEngineV2._action_gate_check(_sc_book(n=150))
    assert g["risk"] is False and "fail-closed" in g["risk_reason"] and g["actionable"] is False


# ── _shadow_weight_check ──────────────────────────────────────────────
def _shadow(n_a, n_b, win_a, win_b, move_a=2.0, move_b=2.0):
    rows = [{"entry_ts": 1000 + i, "votes": {"a": True, "b": False}, "win": win_a, "pct_move": move_a}
            for i in range(n_a)]
    rows += [{"entry_ts": 2000 + i, "votes": {"a": False, "b": True}, "win": win_b, "pct_move": move_b}
             for i in range(n_b)]
    return rows


def test_shadow_weight_check_vetoes_worse_weights_and_passes_thin_or_equal(monkeypatch):
    import brain_enhanced as be
    _sc_cfg(monkeypatch)
    check = be.BrainEngineV2._shadow_weight_check
    cur, new = {"a": 20.0, "b": 1.0}, {"a": 1.0, "b": 20.0}      # current keeps the 'a' rows, proposal keeps 'b'
    ok, why = check(_shadow(20, 20, True, False), cur, new)
    assert ok is False and "shadow WR 100%→0%" in why
    ok, why = check(_shadow(20, 20, True, True, move_a=2.0, move_b=0.5), cur, new)   # same WR, much lower EV
    assert ok is False and "shadow EV" in why
    ok, why = check(_shadow(20, 20, True, False), cur, cur)
    assert ok is True and "stable" in why
    ok, why = check(_shadow(10, 10, True, False), cur, new)      # fewer than 15 kept rows: cannot veto
    assert ok is True and "too thin" in why


# ── CUSUMDetector ─────────────────────────────────────────────────────
def test_cusum_detects_edge_decay_and_round_trips_its_state():
    from threshold_validation import CUSUMDetector
    det = CUSUMDetector(target_wr=0.40, drift_delta=0.15, threshold=8.0)
    fired = [det.update(False) for _ in range(30)]
    assert fired.index(True) == 24 and not any(fired[:24])        # 25th straight loss: 25 x 0.325 = 8.125 > 8
    ok = CUSUMDetector(target_wr=0.40, drift_delta=0.15, threshold=8.0)
    assert not any(ok.update(i % 2 == 0) for i in range(400))     # a 50% book sits above the 40% reference
    assert ok.status()["s_neg"] < 8.0 and ok.s_pos > 0            # only the decay side can alarm
    clone = CUSUMDetector.from_dict(det.to_dict())
    assert clone.to_dict() == det.to_dict() and clone.status()["drift_detected"] is True
    legacy = CUSUMDetector.from_dict({"s_neg": 1.0, "n": 4})      # old state without settings: old defaults
    assert (legacy.mu, legacy.delta, legacy.h) == (0.55, 0.10, 2.0)


# ── _check_cusum_drift ────────────────────────────────────────────────
class _CusumSdb:
    """Persists (watermark, state) per key the way load/save_cusum_bulk do, minus Redis."""
    def __init__(self, fail_load=False):
        self.store, self.fail_load, self.saves = {}, fail_load, 0

    async def load_cusum_bulk(self, keys):
        if self.fail_load:
            return None
        return {k: self.store.get(k, (0, None)) for k in keys}

    async def save_cusum_bulk(self, items):
        self.saves += 1
        for k, st, wm in items:
            self.store[k] = (wm, json.loads(json.dumps(st)))
        return True


def _cusum_engine(sdb):
    b = object.__new__(brain_mod.BrainCore)
    b.sdb, b._cusum_detectors = sdb, {}
    return b


def _cusum_rows(n, key="vwap_buy", pair="BTCUSD", t0=100000, win=False):
    return [{"pair": pair, "alert_key": key, "entry_ts": t0 + i * 900, "win": win} for i in range(n)]


def test_cusum_feeds_each_outcome_once_across_replays_and_restarts(monkeypatch):
    _sc_cfg(monkeypatch)
    sdb = _CusumSdb()
    rows = _cusum_rows(10)
    eng = _cusum_engine(sdb)
    assert asyncio.run(eng._check_cusum_drift(rows)) == []
    wm, st = sdb.store["vwap_buy"]
    assert st["n"] == 10 and wm == rows[-1]["entry_ts"]
    assert st["seen"] == sorted(f"BTCUSD|{r['entry_ts']}" for r in rows)
    asyncio.run(eng._check_cusum_drift(rows))                                    # same window, same process
    assert sdb.store["vwap_buy"][1]["n"] == 10
    asyncio.run(_cusum_engine(sdb)._check_cusum_drift(rows))                     # same window, fresh process
    assert sdb.store["vwap_buy"][1]["n"] == 10
    asyncio.run(_cusum_engine(sdb)._check_cusum_drift(rows + _cusum_rows(3, t0=200000)))
    assert sdb.store["vwap_buy"][1]["n"] == 13                                   # only the 3 new ones


def test_cusum_late_resolving_trade_on_another_pair_is_not_dropped(monkeypatch):
    _sc_cfg(monkeypatch)
    sdb = _CusumSdb()
    a, b = _cusum_rows(1, pair="BTCUSD"), _cusum_rows(1, pair="ETHUSD")          # same entry_ts, different pair
    assert a[0]["entry_ts"] == b[0]["entry_ts"]
    asyncio.run(_cusum_engine(sdb)._check_cusum_drift(a))                         # ETH has not resolved yet
    asyncio.run(_cusum_engine(sdb)._check_cusum_drift(a + b))                     # it resolves a run later
    assert sdb.store["vwap_buy"][1]["n"] == 2                                     # a timestamp-only watermark would give 1


def test_cusum_alarm_fires_once_threshold_crossed_and_keeps_consuming(monkeypatch):
    _sc_cfg(monkeypatch)
    sdb = _CusumSdb()
    alerts = asyncio.run(_cusum_engine(sdb)._check_cusum_drift(_cusum_rows(30)))
    assert [a["type"] for a in alerts] == ["cusum_drift"] and alerts[0]["n"] == 25   # one alert, at the crossing
    st = sdb.store["vwap_buy"][1]
    assert st["n"] == 30 and len(st["seen"]) == 30                                # rows 26-30 are consumed too
    assert st["s_neg"] > st["h"] == 8.0

def test_cusum_legacy_watermark_state_and_setting_rebase(monkeypatch):
    _sc_cfg(monkeypatch)
    rows = _cusum_rows(6)                                                         # ts 100000 .. 104500
    # Legacy state (no seen-list): everything at or below the watermark counts as consumed.
    sdb = _CusumSdb()
    sdb.store["vwap_buy"] = (rows[2]["entry_ts"], {"mu": 0.40, "delta": 0.15, "h": 8.0, "s_pos": 0.0,
                                                   "s_neg": 1.0, "n": 3})
    asyncio.run(_cusum_engine(sdb)._check_cusum_drift(rows))
    assert sdb.store["vwap_buy"][1]["n"] == 3 + 3                                 # rows 3..5 only
    # the row sitting exactly on the watermark counts as consumed and is remembered, so it is never re-fed
    assert sdb.store["vwap_buy"][1]["seen"] == sorted(f"BTCUSD|{r['entry_ts']}" for r in rows)
    # State built under the old 55% / h=2 settings is re-based once and its alarm cleared.
    sdb2 = _CusumSdb()
    sdb2.store["vwap_buy"] = (rows[0]["entry_ts"], {"mu": 0.55, "delta": 0.10, "h": 2.0, "s_pos": 0.0,
                                                    "s_neg": 5.0, "n": 50, "seen": [f"BTCUSD|{rows[0]['entry_ts']}"]})
    asyncio.run(_cusum_engine(sdb2)._check_cusum_drift(rows[:2]))                 # one new loss
    st = sdb2.store["vwap_buy"][1]
    assert (st["mu"], st["delta"], st["h"]) == (0.40, 0.15, 8.0)
    assert st["n"] == 51 and st["s_neg"] == pytest.approx(0.325)                  # cleared, then +0.325


def test_cusum_skips_the_cycle_when_redis_read_fails(monkeypatch):
    _sc_cfg(monkeypatch)
    sdb = _CusumSdb(fail_load=True)
    assert asyncio.run(_cusum_engine(sdb)._check_cusum_drift(_cusum_rows(30))) == []
    assert sdb.saves == 0 and sdb.store == {}                                     # no fake-zero watermark replay


# ── online challenger ─────────────────────────────────────────────────
def _champ(trained_at=1000, beta=None):
    return {"valid": True, "trained_at": trained_at, "feature_names": ["vote:a"], "scaler": None,
            "beta": beta if beta is not None else [0.0] * 7}      # intercept + vote:a + 4 sessions + direction


def _orow(ts, win):
    return {"entry_ts": int(ts), "win": bool(win), "votes": {"a": True}, "session": "ny", "direction": "buy"}


def test_online_challenger_requires_a_valid_champion():
    from threshold_models import online_challenger_step
    out = online_challenger_step(None, None, [_orow(5000, True)], 100000)
    assert out == {"state": None, "summary": {"status": "no_champion"}}
    out = online_challenger_step(None, {"valid": False, "beta": [0.0] * 7, "feature_names": ["vote:a"]},
                                 [_orow(5000, True)], 100000)
    assert out["summary"]["status"] == "no_champion"


def test_online_challenger_only_learns_from_resolved_trades_and_never_twice():
    from threshold_models import online_challenger_step
    now, lag = 100000, 14400                                      # cutoff 85600
    rows = [_orow(500, True),                                     # before the champion was trained: ignored
            _orow(85600, True), _orow(85601, True)]               # exactly at the cutoff: used; 1s later: too fresh
    out = online_challenger_step(None, _champ(), rows, now, lag_sec=lag)
    s = out["summary"]
    assert s["n_new"] == 1 and s["n_updates"] == 1 and out["state"]["last_ts"] == 85600
    again = online_challenger_step(out["state"], _champ(), rows, now, lag_sec=lag)   # same rows, next run
    assert again["summary"]["n_new"] == 0 and again["summary"]["n_updates"] == 1
    later = online_challenger_step(again["state"], _champ(), rows, now + 3600, lag_sec=lag)
    assert later["summary"]["n_new"] == 1 and later["summary"]["n_updates"] == 2     # the 85601 row has now aged in


def test_online_challenger_verdict_needs_min_eval_and_a_clear_gap():
    from threshold_models import online_challenger_step
    from plan_replay import BLOCK_SEC
    now = 10 ** 7

    def rows(n, f):
        return [_orow(5000 + i * BLOCK_SEC, f(i)) for i in range(n)]

    few = online_challenger_step(None, _champ(), rows(59, lambda i: True), now, min_eval=60)["summary"]
    assert few["status"] == "insufficient" and few["n_eval"] == 59 and "mean_brier_gain" not in few
    exact = online_challenger_step(None, _champ(), rows(60, lambda i: True), now, min_eval=60)["summary"]
    assert exact["n_eval"] == 60 and exact["status"] != "insufficient"            # the 60th pair is enough
    # Champion says ~12%, trades keep winning: the online copy adapts and is measurably better.
    low = _champ(beta=[-2.0] + [0.0] * 6)
    better = online_challenger_step(None, low, rows(80, lambda i: True), now, min_eval=60)["summary"]
    assert better["status"] == "online_better" and better["lo"] > 0 and better["n_eval"] == 80
    # Champion is calibrated at 50% and outcomes alternate: chasing the last result only hurts.
    worse = online_challenger_step(None, _champ(), rows(80, lambda i: i % 2 == 0), now, min_eval=60)["summary"]
    assert worse["status"] == "batch_better" and worse["hi"] < 0


def test_online_challenger_drift_cap_restart_and_retrained_champion():
    from threshold_models import online_challenger_step
    now = 10 ** 6
    rows = [_orow(5000 + i * 900, True) for i in range(40)]
    big = online_challenger_step(None, _champ(beta=[-2.0] + [0.0] * 6), rows, now, max_drift=1e-6)["summary"]
    assert big["max_coef_drift"] > 0 and big["drift_ok"] is False
    first = online_challenger_step(None, _champ(), rows, now)
    assert first["summary"]["drift_ok"] is True
    # Past max_age the online copy is thrown away and restarted from the champion.
    restart = online_challenger_step(first["state"], _champ(), rows, now + 15 * 86400, max_age_sec=14 * 86400)
    assert restart["state"]["started_at"] == now + 15 * 86400
    # A retrained champion is appended to history and reported as the one being served.
    cont = online_challenger_step(first["state"], _champ(trained_at=9000), rows, now + 3600)
    assert len(cont["state"]["history"]) == 2 and cont["summary"]["served_trained_at"] == 9000
    assert cont["summary"]["base_trained_at"] == 1000


def test_online_model_is_served_only_after_promotion():
    from threshold_models import online_challenger_step, online_model_for_serving
    out = online_challenger_step(None, _champ(), [_orow(5000 + i * 900, i % 3 == 0) for i in range(30)], 10 ** 6)
    st = out["state"]
    assert online_model_for_serving(st) is None and online_model_for_serving(None) is None
    st = dict(st, promoted=True, promoted_at=777)
    m = online_model_for_serving(st)
    assert m["provenance"] == "online" and m["trained_at"] == 777 and m["base_trained_at"] == 1000
    assert m["beta"] == st["beta"] and m["beta"] is not st["beta"]
    assert online_model_for_serving(dict(st, beta=[0.0, 1.0])) is None            # length mismatch: refuse

# ======================================================================
# win-rate prior, drift scope, skipped-signal study (Part 5)
# ======================================================================
def _beta_sf(a, b, t, n=40000):
    """P(p >= t) for Beta(a, b), by Simpson integration of the density (independent of the code under test)."""
    import math
    lg = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)

    def f(x):
        return 0.0 if x <= 0 or x >= 1 else math.exp(lg + (a - 1) * math.log(x) + (b - 1) * math.log1p(-x))

    h = (1 - t) / n
    s = f(t) + f(1 - 1e-12) + sum((4 if i % 2 else 2) * f(t + i * h) for i in range(1, n))
    return s * h / 3


def test_shrunk_posterior_matches_numerical_integration_and_pulls_toward_the_pool():
    t = 0.3933
    flat = engine.shrunk_prob_wr_at_least(7, 13, t)
    assert flat == engine.prob_wr_at_least(7, 13, t) == pytest.approx(_beta_sf(8, 14, t), abs=1e-6)
    assert engine.shrunk_prob_wr_at_least(7, 13, t, 0.26, 0.0) == flat      # zero strength: no borrowing
    assert engine.shrunk_prob_wr_at_least(7, 13, t, None, 10.0) == flat     # no pooled rate: no borrowing
    bad = engine.shrunk_prob_wr_at_least(7, 13, t, 0.26, 10.0)              # 3 wins + 7 losses of pseudo-trades
    good = engine.shrunk_prob_wr_at_least(7, 13, t, 0.56, 10.0)             # 6 wins + 4 losses
    assert bad == pytest.approx(_beta_sf(10, 20, t), abs=1e-6) and good == pytest.approx(_beta_sf(13, 17, t), abs=1e-6)
    assert bad < flat < good
    # A key that almost never wins (3%): the win pseudo-count rounds to 0 but is floored at 1 (the flat Beta(1, 1)
    # minimum), so 3 wins + 7 losses become Beta(4, 17). A zero floor would drop one real win from the count.
    assert engine.shrunk_prob_wr_at_least(3, 7, t, 0.03, 10.0) == pytest.approx(_beta_sf(4, 17, t), abs=1e-6)
    # The live decision: 8 wins in 20 (40%) passes the 20% bar alone, but not for a key that wins 14% overall.
    assert engine.shrunk_prob_wr_at_least(8, 12, t) >= 0.20 > engine.shrunk_prob_wr_at_least(8, 12, t, 0.14, 10.0)


def test_curve_pooled_wr_reads_the_whole_key_not_one_bucket():
    assert engine.curve_pooled_wr({"buckets": [{"n": 40, "observed": 0.5}, {"n": 60, "observed": 0.3}]}) == (
        pytest.approx(0.38), 100)
    for bad in (None, {}, {"buckets": []}, {"buckets": [{"n": 0, "observed": 0.5}]}, {"buckets": [{"n": "x"}]}):
        assert engine.curve_pooled_wr(bad) == (None, 0)


def test_action_gate_lists_failed_layers_and_per_key_scope_for_reenables(monkeypatch):
    from brain_recommend_full import drift_scope_allows_reenable as ok
    assert _gate(monkeypatch)["failed_layers"] == []
    assert _gate(monkeypatch, active_drift_keys=["a"])["failed_layers"] == ["stability"]
    assert _gate(monkeypatch, oos=0.5, active_drift_keys=["a"])["failed_layers"] == ["oos_prediction", "stability"]
    gate = {"failed_layers": ["stability"]}
    rec = {"pending_action": "enable", "alert": "vwap_buy"}
    assert ok(rec, gate, ["other_key"], False, "per_key") is True            # drift elsewhere only
    assert ok(rec, gate, ["vwap_buy"], False, "per_key") is False            # its own alarm still blocks
    assert ok(rec, gate, ["other_key"], False, "global") is False            # old behaviour
    assert ok(rec, {"failed_layers": ["stability", "risk"]}, [], False, "per_key") is False   # another layer failed
    assert ok(rec, {"failed_layers": ["oos_prediction"]}, [], False, "per_key") is False
    assert ok(rec, gate, ["other_key"], True, "per_key") is False            # CUSUM state unreadable: stay closed
    assert ok(dict(rec, pending_action="disable"), gate, [], False, "per_key") is False
    assert ok({"alert": "vwap_buy"}, gate, [], False, "per_key") is False         # no pending action at all
    assert ok(rec, dict(gate, disabled=True), [], False, "per_key") is False
    assert ok(rec, gate, None, False, "per_key") is True


def _sig(win, reason=None, rej=None):
    r = {"win": win, "outcome_reason": "target_hit" if win else "stop_hit", "pct_move": 2.0 if win else -1.0}
    if reason:
        r["reason"] = reason
    if rej:
        r["rejection_reason"] = rej
    return r


def test_skipped_signal_study_precision_opportunity_loss_and_followable_gap(monkeypatch):
    from threshold_quality import skipped_signal_study
    _sc_cfg(monkeypatch)                                          # 1% stop, RR 2, 0.18% costs: +1.82 / -1.18
    real = [_sig(True)] * 3 + [_sig(False)] * 7
    shadow = [_sig(True, rej="hypothesis_veto")] * 2 + [_sig(False, rej="hypothesis_veto")] * 8
    cand = [_sig(True, "ignored_cooldown"), _sig(False, "ignored_open_trade"), _sig(True, "skipped_active")]
    st = skipped_signal_study(real, shadow, cand, min_n=20)
    sup = st["suppression"]["hypothesis_veto"]
    assert sup["n"] == 10 and sup["precision"] == pytest.approx(0.8) and sup["opportunity_loss"] == pytest.approx(0.2)
    assert sup["mean_net"] == pytest.approx((2 * 1.82 - 8 * 1.18) / 10)
    assert st["suppression_total"]["n"] == 10
    assert st["recorded"]["net_ev"] == pytest.approx((3 * 1.82 - 7 * 1.18) / 10)
    fo = st["followable"]                                         # skipped_active is NOT something a follower saw
    assert fo["n"] == 12 and fo["extra_n"] == 2 and fo["wins"] == 4
    assert fo["gap_ev"] == pytest.approx((4 * 1.82 - 8 * 1.18) / 12 - (3 * 1.82 - 7 * 1.18) / 10)
    assert st["candidates"]["skipped_active"]["n"] == 1 and st["candidates"]["ignored_cooldown"]["wins"] == 1
    assert skipped_signal_study(real, [], [], min_n=20)["valid"] is False
    assert "followable" not in skipped_signal_study([], [], cand)         # nothing Recorded: no gap to report
    ungraded = skipped_signal_study(real, [], [{"reason": "ignored_cooldown", "win": None}])
    assert ungraded["candidates"] == {} and ungraded["valid"] is False   # an ungraded row is not a result


def test_skipped_signal_report_lines_flag_thin_samples_and_stay_quiet_without_data(monkeypatch):
    from brain_report import _skipped_signal_lines
    from threshold_quality import skipped_signal_study
    _sc_cfg(monkeypatch)
    assert _skipped_signal_lines(None) == [] and _skipped_signal_lines({"valid": False}) == []
    real = [_sig(True)] * 30 + [_sig(False)] * 30
    shadow = [_sig(False, rej="calibration_gate")] * 25 + [_sig(True, rej="run_cap")] * 3
    cand = [_sig(True, "ignored_open_trade")] * 4
    lines = _skipped_signal_lines(skipped_signal_study(real, shadow, cand, min_n=20))
    text = "\n".join(lines)
    assert "Recorded trades: n=60" in text and "Followable book" in text and "overstated" in text
    assert "calibration gate: n=25, would have lost 100%, would have won 0%" in text
    assert "run cap: n=3" in text and "(thin: under 20)" in text.split("run cap: n=3")[1].splitlines()[0]
    assert "ignored open trade: n=4" in text and "(thin: under 20)" in text.split("ignored open trade")[1].splitlines()[0]
    assert "a negative net means the suppression saved money" in text


def test_win_rate_filter_verdict_leans_on_the_alert_keys_overall_rate(monkeypatch):
    import alerts as alerts_mod
    for k, v in dict(WIN_RATE_PRIOR_STRENGTH=10.0, WIN_RATE_PRIOR_MIN_POOLED_N=50,
                     WIN_RATE_FILTER_MIN_PROB=0.20).items():
        monkeypatch.setattr(brain_mod.cfg, k, v, raising=False)
    verdict, t = alerts_mod._posterior_win_rate_verdict, 0.3933

    def curve(wr, n=100):
        return {"buckets": [{"n": n, "observed": wr}]}

    assert verdict(0.40, 20, t, None) is None                                # 8/20, no pool: passes (P 0.55)
    blocked = verdict(0.40, 20, t, curve(0.14))                              # same 8/20, key wins 14% overall
    assert blocked[0] == 0.40 and "pulled toward this alert's overall 14% (n=100)" in blocked[1]
    assert "only 13% chance" in blocked[1] and "need >= 20%" in blocked[1]
    assert verdict(0.40, 20, t, curve(0.14, n=40)) is None                   # curve rests on < 50 outcomes: ignored
    assert verdict(0.25, 20, t, None) is not None                            # 5/20 alone: blocked (P 0.11)
    assert verdict(0.25, 20, t, curve(0.56)) is None                         # ...but not for a key that wins 56% overall
    assert verdict(0.40, 20, t, curve(0.14, n=50)) is not None                # exactly 50 outcomes: the pool counts
    p = engine.shrunk_prob_wr_at_least(8, 12, t, 0.14, 10.0)
    monkeypatch.setattr(brain_mod.cfg, "WIN_RATE_FILTER_MIN_PROB", p, raising=False)
    assert verdict(0.40, 20, t, curve(0.14)) is None                         # exactly on the bar passes (>=)
    monkeypatch.setattr(brain_mod.cfg, "WIN_RATE_FILTER_MIN_PROB", 0.20, raising=False)
    monkeypatch.setattr(brain_mod.cfg, "WIN_RATE_PRIOR_STRENGTH", 0.0, raising=False)
    assert verdict(0.25, 20, t, curve(0.56))[1].count("pulled toward") == 0  # no borrowing, and the note says none
    assert verdict(0.40, 20, t, curve(0.14)) is None                         # strength 0: the old flat prior
    assert verdict(0.25, 20, t, curve(0.56)) is not None





# ======================================================================
# Calibration audit, batch 1: tie-safe ML calibration buckets
# ======================================================================
def _assert_curve_is_sound(curve, preds, hi_edge=1.0):
    """Ascending, contiguous, no zero-width bucket, and every bucket holds exactly
    the predictions the lookup range [lo, hi) (last bucket also hi) assigns to it."""
    b = curve["buckets"]
    assert b and b[0]["lo"] == 0.0 and b[-1]["hi"] == hi_edge
    for i, bk in enumerate(b):
        assert bk["lo"] < bk["hi"]                                   # no zero-width bucket
        if i:
            assert bk["lo"] == b[i - 1]["hi"]                        # contiguous, ascending
            assert bk["predicted"] >= b[i - 1]["predicted"]          # (stored rounded to 4dp)
    assert sum(bk["n"] for bk in b) == len(preds) == curve["n"]
    for i, bk in enumerate(b):
        last = i == len(b) - 1
        inside = [p for p in preds if bk["lo"] <= p < bk["hi"] or (last and p == bk["hi"])]
        assert len(inside) == bk["n"]                                # lookup sees ALL of the bucket's rows


def test_ml_curve_ties_stay_in_one_bucket():
    # 12 x 0.2 then 18 x 0.7: equal-frequency slicing (chunk 10) used to cut the 0.2 run 10/2.
    preds = [0.2] * 12 + [0.7] * 18
    labels = [i < 3 for i in range(12)] + [i < 12 for i in range(18)]
    curve = engine.build_ml_calibration_curve(preds, labels, n_bins=3, min_sample=10)
    assert [bk["n"] for bk in curve["buckets"]] == [12, 18]
    assert [bk["observed"] for bk in curve["buckets"]] == [0.25, round(12 / 18, 4)]
    _assert_curve_is_sound(curve, preds)


def test_ml_curve_all_identical_predictions_is_one_bucket():
    preds = [0.4] * 50
    labels = [i % 2 == 0 for i in range(50)]
    curve = engine.build_ml_calibration_curve(preds, labels, n_bins=10, min_sample=5)
    assert len(curve["buckets"]) == 1
    bk = curve["buckets"][0]
    assert (bk["lo"], bk["hi"], bk["n"], bk["trusted"]) == (0.0, 1.0, 50, True)
    assert engine.ml_calibration_lookup(curve, 0.4, min_sample=5) == (0.5, "ok")
    assert engine.ml_calibration_lookup(curve, 0.0, min_sample=5) == (0.5, "ok")
    assert engine.ml_calibration_lookup(curve, 1.0, min_sample=5) == (0.5, "ok")


def test_ml_curve_random_heavy_ties_invariants():
    for seed in range(25):
        rnd = random.Random(seed)
        levels = [round(rnd.random(), 3) for _ in range(rnd.randint(1, 12))]
        preds = [rnd.choice(levels) for _ in range(rnd.randint(30, 300))]
        labels = [rnd.random() < 0.5 for _ in preds]
        curve = engine.build_ml_calibration_curve(preds, labels, n_bins=10, min_sample=10)
        assert curve["buckets"], seed
        _assert_curve_is_sound(curve, preds)


def test_ml_lookup_at_exact_bucket_boundaries():
    preds = [0.2] * 20 + [0.8] * 20
    labels = [i < 4 for i in range(20)] + [i < 16 for i in range(20)]     # observed 0.2 / 0.8
    curve = engine.build_ml_calibration_curve(preds, labels, n_bins=2, min_sample=10)
    edge = curve["buckets"][0]["hi"]
    assert edge == curve["buckets"][1]["lo"] == 0.5
    look = lambda p: engine.ml_calibration_lookup(curve, p, min_sample=10)
    assert look(0.0) == (0.2, "ok")
    assert look(0.2) == (0.2, "ok")
    assert look(0.49999) == (0.2, "ok")
    assert look(edge) == (0.8, "ok")                  # a boundary value belongs to the UPPER bucket
    assert look(0.8) == (0.8, "ok")
    assert look(1.0) == (0.8, "ok")                   # top edge is inclusive
    assert look(1.0001) == (None, "out_of_range_fail_open")
    assert look(-0.0001) == (None, "out_of_range_fail_open")


def test_ml_curve_rounding_never_moves_an_edge_across_data():
    # 0.12341 / 0.12343 are only 2e-5 apart: a 4-decimal midpoint (0.1234) would sit BELOW 0.12341.
    preds = [0.12341] * 15 + [0.12343] * 15
    labels = [i < 5 for i in range(15)] + [i < 10 for i in range(15)]
    curve = engine.build_ml_calibration_curve(preds, labels, n_bins=2, min_sample=10)
    assert [bk["n"] for bk in curve["buckets"]] == [15, 15]
    _assert_curve_is_sound(curve, preds)
    assert engine.ml_calibration_lookup(curve, 0.12341, 10)[0] == round(5 / 15, 4)
    assert engine.ml_calibration_lookup(curve, 0.12343, 10)[0] == round(10 / 15, 4)


def test_ml_curve_min_sample_and_nonfinite_handling():
    assert engine.build_ml_calibration_curve([0.5] * 9, [True] * 9, min_sample=10)["buckets"] == []
    assert engine.build_ml_calibration_curve([0.5] * 10, [True] * 9, min_sample=10)["buckets"] == []   # length mismatch
    preds = [float("nan")] * 5 + [0.3] * 10 + [0.6] * 10
    labels = [True] * 5 + [False] * 10 + [True] * 10
    curve = engine.build_ml_calibration_curve(preds, labels, n_bins=5, min_sample=10)
    assert curve["n"] == 20 and [bk["n"] for bk in curve["buckets"]] == [10, 10]
    # NaNs pushing the usable sample under the minimum -> no curve, never a half-built one
    thin = engine.build_ml_calibration_curve([float("nan")] * 8 + [0.5] * 5, [True] * 13, min_sample=10)
    assert thin["buckets"] == [] and thin["ece"] is None


def test_confluence_curve_ties_all_identical_and_boundaries():
    rows = [{"alert_key": "k", "conf_pct": 60.0, "win": i % 3 == 0} for i in range(40)]
    one = engine.build_calibration_curves(rows, bucket_pct=5.0, min_sample=10)["curves"]["k"]
    assert len(one["buckets"]) == 1 and (one["buckets"][0]["lo"], one["buckets"][0]["hi"]) == (0.0, 100.0)
    # 12 x 55 then 18 x 70 -> chunk size 10 must not cut the 55 run
    rows = [{"alert_key": "k", "conf_pct": 55.0, "win": i < 3} for i in range(12)] + \
           [{"alert_key": "k", "conf_pct": 70.0, "win": i < 12} for i in range(18)]
    curve = engine.build_calibration_curves(rows, bucket_pct=33.4, min_sample=10)["curves"]["k"]
    assert [bk["n"] for bk in curve["buckets"]] == [12, 18]
    ok_lo, wr_lo, _ = calibration_gate_decision(curve, 55.0, target_wr=0.5, min_sample=10)
    assert wr_lo == 0.25
    edge = curve["buckets"][0]["hi"]
    assert calibration_gate_decision(curve, edge, target_wr=0.5, min_sample=10)[1] == round(12 / 18, 4)
    # near-identical conf_pct values: 2-decimal rounding must not move the edge across data
    rows = [{"alert_key": "k", "conf_pct": 70.001, "win": True} for _ in range(15)] + \
           [{"alert_key": "k", "conf_pct": 70.003, "win": False} for _ in range(15)]
    c2 = engine.build_calibration_curves(rows, bucket_pct=50.0, min_sample=10)["curves"]["k"]
    assert [bk["n"] for bk in c2["buckets"]] == [15, 15]
    assert calibration_gate_decision(c2, 70.001, 0.5, min_sample=10)[1] == 1.0
    assert calibration_gate_decision(c2, 70.003, 0.5, min_sample=10)[1] == 0.0


# ======================================================================
# Calibration audit, batch 2: live / shadow / mixed separation
# ======================================================================
def _pop_rows(ak, n, p_win, seed, lo=50.0, hi=90.0, rejection=None):
    rnd = random.Random(seed)
    rows = [{"alert_key": ak, "conf_pct": rnd.uniform(lo, hi), "win": rnd.random() < p_win} for _ in range(n)]
    if rejection:
        for r in rows:
            r["rejection_reason"] = rejection
    return rows


def test_populations_are_built_separately_with_live_only_counts_and_wilson():
    live = _pop_rows("k", 60, 0.20, 1)
    shadow = _pop_rows("k", 400, 0.80, 2)
    pay = engine.build_calibration_populations(live, shadow, bucket_pct=50.0, min_sample=15)
    assert pay["schema_version"] == engine.CALIBRATION_SCHEMA_VERSION and pay["population"] == "live"
    live_curve = pay["curves"]["k"]
    assert live_curve["n"] == 60 and sum(b["n"] for b in live_curve["buckets"]) == 60      # no shadow row counted
    assert pay["shadow"]["curves"]["k"]["n"] == 400
    assert pay["mixed"]["population"] == "MIXED_RESEARCH_ONLY" and pay["mixed"]["curves"]["k"]["n"] == 460
    assert pay["n_rows"] == {"live": 60, "shadow": 400}
    for b in live_curve["buckets"]:                                                         # Wilson from live wins/n only
        wins = round(b["observed"] * b["n"])
        lo, hi, _ = engine.wilson_ci(wins, b["n"])
        assert (b["wilson_lo"], b["wilson_hi"]) == (round(lo, 4), round(hi, 4))
    assert max(b["observed"] for b in live_curve["buckets"]) < 0.5                          # live 20% WR, not pulled up by shadow 80%
    assert min(b["observed"] for b in pay["shadow"]["curves"]["k"]["buckets"]) > 0.5


def test_shadow_cannot_make_the_live_gate_more_confident_or_create_a_live_curve():
    # key has only 10 live rows (< min_sample) but 300 shadow rows: no live curve may exist.
    pay = engine.build_calibration_populations(_pop_rows("thin", 10, 0.9, 3), _pop_rows("thin", 300, 0.9, 4), min_sample=15)
    assert "thin" not in pay["curves"] and "thin" in pay["shadow"]["curves"]
    curves, status = engine.extract_live_gate_curves(pay)
    assert curves == {} and status == "no_curves"                                          # gate sees no curve -> fails open
    # live data says "bad" (15% WR, n=80); shadow says "great": the gate must still block on the live evidence.
    pay = engine.build_calibration_populations(_pop_rows("k", 80, 0.15, 5), _pop_rows("k", 800, 0.85, 6), bucket_pct=100.0, min_sample=15)
    curves, status = engine.extract_live_gate_curves(pay)
    assert status == "ok"
    ok, cal_wr, _ = engine.calibration_gate_decision(curves["k"], 70.0, target_wr=0.5, min_sample=15, slack=0.05)
    assert ok is False and cal_wr < 0.3
    merged = engine.build_calibration_curves(_pop_rows("k", 80, 0.15, 5), bucket_pct=100.0, min_sample=15,
                                             shadow_rows=_pop_rows("k", 800, 0.85, 6))
    assert merged["population"] == "MIXED_RESEARCH_ONLY"                                    # the old merge is now labelled
    assert engine.calibration_gate_decision(merged["curves"]["k"], 70.0, 0.5, min_sample=15)[0] is True   # old behaviour: gate was bypassed


def test_calibration_gate_rejected_shadow_rows_excluded_from_shadow_and_mixed_only():
    live = _pop_rows("k", 40, 0.5, 7)
    sh = _pop_rows("k", 50, 0.5, 8) + _pop_rows("k", 30, 0.5, 9, rejection="calibration_gate")
    pay = engine.build_calibration_populations(live, sh, bucket_pct=100.0, min_sample=15)
    assert pay["shadow"]["curves"]["k"]["n"] == 50 and pay["mixed"]["curves"]["k"]["n"] == 90 and pay["curves"]["k"]["n"] == 40
    ctx_only = [{"alert_key": "k", "conf_pct": 60.0, "win": True, "context": {"rejection_reason": "calibration_gate"}}]
    assert engine.filter_shadow_rows_for_calibration(ctx_only) == []


def test_extract_live_gate_curves_fails_open_for_every_non_live_payload():
    live = _pop_rows("k", 60, 0.5, 1)
    good = engine.build_calibration_populations(live, _pop_rows("k", 60, 0.5, 2), min_sample=15)
    assert engine.extract_live_gate_curves(good)[1] == "ok" and "k" in engine.extract_live_gate_curves(good)[0]
    assert engine.extract_live_gate_curves(None) == ({}, "no_payload")
    assert engine.extract_live_gate_curves({}) == ({}, "no_payload")
    legacy = {"curves": good["curves"], "ece_mean": 0.1, "built_at": 1}                    # schema 1: merged, unlabelled
    assert engine.extract_live_gate_curves(legacy) == ({}, "legacy_payload_unlabelled")
    for pop in ("shadow", "MIXED_RESEARCH_ONLY", "unlabelled", None):
        bad = dict(good, population=pop)
        curves, status = engine.extract_live_gate_curves(bad)
        assert curves == {} and status.startswith("population_not_live")
    mixed_as_top = dict(good, curves=good["mixed"]["curves"], population="MIXED_RESEARCH_ONLY")
    assert engine.extract_live_gate_curves(mixed_as_top)[0] == {}
    assert engine.extract_live_gate_curves(dict(good, curves={}, status="INSUFFICIENT_SAMPLES")) == ({}, "INSUFFICIENT_SAMPLES")
    # no curve -> gate lets the alert through and reports no probability
    assert engine.calibration_gate_decision({}, 70.0, 0.5) == (True, None, "no_curve")


def test_legacy_payload_migration_never_promotes_merged_curves_to_live():
    old = engine.build_calibration_curves(_pop_rows("k", 60, 0.5, 1), min_sample=15, shadow_rows=_pop_rows("k", 60, 0.5, 2))
    old.pop("population")                                                                    # what a schema-1 blob looks like
    old["stream_cursors"] = {"real": "5-0", "shadow": "9-0"}
    mig = engine.migrate_legacy_calibration_payload(old)
    assert mig["schema_version"] == 2 and mig["curves"] == {} and mig["built_at"] == 0
    assert mig["status"] == "MIGRATION_REBUILD_REQUIRED"
    assert mig["stream_cursors"] == {"real": "5-0", "shadow": "9-0"}
    assert mig["migrated_from"]["n_alert_keys"] == 1 and mig["migrated_from"]["schema_version"] == 1
    assert engine.extract_live_gate_curves(mig)[0] == {}
    assert engine.migrate_legacy_calibration_payload(None)["curves"] == {}


def test_population_fold_routes_rows_to_the_right_population_only():
    live = _pop_rows("k", 120, 0.5, 1)
    pay = engine.build_calibration_populations(live, _pop_rows("k", 120, 0.5, 2), bucket_pct=50.0, min_sample=15)
    n_live, n_shadow, n_mixed = pay["curves"]["k"]["n"], pay["shadow"]["curves"]["k"]["n"], pay["mixed"]["curves"]["k"]["n"]
    new_live, new_shadow = _pop_rows("k", 10, 0.5, 3), _pop_rows("k", 25, 0.5, 4)
    got = engine.fold_outcomes_into_calibration_populations(pay, new_live, new_shadow, min_sample=15)
    assert got == {"live": 10, "shadow": 25, "mixed": 35}
    assert pay["curves"]["k"]["n"] == n_live + 10                                            # shadow never touches live
    assert pay["shadow"]["curves"]["k"]["n"] == n_shadow + 25
    assert pay["mixed"]["curves"]["k"]["n"] == n_mixed + 35
    rej = _pop_rows("k", 5, 0.5, 5, rejection="calibration_gate")
    assert engine.fold_outcomes_into_calibration_populations(pay, [], rej)["shadow"] == 0
    # a payload without shadow/mixed sections (e.g. migrated) folds live rows only, no crash
    bare = {"curves": pay["curves"]}
    assert engine.fold_outcomes_into_calibration_populations(bare, new_live, new_shadow)["shadow"] == 0


# ── batch 2 wiring: refresh / fold / cache against a fake Redis ──────────
def _calib_engine(r):
    import brain
    cls = [c for n, c in vars(brain).items() if isinstance(c, type) and hasattr(c, "maybe_refresh_calibration")][0]
    eng = cls.__new__(cls)
    eng.sdb = _FakeSDB(r)
    eng._calib_cache = None
    eng._calib_cache_ts = 0.0
    return eng


def _shadow_outcome(conf, win, ts, rejection=""):
    d = _outcome(conf, win, ts)
    d["rejection_reason"] = rejection
    return d


def test_refresh_builds_separate_populations_and_fold_routes_by_stream(monkeypatch):
    import brain, logging
    from bot_config import cfg, json_loads
    monkeypatch.setattr(brain, "_rc", lambda r: r)
    monkeypatch.setattr(cfg, "ENABLE_CALIBRATION_GATE", True, raising=False)
    r, rnd, now = _FakeRedis(), random.Random(21), int(time.time())
    for i in range(120):
        r.add("outcome_log_stream", _outcome(rnd.uniform(50, 90), rnd.random() < 0.30, now - 100000 + i))
    for i in range(200):
        r.add("shadow_log_stream", _shadow_outcome(rnd.uniform(50, 90), rnd.random() < 0.80, now - 100000 + i))
    eng, log = _calib_engine(r), logging.getLogger("t")

    async def scenario():
        await eng.maybe_refresh_calibration(log)
        first = json_loads(r.kv[brain.CALIBRATION_CURVES_KEY])
        assert first["schema_version"] == 2 and first["population"] == "live"
        assert first["curves"]["ppo_cross_buy"]["n"] == 120                       # recorded rows only
        assert first["shadow"]["curves"]["ppo_cross_buy"]["n"] == 200
        assert first["mixed"]["population"] == "MIXED_RESEARCH_ONLY"
        assert eng._calib_cache == first["curves"]                                # gate cache = live population
        assert max(b["observed"] for b in first["curves"]["ppo_cross_buy"]["buckets"]) < 0.6

        for i in range(10):
            r.add("outcome_log_stream", _outcome(rnd.uniform(50, 90), rnd.random() < 0.30, now + i))
        for i in range(25):
            r.add("shadow_log_stream", _shadow_outcome(rnd.uniform(50, 90), rnd.random() < 0.80, now + i))
        r.add("shadow_log_stream", _shadow_outcome(70.0, True, now + 99, rejection="calibration_gate"))
        await eng.maybe_refresh_calibration(log)
        second = json_loads(r.kv[brain.CALIBRATION_CURVES_KEY])
        assert second["curves"]["ppo_cross_buy"]["n"] == 130                      # +10 live, shadow rows never counted
        assert second["shadow"]["curves"]["ppo_cross_buy"]["n"] == 225           # +25, the gate rejection excluded
        assert second["built_at"] == first["built_at"]
        await eng.maybe_refresh_calibration(log)                                  # idempotent
        third = json_loads(r.kv[brain.CALIBRATION_CURVES_KEY])
        assert third["curves"]["ppo_cross_buy"]["n"] == 130
        assert third["shadow"]["curves"]["ppo_cross_buy"]["n"] == 225

    asyncio.run(scenario())


def test_legacy_schema1_payload_is_rebuilt_not_folded_and_gate_fails_open(monkeypatch):
    import brain, logging
    from bot_config import cfg, json_dumps, json_loads
    monkeypatch.setattr(brain, "_rc", lambda r: r)
    monkeypatch.setattr(cfg, "ENABLE_CALIBRATION_GATE", True, raising=False)
    r, rnd, now = _FakeRedis(), random.Random(22), int(time.time())
    for i in range(120):
        r.add("outcome_log_stream", _outcome(rnd.uniform(50, 90), rnd.random() < 0.5, now - 100000 + i))
    legacy = engine.build_calibration_curves(_rows__calibration_online_and_ablation(120, 1), bucket_pct=20, min_sample=15)
    legacy.pop("population")                                                       # what a schema-1 blob looks like
    legacy["stream_cursors"] = {"real": "1001-0", "shadow": "0-0"}
    r.kv[brain.CALIBRATION_CURVES_KEY] = json_dumps(legacy)                        # fresh (built_at = now)
    assert engine.extract_live_gate_curves(legacy) == ({}, "legacy_payload_unlabelled")
    eng, log = _calib_engine(r), logging.getLogger("t")

    async def scenario():
        out = await eng.maybe_refresh_calibration(log)
        new = json_loads(out)
        assert new["schema_version"] == 2 and new["population"] == "live"          # rebuilt even though it was "fresh"
        assert new["migrated_from"]["population"] == "legacy_live_plus_shadow_merged"
        assert new["curves"]["ppo_cross_buy"]["n"] == 120
        assert json_loads(r.kv[brain.CALIBRATION_CURVES_KEY])["schema_version"] == 2
        # the fold itself refuses a legacy payload outright
        before = json_dumps(legacy)
        await eng._fold_new_outcomes_into_calibration(legacy, log)
        assert json_dumps(legacy) == before

    asyncio.run(scenario())


def test_stream_rows_keep_their_top_level_rejection_reason():
    f = _shadow_outcome(70.0, True, 1700000000, rejection="calibration_gate")
    assert brain_mod.BrainCore._parse_rows([f])[0]["rejection_reason"] == "calibration_gate"
    assert brain_mod.BrainCore._parse_rows([_shadow_outcome(70.0, True, 1700000001)])[0]["rejection_reason"] is None
    g = _shadow_outcome(70.0, True, 1700000002)
    g["context"] = json.dumps({"rejection_reason": "ood_gate"})
    assert brain_mod.BrainCore._parse_rows([g])[0]["rejection_reason"] == "ood_gate"


# ======================================================================
# Calibration audit, batch 3: stream retention, cursor gaps, ledger recovery
# ======================================================================
def test_classify_stream_gap_cases():
    g = engine.classify_stream_gap
    assert g("0-0", None, None)["status"] == "none"                                  # empty stream, nothing lost
    assert g("1005-0", "1001-0", "1010-0")["status"] == "none"                       # cursor inside retained range
    assert g("1010-0", "1001-0", "1010-0", "0-0")["status"] == "none"                # caught up, nothing ever trimmed
    assert g("1005-18446744073709551615", "1006-0", "1010-0", "1004-0")["status"] == "none"   # cursor "just before the oldest" (re-read arrangement)
    assert g("1005-18446744073709551615", "1006-0", "1010-0")["status"] == "none"             # same, server without XINFO
    assert g("1005-0", "1020-0", "1030-0", "1019-0")["status"] == "confirmed"        # trimmed past the cursor
    assert g("1005-0", "1020-0", "1030-0", "1019-0")["lost_up_to_id"] == "1019-0"
    assert g("0-0", "1020-0", "1030-0", "1019-0")["status"] == "confirmed"           # stamped on an empty stream, then trimmed
    assert g("1005-0", "1020-0", "1030-0")["status"] == "possible"                   # no XINFO: cursor entry is gone
    assert g("1005-0", "1005-0", "1030-0")["status"] == "none"                       # cursor == oldest retained
    assert g("2000-0", "1001-0", "1010-0")["status"] == "cursor_ahead"               # stream flushed/recreated
    assert g("1005-0", "1005-1", "1030-0", "1005-0")["status"] == "none"            # max_deleted == cursor is fine


def test_fold_dedupe_and_seed_keys():
    rows = [{"pair": "BTCUSD", "alert_key": "k", "entry_ts": 1000 + i} for i in range(5)]
    keys = engine.seed_fold_keys(rows, "real", window=3)
    assert len(keys) == 3 and keys == [engine.calibration_event_key(r, "real") for r in rows[-3:]]   # newest 3
    fresh, skipped, upd = engine.dedupe_rows_for_fold(rows, "real", keys, window=10)
    assert [r["entry_ts"] for r in fresh] == [1000, 1001] and skipped == 3 and len(upd) == 5
    again, skipped2, _ = engine.dedupe_rows_for_fold(rows, "real", upd, window=10)
    assert again == [] and skipped2 == 5                                                # second pass folds nothing
    assert engine.calibration_event_key(rows[0], "real") != engine.calibration_event_key(rows[0], "shadow")
    anon = [{"alert_key": "k"}, {"alert_key": "k"}]                                    # unidentifiable rows are kept
    assert engine.dedupe_rows_for_fold(anon, "real", [], 10)[0] == anon
    assert engine.dedupe_rows_for_fold(rows, "real", [], 2)[2] == upd[-2:] or len(engine.dedupe_rows_for_fold(rows, "real", [], 2)[2]) == 2


def test_reconcile_ledger_vs_curves():
    ledger = _pop_rows("a", 60, 0.5, 1) + _pop_rows("b", 40, 0.5, 2) + _pop_rows("tiny", 5, 0.5, 3)
    curves = engine.build_calibration_curves(ledger, min_sample=15)["curves"]
    ok = engine.reconcile_calibration_with_ledger(curves, ledger, min_sample=15)
    assert ok["status"] == "RECONCILED" and ok["ledger_rows"] == 105 and ok["curve_rows"] == 100
    lost = engine.reconcile_calibration_with_ledger(curves, ledger + _pop_rows("a", 12, 0.5, 4), min_sample=15, tolerance_rows=5)
    assert lost["status"] == "LOSS_SUSPECTED" and lost["rows_missing_from_curves"] == 12
    assert lost["mismatches"]["a"] == {"ledger": 72, "curve": 60, "diff": -12}
    dup = engine.reconcile_calibration_with_ledger(curves, ledger[:-30], min_sample=15)
    assert dup["status"] == "EXCESS_SUSPECTED" and dup["rows_in_excess_of_ledger"] > 0
    within = engine.reconcile_calibration_with_ledger(curves, ledger + _pop_rows("a", 3, 0.5, 5), min_sample=15, tolerance_rows=5)
    assert within["status"] == "RECONCILED"
    nocurve = engine.reconcile_calibration_with_ledger({}, ledger, min_sample=15)
    assert nocurve["keys_without_curve"] == 2 and nocurve["status"] == "LOSS_SUSPECTED"


def _evt(pair, conf, win, ts, rejection=""):
    d = _outcome(conf, win, ts)
    d["pair"] = pair
    if rejection:
        d["rejection_reason"] = rejection
    return d


def _seed(r, n, now, base=0):
    rnd = random.Random(base + 5)
    for i in range(n):
        r.add("outcome_log_stream", _evt(f"P{i}", rnd.uniform(50, 90), rnd.random() < 0.4, now - 90000 + i))
        r.add("shadow_log_stream", _evt(f"P{i}", rnd.uniform(50, 90), rnd.random() < 0.6, now - 90000 + i))


def _setup(monkeypatch, r, shallow=False, ledger=None):
    import brain, logging
    from bot_config import cfg
    monkeypatch.setattr(brain, "_rc", lambda x: x)
    monkeypatch.setattr(cfg, "ENABLE_CALIBRATION_GATE", True, raising=False)
    monkeypatch.setattr(cfg, "BRAIN_ARCHIVE_SHALLOW", shallow, raising=False)
    eng = _calib_engine(r)
    if ledger is not None:
        async def _rows():
            return list(ledger[0]), list(ledger[1])
        eng._get_rows = _rows
    return brain, eng, logging.getLogger("t")


def test_backlog_beyond_fold_cap_is_lag_not_loss(monkeypatch):
    from bot_config import cfg, json_loads
    monkeypatch.setattr(cfg, "CALIBRATION_INCREMENTAL_MAX_ROWS", 80, raising=False)
    r, now = _FakeRedis(), int(time.time())
    r.has_xinfo = True
    _seed(r, 100, now)
    brain, eng, log = _setup(monkeypatch, r)

    async def scenario():
        await eng.maybe_refresh_calibration(log)
        for i in range(230):                                           # 230 new outcomes > cap of 80 per run
            r.add("outcome_log_stream", _evt(f"N{i}", 70.0 + (i % 10), i % 2 == 0, now + i))
        for _ in range(3):
            await eng.maybe_refresh_calibration(log)
        p = json_loads(r.kv[brain.CALIBRATION_CURVES_KEY])
        assert p["curves"]["ppo_cross_buy"]["n"] == 100 + 230                           # nothing lost, just delayed
        assert p["completeness"]["status"] == "COMPLETE" and not p["completeness"].get("gap_events")
    asyncio.run(scenario())


def test_trimmed_stream_triggers_ledger_recovery_without_duplicates(monkeypatch):
    from bot_config import json_loads
    r, now = _FakeRedis(), int(time.time())
    r.has_xinfo = True
    _seed(r, 100, now)
    ledger_real = [dict(pair=f"P{i}", alert_key="ppo_cross_buy", entry_ts=now - 90000 + i, conf_pct=50 + (i % 40), win=i % 2 == 0) for i in range(100)]
    brain, eng, log = _setup(monkeypatch, r, ledger=(ledger_real, []))

    async def scenario():
        await eng.maybe_refresh_calibration(log)
        before = json_loads(r.kv[brain.CALIBRATION_CURVES_KEY])
        cur = dict(before["stream_cursors"])
        assert before["completeness"]["status"] == "COMPLETE" and before["completeness"]["source"] == "ledger"
        # 300 outcomes arrive, resolved into the ledger too, but the stream is trimmed to 50 before any fold
        for i in range(300):
            row = _evt(f"N{i}", 55.0 + (i % 30), i % 3 == 0, now + i)
            r.add("outcome_log_stream", row)
            ledger_real.append(dict(pair=f"N{i}", alert_key="ppo_cross_buy", entry_ts=now + i, conf_pct=55.0 + (i % 30), win=i % 3 == 0))
        r.trim("outcome_log_stream", 50)
        await eng.maybe_refresh_calibration(log)                                         # gap -> rebuild from the ledger
        after = json_loads(r.kv[brain.CALIBRATION_CURVES_KEY])
        assert after["curves"]["ppo_cross_buy"]["n"] == 400                              # all 100 + 300, incl. the 250 trimmed ones
        assert after["completeness"]["recovered_from_gap"] is True and after["completeness"]["status"] == "COMPLETE"
        assert after["stream_cursors"]["real"] != cur["real"]
        # the retained stream tail is already in the ledger: folding it again must not double count
        for _ in range(3):
            await eng.maybe_refresh_calibration(log)
        again = json_loads(r.kv[brain.CALIBRATION_CURVES_KEY])
        assert again["curves"]["ppo_cross_buy"]["n"] == 400
        # new outcome after recovery is folded exactly once
        r.add("outcome_log_stream", _evt("LATE", 66.0, True, now + 9999))
        await eng.maybe_refresh_calibration(log)
        await eng.maybe_refresh_calibration(log)
        assert json_loads(r.kv[brain.CALIBRATION_CURVES_KEY])["curves"]["ppo_cross_buy"]["n"] == 401
    asyncio.run(scenario())


def test_gap_without_ledger_is_flagged_and_never_silent(monkeypatch):
    from bot_config import json_loads
    r, now = _FakeRedis(), int(time.time())
    r.has_xinfo = True
    _seed(r, 100, now)
    brain, eng, log = _setup(monkeypatch, r, shallow=True)

    async def scenario():
        await eng.maybe_refresh_calibration(log)
        first = json_loads(r.kv[brain.CALIBRATION_CURVES_KEY])
        assert first["completeness"]["status"] == "PARTIAL_STREAM_RETENTION" and first["completeness"]["source"] == "stream_capped"
        for i in range(200):
            r.add("outcome_log_stream", _evt(f"N{i}", 60.0 + (i % 25), i % 2 == 0, now + i))
        r.trim("outcome_log_stream", 40)
        oldest = r.streams["outcome_log_stream"][0][0]
        await eng.maybe_refresh_calibration(log)
        p = json_loads(r.kv[brain.CALIBRATION_CURVES_KEY])
        c = p["completeness"]
        assert c["status"] == "INCOMPLETE_GAP_UNRECOVERED"                                # loud, persisted flag
        assert c["gap_events"][-1]["gaps"]["real"]["status"] == "confirmed"
        assert c["gap_events"][-1]["gaps"]["real"]["oldest_retained_id"] == oldest        # the loss is recorded, with its boundary
        assert p["stream_cursors"]["real"] == r.streams["outcome_log_stream"][-1][0]      # resumed at the oldest retained and drained it
        B = brain.BrainCore
        assert B._prev_stream_id("1360-5") == "1360-4" and B._prev_stream_id("1360-0") == "1359-18446744073709551615"
        for sid in ("1360-0", "1360-5", "7-0"):                                           # next(prev(x)) == x, never an invalid ID
            assert B._next_stream_id(B._prev_stream_id(sid)) == sid
        assert B._prev_stream_id("0-0") == "0-0"
        assert p["curves"]["ppo_cross_buy"]["n"] == 100 + 40                              # only retained entries folded
        await eng.maybe_refresh_calibration(log)                                          # no repeated gap once acknowledged
        assert len(json_loads(r.kv[brain.CALIBRATION_CURVES_KEY])["completeness"]["gap_events"]) == 1
        assert json_loads(r.kv[brain.CALIBRATION_CURVES_KEY])["completeness"]["status"] == "INCOMPLETE_GAP_UNRECOVERED"
    asyncio.run(scenario())


def test_possible_gap_detected_on_server_without_xinfo(monkeypatch):
    from bot_config import json_loads
    r, now = _FakeRedis(), int(time.time())                                               # has_xinfo False -> XRANGE fallback
    _seed(r, 100, now)
    brain, eng, log = _setup(monkeypatch, r, shallow=True)

    async def scenario():
        await eng.maybe_refresh_calibration(log)
        for i in range(120):
            r.add("outcome_log_stream", _evt(f"N{i}", 62.0 + (i % 20), True, now + i))
        r.trim("outcome_log_stream", 30)
        await eng.maybe_refresh_calibration(log)
        c = json_loads(r.kv[brain.CALIBRATION_CURVES_KEY])["completeness"]
        assert c["status"] == "INCOMPLETE_GAP_UNRECOVERED"
        assert c["gap_events"][-1]["gaps"]["real"]["status"] == "possible"
    asyncio.run(scenario())


def test_shallow_run_keeps_a_ledger_built_payload_instead_of_replacing_it(monkeypatch):
    from bot_config import cfg, json_loads, json_dumps
    r, now = _FakeRedis(), int(time.time())
    _seed(r, 60, now)
    ledger_real = [dict(pair=f"P{i}", alert_key="ppo_cross_buy", entry_ts=now - 90000 + i, conf_pct=50 + (i % 40), win=i % 2 == 0) for i in range(500)]
    brain, eng, log = _setup(monkeypatch, r, ledger=(ledger_real, []))

    async def scenario():
        await eng.maybe_refresh_calibration(log)
        full = json_loads(r.kv[brain.CALIBRATION_CURVES_KEY])
        assert full["completeness"]["source"] == "ledger" and full["curves"]["ppo_cross_buy"]["n"] >= 500
        full["built_at"] = int(time.time()) - 5 * 3600                                    # 5h old: past the 2h rebuild age
        r.kv[brain.CALIBRATION_CURVES_KEY] = json_dumps(full)
        monkeypatch.setattr(cfg, "BRAIN_ARCHIVE_SHALLOW", True, raising=False)           # an alert-only run
        await eng.maybe_refresh_calibration(log)
        kept = json_loads(r.kv[brain.CALIBRATION_CURVES_KEY])
        assert kept["completeness"]["source"] == "ledger" and kept["curves"]["ppo_cross_buy"]["n"] >= 500   # not truncated to the 60 stream rows
        full["built_at"] = int(time.time()) - 60 * 3600                                   # beyond CALIBRATION_LEDGER_MAX_AGE_HOURS
        r.kv[brain.CALIBRATION_CURVES_KEY] = json_dumps(full)
        await eng.maybe_refresh_calibration(log)
        assert json_loads(r.kv[brain.CALIBRATION_CURVES_KEY])["completeness"]["source"] == "stream_capped"
    asyncio.run(scenario())


def test_restart_recovery_resumes_from_persisted_cursor_and_keys(monkeypatch):
    from bot_config import json_loads
    r, now = _FakeRedis(), int(time.time())
    r.has_xinfo = True
    _seed(r, 100, now)
    brain, eng, log = _setup(monkeypatch, r)

    async def scenario():
        await eng.maybe_refresh_calibration(log)
        for i in range(30):
            r.add("outcome_log_stream", _evt(f"N{i}", 64.0 + i % 10, i % 2 == 0, now + i))
        await eng.maybe_refresh_calibration(log)
        mid = json_loads(r.kv[brain.CALIBRATION_CURVES_KEY])
        assert mid["curves"]["ppo_cross_buy"]["n"] == 130
        eng2 = _calib_engine(r)                                                           # process restart: only Redis survives
        for i in range(30, 45):
            r.add("outcome_log_stream", _evt(f"N{i}", 64.0 + i % 10, True, now + i))
        await eng2.maybe_refresh_calibration(log)
        await eng2.maybe_refresh_calibration(log)
        end = json_loads(r.kv[brain.CALIBRATION_CURVES_KEY])
        assert end["curves"]["ppo_cross_buy"]["n"] == 145
        # a crash after the stream read but before the persist is replayed from the old cursor: same rows, counted once
        r.kv[brain.CALIBRATION_CURVES_KEY] = json_dumps_payload(mid)
        eng3 = _calib_engine(r)
        await eng3.maybe_refresh_calibration(log)
        await eng3.maybe_refresh_calibration(log)
        assert json_loads(r.kv[brain.CALIBRATION_CURVES_KEY])["curves"]["ppo_cross_buy"]["n"] == 145
    asyncio.run(scenario())


def json_dumps_payload(p):
    from bot_config import json_dumps
    return json_dumps(p)


def test_overlap_between_build_and_stream_counts_once(monkeypatch):
    """A row that is in the rebuild AND still ahead of the cursor (appended after the tips
    were read) must be folded zero times, not twice."""
    from bot_config import json_loads
    r, now = _FakeRedis(), int(time.time())
    r.has_xinfo = True
    _seed(r, 100, now)
    brain, eng, log = _setup(monkeypatch, r)
    orig_tips = eng._stream_tips

    async def tips_then_append():
        tips = await orig_tips()                                    # tips read first ...
        r.add("outcome_log_stream", _evt("RACE", 71.0, True, now + 500))   # ... a row lands before the rows are read
        return tips
    eng._stream_tips = tips_then_append

    async def scenario():
        await eng.maybe_refresh_calibration(log)
        eng._stream_tips = orig_tips
        built = json_loads(r.kv[brain.CALIBRATION_CURVES_KEY])
        assert built["curves"]["ppo_cross_buy"]["n"] == 101          # the raced row is in the build
        await eng.maybe_refresh_calibration(log)
        await eng.maybe_refresh_calibration(log)
        end = json_loads(r.kv[brain.CALIBRATION_CURVES_KEY])
        assert end["curves"]["ppo_cross_buy"]["n"] == 101            # ... and was not folded again
        assert end["fold_dedup_skipped"] == 1
    asyncio.run(scenario())


# ======================================================================
# Calibration audit, batch 4a: Brier / ECE / Platt / isotonic / walk-forward
# ======================================================================
import numpy as _np


def test_brier_and_ece_hand_computed():
    import threshold_models as tm
    assert abs(tm._brier_np([0.1, 0.9, 0.8, 0.2], [0, 1, 1, 0]) - 0.025) < 1e-12
    assert abs(tm._brier_np([1.0, 0.0], [0, 1]) - 1.0) < 1e-12
    p = [0.2] * 50 + [0.8] * 50
    y = [1] * 10 + [0] * 40 + [1] * 30 + [0] * 20                   # observed 0.2 and 0.6
    assert abs(tm._ece_np(p, y, 2) - 0.5 * 0.0 - 0.0 - 0.1) < 1e-12   # .5*|0.2-0.2| + .5*|0.6-0.8|
    assert tm._ece_np([0.5] * 40, [1, 0] * 20, 10) == 0.0            # all-tied predictions stay one bin
    assert tm._ece_np([0.3], [1], 10) is None


def test_ece_report_separates_every_measurement():
    rows = [{"conf_pct": 70.0, "win": i < 14} for i in range(20)] + [{"conf_pct": 30.0, "win": i < 2} for i in range(20)]
    curves = {"a": {"ece": 0.10, "n": 100}, "b": {"ece": 0.30, "n": 300}, "c": {"ece": None, "n": 5}}
    rep = engine.build_ece_report(rows, curves, min_sample=15, ml_curve={"ece": 0.04, "n": 80})
    raw = rep["raw_score_discrepancy"]
    assert raw["equal_weight_mean_per_alert_ece"] == 0.2 and raw["n_weighted_mean_per_alert_ece"] == 0.25
    assert set(raw["per_alert_key"]) == {"a", "b"} and "not a probability" in raw["label"]
    assert abs(raw["pooled_ece"] - 0.1) < 1e-4                       # 70% bin wins 70%, 30% bin wins 10%: .5*0 + .5*0.2
    assert abs(raw["brier_raw_score"] - (14 * 0.09 + 6 * 0.49 + 2 * 0.49 + 18 * 0.09) / 40) < 1e-4
    assert rep["ml_model"] == {"label": "ML MODEL calibration (separate from the confluence score)", "ece": 0.04, "n": 80}
    assert rep["recalibrated_oos"] == {"status": "NOT_RUN"} and rep["population"] == "live"
    assert engine.build_ece_report([], {}, 15)["raw_score_discrepancy"]["pooled_ece"] is None


def test_isotonic_pava_known_answers_ties_and_clamping():
    m = engine.fit_isotonic([1, 2, 3, 4], [0, 1, 0, 1])
    assert m["x"] == [1.0, 2.0, 3.0, 4.0] and m["y"] == [0.0, 0.5, 0.5, 1.0]
    m = engine.fit_isotonic([1, 1, 2], [1, 0, 1])                    # tied score pooled to one value
    assert m["x"] == [1.0, 2.0] and m["y"] == [0.5, 1.0]
    m = engine.fit_isotonic([3, 1, 2, 4], [1, 0, 0, 1])               # unsorted input
    assert list(engine.predict_isotonic(m, [0, 1, 2, 3, 4, 9])) == [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]   # sorted: 0,0,1,1
    assert list(engine.predict_isotonic(engine.fit_isotonic([1, 2, 3], [1, 0, 1]), [1, 2, 3])) == [0.5, 0.5, 1.0]   # 1,0 pooled
    rnd = random.Random(3)
    xs = [rnd.random() for _ in range(300)]
    ys = [rnd.random() < 0.2 + 0.6 * x for x in xs]
    fit = engine.fit_isotonic(xs, ys)
    assert all(b >= a - 1e-12 for a, b in zip(fit["y"], fit["y"][1:]))   # non-decreasing
    try:                                                              # agrees with the reference implementation when available
        from sklearn.isotonic import IsotonicRegression
        ref = IsotonicRegression(out_of_bounds="clip").fit(xs, [float(v) for v in ys])
        probe = [i / 50 for i in range(51)]
        assert _np.allclose(engine.predict_isotonic(fit, probe), ref.predict(probe), atol=1e-9)
    except ImportError:
        pass
    assert list(engine.predict_isotonic(engine.fit_isotonic([], []), [0.4])) == [0.5]


def test_platt_recovers_a_logistic_relationship_and_handles_degenerate_input():
    rnd = random.Random(5)
    xs = [rnd.random() for _ in range(4000)]
    ys = [rnd.random() < 1 / (1 + _np.exp(-(4 * x - 2))) for x in xs]       # true P = sigmoid(4x - 2)
    m = engine.fit_platt(xs, ys)
    pred = engine.predict_platt(m, [0.0, 0.5, 1.0])
    truth = [1 / (1 + _np.exp(-(4 * x - 2))) for x in (0.0, 0.5, 1.0)]
    assert all(abs(a - b) < 0.05 for a, b in zip(pred, truth)) and m["a"] > 0 and not m["degenerate"]
    assert all(0.0 < v < 1.0 for v in engine.predict_platt(m, [-5, 5]))      # never exactly 0/1
    for lab in ([1] * 20, [0] * 20):                                           # one class
        d = engine.fit_platt(list(range(20)), lab)
        assert d["degenerate"] and 0.0 < float(engine.predict_platt(d, [3])[0]) < 1.0
    c = engine.fit_platt([0.5] * 30, [1, 0] * 15)                              # constant score -> base rate
    assert c["degenerate"] and abs(float(engine.predict_platt(c, [0.5])[0]) - 0.5) < 0.02
    both = engine.apply_recalibrators(engine.fit_recalibrators(xs, ys), 0.9)
    assert both["raw_score"] == 0.9 and 0.0 < both["platt"] < 1.0 and 0.0 <= both["isotonic"] <= 1.0


def _wf_rows(n, seed, gap=900, informative=True, base_ts=1_700_000_000):
    rnd = random.Random(seed)
    out = []
    for i in range(n):
        x = rnd.random()
        p = 0.15 + 0.7 * x if informative else 0.4
        out.append({"entry_ts": base_ts + i * gap, "conf_pct": 100 * x, "win": rnd.random() < p})
    return out


def test_walk_forward_trains_only_on_purged_history(monkeypatch):
    import threshold_models as tm
    n, gap, horizon, embargo = 600, 900, 12600, 900
    rows = [{"entry_ts": 1_700_000_000 + i * gap, "conf_pct": 100.0 * i / n, "win": i % 2 == 0} for i in range(n)]
    seen = []
    real_fit = tm.fit_recalibrators

    def spy(xs, ys):
        seen.append(list(xs))
        return real_fit(xs, ys)
    monkeypatch.setattr(tm, "fit_recalibrators", spy)
    res = engine.walk_forward_recalibration_eval(rows, n_folds=4, min_train=60, min_test=15, horizon_sec=horizon, embargo_sec=embargo, n_boot=20)
    assert res["status"] == "OK" and len(seen) == len(res["folds_used"]) == 4
    for fold, train_x in zip(res["folds_used"], seen):
        idx = [round(x * n) for x in train_x]                          # x encodes the row index
        t0 = fold["test_start_ts"]
        ts = [1_700_000_000 + i * gap for i in idx]
        assert max(ts) + horizon < t0 - embargo                               # every train outcome resolved before the block
        assert idx == sorted(idx) and idx == list(range(len(idx)))             # contiguous history, nothing from the future
        first_test_idx = (t0 - 1_700_000_000) // gap
        assert len(idx) == first_test_idx - (horizon + embargo) // gap       # exactly the rows resolved before the block (purge)
    assert res["n_oos"] == sum(f["test"] for f in res["folds_used"])
    oos_ts = [o["entry_ts"] for o in res["oos_sample"]]
    assert oos_ts == sorted(oos_ts)


def test_walk_forward_honours_resolution_timestamps(monkeypatch):
    import threshold_models as tm
    n = 500
    rows = [{"entry_ts": 1_700_000_000 + i * 900, "conf_pct": 100.0 * i / n, "win": i % 3 == 0} for i in range(n)]
    for i in range(150, 250):                                                  # these resolved very late (a stuck / reprocessed outcome)
        rows[i]["resolved_ts"] = 1_700_000_000 + 400 * 900
    seen = []
    real_fit = tm.fit_recalibrators
    monkeypatch.setattr(tm, "fit_recalibrators", lambda xs, ys: (seen.append(list(xs)), real_fit(xs, ys))[1])
    res = engine.walk_forward_recalibration_eval(rows, n_folds=4, min_train=40, min_test=10, horizon_sec=12600, embargo_sec=900, n_boot=10)
    assert res["status"] == "OK"
    for fold, xs in zip(res["folds_used"], seen):
        if fold["test_start_ts"] <= 1_700_000_000 + 400 * 900 + 900:
            assert not any(150 <= round(x * n) < 250 for x in xs)      # late-resolving rows excluded until resolved


def test_walk_forward_keeps_same_candle_rows_together():
    rows = []
    for c in range(160):                                                       # 5 pairs share each candle timestamp
        for k in range(5):
            rows.append({"entry_ts": 1_700_000_000 + c * 900, "conf_pct": (c * 5 + k) % 100, "win": (c + k) % 2 == 0})
    res = engine.walk_forward_recalibration_eval(rows, n_folds=4, min_train=60, min_test=15, horizon_sec=1800, embargo_sec=0, n_boot=10)
    assert res["status"] == "OK"
    for f in res["folds_used"]:
        assert f["test"] % 5 == 0 and f["train"] % 5 == 0                      # whole candles on each side of every cut


def test_walk_forward_reports_uncertainty_and_never_enables_a_gate():
    res = engine.walk_forward_recalibration_eval(_wf_rows(1800, 1), n_folds=4, n_boot=100)
    assert res["status"] == "OK" and res["auto_enable_probability_gate"] is False
    assert res["n_oos"] > 400 and res["n_rows"] == 1800 and "n_oos=" in res["uncertainty"]
    for name in ("raw_score", "base_rate", "platt", "isotonic"):
        m = res["methods"][name]
        lo, hi = m["brier_ci95"]
        assert lo <= m["brier"] <= hi and 0.0 <= m["brier"] <= 1.0
    assert set(res["paired"]) >= {"platt_vs_raw", "isotonic_vs_raw", "isotonic_vs_platt", "platt_vs_base_rate"}
    # raw conf/100 here is far from the true P(win) = .15 + .7x only in its slope/intercept: recalibration should help
    assert res["methods"]["platt"]["brier"] < res["methods"]["raw_score"]["brier"] or res["methods"]["isotonic"]["brier"] < res["methods"]["raw_score"]["brier"]
    assert res["preferred"] in {"platt", "isotonic", "none"} and res["recommendation"]
    for o in res["oos_sample"]:
        assert {"raw_score", "platt", "isotonic", "entry_ts", "win"} <= set(o)         # raw retained beside calibrated
    assert engine.walk_forward_recalibration_eval(_wf_rows(1800, 1), n_boot=30)["methods"] == \
        engine.walk_forward_recalibration_eval(_wf_rows(1800, 1), n_boot=30)["methods"]   # deterministic


def test_walk_forward_noise_is_not_called_informative_and_thin_data_is_refused():
    noise = engine.walk_forward_recalibration_eval(_wf_rows(2400, 2, informative=False), n_folds=4, n_boot=150)
    assert noise["status"] == "OK" and noise["score_is_informative"] is False
    assert noise["preferred"] == "none"                                         # fixes the level at best; never "preferred"
    assert "no demonstrated ranking information" in noise["recommendation"] or "no recalibrator" in noise["recommendation"]
    signal = engine.walk_forward_recalibration_eval(_wf_rows(2400, 3, informative=True), n_folds=4, n_boot=150)
    assert signal["score_is_informative"] is True and signal["preferred"] in {"platt", "isotonic"}
    assert signal["paired"][f"{signal['preferred']}_vs_base_rate"]["a_significantly_better"] is True
    thin = engine.walk_forward_recalibration_eval(_wf_rows(80, 4), n_folds=4)
    assert thin["status"] == "INSUFFICIENT_DATA" and thin["n_oos"] == 0 and thin["auto_enable_probability_gate"] is False
    junk = [{"entry_ts": 0, "conf_pct": 50, "win": True}, {"entry_ts": 5, "conf_pct": None, "win": True}, {"entry_ts": 6, "conf_pct": "x", "win": True}]
    assert engine.walk_forward_recalibration_eval(junk)["n_rows"] == 0


# ======================================================================
# Calibration audit, batch 5: live gate safety + report block
# ======================================================================
def _bk(lo, hi, n, wins, trusted=True):
    lo_w, hi_w, _ = engine.wilson_ci(wins, n)
    return {"lo": lo, "hi": hi, "n": n, "wins": wins, "observed": round(wins / n, 4), "predicted": 0.7,
            "wilson_lo": round(lo_w, 4), "wilson_hi": round(hi_w, 4), "trusted": trusted}


def test_live_gate_fails_open_whenever_evidence_is_missing_or_thin():
    gate = engine.calibration_gate_decision
    assert gate({}, 70.0, 0.5) == (True, None, "no_curve")
    assert gate({"buckets": []}, 70.0, 0.5) == (True, None, "no_curve")
    thin = {"buckets": [_bk(0.0, 100.0, 8, 0, trusted=False)]}                 # 0/8 wins but untrusted
    assert gate(thin, 70.0, 0.5, min_sample=15)[0] is True and gate(thin, 70.0, 0.5)[2] == "thin_bucket_fail_open"
    small = {"buckets": [_bk(0.0, 100.0, 10, 0, trusted=True)]}                # trusted flag set but n < min_sample
    assert gate(small, 70.0, 0.5, min_sample=15)[2] == "thin_bucket_fail_open"
    gap = {"buckets": [_bk(50.0, 80.0, 60, 6)]}
    assert gate(gap, 95.0, 0.5, min_sample=15)[2] == "out_of_range_fail_open" and gate(gap, 95.0, 0.5)[0] is True
    # wilson upper bound still reaches the target -> never block on uncertainty alone
    wide = {"buckets": [_bk(0.0, 100.0, 20, 6)]}                               # 30% observed, wilson_hi > 0.5
    assert wide["buckets"][0]["wilson_hi"] >= 0.5 and gate(wide, 70.0, 0.5, min_sample=15, slack=0.05)[0] is True
    sure = {"buckets": [_bk(0.0, 100.0, 200, 40)]}                             # 20% on 200 trades: confidently below
    assert gate(sure, 70.0, 0.5, min_sample=15)[0] is False


def test_live_curves_are_identical_to_the_pre_change_live_only_build():
    live = _pop_rows("a", 90, 0.4, 11) + _pop_rows("b", 70, 0.55, 12)
    old_style = engine.build_calibration_curves(live, bucket_pct=10.0, min_sample=15)["curves"]
    new_live = engine.build_calibration_populations(live, _pop_rows("a", 500, 0.9, 13), bucket_pct=10.0, min_sample=15)["curves"]
    assert new_live == old_style                                              # shadow rows change nothing the gate reads


def test_gate_input_chain_never_returns_shadow_or_mixed_curves():
    live = _pop_rows("k", 60, 0.5, 1)
    shadow = _pop_rows("k", 60, 0.5, 2) + _pop_rows("only_shadow", 80, 0.5, 3)
    pay = engine.build_calibration_populations(live, shadow, min_sample=15)
    curves, status = engine.extract_live_gate_curves(pay)
    assert status == "ok" and set(curves) == {"k"}                            # a shadow-only key has no live curve
    assert "only_shadow" in pay["shadow"]["curves"] and "only_shadow" in pay["mixed"]["curves"]
    for tampered in (pay["shadow"], pay["mixed"], {"curves": pay["mixed"]["curves"]}):
        assert engine.extract_live_gate_curves(tampered)[0] == {}
    assert engine.extract_live_gate_curves(dict(pay, schema_version=1))[0] == {}


def test_calibration_quality_block_renders_and_is_silent_when_absent():
    import brain_report
    assert brain_report._calibration_quality_block({"ai": {}}) == []
    assert brain_report._calibration_quality_block({}) == []
    wf = engine.walk_forward_recalibration_eval(_wf_rows(1500, 9), n_boot=30)
    rows = [{"conf_pct": 50 + (i % 40), "win": i % 3 == 0, "entry_ts": i} for i in range(200)]
    cq = engine.build_ece_report(rows, {"k": {"ece": 0.12, "n": 100}}, walk_forward=wf, ml_curve={"ece": 0.05, "n": 60})
    block = brain_report._calibration_quality_block({"ai": {"calibration_quality": cq}})
    text = "\n".join(p.raw for p in block)
    for needle in ("CALIBRATION QUALITY", "NOT a probability", "mean per alert (equal weight)", "pooled over all rows",
                   "Brier of raw score", "OUT OF SAMPLE", "platt", "isotonic", "preferred:", "ML MODEL calibration (separate)",
                   "no probability-based gate"):
        assert needle in text, needle
    thin = engine.build_ece_report(rows, {}, walk_forward=engine.walk_forward_recalibration_eval(rows[:30]))
    assert "not evaluated" in "\n".join(p.raw for p in brain_report._calibration_quality_block({"ai": {"calibration_quality": thin}}))


def test_classify_stream_gap_uncertain_cases_are_never_reported_as_complete():
    g = engine.classify_stream_gap
    # cursor "0-0" (stamped on an empty stream), server cannot report deletions
    r = g("0-0", "1020-0", "1030-0")                                                   # length unknown -> uncertain
    assert r["status"] == "possible" and r["reason"].startswith("empty_cursor")
    assert g("0-0", "1020-0", "1030-0", length=1000, maxlen=1000)["status"] == "possible"   # at MAXLEN: trimming may have happened
    assert g("0-0", "1020-0", "1030-0", length=500, maxlen=1000)["status"] == "none"        # below MAXLEN: provably never trimmed
    assert g("0-0", None, None)["status"] == "none"                                    # still empty: nothing to lose
    # stream empty although the cursor is past 0-0 (flushed / recreated empty)
    assert g("1005-0", None, None)["status"] == "possible"
    assert g("1005-0", None, None, "1004-0")["status"] == "none"                        # server says nothing deleted past the cursor
    # recreated stream: the server's metadata describes the NEW stream
    rec = g("1005-0", "2000-0", "2010-0", "0-0")
    assert rec["status"] == "possible" and "recreated" in rec["reason"] and rec["lost_up_to_id"] == "2000-0"
    assert g("0-0", "2000-0", "2010-0", "0-0")["status"] == "none"                      # fresh stream, cursor 0-0: nothing was ever folded
    assert g("2500-0", "2000-0", "2010-0", "0-0")["status"] == "cursor_ahead"
    # every non-"none" verdict explains itself
    for case in (g("1005-0", "1020-0", "1030-0", "1019-0"), g("1005-0", "1020-0", "1030-0"), g("2000-0", "1001-0", "1010-0")):
        assert case["status"] != "none" and case["reason"]
    assert g("1005-0", "1001-0", "1010-0")["reason"] is None


def test_empty_cursor_then_trimmed_on_server_without_deletion_metadata_is_flagged(monkeypatch):
    from bot_config import json_loads, json_dumps
    r, now = _FakeRedis(), int(time.time())                                            # no XINFO: XRANGE fallback, length unknown
    _seed(r, 60, now)
    brain, eng, log = _setup(monkeypatch, r, shallow=True)

    async def scenario():
        await eng.maybe_refresh_calibration(log)
        p = json_loads(r.kv[brain.CALIBRATION_CURVES_KEY])
        p["stream_cursors"] = {"real": "0-0", "shadow": "0-0"}                          # payload stamped while the streams were empty
        r.kv[brain.CALIBRATION_CURVES_KEY] = json_dumps(p)
        for i in range(150):
            r.add("outcome_log_stream", _evt(f"N{i}", 60.0 + (i % 25), i % 2 == 0, now + i))
        r.trim("outcome_log_stream", 40)                                                # entries lost; the server cannot say so
        await eng.maybe_refresh_calibration(log)
        c = json_loads(r.kv[brain.CALIBRATION_CURVES_KEY])["completeness"]
        assert c["status"] == "INCOMPLETE_GAP_UNRECOVERED"                              # uncertain is reported, not treated as complete
        gap = c["gap_events"][-1]["gaps"]["real"]
        assert gap["status"] == "possible" and gap["reason"].startswith("empty_cursor")
    asyncio.run(scenario())


def test_empty_cursor_gap_with_ledger_is_repaired_from_the_ledger(monkeypatch):
    from bot_config import json_loads, json_dumps
    r, now = _FakeRedis(), int(time.time())
    _seed(r, 60, now)
    ledger_real = [dict(pair=f"P{i}", alert_key="ppo_cross_buy", entry_ts=now - 90000 + i, conf_pct=50 + (i % 40), win=i % 2 == 0) for i in range(300)]
    brain, eng, log = _setup(monkeypatch, r, ledger=(ledger_real, []))

    async def scenario():
        await eng.maybe_refresh_calibration(log)
        p = json_loads(r.kv[brain.CALIBRATION_CURVES_KEY])
        p["stream_cursors"] = {"real": "0-0", "shadow": "0-0"}
        r.kv[brain.CALIBRATION_CURVES_KEY] = json_dumps(p)
        for i in range(150):
            r.add("outcome_log_stream", _evt(f"N{i}", 60.0 + (i % 25), True, now + i))
        r.trim("outcome_log_stream", 40)
        await eng.maybe_refresh_calibration(log)
        q = json_loads(r.kv[brain.CALIBRATION_CURVES_KEY])
        assert q["completeness"]["source"] == "ledger" and q["completeness"]["status"] == "COMPLETE"
        assert q["stream_cursors"]["real"] == r.streams["outcome_log_stream"][-1][0]    # re-stamped at the tip
    asyncio.run(scenario())


def test_recreated_stream_is_detected_even_when_the_server_reports_metadata(monkeypatch):
    from bot_config import json_loads
    r, now = _FakeRedis(), int(time.time())
    r.has_xinfo = True
    _seed(r, 60, now)
    brain, eng, log = _setup(monkeypatch, r, shallow=True)

    async def scenario():
        await eng.maybe_refresh_calibration(log)
        r.streams["outcome_log_stream"] = []                                            # key deleted and recreated: max-deleted is 0-0 again
        r.max_deleted.pop("outcome_log_stream", None)
        r._seq += 50                                                                   # the new stream's IDs are well past the old cursor
        for i in range(30):
            r.add("outcome_log_stream", _evt(f"R{i}", 66.0, True, now + i))
        await eng.maybe_refresh_calibration(log)
        c = json_loads(r.kv[brain.CALIBRATION_CURVES_KEY])["completeness"]
        assert c["status"] == "INCOMPLETE_GAP_UNRECOVERED"
        assert "recreated" in c["gap_events"][-1]["gaps"]["real"]["reason"]
    asyncio.run(scenario())


def test_reread_arrangement_is_not_mistaken_for_a_gap_on_a_server_without_xinfo(monkeypatch):
    r, now = _FakeRedis(), int(time.time())
    _seed(r, 60, now)
    brain, eng, log = _setup(monkeypatch, r, shallow=True)

    async def scenario():
        await eng._stamp_calibration_provenance(calib := {"curves": {}}, [], [], {}, reread_retained=True)
        assert calib["stream_cursors"]["real"] == brain.BrainCore._prev_stream_id(r.streams["outcome_log_stream"][0][0])
        h = await eng._stream_health("real", "outcome_log_stream")
        g = engine.classify_stream_gap(calib["stream_cursors"]["real"], h["first_id"], h["last_id"], h["max_deleted_id"], length=h["length"])
        assert g["status"] == "none"                                                    # re-reading retained entries is not a loss
    asyncio.run(scenario())


def test_stamp_on_empty_streams_writes_zero_cursors(monkeypatch):
    r = _FakeRedis()
    brain, eng, log = _setup(monkeypatch, r)
    calib = {"curves": {}}
    asyncio.run(eng._stamp_calibration_provenance(calib, [], [], {}))
    assert calib["stream_cursors"] == {"real": "0-0", "shadow": "0-0"}                  # never left missing (missing => unknown history)


def _drop_cursors(r, brain):
    from bot_config import json_loads, json_dumps
    p = json_loads(r.kv[brain.CALIBRATION_CURVES_KEY])
    p.pop("stream_cursors", None)
    r.kv[brain.CALIBRATION_CURVES_KEY] = json_dumps(p)
    return p


def test_missing_cursors_with_ledger_rebuild_instead_of_skipping_to_the_tips(monkeypatch):
    from bot_config import json_loads
    r, now = _FakeRedis(), int(time.time())
    _seed(r, 60, now)
    ledger_real = [dict(pair=f"P{i}", alert_key="ppo_cross_buy", entry_ts=now - 90000 + i, conf_pct=50 + (i % 40), win=i % 2 == 0) for i in range(300)]
    brain, eng, log = _setup(monkeypatch, r, ledger=(ledger_real, []))

    async def scenario():
        await eng.maybe_refresh_calibration(log)
        _drop_cursors(r, brain)                                                        # unknown processing history
        for i in range(25):                                                            # events that arrived after the build
            r.add("outcome_log_stream", _evt(f"N{i}", 66.0, True, now + i))
        await eng.maybe_refresh_calibration(log)
        q = json_loads(r.kv[brain.CALIBRATION_CURVES_KEY])
        assert q["completeness"]["source"] == "ledger" and q["completeness"]["status"] == "COMPLETE"
        assert q["curves"]["ppo_cross_buy"]["n"] >= 300 + 25                           # the 25 later events are NOT skipped
        assert q["stream_cursors"]["real"] == r.streams["outcome_log_stream"][-1][0]
    asyncio.run(scenario())


def test_missing_cursors_in_a_shallow_run_reread_retained_entries_without_double_counting(monkeypatch):
    from bot_config import json_loads
    r, now = _FakeRedis(), int(time.time())
    _seed(r, 100, now)
    brain, eng, log = _setup(monkeypatch, r, shallow=True)

    async def scenario():
        await eng.maybe_refresh_calibration(log)
        n0 = json_loads(r.kv[brain.CALIBRATION_CURVES_KEY])["curves"]["ppo_cross_buy"]["n"]
        _drop_cursors(r, brain)
        for i in range(30):
            r.add("outcome_log_stream", _evt(f"N{i}", 66.0 + i % 5, i % 2 == 0, now + i))
        for _ in range(4):                                                             # 130 retained rows > the 80-row fold cap: lag, then caught up
            await eng.maybe_refresh_calibration(log)
        q = json_loads(r.kv[brain.CALIBRATION_CURVES_KEY])
        assert q["curves"]["ppo_cross_buy"]["n"] == n0 + 30                            # the 30 new rows once; the 100 built rows not again
        assert q["stream_cursors"]["real"] == r.streams["outcome_log_stream"][-1][0]
        assert q["completeness"]["status"] == "PARTIAL_STREAM_RETENTION"
    asyncio.run(scenario())


def test_missing_cursors_flag_the_window_the_streams_no_longer_reach(monkeypatch):
    from bot_config import json_loads, json_dumps
    r, now = _FakeRedis(), int(time.time())
    _seed(r, 60, now)
    brain, eng, log = _setup(monkeypatch, r, shallow=True)

    async def scenario():
        await eng.maybe_refresh_calibration(log)
        p = _drop_cursors(r, brain)
        p["built_at"] = int(time.time()) - 3600                                          # 1h old: inside the 2h rebuild age
        r.kv[brain.CALIBRATION_CURVES_KEY] = json_dumps(p)
        # the streams only hold entries newer than the build: what came between is gone
        newer = int((time.time() - 600) * 1000)
        r.streams["outcome_log_stream"] = [(f"{newer + i}-0", _evt(f"Z{i}", 65.0, True, now + i)) for i in range(20)]
        await eng.maybe_refresh_calibration(log)
        c = json_loads(r.kv[brain.CALIBRATION_CURVES_KEY])["completeness"]
        assert c["status"] == "INCOMPLETE_GAP_UNRECOVERED"
        assert c["gap_events"][-1]["gaps"]["real"]["reason"] == "cursors_missing_oldest_retained_newer_than_build"
    asyncio.run(scenario())


def test_resolution_time_prefers_real_timestamps_and_never_exceeds_the_worst_case():
    import threshold_models as tm
    f, e, h = tm._resolution_time, 1_000_000.0, 12600.0
    assert f({}, e, h) == e + h                                                         # nothing known: worst case
    assert f({"closed_candle_ts": e + 1800}, e, h) == e + 2700                          # hit candle open + one candle
    assert f({"closed_candle_ts": e + 1800, "resolved_ts": e + 2000}, e, h) == e + 2000 # explicit resolution wins
    assert f({"closed_candle_ts": e + 10 * h}, e, h) == e + h                           # never past the worst case
    for bad in (None, "x", float("nan"), e - 5, 0, -3):                                 # unusable values fall back
        assert f({"closed_candle_ts": bad}, e, h) == e + h


def test_walk_forward_keeps_more_training_rows_when_real_resolution_times_exist():
    rows = _wf_rows(1200, 5, gap=900)
    with_ts = [dict(r, closed_candle_ts=r["entry_ts"] + 1800) for r in rows]           # outcomes known 45 min after entry
    a = engine.walk_forward_recalibration_eval(rows, n_folds=4, n_boot=40)
    b = engine.walk_forward_recalibration_eval(with_ts, n_folds=4, n_boot=40)
    ta, tb = [f["train"] for f in a["folds_used"]], [f["train"] for f in b["folds_used"]]
    assert all(y > x for x, y in zip(ta, tb))                                           # less purged: more usable history
    assert all(y - x <= 14 for x, y in zip(ta, tb))                                     # but only by the purge window (12600s/900s)
    assert a["n_oos"] == b["n_oos"] and b["auto_enable_probability_gate"] is False


def test_archive_reader_passes_the_resolution_candle_through_and_tolerates_its_absence():
    from archive_reader import _parse_jsonl_row
    from outcome_storage import OUTCOME_SCHEMA_VERSION
    raw = {"pair": "BTCUSD", "alert_key": "ppo_cross_buy", "direction": "buy", "entry_ts": 1_700_000_000, "score": 30.0,
           "total": 50.0, "win": True, "pct_move": 1.2, "mfe": 0.03, "mae": 0.005, "outcome_reason": "target_hit",
           "tp_first": True, "schema_version": OUTCOME_SCHEMA_VERSION, "session": "ny"}
    assert _parse_jsonl_row(dict(raw, closed_candle_ts=1_700_001_800))["closed_candle_ts"] == 1_700_001_800
    assert _parse_jsonl_row(raw)["closed_candle_ts"] is None                            # older rows: absent -> None
    assert _parse_jsonl_row(dict(raw, closed_candle_ts="garbage"))["closed_candle_ts"] is None
