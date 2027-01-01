"""elliott_alerts — run-level wiring for the Elliott Wave module.

Sits between the pure engine (elliott_wave.py) and the bot's infrastructure
(Redis state, Telegram, outcome tracking). Called ONCE per run, after the legacy
alerts, the pullback WATCH message and the heat-gate release have finished, so it
cannot change any legacy decision.

One trade per pair, across sources (ONE_TRADE_ACROSS_SOURCES, default on):
  an open Elliott OR MACD trade blocks RECORDING of any other alert on that pair,
  and a target hit starts the same-direction cooldown for both. A blocked wave
  alert is still SENT, labelled "Ignored", and logged as a candidate-only row; it is
  never recorded. Wave tracking (elliott_tracker) is unaffected. With the switch
  off, Elliott rows bypass the slot and the cooldown as before (see
  RedisStateStore.record_pending_outcome / get_active_trade).
  Elliott's own protections are unchanged either way:
    one Telegram alert and one Recorded row per wave structure
    (`structure_id`, claimed in Redis for ELLIOTT_WAVE_EVENT_TTL_HOURS);
    one Shadowed row per wave structure (separate claim);
    ELLIOTT_WAVE_MAX_ALERTS_PER_RUN, separate from MAX_ALERTS_PER_RUN;
    ELLIOTT_WAVE_MAX_ALERTS_PER_PAIR inside ELLIOTT_WAVE_PAIR_WINDOW_HOURS.

Elliott setups must pass the SAME common conditions as the MACD alerts, per
direction: buy_trend_common_relaxed /
sell_trend_common_relaxed (trend, trend gate, CPR, Ichimoku cloud when that
filter is on) AND the wick-or-reversal-candle test, i.e. exactly
buy_common_relaxed_wick / sell_common_relaxed_wick. The relaxed values are read
from gates.LEGACY_COMMON_SNAPSHOT, written by the legacy gate evaluation of the
same pair and candle (nothing is recomputed, so the two can never disagree).
If the legacy gate was not evaluated for that candle the setup is vetoed
("fails closed"). A vetoed setup is still recorded as Shadowed, with the
reason, so the value of the gate stays measurable.

Elliott never touches the legacy alert registry sets, the dedup of legacy
alerts, the heat gate or the confluence score. Its outcome rows carry the wave
score in the score fields and are skipped by the Brain's legacy readers, so
the threshold learning of the MACD alerts is not mixed with Elliott scores.

A stored signal is immutable: the decision is taken on the last closed candle
only, from data that existed at that candle (elliott_wave.analyze never reads
beyond it), and nothing is rewritten later. What happens afterwards is
appended as separate events by elliott_tracker.

Redis cost (the point of this revision): a round-trip to Aiven is ~250 ms, so
this module spends a fixed, small number of round-trips regardless of how many
pairs / candidates there are:
  1 prefetch pipeline, launched before the CPU scan (latency hidden behind it)
  1 pipeline per delivery chunk of at most `cap` candidates (0 when nothing is
    eligible, which is the common case)
  1 pipeline for all shadow claims
  1 pipeline for all shadow rows
  1 pipeline for all tracker registrations
  1 pipeline for the tracker follow-up
  1 pipeline for all claim releases, only when something must be released
Claims are still taken ONLY for structures that can actually be delivered, so a
setup that was over cap is still deliverable on a later run.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import elliott_tracker as tracker
from alert_registry import ELLIOTT_REGISTRY, is_elliott_key
from alerts import (
    DIVIDER, _fmt_score, _format_bias_header, _format_price, _record_status_line,
    escape_markdown_v2, format_cloud_votes, queue_failed_alert, divergence_block_reason,
    divergence_contexts, divergence_message_line, divergence_trade_fields, merge_into_confluence,
    send_stage_message, append_to_pair_block, queue_stage_reversal_trigger, headsup_ichimoku_from_series, zone_block_reason,
)
from bot_config import cfg, format_ist_time, json_dumps, json_loads, logger
from brain_helpers import EVIDENCE_CARDS_KEY, evidence_block_lines, evidence_card_lookup
from elliott_wave import (
    Analysis, ElliottParams, FEATURE_VERSION, WaveEvent, WaveSetup, analyze, family_rank,
)
import day_limits
from fetcher import get_last_closed_index_from_array, detect_reversal_candle_pattern_with_context
from gates import LEGACY_COMMON_SNAPSHOT, legacy_common_wick_check, candle_spike_veto

from state import RedisKeyPrefix, RedisStateStore, _execute_pipeline, _rc, candidate_snapshot

__all__ = ["params_from_cfg", "scan_pair", "legacy_gate", "run_elliott_scan",
           "format_elliott_message", "alert_key_of", "deliver_enabled"]

INTERVAL_MIN = 15
_FAMILY_TITLE = {"wave3": "Wave 3", "wave5": "Wave 5", "abc": "ABC reversal"}


def params_from_cfg() -> ElliottParams:
    return ElliottParams(
        pivot_len=int(cfg.ELLIOTT_WAVE_PIVOT_LENGTH),
        lookback=int(cfg.ELLIOTT_WAVE_LOOKBACK),
        min_swing_atr=float(cfg.ELLIOTT_WAVE_MIN_SWING_ATR),
        atr_len=int(cfg.ELLIOTT_WAVE_ATR_LEN),
        interval_sec=INTERVAL_MIN * 60,
        min_score=float(cfg.ELLIOTT_WAVE_MIN_SCORE),
        watch_score=float(cfg.ELLIOTT_WAVE_WATCH_SCORE),
        max_entry_distance_atr=float(cfg.ELLIOTT_WAVE_MAX_ENTRY_DISTANCE_ATR),
        max_age_bars=int(cfg.ELLIOTT_WAVE_MAX_AGE_BARS),
        max_age_bars_wave5=int(cfg.ELLIOTT_WAVE_MAX_AGE_BARS) * 2,
        min_rr=float(cfg.ELLIOTT_WAVE_MIN_RR),
        enable_wave3=bool(cfg.ELLIOTT_WAVE_ENABLE_WAVE3),
        enable_wave5=bool(cfg.ELLIOTT_WAVE_ENABLE_WAVE5),
        enable_abc=bool(cfg.ELLIOTT_WAVE_ENABLE_ABC),
        enable_exhaustion=bool(cfg.ELLIOTT_WAVE_ENABLE_EXHAUSTION_EVENTS),
        primary_family=str(cfg.ELLIOTT_WAVE_PRIMARY_ENTRY),
        early_trigger=bool(cfg.ELLIOTT_WAVE_EARLY_TRIGGER),
        early_max_delay=int(cfg.ELLIOTT_WAVE_EARLY_MAX_DELAY),
        early_extra_score=float(cfg.ELLIOTT_WAVE_EARLY_EXTRA_SCORE),
        pb_first=bool(cfg.ELLIOTT_WAVE_PB_FIRST),
        pb_confirm_bars=int(cfg.REVERSAL_PB_CONFIRM_BARS),
        pb_min_depth_atr=float(cfg.ELLIOTT_WAVE_PB_MIN_DEPTH_ATR),
        pb_min_retr2=float(cfg.ELLIOTT_WAVE_PB_MIN_RETR2),
        pb_min_retr4=float(cfg.ELLIOTT_WAVE_PB_MIN_RETR4),
        pb_deep_min_retr=float(cfg.ELLIOTT_WAVE_PB_DEEP_MIN_RETRACE),
        pb_deep_lookback=int(cfg.ELLIOTT_WAVE_PB_DEEP_LOOKBACK),
    )

def alert_key_of(s: WaveSetup) -> str:
    key = f"elliott_{s.family}_{s.direction}"
    if key not in ELLIOTT_REGISTRY:
        raise KeyError(f"unregistered Elliott alert key: {key}")
    return key


def deliver_enabled(family: str) -> bool:
    return bool(getattr(cfg, f"ELLIOTT_WAVE_DELIVER_{family.upper()}", True))

def _jsonable(x: Any) -> Any:
    """numpy scalars / tuples / NaN -> plain JSON-safe values."""
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x

# ── the legacy common-relaxed + wick gate ────────────────────────────────
# The check itself is gates.legacy_common_wick_check(), shared with the EMA21 / line retests
# so the modules cannot drift. This wrapper only keeps the veto / detail shape the
# Elliott analysis expects.
def legacy_gate(pair: str, pd_15m: Any, i: int
                ) -> Tuple[Optional[Dict[str, Optional[str]]], Dict[str, Dict[str, Any]]]:
    """Per-direction veto reason (None = passes) plus a detail record per direction.

    pass  <=>  buy_trend_common_relaxed AND (buy_wick_ratio <= MIN_WICK_RATIO OR
               bullish reversal candle)          -- i.e. buy_common_relaxed_wick
    (sell mirrored). The 45m Gaussian filter is part of buy/sell_trend_common_relaxed and is
    named as the reason ("gaussian45") when it is the first failing component."""
    res = legacy_common_wick_check(pair, pd_15m, int(i), osc_group=bool(cfg.ELLIOTT_REQUIRE_OSC_GROUP))
    veto: Dict[str, Optional[str]] = {side: (None if ok else why) for side, (ok, why, _d) in res.items()}
    detail: Dict[str, Dict[str, Any]] = {side: det for side, (_ok, _why, det) in res.items()}
    return veto, detail

# ── per-pair scan (CPU only, no I/O) ─────────────────────────────────────
def _attach_divergence(pd_15m: Any, res: Analysis) -> None:
    """Stamp every candidate setup with its divergence fields, optional message line and, in live mode only,
    a block reason. Evaluated at the setup's own signal candle. Never raises, never blocks on missing data."""
    if not res.setups:
        return
    infos = divergence_contexts(pd_15m.open, pd_15m.high, pd_15m.low, pd_15m.close,
                                [int(s.signal_idx) for s in res.setups], pd_15m.volume)
    for s in res.setups:
        dctx = infos.get(int(s.signal_idx))
        if not dctx:
            continue
        key = alert_key_of(s)
        s.features.update(divergence_trade_fields(dctx, s.direction, key))
        line = divergence_message_line(dctx, s.direction, [key])
        if line:
            s.features["elliott_div_line"] = line
        why = divergence_block_reason(dctx, key)
        if why:
            s.features["elliott_div_block"] = why


def scan_pair(pair: str, pd_15m: Any, reference_time: int,
              params: ElliottParams) -> Tuple[Optional[int], Optional[Analysis]]:
    """Analyse the last CLOSED 15m candle. Returns (index, analysis) or (None, None)
    when the candle is missing / stale / unstable (same rule as the legacy scan).
    The legacy common-relaxed + wick gate is applied inside the analysis as a
    per-direction veto, and its detail is attached to every setup / event."""
    if pd_15m is None or len(pd_15m) == 0:
        return None, None
    i = get_last_closed_index_from_array(pd_15m.ts, INTERVAL_MIN, reference_time, pair)
    if i is None:
        return None, None
    veto, detail = legacy_gate(pair, pd_15m, int(i))
    def _strong_reversal(k: int, is_buy: bool) -> bool:
        bull, bear, _name, _leg = detect_reversal_candle_pattern_with_context(pd_15m, int(k))
        return bool(bull if is_buy else bear)

    res = analyze(pair, pd_15m.ts, pd_15m.open, pd_15m.high, pd_15m.low,
                  pd_15m.close, pd_15m.volume, end=int(i), params=params,
                  external_gate=veto,
                  rev_fn=_strong_reversal if cfg.ELLIOTT_WAVE_PB_ALL_PATTERNS else None)
    for s in res.setups:
        if detail:
            s.features["elliott_legacy_gate_detail"] = dict(detail.get(s.direction, {}))
    for ev in res.events:
        if detail:
            ev.features["elliott_legacy_gate_detail"] = dict(detail.get(ev.direction, {}))
    _attach_divergence(pd_15m, res)
    return int(i), res

# ── message ───────────────────────────────────────────────────────────
def _px(x: float) -> str:
    ax = abs(x)
    if ax >= 1000:
        return f"{x:,.2f}"
    if ax >= 1:
        return f"{x:.4f}".rstrip("0").rstrip(".")
    return f"{x:.6g}"


def _gate_line(s: WaveSetup) -> Optional[str]:
    d = s.features.get("elliott_legacy_gate_detail") or {}
    if not d or d.get("state") != "pass":
        return None
    parts = ["common relaxed ✓"]
    if d.get("ichimoku") is not None:
        parts.append("Ichimoku ✓")
    parts.append("wick/reversal ✓")
    return "Legacy gate: " + " · ".join(parts)

def _wave_status_line(s: WaveSetup) -> str:
    """'Elliott Wave 3 starting' (wave 3 / wave 5); other families keep their count text."""
    title = _FAMILY_TITLE[s.family]
    count = str(s.features.get("elliott_wave_count", "") or "")
    if count.endswith("starting"):
        return f"Elliott {title} starting"
    return f"Elliott {title} · {count}" if count else f"Elliott {title}"


def _plan_line(s: WaveSetup) -> str:
    """'🛡 SL $0.2422 | TP1 $0.2476 (5.8R) | TP2 $0.2508 (9.8R)'. R is measured from the
    setup's own entry and stop, so it is this setup's R, not the fixed 1%/2% scoring plan."""
    entry, stop = float(s.entry_price), float(s.stop)
    risk = abs(entry - stop)
    parts = [f"🛡 SL {_format_price(stop)}"]
    for i, t in enumerate(s.targets):
        r = f" ({abs(float(t) - entry) / risk:.1f}R)" if risk > 0 else ""
        parts.append(f"TP{i + 1} {_format_price(float(t))}{r}")
    return " | ".join(parts)


def _cloud_line_for(s: WaveSetup) -> Optional[str]:
    """The four cloud votes for this setup's direction, read from the legacy gate snapshot of the
    same candle. None when the switch is off or that snapshot is missing or from another candle."""
    if not getattr(cfg, "ENABLE_CLOUD_VOTE_LINE", True):
        return None
    snap = LEGACY_COMMON_SNAPSHOT.get(s.pair)
    if not snap or snap.get("ts") != int(s.signal_ts):
        return None
    votes = snap.get(f"clouds_{s.direction}")
    if not votes or len(votes) != 4:
        return None
    return format_cloud_votes(*votes)

def _setup_block(s: WaveSetup, verdict: Optional[str] = None,
                 evidence_lines: Optional[List[str]] = None,
                 record_line: Optional[str] = None,
                 cloud_line: Optional[str] = None) -> str:
    e = escape_markdown_v2
    side = "BUY" if s.direction == "buy" else "SELL"
    icon = "🟢" if s.direction == "buy" else "🔴"
    htf = {1: "aligned", -1: "against", 0: "flat", None: "n/a"}.get(s.htf_bias, "n/a")
    header = e(f"🌊{icon} {s.pair} — {side} | {_format_price(float(s.entry_price))}{_fmt_score(float(s.score), 100.0)}")
    # Ignored / cooldown setups keep only header + wave line + status line (like the MACD short form).
    if record_line and record_line.startswith(("⏭", "⏸")):
        return "\n".join([header, e(_wave_status_line(s)), e(record_line)])
    comp = [
        f"{k.replace('_', ' ')} {v.score:.0f}/{v.max_score:.0f}" + ("" if v.available else "*")
        for k, v in s.detail.items()
    ]
    half = (len(comp) + 1) // 2
    lines = [
        header,
        e(f"R/R {s.rr:.1f} · HTF {htf} · age {s.age_bars} bars"),
        e(_wave_status_line(s)),
        *([e(record_line)] if record_line else []),
        e(_plan_line(s)),
        e(f"Trigger {_px(s.trigger_level)} ({s.entry_distance_atr:.2f} ATR beyond)"),
        e(f"Invalidation {_px(s.invalidation)}"),
        e("Scores: " + " · ".join(comp[:half])),
        *([e(" · ".join(comp[half:]))] if comp[half:] else []),
    ]
    gl = _gate_line(s)
    if gl:
        lines.append(e(gl))
    dl = s.features.get("elliott_div_line")
    if dl:
        if str(dl).startswith("🚨"):
            lines.insert(0, e(str(dl)))     # divergence-risk warning goes first
        else:
            lines.append(e(str(dl)))
    if verdict:
        lines.append(e(verdict))
    if evidence_lines:
        lines.extend(e(x) for x in evidence_lines)
    if cloud_line:
        lines.append(e(cloud_line))
    return "\n".join(lines)

def _evidence_lines_for(s: WaveSetup, cards: Optional[Dict[str, Optional[Dict[str, Any]]]]) -> List[str]:
    """Informational evidence block for one setup. cards=None means 'not requested'. Never raises:
    a failure here only drops the block, never the alert."""
    if cards is None:
        return []
    try:
        return evidence_block_lines(cards.get(alert_key_of(s)), alert_key_of(s), s.direction)
    except Exception as exc:
        logger.debug(f"Elliott evidence block skipped: {exc!r}")
        return []

def format_elliott_message(setups: List[WaveSetup],
                           verdicts: Optional[Dict[str, str]] = None,
                           evidence_cards: Optional[Dict[str, Optional[Dict[str, Any]]]] = None,
                           record_lines: Optional[Dict[str, str]] = None,
                           cloud_lines: Optional[Dict[str, str]] = None,
                           bias_context: Optional[Any] = None) -> str:
    e = escape_markdown_v2
    verdicts = verdicts or {}
    record_lines = record_lines or {}
    cloud_lines = cloud_lines or {}
    body = "\n\n".join(
        _setup_block(s, verdicts.get(s.family), _evidence_lines_for(s, evidence_cards),
                     record_lines.get(s.event_id), cloud_lines.get(s.event_id)) for s in setups)
    # The OPEN time of the last closed 15m candle (the candle the setup fired on), like the
    # trade-update lines. It used to print the close time (open + 15 min).
    ts = max(s.signal_ts for s in setups)
    foot = (f"📆  {e(format_ist_time(ts, '%d-%m-%Y'))}{' ' * 24}"
            f"⏰ {e(format_ist_time(ts, '%H:%M IST'))}")
    tail = []
    if any(not v.available for s in setups for v in s.detail.values()):
        tail.append(e("* = input unavailable, scored 0"))
    tail.append(DIVIDER)
    if cfg.ENABLE_BIAS_HEADER and bias_context is not None:
        tail.append(_format_bias_header(bias_context))
    tail.append(foot)
    return f"{body}\n" + "\n".join(tail)

# ── persistence helpers ──────────────────────────────────────────────────
def _context(s: WaveSetup, disposition: str) -> Dict[str, Any]:
    """Everything the Brain may want to slice by, JSON-safe, frozen at signal time."""
    ctx: Dict[str, Any] = dict(s.features)
    ctx.update({
        # own feature namespace (fv1 is the legacy one and is deliberately not bumped)
        "feature_version": FEATURE_VERSION,
        "elliott_disposition": disposition,
        "elliott_trigger_level": s.trigger_level,
        "elliott_stop": s.stop,
        "elliott_targets": list(s.targets),
        "elliott_invalidation": s.invalidation,
        "elliott_atr": s.atr,
        "elliott_labels": {k: list(v) for k, v in s.labels.items()},
        "elliott_signal_ts": s.signal_ts,
    })
    return ctx


def _snapshot(s: WaveSetup, disposition: str) -> Dict[str, Any]:
    """The immutable signal snapshot archived by the tracker: the context plus the
    full per-pillar score breakdown (score / max / reason / values / available)."""
    snap = _context(s, disposition)
    snap["elliott_score"] = float(s.score)
    snap["elliott_status"] = s.status
    snap["elliott_reason"] = s.reason
    snap["elliott_rr"] = float(s.rr)
    snap["elliott_components"] = {
        k: {"score": v.score, "max": v.max_score, "available": v.available,
            "reason": v.reason, "values": v.values}
        for k, v in s.detail.items()
    }
    return _jsonable(snap)

def _candidate_snap(s: WaveSetup) -> Dict[str, Any]:
    """Signal-time snapshot for a candidate row that was not recorded. The Elliott path does
    not compute the MACD regime fields (adx / atr rank), so the row keeps the wave's own
    geometry and the legacy-gate state instead. Never raises."""
    try:
        snap: Dict[str, Any] = dict(candidate_snapshot(s.features, ts=int(s.signal_ts)))
        snap.update({
            "elliott_rr": round(float(s.rr), 3), "elliott_atr": float(f"{float(s.atr):.6g}"),
            "elliott_stop": float(f"{float(s.stop):.8g}"),
            "elliott_trigger_level": float(f"{float(s.trigger_level):.8g}"),
            "elliott_status": str(s.status),
            "elliott_legacy_gate": str(s.features.get("elliott_legacy_gate", "n/a")),
        })
        return snap
    except Exception:
        return {}

def _outcome_kwargs(pair: str, s: WaveSetup, disposition: str) -> Dict[str, Any]:
    return {
        "pair": pair,
        "alert_key": alert_key_of(s),
        "direction": s.direction,
        "entry_ts": int(s.signal_ts),
        "entry_price": float(s.entry_price),
        # The outcome store drops a row that has no score/total, so the wave score
        # (out of 100) is stored in those fields. It is NOT a confluence score:
        # archive_reader and Brain._parse_rows skip Elliott keys, so legacy
        # threshold learning never sees these rows.
        "confluence_score": float(s.score),
        "confluence_total": 100.0,
        "context": _jsonable(_context(s, disposition)),
    }

# ── claims ──────────────────────────────────────────────────────────
# A claim's value is this run's token, not "1". Attempt 1 is a plain SET NX EX
# (one command per name, exactly like claim_notice). Only if that pipeline's
# reply is lost does attempt 2 run the Lua below, which treats a key already
# holding OUR token as owned instead of mistaking it for a duplicate. A release
# only deletes a claim carrying our token, so it can never undo another run's
# claim. Same pattern as RedisStateStore.claim_recent_alert.
_CLAIM_LUA = """
local v = redis.call("GET", KEYS[1])
if v then
    if v == ARGV[1] then return 1 end
    return 0
end
redis.call("SET", KEYS[1], ARGV[1], "EX", ARGV[2])
return 1
"""
_RELEASE_LUA = """
if redis.call("GET", KEYS[1]) == ARGV[1] then
    return redis.call("DEL", KEYS[1])
end
return 0
"""


def _claim_value(sdb: RedisStateStore) -> str:
    return f"ew:{sdb._claim_token}"


def _notice_key(sdb: RedisStateStore, name: str) -> str:
    """Same keyspace as RedisStateStore.claim_notice (metadata:notice:<name>),
    so claims written by an older version are still honoured as held."""
    return f"{sdb.meta_prefix}notice:{name}"


def _event_ttl() -> int:
    return int(cfg.ELLIOTT_WAVE_EVENT_TTL_HOURS) * 3600


async def _claim_many(sdb: RedisStateStore, names: List[str], ttl_sec: int
                      ) -> Optional[List[bool]]:
    """Claim many notices in ONE pipeline. Returns a list of owned flags aligned
    with `names`, or None when the claim state is UNKNOWN (Redis trouble) — the
    caller must then fall back to a single claim, never assume "duplicate".
    A name repeated inside one batch is owned by its first occurrence only."""
    if not names:
        return []
    if sdb.degraded or not sdb._redis:
        return None
    val = _claim_value(sdb)
    keys = [_notice_key(sdb, n) for n in names]
    for attempt in (1, 2):
        try:
            async with _rc(sdb._redis).pipeline(transaction=False) as pipe:
                for k in keys:
                    if attempt == 1:
                        pipe.set(k, val, nx=True, ex=int(ttl_sec))
                    else:
                        pipe.eval(_CLAIM_LUA, 1, k, val, str(int(ttl_sec)))
                res = await asyncio.wait_for(_execute_pipeline(pipe), timeout=4.0)
            if not isinstance(res, (list, tuple)) or len(res) != len(names):
                raise RuntimeError("claim pipeline returned an unexpected result count")
            seen: set = set()
            out: List[bool] = []
            for n, r in zip(names, res):
                owned = bool(int(r or 0)) and n not in seen
                seen.add(n)
                out.append(owned)
            return out
        except Exception as exc:
            if attempt == 2:
                logger.warning(
                    f"Elliott batch claim failed for {len(names)} name(s): {exc!r}")
    return None


async def _claim_name(sdb: RedisStateStore, name: str, ttl_sec: int) -> Optional[bool]:
    """Single claim, same semantics as _claim_many. None = unknown (fail closed:
    an alert must not be sent when its dedup claim could not be established)."""
    res = await _claim_many(sdb, [name], ttl_sec)
    return None if res is None else res[0]


async def _release_many(sdb: RedisStateStore, names: List[str]) -> None:
    """Release every claim this run decided to give back, in ONE pipeline."""
    if not names or sdb.degraded or not sdb._redis:
        return
    val = _claim_value(sdb)
    try:
        async with _rc(sdb._redis).pipeline(transaction=False) as pipe:
            for n in dict.fromkeys(names):
                pipe.eval(_RELEASE_LUA, 1, _notice_key(sdb, n), val)
            await asyncio.wait_for(_execute_pipeline(pipe), timeout=3.0)
    except Exception as exc:
        logger.warning(f"Elliott claim release failed for {len(names)} name(s): {exc!r}")


async def _claim_pair_slots(sdb: RedisStateStore, pairs: List[str]
                            ) -> Dict[str, Optional[int]]:
    """Rolling per-pair limit for several pairs at once:
    ELLIOTT_WAVE_MAX_ALERTS_PER_PAIR slots, each held for
    ELLIOTT_WAVE_PAIR_WINDOW_HOURS. Slot 0 is tried for every pair in one
    pipeline; only pairs whose slot 0 was taken go on to slot 1, and so on. With
    MAX_ALERTS_PER_PAIR=1 that is exactly one command per pair in one RTT, and
    no slot is ever claimed that we do not use. An UNKNOWN claim state leaves
    the pair unslotted (fail closed) rather than trying further slots."""
    k_max = max(0, int(cfg.ELLIOTT_WAVE_MAX_ALERTS_PER_PAIR))
    ttl = int(cfg.ELLIOTT_WAVE_PAIR_WINDOW_HOURS) * 3600
    uniq = list(dict.fromkeys(pairs))
    slots: Dict[str, Optional[int]] = {p: None for p in uniq}
    if not uniq or k_max == 0:
        return slots
    pending = list(uniq)
    for k in range(k_max):
        if not pending:
            break
        names = [f"ewp:{p}:{k}" for p in pending]
        flags = await _claim_many(sdb, names, ttl)
        still: List[str] = []
        for pos, p in enumerate(pending):
            got = flags[pos] if flags is not None else None
            if got is None:
                got = await _claim_name(sdb, names[pos], ttl)
            if got is True:
                slots[p] = k
            elif got is False:
                still.append(p)
            else:
                slots[p] = -1             # unknown claim state, not "limit reached"
        pending = still
    return slots


# ── pending-outcome rows, batched ────────────────────────────────────────
# The two builders below mirror RedisStateStore.record_shadow_pending_outcome /
# record_pending_outcome EXACTLY for Elliott keys, which take the documented
# bypass path: no cooldown read, no "one open trade per pair" slot, no vote-count
# history (Elliott passes no confluence votes). For those keys the store performs
# exactly ONE Redis command — a plain SET on a deterministic key with the TTL
# below — so batching it is behaviour-preserving.
# Guards that must stay in sync with state.py:
#   shadow rows   require ENABLE_BRAIN (else the store returns "disabled")
#   recorded rows require ENABLE_WIN_RATE_FILTER (else nothing is owed)
#   non-Elliott alert keys are routed to the store, never mirrored
# If the batch write fails for ANY reason we fall back to the store method row by
# row, so a future schema change in state.py degrades speed, not correctness.
def _pending_ttl() -> int:
    return max((int(cfg.OUTCOME_LOOKAHEAD_CANDLES) + 4) * 15 * 60, 24 * 3600)

def _shadow_entry(pair: str, s: WaveSetup, disp: str, recorded_active: bool = False) -> Tuple[str, str, int, float]:
    ak = alert_key_of(s)
    ts = int(s.signal_ts)
    key = f"{RedisKeyPrefix.SHADOW_PENDING}{pair}:{ak}:{ts}"
    payload = json_dumps({
        "direction": s.direction,
        "entry_ts": ts,
        "entry_price": float(s.entry_price),
        "confluence_score": float(s.score),
        "confluence_total": 100.0,
        "confluence_votes": None,
        "context": {
            **_jsonable(_context(s, disp)),
            "cooldown_active": False,      # Elliott shadows never read the legacy cooldown
            "cooldown_hit_ts": None,
            "recorded_active": bool(recorded_active),
        },
    })
    return key, payload, _pending_ttl(), float(s.score) / 100.0


def _recorded_entry(pair: str, s: WaveSetup, disp: str) -> Tuple[str, str, int]:
    ak = alert_key_of(s)
    ts = int(s.signal_ts)
    key = f"{RedisKeyPrefix.OUTCOME_PENDING}{pair}:{ak}:{ts}"
    payload = json_dumps({
        "direction": s.direction,
        "entry_ts": ts,
        "entry_price": float(s.entry_price),
        "confluence_score": float(s.score),
        "confluence_total": 100.0,
        "confluence_votes": None,
        "adx_val": None,
        "context": _jsonable(_context(s, disp)),
        "signal_price": None,
        "fill_price": None,
        "fees_paid_pct": None,
        "effective_score": None,
        "effective_required": None,
        "macro_multiplier": None,
        "cluster_penalty": None,
        "gate_passed": None,
    })
    return key, payload, _pending_ttl()


async def _write_entries(sdb: RedisStateStore,
                         entries: List[Tuple[str, str, int]]) -> bool:
    """All pending rows in ONE pipeline. False = caller must fall back."""
    if not entries:
        return True
    if sdb.degraded or not sdb._redis:
        return False
    try:
        async with _rc(sdb._redis).pipeline(transaction=False) as pipe:
            for key, payload, ttl in entries:
                pipe.set(key, payload, ex=ttl)
            res = await asyncio.wait_for(_execute_pipeline(pipe), timeout=4.0)
        if not isinstance(res, (list, tuple)) or len(res) != len(entries):
            return False
        return not any(isinstance(r, BaseException) for r in res)
    except Exception as exc:
        logger.warning(
            f"Elliott pending-row pipeline failed ({len(entries)} row(s)): {exc!r}")
        return False


async def _record_shadow_batch(sdb: RedisStateStore,
                               owned: List[Tuple[str, WaveSetup, str]],
                               log: logging.Logger, stats: Dict[str, int]) -> List[str]:
    """Write the shadow rows for structures whose shadow claim we own.
    Returns the shadow-claim names that must be released (failed writes)."""
    if not owned:
        return []
    # Store parity: with the Brain off, record_shadow_pending_outcome returns
    # "disabled" — the claim is kept, no row is written, tracking still happens.
    if not getattr(cfg, "ENABLE_BRAIN", False):
        return []

    mirror: List[Tuple[str, WaveSetup, str]] = []
    entries: List[Tuple[str, str, int]] = []
    meta: List[Tuple[str, str, int, float]] = []
    _ra: Dict[str, bool] = {}
    for pair in {p for p, _s, _d in owned}:
        try:
            _ra[pair] = (await sdb.get_active_trade(pair, elliott=None)) is not None
        except Exception:
            _ra[pair] = False
    for pair, s, disp in owned:
        if not is_elliott_key(alert_key_of(s)):
            continue                      # not ours to mirror: use the store
        key, payload, ttl, ratio = _shadow_entry(pair, s, disp, _ra.get(pair, False))
        mirror.append((pair, s, disp))
        entries.append((key, payload, ttl))
        meta.append((pair, key, int(s.signal_ts), ratio))

    releases: List[str] = []
    if mirror and await _write_entries(sdb, entries):
        book = getattr(sdb, "_shadow_registered_this_run", None)
        for (pair, s, disp), (p, key, ts, ratio) in zip(mirror, meta):
            if book is not None:
                book[p] = (ts, ratio, key)
            stats["shadowed"] += 1
            if getattr(cfg, "ENABLE_SHADOW_ALERT_NOTICE", False) and hasattr(sdb, "shadow_notice_events"):
                sdb.shadow_notice_events.append({
                    "pair": pair, "alert_key": alert_key_of(s), "direction": s.direction,
                    "entry_ts": ts, "entry_price": float(s.entry_price),
                    "score": float(s.score), "total": 100.0, "reason": str(disp),
                })
            log.info(f"[{pair}] Shadow pending created: {alert_key_of(s)} @ {ts} → {key}")

        # Compare by structure_id, never by tuple equality: WaveSetup.__eq__ can
        # raise on array-bearing fields, and identity is not what we mean here.
        mirrored_ids = {s.structure_id for _, s, _ in mirror}
        owned = [t for t in owned if t[1].structure_id not in mirrored_ids]

    # Anything the mirror did not handle (or a failed pipeline): authoritative path.
    for pair, s, disp in owned:
        try:
            res_s = await sdb.record_shadow_pending_outcome(**_outcome_kwargs(pair, s, disp))
            if res_s == "failed":
                releases.append(f"ews:{s.structure_id}")
                stats["errors"] += 1
            elif res_s == "created":
                stats["shadowed"] += 1
        except Exception as exc:
            log.warning(f"[{pair}] Elliott shadow record failed: {exc!r}")
            stats["errors"] += 1
            releases.append(f"ews:{s.structure_id}")
    return releases


async def _record_delivered_batch(sdb: RedisStateStore,
                                  selected: List[Tuple[str, WaveSetup]],
                                  outcomes: List[Dict[str, Any]],
                                  log: logging.Logger) -> List[str]:
    """Recorded rows for the delivered setups. Returns the pairs whose row could
    not be recorded (the alert already went out, so this is an error, not a retry)."""
    if not getattr(cfg, "ENABLE_WIN_RATE_FILTER", False):
        return []                          # store parity: nothing is owed
    mirror: List[Tuple[str, WaveSetup]] = []
    entries: List[Tuple[str, str, int]] = []
    for (pair, s), kw in zip(selected, outcomes):
        if not is_elliott_key(str(kw.get("alert_key", ""))):
            continue
        mirror.append((pair, s))
        entries.append(_recorded_entry(pair, s, "delivered"))
    if mirror and await _write_entries(sdb, entries):
        for _p, _s in mirror:
            sdb.note_recorded_this_run(_p, alert_key_of(_s), _s.direction, int(_s.signal_ts))
            await day_limits.record_attempt(sdb, _p, _s.direction, int(_s.signal_ts))
            await sdb.mark_shadow_overlap(_p, int(_s.signal_ts))
        mirrored_ids = {s.structure_id for _, s in mirror}
        left = [(p, s) for p, s in selected if s.structure_id not in mirrored_ids]
    else:
        left = list(selected)
    failed: List[str] = []
    for pair, s in left:
        try:
            ok = await sdb.record_pending_outcome(**_outcome_kwargs(pair, s, "delivered"))
        except Exception as exc:
            log.error(f"[{pair}] Elliott outcome record raised: {exc!r}")
            ok = False
        if ok is False:
            failed.append(pair)
    return failed


# ── run-level entry point ────────────────────────────────────────────────
async def run_elliott_scan(
    parsed_cache: Dict[str, Tuple[Any, Any, Any]],
    pairs: List[str],
    reference_time: int,
    state_db: RedisStateStore,
    telegram_queue: Any,
    log: logging.Logger,
    suppress_delivery: bool = False,
    bias_context: Optional[Any] = None,
) -> Dict[str, int]:
    """Scan every pair on its last closed 15m candle, deliver the best eligible
    setups (caps + dedup) and record the rest as Shadowed. Then advance the
    follow-up of every tracked structure. Never raises."""
    stats = {"pairs": 0, "candidates": 0, "eligible": 0, "delivered": 0,
             "shadowed": 0, "duplicates": 0, "gated": 0, "pair_limited": 0,
             "events": 0, "tracked": 0, "resolved": 0, "errors": 0}
    if not cfg.ENABLE_ELLIOTT_WAVE:
        return stats
    try:
        return await _run(parsed_cache, pairs, reference_time, state_db,
                          telegram_queue, log, suppress_delivery, stats, bias_context)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        stats["errors"] += 1
        log.error(f"Elliott scan failed (legacy alerts unaffected): {exc!r}", exc_info=True)
        return stats


def _vol_ref(parsed_cache: Dict[str, Tuple[Any, Any, Any]], pair: str,
             idx: int) -> Optional[float]:
    pd_15m = (parsed_cache.get(pair) or (None, None, None))[0]
    return None if pd_15m is None else tracker.vol_ref_at(pd_15m.volume, idx)


def _track_record(pair: str, s: WaveSetup, disposition: str,
                  vol_ref: Optional[float]) -> Dict[str, Any]:
    return tracker.make_record(
        kind="setup", pair=pair, alert_key=alert_key_of(s), family=s.family,
        direction=s.direction, signal_ts=s.signal_ts, entry=s.entry_price, atr=s.atr,
        invalidation=s.invalidation, stop=s.stop, targets=s.targets, vol_ref=vol_ref,
        event_id=s.event_id, structure_id=s.structure_id, disposition=disposition,
        status=s.status, score=s.score,
        gate_state=str(s.features.get("elliott_legacy_gate", "n/a")), reason=s.reason)


async def _prefetch_evidence(sdb: RedisStateStore) -> Optional[Dict[str, Any]]:
    """The Brain's evidence-cards blob for the informational Telegram block. One GET, started
    before the CPU scan so its round trip is hidden. None on any failure; never raises."""
    if not getattr(cfg, "ALERT_EVIDENCE_BLOCK", True):
        return None
    try:
        raw = await sdb._safe_redis_op(lambda: _rc(sdb._redis).get(EVIDENCE_CARDS_KEY), 2.0, "evidence_cards_load")
        return json_loads(raw) if raw else None
    except asyncio.CancelledError:
        raise
    except Exception:
        return None

async def _pbf_headsups(scanned, params, parsed_cache, sdb, log) -> None:
    """ELLIOTT_WAVE_PB_FIRST: heads-up on the reversal candle of a Wave 3 / Wave 5 pullback that is the newest
    closed candle (the alert itself comes only if a later candle breaks its high, see elliott_wave._pb_first).
    Same queue, rules and dedup as the other reversal heads-ups (REVERSAL_TRIGGER_MODE)."""
    for pair, res in scanned:
        for n in ((res.diagnostics.get("pb_wait") or []) if res is not None else []):
            try:
                pd_15m = (parsed_cache.get(pair) or (None, None, None))[0]
                _ix = int(np.searchsorted(pd_15m.ts, int(n["ts"]))) if pd_15m is not None else -1
                if pd_15m is not None and candle_spike_veto(pair, pd_15m, _ix, str(n["direction"]))[0]:
                    continue
                if zone_block_reason(pair, pd_15m, _ix, str(n["direction"])):
                    continue
                price = float(pd_15m.close[_ix]) if pd_15m is not None else float(n["level"])
                _ichi = (headsup_ichimoku_from_series(pd_15m.high, pd_15m.low, pd_15m.close, _ix, str(n["direction"]) == "buy")
                         if pd_15m is not None else None)
                _q: Optional[Tuple[bool, str]] = None
                if pd_15m is not None and str(cfg.HEADSUP_QUALITY_GATE_MODE) != "off":
                    _q_ok, _q_why, _ = legacy_common_wick_check(
                        pair, pd_15m, _ix, osc_group=bool(cfg.ELLIOTT_REQUIRE_OSC_GROUP))[str(n["direction"])]
                    _q = (bool(_q_ok), str(_q_why))
                await queue_stage_reversal_trigger(
                    sdb, pair, str(n["direction"]), int(n["ts"]), float(n["level"]), float(n["stop_level"]), price,
                    f"Elliott {'Wave 3' if n['family'] == 'wave3' else 'Wave 5'} pullback reversal candle ({str(n['direction']).upper()})",
                    None, None,
                    {"families": [f"elliott_{n['family']}"], "kind": "elliott_pb_first", "pb_first": True,
                     "depth_atr": float(n["depth_atr"]), "deep_retrace": float(n["deep_retrace"])},
                    log, ichi=_ichi, quality=_q)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.warning(f"[{pair}] Elliott pullback-first heads-up failed: {exc!r}")


async def _reversal_headsups(all_c, parsed_cache, params, sdb, log) -> None:
    """REVERSAL_TRIGGER_MODE: an Elliott ABC setup on the newest closed candle that would be eligible
    but for the shared trend gate gets the early heads-up of the legacy reversal alerts (see
    alerts.queue_stage_reversal_trigger). Display only; the setup is handled exactly as before."""
    for pair, s, _primary in all_c:
        try:
            if (s.family != "abc" or int(s.age_bars) != 0 or not str(s.reason).startswith("legacy_gate:")
                    or str(s.reason) == "legacy_gate:gate_unavailable"):
                continue
            if (float(s.score) < float(params.min_score) or float(s.entry_distance_atr) > float(params.max_entry_distance_atr)
                    or not (np.isfinite(s.rr) and float(s.rr) >= float(params.min_rr))):
                continue                      # not eligible even with the gate open: no heads-up
            pd_15m = (parsed_cache.get(pair) or (None, None, None))[0]
            if pd_15m is None or len(pd_15m) == 0:
                continue
            idx = int(np.searchsorted(pd_15m.ts, int(s.signal_ts)))
            if idx >= len(pd_15m) or int(pd_15m.ts[idx]) != int(s.signal_ts):
                continue
            if candle_spike_veto(pair, pd_15m, idx, s.direction)[0]:
                continue
            hi, lo = float(pd_15m.high[idx]), float(pd_15m.low[idx])
            buy = s.direction == "buy"
            _ichi = headsup_ichimoku_from_series(pd_15m.high, pd_15m.low, pd_15m.close, idx, buy)
            _q: Optional[Tuple[bool, str]] = None
            if str(cfg.HEADSUP_QUALITY_GATE_MODE) != "off":
                _q_ok, _q_why, _ = legacy_common_wick_check(
                    pair, pd_15m, idx, osc_group=bool(cfg.ELLIOTT_REQUIRE_OSC_GROUP))[s.direction]
                _q = (bool(_q_ok), str(_q_why))
            await queue_stage_reversal_trigger(
                sdb, pair, s.direction, int(s.signal_ts), hi if buy else lo, lo if buy else hi, float(pd_15m.close[idx]),
                f"Elliott ABC correction complete ({s.direction.upper()})", s.features.get("elliott_div_line"),
                "divergence_reversal_off" if s.features.get("elliott_div_block") == "divergence_reversal_off" else None,
                {"families": ["elliott_abc"], "kind": "elliott_setup", "score": float(s.score),
                 "gate": str(s.reason)}, log, ichi=_ichi, quality=_q)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.warning(f"[{pair}] Elliott reversal heads-up failed: {exc!r}")

def _spike_guard_filter(
    all_c: List[Tuple[str, WaveSetup, bool]],
    events: List[Tuple[str, WaveEvent]],
    parsed_cache: Dict[str, Tuple[Any, Any, Any]],
    last_idx: Dict[str, int],
    log: logging.Logger,
) -> Tuple[List[Tuple[str, WaveSetup, bool]], List[Tuple[str, WaveEvent]]]:
    """Global 15m candle-spike guard: drop setups AND exhaustion events whose side
    is invalidated by the last closed 15m candle's move vs the previous closed close.
    Removed BEFORE delivery selection, heads-ups, shadow recording and tracker
    registration: nothing is sent, recorded or shadowed for them. Already-tracked
    structures are unaffected (update_all still advances them). Fails open when the
    pair's candle data is missing. Returns (all_c, events)."""
    if not (cfg.ENABLE_CANDLE_SPIKE_GUARD or (cfg.ENABLE_DAY_LIMITS and day_limits.BLOCKED)):
        return all_c, events

    def _vetoed(pair: str, direction: str) -> bool:
        pd15 = (parsed_cache.get(pair) or (None, None, None))[0]
        i = last_idx.get(pair)
        return (pd15 is not None and i is not None
                and candle_spike_veto(pair, pd15, int(i), str(direction))[0])

    kept_c = [t for t in all_c if not _vetoed(t[0], t[1].direction)]
    kept_ev = [t for t in events if not _vetoed(t[0], t[1].direction)]
    n_c, n_ev = len(all_c) - len(kept_c), len(events) - len(kept_ev)
    if n_c or n_ev:
        log.info(f"🌊 Elliott: candle-spike guard invalidated {n_c} setup(s) and "
                 f"{n_ev} exhaustion event(s) — not sent, not recorded, not shadowed")
    return kept_c, kept_ev

def _zone_block_filter(all_c: List[Tuple[str, WaveSetup, bool]], events: List[Tuple[str, WaveEvent]],
                       parsed_cache: Dict[str, Tuple[Any, Any, Any]], last_idx: Dict[str, int],
                       log: logging.Logger) -> Tuple[List[Tuple[str, WaveSetup, bool]], List[Tuple[str, WaveEvent]]]:
    """Drop setups and events whose side closed inside / right next to an opposing zone."""
    seen: Dict[Tuple[str, str], Optional[str]] = {}

    def blocked(pair: str, side: str) -> bool:
        if (pair, side) not in seen:
            pd_15m = (parsed_cache.get(pair) or (None, None, None))[0]
            seen[(pair, side)] = (zone_block_reason(pair, pd_15m, last_idx[pair], side)
                                  if pair in last_idx else None)
            if seen[(pair, side)]:
                log.info(f"[{pair}] ⛔ Elliott {side.upper()} held back: {seen[(pair, side)]}")
        return bool(seen[(pair, side)])

    return ([t for t in all_c if not blocked(t[0], t[1].direction)],
            [t for t in events if not blocked(t[0], t[1].direction)])


async def _run(parsed_cache, pairs, reference_time, sdb, tg, log, suppress, stats,
               bias_context=None) -> Dict[str, int]:
    if cfg.DRY_RUN_MODE:
        log.info("🌊 Elliott: DRY_RUN_MODE — scan skipped (nothing is claimed or recorded)")
        return stats
    if sdb.degraded:
        log.warning("🌊 Elliott: Redis unavailable — scan skipped (no way to deduplicate)")
        return stats

    params = params_from_cfg()

    # One pipeline for both tracker hashes, started BEFORE the CPU scan so its
    # ~250 ms round-trip is paid by the analysis, not added to it.
    prefetch_task = asyncio.create_task(tracker.prefetch(sdb))
    evidence_task = asyncio.create_task(_prefetch_evidence(sdb))
    try:
        sem = asyncio.Semaphore(max(1, int(cfg.EVAL_CONCURRENCY_LIMIT)))
        last_idx: Dict[str, int] = {}
        async def _one(pair: str):
            async with sem:
                pd_15m = (parsed_cache.get(pair) or (None, None, None))[0]
                try:
                    i, res = await asyncio.to_thread(scan_pair, pair, pd_15m,
                                                     reference_time, params)
                except Exception as exc:
                    log.warning(f"[{pair}] Elliott analysis failed: {exc!r}")
                    stats["errors"] += 1
                    return pair, None
                if i is not None:
                    last_idx[pair] = i
                return pair, res

        scanned = await asyncio.gather(*[_one(p) for p in pairs])
        track_pre, stats_pre = await prefetch_task
    except BaseException:
        prefetch_task.cancel()
        evidence_task.cancel()
        raise

    # (pair, setup, is_primary) for every triggered candidate; primary = best per pair.

    all_c: List[Tuple[str, WaveSetup, bool]] = []
    events: List[Tuple[str, WaveEvent]] = []
    for pair, res in scanned:
        if res is None:
            continue
        stats["pairs"] += 1
        for s in res.setups:
            all_c.append((pair, s, s is res.primary))
        for ev in res.events:
            events.append((pair, ev))

    # ── Global 15m candle-spike guard (setups AND exhaustion events) ──
    all_c, events = _spike_guard_filter(all_c, events, parsed_cache, last_idx, log)
    # ── Opposing MTF S/R zone: not sent, not recorded, not shadowed ──
    all_c, events = _zone_block_filter(all_c, events, parsed_cache, last_idx, log)
    stats["candidates"] = len(all_c)
    stats["eligible"] = sum(1 for _, s, _p in all_c if s.status == "eligible")
    stats["gated"] = sum(1 for _, s, _p in all_c if str(s.reason).startswith("legacy_gate:"))
    stats["events"] = len(events)

    # ── delivery selection: primary + eligible + family switch, best first ──
    can_send = (bool(cfg.ELLIOTT_WAVE_TELEGRAM_ENABLED) and not suppress)
    why_not: Dict[str, str] = {}      # event_id -> disposition for non-delivered rows
    deliverable: List[Tuple[str, WaveSetup]] = []
    for pair, s, is_primary in all_c:
        if s.status != "eligible":
            why_not[s.event_id] = s.status if s.status == "watch" else f"rejected:{s.reason}"
        elif not is_primary:
            why_not[s.event_id] = "not_primary"
        elif s.features.get("elliott_div_block"):
            why_not[s.event_id] = str(s.features["elliott_div_block"]) 
        elif not deliver_enabled(s.family):
            why_not[s.event_id] = "delivery_off_family"
        elif not can_send:
            why_not[s.event_id] = "delivery_off"
        else:
            deliverable.append((pair, s))
        if s.features.get("elliott_pb_first") and int(s.age_bars) == 0 and s.event_id in why_not:
            # The break candle of a pullback-first heads-up: say why it is not an alert.
            log.info(f"[{pair}] Elliott pullback-first {s.family} {s.direction.upper()} break on the newest candle "
                     f"not delivered: {why_not[s.event_id]} (score {float(s.score):.1f}, "
                     f"entry distance {float(s.entry_distance_atr):.2f} ATR, rr {float(s.rr):.2f})")

    if cfg.REVERSAL_TRIGGER_MODE != "off":
        await _reversal_headsups(all_c, parsed_cache, params, sdb, log)
        if params.pb_first:
            await _pbf_headsups(scanned, params, parsed_cache, sdb, log)
    primary_family = str(cfg.ELLIOTT_WAVE_PRIMARY_ENTRY)
    deliverable.sort(key=lambda t: (-t[1].score,
                                    family_rank(t[1].family, primary_family), t[0]))

    cap = max(0, int(cfg.ELLIOTT_WAVE_MAX_ALERTS_PER_RUN))
    ttl = _event_ttl()
    selected: List[Tuple[str, WaveSetup]] = []
    slots: Dict[str, Tuple[str, int]] = {}      # event_id -> (pair, slot)
    duplicates: set = set()
    releases: List[str] = []                    # flushed in ONE pipeline, once

    # Claim in chunks of exactly the remaining need. A structure is claimed ONLY
    # if it can still be delivered, so an over-cap setup stays deliverable on a
    # later run (this is why we do NOT pre-claim a buffer).
    idx = 0
    while idx < len(deliverable) and len(selected) < cap:
        chunk = deliverable[idx: idx + max(1, cap - len(selected))]
        idx += len(chunk)
        names = [f"ewd:{s.structure_id}" for _, s in chunk]
        flags = await _claim_many(sdb, names, ttl)
        owned: List[Tuple[str, WaveSetup]] = []
        for pos, (pair, s) in enumerate(chunk):
            got = flags[pos] if flags is not None else None
            if got is None:
                got = await _claim_name(sdb, names[pos], ttl)
            if got is None:
                # Unknown claim state: never call this a duplicate, never deliver.
                log.warning(f"[{pair}] Elliott claim state unknown — setup skipped")
                stats["errors"] += 1
                why_not[s.event_id] = "claim_error"
                continue
            if not got:
                duplicates.add(s.event_id)
                stats["duplicates"] += 1
                continue
            owned.append((pair, s))
        if not owned:
            continue
        pair_slots = await _claim_pair_slots(sdb, [p for p, _ in owned])
        for pair, s in owned:
            slot = pair_slots.get(pair)
            if slot == -1:
                releases.append(f"ewd:{s.structure_id}")   # nothing sent: let a later run retry
                why_not[s.event_id] = "claim_error"
                stats["errors"] += 1
                continue
            if slot is None:
                # the structure stays claimed: it is not delivered later, only recorded
                why_not[s.event_id] = "pair_limit"
                stats["pair_limited"] += 1
                continue
            slots[s.event_id] = (pair, slot)
            selected.append((pair, s))
    for pair, s in deliverable[idx:]:
        why_not[s.event_id] = "over_cap"

    delivered_ids: set = set()
    if selected:
        verdicts = await tracker.verdicts_for(
            sdb, [s.family for _, s in selected], preloaded_stats=stats_pre)
        evidence_cards: Optional[Dict[str, Optional[Dict[str, Any]]]] = None
        if getattr(cfg, "ALERT_EVIDENCE_BLOCK", True):
            try:
                _blob = await evidence_task
                _max_age = float(getattr(cfg, "ALERT_EVIDENCE_MAX_AGE_HOURS", 36.0)) * 3600.0
                evidence_cards = {
                    alert_key_of(s): evidence_card_lookup(_blob, alert_key_of(s), s.direction, _max_age)
                    for _, s in selected
                }
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.debug(f"Elliott evidence cards unavailable: {exc!r}")
                evidence_cards = {}

        rec_state = await _one_trade_gate(sdb, selected, log)
        delivered_ids = await _deliver(selected, reference_time, sdb, tg, log,
                                       stats, why_not, verdicts, releases,
                                       evidence_cards=evidence_cards, rec_state=rec_state,
                                       bias_context=bias_context)

        for _, s in selected:
            if s.event_id not in delivered_ids and s.event_id in slots:
                p, k = slots[s.event_id]
                releases.append(f"ewp:{p}:{k}")

    # ── shadow recording of everything not delivered (once per structure) ──
    # Track what we own this run (delivered setups + won ews: claims), plus any
    # claim-loser that has NO open track record — see the elif below.
    recorded_for_tracking: List[Tuple[str, WaveSetup, str]] = []
    shadow_candidates: List[Tuple[str, WaveSetup, str]] = []
    for pair, s, _p in all_c:
        if s.event_id in delivered_ids:
            recorded_for_tracking.append((pair, s, why_not.get(s.event_id, "delivered")))
            continue
        if s.event_id in duplicates:
            continue
        disp = why_not.get(s.event_id, "not_delivered")
        if not cfg.ELLIOTT_WAVE_SHADOW_MODE:
            continue
        if disp.startswith("rejected:") and not cfg.ELLIOTT_WAVE_SHADOW_REJECTED:
            continue
        shadow_candidates.append((pair, s, disp))

    if shadow_candidates:
        # A structure with an open track record already holds its shadow claim (the
        # record is only ever created by the run that won it), so it needs no claim
        # command at all. This removes the one SET NX per persisting structure per
        # run, which is the whole steady-state cost of this block.
        known = track_pre if track_pre is not None else {}
        fresh = [t for t in shadow_candidates if t[1].structure_id not in known]
        snames = [f"ews:{s.structure_id}" for _, s, _ in fresh]
        sflags = await _claim_many(sdb, snames, ttl) if fresh else []
        owned_shadows: List[Tuple[str, WaveSetup, str]] = []
        for pos, (pair, s, disp) in enumerate(fresh):
            got = sflags[pos] if sflags is not None else None
            if got is None:
                got = await _claim_name(sdb, snames[pos], ttl)
            if got is None:
                stats["errors"] += 1
                got = False
            if got:
                owned_shadows.append((pair, s, disp))
                recorded_for_tracking.append((pair, s, disp))
            # A claim loser is NEVER re-registered here: if its record was resolved
            # and removed, re-adding it would count the same structure twice. The
            # registration guard in tracker.register_many enforces this as well.
        releases.extend(await _record_shadow_batch(sdb, owned_shadows, log, stats))

    if releases:
        await _release_many(sdb, releases)

    # ── follow-up: register new structures / events, then advance all of them ──
    reg_items: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    for pair, s, disp in recorded_for_tracking:
        try:
            rec = _track_record(pair, s, disp, _vol_ref(parsed_cache, pair, s.signal_idx))
            reg_items.append((rec, _snapshot(s, disp)))
        except Exception as exc:
            log.warning(f"[{pair}] Elliott tracker register failed: {exc!r}")
    for pair, ev in events:
        try:
            rec = tracker.make_record(
                kind="event", pair=pair, alert_key=f"elliott_exhaustion_{ev.direction}",
                family="exhaustion", direction=ev.direction, signal_ts=ev.signal_ts,
                entry=ev.entry_price, atr=ev.atr, invalidation=ev.invalidation, stop=None,
                targets=ev.targets, vol_ref=_vol_ref(parsed_cache, pair, ev.signal_idx),
                event_id=ev.event_id, structure_id=ev.structure_id, disposition="event",
                status="event", score=float(ev.score),
                gate_state=str(ev.features.get("elliott_legacy_gate", "n/a")), reason="")
            snap = _jsonable({**ev.features, "feature_version": FEATURE_VERSION,
                              "elliott_signs": ev.signs,
                              "elliott_labels": {k: list(v) for k, v in ev.labels.items()}})
            reg_items.append((rec, snap))
        except Exception as exc:
            log.warning(f"[{pair}] Elliott event register failed: {exc!r}")

    added: Dict[str, Dict[str, Any]] = {}
    try:
        added = await tracker.register_many(sdb, reg_items, log)
    except Exception as exc:
        log.warning(f"Elliott tracker register batch failed: {exc!r}")

    # prefetched map + this run's additions == a post-register HGETALL, minus 1 RTT
    merged = None if track_pre is None else {**track_pre, **added}
    prog = await tracker.update_all(sdb, parsed_cache, last_idx, log, preloaded=merged)
    stats["tracked"], stats["resolved"] = prog["tracked"], prog["resolved"]

    log.info(
        f"🌊 Elliott: {stats['pairs']} pair(s), {stats['candidates']} candidate(s), "
        f"{stats['eligible']} eligible, {stats['gated']} vetoed by legacy gate, "
        f"{stats['delivered']} delivered, {stats['shadowed']} shadowed, "
        f"{stats['duplicates']} duplicate(s), {stats['pair_limited']} pair-limited, "
        f"{stats['events']} exhaustion event(s), {stats['tracked']} tracked, "
        f"{stats['resolved']} resolved"
    )
    return stats

async def _one_trade_gate(sdb: RedisStateStore, selected: List[Tuple[str, WaveSetup]],
                          log: logging.Logger) -> Dict[str, Tuple[str, Optional[Dict[str, Any]]]]:
    """event_id -> ('RECORDED' | 'IGNORED' | 'COOLDOWN', detail) for the setups about to be sent.
    Empty (everything records, as before) when the switch or the win-rate filter is off.
    Fails open: a Redis problem records normally."""
    out: Dict[str, Tuple[str, Optional[Dict[str, Any]]]] = {}
    if not (getattr(cfg, "ONE_TRADE_ACROSS_SOURCES", True) and cfg.ENABLE_WIN_RATE_FILTER):
        return out
    for pair, s in selected:
        try:
            out[s.event_id] = await sdb.pair_record_state(pair, int(s.signal_ts), s.direction)
        except Exception as exc:
            log.warning(f"[{pair}] Elliott one-trade check failed (recording normally): {exc!r}")
    return out


async def _deliver(selected: List[Tuple[str, WaveSetup]], reference_time: int,
                   sdb: RedisStateStore, tg: Any, log: logging.Logger,
                   stats: Dict[str, int], why_not: Dict[str, str],
                   verdicts: Optional[Dict[str, str]] = None,
                   releases: Optional[List[str]] = None,
                   evidence_cards: Optional[Dict[str, Optional[Dict[str, Any]]]] = None,
                   rec_state: Optional[Dict[str, Tuple[str, Optional[Dict[str, Any]]]]] = None,
                   bias_context: Optional[Any] = None) -> set:
    """Send ONE Telegram message with the selected setups, then record them as
    Recorded outcomes. A failed send is parked in the dead-letter queue together
    with the outcome rows it owes; if even that fails the claims are released so
    the next run can try again."""
    releases = releases if releases is not None else []
    rec_state = rec_state or {}
    # A pair with an open trade (any source) or in cooldown still gets the alert, labelled;
    # only the Recorded row is skipped.
    recordable = [(p, s) for p, s in selected
                  if rec_state.get(s.event_id, ("RECORDED", None))[0] == "RECORDED"]
    blocked = [(p, s) for p, s in selected
               if rec_state.get(s.event_id, ("RECORDED", None))[0] != "RECORDED"]
    record_lines = {s.event_id: _record_status_line(*rec_state[s.event_id]) for _, s in blocked}
    if cfg.ENABLE_WIN_RATE_FILTER:
        # Same label as the MACD alerts: this setup is written to the Recorded outcomes.
        for _, s in recordable:
            record_lines[s.event_id] = _record_status_line("RECORDED", None)
    cloud_lines = {s.event_id: cl for _, s in selected if (cl := _cloud_line_for(s))}
    # Setups on the same pair, side and candle as a confluence message already sent are shown on
    # that message's setup line (ALERT_MERGE_SAME_CANDLE) and leave this message; they are still
    # delivered, claimed and recorded exactly as below. Merge off / no target / failed edit = the
    # setup stays in this message, as before.
    merged_ids: set = set()
    standalone: List[Tuple[str, WaveSetup]] = []
    for it in selected:
        _p, _s = it
        _side = "BUY" if _s.direction == "buy" else "SELL"
        if await merge_into_confluence(tg, _p, _s.direction, int(_s.signal_ts),
                                       [f"Elliott {_FAMILY_TITLE[_s.family]} {_side}"]):
            merged_ids.add(_s.event_id)
        elif await append_to_pair_block(tg, _p, int(_s.signal_ts), _setup_block(
                _s, (verdicts or {}).get(_s.family), _evidence_lines_for(_s, evidence_cards),
                record_lines.get(_s.event_id), cloud_lines.get(_s.event_id))):
            merged_ids.add(_s.event_id)
        else:
            standalone.append(it)
    if merged_ids:
        stats["merged"] = stats.get("merged", 0) + len(merged_ids)
    message = (format_elliott_message([s for _, s in standalone], verdicts, evidence_cards, record_lines,
                                      cloud_lines, bias_context) if standalone else "")
    outcomes = [_outcome_kwargs(p, s, "delivered") for p, s in recordable]
    sent = False
    try:
        _dirs = {s.direction for _p, s in standalone}
        sent = (bool(await send_stage_message(tg, message, next(iter(_dirs)) if len(_dirs) == 1 else None,
                                              bias_context)) if standalone else True)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        log.error(f"Elliott Telegram send raised: {exc!r}")

    if sent:
        for pair in await _record_delivered_batch(sdb, recordable, outcomes, log):
            stats["errors"] += 1
            log.error(f"[{pair}] Elliott alert sent but its outcome row could not be recorded")
        for pair, s in blocked:
            st, det = rec_state[s.event_id]
            log.info(f"[{pair}] Elliott NOT RECORDED ({st}): {alert_key_of(s)} @ {int(s.signal_ts)}")
            await sdb.log_candidate_event(
                pair, alert_key_of(s), s.direction, int(s.signal_ts),
                "ignored_open_trade" if st == "IGNORED" else "ignored_cooldown",
                {"open_key": (det or {}).get("alert_key"), "open_direction": (det or {}).get("direction"),
                 "hit_ts": (det or {}).get("hit_ts"),
                 "entry_price": float(s.entry_price), "score": float(s.score), "total": 100.0,
                 "snap": _candidate_snap(s)})
        stats["delivered"] += len(selected)
        return {s.event_id for _, s in selected}
    # The standalone message failed. Setups already merged into the confluence message WERE
    # delivered: record them now; the DLQ owns only the standalone message and its rows.
    if merged_ids:
        merged_rec = [(p, s) for p, s in recordable if s.event_id in merged_ids]
        for pair in await _record_delivered_batch(
                sdb, merged_rec, [_outcome_kwargs(p, s, "delivered") for p, s in merged_rec], log):
            stats["errors"] += 1
            log.error(f"[{pair}] Elliott alert merged but its outcome row could not be recorded")
        for pair, s in blocked:
            if s.event_id in merged_ids:
                st, det = rec_state[s.event_id]
                log.info(f"[{pair}] Elliott NOT RECORDED ({st}): {alert_key_of(s)} @ {int(s.signal_ts)}")
                await sdb.log_candidate_event(
                    pair, alert_key_of(s), s.direction, int(s.signal_ts),
                    "ignored_open_trade" if st == "IGNORED" else "ignored_cooldown",
                    {"open_key": (det or {}).get("alert_key"), "open_direction": (det or {}).get("direction"),
                     "hit_ts": (det or {}).get("hit_ts"),
                     "entry_price": float(s.entry_price), "score": float(s.score), "total": 100.0,
                     "snap": _candidate_snap(s)})
        stats["delivered"] += len(merged_ids)
    own_outcomes = [_outcome_kwargs(p, s, "delivered") for p, s in recordable if s.event_id not in merged_ids]
    queued = await queue_failed_alert(
        sdb, "ELLIOTT", message, int(reference_time), [], "elliott_wave", log,
        outcomes=own_outcomes,   # only the rows this pair may record; a blocked setup owes none
    )
    if queued:
        # Delivery is owed and will be retried by the DLQ replay; keep the claims.
        for _, s in standalone:
            why_not[s.event_id] = "send_failed_queued"
        return {s.event_id for _, s in selected}

    for _, s in standalone:
        releases.append(f"ewd:{s.structure_id}")
        why_not[s.event_id] = "send_failed"
    stats["errors"] += 1
    return set(merged_ids)