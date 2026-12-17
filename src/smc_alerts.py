"""smc_alerts — run-level wiring for the independent SMC engine (smc_engine.py).

Called ONCE per run, after the legacy alerts and the Elliott scan, so it cannot change
any legacy decision. It follows the elliott_alerts.py precedent:

  * its own registry (alert_registry.SMC_REGISTRY), its own Redis claims, its own caps
    and its own Telegram message;
  * it consumes gates._eval_gate's snapshot only through the shared legacy gate
    (legacy_gate_for -> gates.passes_legacy_common_wick, fail-closed); it never goes
    through the confluence gate, the veto pipeline,
    the cooldown, or the "one open trade per pair" slot;
  * it never writes a Recorded (OUTCOME_PENDING) row. Every event, delivered or not,
    gets ONE shadow row (SHADOW_PENDING) so its outcome is graded the same way whether
    delivery is on or off. SMC rows are skipped by the legacy slot scans and by the
    legacy readers (state.py / archive_reader.py / brain.py hunks, see Patch 3).

Identity and restart safety: smc_engine.evaluate() is a pure function of the closed
candles, so the same window always gives the same signals. Redis only remembers which
event identities were already handled:

    smcd:<event_id>   delivery claim  (TTL SMC_EVENT_TTL_HOURS)
    smcs:<event_id>   shadow-row claim (same TTL)
    smco:<pair>:<key> open-shadow cap per pair/alert key (TTL = outcome horizon)

A Cloudflare retry, a restart or a bounded back-fill (SMC_BACKFILL_CANDLES) therefore
cannot alert or record twice. An UNKNOWN claim state (Redis trouble) never delivers.

Context metadata (Additional_inputs phase 1) is attached to every row and message as
plain data: 15m EMA200 side/distance, ATR-normalised sizes, optional RVOL. It is never
a gate. The 4H/1H context layer is a separate, approval-gated phase ("htf": "not_enabled").
"""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

import smc_context as cx
from alert_registry import get_spec, is_elliott_key, is_smc_key
from alerts import (
    DIVIDER, _format_bias_header, _format_price, _record_status_line, escape_markdown_v2,
    queue_failed_alert, divergence_block_reason, divergence_contexts, divergence_message_line,
    divergence_trade_fields, merge_into_confluence, send_stage_message, queue_stage_reversal_trigger,
)
from bot_config import cfg, format_ist_time, json_dumps, logger
from fetcher import PriceData, detect_reversal_candle_pattern, get_last_closed_index_from_array
from gates import passes_legacy_common_wick
from indicators import (
    _pine_swings, calculate_adx_core, calculate_atr_rma, calculate_gaussian_trend_numpy,
    calculate_pine_order_blocks, calculate_rsi_core, calculate_smc_structure, ema_loop_pine,
)
from smc_engine import (
    PRIO_ACTIONABLE, PRIO_EVENT, PRIO_INFO, TIER_RANK, SmcInputs, SmcParams,
    SmtSeries, SmcSignal, contiguous_start, evaluate, integrity_ok, smt_signals,
)
from state import RedisKeyPrefix, RedisStateStore, _execute_pipeline, _rc

__all__ = ["params_from_cfg", "ctx_params_from_cfg", "scan_pair", "run_smc_scan",
           "format_smc_message", "deliver_enabled", "superseded_legacy_keys", "SMC_FEATURE_VERSION"]

INTERVAL_MIN = 15
SMC_FEATURE_VERSION = "smc3"
_FAMILY_TITLE = {
    "ob": "Order Block", "eq": "Equilibrium", "choch_internal": "CHoCH internal",
    "choch_swing": "CHoCH swing", "choch_fvg": "CHOCH FVG BOUNCE",
    "choch_immediate": "CHoCH immediate reversal",
    "sweep": "Liquidity sweep", "reversal": "Reversal candle",
    "div_rsi": "RSI divergence (early)", "div_rsi_strong": "RSI divergence (confirmed)",
    "fvg_create": "FVG created", "fvg_reject": "FVG rejection", "bos": "BOS",
    "breaker": "Breaker retest", "mitigation": "Mitigation retest",
    "poi_tap": "POI tap", "smt": "SMT divergence",
}
_TIER_BADGE = {"none": "event", "basic": "Basic", "moderate": "Moderate", "strong": "Strong"}
_PRIO_NAME = {PRIO_ACTIONABLE: "actionable", PRIO_EVENT: "event", PRIO_INFO: "info"}


# ── configuration ─────────────────────────────────────────────────────────
def params_from_cfg() -> SmcParams:
    return SmcParams(
        min_reject_wick_pct=float(cfg.SMC_MIN_REJECT_WICK_PCT),
        min_body_pct=float(cfg.SMC_MIN_BODY_PCT),
        max_opposite_wick_pct=float(cfg.SMC_MAX_OPPOSITE_WICK_PCT),
        strong_body_pct=float(cfg.SMC_STRONG_BODY_PCT),
        strong_close_loc=float(cfg.SMC_STRONG_CLOSE_LOC),
        min_body_atr=float(cfg.SMC_MIN_BODY_ATR),
        ob_min_quality=str(cfg.SMC_OB_MIN_QUALITY),
        eq_min_quality=str(cfg.SMC_EQ_MIN_QUALITY),
        choch_fvg_min_quality=str(cfg.SMC_CHOCH_FVG_MIN_QUALITY),
        choch_immediate_min_quality=str(cfg.SMC_CHOCH_IMMEDIATE_MIN_QUALITY),
        sweep_min_quality=str(cfg.SMC_SWEEP_MIN_QUALITY),
        reversal_min_quality=str(cfg.SMC_REVERSAL_MIN_QUALITY),
        div_confirm_min_quality=str(cfg.SMC_DIV_CONFIRM_MIN_QUALITY),
        fvg_reject_min_quality=str(cfg.SMC_FVG_REJECT_MIN_QUALITY),
        breaker_min_quality=str(cfg.SMC_BREAKER_MIN_QUALITY),
        mitigation_min_quality=str(cfg.SMC_MITIGATION_MIN_QUALITY),
        enable_ob=bool(cfg.SMC_ENABLE_OB),
        enable_eq=bool(cfg.SMC_ENABLE_EQ),
        enable_choch_internal=bool(cfg.SMC_ENABLE_CHOCH_INTERNAL),
        enable_choch_swing=bool(cfg.SMC_ENABLE_CHOCH_SWING),
        enable_choch_fvg=bool(cfg.SMC_ENABLE_CHOCH_FVG),
        enable_choch_immediate=bool(cfg.SMC_ENABLE_CHOCH_IMMEDIATE),
        enable_sweep=bool(cfg.SMC_ENABLE_SWEEP),
        enable_reversal=bool(cfg.SMC_ENABLE_REVERSAL),
        enable_div_rsi=bool(cfg.SMC_ENABLE_DIV_RSI),
        enable_div_rsi_strong=bool(cfg.SMC_ENABLE_DIV_RSI_STRONG),
        enable_fvg_create=bool(cfg.SMC_ENABLE_FVG_CREATE),
        enable_fvg_reject=bool(cfg.SMC_ENABLE_FVG_REJECT),
        enable_bos=bool(cfg.SMC_ENABLE_BOS),
        enable_breaker=bool(cfg.SMC_ENABLE_BREAKER),
        enable_mitigation=bool(cfg.SMC_ENABLE_MITIGATION),
        enable_poi_tap=bool(cfg.SMC_ENABLE_POI_TAP),
        enable_smt=bool(cfg.SMC_ENABLE_SMT),
        ob_touch_window=int(cfg.SMC_OB_TOUCH_WINDOW),
        ob_max_age=int(cfg.SMC_OB_MAX_AGE),
        ob_max_distance_atr=float(cfg.SMC_OB_MAX_DISTANCE_ATR),
        ob_subsequent_deliver=bool(cfg.SMC_OB_SUBSEQUENT_DELIVER),
        eq_min_separation_pct=float(cfg.SMC_EQ_MIN_SEPARATION_PCT),
        eq_range_mode=str(cfg.SMC_EQ_RANGE_MODE),
        eq_lookback=int(cfg.SMC_EQ_ROLLING_LOOKBACK),
        internal_pivot_len=int(cfg.SMC_INTERNAL_PIVOT_LEN),
        swing_pivot_len=int(cfg.SMC_SWING_PIVOT_LEN),
        displacement_atr=float(cfg.SMC_DISPLACEMENT_ATR),
        fvg_min_atr=float(cfg.SMC_FVG_MIN_ATR),
        fvg_assoc_window=int(cfg.SMC_FVG_ASSOC_WINDOW),
        choch_fvg_max_age=int(cfg.SMC_CHOCH_FVG_MAX_AGE),
        fvg_invalidate_on=str(cfg.SMC_FVG_INVALIDATE_ON),
        eq_level_tol_atr=float(cfg.SMC_EQ_LEVEL_TOL_ATR),
        sweep_pivot_len=int(cfg.SMC_SWEEP_PIVOT_LEN),
        sweep_lookback=int(cfg.SMC_SWEEP_LOOKBACK),
        reversal_prior_bars=int(cfg.SMC_REVERSAL_PRIOR_BARS),
        reversal_prior_move_atr=float(cfg.SMC_REVERSAL_PRIOR_MOVE_ATR),
        div_pivot_len=int(cfg.SMC_DIV_PIVOT_LEN),
        div_min_sep=int(cfg.SMC_DIV_MIN_SEP),
        div_max_sep=int(cfg.SMC_DIV_MAX_SEP),
        div_confirm_window=int(cfg.SMC_DIV_CONFIRM_WINDOW),
        div_min_rsi_diff=float(cfg.SMC_DIV_MIN_RSI_DIFF),
        fvg_ttl_bars=int(cfg.SMC_FVG_TTL_BARS),
        fvg_touch_window=int(cfg.SMC_FVG_TOUCH_WINDOW),
        breaker_max_age=int(cfg.SMC_BREAKER_MAX_AGE),
        breaker_sweep_window=int(cfg.SMC_BREAKER_SWEEP_WINDOW),
        zone_stride=int(cfg.SMC_ZONE_STRIDE),
        smt_pivot_len=int(cfg.SMC_SMT_PIVOT_LEN),
        backfill=int(cfg.SMC_BACKFILL_CANDLES),
    )


def deliver_enabled(family: str) -> bool:
    """SMC_DELIVER_<FAMILY>; unknown family = off (fail closed)."""
    return bool(getattr(cfg, f"SMC_DELIVER_{str(family).upper()}", False))


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


# ── per-pair scan (CPU only, no I/O) ──────────────────────────────────────
def ctx_params_from_cfg() -> cx.CtxParams:
    return cx.CtxParams(
        g_bars=int(cfg.SMC_CTX_4H_BARS), g_min_bars=int(cfg.SMC_CTX_4H_MIN_BARS),
        h1_bars=int(cfg.SMC_CTX_1H_BARS), h1_min_bars=int(cfg.SMC_CTX_1H_MIN_BARS),
        struct_4h_len=int(cfg.SMC_CTX_4H_STRUCT_LEN), struct_1h_len=int(cfg.SMC_CTX_1H_STRUCT_LEN),
        struct_internal_len=int(cfg.SMC_CTX_INTERNAL_LEN), transition_bars=int(cfg.SMC_CTX_TRANSITION_BARS),
        adx_len=int(cfg.SMC_CTX_ADX_LEN), adx_weak_max=float(cfg.SMC_CTX_ADX_WEAK_MAX),
        adx_strong_min=float(cfg.SMC_CTX_ADX_STRONG_MIN), ema_len=int(cfg.SMC_CTX_EMA_LEN),
        ema_min_bars=int(cfg.SMC_CTX_EMA_MIN_BARS), atr_strong=float(cfg.SMC_CTX_ATR_STRONG),
        atr_weak=float(cfg.SMC_CTX_ATR_WEAK), vol_high_pctl=float(cfg.SMC_CTX_VOL_HIGH_PCTL),
        vol_low_pctl=float(cfg.SMC_CTX_VOL_LOW_PCTL), rvol_lookback=int(cfg.SMC_CTX_RVOL_LOOKBACK),
        rvol_tod_days=int(cfg.SMC_CTX_RVOL_TOD_DAYS), rvol_tod_min_samples=int(cfg.SMC_CTX_RVOL_TOD_MIN_SAMPLES),
        rvol_low=float(cfg.SMC_CTX_RVOL_LOW), rvol_elevated=float(cfg.SMC_CTX_RVOL_ELEVATED),
        rvol_high=float(cfg.SMC_CTX_RVOL_HIGH), anchor_4h_sec=int(cfg.SMC_CTX_4H_ANCHOR_SEC),
        anchor_1h_sec=int(cfg.SMC_CTX_1H_ANCHOR_SEC),
    )


def _gaussian_fn(h: np.ndarray, l: np.ndarray, c: np.ndarray) -> Dict[str, np.ndarray]:
    """The EXISTING Gaussian (same function and cfg.GAUSSIAN_* parameters as the 15m gate),
    applied to the 4H bars. Nothing is simplified or re-seeded."""
    if cfg.GAUSSIAN_SOURCE == "hl2":
        src = (h + l) / 2.0
    elif cfg.GAUSSIAN_SOURCE == "hlc3":
        src = (h + l + c) / 3.0
    else:
        src = c
    return calculate_gaussian_trend_numpy(
        h, l, c, src, cfg.GAUSSIAN_PRESET, cfg.GAUSSIAN_LENGTH, cfg.GAUSSIAN_POLES,
        cfg.GAUSSIAN_ATR_LENGTH, cfg.GAUSSIAN_FIXED_MULTIPLIER, cfg.GAUSSIAN_ADAPTIVE_WIDTH,
        cfg.GAUSSIAN_EFFICIENCY_LENGTH, cfg.GAUSSIAN_TREND_MULTIPLIER, cfg.GAUSSIAN_CHOP_MULTIPLIER,
        cfg.GAUSSIAN_EFFICIENCY_SMOOTH)


def _structure_fn(o, h, l, c, swing_len, internal_len):
    return calculate_smc_structure(
        o, h, l, c, swing_len=int(swing_len), internal_len=int(internal_len),
        internal_confluence=False, atr200=calculate_atr_rma(h, l, c, 200))


def ctx_fns() -> cx.CtxFns:
    """Existing audited indicator functions injected into the pure context module."""
    return cx.CtxFns(
        gaussian=_gaussian_fn,
        ema=lambda x, n: ema_loop_pine(x, float(n)),
        adx=lambda h, l, c, n: calculate_adx_core(h, l, c, int(n), int(n)),
        structure=_structure_fn,
        pivots=_pine_swings,
    )


def _build_contexts(pd_15m: Any, i: int, start: int, sigs: List[SmcSignal]) -> Dict[str, Any]:
    """Immutable alert-time context per signal, keyed by event_id. Metadata only: every
    failure (including an unexpected exception) yields UNKNOWN fields and never touches
    the signals themselves."""
    out: Dict[str, Any] = {}
    if not sigs:
        return out
    if not cfg.SMC_CTX_ENABLED:
        return {s.event_id: {"version": cx.CTX_VERSION, "enabled": False} for s in sigs}
    p = ctx_params_from_cfg()
    try:
        cstart = contiguous_start(pd_15m.ts, i, 1500)
        ts = np.asarray(pd_15m.ts[cstart: i + 1], dtype=np.int64)
        o = np.asarray(pd_15m.open[cstart: i + 1], dtype=np.float64)
        h = np.asarray(pd_15m.high[cstart: i + 1], dtype=np.float64)
        l = np.asarray(pd_15m.low[cstart: i + 1], dtype=np.float64)
        c = np.asarray(pd_15m.close[cstart: i + 1], dtype=np.float64)
        v = np.asarray(pd_15m.volume[cstart: i + 1], dtype=np.float64)
        atr = calculate_atr_rma(h, l, c, int(cfg.SMC_ATR_LEN))
        fns = ctx_fns()
    except Exception:
        return {s.event_id: cx.build_context(None, np.zeros(1), np.zeros(1), np.zeros(1), np.zeros(1),
                                             np.zeros(1), np.zeros(1, dtype=np.int64), np.zeros(1), 0, 0,
                                             s.direction, s.family, s.fvg, p) for s in sigs}
    snaps: Dict[int, Any] = {}
    for s in sigs:
        try:
            k = start + int(s.bar) - cstart            # signal candle in the context arrays
            ke = start + int(s.event_bar) - cstart
            if k not in snaps:
                snaps[k] = cx.htf_snapshot(ts, o, h, l, c, v, k, fns, p)
            out[s.event_id] = cx.build_context(snaps[k], o, h, l, c, v, ts, atr, k, ke,
                                               s.direction, s.family, s.fvg, p)
        except Exception:
            out[s.event_id] = cx.build_context(None, o, h, l, c, v, ts, atr, 0, 0,
                                               s.direction, s.family, s.fvg, p)
    return out


def superseded_legacy_keys() -> set:
    """Legacy alert keys the operator retired in favour of the SMC engine
    (SMC_SUPERSEDE_LEGACY_KEYS, default empty = legacy behaviour unchanged). Only real
    legacy keys are accepted; the macd_unified hook merges them into the run's disabled-key
    set, which keeps them tracked as shadow exactly like a Brain-disabled key."""
    out: set = set()
    for k in (cfg.SMC_SUPERSEDE_LEGACY_KEYS or []):
        k = str(k).strip()
        spec = get_spec(k)
        if spec is None or is_smc_key(k) or is_elliott_key(k):
            logger.warning(f"SMC_SUPERSEDE_LEGACY_KEYS: {k!r} is not a legacy alert key — ignored")
            continue
        out.add(spec.key)
    return out

_DIV_META = ("div_fields", "div_line", "div_block")

def _attach_divergence(ctxs: Dict[str, Any], sigs: List[SmcSignal], o: np.ndarray, h: np.ndarray,
                       l: np.ndarray, c: np.ndarray, v: Optional[np.ndarray] = None) -> None:
    """Stamp each signal's context with its divergence verdict (DIV_REVERSAL_MODE for the SMC reversal
    keys, DIV_VETO_MODE for the with-trend ones). Metadata only; any failure leaves the signal untouched
    and never blocks it."""
    if not sigs:
        return
    infos = divergence_contexts(o, h, l, c, [int(s.bar) for s in sigs], v)
    for s in sigs:
        dctx = infos.get(int(s.bar))
        if not dctx:
            continue
        meta = ctxs.setdefault(s.event_id, {})
        fields = divergence_trade_fields(dctx, s.direction, s.key)
        if fields:
            meta["div_fields"] = fields
        line = divergence_message_line(dctx, s.direction, [s.key])
        if line:
            meta["div_line"] = line
        why = divergence_block_reason(dctx, s.key)
        if why:
            meta["div_block"] = why


def legacy_gate_for(parsed_cache: Dict[str, Tuple[Any, Any, Any]], pair: str, s: SmcSignal
                    ) -> Tuple[bool, str, Dict[str, Any]]:
    """(ok, reason, detail) of the shared legacy common + wick + 45m Gaussian gate for the candle
    this signal fired on. Fails closed when the candle or its snapshot is not there."""
    pd_15m = (parsed_cache.get(pair) or (None, None, None))[0]
    if pd_15m is None or len(pd_15m) == 0:
        return False, "gate_unavailable", {"state": "unavailable"}
    idx = int(np.searchsorted(pd_15m.ts, int(s.ts)))
    if idx >= len(pd_15m) or int(pd_15m.ts[idx]) != int(s.ts):
        return False, "gate_unavailable", {"state": "unavailable"}
    return passes_legacy_common_wick(pair, "buy" if s.direction == "buy" else "sell", pd_15m, idx,
                                     allow_early=bool(cfg.SMC_LEGACY_GATE_ALLOW_EARLY))


def scan_pair(pair: str, pd_15m: Any, reference_time: int, params: SmcParams
              ) -> Tuple[Optional[int], List[SmcSignal], Dict[str, Any]]:
    """Evaluate the last CLOSED 15m candle (plus the bounded back-fill) of one pair.
    Returns (array index of the closed candle, signals, per-signal context keyed by
    event_id). (None, [], {}) when the candle is missing / stale / invalid or the
    contiguous history is too short."""
    if pd_15m is None or len(pd_15m) == 0:
        return None, [], {}
    i = get_last_closed_index_from_array(pd_15m.ts, INTERVAL_MIN, reference_time, pair)
    if i is None:
        return None, [], {}
    i = int(i)
    ok, why = integrity_ok(float(pd_15m.open[i]), float(pd_15m.high[i]), float(pd_15m.low[i]),
                           float(pd_15m.close[i]), float(pd_15m.volume[i]))
    if not ok:
        logger.debug(f"[{pair}] SMC skipped: closed candle failed integrity ({why})")
        return i, [], {}

    start = contiguous_start(pd_15m.ts, i, int(cfg.SMC_HISTORY_BARS))
    n = i - start + 1
    if n < int(cfg.SMC_MIN_HISTORY_BARS):
        return i, [], {"_short_history": n}

    ts = np.asarray(pd_15m.ts[start: i + 1], dtype=np.int64)
    o = np.asarray(pd_15m.open[start: i + 1], dtype=np.float64)
    h = np.asarray(pd_15m.high[start: i + 1], dtype=np.float64)
    l = np.asarray(pd_15m.low[start: i + 1], dtype=np.float64)
    c = np.asarray(pd_15m.close[start: i + 1], dtype=np.float64)
    v = np.asarray(pd_15m.volume[start: i + 1], dtype=np.float64)
    end = n - 1

    atr = calculate_atr_rma(h, l, c, int(cfg.SMC_ATR_LEN))
    atr200 = calculate_atr_rma(h, l, c, 200)
    st = calculate_smc_structure(
        o, h, l, c, swing_len=params.swing_pivot_len, internal_len=params.internal_pivot_len,
        internal_confluence=bool(cfg.SMC_INTERNAL_CONFLUENCE_FILTER), atr200=atr200)
    events = [e for e in st.events if int(e.bar) <= end]

    zone_cache: Dict[int, List[Any]] = {}

    def zones_fn(j: int) -> List[Any]:
        """Order blocks alive BEFORE bar j (built from bars [0, j) only)."""
        got = zone_cache.get(j)
        if got is None:
            iobs, obs = calculate_pine_order_blocks(
                o[:j], h[:j], l[:j], c[:j], atr200[:j],
                swing_len=params.swing_pivot_len, internal_len=params.internal_pivot_len,
                filter_confluence=bool(cfg.OB_FILTER_CONFLUENCE),
                iob_showlast=10, ob_showlast=10, ob_mitigation=cfg.OB_MITIGATION)
            got = list(obs) + list(iobs)
            zone_cache[j] = got
        return got

    close_cache: Dict[int, List[Any]] = {}

    def zones_close_fn(j: int) -> List[Any]:
        """Order blocks alive after bars [0, j) when mitigation is judged on the CLOSE (a wick
        through a zone does not kill it). Used only to find zones that later FAIL (breaker /
        mitigation retests); independent of the OB_MITIGATION setting the OB reversal uses."""
        got = close_cache.get(j)
        if got is None:
            iobs, obs = calculate_pine_order_blocks(
                o[:j], h[:j], l[:j], c[:j], atr200[:j],
                swing_len=params.swing_pivot_len, internal_len=params.internal_pivot_len,
                filter_confluence=bool(cfg.OB_FILTER_CONFLUENCE),
                iob_showlast=10, ob_showlast=10, ob_mitigation="Close")
            got = list(obs) + list(iobs)
            close_cache[j] = got
        return got

    need_rsi = params.enable_div_rsi or params.enable_div_rsi_strong
    rsi = calculate_rsi_core(c, int(cfg.SMC_DIV_RSI_LEN)) if need_rsi else None
    need_close = params.enable_breaker or params.enable_mitigation

    pdw = PriceData(ts=ts, open=o, high=h, low=l, close=c, volume=v)

    def pattern_fn(k: int) -> Tuple[bool, bool, str]:
        try:
            return detect_reversal_candle_pattern(pdw, int(k))
        except Exception:
            return False, False, ""

    inp = SmcInputs(ts=ts, o=o, h=h, l=l, c=c, atr=atr, events=events,
                    trailing_top=st.trailing_top, trailing_bottom=st.trailing_bottom,
                    zones_fn=zones_fn, pattern_fn=pattern_fn, rsi=rsi,
                    zones_close_fn=zones_close_fn if need_close else None)

    sigs = evaluate(inp, params, end)
    ctxs = _build_contexts(pd_15m, i, start, sigs)
    _attach_divergence(ctxs, sigs, o, h, l, c, v)
    return i, sigs, ctxs

def smt_scan(parsed_cache: Dict[str, Tuple[Any, Any, Any]], pair_names: List[str],
             reference_time: int, params: SmcParams
             ) -> Tuple[Dict[str, Tuple[int, List[SmcSignal], Dict[str, Any]]], str]:
    """SMT divergence between the two configured correlated pairs (CPU only, no I/O).
    Returns ({pair: (closed-candle index, signals, context)}, skip_reason). skip_reason is ""
    when the comparison ran. It is skipped, never guessed, when either pair has no data, no
    closed candle, a bad closed candle, a short history, or the two pairs' last closed candles
    differ (a stale pair would compare different moments)."""
    names = [str(x).strip() for x in (pair_names or []) if str(x).strip()]
    if len(names) != 2 or names[0] == names[1]:
        return {}, "bad_config"
    infos: List[Tuple[str, Any, int, int]] = []
    for nm in names:
        pdx = (parsed_cache.get(nm) or (None, None, None))[0]
        if pdx is None or len(pdx) == 0:
            return {}, "no_data"
        i = get_last_closed_index_from_array(pdx.ts, INTERVAL_MIN, reference_time, nm)
        if i is None:
            return {}, "no_closed_candle"
        i = int(i)
        ok, _why = integrity_ok(float(pdx.open[i]), float(pdx.high[i]), float(pdx.low[i]),
                                float(pdx.close[i]), float(pdx.volume[i]))
        if not ok:
            return {}, "integrity"
        start = contiguous_start(pdx.ts, i, int(cfg.SMC_HISTORY_BARS))
        if i - start + 1 < int(cfg.SMC_MIN_HISTORY_BARS):
            return {}, "short_history"
        infos.append((nm, pdx, i, start))
    if int(infos[0][1].ts[infos[0][2]]) != int(infos[1][1].ts[infos[1][2]]):
        return {}, "not_aligned"
    ser = []
    for nm, pdx, i, start in infos:
        ser.append(SmtSeries(
            name=nm, ts=np.asarray(pdx.ts[start: i + 1], dtype=np.int64),
            h=np.asarray(pdx.high[start: i + 1], dtype=np.float64),
            l=np.asarray(pdx.low[start: i + 1], dtype=np.float64),
            c=np.asarray(pdx.close[start: i + 1], dtype=np.float64)))
    got = smt_signals(ser[0], ser[1], params)
    out: Dict[str, Tuple[int, List[SmcSignal], Dict[str, Any]]] = {}
    for (nm, pdx, i, start), sr in zip(infos, ser):
        sigs = got.get(nm) or []
        if not sigs:
            continue
        for s in sigs:                                  # aligned-array index -> this pair's window index
            s.bar = int(np.searchsorted(sr.ts, s.ts))
            s.event_bar = int(np.searchsorted(sr.ts, s.event_ts))
        out[nm] = (i, sigs, _build_contexts(pdx, i, start, sigs))
    return out, ""


# ── identities ────────────────────────────────────────────────────────────
def _eid(pair: str, s: SmcSignal) -> str:
    """Pair-scoped identity (the engine's event_id is pair-free)."""
    return f"{pair}:{s.event_id}"


def _pending_ttl() -> int:
    return max((int(cfg.OUTCOME_LOOKAHEAD_CANDLES) + 4) * 15 * 60, 24 * 3600)


def _event_ttl() -> int:
    return int(cfg.SMC_EVENT_TTL_HOURS) * 3600


# ── claims (same primitives as elliott_alerts, imported lazily) ───────────
# Reusing the audited helpers keeps one claim implementation (SET NX with a per-run token,
# Lua fallback when a reply is lost, token-checked release). The token prefix is "ew:", which
# is only a value, never a key; the keys below use the smc* names so nothing can collide.
async def _claim_many(sdb: RedisStateStore, names: List[str], ttl: int) -> Optional[List[bool]]:
    from elliott_alerts import _claim_many as _cm
    return await _cm(sdb, names, ttl)


async def _claim_name(sdb: RedisStateStore, name: str, ttl: int) -> Optional[bool]:
    from elliott_alerts import _claim_name as _cn
    return await _cn(sdb, name, ttl)


async def _release_many(sdb: RedisStateStore, names: List[str]) -> None:
    from elliott_alerts import _release_many as _rm
    await _rm(sdb, names)


async def _claim_resolved(sdb: RedisStateStore, names: List[str], ttl: int,
                          stats: Dict[str, int]) -> List[Optional[bool]]:
    """Batch claim with per-name fallback. None = unknown (caller fails closed)."""
    flags = await _claim_many(sdb, names, ttl)
    out: List[Optional[bool]] = []
    for pos, n in enumerate(names):
        got = flags[pos] if flags is not None else None
        if got is None:
            got = await _claim_name(sdb, n, ttl)
        if got is None:
            stats["errors"] += 1
        out.append(got)
    return out


# ── shadow rows ───────────────────────────────────────────────────────────
def _row_context(pair: str, s: SmcSignal, disp: str, meta: Dict[str, Any],
                 delivered: bool, recorded: bool = False) -> Dict[str, Any]:
    ctx: Dict[str, Any] = {
        "feature_version": SMC_FEATURE_VERSION,
        "smc": True,
        "smc_family": s.family,
        "smc_disposition": disp,
        "smc_delivered": bool(delivered),
        "smc_recorded": bool(recorded),
        "smc_tier": s.tier,
        "smc_scope": s.scope,
        "smc_touch": s.touch,
        "smc_level": s.level,
        "smc_zone": list(s.zone) if s.zone else None,
        "smc_fvg": list(s.fvg) if s.fvg else None,
        "smc_event_ts": int(s.event_ts),
        "smc_candles_elapsed": int(s.candles_elapsed),
        "smc_late": bool(s.late),
        "smc_event_id": _eid(pair, s),
        "smc_setup_id": f"{pair}:{s.setup_id}",
        "smc_tags": dict(s.tags or {}),
        "smc_reason": s.reason,
        "smc_priority": _PRIO_NAME.get(s.priority, str(s.priority)),
        "smc_context": {k: v for k, v in (meta or {}).items() if k not in _DIV_META},
        "smc_exp": dict((meta or {}).get("exp") or {}),
        # SMC never reads the legacy cooldown / slot
        "cooldown_active": False,
        "cooldown_hit_ts": None,
        "recorded_active": False,
    }
    ctx.update((meta or {}).get("div_fields") or {})
    return _jsonable(ctx)

def _shadow_entry(pair: str, s: SmcSignal, disp: str, meta: Dict[str, Any],
                  delivered: bool) -> Tuple[str, str, int]:
    key = f"{RedisKeyPrefix.SHADOW_PENDING}{pair}:{s.key}:{int(s.ts)}"
    rank = float(TIER_RANK.get(s.tier, 0))
    payload = json_dumps({
        "direction": s.direction,
        "entry_ts": int(s.ts),
        "entry_price": float(s.price),
        # The outcome store drops a row without score/total. Tier rank (0..3) out of 3.0 is
        # stored here; it is NOT a confluence score and SMC keys are skipped by every legacy reader.
        "confluence_score": rank,
        "confluence_total": 3.0,
        "confluence_votes": None,
        "context": _row_context(pair, s, disp, meta, delivered),
    })
    return key, payload, _pending_ttl()


async def _write_rows(sdb: RedisStateStore, rows: List[Tuple[str, str, int]]) -> bool:
    if not rows:
        return True
    if sdb.degraded or not sdb._redis:
        return False
    try:
        async with _rc(sdb._redis).pipeline(transaction=False) as pipe:
            for key, payload, ttl in rows:
                pipe.set(key, payload, ex=ttl)
            res = await asyncio.wait_for(_execute_pipeline(pipe), timeout=4.0)
        if not isinstance(res, (list, tuple)) or len(res) != len(rows):
            return False
        return not any(isinstance(r, BaseException) for r in res)
    except Exception as exc:
        logger.warning(f"SMC pending-row pipeline failed ({len(rows)} row(s)): {exc!r}")
        return False

# ── Recorded rows (SMC_WRITE_RECORDED_TRADES) ─────────────────────────────
def recording_on() -> bool:
    """Recorded rows are written only when asked for AND the store would accept them
    (record_pending_outcome returns without writing when ENABLE_WIN_RATE_FILTER is off)."""
    return bool(cfg.SMC_WRITE_RECORDED_TRADES and cfg.ENABLE_WIN_RATE_FILTER)


async def one_trade_verdicts(sdb: RedisStateStore, items: List[Tuple[str, str, str, str, int]],
                             log: logging.Logger) -> Dict[str, Tuple[str, Optional[Dict[str, Any]]]]:
    """eid -> ('RECORDED' | 'IGNORED' | 'COOLDOWN', detail) for signals about to be sent.
    items = (eid, pair, alert_key, direction, ts) in delivery order. Empty when recording is off.
    One trade per pair across sources: the store's verdict first, then the batch rule (the first
    RECORDED signal of a pair takes its slot; a later one in the same run is IGNORED). Fails open."""
    out: Dict[str, Tuple[str, Optional[Dict[str, Any]]]] = {}
    if not recording_on():
        return out
    taken: Dict[str, Dict[str, Any]] = {}
    for eid, pair, key, direction, ts in items:
        if pair in taken:
            out[eid] = ("IGNORED", dict(taken[pair]))
            continue
        try:
            state, detail = await sdb.pair_record_state(pair, int(ts), direction, book_cap=True)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.warning(f"[{pair}] one-trade check failed (recording normally): {exc!r}")
            state, detail = "RECORDED", None
        out[eid] = (state, detail)
        if state == "RECORDED":
            taken[pair] = {"pair": pair, "alert_key": key, "direction": direction, "entry_ts": int(ts)}
    return out


async def write_recorded(sdb: RedisStateStore, kws: List[Dict[str, Any]], log: logging.Logger) -> List[int]:
    """Write Recorded rows (RedisStateStore.record_pending_outcome). Returns the indexes whose
    write FAILED. The write is a plain SET on a deterministic key, so a retry is idempotent."""
    failed: List[int] = []
    for i, kw in enumerate(kws):
        try:
            ok = await sdb.record_pending_outcome(**kw)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.error(f"[{kw.get('pair')}] Recorded row raised: {exc!r}")
            ok = False
        if not ok:
            failed.append(i)
    return failed


def _recorded_kwargs(pair: str, s: SmcSignal, meta: Dict[str, Any]) -> Dict[str, Any]:
    """record_pending_outcome kwargs. The tier rank (0-3 of 3.0) sits in the score fields because
    the store drops a row without them; it is NOT a confluence score, and every legacy reader
    skips SMC keys."""
    return {
        "pair": pair, "alert_key": s.key, "direction": s.direction,
        "entry_ts": int(s.ts), "entry_price": float(s.price),
        "confluence_score": float(TIER_RANK.get(s.tier, 0)), "confluence_total": 3.0,
        "context": _row_context(pair, s, "delivered", meta, True, recorded=True),
    }


# ── message ───────────────────────────────────────────────────────────────
def _px(x: float) -> str:
    return _format_price(float(x))


def _hm(ts: int) -> str:
    return format_ist_time(int(ts), "%H:%M IST")

def _signal_block(pair: str, s: SmcSignal, meta: Dict[str, Any], now: int,
                  record_line: Optional[str] = None) -> str:
    """One alert block: the trigger and its price-action reason first, context lines last
    (informational, never a recommendation)."""
    e = escape_markdown_v2
    buy = s.direction == "buy"
    icon = "🟢" if buy else "🔴"
    title = _FAMILY_TITLE.get(s.family, s.family).upper()
    dirword = "Bullish" if buy else "Bearish"
    lines = [e(f"{icon} {pair} — SMC {title} {'BUY' if buy else 'SELL'}" + (" · LATE" if s.late else ""))]
    where: List[str] = [f"Price: {_px(s.price)}"]
    if s.zone:
        flip = {"breaker": "Breaker block", "mitigation": "Mitigation block"}.get(s.family)
        zname = f"{flip} (now {'Demand' if buy else 'Supply'})" if flip else f"{'Demand' if buy else 'Supply'} OB"
        where.append(f"🏛️ {zname}: {_px(s.zone[0])}–{_px(s.zone[1])}")
    if s.fvg:
        where.append(f"FVG: {_px(s.fvg[0])}–{_px(s.fvg[1])}")
    if s.level and not s.zone:
        lbl = {"eq": "⚖️ Equilibrium: ", "sweep": "💧 Swept level: ", "bos": "Broken level: ",
               "smt": "Extreme: ", "div_rsi": "Divergence extreme: ",
               "div_rsi_strong": "Divergence extreme: "}.get(s.family, "Level: ")
        where.append(lbl + _px(s.level))
    lines.append(e(" · ".join(where)))
    ctags = [str(t) for t in ((s.tags or {}).get("candle_tags") or [])]
    candle = f"🕯️ Candle: {_TIER_BADGE.get(s.tier, s.tier)} {dirword}" + (f" ({', '.join(ctags)})" if ctags else "")
    if s.touch:
        candle += f" · 📍 Touch: {s.touch.capitalize()}"
    lines.append(e(candle))
    sig_lat = max(0, int(now) - (int(s.ts) + 900))
    ev_lat = max(0, int(now) - (int(s.event_ts) + 900))
    lines.append(e(f"⏱️ {sig_lat}s after candle close · event→alert {ev_lat}s ({int(s.candles_elapsed)} candles)"))
    if s.scope:
        lines.append(e(f"🧠 Structure: {s.scope.capitalize()} {dirword}"))
    lines.append(e(f"Event {_hm(s.event_ts)} · confirmed {_hm(s.ts)}"))
    if meta.get("div_line"):
        if str(meta["div_line"]).startswith("🚨"):
            lines.insert(0, e(str(meta["div_line"])))     # divergence-risk warning goes first
        else:
            lines.append(e(str(meta["div_line"])))
    lines.append(e(f"ID {s.key} · {s.setup_id}"))
    if record_line:
        lines.append(e(record_line))
    ctx_lines = cx.telegram_lines(meta) if (cfg.SMC_CTX_TELEGRAM and meta.get("version")) else []
    if ctx_lines:
        lines.append(e("📊 " + ctx_lines[0]))
        lines.extend(e(x) for x in ctx_lines[1:])
    else:
        lines.append(e("📊 Trend indicators: context only"))
    return "\n".join(lines)

def format_smc_message(items: List[Tuple[str, SmcSignal, Dict[str, Any]]],
                       bias_context: Optional[Any] = None, now: Optional[int] = None,
                       record_lines: Optional[Dict[str, str]] = None) -> str:
    e = escape_markdown_v2
    now = int(time.time()) if now is None else int(now)
    record_lines = record_lines or {}
    body = "\n\n".join(_signal_block(p, s, m, now, record_lines.get(_eid(p, s))) for p, s, m in items)
    ts = max(int(s.ts) for _, s, _ in items)
    foot = (f"📆  {e(format_ist_time(ts, '%d-%m-%Y'))}{' ' * 24}"
            f"⏰ {e(format_ist_time(ts, '%H:%M IST'))}")
    tail = [e("SMC engine · independent of the MACD alerts · event, not advice"), DIVIDER]
    if cfg.ENABLE_BIAS_HEADER and bias_context is not None:
        tail.append(_format_bias_header(bias_context))
    tail.append(foot)
    return f"{body}\n" + "\n".join(tail)


# ─ run-level entry point ─────────────────────────────────────────────────
def _new_stats() -> Dict[str, int]:
    return {"pairs": 0, "signals": 0, "delivered": 0, "shadowed": 0, "duplicates": 0,
            "late": 0, "over_cap": 0, "pair_capped": 0, "family_capped": 0,
            "short_history": 0, "errors": 0, "smt_skipped": 0, "recorded": 0, "record_blocked": 0}

async def run_smc_scan(
    parsed_cache: Dict[str, Tuple[Any, Any, Any]],
    pairs: List[str],
    reference_time: int,
    state_db: RedisStateStore,
    telegram_queue: Any,
    log: logging.Logger,
    suppress_delivery: bool = False,
    global_budget: Optional[int] = None,
    bias_context: Optional[Any] = None,
) -> Dict[str, int]:
    """Scan every pair on its last closed 15m candle; deliver what is switched on (caps +
    dedup), shadow-record everything once. Never raises; legacy alerts are unaffected.

    global_budget = how many Telegram alerts the run may still send under MAX_ALERTS_PER_RUN
    (the legacy alerts already used some). None = SMC_MAX_PER_RUN only."""
    stats = _new_stats()
    if not cfg.SMC_ENGINE_ENABLED:
        return stats
    try:
        return await _run(parsed_cache, pairs, reference_time, state_db, telegram_queue,
                          log, suppress_delivery, global_budget, bias_context, stats)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        stats["errors"] += 1
        log.error(f"SMC scan failed (legacy alerts unaffected): {exc!r}", exc_info=True)
        return stats

async def _reversal_headsups(cands, why_not, parsed_cache, reference_time, sdb, log) -> None:
    """REVERSAL_TRIGGER_MODE: an SMC Order Block reversal on the newest closed candle that only the
    shared trend gate holds back gets the same early heads-up as the legacy reversal alerts (see
    alerts.queue_stage_reversal_trigger). Display only; the signal itself is handled exactly as before."""
    for pair, s, m in cands:
        try:
            if (not s.key.startswith("smc_ob_reversal_") or s.late or not s.deliverable
                    or not str(why_not.get(_eid(pair, s), "")).startswith("legacy_gate:")
                    or why_not.get(_eid(pair, s)) == "legacy_gate:gate_unavailable"):
                continue
            pd_15m = (parsed_cache.get(pair) or (None, None, None))[0]
            if pd_15m is None or len(pd_15m) == 0:
                continue
            idx = int(np.searchsorted(pd_15m.ts, int(s.ts)))
            if (idx >= len(pd_15m) or int(pd_15m.ts[idx]) != int(s.ts)
                    or idx != get_last_closed_index_from_array(pd_15m.ts, INTERVAL_MIN, reference_time, pair)):
                continue
            hi, lo = float(pd_15m.high[idx]), float(pd_15m.low[idx])
            buy = s.direction == "buy"
            await queue_stage_reversal_trigger(
                sdb, pair, s.direction, int(s.ts), hi if buy else lo, lo if buy else hi, float(pd_15m.close[idx]),
                f"SMC Order Block reversal {s.direction.upper()} signal", m.get("div_line"),
                "divergence_reversal_off" if m.get("div_block") == "divergence_reversal_off" else None,
                {"families": ["smc_ob_reversal"], "kind": "smc_signal", "gate": why_not.get(_eid(pair, s))}, log)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.warning(f"[{pair}] SMC reversal heads-up failed: {exc!r}")


async def _run(parsed_cache, pairs, reference_time, sdb, tg, log, suppress,
               global_budget, bias_context, stats) -> Dict[str, int]:
    if cfg.DRY_RUN_MODE:
        log.info("🧩 SMC: DRY_RUN_MODE — scan skipped (nothing is claimed or recorded)")
        return stats
    if sdb.degraded:
        log.warning("🧩 SMC: Redis unavailable — scan skipped (no way to deduplicate)")
        return stats

    params = params_from_cfg()
    sem = asyncio.Semaphore(max(1, int(cfg.EVAL_CONCURRENCY_LIMIT)))

    async def _one(pair: str):
        async with sem:
            pd_15m = (parsed_cache.get(pair) or (None, None, None))[0]
            try:
                return pair, await asyncio.to_thread(scan_pair, pair, pd_15m, reference_time, params)
            except Exception as exc:
                log.warning(f"[{pair}] SMC analysis failed: {exc!r}")
                stats["errors"] += 1
                return pair, (None, [], {})

    scanned = await asyncio.gather(*[_one(p) for p in pairs])

    smt_found: Dict[str, Tuple[int, List[SmcSignal], Dict[str, Any]]] = {}
    if params.enable_smt:
        smt_names = [str(x).strip() for x in (cfg.SMC_SMT_PAIRS or [])]
        try:
            smt_found, why = await asyncio.to_thread(smt_scan, parsed_cache, smt_names, reference_time, params)
        except Exception as exc:
            log.warning(f"SMC SMT scan failed: {exc!r}")
            stats["errors"] += 1
            smt_found, why = {}, "error"
        if why:
            stats["smt_skipped"] = 1
            log.info(f"🧩 SMC: SMT comparison skipped ({why})")

    # (pair, signal, meta)
    cands: List[Tuple[str, SmcSignal, Dict[str, Any]]] = []
    for pair, (i, sigs, ctxs) in scanned:
        if i is None:
            continue
        stats["pairs"] += 1
        if isinstance(ctxs, dict) and "_short_history" in ctxs:
            stats["short_history"] += 1
            continue
        for s in sigs:
            cands.append((pair, s, ctxs.get(s.event_id, {})))
    for pair, (_ii, ssigs, sctx) in smt_found.items():
        for s in ssigs:
            cands.append((pair, s, sctx.get(s.event_id, {})))
    stats["signals"] = len(cands)
    stats["late"] = sum(1 for _, s, _m in cands if s.late)
    if not cands:
        return stats

    # ── delivery selection ──
    can_send = bool(cfg.SMC_TELEGRAM_ENABLED) and not suppress
    why_not: Dict[str, str] = {}
    deliverable: List[Tuple[str, SmcSignal, Dict[str, Any]]] = []
    for pair, s, m in cands:
        eid = _eid(pair, s)
        gate_ok, gate_why = True, ""
        if s.deliverable:
            gate_ok, gate_why, gate_det = legacy_gate_for(parsed_cache, pair, s)
            m["legacy_gate"] = {"ok": bool(gate_ok), "reason": gate_why or None, **gate_det}
        if not s.deliverable:
            why_not[eid] = "shadow_only_subsequent" if s.touch == "subsequent" else "shadow_only"
        elif not gate_ok:
            why_not[eid] = f"legacy_gate:{gate_why}"
        elif m.get("div_block"):
            why_not[eid] = str(m["div_block"])
        elif not deliver_enabled(s.family):
            why_not[eid] = "delivery_off_family"
        elif not can_send:
            why_not[eid] = "delivery_off"
        else:
            deliverable.append((pair, s, m))
    if cfg.REVERSAL_TRIGGER_MODE != "off":
        await _reversal_headsups(cands, why_not, parsed_cache, reference_time, sdb, log)
    deliverable.sort(key=lambda t: (t[1].priority, -TIER_RANK.get(t[1].tier, 0),
                                    t[1].late, t[0], t[1].key))
    cap = max(0, int(cfg.SMC_MAX_PER_RUN))
    if global_budget is not None:
        cap = min(cap, max(0, int(global_budget)))
    per_pair_cap = max(1, int(cfg.SMC_MAX_PER_PAIR))
    ttl = _event_ttl()
    selected: List[Tuple[str, SmcSignal, Dict[str, Any]]] = []
    duplicates: set = set()
    releases: List[str] = []
    per_pair: Dict[str, int] = {}

    # Claim only what can still be delivered: an over-cap signal stays deliverable on a later
    # run (inside the back-fill window) because it was never claimed.
    idx = 0
    while idx < len(deliverable) and len(selected) < cap:
        chunk = deliverable[idx: idx + max(1, cap - len(selected))]
        idx += len(chunk)
        pre: List[Tuple[str, SmcSignal, Dict[str, Any]]] = []
        for pair, s, m in chunk:
            if per_pair.get(pair, 0) >= per_pair_cap:
                why_not[_eid(pair, s)] = "pair_cap"
                stats["pair_capped"] += 1
                continue
            pre.append((pair, s, m))
        if not pre:
            continue
        names = [f"smcd:{_eid(p, s)}" for p, s, _m in pre]
        flags = await _claim_resolved(sdb, names, ttl, stats)
        for (pair, s, m), got in zip(pre, flags):
            eid = _eid(pair, s)
            if got is None:
                log.warning(f"[{pair}] SMC claim state unknown — signal skipped")
                why_not[eid] = "claim_error"
                continue
            if not got:
                duplicates.add(eid)
                stats["duplicates"] += 1
                continue
            if per_pair.get(pair, 0) >= per_pair_cap:     # a same-pair sibling won it first
                releases.append(f"smcd:{eid}")
                why_not[eid] = "pair_cap"
                stats["pair_capped"] += 1
                continue
            per_pair[pair] = per_pair.get(pair, 0) + 1
            selected.append((pair, s, m))
    for pair, s, m in deliverable[idx:]:
        why_not[_eid(pair, s)] = "over_cap"
        stats["over_cap"] += 1

    delivered_ids: set = set()
    recorded_ids: set = set()
    disp_over: Dict[str, str] = {}
    if selected:
        delivered_ids, recorded_ids, disp_over = await _deliver(
            selected, reference_time, sdb, tg, log, stats, why_not, releases, bias_context)

    # ── shadow rows: every non-duplicate signal, once per identity ──
    to_shadow: List[Tuple[str, SmcSignal, Dict[str, Any], str, bool]] = []
    for pair, s, m in cands:
        eid = _eid(pair, s)
        if eid in duplicates and eid not in delivered_ids:
            continue
        if eid in recorded_ids:
            continue                      # has a Recorded row: not shadowed as well
        if eid in delivered_ids:
            to_shadow.append((pair, s, m, disp_over.get(eid, "delivered"), True))
        else:
            to_shadow.append((pair, s, m, why_not.get(eid, "not_delivered"), False))
    if to_shadow and cfg.ENABLE_BRAIN:
        releases.extend(await _record_shadows(sdb, to_shadow, log, stats, ttl))
    if releases:
        await _release_many(sdb, releases)

    sup: Dict[str, int] = {}
    for pair, s, _m in cands:
        eid = _eid(pair, s)
        if eid in delivered_ids:
            continue
        reason = "duplicate" if eid in duplicates else why_not.get(eid, "not_delivered")
        sup[reason] = sup.get(reason, 0) + 1
    if stats["family_capped"]:
        sup["family_open_cap"] = stats["family_capped"]
    for reason, n in sup.items():
        stats[f"smc_suppressed:{reason}"] = n
    if sup:
        log.info("🧩 SMC suppressed (every one is still recorded as a shadow row unless duplicate): "
                 + ", ".join(f"{k}={v}" for k, v in sorted(sup.items())))
    if stats["signals"] or stats["errors"]:
        log.info(
            f"🧩 SMC: signals={stats['signals']} delivered={stats['delivered']} "
            f"recorded={stats['recorded']} not_recorded={stats['record_blocked']} "
            f"shadowed={stats['shadowed']} duplicates={stats['duplicates']} late={stats['late']} "
            f"over_cap={stats['over_cap']} pair_capped={stats['pair_capped']} "
            f"family_capped={stats['family_capped']} errors={stats['errors']}")
    return stats

async def _deliver(selected, reference_time, sdb, tg, log, stats, why_not, releases,
                   bias_context) -> Tuple[set, set, Dict[str, str]]:
    """ONE Telegram message for the selected signals, then (SMC_WRITE_RECORDED_TRADES) a Recorded
    row for each signal the one-trade rule allows. Returns (delivered ids, ids that have a
    Recorded row or owe one through the DLQ, reason for each delivered-but-not-recorded id).
    A failed send is parked in the DLQ together with the rows it owes; if even that fails the
    delivery claims are released so the next run can retry."""
    rec_state = await one_trade_verdicts(
        sdb, [(_eid(p, s), p, s.key, s.direction, int(s.ts)) for p, s, _m in selected], log)
    recordable = [(p, s, m) for p, s, m in selected
                  if rec_state.get(_eid(p, s), ("", None))[0] == "RECORDED"]
    record_lines = {eid: _record_status_line(*st) for eid, st in rec_state.items()}
    # Signals on the same pair, side and candle as a confluence message already sent are shown on
    # that message's setup line (ALERT_MERGE_SAME_CANDLE) and leave this message; they are still
    # delivered, claimed and recorded exactly as below. Merge off / no target / failed edit = the
    # signal stays in this message, as before.
    merged_ids: set = set()
    standalone = []
    for it in selected:
        _p, _s, _m = it
        _side = "BUY" if _s.direction == "buy" else "SELL"
        if await merge_into_confluence(tg, _p, _s.direction, int(_s.ts),
                                       [f"SMC {_FAMILY_TITLE.get(_s.family, _s.family)} {_side}"]):
            merged_ids.add(_eid(_p, _s))
        else:
            standalone.append(it)
    if merged_ids:
        stats["merged"] = stats.get("merged", 0) + len(merged_ids)
    message = format_smc_message(standalone, bias_context, record_lines=record_lines) if standalone else ""
    kws = [_recorded_kwargs(p, s, m) for p, s, m in recordable]
    sent = False
    try:
        _dirs = {s.direction for _p, s, _m in standalone}
        sent = (bool(await send_stage_message(tg, message, next(iter(_dirs)) if len(_dirs) == 1 else None,
                                              bias_context)) if standalone else True)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        log.error(f"SMC Telegram send raised: {exc!r}")
    ids = {_eid(p, s) for p, s, _m in selected}
    disp_over: Dict[str, str] = {}
    for eid, (state, _det) in rec_state.items():
        if state != "RECORDED":
            disp_over[eid] = f"delivered_not_recorded:{state.lower()}"
            stats["record_blocked"] += 1
    if sent:
        stats["delivered"] += len(selected)
        failed = await write_recorded(sdb, kws, log)
        recorded: set = set()
        for i, (p, s, _m) in enumerate(recordable):
            if i in failed:
                disp_over[_eid(p, s)] = "delivered_record_failed"
                stats["errors"] += 1
                log.error(f"[{p}] SMC alert sent but its Recorded row could not be written: {s.key} @ {int(s.ts)}")
            else:
                recorded.add(_eid(p, s))
                stats["recorded"] += 1
        return ids, recorded, disp_over
    # The standalone message failed. Signals already merged into the confluence message WERE
    # delivered: record them now; the DLQ owns only the standalone message and its rows.
    done: set = set()
    if merged_ids:
        stats["delivered"] += len(merged_ids)
        merged_rec = [(p, s, m) for p, s, m in recordable if _eid(p, s) in merged_ids]
        failed = await write_recorded(sdb, [_recorded_kwargs(p, s, m) for p, s, m in merged_rec], log)
        for i, (p, s, _m) in enumerate(merged_rec):
            if i in failed:
                disp_over[_eid(p, s)] = "delivered_record_failed"
                stats["errors"] += 1
                log.error(f"[{p}] SMC alert merged but its Recorded row could not be written: {s.key} @ {int(s.ts)}")
            else:
                done.add(_eid(p, s))
                stats["recorded"] += 1
    own_kws = [_recorded_kwargs(p, s, m) for p, s, m in recordable if _eid(p, s) not in merged_ids]
    queued = await queue_failed_alert(sdb, "SMC", message, int(reference_time), [], "smc", log,
                                      outcomes=own_kws)
    if queued:
        for eid in ids - merged_ids:
            why_not[eid] = "send_failed_queued"
        # delivery is owed and replayed (with the Recorded rows it owes); the claims stay
        return ids, done | {_eid(p, s) for p, s, _m in recordable if _eid(p, s) not in merged_ids}, disp_over
    for p, s, _m in standalone:
        releases.append(f"smcd:{_eid(p, s)}")
        why_not[_eid(p, s)] = "send_failed"
    stats["errors"] += 1
    return merged_ids, done, {k: v for k, v in disp_over.items() if k in merged_ids}

async def _record_shadows(sdb, items, log, stats, ttl) -> List[str]:
    """Claim (smcs:) then write one SHADOW_PENDING row per identity, with a per-family open
    cap. Returns claim names to release (failed row writes). Parity with Elliott: rows need
    ENABLE_BRAIN (checked by the caller); a lost claim means someone already recorded it."""
    names = [f"smcs:{_eid(p, s)}" for p, s, _m, _d, _dl in items]
    flags = await _claim_resolved(sdb, names, ttl, stats)
    owned = [it for it, g in zip(items, flags) if g]

    # open-shadow cap per pair/alert key: TTL = outcome horizon, so it frees itself.
    # smco: is claimed AFTER smcs: so a lost smcs: (duplicate) never burns a cap slot.
    rows: List[Tuple[str, str, int]] = []
    kept: List[Tuple[str, SmcSignal, Dict[str, Any], str, bool]] = []
    cap_on = bool(cfg.SMC_SHADOW_FAMILY_OPEN_CAP)
    cap_names = [f"smco:{p}:{s.key}" for p, s, _m, _d, _dl in owned] if cap_on else []
    cap_flags = await _claim_resolved(sdb, cap_names, _pending_ttl(), stats) if cap_on else []
    releases: List[str] = []
    seen_cap: set = set()
    # A cap-blocked signal repeats a setup whose shadow row is still open (on 5 Dec, 678 such events
    # came from 219 pair/key combinations, up to 23 repeats each) and grades like that row. Log ONE
    # candidate row per pair/key per outcome horizon (smcr: claim); the others are only counted.
    rep_flags: Dict[str, Optional[bool]] = {}
    rep_done: set = set()
    if cap_on and not bool(getattr(cfg, "SMC_FAMILY_OPEN_LOG_ALL", False)):
        _rep = sorted({_n for _i, _n in enumerate(cap_names)
                       if cap_flags[_i] is not True or cap_names.index(_n) != _i})
        if _rep:
            _rf = await _claim_resolved(sdb, [_n.replace("smco:", "smcr:", 1) for _n in _rep],
                                        _pending_ttl(), stats)
            rep_flags = dict(zip(_rep, _rf))
    for pos, (pair, s, m, disp, dl) in enumerate(owned):
        if cap_on:
            got = cap_flags[pos]
            nm = cap_names[pos]
            if got is not True or nm in seen_cap:
                stats["family_capped"] += 1
                if not bool(getattr(cfg, "SMC_FAMILY_OPEN_LOG_ALL", False)):
                    if rep_flags.get(nm) is not True or nm in rep_done:
                        continue      # a repeat: counted above, not logged again within this horizon
                    rep_done.add(nm)  # the one row this pair/key gets per horizon
                # candidate-only: logged, not graded again while the earlier row is open
                try:
                    await sdb.log_candidate_event(
                        pair, s.key, s.direction, int(s.ts), "smc_family_open",
                        {"entry_price": float(s.price), "score": float(TIER_RANK.get(s.tier, 0)),
                         "total": 3.0, "snap": {"smc_event_id": _eid(pair, s), "tier": s.tier,
                                                "disposition": disp}})
                except Exception as exc:
                    log.debug(f"[{pair}] SMC candidate log failed (non-fatal): {exc!r}")
                continue
            seen_cap.add(nm)
        key, payload, row_ttl = _shadow_entry(pair, s, disp, m, dl)
        rows.append((key, payload, row_ttl))
        kept.append((pair, s, m, disp, dl))

    if rows and not await _write_rows(sdb, rows):
        # Row write failed: give BOTH claims back so the next run (back-fill window) retries.
        for pair, s, _m, _d, _dl in kept:
            releases.append(f"smcs:{_eid(pair, s)}")
            if cap_on:
                releases.append(f"smco:{pair}:{s.key}")
        stats["errors"] += 1
        return releases

    for pair, s, m, disp, dl in kept:
        stats["shadowed"] += 1
        if getattr(cfg, "ENABLE_SHADOW_ALERT_NOTICE", False) and hasattr(sdb, "shadow_notice_events"):
            sdb.shadow_notice_events.append({
                "pair": pair, "alert_key": s.key, "direction": s.direction,
                "entry_ts": int(s.ts), "entry_price": float(s.price),
                "score": float(TIER_RANK.get(s.tier, 0)), "total": 3.0, "reason": str(disp)})
        log.info(f"[{pair}] SMC shadow row: {s.key} @ {int(s.ts)} tier={s.tier} ({disp})")
    return releases
