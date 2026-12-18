from __future__ import annotations

import time
import zlib
import asyncio
import logging
from dataclasses import dataclass
from typing import Dict, Any, Optional, Tuple, Union
import numpy as np

from bot_config import cfg, Constants, PAIR_ID, normalize_timestamp, normalize_timestamp_array, format_ist_time, CONFLUENCE_WEIGHTS
from fetcher import (
    PriceData, detect_reversal_candle_pattern_with_context, get_last_closed_index_from_array,
    validate_candle_for_alerts,
)
from state import RedisStateStore, _blanket_reset_pair
from indicators import (
    calculate_gate_indicators_numpy, get_atr_percentile, get_adx_percentile,
    get_volume_percentile, get_adaptive_rvol_threshold,
    _order_block_gate_reason,
    _oi_funding_gate_reason, _get_smoothed_pctl,
    _choch_gate_reason, _trendline_events, calculate_smc_equilibrium,
    _pullback_trigger_scan, _reversal_trigger_at,
)

# Per-run, per-pair record of the legacy "relaxed common" gate, written by _eval_gate
# (read-only for everyone else). The Elliott and EMA21 / line-retest modules read it, through
# legacy_common_wick_check() below, so that they respect the same trend / Ichimoku-cloud / CPR /
# 45m Gaussian / wick conditions as the legacy alerts without re-running the gate.
# Pure bookkeeping: nothing in the legacy decision path reads it.
LEGACY_COMMON_SNAPSHOT: Dict[str, Dict[str, Any]] = {}


def _first_gate_failure(snap: Dict[str, Any], side: str) -> str:
    """Name the first legacy condition that failed, Ichimoku first (the one most
    often asked about), for the reason string and the Brain."""
    if not snap.get(f"ichimoku_ok_{side}", False):
        return "ichimoku"
    if not snap.get(f"base_{side}_trend", False):
        return "trend"
    if not snap.get(f"trend_gate_ok_{side}", False):
        return "trend_gate"
    if not snap.get("cpr_ok", False):
        return "cpr"
    if not snap.get(f"gaussian45_ok_{side}", True):
        return "gaussian45"
    return "relaxed_common"

def legacy_common_wick_check(
    pair: str, pd_15m: Any, i: int,
    reversal: Optional[Tuple[bool, bool]] = None,
    allow_early: bool = False,
) -> Dict[str, Tuple[bool, str, Dict[str, Any]]]:
    """The ONE definition of "passes the legacy common conditions" for every module that sits
    outside the legacy alert pipeline (Elliott, EMA21 and the line retests).

    Per side:   ok  <=>  buy_trend_common_relaxed  AND  (buy wick ratio <= MIN_WICK_RATIO
                         OR a bullish reversal candle)            (sell mirrored)
    buy_trend_common_relaxed already contains the base trend, the cloud + oscillator groups, CPR,
    the Ichimoku common filter and the 45m Gaussian filter (when ENABLE_GAUSSIAN_45M_COMMON_FILTER
    is on, the snapshot folds it in; when it is off the snapshot value is True).

    allow_early=True also accepts the legacy early-reversal verdict that alerts.py publishes into
    the snapshot (`early_buy` / `early_sell`: a CONFIRMED pullback continuation inside a trend whose
    relaxed gate held within EARLY_REVERSAL_TREND_MEMORY_BARS candles). That path still needs the
    wick-or-reversal test AND the 45m Gaussian filter of the current candle.

    Fails closed: a missing snapshot, or one written for another candle, vetoes both sides with
    reason "gate_unavailable". `reversal` = (bullish, bearish) when the caller already ran the
    detector for candle i; None = detected here. Returns {side: (ok, reason, detail)}; reason is
    "" when ok, else the first failing component."""
    snap = LEGACY_COMMON_SNAPSHOT.get(pair)
    if not snap or snap.get("i15") != int(i) or snap.get("ts") != int(pd_15m.ts[i]):
        return {"buy": (False, "gate_unavailable", {"state": "unavailable"}),
                "sell": (False, "gate_unavailable", {"state": "unavailable"})}
    if reversal is None:
        rev_bull, rev_bear, _name, _leg = detect_reversal_candle_pattern_with_context(pd_15m, int(i))
        reversal = (bool(rev_bull), bool(rev_bear))
    out: Dict[str, Tuple[bool, str, Dict[str, Any]]] = {}
    for side, rev in (("buy", bool(reversal[0])), ("sell", bool(reversal[1]))):
        ratio = float(snap[f"{side}_wick_ratio"])
        relaxed = bool(snap[f"{side}_relaxed"])
        g45 = bool(snap.get(f"gaussian45_ok_{side}", True))
        wick_ok = bool(ratio <= Constants.MIN_WICK_RATIO or rev)
        via, reason = "relaxed", ""
        if relaxed:
            if not wick_ok:
                reason = "wick"
        elif allow_early and bool(snap.get(f"early_{side}", False)):
            via = "early"
            if not g45:
                reason = "gaussian45"
            elif not wick_ok:
                reason = "wick"
        else:
            reason = _first_gate_failure(snap, side)
        out[side] = (reason == "", reason, {
            "state": "pass" if reason == "" else "veto",
            "via": via,
            "common_relaxed": relaxed,
            "ichimoku": bool(snap[f"ichimoku_ok_{side}"]),
            "trend": bool(snap[f"base_{side}_trend"]),
            "trend_gate": bool(snap[f"trend_gate_ok_{side}"]),
            "cpr": bool(snap["cpr_ok"]),
            "gaussian45": g45,
            "wick_ratio": round(ratio, 4),
            "reversal_candle": rev,
            "wick_ok": wick_ok,
        })
    return out

def passes_legacy_common_wick(
    pair: str, side: str, pd_15m: Any, i: int,
    reversal: Optional[Tuple[bool, bool]] = None, allow_early: bool = False,
) -> Tuple[bool, str, Dict[str, Any]]:
    """Single-side form of legacy_common_wick_check(): (ok, reason, detail)."""
    return legacy_common_wick_check(pair, pd_15m, i, reversal, allow_early)["buy" if side == "buy" else "sell"]


# ── Global 15m candle-spike guard ─────────────────────────────────────────
# ONE definition for every module (legacy alerts + heads-ups, EMA21 / line
# retests, Elliott). A BUY signal is invalid when the last fully CLOSED 15m
# candle closed MORE than CANDLE_SPIKE_GUARD_PCT % ABOVE the previous closed
# 15m close; a SELL signal when it closed MORE than that % BELOW it. Exactly
# ±threshold passes. The forming candle is never used. The opposite side is
# unaffected. Invalid signals must be dropped BEFORE any send, Recorded row,
# shadow row, candidate row or dedup claim (nothing recorded, nothing shadowed).
def candle_spike_pct(pd_15m: Any, i: int) -> Optional[float]:
    """% change of closed 15m close[i] vs closed close[i-1]; None when unmeasurable."""
    try:
        if pd_15m is None:
            return None
        i = int(i)
        closes = pd_15m.close
        if i < 1 or i >= len(closes):
            return None
        c = float(closes[i])
        p = float(closes[i - 1])
        if not (np.isfinite(c) and np.isfinite(p)) or p <= 0:
            return None
        return (c - p) / p * 100.0
    except Exception:
        return None


def candle_spike_veto(pair: str, pd_15m: Any, i: int, side: str) -> Tuple[bool, Optional[float]]:
    """(vetoed, pct) for one side on the last closed 15m candle. BUY vetoed on
    pct > +CANDLE_SPIKE_GUARD_PCT, SELL on pct < -CANDLE_SPIKE_GUARD_PCT.
    Switch off or unmeasurable move -> (False, None): fail-open, so a data gap
    never silences the bot (the legacy gate already rejects invalid close_prev)."""
    if not cfg.ENABLE_CANDLE_SPIKE_GUARD:
        return False, None
    pct = candle_spike_pct(pd_15m, i)
    if pct is None:
        return False, None
    thr = float(cfg.CANDLE_SPIKE_GUARD_PCT)
    vetoed = (pct > thr) if str(side) == "buy" else (pct < -thr)
    return bool(vetoed), pct


@dataclass(slots=True)
class IndicatorCache:
    """Typed replacement for the merged gate_indicators/alert_indicators dict."""
    # -- gate indicators (Phase 1, cheap) --
    rma50_15: np.ndarray
    rma200_5: np.ndarray
    ichimoku_cloud_upper: np.ndarray
    ichimoku_cloud_lower: np.ndarray
    ichimoku_future_green: np.ndarray
    ichimoku_future_red: np.ndarray
    ichimoku_conversion_line: np.ndarray
    ichimoku_base_line: np.ndarray
    adx: np.ndarray
    atr_short: np.ndarray
    atr_long: np.ndarray
    volume_ema: np.ndarray
    ppo_gate: np.ndarray
    ppo_gate_signal: np.ndarray
    rsi_guard_smooth: np.ndarray
    rsi_guard_ema: np.ndarray
    rma_cloud_fast_15: np.ndarray
    dynamic_flow_trend_15: np.ndarray
    dynamic_flow_line_15: np.ndarray
    cpr_ok: bool = True
    nr_cpr: float = float("nan")
    prev_day_close: float = float("nan")

    # -- alert indicators (Phase 2, expensive) --
    ppo: Optional[np.ndarray] = None
    ppo_signal: Optional[np.ndarray] = None
    smooth_rsi: Optional[np.ndarray] = None
    smooth_rsi_ema: Optional[np.ndarray] = None
    vwap: Optional[np.ndarray] = None
    hist_rma: Optional[np.ndarray] = None
    pivots: Optional[Dict[str, Any]] = None
    vwap_gate: Optional[np.ndarray] = None

    @classmethod
    def from_dicts(cls, gate: Dict[str, Any], alert: Optional[Dict[str, Any]] = None) -> "IndicatorCache":
        merged = {**gate, **(alert or {})}
        known = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in merged.items() if k in known})

    def as_dict(self) -> Dict[str, Any]:
        """Back-compat shim — mirrors the old `{**gate_indicators, **alert_indicators}` merge."""
        return {f: getattr(self, f) for f in self.__dataclass_fields__}

@dataclass(slots=True)
class GateResult:
    # -- identity / indices --
    pair_name: str
    i15: int
    i5: int
    ts_curr: int
    reference_time: int

    # -- candle info --
    candle_info: Dict[str, Any]
    o: float; h: float; l: float; c: float
    open_curr: float; high_curr: float; low_curr: float; close_curr: float
    close_prev: float
    close_5m_val: float
    close_prev_cross: float          # close used for Ichimoku cross alerts (5m or 15m per ICHIMOKU_CROSS_ALERT_TF)
    close_curr_cross: float
    is_green: bool; is_red: bool
    is_valid_for_buy: bool; is_valid_for_sell: bool
    candle_index: int
    min_wick_ratio: float
    buy_wick_ratio: float; sell_wick_ratio: float

    # -- gate/alert indicator dicts (still raw dicts — untouched by this pass) --
    gate_indicators: Dict[str, Any]
    
    # -- trend --
    base_buy_trend: bool; base_sell_trend: bool
    rma50_15_val: float; rma200_5_val: float

    # -- Gaussian trend (cloud_up/cloud_down) + Ichimoku cloud levels (cloud-cross alerts) --
    cloud_up: Optional[bool]; cloud_down: Optional[bool]
    cloud_upper_val: float; cloud_lower_val: float
    cloud_upper_prev: float; cloud_lower_prev: float
    gaussian_gate_ok_buy: Optional[bool]; gaussian_gate_ok_sell: Optional[bool]
    confirmation_buy: bool; confirmation_sell: bool
    cloud_group_ok_buy: bool; cloud_group_ok_sell: bool
    ichimoku_filter_ok_buy: Optional[bool]
    ichimoku_filter_ok_sell: Optional[bool]
    ichimoku_future_green: bool
    ichimoku_future_red: bool

    # -- Tenkan/Kijun lines (cross alerts only) + Momentum Oscillator vote --
    tk_conversion_curr: float; tk_conversion_prev: float
    tk_base_curr: float; tk_base_prev: float
    momentum_osc_curr: float
    momentum_osc_ok_buy: Optional[bool]; momentum_osc_ok_sell: Optional[bool]

    # -- oscillator group votes --
    oscillator_group_ok_buy: bool; oscillator_group_ok_sell: bool
    ppo_gate_arr: np.ndarray; ppo_gate_signal_arr: np.ndarray
    ppo_gate_curr: float; ppo_gate_prev: float
    ppo_gate_sig_curr: float; ppo_gate_sig_prev: float
    ppo_gate_ok_buy: Optional[bool]; ppo_gate_ok_sell: Optional[bool]
    rsi_guard_smooth_curr: float; rsi_guard_ema_curr: float
    rsi_guard_ok_buy: Optional[bool]; rsi_guard_ok_sell: Optional[bool]
    rma_cloud_fast_curr: float
    rma_cloud_ok_buy: Optional[bool]; rma_cloud_ok_sell: Optional[bool]

    # -- trend gate combination --
    trend_gate_ok_buy: bool; trend_gate_ok_sell: bool

    # -- volatility / ADX / RVOL --
    adx_val: float; adx_adaptive_threshold: float; adx_ok: bool
    rvol_bypass_ok: bool; rvol_ok: bool
    adaptive_rvol_check: bool
    momentum_count: int
    volatility_filter_ok: bool

    # -- CPR --
    cpr_ok: bool; nr_cpr: float
    effective_cpr_ok: bool
    cpr_min_pct_move: float
    move_from_prev_close_ok: bool

    # -- final gate decision --
    buy_common: bool
    sell_common: bool
    buy_trend_common: bool
    sell_trend_common: bool
    buy_trend_common_relaxed: bool
    sell_trend_common_relaxed: bool

    # -- misc data passed through --
    data_15m: PriceData
    close_prev_invalid: bool = False

    # -- OI/funding (optional confluence vote) --
    oi_funding_ok_buy: Optional[bool] = None
    oi_funding_ok_sell: Optional[bool] = None
    oi_funding_reason: Optional[str] = None

    # -- order block / supply-demand (optional confluence vote) --
    ob_gate_ok_buy: Optional[bool] = None
    ob_gate_ok_sell: Optional[bool] = None
    ob_gate_reason: Optional[str] = None

    # -- SMC dealing-range equilibrium (50% of OB_LOOKBACK_CANDLES range), for equilibrium-cross alert --
    equilibrium_curr: Optional[float] = None
    equilibrium_prev: Optional[float] = None
    
    # -- CHoCH (Smart Money Concepts, LuxAlgo) (optional confluence vote) --
    choch_gate_ok_buy: Optional[bool] = None
    choch_gate_ok_sell: Optional[bool] = None
    choch_reason: Optional[str] = None
    choch_fvg_buy: bool = False
    choch_fvg_sell: bool = False
    choch_poi_tap_buy: bool = False
    choch_poi_tap_sell: bool = False
    atr_short_arr: Optional[np.ndarray] = None
    # -- EARLY_REVERSAL_MODE: relaxed trend gate was ON within EARLY_REVERSAL_TREND_MEMORY_BARS candles --
    early_trend_buy: bool = False
    early_trend_sell: bool = False
    # -- Pullback trigger (PBT_*): fresh = this candle is a trigger candle; confirm = a trigger 1..PBT_CONFIRM_BARS
    #    candles ago whose level this candle breaks. Dict (levels, kind, retrace) or None. --
    pbt_trigger_buy: Optional[Dict[str, Any]] = None
    pbt_trigger_sell: Optional[Dict[str, Any]] = None
    pbt_confirm_buy: Optional[Dict[str, Any]] = None
    pbt_confirm_sell: Optional[Dict[str, Any]] = None
    # -- REVERSAL_TRIGGER_MODE: this candle is the TURN candle of a fall (BUY) / rally (SELL), see
    #    _reversal_trigger_at. Dict (levels, kind, depth) or None. The reversal families present on it
    #    are added by _eval_alerts. --
    rev_turn_buy: Optional[Dict[str, Any]] = None
    rev_turn_sell: Optional[Dict[str, Any]] = None

    # -- Auto Trendline events (tl_break / tl_bounce / tl_retest, buy & sell) --
    tl_events: Optional[Dict[str, bool]] = None
    tl_reasons: Optional[Dict[str, str]] = None

    # -- percentile-rank confluence votes (optional, all default-disabled) --
    adx_pctl: Optional[float] = None
    adx_strength_ok: Optional[bool] = None
    atr_pctl: Optional[float] = None
    atr_pctl_ok: Optional[bool] = None
    volume_pctl: Optional[float] = None
    volume_pctl_ok: Optional[bool] = None

    # -- momentum-direction confluence votes (rising/falling vs prior bar) --
    ppo_gate_momentum_ok_buy: Optional[bool] = None
    ppo_gate_momentum_ok_sell: Optional[bool] = None
    rsi_guard_momentum_ok_buy: Optional[bool] = None
    rsi_guard_momentum_ok_sell: Optional[bool] = None
    rma_cloud_momentum_ok_buy: Optional[bool] = None
    rma_cloud_momentum_ok_sell: Optional[bool] = None 
    vwap_momentum_ok_buy: Optional[bool] = None
    vwap_momentum_ok_sell: Optional[bool] = None

    # -- Cirrus Cloud (veto of the cloud group + confluence vote) --
    cirrus_ok_buy: Optional[bool] = None
    cirrus_ok_sell: Optional[bool] = None

    # -- Dynamic Flow Ribbon (optional, cloud-group vote + confluence vote) --
    dynamic_flow_ok_buy: Optional[bool] = None
    dynamic_flow_ok_sell: Optional[bool] = None
    dynamic_flow_cross_up: bool = False
    dynamic_flow_cross_down: bool = False 
    momentum_cross_up: bool = False
    momentum_cross_down: bool = False
    gaussian_cross_up: bool = False
    gaussian_cross_down: bool = False
    cirrus_cross_up: bool = False
    cirrus_cross_down: bool = False
    rma_cloud_slow_curr: float = float("nan")

def _cloud_group_decision(cirrus_ok: Optional[bool], gaussian_ok: Optional[bool],
                          flow_ok: Optional[bool], rma_ok: Optional[bool]) -> bool:
    """Cloud-group verdict for one direction: N-of-M vote.

    The four clouds are
        RMA cloud (5m), Cirrus Cloud (5m), Dynamic Flow (15m), Gaussian Trend (15m).
    Only the ENABLED ones take part. The group passes when at least
    min(Constants.CLOUD_GROUP_MIN_VOTES, number of enabled clouds) of them are
    exactly True. None (warmup / NaN / abstain) counts as NOT agreeing, so a cloud
    that is not ready can never help a trade through. No cloud enabled -> pass.

    When CLOUD_GROUP_GAUSSIAN_VETO is True, Gaussian must be True and then
    (need-1) of the remaining clouds complete the vote. When False (current
    default) it is a pure N-of-M vote with no special veto.
    """
    enabled = []
    if cfg.RMA_CLOUD_ENABLED:
        enabled.append(rma_ok)
    if cfg.CIRRUS_CLOUD_ENABLED:
        enabled.append(cirrus_ok)
    if cfg.DYNAMIC_FLOW_RIBBON_ENABLED:
        enabled.append(flow_ok)
    if cfg.GAUSSIAN_TREND_ENABLED:
        enabled.append(gaussian_ok)
    if not enabled:
        return True
    need = min(Constants.CLOUD_GROUP_MIN_VOTES, len(enabled))
    # Optional Gaussian veto (disabled when CLOUD_GROUP_GAUSSIAN_VETO is False).
    if Constants.CLOUD_GROUP_GAUSSIAN_VETO and cfg.GAUSSIAN_TREND_ENABLED and gaussian_ok is not True:
        return False
    return sum(1 for v in enabled if v is True) >= need

def _relaxed_trend_memory(gi: Dict[str, Any], d15: Any, d5: Any, i15: int, is_buy: bool, bars: int) -> bool:
    """True when the RELAXED trend gate (base trend + cloud group + oscillator group +
    Ichimoku common filter) held on at least one of the last `bars` closed 15m candles up to
    and including i15. The live relaxed flag also requires effective_cpr_ok; CPR is a daily
    level that is not rebuilt for past candles, so this helper is deliberately slightly LOOSER:
    live relaxed True implies this helper True (checked at runtime in evaluate_gate).
    Used by EARLY_REVERSAL_MODE to tell "pullback inside a trend" from "no trend".
    A candle whose 5m partner is missing is skipped."""
    ts15, ts5 = normalize_timestamp_array(d15.ts), normalize_timestamp_array(d5.ts)
    lo = max(0, i15 - int(bars) + 1)
    for k in range(i15, lo - 1, -1):
        want = int(ts15[k]) + 600
        i5k = int(np.searchsorted(ts5, want))
        if i5k >= len(ts5) or int(ts5[i5k]) != want:
            continue
        c15, c5 = float(d15.close[k]), float(d5.close[i5k])
        r50, r200 = float(gi["rma50_15"][k]), float(gi["rma200_5"][i5k])
        if not (np.isfinite(c15) and np.isfinite(c5) and np.isfinite(r50) and np.isfinite(r200)):
            continue
        if is_buy:
            if not (r50 < c15 and r200 < c5):
                continue
        elif not (r50 > c15 and r200 > c5):
            continue
        # clouds (None = disabled / not ready = does not agree)
        cirrus = rma = flow = gauss = None
        if cfg.CIRRUS_CLOUD_ENABLED and bool(gi["cirrus_valid_5m"][i5k]):
            cirrus = bool(gi["cirrus_trend_up_5m"][i5k] if is_buy else gi["cirrus_trend_dn_5m"][i5k])
        if cfg.RMA_CLOUD_ENABLED:
            f, sl = float(gi["rma_cloud_fast_5m"][i5k]), float(gi["rma_cloud_slow_5m"][i5k])
            if np.isfinite(f) and np.isfinite(sl):
                rma = bool(f > sl) if is_buy else bool(f < sl)
        if cfg.DYNAMIC_FLOW_RIBBON_ENABLED:
            fv = gi["dynamic_flow_trend_15"][k]
            if not np.isnan(fv):
                flow = bool(np.isclose(fv, -1.0 if is_buy else 1.0, atol=1e-9))
        if cfg.GAUSSIAN_TREND_ENABLED and bool(gi["gaussian_valid_15"][k]):
            gauss = bool(gi["gaussian_trend_dir_15"][k] == (1 if is_buy else -1))
        if not _cloud_group_decision(cirrus, gauss, flow, rma):
            continue
        # oscillator group
        osc = []
        if cfg.ENABLE_PPO_GATE:
            a, b = float(gi["ppo_gate"][k]), float(gi["ppo_gate_signal"][k])
            if np.isfinite(a) and np.isfinite(b):
                osc.append(a > b if is_buy else a < b)
        if cfg.RSI_GUARD_ENABLED:
            a, b = float(gi["rsi_guard_smooth"][k]), float(gi["rsi_guard_ema"][k])
            if np.isfinite(a) and np.isfinite(b):
                osc.append(a > b if is_buy else a < b)
        if cfg.MOMENTUM_OSCILLATOR_ENABLED:
            m = float(gi["momentum_osc"][k])
            if np.isfinite(m):
                osc.append(m > 0.0 if is_buy else m < 0.0)
        if osc:
            osc_ok = sum(osc) >= min(Constants.OSCILLATOR_GROUP_MIN_VOTES, len(osc))
        else:
            osc_ok = not (cfg.ENABLE_PPO_GATE or cfg.RSI_GUARD_ENABLED or cfg.MOMENTUM_OSCILLATOR_ENABLED)
        if not osc_ok:
            continue
        # Ichimoku common filter
        if cfg.ENABLE_ICHIMOKU_COMMON_FILTER and cfg.ICHIMOKU_CLOUD_ENABLED:
            cu, cl = float(gi["ichimoku_cloud_upper"][k]), float(gi["ichimoku_cloud_lower"][k])
            if not (np.isfinite(cu) and np.isfinite(cl)):
                continue
            fg = gi.get("ichimoku_future_green" if is_buy else "ichimoku_future_red")
            if fg is None or k >= len(fg):
                continue

            if is_buy:
                if not (c15 > cu and bool(fg[k])):
                    continue
            elif not (c15 < cl and bool(fg[k])):
                continue
        # 45m Gaussian common filter (same cached maps as the live gate; fail-closed)
        if cfg.ENABLE_GAUSSIAN_45M_COMMON_FILTER:
            g45l, g45c, g45v = (gi.get("gaussian45_line_15"), gi.get("gaussian45_close_15"),
                                gi.get("gaussian45_valid_15"))
            if (g45l is None or g45c is None or g45v is None
                    or k >= len(g45v) or not bool(g45v[k])):
                continue
            l45, c45 = float(g45l[k]), float(g45c[k])
            if not (np.isfinite(l45) and np.isfinite(c45)):
                continue
            if is_buy:
                if not (c45 > l45):
                    continue
            elif not (c45 < l45):
                continue
        return True
    return False

def compute_confluence_score(gr: "GateResult", is_buy: bool) -> Tuple[float, float, Dict[str, bool]]:
    weights = CONFLUENCE_WEIGHTS 
    score = 0.0
    total = 0.0
    votes: Dict[str, bool] = {}
    base_trend    = gr.base_buy_trend if is_buy else gr.base_sell_trend
    gaussian_ok   = gr.gaussian_gate_ok_buy if is_buy else gr.gaussian_gate_ok_sell
    rma_cloud_ok  = gr.rma_cloud_ok_buy if is_buy else gr.rma_cloud_ok_sell
    cirrus_ok     = gr.cirrus_ok_buy if is_buy else gr.cirrus_ok_sell
    dynamic_flow_ok = gr.dynamic_flow_ok_buy if is_buy else gr.dynamic_flow_ok_sell
    ppo_cross_ok  = gr.ppo_gate_ok_buy if is_buy else gr.ppo_gate_ok_sell
    rsi_guard_ok  = gr.rsi_guard_ok_buy if is_buy else gr.rsi_guard_ok_sell
    momentum_osc_ok = gr.momentum_osc_ok_buy if is_buy else gr.momentum_osc_ok_sell
    oi_funding_ok = gr.oi_funding_ok_buy if is_buy else gr.oi_funding_ok_sell
    ob_gate_ok    = gr.ob_gate_ok_buy if is_buy else gr.ob_gate_ok_sell

    w = weights["base_trend"]
    total += w
    votes["base_trend"] = bool(base_trend)
    if base_trend: score += w

    if cfg.GAUSSIAN_TREND_ENABLED and gaussian_ok is not None:
        w = weights["gaussian_trend"]
        total += w
        votes["gaussian_trend"] = bool(gaussian_ok)
        if gaussian_ok: score += w

    if cfg.CIRRUS_CLOUD_ENABLED and cirrus_ok is not None:
        w = weights["cirrus_cloud"]
        total += w
        votes["cirrus_cloud"] = bool(cirrus_ok)
        if cirrus_ok: score += w

    if cfg.RMA_CLOUD_ENABLED and rma_cloud_ok is not None:
        w = weights["rma_cloud"]
        total += w
        votes["rma_cloud"] = bool(rma_cloud_ok)
        if rma_cloud_ok: score += w

    if cfg.DYNAMIC_FLOW_RIBBON_ENABLED and dynamic_flow_ok is not None:
        w = weights["dynamic_flow_ribbon"]
        total += w
        votes["dynamic_flow_ribbon"] = bool(dynamic_flow_ok)
        if dynamic_flow_ok: score += w

    if cfg.ENABLE_PPO_GATE:
        w = weights["ppo_cross"]
        total += w
        votes["ppo_cross"] = bool(ppo_cross_ok)
        if ppo_cross_ok: score += w

    if cfg.RSI_GUARD_ENABLED:
        w = weights["rsi_guard"]
        total += w
        votes["rsi_guard"] = bool(rsi_guard_ok)
        if rsi_guard_ok: score += w

    if cfg.MOMENTUM_OSCILLATOR_ENABLED and momentum_osc_ok is not None:
        w = weights["momentum_osc"]
        total += w
        votes["momentum_osc"] = bool(momentum_osc_ok)
        if momentum_osc_ok: score += w

    ppo_gate_mom_ok = gr.ppo_gate_momentum_ok_buy if is_buy else gr.ppo_gate_momentum_ok_sell
    if cfg.ENABLE_PPO_GATE_MOMENTUM_VOTE and ppo_gate_mom_ok is not None:
        w = weights["ppo_gate_momentum"]
        total += w
        votes["ppo_gate_momentum"] = bool(ppo_gate_mom_ok)
        if ppo_gate_mom_ok:
            score += w

    rsi_guard_mom_ok = gr.rsi_guard_momentum_ok_buy if is_buy else gr.rsi_guard_momentum_ok_sell
    if cfg.ENABLE_RSI_GUARD_MOMENTUM_VOTE and rsi_guard_mom_ok is not None:
        w = weights["rsi_guard_momentum"]
        total += w
        votes["rsi_guard_momentum"] = bool(rsi_guard_mom_ok)
        if rsi_guard_mom_ok:
            score += w

    rma_cloud_mom_ok = gr.rma_cloud_momentum_ok_buy if is_buy else gr.rma_cloud_momentum_ok_sell
    if cfg.ENABLE_RMA_CLOUD_MOMENTUM_VOTE and rma_cloud_mom_ok is not None:
        w = weights["rma_cloud_momentum"]
        total += w
        votes["rma_cloud_momentum"] = bool(rma_cloud_mom_ok)
        if rma_cloud_mom_ok:
            score += w

    vwap_mom_ok = gr.vwap_momentum_ok_buy if is_buy else gr.vwap_momentum_ok_sell
    if cfg.ENABLE_VWAP_MOMENTUM_VOTE and vwap_mom_ok is not None:
        w = weights["vwap_momentum"]
        total += w
        votes["vwap_momentum"] = bool(vwap_mom_ok)
        if vwap_mom_ok:
            score += w

    if cfg.ENABLE_ADX_FILTER:
        w = weights["adx"]
        total += w
        votes["adx"] = bool(gr.adx_ok)
        if gr.adx_ok: score += w

    if cfg.ENABLE_RVOL_ALERT or cfg.ATR_ADAPTIVE_ENABLED:
        w = weights["rvol"]
        total += w
        votes["rvol"] = bool(gr.rvol_ok)
        if gr.rvol_ok: score += w

    if cfg.ENABLE_CPR:
        w = weights["cpr"]
        total += w
        votes["cpr"] = bool(gr.effective_cpr_ok)
        if gr.effective_cpr_ok: score += w

    if cfg.ENABLE_ADX_STRENGTH_VOTE and gr.adx_strength_ok is not None:
        w = weights["adx_strength"]
        total += w
        votes["adx_strength"] = bool(gr.adx_strength_ok)
        if gr.adx_strength_ok: score += w

    if cfg.ENABLE_ATR_PCTL_VOTE and gr.atr_pctl_ok is not None:
        w = weights["atr_percentile"]
        total += w
        votes["atr_percentile"] = bool(gr.atr_pctl_ok)
        if gr.atr_pctl_ok: score += w

    if cfg.ENABLE_VOLUME_PCTL_VOTE and gr.volume_pctl_ok is not None:
        w = weights["volume_percentile"]
        total += w
        votes["volume_percentile"] = bool(gr.volume_pctl_ok)
        if gr.volume_pctl_ok: score += w

    if cfg.ENABLE_OI_FUNDING_FILTER and oi_funding_ok is not None:
        w = weights["oi_funding"]
        total += w
        votes["oi_funding"] = bool(oi_funding_ok)
        if oi_funding_ok: score += w

    if cfg.ENABLE_OB_GATE and ob_gate_ok is not None:
        w = weights["order_block"]
        total += w
        votes["order_block"] = bool(ob_gate_ok)
        if ob_gate_ok:
            score += w
            base_trend_weight = weights["base_trend"]
            other_score = score - w - (base_trend_weight if base_trend else 0.0)
            if other_score < cfg.OB_MIN_OTHER_SCORE:
                score -= w
                total -= w  # Guard invalidated the vote — remove from achievable set too
                votes["order_block"] = False

    return score, total, votes

def _candidate_resolve_due(pair_name, data_15m, i15) -> bool:
    """True when this pair's candidate rows should be graded on this run. Each pair gets
    one of CANDIDATE_RESOLVE_EVERY_N_RUNS slots, chosen from its name, and the slot comes
    round once per N closed 15m candles. N=1 means every run."""
    every = int(getattr(cfg, "CANDIDATE_RESOLVE_EVERY_N_RUNS", 1))
    if every <= 1:
        return True
    try:
        slot = (int(data_15m.ts[i15]) // 900) % every
    except Exception:
        return True
    return slot == (zlib.crc32(str(pair_name).encode()) % every)

async def _resolve_pair_outcomes(pair_name, data_15m, i15, sdb, logger_pair, data_5m=None):
    """Run pending-outcome resolution for a pair. Split out of _eval_gate so the
    cluster pre-pass can skip it (resolve_outcomes=False) and Phase 3 can re-run
    it against a cached GateResult without re-running the whole gate pipeline."""
    if not cfg.ENABLE_WIN_RATE_FILTER:
        return
    await sdb.resolve_pending_outcomes(pair_name, data_15m, i15, logger_pair, data_5m)

    if cfg.ENABLE_BRAIN and cfg.BRAIN_SHADOW_MODE:
        await sdb.resolve_shadow_pending_outcomes(pair_name, data_15m, i15, logger_pair, data_5m)

    # Signals that were sent or seen but never became a trade: graded into their own hash,
    # once every CANDIDATE_RESOLVE_EVERY_N_RUNS runs (see _candidate_resolve_due).
    if _candidate_resolve_due(pair_name, data_15m, i15):
        await sdb.resolve_candidate_outcomes(pair_name, data_15m, i15, logger_pair, data_5m)

async def _eval_gate(pair_name: str, data_15m: PriceData, data_5m: PriceData, data_daily: Optional[Dict[str, np.ndarray]], sdb: RedisStateStore, correlation_id: str, reference_time: int, pair_oi: Optional[Dict[str, Any]] = None, resolve_outcomes: bool = True) -> Union[GateResult, Tuple[str, Dict[str, Any]], None]:
    logger_pair = logging.getLogger(f"macd_bot.{pair_name}.{correlation_id}")
    PAIR_ID.set(pair_name)
    close_15m = None
    rma50_15 = None
    rma200_5 = None

    try:
        i15 = get_last_closed_index_from_array(data_15m.ts, 15, reference_time, pair_name)
        if i15 is None or i15 < Constants.MIN_CLOSED_CANDLES_15M:
            return None

        if resolve_outcomes:
            await _resolve_pair_outcomes(pair_name, data_15m, i15, sdb, logger_pair, data_5m)

        is_valid_for_buy, is_valid_for_sell, candle_info, error_msg = validate_candle_for_alerts(
            data_15m=data_15m.as_dict(),
            candle_index=i15,
            reference_time=reference_time,
            pair_name=pair_name,
            min_wick_ratio=Constants.MIN_WICK_RATIO
        )
        if not is_valid_for_buy and not is_valid_for_sell:
            if candle_info is None:
                logger_pair.debug(
                    f"[{pair_name}] Hard-rejecting candle: {error_msg}"
                )
                await _blanket_reset_pair(sdb, pair_name, logger_pair)
                return pair_name, {
                    "state": "HARD_REJECT",
                    "ts": int(time.time()),
                    "summary": {
                        "alerts": 0,
                        "future_cloud": "neutral",
                        "hist_rma": 0.0,
                        "suppression": f"Hard reject: {error_msg}"
                    }
                }
            if not cfg.ENABLE_STRONG_REVERSAL_ALERT:
                logger_pair.debug(
                    f"[{pair_name}] Wick-rejected candle → blanket reset only. Reason: {error_msg}"
                )
                await _blanket_reset_pair(sdb, pair_name, logger_pair)
                return pair_name, {
                    "state": "NO_SIGNAL",
                    "ts": int(time.time()),
                    "summary": {
                        "alerts": 0,
                        "future_cloud": "neutral",
                        "hist_rma": 0.0,
                        "suppression": f"Wick rejected: {error_msg}"
                    }
                }
            logger_pair.debug(
                f"[{pair_name}] Shape-rejected candle kept for strong-reversal check: {error_msg}"
            )
        assert candle_info is not None
        o = candle_info["open"]
        h = candle_info["high"]
        l = candle_info["low"]
        c = candle_info["close"]
        ts_curr = candle_info["timestamp"]
        is_green = candle_info["is_green"]
        is_red = candle_info["is_red"]
        buy_wick_ratio = candle_info["upper_wick_ratio"]
        sell_wick_ratio = candle_info["lower_wick_ratio"]
  
        logger_pair.debug(
            f"[{pair_name}] 🕯️ Candle | O={o:.2f} H={h:.2f} L={l:.2f} C={c:.2f} | "
            f"{'🟢 GREEN' if is_green else '🔴 RED'} | "
            f"ValidBuy={is_valid_for_buy} ValidSell={is_valid_for_sell}"
        )
        open_curr = o
        high_curr = h
        low_curr = l
        close_curr = c
        candle_range = h - l
        close_15m = data_15m.close

        interval_5m_sec = 5 * 60
        expected_5m_open = (reference_time // interval_5m_sec) * interval_5m_sec - interval_5m_sec

        ts_5m_arr = normalize_timestamp_array(data_5m.ts)

        matches_5m = np.flatnonzero(np.abs(ts_5m_arr - expected_5m_open) <= 30)

        if matches_5m.size > 0:
            i5 = int(matches_5m[-1])
            actual_5m_ts = int(ts_5m_arr[i5])
        else:
            ts_15m_val = int(normalize_timestamp(int(data_15m.ts[i15])))
            window_mask = (ts_5m_arr >= ts_15m_val) & (ts_5m_arr < ts_15m_val + 900)
            if np.any(window_mask):
                fallback_idx = int(np.flatnonzero(window_mask)[-1])
                i5 = fallback_idx
                actual_5m_ts = int(ts_5m_arr[fallback_idx])
                if logger_pair.isEnabledFor(logging.DEBUG):
                    logger_pair.debug(
                        f"[{pair_name}] 5m fallback: using {format_ist_time(actual_5m_ts)} "
                        f"(expected {format_ist_time(expected_5m_open)} not available)"
                    )    
            else:
                logger_pair.warning(
                    f"[{pair_name}] 5m candle not found at {format_ist_time(expected_5m_open)} "
                    f"and no fallback in 15m window. Range: {format_ist_time(int(ts_5m_arr[0]))} "
                    f"to {format_ist_time(int(ts_5m_arr[-1]))}"
                )
                return None

        time_since_5m_closed = reference_time - (actual_5m_ts + interval_5m_sec)
        if time_since_5m_closed < cfg.CANDLE_MIN_AGE_BUFFER:
            logger_pair.warning(
                f"[{pair_name}] 5m candle at {format_ist_time(actual_5m_ts)} not stable yet "
                f"(closed {time_since_5m_closed}s ago, need {cfg.CANDLE_MIN_AGE_BUFFER}s). Skipping."
            )
            return None

        ts_15m_val = int(normalize_timestamp(int(data_15m.ts[i15])))
        if actual_5m_ts < ts_15m_val or actual_5m_ts >= ts_15m_val + 900:
            logger_pair.error(
                f"[{pair_name}] 5m/15m misalignment: 5m={format_ist_time(actual_5m_ts)} "
                f"outside 15m window {format_ist_time(ts_15m_val)}-{format_ist_time(ts_15m_val + 900)}"
            )
            return None

        expected_last_5m = ts_15m_val + 600
        if actual_5m_ts != expected_last_5m:
            if logger_pair.isEnabledFor(logging.DEBUG):
                logger_pair.debug(
                    f"[{pair_name}] Using non-last 5m candle: got {format_ist_time(actual_5m_ts)}, "
                    f"expected {format_ist_time(expected_last_5m)}"
                )

        if i5 < Constants.MIN_ALIGNED_5M_CANDLES:
            return None

        if logger_pair.isEnabledFor(logging.DEBUG):
            logger_pair.debug(
                f"[{pair_name}] 5m candle selected | "
                f"Open={format_ist_time(actual_5m_ts)} | i5={i5} | "
                f"Close={data_5m.close[i5]:.2f}"
            )

        # ═══════════════════════════════════════════════════
        # PHASE 1 — Gate indicators only (cheap)
        # ════════════════════════════════════════════════
        gate_indicators = await asyncio.to_thread(
            calculate_gate_indicators_numpy, data_15m.as_dict(), data_5m.as_dict(), data_daily, reference_time
        )
        if gate_indicators is None:
            logger_pair.error(f"Skipping {pair_name}: gate indicators failed")
            return None

        # ── Extract gate values ──
        rma50_15 = gate_indicators["rma50_15"]
        rma200_5 = gate_indicators["rma200_5"]
        ichimoku_cloud_upper = gate_indicators["ichimoku_cloud_upper"]
        ichimoku_cloud_lower = gate_indicators["ichimoku_cloud_lower"]
        gaussian_dir_arr = gate_indicators["gaussian_trend_dir_15"]
        gaussian_valid_arr = gate_indicators["gaussian_valid_15"]
        ichimoku_conversion_line = gate_indicators["ichimoku_conversion_line"]
        ichimoku_base_line = gate_indicators["ichimoku_base_line"]
        adx_arr = gate_indicators["adx"]
        atr_short_arr = gate_indicators["atr_short"]
        atr_long_arr = gate_indicators["atr_long"]
        volume_ema_arr = gate_indicators["volume_ema"]
        ppo_gate_arr = gate_indicators["ppo_gate"]
        ppo_gate_signal_arr = gate_indicators["ppo_gate_signal"]
        rsi_guard_smooth_arr = gate_indicators["rsi_guard_smooth"]
        rsi_guard_ema_arr = gate_indicators["rsi_guard_ema"]
        momentum_osc_arr = gate_indicators["momentum_osc"]
        rma_cloud_fast_arr = gate_indicators["rma_cloud_fast_15"]
        dynamic_flow_trend_arr = gate_indicators["dynamic_flow_trend_15"]
        dynamic_flow_line_arr = gate_indicators["dynamic_flow_line_15"]
        cpr_ok = bool(gate_indicators.get('cpr_ok', not cfg.ENABLE_CPR))
        nr_cpr = float(gate_indicators.get('nr_cpr', float('nan')))
        prev_day_close = gate_indicators.get('prev_day_close', float('nan'))

        # Ichimoku crosses (cloud / TK / kijun) use their own TF, independent of Dynamic Flow.
        _ichimoku_cross_tf = getattr(cfg, "ICHIMOKU_CROSS_ALERT_TF", "5m")
        _use_5m_ichimoku_cross = (_ichimoku_cross_tf == "5m")

        # Dynamic Flow cross keeps the original CROSS_ALERT_TF.
        _df_cross_tf = getattr(cfg, "CROSS_ALERT_TF", "5m")
        _use_5m_df_cross = (_df_cross_tf == "5m")

        # Ichimoku cloud — used by the cloud-cross alerts only.
        if _use_5m_ichimoku_cross and i5 >= 1:
            cloud_upper_arr = gate_indicators["ichimoku_cloud_upper_5m"]
            cloud_lower_arr = gate_indicators["ichimoku_cloud_lower_5m"]
            cloud_upper_val = cloud_upper_arr[i5]
            cloud_lower_val = cloud_lower_arr[i5]
            cloud_upper_prev = cloud_upper_arr[i5 - 1]
            cloud_lower_prev = cloud_lower_arr[i5 - 1]

        else:
            cloud_upper_val = ichimoku_cloud_upper[i15]
            cloud_lower_val = ichimoku_cloud_lower[i15]
            cloud_upper_prev = ichimoku_cloud_upper[i15 - 1]
            cloud_lower_prev = ichimoku_cloud_lower[i15 - 1]

        # Future-cloud colour (always taken from the 15m series used by the common filter)
        _fg_arr = gate_indicators.get("ichimoku_future_green")
        _fr_arr = gate_indicators.get("ichimoku_future_red")
        if (
            _fg_arr is not None
            and _fr_arr is not None
            and i15 < len(_fg_arr)
            and i15 < len(_fr_arr)
        ):
            ichimoku_future_green = bool(_fg_arr[i15])
            ichimoku_future_red = bool(_fr_arr[i15])
        else:
            ichimoku_future_green = False
            ichimoku_future_red = False

        # Gaussian Filter Trend (unchanged)
        if cfg.GAUSSIAN_TREND_ENABLED and bool(gaussian_valid_arr[i15]):
            cloud_up = bool(gaussian_dir_arr[i15] == 1)
            cloud_down = bool(gaussian_dir_arr[i15] == -1)
        else:
            logger_pair.debug(
                f"[{pair_name}] Gaussian trend not ready/disabled at i15={i15} (warmup/neutral). "
                f"Gaussian gate abstains (None) — not counted in cloud-group vote."
            )
            cloud_up = None
            cloud_down = None

        if _use_5m_ichimoku_cross and i5 >= 1:
            tk_conv_arr = gate_indicators["ichimoku_conversion_line_5m"]
            tk_base_arr = gate_indicators["ichimoku_base_line_5m"]
            tk_conversion_curr = tk_conv_arr[i5]
            tk_conversion_prev = tk_conv_arr[i5 - 1]
            tk_base_curr = tk_base_arr[i5]
            tk_base_prev = tk_base_arr[i5 - 1]
            close_prev_for_cross = data_5m.close[i5 - 1]
            close_curr_for_cross = data_5m.close[i5]
        else:
            tk_conversion_curr = ichimoku_conversion_line[i15]
            tk_conversion_prev = ichimoku_conversion_line[i15 - 1]
            tk_base_curr = ichimoku_base_line[i15]
            tk_base_prev = ichimoku_base_line[i15 - 1]
            close_prev_for_cross = close_15m[i15 - 1]
            close_curr_for_cross = close_curr

        close_prev = close_15m[i15 - 1]  # still used for other 15m logic
        close_prev_invalid = False
        if np.isnan(close_prev) or np.isinf(close_prev) or close_prev <= 0:
            logger_pair.warning(
                f"[{pair_name}] Previous candle close invalid ({close_prev}). "
                f"Skipping all cross-based alerts this run."
            )
            close_prev_invalid = True

        if close_prev_invalid:
            await _blanket_reset_pair(sdb, pair_name, logger_pair)
            return pair_name, {
                "state": "INVALID_PREV_CLOSE",
                "ts": int(time.time()),
                "summary": {
                    "alerts": 0,
                    "future_cloud": "neutral",
                    "hist_rma": 0.0,
                    "suppression": "close_prev was NaN/Inf/≤0"
                }
            }  
        close_5m_val = data_5m.close[i5]
        rma50_15_val = rma50_15[i15]
        rma200_5_val = rma200_5[i5]

        base_buy_trend = bool((rma50_15_val < close_curr) and (rma200_5_val < close_5m_val))
        base_sell_trend = bool((rma50_15_val > close_curr) and (rma200_5_val > close_5m_val))

        gaussian_gate_ok_buy = cloud_up
        gaussian_gate_ok_sell = cloud_down

        adx_val = adx_arr[i15] if not np.isnan(adx_arr[i15]) else 0.0
        adx_adaptive_threshold = float(cfg.ADX_MIN_THRESHOLD)   # static; field name kept so stored rows / Brain features stay comparable
        adx_raw_check = adx_val >= adx_adaptive_threshold
        adx_ok = adx_raw_check if cfg.ENABLE_ADX_FILTER else True
        adx_bypass_ok = adx_raw_check

        atr_short_val = atr_short_arr[i15]
        atr_long_val = atr_long_arr[i15]

        atr_ratio_valid = (
            not np.isnan(atr_short_val) and not np.isnan(atr_long_val) and atr_long_val > 1e-9
        )
        atr_ratio = (atr_short_val / atr_long_val) if atr_ratio_valid else float('nan')
        shared_smoothed_pctl = _get_smoothed_pctl(atr_long_arr, i15, cfg)
        adaptive_threshold = get_adaptive_rvol_threshold(atr_long_arr, i15, cfg, pctl=shared_smoothed_pctl)
        cpr_min_pct_move = float(cfg.CPR_WIDE_MIN_MOVE_PCT)
        volume_curr = data_15m.volume[i15]
        volume_ema_curr = volume_ema_arr[i15]
        if not np.isnan(volume_curr) and not np.isnan(volume_ema_curr) and volume_ema_curr > 1e-9:
            volume_above_ema_ok = volume_curr > volume_ema_curr
        else:
            volume_above_ema_ok = False

        rvol_bypass_ok = atr_ratio_valid and (atr_ratio >= cfg.RVOL_THRESHOLD)

        adaptive_rvol_check = (
            atr_ratio_valid
            and adaptive_threshold is not None
            and atr_ratio >= adaptive_threshold
        )
        adx_pass = adx_raw_check if cfg.ENABLE_ADX_FILTER else False
        rvol_static_pass = rvol_bypass_ok if cfg.ENABLE_RVOL_ALERT else False
        rvol_adaptive_pass = adaptive_rvol_check  # False if ATR_ADAPTIVE_ENABLED=False
        
        adx_prev = adx_arr[i15 - 1] if i15 >= 1 else adx_val
        adx_rising = (
            not np.isnan(adx_val) and not np.isnan(adx_prev)
            and adx_prev > 0 and adx_val > adx_prev
        )

        body_conviction_ok = (
            candle_range > 1e-9
            and (abs(close_curr - open_curr) / candle_range) >= cfg.CPR_MOMENTUM_BODY_RATIO_MIN
        )

        # 6 conditions now - RVOL static/adaptive get separate votes
        momentum_conditions = [
            adx_bypass_ok,         # 1. ADX level >= threshold
            adx_rising,            # 2. ADX rising vs prior bar
            rvol_static_pass,      # 3. RVOL static (separate vote)
            rvol_adaptive_pass,    # 4. RVOL adaptive (separate vote)
            volume_above_ema_ok,   # 5. Volume > EMA(volume)
            body_conviction_ok,    # 6. Candle body conviction
        ]
        momentum_count = sum(momentum_conditions)

        any_vol_feature_enabled = cfg.ENABLE_ADX_FILTER or cfg.ENABLE_RVOL_ALERT or cfg.ATR_ADAPTIVE_ENABLED
        # 50% threshold: need >= 3 of 6 (half)
        volatility_filter_ok = (not any_vol_feature_enabled) or (momentum_count >= 3)

        rvol_ok = volatility_filter_ok
        adx_pctl = None
        adx_strength_ok = None
        if cfg.ENABLE_ADX_STRENGTH_VOTE:
            adx_pctl = get_adx_percentile(adx_arr, i15, cfg)
            adx_strength_ok = (adx_pctl is not None) and (adx_pctl * 100.0 >= cfg.ADX_STRENGTH_PCTL)

        atr_pctl = None
        atr_pctl_ok = None
        if cfg.ENABLE_ATR_PCTL_VOTE:
            atr_pctl = get_atr_percentile(atr_long_arr, i15, cfg)
            atr_pctl_ok = (atr_pctl is not None) and (atr_pctl >= cfg.ATR_PCTL_VOTE_MIN)

        volume_pctl = None
        volume_pctl_ok = None
        if cfg.ENABLE_VOLUME_PCTL_VOTE:
            volume_pctl = get_volume_percentile(data_15m.volume, i15, cfg)
            volume_pctl_ok = (volume_pctl is not None) and (volume_pctl >= cfg.VOLUME_PCTL_VOTE_MIN)

        if not np.isnan(prev_day_close) and prev_day_close > 0:
            pct_move_from_prev_close = abs(close_curr - prev_day_close) / prev_day_close * 100.0
            move_from_prev_close_ok = pct_move_from_prev_close >= cpr_min_pct_move
        else:
            pct_move_from_prev_close = float('nan')
            move_from_prev_close_ok = False

        if cfg.ENABLE_CPR:
            if cpr_ok:  # Narrow CPR: momentum now enforced globally via volatility_filter_ok
                effective_cpr_ok = True
            else:       # Wide CPR: same, plus mandatory min % move from prior close
                effective_cpr_ok = move_from_prev_close_ok
        else:
            effective_cpr_ok = True

        if cfg.DEBUG_MODE and cfg.ENABLE_CPR:
            logger_pair.debug(
                f"[{pair_name}] CPR {'narrow' if cpr_ok else 'WIDE'} | "
                f"effective={effective_cpr_ok} | momentum={momentum_count}/6 "
                f"(adx={adx_val:.1f}[{adx_bypass_ok},{adx_rising}], "
                f"rvol={rvol_ok}[static={rvol_static_pass},adaptive={rvol_adaptive_pass}]"
                f"[thr={adaptive_threshold if adaptive_threshold is not None else float('nan'):.3f}], "
                f"vol_ema={volume_above_ema_ok}, body={body_conviction_ok}) | "
                f"move_from_prev_close={pct_move_from_prev_close:.2f}%[{move_from_prev_close_ok}] | "
                f"NR_CPR={nr_cpr:.4f}"
            )
        if cfg.DEBUG_MODE:
            ratio_str = f"{atr_ratio:.3f}" if atr_ratio_valid else "n/a"
            adaptive_str = f"{adaptive_threshold:.3f}" if adaptive_threshold is not None else "n/a"
            logger_pair.debug(
                f"[{pair_name}] Volatility filter | "
                f"ratio={ratio_str} | "
                f"static={cfg.RVOL_THRESHOLD:.3f}[{rvol_bypass_ok}] | "
                f"adaptive={adaptive_str}[{adaptive_rvol_check}] | "
                f"adx={adx_val:.1f}[{adx_pass}] | "
                f"market_filter={volatility_filter_ok}"
            )
        ppo_gate_curr = ppo_gate_arr[i15]
        ppo_gate_prev = ppo_gate_arr[i15 - 1] if i15 >= 1 else ppo_gate_arr[i15]
        ppo_gate_sig_curr = ppo_gate_signal_arr[i15]
        ppo_gate_sig_prev = ppo_gate_signal_arr[i15 - 1] if i15 >= 1 else ppo_gate_signal_arr[i15]
        rsi_guard_smooth_curr = rsi_guard_smooth_arr[i15]
        rsi_guard_ema_curr = rsi_guard_ema_arr[i15]
        rma_cloud_fast_curr = rma_cloud_fast_arr[i15]

        if cfg.ENABLE_PPO_GATE and not np.isnan(ppo_gate_curr) and not np.isnan(ppo_gate_sig_curr):
            ppo_gate_ok_buy = bool(ppo_gate_curr > ppo_gate_sig_curr)
            ppo_gate_ok_sell = bool(ppo_gate_curr < ppo_gate_sig_curr)
        else:
            ppo_gate_ok_buy = None
            ppo_gate_ok_sell = None

        if cfg.RSI_GUARD_ENABLED and not np.isnan(rsi_guard_smooth_curr) and not np.isnan(rsi_guard_ema_curr):
            rsi_guard_ok_buy = bool(rsi_guard_smooth_curr > rsi_guard_ema_curr)
            rsi_guard_ok_sell = bool(rsi_guard_smooth_curr < rsi_guard_ema_curr)
        else:
            rsi_guard_ok_buy = None
            rsi_guard_ok_sell = None

        # Momentum Oscillator vote: buy needs vf above the zero line, sell needs vf below it.
        # NaN (warmup / missing candles) abstains (None) and is not counted in the oscillator group.
        momentum_osc_curr = momentum_osc_arr[i15]
        if cfg.MOMENTUM_OSCILLATOR_ENABLED and not np.isnan(momentum_osc_curr):
            momentum_osc_ok_buy = bool(momentum_osc_curr > 0.0)
            momentum_osc_ok_sell = bool(momentum_osc_curr < 0.0)
        else:
            momentum_osc_ok_buy = None
            momentum_osc_ok_sell = None

        # RMA Cloud (5m): RMA fast vs RMA slow on 5m closes, read at the matched 5m bar.
        rma_cloud_fast_5m_val = float("nan")
        rma_cloud_slow_5m_val = float("nan")
        if cfg.RMA_CLOUD_ENABLED:
            rma_cloud_fast_5m_val = float(gate_indicators["rma_cloud_fast_5m"][i5])
            rma_cloud_slow_5m_val = float(gate_indicators["rma_cloud_slow_5m"][i5])
        if cfg.RMA_CLOUD_ENABLED and not np.isnan(rma_cloud_fast_5m_val) and not np.isnan(rma_cloud_slow_5m_val):
            rma_cloud_ok_buy = bool(rma_cloud_fast_5m_val > rma_cloud_slow_5m_val)
            rma_cloud_ok_sell = bool(rma_cloud_fast_5m_val < rma_cloud_slow_5m_val)
        else:
            rma_cloud_ok_buy = None
            rma_cloud_ok_sell = None

        dynamic_flow_curr = dynamic_flow_trend_arr[i15]
        if cfg.DYNAMIC_FLOW_RIBBON_ENABLED and not np.isnan(dynamic_flow_curr):
            dynamic_flow_ok_buy = bool(np.isclose(dynamic_flow_curr, -1.0, atol=1e-9))
            dynamic_flow_ok_sell = bool(np.isclose(dynamic_flow_curr, 1.0, atol=1e-9))
        else:
            dynamic_flow_ok_buy = None
            dynamic_flow_ok_sell = None

        # Cirrus Cloud (5m) vote. None = disabled or not yet valid (warmup/NaN);
        # _cloud_group_decision treats None as "does not agree".
        if cfg.CIRRUS_CLOUD_ENABLED and bool(gate_indicators["cirrus_valid_5m"][i5]):
            cirrus_ok_buy = bool(gate_indicators["cirrus_trend_up_5m"][i5])
            cirrus_ok_sell = bool(gate_indicators["cirrus_trend_dn_5m"][i5])
        else:
            cirrus_ok_buy = None
            cirrus_ok_sell = None

        dynamic_flow_cross_up = False
        dynamic_flow_cross_down = False

        if cfg.ENABLE_DYNAMIC_FLOW_CROSS_ALERT and cfg.DYNAMIC_FLOW_RIBBON_ENABLED:
            if _use_5m_df_cross and i5 >= 1:
                df_trend_5m = gate_indicators["dynamic_flow_trend_5m"]
                df_line_5m = gate_indicators["dynamic_flow_line_5m"]
                df_curr_5 = df_trend_5m[i5]
                df_line_c = df_line_5m[i5]
                df_line_p = df_line_5m[i5 - 1]
                c_prev_5 = data_5m.close[i5 - 1]
                c_curr_5 = data_5m.close[i5]
                # 15m must be green (bullish = -1.0) for a buy cross
                df_15m_green = bool(np.isclose(dynamic_flow_curr, -1.0, atol=1e-9))
                df_15m_red = bool(np.isclose(dynamic_flow_curr, 1.0, atol=1e-9))
                if (not np.isnan(df_curr_5) and not np.isnan(df_line_c)
                        and not np.isnan(df_line_p) and not np.isnan(c_prev_5)):
                    dynamic_flow_cross_up = bool(
                        np.isclose(df_curr_5, -1.0, atol=1e-9)
                        and c_prev_5 < df_line_p
                        and c_curr_5 > df_line_c
                        and df_15m_green
                    )
                    dynamic_flow_cross_down = bool(
                        np.isclose(df_curr_5, 1.0, atol=1e-9)
                        and c_prev_5 > df_line_p
                        and c_curr_5 < df_line_c
                        and df_15m_red
                    )
            elif i15 >= 1:
                dynamic_flow_line_curr = dynamic_flow_line_arr[i15]
                dynamic_flow_line_prev = dynamic_flow_line_arr[i15 - 1]
                if (not np.isnan(dynamic_flow_curr) and not np.isnan(dynamic_flow_line_curr)
                        and not np.isnan(dynamic_flow_line_prev) and not np.isnan(close_prev)):
                    dynamic_flow_cross_up = bool(
                        np.isclose(dynamic_flow_curr, -1.0, atol=1e-9)
                        and close_prev < dynamic_flow_line_prev
                        and close_curr > dynamic_flow_line_curr
                    )
                    dynamic_flow_cross_down = bool(
                        np.isclose(dynamic_flow_curr, 1.0, atol=1e-9)
                        and close_prev > dynamic_flow_line_prev
                        and close_curr < dynamic_flow_line_curr
                    )

        # ── Gaussian Filter Trend line cross (same structure as the Dynamic Flow cross) ──
        gaussian_cross_up = False
        gaussian_cross_down = False

        if cfg.ENABLE_GAUSSIAN_CROSS_ALERT and cfg.GAUSSIAN_TREND_ENABLED:
            if cfg.GAUSSIAN_CROSS_TF == "5m" and i5 >= 1:
                g_dir_5m = gate_indicators["gaussian_trend_dir_5m"]
                g_valid_5m = gate_indicators["gaussian_valid_5m"]
                g_line_5m = gate_indicators["gaussian_line_5m"]
                g_line_c = g_line_5m[i5]
                g_line_p = g_line_5m[i5 - 1]
                g_c_prev_5 = data_5m.close[i5 - 1]
                g_c_curr_5 = data_5m.close[i5]
                if (bool(g_valid_5m[i5]) and not np.isnan(g_line_c)
                        and not np.isnan(g_line_p) and not np.isnan(g_c_prev_5)):
                    # 15m Gaussian trend must be aligned (cloud_up / cloud_down) for the cross
                    gaussian_cross_up = bool(
                        g_dir_5m[i5] == 1
                        and g_c_prev_5 < g_line_p
                        and g_c_curr_5 > g_line_c
                        and cloud_up is True
                    )
                    gaussian_cross_down = bool(
                        g_dir_5m[i5] == -1
                        and g_c_prev_5 > g_line_p
                        and g_c_curr_5 < g_line_c
                        and cloud_down is True
                    )
            elif i15 >= 1:
                g_line_15 = gate_indicators["gaussian_line_15"]
                g_line_curr = g_line_15[i15]
                g_line_prev = g_line_15[i15 - 1]
                if (bool(gaussian_valid_arr[i15]) and not np.isnan(g_line_curr)
                        and not np.isnan(g_line_prev) and not np.isnan(close_prev)):
                    gaussian_cross_up = bool(
                        gaussian_dir_arr[i15] == 1
                        and close_prev < g_line_prev
                        and close_curr > g_line_curr
                    )
                    gaussian_cross_down = bool(
                        gaussian_dir_arr[i15] == -1
                        and close_prev > g_line_prev
                        and close_curr < g_line_curr
                    )

        # ── Cirrus Cloud cross: the 15m close crosses the TOP Cirrus line while the cloud is
        # green (buy), or the BOTTOM line while it is red (sell). CIRRUS_CROSS_TF picks the Cirrus:
        # '5m' = the 5m Cirrus read at the 5m bar that closes with this 15m candle (and the one
        # before it for the previous close); '15m' = a Cirrus calculated on 15m closes. ──
        cirrus_cross_up = False
        cirrus_cross_down = False

        if cfg.ENABLE_CIRRUS_CROSS_ALERT and cfg.CIRRUS_CLOUD_ENABLED and i15 >= 1:
            _cx_up = _cx_dn = False
            _cx_top_c = _cx_top_p = _cx_bot_c = _cx_bot_p = float("nan")
            if cfg.CIRRUS_CROSS_TF == "5m":
                _t15 = int(normalize_timestamp(int(data_15m.ts[i15])))
                _want = np.array([_t15 + 600, _t15 - 300], dtype=np.int64)   # last 5m bar of this / the previous 15m candle
                _pos = np.searchsorted(ts_5m_arr, _want)
                if (np.all(_pos < len(ts_5m_arr))
                        and int(ts_5m_arr[_pos[0]]) == int(_want[0])
                        and int(ts_5m_arr[_pos[1]]) == int(_want[1])):
                    _jc, _jp = int(_pos[0]), int(_pos[1])
                    _cx_up = bool(gate_indicators["cirrus_trend_up_5m"][_jc])
                    _cx_dn = bool(gate_indicators["cirrus_trend_dn_5m"][_jc])
                    _cx_top_c = float(gate_indicators["cirrus_top_5m"][_jc])
                    _cx_top_p = float(gate_indicators["cirrus_top_5m"][_jp])
                    _cx_bot_c = float(gate_indicators["cirrus_bot_5m"][_jc])
                    _cx_bot_p = float(gate_indicators["cirrus_bot_5m"][_jp])
            else:
                _cx_up = bool(gate_indicators["cirrus_up_15"][i15])
                _cx_dn = bool(gate_indicators["cirrus_dn_15"][i15])
                _cx_top_c = float(gate_indicators["cirrus_top_15"][i15])
                _cx_top_p = float(gate_indicators["cirrus_top_15"][i15 - 1])
                _cx_bot_c = float(gate_indicators["cirrus_bot_15"][i15])
                _cx_bot_p = float(gate_indicators["cirrus_bot_15"][i15 - 1])
            if not np.isnan(close_prev):
                cirrus_cross_up = bool(
                    _cx_up
                    and not np.isnan(_cx_top_c) and not np.isnan(_cx_top_p)
                    and close_prev < _cx_top_p
                    and close_curr > _cx_top_c
                )
                cirrus_cross_down = bool(
                    _cx_dn
                    and not np.isnan(_cx_bot_c) and not np.isnan(_cx_bot_p)
                    and close_prev > _cx_bot_p
                    and close_curr < _cx_bot_c
                )

        #Momentum Oscillator zero-line cross (same structure as the Dynamic Flow cross) ──
        momentum_cross_up = False
        momentum_cross_down = False

        if cfg.ENABLE_MOMENTUM_CROSS_ALERT and cfg.MOMENTUM_OSCILLATOR_ENABLED:
            if cfg.MOMENTUM_CROSS_TF == "5m" and i5 >= 1:
                mom_5m = gate_indicators["momentum_osc_5m"]
                mom_c5 = mom_5m[i5]
                mom_p5 = mom_5m[i5 - 1]
                if (not np.isnan(mom_c5) and not np.isnan(mom_p5)
                        and not np.isnan(momentum_osc_curr)):
                    # 15m oscillator must be on the same side of 0 as the 5m cross
                    momentum_cross_up = bool(
                        mom_p5 < 0.0 and mom_c5 > 0.0 and momentum_osc_curr > 0.0
                    )
                    momentum_cross_down = bool(
                        mom_p5 > 0.0 and mom_c5 < 0.0 and momentum_osc_curr < 0.0
                    )
            elif i15 >= 1:
                mom_c15 = momentum_osc_curr
                mom_p15 = momentum_osc_arr[i15 - 1]
                if not np.isnan(mom_c15) and not np.isnan(mom_p15):
                    momentum_cross_up = bool(mom_p15 < 0.0 and mom_c15 > 0.0)
                    momentum_cross_down = bool(mom_p15 > 0.0 and mom_c15 < 0.0)

        ppo_gate_prev_val = ppo_gate_arr[i15 - 1] if i15 >= 1 else ppo_gate_curr

        if (cfg.ENABLE_PPO_GATE_MOMENTUM_VOTE
                and not np.isnan(ppo_gate_curr) and not np.isnan(ppo_gate_prev_val)):
            ppo_gate_momentum_ok_buy = bool(ppo_gate_curr > ppo_gate_prev_val)
            ppo_gate_momentum_ok_sell = bool(ppo_gate_curr < ppo_gate_prev_val)
        else:
            ppo_gate_momentum_ok_buy = None
            ppo_gate_momentum_ok_sell = None

        rsi_guard_smooth_prev_val = rsi_guard_smooth_arr[i15 - 1] if i15 >= 1 else rsi_guard_smooth_curr
        if (cfg.ENABLE_RSI_GUARD_MOMENTUM_VOTE
                and not np.isnan(rsi_guard_smooth_curr) and not np.isnan(rsi_guard_smooth_prev_val)):
            rsi_guard_momentum_ok_buy = bool(rsi_guard_smooth_curr > rsi_guard_smooth_prev_val)
            rsi_guard_momentum_ok_sell = bool(rsi_guard_smooth_curr < rsi_guard_smooth_prev_val)
        else:
            rsi_guard_momentum_ok_buy = None
            rsi_guard_momentum_ok_sell = None

        rma_cloud_fast_prev_val = rma_cloud_fast_arr[i15 - 1] if i15 >= 1 else rma_cloud_fast_curr
        if (cfg.ENABLE_RMA_CLOUD_MOMENTUM_VOTE
                and not np.isnan(rma_cloud_fast_curr) and not np.isnan(rma_cloud_fast_prev_val)):
            rma_cloud_momentum_ok_buy = bool(rma_cloud_fast_curr > rma_cloud_fast_prev_val)
            rma_cloud_momentum_ok_sell = bool(rma_cloud_fast_curr < rma_cloud_fast_prev_val)
        else:
            rma_cloud_momentum_ok_buy = None
            rma_cloud_momentum_ok_sell = None

        vwap_gate_arr = gate_indicators["vwap_gate"]
        vwap_gate_curr = vwap_gate_arr[i15]
        vwap_gate_prev_val = vwap_gate_arr[i15 - 1] if i15 >= 1 else vwap_gate_curr
        same_utc_day = (
            i15 >= 1
            and normalize_timestamp(int(data_15m.ts[i15])) // 86400
                == normalize_timestamp(int(data_15m.ts[i15 - 1])) // 86400
        )
        if (cfg.ENABLE_VWAP_MOMENTUM_VOTE and same_utc_day
                and not np.isnan(vwap_gate_curr) and not np.isnan(vwap_gate_prev_val)):
            vwap_momentum_ok_buy = bool(vwap_gate_curr > vwap_gate_prev_val)
            vwap_momentum_ok_sell = bool(vwap_gate_curr < vwap_gate_prev_val)
        else:
            vwap_momentum_ok_buy = None
            vwap_momentum_ok_sell = None

        oscillator_group_enabled = cfg.ENABLE_PPO_GATE or cfg.RSI_GUARD_ENABLED or cfg.MOMENTUM_OSCILLATOR_ENABLED


        # ── Cloud group: any CLOUD_GROUP_MIN_VOTES of (RMA 5m, Cirrus 5m, Dynamic Flow 15m, Gaussian 15m) ──
        cloud_group_ok_buy = _cloud_group_decision(
            cirrus_ok_buy, gaussian_gate_ok_buy, dynamic_flow_ok_buy, rma_cloud_ok_buy
        )
        cloud_group_ok_sell = _cloud_group_decision(
            cirrus_ok_sell, gaussian_gate_ok_sell, dynamic_flow_ok_sell, rma_cloud_ok_sell
        )
        if cfg.DEBUG_MODE and not cloud_group_ok_buy:
            logger_pair.debug(
                f"[{pair_name}] Cloud group buy blocked "
                f"(Cirrus={cirrus_ok_buy}, Gaussian={gaussian_gate_ok_buy},"
                f"DynamicFlow={dynamic_flow_ok_buy}, RMA={rma_cloud_ok_buy})"
            )
        if cfg.DEBUG_MODE and not cloud_group_ok_sell:
            logger_pair.debug(
                f"[{pair_name}] Cloud group sell blocked "
                f"(Cirrus={cirrus_ok_sell}, Gaussian={gaussian_gate_ok_sell},"
                f"DynamicFlow={dynamic_flow_ok_sell}, RMA={rma_cloud_ok_sell})"
            )

        confirmation_buy = cloud_group_ok_buy
        confirmation_sell = cloud_group_ok_sell

        active_osc_buy = [g for g in (ppo_gate_ok_buy, rsi_guard_ok_buy, momentum_osc_ok_buy) if g is not None]
        if active_osc_buy:
            oscillator_group_ok_buy = sum(active_osc_buy) >= min(Constants.OSCILLATOR_GROUP_MIN_VOTES, len(active_osc_buy))
        elif oscillator_group_enabled:
            logger_pair.debug(
                f"[{pair_name}] Oscillator group: all gates abstained (warmup/gap) — buy denied."
            )
            oscillator_group_ok_buy = False
        else:
            oscillator_group_ok_buy = True

        active_osc_sell = [g for g in (ppo_gate_ok_sell, rsi_guard_ok_sell, momentum_osc_ok_sell) if g is not None]
        if active_osc_sell:
            oscillator_group_ok_sell = sum(active_osc_sell) >= min(Constants.OSCILLATOR_GROUP_MIN_VOTES, len(active_osc_sell))
        elif oscillator_group_enabled:
            logger_pair.debug(
                f"[{pair_name}] Oscillator group: all gates abstained (warmup/gap) — sell denied."
            )
            oscillator_group_ok_sell = False
        else:
            oscillator_group_ok_sell = True

        trend_gate_ok_buy = cloud_group_ok_buy and oscillator_group_ok_buy
        trend_gate_ok_sell = cloud_group_ok_sell and oscillator_group_ok_sell


        # ── Ichimoku common filter (togglable) ──────────────────────────────
        # Always uses the 15m cloud (BIAS_ICHIMOKU_* periods), independent of
        # ICHIMOKU_CROSS_ALERT_TF (which only affects cross-alert detection).
        # Fail-closed when the filter is enabled but data is not ready.
        ichimoku_filter_ok_buy: Optional[bool] = None
        ichimoku_filter_ok_sell: Optional[bool] = None

        if cfg.ENABLE_ICHIMOKU_COMMON_FILTER and cfg.ICHIMOKU_CLOUD_ENABLED:
            _cu = ichimoku_cloud_upper[i15]
            _cl = ichimoku_cloud_lower[i15]
            if (
                not np.isnan(_cu)
                and not np.isnan(_cl)
                and not np.isnan(close_curr)
            ):
                ichimoku_filter_ok_buy = bool(
                    close_curr > _cu and ichimoku_future_green
                )
                ichimoku_filter_ok_sell = bool(
                    close_curr < _cl and ichimoku_future_red
                )
            else:
                ichimoku_filter_ok_buy = False
                ichimoku_filter_ok_sell = False
                if cfg.DEBUG_MODE:
                    logger_pair.debug(
                        f"[{pair_name}] Ichimoku common filter blocked "
                        f"(cloud or close NaN at i15={i15})"
                    )
        else:
            # Filter disabled → do not constrain
            ichimoku_filter_ok_buy = True
            ichimoku_filter_ok_sell = True

        # ── 45m Gaussian common filter (togglable) ──────────────────────────
        # Last fully CLOSED 45m candle (aggregated from 15m): buy needs its
        # close ABOVE the 45m Gaussian line, sell BELOW it. Line colour is
        # ignored. Fail-closed when enabled but the 45m line is not ready.
        gaussian45_filter_ok_buy: Optional[bool] = None
        gaussian45_filter_ok_sell: Optional[bool] = None

        if cfg.ENABLE_GAUSSIAN_45M_COMMON_FILTER:
            _g45_line_arr = gate_indicators.get("gaussian45_line_15")
            _g45_close_arr = gate_indicators.get("gaussian45_close_15")
            _g45_valid_arr = gate_indicators.get("gaussian45_valid_15")
            if (
                _g45_line_arr is not None
                and _g45_close_arr is not None
                and _g45_valid_arr is not None
                and i15 < len(_g45_valid_arr)
                and bool(_g45_valid_arr[i15])
            ):
                _g45_line = float(_g45_line_arr[i15])
                _g45_close = float(_g45_close_arr[i15])
                gaussian45_filter_ok_buy = bool(_g45_close > _g45_line)
                gaussian45_filter_ok_sell = bool(_g45_close < _g45_line)
            else:
                gaussian45_filter_ok_buy = False
                gaussian45_filter_ok_sell = False
                if cfg.DEBUG_MODE:
                    logger_pair.debug(
                        f"[{pair_name}] 45m Gaussian common filter blocked "
                        f"(45m line/close not ready at i15={i15})"
                    )
        else:
            # Filter disabled → do not constrain
            gaussian45_filter_ok_buy = True
            gaussian45_filter_ok_sell = True

        buy_trend_common = (
            base_buy_trend
            and volatility_filter_ok and effective_cpr_ok
            and trend_gate_ok_buy
            and bool(ichimoku_filter_ok_buy)
            and bool(gaussian45_filter_ok_buy)
        )
        sell_trend_common = (
            base_sell_trend
            and volatility_filter_ok and effective_cpr_ok
            and trend_gate_ok_sell
            and bool(ichimoku_filter_ok_sell)
            and bool(gaussian45_filter_ok_sell)
        )
        buy_common  = buy_trend_common and is_valid_for_buy
        sell_common = sell_trend_common and is_valid_for_sell
        buy_trend_common_relaxed = (
            base_buy_trend
            and effective_cpr_ok
            and trend_gate_ok_buy
            and bool(ichimoku_filter_ok_buy)
            and bool(gaussian45_filter_ok_buy)
        )
        sell_trend_common_relaxed = (
            base_sell_trend
            and effective_cpr_ok
            and trend_gate_ok_sell
            and bool(ichimoku_filter_ok_sell)
            and bool(gaussian45_filter_ok_sell)
        )
        LEGACY_COMMON_SNAPSHOT[pair_name] = {
            "i15": int(i15), "ts": int(ts_curr),
            "buy_relaxed": bool(buy_trend_common_relaxed),
            "sell_relaxed": bool(sell_trend_common_relaxed),
            "buy_wick_ratio": float(buy_wick_ratio), "sell_wick_ratio": float(sell_wick_ratio),
            "base_buy_trend": bool(base_buy_trend), "base_sell_trend": bool(base_sell_trend),
            "trend_gate_ok_buy": bool(trend_gate_ok_buy), "trend_gate_ok_sell": bool(trend_gate_ok_sell),
            "ichimoku_ok_buy": bool(ichimoku_filter_ok_buy), "ichimoku_ok_sell": bool(ichimoku_filter_ok_sell),
            "gaussian45_ok_buy": bool(gaussian45_filter_ok_buy), "gaussian45_ok_sell": bool(gaussian45_filter_ok_sell),
            "cpr_ok": bool(effective_cpr_ok),
            # (Cirrus, Dynamic Flow, Gaussian, RMA) votes per side, for the Elliott alert's cloud line
            "clouds_buy": (cirrus_ok_buy, dynamic_flow_ok_buy, gaussian_gate_ok_buy, rma_cloud_ok_buy),
            "clouds_sell": (cirrus_ok_sell, dynamic_flow_ok_sell, gaussian_gate_ok_sell, rma_cloud_ok_sell),
        }
        early_trend_buy = early_trend_sell = False

        if cfg.EARLY_REVERSAL_MODE != "off":
            _mem = int(cfg.EARLY_REVERSAL_TREND_MEMORY_BARS)
            # Cheap pre-checks first. The trigger candle of a confirmed pullback closes green (buy) / red
            # (sell), so the two sides can never both be true. If the OPPOSITE relaxed trend is fully on
            # right now the trend has flipped, which is not a pullback, so the memory is void.
            early_trend_buy = bool(is_green) and not sell_trend_common_relaxed and (
                bool(buy_trend_common_relaxed) or _relaxed_trend_memory(
                    gate_indicators, data_15m, data_5m, i15, True, _mem))
            early_trend_sell = bool(is_red) and not buy_trend_common_relaxed and (
                bool(sell_trend_common_relaxed) or _relaxed_trend_memory(
                    gate_indicators, data_15m, data_5m, i15, False, _mem))
            # Drift guard: the helper is a looser copy of the live gate, so live relaxed True must
            # imply helper True. A violation means the live gate changed and the helper is stale.
            for _dg_flag, _dg_buy in ((buy_trend_common_relaxed, True), (sell_trend_common_relaxed, False)):
                if _dg_flag and not _relaxed_trend_memory(
                        gate_indicators, data_15m, data_5m, i15, _dg_buy, 1):
                    logger_pair.warning(
                        f"[{pair_name}] early-reversal helper out of sync with the live relaxed "
                        f"{'buy' if _dg_buy else 'sell'} gate (helper stale or 5m partner missing)")
        pbt_trigger_buy = pbt_trigger_sell = pbt_confirm_buy = pbt_confirm_sell = None
        if (cfg.ENABLE_PULLBACK_CONFIRM_ALERT or cfg.PBT_SEND_TRIGGER) and atr_short_arr is not None:
            try:
                _pbt_mem = int(cfg.EARLY_REVERSAL_TREND_MEMORY_BARS)

                def _pbt_rev(_k: int) -> Tuple[bool, bool]:
                    _b, _s, _n, _l = detect_reversal_candle_pattern_with_context(data_15m, int(_k))
                    return bool(_b), bool(_s)

                for _pbt_buy in (True, False):
                    _opp_now = sell_trend_common_relaxed if _pbt_buy else buy_trend_common_relaxed
                    _own_now = buy_trend_common_relaxed if _pbt_buy else sell_trend_common_relaxed

                    def _pbt_trend(_k: int, _b: bool = _pbt_buy, _opp: bool = bool(_opp_now), _own: bool = bool(_own_now)) -> bool:
                        if int(_k) == i15:
                            return bool(not _opp and (_own or _relaxed_trend_memory(
                                gate_indicators, data_15m, data_5m, i15, _b, _pbt_mem)))
                        return bool(_relaxed_trend_memory(gate_indicators, data_15m, data_5m, int(_k), _b, _pbt_mem))

                    _fresh, _conf = _pullback_trigger_scan(
                        data_15m.open, data_15m.high, data_15m.low, data_15m.close, data_15m.ts,
                        atr_short_arr, i15, _pbt_buy, cfg, _pbt_trend, _pbt_rev,
                        want_fresh=bool(cfg.PBT_SEND_TRIGGER))
                    if _pbt_buy:
                        pbt_trigger_buy, pbt_confirm_buy = _fresh, _conf
                    else:
                        pbt_trigger_sell, pbt_confirm_sell = _fresh, _conf
            except Exception as _pbt_err:
                logger_pair.warning(f"[{pair_name}] pullback trigger scan failed: {_pbt_err}", exc_info=cfg.DEBUG_MODE)
                pbt_trigger_buy = pbt_trigger_sell = pbt_confirm_buy = pbt_confirm_sell = None
        _pbt_any = bool(pbt_trigger_buy or pbt_trigger_sell or pbt_confirm_buy or pbt_confirm_sell)
        # Turn candle for the reversal heads-up. Computed before the early exit below, because the
        # trend gate has usually NOT agreed yet on such a candle; a turn keeps the pair in the
        # evaluation (nothing else changes: with the gate closed no alert can fire from it).
        rev_turn_buy = rev_turn_sell = None
        if cfg.REVERSAL_TRIGGER_MODE != "off" and atr_short_arr is not None:
            try:
                def _rt_rev(_k: int) -> Tuple[bool, bool]:
                    _b, _s, _n, _l = detect_reversal_candle_pattern_with_context(data_15m, int(_k))
                    return bool(_b), bool(_s)

                rev_turn_buy = _reversal_trigger_at(
                    data_15m.open, data_15m.high, data_15m.low, data_15m.close, data_15m.ts,
                    atr_short_arr, i15, True, cfg, _rt_rev)
                rev_turn_sell = _reversal_trigger_at(
                    data_15m.open, data_15m.high, data_15m.low, data_15m.close, data_15m.ts,
                    atr_short_arr, i15, False, cfg, _rt_rev)
            except Exception as _rt_err:
                logger_pair.warning(f"[{pair_name}] reversal turn scan failed: {_rt_err}", exc_info=cfg.DEBUG_MODE)
                rev_turn_buy = rev_turn_sell = None
        _rt_any = bool(rev_turn_buy or rev_turn_sell)
        reversal_candidate = _pbt_any or _rt_any or (
            (cfg.ENABLE_STRONG_REVERSAL_ALERT or cfg.ENABLE_OB_GATE or cfg.ENABLE_CHOCH_ALERT
             or cfg.ENABLE_DYNAMIC_FLOW_CROSS_ALERT or cfg.ENABLE_FIB_REVERSAL_ALERT
             or cfg.ENABLE_MOMENTUM_CROSS_ALERT or cfg.ENABLE_GAUSSIAN_CROSS_ALERT
             or cfg.ENABLE_CIRRUS_CROSS_ALERT
             or cfg.ENABLE_HIDDEN_DIV_ALERT
             or cfg.ENABLE_TRENDLINE_ALERTS)
            and (buy_trend_common_relaxed or sell_trend_common_relaxed or early_trend_buy or early_trend_sell)
        )
        if not buy_common and not sell_common and not reversal_candidate:
            await _blanket_reset_pair(sdb, pair_name, logger_pair)
            reasons = []
            if not base_buy_trend and not base_sell_trend:
                reasons.append("base_trend=False")
            if not confirmation_buy and not confirmation_sell:
                reasons.append("cloud_align=False")
            if cfg.ENABLE_ICHIMOKU_COMMON_FILTER and cfg.ICHIMOKU_CLOUD_ENABLED:
                if not ichimoku_filter_ok_buy and not ichimoku_filter_ok_sell:
                    reasons.append(
                        f"ichimoku_filter=False "
                        f"(close={close_curr:.4f} upper={ichimoku_cloud_upper[i15]:.4f} "
                        f"lower={ichimoku_cloud_lower[i15]:.4f} "
                        f"green={ichimoku_future_green} red={ichimoku_future_red})"
                    )
            if cfg.ENABLE_GAUSSIAN_45M_COMMON_FILTER:
                if not gaussian45_filter_ok_buy and not gaussian45_filter_ok_sell:
                    reasons.append("gaussian45_filter=False")
            if not volatility_filter_ok:
                reasons.append(
                    f"market_filter=False (adx={adx_val:.1f}, "
                    f"rvol_static={rvol_bypass_ok}, rvol_adaptive={adaptive_rvol_check})"
                )
            if not effective_cpr_ok:
                reasons.append("cpr=False")
            if not trend_gate_ok_buy and not trend_gate_ok_sell:
                reasons.append("trend_gate=False")
            logger_pair.debug(
                f"😒 {pair_name} | Gate blocked | "
                f"Suppression: {', '.join(reasons)}"
            )
            return pair_name, {
                "state": "NO_SIGNAL",
                "ts": int(time.time()),
                # Directional facts the macro-context builder needs when this pair
                # is the macro reference (BTC) and its gate exits early.
                "macro_ref": {
                    "confirmation_buy": bool(confirmation_buy),
                    "confirmation_sell": bool(confirmation_sell),
                    "adx_ok": bool(adx_ok),
                    "close": float(close_curr),
                    "open": float(open_curr),
                },
                "summary": {
                    "alerts": 0,
                    "future_cloud": "green" if cloud_up else "red" if cloud_down else "neutral",
                    "hist_rma": 0.0,
                    "suppression": f"Gate blocked: {', '.join(reasons)}"
                }
            }
        oi_funding_ok_buy = oi_funding_ok_sell = None
        oi_funding_reason = None
        if cfg.ENABLE_OI_FUNDING_FILTER and cfg.ENABLE_CONFLUENCE_GATE and pair_oi is not None:
            buy_reason = _oi_funding_gate_reason(
                pair_oi.get("oi_now"), pair_oi.get("oi_history", []),
                pair_oi.get("funding"), pair_oi.get("funding_history", []), is_buy=True,
                oi_usd_now=pair_oi.get("oi_usd_now"),
                price_now=pair_oi.get("price_now"), price_history=pair_oi.get("price_history", []),
            )
            sell_reason = _oi_funding_gate_reason(
                pair_oi.get("oi_now"), pair_oi.get("oi_history", []),
                pair_oi.get("funding"), pair_oi.get("funding_history", []), is_buy=False,
                oi_usd_now=pair_oi.get("oi_usd_now"),
                price_now=pair_oi.get("price_now"), price_history=pair_oi.get("price_history", []),
            )
            oi_funding_ok_buy = buy_reason is None
            oi_funding_ok_sell = sell_reason is None
            oi_funding_reason = buy_reason or sell_reason

        ob_gate_ok_buy = ob_gate_ok_sell = None
        ob_gate_reason = None
        if cfg.ENABLE_OB_GATE:
            ob_gate_ok_buy, ob_gate_ok_sell, ob_gate_reason = await asyncio.to_thread(
                _order_block_gate_reason,
                data_15m.open, data_15m.high, data_15m.low, data_15m.close,
                atr_short_arr, i15, cfg,
            )
            if ob_gate_reason:
                logger_pair.debug(f"[{pair_name}] OB gate: {ob_gate_reason}")

        equilibrium_curr = equilibrium_prev = None
        if cfg.ENABLE_EQUILIBRIUM_CROSS:
            _smc_eq = calculate_smc_equilibrium(
                data_15m.high, data_15m.low, cfg.OB_LOOKBACK_CANDLES
            )
            equilibrium_curr = float(_smc_eq[i15])
            equilibrium_prev = float(_smc_eq[i15 - 1])
        choch_gate_ok_buy = choch_gate_ok_sell = None
        choch_reason = None
        choch_fvg_buy = choch_fvg_sell = False
        choch_poi_tap_buy = choch_poi_tap_sell = False
        if cfg.ENABLE_CHOCH_ALERT:
            (choch_gate_ok_buy, choch_gate_ok_sell, choch_reason, choch_fvg_buy, choch_fvg_sell,
             choch_poi_tap_buy, choch_poi_tap_sell) = await asyncio.to_thread(
                _choch_gate_reason,
                data_15m.open, data_15m.high, data_15m.low, data_15m.close, data_15m.ts,
                atr_short_arr, i15, cfg,
            )
            if choch_reason:
                logger_pair.debug(f"[{pair_name}] CHoCH gate: {choch_reason}")

        tl_events: Optional[Dict[str, bool]] = None
        tl_reasons: Optional[Dict[str, str]] = None
        if cfg.ENABLE_TRENDLINE_ALERTS and atr_short_arr is not None:
            try:
                tl_events, tl_reasons = await asyncio.to_thread(
                    _trendline_events,
                    data_15m.open, data_15m.high, data_15m.low, data_15m.close, data_15m.ts,
                    atr_short_arr, i15, cfg,
                )
            except Exception as _tl_err:
                logger_pair.warning(f"[{pair_name}] trendline evaluation failed: {_tl_err}", exc_info=cfg.DEBUG_MODE)
                tl_events, tl_reasons = None, None

        return GateResult(
            pair_name=pair_name, i15=i15, i5=i5, ts_curr=ts_curr, reference_time=reference_time,
            candle_info=candle_info, o=o, h=h, l=l, c=c,
            open_curr=open_curr, high_curr=high_curr, low_curr=low_curr, close_curr=close_curr,
            close_prev=close_prev, close_5m_val=close_5m_val,
            close_prev_cross=close_prev_for_cross, close_curr_cross=close_curr_for_cross,
            is_green=is_green, is_red=is_red,
            is_valid_for_buy=is_valid_for_buy, is_valid_for_sell=is_valid_for_sell,
            candle_index=i15, min_wick_ratio=Constants.MIN_WICK_RATIO,
            buy_wick_ratio=buy_wick_ratio, sell_wick_ratio=sell_wick_ratio,
            gate_indicators=gate_indicators,
            base_buy_trend=base_buy_trend, base_sell_trend=base_sell_trend,
            rma50_15_val=rma50_15_val, rma200_5_val=rma200_5_val,
            cloud_up=cloud_up, cloud_down=cloud_down,
            cloud_upper_val=cloud_upper_val, cloud_lower_val=cloud_lower_val,
            cloud_upper_prev=cloud_upper_prev, cloud_lower_prev=cloud_lower_prev,
            ichimoku_filter_ok_buy=ichimoku_filter_ok_buy,
            ichimoku_filter_ok_sell=ichimoku_filter_ok_sell,
            ichimoku_future_green=ichimoku_future_green,
            ichimoku_future_red=ichimoku_future_red,
            gaussian_gate_ok_buy=gaussian_gate_ok_buy, gaussian_gate_ok_sell=gaussian_gate_ok_sell,
            confirmation_buy=confirmation_buy, confirmation_sell=confirmation_sell,
            cloud_group_ok_buy=cloud_group_ok_buy, cloud_group_ok_sell=cloud_group_ok_sell,
            tk_conversion_curr=tk_conversion_curr, tk_conversion_prev=tk_conversion_prev,
            tk_base_curr=tk_base_curr, tk_base_prev=tk_base_prev,
            momentum_osc_curr=momentum_osc_curr,
            momentum_osc_ok_buy=momentum_osc_ok_buy, momentum_osc_ok_sell=momentum_osc_ok_sell,
            oscillator_group_ok_buy=oscillator_group_ok_buy, oscillator_group_ok_sell=oscillator_group_ok_sell,
            ppo_gate_arr=ppo_gate_arr, ppo_gate_signal_arr=ppo_gate_signal_arr,
            ppo_gate_curr=ppo_gate_curr, ppo_gate_prev=ppo_gate_prev,
            ppo_gate_sig_curr=ppo_gate_sig_curr, ppo_gate_sig_prev=ppo_gate_sig_prev,
            ppo_gate_ok_buy=ppo_gate_ok_buy, ppo_gate_ok_sell=ppo_gate_ok_sell,
            rsi_guard_smooth_curr=rsi_guard_smooth_curr, rsi_guard_ema_curr=rsi_guard_ema_curr,
            rsi_guard_ok_buy=rsi_guard_ok_buy, rsi_guard_ok_sell=rsi_guard_ok_sell,
            rma_cloud_fast_curr=rma_cloud_fast_5m_val, rma_cloud_slow_curr=rma_cloud_slow_5m_val,
            rma_cloud_ok_buy=rma_cloud_ok_buy, rma_cloud_ok_sell=rma_cloud_ok_sell,
            dynamic_flow_ok_buy=dynamic_flow_ok_buy, dynamic_flow_ok_sell=dynamic_flow_ok_sell,
            cirrus_ok_buy=cirrus_ok_buy, cirrus_ok_sell=cirrus_ok_sell,
            trend_gate_ok_buy=trend_gate_ok_buy, trend_gate_ok_sell=trend_gate_ok_sell,
            adx_val=adx_val, adx_adaptive_threshold=adx_adaptive_threshold, adx_ok=adx_ok,
            rvol_bypass_ok=rvol_bypass_ok, rvol_ok=rvol_ok, adaptive_rvol_check=adaptive_rvol_check,
            momentum_count=momentum_count, volatility_filter_ok=volatility_filter_ok,
            adx_pctl=adx_pctl, adx_strength_ok=adx_strength_ok,
            atr_pctl=atr_pctl, atr_pctl_ok=atr_pctl_ok,
            volume_pctl=volume_pctl, volume_pctl_ok=volume_pctl_ok,
            cpr_ok=cpr_ok, nr_cpr=nr_cpr, effective_cpr_ok=effective_cpr_ok,
            cpr_min_pct_move=cpr_min_pct_move, move_from_prev_close_ok=move_from_prev_close_ok,
            buy_common=buy_common, sell_common=sell_common,
            buy_trend_common=buy_trend_common, sell_trend_common=sell_trend_common,
            buy_trend_common_relaxed=buy_trend_common_relaxed, sell_trend_common_relaxed=sell_trend_common_relaxed,
            data_15m=data_15m, close_prev_invalid=close_prev_invalid,
            early_trend_buy=early_trend_buy, early_trend_sell=early_trend_sell,
            pbt_trigger_buy=pbt_trigger_buy, pbt_trigger_sell=pbt_trigger_sell,
            pbt_confirm_buy=pbt_confirm_buy, pbt_confirm_sell=pbt_confirm_sell,
            rev_turn_buy=rev_turn_buy, rev_turn_sell=rev_turn_sell,
            oi_funding_ok_buy=oi_funding_ok_buy, oi_funding_ok_sell=oi_funding_ok_sell,
            oi_funding_reason=oi_funding_reason,
            ob_gate_ok_buy=ob_gate_ok_buy, ob_gate_ok_sell=ob_gate_ok_sell,
            ob_gate_reason=ob_gate_reason,
            equilibrium_curr=equilibrium_curr, equilibrium_prev=equilibrium_prev,
            choch_gate_ok_buy=choch_gate_ok_buy, choch_gate_ok_sell=choch_gate_ok_sell,
            choch_reason=choch_reason,
            choch_fvg_buy=choch_fvg_buy, choch_fvg_sell=choch_fvg_sell,
            choch_poi_tap_buy=choch_poi_tap_buy, choch_poi_tap_sell=choch_poi_tap_sell,
            atr_short_arr=atr_short_arr,
            tl_events=tl_events, tl_reasons=tl_reasons,
            dynamic_flow_cross_up=dynamic_flow_cross_up, dynamic_flow_cross_down=dynamic_flow_cross_down,
            momentum_cross_up=momentum_cross_up, momentum_cross_down=momentum_cross_down,
            gaussian_cross_up=gaussian_cross_up, gaussian_cross_down=gaussian_cross_down,
            cirrus_cross_up=cirrus_cross_up, cirrus_cross_down=cirrus_cross_down,
            ppo_gate_momentum_ok_buy=ppo_gate_momentum_ok_buy,
            ppo_gate_momentum_ok_sell=ppo_gate_momentum_ok_sell,
            rsi_guard_momentum_ok_buy=rsi_guard_momentum_ok_buy,
            rsi_guard_momentum_ok_sell=rsi_guard_momentum_ok_sell,
            rma_cloud_momentum_ok_buy=rma_cloud_momentum_ok_buy,
            rma_cloud_momentum_ok_sell=rma_cloud_momentum_ok_sell,
            vwap_momentum_ok_buy=vwap_momentum_ok_buy,
            vwap_momentum_ok_sell=vwap_momentum_ok_sell,
        )
    except asyncio.CancelledError:
        logger_pair.warning(f"Evaluation cancelled for {pair_name}")
        raise
    except RuntimeError as e:
        logger_pair.critical(f"🚨 INVARIANT VIOLATION in {pair_name}: {e}")
        return pair_name, {
            "state": "INVARIANT_VIOLATION",
            "ts": int(time.time()),
            "summary": {
                "alerts": 0,
                "future_cloud": "neutral",
                "hist_rma": 0.0,
                "error": str(e)
            }
        }
    except Exception as e:
        logger_pair.exception(
            f"❌ Error in _eval_gate for {pair_name}: {e} | Correlation: {correlation_id}"
        )
        return None







