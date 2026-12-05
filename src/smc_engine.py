"""smc_engine — independent Smart-Money-Concepts event engine (pure Python / NumPy).

No Telegram, Redis, config, Numba or bot imports: numpy arrays in, plain dataclasses
out (same isolation as elliott_wave.py). The caller (smc_alerts.py) supplies the
already-audited LuxAlgo primitives as plain data:

    structure events   calculate_smc_structure()      BOS / CHoCH, internal + swing
    trailing extremes  SmcStructure.trailing_*        equilibrium = avg(top, bottom)
    order-block zones  calculate_pine_order_blocks()  unmitigated zones (+ break_bar)
    pattern tags       detect_reversal_candle_pattern (optional callback)
    RSI series         calculate_rsi_core()                   (RSI divergence families only)
    closed-zone view   calculate_pine_order_blocks(Close)     (breaker / mitigation retests only)

Families: order block, equilibrium cross, CHoCH (internal / swing / immediate / + FVG), liquidity
sweep, standalone reversal candle, RSI divergence (early + confirmed), standalone FVG (created /
rejected), BOS, breaker and mitigation retests, POI tap and SMT divergence (the last two are
shadow-only and never deliverable).

The engine never reads past the last CLOSED candle `end`, never uses a pivot before
its confirmation bar, and is a pure function of its inputs: the same candles give
the same signals on every run, so a restart, a Cloudflare retry or a bounded
back-fill can never produce a different answer. "Fire once" is therefore decided by
the first qualifying bar of a replayed sequence, and the caller only has to remember
which event identities it already delivered.

Event != entry. A CHoCH event signal fires on the break candle; the CHoCH + FVG
rejection is a SEPARATE signal that fires later (or never). Indicators (PPO, RSI,
trend clouds, ...) are not inputs here at all.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "TIER_RANK", "SmcParams", "Quality", "SmcSignal", "SmcInputs",
    "candle_quality", "integrity_ok", "contiguous_start", "evaluate",
    "ob_signals", "eq_signals", "choch_signals", "sweep_signals", "reversal_signals",
    "div_signals", "fvg_signals", "bos_signals", "breaker_signals", "poi_signals",
    "SmtSeries", "smt_signals", "KEY_FAMILY",
]

TIER_RANK: Dict[str, int] = {"none": 0, "basic": 1, "moderate": 2, "strong": 3}
INTERVAL_SEC = 900

# alert key -> engine family token (the token SMC_ENABLE_<FAMILY> / SMC_DELIVER_<FAMILY> use)
KEY_FAMILY: Dict[str, str] = {
    "smc_ob_reversal_buy": "ob", "smc_ob_reversal_sell": "ob",
    "smc_eq_cross_buy": "eq", "smc_eq_cross_sell": "eq",
    "smc_choch_internal_buy": "choch_internal", "smc_choch_internal_sell": "choch_internal",
    "smc_choch_swing_buy": "choch_swing", "smc_choch_swing_sell": "choch_swing",
    "smc_choch_fvg_reject_buy": "choch_fvg", "smc_choch_fvg_reject_sell": "choch_fvg",
    "smc_choch_immediate_reversal_buy": "choch_immediate",
    "smc_choch_immediate_reversal_sell": "choch_immediate",
    "smc_liq_sweep_buy": "sweep", "smc_liq_sweep_sell": "sweep",
    "smc_reversal_candle_buy": "reversal", "smc_reversal_candle_sell": "reversal",
    "smc_div_rsi_bull": "div_rsi", "smc_div_rsi_bear": "div_rsi",
    "smc_div_rsi_strong_bull": "div_rsi_strong", "smc_div_rsi_strong_bear": "div_rsi_strong",
    "smc_fvg_create_bull": "fvg_create", "smc_fvg_create_bear": "fvg_create",
    "smc_fvg_reject_bull": "fvg_reject", "smc_fvg_reject_bear": "fvg_reject",
    "smc_bos_buy": "bos", "smc_bos_sell": "bos",
    "smc_breaker_retest_buy": "breaker", "smc_breaker_retest_sell": "breaker",
    "smc_mitigation_retest_buy": "mitigation", "smc_mitigation_retest_sell": "mitigation",
    "smc_poi_tap_buy": "poi_tap", "smc_poi_tap_sell": "poi_tap",
    "smc_smt_div_bull": "smt", "smc_smt_div_bear": "smt",
}

# priority classes: lower = more important when a cap forces a choice
PRIO_ACTIONABLE = 0
PRIO_EVENT = 1
PRIO_INFO = 2


@dataclass(frozen=True)
class SmcParams:
    # ── candle quality (starting hypotheses, not optimised values) ──
    min_reject_wick_pct: float = 0.15
    min_body_pct: float = 0.20
    max_opposite_wick_pct: float = 0.55
    strong_body_pct: float = 0.50
    strong_close_loc: float = 0.70
    min_body_atr: float = 0.50
    strong_body_atr: float = 1.0
    pin_reject_pct: float = 0.60
    # ── per-family minimum quality ──
    ob_min_quality: str = "basic"
    eq_min_quality: str = "basic"
    choch_fvg_min_quality: str = "moderate"
    choch_immediate_min_quality: str = "moderate"
    sweep_min_quality: str = "moderate"
    reversal_min_quality: str = "moderate"
    div_confirm_min_quality: str = "moderate"
    fvg_reject_min_quality: str = "moderate"
    breaker_min_quality: str = "moderate"
    mitigation_min_quality: str = "moderate"
    # ── families switched on ──
    enable_ob: bool = True
    enable_eq: bool = True
    enable_choch_internal: bool = True
    enable_choch_swing: bool = True
    enable_choch_fvg: bool = True
    enable_choch_immediate: bool = True
    enable_sweep: bool = True
    enable_reversal: bool = True
    enable_div_rsi: bool = True
    enable_div_rsi_strong: bool = True
    enable_fvg_create: bool = True
    enable_fvg_reject: bool = True
    enable_bos: bool = True
    enable_breaker: bool = True
    enable_mitigation: bool = True
    enable_poi_tap: bool = False         # research only (shadow, never delivered)
    enable_smt: bool = False             # research only (needs two pairs; shadow, never delivered)
    # ── order block ──
    ob_touch_window: int = 8
    ob_max_age: int = 200
    ob_max_distance_atr: float = 1.0
    ob_subsequent_deliver: bool = False
    # ── equilibrium ──
    eq_min_separation_pct: float = 0.0
    eq_range_mode: str = "swing"          # "swing" (LuxAlgo trailing) | "rolling"
    eq_lookback: int = 50                 # rolling mode only
    # ── structure ──
    internal_pivot_len: int = 5
    swing_pivot_len: int = 50
    displacement_atr: float = 0.8
    # ── CHoCH -> FVG ──
    fvg_min_atr: float = 0.25
    fvg_assoc_window: int = 3
    choch_fvg_max_age: int = 8
    fvg_invalidate_on: str = "far_edge"   # "far_edge" | "ce"
    # ── liquidity sweep / standalone reversal candle ──
    eq_level_tol_atr: float = 0.05        # two pivot levels within this many ATR are "equal"
    sweep_pivot_len: int = 5
    sweep_lookback: int = 60              # a level older than this many bars is no longer liquidity
    reversal_prior_bars: int = 3
    reversal_prior_move_atr: float = 1.0  # opposing move required before a standalone reversal candle
    # ── RSI divergence ──
    div_pivot_len: int = 4
    div_min_sep: int = 5
    div_max_sep: int = 60
    div_confirm_window: int = 5
    div_min_rsi_diff: float = 1.0
    # ── standalone FVG ──
    fvg_ttl_bars: int = 50
    fvg_touch_window: int = 8
    # ── breaker / mitigation ──
    breaker_max_age: int = 50
    breaker_sweep_window: int = 30
    zone_stride: int = 8
    # ── SMT (two-pair divergence) ──
    smt_pivot_len: int = 4
    smt_history: int = 400
    # ── cadence ──
    backfill: int = 1


@dataclass
class Quality:
    tier: str = "none"
    rank: int = 0
    tags: List[str] = field(default_factory=list)
    metrics: Dict[str, float] = field(default_factory=dict)
    reason: str = ""


@dataclass
class SmcSignal:
    key: str
    family: str
    direction: str                 # "buy" | "sell"
    bar: int                       # confirmation candle (window index)
    ts: int                        # confirmation candle open time
    price: float                   # close of the confirmation candle
    tier: str                      # candle-quality tier ("none" for pure events)
    event_bar: int                 # structural event candle (touch / cross / CHoCH)
    event_ts: int
    candles_elapsed: int
    late: bool
    event_id: str                  # deterministic identity (dedup); the caller adds the pair
    setup_id: str                  # cluster id shared by the stages of one structure
    scope: str = ""                # "internal" | "swing" | ""
    touch: str = ""                # "first" | "subsequent" | ""
    level: Optional[float] = None  # broken structural level / equilibrium
    zone: Optional[Tuple[float, float]] = None    # OB bottom, top
    fvg: Optional[Tuple[float, float]] = None     # FVG bottom, top
    tags: Dict[str, Any] = field(default_factory=dict)
    reason: str = ""
    priority: int = PRIO_ACTIONABLE
    deliverable: bool = True       # False = shadow only (e.g. a subsequent touch)


@dataclass
class SmcInputs:
    ts: np.ndarray
    o: np.ndarray
    h: np.ndarray
    l: np.ndarray
    c: np.ndarray
    atr: np.ndarray                          # ATR for body/ATR and FVG size
    events: Sequence[Any]                    # SmcEvent-like: bar, tag, bias, internal, level, pivot_bar
    trailing_top: Optional[np.ndarray] = None
    trailing_bottom: Optional[np.ndarray] = None
    zones_fn: Optional[Callable[[int], Sequence[Any]]] = None   # zones alive BEFORE bar j
    pattern_fn: Optional[Callable[[int], Tuple[bool, bool, str]]] = None
    rsi: Optional[np.ndarray] = None         # RSI series (RSI divergence families only)
    zones_close_fn: Optional[Callable[[int], Sequence[Any]]] = None   # alive zones, Close mitigation


# ═════════════════════════ data hygiene ═════════════════════════
def integrity_ok(o: float, h: float, l: float, c: float, v: float) -> Tuple[bool, str]:
    """OHLCV sanity for the signal candle (same rules as the legacy hard-reject, minus
    every shape / wick rule)."""
    vals = (o, h, l, c)
    if any(not math.isfinite(x) for x in vals) or not math.isfinite(v):
        return False, "nan_or_inf"
    if any(x <= 0 for x in vals):
        return False, "non_positive_price"
    if not (l <= o <= h and l <= c <= h):
        return False, "ohlc_relationship"
    if v <= 0:
        return False, "zero_volume"
    if h - l < 1e-12:
        return False, "zero_range"
    return True, ""


def contiguous_start(ts: np.ndarray, end: int, max_bars: int,
                     interval: int = INTERVAL_SEC) -> int:
    """Smallest index s (>= end-max_bars+1) such that ts[s..end] is gap-free and strictly
    increasing at `interval`. A missing candle makes structure before it unreliable, so
    the window simply starts after the most recent gap."""
    lo = max(0, end - max_bars + 1)
    s = end
    while s > lo and int(ts[s]) - int(ts[s - 1]) == interval:
        s -= 1
    return s


# ═════════════════════════ candle quality ═════════════════════════
def _valid(x: float) -> bool:
    return x is not None and math.isfinite(x)


def candle_quality(o: float, h: float, l: float, c: float,
                   prev: Optional[Tuple[float, float, float, float]],
                   atr: float, is_buy: bool, p: SmcParams,
                   pattern_name: str = "", pattern_dir_ok: bool = False) -> Quality:
    """smc_candle_quality(): none | basic | moderate | strong plus pattern tags.

    BUY needs a green close, SELL a red close (colour is part of every entry-style
    alert). `prev` = (o, h, l, c) of the previous candle, used for engulfing.
    `pattern_name` / `pattern_dir_ok` carry a detect_reversal_candle_pattern() hit that
    already points in this direction. Never raises."""
    q = Quality()
    rng = h - l
    if not all(_valid(x) for x in (o, h, l, c)) or rng <= 0:
        q.reason = "invalid_candle"
        return q
    body = abs(c - o)
    upper = h - max(o, c)
    lower = min(o, c) - l
    rej = lower if is_buy else upper
    opp = upper if is_buy else lower
    body_pct, rej_pct, opp_pct = body / rng, rej / rng, opp / rng
    close_loc = (c - l) / rng if is_buy else (h - c) / rng
    body_atr = body / atr if _valid(atr) and atr > 0 else float("nan")
    q.metrics = {
        "body_pct": round(body_pct, 4), "rej_wick_pct": round(rej_pct, 4),
        "opp_wick_pct": round(opp_pct, 4), "close_loc": round(close_loc, 4),
        "body_atr": round(body_atr, 4) if _valid(body_atr) else float("nan"),
    }

    directional = (c > o) if is_buy else (c < o)
    if not directional:
        q.reason = "wrong_colour"
        return q

    engulf = False
    if prev is not None and all(_valid(x) for x in prev):
        po, _ph, _pl, pc = prev
        if is_buy:
            engulf = (pc < po and c >= po and o <= pc and (c > po or o < pc))
        else:
            engulf = (pc > po and c <= po and o >= pc and (c < po or o > pc))
    pin = rej_pct >= p.pin_reject_pct and opp_pct <= 0.25
    pat = bool(pattern_name) and pattern_dir_ok

    if engulf:
        q.tags.append("engulfing")
    if pin:
        q.tags.append("pin_bar")
    if pat:
        q.tags.append(pattern_name)

    if body_pct < p.min_body_pct and not engulf:
        q.reason = "body_too_small"
        return q
    if opp_pct > p.max_opposite_wick_pct:
        q.reason = "opposite_wick_too_long"
        return q

    q.tier, q.rank = "basic", 1
    atr_ok = (not _valid(body_atr)) or body_atr >= p.min_body_atr
    rejection = rej_pct >= p.min_reject_wick_pct
    if rejection:
        q.tags.append("rejection_wick")
    if (engulf or pin or pat or rejection) and atr_ok:
        q.tier, q.rank = "moderate", 2

    near_end = close_loc >= p.strong_close_loc
    strong_geom = body_pct >= p.strong_body_pct and near_end and (rejection or engulf or pat)
    big_body = _valid(body_atr) and body_atr >= p.strong_body_atr and near_end
    if big_body:
        q.tags.append("big_body")
    if strong_geom or big_body:
        q.tier, q.rank = "strong", 3
    q.reason = q.tier
    return q


def _quality_at(inp: SmcInputs, j: int, is_buy: bool, p: SmcParams,
                _cache: Dict[Tuple[int, bool], Quality]) -> Quality:
    k = (j, is_buy)
    got = _cache.get(k)
    if got is not None:
        return got
    prev = None
    if j >= 1:
        prev = (float(inp.o[j - 1]), float(inp.h[j - 1]), float(inp.l[j - 1]), float(inp.c[j - 1]))
    name, ok = "", False
    if inp.pattern_fn is not None:
        try:
            bull, bear, nm = inp.pattern_fn(j)
            name = nm or ""
            ok = bool(bull) if is_buy else bool(bear)
        except Exception:
            name, ok = "", False
    atr = float(inp.atr[j]) if j < len(inp.atr) else float("nan")
    q = candle_quality(float(inp.o[j]), float(inp.h[j]), float(inp.l[j]), float(inp.c[j]),
                       prev, atr, is_buy, p, name, ok)
    _cache[k] = q
    return q


_TIER_LABEL = {"basic": "Basic", "moderate": "Moderate", "strong": "Strong"}


def _side(is_buy: bool) -> str:
    return "buy" if is_buy else "sell"


def _min_rank(name: str) -> int:
    return TIER_RANK.get(str(name).lower(), 1)


def _window_bars(end: int, p: SmcParams) -> range:
    return range(max(1, end - max(0, int(p.backfill))), end + 1)


# ═════════════════════════ order-block reversal ═════════════════════════
def _zone_break(z: Any) -> int:
    """Bar whose close created the zone (older OrderBlock without break_bar: best causal guess)."""
    brk = int(getattr(z, "break_bar", -1))
    return brk if brk >= 0 else int(z.index) + 1


def _zone_tag(inp: SmcInputs, z: Any, brk: int) -> str:
    scope = "internal" if bool(getattr(z, "is_internal", False)) else "swing"
    return (f"{'i' if scope == 'internal' else 's'}{int(inp.ts[int(z.index)])}-"
            f"{int(inp.ts[brk]) if brk < len(inp.ts) else brk}")


def _ob_signal_for_zone(inp: SmcInputs, p: SmcParams, z: Any, j: int,
                        qcache: Dict[Tuple[int, bool], Quality], *,
                        stem: str = "smc_ob_reversal", family: str = "ob", setup_stem: str = "ob",
                        min_quality: Optional[str] = None, max_age: Optional[int] = None,
                        noun: Optional[str] = None,
                        extra_tags: Optional[Dict[str, Any]] = None) -> Optional[SmcSignal]:
    """Replays zone z over bars after its break and returns a signal only when bar j is
    the FIRST qualifying rejection candle of a touch run. Causal: bars <= j only.

    The keyword arguments let the breaker / mitigation families reuse this exact replay on a
    polarity-flipped zone; their defaults reproduce the order-block reversal signal."""
    is_buy = bool(z.is_demand)
    top, bottom = float(z.top), float(z.bottom)
    brk = _zone_break(z)
    start = brk + 1
    age_limit = int(p.ob_max_age if max_age is None else max_age)
    if start > j or j - brk > age_limit:
        return None
    h, l, c = inp.h, inp.l, inp.c
    W = max(0, int(p.ob_touch_window))
    need = _min_rank(p.ob_min_quality if min_quality is None else min_quality)

    run_starts: List[int] = []
    prev_touched = False
    for i in range(start, j + 1):
        touched = bool(l[i] <= top and h[i] >= bottom)
        if touched and not prev_touched:
            run_starts.append(i)
        prev_touched = touched

    consumed: set = set()
    for run_no, t0 in enumerate(run_starts):
        fire: Optional[int] = None
        for r in range(t0, min(t0 + W, j) + 1):
            beyond = (c[r] < bottom) if is_buy else (c[r] > top)
            if beyond:
                break                      # closed through the far edge: sequence is dead
            if r in consumed:
                continue
            # a genuine revisit: the rejection candle must still be at the zone, not
            # a candle that already left it (ATR NaN during warm-up skips the guard)
            atr_r = float(inp.atr[r]) if r < len(inp.atr) else float("nan")
            if _valid(atr_r) and atr_r > 0:
                reach = p.ob_max_distance_atr * atr_r
                if is_buy and l[r] > top + reach:
                    continue
                if (not is_buy) and h[r] < bottom - reach:
                    continue
            q = _quality_at(inp, r, is_buy, p, qcache)
            if q.rank >= need and q.rank > 0:
                fire = r
                break
        if fire is None:
            continue
        consumed.add(fire)
        if fire != j:
            continue
        q = _quality_at(inp, j, is_buy, p, qcache)
        scope = "internal" if bool(getattr(z, "is_internal", False)) else "swing"
        first = run_no == 0
        zone_tag = _zone_tag(inp, z, brk)
        setup_id = f"{setup_stem}:{_side(is_buy)}:{zone_tag}"
        swept = bool(l[j] < bottom) if is_buy else bool(h[j] > top)
        tags: Dict[str, Any] = {
            "ob_index_ts": int(inp.ts[int(z.index)]), "ob_break_ts": int(inp.ts[brk]) if brk < len(inp.ts) else None,
            "touch_no": run_no + 1, "touch_bar_ts": int(inp.ts[t0]),
            "zone_age_bars": j - brk, "swept_zone": swept,
            "candle_tags": list(q.tags), "candle_metrics": dict(q.metrics),
        }
        if extra_tags:
            tags.update(extra_tags)
        eqv = _eq_at(inp, p, j)
        if eqv is not None:
            mid = (top + bottom) / 2.0
            tags["pd_location"] = "discount" if mid < eqv else "premium"
        kind = "Demand" if is_buy else "Supply"
        what = noun or f"{kind} OB"
        key = f"{stem}_{_side(is_buy)}"
        return SmcSignal(
            key=key, family=family, direction=_side(is_buy),
            bar=j, ts=int(inp.ts[j]), price=float(c[j]), tier=q.tier,
            event_bar=t0, event_ts=int(inp.ts[t0]), candles_elapsed=j - t0, late=False,
            event_id=f"{key}|{setup_id}|run{run_no + 1}",
            setup_id=setup_id, scope=scope, touch="first" if first else "subsequent",
            level=None, zone=(bottom, top), tags=tags,
            reason=f"{scope.capitalize()} {what} {bottom:.6g}-{top:.6g} "
                   f"{'first' if first else 'subsequent'} touch, {q.tier} {'bullish' if is_buy else 'bearish'} rejection",
            priority=PRIO_ACTIONABLE, deliverable=bool(first or p.ob_subsequent_deliver),
        )
    return None


def ob_signals(inp: SmcInputs, p: SmcParams, end: int,
               qcache: Optional[Dict[Tuple[int, bool], Quality]] = None) -> List[SmcSignal]:
    out: List[SmcSignal] = []
    if inp.zones_fn is None:
        return out
    qcache = qcache if qcache is not None else {}
    for j in _window_bars(end, p):
        try:
            zones = list(inp.zones_fn(j))
        except Exception:
            continue
        for z in zones:
            s = _ob_signal_for_zone(inp, p, z, j, qcache)
            if s is not None:
                out.append(s)
    return out


# ═════════════════════════ equilibrium cross ═════════════════════════
def _eq_at(inp: SmcInputs, p: SmcParams, j: int) -> Optional[float]:
    """Equilibrium at bar j. swing: avg(trailing top, trailing bottom), the live
    calculate_smc_equilibrium(); rolling: midpoint of the high/low range of the
    `eq_lookback` candles BEFORE j (calculate_ob_equilibrium())."""
    if p.eq_range_mode == "rolling":
        lb = int(p.eq_lookback)
        if j < lb:
            return None
        hi = float(np.max(inp.h[j - lb:j]))
        lo = float(np.min(inp.l[j - lb:j]))
        return (hi + lo) / 2.0
    if inp.trailing_top is None or inp.trailing_bottom is None or j >= len(inp.trailing_top):
        return None
    t, b = float(inp.trailing_top[j]), float(inp.trailing_bottom[j])
    if not (math.isfinite(t) and math.isfinite(b)):
        return None
    return (t + b) / 2.0


def eq_signals(inp: SmcInputs, p: SmcParams, end: int,
               qcache: Optional[Dict[Tuple[int, bool], Quality]] = None) -> List[SmcSignal]:
    out: List[SmcSignal] = []
    qcache = qcache if qcache is not None else {}
    need = _min_rank(p.eq_min_quality)
    for j in _window_bars(end, p):
        e1, e0 = _eq_at(inp, p, j), _eq_at(inp, p, j - 1)
        if e1 is None or e0 is None or e1 <= 0:
            continue
        cc, cp = float(inp.c[j]), float(inp.c[j - 1])
        for is_buy in (True, False):
            crossed = (cp <= e0 and cc > e1) if is_buy else (cp >= e0 and cc < e1)
            if not crossed:
                continue
            sep_pct = abs(cc - e1) / e1 * 100.0
            if sep_pct < float(p.eq_min_separation_pct):
                continue
            q = _quality_at(inp, j, is_buy, p, qcache)
            if q.rank < need or q.rank == 0:
                continue
            sid = f"eq:{_side(is_buy)}:{int(inp.ts[j])}"
            out.append(SmcSignal(
                key=f"smc_eq_cross_{_side(is_buy)}", family="eq", direction=_side(is_buy),
                bar=j, ts=int(inp.ts[j]), price=cc, tier=q.tier,
                event_bar=j, event_ts=int(inp.ts[j]), candles_elapsed=0, late=False,
                event_id=f"smc_eq_cross_{_side(is_buy)}|{sid}", setup_id=sid,
                level=float(e1),
                tags={"range_mode": p.eq_range_mode, "separation_pct": round(sep_pct, 4),
                      "prev_close": cp, "candle_tags": list(q.tags), "candle_metrics": dict(q.metrics)},
                reason=f"Close {cc:.6g} crossed {'above' if is_buy else 'below'} equilibrium {e1:.6g} "
                       f"({p.eq_range_mode} range), {q.tier} candle",
                priority=PRIO_EVENT, deliverable=True,
            ))
    return out


# ═════════════════════════ CHoCH, immediate reversal, CHoCH -> FVG ═════════════════════════
def _fvg_at(inp: SmcInputs, p: SmcParams, k: int, bullish: bool) -> Optional[Tuple[float, float]]:
    """3-candle imbalance completing at bar k: (bottom, top) or None.
    bullish: low[k] > high[k-2]; bearish: high[k] < low[k-2]. Gap >= fvg_min_atr * ATR."""
    if k < 2:
        return None
    if bullish:
        bottom, top = float(inp.h[k - 2]), float(inp.l[k])
    else:
        bottom, top = float(inp.h[k]), float(inp.l[k - 2])
    if not (math.isfinite(bottom) and math.isfinite(top)) or top <= bottom:
        return None
    atr = float(inp.atr[k]) if k < len(inp.atr) else float("nan")
    if _valid(atr) and atr > 0 and (top - bottom) < p.fvg_min_atr * atr:
        return None
    return bottom, top


def _choch_fvg_signal(inp: SmcInputs, p: SmcParams, ev: Any, end: int, window: range,
                      qcache: Dict[Tuple[int, bool], Quality]) -> Optional[SmcSignal]:
    """Sequential state machine for one CHoCH, replayed causally to `end`:
         CHoCH confirmed -> associate FVG created at/after the CHoCH candle ->
         price returns into it -> green/red candle with >= moderate rejection.
    Returns the signal only if its confirmation bar is inside `window`."""
    is_buy = int(ev.bias) == 1
    b = int(ev.bar)
    level = float(ev.level)
    scope = "internal" if bool(ev.internal) else "swing"
    h, l, c = inp.h, inp.l, inp.c
    need = _min_rank(p.choch_fvg_min_quality)

    fvg: Optional[Tuple[float, float]] = None
    k_fvg = -1
    for k in range(max(b, 2), min(b + int(p.fvg_assoc_window), end) + 1):
        g = _fvg_at(inp, p, k, is_buy)
        if g is not None:
            fvg, k_fvg = g, k
            break
    if fvg is None:
        return None
    bottom, top = fvg
    ce = (bottom + top) / 2.0

    touch_bar = -1
    ce_touched = False
    deep_fill = False
    last = min(end, b + int(p.choch_fvg_max_age))
    for j in range(k_fvg + 1, last + 1):
        # setup cancelled: structure lost, or the FVG is violated by a CLOSE through it
        if is_buy:
            if c[j] < level:
                return None
            far = bottom if p.fvg_invalidate_on == "far_edge" else ce
            if c[j] < far:
                return None
            touched = bool(l[j] <= top)
            if touched:
                if touch_bar < 0:
                    touch_bar = j
                ce_touched = ce_touched or bool(l[j] <= ce)
                deep_fill = deep_fill or bool(l[j] <= bottom)
        else:
            if c[j] > level:
                return None
            far = top if p.fvg_invalidate_on == "far_edge" else ce
            if c[j] > far:
                return None
            touched = bool(h[j] >= bottom)
            if touched:
                if touch_bar < 0:
                    touch_bar = j
                ce_touched = ce_touched or bool(h[j] >= ce)
                deep_fill = deep_fill or bool(h[j] >= top)
        if touch_bar < 0:
            continue
        q = _quality_at(inp, j, is_buy, p, qcache)
        if q.rank >= need and q.rank > 0:
            if j not in window:
                return None                # fired on an earlier bar: not this run's event
            sid = f"choch:{scope}:{_side(is_buy)}:{int(inp.ts[b])}"
            return SmcSignal(
                key=f"smc_choch_fvg_reject_{_side(is_buy)}", family="choch_fvg",
                direction=_side(is_buy), bar=j, ts=int(inp.ts[j]), price=float(c[j]),
                tier=q.tier, event_bar=b, event_ts=int(inp.ts[b]), candles_elapsed=j - b,
                late=False, event_id=f"smc_choch_fvg_reject_{_side(is_buy)}|{sid}",
                setup_id=sid, scope=scope, touch="first", level=level, fvg=(bottom, top),
                tags={"fvg_created_ts": int(inp.ts[k_fvg]), "fvg_ce": round(ce, 8),
                      "first_touch_ts": int(inp.ts[touch_bar]), "ce_touched": ce_touched,
                      "deep_fill": deep_fill, "choch_ts": int(inp.ts[b]),
                      "setup_age_bars": j - b, "invalidate_on": p.fvg_invalidate_on,
                      "candle_tags": list(q.tags), "candle_metrics": dict(q.metrics)},
                reason=f"{scope.capitalize()} {'bullish' if is_buy else 'bearish'} CHoCH @ {level:.6g}, "
                       f"then FVG {bottom:.6g}-{top:.6g} rejected ({q.tier}) {j - b} candle(s) later",
                priority=PRIO_ACTIONABLE, deliverable=True,
            )
    return None


def choch_signals(inp: SmcInputs, p: SmcParams, end: int,
                  qcache: Optional[Dict[Tuple[int, bool], Quality]] = None) -> List[SmcSignal]:
    out: List[SmcSignal] = []
    qcache = qcache if qcache is not None else {}
    window = _window_bars(end, p)
    horizon = int(p.choch_fvg_max_age) + int(p.fvg_assoc_window) + int(p.backfill) + 1
    imm_need = _min_rank(p.choch_immediate_min_quality)
    for ev in inp.events:
        if str(ev.tag) != "CHoCH":
            continue
        scope = "internal" if bool(ev.internal) else "swing"
        if scope == "internal" and not (p.enable_choch_internal or p.enable_choch_fvg or p.enable_choch_immediate):
            continue
        if scope == "swing" and not (p.enable_choch_swing or p.enable_choch_fvg or p.enable_choch_immediate):
            continue
        b = int(ev.bar)
        if b > end or end - b > horizon:
            continue
        is_buy = int(ev.bias) == 1
        side = _side(is_buy)
        level = float(ev.level)
        sid = f"choch:{scope}:{side}:{int(inp.ts[b])}"
        pivot_len = int(p.internal_pivot_len if scope == "internal" else p.swing_pivot_len)

        if b in window and ((scope == "internal" and p.enable_choch_internal)
                            or (scope == "swing" and p.enable_choch_swing)):
            br = float(inp.c[b])
            body = abs(br - float(inp.o[b]))
            atr = float(inp.atr[b]) if b < len(inp.atr) else float("nan")
            displaced = _valid(atr) and atr > 0 and body >= p.displacement_atr * atr
            colour = "green" if inp.c[b] > inp.o[b] else "red" if inp.c[b] < inp.o[b] else "doji"
            out.append(SmcSignal(
                key=f"smc_choch_{scope}_{side}", family=f"choch_{scope}", direction=side,
                bar=b, ts=int(inp.ts[b]), price=br, tier="none",
                event_bar=b, event_ts=int(inp.ts[b]), candles_elapsed=0, late=False,
                event_id=f"smc_choch_{scope}_{side}|{sid}", setup_id=sid, scope=scope,
                level=level,
                tags={"pivot_bar_ts": int(inp.ts[int(ev.pivot_bar)]),
                      "pivot_age_bars": b - int(ev.pivot_bar),
                      "pivot_confirm_delay_bars": pivot_len,
                      "break_mode": "close", "displacement": bool(displaced),
                      "break_strength": "displacement" if displaced else "weak_break",
                      "candle_colour": colour},
                reason=f"{scope.capitalize()} {'bullish' if is_buy else 'bearish'} CHoCH: close {br:.6g} "
                       f"broke {level:.6g} ({'displacement' if displaced else 'weak break'})",
                priority=PRIO_EVENT, deliverable=True,
            ))

        if b in window and p.enable_choch_immediate:
            q = _quality_at(inp, b, is_buy, p, qcache)
            if q.rank >= imm_need and q.rank > 0:
                out.append(SmcSignal(
                    key=f"smc_choch_immediate_reversal_{side}", family="choch_immediate",
                    direction=side, bar=b, ts=int(inp.ts[b]), price=float(inp.c[b]),
                    tier=q.tier, event_bar=b, event_ts=int(inp.ts[b]), candles_elapsed=0,
                    late=False, event_id=f"smc_choch_immediate_reversal_{side}|{sid}",
                    setup_id=sid, scope=scope, touch="first", level=level,
                    tags={"candle_tags": list(q.tags), "candle_metrics": dict(q.metrics),
                          "choch_ts": int(inp.ts[b])},
                    reason=f"{scope.capitalize()} {'bullish' if is_buy else 'bearish'} CHoCH candle itself "
                           f"closed with {q.tier} rejection",
                    priority=PRIO_ACTIONABLE, deliverable=True,
                ))

        if p.enable_choch_fvg:
            s = _choch_fvg_signal(inp, p, ev, end, window, qcache)
            if s is not None:
                out.append(s)
    return out


# ═════════════════════════ causal pivots and liquidity sweeps ═════════════════════════
def _pivots(arr: np.ndarray, length: int, lo: int, hi: int, is_low: bool) -> List[int]:
    """Confirmed pivot bars `pb` with lo <= pb and pb + length <= hi, ascending.

    A pivot low needs arr[pb] <= every one of the `length` bars before it and < every one of
    the `length` bars after it (a pivot high is the mirror), so it is only knowable at bar
    pb + length. Nothing after `hi` is read: the list is causal."""
    L = max(1, int(length))
    out: List[int] = []
    for pb in range(max(int(lo), L), int(hi) - L + 1):
        v = float(arr[pb])
        if not math.isfinite(v):
            continue
        left = arr[pb - L: pb]
        right = arr[pb + 1: pb + L + 1]
        if is_low:
            if v <= float(np.min(left)) and v < float(np.min(right)):
                out.append(pb)
        else:
            if v >= float(np.max(left)) and v > float(np.max(right)):
                out.append(pb)
    return out


def _pivot_pack(inp: SmcInputs, p: SmcParams, end: int) -> Dict[bool, List[int]]:
    """Sweep levels, computed once per evaluation: True = pivot lows (a buy-side sweep takes
    one), False = pivot highs. A pivot is only used from the bar AFTER its confirmation, so
    one list serves every replayed bar j <= end."""
    L = int(p.sweep_pivot_len)
    span = (int(p.breaker_max_age) + int(p.breaker_sweep_window) + int(p.sweep_lookback)
            + L + int(p.backfill) + 6)
    lo = max(0, end - span)
    return {True: _pivots(inp.l, L, lo, end - 1, True), False: _pivots(inp.h, L, lo, end - 1, False)}


def _sweep_at(inp: SmcInputs, p: SmcParams, j: int, is_buy: bool,
              piv: List[int]) -> Optional[Dict[str, Any]]:
    """Liquidity taken by candle j: a confirmed, still untaken pivot level pierced by the wick
    and reclaimed by the CLOSE of the same candle. A close beyond the level is a breakout
    (BOS / failed-CHoCH territory), never a sweep. Uses bars <= j only."""
    L = int(p.sweep_pivot_len)
    ext = inp.l if is_buy else inp.h
    c = inp.c
    levels: List[Tuple[float, int]] = []
    for pb in piv:
        if pb + L > j - 1 or pb < j - int(p.sweep_lookback):
            continue
        lvl = float(ext[pb])
        seg = ext[pb + 1: j]
        if len(seg) and ((float(np.min(seg)) < lvl) if is_buy else (float(np.max(seg)) > lvl)):
            continue                                   # already taken by an earlier candle
        levels.append((lvl, pb))
    if is_buy:
        swept = [(v, b) for v, b in levels if float(inp.l[j]) < v and float(c[j]) > v]
    else:
        swept = [(v, b) for v, b in levels if float(inp.h[j]) > v and float(c[j]) < v]
    if not swept:
        return None
    lvl, pb = max(swept) if is_buy else min(swept)     # the level reached first
    atr = float(inp.atr[j]) if j < len(inp.atr) else float("nan")
    tol = float(p.eq_level_tol_atr) * atr if _valid(atr) and atr > 0 else 0.0
    equal = sum(1 for v, _b in levels if abs(v - lvl) <= tol)      # includes the level itself
    depth = (lvl - float(inp.l[j])) if is_buy else (float(inp.h[j]) - lvl)
    return {"level": lvl, "pivot_bar": pb, "n_swept": len(swept), "equal_count": equal,
            "depth_atr": (depth / atr) if _valid(atr) and atr > 0 else None}


def sweep_signals(inp: SmcInputs, p: SmcParams, end: int,
                  qcache: Dict[Tuple[int, bool], Quality],
                  pivs: Dict[bool, List[int]]) -> List[SmcSignal]:
    out: List[SmcSignal] = []
    need = _min_rank(p.sweep_min_quality)
    for j in _window_bars(end, p):
        for is_buy in (True, False):
            got = _sweep_at(inp, p, j, is_buy, pivs[is_buy])
            if got is None:
                continue
            q = _quality_at(inp, j, is_buy, p, qcache)
            if q.rank < need or q.rank == 0:
                continue
            side = _side(is_buy)
            pb = int(got["pivot_bar"])
            sid = f"sweep:{side}:{int(inp.ts[pb])}:{int(inp.ts[j])}"
            lvl = float(got["level"])
            out.append(SmcSignal(
                key=f"smc_liq_sweep_{side}", family="sweep", direction=side,
                bar=j, ts=int(inp.ts[j]), price=float(inp.c[j]), tier=q.tier,
                event_bar=j, event_ts=int(inp.ts[j]), candles_elapsed=0, late=False,
                event_id=f"smc_liq_sweep_{side}|{sid}", setup_id=sid, level=lvl,
                tags={"swept_level": lvl, "level_pivot_ts": int(inp.ts[pb]),
                      "level_age_bars": j - pb, "sweep_depth_atr": got["depth_atr"],
                      "levels_swept": int(got["n_swept"]), "equal_level": bool(got["equal_count"] >= 2),
                      "equal_count": int(got["equal_count"]),
                      "candle_tags": list(q.tags), "candle_metrics": dict(q.metrics)},
                reason=f"{'Bullish' if is_buy else 'Bearish'} liquidity sweep: "
                       f"{'low' if is_buy else 'high'} {(inp.l[j] if is_buy else inp.h[j]):.6g} took {lvl:.6g} "
                       f"and closed back {'above' if is_buy else 'below'} it ({q.tier} rejection)",
                priority=PRIO_ACTIONABLE, deliverable=True,
            ))
    return out


# ═════════════════════════ standalone reversal candle ═════════════════════════
_NOT_A_PATTERN = {"rejection_wick", "big_body"}


def reversal_signals(inp: SmcInputs, p: SmcParams, end: int,
                     qcache: Dict[Tuple[int, bool], Quality]) -> List[SmcSignal]:
    """A >= moderate candle that carries a named pattern (engulfing, pin bar or a
    detect_reversal_candle_pattern hit) after an opposing move of at least
    reversal_prior_move_atr x ATR over the previous reversal_prior_bars candles. No trend,
    zone or structure condition: this is the candle-only family."""
    out: List[SmcSignal] = []
    need = _min_rank(p.reversal_min_quality)
    pb = int(p.reversal_prior_bars)
    thr = float(p.reversal_prior_move_atr)
    for j in _window_bars(end, p):
        for is_buy in (True, False):
            q = _quality_at(inp, j, is_buy, p, qcache)
            if q.rank < need or q.rank == 0:
                continue
            pats = [t for t in q.tags if t not in _NOT_A_PATTERN]
            if not pats:
                continue
            move_atr: Optional[float] = None
            if thr > 0:
                if j - 1 - pb < 0:
                    continue
                a = float(inp.atr[j - 1]) if j - 1 < len(inp.atr) else float("nan")
                if not (_valid(a) and a > 0):
                    continue
                move = (float(inp.c[j - 1 - pb]) - float(inp.c[j - 1])) if is_buy \
                    else (float(inp.c[j - 1]) - float(inp.c[j - 1 - pb]))
                move_atr = move / a
                if move_atr < thr:
                    continue
            side = _side(is_buy)
            sid = f"rev:{side}:{int(inp.ts[j])}"
            out.append(SmcSignal(
                key=f"smc_reversal_candle_{side}", family="reversal", direction=side,
                bar=j, ts=int(inp.ts[j]), price=float(inp.c[j]), tier=q.tier,
                event_bar=j, event_ts=int(inp.ts[j]), candles_elapsed=0, late=False,
                event_id=f"smc_reversal_candle_{side}|{sid}", setup_id=sid,
                tags={"patterns": pats, "prior_move_atr": None if move_atr is None else round(move_atr, 4),
                      "prior_bars": pb, "candle_tags": list(q.tags), "candle_metrics": dict(q.metrics)},
                reason=f"{q.tier.capitalize()} {'bullish' if is_buy else 'bearish'} reversal candle "
                       f"({', '.join(pats)})"
                       + ("" if move_atr is None else f" after a {move_atr:.2f} ATR opposing move"),
                priority=PRIO_ACTIONABLE, deliverable=True,
            ))
    return out


# ═════════════════════════ RSI divergence (early + confirmed) ═════════════════════════
def div_signals(inp: SmcInputs, p: SmcParams, end: int,
                qcache: Dict[Tuple[int, bool], Quality]) -> List[SmcSignal]:
    """Regular divergence between two CONSECUTIVE confirmed price pivots.
    bullish: price lower low + RSI higher low; bearish: price higher high + RSI lower high.

    Early  (smc_div_rsi_*)         on the pivot-confirmation candle, the earliest bar at which the
                                   second pivot objectively exists. Event-style: no candle rule.
    Confirmed (smc_div_rsi_strong_*) the first >= div_confirm_min_quality directional candle within
                                   div_confirm_window candles after that; a close beyond the second
                                   pivot first cancels it."""
    out: List[SmcSignal] = []
    rsi = inp.rsi
    if rsi is None or len(rsi) != len(inp.c):
        return out
    L = int(p.div_pivot_len)
    W = int(p.div_confirm_window)
    horizon = int(p.div_max_sep) + L + W + int(p.backfill) + 2
    lo = max(0, end - horizon)
    need = _min_rank(p.div_confirm_min_quality)
    window = _window_bars(end, p)
    c = inp.c
    for is_buy in (True, False):
        arr = inp.l if is_buy else inp.h
        piv = _pivots(arr, L, lo, end, is_buy)
        side = _side(is_buy)
        word = "bull" if is_buy else "bear"
        for a, b in zip(piv[:-1], piv[1:]):
            sep = b - a
            if sep < int(p.div_min_sep) or sep > int(p.div_max_sep):
                continue
            ra, rb = float(rsi[a]), float(rsi[b])
            if not (math.isfinite(ra) and math.isfinite(rb)):
                continue
            md = float(p.div_min_rsi_diff)
            if is_buy:
                ok = float(arr[b]) < float(arr[a]) and rb > ra + md
            else:
                ok = float(arr[b]) > float(arr[a]) and rb < ra - md
            if not ok:
                continue
            cb = b + L
            sid = f"div:{side}:{int(inp.ts[a])}:{int(inp.ts[b])}"
            base_tags = {"pivot1_ts": int(inp.ts[a]), "pivot2_ts": int(inp.ts[b]),
                         "pivot_sep_bars": sep, "price1": float(arr[a]), "price2": float(arr[b]),
                         "rsi1": round(ra, 3), "rsi2": round(rb, 3), "pivot_confirm_delay_bars": L}
            if cb in window and p.enable_div_rsi:
                out.append(SmcSignal(
                    key=f"smc_div_rsi_{word}", family="div_rsi", direction=side,
                    bar=cb, ts=int(inp.ts[cb]), price=float(c[cb]), tier="none",
                    event_bar=b, event_ts=int(inp.ts[b]), candles_elapsed=cb - b, late=False,
                    event_id=f"smc_div_rsi_{word}|{sid}", setup_id=sid, level=float(arr[b]),
                    tags=dict(base_tags),
                    reason=f"{'Bullish' if is_buy else 'Bearish'} RSI divergence: price {'lower low' if is_buy else 'higher high'} "
                           f"{float(arr[b]):.6g} vs {float(arr[a]):.6g}, RSI {rb:.1f} vs {ra:.1f} "
                           f"(pivot confirmed {L} candles after the extreme)",
                    priority=PRIO_EVENT, deliverable=True,
                ))
            if not p.enable_div_rsi_strong:
                continue
            for r in range(cb + 1, min(cb + W, end) + 1):
                if (float(c[r]) < float(arr[b])) if is_buy else (float(c[r]) > float(arr[b])):
                    break                              # closed beyond the divergence extreme: failed
                q = _quality_at(inp, r, is_buy, p, qcache)
                if q.rank >= need and q.rank > 0:
                    if r in window:
                        out.append(SmcSignal(
                            key=f"smc_div_rsi_strong_{word}", family="div_rsi_strong", direction=side,
                            bar=r, ts=int(inp.ts[r]), price=float(c[r]), tier=q.tier,
                            event_bar=b, event_ts=int(inp.ts[b]), candles_elapsed=r - b, late=False,
                            event_id=f"smc_div_rsi_strong_{word}|{sid}", setup_id=sid,
                            level=float(arr[b]),
                            tags={**base_tags, "confirm_delay_bars": r - cb,
                                  "early_ts": int(inp.ts[cb]),
                                  "candle_tags": list(q.tags), "candle_metrics": dict(q.metrics)},
                            reason=f"{'Bullish' if is_buy else 'Bearish'} RSI divergence confirmed by a {q.tier} "
                                   f"candle {r - cb} candle(s) after the early signal",
                            priority=PRIO_ACTIONABLE, deliverable=True,
                        ))
                    break
    return out


# ═════════════════════════ standalone FVG: created / rejected ═════════════════════════
def _fvg_reject_for(inp: SmcInputs, p: SmcParams, k: int, bullish: bool, end: int,
                    window: range, qcache: Dict[Tuple[int, bool], Quality]) -> Optional[SmcSignal]:
    """One FVG created at bar k, replayed causally to `end`: price must first touch it within
    fvg_ttl_bars, then a directional candle with >= fvg_reject_min_quality must close within
    fvg_touch_window candles of that first touch. A body close through the far edge (or the
    CE, per fvg_invalidate_on) marks the gap inverted and cancels the setup (the IFVG case)."""
    g = _fvg_at(inp, p, k, bullish)
    if g is None:
        return None
    bottom, top = g
    ce = (bottom + top) / 2.0
    is_buy = bullish
    h, l, c = inp.h, inp.l, inp.c
    need = _min_rank(p.fvg_reject_min_quality)
    ttl, W = int(p.fvg_ttl_bars), int(p.fvg_touch_window)
    touch = -1
    ce_touched = False
    deep_fill = False
    for j in range(k + 1, min(end, k + ttl + W) + 1):
        if touch < 0 and j - k > ttl:
            return None                                # never revisited in time
        if is_buy:
            far = bottom if p.fvg_invalidate_on == "far_edge" else ce
            if c[j] < far:
                return None
            touched = bool(l[j] <= top)
            if touched:
                if touch < 0:
                    touch = j
                ce_touched = ce_touched or bool(l[j] <= ce)
                deep_fill = deep_fill or bool(l[j] <= bottom)
        else:
            far = top if p.fvg_invalidate_on == "far_edge" else ce
            if c[j] > far:
                return None
            touched = bool(h[j] >= bottom)
            if touched:
                if touch < 0:
                    touch = j
                ce_touched = ce_touched or bool(h[j] >= ce)
                deep_fill = deep_fill or bool(h[j] >= top)
        if touch < 0:
            continue
        if j - touch > W:
            return None                                # touch-then-reject window expired
        q = _quality_at(inp, j, is_buy, p, qcache)
        if q.rank >= need and q.rank > 0:
            if j not in window:
                return None                            # fired on an earlier bar: not this run's event
            side = _side(is_buy)
            word = "bull" if is_buy else "bear"
            sid = f"fvg:{side}:{int(inp.ts[k])}"
            atr = float(inp.atr[k]) if k < len(inp.atr) else float("nan")
            return SmcSignal(
                key=f"smc_fvg_reject_{word}", family="fvg_reject", direction=side,
                bar=j, ts=int(inp.ts[j]), price=float(c[j]), tier=q.tier,
                event_bar=k, event_ts=int(inp.ts[k]), candles_elapsed=j - k, late=False,
                event_id=f"smc_fvg_reject_{word}|{sid}", setup_id=sid, touch="first",
                fvg=(bottom, top),
                tags={"fvg_created_ts": int(inp.ts[k]), "fvg_ce": round(ce, 8),
                      "first_touch_ts": int(inp.ts[touch]), "ce_touched": ce_touched,
                      "deep_fill": deep_fill, "fvg_age_bars": j - k,
                      "fvg_size_atr": round((top - bottom) / atr, 4) if _valid(atr) and atr > 0 else None,
                      "invalidate_on": p.fvg_invalidate_on,
                      "candle_tags": list(q.tags), "candle_metrics": dict(q.metrics)},
                reason=f"{'Bullish' if is_buy else 'Bearish'} FVG {bottom:.6g}-{top:.6g} created {j - k} candle(s) ago "
                       f"rejected on its first touch ({q.tier})",
                priority=PRIO_ACTIONABLE, deliverable=True,
            )
    return None


def fvg_signals(inp: SmcInputs, p: SmcParams, end: int,
                qcache: Dict[Tuple[int, bool], Quality]) -> List[SmcSignal]:
    out: List[SmcSignal] = []
    window = _window_bars(end, p)
    if p.enable_fvg_create:
        for k in window:
            for bullish in (True, False):
                g = _fvg_at(inp, p, k, bullish)
                if g is None:
                    continue
                bottom, top = g
                side = _side(bullish)
                word = "bull" if bullish else "bear"
                sid = f"fvg:{side}:{int(inp.ts[k])}"
                atr = float(inp.atr[k]) if k < len(inp.atr) else float("nan")
                out.append(SmcSignal(
                    key=f"smc_fvg_create_{word}", family="fvg_create", direction=side,
                    bar=k, ts=int(inp.ts[k]), price=float(inp.c[k]), tier="none",
                    event_bar=k, event_ts=int(inp.ts[k]), candles_elapsed=0, late=False,
                    event_id=f"smc_fvg_create_{word}|{sid}", setup_id=sid, fvg=(bottom, top),
                    tags={"fvg_ce": round((bottom + top) / 2.0, 8),
                          "fvg_size_atr": round((top - bottom) / atr, 4) if _valid(atr) and atr > 0 else None},
                    reason=f"{'Bullish' if bullish else 'Bearish'} FVG {bottom:.6g}-{top:.6g} created (information)",
                    priority=PRIO_INFO, deliverable=True,
                ))
    if p.enable_fvg_reject:
        horizon = int(p.fvg_ttl_bars) + int(p.fvg_touch_window) + int(p.backfill) + 2
        for k in range(max(2, end - horizon), end + 1):
            for bullish in (True, False):
                s = _fvg_reject_for(inp, p, k, bullish, end, window, qcache)
                if s is not None:
                    out.append(s)
    return out


# ═════════════════════════ BOS (information) ═════════════════════════
def bos_signals(inp: SmcInputs, p: SmcParams, end: int) -> List[SmcSignal]:
    out: List[SmcSignal] = []
    window = _window_bars(end, p)
    for ev in inp.events:
        if str(ev.tag) != "BOS":
            continue
        b = int(ev.bar)
        if b not in window:
            continue
        scope = "internal" if bool(ev.internal) else "swing"
        is_buy = int(ev.bias) == 1
        side = _side(is_buy)
        sid = f"bos:{scope}:{side}:{int(inp.ts[b])}"
        colour = "green" if inp.c[b] > inp.o[b] else "red" if inp.c[b] < inp.o[b] else "doji"
        out.append(SmcSignal(
            key=f"smc_bos_{side}", family="bos", direction=side,
            bar=b, ts=int(inp.ts[b]), price=float(inp.c[b]), tier="none",
            event_bar=b, event_ts=int(inp.ts[b]), candles_elapsed=0, late=False,
            event_id=f"smc_bos_{side}|{sid}", setup_id=sid, scope=scope, level=float(ev.level),
            tags={"pivot_bar_ts": int(inp.ts[int(ev.pivot_bar)]),
                  "pivot_age_bars": b - int(ev.pivot_bar), "candle_colour": colour},
            reason=f"{scope.capitalize()} {'bullish' if is_buy else 'bearish'} BOS: close "
                   f"{float(inp.c[b]):.6g} broke {float(ev.level):.6g} in the trend direction",
            priority=PRIO_INFO, deliverable=True,
        ))
    return out


# ═════════════════════════ breaker / mitigation retest ═════════════════════════
@dataclass
class _FlippedZone:
    """An order block whose polarity has flipped; carries the attributes the OB replay reads."""
    index: int
    top: float
    bottom: float
    is_demand: bool
    is_internal: bool
    break_bar: int


def _zone_snapshots(inp: SmcInputs, p: SmcParams, end: int) -> List[Any]:
    """Union of the order blocks that were alive (Close mitigation) at the start of the
    horizon, at every structure-event bar, every `zone_stride` bars and at `end`. A zone is
    removed the moment a candle closes through it, so these snapshots are how a zone that
    FAILED inside the horizon is still found. Deterministic: the snapshot bars depend only on
    `end` and the event list."""
    j0 = max(1, end - (int(p.breaker_max_age) + int(p.backfill) + 2))
    stride = max(1, int(p.zone_stride))
    cps = {j0, end}
    cps.update(range(j0, end + 1, stride))
    for ev in inp.events:
        b = int(ev.bar) + 1
        if j0 < b <= end:
            cps.add(b)
    zones: Dict[Tuple[int, bool, float, float], Any] = {}
    fn = inp.zones_close_fn
    if fn is None:
        return []
    for j in sorted(cps):
        try:
            for z in fn(j):
                k = (int(z.index), bool(z.is_demand), round(float(z.top), 10), round(float(z.bottom), 10))
                zones.setdefault(k, z)
        except Exception:
            continue
    return list(zones.values())


def _failure_bar(inp: SmcInputs, z: Any, end: int) -> Optional[int]:
    """First bar after the zone was created whose CLOSE is beyond its far edge (a retest needs
    at least one later bar, so only bars < end count)."""
    top, bottom = float(z.top), float(z.bottom)
    c = inp.c
    for i in range(_zone_break(z) + 1, end):
        if (float(c[i]) < bottom) if bool(z.is_demand) else (float(c[i]) > top):
            return i
    return None


def breaker_signals(inp: SmcInputs, p: SmcParams, end: int,
                    qcache: Dict[Tuple[int, bool], Quality],
                    pivs: Dict[bool, List[int]]) -> List[SmcSignal]:
    """Retest of an order block that failed, with the zone's polarity flipped.

      breaker block     the zone failed BY DISPLACEMENT (body >= displacement_atr x ATR) after the
                        opposite-side liquidity had been swept shortly before the failure.
      mitigation block  the zone failed WITHOUT any liquidity sweep before the failure.
      (swept liquidity but no displacement matches neither definition: skipped)

    A supply zone that fails upward becomes a BUY zone, a demand zone that fails downward a SELL
    zone. The retest itself is the order-block replay (first touch, rejection candle, touch window)
    run on the flipped zone."""
    out: List[SmcSignal] = []
    if inp.zones_close_fn is None:
        return out
    window = _window_bars(end, p)
    max_age = int(p.breaker_max_age)
    for z in _zone_snapshots(inp, p, end):
        f = _failure_bar(inp, z, end)
        if f is None or end - f > max_age + int(p.backfill) + 1:
            continue
        atr_f = float(inp.atr[f]) if f < len(inp.atr) else float("nan")
        body_f = abs(float(inp.c[f]) - float(inp.o[f]))
        disp = (body_f / atr_f) if _valid(atr_f) and atr_f > 0 else None
        displaced = disp is not None and disp >= float(p.displacement_atr)
        flip_buy = not bool(z.is_demand)
        swept: Optional[Dict[str, Any]] = None
        for s in range(max(int(z.index) + 1, f - int(p.breaker_sweep_window)), f):
            swept = _sweep_at(inp, p, s, flip_buy, pivs[flip_buy])
            if swept is not None:
                break
        if swept is not None and displaced:
            kind = "breaker"
        elif swept is None:
            kind = "mitigation"
        else:
            continue
        if (kind == "breaker" and not p.enable_breaker) or (kind == "mitigation" and not p.enable_mitigation):
            continue
        fz = _FlippedZone(index=int(z.index), top=float(z.top), bottom=float(z.bottom),
                          is_demand=flip_buy, is_internal=bool(getattr(z, "is_internal", False)),
                          break_bar=f)
        extra = {"flipped_from": "demand" if bool(z.is_demand) else "supply",
                 "original_break_ts": int(inp.ts[_zone_break(z)]) if _zone_break(z) < len(inp.ts) else None,
                 "failure_ts": int(inp.ts[f]),
                 "failure_displacement_atr": None if disp is None else round(disp, 4),
                 "liquidity_swept": swept is not None,
                 "swept_level": None if swept is None else swept["level"]}
        noun = f"{'Bullish' if flip_buy else 'Bearish'} {kind} block"
        mq = p.breaker_min_quality if kind == "breaker" else p.mitigation_min_quality
        for j in window:
            sg = _ob_signal_for_zone(inp, p, fz, j, qcache, stem=f"smc_{kind}_retest", family=kind,
                                     setup_stem=kind, min_quality=mq, max_age=max_age, noun=noun,
                                     extra_tags=extra)
            if sg is not None:
                out.append(sg)
    return out


# ═════════════════════════ POI tap (early zone-arrival warning, shadow only) ═════════════════════════
def poi_signals(inp: SmcInputs, p: SmcParams, end: int) -> List[SmcSignal]:
    """First touch of an unmitigated order block, fired on the arrival candle BEFORE any
    rejection exists. Shadow only (deliverable is always False): it is a research row that
    measures how early the zone arrival is, not an entry. It shares its setup_id with the
    order-block reversal of the same zone so the stages cluster."""
    out: List[SmcSignal] = []
    if inp.zones_fn is None:
        return out
    h, l = inp.h, inp.l
    for j in _window_bars(end, p):
        try:
            zones = list(inp.zones_fn(j))
        except Exception:
            continue
        for z in zones:
            is_buy = bool(z.is_demand)
            top, bottom = float(z.top), float(z.bottom)
            brk = _zone_break(z)
            start = brk + 1
            if start > j or j - brk > int(p.ob_max_age):
                continue
            if not (l[j] <= top and h[j] >= bottom):
                continue
            if any(bool(l[i] <= top and h[i] >= bottom) for i in range(start, j)):
                continue                                # not the first arrival
            scope = "internal" if bool(getattr(z, "is_internal", False)) else "swing"
            side = _side(is_buy)
            sid = f"ob:{side}:{_zone_tag(inp, z, brk)}"
            out.append(SmcSignal(
                key=f"smc_poi_tap_{side}", family="poi_tap", direction=side,
                bar=j, ts=int(inp.ts[j]), price=float(inp.c[j]), tier="none",
                event_bar=j, event_ts=int(inp.ts[j]), candles_elapsed=0, late=False,
                event_id=f"smc_poi_tap_{side}|{sid}", setup_id=sid, scope=scope, touch="first",
                zone=(bottom, top),
                tags={"zone_age_bars": j - brk, "ob_index_ts": int(inp.ts[int(z.index)])},
                reason=f"{scope.capitalize()} {'Demand' if is_buy else 'Supply'} OB {bottom:.6g}-{top:.6g} "
                       f"touched for the first time (early arrival, no rejection yet)",
                priority=PRIO_INFO, deliverable=False,
            ))
    return out


# ═════════════════════════ SMT divergence (two correlated pairs) ═════════════════════════
@dataclass
class SmtSeries:
    name: str
    ts: np.ndarray
    h: np.ndarray
    l: np.ndarray
    c: np.ndarray


def smt_signals(a: SmtSeries, b: SmtSeries, p: SmcParams) -> Dict[str, List[SmcSignal]]:
    """Smart-money-technique divergence between two correlated pairs, on their COMMON
    closed candles. For each pair X (the "sweeper") take two consecutive confirmed pivot lows:
    X makes a lower low while the partner's low around the same two times is HIGHER (the partner
    failed to confirm) = bullish; pivot highs mirrored = bearish. Fires on the confirmation
    candle of X's second pivot. Shadow only (never deliverable). Returns {pair: [signals]}; bar
    indexes refer to the aligned (common-timestamp) arrays, the caller remaps them.

    Skips cleanly (empty result) when the two series share too few contiguous candles."""
    out: Dict[str, List[SmcSignal]] = {a.name: [], b.name: []}
    if a.name == b.name:
        return out
    common = np.intersect1d(np.asarray(a.ts, dtype=np.int64), np.asarray(b.ts, dtype=np.int64))
    L = int(p.smt_pivot_len)
    if len(common) < 2 * L + 8:
        return out
    common = common[contiguous_start(common, len(common) - 1, int(p.smt_history)):]
    n = len(common)
    if n < 2 * L + 8:
        return out
    ia = np.searchsorted(a.ts, common)
    ib = np.searchsorted(b.ts, common)
    ser = {a.name: (a.h[ia], a.l[ia], a.c[ia]), b.name: (b.h[ib], b.l[ib], b.c[ib])}
    end = n - 1
    horizon = int(p.div_max_sep) + L + int(p.backfill) + 2
    lo = max(0, end - horizon)
    window = range(max(1, end - int(p.backfill)), end + 1)
    for x, y in ((a.name, b.name), (b.name, a.name)):
        xh, xl, xc = ser[x]
        yh, yl, _yc = ser[y]
        for is_buy in (True, False):
            xa = xl if is_buy else xh
            ya = yl if is_buy else yh
            piv = _pivots(xa, L, lo, end, is_buy)
            for p1, p2 in zip(piv[:-1], piv[1:]):
                sep = p2 - p1
                if sep < int(p.div_min_sep) or sep > int(p.div_max_sep):
                    continue
                cb = p2 + L
                if cb not in window:
                    continue
                if is_buy:
                    if not float(xa[p2]) < float(xa[p1]):
                        continue
                    yv1 = float(np.min(ya[p1 - L: p1 + L + 1]))
                    yv2 = float(np.min(ya[p2 - L: p2 + L + 1]))
                    if not yv2 > yv1:
                        continue
                else:
                    if not float(xa[p2]) > float(xa[p1]):
                        continue
                    yv1 = float(np.max(ya[p1 - L: p1 + L + 1]))
                    yv2 = float(np.max(ya[p2 - L: p2 + L + 1]))
                    if not yv2 < yv1:
                        continue
                side = _side(is_buy)
                word = "bull" if is_buy else "bear"
                sid = f"smt:{side}:{x}:{int(common[p1])}:{int(common[p2])}"
                out[x].append(SmcSignal(
                    key=f"smc_smt_div_{word}", family="smt", direction=side,
                    bar=cb, ts=int(common[cb]), price=float(xc[cb]), tier="none",
                    event_bar=p2, event_ts=int(common[p2]), candles_elapsed=cb - p2,
                    late=cb < end, event_id=f"smc_smt_div_{word}|{sid}", setup_id=sid,
                    level=float(xa[p2]),
                    tags={"partner": y, "x_extreme_1": float(xa[p1]), "x_extreme_2": float(xa[p2]),
                          "partner_extreme_1": yv1, "partner_extreme_2": yv2,
                          "pivot1_ts": int(common[p1]), "pivot2_ts": int(common[p2]),
                          "pivot_confirm_delay_bars": L},
                    reason=f"SMT {'bullish' if is_buy else 'bearish'} divergence: {x} made a "
                           f"{'lower low' if is_buy else 'higher high'} ({float(xa[p2]):.6g} vs {float(xa[p1]):.6g}) "
                           f"while {y} did not ({yv2:.6g} vs {yv1:.6g})",
                    priority=PRIO_INFO, deliverable=False,
                ))
    return out


# ═════════════════════════ top level ═════════════════════════
def _finalize(sigs: List[SmcSignal], end: int) -> List[SmcSignal]:
    """Mark late signals, merge same (key, bar) duplicates (internal + swing CHoCH on the
    same candle) keeping the broader scope, drop exact identity repeats, rank."""
    best: Dict[Tuple[str, int], SmcSignal] = {}
    for s in sigs:
        s.late = s.bar < end
        k = (s.key, s.bar)
        cur = best.get(k)
        if cur is None:
            best[k] = s
            continue
        keep, drop = (s, cur) if (s.scope == "swing" and cur.scope != "swing") else (cur, s)
        if keep.scope == drop.scope and TIER_RANK.get(drop.tier, 0) > TIER_RANK.get(keep.tier, 0):
            keep, drop = drop, keep
        if keep.deliverable is False and drop.deliverable:
            keep, drop = drop, keep
        keep.tags = {**keep.tags, "merged_with": drop.event_id}
        best[k] = keep
    seen: set = set()
    out: List[SmcSignal] = []
    for s in sorted(best.values(), key=lambda x: (x.priority, -TIER_RANK.get(x.tier, 0), x.key, x.bar)):
        if s.event_id in seen:
            continue
        seen.add(s.event_id)
        out.append(s)
    return out


def evaluate(inp: SmcInputs, p: SmcParams, end: int) -> List[SmcSignal]:
    """All SMC signals whose confirmation candle is `end` (or, with back-fill, up to
    p.backfill candles earlier, flagged late). Pure and deterministic."""
    n = len(inp.c)
    if end < 2 or end >= n:
        return []
    qcache: Dict[Tuple[int, bool], Quality] = {}
    sigs: List[SmcSignal] = []
    if p.enable_ob:
        sigs += ob_signals(inp, p, end, qcache)
    if p.enable_eq:
        sigs += eq_signals(inp, p, end, qcache)
    if (p.enable_choch_internal or p.enable_choch_swing or p.enable_choch_fvg
            or p.enable_choch_immediate):
        sigs += choch_signals(inp, p, end, qcache)
    pivs: Optional[Dict[bool, List[int]]] = None
    if p.enable_sweep or p.enable_breaker or p.enable_mitigation:
        pivs = _pivot_pack(inp, p, end)
    if p.enable_sweep and pivs is not None:
        sigs += sweep_signals(inp, p, end, qcache, pivs)
    if p.enable_reversal:
        sigs += reversal_signals(inp, p, end, qcache)
    if (p.enable_div_rsi or p.enable_div_rsi_strong) and inp.rsi is not None:
        sigs += div_signals(inp, p, end, qcache)
    if p.enable_fvg_create or p.enable_fvg_reject:
        sigs += fvg_signals(inp, p, end, qcache)
    if p.enable_bos:
        sigs += bos_signals(inp, p, end)
    if (p.enable_breaker or p.enable_mitigation) and pivs is not None and inp.zones_close_fn is not None:
        sigs += breaker_signals(inp, p, end, qcache, pivs)
    if p.enable_poi_tap:
        sigs += poi_signals(inp, p, end)
    return _finalize(sigs, end)
