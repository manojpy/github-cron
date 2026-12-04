"""smc_engine — independent Smart-Money-Concepts event engine (pure Python / NumPy).

No Telegram, Redis, config, Numba or bot imports: numpy arrays in, plain dataclasses
out (same isolation as elliott_wave.py). The caller (smc_alerts.py) supplies the
already-audited LuxAlgo primitives as plain data:

    structure events   calculate_smc_structure()      BOS / CHoCH, internal + swing
    trailing extremes  SmcStructure.trailing_*        equilibrium = avg(top, bottom)
    order-block zones  calculate_pine_order_blocks()  unmitigated zones (+ break_bar)
    pattern tags       detect_reversal_candle_pattern (optional callback)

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
    "ob_signals", "eq_signals", "choch_signals", "KEY_FAMILY",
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
    # ── families switched on ──
    enable_ob: bool = True
    enable_eq: bool = True
    enable_choch_internal: bool = True
    enable_choch_swing: bool = True
    enable_choch_fvg: bool = True
    enable_choch_immediate: bool = True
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
def _ob_signal_for_zone(inp: SmcInputs, p: SmcParams, z: Any, j: int,
                        qcache: Dict[Tuple[int, bool], Quality]) -> Optional[SmcSignal]:
    """Replays zone z over bars after its break and returns a signal only when bar j is
    the FIRST qualifying rejection candle of a touch run. Causal: bars <= j only."""
    is_buy = bool(z.is_demand)
    top, bottom = float(z.top), float(z.bottom)
    brk = int(getattr(z, "break_bar", -1))
    if brk < 0:
        brk = int(z.index) + 1            # older OrderBlock without break_bar: best causal guess
    start = brk + 1
    if start > j or j - brk > p.ob_max_age:
        return None
    h, l, c = inp.h, inp.l, inp.c
    W = max(0, int(p.ob_touch_window))
    need = _min_rank(p.ob_min_quality)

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
        zone_tag = f"{'i' if scope == 'internal' else 's'}{int(inp.ts[int(z.index)])}-{int(inp.ts[brk]) if brk < len(inp.ts) else brk}"
        setup_id = f"ob:{_side(is_buy)}:{zone_tag}"
        swept = bool(l[j] < bottom) if is_buy else bool(h[j] > top)
        tags: Dict[str, Any] = {
            "ob_index_ts": int(inp.ts[int(z.index)]), "ob_break_ts": int(inp.ts[brk]) if brk < len(inp.ts) else None,
            "touch_no": run_no + 1, "touch_bar_ts": int(inp.ts[t0]),
            "zone_age_bars": j - brk, "swept_zone": swept,
            "candle_tags": list(q.tags), "candle_metrics": dict(q.metrics),
        }
        eqv = _eq_at(inp, p, j)
        if eqv is not None:
            mid = (top + bottom) / 2.0
            tags["pd_location"] = "discount" if mid < eqv else "premium"
        kind = "Demand" if is_buy else "Supply"
        return SmcSignal(
            key=f"smc_ob_reversal_{_side(is_buy)}", family="ob", direction=_side(is_buy),
            bar=j, ts=int(inp.ts[j]), price=float(c[j]), tier=q.tier,
            event_bar=t0, event_ts=int(inp.ts[t0]), candles_elapsed=j - t0, late=False,
            event_id=f"smc_ob_reversal_{_side(is_buy)}|{setup_id}|run{run_no + 1}",
            setup_id=setup_id, scope=scope, touch="first" if first else "subsequent",
            level=None, zone=(bottom, top), tags=tags,
            reason=f"{scope.capitalize()} {kind} OB {bottom:.6g}-{top:.6g} "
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
    return _finalize(sigs, end)
