"""smc_context — metadata-only higher-timeframe context for the SMC engine (pure NumPy).

No Telegram, Redis, config, Numba or bot imports (same isolation as smc_engine.py). The
caller (smc_alerts.py) injects the audited indicator functions through `CtxFns`.

ROLLOUT POLICY: this module DESCRIBES the market a signal occurred in. It never decides
whether a signal exists, is recorded or is delivered, and every sub-state fails open to
UNKNOWN. Nothing here raises: build_context() always returns a dict.

Inputs and rules (Additional_inputs v2.0):
  4H Gaussian   price vs the Gaussian trend LINE on fully completed 4H candles aggregated
                from 15m (the colour / trend_dir is recorded for audit, never used)
  15m EMA200    last closed 15m close vs EMA200
  4H / 1H       confirmed-pivot structure: BULLISH | BEARISH | RANGING_UNCLEAR |
  structure     TRANSITIONING | UNKNOWN (+ HH/HL sequence, last BOS/CHoCH)
  ADX14 (1H)    strength only (WEAK_RANGING | DEVELOPING | STRONG); never a direction
  ATR14 (15m)   ATR-normalised displacement / rejection / candle / FVG size and a
                volatility regime (percentile of ATR% in the pair's own history)
  RVOL          current closed 15m volume vs the same pair: previous N candles and the
                same time-of-day slot on previous days

Determinism: every higher-timeframe value is computed from a FIXED number of the most
recent COMPLETED bars, so it is identical on every 15m run until the next higher-timeframe
candle closes (restart / retry / back-fill safe) and needs no cache to be stable.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

__all__ = ["CTX_VERSION", "CtxParams", "CtxFns", "Bars", "aggregate", "gaussian_state",
           "ema_state", "structure_state", "adx_state", "rvol_state", "signal_metrics",
           "htf_snapshot", "compose", "build_context", "telegram_lines", "experiment_labels"]

CTX_VERSION = "ctx1"
BULL, BEAR, NEUTRAL, UNKNOWN = "BULLISH", "BEARISH", "NEUTRAL", "UNKNOWN"
RANGING, TRANSITIONING = "RANGING_UNCLEAR", "TRANSITIONING"
STEP = 900   # 15m


@dataclass(frozen=True)
class CtxParams:
    g_bars: int = 90                 # completed 4H bars fed to the Gaussian (fixed => stable)
    g_min_bars: int = 70
    h1_bars: int = 300               # completed 1H bars for 1H structure / ADX
    h1_min_bars: int = 60
    struct_4h_len: int = 5
    struct_1h_len: int = 10
    struct_internal_len: int = 3
    struct_min_bars: int = 40
    transition_bars: int = 6         # a swing CHoCH this recent (in HTF bars) = TRANSITIONING
    adx_len: int = 14
    adx_weak_max: float = 18.0
    adx_strong_min: float = 25.0
    ema_len: int = 200
    ema_min_bars: int = 400
    atr_strong: float = 1.0
    atr_weak: float = 0.5
    vol_pctl_lookback: int = 200
    vol_high_pctl: float = 0.80
    vol_low_pctl: float = 0.20
    rvol_lookback: int = 20
    rvol_tod_days: int = 14
    rvol_tod_min_samples: int = 5
    rvol_low: float = 0.7
    rvol_elevated: float = 1.5
    rvol_high: float = 2.5
    anchor_4h_sec: int = 0           # UTC offset of the 4H grid (verify against the exchange)
    anchor_1h_sec: int = 0


@dataclass
class CtxFns:
    gaussian: Callable[[np.ndarray, np.ndarray, np.ndarray], Dict[str, np.ndarray]]   # (h, l, c) -> dict
    ema: Callable[[np.ndarray, int], np.ndarray]
    adx: Callable[[np.ndarray, np.ndarray, np.ndarray, int], np.ndarray]
    structure: Callable[..., Any]            # (o, h, l, c, swing_len, internal_len) -> SmcStructure
    pivots: Callable[[np.ndarray, np.ndarray, int], Tuple[list, list]]   # (h, l, len) -> (tops, btms)


@dataclass
class Bars:
    ts: np.ndarray
    o: np.ndarray
    h: np.ndarray
    l: np.ndarray
    c: np.ndarray
    v: np.ndarray
    n: int = 0
    reason: str = ""


def _fin(x: Any) -> bool:
    try:
        return x is not None and math.isfinite(float(x))
    except Exception:
        return False


def _empty(reason: str) -> Bars:
    z = np.zeros(0, dtype=np.float64)
    return Bars(np.zeros(0, dtype=np.int64), z, z, z, z, z, 0, reason)


# ═════════════════════════ aggregation ═════════════════════════
def aggregate(ts: np.ndarray, o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray,
              v: np.ndarray, end: int, tf_sec: int, anchor: int = 0, max_bars: int = 100) -> Bars:
    """Completed higher-timeframe bars from 15m candles [.. end] (end = last CLOSED candle).

    A bar is kept only when ALL tf/15m constituent candles exist, are exactly 900 s apart
    and valid; the developing bar and any bar with a gap are dropped, and the result is the
    most recent run of CONSECUTIVE complete bars (a gap shortens history, never bridges it)."""
    try:
        k = int(tf_sec // STEP)
        if k < 1 or end < 0:
            return _empty("bad_args")
        lo = max(0, end + 1 - (int(max_bars) + 2) * k)
        t = np.asarray(ts[lo: end + 1], dtype=np.int64)
        if len(t) < k:
            return _empty("too_short")
        if np.any(np.diff(t) <= 0):
            return _empty("ts_not_increasing")
        oo, hh, ll, cc, vv = (np.asarray(a[lo: end + 1], dtype=np.float64) for a in (o, h, l, c, v))
        bid = (t - int(anchor)) // int(tf_sec)
        uniq, first, counts = np.unique(bid, return_index=True, return_counts=True)
        complete: List[bool] = []
        for f, cnt in zip(first, counts):
            if cnt != k:
                complete.append(False)
                continue
            seg = t[f: f + k]
            complete.append(bool(seg[-1] - seg[0] == (k - 1) * STEP))
        sel: List[int] = []
        for j in range(len(uniq) - 1, -1, -1):
            if not complete[j]:
                break
            if sel and uniq[j] != uniq[sel[-1]] - 1:
                break
            sel.append(j)
            if len(sel) >= max_bars:
                break
        if not sel:
            return _empty("no_complete_bar")
        sel.reverse()
        rows: List[Tuple[int, float, float, float, float, float]] = []
        for j in sel:
            f = int(first[j])
            sl = slice(f, f + k)
            bo, bh, bl, bc, bv = oo[f], float(np.max(hh[sl])), float(np.min(ll[sl])), cc[f + k - 1], float(np.sum(vv[sl]))
            if not all(_fin(x) and x > 0 for x in (bo, bh, bl, bc)) or not (bl <= bo <= bh and bl <= bc <= bh):
                return _empty("invalid_ohlc")
            rows.append((int(t[f]), float(bo), bh, bl, float(bc), bv))
        a = np.array(rows, dtype=np.float64)
        return Bars(a[:, 0].astype(np.int64), a[:, 1], a[:, 2], a[:, 3], a[:, 4], a[:, 5], len(rows), "")
    except Exception as exc:                       # never raises
        return _empty(f"error:{type(exc).__name__}")


# ═════════════════════════ direction ═════════════════════════
def _side(price: float, ref: float) -> str:
    eps = 1e-9 * max(abs(ref), 1e-12)
    if price > ref + eps:
        return BULL
    if price < ref - eps:
        return BEAR
    return NEUTRAL


def gaussian_state(bars: Bars, fns: CtxFns, p: CtxParams) -> Dict[str, Any]:
    """4H Gaussian: state from price vs the trend LINE only. The line colour (trend_dir) is
    stored as `line_colour` for audit and is never an input to `state`."""
    out: Dict[str, Any] = {"state": UNKNOWN, "tf": "4H", "bars": int(bars.n), "reason": ""}
    try:
        if bars.n == 0:
            out["reason"] = bars.reason or "no_bars"
            return out
        if bars.n < p.g_min_bars:
            out["reason"] = f"insufficient_bars:{bars.n}<{p.g_min_bars}"
            return out
        g = fns.gaussian(bars.h, bars.l, bars.c)
        line = float(g["trend_line"][-1])
        ok = bool(g["valid"][-1])
        close = float(bars.c[-1])
        out.update({"ts": int(bars.ts[-1]), "close": close, "line": line if _fin(line) else None,
                    "line_colour": int(g["trend_dir"][-1])})
        if not ok or not _fin(line) or not _fin(close):
            out["reason"] = "invalid_calculation"
            return out
        out["state"] = _side(close, line)
        return out
    except Exception as exc:
        out["reason"] = f"error:{type(exc).__name__}"
        return out


def ema_state(c: np.ndarray, end: int, fns: CtxFns, p: CtxParams) -> Dict[str, Any]:
    """15m EMA200 on closed closes [.. end]."""
    out: Dict[str, Any] = {"state": UNKNOWN, "tf": "15m", "len": p.ema_len, "reason": ""}
    try:
        n = end + 1
        if n < p.ema_min_bars:
            out["reason"] = f"insufficient_bars:{n}<{p.ema_min_bars}"
            return out
        x = np.ascontiguousarray(c[: end + 1], dtype=np.float64)
        e = float(fns.ema(x, int(p.ema_len))[-1])
        close = float(x[-1])
        if not _fin(e) or not _fin(close):
            out["reason"] = "invalid_calculation"
            return out
        out.update({"close": close, "value": e, "state": _side(close, e)})
        return out
    except Exception as exc:
        out["reason"] = f"error:{type(exc).__name__}"
        return out


def combine_direction(g: str, e: str) -> str:
    """STRONG_BULLISH | STRONG_BEARISH | MIXED | INCOMPLETE (components stay separate)."""
    if g in (BULL, BEAR) and e in (BULL, BEAR):
        if g == e:
            return "STRONG_BULLISH" if g == BULL else "STRONG_BEARISH"
        return "MIXED"
    return "INCOMPLETE"


def trend_alignment(combined: str, direction: str) -> str:
    """ALIGNED | COUNTERTREND | MIXED | INCOMPLETE relative to the signal direction."""
    if combined == "MIXED":
        return "MIXED"
    if combined == "INCOMPLETE":
        return "INCOMPLETE"
    strong_buy = combined == "STRONG_BULLISH"
    return "ALIGNED" if strong_buy == (direction == "buy") else "COUNTERTREND"


# ═════════════════════════ structure ═════════════════════════
def structure_state(bars: Bars, tf: str, swing_len: int, fns: CtxFns, p: CtxParams) -> Dict[str, Any]:
    """Confirmed-pivot structure of completed HTF bars (causal, from calculate_smc_structure)."""
    out: Dict[str, Any] = {"state": UNKNOWN, "tf": tf, "bars": int(bars.n), "reason": ""}
    try:
        if bars.n < max(p.struct_min_bars, 3 * swing_len):
            out["reason"] = bars.reason or f"insufficient_bars:{bars.n}"
            return out
        L = bars.n - 1
        st = fns.structure(bars.o, bars.h, bars.l, bars.c, int(swing_len), int(p.struct_internal_len))
        sw = int(st.swing_trend[L])
        it = int(st.internal_trend[L])
        swing_ev = [e for e in st.events if not e.internal and int(e.bar) <= L]
        int_ev = [e for e in st.events if e.internal and int(e.bar) <= L]
        last = swing_ev[-1] if swing_ev else None
        last_i = int_ev[-1] if int_ev else None
        tops, btms = fns.pivots(bars.h, bars.l, int(swing_len))
        tops = [t for t in tops if int(t[0]) <= L]
        btms = [b for b in btms if int(b[0]) <= L]
        seq = "unknown"
        if len(tops) >= 2 and len(btms) >= 2:
            hs = "HH" if tops[-1][1] > tops[-2][1] else ("LH" if tops[-1][1] < tops[-2][1] else "EQH")
            ls = "HL" if btms[-1][1] > btms[-2][1] else ("LL" if btms[-1][1] < btms[-2][1] else "EQL")
            seq = f"{hs}_{ls}"

        def _ev(e: Any) -> Optional[Dict[str, Any]]:
            if e is None:
                return None
            return {"tag": str(e.tag), "bias": int(e.bias), "level": float(e.level),
                    "bars_ago": int(L - int(e.bar)), "ts": int(bars.ts[int(e.bar)])}
        if last is None or sw == 0:
            state = RANGING
        elif it == -sw:
            state = TRANSITIONING
        elif str(last.tag) == "CHoCH" and (L - int(last.bar)) <= p.transition_bars:
            state = TRANSITIONING
        else:
            state = BULL if sw > 0 else BEAR
        out.update({
            "state": state, "ts": int(bars.ts[-1]), "swing_trend": sw, "internal_trend": it,
            "sequence": seq, "last_swing_event": _ev(last), "last_internal_event": _ev(last_i),
            "swing_high": float(tops[-1][1]) if tops else None,
            "swing_low": float(btms[-1][1]) if btms else None,
        })
        return out
    except Exception as exc:
        out["state"] = UNKNOWN
        out["reason"] = f"error:{type(exc).__name__}"
        return out


def structure_relation(state: str, direction: str) -> str:
    """How the HTF structure relates to a signal: AGREES | CHALLENGES | TRANSITIONING |
    RANGING | UNKNOWN."""
    if state == UNKNOWN:
        return "UNKNOWN"
    if state == TRANSITIONING:
        return "TRANSITIONING"
    if state == RANGING:
        return "RANGING"
    return "AGREES" if (state == BULL) == (direction == "buy") else "CHALLENGES"


# ═════════════════════════ strength / participation ═════════════════════════
def adx_state(bars: Bars, fns: CtxFns, p: CtxParams) -> Dict[str, Any]:
    """ADX on completed 1H bars. Strength only: no direction is ever derived from it."""
    out: Dict[str, Any] = {"regime": UNKNOWN, "value": None, "tf": "1H", "len": p.adx_len, "reason": ""}
    try:
        if bars.n < p.h1_min_bars:
            out["reason"] = bars.reason or f"insufficient_bars:{bars.n}<{p.h1_min_bars}"
            return out
        a = float(fns.adx(bars.h, bars.l, bars.c, int(p.adx_len))[-1])
        if not _fin(a):
            out["reason"] = "invalid_calculation"
            return out
        out["value"] = a
        out["regime"] = ("WEAK_RANGING" if a < p.adx_weak_max
                         else "STRONG" if a > p.adx_strong_min else "DEVELOPING")
        return out
    except Exception as exc:
        out["reason"] = f"error:{type(exc).__name__}"
        return out


def rvol_state(ts: np.ndarray, v: np.ndarray, idx: int, p: CtxParams) -> Dict[str, Any]:
    """Pair-relative volume: vs the previous `rvol_lookback` candles and vs the same 15m
    time-of-day slot on previous days (exact timestamp match, valid volume only)."""
    out: Dict[str, Any] = {"class": UNKNOWN, "rvol": None, "rvol_tod": None, "basis": None,
                           "baseline": None, "reason": ""}
    try:
        cur = float(v[idx])
        if not _fin(cur) or cur <= 0:
            out["reason"] = "invalid_or_zero_volume"
            return out
        prev = np.asarray(v[max(0, idx - p.rvol_lookback): idx], dtype=np.float64)
        prev = prev[np.isfinite(prev) & (prev > 0)]
        r20 = None
        if len(prev) >= max(5, p.rvol_lookback // 2):
            base = float(np.mean(prev))
            r20 = cur / base
            out["rvol"] = r20
            out["baseline"] = base
        vals: List[float] = []
        for d in range(1, int(p.rvol_tod_days) + 1):
            j = idx - 96 * d
            if j < 0:
                break
            if int(ts[j]) == int(ts[idx]) - 86400 * d and _fin(v[j]) and v[j] > 0:
                vals.append(float(v[j]))
        rt = None
        if len(vals) >= p.rvol_tod_min_samples:
            rt = cur / float(np.mean(vals))
            out["rvol_tod"] = rt
        use = rt if rt is not None else r20
        if use is None:
            out["reason"] = "insufficient_baseline"
            return out
        out["basis"] = "time_of_day" if rt is not None else "recent"
        out["class"] = ("LOW" if use < p.rvol_low else "NORMAL" if use < p.rvol_elevated
                        else "ELEVATED" if use < p.rvol_high else "HIGH")
        return out
    except Exception as exc:
        out["reason"] = f"error:{type(exc).__name__}"
        return out


def _pctl_rank(x: np.ndarray, value: float) -> Optional[float]:
    x = x[np.isfinite(x)]
    if len(x) < 20 or not _fin(value):
        return None
    return float(np.mean(x <= value))


def signal_metrics(o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray, atr: np.ndarray,
                   idx: int, event_idx: int, direction: str, family: str,
                   fvg: Optional[Tuple[float, float]], p: CtxParams) -> Dict[str, Any]:
    """ATR-normalised measurements for ONE signal (indices into the full arrays)."""
    out: Dict[str, Any] = {"atr": None, "quality": UNKNOWN, "measure": None, "reason": ""}
    try:
        a = float(atr[idx])
        if not _fin(a) or a <= 0:
            out["reason"] = "invalid_atr"
            return out
        px = float(c[idx])
        out["atr"] = a
        out["atr_pct"] = a / px * 100.0 if px > 0 else None
        body = abs(float(c[idx]) - float(o[idx]))
        rng = float(h[idx]) - float(l[idx])
        wick = (min(float(o[idx]), float(c[idx])) - float(l[idx])) if direction == "buy" \
            else (float(h[idx]) - max(float(o[idx]), float(c[idx])))
        out["body_atr"] = body / a
        out["range_atr"] = rng / a
        out["rejection_wick_atr"] = max(0.0, wick) / a
        if fvg is not None:
            out["fvg_atr"] = (float(fvg[1]) - float(fvg[0])) / a
        disp = None
        if family.startswith("choch") or family == "bos":
            ea = float(atr[event_idx])
            if _fin(ea) and ea > 0:
                disp = abs(float(c[event_idx]) - float(o[event_idx])) / ea
                out["displacement_atr"] = disp
        if family.startswith("choch") or family == "bos":
            val, name = disp, "DISPLACEMENT"
        elif family in ("ob", "sweep", "breaker", "mitigation", "fvg_reject"):
            val, name = out["rejection_wick_atr"], "REJECTION"
        else:
            val, name = out["body_atr"], "CANDLE"
        if val is not None:
            out["measure"] = name
            out["quality"] = ("STRONG" if val >= p.atr_strong else "NORMAL" if val >= p.atr_weak else "WEAK")
            out["measure_value"] = float(val)
        lo = max(0, idx - p.vol_pctl_lookback)
        ratio = np.asarray(atr[lo: idx + 1], dtype=np.float64) / np.asarray(c[lo: idx + 1], dtype=np.float64)
        rk = _pctl_rank(ratio[:-1], float(ratio[-1]))
        out["vol_pctl"] = rk
        out["vol_regime"] = (UNKNOWN if rk is None else "HIGH" if rk >= p.vol_high_pctl
                             else "LOW" if rk <= p.vol_low_pctl else "NORMAL")
        return out
    except Exception as exc:
        out["reason"] = f"error:{type(exc).__name__}"
        return out


# ═════════════════════════ composition ═════════════════════════
def htf_snapshot(ts: np.ndarray, o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray,
                 v: np.ndarray, end: int, fns: CtxFns, p: CtxParams) -> Dict[str, Any]:
    """Everything that depends only on the last closed candle `end` (not on a signal).
    Callers memoise it per `end`. Never raises."""
    snap: Dict[str, Any] = {"end_ts": int(ts[end]) if 0 <= end < len(ts) else None}
    b4 = aggregate(ts, o, h, l, c, v, end, 14400, p.anchor_4h_sec, p.g_bars)
    b1 = aggregate(ts, o, h, l, c, v, end, 3600, p.anchor_1h_sec, p.h1_bars)
    snap["gaussian_4h"] = gaussian_state(b4, fns, p)
    snap["ema200_15m"] = ema_state(c, end, fns, p)
    snap["structure_4h"] = structure_state(b4, "4H", p.struct_4h_len, fns, p)
    snap["structure_1h"] = structure_state(b1, "1H", p.struct_1h_len, fns, p)
    snap["adx_1h"] = adx_state(b1, fns, p)
    return snap


def experiment_labels(ctx: Dict[str, Any]) -> Dict[str, str]:
    """A..F labels for the SAME event (analysis slices, never separate trades).
    A baseline | B +4H Gaussian/EMA200 | C +4H/1H structure | D +ADX | E +ATR | F +RVOL."""
    t = ctx.get("trend", {}).get("alignment", "INCOMPLETE")
    s = f"{t}|4H:{ctx.get('structure', {}).get('rel_4h', 'UNKNOWN')}|1H:{ctx.get('structure', {}).get('rel_1h', 'UNKNOWN')}"
    a = f"{s}|ADX:{ctx.get('strength', {}).get('regime', UNKNOWN)}"
    q = f"{a}|ATR:{ctx.get('volatility', {}).get('quality', UNKNOWN)}"
    r = f"{q}|RVOL:{ctx.get('volume', {}).get('class', UNKNOWN)}"
    return {"A": "BASE", "B": t, "C": s, "D": a, "E": q, "F": r}


def compose(snap: Dict[str, Any], metrics: Dict[str, Any], rvol: Dict[str, Any],
            direction: str, family: str) -> Dict[str, Any]:
    g, e = snap.get("gaussian_4h", {}), snap.get("ema200_15m", {})
    s4, s1, ad = snap.get("structure_4h", {}), snap.get("structure_1h", {}), snap.get("adx_1h", {})
    combined = combine_direction(g.get("state", UNKNOWN), e.get("state", UNKNOWN))
    r4 = structure_relation(s4.get("state", UNKNOWN), direction)
    r1 = structure_relation(s1.get("state", UNKNOWN), direction)
    challenges = (r4 == "CHALLENGES" and r1 == "CHALLENGES")
    early_ct = bool(family.startswith("choch") and challenges)
    reasons = {k: d.get("reason") for k, d in (
        ("gaussian_4h", g), ("ema200_15m", e), ("structure_4h", s4), ("structure_1h", s1),
        ("adx_1h", ad), ("atr", metrics), ("rvol", rvol)) if d.get("reason")}
    ctx: Dict[str, Any] = {
        "version": CTX_VERSION,
        "trend": {"gaussian_4h": g, "ema200_15m": e, "combined": combined,
                  "alignment": trend_alignment(combined, direction)},
        "structure": {"h4": s4, "h1": s1, "rel_4h": r4, "rel_1h": r1,
                      "challenges_htf": challenges, "early_countertrend_transition": early_ct},
        "strength": ad,
        "volatility": metrics,
        "volume": rvol,
        "validity": {"missing": reasons, "all_known": not reasons},
    }
    ctx["exp"] = experiment_labels(ctx)
    return ctx


def _unknown_context(direction: str, family: str, why: str) -> Dict[str, Any]:
    snap: Dict[str, Dict[str, Any]] = {k: {"state": UNKNOWN, "reason": why} for k in ("gaussian_4h", "ema200_15m", "structure_4h", "structure_1h")}
    snap["adx_1h"] = {"regime": UNKNOWN, "value": None, "reason": why}
    return compose(snap, {"quality": UNKNOWN, "reason": why}, {"class": UNKNOWN, "reason": why}, direction, family)


def build_context(snap: Optional[Dict[str, Any]], o: np.ndarray, h: np.ndarray, l: np.ndarray,
                  c: np.ndarray, v: np.ndarray, ts: np.ndarray, atr: np.ndarray, idx: int,
                  event_idx: int, direction: str, family: str,
                  fvg: Optional[Tuple[float, float]], p: CtxParams) -> Dict[str, Any]:
    """Final per-signal context dict. NEVER raises; any failure yields UNKNOWN fields."""
    try:
        if snap is None:
            return _unknown_context(direction, family, "snapshot_unavailable")
        m = signal_metrics(o, h, l, c, atr, idx, event_idx, family=family, direction=direction, fvg=fvg, p=p)
        rv = rvol_state(ts, v, idx, p)
        return compose(snap, m, rv, direction, family)
    except Exception as exc:
        return _unknown_context(direction, family, f"error:{type(exc).__name__}")


# ═════════════════════════ presentation ═════════════════════════
_ADX_TXT = {"WEAK_RANGING": "WEAK/RANGING", "DEVELOPING": "DEVELOPING TREND", "STRONG": "STRONG TREND"}


def telegram_lines(ctx: Dict[str, Any]) -> List[str]:
    """Informational context lines (plain text; the caller escapes). Empty when nothing is
    known. Never affects delivery."""
    try:
        lines: List[str] = []
        t = ctx.get("trend", {})
        g = t.get("gaussian_4h", {}).get("state", UNKNOWN)
        e = t.get("ema200_15m", {}).get("state", UNKNOWN)
        comb = t.get("combined", "INCOMPLETE")
        if comb in ("STRONG_BULLISH", "STRONG_BEARISH"):
            lines.append(f"HTF: 4H {g} | 15m EMA200 {e}")
        elif comb == "MIXED":
            lines.append(f"HTF: MIXED (4H {g} | 15m EMA200 {e})")
        else:
            lines.append(f"HTF: INCOMPLETE (4H {g} | 15m EMA200 {e})")
        st = ctx.get("structure", {})
        s1 = st.get("h1", {}).get("state", UNKNOWN)
        s4 = st.get("h4", {}).get("state", UNKNOWN)
        lines.append(f"Structure: 1H {s1.replace('_UNCLEAR', '')} | 4H {s4.replace('_UNCLEAR', '')}")
        if st.get("early_countertrend_transition"):
            lines.append("Early countertrend transition (challenges 1H and 4H structure)")
        reg = ctx.get("strength", {}).get("regime", UNKNOWN)
        if reg != UNKNOWN:
            lines.append(f"ADX: {_ADX_TXT.get(reg, reg)}")
        vol = ctx.get("volatility", {})
        q, meas = vol.get("quality", UNKNOWN), vol.get("measure")
        if q != UNKNOWN and meas:
            lines.append(f"ATR: {q} {meas}")
        rv = ctx.get("volume", {}).get("class", UNKNOWN)
        if rv != UNKNOWN:
            lines.append(f"RVOL: {rv}")
        return lines
    except Exception:
        return []
