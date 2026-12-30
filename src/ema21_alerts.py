"""ema21_alerts — 15m "line breakout-retest" detection for the legacy alerts.

One state machine, four lines. The line is what price must cross:

  ema21   ema21_retest_buy / _sell      EMA(close, 21) on 15m closes (Pine ta.ema)
  vwap    vwap_retest_buy / _sell       daily-anchored VWAP on 15m candles
  flow    flow_retest_buy / _sell       Dynamic Flow Ribbon line (cross needs the ribbon colour to agree)
  cirrus  cirrus_retest_buy / _sell     TOP Cirrus line (BUY, cloud green) / BOTTOM Cirrus line (SELL, cloud red)

Whatever timeframe an indicator is kept on (the Cirrus follows CIRRUS_CROSS_TF), every candle that is
analysed is a CLOSED 15m candle; a 5m Cirrus is read at the 5m bar that closes with the 15m candle.

Setup (BUY; SELL is the exact mirror), "line" = the line above:

  1. CROSSOVER  a GREEN candle, any size or shape, that closes ABOVE the line after the previous close
                was at or below the previous line value.
  2. RETEST     within the next EMA21_RETEST_WINDOW_CANDLES (2) closed candles, a RED candle that
                closes ABOVE the line (its lower wick may dip under it). ANY red candle counts: no
                wick, pattern or relaxed condition is asked of it. The FIRST such candle is the
                retest and its HIGH is recorded; a later one never replaces it.
  3. BREAKOUT   a later GREEN candle whose HIGH is above the retest high (wick or close), no later than
                EMA21_RETEST_MAX_CANDLES (5) candles after the crossover, counting the crossover
                candle as candle 1. That candle must qualify by
                  * an existing bullish reversal pattern (fetcher.detect_reversal_candle_pattern), OR
                  * the relaxed wick test, upper wick / range <= Constants.MIN_WICK_RATIO (0.2).
                A green candle that breaks the high but does not qualify is not the trigger; the
                setup keeps waiting until the horizon.

Void: any candle after the crossover that CLOSES below the line voids the setup. A setup also ends
without an alert as "no_retest" (no retest inside the window) or "expired" (no qualifying breakout
by the horizon). A new crossover starts a new setup.

Common conditions: the alert candle must pass gates.passes_legacy_common_wick, the SAME check the
MACD alerts use (relaxed trend gate, CPR, Ichimoku common filter, the 1H Supertrend filter, and
wick-or-reversal). A setup that fails it gives no signal.

This module only DETECTS. `detect_signals` is a pure function of the closed candles (no Redis, no
Telegram). alerts._eval_alerts calls it for the last closed 15m candle and turns each signal into the
ordinary legacy alert keys ema21_retest_*, vwap_retest_*, flow_retest_* and cirrus_retest_*, which go
through the normal checks, state, dispatch and message. Every run replays the last few candles and gets
the same setups; a signal exists only when the breakout candle is the LAST closed candle.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from bot_config import Constants, cfg, logger
from config_base import normalize_timestamp_array
from fetcher import detect_reversal_candle_pattern_with_context
from gates import passes_legacy_common_wick
from indicators import (
    calculate_cirrus_cloud_numpy, calculate_dynamic_flow_ribbon_numpy,
    calculate_vwap_numpy, ema_loop_pine,
)
__all__ = [
    "Setup", "Ema21Signal", "LineSpec", "LINES",
    "evaluate_side", "evaluate_cross", "detect_signals", "enabled_lines", "KEYS",
]
INTERVAL_MIN = 15
INTERVAL_SEC = INTERVAL_MIN * 60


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


# (qualification, reversal-pattern name, wick ratio) of a breakout candle; None = does not qualify
QualFn = Callable[[int], Optional[Tuple[str, str, float]]]

@dataclass(frozen=True)
class LineSpec:
    name: str                    # internal name
    label: str                   # words used in the alert text
    keys: Dict[str, str]         # side -> alert key (registered in alert_registry)
    mode: str = "retest"         # "retest" (crossover -> retest -> breakout) | "cross" (crossover/crossunder only)


LINES: Dict[str, LineSpec] = {
    "ema21": LineSpec("ema21", "21 EMA", {"buy": "ema21_retest_buy", "sell": "ema21_retest_sell"}, mode="retest"),
    "vwap": LineSpec("vwap", "VWAP", {"buy": "vwap_retest_buy", "sell": "vwap_retest_sell"}, mode="cross"),
    "flow": LineSpec("flow", "Dynamic Flow", {"buy": "flow_retest_buy", "sell": "flow_retest_sell"}, mode="cross"),
    "cirrus": LineSpec("cirrus", "Cirrus", {"buy": "cirrus_retest_buy", "sell": "cirrus_retest_sell"}, mode="cross"),
}
KEYS = LINES["ema21"].keys


def enabled_lines() -> List[str]:
    """Lines switched on, in a fixed order. Empty = nothing is evaluated."""
    out: List[str] = []
    if cfg.EMA21_RETEST_ENABLED:
        out.append("ema21")
    if cfg.VWAP_RETEST_ENABLED:
        out.append("vwap")
    if cfg.DYNAMIC_FLOW_RETEST_ENABLED:
        out.append("flow")
    if cfg.CIRRUS_RETEST_ENABLED:
        out.append("cirrus")
    return out


# ── pure state machine ────────────────────────────────────────────────────
@dataclass
class Setup:
    """One crossover -> retest -> breakout attempt. Indices are positions in the arrays that
    were passed to evaluate_side()."""
    side: str
    cross: int
    retest: Optional[int] = None
    qual: str = ""               # breakout candle: "pattern" | "wick" | "both"
    pattern: str = ""            # detector name when the pattern qualified the breakout candle
    wick_ratio: float = float("nan")   # breakout candle wick that must be short (upper for BUY, lower for SELL)
    level: float = float("nan")  # retest high (BUY) / retest low (SELL)
    outcome: str = "pending"     # pending | breakout | expired | invalidated | no_retest
    end: int = -1                # candle at which the setup ended (the alert candle for a breakout)
    break_by: str = ""           # "wick" | "close"


def wick_ratio(o: float, h: float, l: float, c: float, side: str) -> Optional[float]:
    """Wick that must be SHORT on the breakout candle: upper wick for BUY, lower wick for SELL,
    as a fraction of the candle range (same definition as candle_info in fetcher.py).
    None for a zero-range candle."""
    rng = h - l
    if not rng > 0.0:
        return None
    if side == "buy":
        return float((h - max(o, c)) / rng)
    return float((min(o, c) - l) / rng)


def evaluate_side(side: str, o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray,
                  line: np.ndarray, first: int, last: int, break_fn: QualFn,
                  window: int, max_candles: int,
                  cross_ok: Optional[np.ndarray] = None) -> List[Setup]:
    """Run the setup state machine for one side over candles [first, last] and return every
    setup it touched (pending ones included). Pure: no I/O, no config.

    `line` is the level price must cross (any line). `cross_ok` (optional, one bool per candle)
    is an extra condition on the CROSSOVER candle only (Cirrus cloud colour, Dynamic Flow colour).
    `max_candles` counts the crossover candle as candle 1: a breakout is accepted on candle
    cross + max_candles - 1 at the latest.

    Order inside one candle: (1) a close on the wrong side of the line voids an open setup, otherwise
    (2) a setup waiting for its retest tests this candle (retest, else no_retest at the end of the
    window), a setup with a retest tests this candle for the breakout (else expiry), and only then
    (3) a free machine may start a new setup on a same-side crossover candle."""
    buy = side == "buy"
    out: List[Setup] = []
    cur: Optional[Setup] = None
    window = max(1, min(int(window), int(max_candles) - 2))
    for k in range(max(1, first), last + 1):
        now_ok = bool(np.isfinite(line[k]))
        both_ok = now_ok and bool(np.isfinite(line[k - 1]))
        if buy:
            wrong_side = now_ok and bool(c[k] < line[k])
            cross_same = both_ok and bool(c[k] > line[k] and c[k - 1] <= line[k - 1])
        else:
            wrong_side = now_ok and bool(c[k] > line[k])
            cross_same = both_ok and bool(c[k] < line[k] and c[k - 1] >= line[k - 1])
        green = bool(c[k] > o[k])
        red = bool(c[k] < o[k])
        if cur is not None:
            if wrong_side or not now_ok:
                cur.outcome, cur.end = "invalidated", k
                out.append(cur)
                cur = None
            elif cur.retest is None:
                retest_colour = red if buy else green
                right_side = bool(c[k] > line[k]) if buy else bool(c[k] < line[k])
                if retest_colour and right_side:
                    cur.retest = k
                    cur.level = float(h[k] if buy else l[k])
                elif k - cur.cross >= window:
                    cur.outcome, cur.end = "no_retest", k
                    out.append(cur)
                    cur = None
            else:
                break_colour = green if buy else red
                broke = bool(h[k] > cur.level) if buy else bool(l[k] < cur.level)
                q = break_fn(k) if (break_colour and broke) else None
                if q is not None:
                    cur.qual, cur.pattern, cur.wick_ratio = q
                    cur.outcome, cur.end = "breakout", k
                    closed_through = bool(c[k] > cur.level) if buy else bool(c[k] < cur.level)
                    cur.break_by = "close" if closed_through else "wick"
                    out.append(cur)
                    cur = None
                elif k - cur.cross >= int(max_candles) - 1:
                    cur.outcome, cur.end = "expired", k
                    out.append(cur)
                    cur = None
        if (cur is None and cross_same and (green if buy else red)
                and (cross_ok is None or bool(cross_ok[k]))):
            cur = Setup(side=side, cross=k)
    if cur is not None:
        out.append(cur)
    return out


def evaluate_cross(side: str, o: np.ndarray, c: np.ndarray, line: np.ndarray,
                   idx: int, cross_ok: Optional[np.ndarray] = None) -> Optional[Setup]:
    """Pure crossover / crossunder check on a single closed candle `idx` (requires idx >= 1).

    Fires ONLY when candle `idx` itself crosses the line in the required candle colour
    (and optional indicator colour `cross_ok`):
      * BUY  (crossover):  c[idx] > o[idx] (green) and c[idx] > line[idx] and c[idx - 1] <= line[idx - 1]
      * SELL (crossunder): c[idx] < o[idx] (red)   and c[idx] < line[idx] and c[idx - 1] >= line[idx - 1]
    No retest or breakout follow-up candles are evaluated."""
    if idx < 1 or idx >= len(c):
        return None
    if not (bool(np.isfinite(line[idx])) and bool(np.isfinite(line[idx - 1]))):
        return None
    if side == "buy":
        crossed = bool(c[idx] > line[idx] and c[idx - 1] <= line[idx - 1])
        colour_ok = bool(c[idx] > o[idx])
    else:
        crossed = bool(c[idx] < line[idx] and c[idx - 1] >= line[idx - 1])
        colour_ok = bool(c[idx] < o[idx])
    if not (crossed and colour_ok):
        return None
    if cross_ok is not None and not bool(cross_ok[idx]):
        return None
    return Setup(side=side, cross=idx, outcome="breakout", end=idx, break_by="close")


@dataclass
class Ema21Signal:
    pair: str
    side: str
    key: str
    ts: int                      # alert (breakout) candle open time
    price: float                 # alert candle close
    cross_ts: int
    retest_ts: int
    level: float
    break_by: str
    qual: str
    pattern: str
    wick_ratio: float
    candles_cross_to_retest: int
    candles_retest_to_break: int
    ema_cross: float             # line value at the crossover candle
    ema_retest: float
    ema_break: float
    cross_close: float
    retest_close: float
    retest_extreme: float        # retest low (BUY) / high (SELL): shows whether the wick dipped through the line
    break_extreme: float         # alert candle high (BUY) / low (SELL)
    line: str = "ema21"
    gate: Optional[Dict[str, Any]] = None

    @property
    def spec(self) -> LineSpec:
        return LINES[self.line]


def _sides() -> List[str]:
    out: List[str] = []
    if cfg.EMA21_RETEST_BUY_ENABLED:
        out.append("buy")
    if cfg.EMA21_RETEST_SELL_ENABLED:
        out.append("sell")
    return out


def _clean_start(o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray, start: int, i: int) -> int:
    """First index after the most recent corrupt candle inside [start, i] (start itself when all
    are clean). A corrupt candle is non-finite, non-positive or has an impossible OHLC order;
    the lines are recursive, so nothing before it may feed the setup."""
    sl = slice(start, i + 1)
    oo, hh, ll, cc = o[sl], h[sl], l[sl], c[sl]
    with np.errstate(invalid="ignore"):
        good = (np.isfinite(oo) & np.isfinite(hh) & np.isfinite(ll) & np.isfinite(cc)
                & (oo > 0) & (hh > 0) & (ll > 0) & (cc > 0)
                & (ll <= oo) & (ll <= cc) & (hh >= oo) & (hh >= cc))
    bad = np.flatnonzero(~good)
    return start if bad.size == 0 else start + int(bad[-1]) + 1

# ── the lines ─────────────────────────────────────────────────────────────
LineInputs = Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]


def _cirrus_lines(cr: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    top = np.where(cr["valid"], np.maximum(cr["filtx1"], cr["filtx12"]), np.nan)
    bot = np.where(cr["valid"], np.minimum(cr["filtx1"], cr["filtx12"]), np.nan)
    return top, bot


def line_inputs(name: str, o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray,
                ts: np.ndarray, v: np.ndarray, pd_5m: Any) -> Optional[LineInputs]:
    """(buy_line, sell_line, buy_cross_ok, sell_cross_ok), every array aligned with the 15m slice
    it was given. None when the line cannot be built (5m data missing). The *_cross_ok arrays are
    extra conditions on the crossover candle only."""
    if name == "ema21":
        ema = np.asarray(ema_loop_pine(c, float(cfg.EMA21_RETEST_PERIOD)), dtype=np.float64)
        return ema, ema, None, None
    if name == "vwap":
        vw = np.asarray(calculate_vwap_numpy(h, l, c, v, ts), dtype=np.float64)
        return vw, vw, None, None
    if name == "flow":
        direction, ln = calculate_dynamic_flow_ribbon_numpy(
            h, l, c, cfg.DYNAMIC_FLOW_FACTOR, cfg.DYNAMIC_FLOW_BASIS_LENGTH, cfg.DYNAMIC_FLOW_DIST_LENGTH)
        d = np.asarray(direction, dtype=np.float64)
        ln = np.asarray(ln, dtype=np.float64)
        # ribbon colour: -1 = green (bullish), +1 = red (bearish), as in gates.py
        return ln, ln, np.isclose(d, -1.0, atol=1e-9), np.isclose(d, 1.0, atol=1e-9)
    if name == "cirrus":
        args = (cfg.CIRRUS_X1, cfg.CIRRUS_X2, cfg.CIRRUS_X3, cfg.CIRRUS_X4, cfg.CIRRUS_MIN_GAP_PCT)
        if str(cfg.CIRRUS_CROSS_TF) == "15m":
            cr = calculate_cirrus_cloud_numpy(c, *args)
            top, bot = _cirrus_lines(cr)
            return top, bot, np.asarray(cr["trend_up"], dtype=bool), np.asarray(cr["trend_dn"], dtype=bool)
        if pd_5m is None or len(pd_5m) == 0:
            return None
        ts5 = normalize_timestamp_array(pd_5m.ts)
        c5 = np.asarray(pd_5m.close, dtype=np.float64)
        cr = calculate_cirrus_cloud_numpy(c5, *args)
        top5, bot5 = _cirrus_lines(cr)
        want = normalize_timestamp_array(ts) + 600          # the last 5m bar inside each 15m candle
        pos = np.searchsorted(ts5, want)
        pos_c = np.minimum(pos, len(ts5) - 1)
        match = (pos < len(ts5)) & (ts5[pos_c] == want)
        top = np.where(match, top5[pos_c], np.nan)
        bot = np.where(match, bot5[pos_c], np.nan)
        up = match & np.asarray(cr["trend_up"], dtype=bool)[pos_c]
        dn = match & np.asarray(cr["trend_dn"], dtype=bool)[pos_c]
        return top, bot, up, dn
    return None


def detect_signals(pair: str, pd_15m: Any, pd_5m: Any, i: int,
                   lines: Optional[List[str]] = None) -> List[Ema21Signal]:
    """Signals whose BREAKOUT candle is closed candle `i` (the last closed 15m candle), for every
    enabled line and side. Never raises on bad data: a missing, gapped or corrupt candle, or too
    little history, just gives []. The caller must have run the gate stage for this pair and candle
    (passes_legacy_common_wick reads its snapshot)."""
    sides = _sides()
    lines = enabled_lines() if lines is None else lines
    if not sides or not lines or pd_15m is None or len(pd_15m) == 0 or i < 0 or i >= len(pd_15m.ts):
        return []
    start0 = contiguous_start(pd_15m.ts, i, int(cfg.EMA21_RETEST_HISTORY_BARS))
    o_all = np.asarray(pd_15m.open, dtype=np.float64)
    h_all = np.asarray(pd_15m.high, dtype=np.float64)
    l_all = np.asarray(pd_15m.low, dtype=np.float64)
    c_all = np.asarray(pd_15m.close, dtype=np.float64)
    start = _clean_start(o_all, h_all, l_all, c_all, start0, i)
    if start > i or i - start + 1 < int(cfg.EMA21_RETEST_MIN_HISTORY_BARS):
        return []
    o, h, l, c = (a[start: i + 1] for a in (o_all, h_all, l_all, c_all))
    ts = np.asarray(pd_15m.ts[start: i + 1], dtype=np.int64)
    v = np.asarray(pd_15m.volume[start: i + 1], dtype=np.float64)
    last = len(c) - 1
    window = int(cfg.EMA21_RETEST_WINDOW_CANDLES)
    max_candles = int(cfg.EMA21_RETEST_MAX_CANDLES)
    first = max(1, last - (max_candles + 6))
    max_wick = float(Constants.MIN_WICK_RATIO)
    # One reversal-pattern call per candle and side, shared by every line.
    pat_cache: Dict[Tuple[int, bool], Tuple[bool, str]] = {}

    def _pattern(k: int, buy_side: bool) -> Tuple[bool, str]:
        got = pat_cache.get((k, buy_side))
        if got is None:
            try:
                rb, rs, nm, _leg = detect_reversal_candle_pattern_with_context(pd_15m, start + k)
                hit = bool(rb if buy_side else rs)
                got = (hit, str(nm or "") if hit else "")
            except Exception as exc:                     # a detector fault must not lose the wick route
                logger.debug(f"[{pair}] line-retest pattern detector failed: {exc!r}")
                got = (False, "")
            pat_cache[(k, buy_side)] = got
        return got

    out: List[Ema21Signal] = []
    for name in lines:
        spec = LINES[name]
        try:
            inp = line_inputs(name, o, h, l, c, ts, v, pd_5m)
        except Exception as exc:
            logger.warning(f"[{pair}] {spec.label} retest line failed: {exc!r}")
            continue
        if inp is None:
            continue
        buy_line, sell_line, ok_buy, ok_sell = inp
        if name == "ema21" and not np.all(np.isfinite(buy_line[max(0, last - 40):])):
            continue                                     # EMA not settled / corrupt: skip this line

        for side in sides:
            buy = side == "buy"
            line_arr = buy_line if buy else sell_line
            cross_ok = ok_buy if buy else ok_sell
            if spec.mode == "cross":
                if name == "vwap" and cfg.VWAP_CROSS_SKIP_FIRST_CANDLE and int(ts[last]) % 86400 == 0:
                    continue                             # previous value is yesterday's VWAP
                s = evaluate_cross(side, o, c, line_arr, last, cross_ok)
                if s is None:
                    continue
                ok_g, _why, gate_detail = passes_legacy_common_wick(pair, side, pd_15m, i)
                if not ok_g:
                    continue
                ratio = wick_ratio(float(o[last]), float(h[last]), float(l[last]), float(c[last]), side)
                line_val = float(line_arr[last])
                out.append(Ema21Signal(
                    pair=pair, side=side, key=spec.keys[side], ts=int(ts[last]), price=float(c[last]),
                    cross_ts=int(ts[last]), retest_ts=0, level=line_val,
                    break_by=s.break_by, qual="", pattern="",
                    wick_ratio=float(ratio) if ratio is not None else float("nan"),
                    candles_cross_to_retest=0, candles_retest_to_break=0,
                    ema_cross=line_val, ema_retest=float("nan"),
                    ema_break=line_val,
                    cross_close=float(c[last]), retest_close=float("nan"),
                    retest_extreme=float("nan"),
                    break_extreme=float(h[last] if buy else l[last]),
                    line=name, gate=gate_detail))
                continue

            def break_fn(k: int, _buy: bool = buy, _side: str = side) -> Optional[Tuple[str, str, float]]:
                ratio = wick_ratio(float(o[k]), float(h[k]), float(l[k]), float(c[k]), _side)
                wick_ok = ratio is not None and ratio <= max_wick
                pat, nm = _pattern(k, _buy)
                if not (wick_ok or pat):
                    return None
                q = "both" if (wick_ok and pat) else ("pattern" if pat else "wick")
                return q, nm, float(ratio) if ratio is not None else float("nan")

            setups = evaluate_side(side, o, h, l, c, line_arr, first, last, break_fn, window,
                                   max_candles, cross_ok)
            for s in setups:
                if s.outcome != "breakout" or s.end != last or s.retest is None:
                    continue
                ok_g, _why, gate_detail = passes_legacy_common_wick(pair, side, pd_15m, i)
                if not ok_g:
                    continue
                r = s.retest
                out.append(Ema21Signal(
                    pair=pair, side=side, key=spec.keys[side], ts=int(ts[last]), price=float(c[last]),
                    cross_ts=int(ts[s.cross]), retest_ts=int(ts[r]), level=float(s.level),
                    break_by=s.break_by, qual=s.qual, pattern=s.pattern, wick_ratio=float(s.wick_ratio),
                    candles_cross_to_retest=int(r - s.cross), candles_retest_to_break=int(last - r),
                    ema_cross=float(line_arr[s.cross]), ema_retest=float(line_arr[r]),
                    ema_break=float(line_arr[last]),
                    cross_close=float(c[s.cross]), retest_close=float(c[r]),
                    retest_extreme=float(l[r] if buy else h[r]),
                    break_extreme=float(h[last] if buy else l[last]),
                    line=name, gate=gate_detail))
    return out
