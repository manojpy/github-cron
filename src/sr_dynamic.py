"""sr_dynamic - "Support Resistance - Dynamic v2" (LonesomeTheBlue, Pine v5) on 15m candles.

The levels are a straight port of the script: lines (the rounded middle of each pivot cluster),
no band. Events on the last closed candle:
  breakout  the script's alerts: close[1] <= line and close > line (SELL mirrored).
  retest    bot event: after such a breakout, the wick comes back to the line and the candle
            closes on the breakout side again.
  bounce    bot event: price approaches from one side, the wick touches the line and the
            candle closes back on that side.
A close past the line switches off that side's retest and bounce until a new break. Closes
from before a line existed are ignored for this.

As in the script: when a pivot high or low is confirmed (`period` candles after it), its value
joins the newest `max_pivots` (only the high when both confirm on one candle) and the levels are
rebuilt from them with the 300-candle range of that candle. Between confirmations they do not
change. The script's mintick is inferred from the prices (the bot holds no tick size).

Pure computation: no Redis, no Telegram, no files. alerts.py does the wiring.
"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np

from sr_channel import (
    BOUNCE, BUY, CROSS, RETEST, SELL, Hit, _from_outside, _half_held, pivot_flags,
)

RANGE_BARS = 300                  # ta.highest(300) / ta.lowest(300)
TF_LABEL = "15m"
HIGH_LOW = "high_low"
CLOSE_OPEN = "close_open"
MAX_DECIMALS = 10


@dataclass(frozen=True)
class Params:
    period: int = 10
    source: str = HIGH_LOW
    max_pivots: int = 20
    width_pct: float = 10.0
    max_levels: int = 5
    min_strength: int = 2
    loopback: int = 290           # how long after a breakout it can still be retested


@dataclass(frozen=True)
class Pivot:
    value: float
    bar: int                      # index of the confirming candle


@dataclass(frozen=True)
class Cluster:
    hi: float
    lo: float
    strength: int


@dataclass(frozen=True)
class Level:
    mid: float                    # the script's line
    strength: int
    hi: float                     # pivot range behind the line, only to follow it across rebuilds
    lo: float
    born_ts: int                  # first rebuild of an unbroken run with an overlapping range


@dataclass(frozen=True)
class Snapshot:
    """The levels from candle `bar` until the next pivot confirmation."""
    bar: int
    levels: Tuple[Level, ...]


def valid_candles(o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray,
                  ts: np.ndarray) -> bool:
    n = len(c)
    if n == 0 or any(len(a) != n for a in (o, h, l, ts)):
        return False
    if not all(np.all(np.isfinite(a)) and np.all(a > 0) for a in (o, h, l, c)):
        return False
    return bool(np.all(h >= l) and np.all(np.diff(ts) > 0))


def infer_tick(prices: np.ndarray) -> float:
    """The coarsest power of ten that every price is a multiple of."""
    values = np.asarray(prices, dtype=float)
    for decimals in range(MAX_DECIMALS + 1):
        scaled = values * 10.0 ** decimals
        if np.all(np.abs(scaled - np.round(scaled)) <= np.maximum(np.abs(scaled), 1.0) * 1e-9):
            return float(10.0 ** -decimals)
    return float(10.0 ** -MAX_DECIMALS)


def round_to_tick(value: float, tick: float) -> float:
    """Pine math.round_to_mintick (halves round up)."""
    decimals = max(int(round(-np.log10(tick))), 0)
    return round(float(np.floor(value / tick + 0.5 + 1e-9)) * tick, decimals)


def confirmed_pivots(o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray,
                     params: Params) -> List[Pivot]:
    """The values the script stores, oldest first: at most one per confirming candle."""
    if params.source == CLOSE_OPEN:
        upper, lower = np.maximum(c, o), np.minimum(c, o)
    else:
        upper, lower = h, l
    period = params.period
    highs = pivot_flags(upper, period, period, True)
    lows = pivot_flags(lower, period, period, False)
    return [Pivot(float(upper[src] if highs[src] else lower[src]), int(src) + period)  # ph ? ph : pl
            for src in np.flatnonzero(highs | lows)]


def _cluster(values: Sequence[float], seed: int, width: float) -> Cluster:
    """The script's get_sr_vals(); `values` are newest first."""
    lo = hi = values[seed]
    count = 0
    for value in values:
        spread = hi - value if value <= lo else value - lo
        if spread <= width:
            if value <= hi:
                lo = min(lo, value)
            else:
                hi = max(hi, value)
            count += 1
    return Cluster(hi, lo, count)


def select(values: Sequence[float], width: float, max_levels: int,
           min_strength: int) -> List[Cluster]:
    """The script's selection loop over all seeds, strongest first. `values` are newest first."""
    out: List[Cluster] = []
    for seed in range(len(values)):
        new = _cluster(values, seed, width)
        keep = True
        for i, old in enumerate(out):                           # check_sr(): first overlap only
            if new.lo <= old.hi <= new.hi or new.lo <= old.lo <= new.hi:
                if new.strength >= old.strength:
                    del out[i]
                else:
                    keep = False
                break
        if not keep:
            continue
        loc = len(out)                                          # find_loc()
        while loc > 0 and new.strength > out[loc - 1].strength:
            loc -= 1
        if loc < max_levels and new.strength >= min_strength:
            out.insert(loc, new)
            del out[max_levels:]
    return out


def channel_width(h: np.ndarray, l: np.ndarray, bar: int, params: Params) -> float:
    """Widest allowed cluster at `bar`; 0 when there is not enough history or no range."""
    first = bar - RANGE_BARS + 1
    if first < 0:
        return 0.0
    span = float(np.max(h[first:bar + 1])) - float(np.min(l[first:bar + 1]))
    return max(span * params.width_pct / 100.0, 0.0)


def replay(o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray, ts: np.ndarray,
           params: Params) -> List[Snapshot]:
    """Level sets at every pivot confirmation in CLOSED candles. Bad input gives no levels."""
    if not valid_candles(o, h, l, c, ts):
        return []
    pivots = confirmed_pivots(o, h, l, c, params)
    if not pivots:
        return []
    tick = infer_tick(np.concatenate((o, h, l, c)))
    out: List[Snapshot] = []
    previous: Tuple[Level, ...] = ()
    for count, pivot in enumerate(pivots, start=1):
        stored = [p.value for p in pivots[max(count - params.max_pivots, 0):count][::-1]]
        width = channel_width(h, l, pivot.bar, params)
        clusters = select(stored, width, params.max_levels, params.min_strength) if width > 0 else []
        levels: List[Level] = []
        for cl in clusters:
            born = [x.born_ts for x in previous if x.lo <= cl.hi and cl.lo <= x.hi]
            levels.append(Level(round_to_tick((cl.hi + cl.lo) / 2.0, tick), cl.strength,
                                cl.hi, cl.lo, min(born, default=int(ts[pivot.bar]))))
        previous = tuple(levels)
        out.append(Snapshot(pivot.bar, previous))
    return out


def levels_at(snapshots: Sequence[Snapshot], bar: int) -> Tuple[Level, ...]:
    """The levels on the chart at the close of candle `bar`."""
    i = bisect_right([s.bar for s in snapshots], bar)
    return snapshots[i - 1].levels if i else ()


def _last_break(c: np.ndarray, first: int, last: int, line: float, is_buy: bool) -> int:
    """The newest candle in [first, last] that broke the line, by the script's rule; -1 if none."""
    first = max(first, 1)
    if last < first:
        return -1
    before, now = c[first - 1:last], c[first:last + 1]
    broke = (before <= line) & (now > line) if is_buy else (before >= line) & (now < line)
    found = np.flatnonzero(broke)
    return first + int(found[-1]) if found.size else -1


def scan(o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray, ts: np.ndarray, i: int,
         params: Params, *, buy: bool, sell: bool) -> List[Hit]:
    """Every raw event on closed candle `i` for the wanted sides (marks not applied yet).
    A hit's lo and hi are both the line. Candle colour, wick and trend conditions are applied
    by the caller."""
    if i < 1:
        return []
    n = i + 1
    h, l, c, ts = h[:n], l[:n], c[:n], ts[:n].astype(np.int64)
    levels = levels_at(replay(o[:n], h, l, c, ts, params), i)
    now, now_ts, high, low = float(c[i]), int(ts[i]), float(h[i]), float(l[i])
    out: List[Hit] = []
    for side, want in ((BUY, buy), (SELL, sell)):
        if not want:
            continue
        is_buy = side == BUY
        for x in levels:
            line = x.mid
            if not (now > line if is_buy else now < line):
                continue
            if _last_break(c, i, i, line, is_buy) == i:
                # The breakout candle is never also a retest or bounce of this line.
                out.append(Hit(CROSS, side, line, line, now_ts, x.strength, TF_LABEL))
                continue
            if not (low <= line if is_buy else high >= line):
                continue
            born = int(np.searchsorted(ts, x.born_ts))
            k = _last_break(c, max(born, i - params.loopback), i - 1, line, is_buy)
            if k >= 0:
                since = c[k + 1:n]
                if not np.any(since < line if is_buy else since > line):
                    out.append(Hit(RETEST, side, line, line, int(ts[k]), x.strength, TF_LABEL))
            if _from_outside(c, i, line, line, is_buy) and _half_held(c[born:], i - born, line, line, is_buy):
                out.append(Hit(BOUNCE, side, line, line, now_ts, x.strength, TF_LABEL))
    return out
