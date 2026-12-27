"""sr_dynamic - Support / Resistance levels of "Support Resistance - Dynamic v2"
(LonesomeTheBlue, Pine v5), independent of the 1H/4H zones in sr_channel.py. The levels are built
on the 15m chart and, as the script does on a 1H or 4H chart, on 1H and 4H candles; the events are
always judged on the last closed 15m candle.

Pure computation: no Redis, no Telegram, no files. alerts.py does the wiring.

As in the script: when a pivot high or low is confirmed (`period` candles after it), its value
joins the newest `max_pivots` (only the high when both confirm on one candle) and the levels are
rebuilt from them with the 300-candle range of that candle. Between confirmations the levels do
not change. Each pivot seeds a cluster that widens over the others, newest first; selection is
the script's check_sr / find_loc, including that two selected levels can overlap.

Added for the bot: each level keeps its member pivots and when it first appeared, and the
midpoint is rounded to a tick inferred from the prices (the bot holds no tick size).

A level is the script's line (the rounded midpoint). Around it sits a small band of
`buffer_atr` x 15m ATR on each side, fixed when the levels are rebuilt; 0 leaves a bare line.
Events on the last closed candle:
  breakout  one candle: the previous close is beyond one side of the band, this close beyond
            the other. A close inside the band first means no breakout.
  retest    after such a breakout, price wicks back into the band and closes outside it.
  bounce    price approaches from outside, touches the band and closes outside it.
A close past the line (not a wick) switches off that side's retest and bounce until a new
break through the band. Closes from before a level existed are ignored for this.
"""
from __future__ import annotations

import json
from bisect import bisect_right
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from sr_channel import (
    BOUNCE, BUY, CROSS, RETEST, SELL, Hit, _from_outside, _half_held, atr_rma, pivot_flags,
)
RANGE_BARS = 300                  # ta.highest(300) / ta.lowest(300)
H1_SEC = 3600
H4_SEC = 14400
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
    buffer_atr: float = 0.25          # half-width of the band around the line, x 15m ATR
    atr_len: int = 14
    loopback: int = 290               # how long after a breakout it can still be retested
    touch_pct: float = 0.0            # how far (%) short of the band a wick still counts
    # Event filters (bot-only; Pine alerts on every selected midline)
    max_event_atr: float = 3.0        # ignore a level whose mid is farther than this x 15m ATR from close; 0 = off
    max_per_side: int = 2             # at most this many nearest levels per side may alert; 0 = all

@dataclass(frozen=True)
class Pivot:
    value: float
    is_high: bool
    origin_ts: int                # open time of the pivot candle
    confirmed_ts: int             # open time of the candle that confirmed it
    bar: int                      # index of the confirming candle


@dataclass(frozen=True)
class Cluster:
    hi: float
    lo: float
    strength: int
    members: Tuple[int, ...]      # indices into the pivot list given to select()


@dataclass(frozen=True)
class Level:
    hi: float
    lo: float
    mid: float
    strength: int
    pivot_ts: Tuple[int, ...]     # origin times of the member pivots, newest first
    born_ts: int                  # first rebuild of an unbroken run with an overlapping level
    updated_ts: int
    top: float                    # mid plus the buffer
    bot: float                    # mid minus the buffer


@dataclass(frozen=True)
class Snapshot:
    """The levels from candle `bar` until the next pivot confirmation."""
    bar: int
    width: float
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
                     ts: np.ndarray, params: Params) -> List[Pivot]:
    """The values the script stores, oldest first: at most one per confirming candle."""
    if params.source == CLOSE_OPEN:
        upper, lower = np.maximum(c, o), np.minimum(c, o)
    else:
        upper, lower = h, l
    period = params.period
    highs = pivot_flags(upper, period, period, True)
    lows = pivot_flags(lower, period, period, False)
    out: List[Pivot] = []
    for src in np.flatnonzero(highs | lows):
        is_high = bool(highs[src])                              # Pine: ph ? ph : pl
        bar = int(src) + period
        out.append(Pivot(float(upper[src] if is_high else lower[src]), is_high,
                         int(ts[src]), int(ts[bar]), bar))
    return out


def _cluster(values: Sequence[float], seed: int, width: float) -> Cluster:
    """The script's get_sr_vals(); `values` are newest first."""
    lo = hi = values[seed]
    members: List[int] = []
    for y, value in enumerate(values):
        spread = hi - value if value <= lo else value - lo
        if spread <= width:
            if value <= hi:
                lo = min(lo, value)
            else:
                hi = max(hi, value)
            members.append(y)
    return Cluster(hi, lo, len(members), tuple(members))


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
    """Level sets at every pivot confirmation in CLOSED candles. Depends on nothing stored, and
    a candle never changes what earlier candles produced. Bad input gives no levels."""
    if not valid_candles(o, h, l, c, ts):
        return []
    pivots = confirmed_pivots(o, h, l, c, ts, params)
    if not pivots:
        return []
    tick = infer_tick(np.concatenate((o, h, l, c)))
    out: List[Snapshot] = []
    previous: Tuple[Level, ...] = ()
    atr = atr_rma(h, l, c, params.atr_len)
    for count, pivot in enumerate(pivots, start=1):
        stored = pivots[max(count - params.max_pivots, 0):count][::-1]
        width = channel_width(h, l, pivot.bar, params)
        clusters = (select([p.value for p in stored], width, params.max_levels,
                           params.min_strength) if width > 0 else [])
        levels: List[Level] = []
        raw = float(atr[pivot.bar]) * params.buffer_atr
        half = round_to_tick(raw, tick) if np.isfinite(raw) else 0.0
        for cl in clusters:
            born = [x.born_ts for x in previous if x.lo <= cl.hi and cl.lo <= x.hi]
            mid = round_to_tick((cl.hi + cl.lo) / 2.0, tick)
            levels.append(Level(
                cl.hi, cl.lo, mid, cl.strength,
                tuple(stored[m].origin_ts for m in cl.members),
                min(born, default=pivot.confirmed_ts), pivot.confirmed_ts,
                round_to_tick(mid + half, tick), round_to_tick(mid - half, tick)))
        previous = tuple(levels)
        out.append(Snapshot(pivot.bar, width, previous))
    return out


def levels_at(snapshots: Sequence[Snapshot], bar: int) -> Tuple[Level, ...]:
    """The levels on the chart at the close of candle `bar`."""
    i = bisect_right([s.bar for s in snapshots], bar)
    return snapshots[i - 1].levels if i else ()

# Per pair for the current run: {"1H": levels, "4H": levels}, filled by macd_unified before the
# pairs are evaluated. A pair or timeframe that is missing has no SR Dynamic events on it.
HTF: Dict[str, Dict[str, Tuple[Level, ...]]] = {}


def htf_levels(o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray, ts: np.ndarray,
               last_open: int, params: Params) -> Optional[Tuple[Level, ...]]:
    """The levels a chart of this series shows at the close of its candle that opened at
    `last_open`; candles after it (the forming one) are left out. None when that candle is
    missing; () when the history gives no levels. Gaps in the series are kept, as on a chart."""
    ts = np.asarray(ts, dtype=np.int64)
    end = int(np.searchsorted(ts, last_open, side="right"))
    if end == 0 or int(ts[end - 1]) != last_open:
        return None
    cut = slice(0, end)
    return levels_at(replay(o[cut], h[cut], l[cut], c[cut], ts[cut], params), end - 1)


def levels_to_json(levels: Sequence[Level]) -> str:
    return json.dumps([[x.hi, x.lo, x.mid, x.strength, list(x.pivot_ts), x.born_ts, x.updated_ts,
                        x.top, x.bot] for x in levels])


def levels_from_json(raw: str) -> Tuple[Level, ...]:
    return tuple(Level(float(r[0]), float(r[1]), float(r[2]), int(r[3]), tuple(int(t) for t in r[4]),
                       int(r[5]), int(r[6]), float(r[7]), float(r[8])) for r in json.loads(raw))

def _last_break(c: np.ndarray, first: int, last: int, lo: float, hi: float, is_buy: bool) -> int:
    """The newest candle in [first, last] that broke through the band by itself; -1 if none."""
    first = max(first, 1)
    if last < first:
        return -1
    before, now = c[first - 1:last], c[first:last + 1]
    broke = (before < lo) & (now > hi) if is_buy else (before > hi) & (now < lo)
    found = np.flatnonzero(broke)
    return first + int(found[-1]) if found.size else -1

def scan(o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray, ts: np.ndarray, i: int,
         params: Params, *, buy: bool, sell: bool,
         htf: Optional[Mapping[str, Sequence[Level]]] = None) -> List[Hit]:
    """Every raw event on closed candle `i` for the wanted sides (marks not applied yet).
    Candle colour, wick and trend conditions are applied by the caller.
    `htf` maps a timeframe name ("1H", "4H") to that timeframe's levels; they are judged on the
    same 15m candle as the 15m levels."""
    if i < 1:
        return []
    o, h, l, c, ts = o[:i + 1], h[:i + 1], l[:i + 1], c[:i + 1], ts[:i + 1].astype(np.int64)
    out = _events(levels_at(replay(o, h, l, c, ts, params), i), "15m", h, l, c, ts, i, params, buy, sell)
    for tfs, levels in (htf or {}).items():
        out += _events(levels, tfs, h, l, c, ts, i, params, buy, sell)
    return out

def _near_levels(levels: Sequence[Level], close: float, atr: float,
                 params: Params) -> List[Level]:
    """Levels allowed to raise events: within max_event_atr of close, then nearest max_per_side
    above and below. Empty atr / zero limits keep every level (Pine behaviour)."""
    if not levels:
        return []
    scored = sorted(levels, key=lambda x: abs(x.mid - close))
    if params.max_event_atr > 0 and np.isfinite(atr) and atr > 0:
        reach = atr * params.max_event_atr
        scored = [x for x in scored if abs(x.mid - close) <= reach]
    if params.max_per_side <= 0:
        return scored
    above: List[Level] = []
    below: List[Level] = []
    for x in scored:
        if x.mid >= close:
            if len(above) < params.max_per_side:
                above.append(x)
        else:
            if len(below) < params.max_per_side:
                below.append(x)
        if len(above) >= params.max_per_side and len(below) >= params.max_per_side:
            break
    return above + below


def _events(levels: Sequence[Level], tfs: str, h: np.ndarray, l: np.ndarray, c: np.ndarray,
            ts: np.ndarray, i: int, params: Params, buy: bool, sell: bool) -> List[Hit]:
    """The events of closed candle `i` against one set of levels (15m closes, whatever the
    timeframe the levels come from). Far levels are dropped before event checks so alerts
    stay near price (unlike the Pine script, which watches every selected midline)."""
    now, now_ts = float(c[i]), int(ts[i])
    high, low = float(h[i]), float(l[i])
    tol = params.touch_pct / 100.0
    atr = float(atr_rma(h, l, c, params.atr_len)[i])
    levels = _near_levels(levels, now, atr, params)
    out: List[Hit] = []
    for side, want in ((BUY, buy), (SELL, sell)):
        if not want:
            continue
        is_buy = side == BUY
        for level in levels:
            lo, hi, mid = level.bot, level.top, level.mid
            if not (now > hi if is_buy else now < lo):
                continue
            if _last_break(c, i, i, lo, hi, is_buy) == i:
                # The breakout candle is never also a retest or bounce of this level.
                out.append(Hit(CROSS, side, lo, hi, now_ts, level.strength, tfs))
                continue
            if not (low <= hi * (1 + tol) if is_buy else high >= lo * (1 - tol)):
                continue
            born = int(np.searchsorted(ts, level.born_ts))
            k = _last_break(c, max(born, i - params.loopback), i - 1, lo, hi, is_buy)
            if k >= 0:
                since = c[k + 1:i + 1]
                if not np.any(since < mid if is_buy else since > mid):
                    out.append(Hit(RETEST, side, lo, hi, int(ts[k]), level.strength, tfs))
            if _from_outside(c, i, lo, hi, is_buy) and _half_held(c[born:], i - born, lo, hi, is_buy):
                out.append(Hit(BOUNCE, side, lo, hi, now_ts, level.strength, tfs))
    return out