"""sr_channel - 1H / 4H Support / Resistance zones, evaluated on closed 15m candles
(level method of "Auto Multi-Timeframe S/R Zones" by Pineify; events are the bot's own).

Pure computation: no Redis, no Telegram, no files. alerts.py does the wiring and
macd_unified.py supplies the 4H pivots (H4_PIVOTS).

Levels: pivots of CLOSED 1H candles (built from complete hours of the 15m data) and CLOSED 4H
candles. A pivot is usable only from the close of its last right-hand candle. Zones are built
4H first, newest pivot first: the first pivot fixes the level, later (older) pivots of the same
kind within MERGE x ATR only add strength. The level is never averaged, so a shorter history
can drop an old zone but cannot move one. The only thing that cannot be rebuilt is which zones
already alerted ("marks"); alerts.py stores those in the pair-state hash.

A zone's role is the side of the last 15m close outside it. Events on the last closed candle:
  cross   close not inside any zone; price came from the other side of this zone, directly or
          with one close inside it.
  retest  an earlier break flipped a zone; this candle dips back to it and closes outside.
  bounce  price approaches an intact zone from outside, touches it and closes outside.
A close (not a wick) past the middle of a zone switches off that side's retest and bounce on it.
It stays off, even if price recovers, until a new break: a close beyond the far edge and then
a close out through the near edge.
"""
from __future__ import annotations

import json

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

BAR_SEC = 900
H1_SEC = 3600
H4_SEC = 14400
CROSS_MAX_CANDLES = 2     # a Breakout may take one candle, or two with the first closing inside

BOUNCE, RETEST, CROSS = "bounce", "retest", "cross"
BUY, SELL = "buy", "sell"


@dataclass(frozen=True)
class Params:
    left: int = 8
    right: int = 8
    atr_len: int = 14
    width_atr: float = 0.25           # zone half-width, x ATR of the pivot's own timeframe
    merge_atr: float = 1.5            # merge reach, x ATR of the zone's first pivot
    htf_bars: int = 250               # a pivot older than this many of its own candles is dropped
    loopback: int = 290               # 15m candles: how long a break can be retested / a mark lives
    rearm_pct: float = 0.5
    touch_pct: float = 0.0

    @property
    def min_bars(self) -> int:
        return max(self.left + self.right + 1, self.atr_len + self.right + 1)


@dataclass(frozen=True)
class Pivot:
    tf_sec: int
    is_high: bool
    origin_ts: int                    # open time of the pivot candle
    available_ts: int                 # close time of the confirming candle
    price: float
    atr: float                        # ATR of this timeframe at the confirming candle


# 4H pivots per pair for the current run. None / missing = 4H unavailable (1H zones only).
H4_PIVOTS: Dict[str, Optional[List[Pivot]]] = {}


@dataclass(frozen=True)
class Channel:
    hi: float
    lo: float
    strength: int                     # pivots merged into the zone
    tfs: str                          # "1H", "4H" or "1H+4H"

    @property
    def mid(self) -> float:
        return (self.hi + self.lo) / 2.0

    def relation(self, close: float) -> str:
        if self.lo > close:
            return "resistance"
        if self.hi < close:
            return "support"
        return "inside"


@dataclass(frozen=True)
class Hit:
    mode: str                         # BOUNCE | RETEST | CROSS
    side: str                         # BUY | SELL
    lo: float
    hi: float
    mark_ts: int                      # bounce/cross: this candle; retest: the breaking candle
    strength: int
    tfs: str = ""

    @property
    def mid(self) -> float:
        return (self.hi + self.lo) / 2.0


@dataclass(frozen=True)
class _Zone:
    lo: float
    hi: float
    break_bar: int
    support: bool                     # role after the break
    strength: int
    tfs: str


def pivot_flags(values: np.ndarray, left: int, right: int, is_high: bool) -> np.ndarray:
    """ok[c] is True when bar c is a pivot, with Pine's tie rule: an equal value on the left
    is allowed, an equal value on the right is not. Low pivots are the mirror image."""
    n = len(values)
    ok = np.zeros(n, dtype=bool)
    if n < left + right + 1:
        return ok
    v = values if is_high else -values
    win: Any = np.lib.stride_tricks.sliding_window_view(v, left + right + 1)
    centre = win[:, left]
    ok[left:n - right] = ((centre >= win[:, :left].max(axis=1))
                          & (centre > win[:, left + 1:].max(axis=1)))
    return ok


def atr_rma(h: np.ndarray, l: np.ndarray, c: np.ndarray, length: int) -> np.ndarray:
    """Pine ta.atr: RMA of the true range, seeded with its simple average."""
    out = np.full(len(c), np.nan)
    if len(c) < length:
        return out
    prev = np.r_[c[0], c[:-1]]
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev), np.abs(l - prev)))
    value = float(tr[:length].mean())
    out[length - 1] = value
    for i in range(length, len(c)):
        value = (value * (length - 1) + float(tr[i])) / length
        out[i] = value
    return out


def htf_pivots(h: np.ndarray, l: np.ndarray, c: np.ndarray, ts: np.ndarray, tf_sec: int,
               params: Params) -> List[Pivot]:
    """Confirmed pivots of one series of CLOSED candles (ts = open time)."""
    atr = atr_rma(h, l, c, params.atr_len)
    out: List[Pivot] = []
    for is_high, values in ((True, h), (False, l)):
        flags: Any = np.flatnonzero(pivot_flags(values, params.left, params.right, is_high))
        for k in flags:
            conf = int(k) + params.right
            a = float(atr[conf])
            if np.isfinite(a) and a > 0:
                out.append(Pivot(tf_sec, is_high, int(ts[k]), int(ts[conf]) + tf_sec,
                                 float(values[k]), a))
    return sorted(out, key=lambda p: (p.available_ts, p.origin_ts, p.is_high))


def contiguous_tail(ts: np.ndarray, tf_sec: int, last_open: int) -> Optional[slice]:
    """The unbroken run of candles that ends with the one opening at `last_open`, or None when
    that candle is missing. Later (forming) candles are left out."""
    found: Any = np.flatnonzero(ts == last_open)
    if found.size == 0:
        return None
    end = int(found[-1])
    breaks: Any = np.flatnonzero(np.diff(ts[:end + 1]) != tf_sec)
    start = int(breaks[-1]) + 1 if breaks.size else 0
    return slice(start, end + 1)


def h1_from_15m(h: np.ndarray, l: np.ndarray, c: np.ndarray, ts: np.ndarray
                ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """(high, low, close, ts) of the closed 1H candles, from closed 15m candles. Only hours with
    all four candles count; a gap ends the usable history. None when the latest closed hour is
    incomplete."""
    hours = ts - ts % H1_SEC
    starts, first, counts = np.unique(hours, return_index=True, return_counts=True)
    full = counts == H1_SEC // BAR_SEC
    starts, first = starts[full], first[full]
    last_open = (int(ts[-1]) + BAR_SEC) // H1_SEC * H1_SEC - H1_SEC
    run = contiguous_tail(starts, H1_SEC, last_open)
    if run is None:
        return None
    starts, first = starts[run], first[run]
    idx = first[:, None] + np.arange(4)
    return h[idx].max(axis=1), l[idx].min(axis=1), c[idx[:, -1]], starts


def build_zones(pivots: Sequence[Pivot], params: Params) -> List[Channel]:
    """4H first, newest first. The first pivot of a zone fixes its level; only pivots of the
    same kind (high with high, low with low) can join it."""
    zones: List[Tuple[Pivot, List[int], set]] = []
    for p in sorted(pivots, key=lambda x: (-x.tf_sec, -x.origin_ts, x.is_high)):
        for anchor, count, tfs in zones:
            if anchor.is_high == p.is_high and abs(p.price - anchor.price) <= params.merge_atr * anchor.atr:
                count[0] += 1
                tfs.add(p.tf_sec)
                break
        else:
            zones.append((p, [1], {p.tf_sec}))
    return [Channel(a.price + params.width_atr * a.atr, a.price - params.width_atr * a.atr, n[0],
                    "+".join(f"{t // H1_SEC}H" for t in sorted(tfs)))
            for a, n, tfs in zones]


class Engine:
    def __init__(self, h: np.ndarray, l: np.ndarray, c: np.ndarray, ts: np.ndarray,
                 params: Params, pivots: Sequence[Pivot]) -> None:
        self.p = params
        self.high, self.low, self.close, self.ts = h, l, c, ts
        self.pivots = list(pivots)
        self._cache: Dict[Tuple[int, ...], List[Channel]] = {}

    def channels_at(self, bar: int) -> List[Channel]:
        """Zones known at the close of 15m candle `bar`."""
        now = int(self.ts[bar]) + BAR_SEC
        active = tuple(n for n, p in enumerate(self.pivots)
                       if p.available_ts <= now and p.origin_ts >= now - self.p.htf_bars * p.tf_sec)
        cached = self._cache.get(active)
        if cached is None:
            cached = self._cache[active] = build_zones([self.pivots[n] for n in active], self.p)
        return cached

    def came_from(self, bar: int, ch: Channel) -> Tuple[int, int]:
        """(side, candles) of the move ending at `bar`: side is -1 if the last close outside the
        zone before `bar` was below it, +1 if above, 0 if none; candles counts `bar` plus the
        closes inside the zone in between."""
        j = bar - 1
        while j >= 0 and ch.lo <= self.close[j] <= ch.hi:
            j -= 1
        if j < 0:
            return 0, bar
        return (-1 if self.close[j] < ch.lo else 1), bar - j

    def crosses(self, bar: int) -> Tuple[List[Channel], List[Channel]]:
        """(resistance broken, support broken) on `bar`."""
        if bar < 1:
            return [], []
        chans = self.channels_at(bar)
        now = float(self.close[bar])
        if any(ch.lo <= now <= ch.hi for ch in chans):        # not_in_a_channel == false
            return [], []
        up = [ch for ch in chans if now > ch.hi and self.came_from(bar, ch)[0] < 0]
        down = [ch for ch in chans if now < ch.lo and self.came_from(bar, ch)[0] > 0]
        return up, down

    def flipped_zones(self, bar: int) -> List[_Zone]:
        """Zones broken before `bar` (within loopback) that have not been closed back through."""
        zones: List[_Zone] = []
        for k in range(max(bar - self.p.loopback, 1), bar):
            now = float(self.close[k])
            zones = [z for z in zones if not (now < z.lo if z.support else now > z.hi)]
            up, down = self.crosses(k)
            for broken, support in ((up, True), (down, False)):
                for ch in broken:
                    zones = [z for z in zones
                             if not (z.support == support and z.break_bar < k
                                     and z.lo <= ch.hi and z.hi >= ch.lo)]
                    zones.append(_Zone(ch.lo, ch.hi, k, support, ch.strength, ch.tfs))
        return zones

def _from_outside(c: np.ndarray, i: int, lo: float, hi: float, is_buy: bool) -> bool:
    """Going back from the candle before `i`, price was still on the correct side of the channel
    before any closes in the near half of it. A close past the middle makes it False."""
    mid = (lo + hi) / 2.0
    j = i - 1
    while j >= 0 and ((mid <= c[j] <= hi) if is_buy else (lo <= c[j] <= mid)):
        j -= 1
    return j >= 0 and bool(c[j] > hi if is_buy else c[j] < lo)


def _half_held(c: np.ndarray, i: int, lo: float, hi: float, is_buy: bool) -> bool:
    """False once a close up to `i` has gone past the middle of the zone, unless price has since
    broken it afresh: from beyond the far edge, out through the near edge. BUY: no close below
    the middle, or a close below `lo` followed by a close above `hi`. SELL mirrored."""
    mid = (lo + hi) / 2.0
    seen = c[:i + 1]
    failed: Any = np.flatnonzero(seen < mid if is_buy else seen > mid)
    if failed.size == 0:
        return True
    last = int(failed[-1])
    later = seen[last + 1:]
    out: Any = np.flatnonzero(later > hi if is_buy else later < lo)
    if out.size == 0:
        return False
    j = last + int(out[0])                    # the candle before price first got back out
    while j >= 0 and lo <= c[j] <= hi:
        j -= 1
    return bool(j >= 0 and (c[j] < lo if is_buy else c[j] > hi))


def scan(o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray, ts: np.ndarray, i: int,
         params: Params, *, buy: bool, sell: bool, h4: Optional[Sequence[Pivot]] = None,
         notes: Optional[List[str]] = None) -> List[Hit]:
    """Every raw event on closed candle `i` for the wanted sides (marks not applied yet).
    Candle colour, wick and trend conditions are applied by the caller.
    `h4` are the confirmed 4H pivots; `notes` collects unavailable timeframes."""
    if i < 2:
        return []
    h, l, c, ts = h[:i + 1], l[:i + 1], c[:i + 1], ts[:i + 1].astype(np.int64)
    pivots: List[Pivot] = list(h4 or [])
    if h4 is None and notes is not None:
        notes.append("4H unavailable")
    hourly = h1_from_15m(h, l, c, ts)
    if hourly is not None and hourly[3].size >= params.min_bars:
        pivots += htf_pivots(*hourly, H1_SEC, params)
    elif notes is not None:
        notes.append("1H unavailable")
    if not pivots:
        return []
    eng = Engine(h, l, c, ts, params, pivots)
    now = float(c[i])
    high, low, now_ts = float(h[i]), float(l[i]), int(ts[i])
    tol = params.touch_pct / 100.0
    chans = eng.channels_at(i)
    up, down = eng.crosses(i)
    zones = eng.flipped_zones(i) if (buy or sell) else []
    out: List[Hit] = []
    for side, want in ((BUY, buy), (SELL, sell)):
        if not want:
            continue
        is_buy = side == BUY
        for ch in (up if is_buy else down):
            if eng.came_from(i, ch)[1] <= CROSS_MAX_CANDLES:
                out.append(Hit(CROSS, side, ch.lo, ch.hi, now_ts, ch.strength, ch.tfs))
        for z in zones:
            if z.support != is_buy:
                continue
            mid = (z.lo + z.hi) / 2.0
            since = c[z.break_bar + 1:i + 1]
            if np.any(since < mid) if is_buy else np.any(since > mid):
                continue                              # a close past the middle voids this zone
            touched = (low <= z.hi * (1 + tol) and now > z.hi) if is_buy else \
                      (high >= z.lo * (1 - tol) and now < z.lo)
            if touched:
                out.append(Hit(RETEST, side, z.lo, z.hi, int(ts[z.break_bar]), z.strength, z.tfs))
        for ch in chans:
            if is_buy:
                touched = now > ch.hi and low <= ch.hi * (1 + tol)
            else:
                touched = now < ch.lo and high >= ch.lo * (1 - tol)
            if (touched and _from_outside(c, i, ch.lo, ch.hi, is_buy)
                    and _half_held(c, i, ch.lo, ch.hi, is_buy)):
                out.append(Hit(BOUNCE, side, ch.lo, ch.hi, now_ts, ch.strength, ch.tfs))
    return out


# ── Marks: which channels already alerted ─────────────────────────────────
# One dict per side: {"b": [[lo, hi, alert_ts]], "r": [[lo, hi, break_ts]]}

Marks = Dict[str, List[List[float]]]


def _overlap(entry: List[float], lo: float, hi: float) -> bool:
    return entry[0] <= hi and entry[1] >= lo


def apply_marks(hits: List[Hit], marks: Marks, close: np.ndarray, ts: np.ndarray, i: int,
                params: Params, *, retest_on: bool, bounce_on: bool) -> List[Hit]:
    """Drop what already alerted. `hits` are one side's hits."""
    r = params.rearm_pct / 100.0
    def rearmed(m: List[float]) -> bool:
        """Since that alert, and before this candle, price closed away from the channel."""
        seg = close[int(np.searchsorted(ts[:i + 1], int(m[2]), side="right")):i]
        return bool(np.any(seg >= m[1] * (1 + r)) or np.any(seg <= m[0] * (1 - r)))

    def waiting(x: Hit) -> bool:
        """An overlapping channel alerted and price has not moved away from it since."""
        return any(_overlap(m, x.lo, x.hi) and not rearmed(m) for m in marks.get("b", []))

    retests = [x for x in hits if retest_on and x.mode == RETEST]
    bounces = [x for x in hits if bounce_on and x.mode == BOUNCE]
    fresh_retests = [
        x for x in retests
        if not any(int(m[2]) == x.mark_ts and _overlap(m, x.lo, x.hi) for m in marks.get("r", []))
        and not waiting(x)
    ]

    # A candle that retests or bounces is not also a breakout of that zone, even while it waits.
    held = retests + bounces
    out = [x for x in hits
           if x.mode == CROSS and not any(_overlap([t.lo, t.hi], x.lo, x.hi) for t in held)]
    out += fresh_retests
    for x in bounces:
        if any(_overlap([z.lo, z.hi], x.lo, x.hi) for z in fresh_retests):
            continue                                          # one classification: retest
        if waiting(x):
            continue
        out.append(x)
    return out


def add_marks(marks: Marks, hits: List[Hit], now_ts: int, params: Params) -> Marks:
    """Marks after `hits` were alerted. A retest also uses up the bounce approach."""
    cutoff = now_ts - params.loopback * BAR_SEC
    b = [m for m in marks.get("b", []) if m[2] >= cutoff]
    r = [m for m in marks.get("r", []) if m[2] >= cutoff]
    for x in hits:
        if x.mode == CROSS:
            continue
        b = [m for m in b if not _overlap(m, x.lo, x.hi)]
        b.append([x.lo, x.hi, now_ts])
        if x.mode == RETEST:
            r.append([x.lo, x.hi, x.mark_ts])
    return {"b": b, "r": r}


def parse_marks(raw: Optional[str]) -> Marks:
    """Tolerant read of the stored value; anything unusable means no marks."""
    try:
        data = json.loads(raw) if raw else {}
        return {k: [[float(m[0]), float(m[1]), float(m[2])] for m in data.get(k, [])] for k in ("b", "r")}
    except (ValueError, TypeError, IndexError, AttributeError):
        return {"b": [], "r": []}
