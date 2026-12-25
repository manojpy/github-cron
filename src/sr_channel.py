"""sr_channel - Support / Resistance zones of "Auto Multi-Timeframe S/R Zones" (Pineify),
evaluated on closed 15m candles. The zones follow the script; the events are the bot's own.

Pure computation: no Redis, no Telegram, no files. alerts.py does the wiring and
macd_unified.py supplies each pair's Base (BASE): the zones after replaying about
HISTORY_BARS 15m candles up to a 4H boundary. Each run continues from there, so the zones
have the history of a long chart without fetching it every 15 minutes.

Zones, as in the script with "Chart Timeframe Zones" off (1H and 4H sources only): the fetched
15m candles are replayed in order and each takes the 1H pivots due, then the 4H ones. A pivot joins the first zone (of either
role) within MERGE x ATR and moves it to the touch-weighted average, otherwise it opens a zone;
24 zones are kept, the oldest dropped first. A 1H / 4H pivot arrives on the 15m candle closing
one higher-timeframe candle after its confirmation (the script's [1] with lookahead_off, as the
chart shows history). Then touches and role flips are tracked. 1H candles are built from the 15m
data. Only zones the chart would draw at a candle's close (3 nearest per side, spaced by
1.1 x 15m ATR) can raise an alert. The zones depend on where the replay starts, as on a chart.
The only thing that cannot be rebuilt is which zones already alerted ("marks"); alerts.py
stores those in the pair-state hash.

Events on the last closed candle:
  cross   close not inside a drawn zone; price came from the other side of this zone, directly
          or with one close inside it.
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
HISTORY_BARS = 5000       # 15m candles behind a Base (about 52 days, a 5,000-bar chart)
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
    htf_bars: int = 250               # not used (the script has no age limit)
    max_per_side: int = 3             # zones drawn per side; 8 x this many are kept
    min_touches: int = 1              # touches a zone needs to be drawn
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


@dataclass(frozen=True)
class Base:
    """Zones at the 4H boundary `anchor` (all candles opening before it replayed)."""
    anchor: int
    zones: List[List[Any]]            # top, bot, touches, is_res, flipped, tfs, age, break_ts, break_up
    pending: List[Pivot]              # 4H pivots confirmed but not yet delivered at `anchor`


# Per pair for the current run. Missing = history unavailable: no SR alerts for that pair.
BASE: Dict[str, Base] = {}


@dataclass(frozen=True)
class Hit:
    mode: str                         # BOUNCE | RETEST | CROSS
    side: str                         # BUY | SELL
    lo: float
    hi: float
    mark_ts: int                      # bounce/cross: this candle; retest: the breaking candle
    strength: int                     # touches of the zone
    tfs: str = ""                     # timeframes that fed the zone, in order of arrival

    @property
    def mid(self) -> float:
        return (self.hi + self.lo) / 2.0


@dataclass
class Zone:
    top: float
    bot: float
    touches: int
    is_res: bool
    flipped: bool
    tfs: str
    last_touch: int                   # 15m bar index
    break_bar: int = -1               # last break through the zone by the bot's rule
    break_up: bool = False

    @property
    def mid(self) -> float:
        return (self.top + self.bot) / 2.0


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


def h1_from_15m(h: np.ndarray, l: np.ndarray, c: np.ndarray, ts: np.ndarray,
                gaps_ok: bool = False) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """(high, low, close, ts) of the closed 1H candles, from closed 15m candles. Only hours with
    all four candles count; a gap ends the usable history. None when the latest closed hour is
    incomplete. With `gaps_ok`, every closed hour that has any candle counts, as on a chart."""
    if gaps_ok:
        closed = int(np.searchsorted(ts, (int(ts[-1]) + BAR_SEC) // H1_SEC * H1_SEC))
        if closed == 0:
            return None
        starts, first = np.unique(ts[:closed] - ts[:closed] % H1_SEC, return_index=True)
        return (np.maximum.reduceat(h[:closed], first), np.minimum.reduceat(l[:closed], first),
                c[np.r_[first[1:], closed] - 1], starts)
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


def upsert(zones: List[Zone], level: float, atr: float, is_res: bool, tag: str, bar: int,
           params: Params) -> None:
    """The script's f_upsertZone."""
    if not (np.isfinite(level) and np.isfinite(atr) and atr > 0):
        return
    half, reach = atr * params.width_atr, atr * params.merge_atr
    for z in zones:
        mid = z.mid
        if abs(level - mid) <= reach:
            mid = (mid * z.touches + level) / (z.touches + 1)
            z.top, z.bot = mid + half, mid - half
            z.touches += 1
            z.last_touch = bar
            if tag not in z.tfs:
                z.tfs += "+" + tag
            return
    zones.append(Zone(level + half, level - half, 1, is_res, False, tag, bar))
    del zones[:max(len(zones) - params.max_per_side * 8, 0)]


def drawn(zones: Sequence[Zone], close: float, atr: float, params: Params) -> List[Zone]:
    """The script's f_drawSelectedSide for both sides: the zones on the chart at this close."""
    gap = atr * 1.1 if np.isfinite(atr) and atr > 0 else close * 0.003
    out: List[Zone] = []
    for want_res in (True, False):
        side = [z for z in zones if z.touches >= params.min_touches
                and (z.is_res and z.top >= close if want_res else not z.is_res and z.bot <= close)]
        mids: List[float] = []
        for z in sorted(side, key=lambda x: abs(x.mid - close)):
            if len(mids) == params.max_per_side:
                break
            if any(abs(z.mid - m) < gap for m in mids):
                continue
            mids.append(z.mid)
            out.append(z)
    return out


def came_from(close: np.ndarray, bar: int, lo: float, hi: float) -> Tuple[int, int]:
    """(side, candles) of the move ending at `bar`: side is -1 if the last close outside the
    zone before `bar` was below it, +1 if above, 0 if none; candles counts `bar` plus the
    closes inside the zone in between."""
    j = bar - 1
    while j >= 0 and lo <= close[j] <= hi:
        j -= 1
    if j < 0:
        return 0, bar
    return (-1 if close[j] < lo else 1), bar - j


class Engine:
    """Replays the closed 15m candles through the script. `chart` holds the zones drawn at the
    close of the last candle, `zones` all zones kept."""

    def __init__(self, h: np.ndarray, l: np.ndarray, c: np.ndarray, ts: np.ndarray,
                 params: Params, pivots: Sequence[Pivot], base: Optional[Base] = None) -> None:
        self.p = params
        self.zones: List[Zone] = []
        self.start = 0
        if base is not None:
            # Continue after the base: only candles from `anchor` on are replayed.
            self.start = int(np.searchsorted(ts, base.anchor))
            for top, bot, touches, is_res, flipped, tfs, age, break_ts, break_up in base.zones:
                k = int(np.searchsorted(ts, break_ts))
                broke = k if break_ts and k < len(ts) and int(ts[k]) == break_ts else -1
                self.zones.append(Zone(top, bot, touches, is_res, flipped, tfs, self.start - age,
                                       broke, break_up))
        self.chart: List[Zone] = []
        self.crossed: Tuple[List[Zone], List[Zone]] = ([], [])     # (up, down) on the last candle
        self._run(h, l, c, ts, pivots)

    def _run(self, h: np.ndarray, l: np.ndarray, c: np.ndarray, ts: np.ndarray,
             pivots: Sequence[Pivot]) -> None:
        p = self.p
        n = len(c)
        atr = atr_rma(h, l, c, p.atr_len)

        # HTF pivots by the 15m candle that delivers them: 1H before 4H, high before low.
        closes = ts + BAR_SEC
        due: Dict[int, List[Pivot]] = {}
        for pv in sorted(pivots, key=lambda x: (x.tf_sec, x.available_ts, not x.is_high)):
            when = pv.available_ts + pv.tf_sec
            if when < closes[0]:
                continue                                          # before the first candle
            bar = int(np.searchsorted(closes, when))
            if bar < n:
                due.setdefault(bar, []).append(pv)

        for k in range(self.start, n):
            for pv in due.get(k, ()):
                upsert(self.zones, pv.price, pv.atr, pv.is_high, f"{pv.tf_sec // H1_SEC}H", k, p)

            hi, lo, now = float(h[k]), float(l[k]), float(c[k])
            prev = float(c[k - 1]) if k else np.nan
            for z in self.zones:
                if hi >= z.bot and lo <= z.top and k > z.last_touch + p.right:
                    z.touches += 1
                    z.last_touch = k
                if z.is_res and now > z.top and prev <= z.top:
                    z.is_res, z.flipped = False, True
                elif not z.is_res and now < z.bot and prev >= z.bot:
                    z.is_res, z.flipped = True, True
                if z.break_bar >= 0 and (now < z.bot if z.break_up else now > z.top):
                    z.break_bar = -1                              # closed back through

            if k < max(n - 1 - p.loopback, 1):
                continue
            self.chart = drawn(self.zones, now, float(atr[k]), p)
            up: List[Zone] = []
            down: List[Zone] = []
            if not any(z.bot <= now <= z.top for z in self.chart):
                for z in self.chart:
                    side = came_from(c, k, z.bot, z.top)[0]
                    if now > z.top and side < 0:
                        up.append(z)
                        z.break_bar, z.break_up = k, True
                    elif now < z.bot and side > 0:
                        down.append(z)
                        z.break_bar, z.break_up = k, False
            self.crossed = (up, down)


def build_base(h: np.ndarray, l: np.ndarray, c: np.ndarray, ts: np.ndarray, params: Params,
               h4: Sequence[Pivot], anchor: int) -> Base:
    """Replay a long history of CLOSED 15m candles, all opening before `anchor`."""
    pivots = list(h4)
    hourly = h1_from_15m(h, l, c, ts, gaps_ok=True)
    if hourly is not None:
        pivots += htf_pivots(*hourly, H1_SEC, params)
    eng = Engine(h, l, c, ts, params, pivots)
    n = len(ts)
    rows = [[z.top, z.bot, z.touches, z.is_res, z.flipped, z.tfs, n - z.last_touch,
             int(ts[z.break_bar]) if z.break_bar >= 0 else 0, z.break_up] for z in eng.zones]
    return Base(anchor, rows, [p for p in h4 if p.available_ts + p.tf_sec > anchor])


def base_to_json(base: Base) -> str:
    return json.dumps([base.anchor, base.zones,
                       [[p.tf_sec, p.is_high, p.origin_ts, p.available_ts, p.price, p.atr]
                        for p in base.pending]])


def base_from_json(raw: str) -> Base:
    anchor, zones, pending = json.loads(raw)
    return Base(int(anchor), zones, [Pivot(*row) for row in pending])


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
         base: Optional[Base] = None, notes: Optional[List[str]] = None) -> List[Hit]:
    """Every raw event on closed candle `i` for the wanted sides (marks not applied yet).
    Candle colour, wick and trend conditions are applied by the caller.
    `base` carries the older zones and pending 4H pivots; `h4` (without a base) are confirmed 4H
    pivots. `notes` collects unavailable timeframes."""
    if i < 2:
        return []
    h, l, c, ts = h[:i + 1], l[:i + 1], c[:i + 1], ts[:i + 1].astype(np.int64)
    pivots: List[Pivot] = list(base.pending if base is not None else h4 or [])
    if base is None and h4 is None and notes is not None:
        notes.append("4H unavailable")
    hourly = h1_from_15m(h, l, c, ts)
    if hourly is not None and hourly[3].size >= params.min_bars:
        pivots += htf_pivots(*hourly, H1_SEC, params)
    elif notes is not None:
        notes.append("1H unavailable")
    eng = Engine(h, l, c, ts, params, pivots, base)
    now = float(c[i])
    high, low, now_ts = float(h[i]), float(l[i]), int(ts[i])
    tol = params.touch_pct / 100.0
    out: List[Hit] = []
    for side, want, crossed in ((BUY, buy, eng.crossed[0]), (SELL, sell, eng.crossed[1])):
        if not want:
            continue
        is_buy = side == BUY
        for z in crossed:
            if came_from(c, i, z.bot, z.top)[1] <= CROSS_MAX_CANDLES:
                out.append(Hit(CROSS, side, z.bot, z.top, now_ts, z.touches, z.tfs))
        for z in eng.chart:
            if z.is_res == is_buy:                    # BUY works on support zones only
                continue
            lo, hi = z.bot, z.top
            outside = now > hi if is_buy else now < lo
            if not outside:
                continue
            if z.break_up == is_buy and 0 <= z.break_bar < i and z.break_bar >= i - params.loopback:
                mid = z.mid
                since = c[z.break_bar + 1:i + 1]
                voided = bool(np.any(since < mid) if is_buy else np.any(since > mid))
                touched = low <= hi * (1 + tol) if is_buy else high >= lo * (1 - tol)
                if touched and not voided:
                    out.append(Hit(RETEST, side, lo, hi, int(ts[z.break_bar]), z.touches, z.tfs))
            touched = low <= hi * (1 + tol) if is_buy else high >= lo * (1 - tol)
            if touched and _from_outside(c, i, lo, hi, is_buy) and _half_held(c, i, lo, hi, is_buy):
                out.append(Hit(BOUNCE, side, lo, hi, now_ts, z.touches, z.tfs))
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
