"""sr_channel - 15m Support / Resistance Channels (port of "Support Resistance Channels"
[SRchannel] by LonesomeTheBlue).

Pure computation: no Redis, no Telegram, no files. alerts.py does the wiring.

The channels, the breaks and the flipped channels are rebuilt on each run from closed 15m
candles, so nothing can repaint or be lost on a restart. The only thing that cannot be rebuilt
is which channels already alerted ("marks"); alerts.py stores those in the pair-state hash.

As in the Pine script, channels are recalculated only on a bar that confirms a new pivot, and
stay unchanged until the next one.

Events on the last closed candle:
  cross   the Pine alert conditions: close not inside any channel, previous close on the other
          side of a boundary.
  retest  an earlier cross flipped a channel; this candle dips back to it and closes outside.
  bounce  price approaches an intact channel from outside, touches it and closes outside.
"""
from __future__ import annotations

import json

from bisect import bisect_right
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

BAR_SEC = 900
RANGE_BARS = 300          # ta.highest(300) / ta.lowest(300)

BOUNCE, RETEST, CROSS = "bounce", "retest", "cross"
BUY, SELL = "buy", "sell"


@dataclass(frozen=True)
class Params:
    prd: int = 10
    source: str = "High/Low"          # or "Close/Open"
    width_pct: float = 5.0
    min_strength: int = 1
    max_levels: int = 6               # the Pine input value (it subtracts 1, then loops inclusively)
    loopback: int = 290
    rearm_pct: float = 0.5
    touch_pct: float = 0.0


@dataclass(frozen=True)
class Channel:
    hi: float
    lo: float
    strength: int
    formed_ts: int                    # candle on which this set was calculated
    pivot_ts: Tuple[int, ...]         # confirmation candles of the pivots inside it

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


def pivot_flags(values: np.ndarray, prd: int, is_high: bool) -> np.ndarray:
    """ok[c] is True when bar c is a pivot, with Pine's tie rule: an equal value on the left
    is allowed, an equal value on the right is not. Low pivots are the mirror image."""
    n = len(values)
    ok = np.zeros(n, dtype=bool)
    if n < 2 * prd + 1:
        return ok
    v = values if is_high else -values
    win: Any = np.lib.stride_tricks.sliding_window_view(v, 2 * prd + 1)
    centre = win[:, prd]
    ok[prd:n - prd] = (centre >= win[:, :prd].max(axis=1)) & (centre > win[:, prd + 1:].max(axis=1))
    return ok


class Engine:
    def __init__(self, o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray,
                 ts: np.ndarray, params: Params) -> None:
        self.p = params
        self.high, self.low, self.close, self.ts = h, l, c, ts
        if params.source == "High/Low":
            src_hi, src_lo = h, l
        else:
            src_hi, src_lo = np.maximum(c, o), np.minimum(c, o)
        prd = params.prd
        is_ph = pivot_flags(src_hi, prd, True)
        is_pl = pivot_flags(src_lo, prd, False)
        # (confirmation bar, value). When one bar is both, Pine keeps only the pivot high.
        self.pivot_bars: List[int] = []
        self.pivot_vals: List[float] = []
        pivot_idx: Any = np.flatnonzero(np.logical_or(is_ph, is_pl))
        for c_bar in pivot_idx:
            bar = int(c_bar) + prd
            self.pivot_bars.append(bar)
            self.pivot_vals.append(float(src_hi[c_bar] if is_ph[c_bar] else src_lo[c_bar]))
        # First bar with a full 300-bar range and a full strength window.
        self.first_bar = max(RANGE_BARS - 1, params.loopback)
        self._cache: Dict[int, List[Channel]] = {}

    def channels_at(self, bar: int) -> List[Channel]:
        """Channels in force on `bar`, strongest first."""
        k = bisect_right(self.pivot_bars, bar) - 1
        if k < 0:
            return []
        pbar = self.pivot_bars[k]
        if pbar < self.first_bar:
            return []
        cached = self._cache.get(pbar)
        if cached is None:
            cached = self._cache[pbar] = self._calculate(k, pbar)
        return cached

    def _calculate(self, k: int, bar: int) -> List[Channel]:
        p = self.p
        first = k
        while first > 0 and bar - self.pivot_bars[first - 1] <= p.loopback:
            first -= 1
        vals = self.pivot_vals[first:k + 1][::-1]             # newest first (array.unshift)
        bars = self.pivot_bars[first:k + 1][::-1]
        n = len(vals)

        r0 = bar - RANGE_BARS + 1
        cwidth = (float(self.high[r0:bar + 1].max()) - float(self.low[r0:bar + 1].min())) * p.width_pct / 100

        # get_sr_vals(): the cluster grown from each pivot.
        his, los, strength = [0.0] * n, [0.0] * n, [0] * n
        for i in range(n):
            lo = hi = vals[i]
            numpp = 0
            for cpp in vals:
                wdth = hi - cpp if cpp <= hi else cpp - lo
                if wdth <= cwidth:
                    if cpp <= hi:
                        lo = min(lo, cpp)
                    else:
                        hi = max(hi, cpp)
                    numpp += 20
            his[i], los[i], strength[i] = hi, lo, numpp

        # +1 for every candle of the last loopback+1 whose high or low is inside the cluster.
        h = self.high[bar - p.loopback:bar + 1]
        l = self.low[bar - p.loopback:bar + 1]
        top: Any = np.asarray(his)
        bot: Any = np.asarray(los)
        top, bot = top[:, None], bot[:, None]
        hits = (((h <= top) & (h >= bot)) | ((l <= top) & (l >= bot))).sum(axis=1)
        strength = [s + int(x) for s, x in zip(strength, hits)]

        # Strongest first; drop every candidate with a boundary inside the chosen channel.
        sr = [(0.0, 0.0)] * 10
        stren = [0] * 10
        chosen = [0] * 10                                     # candidate index, for pivot identities
        remaining = list(strength)
        count = 0
        for _ in range(n):
            stv, stl = -1, -1
            for y in range(n):
                if remaining[y] > stv and remaining[y] >= p.min_strength * 20:
                    stv, stl = remaining[y], y
            if stl < 0:
                break
            hh, ll = his[stl], los[stl]
            sr[count], stren[count], chosen[count] = (hh, ll), remaining[stl], stl
            for y in range(n):
                if ll <= his[y] <= hh or ll <= los[y] <= hh:
                    remaining[y] = -1
            count += 1
            if count >= 10:
                break

        # Pine's final sort, ported as written: it swaps the levels and only half of the
        # strength pair. The loop above already yields non-increasing strengths, so this
        # condition is never true; kept so the port stays line for line.
        for x in range(9):
            for y in range(x + 1, 10):
                if stren[y] > stren[x]:
                    stren[y] = stren[x]
                    sr[x], sr[y] = sr[y], sr[x]
                    chosen[x], chosen[y] = chosen[y], chosen[x]

        formed = int(self.ts[bar])
        out: List[Channel] = []
        for x in range(min(count, p.max_levels)):
            hi, lo = sr[x]
            inside = tuple(int(self.ts[bars[y]]) for y in range(n) if lo <= vals[y] <= hi)
            out.append(Channel(hi, lo, strength[chosen[x]], formed, inside))
        return out

    def crosses(self, bar: int) -> Tuple[List[Channel], List[Channel]]:
        """(resistance broken, support broken) on `bar`, exactly as the Pine alerts."""
        if bar < 1:
            return [], []
        chans = self.channels_at(bar)
        now, prev = float(self.close[bar]), float(self.close[bar - 1])
        if any(ch.lo <= now <= ch.hi for ch in chans):        # not_in_a_channel == false
            return [], []
        up = [ch for ch in chans if prev <= ch.hi and now > ch.hi]
        down = [ch for ch in chans if prev >= ch.lo and now < ch.lo]
        return up, down

    def flipped_zones(self, bar: int) -> List[_Zone]:
        """Channels broken before `bar` (within loopback) that have not been closed back through."""
        zones: List[_Zone] = []
        for k in range(max(bar - self.p.loopback, self.first_bar + 1), bar):
            now = float(self.close[k])
            zones = [z for z in zones if not (now < z.lo if z.support else now > z.hi)]
            up, down = self.crosses(k)
            for broken, support in ((up, True), (down, False)):
                for ch in broken:
                    zones = [z for z in zones
                             if not (z.support == support and z.break_bar < k
                                     and z.lo <= ch.hi and z.hi >= ch.lo)]
                    zones.append(_Zone(ch.lo, ch.hi, k, support, ch.strength))
        return zones


def _from_outside(c: np.ndarray, i: int, lo: float, hi: float, is_buy: bool) -> bool:
    """Going back from the candle before `i`, price was still on the correct side of the channel
    before any closes in the near half of it. A close past the middle makes it False."""
    mid = (lo + hi) / 2.0
    j = i - 1
    while j >= 0 and ((mid <= c[j] <= hi) if is_buy else (lo <= c[j] <= mid)):
        j -= 1
    return j >= 0 and bool(c[j] > hi if is_buy else c[j] < lo)


def scan(o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray, ts: np.ndarray, i: int,
         params: Params, *, buy: bool, sell: bool) -> List[Hit]:
    """Every raw event on closed candle `i` for the wanted sides (marks not applied yet).
    Candle colour, wick and trend conditions are applied by the caller."""
    eng = Engine(o[:i + 1], h[:i + 1], l[:i + 1], c[:i + 1], ts[:i + 1], params)
    if i <= eng.first_bar:
        return []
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
            out.append(Hit(CROSS, side, ch.lo, ch.hi, now_ts, ch.strength))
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
                out.append(Hit(RETEST, side, z.lo, z.hi, int(ts[z.break_bar]), z.strength))
        for ch in chans:
            if is_buy:
                touched = now > ch.hi and low <= ch.hi * (1 + tol)
            else:
                touched = now < ch.lo and high >= ch.lo * (1 - tol)
            if touched and _from_outside(c, i, ch.lo, ch.hi, is_buy):
                out.append(Hit(BOUNCE, side, ch.lo, ch.hi, now_ts, ch.strength))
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
