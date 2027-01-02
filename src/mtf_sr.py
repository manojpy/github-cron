"""mtf_sr - zones of "Auto Multi-Timeframe S/R Zones [Pineify]" from 15m / 1H / 4H pivots
(each switchable), with the bot's breakout / retest / bounce events on closed 15m candles and the
"close is at an opposing zone" test used to hold back every other alert.

Pure computation: no Redis, no Telegram, no files. alerts.py does the wiring and macd_unified.py
supplies each pair's 1H / 4H pivots (HTF_PIVOTS), built once per 1H / 4H candle.

Zones. As in the script, the confirmed pivots of all enabled timeframes go into ONE zone list, in
the order they became known, and the closed 15m candles drive touches and support / resistance
flips. A pivot exists only after its right-hand candles have closed. As in the script, a pivot
merges into the FIRST zone within its ATR tolerance regardless of role, and that zone keeps its
current role (a support pivot can merge into a resistance zone). As in the script, a pivot that was
already known on the chart's first candle is never used. The chart is the last MTF_SR_CHART_BARS
closed 15m candles, so set that to the bar count of the TradingView chart being compared.
1H / 4H pivots are timed as on a LIVE chart (see _visible_ts).

Events on the last closed 15m candle (BUY; SELL mirrors), judged on that candle's zones as the
script has them: pivots that arrive on it are merged in and its touches counted, but its support /
resistance flips are not yet applied:
  breakout  resistance; previous close at or below the zone, this close above it (1H / 4H zones can
            be allowed two candles: below, then inside, then above).
  retest    after such a breakout, this candle dips into the zone and closes above it. Once per break.
  bounce    support; this candle dips into the zone and closes above it.
Retest and bounce are refused when this or the previous close is below the zone. A further bounce
needs a close REARM x ATR(15m) above the zone after the last alert or close below it.
Opposing-zone test (other alerts): the candle's high (BUY) or low (SELL) is inside or next to the
zone and the close has not cleared it.
Candle colour, shape and trend filters are applied by the caller.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

BAR_SEC = 900
TF_15M, TF_1H, TF_4H = "15m", "1H", "4H"
TF_SEC: Dict[str, int] = {TF_15M: BAR_SEC, TF_1H: 3600, TF_4H: 14400}
HTF_RESOLUTION: Dict[str, str] = {TF_1H: "60", TF_4H: "240"}
HTF_HISTORY: Dict[str, int] = {TF_1H: 1500, TF_4H: 1000}
MIN_HTF_BARS = 100                # a shorter HTF history is "unavailable"
HTF_WARMUP = 250                  # HTF candles kept before the chart starts (pivot + ATR warm-up)
CACHE_SCHEMA = 1                  # bump when pivot detection or the stored layout changes
GAP_ATR = 1.1                     # the script's minimum gap between two drawn zones (x 15m ATR)

BREAKOUT, RETEST, BOUNCE = "breakout", "retest", "bounce"
BUY, SELL = "buy", "sell"


@dataclass(frozen=True)
class Params:
    timeframes: Tuple[str, ...] = (TF_1H,)
    left: int = 8
    right: int = 8
    atr_len: int = 14
    width_atr: float = 0.25
    merge_atr: float = 1.5
    per_side: int = 3
    min_touches: int = 1
    rearm_atr: float = 0.5          # bounce only: a retest fires once per break
    one_candle_1h: bool = True
    one_candle_4h: bool = True


@dataclass(frozen=True)
class Pivot:
    conf_ts: int                  # close time of the candle that confirmed it
    origin_ts: int                # open time of the pivot candle
    tf: str
    res: bool                     # True = pivot high
    level: float
    atr: float                    # ATR of its timeframe on the confirming candle

@dataclass
class Zone:
    zid: str
    top: float
    bot: float
    res: bool                     # current role: True = resistance
    born_ts: int                  # close time of the candle that first saw the pivot
    touches: int = 1
    flipped: bool = False
    tags: Tuple[str, ...] = ()
    last_touch: int = 0           # 15m bar index
    geometry: List[Tuple[int, float, float, Tuple[str, ...]]] = field(
        default_factory=list
    )                             # (effective 15m bar, top, bot, timeframe tags)


    @property
    def mid(self) -> float:
        return (self.top + self.bot) / 2.0

    @property
    def tag(self) -> str:
        return "+".join(self.tags)


@dataclass(frozen=True)
class Hit:
    mode: str                     # BREAKOUT | RETEST | BOUNCE
    side: str                     # BUY | SELL
    zid: str
    lo: float
    hi: float
    touches: int
    tfs: str
    flipped: bool
    candle_ts: int
    break_ts: int = 0             # retest: the breaking candle

    @property
    def event_id(self) -> str:
        """Atomic dedup name: one retest per break, one breakout / bounce per candle."""
        stamp = self.break_ts if self.mode == RETEST else self.candle_ts
        return f"mtfsr:{self.mode}:{self.side}:{self.zid}:{stamp}"


# This run's HTF pivots: symbol -> timeframe -> pivots. A missing timeframe = unavailable.
HTF_PIVOTS: Dict[str, Dict[str, List[Pivot]]] = {}

# (open, high, low, close, ts) of one run of candles.
Bars = Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
# This run's 15m candles from before the ones the bot evaluates: symbol -> Bars.
OLDER_15M: Dict[str, Bars] = {}


def htf_limit(tf: str, chart_bars: int) -> int:
    """HTF candles to fetch so their pivots cover the whole 15m chart."""
    return max(HTF_HISTORY[tf], chart_bars * BAR_SEC // TF_SEC[tf] + HTF_WARMUP)


def chart_window(older: Optional[Bars], recent: Bars, chart_bars: int) -> Tuple[Bars, int]:
    """`recent` with as many older candles in front as the chart holds, and how many were added."""
    if older is None:
        return recent, 0
    end = int(np.searchsorted(older[4], recent[4][0]))
    if end == len(older[4]):        # no overlap: candles may be missing at the join, do not splice
        return recent, 0
    start = max(0, end - max(0, chart_bars - len(recent[4])))
    if start == end:
        return recent, 0
    o, h, l, c, ts = (np.concatenate((a[start:end], b)) for a, b in zip(older, recent))
    return (o, h, l, c, ts), end - start


def rebase(zones: List["Zone"], offset: int) -> List["Zone"]:
    """The zones with their bar numbers counted from candle `offset` of the replayed chart."""
    if not offset:
        return zones
    return [replace(z, last_touch=z.last_touch - offset,
                    geometry=[(g[0] - offset, g[1], g[2], g[3]) for g in z.geometry])
            for z in zones]


def atr_rma(h: np.ndarray, l: np.ndarray, c: np.ndarray, length: int) -> np.ndarray:
    """Pine ta.atr: RMA of the true range, seeded with its simple average."""
    out = np.full(len(c), np.nan)
    if len(c) < length:
        return out
    prev = np.r_[c[0], c[:-1]]
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev), np.abs(l - prev))).tolist()
    value = float(sum(tr[:length]) / length)
    out[length - 1] = value
    for i in range(length, len(c)):
        value = (value * (length - 1) + tr[i]) / length
        out[i] = value
    return out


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


def _pivot_indices(x: np.ndarray, left: int, right: int) -> List[int]:
    """Bars that are the high of their window: at least equal to the left side and above the right
    side, so of two equal highs only the later one counts."""
    if len(x) < left + right + 1:
        return []
    win = sliding_window_view(x, left + right + 1)
    centre = win[:, left]
    ok = (centre >= win[:, :left].max(axis=1)) & (centre > win[:, left + 1:].max(axis=1))
    found: Any = np.flatnonzero(ok)
    return [int(i) + left for i in found]


def pivots(h: np.ndarray, l: np.ndarray, c: np.ndarray, ts: np.ndarray, tf: str,
           params: Params) -> List[Pivot]:
    """Confirmed pivots of CLOSED candles of one timeframe (oldest first)."""
    atr = atr_rma(h, l, c, params.atr_len)
    sec = TF_SEC[tf]
    out: List[Pivot] = []
    for is_res, series in ((True, h), (False, -l)):
        for p in _pivot_indices(series, params.left, params.right):
            k = p + params.right
            a = float(atr[k])
            if not a > 0:
                continue
            level = float(h[p] if is_res else l[p])
            out.append(Pivot(int(ts[k]) + sec, int(ts[p]), tf, is_res, level, a))
    out.sort(key=lambda v: (v.conf_ts, not v.res))
    return out


def pivots_to_json(items: List[Pivot]) -> str:
    return json.dumps({"v": CACHE_SCHEMA,
                       "p": [[v.conf_ts, v.origin_ts, int(v.res), v.level, v.atr] for v in items]})


def pivots_from_json(raw: str, tf: str) -> List[Pivot]:
    """Raises ValueError on anything that is not a clean payload of this schema."""
    data = json.loads(raw)
    if data["v"] != CACHE_SCHEMA:
        raise ValueError("schema")
    out: List[Pivot] = []
    for conf, origin, res, level, atr in data["p"]:
        v = Pivot(int(conf), int(origin), tf, bool(res), float(level), float(atr))
        if not (np.isfinite(v.level) and np.isfinite(v.atr) and v.atr > 0):
            raise ValueError("bad pivot")
        out.append(v)
    return out

def _record_geometry(z: Zone, bar: int) -> None:
    """Record the zone geometry effective from this 15m bar.

    Multiple pivots can merge into the same zone on one 15m bar. In that case,
    retain only the final geometry for that bar.
    """
    snapshot = (
        int(bar),
        float(z.top),
        float(z.bot),
        tuple(z.tags),
    )
    if z.geometry and z.geometry[-1][0] == int(bar):
        z.geometry[-1] = snapshot
    else:
        z.geometry.append(snapshot)

def _geometry_at(z: Zone, bar: int) -> Optional[Tuple[float, float, Tuple[str, ...]]]:
    """The zone boundaries and timeframe tags effective on `bar`.

    None when the zone did not exist yet on `bar`: as in the script, a zone can
    only be touched, flipped or broken once its pivot has arrived, so candles
    before the first recorded geometry must not be judged on the zone's bounds.
    A zone with no history at all (test fixtures) reports its current bounds.
    """
    if not z.geometry:
        return float(z.top), float(z.bot), tuple(z.tags)
    lo, hi = 0, len(z.geometry)
    while lo < hi:
        mid = (lo + hi) // 2
        if z.geometry[mid][0] <= bar:
            lo = mid + 1
        else:
            hi = mid
    if lo == 0:
        return None
    _, top, bot, tags = z.geometry[lo - 1]
    return top, bot, tags

def _upsert(zones: List[Zone], v: Pivot, bar: int, params: Params) -> None:
    """Pine f_upsertZone: merge into the FIRST zone within the incoming pivot's ATR
    tolerance, regardless of role; the zone keeps its current support/resistance role.
    A new zone is born at the pivot's chart-visibility time (see _visible_ts), so event scans
    never read candles from before the zone existed."""
    half = v.atr * params.width_atr

    for z in zones:
        if abs(v.level - z.mid) <= v.atr * params.merge_atr:
            mid = (z.mid * z.touches + v.level) / (z.touches + 1)
            z.top, z.bot = mid + half, mid - half
            z.touches += 1
            z.last_touch = bar
            if v.tf not in z.tags:
                z.tags += (v.tf,)
            _record_geometry(z, bar)
            return
    
    zid = f"{v.tf}:{v.origin_ts}:{'R' if v.res else 'S'}"
    z = Zone(zid, v.level + half, v.level - half, v.res, _visible_ts(v), tags=(v.tf,), last_touch=bar)
    _record_geometry(z, bar)
    zones.append(z)
    cap = params.per_side * 8
    if len(zones) > cap:
        del zones[:len(zones) - cap]

def _visible_ts(v: Pivot) -> int:
    """Close time of the 15m candle on which a LIVE chart first sees this pivot. The HTF security
    call evaluates [ph[1], pl[1], atr[1], time[1]], so ta.change(htfTime) fires on the first chart
    candle of the next HTF period: one 15m candle after the HTF candle that confirmed the pivot
    (ta.change is also false on the chart's very first candle, see replay).
    Chart-TF pivots appear on their confirming candle itself.
    A reloaded TradingView chart places HTF pivots one HTF period later than this."""
    return v.conf_ts + (0 if v.tf == TF_15M else BAR_SEC)


def replay(piv: List[Pivot], h: np.ndarray, l: np.ndarray, c: np.ndarray, ts: np.ndarray,
           i: int, params: Params) -> Tuple[List[Zone], List[Zone]]:
    """Zone list on candle i before and after its role flips. The first includes the pivots that
    arrive on candle i and its touches. `piv` = pivots of every enabled timeframe."""
    def arrival(v: Pivot) -> Tuple[int, int, bool]:
        """The chart candle a pivot arrives on, then the script's order on one candle: chart TF,
        1H, 4H, high before low. Across a 15m gap several HTF pivots can arrive together."""
        return int(np.searchsorted(ts, _visible_ts(v) - BAR_SEC)), TF_SEC[v.tf], not v.res

    order = sorted(piv, key=arrival)
    hh, ll, cc, tt = h[:i + 1].tolist(), l[:i + 1].tolist(), c[:i + 1].tolist(), ts[:i + 1].tolist()
    zones: List[Zone] = []
    before: List[Zone] = []
    n, p = len(order), 0
    while p < n and _visible_ts(order[p]) <= tt[0] + BAR_SEC:       # never seen by the script
        p += 1
    for k in range(i + 1):
        close_ts = tt[k] + BAR_SEC
        while p < n and _visible_ts(order[p]) <= close_ts:
            _upsert(zones, order[p], k, params)
            p += 1
        high, low, close = hh[k], ll[k], cc[k]
        prev = cc[k - 1] if k else close
        for z in zones:
            top, bot = z.top, z.bot
            if low <= top and high >= bot and k > z.last_touch + params.right:
                z.touches += 1
                z.last_touch = k
        if k == i:                          # pivots and touches in, role flips not yet
            before = [replace(z, geometry=list(z.geometry)) for z in zones]
        for z in zones:
            top, bot = z.top, z.bot
            if z.res:
                if close > top and prev <= top:
                    z.res, z.flipped = False, True
            elif close < bot and prev >= bot:
                z.res, z.flipped = True, True
    return before, zones


def drawn(zones: List[Zone], close: float, atr15: float, params: Params) -> List[Zone]:
    """The zones the script draws at this price: the nearest `per_side` of each role, spaced."""
    gap = atr15 * GAP_ATR if atr15 > 0 else close * 0.003
    out: List[Zone] = []
    for res in (True, False):
        cand = [z for z in zones
                if z.res == res and z.touches >= params.min_touches
                and (z.top >= close if res else z.bot <= close)]
        cand.sort(key=lambda z: abs(z.mid - close))
        picked: List[Zone] = []
        for z in cand:
            if len(picked) >= params.per_side:
                break
            if any(abs(z.mid - y.mid) < gap for y in picked):
                continue
            picked.append(z)
        out += picked
    return out


def _two_candles_ok(z: Zone, params: Params) -> bool:
    allowed = {TF_15M: False, TF_1H: not params.one_candle_1h, TF_4H: not params.one_candle_4h}
    return all(allowed.get(t, False) for t in z.tags)

def _broke(o: np.ndarray, c: np.ndarray, k: int, z: Zone, buy: bool, params: Params) -> bool:
    """Did candle k break through the whole zone in this direction?
    Historical boundaries are used for each candle in a two-candle breakout
    sequence. A candle from before the zone existed (no geometry yet) vetoes
    the break: as in the script, a zone cannot be broken before its pivot
    arrived.
    """
    if k < 1:
        return False

    # Geometry effective on the breakout candle. None = zone not born yet.
    geom_now = _geometry_at(z, k)
    if geom_now is None:
        return False
    top_now, bot_now, tags_now = geom_now
    now = float(c[k])
    prev = float(c[k - 1])

    if buy:
        if not now > top_now:
            return False

        # One-candle path, judged on this bar's effective geometry.
        if prev <= bot_now:
            return True

        if not _two_candles_ok(replace(z, tags=tags_now), params) or k < 2:
            return False

        # Geometry effective on the first and intermediate candles.
        geom_first = _geometry_at(z, k - 2)
        geom_middle = _geometry_at(z, k - 1)
        if geom_first is None or geom_middle is None:
            return False
        _, bot_first, _ = geom_first
        top_middle, bot_middle, _ = geom_middle
        first_close = float(c[k - 2])
        middle_open = float(o[k - 1])
        middle_close = float(c[k - 1])
        current_open = float(o[k])

        return bool(
            first_close <= bot_first
            and middle_open < bot_middle
            and bot_middle < middle_close <= top_middle
            and bot_now < current_open <= top_now
        )

    if not now < bot_now:
        return False

    # One-candle path, judged on this bar's effective geometry.
    if prev >= top_now:
        return True

    if not _two_candles_ok(replace(z, tags=tags_now), params) or k < 2:
        return False

    # Geometry effective on the first and intermediate candles.
    geom_first = _geometry_at(z, k - 2)
    geom_middle = _geometry_at(z, k - 1)
    if geom_first is None or geom_middle is None:
        return False
    top_first, _, _ = geom_first
    top_middle, bot_middle, _ = geom_middle
    first_close = float(c[k - 2])
    middle_open = float(o[k - 1])
    middle_close = float(c[k - 1])
    current_open = float(o[k])

    return bool(
        first_close >= top_first
        and middle_open > top_middle
        and bot_middle <= middle_close < top_middle
        and bot_now <= current_open < top_now
    )

def _first_index(ts: np.ndarray, born_ts: int) -> int:
    """First 15m candle that closed at or after the zone was born."""
    return int(np.searchsorted(ts, born_ts - BAR_SEC))

def _live_break(o: np.ndarray, c: np.ndarray, ts: np.ndarray, start: int, end: int, z: Zone,
                params: Params) -> Tuple[Optional[str], int]:
    """Return the break still in force after candles start..end-1.

    Each historical candle is evaluated against the zone geometry that
    was effective at that candle, not the zone's latest boundaries.
    """
    side: Optional[str] = None
    at = -1

    for k in range(max(start, 1), end):
        geom = _geometry_at(z, k)
        if geom is None:
            continue                      # zone did not exist on this candle

        top, bot, _ = geom
        if side != BUY and _broke(o, c, k, z, True, params):
            side, at = BUY, k
        elif side != SELL and _broke(o, c, k, z, False, params):
            side, at = SELL, k
        elif (side == BUY and c[k] < bot) or (side == SELL and c[k] > top):
            side, at = None, -1

    return side, at

def _armed(c: np.ndarray, atr15: np.ndarray, ts: np.ndarray, i: int, start: int, z: Zone,
           buy: bool, alert_ts: int, params: Params) -> bool:
    """True when nothing blocks a bounce: no earlier alert or violation, or a clear close away
    from the zone since the latest of them.

    Every close is judged against the boundaries the zone held on that candle
    (the script's zone list as of that bar), not the zone's latest bounds.
    Candles from before the zone existed cannot count either way.
    """
    bad_ts = 0
    for k in range(start, i):
        geom = _geometry_at(z, k)
        if geom is None:
            continue
        top_k, bot_k, _ = geom
        if (c[k] < bot_k) if buy else (c[k] > top_k):
            bad_ts = int(ts[k])
    ref = max(bad_ts, alert_ts)
    if not ref:
        return True
    for k in range(max(start, int(np.searchsorted(ts[:i], ref, side="right"))), i):
        geom = _geometry_at(z, k)
        if geom is None:
            continue
        top_k, bot_k, _ = geom
        dist = params.rearm_atr * float(atr15[k])
        if (c[k] > top_k + dist) if buy else (c[k] < bot_k - dist):
            return True
    return False

# Sent alerts per zone and side: {"<zid>|<side>": [alert_candle_ts, retested_break_ts, bot, top]}
Marks = Dict[str, List[float]]


def _history(marks: Marks, z: Zone, side: str) -> List[List[float]]:
    """Marks that belong to `z`: its own and any of the same side on an overlapping price band. A
    zone is renamed when its founding pivot leaves the candle history; it keeps its history."""
    own = f"{z.zid}|{side}"
    return [v for k, v in marks.items()
            if k == own or (k.endswith(f"|{side}") and v[2] <= z.top and v[3] >= z.bot)]

def events(o: np.ndarray, c: np.ndarray, h: np.ndarray, l: np.ndarray,
           ts: np.ndarray, atr15: np.ndarray, i: int,
           before: List[Zone], params: Params, *, buy: bool, sell: bool,
           marks: Optional[Marks]) -> List[Hit]:
    """Events on closed 15m candle `i`. `marks` None = state unreadable: breakouts only."""
    if i < 2:
        return []
    now, prev = float(c[i]), float(c[i - 1])
    out: List[Hit] = []
    # Pine's alertconditions loop over ALL zones; drawing (nearest per_side, min gap,
    # min_touches) is display-only. Events likewise scan every zone. MTF_SR_MIN_TOUCHES
    # and the per-side display cap therefore do not gate events.
    for z in before:
        start = _first_index(ts[:i], z.born_ts)
        live_side, live_at = _live_break(o, c, ts, start, i, z, params)
        for side, want in ((BUY, buy), (SELL, sell)):
            if not want:
                continue
            is_buy = side == BUY

            def hit(mode: str, break_ts: int = 0) -> Hit:
                return Hit(mode, side, z.zid, z.bot, z.top, z.touches, z.tag, z.flipped,
                           int(ts[i]), break_ts)

            # Breakout: the zone is still on the far side of the move.
            if z.res == is_buy:
                if live_side != side and _broke(o, c, i, z, is_buy, params):
                    out.append(hit(BREAKOUT))
                continue
            touched = float(l[i]) <= z.top if is_buy else float(h[i]) >= z.bot
            closed_out = now > z.top if is_buy else now < z.bot
            held = prev >= z.bot if is_buy else prev <= z.top
            if marks is None or not (touched and closed_out and held):
                continue
            past = _history(marks, z, side)
            if live_side == side and int(ts[live_at]) not in {int(v[1]) for v in past}:
                out.append(hit(RETEST, int(ts[live_at])))
            elif _armed(c, atr15, ts, i, start, z, is_buy, int(max((v[0] for v in past), default=0)),
                        params):
                out.append(hit(BOUNCE))
    return out


def add_marks(marks: Marks, hits: List[Hit], keep_after_ts: int) -> Marks:
    """Marks after `hits` were alerted; entries older than the 15m window are dropped."""
    out = {k: list(v) for k, v in marks.items() if v[0] >= keep_after_ts}
    for x in hits:
        key = f"{x.zid}|{x.side}"
        old = out.get(key, [0, 0])
        out[key] = [x.candle_ts, x.break_ts if x.mode == RETEST else old[1], x.lo, x.hi]
    return out


def parse_marks(raw: Optional[str]) -> Marks:
    """Tolerant read of the stored value; anything unusable means no marks."""
    try:
        data = json.loads(raw) if raw else {}
        return {str(k): [int(v[0]), int(v[1]), float(v[2]), float(v[3])] for k, v in data.items()}
    except (ValueError, TypeError, IndexError, AttributeError):
        return {}


def opposing_zone(zones: List[Zone], high: float, low: float, close: float, buy: bool,
                  distance: float) -> Optional[Zone]:
    """The zone a new trade would run straight into: a BUY whose candle reached into or within
    `distance` under a resistance without closing above it, a SELL mirrored on a support."""
    for z in zones:
        if buy and z.res and high >= z.bot - distance and close <= z.top:
            return z
        if not buy and not z.res and low <= z.top + distance and close >= z.bot:
            return z
    return None


def trigger_hits(o: np.ndarray, c: np.ndarray, h: np.ndarray, l: np.ndarray, ts: np.ndarray, i: int,
                 before: List[Zone], params: Params, *, buy: bool, sell: bool,
                 strong_buy: bool, strong_sell: bool) -> List[Hit]:
    """Notification-only early warnings on closed 15m candle `i`, for 1H / 4H zones. Unlike
    events(), the candle CLOSES INSIDE the zone (BUY; SELL mirrors):
      breakout  resistance; green candle, previous close at or below the zone, and the candle
                shape `strong_buy` (the caller's MTF S/R candle rule).
      retest    red candle on a zone with a live bullish breakout; low not under the zone.
      bounce    red candle on a support with no live breakout; previous close not under the zone,
                low not under the zone."""
    if i < 2:
        return []
    now, prev, op = float(c[i]), float(c[i - 1]), float(o[i])
    high, low = float(h[i]), float(l[i])
    out: List[Hit] = []
    for z in before:
        if not any(tf in HTF_RESOLUTION for tf in z.tags) or not z.bot <= now <= z.top:
            continue
        live_side, live_at = _live_break(o, c, ts, _first_index(ts[:i], z.born_ts), i, z, params)
        for side, want, strong in ((BUY, buy, strong_buy), (SELL, sell, strong_sell)):
            if not want:
                continue
            is_buy = side == BUY

            def hit(mode: str, break_ts: int = 0) -> Hit:
                return Hit(mode, side, z.zid, z.bot, z.top, z.touches, z.tag, z.flipped,
                           int(ts[i]), break_ts)

            if z.res == is_buy:                          # still on the far side of the move
                with_move = now > op if is_buy else now < op
                from_outside = prev <= z.bot if is_buy else prev >= z.top
                crossed = now > z.bot if is_buy else now < z.top
                if strong and with_move and from_outside and crossed:
                    out.append(hit(BREAKOUT))
                continue
            against = now < op if is_buy else now > op      # a pullback candle
            wick_in = low >= z.bot if is_buy else high <= z.top
            held = prev >= z.bot if is_buy else prev <= z.top
            if not (against and wick_in):
                continue
            if live_side == side:
                out.append(hit(RETEST, int(ts[live_at])))
            elif held:
                out.append(hit(BOUNCE))
    return out


# Sent trigger messages: [zid, mode, side, bot, top, sent_ts]
TriggerLog = List[List[Any]]


def parse_trigger_log(raw: Optional[str]) -> TriggerLog:
    try:
        data = json.loads(raw) if raw else []
        return [[str(v[0]), str(v[1]), str(v[2]), float(v[3]), float(v[4]), int(v[5])] for v in data]
    except (ValueError, TypeError, IndexError, KeyError):
        return []


def renamed_zids(log: TriggerLog, x: Hit) -> List[str]:
    """Earlier names of the zone in `x`: same type and side, and each zone's middle inside the
    other's band. A merely overlapping neighbour does not match."""
    mid = (x.lo + x.hi) / 2.0
    return [v[0] for v in log
            if v[0] != x.zid and v[1] == x.mode and v[2] == x.side
            and x.lo <= (v[3] + v[4]) / 2.0 <= x.hi and v[3] <= mid <= v[4]]
