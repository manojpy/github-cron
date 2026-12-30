"""sr_flip - zones of "Support & Resistance Flip Zones [PhenLabs]", on 15m and 1H candles, with
the bot's breakout / retest / bounce events on closed 15m candles.

Pure computation: no Redis, no Telegram, no files. alerts.py does the wiring and
macd_unified.py supplies each pair's 1H zones (ZONES_1H), built once per 1H candle.

Zones are the script's own state machine run over the closed candles of one timeframe, as on a
chart of that timeframe (Zone timeframe = Chart): confirmed swings make or touch zones, a close
0.1 ATR beyond a zone breaks it, a retest flips it, and a zone dies after 500 candles without a
touch or on its 5th break. Only the zones the script would draw (at least `min_touches`, the
nearest `per_side` above and below price) can raise an alert.

Events on the last closed 15m candle (BUY; SELL mirrors):
  cross   close more than 0.1 ATR above the zone, price came from below it within two candles of
          the zone's timeframe (2 closes on 15m, 8 on 1H).
  retest  after such a break, this candle dips back to the zone and closes above it.
  bounce  price was above the zone, this candle touches it and closes above it.
A close (not a wick) past the middle of a zone switches off retest and bounce on it until a new
break: a close beyond the far edge and then a close out through the near edge.
"""
from __future__ import annotations

import json

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

BAR_SEC = 900
H1_SEC = 3600
HISTORY_1H = 1500         # 1H candles behind the 1H zones
CROSS_MAX_CANDLES = 2     # a 15m zone breakout may take one candle, or two with the first not yet through

# Fixed parameters of the script
ATR_LEN = 14
TOL, MINB, MAXB, MAXH, BUF, LEAVE = 0.15, 0.25, 0.6, 1.0, 0.1, 0.25
MAXAGE, MAXBREAK, CAP = 500, 4, 60
NEAR_GAP = 0.35

BOUNCE, RETEST, CROSS = "bounce", "retest", "cross"
BUY, SELL = "buy", "sell"


@dataclass(frozen=True)
class Params:
    swing_15m: int = 5
    swing_1h: int = 3
    min_touches: int = 2
    per_side: int = 3
    loopback: int = 290               # 15m candles: how long a break can be retested / a mark lives
    rearm_pct: float = 0.5
    touch_pct: float = 0.0
    cross_max_1h: int = 8             # 15m candles a 1H zone breakout may take (two 1H candles)


@dataclass
class Zone:
    top: float
    bot: float
    role: int                         # 1 support, -1 resistance (last confirmed role)
    born_ts: int                      # close time of the candle that created it
    touches: int = 1
    last_bar: int = 0
    pend: int = 0                     # 1 broken up / -1 broken down, waiting for a retest
    left: bool = False
    breaks: int = 0
    flips: int = 0


@dataclass(frozen=True)
class ZoneSet:
    """The zones of one timeframe after its last closed candle."""
    zones: List[Zone]
    atr: float                        # ATR(14) of that timeframe at that candle


# 1H zones per symbol for the current run. Missing = history unavailable: no 1H events.
ZONES_1H: Dict[str, ZoneSet] = {}


@dataclass(frozen=True)
class Hit:
    mode: str                         # BOUNCE | RETEST | CROSS
    side: str                         # BUY | SELL
    lo: float
    hi: float
    mark_ts: int                      # bounce/cross: this candle; retest: the breaking candle
    strength: int                     # touches of the zone
    tfs: str = ""                     # "15m" | "1H"

    @property
    def mid(self) -> float:
        return (self.hi + self.lo) / 2.0


def atr_rma(h: np.ndarray, l: np.ndarray, c: np.ndarray, length: int = ATR_LEN) -> np.ndarray:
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


def _find(zones: List[Zone], lo: float, hi: float, px: float, a: float) -> int:
    best, best_q = -1, 0.0
    for i, z in enumerate(zones):
        if lo <= z.top + TOL * a and hi >= z.bot - TOL * a:
            q = abs((z.top + z.bot) / 2.0 - px)
            if best < 0 or q < best_q:
                best, best_q = i, q
    return best


def _swing(zones: List[Zone], typ: int, px: float, body: float, bar: int, a: float,
           gap_bars: int, born_ts: int) -> None:
    """The script's f_swing: a touch of an existing zone, or a new zone."""
    depth = min(max(abs(px - body), MINB * a), MAXB * a)
    hi = px if typ == -1 else px + depth
    lo = px - depth if typ == -1 else px
    k = _find(zones, lo, hi, px, a)
    if k < 0:
        zones.append(Zone(hi, lo, typ, born_ts, last_bar=bar))
        if len(zones) > CAP:
            del zones[0]
        return
    z = zones[k]
    if bar - z.last_bar < gap_bars:
        return
    nt, nb = max(z.top, hi), min(z.bot, lo)
    ok = nt - nb <= MAXH * a and not any(
        i != k and nb <= q.top and nt >= q.bot for i, q in enumerate(zones))
    if ok:
        z.top, z.bot = nt, nb
    z.touches += 1
    z.last_bar = bar


def build(o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray, ts: np.ndarray,
          swing: int, tf_sec: int) -> ZoneSet:
    """Run the script over CLOSED candles of one timeframe (oldest first)."""
    n = len(c)
    atr = atr_rma(h, l, c)
    zones: List[Zone] = []
    L = int(swing)
    hh, ll = h.tolist(), l.tolist()
    oo, cc = o.tolist(), c.tolist()
    aa = atr.tolist()
    sh_bar = sl_bar = -1                       # last confirmed swing high / low (bar index)
    done_h = done_l = -1
    for i in range(n):
        if i >= 2 * L:
            p = i - L
            if (all(hh[p] > hh[p - k] for k in range(1, L + 1))
                    and all(hh[p] >= hh[p + k] for k in range(1, L + 1))):
                sh_bar = p
            if (all(ll[p] < ll[p - k] for k in range(1, L + 1))
                    and all(ll[p] <= ll[p + k] for k in range(1, L + 1))):
                sl_bar = p
        a = aa[i]
        if a != a:                             # ATR not ready: early swings are skipped
            done_h, done_l = sh_bar, sl_bar
            continue
        buf, close = BUF * a, cc[i]
        k = 0
        while k < len(zones):
            z = zones[k]
            drop = i - z.last_bar > MAXAGE
            if not drop:
                if z.pend == 0:
                    d = (1 if z.role == -1 and close > z.top + buf
                         else -1 if z.role == 1 and close < z.bot - buf else 0)
                    if d:
                        z.breaks += 1
                        if z.breaks > MAXBREAK:
                            drop = True
                        else:
                            z.pend, z.left = d, False
                else:
                    d = z.pend
                    near, far = (z.top, z.bot) if d == 1 else (z.bot, z.top)
                    ext = ll[i] if d == 1 else hh[i]
                    if d * (close - far) < -buf:
                        z.pend = 0                                    # failed break
                    elif z.left and d * (ext - near) <= 0 and d * (close - near) > 0:
                        z.role, z.pend = d, 0
                        z.flips += 1
                        z.touches += 1
                        z.last_bar = i
                    elif d * (ext - near) > LEAVE * a:
                        z.left = True
            if drop:
                del zones[k]
            else:
                k += 1
        born = int(ts[i]) + tf_sec
        if sh_bar >= 0 and sh_bar != done_h:
            done_h = sh_bar
            _swing(zones, -1, hh[sh_bar], max(oo[sh_bar], cc[sh_bar]), i - L, a, L, born)
        if sl_bar >= 0 and sl_bar != done_l:
            done_l = sl_bar
            _swing(zones, 1, ll[sl_bar], min(oo[sl_bar], cc[sl_bar]), i - L, a, L, born)
    last = float(atr[-1]) if n else float("nan")
    return ZoneSet(zones, last)


def drawn(zs: ZoneSet, close: float, params: Params) -> List[Zone]:
    """The zones the script draws at this price: the nearest `per_side` above and below."""
    a = zs.atr
    if not (np.isfinite(a) and a > 0):
        return []
    out: List[Zone] = []
    for side in (1, -1):
        cand = []
        for z in zs.zones:
            mid = (z.top + z.bot) / 2.0
            if z.touches >= params.min_touches and (mid >= close if side == 1 else mid < close):
                cand.append(z)
        cand.sort(key=lambda z: abs((z.top + z.bot) / 2.0 - close))
        pick: List[Zone] = []
        for z in cand:
            near = False
            if pick:
                y = pick[-1]
                near = max(z.bot - y.top, y.bot - z.top) < NEAR_GAP * a
                if near and z.touches > y.touches:
                    pick[-1] = z
            if not near:
                if len(pick) >= params.per_side:
                    break
                pick.append(z)
        out += pick
    return out


def zones_to_json(zs: ZoneSet) -> str:
    return json.dumps([zs.atr, [[z.top, z.bot, z.role, z.born_ts, z.touches, z.pend] for z in zs.zones]])


def zones_from_json(raw: str) -> ZoneSet:
    atr, rows = json.loads(raw)
    return ZoneSet([Zone(float(t), float(b), int(r), int(born), touches=int(n), pend=int(p))
                    for t, b, r, born, n, p in rows], float(atr))


def came_from(close: np.ndarray, bar: int, lo: float, hi: float) -> Tuple[int, int]:
    """(side, candles) of the move ending at `bar`: side is -1 if the last close outside the
    band before `bar` was below it, +1 if above, 0 if none; candles counts `bar` plus the
    closes inside the band in between."""
    j = bar - 1
    while j >= 0 and lo <= close[j] <= hi:
        j -= 1
    if j < 0:
        return 0, bar
    return (-1 if close[j] < lo else 1), bar - j


def _from_outside(c: np.ndarray, i: int, lo: float, hi: float, is_buy: bool) -> bool:
    """Going back from the candle before `i`, price was still on the correct side of the zone
    before any closes in the near half of it. A close past the middle makes it False."""
    mid = (lo + hi) / 2.0
    j = i - 1
    while j >= 0 and ((mid <= c[j] <= hi) if is_buy else (lo <= c[j] <= mid)):
        j -= 1
    return j >= 0 and bool(c[j] > hi if is_buy else c[j] < lo)


def _half_held(c: np.ndarray, i: int, lo: float, hi: float, is_buy: bool) -> bool:
    """False once a close up to `i` has gone past the middle of the zone, unless price has since
    broken it afresh: from beyond the far edge, out through the near edge."""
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


def _last_break(c: np.ndarray, start: int, i: int, lo: float, hi: float, buf: float,
                is_buy: bool) -> int:
    """Newest candle before `i` (from `start` on) that broke the zone this way, or -1."""
    for b in range(i - 1, max(start, 1) - 1, -1):
        through = c[b] > hi + buf if is_buy else c[b] < lo - buf
        if not through:
            continue
        side = came_from(c, b, lo - buf, hi + buf)[0]
        if side == (-1 if is_buy else 1):
            return b
    return -1


def events(c: np.ndarray, h: np.ndarray, l: np.ndarray, ts: np.ndarray, i: int, zs: ZoneSet,
           tf: str, params: Params, *, buy: bool, sell: bool) -> List[Hit]:
    """Raw events of one timeframe's zones on closed 15m candle `i` (marks not applied yet).
    Candle colour, wick and trend conditions are applied by the caller."""
    if i < 2:
        return []
    now, high, low, now_ts = float(c[i]), float(h[i]), float(l[i]), int(ts[i])
    tol = params.touch_pct / 100.0
    buf = BUF * zs.atr
    cross_max = params.cross_max_1h if tf == "1H" else CROSS_MAX_CANDLES
    out: List[Hit] = []
    for z in drawn(zs, now, params):
        if z.born_ts > now_ts:
            continue                                  # the zone did not exist before this candle
        lo, hi = z.bot, z.top
        born = int(np.searchsorted(ts[:i + 1], z.born_ts))
        first = max(born, i - params.loopback, 0)
        for side, want in ((BUY, buy), (SELL, sell)):
            if not want:
                continue
            is_buy = side == BUY
            through = now > hi + buf if is_buy else now < lo - buf
            if through:
                came, candles = came_from(c, i, lo - buf, hi + buf)
                if came == (-1 if is_buy else 1) and candles <= cross_max:
                    out.append(Hit(CROSS, side, lo, hi, now_ts, z.touches, tf))
            if not (now > hi if is_buy else now < lo):
                continue
            touched = low <= hi * (1 + tol) if is_buy else high >= lo * (1 - tol)
            if not touched:
                continue
            brk = _last_break(c, first, i, lo, hi, buf, is_buy)
            if brk >= 0:
                since = c[brk + 1:i + 1]
                if not bool(np.any(since < z_mid(lo, hi)) if is_buy else np.any(since > z_mid(lo, hi))):
                    out.append(Hit(RETEST, side, lo, hi, int(ts[brk]), z.touches, tf))
            start = max(first - cross_max, 0)     # one close before the zone for "from outside"
            seg = c[start:i + 1]
            last = len(seg) - 1
            if _from_outside(seg, last, lo, hi, is_buy) and _half_held(seg, last, lo, hi, is_buy):
                out.append(Hit(BOUNCE, side, lo, hi, now_ts, z.touches, tf))
    return out


def z_mid(lo: float, hi: float) -> float:
    return (lo + hi) / 2.0


def scan(o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray, ts: np.ndarray, i: int,
         params: Params, *, buy: bool, sell: bool,
         zones_1h: Optional[ZoneSet] = None) -> List[Hit]:
    """Every raw event on closed 15m candle `i`: the 15m zones (built here from the candles up
    to `i`) and the 1H zones handed in."""
    if i < 2:
        return []
    o, h, l, c, ts = o[:i + 1], h[:i + 1], l[:i + 1], c[:i + 1], ts[:i + 1].astype(np.int64)
    z15 = build(o, h, l, c, ts, params.swing_15m, BAR_SEC)
    out = events(c, h, l, ts, i, z15, "15m", params, buy=buy, sell=sell)
    if zones_1h is not None:
        out += events(c, h, l, ts, i, zones_1h, "1H", params, buy=buy, sell=sell)
    return out


# ── Marks: which zones already alerted ────────────────────────────────────
# One dict per side: {"b": [[lo, hi, alert_ts]], "r": [[lo, hi, break_ts]]}

Marks = Dict[str, List[List[float]]]


def _overlap(entry: List[float], lo: float, hi: float) -> bool:
    return entry[0] <= hi and entry[1] >= lo


def apply_marks(hits: List[Hit], marks: Marks, close: np.ndarray, ts: np.ndarray, i: int,
                params: Params, *, retest_on: bool, bounce_on: bool) -> List[Hit]:
    """Drop what already alerted. `hits` are one side's hits."""
    r = params.rearm_pct / 100.0

    def rearmed(m: List[float]) -> bool:
        """Since that alert, and before this candle, price closed away from the zone."""
        seg = close[int(np.searchsorted(ts[:i + 1], int(m[2]), side="right")):i]
        return bool(np.any(seg >= m[1] * (1 + r)) or np.any(seg <= m[0] * (1 - r)))

    def waiting(x: Hit) -> bool:
        """An overlapping zone alerted and price has not moved away from it since."""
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
