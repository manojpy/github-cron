"""pdhl - Previous Day High / Low breakout + retest on closed 15m candles.

Pure computation: no Redis, no Telegram. macd_unified.py caches the zones once per day and runs
the scan; alerts.py adds the candle, CPR and once-per-day rules and sends.

Day = UTC day (the exchange's daily candle, 05:30 IST rollover).
Zone = level +/- width x ATR(14, 15m) measured on the previous day's last 15m candle, so it is
fixed for the whole day.

BUY (SELL mirrors on the PDL zone):
  breakout      a candle of today closes above the zone top and the candle before it did not.
  invalidated   any later candle with its low under the zone bottom. Only a fresh breakout helps.
  retest        a later candle with low <= zone top that closes above the zone top.
The state is replayed from today's candles on every run, so a missed run changes nothing.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional

import numpy as np

import mtf_sr

BAR_SEC = 900
DAY_SEC = 86400
CACHE_SCHEMA = 1
MIN_ATR_BARS = 100          # unbroken 15m candles needed behind the day boundary

NONE, WAITING, INVALIDATED, UNAVAILABLE = "none", "waiting", "invalidated", "unavailable"


@dataclass(frozen=True)
class Levels:
    day: int                 # UTC day number the zones are valid FOR
    pdh: float
    pdl: float
    half: float              # zone half-width

    def zone(self, buy: bool) -> tuple:
        level = self.pdh if buy else self.pdl
        return level - self.half, level + self.half          # (bottom, top)


@dataclass(frozen=True)
class Setup:
    status: str = NONE
    breakout_ts: int = 0
    invalid_ts: int = 0
    retest: bool = False     # the signal candle itself is a valid retest (geometry only)


# This run's results: pair -> {"ts": signal candle, "levels": Levels, "buy": Setup, "sell": Setup}
SETUPS: Dict[str, Dict[str, Any]] = {}


def levels_to_json(x: Levels) -> str:
    return json.dumps({"v": CACHE_SCHEMA, **asdict(x)})


def levels_from_json(raw: str, day: int) -> Levels:
    """Raises ValueError on anything that is not a clean payload of this schema and day."""
    d = json.loads(raw)
    if d["v"] != CACHE_SCHEMA or int(d["day"]) != day:
        raise ValueError("schema or day")
    x = Levels(day, float(d["pdh"]), float(d["pdl"]), float(d["half"]))
    if not (np.isfinite([x.pdh, x.pdl, x.half]).all() and x.pdh >= x.pdl > 0 and x.half >= 0):
        raise ValueError("bad levels")
    return x


def build_levels(daily: Dict[str, np.ndarray], h: np.ndarray, l: np.ndarray, c: np.ndarray,
                 ts: np.ndarray, day: int, width: float, atr_len: int = 14) -> Optional[Levels]:
    """Zones for UTC day `day`, or None when yesterday's daily candle or the 15m candles up to the
    day boundary are missing or broken (fail closed)."""
    found: Any = np.flatnonzero(daily["timestamp"] // DAY_SEC == day - 1)
    if found.size != 1:
        return None
    k = int(found[0])
    pdh, pdl = float(daily["high"][k]), float(daily["low"][k])
    if not (np.isfinite(pdh) and np.isfinite(pdl) and pdh >= pdl > 0):
        return None
    run = mtf_sr.contiguous_tail(ts, BAR_SEC, day * DAY_SEC - BAR_SEC)
    if run is None or len(ts[run]) < MIN_ATR_BARS:
        return None
    atr = float(mtf_sr.atr_rma(h[run], l[run], c[run], atr_len)[-1])
    if not (np.isfinite(atr) and atr > 0):
        return None
    return Levels(day, pdh, pdl, atr * width)


def scan(o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray, ts: np.ndarray, i: int,
         levels: Levels, buy: bool) -> Setup:
    """The setup as of closed candle `i`."""
    start: Any = np.flatnonzero(ts[:i + 1] == levels.day * DAY_SEC)
    if start.size != 1 or int(start[0]) < 1 or int(ts[i]) // DAY_SEC != levels.day:
        return Setup(UNAVAILABLE)
    first = int(start[0])
    seg = slice(first - 1, i + 1)
    so, sh, sl, sc = o[seg], h[seg], l[seg], c[seg]
    if (np.any(np.diff(ts[seg]) != BAR_SEC) or not np.isfinite([so, sh, sl, sc]).all()
            or np.any(sl <= 0) or np.any(sh < np.maximum(so, sc)) or np.any(sl > np.minimum(so, sc))):
        return Setup(UNAVAILABLE)

    bot, top = levels.zone(buy)
    status, broke, invalid, retest = NONE, 0, 0, False
    for k in range(first, i + 1):
        close, prev = float(c[k]), float(c[k - 1])
        if status == WAITING:
            if (float(l[k]) < bot) if buy else (float(h[k]) > top):
                status, invalid = INVALIDATED, int(ts[k])
            elif k == i:
                retest = (float(l[k]) <= top < close) if buy else (float(h[k]) >= bot > close)
        # Also on the candle that has just cancelled the old setup: it can be the fresh breakout.
        if status != WAITING and ((close > top >= prev) if buy else (close < bot <= prev)):
            status, broke, invalid = WAITING, int(ts[k]), 0
    return Setup(status, broke, invalid, retest)
