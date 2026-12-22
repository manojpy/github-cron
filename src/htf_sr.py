"""htf_sr - HTF Support / Resistance levels (port of "HTF Support/Resistance [BigBeluga]").

Pure computation: no Redis, no Telegram, no files. htf_sr_alerts.py does the wiring.

Every level and every break / flip is rebuilt on each run from the fully closed
15m candles, so nothing can repaint or drift:
  * 1H and 4H bars are aggregated from 15m candles; an unfinished bar is never used.
  * A pivot exists only after `length` bars to its right have closed.
  * A level breaks on a 15m CLOSE beyond it (it then flips side). A second close
    back through a flipped level removes it.
Only what cannot be rebuilt from candles (which levels already alerted) is kept
in Redis, as {level_id: [retest_alert_ts, bounce_alert_ts]}.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

BASE_SEC = 900
TIMEFRAMES: Tuple[Tuple[str, int], ...] = (("4H", 14400), ("1H", 3600), ("15m", 900))
TF_SECONDS = dict(TIMEFRAMES)
TF_RANK = {"4H": 0, "1H": 1, "15m": 2}


@dataclass(frozen=True)
class Level:
    tf: str
    is_high: bool          # True = pivot high (born as resistance)
    price: float
    pivot_ts: int          # open time of the pivot bar on its own timeframe
    broken_ts: int         # 15m candle that closed through it (0 = intact)

    @property
    def level_id(self) -> str:
        return f"{self.tf}|{'H' if self.is_high else 'L'}|{self.pivot_ts}"

    @property
    def is_support(self) -> bool:
        """Current role: an intact pivot low, or a broken (flipped) pivot high."""
        return self.is_high if self.broken_ts else not self.is_high


@dataclass(frozen=True)
class Touch:
    """A live level that the current candle touched and closed on the holding side of."""
    level: Level
    retest_ok: bool        # flipped level, dipped into the retest zone and rejected
    bounce_ok: bool        # exact Pine touch formula


def aggregate(ts: np.ndarray, high: np.ndarray, low: np.ndarray, tf_sec: int
              ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(bar_open_ts, high, low) of the CLOSED bars built from closed 15m candles."""
    if tf_sec == BASE_SEC:
        return ts, high, low
    if len(ts) == 0:
        return ts[:0], high[:0], low[:0]
    bucket = ts - (ts % tf_sec)
    starts = np.flatnonzero(np.r_[True, bucket[1:] != bucket[:-1]])
    b_ts = bucket[starts]
    b_high = np.maximum.reduceat(high, starts)
    b_low = np.minimum.reduceat(low, starts)
    keep = b_ts + tf_sec <= int(ts[-1]) + BASE_SEC      # the bar has closed
    keep[0] = keep[0] and int(ts[0]) == int(b_ts[0])    # history starts mid-bar
    return b_ts[keep], b_high[keep], b_low[keep]


def pivot_indices(values: np.ndarray, length: int, is_high: bool) -> np.ndarray:
    """Bars strictly higher (lower) than `length` bars on each side."""
    n = len(values)
    if n < 2 * length + 1:
        return np.empty(0, dtype=np.int64)
    v = values if is_high else -values
    win = np.lib.stride_tricks.sliding_window_view(v, 2 * length + 1)
    centre = win[:, length]
    ok = (centre > win[:, :length].max(axis=1)) & (centre > win[:, length + 1:].max(axis=1))
    return np.flatnonzero(ok) + length


def build_levels(ts: np.ndarray, high: np.ndarray, low: np.ndarray, close: np.ndarray,
                 tf: str, length: int, max_bars: int) -> List[Level]:
    """Live levels of one timeframe as of the last candle of the arrays."""
    tf_sec = TF_SECONDS[tf]
    b_ts, b_high, b_low = aggregate(ts, high, low, tf_sec)
    out: List[Level] = []
    for is_high, values in ((True, b_high), (False, b_low)):
        for p in pivot_indices(values, length, is_high):
            if len(b_ts) - 1 - p > max_bars:
                continue
            price = float(values[p])
            known_at = int(b_ts[p + length]) + tf_sec        # close of the last right-side bar
            start = int(np.searchsorted(ts, known_at))
            after = close[start:]
            hit = np.flatnonzero(after > price if is_high else after < price)
            broken_ts = 0
            if len(hit):
                k = start + int(hit[0])
                back = close[k + 1:]
                if np.any(back < price if is_high else back > price):
                    continue                                  # closed back through: level is dead
                broken_ts = int(ts[k])
            out.append(Level(tf, is_high, price, int(b_ts[p]), broken_ts))
    return out


def find_touches(levels: Sequence[Level], ts_now: int, high: float, low: float, close: float,
                 direction: str) -> List[Touch]:
    """Levels the current closed candle can alert on for `direction` ("buy" / "sell")."""
    out: List[Touch] = []
    buy = direction == "buy"
    for lv in levels:
        if lv.is_support != buy:
            continue
        if lv.broken_ts and lv.broken_ts >= ts_now:
            continue                                          # the breaking candle never alerts
        p = lv.price
        if buy:
            if not close > p:
                continue
            bounce = low * 1.0009 >= p and low * 0.999 <= p
            retest = bool(lv.broken_ts) and low <= p * 1.0009
        else:
            if not close < p:
                continue
            bounce = high * 1.0009 >= p and high * 0.9999 <= p
            retest = bool(lv.broken_ts) and high >= p * 0.9999
        if bounce or retest:
            out.append(Touch(lv, retest, bounce))
    return out


def rearmed(level: Level, bounce_ts: int, ts: np.ndarray, close: np.ndarray, rearm_pct: float) -> bool:
    """True when, after the last bounce alert and before the current candle, price
    closed away from the touch zone by rearm_pct percent."""
    seg = close[int(np.searchsorted(ts, bounce_ts, side="right")):-1]
    if level.is_support:
        return bool(np.any(seg >= level.price / 0.999 * (1.0 + rearm_pct / 100.0)))
    return bool(np.any(seg <= level.price / 1.0009 * (1.0 - rearm_pct / 100.0)))


def resolve_mode(touch: Touch, entry: Optional[Sequence[int]], ts: np.ndarray, close: np.ndarray,
                 *, retest_on: bool, bounce_on: bool, consumed_bounce: bool,
                 rearm_pct: float) -> Optional[str]:
    """"RETEST", "BOUNCE" or None. `entry` = [retest_alert_ts, bounce_alert_ts]."""
    retest_ts, bounce_ts = (int(entry[0]), int(entry[1])) if entry else (0, 0)
    if touch.level.broken_ts and not retest_ts:               # Broken: retest only
        return "RETEST" if retest_on and touch.retest_ok else None
    if touch.level.broken_ts and not consumed_bounce:         # Consumed, bounce disabled
        return None
    if not (bounce_on and touch.bounce_ok):                   # Intact (or Consumed): bounce
        return None
    if bounce_ts and not rearmed(touch.level, bounce_ts, ts, close, rearm_pct):
        return None
    return "BOUNCE"