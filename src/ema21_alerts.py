"""ema21_alerts — independent 15m "21 EMA breakout-retest" alert (ema21_retest_buy / _sell).

Setup (BUY; SELL is the exact mirror), on CLOSED 15m candles only, EMA = Pine ta.ema(close, 21):

  1. CROSSOVER  a GREEN candle that crosses above the EMA (close > EMA and the previous close
                <= the previous EMA, i.e. ta.crossover(close, ema)).
  2. RETEST     within the next EMA21_RETEST_WINDOW_CANDLES (2) candles, a RED candle that closes
                ABOVE the EMA (its lower wick may dip under it) and qualifies by
                  * the existing bullish reversal detector (engulfing, piercing, morning star,
                    three soldiers, tweezer, harami, marubozu, pin bar ...), OR
                  * the relaxed wick test, upper wick / range <= Constants.MIN_WICK_RATIO (0.2).
                The FIRST qualifying candle is the retest; a later one never replaces it.
  3. BREAKOUT   after the retest candle has closed, a GREEN candle whose HIGH is above the retest
                high (wick or close). That candle is the alert candle. Never the retest itself.

Lifecycle: an opposite crossover (ta.crossunder for a BUY setup) before the breakout invalidates
the setup; no retest inside the window ends it ("no_retest"); no breakout within
EMA21_RETEST_EXPIRY_CANDLES (4) candles after the retest expires it; a breakout consumes it.
A new crossover starts a new setup. Nothing is carried beyond those bounds.

Filters (the only ones): the cloud row (Cirrus, Flow, Gaussian, RMA) read from the legacy gate
snapshot of the alert candle, and the 5m RMA 200 side test. No PPO / RSI / Ichimoku / MACD /
trend / CPR condition is applied.

Persistence: `evaluate_side` is a pure function of the closed candles, so every run replays the
last few candles and gets the same setups. The alert fires only when the breakout candle is the
LAST closed candle; Redis only remembers which setup identities were already handled
(pair, key, retest candle), so a retry, a restart or a re-run cannot alert or record twice.
An unknown claim state never delivers. Funnel counters (crossovers, retests, breakouts, expired,
invalidated, ...) are kept in the Redis hash `ema21_funnel`, each stage candle counted once.

Isolation (same pattern as smc_alerts.py): own registry rows (SMC-style research keys, so every
legacy reader already skips them), own claims (`e21d:` delivery, `e21s:` shadow row, `e21f:`
funnel), own Telegram message, never goes through the legacy gate / veto / cooldown / one-trade
slot, never writes a Recorded row: every signal gets ONE shadow row graded by the existing
outcome tracker. Default is shadow only (EMA21_RETEST_DELIVER = False).
"""
from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from alerts import (
    DIVIDER, _format_bias_header, _format_price, escape_markdown_v2, format_cloud_votes,
    queue_failed_alert,
)
from bot_config import Constants, cfg, format_ist_time, json_dumps, logger
from config_base import normalize_timestamp_array
from fetcher import detect_reversal_candle_pattern_with_context, get_last_closed_index_from_array
from gates import LEGACY_COMMON_SNAPSHOT
from indicators import calculate_rma_numpy, ema_loop_pine
from smc_alerts import _claim_resolved, _jsonable, _pending_ttl, _release_many, _write_rows
from smc_engine import contiguous_start
from state import RedisKeyPrefix, RedisStateStore, _execute_pipeline, _rc

__all__ = ["Setup", "Ema21Signal", "evaluate_side", "scan_pair", "run_ema21_scan",
           "format_ema21_message", "EMA21_FEATURE_VERSION", "KEYS", "FUNNEL_KEY"]

INTERVAL_MIN = 15
EMA21_FEATURE_VERSION = "ema21_1"
FAMILY = "ema21_retest"
KEYS = {"buy": "ema21_retest_buy", "sell": "ema21_retest_sell"}
FUNNEL_KEY = "ema21_funnel"
STAGES = ("cross", "retest", "breakout", "signal", "expired", "invalidated", "no_retest",
          "filtered_cloud", "filtered_rma200")

QualFn = Callable[[int], Optional[Tuple[str, str, float]]]


# ── pure state machine ────────────────────────────────────────────────────
@dataclass
class Setup:
    """One crossover -> retest -> breakout attempt. Indices are positions in the arrays that
    were passed to evaluate_side()."""
    side: str
    cross: int
    retest: Optional[int] = None
    qual: str = ""               # "pattern" | "wick" | "both"
    pattern: str = ""            # detector name when the pattern qualified
    wick_ratio: float = float("nan")
    level: float = float("nan")  # retest high (BUY) / retest low (SELL)
    outcome: str = "pending"     # pending | breakout | expired | invalidated | no_retest
    end: int = -1                # candle at which the setup ended (the alert candle for a breakout)
    break_by: str = ""           # "wick" | "close"


def wick_ratio(o: float, h: float, l: float, c: float, side: str) -> Optional[float]:
    """Wick that must be SHORT on the retest candle: upper wick for BUY, lower wick for SELL,
    as a fraction of the candle range (same definition as candle_info in fetcher.py).
    None for a zero-range candle."""
    rng = h - l
    if not rng > 0.0:
        return None
    if side == "buy":
        return float((h - max(o, c)) / rng)
    return float((min(o, c) - l) / rng)


def evaluate_side(side: str, o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray,
                  ema: np.ndarray, first: int, last: int, qual_fn: QualFn,
                  window: int, expiry: int) -> List[Setup]:
    """Run the setup state machine for one side over candles [first, last] and return every
    setup it touched (pending ones included). Pure: no I/O, no config.

    Order inside one candle: (1) an opposite crossover invalidates an open setup, otherwise
    (2) a setup waiting for its retest tests this candle (retest, else no_retest at the end of
    the window), a setup with a retest tests this candle for the breakout (else expiry), and
    only then (3) a free machine may start a new setup on a same-side crossover candle."""
    buy = side == "buy"
    out: List[Setup] = []
    cur: Optional[Setup] = None
    for k in range(max(1, first), last + 1):
        if buy:
            cross_same = bool(c[k] > ema[k] and c[k - 1] <= ema[k - 1])
            cross_opp = bool(c[k] < ema[k] and c[k - 1] >= ema[k - 1])
        else:
            cross_same = bool(c[k] < ema[k] and c[k - 1] >= ema[k - 1])
            cross_opp = bool(c[k] > ema[k] and c[k - 1] <= ema[k - 1])
        green = bool(c[k] > o[k])
        red = bool(c[k] < o[k])
        if cur is not None:
            if cross_opp:
                cur.outcome, cur.end = "invalidated", k
                out.append(cur)
                cur = None
            elif cur.retest is None:
                retest_colour = red if buy else green
                right_side = bool(c[k] > ema[k]) if buy else bool(c[k] < ema[k])
                q = qual_fn(k) if (retest_colour and right_side) else None
                if q is not None:
                    cur.retest, (cur.qual, cur.pattern, cur.wick_ratio) = k, q
                    cur.level = float(h[k] if buy else l[k])
                elif k - cur.cross >= window:
                    cur.outcome, cur.end = "no_retest", k
                    out.append(cur)
                    cur = None
            else:
                retest_k: int = cur.retest
                break_colour = green if buy else red
                broke = bool(h[k] > cur.level) if buy else bool(l[k] < cur.level)
                if break_colour and broke:
                    cur.outcome, cur.end = "breakout", k
                    closed_through = bool(c[k] > cur.level) if buy else bool(c[k] < cur.level)
                    cur.break_by = "close" if closed_through else "wick"
                    out.append(cur)
                    cur = None
                elif k - retest_k >= expiry:
                    cur.outcome, cur.end = "expired", k
                    out.append(cur)
                    cur = None
        if cur is None and cross_same and (green if buy else red):
            cur = Setup(side=side, cross=k)
    if cur is not None:
        out.append(cur)
    return out


def stage_events(setups: List[Setup], at: int) -> List[Tuple[str, str, int, str]]:
    """(side, stage, index, qual) for every stage that happened exactly on candle `at`."""
    ev: List[Tuple[str, str, int, str]] = []
    for s in setups:
        if s.cross == at:
            ev.append((s.side, "cross", at, ""))
        if s.retest == at:
            ev.append((s.side, "retest", at, s.qual))
        if s.outcome != "pending" and s.end == at:
            ev.append((s.side, s.outcome, at, s.qual))
    return ev


# ── per-pair scan (CPU only, no I/O) ──────────────────────────────────────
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
    ema_cross: float
    ema_retest: float
    ema_break: float
    cross_close: float
    retest_close: float
    retest_extreme: float        # retest low (BUY) / high (SELL): shows whether the wick dipped through the EMA
    break_extreme: float         # alert candle high (BUY) / low (SELL)
    clouds: Optional[Tuple[Optional[bool], ...]] = None
    rma200: Optional[float] = None
    close_5m: Optional[float] = None

    @property
    def setup_id(self) -> str:
        return f"{self.key}:{self.retest_ts}"

    @property
    def eid(self) -> str:
        return f"{self.pair}:{self.setup_id}"


@dataclass
class PairScan:
    i: Optional[int] = None
    ts: int = 0
    skipped: str = ""
    signals: List[Ema21Signal] = field(default_factory=list)
    events: List[Tuple[str, str, int, str]] = field(default_factory=list)   # (side, stage, ts, qual)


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
    EMA is recursive, so nothing before it may feed the setup."""
    sl = slice(start, i + 1)
    oo, hh, ll, cc = o[sl], h[sl], l[sl], c[sl]
    with np.errstate(invalid="ignore"):
        good = (np.isfinite(oo) & np.isfinite(hh) & np.isfinite(ll) & np.isfinite(cc)
                & (oo > 0) & (hh > 0) & (ll > 0) & (cc > 0)
                & (ll <= oo) & (ll <= cc) & (hh >= oo) & (hh >= cc))
    bad = np.flatnonzero(~good)
    return start if bad.size == 0 else start + int(bad[-1]) + 1


def cloud_check(pair: str, ts: int, side: str) -> Tuple[Optional[bool], Optional[Tuple[Optional[bool], ...]]]:
    """Cloud row of the alert candle for this side, from the legacy gate snapshot.
    (None, None) = snapshot missing / from another candle (fail closed).
    Votes are (Cirrus, Flow, Gaussian, RMA); only ENABLED clouds count and a vote that is not
    exactly True does not agree. Needs min(EMA21_RETEST_CLOUD_MIN_VOTES, enabled) agreeing."""
    snap = LEGACY_COMMON_SNAPSHOT.get(pair)
    if not snap or snap.get("ts") != int(ts):
        return None, None
    votes = snap.get(f"clouds_{side}")
    if not votes or len(votes) != 4:
        return None, None
    flags = (cfg.CIRRUS_CLOUD_ENABLED, cfg.DYNAMIC_FLOW_RIBBON_ENABLED,
             cfg.GAUSSIAN_TREND_ENABLED, cfg.RMA_CLOUD_ENABLED)
    enabled = [v for v, on in zip(votes, flags) if on]
    if not enabled:
        return True, tuple(votes)
    need = min(int(cfg.EMA21_RETEST_CLOUD_MIN_VOTES), len(enabled))
    return sum(1 for v in enabled if v is True) >= need, tuple(votes)


def rma200_check(pd_5m: Any, ts15: int, side: str) -> Tuple[Optional[bool], Optional[float], Optional[float]]:
    """Last 5m candle inside the alert candle (open = ts15 + 600) against the 5m RMA 200.
    (None, ...) = 5m candle missing or RMA not ready (fail closed)."""
    if pd_5m is None or len(pd_5m) == 0:
        return None, None, None
    try:
        ts5 = normalize_timestamp_array(pd_5m.ts)
        close5 = np.asarray(pd_5m.close, dtype=np.float64)
        want = int(ts15) + 600
        k = int(np.searchsorted(ts5, want))
        if k >= len(ts5) or int(ts5[k]) != want:
            return None, None, None
        rma = calculate_rma_numpy(close5, int(cfg.RMA_200_PERIOD))
        px, r = float(close5[k]), float(rma[k])
    except Exception:
        return None, None, None
    if not (np.isfinite(px) and np.isfinite(r) and r > 0):
        return None, None, None
    return (px > r) if side == "buy" else (px < r), px, r


def scan_pair(pair: str, pd_15m: Any, pd_5m: Any, reference_time: int) -> PairScan:
    """Evaluate the last CLOSED 15m candle of one pair. Never raises on bad data: a missing,
    stale, gapped or corrupt candle just yields an empty scan with `skipped` set."""
    res = PairScan()
    sides = _sides()
    if not sides or pd_15m is None or len(pd_15m) == 0:
        res.skipped = "no_data"
        return res
    i0 = get_last_closed_index_from_array(pd_15m.ts, INTERVAL_MIN, reference_time, pair)
    if i0 is None:
        res.skipped = "no_closed_candle"
        return res
    i = int(i0)
    res.i, res.ts = i, int(pd_15m.ts[i])
    start0 = contiguous_start(pd_15m.ts, i, int(cfg.EMA21_RETEST_HISTORY_BARS))
    o_all = np.asarray(pd_15m.open, dtype=np.float64)
    h_all = np.asarray(pd_15m.high, dtype=np.float64)
    l_all = np.asarray(pd_15m.low, dtype=np.float64)
    c_all = np.asarray(pd_15m.close, dtype=np.float64)
    start = _clean_start(o_all, h_all, l_all, c_all, start0, i)
    if start > i:
        res.skipped = "bad_candle"
        return res
    if i - start + 1 < int(cfg.EMA21_RETEST_MIN_HISTORY_BARS):
        res.skipped = "short_history"
        return res
    o, h, l, c = (a[start: i + 1] for a in (o_all, h_all, l_all, c_all))
    ema = np.asarray(ema_loop_pine(c, float(cfg.EMA21_RETEST_PERIOD)), dtype=np.float64)
    last = len(c) - 1
    if not np.all(np.isfinite(ema[max(0, last - 40):])):
        res.skipped = "bad_ema"
        return res
    window, expiry = int(cfg.EMA21_RETEST_WINDOW_CANDLES), int(cfg.EMA21_RETEST_EXPIRY_CANDLES)
    first = max(1, last - (window + expiry + 6))
    ts = np.asarray(pd_15m.ts[start: i + 1], dtype=np.int64)
    max_wick = float(Constants.MIN_WICK_RATIO)

    for side in sides:
        buy = side == "buy"

        def qual_fn(k: int, _buy: bool = buy, _side: str = side) -> Optional[Tuple[str, str, float]]:
            ratio = wick_ratio(float(o[k]), float(h[k]), float(l[k]), float(c[k]), _side)
            wick_ok = ratio is not None and ratio <= max_wick
            pat = False
            name = ""
            try:
                rb, rs, nm, _leg = detect_reversal_candle_pattern_with_context(pd_15m, start + k)
                pat = bool(rb if _buy else rs)
                name = str(nm or "") if pat else ""
            except Exception as exc:                     # a detector fault must not lose the wick route
                logger.debug(f"[{pair}] EMA21 pattern detector failed: {exc!r}")
            if not (wick_ok or pat):
                return None
            q = "both" if (wick_ok and pat) else ("pattern" if pat else "wick")
            return q, name, float(ratio) if ratio is not None else float("nan")

        setups = evaluate_side(side, o, h, l, c, ema, first, last, qual_fn, window, expiry)
        for sd, stage, idx, qual in stage_events(setups, last):
            res.events.append((sd, stage, int(ts[idx]), qual))
        for s in setups:
            if s.outcome != "breakout" or s.end != last or s.retest is None:
                continue
            ok_c, votes = (True, None) if not cfg.EMA21_RETEST_CLOUD_FILTER else cloud_check(pair, int(ts[last]), side)
            if cfg.EMA21_RETEST_CLOUD_FILTER and ok_c is not True:
                res.events.append((side, "filtered_cloud" if ok_c is False else "filtered_cloud_unavailable",
                                   int(ts[last]), s.qual))
                continue
            if cfg.ENABLE_GAUSSIAN_45M_COMMON_FILTER:
                snap45 = LEGACY_COMMON_SNAPSHOT.get(pair)
                ok45 = (bool(snap45.get(f"gaussian45_ok_{side}", False))
                        if snap45 and snap45.get("ts") == int(ts[last]) else False)
                if not ok45:
                    res.events.append((side, "filtered_gaussian45", int(ts[last]), s.qual))
                    continue
            px5: Optional[float] = None
            rma_v: Optional[float] = None
            if cfg.EMA21_RETEST_RMA200_FILTER:
                ok_r, px5, rma_v = rma200_check(pd_5m, int(ts[last]), side)
                if ok_r is not True:
                    res.events.append((side, "filtered_rma200" if ok_r is False else "filtered_rma200_unavailable",
                                       int(ts[last]), s.qual))
                    continue
            r = s.retest
            res.signals.append(Ema21Signal(
                pair=pair, side=side, key=KEYS[side], ts=int(ts[last]), price=float(c[last]),
                cross_ts=int(ts[s.cross]), retest_ts=int(ts[r]), level=float(s.level),
                break_by=s.break_by, qual=s.qual, pattern=s.pattern, wick_ratio=float(s.wick_ratio),
                candles_cross_to_retest=int(r - s.cross), candles_retest_to_break=int(last - r),
                ema_cross=float(ema[s.cross]), ema_retest=float(ema[r]), ema_break=float(ema[last]),
                cross_close=float(c[s.cross]), retest_close=float(c[r]),
                retest_extreme=float(l[r] if buy else h[r]),
                break_extreme=float(h[last] if buy else l[last]),
                clouds=votes, rma200=rma_v, close_5m=px5))
            res.events.append((side, "signal", int(ts[last]), s.qual))
    return res


# ── message ───────────────────────────────────────────────────────────────
def _px(x: float) -> str:
    return _format_price(float(x))


def _hm(ts: int) -> str:
    return format_ist_time(int(ts), "%H:%M IST")


def _qual_text(s: Ema21Signal) -> str:
    wick = "n/a" if not np.isfinite(s.wick_ratio) else f"{s.wick_ratio * 100:.0f}%"
    which = "upper wick" if s.side == "buy" else "lower wick"
    if s.qual == "both":
        return f"{s.pattern} + {which} {wick}"
    if s.qual == "pattern":
        return f"{s.pattern} (reversal pattern)"
    return f"{which} {wick} ≤ {int(Constants.MIN_WICK_RATIO * 100)}%"


def _signal_block(s: Ema21Signal, now: int) -> str:
    e = escape_markdown_v2
    buy = s.side == "buy"
    icon = "🟢" if buy else "🔴"
    word = "BUY" if buy else "SELL"
    cross_col, retest_col, break_col = ("green", "red", "green") if buy else ("red", "green", "red")
    side_word, wick_word, edge = ("above", "lower", "high") if buy else ("below", "upper", "low")
    dipped = (s.retest_extreme < s.ema_retest) if buy else (s.retest_extreme > s.ema_retest)
    lines = [
        e(f"{icon} {s.pair} — 21 EMA RETEST {word}"),
        e(f"Price: {_px(s.price)} · retest {edge} {_px(s.level)} broken by {s.break_by}"),
        e(f"📈 Crossover {_hm(s.cross_ts)}: {cross_col} candle closed {_px(s.cross_close)} {side_word} EMA {_px(s.ema_cross)}"),
        e(f"🔁 Retest {_hm(s.retest_ts)} (candle {s.candles_cross_to_retest} after crossover): {retest_col} candle closed "
          f"{_px(s.retest_close)} {side_word} EMA {_px(s.ema_retest)}"
          f"{f', {wick_word} wick pierced the EMA' if dipped else ''}"),
        e(f"✅ Retest qualified by: {_qual_text(s)}"),
        e(f"⚡ Breakout {_hm(s.ts)} ({s.candles_retest_to_break} candle(s) after retest): {break_col} candle "
          f"{edge} {_px(s.break_extreme)} through {_px(s.level)}"),
    ]
    if cfg.EMA21_RETEST_CLOUD_FILTER and s.clouds is not None and len(s.clouds) == 4:
        lines.append(e(format_cloud_votes(*s.clouds)))
    if s.rma200 is not None and s.close_5m is not None:
        lines.append(e(f"📍 5m RMA200 {_px(s.rma200)} · 5m close {_px(s.close_5m)} {side_word}"))
    lat = max(0, int(now) - (int(s.ts) + 900))
    lines.append(e(f"⏱️ {lat}s after candle close"))
    lines.append(e(f"ID {s.setup_id}"))
    return "\n".join(lines)


def format_ema21_message(sigs: List[Ema21Signal], bias_context: Optional[Any] = None,
                         now: Optional[int] = None) -> str:
    e = escape_markdown_v2
    now = int(time.time()) if now is None else int(now)
    body = "\n\n".join(_signal_block(s, now) for s in sigs)
    ts = max(int(s.ts) for s in sigs)
    foot = (f"📆  {e(format_ist_time(ts, '%d-%m-%Y'))}{' ' * 24}"
            f"⏰ {e(format_ist_time(ts, '%H:%M IST'))}")
    tail = [e("21 EMA retest · independent of the MACD alerts · event, not advice"), DIVIDER]
    if cfg.ENABLE_BIAS_HEADER and bias_context is not None:
        tail.append(_format_bias_header(bias_context))
    tail.append(foot)
    return f"{body}\n" + "\n".join(tail)


# ── shadow rows ───────────────────────────────────────────────────────────
def _row_context(s: Ema21Signal, disp: str, delivered: bool) -> Dict[str, Any]:
    return _jsonable({
        "feature_version": EMA21_FEATURE_VERSION,
        "smc": True,                       # smc_report / readers treat it like an SMC research row
        "smc_family": FAMILY,
        "smc_disposition": disp,
        "smc_delivered": bool(delivered),
        "smc_tier": "none",
        "smc_late": False,
        "smc_event_id": s.eid,
        "smc_setup_id": s.eid,
        "smc_exp": {},
        "ema21": {
            "qual": s.qual, "pattern": s.pattern, "wick_ratio": s.wick_ratio,
            "break_by": s.break_by, "level": s.level,
            "cross_ts": s.cross_ts, "retest_ts": s.retest_ts,
            "candles_cross_to_retest": s.candles_cross_to_retest,
            "candles_retest_to_break": s.candles_retest_to_break,
            "ema_cross": s.ema_cross, "ema_retest": s.ema_retest, "ema_break": s.ema_break,
            "retest_extreme": s.retest_extreme, "break_extreme": s.break_extreme,
            "clouds": list(s.clouds) if s.clouds is not None else None,
            "rma200": s.rma200, "close_5m": s.close_5m,
            "cloud_filter": bool(cfg.EMA21_RETEST_CLOUD_FILTER),
            "rma200_filter": bool(cfg.EMA21_RETEST_RMA200_FILTER),
            "window": int(cfg.EMA21_RETEST_WINDOW_CANDLES), "expiry": int(cfg.EMA21_RETEST_EXPIRY_CANDLES),
        },
        # this alert never reads the legacy cooldown / slot
        "cooldown_active": False, "cooldown_hit_ts": None, "recorded_active": False,
    })


def _shadow_entry(s: Ema21Signal, disp: str, delivered: bool) -> Tuple[str, str, int]:
    key = f"{RedisKeyPrefix.SHADOW_PENDING}{s.pair}:{s.key}:{int(s.ts)}"
    payload = json_dumps({
        "direction": s.side,
        "entry_ts": int(s.ts),
        "entry_price": float(s.price),
        # The outcome store drops a row without score/total; same placeholder as SMC "none" tier.
        "confluence_score": 0.0,
        "confluence_total": 3.0,
        "confluence_votes": None,
        "context": _row_context(s, disp, delivered),
    })
    return key, payload, _pending_ttl()


# ── run-level entry point ─────────────────────────────────────────────────
def _new_stats() -> Dict[str, int]:
    return {"pairs": 0, "signals": 0, "delivered": 0, "shadowed": 0, "duplicates": 0,
            "crossovers": 0, "retests": 0, "breakouts": 0, "filtered": 0, "expired": 0,
            "invalidated": 0, "no_retest": 0, "skipped": 0, "errors": 0}


async def run_ema21_scan(
    parsed_cache: Dict[str, Tuple[Any, Any, Any]],
    pairs: List[str],
    reference_time: int,
    state_db: RedisStateStore,
    telegram_queue: Any,
    log: logging.Logger,
    suppress_delivery: bool = False,
    global_budget: Optional[int] = None,
    bias_context: Optional[Any] = None,
) -> Dict[str, int]:
    """Scan every pair on its last closed 15m candle; shadow-record every signal once and
    deliver it only when EMA21_RETEST_DELIVER is on. Never raises; legacy alerts are
    unaffected. global_budget = Telegram alerts still allowed under MAX_ALERTS_PER_RUN."""
    stats = _new_stats()
    if not cfg.EMA21_RETEST_ENABLED:
        return stats
    try:
        return await _run(parsed_cache, pairs, reference_time, state_db, telegram_queue,
                          log, suppress_delivery, global_budget, bias_context, stats)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        stats["errors"] += 1
        log.error(f"EMA21 scan failed (legacy alerts unaffected): {exc!r}", exc_info=True)
        return stats


async def _run(parsed_cache, pairs, reference_time, sdb, tg, log, suppress,
               global_budget, bias_context, stats) -> Dict[str, int]:
    if cfg.DRY_RUN_MODE:
        log.info("📈 EMA21: DRY_RUN_MODE — scan skipped (nothing is claimed or recorded)")
        return stats
    if sdb.degraded:
        log.warning("📈 EMA21: Redis unavailable — scan skipped (no way to deduplicate)")
        return stats

    sem = asyncio.Semaphore(max(1, int(cfg.EVAL_CONCURRENCY_LIMIT)))

    async def _one(pair: str) -> Tuple[str, PairScan]:
        async with sem:
            d15, d5, _daily = (parsed_cache.get(pair) or (None, None, None))
            try:
                return pair, await asyncio.to_thread(scan_pair, pair, d15, d5, reference_time)
            except Exception as exc:
                log.warning(f"[{pair}] EMA21 analysis failed: {exc!r}")
                stats["errors"] += 1
                return pair, PairScan(skipped="error")

    scanned = await asyncio.gather(*[_one(p) for p in pairs])

    cands: List[Ema21Signal] = []
    funnel: List[Tuple[str, str, str, int, str]] = []       # (pair, side, stage, ts, qual)
    for pair, ps in scanned:
        if ps.skipped:
            stats["skipped"] += 1
            continue
        stats["pairs"] += 1
        for side, stage, ts, qual in ps.events:
            funnel.append((pair, side, stage, ts, qual))
        cands.extend(ps.signals)
    stats["signals"] = len(cands)

    await _count_funnel(sdb, funnel, stats, log)

    if not cands:
        _log_stats(log, stats)
        return stats

    # ── delivery selection ──
    ttl = int(cfg.EMA21_RETEST_EVENT_TTL_HOURS) * 3600
    can_send = bool(cfg.EMA21_RETEST_DELIVER) and not suppress
    why_not: Dict[str, str] = {}
    deliverable: List[Ema21Signal] = []
    for s in cands:
        if not can_send:
            why_not[s.eid] = "delivery_off"
        else:
            deliverable.append(s)
    deliverable.sort(key=lambda x: (x.pair, x.key))
    cap = max(0, int(cfg.EMA21_RETEST_MAX_PER_RUN))
    if global_budget is not None:
        cap = min(cap, max(0, int(global_budget)))
    selected: List[Ema21Signal] = []
    duplicates: set = set()
    releases: List[str] = []
    if deliverable and cap > 0:
        pre = deliverable[:cap]
        flags = await _claim_resolved(sdb, [f"e21d:{s.eid}" for s in pre], ttl, stats)
        for s, got in zip(pre, flags):
            if got is None:
                why_not[s.eid] = "claim_error"
            elif not got:
                duplicates.add(s.eid)
                stats["duplicates"] += 1
            else:
                selected.append(s)
    for s in deliverable[cap:]:
        why_not[s.eid] = "over_cap"

    delivered_ids: set = set()
    if selected:
        delivered_ids = await _deliver(selected, reference_time, sdb, tg, log, stats, why_not,
                                       releases, bias_context)

    # ── shadow rows: every non-duplicate signal, once per setup identity ──
    to_shadow: List[Tuple[Ema21Signal, str, bool]] = []
    for s in cands:
        if s.eid in duplicates and s.eid not in delivered_ids:
            continue
        if s.eid in delivered_ids:
            to_shadow.append((s, why_not.get(s.eid, "delivered"), True))
        else:
            to_shadow.append((s, why_not.get(s.eid, "not_delivered"), False))
    if to_shadow and cfg.ENABLE_BRAIN:
        releases.extend(await _record_shadows(sdb, to_shadow, log, stats, ttl))
    if releases:
        await _release_many(sdb, releases)
    _log_stats(log, stats)
    return stats


def _log_stats(log: logging.Logger, stats: Dict[str, int]) -> None:
    if any(stats[k] for k in ("crossovers", "retests", "breakouts", "signals", "expired",
                              "invalidated", "no_retest", "errors")):
        log.info(
            f"📈 EMA21: pairs={stats['pairs']} cross={stats['crossovers']} retest={stats['retests']} "
            f"breakout={stats['breakouts']} signals={stats['signals']} filtered={stats['filtered']} "
            f"expired={stats['expired']} invalidated={stats['invalidated']} no_retest={stats['no_retest']} "
            f"delivered={stats['delivered']} shadowed={stats['shadowed']} duplicates={stats['duplicates']} "
            f"skipped={stats['skipped']} errors={stats['errors']}")


async def _count_funnel(sdb: RedisStateStore, funnel: List[Tuple[str, str, str, int, str]],
                        stats: Dict[str, int], log: logging.Logger) -> None:
    """Persist the stage counters once per stage candle. A claim per (pair, side, stage, candle)
    makes a replayed run count nothing twice; a failure here never affects the alerts."""
    if not funnel:
        return
    try:
        names = [f"e21f:{p}:{sd}:{st}:{ts}" for p, sd, st, ts, _q in funnel]
        flags = await _claim_resolved(sdb, names, 6 * 3600, stats)
        fresh = [f for f, g in zip(funnel, flags) if g]
        if not fresh:
            return
        inc: Dict[str, int] = {}
        for _p, sd, st, _ts, qual in fresh:
            inc[f"{sd}:{st}"] = inc.get(f"{sd}:{st}", 0) + 1
            if qual and st in ("retest", "breakout", "signal"):
                inc[f"{sd}:{st}:{qual}"] = inc.get(f"{sd}:{st}:{qual}", 0) + 1
            stat = {"cross": "crossovers", "retest": "retests", "breakout": "breakouts",
                    "expired": "expired", "invalidated": "invalidated", "no_retest": "no_retest"}.get(st)
            if stat:
                stats[stat] += 1
            elif st.startswith("filtered"):
                stats["filtered"] += 1
        if sdb.degraded or not sdb._redis:
            return
        async with _rc(sdb._redis).pipeline(transaction=False) as pipe:
            for field_name, n in inc.items():
                pipe.hincrby(FUNNEL_KEY, field_name, n)
            pipe.expire(FUNNEL_KEY, 400 * 86400)
            await asyncio.wait_for(_execute_pipeline(pipe), timeout=4.0)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        log.warning(f"EMA21 funnel counters not saved (non-fatal): {exc!r}")


async def _deliver(selected, reference_time, sdb, tg, log, stats, why_not, releases,
                   bias_context) -> set:
    """ONE Telegram message for the selected signals. A failed send is parked in the DLQ
    (no outcome rows are owed: rows come from the shadow step, claim-guarded); if even that
    fails the delivery claims are released so the next run can retry."""
    message = format_ema21_message(selected, bias_context)
    sent = False
    try:
        sent = bool(await tg.send(message))
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        log.error(f"EMA21 Telegram send raised: {exc!r}")
    ids = {s.eid for s in selected}
    if sent:
        stats["delivered"] += len(selected)
        return ids
    queued = await queue_failed_alert(sdb, "EMA21", message, int(reference_time), [], "ema21", log,
                                      outcomes=[])
    if queued:
        for eid in ids:
            why_not[eid] = "send_failed_queued"
        return ids
    for s in selected:
        releases.append(f"e21d:{s.eid}")
        why_not[s.eid] = "send_failed"
    stats["errors"] += 1
    return set()


async def _record_shadows(sdb, items, log, stats, ttl) -> List[str]:
    """Claim (e21s:) then write one SHADOW_PENDING row per setup identity. Returns claim names to
    release when the row write fails (the next run retries)."""
    names = [f"e21s:{s.eid}" for s, _d, _dl in items]
    flags = await _claim_resolved(sdb, names, ttl, stats)
    owned = [it for it, g in zip(items, flags) if g]
    if not owned:
        return []
    rows = [_shadow_entry(s, d, dl) for s, d, dl in owned]
    if not await _write_rows(sdb, rows):
        stats["errors"] += 1
        return [f"e21s:{s.eid}" for s, _d, _dl in owned]
    for s, d, dl in owned:
        stats["shadowed"] += 1
        if getattr(cfg, "ENABLE_SHADOW_ALERT_NOTICE", False) and hasattr(sdb, "shadow_notice_events"):
            sdb.shadow_notice_events.append({
                "pair": s.pair, "alert_key": s.key, "direction": s.side,
                "entry_ts": int(s.ts), "entry_price": float(s.price),
                "score": 0.0, "total": 3.0, "reason": str(d)})
        log.info(f"[{s.pair}] EMA21 shadow row: {s.key} @ {int(s.ts)} qual={s.qual} ({d})")
    return []
