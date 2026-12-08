"""ema21_alerts — independent 15m "line breakout-retest" alerts.

One state machine, four lines. The line is what price must cross:

  ema21   ema21_retest_buy / _sell      EMA(close, 21) on 15m closes (Pine ta.ema)
  vwap    vwap_retest_buy / _sell       daily-anchored VWAP on 15m candles
  flow    flow_retest_buy / _sell       Dynamic Flow Ribbon line (cross needs the ribbon colour to agree)
  cirrus  cirrus_retest_buy / _sell     TOP Cirrus line (BUY, cloud green) / BOTTOM Cirrus line (SELL, cloud red)

Whatever timeframe an indicator is kept on (the Cirrus follows CIRRUS_CROSS_TF), every candle that is
analysed is a CLOSED 15m candle; a 5m Cirrus is read at the 5m bar that closes with the 15m candle.

Setup (BUY; SELL is the exact mirror), "line" = the line above:

  1. CROSSOVER  a GREEN candle, any size or shape, that closes ABOVE the line after the previous close
                was at or below the previous line value.
  2. RETEST     within the next EMA21_RETEST_WINDOW_CANDLES (2) closed candles, a RED candle that
                closes ABOVE the line (its lower wick may dip under it). ANY red candle counts: no
                wick, pattern or relaxed condition is asked of it. The FIRST such candle is the
                retest and its HIGH is recorded; a later one never replaces it.
  3. BREAKOUT   a later GREEN candle whose HIGH is above the retest high (wick or close), no later than
                EMA21_RETEST_MAX_CANDLES (5) candles after the crossover, counting the crossover
                candle as candle 1. That candle must qualify by
                  * an existing bullish reversal pattern (fetcher.detect_reversal_candle_pattern), OR
                  * the relaxed wick test, upper wick / range <= Constants.MIN_WICK_RATIO (0.2).
                A green candle that breaks the high but does not qualify is not the trigger; the
                setup keeps waiting until the horizon.

Void: any candle after the crossover that CLOSES below the line voids the setup. A setup also ends
without an alert as "no_retest" (no retest inside the window) or "expired" (no qualifying breakout
by the horizon). A new crossover starts a new setup.

Common conditions: the alert candle is then judged by gates.passes_legacy_common_wick, the SAME
check the MACD alerts and Elliott use (relaxed trend gate, CPR, Ichimoku common filter, the 45m
Gaussian filter, and wick-or-reversal), when EMA21_RETEST_RESPECT_LEGACY_GATE is on. A signal
that fails is NOT dropped: it is recorded as a shadow row with disposition "legacy_gate:<why>" and
is not delivered. The optional cloud-vote and 5m RMA 200 filters (default off, the legacy gate
already contains them) are handled the same way.

Persistence: `evaluate_side` is a pure function of the closed candles, so every run replays the
last few candles and gets the same setups. The alert fires only when the breakout candle is the
LAST closed candle; Redis only remembers which setup identities were already handled
(pair, key, retest candle), so a retry, a restart or a re-run cannot alert or record twice.
An unknown claim state never delivers. Funnel counters (crossovers, retests, breakouts, expired,
invalidated, ...) are kept in the Redis hash `ema21_funnel`, each stage candle counted once; the
EMA21 line keeps the original field names ("buy:cross"), the other lines are prefixed ("vwap:buy:cross").

Isolation (same pattern as smc_alerts.py): own registry rows (SMC-style research keys, so every
legacy reader already skips them), own claims (`e21d:` delivery, `e21s:` shadow row, `e21f:`
funnel), own Telegram message, never goes through the legacy veto / cooldown / one-trade
slot, never writes a Recorded row: every signal gets ONE shadow row graded by the existing
outcome tracker. Default is shadow only (EMA21_RETEST_DELIVER / LINE_RETEST_DELIVER = False).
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
from gates import LEGACY_COMMON_SNAPSHOT, passes_legacy_common_wick
from indicators import (
    calculate_cirrus_cloud_numpy, calculate_dynamic_flow_ribbon_numpy, calculate_rma_numpy,
    calculate_vwap_numpy, ema_loop_pine,
)
from smc_alerts import _claim_resolved, _jsonable, _pending_ttl, _release_many, _write_rows
from smc_engine import contiguous_start
from state import RedisKeyPrefix, RedisStateStore, _execute_pipeline, _rc

__all__ = ["Setup", "Ema21Signal", "LineSpec", "LINES", "evaluate_side", "scan_pair", "run_ema21_scan",
           "enabled_lines", "format_ema21_message", "EMA21_FEATURE_VERSION", "KEYS", "FUNNEL_KEY"]

INTERVAL_MIN = 15
EMA21_FEATURE_VERSION = "ema21_2"
FUNNEL_KEY = "ema21_funnel"
STAGES = ("cross", "retest", "breakout", "signal", "expired", "invalidated", "no_retest",
          "filtered_legacy_gate", "filtered_cloud", "filtered_rma200")

# (qualification, reversal-pattern name, wick ratio) of a breakout candle; None = does not qualify
QualFn = Callable[[int], Optional[Tuple[str, str, float]]]


@dataclass(frozen=True)
class LineSpec:
    name: str                    # internal name, also the funnel prefix for every line except ema21
    label: str                   # words used in the Telegram message
    family: str                  # smc_family written to the shadow row
    keys: Dict[str, str]         # side -> alert key (registered in alert_registry)


LINES: Dict[str, LineSpec] = {
    "ema21": LineSpec("ema21", "21 EMA", "ema21_retest",
                      {"buy": "ema21_retest_buy", "sell": "ema21_retest_sell"}),
    "vwap": LineSpec("vwap", "VWAP", "vwap_retest",
                     {"buy": "vwap_retest_buy", "sell": "vwap_retest_sell"}),
    "flow": LineSpec("flow", "Dynamic Flow", "flow_retest",
                     {"buy": "flow_retest_buy", "sell": "flow_retest_sell"}),
    "cirrus": LineSpec("cirrus", "Cirrus", "cirrus_retest",
                       {"buy": "cirrus_retest_buy", "sell": "cirrus_retest_sell"}),
}
KEYS = LINES["ema21"].keys          # kept for importers of the original module


def enabled_lines() -> List[str]:
    """Lines switched on, in a fixed order. Empty = the whole module is off."""
    out: List[str] = []
    if cfg.EMA21_RETEST_ENABLED:
        out.append("ema21")
    if cfg.VWAP_RETEST_ENABLED:
        out.append("vwap")
    if cfg.DYNAMIC_FLOW_RETEST_ENABLED:
        out.append("flow")
    if cfg.CIRRUS_RETEST_ENABLED:
        out.append("cirrus")
    return out


def _deliver_on(line: str) -> bool:
    return bool(cfg.EMA21_RETEST_DELIVER if line == "ema21" else cfg.LINE_RETEST_DELIVER)


# ── pure state machine ────────────────────────────────────────────────────
@dataclass
class Setup:
    """One crossover -> retest -> breakout attempt. Indices are positions in the arrays that
    were passed to evaluate_side()."""
    side: str
    cross: int
    retest: Optional[int] = None
    qual: str = ""               # breakout candle: "pattern" | "wick" | "both"
    pattern: str = ""            # detector name when the pattern qualified the breakout candle
    wick_ratio: float = float("nan")   # breakout candle wick that must be short (upper for BUY, lower for SELL)
    level: float = float("nan")  # retest high (BUY) / retest low (SELL)
    outcome: str = "pending"     # pending | breakout | expired | invalidated | no_retest
    end: int = -1                # candle at which the setup ended (the alert candle for a breakout)
    break_by: str = ""           # "wick" | "close"


def wick_ratio(o: float, h: float, l: float, c: float, side: str) -> Optional[float]:
    """Wick that must be SHORT on the breakout candle: upper wick for BUY, lower wick for SELL,
    as a fraction of the candle range (same definition as candle_info in fetcher.py).
    None for a zero-range candle."""
    rng = h - l
    if not rng > 0.0:
        return None
    if side == "buy":
        return float((h - max(o, c)) / rng)
    return float((min(o, c) - l) / rng)


def evaluate_side(side: str, o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray,
                  line: np.ndarray, first: int, last: int, break_fn: QualFn,
                  window: int, max_candles: int,
                  cross_ok: Optional[np.ndarray] = None) -> List[Setup]:
    """Run the setup state machine for one side over candles [first, last] and return every
    setup it touched (pending ones included). Pure: no I/O, no config.

    `line` is the level price must cross (any line). `cross_ok` (optional, one bool per candle)
    is an extra condition on the CROSSOVER candle only (Cirrus cloud colour, Dynamic Flow colour).
    `max_candles` counts the crossover candle as candle 1: a breakout is accepted on candle
    cross + max_candles - 1 at the latest.

    Order inside one candle: (1) a close on the wrong side of the line voids an open setup, otherwise
    (2) a setup waiting for its retest tests this candle (retest, else no_retest at the end of the
    window), a setup with a retest tests this candle for the breakout (else expiry), and only then
    (3) a free machine may start a new setup on a same-side crossover candle."""
    buy = side == "buy"
    out: List[Setup] = []
    cur: Optional[Setup] = None
    window = max(1, min(int(window), int(max_candles) - 2))
    for k in range(max(1, first), last + 1):
        now_ok = bool(np.isfinite(line[k]))
        both_ok = now_ok and bool(np.isfinite(line[k - 1]))
        if buy:
            wrong_side = now_ok and bool(c[k] < line[k])
            cross_same = both_ok and bool(c[k] > line[k] and c[k - 1] <= line[k - 1])
        else:
            wrong_side = now_ok and bool(c[k] > line[k])
            cross_same = both_ok and bool(c[k] < line[k] and c[k - 1] >= line[k - 1])
        green = bool(c[k] > o[k])
        red = bool(c[k] < o[k])
        if cur is not None:
            if wrong_side or not now_ok:
                cur.outcome, cur.end = "invalidated", k
                out.append(cur)
                cur = None
            elif cur.retest is None:
                retest_colour = red if buy else green
                right_side = bool(c[k] > line[k]) if buy else bool(c[k] < line[k])
                if retest_colour and right_side:
                    cur.retest = k
                    cur.level = float(h[k] if buy else l[k])
                elif k - cur.cross >= window:
                    cur.outcome, cur.end = "no_retest", k
                    out.append(cur)
                    cur = None
            else:
                break_colour = green if buy else red
                broke = bool(h[k] > cur.level) if buy else bool(l[k] < cur.level)
                q = break_fn(k) if (break_colour and broke) else None
                if q is not None:
                    cur.qual, cur.pattern, cur.wick_ratio = q
                    cur.outcome, cur.end = "breakout", k
                    closed_through = bool(c[k] > cur.level) if buy else bool(c[k] < cur.level)
                    cur.break_by = "close" if closed_through else "wick"
                    out.append(cur)
                    cur = None
                elif k - cur.cross >= int(max_candles) - 1:
                    cur.outcome, cur.end = "expired", k
                    out.append(cur)
                    cur = None
        if (cur is None and cross_same and (green if buy else red)
                and (cross_ok is None or bool(cross_ok[k]))):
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
            ev.append((s.side, "retest", at, ""))
        if s.outcome != "pending" and s.end == at:
            ev.append((s.side, s.outcome, at, s.qual if s.outcome == "breakout" else ""))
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
    ema_cross: float             # line value at the crossover candle (named ema_* for the stored rows)
    ema_retest: float
    ema_break: float
    cross_close: float
    retest_close: float
    retest_extreme: float        # retest low (BUY) / high (SELL): shows whether the wick dipped through the line
    break_extreme: float         # alert candle high (BUY) / low (SELL)
    line: str = "ema21"
    blocked: str = ""            # "" = deliverable; otherwise the disposition written to the shadow row
    gate: Optional[Dict[str, Any]] = None
    clouds: Optional[Tuple[Optional[bool], ...]] = None
    rma200: Optional[float] = None
    close_5m: Optional[float] = None

    @property
    def spec(self) -> LineSpec:
        return LINES[self.line]

    @property
    def setup_id(self) -> str:
        return f"{self.key}:{self.retest_ts}"

    @property
    def eid(self) -> str:
        return f"{self.pair}:{self.setup_id}"


# (line, side, stage, candle open ts, qual)
FunnelEvent = Tuple[str, str, str, int, str]


@dataclass
class PairScan:
    i: Optional[int] = None
    ts: int = 0
    skipped: str = ""
    signals: List[Ema21Signal] = field(default_factory=list)
    events: List[FunnelEvent] = field(default_factory=list)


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
    the lines are recursive, so nothing before it may feed the setup."""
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


# ── the lines ─────────────────────────────────────────────────────────────
LineInputs = Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]


def _cirrus_lines(cr: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    top = np.where(cr["valid"], np.maximum(cr["filtx1"], cr["filtx12"]), np.nan)
    bot = np.where(cr["valid"], np.minimum(cr["filtx1"], cr["filtx12"]), np.nan)
    return top, bot


def line_inputs(name: str, o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray,
                ts: np.ndarray, v: np.ndarray, pd_5m: Any) -> Optional[LineInputs]:
    """(buy_line, sell_line, buy_cross_ok, sell_cross_ok), every array aligned with the 15m slice
    it was given. None when the line cannot be built (5m data missing). The *_cross_ok arrays are
    extra conditions on the crossover candle only."""
    if name == "ema21":
        ema = np.asarray(ema_loop_pine(c, float(cfg.EMA21_RETEST_PERIOD)), dtype=np.float64)
        return ema, ema, None, None
    if name == "vwap":
        vw = np.asarray(calculate_vwap_numpy(h, l, c, v, ts), dtype=np.float64)
        return vw, vw, None, None
    if name == "flow":
        direction, ln = calculate_dynamic_flow_ribbon_numpy(
            h, l, c, cfg.DYNAMIC_FLOW_FACTOR, cfg.DYNAMIC_FLOW_BASIS_LENGTH, cfg.DYNAMIC_FLOW_DIST_LENGTH)
        d = np.asarray(direction, dtype=np.float64)
        ln = np.asarray(ln, dtype=np.float64)
        # ribbon colour: -1 = green (bullish), +1 = red (bearish), as in gates.py
        return ln, ln, np.isclose(d, -1.0, atol=1e-9), np.isclose(d, 1.0, atol=1e-9)
    if name == "cirrus":
        args = (cfg.CIRRUS_X1, cfg.CIRRUS_X2, cfg.CIRRUS_X3, cfg.CIRRUS_X4, cfg.CIRRUS_MIN_GAP_PCT)
        if str(cfg.CIRRUS_CROSS_TF) == "15m":
            cr = calculate_cirrus_cloud_numpy(c, *args)
            top, bot = _cirrus_lines(cr)
            return top, bot, np.asarray(cr["trend_up"], dtype=bool), np.asarray(cr["trend_dn"], dtype=bool)
        if pd_5m is None or len(pd_5m) == 0:
            return None
        ts5 = normalize_timestamp_array(pd_5m.ts)
        c5 = np.asarray(pd_5m.close, dtype=np.float64)
        cr = calculate_cirrus_cloud_numpy(c5, *args)
        top5, bot5 = _cirrus_lines(cr)
        want = normalize_timestamp_array(ts) + 600          # the last 5m bar inside each 15m candle
        pos = np.searchsorted(ts5, want)
        pos_c = np.minimum(pos, len(ts5) - 1)
        match = (pos < len(ts5)) & (ts5[pos_c] == want)
        top = np.where(match, top5[pos_c], np.nan)
        bot = np.where(match, bot5[pos_c], np.nan)
        up = match & np.asarray(cr["trend_up"], dtype=bool)[pos_c]
        dn = match & np.asarray(cr["trend_dn"], dtype=bool)[pos_c]
        return top, bot, up, dn
    return None


def scan_pair(pair: str, pd_15m: Any, pd_5m: Any, reference_time: int,
              lines: Optional[List[str]] = None) -> PairScan:
    """Evaluate the last CLOSED 15m candle of one pair for every enabled line. Never raises on
    bad data: a missing, stale, gapped or corrupt candle just yields an empty scan with
    `skipped` set."""
    res = PairScan()
    sides = _sides()
    lines = enabled_lines() if lines is None else lines
    if not sides or not lines or pd_15m is None or len(pd_15m) == 0:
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
    ts = np.asarray(pd_15m.ts[start: i + 1], dtype=np.int64)
    v = np.asarray(pd_15m.volume[start: i + 1], dtype=np.float64)
    last = len(c) - 1
    window = int(cfg.EMA21_RETEST_WINDOW_CANDLES)
    max_candles = int(cfg.EMA21_RETEST_MAX_CANDLES)
    first = max(1, last - (max_candles + 6))
    max_wick = float(Constants.MIN_WICK_RATIO)
    # One reversal-pattern call per candle and side, shared by every line.
    pat_cache: Dict[Tuple[int, bool], Tuple[bool, str]] = {}

    def _pattern(k: int, buy_side: bool) -> Tuple[bool, str]:
        got = pat_cache.get((k, buy_side))
        if got is None:
            try:
                rb, rs, nm, _leg = detect_reversal_candle_pattern_with_context(pd_15m, start + k)
                hit = bool(rb if buy_side else rs)
                got = (hit, str(nm or "") if hit else "")
            except Exception as exc:                     # a detector fault must not lose the wick route
                logger.debug(f"[{pair}] line-retest pattern detector failed: {exc!r}")
                got = (False, "")
            pat_cache[(k, buy_side)] = got
        return got

    for name in lines:
        spec = LINES[name]
        try:
            inp = line_inputs(name, o, h, l, c, ts, v, pd_5m)
        except Exception as exc:
            logger.warning(f"[{pair}] {spec.label} retest line failed: {exc!r}")
            continue
        if inp is None:
            continue
        buy_line, sell_line, ok_buy, ok_sell = inp
        if name == "ema21" and not np.all(np.isfinite(buy_line[max(0, last - 40):])):
            continue                                     # EMA not settled / corrupt: skip this line

        for side in sides:
            buy = side == "buy"
            line_arr = buy_line if buy else sell_line
            cross_ok = ok_buy if buy else ok_sell

            def break_fn(k: int, _buy: bool = buy, _side: str = side) -> Optional[Tuple[str, str, float]]:
                ratio = wick_ratio(float(o[k]), float(h[k]), float(l[k]), float(c[k]), _side)
                wick_ok = ratio is not None and ratio <= max_wick
                pat, nm = _pattern(k, _buy)
                if not (wick_ok or pat):
                    return None
                q = "both" if (wick_ok and pat) else ("pattern" if pat else "wick")
                return q, nm, float(ratio) if ratio is not None else float("nan")

            setups = evaluate_side(side, o, h, l, c, line_arr, first, last, break_fn, window,
                                   max_candles, cross_ok)
            for sd, stage, idx, qual in stage_events(setups, last):
                res.events.append((name, sd, stage, int(ts[idx]), qual))
            for s in setups:
                if s.outcome != "breakout" or s.end != last or s.retest is None:
                    continue
                blocked = ""
                gate_detail: Optional[Dict[str, Any]] = None
                votes: Optional[Tuple[Optional[bool], ...]] = None
                px5: Optional[float] = None
                rma_v: Optional[float] = None
                if cfg.EMA21_RETEST_RESPECT_LEGACY_GATE:
                    ok_g, why, gate_detail = passes_legacy_common_wick(pair, side, pd_15m, i)
                    if not ok_g:
                        blocked = f"legacy_gate:{why}"
                        res.events.append((name, side, "filtered_legacy_gate", int(ts[last]), s.qual))
                if not blocked and cfg.EMA21_RETEST_CLOUD_FILTER:
                    ok_c, votes = cloud_check(pair, int(ts[last]), side)
                    if ok_c is not True:
                        blocked = "filtered_cloud" if ok_c is False else "filtered_cloud_unavailable"
                        res.events.append((name, side, blocked, int(ts[last]), s.qual))
                if not blocked and cfg.EMA21_RETEST_RMA200_FILTER:
                    ok_r, px5, rma_v = rma200_check(pd_5m, int(ts[last]), side)
                    if ok_r is not True:
                        blocked = "filtered_rma200" if ok_r is False else "filtered_rma200_unavailable"
                        res.events.append((name, side, blocked, int(ts[last]), s.qual))
                r = s.retest
                res.signals.append(Ema21Signal(
                    pair=pair, side=side, key=spec.keys[side], ts=int(ts[last]), price=float(c[last]),
                    cross_ts=int(ts[s.cross]), retest_ts=int(ts[r]), level=float(s.level),
                    break_by=s.break_by, qual=s.qual, pattern=s.pattern, wick_ratio=float(s.wick_ratio),
                    candles_cross_to_retest=int(r - s.cross), candles_retest_to_break=int(last - r),
                    ema_cross=float(line_arr[s.cross]), ema_retest=float(line_arr[r]),
                    ema_break=float(line_arr[last]),
                    cross_close=float(c[s.cross]), retest_close=float(c[r]),
                    retest_extreme=float(l[r] if buy else h[r]),
                    break_extreme=float(h[last] if buy else l[last]),
                    line=name, blocked=blocked, gate=gate_detail,
                    clouds=votes, rma200=rma_v, close_5m=px5))
                if not blocked:
                    res.events.append((name, side, "signal", int(ts[last]), s.qual))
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
    label = s.spec.label
    cross_col, retest_col, break_col = ("green", "red", "green") if buy else ("red", "green", "red")
    side_word, wick_word, edge = ("above", "lower", "high") if buy else ("below", "upper", "low")
    dipped = (s.retest_extreme < s.ema_retest) if buy else (s.retest_extreme > s.ema_retest)
    lines = [
        e(f"{icon} {s.pair} — {label.upper()} RETEST {word}"),
        e(f"Price: {_px(s.price)} · retest {edge} {_px(s.level)} broken by {s.break_by}"),
        e(f"📈 Crossover {_hm(s.cross_ts)}: {cross_col} candle closed {_px(s.cross_close)} {side_word} {label} {_px(s.ema_cross)}"),
        e(f"🔁 Retest {_hm(s.retest_ts)} (candle {s.candles_cross_to_retest} after crossover): {retest_col} candle closed "
          f"{_px(s.retest_close)} {side_word} {label} {_px(s.ema_retest)}"
          f"{f', {wick_word} wick pierced the line' if dipped else ''}"),
        e(f"⚡ Breakout {_hm(s.ts)} ({s.candles_retest_to_break} candle(s) after retest): {break_col} candle "
          f"{edge} {_px(s.break_extreme)} through {_px(s.level)}"),
        e(f"✅ Breakout candle qualified by: {_qual_text(s)}"),
    ]
    if s.gate and s.gate.get("state") == "pass":
        lines.append(e("🛡 Common conditions ✓ (relaxed trend · wick/reversal"
                       + (" · 45m Gaussian ✓)" if s.gate.get("gaussian45") else ")")))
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
    names = []
    for s in sigs:
        if s.spec.label not in names:
            names.append(s.spec.label)
    tail = [e(f"{' / '.join(names)} retest · independent of the MACD alerts · event, not advice"), DIVIDER]
    if cfg.ENABLE_BIAS_HEADER and bias_context is not None:
        tail.append(_format_bias_header(bias_context))
    tail.append(foot)
    return f"{body}\n" + "\n".join(tail)


# ── shadow rows ───────────────────────────────────────────────────────────
def _row_context(s: Ema21Signal, disp: str, delivered: bool) -> Dict[str, Any]:
    return _jsonable({
        "feature_version": EMA21_FEATURE_VERSION,
        "smc": True,                       # smc_report / readers treat it like an SMC research row
        "smc_family": s.spec.family,
        "smc_disposition": disp,
        "smc_delivered": bool(delivered),
        "smc_tier": "none",
        "smc_late": False,
        "smc_event_id": s.eid,
        "smc_setup_id": s.eid,
        "smc_exp": {},
        "ema21": {
            "line": s.line,
            "qual": s.qual, "pattern": s.pattern, "wick_ratio": s.wick_ratio,
            "break_by": s.break_by, "level": s.level,
            "cross_ts": s.cross_ts, "retest_ts": s.retest_ts,
            "candles_cross_to_retest": s.candles_cross_to_retest,
            "candles_retest_to_break": s.candles_retest_to_break,
            "ema_cross": s.ema_cross, "ema_retest": s.ema_retest, "ema_break": s.ema_break,
            "retest_extreme": s.retest_extreme, "break_extreme": s.break_extreme,
            "clouds": list(s.clouds) if s.clouds is not None else None,
            "rma200": s.rma200, "close_5m": s.close_5m,
            "legacy_gate": s.gate, "blocked": s.blocked,
            "legacy_gate_on": bool(cfg.EMA21_RETEST_RESPECT_LEGACY_GATE),
            "cloud_filter": bool(cfg.EMA21_RETEST_CLOUD_FILTER),
            "rma200_filter": bool(cfg.EMA21_RETEST_RMA200_FILTER),
            "window": int(cfg.EMA21_RETEST_WINDOW_CANDLES), "max_candles": int(cfg.EMA21_RETEST_MAX_CANDLES),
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
            "invalidated": 0, "no_retest": 0, "blocked": 0, "skipped": 0, "errors": 0}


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
    deliver it only when its delivery switch is on. Never raises; legacy alerts are
    unaffected. global_budget = Telegram alerts still allowed under MAX_ALERTS_PER_RUN."""
    stats = _new_stats()
    lines = enabled_lines()
    if not lines:
        return stats
    try:
        return await _run(parsed_cache, pairs, reference_time, state_db, telegram_queue,
                          log, suppress_delivery, global_budget, bias_context, stats, lines)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        stats["errors"] += 1
        log.error(f"EMA21 scan failed (legacy alerts unaffected): {exc!r}", exc_info=True)
        return stats


async def _run(parsed_cache, pairs, reference_time, sdb, tg, log, suppress,
               global_budget, bias_context, stats, lines) -> Dict[str, int]:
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
                return pair, await asyncio.to_thread(scan_pair, pair, d15, d5, reference_time, lines)
            except Exception as exc:
                log.warning(f"[{pair}] EMA21 analysis failed: {exc!r}")
                stats["errors"] += 1
                return pair, PairScan(skipped="error")

    scanned = await asyncio.gather(*[_one(p) for p in pairs])

    cands: List[Ema21Signal] = []
    funnel: List[Tuple[str, FunnelEvent]] = []               # (pair, event)
    for pair, ps in scanned:
        if ps.skipped:
            stats["skipped"] += 1
            continue
        stats["pairs"] += 1
        for ev in ps.events:
            funnel.append((pair, ev))
        cands.extend(ps.signals)
    stats["signals"] = len(cands)

    await _count_funnel(sdb, funnel, stats, log)

    if not cands:
        _log_stats(log, stats)
        return stats

    # ── delivery selection ──
    ttl = int(cfg.EMA21_RETEST_EVENT_TTL_HOURS) * 3600
    why_not: Dict[str, str] = {}
    deliverable: List[Ema21Signal] = []
    for s in cands:
        if s.blocked:
            why_not[s.eid] = s.blocked
            stats["blocked"] += 1
        elif suppress or not _deliver_on(s.line):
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
            f"breakout={stats['breakouts']} signals={stats['signals']} blocked={stats['blocked']} "
            f"filtered={stats['filtered']} expired={stats['expired']} invalidated={stats['invalidated']} "
            f"no_retest={stats['no_retest']} delivered={stats['delivered']} shadowed={stats['shadowed']} "
            f"duplicates={stats['duplicates']} skipped={stats['skipped']} errors={stats['errors']}")


def _field(line: str, side: str, name: str) -> str:
    """Funnel hash field. The EMA21 line keeps the original names ('buy:cross'); the others are
    prefixed by their line ('vwap:buy:cross')."""
    return f"{side}:{name}" if line == "ema21" else f"{line}:{side}:{name}"


async def _count_funnel(sdb: RedisStateStore, funnel: List[Tuple[str, FunnelEvent]],
                        stats: Dict[str, int], log: logging.Logger) -> None:
    """Persist the stage counters once per stage candle. A claim per (pair, line, side, stage,
    candle) makes a replayed run count nothing twice; a failure here never affects the alerts."""
    if not funnel:
        return
    try:
        names = [f"e21f:{p}:{ln}:{sd}:{st}:{ts}" for p, (ln, sd, st, ts, _q) in funnel]
        flags = await _claim_resolved(sdb, names, 6 * 3600, stats)
        fresh = [f for f, g in zip(funnel, flags) if g]
        if not fresh:
            return
        inc: Dict[str, int] = {}
        for _p, (ln, sd, st, _ts, qual) in fresh:
            inc[_field(ln, sd, st)] = inc.get(_field(ln, sd, st), 0) + 1
            if qual and st in ("breakout", "signal"):
                q_name = _field(ln, sd, f"{st}:{qual}")
                inc[q_name] = inc.get(q_name, 0) + 1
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
        log.info(f"[{s.pair}] {s.spec.label} retest shadow row: {s.key} @ {int(s.ts)} qual={s.qual} ({d})")
    return []
