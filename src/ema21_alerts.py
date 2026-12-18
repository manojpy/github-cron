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
Gaussian filter, and wick-or-reversal). A signal that fails is NOT dropped: it is recorded as a
shadow row with disposition "legacy_gate:<why>" and is not delivered.

Persistence: `evaluate_side` is a pure function of the closed candles, so every run replays the
last few candles and gets the same setups. The alert fires only when the breakout candle is the
LAST closed candle; Redis only remembers which setup identities were already handled
(pair, key, retest candle), so a retry, a restart or a re-run cannot alert or record twice.
An unknown claim state never delivers. Funnel counters (crossovers, retests, breakouts, expired,
invalidated, ...) are kept in the Redis hash `ema21_funnel`, each stage candle counted once; the
EMA21 line keeps the original field names ("buy:cross"), the other lines are prefixed ("vwap:buy:cross").

Isolation: own registry rows (research keys, so every
legacy reader already skips them), own claims (`e21d:` delivery, `e21s:` shadow row, `e21f:`
funnel), own Telegram message, never goes through the legacy veto / cooldown / one-trade
slot, never writes a Recorded row: every signal gets ONE shadow row graded by the existing
outcome tracker. Default is shadow only (EMA21_RETEST_DELIVER / LINE_RETEST_DELIVER = False).
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from alerts import (
    DIVIDER, _format_bias_header, _format_price, _record_status_line, escape_markdown_v2,
    queue_failed_alert, div_state_for, divergence_fields_from_info, divergence_would_block,
    divergence_message_line, build_pair_msg_and_verdict, format_cloud_votes, _join_lines,
    merge_into_confluence, send_stage_message,
)
from bot_config import Constants, cfg, format_ist_time, json_dumps, logger
from config_base import normalize_timestamp_array
from fetcher import detect_reversal_candle_pattern_with_context, get_last_closed_index_from_array
from gates import LEGACY_COMMON_SNAPSHOT, passes_legacy_common_wick, candle_spike_veto
from indicators import (
    calculate_cirrus_cloud_numpy, calculate_dynamic_flow_ribbon_numpy,
    calculate_vwap_numpy, ema_loop_pine,
)
from state import RedisKeyPrefix, RedisStateStore, _execute_pipeline, _rc
__all__ = ["Setup", "Ema21Signal", "LineSpec", "LINES", "evaluate_side", "scan_pair", "run_ema21_scan",
           "enabled_lines", "format_ema21_pair_message", "EMA21_FEATURE_VERSION", "KEYS", "FUNNEL_KEY"]

INTERVAL_MIN = 15
INTERVAL_SEC = INTERVAL_MIN * 60
EMA21_FEATURE_VERSION = "ema21_2"
FUNNEL_KEY = "ema21_funnel"


# ── shared stage helpers (claims, shadow rows, one-trade rule, Recorded rows) ──
def contiguous_start(ts: np.ndarray, end: int, max_bars: int,
                     interval: int = INTERVAL_SEC) -> int:
    """Smallest index s (>= end-max_bars+1) such that ts[s..end] is gap-free and strictly
    increasing at `interval`. A missing candle makes structure before it unreliable, so
    the window simply starts after the most recent gap."""
    lo = max(0, end - max_bars + 1)
    s = end
    while s > lo and int(ts[s]) - int(ts[s - 1]) == interval:
        s -= 1
    return s


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def _pending_ttl() -> int:
    return max((int(cfg.OUTCOME_LOOKAHEAD_CANDLES) + 4) * 15 * 60, 24 * 3600)


# Same claim primitives as elliott_alerts, imported lazily: one audited implementation (SET NX with a
# per-run token, Lua fallback when a reply is lost, token-checked release).
async def _claim_many(sdb: RedisStateStore, names: List[str], ttl: int) -> Optional[List[bool]]:
    from elliott_alerts import _claim_many as _cm
    return await _cm(sdb, names, ttl)


async def _claim_name(sdb: RedisStateStore, name: str, ttl: int) -> Optional[bool]:
    from elliott_alerts import _claim_name as _cn
    return await _cn(sdb, name, ttl)


async def _release_many(sdb: RedisStateStore, names: List[str]) -> None:
    from elliott_alerts import _release_many as _rm
    await _rm(sdb, names)


async def _claim_resolved(sdb: RedisStateStore, names: List[str], ttl: int,
                          stats: Dict[str, int]) -> List[Optional[bool]]:
    """Batch claim with per-name fallback. None = unknown (caller fails closed)."""
    flags = await _claim_many(sdb, names, ttl)
    out: List[Optional[bool]] = []
    for pos, n in enumerate(names):
        got = flags[pos] if flags is not None else None
        if got is None:
            got = await _claim_name(sdb, n, ttl)
        if got is None:
            stats["errors"] += 1
        out.append(got)
    return out


async def _write_rows(sdb: RedisStateStore, rows: List[Tuple[str, str, int]]) -> bool:
    if not rows:
        return True
    if sdb.degraded or not sdb._redis:
        return False
    try:
        async with _rc(sdb._redis).pipeline(transaction=False) as pipe:
            for key, payload, ttl in rows:
                pipe.set(key, payload, ex=ttl)
            res = await asyncio.wait_for(_execute_pipeline(pipe), timeout=4.0)
        if not isinstance(res, (list, tuple)) or len(res) != len(rows):
            return False
        return not any(isinstance(r, BaseException) for r in res)
    except Exception as exc:
        logger.warning(f"EMA21 pending-row pipeline failed ({len(rows)} row(s)): {exc!r}")
        return False


def recording_on() -> bool:
    """Recorded rows are written only when asked for AND the store would accept them
    (record_pending_outcome returns without writing when ENABLE_WIN_RATE_FILTER is off)."""
    return bool(cfg.SMC_WRITE_RECORDED_TRADES and cfg.ENABLE_WIN_RATE_FILTER)


async def one_trade_verdicts(sdb: RedisStateStore, items: List[Tuple[str, str, str, str, int]],
                             log: logging.Logger) -> Dict[str, Tuple[str, Optional[Dict[str, Any]]]]:
    """eid -> ('RECORDED' | 'IGNORED' | 'COOLDOWN', detail) for signals about to be sent.
    items = (eid, pair, alert_key, direction, ts) in delivery order. Empty when recording is off.
    One trade per pair across sources: the store's verdict first, then the batch rule (the first
    RECORDED signal of a pair takes its slot; a later one in the same run is IGNORED). Fails open."""
    out: Dict[str, Tuple[str, Optional[Dict[str, Any]]]] = {}
    if not recording_on():
        return out
    taken: Dict[str, Dict[str, Any]] = {}
    for eid, pair, key, direction, ts in items:
        if pair in taken:
            out[eid] = ("IGNORED", dict(taken[pair]))
            continue
        try:
            state, detail = await sdb.pair_record_state(pair, int(ts), direction, book_cap=True)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.warning(f"[{pair}] one-trade check failed (recording normally): {exc!r}")
            state, detail = "RECORDED", None
        out[eid] = (state, detail)
        if state == "RECORDED":
            taken[pair] = {"pair": pair, "alert_key": key, "direction": direction, "entry_ts": int(ts)}
    return out


async def write_recorded(sdb: RedisStateStore, kws: List[Dict[str, Any]], log: logging.Logger) -> List[int]:
    """Write Recorded rows (RedisStateStore.record_pending_outcome). Returns the indexes whose
    write FAILED. The write is a plain SET on a deterministic key, so a retry is idempotent."""
    failed: List[int] = []
    for i, kw in enumerate(kws):
        try:
            ok = await sdb.record_pending_outcome(**kw)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.error(f"[{kw.get('pair')}] Recorded row raised: {exc!r}")
            ok = False
        if not ok:
            failed.append(i)
    return failed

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
    div: Optional[Dict[str, Any]] = None      # divergence-led pullback info for this pair/side (None = rule off or no data)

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
            if candle_spike_veto(pair, pd_15m, i, side)[0]:
                continue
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
                ok_g, why, gate_detail = passes_legacy_common_wick(pair, side, pd_15m, i)
                if not ok_g:
                    blocked = f"legacy_gate:{why}"
                    res.events.append((name, side, "filtered_legacy_gate", int(ts[last]), s.qual))
                _dv = div_state_for(pair, int(ts[last]), side)
                if not blocked and cfg.DIV_VETO_MODE == "live" and divergence_would_block(_dv, spec.keys[side]):
                    blocked = "divergence_pullback_veto"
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
                    line=name, blocked=blocked, gate=gate_detail, div=_dv))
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

_LINE_EMOJI = {"ema21": "📈", "vwap": "〰️", "flow": "🌊", "cirrus": "☁️"}
_QUAL_RANK = {"both": 0, "pattern": 1, "wick": 2}
_LINE_RANK = {n: i for i, n in enumerate(LINES)}


def _line_detail(s: Ema21Signal) -> str:
    """One compact line per retest line that fired: crossover -> retest -> breakout."""
    return (f"{_LINE_EMOJI.get(s.line, '📈')} {s.spec.label}: crossover {_hm(s.cross_ts)} → retest {_hm(s.retest_ts)} "
            f"→ breakout {_hm(s.ts)} through {_px(s.level)} ({_qual_text(s)})")


def _group_signals(selected: List[Ema21Signal]) -> List[List[Ema21Signal]]:
    """One group per pair and side. Inside a group the signal with the best breakout candle
    (wick AND pattern > pattern > wick, then the fixed line order) comes first and is the one
    that is Recorded; the others are Shadowed as merged into it."""
    groups: Dict[Tuple[str, str], List[Ema21Signal]] = {}
    for s in selected:
        groups.setdefault((s.pair, s.side), []).append(s)
    out: List[List[Ema21Signal]] = []
    for g in groups.values():
        g.sort(key=lambda x: (_QUAL_RANK.get(x.qual, 3), _LINE_RANK.get(x.line, 9)))
        out.append(g)
    return out


def format_ema21_pair_message(sigs: List[Ema21Signal], bias_context: Optional[Any] = None,
                              record_line: Optional[str] = None, ignored: bool = False,
                              log: Optional[logging.Logger] = None) -> str:
    """ONE message for one pair, one side, one candle, in the layout of the MACD alerts
    (header, conviction / verdict, alert names, record line, Brain, Edge, Why, Risk, SL / TP,
    evidence block, cloud-vote line, bias bar, date). All the retest lines that fired are
    named in the one alert. `ignored` = not recorded (a trade is open / cooldown / book full):
    the short form, as for the MACD alerts."""
    s0 = sigs[0]
    buy = s0.side == "buy"
    word, dot = ("BUY", "🟢") if buy else ("SELL", "🔴")
    keys = [s.key for s in sigs]
    items = [(f"{_LINE_EMOJI.get(s.line, '📈')}{dot} {s.spec.label} Retest {word}", _line_detail(s)) for s in sigs]
    div_line = divergence_message_line({f"div_info_{s0.side}": s0.div}, s0.side, keys)
    cloud_line = None
    snap = LEGACY_COMMON_SNAPSHOT.get(s0.pair)
    if not ignored and snap and snap.get("ts") == int(s0.ts):
        cloud_line = format_cloud_votes(*snap["clouds_buy" if buy else "clouds_sell"])
    body, _verdict = build_pair_msg_and_verdict(
        pair=s0.pair, direction=s0.side, price=s0.price, ts=int(s0.ts), score=None, total=None,
        items=items, keys=keys, tq_by_key={}, votes=None, required=None, bias_context=bias_context,
        logger_pair=log or logger, record_line=record_line,
        pullback_line=_join_lines(div_line), cloud_line=cloud_line, short=ignored,
    )
    ts = int(s0.ts)
    e = escape_markdown_v2
    tail = [DIVIDER]
    if cfg.ENABLE_BIAS_HEADER and bias_context is not None:
        tail.append(_format_bias_header(bias_context))
    tail.append(f"📆  {e(format_ist_time(ts, '%d-%m-%Y'))}{' ' * 24}⏰ {e(format_ist_time(ts, '%H:%M IST'))}")
    return f"{body}\n" + "\n".join(tail)

# ── shadow rows ───────────────────────────────────────────────────────────
def _row_context(s: Ema21Signal, disp: str, delivered: bool, recorded: bool = False) -> Dict[str, Any]:
    return _jsonable({
        "feature_version": EMA21_FEATURE_VERSION,
        "smc": True,                       # smc_report / readers treat it like an SMC research row
        "smc_family": s.spec.family,
        "smc_disposition": disp,
        "smc_delivered": bool(delivered),
        "smc_recorded": bool(recorded),
        "smc_tier": "none",
        "smc_late": False,
        "smc_event_id": s.eid,
        "smc_setup_id": s.eid,
        "smc_exp": {},
        **divergence_fields_from_info(s.div, s.key),
        "ema21": {
            "line": s.line,
            "qual": s.qual, "pattern": s.pattern, "wick_ratio": s.wick_ratio,
            "break_by": s.break_by, "level": s.level,
            "cross_ts": s.cross_ts, "retest_ts": s.retest_ts,
            "candles_cross_to_retest": s.candles_cross_to_retest,
            "candles_retest_to_break": s.candles_retest_to_break,
            "ema_cross": s.ema_cross, "ema_retest": s.ema_retest, "ema_break": s.ema_break,
            "retest_extreme": s.retest_extreme, "break_extreme": s.break_extreme,
            "legacy_gate": s.gate, "blocked": s.blocked,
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

def _recorded_kwargs(s: Ema21Signal) -> Dict[str, Any]:
    return {
        "pair": s.pair, "alert_key": s.key, "direction": s.side,
        "entry_ts": int(s.ts), "entry_price": float(s.price),
        "confluence_score": 0.0, "confluence_total": 3.0,
        "context": _row_context(s, "delivered", True, recorded=True),
    }

# ── run-level entry point ─────────────────────────────────────────────────
def _new_stats() -> Dict[str, int]:
    return {"pairs": 0, "signals": 0, "delivered": 0, "shadowed": 0, "duplicates": 0,
            "crossovers": 0, "retests": 0, "breakouts": 0, "filtered": 0, "expired": 0,
            "invalidated": 0, "no_retest": 0, "blocked": 0, "skipped": 0, "errors": 0,
            "recorded": 0, "record_blocked": 0, "merged": 0}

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
    recorded_ids: set = set()
    disp_over: Dict[str, str] = {}
    if selected:
        delivered_ids, recorded_ids, disp_over = await _deliver(
            selected, reference_time, sdb, tg, log, stats, why_not, releases, bias_context)

    # ── shadow rows: every non-duplicate signal, once per setup identity ──
    to_shadow: List[Tuple[Ema21Signal, str, bool]] = []
    for s in cands:
        if s.eid in duplicates and s.eid not in delivered_ids:
            continue
        if s.eid in recorded_ids:
            continue                      # has a Recorded row: not shadowed as well
        if s.eid in delivered_ids:
            to_shadow.append((s, disp_over.get(s.eid) or why_not.get(s.eid, "delivered"), True))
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
            f"no_retest={stats['no_retest']} delivered={stats['delivered']} recorded={stats['recorded']} "
            f"not_recorded={stats['record_blocked']} merged={stats['merged']} shadowed={stats['shadowed']} "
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
                   bias_context) -> Tuple[set, set, Dict[str, str]]:
    """ONE Telegram message per pair and side (all the retest lines that fired on that candle are
    named in it), then (SMC_WRITE_RECORDED_TRADES) ONE Recorded row for it when the one-trade rule
    and the directional book allow. The other lines of the group are Shadowed as
    `delivered_merged_into:<recorded key>`. Returns (delivered ids, ids that have a Recorded row or
    owe one through the DLQ, disposition for each delivered-but-not-Recorded id).
    A failed send is parked in the DLQ with the rows it owes; if even that fails the delivery
    claims of that group are released so the next run can retry."""
    groups = _group_signals(selected)
    rec_state = await one_trade_verdicts(
        sdb, [(g[0].eid, g[0].pair, g[0].key, g[0].side, int(g[0].ts)) for g in groups], log)
    delivered_ids: set = set()
    recorded_ids: set = set()
    disp_over: Dict[str, str] = {}
    for g in groups:
        primary = g[0]
        st = rec_state.get(primary.eid)
        state = st[0] if st else ""
        recordable = state == "RECORDED"
        record_line = _record_status_line(*st) if st else None
        message = format_ema21_pair_message(g, bias_context, record_line=record_line,
                                            ignored=state in ("IGNORED", "COOLDOWN"), log=log)
        kws = [_recorded_kwargs(primary)] if recordable else []
        sent = False
        try:
            # Same pair, side and candle as a confluence message already sent: show the retest
            # on its setup line instead of a second message (ALERT_MERGE_SAME_CANDLE; the claims,
            # verdict and recording above and below are unchanged). False = send as before.
            _word = "BUY" if primary.side == "buy" else "SELL"
            if await merge_into_confluence(tg, primary.pair, primary.side, int(primary.ts),
                                           [f"{s.spec.label} Retest {_word}" for s in g]):
                sent = True
                stats["merged"] += 1
            else:
                sent = bool(await send_stage_message(tg, message, primary.side, bias_context))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.error(f"EMA21 Telegram send raised: {exc!r}")
        ids = {s.eid for s in g}
        for s in g[1:]:
            disp_over[s.eid] = f"delivered_merged_into:{primary.key}"
        if st and not recordable:
            disp_over[primary.eid] = f"delivered_not_recorded:{state.lower()}"
        if sent:
            stats["delivered"] += len(g)
            delivered_ids |= ids
            if st and not recordable:
                stats["record_blocked"] += 1
            failed = await write_recorded(sdb, kws, log)
            if recordable:
                if failed:
                    disp_over[primary.eid] = "delivered_record_failed"
                    stats["errors"] += 1
                    log.error(f"[{primary.pair}] EMA21 alert sent but its Recorded row could not be written: {primary.key} @ {int(primary.ts)}")
                else:
                    recorded_ids.add(primary.eid)
                    stats["recorded"] += 1
            continue
        queued = await queue_failed_alert(sdb, "EMA21", message, int(reference_time), [], "ema21", log,
                                          outcomes=kws)
        if queued:
            for eid in ids:
                why_not[eid] = "send_failed_queued"
            delivered_ids |= ids
            if recordable:
                recorded_ids.add(primary.eid)
            continue
        for s in g:
            releases.append(f"e21d:{s.eid}")
            why_not[s.eid] = "send_failed"
            disp_over.pop(s.eid, None)
        stats["errors"] += 1
    return delivered_ids, recorded_ids, disp_over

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
