from __future__ import annotations
import math
import time
import re
import json
import random
import asyncio
import logging
import aiohttp
from enum import StrEnum
from dataclasses import dataclass, field
from typing import Dict, Any, Optional, Tuple, List, Set, Callable, Union, Awaitable, cast
import numpy as np

StateChange = Tuple[str, str, Optional[int]]

@dataclass
class AlertPayload:
    pair_name: str
    direction: str          # "buy" or "sell"
    score: Optional[float]
    total: Optional[float]
    msg_body: str           # MarkdownV2-escaped body WITHOUT datetime/bias footer
    dedup_keys: List[str]
    state_changes: List[StateChange]
    budget_count: int
    ts: int
    macro_shadow: Optional[Dict[str, Any]] = None
    alert_keys: List[str] = field(default_factory=list)
    record_win_rate: Optional[Callable[..., Awaitable[None]]] = None   # optional arg: sink list to capture instead of write
    record_win_rate_after_send: Optional[Callable[[], Awaitable[None]]] = None
    mark_candle_processed: bool = False
    verdict: Optional[str] = None       # "TAKE" / "WATCH" / "AVOID" (None if unavailable)
    record_shadow: Optional[Callable[[str], Awaitable[None]]] = None   # shadow-tracks this pair's alerts when the run cap drops it
    firewall_drop: bool = False         # True = the delivery firewall (live) drops this pair message; the dispatcher shadow-tracks it
    setup_names: List[str] = field(default_factory=list)   # cleaned setup names on the message's setup line (merge target)

from alert_advisor import PairAdvice, advise_pair, _pb_rule_hit
from feedback import build_keyboard, load_open_positions, record_auto_positions

from bot_config import (
    cfg, logger, Constants, CompiledPatterns, PIVOT_LEVELS_BUY, PIVOT_LEVELS_SELL,
    shutdown_event, format_ist_time, json_dumps, CONFLUENCE_WEIGHTS, BtcMacroContext,
    ClusterContext, BiasContext, _get_session_from_ts,
)
from alert_registry import (
    ALERT_KEYS as _REGISTRY_ALERT_KEYS,
    BUY_ALERT_KEYS as _REGISTRY_BUY_ALERT_KEYS,
    SELL_ALERT_KEYS as _REGISTRY_SELL_ALERT_KEYS,
    ALERT_CONFIG_MAP as _REGISTRY_ALERT_CONFIG_MAP,
    ALERT_CONFIG_PREFIX_MAP as _REGISTRY_ALERT_CONFIG_PREFIX_MAP,
    REGISTRY as _ALERT_REGISTRY,
    registry_problems as _registry_problems,
    resolve_alert_config_path as _registry_resolve_config_path,
    is_elliott_key,
    MTF_SR_KEYS,
    PDHL_KEYS,
    RETEST_KEYS,
)
from fetcher import (
    PriceData, DataFetcher, SessionManager, compute_backoff, validate_indicator_values,
    CandleSnapshot, cross_check_15m_against_5m,
    confirm_candle_unchanged, verify_mark_price_agrees,
    detect_reversal_candle_pattern_with_context,
)

from state import RedisStateStore, TokenBucket, _rc, candidate_snapshot
from brain_helpers import KILL_SWITCH_KEY, kill_switch_mode, evidence_block_lines, baseline_proof_ok
from gates import GateResult, IndicatorCache, LEGACY_COMMON_SNAPSHOT, legacy_common_wick_check, candle_spike_veto, mtf_sr_filters_open, pdhl_filters_open
import threshold_engine as engine
from ema21_alerts import detect_signals as _detect_line_retests, enabled_lines as _enabled_retest_lines, Ema21Signal
import day_limits
import mtf_sr
import pdhl

from indicators import (
    calculate_alert_indicators_numpy, validate_indicators_dict,
    validate_cloud_cross, validate_conversion_cross,
    _fib_reversal_confluence_vote, _pullback_continuation_state, _exhaustion_risk, _divergence_pullback_state, _hidden_divergence_state, _hidden_div_trigger_scan,
    _reversal_pb_confirm_scan, calculate_ichimoku_numpy,
    calculate_ppo_numpy, calculate_smooth_rsi_numpy, calculate_atr_rma, calculate_momentum_oscillator_numpy,
)
from threshold_engine import hash_config_state
from feature_store import FEATURE_SET_VERSION

# Distinguishes "caller didn't pass this" from "caller passed None on purpose"
# (None is a legitimate value for e.g. last_processed — no candle seen yet).
_SENTINEL_UNSET = object()

DEDUP_STATS: Dict[str, int] = {
    "claims_taken": 0,           # dedup claims successfully taken this run
    "released": 0,               # claims released so the alert can retry next run
    "kept_repaint": 0,           # claim KEPT: candle repainted before send
    "kept_mark_disagree": 0,     # claim KEPT: mark price disagreed with candle
    "duplicate_suppressed": 0,   # per-alert-key duplicate inside its window
    "coalesced_suppressed": 0,   # pair+direction bundle already sent inside window
    "recovered_midrun": 0,       # Redis recovered mid-run and the dedup claim was retried
    "unscored_open_trade": 0,    # delivered alert keys NOT scored: a trade was already open on the pair
    "unscored_cooldown": 0,      # delivered alert keys NOT scored: cooldown after a closed trade
}

def format_dedup_summary(stats: Optional[Dict[str, int]] = None) -> str:
    """One compact, human-readable line describing the dedup claim lifecycle."""
    s = DEDUP_STATS if stats is None else stats
    retained = s.get("kept_repaint", 0) + s.get("kept_mark_disagree", 0)
    return (
        f"Dedup | claims taken {s.get('claims_taken', 0)} | "
        f"released (retry next run) {s.get('released', 0)} | "
        f"retained {retained} (repaint {s.get('kept_repaint', 0)}, "
        f"mark-disagree {s.get('kept_mark_disagree', 0)}) | "
        f"suppressed: duplicate {s.get('duplicate_suppressed', 0)}, "
        f"coalesced {s.get('coalesced_suppressed', 0)}"
        + (f" | recovered mid-run {s['recovered_midrun']}" if s.get("recovered_midrun") else "")
        + (
            f" | delivered but not scored: trade open {s.get('unscored_open_trade', 0)}, "
            f"cooldown {s.get('unscored_cooldown', 0)}"
            if s.get("unscored_open_trade") or s.get("unscored_cooldown") else ""
        )
    )

def reset_dedup_stats() -> None:
    for _k in DEDUP_STATS:
        DEDUP_STATS[_k] = 0

# Telegram dead-letter queue counters (per run). "pending" is filled in at
# summary time from Redis.
DLQ_STATS: Dict[str, int] = {
    "queued": 0, "queue_failed": 0,
    "replayed_ok": 0, "replayed_failed": 0,
    "expired": 0, "abandoned": 0,
    "marker_write_failed": 0, "repair_marker_write_failed": 0,
    "needs_repair": 0,
}
def reset_dlq_stats() -> None:
    for _k in DLQ_STATS:
        DLQ_STATS[_k] = 0

def escape_markdown_v2(text: str) -> str:
    return CompiledPatterns.ESCAPE_MARKDOWN.sub(r'\\\g<0>', str(text))

class TelegramQueue:
    def __init__(self, token: str, chat_id: str):
        self.token = token
        self.chat_id = chat_id
        self.token_bucket = TokenBucket(cfg.TELEGRAM_RATE_LIMIT_PER_MINUTE, cfg.TELEGRAM_BURST_SIZE)
        self.sent_ok = 0
        self.sent_failed = 0

    async def send(self, message: str, priority: str = "normal") -> bool:
        try:
            ok = bool(
                await asyncio.wait_for(
                    self._send_impl(message),
                    timeout=self._send_budget_sec(),
                )
            )
            if ok:
                self.sent_ok += 1
            else:
                self.sent_failed += 1
            return ok
        except asyncio.CancelledError:
            raise
        except Exception as e:
            self.sent_failed += 1
            logger.error(f"Telegram send failed: {e}")
            if cfg.FAIL_ON_TELEGRAM_DOWN:
                raise
            return False

    @staticmethod
    def _send_deadline_sec() -> float:
        """No NEW attempt may start after this many seconds. Checked inside the
        send loops, so a request is never cancelled while in flight."""
        return float(cfg.TELEGRAM_RETRIES) * 25.0 + 15.0

    @classmethod
    def _send_budget_sec(cls) -> float:
        """Outer hard backstop for asyncio.wait_for: the deadline plus one full
        attempt (20s POST timeout + margin). The loops stop on their own first."""
        return cls._send_deadline_sec() + 25.0

    async def _post_message(self, params: Dict[str, Any]) -> Optional[int]:
        """POST one sendMessage request with the shared retry / 429 / plain-text
        fallback policy. Single implementation behind send() and send_with_markup().

        Returns the Telegram message_id (0 when Telegram accepted the message but
        the id could not be read) on delivery, or None when the message was NOT
        delivered. Only None is a failure: callers test `is not None`."""
        await self.token_bucket.acquire()
        url = f"https://api.telegram.org/bot{self.token}/sendMessage"
        params = dict(params)
        session = await SessionManager.get_session()
        deadline = time.monotonic() + self._send_deadline_sec()
        attempt = 0
        plain_fallback_used = False
        while attempt < cfg.TELEGRAM_RETRIES:
            attempt += 1
            if shutdown_event.is_set():
                return None
            if time.monotonic() >= deadline:
                logger.warning("Telegram send deadline reached before attempt — parking via caller")
                return None
            try:
                async with session.post(url, data=params, timeout=aiohttp.ClientTimeout(total=20)) as resp:
                    if resp.status == 429:
                        wait_sec = min(int(resp.headers.get("Retry-After", 1)), Constants.CIRCUIT_BREAKER_MAX_WAIT)
                        if time.monotonic() + wait_sec >= deadline:
                            # 429 = Telegram rejected the request, nothing was delivered,
                            # so failing into the DLQ here cannot create a duplicate.
                            logger.warning(f"Telegram 429 Retry-After={wait_sec}s exceeds send deadline")
                            return None
                        await asyncio.sleep(wait_sec + random.uniform(0.1, 0.5))
                        continue
                    if resp.status == 200:
                        try:
                            _body = await resp.json(content_type=None)
                        except Exception:
                            # 200 with an unreadable body: Telegram accepted it.
                            # Retrying here would risk a duplicate message.
                            return 0
                        if isinstance(_body, dict) and _body.get("ok") is False:
                            logger.error(f"Telegram returned HTTP 200 with ok=false: {_body}")
                            return None
                        if isinstance(_body, dict):
                            return (_body.get("result") or {}).get("message_id") or 0
                        return 0
                    if resp.status in (400, 401, 403, 404):
                        response_text = await resp.text()
                        try:
                            response_json = json.loads(response_text)
                            description = response_json.get("description", response_text)
                        except Exception:
                            description = response_text
                        logger.error(
                            f"Telegram API error {resp.status}: {description} | "
                            f"chat_id={getattr(self, 'chat_id', '?')}"
                        )
                        if (resp.status == 400 and "parse entities" in str(description).lower()
                                and params.get("parse_mode") and not plain_fallback_used):
                            plain_fallback_used = True
                            attempt -= 1   # the plain-text resend must not use up a retry
                            # A formatting bug must not lose the alert: resend once as
                            # plain text (escape backslashes removed) instead of parking
                            # a message that can never parse.
                            params.pop("parse_mode", None)
                            params["text"] = re.sub(r"\\(.)", r"\1", str(params["text"]))
                            continue
                        return None
                    raise Exception(f"Telegram API error {resp.status}")

            except Exception as e:
                logger.warning(f"Telegram send attempt {attempt} failed: {e}")
                if attempt < cfg.TELEGRAM_RETRIES:
                    delay = compute_backoff(1.0, attempt)
                    logger.debug(f"Retrying Telegram request in {delay:.1f}s (attempt {attempt})...")
                    await asyncio.sleep(delay)
        return None

    async def _send_impl(self, message: str) -> bool:
        params = {"chat_id": self.chat_id, "text": message, "parse_mode": "MarkdownV2"}
        return (await self._post_message(params)) is not None

    async def send_with_markup(self, message: str, reply_markup: Dict[str, Any]) -> Optional[int]:
        """Like send(), but attaches an inline keyboard and returns the sent
        message_id (needed later to edit the buttons off) instead of a bool.
        Kept as a separate method rather than changing send()'s return type,
        since every existing call site depends on send() returning bool.
        Returns None on failure — treat the same as a failed send()."""
        try:
            _mid = await asyncio.wait_for(
                self._send_impl_with_markup(message, reply_markup),
                timeout=self._send_budget_sec(),
            )
            if _mid is not None:
                self.sent_ok += 1
            else:
                self.sent_failed += 1
            return _mid
        except asyncio.CancelledError:
            raise
        except Exception as e:
            self.sent_failed += 1
            logger.error(f"Telegram send_with_markup failed: {e}")
            if cfg.FAIL_ON_TELEGRAM_DOWN:
                raise
            return None

    async def _send_impl_with_markup(self, message: str, reply_markup: Dict[str, Any]) -> Optional[int]:
        params = {
            "chat_id": self.chat_id, "text": message, "parse_mode": "MarkdownV2",
            "reply_markup": json_dumps(reply_markup),
        }

        return await self._post_message(params)

    async def send_returning_id(self, message: str) -> Optional[int]:
        """Like send(), but returns the sent message_id instead of a bool, so the
        same-candle merge can edit the message later. Returns None when the message
        was NOT delivered and 0 when it was delivered but the id could not be read
        (such a message is delivered normally but cannot be edited). Callers test
        `is not None`, exactly as for send_with_markup()."""
        try:
            _mid = await asyncio.wait_for(
                self._post_message({"chat_id": self.chat_id, "text": message, "parse_mode": "MarkdownV2"}),
                timeout=self._send_budget_sec(),
            )
            if _mid is not None:
                self.sent_ok += 1
            else:
                self.sent_failed += 1
            return _mid
        except asyncio.CancelledError:
            raise
        except Exception as e:
            self.sent_failed += 1
            logger.error(f"Telegram send_returning_id failed: {e}")
            if cfg.FAIL_ON_TELEGRAM_DOWN:
                raise
            return None

    async def edit_message_text(self, message_id: int, text: str, reply_markup: Optional[Dict[str, Any]] = None) -> bool:
        """Edit a message this queue sent (editMessageText). One attempt, short
        timeout, never raises: the caller falls back to sending its own message,
        so a failed edit can never lose an alert. 'message is not modified'
        counts as success (the text is already what was asked for)."""
        if not message_id:
            return False
        try:
            await self.token_bucket.acquire()
            url = f"https://api.telegram.org/bot{self.token}/editMessageText"
            params: Dict[str, Any] = {
                "chat_id": self.chat_id, "message_id": message_id,
                "text": text, "parse_mode": "MarkdownV2",
            }
            if reply_markup is not None:
                params["reply_markup"] = json_dumps(reply_markup)
            session = await SessionManager.get_session()
            async with session.post(url, data=params, timeout=aiohttp.ClientTimeout(total=10)) as resp:
                if resp.status == 200:
                    try:
                        _body = await resp.json(content_type=None)
                    except Exception:
                        return True
                    return not (isinstance(_body, dict) and _body.get("ok") is False)
                _txt = await resp.text()
                if resp.status == 400 and "not modified" in _txt.lower():
                    return True
                logger.warning(f"Telegram editMessageText failed {resp.status}: {_txt[:200]}")
                return False
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.warning(f"Telegram editMessageText error: {e}")
            return False

def _clean_setup_title(title: str) -> str:
    """Strip leading emoji/symbols so setup line reads:
    'Strong Reversal BUY, VWAP Cross(+2)' not '🟢🔄 Strong Reversal BUY'."""
    if not title:
        return "Alert"
    # Drop leading emoji / symbol runs and whitespace
    cleaned = re.sub(r"^[\W_🟢🔴🔵🟣🌀⬆️⬇️▲▼🌊⚖️🔄☁️]+", "", title).strip()
    return cleaned or title

def _leading_emoji(title: str) -> str:
    """Take the leading emoji/symbol run from an alert title.
    e.g. '🟢🔄 Strong Reversal BUY' → '🟢🔄'
         '🌊🟢 Dynamic Flow Retest BUY' → '🌊🟢'
         '🔴🌀 Fib Pivot Reversal SELL' → '🔴🌀'
    Falls back to empty string if none found.
    """
    if not title:
        return ""
    m = re.match(r"^([\W_🟢🔴🔵🟣🌀⬆️⬇️▲▼🌊⚖️🔄☁️]+)", title.strip())

    if not m:
        return ""
    return m.group(1).strip()

def _combined_setup_line(items: List[Tuple[str, str]]) -> str:
    """items = list of (title, extra). Collapse to human setup names."""
    return _setup_line_from_names([_clean_setup_title(t) for t, _ in items])

def _setup_line_from_names(names: List[str]) -> str:
    """Names already cleaned. One, two, or 'first, second(+N)'."""
    if len(names) == 1:
        return names[0]
    if len(names) == 2:
        return f"{names[0]}, {names[1]}"    
    # 3 or more families: "Strong Reversal BUY, VWAP Cross(+2)"
    return f"{names[0]}, {names[1]}(+{len(names) - 2})"

def _retest_alert_text(s: "Ema21Signal") -> str:
    """The one detail line of a line alert: crossover/crossunder or crossover → retest → breakout."""
    def hm(ts: int) -> str:
        return format_ist_time(int(ts), "%H:%M IST")
    if s.spec.mode == "cross":
        move = "crossover" if s.side == "buy" else "crossunder"
        direction = "above" if s.side == "buy" else "below"
        return (f"{s.spec.label}: {move} {hm(s.cross_ts)} "
                f"({direction} {_format_price(s.ema_cross)}, close {_format_price(s.cross_close)})")
    wick = "n/a" if not np.isfinite(s.wick_ratio) else f"{s.wick_ratio * 100:.0f}%"
    which = "upper wick" if s.side == "buy" else "lower wick"
    if s.qual == "both":
        qual = f"{s.pattern} + {which} {wick}"
    elif s.qual == "pattern":
        qual = f"{s.pattern} (reversal pattern)"
    else:
        qual = f"{which} {wick} ≤ {int(Constants.MIN_WICK_RATIO * 100)}%"
    return (f"{s.spec.label}: crossover {hm(s.cross_ts)} → retest {hm(s.retest_ts)} "
            f"→ breakout {hm(s.ts)} through {_format_price(s.level)} ({qual})")

# (mode, side) -> alert key
_MTF_KEY_OF: Dict[Tuple[str, str], str] = {
    (mtf_sr.BREAKOUT, mtf_sr.BUY): "mtf_sr_breakout_buy",
    (mtf_sr.BREAKOUT, mtf_sr.SELL): "mtf_sr_breakdown_sell",
    (mtf_sr.RETEST, mtf_sr.BUY): "mtf_sr_retest_buy",
    (mtf_sr.RETEST, mtf_sr.SELL): "mtf_sr_retest_sell",
    (mtf_sr.BOUNCE, mtf_sr.BUY): "mtf_sr_bounce_buy",
    (mtf_sr.BOUNCE, mtf_sr.SELL): "mtf_sr_bounce_sell",
}
MTF_SR_MARKS_FIELD = "MTFSR_MARKS"
# Real S/R events only. Their claim name carries the event candle (breakout / bounce) or the
# breaking candle (retest), so this is how long an event is REMEMBERED, not a rate limit: it
# must outlive the window the live-break scan reconstructs breaks from.
MTF_SR_CLAIM_SEC = 16 * 86400

# (before, after, atr15) of one pair's zones at one candle; cleared by the loader every run.
MtfState = Tuple[List[mtf_sr.Zone], List[mtf_sr.Zone], np.ndarray]
MTF_SR_STATE: Dict[Tuple[str, int], Optional[MtfState]] = {}

PDHL_FIRED_FIELD = {"buy": "PDHL_FIRED_buy", "sell": "PDHL_FIRED_sell"}
PDHL_KEY = {"buy": "pdh_retest_buy", "sell": "pdl_retest_sell"}
# Short on purpose: it only covers a send in flight or parked in the DLQ. "Once a day" is the
# PDHL_FIRED state, saved after delivery, so an alert that never arrives does not use up the day.
PDHL_CLAIM_EXTRA_SEC = 900
# Alerts whose flag is true on their event candle only, with their own de-duplication.
EVENT_KEYS = MTF_SR_KEYS | PDHL_KEYS

def _pdhl_text(setup: Dict[str, Any], side: str) -> str:
    levels, found = setup["levels"], setup[side]
    buy = side == "buy"
    bot, top = levels.zone(buy)
    return (f"📏 {'PDH' if buy else 'PDL'} {_format_price(levels.pdh if buy else levels.pdl)} | zone "
            f"{_format_price(bot)} – {_format_price(top)} | {'broke out' if buy else 'broke down'} "
            f"{format_ist_time(found.breakout_ts + pdhl.BAR_SEC, '%H:%M IST')}")

async def _pdhl_claim(sdb: RedisStateStore, pair: str, alerts: List[Tuple[str, str, str]], ts: int
                      ) -> Tuple[List[str], List[Tuple[str, str, str]]]:
    """Atomic claim per pair, side and day, so two processes cannot both send one retest."""
    claims: List[str] = []
    out: List[Tuple[str, str, str]] = []
    for title, extra, key in alerts:
        if key in PDHL_KEYS:
            side = "buy" if key == PDHL_KEY["buy"] else "sell"
            name = f"pdhl:retest:{side}:{ts // pdhl.DAY_SEC}"
            if await sdb.claim_recent_alert(pair, name, ts, window_sec=int(cfg.TELEGRAM_DLQ_MAX_AGE_SEC) + PDHL_CLAIM_EXTRA_SEC) is not True:
                DEDUP_STATS["duplicate_suppressed"] += 1
                continue
            claims.append(name)
        out.append((title, extra, key))
    return claims, out

def _pdhl_fired_changes(pair: str, sent_keys: List[str], ts: int) -> List[StateChange]:
    """Saved with the ACTIVE states, so only after delivery: the setup is not offered again today."""
    return [(f"{pair}:{PDHL_FIRED_FIELD[side]}", str(ts // pdhl.DAY_SEC), None)
            for side, key in PDHL_KEY.items() if key in sent_keys]

def mtf_sr_params() -> mtf_sr.Params:
    tfs = tuple(tf for tf, on in (
        (mtf_sr.TF_15M, cfg.ENABLE_MTF_SR_TF_15M),
        (mtf_sr.TF_1H, cfg.ENABLE_MTF_SR_TF_1H),
        (mtf_sr.TF_4H, cfg.ENABLE_MTF_SR_TF_4H),
    ) if on)
    return mtf_sr.Params(
        timeframes=tfs, left=int(cfg.MTF_SR_PIVOT_LEFT), right=int(cfg.MTF_SR_PIVOT_RIGHT),
        atr_len=int(cfg.MTF_SR_ATR_LENGTH), width_atr=float(cfg.MTF_SR_ZONE_WIDTH_ATR),
        merge_atr=float(cfg.MTF_SR_MERGE_DISTANCE_ATR), per_side=int(cfg.MTF_SR_MAX_ZONES_PER_SIDE),
        min_touches=int(cfg.MTF_SR_MIN_TOUCHES), rearm_atr=float(cfg.MTF_SR_BOUNCE_REARM_ATR),
        one_candle_1h=bool(cfg.MTF_SR_BREAKOUT_ONE_CANDLE_1H),
        one_candle_4h=bool(cfg.MTF_SR_BREAKOUT_ONE_CANDLE_4H),
    )

def mtf_sr_zone_state(pair: str, data_15m: Any, i: int) -> Optional[MtfState]:
    """The pair's zones around closed 15m candle `i`, or None when an enabled timeframe has no
    pivots this run (fail closed for S/R events). The zones are replayed over MTF_SR_CHART_BARS
    candles; their bar numbers and the ATR are returned on `data_15m`'s index. Never raises."""
    if i < 2:
        return None
    key = (pair, int(data_15m.ts[i]))
    if key in MTF_SR_STATE:
        return MTF_SR_STATE[key]
    state: Optional[MtfState] = None
    try:
        params = mtf_sr_params()
        cached = mtf_sr.HTF_PIVOTS.get(pair) or {}
        higher = [tf for tf in params.timeframes if tf != mtf_sr.TF_15M]
        if params.timeframes and all(tf in cached for tf in higher):
            recent = (data_15m.open[:i + 1], data_15m.high[:i + 1], data_15m.low[:i + 1],
                      data_15m.close[:i + 1], data_15m.ts[:i + 1].astype(np.int64))
            (_, o_h, o_l, o_c, o_t), off = mtf_sr.chart_window(
                mtf_sr.OLDER_15M.get(pair), recent, int(cfg.MTF_SR_CHART_BARS))
            older = mtf_sr.OLDER_15M.get(pair)
            if older is not None and older[4][-1] < recent[4][0]:
                logger.warning(f"[{pair}] MTF S/R: older 15m candles do not reach the live ones, not used")
            piv = [v for tf in higher for v in cached[tf]]
            if mtf_sr.TF_15M in params.timeframes:
                piv += mtf_sr.pivots(o_h, o_l, o_c, o_t, mtf_sr.TF_15M, params)
            before, after = mtf_sr.replay(piv, o_h, o_l, o_c, o_t, i + off, params)
            state = (mtf_sr.rebase(before, off), mtf_sr.rebase(after, off),
                     mtf_sr.atr_rma(o_h, o_l, o_c, params.atr_len)[off:])
    except Exception as exc:
        logger.warning(f"[{pair}] MTF S/R zones failed: {exc!r}")
    MTF_SR_STATE[key] = state
    return state

def zone_block_reason(pair: str, data_15m: Any, i: int, side: str) -> Optional[str]:
    """Why a new `side` alert must be held back because candle `i` reached into or right next to
    an opposing zone without closing beyond it, else None. Also None when the switch is off or the zones are unavailable."""
    if not cfg.ENABLE_MTF_SR_ZONE_BLOCK or data_15m is None:
        return None
    state = mtf_sr_zone_state(pair, data_15m, i)
    if state is None:
        return None
    _, after, atr15 = state
    atr = float(atr15[i])
    buy = side == mtf_sr.BUY
    high, low, close = float(data_15m.high[i]), float(data_15m.low[i]), float(data_15m.close[i])
    zone = mtf_sr.opposing_zone(
        after, high, low, close, buy,
        float(cfg.MTF_SR_BLOCK_ATR) * atr if atr > 0 else 0.0)
    if zone is None:
        return None
    return (f"{'high' if buy else 'low'} {_format_price(high if buy else low)} at {zone.tag} "
            f"{'resistance' if buy else 'support'} {_format_price(zone.bot)} – {_format_price(zone.top)}")

def _mtf_mode_on(mode: str) -> bool:
    if mode == mtf_sr.BOUNCE:
        return bool(cfg.ENABLE_MTF_SR_BOUNCE)
    if mode == mtf_sr.RETEST:
        return bool(cfg.ENABLE_MTF_SR_RETEST)
    return bool(cfg.ENABLE_MTF_SR_BREAKOUT)

def _mtf_describe(hit: mtf_sr.Hit, close: float) -> str:
    buy = hit.side == mtf_sr.BUY
    if hit.mode == mtf_sr.BOUNCE:
        what = f"BOUNCE BUY | {hit.tfs} Support" if buy else f"BOUNCE SELL | {hit.tfs} Resistance"
    elif hit.mode == mtf_sr.RETEST:
        what = (f"RETEST BUY | {hit.tfs} Resistance→Support" if buy
                else f"RETEST SELL | {hit.tfs} Support→Resistance")
    else:
        what = f"BREAKOUT BUY | {hit.tfs} Resistance" if buy else f"BREAKDOWN SELL | {hit.tfs} Support"
    return (f"📐 MTF S/R {what} {_format_price(hit.lo)} – {_format_price(hit.hi)} "
            f"(touches {hit.touches}) | close {_format_price(close)} | candle "
            f"{format_ist_time(hit.candle_ts, '%H:%M')} IST")

def _mtf_set_hits(context: Dict[str, Any], hits: List[mtf_sr.Hit]) -> None:
    """The mtf_sr_* flags and message lines for `hits`."""
    close = float(context.get("close_curr", 0.0))
    texts: Dict[str, List[str]] = {}
    for h in sorted(hits, key=lambda x: abs((x.lo + x.hi) / 2.0 - close)):
        texts.setdefault(_MTF_KEY_OF[(h.mode, h.side)], []).append(_mtf_describe(h, close))
    for key in _MTF_KEY_OF.values():
        context[key] = key in texts
    context["mtf_sr_text"] = {k: "\n".join(v) for k, v in texts.items()}
    context["mtf_sr_hits"] = hits

def _mtf_apply(context: Dict[str, Any], state: MtfState, raw: Optional[str], data_15m: Any, i: int,
               *, buy: bool, sell: bool) -> None:
    """Find this candle's events and drop what already alerted. `raw` None = marks unreadable."""
    marks = None if raw is None else mtf_sr.parse_marks(raw)
    before, _, atr15 = state
    hits = mtf_sr.events(
        data_15m.open, data_15m.close, data_15m.high, data_15m.low, data_15m.ts, atr15, i, before,
        mtf_sr_params(), buy=buy, sell=sell, marks=marks)

    _mtf_set_hits(context, [h for h in hits if _mtf_mode_on(h.mode)])
    context["mtf_sr_marks"] = marks
    context["mtf_sr_rearm_dist"] = float(cfg.MTF_SR_BOUNCE_REARM_ATR) * float(atr15[i])
    context["mtf_sr_window_start"] = int(data_15m.ts[0])

async def _mtf_claim_events(sdb: RedisStateStore, pair: str, context: Dict[str, Any],
                            alerts: List[Tuple[str, str, str]], ts: int
                            ) -> Tuple[List[str], List[Tuple[str, str, str]]]:
    """Claim each S/R event about to be sent (atomic SET NX), so no rerun or second process can
    send it again. Returns (claimed names, alerts that still have something new to say). A claim
    that cannot be made drops the S/R alert (fail closed)."""
    hits: List[mtf_sr.Hit] = context.get("mtf_sr_hits") or []
    keys = {k for _, _, k in alerts}
    wanted = [h for h in hits if _MTF_KEY_OF[(h.mode, h.side)] in keys]
    if not wanted:
        return [], alerts
    claims = await sdb.batch_check_recent_alerts(
        pair, [h.event_id for h in wanted], ts, window_sec=MTF_SR_CLAIM_SEC) or {}
    fresh = [h for h in wanted if claims.get(h.event_id)]
    for h in fresh:
        logger.info(
            f"📐 MTF S/R event | {pair} | {h.mode} {h.side} | zone {h.zid} ({h.tfs}) "
            f"{_format_price(h.lo)} – {_format_price(h.hi)} | bounce re-arm "
            f"{float(cfg.MTF_SR_BOUNCE_REARM_ATR):g}×ATR15 = {context.get('mtf_sr_rearm_dist', float('nan')):.6g}")
    if len(fresh) == len(wanted):
        return [h.event_id for h in fresh], alerts
    _mtf_set_hits(context, fresh)
    out: List[Tuple[str, str, str]] = []
    for title, extra, key in alerts:
        if key in MTF_SR_KEYS:
            if not context.get(key):
                DEDUP_STATS["duplicate_suppressed"] += 1
                continue
            extra = context["mtf_sr_text"][key]
        out.append((title, extra, key))
    return [h.event_id for h in fresh], out

def _mtf_mark_changes(pair: str, context: Dict[str, Any], sent_keys: List[str]) -> List[StateChange]:
    """State write remembering which zones the sent alerts used. Committed with the ACTIVE states,
    so only after delivery (or parked with the message in the DLQ). A breakout leaves no mark."""
    marks = context.get("mtf_sr_marks")
    used = [h for h in (context.get("mtf_sr_hits") or [])
            if h.mode != mtf_sr.BREAKOUT and _MTF_KEY_OF[(h.mode, h.side)] in sent_keys]
    if marks is None or not used:
        return []
    new = mtf_sr.add_marks(marks, used, int(context.get("mtf_sr_window_start", 0)))
    return [(f"{pair}:{MTF_SR_MARKS_FIELD}", json_dumps(new), None)]

def mtf_sr_message_line(context: Dict[str, Any], direction: str, keys: List[str]) -> Optional[str]:
    texts = {**(context.get("mtf_sr_text") or {}), **(context.get("pdhl_text") or {})}
    lines = [texts[k] for k in keys if k in texts and k.endswith(f"_{direction}")]
    return "\n".join(lines) or None

def _format_price(price: Any) -> str:
    """Format a price with enough precision to be useful for low-priced pairs.
    Rules: >=10 → 2dp, >=1 → 3dp, <1 → 4dp."""
    if not isinstance(price, (int, float)):
        return "N/A"
    if price >= 10:
        return f"${price:,.2f}"
    if price >= 1:
        return f"${price:,.3f}"
    return f"${price:,.4f}"

def _format_level_price(price: Any) -> str:
    """A support / resistance level with the digits a chart shows. Like _format_price from 1 up,
    but below 1 four significant digits (0.04373, not 0.0437), because a level band of a
    low-priced pair is only a few ticks wide."""
    if not isinstance(price, (int, float)) or price <= 0:
        return _format_price(price)
    if price >= 1:
        return _format_price(price)
    return f"${price:.{3 - math.floor(math.log10(price))}f}"

def _fmt_num(n: float) -> str:
    """Format a number with no trailing '.0' when it's a whole number."""
    return f"{n:.0f}" if float(n).is_integer() else f"{n:.1f}"

def _fmt_score(score: Optional[float], total: Optional[float] = None) -> str:
    """Compact weighted-confluence-score suffix for message headers.
    e.g. ' - (26.5/30) 88%' when total is known, else ' - (6.5)' as a fallback.
    Returned as raw (unescaped) text; caller is responsible for MarkdownV2 escaping."""
    if score is None:
        return ""
    if total is not None and total > 0:
        pct = round((score / total) * 100)
        return f" - ({_fmt_num(score)}/{_fmt_num(total)}) {pct}%"
    return f" - ({_fmt_num(score)})"

DIVIDER = "━━━━━━━━━━━━━━━━━━━━━━━━━━"

def _disabled_hits_passing_confluence(hits: List[Tuple[str, str, str]], confluence_for: Callable[[str], Tuple[Optional[float], Optional[float], Optional[Dict[str, bool]]]], abs_floor: float) -> List[Tuple[str, str, str]]:
    """Keep only brain-disabled alert hits that would have cleared the base
    confluence gate (same pct/abs-floor rule as live dispatch, without the
    macro/cluster adjustments). Real alerts are judged after that gate, so the
    shadow sample for a disabled key must be too, or its win rate is biased
    low against the data it was disabled on."""
    if not cfg.ENABLE_CONFLUENCE_GATE:
        return list(hits)
    kept: List[Tuple[str, str, str]] = []
    for hit in hits:
        score, total, _ = confluence_for(hit[2])
        if score is None or total is None:
            kept.append(hit)  # gate is not applied without a score, same as live
            continue
        if score >= max(total * (cfg.CONFLUENCE_MIN_PCT / 100.0), abs_floor):
            kept.append(hit)
    return kept

def build_brain_filter_message(*, pair: str, alert_key: str, gate: str, lines: List[str], tq: Optional[Dict[str, Any]] = None, score: Optional[float] = None, total: Optional[float] = None) -> str:
    """MarkdownV2 'BRAIN FILTER' rejection message (roadmap #26)."""
    e = escape_markdown_v2
    out = [f"🧠 *BRAIN FILTER* \\- *{e(pair)}* {e(alert_key)}"]
    sig = "✅ Signal gates: PASS"
    if score is not None and total:
        sig += f" ({score:.0f}/{total:.0f})"
    out.append(e(sig))
    out.append(e(f"⛔ Brain: BLOCKED - {gate}"))
    if tq:
        bits = []
        if tq.get("p_ev_positive") is not None:
            bits.append(f"P(profit) {float(tq['p_ev_positive']):.0%}")
        if tq.get("net_ev") is not None:
            bits.append(f"netEV {float(tq['net_ev']):+.2f}%")
        ev_state = tq.get("evidence_state") or tq.get("evidence_strength")
        if ev_state:
            n_oos = tq.get("n_oos")
            bits.append(f"evidence {ev_state}" + (f" (n={n_oos})" if n_oos else ""))
        if bits:
            out.append(e("📉 " + " · ".join(bits)))
        warn = []
        if tq.get("drift_warning"):
            warn.append("recent WR drift")
        if tq.get("regime_warning"):
            warn.append(str(tq["regime_warning"]))
        if (tq.get("regime_gate") or {}).get("applied"):
            warn.append("regime gate: " + str(tq["regime_gate"]["note"]))
        if warn:
            out.append(e("⚠️ " + " · ".join(warn)))
    for ln in lines:
        if ln:
            out.append(e("• " + ln))
    out.append(e("Not sent as a trade alert; shadow-logged for review."))
    return "\n".join(out)

async def _notify_brain_filter(telegram_queue: "TelegramQueue", sdb: "RedisStateStore", *, pair_name: str, alert_key: str, gate: str, lines: List[str], tq: Optional[Dict[str, Any]] = None, score: Optional[float] = None, total: Optional[float] = None, logger_pair: Optional[logging.Logger] = None) -> bool:
    """Send a BRAIN FILTER Telegram message, rate-limited. Never raises.

    Off unless ENABLE_BRAIN_FILTER_TELEGRAM. Capped per run, de-duplicated per
    pair+alert+gate by a Redis cooldown key. If Redis is degraded it does NOT
    send (no cooldown could be recorded, so it could spam).
    """
    if not getattr(cfg, "ENABLE_BRAIN_FILTER_TELEGRAM", False):
        return False
    try:
        cap = int(getattr(cfg, "BRAIN_FILTER_TELEGRAM_MAX_PER_RUN", 3))
        sent = int(getattr(telegram_queue, "_brain_filter_sent", 0))
        if sent >= cap:
            return False
        if sdb is None or sdb.degraded or not getattr(sdb, "_redis", None):
            return False
        cooldown = int(getattr(cfg, "BRAIN_FILTER_TELEGRAM_COOLDOWN_SEC", 3600))
        key = f"brain_filter_tg:{pair_name}:{alert_key}:{gate}"
        claimed = await sdb._safe_redis_op(
            lambda: _rc(sdb._redis).set(key, "1", nx=True, ex=cooldown),
            2.0, "brain_filter_tg_claim",
        )
        if not claimed:
            return False
        telegram_queue._brain_filter_sent = sent + 1  # type: ignore[attr-defined]
        msg = build_brain_filter_message(
            pair=pair_name, alert_key=alert_key, gate=gate,
            lines=lines, tq=tq, score=score, total=total,
        )
        return bool(await telegram_queue.send(msg))
    except Exception as e:
        if logger_pair is not None:
            logger_pair.debug(f"BRAIN FILTER Telegram failed for {alert_key}: {e}")
        return False

def _playbook_veto_reason(pb: Optional[Dict[str, Any]], *, session: Optional[str], conf_pct: Optional[float], adx: Optional[float]) -> Optional[str]:
    """Why the learner playbook says this alert must not be sent, or None.
    Restrict-only and fail-open: no playbook entry (missing, stale, Redis down) -> None."""
    if str(getattr(cfg, "ALERT_VETO_MODE", "off")) == "off" or not isinstance(pb, dict):
        return None
    if pb.get("restrict") == "AVOID":
        return "playbook AVOID (proven losing setup on two consecutive learner cycles)"
    if getattr(cfg, "ALERT_VETO_ON_RULES", False):
        try:
            rule = _pb_rule_hit(pb, {"session": session, "conf": conf_pct, "adx": adx})
        except Exception:
            rule = None
        if rule is not None:
            return f"playbook do-not-take rule: {rule.get('text', 'rule hit')}"
    return None

async def _playbook_veto_drops(*, sdb: "RedisStateStore", pair_name: str, alert: Tuple[str, str, str], pb: Optional[Dict[str, Any]], session: Optional[str], conf_pct: Optional[float], adx: Optional[float], ts_curr: int, close_curr: float, confluence_scores: Optional[Dict[str, Tuple[Optional[float], Optional[float], Optional[Dict[str, bool]]]]], gr: Optional[GateResult], context: Optional[Dict[str, Any]], logger_pair: logging.Logger) -> bool:
    """True when this alert must be dropped (live veto). Shadow only logs and returns False.
    A dropped alert is shadow-tracked as 'playbook_veto' so the Brain keeps learning from it."""
    why = _playbook_veto_reason(pb, session=session, conf_pct=conf_pct, adx=adx)
    if not why:
        return False
    suspended = bool((pb or {}).get("veto_suspended"))
    if str(cfg.ALERT_VETO_MODE) != "live" or suspended:
        tag = "suspended by the veto monitor, still sent" if suspended else "shadow, still sent"
        logger_pair.info(f"[{pair_name}] 🚫 VETO ({tag}) {alert[2]}: {why}")
        return False
    logger_pair.info(f"[{pair_name}] 🚫 VETO {alert[2]}: {why}")
    await _record_counterfactual_block(
        sdb, pair_name, [alert], ts_curr, close_curr,
        block_reason="playbook_veto",
        confluence_scores=confluence_scores,
        gr=gr, context=context,
        logger_pair=logger_pair,
    )
    return True

async def _hypothesis_veto_drops(*, sdb: "RedisStateStore", pair_name: str, alert: Tuple[str, str, str], rules: Optional[List[Dict[str, Any]]], feats: Optional[Dict[str, Any]], ts_curr: int, close_curr: float, confluence_scores: Optional[Dict[str, Tuple[Optional[float], Optional[float], Optional[Dict[str, bool]]]]], gr: Optional[GateResult], context: Optional[Dict[str, Any]], extra_context: Optional[Dict[str, Any]], logger_pair: logging.Logger) -> bool:
    """True when this alert must be dropped by a forward-confirmed self-generated 'skip when' rule
    (live mode only). Shadow mode logs and returns False. Fails open on any problem. A dropped alert is
    shadow-tracked as 'hypothesis_veto' WITH the features the rule uses, so the learner keeps re-testing
    the rule on the trades it blocks and can revoke it."""
    mode = str(getattr(cfg, "ALERT_HYPOTHESIS_VETO_MODE", "off"))
    if mode == "off" or not rules or not feats:
        return False
    try:
        from hypothesis_gen import rules_hit
        hit = rules_hit(rules, feats)
    except Exception:
        return False
    if hit is None:
        return False
    why = f"forward-confirmed skip rule: {hit.get('text', hit.get('id'))}"
    if mode != "live":
        logger_pair.info(f"[{pair_name}] 🧪 HYPOTHESIS VETO (shadow, still sent) {alert[2]}: {why}")
        return False
    logger_pair.info(f"[{pair_name}] 🧪 HYPOTHESIS VETO {alert[2]}: {why}")
    await _record_counterfactual_block(
        sdb, pair_name, [alert], ts_curr, close_curr,
        block_reason="hypothesis_veto",
        confluence_scores=confluence_scores,
        gr=gr, context=context,
        logger_pair=logger_pair,
        extra_context={**(extra_context or {}), "hypothesis_rule": hit.get("id")},
    )
    return True

async def _record_counterfactual_block(sdb: "RedisStateStore", pair_name: str, alerts_to_send: List[Tuple[str, str, str]], ts_curr: int, close_curr: float, block_reason: str, *, confluence_scores: Optional[Dict[str, Tuple[Optional[float], Optional[float], Optional[Dict[str, bool]]]]] = None, macro_shadow: Optional[Dict[str, Any]] = None, cluster_penalty: Optional[float] = None, effective_score: Optional[float] = None, effective_required: Optional[float] = None, gr: Optional[GateResult] = None, context: Optional[Dict[str, Any]] = None, logger_pair: Optional[logging.Logger] = None, extra_context: Optional[Dict[str, Any]] = None) -> None:
    """Shadow-log every alert that reached the dispatch stage but was then
    blocked by a non-win-rate gate (OOD, calibration, confluence, macro,
    cluster, portfolio-heat). The win-rate path already has its own shadow
    mechanism; without this, the brain cannot answer 'if we removed gate X,
    what would OOS net EV have been?' — the whole point of implement.txt #18."""
    if not (getattr(cfg, "ENABLE_BRAIN", False) and getattr(cfg, "BRAIN_SHADOW_MODE", True)):
        return
    if sdb is None or sdb.degraded:
        return
    if not alerts_to_send:
        return
    try:
        rich_fields: Dict[str, Any] = {}
        if gr is not None:
            rich_fields.update({
                "rsi_curr": (context or {}).get("rsi_curr"),
                "ppo_curr": (context or {}).get("ppo_curr"),
                "buy_wick_ratio": gr.buy_wick_ratio,
                "sell_wick_ratio": gr.sell_wick_ratio,
                "adx_val": gr.adx_val,
                "config_version": hash_config_state(
                    CONFLUENCE_WEIGHTS, cfg.CONFLUENCE_MIN_ABS_SCORE, cfg.CONFLUENCE_MIN_PCT
                ),
                "ppo_gate_curr": gr.ppo_gate_curr,
                "rsi_guard_smooth_curr": gr.rsi_guard_smooth_curr,
                "rma_cloud_fast_curr": gr.rma_cloud_fast_curr,
                "tk_conversion_curr": gr.tk_conversion_curr,
                "tk_base_curr": gr.tk_base_curr,
                "adx_adaptive_threshold": gr.adx_adaptive_threshold,
                "momentum_count": gr.momentum_count,
                "atr_pctl": gr.atr_pctl,
                "volume_pctl": gr.volume_pctl,
                "adx_pctl": gr.adx_pctl,
                "cloud_upper_curr": (context or {}).get("cloud_upper_curr"),
                "cloud_lower_curr": (context or {}).get("cloud_lower_curr"),
                "rsi_guard_ema_curr": gr.rsi_guard_ema_curr,
                "rvol_ok": gr.rvol_ok,

                "gaussian_gate_ok_buy": gr.gaussian_gate_ok_buy,
                "gaussian_gate_ok_sell": gr.gaussian_gate_ok_sell,
            })
        for _, _, alert_key in alerts_to_send:
            direction = "buy" if alert_key in BUY_ALERT_KEYS else "sell"
            score: Optional[float] = None
            total: Optional[float] = None
            votes: Optional[Dict[str, bool]] = None
            if confluence_scores and alert_key in confluence_scores:
                score, total, votes = confluence_scores[alert_key]
            await sdb.record_shadow_pending_outcome(
                pair_name, alert_key, direction, ts_curr, close_curr,
                confluence_score=score,
                confluence_total=total,
                confluence_votes=votes,
                context={
                    **(extra_context or {}),
                    "rejection_reason": block_reason,
                    "macro_shadow": macro_shadow,
                    "cluster_penalty": cluster_penalty,
                    "effective_score": effective_score,
                    "effective_required": effective_required,
                    **rich_fields,
                    **exhaustion_trade_fields(context or {}, direction),
                    **divergence_trade_fields(context or {}, direction, alert_key),
                },
            )
    except Exception as e:
        if logger_pair is not None:
            logger_pair.debug(f"Counterfactual shadow write failed ({block_reason}): {e}")

    # Structured "why rejected" surface (roadmap #26)
    if getattr(cfg, "ENABLE_ALERT_WHY_REJECTED", True) and logger_pair is not None:
        try:
            _gate_refused = block_reason in ("pbt_confirm_gate", "pbt_confirm_wick", "hidden_div_gate", "hidden_div_wick")
            for title, _extra, alert_key in alerts_to_send:
                detail_bits = [f"reason={block_reason}"]
                if _gate_refused:
                    detail_bits.append(str(_extra))     # "Trigger level broken, entry blocked: <failing component>"
                if effective_score is not None and effective_required is not None:
                    # effective score (after cluster/macro adjustments) vs the
                    # floor it had to clear; "x/y" read like a fraction of a total.
                    detail_bits.append(
                        f"score={effective_score:.1f} vs required={effective_required:.1f}"
                    )
                if confluence_scores and alert_key in confluence_scores:
                    sc, tot, _ = confluence_scores[alert_key]
                    if sc is not None and tot is not None:
                        detail_bits.append(f"conf={sc:.1f}/{tot:.1f}")
                logger_pair.info(
                    f"🧠 BRAIN FILTER | {pair_name} {alert_key} | "
                    f"Signal gates: {'REFUSED' if _gate_refused else 'PASS'} | Action: BLOCKED | "
                    + " | ".join(detail_bits)
                )
        except Exception as e:
            logger_pair.debug(f"Why-rejected log failed ({block_reason}): {e}")

def build_rich_pair_msg(*, pair: str, direction: str, price: Any, ts: int, score: Optional[float], total: Optional[float], setup_line: str, advice: PairAdvice, primary_emoji: Optional[str] = None, record_line: Optional[str] = None, pullback_line: Optional[str] = None, short: bool = False, evidence_lines: Optional[List[str]] = None, cloud_line: Optional[str] = None) -> str:
    """Structured Telegram body (MarkdownV2-escaped) WITHOUT bias/datetime footer.
    short=True (alert ignored because a trade is already open) keeps only the header,
    the setup line, the S/R level lines and the status line.
    An empty setup_line is left out."""
    side_word = "BUY" if direction.lower() == "buy" else "SELL"
    header_emoji = (primary_emoji or "").strip() or ("🟢" if side_word == "BUY" else "🔴")
    conv = f"{advice.conviction}%" if advice.conviction is not None else "n/a"
    if short:
        short_lines = [
            f"{header_emoji} {pair} — {side_word} | {_format_price(price)}{_fmt_score(score, total)}",
            *([setup_line] if setup_line else []),
            # The level lines of the S/R engines stay: they say which level the alert is about.
            *[x for x in (pullback_line or "").split("\n") if x.startswith(("📏", "📐"))],
        ]
        if record_line:
            short_lines.append(record_line)
        return "\n".join(escape_markdown_v2(x) for x in short_lines)
    _extra = [x for x in (pullback_line or "").split("\n") if x]
    _warn = [x for x in _extra if x.startswith("🚨")]      # divergence-risk warning goes first
    _extra = [x for x in _extra if not x.startswith("🚨")]
    lines = [
        *_warn,
        f"{header_emoji} {pair} — {side_word} | {_format_price(price)}{_fmt_score(score, total)}",
        f"🎯 Conviction {conv} | {advice.label}",
        *([setup_line] if setup_line else []),
        *_extra,
        *([record_line, ""] if record_line else []),
        advice.brain_line,
        advice.edge_line,
        advice.why_line,
        f"⚠️ {advice.risk_label}: {advice.risk_line}",
        advice.plan_line,
    ]
    if advice.size_line:
        lines.append(advice.size_line)
    if evidence_lines:
        lines.extend(evidence_lines)
    if cloud_line:
        lines.append(cloud_line)
    return "\n".join(escape_markdown_v2(x) for x in lines) 

def _bias_alignment(direction: str, bias_context: Optional[BiasContext], min_edge: float = 0.10) -> str:
    """'with' / 'against' / 'neutral' relative to the pair-universe bias.
    Mirrors the bias header: the dominant bucket (up / down / neutral) decides.
    If Neutral dominates, or the dominant side leads the opposite side by less
    than ``min_edge`` (fraction of pairs), the market gives no direction, so the
    alert is neutral -- never "counter-trend" on a 3-point difference."""
    if bias_context is None:
        return "neutral"
    up, down = float(bias_context.up_pct), float(bias_context.down_pct)
    neutral = getattr(bias_context, "neutral_pct", None)
    neutral = max(0.0, 1.0 - up - down) if neutral is None else float(neutral)
    if neutral >= max(up, down) or abs(up - down) < min_edge:
        return "neutral"
    market_up = up > down
    return "with" if (direction == "buy") == market_up else "against"

def format_cloud_votes(cirrus: Optional[bool], flow: Optional[bool], gauss: Optional[bool], rma: Optional[bool]) -> str:
    """One line with each cloud's vote for the alert's direction: ✓ agrees, ✗ disagrees, – off/not ready.
    Shared by the MACD alerts and the Elliott alerts."""
    def _v(x: Optional[bool]) -> str:
        return "✓" if x is True else "✗" if x is False else "–"
    return f"☁️ — Cirrus {_v(cirrus)} · Flow {_v(flow)} · Gaussian {_v(gauss)} · RMA {_v(rma)}"

def _cloud_vote_line(gr: "GateResult", is_buy: bool) -> str:
    """The cloud-vote line for one pair's GateResult."""
    cirrus = gr.cirrus_ok_buy if is_buy else gr.cirrus_ok_sell
    flow = gr.dynamic_flow_ok_buy if is_buy else gr.dynamic_flow_ok_sell
    gauss = gr.gaussian_gate_ok_buy if is_buy else gr.gaussian_gate_ok_sell
    rma = gr.rma_cloud_ok_buy if is_buy else gr.rma_cloud_ok_sell
    return format_cloud_votes(cirrus, flow, gauss, rma)

def _record_status_line(status: str, active: Optional[Dict[str, Any]]) -> str:
    """One-line Telegram label for the one-active-trade rule."""

    # A malformed active-trade record must never raise here: this label is built
    # outside the safe message formatter, so an exception would drop the alert.
    if status == "IGNORED" and active and active.get("book_full"):
        side = "BUY" if str(active.get("direction", "")).lower() in ("buy", "long") else "SELL"
        return (f"⏭ Ignored — directional book full ({active.get('open_n', '?')}/{active.get('cap', '?')} "
                f"{side} trades already open), not recorded")
    if status == "IGNORED" and active and active.get("day_reason"):
        return f"⏭ Not recorded — {active['day_reason']}"
    if status == "IGNORED" and active:
        side = "buy" if str(active.get("direction", "")).lower() in ("buy", "long") else "sell"
        try:
            since = " since " + format_ist_time(int(active["entry_ts"]), "%H:%M IST")
        except (KeyError, TypeError, ValueError):
            since = ""
        return f"⏭ Ignored — {active.get('pair', '')} {side} trade open{since}, not recorded"
    if status == "COOLDOWN":
        try:
            resume = format_ist_time(int((active or {}).get("until_ts", 0)) + 900, "%H:%M IST")
        except (TypeError, ValueError):
            resume = "next"
        return f"⏸ Cooldown — same-direction trade recently closed, not recorded until the {resume} candle"
    return "📝 Trade Recorded"

def build_pair_msg_and_verdict(*, pair: str, direction: str, price: Any, ts: int, score: Optional[float], total: Optional[float], items: List[Tuple[str, str]], keys: List[str], tq_by_key: Dict[str, Optional[Dict[str, Any]]], votes: Optional[Dict[str, bool]], required: Optional[float], bias_context: Optional[BiasContext], logger_pair: logging.Logger, pb_by_key: Optional[Dict[str, Optional[Dict[str, Any]]]] = None, adx_val: Optional[float] = None, record_line: Optional[str] = None, pullback_line: Optional[str] = None, decision_sink: Optional[Dict[str, Any]] = None, exhaustion: Optional[Dict[str, Any]] = None, short: bool = False, evidence_by_key: Optional[Dict[str, Optional[Dict[str, Any]]]] = None, cloud_line: Optional[str] = None, setup_sink: Optional[Dict[str, Any]] = None) -> Tuple[str, Optional[str]]:
    """Build the rich body for one pair/direction and return (body, verdict).
    Never raises: any failure degrades to a plain header + setup line (verdict
    None) so an alert is never lost to a formatting bug."""
    try:
        same = [i for i, k in enumerate(keys)
                if (k in BUY_ALERT_KEYS or (k not in SELL_ALERT_KEYS and k.endswith("_buy"))) == (direction == "buy")]
        conflicting = len(same) < len(keys)
        def _ev(i: int) -> float:
            t = tq_by_key.get(keys[i]) or {}
            v = t.get("net_ev")
            return float(v) if isinstance(v, (int, float)) else -999.0

        same.sort(key=lambda i: -_ev(i))          # strongest edge first (stable)
        s_items = [items[i] for i in same]
        s_keys = [keys[i] for i in same]
        if setup_sink is not None:
            setup_sink["names"] = [_clean_setup_title(t) for t, _ in s_items]
        advice = advise_pair(
            direction=direction, score=score, total=total, required=required,
            votes=votes, tqs=[tq_by_key.get(k) for k in s_keys],
            bias=_bias_alignment(direction, bias_context, cfg.ALERT_BIAS_MIN_EDGE),
            conflicting=conflicting,
            take_min=cfg.ALERT_TAKE_MIN_CONVICTION,
            watch_min=cfg.ALERT_WATCH_MIN_CONVICTION,
            shadow_cap=cfg.ALERT_SHADOW_CONVICTION_CAP,
            default_sl_pct=cfg.OUTCOME_MAE_LOSS_PCT, default_rr=cfg.OUTCOME_RR_TARGET,
            vote_weights=CONFLUENCE_WEIGHTS,
            unproven_take_min_pct=(
                cfg.ALERT_UNPROVEN_MIN_CONFLUENCE_PCT
                if cfg.ENABLE_ALERT_UNPROVEN_TAKE else None
            ),
            unproven_size=cfg.ALERT_UNPROVEN_SIZE_MULT,
            price=float(price) if isinstance(price, (int, float)) else None,

            playbook=next((pb_by_key[k] for k in s_keys if pb_by_key and pb_by_key.get(k)), None),
            exhaustion=exhaustion,
            exhaustion_mode=str(cfg.EXHAUSTION_VERDICT_MODE),
            exhaustion_params={
                "watch_score": cfg.EXHAUSTION_VERDICT_WATCH_SCORE,
                "avoid_score": cfg.EXHAUSTION_VERDICT_AVOID_SCORE,
                "min_cats": cfg.EXHAUSTION_MIN_CATEGORIES,
                "penalty_per_point": cfg.EXHAUSTION_VERDICT_PENALTY_PER_POINT,
            },
            playbook_mode=str(getattr(cfg, "PLAYBOOK_MODE", "off")),
            playbook_allow_upgrade=bool(getattr(cfg, "PLAYBOOK_ALLOW_UPGRADE", False)),
            playbook_ctx={
                "session": _get_session_from_ts(ts),
                "conf": (score / total * 100.0) if (score is not None and total) else None,
                "adx": adx_val,
            },
        )
        if decision_sink is not None:
            decision_sink.update({
                "verdict": advice.verdict,
                "conviction": advice.conviction,
                "confidence": advice.confidence,
                "qualifier": advice.qualifier or None,
                "exhaustion_adj": advice.exh_adj,
                "keys": list(s_keys),
            })

        # Informational evidence block. Own try/except: a failure here must never
        # degrade the rest of the alert, and nothing below depends on it.
        evidence_lines: List[str] = []
        if not short and getattr(cfg, "ALERT_EVIDENCE_BLOCK", True):
            try:
                evidence_lines = evidence_block_lines(
                    (evidence_by_key or {}).get(s_keys[0]), s_keys[0], direction)
            except Exception as e:
                logger_pair.debug(f"[{pair}] evidence block skipped: {e}")


        # The S/R families are named by their own level line, so the header and the setup line
        # leave them out; an alert made only of S/R events has no setup line.
        non_sr = [it for it, k in zip(s_items, s_keys) if k not in MTF_SR_KEYS]
        body = build_rich_pair_msg(
            pair=pair, direction=direction, price=price, ts=ts, score=score, total=total,
            setup_line=_combined_setup_line(non_sr) if non_sr else "", advice=advice,
            primary_emoji=_leading_emoji(non_sr[0][0]) if non_sr else "",
            record_line=record_line,
            pullback_line=pullback_line,
            short=short,
            evidence_lines=evidence_lines,
            cloud_line=cloud_line,
        )
        return body, advice.verdict
    except Exception as e:
        logger_pair.warning(f"[{pair}] rich alert format failed, using plain body: {e}")
        side = "BUY" if direction == "buy" else "SELL"
        return escape_markdown_v2(
            f"{pair} — {side} | {_format_price(price)}{_fmt_score(score, total)}\n"
            f"{_combined_setup_line(items)}"
        ), None

async def _evidence_cards_for(brain_engine: Optional[Any], keys: List[str], direction: str) -> Dict[str, Optional[Dict[str, Any]]]:
    """Evidence cards for the alert keys of one message. Read-only, cached, never raises;
    an empty result just makes the block read INSUFFICIENT DATA."""
    out: Dict[str, Optional[Dict[str, Any]]] = {}
    if brain_engine is None or not getattr(cfg, "ALERT_EVIDENCE_BLOCK", True):
        return out
    for k in dict.fromkeys(keys):
        try:
            out[k] = await brain_engine.get_evidence_card(k, direction)
        except Exception:
            out[k] = None
    return out

def _format_bias_header(bias_context: BiasContext) -> str:
    """Bias bar: dominant bucket first, then the others by size. One square per 10%
    (rounded half-up per bucket), e.g. '▼70% 🟥🟥🟥🟥🟥🟥🟥  ▲20% 🟩🟩  ◽10% ⬜'.
    Ties break Up > Down > Neutral. Contains no MarkdownV2-reserved characters."""
    buckets = [
        (bias_context.up_count,      "▲", "🟩", round(bias_context.up_pct * 100)),
        (bias_context.down_count,    "▼", "🟥", round(bias_context.down_pct * 100)),
        (bias_context.neutral_count, "◽", "⬜", round(bias_context.neutral_pct * 100)),
    ]
    buckets.sort(key=lambda t: -t[0])   # stable: ties keep up > down > neutral order
    parts = []
    for _, arrow, square, pct in buckets:
        blocks = square * ((pct + 5) // 10)
        parts.append(f"{arrow}{pct}%" + (f" {blocks}" if blocks else ""))
    return "  ".join(parts)

def create_pivot_alert(level: str, is_buy: bool) -> Dict[str, Any]:
    """Factory function to create pivot alert definitions (check_fn/extra_fn are lambdas closing over `level` / `is_buy`).

    The PPO/RSI extension cap only applies to pivot_up_R2 (buy) and
    pivot_down_S2 (sell) — all other levels fire on the wick + valid-cross
    conditions alone, with no PPO/RSI cap."""
    if is_buy:
        apply_cap = (level == "R2")
        return {
            "key": f"pivot_up_{level}",
            "title": f"🟢⬆️ Cross above {level}",
            "check_fn": (lambda ctx, ppo, ppo_sig, rsi: (
                ctx.get("buy_common_wick", False) and
                get_pivot_alert_info(ctx, level, is_buy=True)[0] and
                (ppo.get("curr", np.nan) < Constants.PPO_SIGNAL_CROSS_MAX_BUY or rsi.get("curr", np.nan) < Constants.RSI_SIGNAL_CROSS_MAX_BUY)
            )) if apply_cap else (lambda ctx, ppo, ppo_sig, rsi: (
                ctx.get("buy_common_wick", False) and
                get_pivot_alert_info(ctx, level, is_buy=True)[0]
            )),
            "extra_fn": lambda ctx, ppo, ppo_sig, rsi, _: (
                f"{_format_price(ctx['pivots'][level])} "
                f"[Dist: {abs(ctx['pivots'][level] - ctx['close_curr'])/ctx['pivots'][level]*100:.2f}%] "
            ),
            "requires": ["pivots"]
        }
    else:
        apply_cap = (level == "S2")
        return {
            "key": f"pivot_down_{level}",
            "title": f"🔴⬇️ Cross below {level}",
            "check_fn": (lambda ctx, ppo, ppo_sig, rsi: (
                ctx.get("sell_common_wick", False) and
                get_pivot_alert_info(ctx, level, is_buy=False)[0] and
                (ppo.get("curr", np.nan) > Constants.PPO_SIGNAL_CROSS_MIN_SELL or rsi.get("curr", np.nan) > Constants.RSI_SIGNAL_CROSS_MIN_SELL)
            )) if apply_cap else (lambda ctx, ppo, ppo_sig, rsi: (
                ctx.get("sell_common_wick", False) and
                get_pivot_alert_info(ctx, level, is_buy=False)[0]
            )),
            "extra_fn": lambda ctx, ppo, ppo_sig, rsi, _: (
                f"{_format_price(ctx['pivots'][level])} "
                f"[Dist: {abs(ctx['pivots'][level] - ctx['close_curr'])/ctx['pivots'][level]*100:.2f}%] "
            ),
            "requires": ["pivots"]
        }

@dataclass(frozen=True, slots=True)
class AlertRule:
    key: str
    title: str
    check_fn: Callable[[Any, Any, Any, Any], bool]
    extra_fn: Callable[[Any, Any, Any, Any, Optional[Dict[str, Any]]], str]
    requires: List[str]

    def __post_init__(self) -> None:
        if not callable(self.check_fn):
            raise TypeError(f"Alert '{self.key}': check_fn must be callable")
        if not callable(self.extra_fn):
            raise TypeError(f"Alert '{self.key}': extra_fn must be callable")
        if not isinstance(self.requires, list):
            raise TypeError(f"Alert '{self.key}': requires must be a list")

_ALERT_DEFINITIONS_RAW: List[Dict[str, Any]] = [
    {"key":"ppo_signal_up","title":"🟢 PPO cross▲signal","check_fn":lambda ctx,ppo,ppo_sig,rsi:(ctx.get("buy_common_relaxed_wick",False) and (ppo.get("prev",np.nan)<=ppo_sig.get("prev",np.nan)) and (ppo.get("curr",np.nan)>ppo_sig.get("curr",np.nan)) and (ppo.get("curr",np.nan)<Constants.PPO_SIGNAL_CROSS_MAX_BUY or rsi.get("curr",np.nan)<Constants.RSI_SIGNAL_CROSS_MAX_BUY) and (ctx.get("ppo_gate_curr",np.nan)<Constants.PPO_RSI_GUARD_BUY)),"extra_fn":lambda ctx,ppo,ppo_sig,rsi,_:f"PPO {ppo.get('curr',0):.2f} vs Sig {ppo_sig.get('curr',0):.2f} | RSI {rsi.get('curr',0):.1f} | PPOgate {ctx.get('ppo_gate_curr',0):.2f} | Wick {ctx.get('buy_wick_ratio',0)*100:.1f}%","requires":["ppo","ppo_signal","ppo_alerts"]},
    {"key":"ppo_signal_down","title":"🔴 PPO cross▼signal","check_fn":lambda ctx,ppo,ppo_sig,rsi:(ctx.get("sell_common_relaxed_wick",False) and (ppo.get("prev",np.nan)>=ppo_sig.get("prev",np.nan)) and (ppo.get("curr",np.nan)<ppo_sig.get("curr",np.nan)) and (ppo.get("curr",np.nan)>Constants.PPO_SIGNAL_CROSS_MIN_SELL or rsi.get("curr",np.nan)>Constants.RSI_SIGNAL_CROSS_MIN_SELL) and (ctx.get("ppo_gate_curr",np.nan)>Constants.PPO_RSI_GUARD_SELL)),"extra_fn":lambda ctx,ppo,ppo_sig,rsi,_:f"PPO {ppo.get('curr',0):.2f} vs Sig {ppo_sig.get('curr',0):.2f} | RSI {rsi.get('curr',0):.1f} | PPOgate {ctx.get('ppo_gate_curr',0):.2f} | Wick {ctx.get('sell_wick_ratio',0)*100:.1f}%","requires":["ppo","ppo_signal","ppo_alerts"]},
    {"key":"rsi_ema5_up","title":"🟢 RSI▲EMA5","check_fn":lambda ctx,ppo,ppo_sig,rsi:(ctx.get("buy_common_relaxed_wick",False) and (rsi.get("prev",50)<=rsi.get("ema_prev",50)) and (rsi.get("curr",50)>rsi.get("ema_curr",50)) and (rsi.get("curr",50)<Constants.RSI_SIGNAL_CROSS_MAX_BUY) and (ppo.get("curr",np.nan)<Constants.PPO_SIGNAL_CROSS_MAX_BUY or rsi.get("curr",50)<Constants.RSI_SIGNAL_CROSS_MAX_BUY) and (ctx.get("ppo_gate_curr",np.nan)<Constants.PPO_RSI_GUARD_BUY)),"extra_fn":lambda ctx,ppo,ppo_sig,rsi,_:f"RSI {rsi.get('curr',50):.2f} ▲EMA5 {rsi.get('ema_curr',50):.2f} | cap {Constants.RSI_SIGNAL_CROSS_MAX_BUY:g} | PPOgate {ctx.get('ppo_gate_curr',0):.2f} | Wick {ctx.get('buy_wick_ratio',0)*100:.1f}%","requires":["rsi","rsi_alerts"]},
    {"key":"rsi_ema5_down","title":"🔴 RSI▼EMA5","check_fn":lambda ctx,ppo,ppo_sig,rsi:(ctx.get("sell_common_relaxed_wick",False) and (rsi.get("prev",50)>=rsi.get("ema_prev",50)) and (rsi.get("curr",50)<rsi.get("ema_curr",50)) and (rsi.get("curr",50)>Constants.RSI_SIGNAL_CROSS_MIN_SELL) and (ppo.get("curr",np.nan)>Constants.PPO_SIGNAL_CROSS_MIN_SELL or rsi.get("curr",50)>Constants.RSI_SIGNAL_CROSS_MIN_SELL) and (ctx.get("ppo_gate_curr",np.nan)>Constants.PPO_RSI_GUARD_SELL)),"extra_fn":lambda ctx,ppo,ppo_sig,rsi,_:f"RSI {rsi.get('curr',50):.2f} ▼EMA5 {rsi.get('ema_curr',50):.2f} | cap {Constants.RSI_SIGNAL_CROSS_MIN_SELL:g} | PPOgate {ctx.get('ppo_gate_curr',0):.2f} | Wick {ctx.get('sell_wick_ratio',0)*100:.1f}%","requires":["rsi","rsi_alerts"]},   
    {"key":"cloud_cross_up","title":"☁️🟢 Ichimoku Cloud Up Cross","check_fn":lambda ctx,ppo,ppo_sig,rsi:(ctx.get("buy_common_relaxed_wick",False) and (ppo.get("curr",np.nan)<Constants.PPO_SIGNAL_CROSS_MAX_BUY or rsi.get("curr",np.nan)<Constants.RSI_SIGNAL_CROSS_MAX_BUY)),"extra_fn":lambda ctx,ppo,ppo_sig,rsi,_:f"Cloud Upper {ctx.get('cloud_upper_curr',0):.2f} | Wick {ctx.get('buy_wick_ratio',0)*100:.1f}%","requires":[]},
    {"key":"cloud_cross_down","title":"☁️🔴 Ichimoku Cloud Down Cross","check_fn":lambda ctx,ppo,ppo_sig,rsi:(ctx.get("sell_common_relaxed_wick",False) and (ppo.get("curr",np.nan)>Constants.PPO_SIGNAL_CROSS_MIN_SELL or rsi.get("curr",np.nan)>Constants.RSI_SIGNAL_CROSS_MIN_SELL)),"extra_fn":lambda ctx,ppo,ppo_sig,rsi,_:f"Cloud Lower {ctx.get('cloud_lower_curr',0):.2f} | Wick {ctx.get('sell_wick_ratio',0)*100:.1f}%","requires":[]},
    {"key":"ppo_up","title":f"🟢 PPO cross▲{Constants.PPO_CROSS_LEVEL:g}","check_fn":lambda ctx,ppo,ppo_sig,rsi:(ctx.get("buy_common_wick",False) and (ppo.get("prev",np.nan)<=Constants.PPO_CROSS_LEVEL) and (ppo.get("curr",np.nan)>Constants.PPO_CROSS_LEVEL) and (ctx.get("ppo_gate_curr",np.nan)<Constants.PPO_RSI_GUARD_BUY)),"extra_fn":lambda ctx,ppo,ppo_sig,rsi,_:f"PPO {ppo.get('curr',0):.2f} vs +{Constants.PPO_CROSS_LEVEL:.2f} | PPOgate {ctx.get('ppo_gate_curr',0):.2f} | Wick {ctx.get('buy_wick_ratio',0)*100:.1f}%","requires":["ppo","ppo_alerts"]},
    {"key":"ppo_down","title":f"🔴 PPO cross▼-{Constants.PPO_CROSS_LEVEL:g}","check_fn":lambda ctx,ppo,ppo_sig,rsi:(ctx.get("sell_common_wick",False) and (ppo.get("prev",np.nan)>=-Constants.PPO_CROSS_LEVEL) and (ppo.get("curr",np.nan)<-Constants.PPO_CROSS_LEVEL) and (ctx.get("ppo_gate_curr",np.nan)>Constants.PPO_RSI_GUARD_SELL)),"extra_fn":lambda ctx,ppo,ppo_sig,rsi,_:f"PPO {ppo.get('curr',0):.2f} vs -{Constants.PPO_CROSS_LEVEL:.2f} | PPOgate {ctx.get('ppo_gate_curr',0):.2f} | Wick {ctx.get('sell_wick_ratio',0)*100:.1f}%","requires":["ppo","ppo_alerts"]},
    {"key":"ppo_adaptive_up","title":"🟢 PPO cross▲static","check_fn":lambda ctx,ppo,ppo_sig,rsi:(ctx.get("buy_common_relaxed_wick",False) and (ppo.get("prev",np.nan)<=Constants.PPO_CROSS_STATIC) and (ppo.get("curr",np.nan)>Constants.PPO_CROSS_STATIC) and (ppo.get("curr",np.nan)<Constants.PPO_SIGNAL_CROSS_MAX_BUY or rsi.get("curr",np.nan)<Constants.RSI_SIGNAL_CROSS_MAX_BUY) and (ctx.get("ppo_gate_curr",np.nan)<Constants.PPO_RSI_GUARD_BUY)),"extra_fn":lambda ctx,ppo,ppo_sig,rsi,_:f"PPO {ppo.get('curr',0):.2f} vs static {Constants.PPO_CROSS_STATIC:.2f} | PPOgate {ctx.get('ppo_gate_curr',0):.2f} | Wick {ctx.get('buy_wick_ratio',0)*100:.1f}%","requires":["ppo","ppo_alerts"]},
    {"key":"ppo_adaptive_down","title":"🔴 PPO cross▼static","check_fn":lambda ctx,ppo,ppo_sig,rsi:(ctx.get("sell_common_relaxed_wick",False) and (ppo.get("prev",np.nan)>=-Constants.PPO_CROSS_STATIC) and (ppo.get("curr",np.nan)<-Constants.PPO_CROSS_STATIC) and (ppo.get("curr",np.nan)>Constants.PPO_SIGNAL_CROSS_MIN_SELL or rsi.get("curr",np.nan)>Constants.RSI_SIGNAL_CROSS_MIN_SELL) and (ctx.get("ppo_gate_curr",np.nan)>Constants.PPO_RSI_GUARD_SELL)),"extra_fn":lambda ctx,ppo,ppo_sig,rsi,_:f"PPO {ppo.get('curr',0):.2f} vs static {-Constants.PPO_CROSS_STATIC:.2f} | PPOgate {ctx.get('ppo_gate_curr',0):.2f} | Wick {ctx.get('sell_wick_ratio',0)*100:.1f}%","requires":["ppo","ppo_alerts"]},
    {"key":"rsi_cross_adaptive_up","title":"🟢 RSI▲static","check_fn":lambda ctx,ppo,ppo_sig,rsi:(ctx.get("buy_common_relaxed_wick",False) and (rsi.get("curr",50)>rsi.get("ema_curr",50)) and (rsi.get("prev",50)<=Constants.RSI_CROSS_STATIC_BUY) and (rsi.get("curr",50)>Constants.RSI_CROSS_STATIC_BUY) and (ppo.get("curr",np.nan)<Constants.PPO_SIGNAL_CROSS_MAX_BUY or rsi.get("curr",np.nan)<Constants.RSI_SIGNAL_CROSS_MAX_BUY) and (ctx.get("ppo_gate_curr",np.nan)<Constants.PPO_RSI_GUARD_BUY)),"extra_fn":lambda ctx,ppo,ppo_sig,rsi,_:f"RSI {rsi.get('curr',50):.2f} ▲{Constants.RSI_CROSS_STATIC_BUY:g} | EMA5 {rsi.get('ema_curr',50):.2f} | PPOgate {ctx.get('ppo_gate_curr',0):.2f} | Wick {ctx.get('buy_wick_ratio',0)*100:.1f}%","requires":["rsi","rsi_alerts"]},
    {"key":"rsi_cross_adaptive_down","title":"🔴 RSI▼static","check_fn":lambda ctx,ppo,ppo_sig,rsi:(ctx.get("sell_common_relaxed_wick",False) and (rsi.get("curr",50)<rsi.get("ema_curr",50)) and (rsi.get("prev",50)>=Constants.RSI_CROSS_STATIC_SELL) and (rsi.get("curr",50)<Constants.RSI_CROSS_STATIC_SELL) and (ppo.get("curr",np.nan)>Constants.PPO_SIGNAL_CROSS_MIN_SELL or rsi.get("curr",np.nan)>Constants.RSI_SIGNAL_CROSS_MIN_SELL) and (ctx.get("ppo_gate_curr",np.nan)>Constants.PPO_RSI_GUARD_SELL)),"extra_fn":lambda ctx,ppo,ppo_sig,rsi,_:f"RSI {rsi.get('curr',50):.2f} ▼{Constants.RSI_CROSS_STATIC_SELL:g} | EMA5 {rsi.get('ema_curr',50):.2f} | PPOgate {ctx.get('ppo_gate_curr',0):.2f} | Wick {ctx.get('sell_wick_ratio',0)*100:.1f}%","requires":["rsi","rsi_alerts"]},
    {"key":"hist_rma_buy","title":"🔵⬆️ RMA Rev BUY","check_fn":lambda ctx,ppo,ppo_sig,rsi:(ctx.get("buy_common_relaxed_wick",False) and ctx.get("hist_reversal_buy",False) and (ppo.get("curr",np.nan)<Constants.PPO_SIGNAL_CROSS_MAX_BUY or rsi.get("curr",np.nan)<Constants.RSI_SIGNAL_CROSS_MAX_BUY) and (ctx.get("ppo_gate_curr",np.nan)<Constants.PPO_RSI_GUARD_BUY)),"extra_fn":lambda ctx,ppo,ppo_sig,rsi,_:f"Hist ({ctx.get('hist_curr',0):.4f}) | Wick {ctx.get('buy_wick_ratio',0)*100:.1f}%","requires":[]},
    {"key":"hist_rma_sell","title":"🟣 ⬇️ RMA Rev SELL","check_fn":lambda ctx,ppo,ppo_sig,rsi:(ctx.get("sell_common_relaxed_wick",False) and ctx.get("hist_reversal_sell",False) and (ppo.get("curr",np.nan)>Constants.PPO_SIGNAL_CROSS_MIN_SELL or rsi.get("curr",np.nan)>Constants.RSI_SIGNAL_CROSS_MIN_SELL) and (ctx.get("ppo_gate_curr",np.nan)>Constants.PPO_RSI_GUARD_SELL)),"extra_fn":lambda ctx,ppo,ppo_sig,rsi,_:f"Hist ({ctx.get('hist_curr',0):.4f}) | Wick {ctx.get('sell_wick_ratio',0)*100:.1f}%","requires":[]},
    {"key":"ppohist_buy","title":"🟢🔥 PPO Rev BUY","check_fn":lambda ctx,ppo,ppo_sig,rsi:(ctx.get("buy_common_relaxed_wick",False) and ctx.get("ppohist_reversal_buy",False) and (ppo.get("curr",np.nan)<Constants.PPO_SIGNAL_CROSS_MAX_BUY or rsi.get("curr",np.nan)<Constants.RSI_SIGNAL_CROSS_MAX_BUY) and (ctx.get("ppo_gate_curr",np.nan)<Constants.PPO_RSI_GUARD_BUY)),"extra_fn":lambda ctx,ppo,ppo_sig,rsi,_:f"PPOHist ({ctx.get('ppohist_curr',0):.4f}) | Wick {ctx.get('buy_wick_ratio',0)*100:.1f}%","requires":["ppohist"]},
    {"key":"ppohist_sell","title":"🔴🔥 PPO Rev SELL","check_fn":lambda ctx,ppo,ppo_sig,rsi:(ctx.get("sell_common_relaxed_wick",False) and ctx.get("ppohist_reversal_sell",False) and (ppo.get("curr",np.nan)>Constants.PPO_SIGNAL_CROSS_MIN_SELL or rsi.get("curr",np.nan)>Constants.RSI_SIGNAL_CROSS_MIN_SELL) and (ctx.get("ppo_gate_curr",np.nan)>Constants.PPO_RSI_GUARD_SELL)),"extra_fn":lambda ctx,ppo,ppo_sig,rsi,_:f"PPOHist ({ctx.get('ppohist_curr',0):.4f}) | Wick {ctx.get('sell_wick_ratio',0)*100:.1f}%","requires":["ppohist"]},
    {"key":"tk_conversion_up","title":"🌐🟢 Tenkan Cross","check_fn":lambda ctx,ppo,ppo_sig,rsi:(ctx.get("buy_common_relaxed_wick",False) and (ppo.get("curr",np.nan)<Constants.PPO_SIGNAL_CROSS_MAX_BUY or rsi.get("curr",np.nan)<Constants.RSI_SIGNAL_CROSS_MAX_BUY) and (ctx.get("ppo_gate_curr",np.nan)<Constants.PPO_RSI_GUARD_BUY)),"extra_fn":lambda ctx,ppo,ppo_sig,rsi,_:f"Conv {ctx.get('tk_conversion_curr',0):.2f} | Wick {ctx.get('buy_wick_ratio',0)*100:.1f}%","requires":[]},
    {"key":"tk_conversion_down","title":"🌐🔴 Tenkan Cross","check_fn":lambda ctx,ppo,ppo_sig,rsi:(ctx.get("sell_common_relaxed_wick",False) and (ppo.get("curr",np.nan)>Constants.PPO_SIGNAL_CROSS_MIN_SELL or rsi.get("curr",np.nan)>Constants.RSI_SIGNAL_CROSS_MIN_SELL) and (ctx.get("ppo_gate_curr",np.nan)>Constants.PPO_RSI_GUARD_SELL)),"extra_fn":lambda ctx,ppo,ppo_sig,rsi,_:f"Conv {ctx.get('tk_conversion_curr',0):.2f} | Wick {ctx.get('sell_wick_ratio',0)*100:.1f}%","requires":[]},
    {"key":"kijun_cross_up","title":"⚓🟢 Kijun Cross","check_fn":lambda ctx,ppo,ppo_sig,rsi:ctx.get("buy_common_relaxed_wick",False),"extra_fn":lambda ctx,ppo,ppo_sig,rsi,_:f"Base {ctx.get('tk_base_curr',0):.2f} | Wick {ctx.get('buy_wick_ratio',0)*100:.1f}%","requires":[]},
    {"key":"kijun_cross_down","title":"⚓🔴 Kijun Cross","check_fn":lambda ctx,ppo,ppo_sig,rsi:ctx.get("sell_common_relaxed_wick",False),"extra_fn":lambda ctx,ppo,ppo_sig,rsi,_:f"Base {ctx.get('tk_base_curr',0):.2f} | Wick {ctx.get('sell_wick_ratio',0)*100:.1f}%","requires":[]},
    {"key":"strong_reversal_buy","title":"🟢🔄 Strong Reversal BUY","check_fn":lambda ctx,ppo,ppo_sig,rsi:(ctx.get("strong_gate_buy",ctx.get("buy_common_relaxed_wick",False)) and ctx.get("strong_reversal_buy",False) and (ppo.get("curr",np.nan)<Constants.PPO_SIGNAL_CROSS_MAX_BUY or rsi.get("curr",np.nan)<Constants.RSI_SIGNAL_CROSS_MAX_BUY) and (ctx.get("ppo_gate_curr",np.nan)<Constants.PPO_RSI_GUARD_BUY)),"extra_fn":lambda ctx,ppo,ppo_sig,rsi,_:f"{ctx.get('reversal_pattern_name','Reversal candle')} confluence confirmed","requires":["strong_reversal"]},
    {"key":"strong_reversal_sell","title":"🔴🔄 Strong Reversal SELL","check_fn":lambda ctx,ppo,ppo_sig,rsi:(ctx.get("strong_gate_sell",ctx.get("sell_common_relaxed_wick",False)) and ctx.get("strong_reversal_sell",False) and (ppo.get("curr",np.nan)>Constants.PPO_SIGNAL_CROSS_MIN_SELL or rsi.get("curr",np.nan)>Constants.RSI_SIGNAL_CROSS_MIN_SELL) and (ctx.get("ppo_gate_curr",np.nan)>Constants.PPO_RSI_GUARD_SELL)),"extra_fn":lambda ctx,ppo,ppo_sig,rsi,_:f"{ctx.get('reversal_pattern_name','Reversal candle')} confluence confirmed","requires":["strong_reversal"]},
    {"key":"fib_reversal_buy","title":"🟢🌀 Fib Pivot Reversal BUY","check_fn":lambda ctx,ppo,ppo_sig,rsi:(ctx.get("fib_reversal_buy",False) and (ppo.get("curr",np.nan)<Constants.PPO_SIGNAL_CROSS_MAX_BUY or rsi.get("curr",np.nan)<Constants.RSI_SIGNAL_CROSS_MAX_BUY)),"extra_fn":lambda ctx,ppo,ppo_sig,rsi,_:f"{ctx.get('fib_reversal_reason') or 'Fibonacci zone reversal'}","requires":["fib_reversal"]},   
    {"key":"fib_reversal_sell","title":"🔴🌀 Fib Pivot Reversal SELL","check_fn":lambda ctx,ppo,ppo_sig,rsi:(ctx.get("fib_reversal_sell",False) and (ppo.get("curr",np.nan)>Constants.PPO_SIGNAL_CROSS_MIN_SELL or rsi.get("curr",np.nan)>Constants.RSI_SIGNAL_CROSS_MIN_SELL)),"extra_fn":lambda ctx,ppo,ppo_sig,rsi,_:f"{ctx.get('fib_reversal_reason') or 'Fibonacci zone reversal'}","requires":["fib_reversal"]},
    {"key":"tl_break_buy","title":"🟢💥 Trendline Break BUY","check_fn":lambda ctx,ppo,ppo_sig,rsi:ctx.get("tl_break_buy",False),"extra_fn":lambda ctx,ppo,ppo_sig,rsi,_:f"{(ctx.get('tl_reasons') or {}).get('tl_break_buy') or 'Trendline break'}","requires":["trendline","tl_break"]},
    {"key":"tl_break_sell","title":"🔴💥 Trendline Break SELL","check_fn":lambda ctx,ppo,ppo_sig,rsi:ctx.get("tl_break_sell",False),"extra_fn":lambda ctx,ppo,ppo_sig,rsi,_:f"{(ctx.get('tl_reasons') or {}).get('tl_break_sell') or 'Trendline break'}","requires":["trendline","tl_break"]},
    {"key":"tl_bounce_buy","title":"🟢↩️ Trendline Bounce BUY","check_fn":lambda ctx,ppo,ppo_sig,rsi:ctx.get("tl_bounce_buy",False),"extra_fn":lambda ctx,ppo,ppo_sig,rsi,_:f"{(ctx.get('tl_reasons') or {}).get('tl_bounce_buy') or 'Trendline bounce'}","requires":["trendline","tl_bounce"]},
    {"key":"tl_bounce_sell","title":"🔴↩️ Trendline Bounce SELL","check_fn":lambda ctx,ppo,ppo_sig,rsi:ctx.get("tl_bounce_sell",False),"extra_fn":lambda ctx,ppo,ppo_sig,rsi,_:f"{(ctx.get('tl_reasons') or {}).get('tl_bounce_sell') or 'Trendline bounce'}","requires":["trendline","tl_bounce"]}, 
    {"key":"tl_retest_buy","title":"🟢🔁 Trendline Retest BUY","check_fn":lambda ctx,ppo,ppo_sig,rsi:ctx.get("tl_retest_buy",False),"extra_fn":lambda ctx,ppo,ppo_sig,rsi,_:f"{(ctx.get('tl_reasons') or {}).get('tl_retest_buy') or 'Trendline retest'}","requires":["trendline","tl_retest"]},
    {"key":"tl_retest_sell","title":"🔴🔁 Trendline Retest SELL","check_fn":lambda ctx,ppo,ppo_sig,rsi:ctx.get("tl_retest_sell",False),"extra_fn":lambda ctx,ppo,ppo_sig,rsi,_:f"{(ctx.get('tl_reasons') or {}).get('tl_retest_sell') or 'Trendline retest'}","requires":["trendline","tl_retest"]},
    {"key":"momentum_cross_buy","title":"🚀🟢 Momentum Cross BUY","check_fn":lambda ctx,ppo,ppo_sig,rsi:ctx.get("momentum_cross_buy",False),"extra_fn":lambda ctx,ppo,ppo_sig,rsi,_:f"{ctx.get('momentum_cross_reason') or 'Momentum Oscillator crossed above 0'}","requires":["momentum_cross"]},
    {"key":"momentum_cross_sell","title":"🚀🔴 Momentum Cross SELL","check_fn":lambda ctx,ppo,ppo_sig,rsi:ctx.get("momentum_cross_sell",False),"extra_fn":lambda ctx,ppo,ppo_sig,rsi,_:f"{ctx.get('momentum_cross_reason') or 'Momentum Oscillator crossed below 0'}","requires":["momentum_cross"]},
    {"key":"gaussian_cross_buy","title":"〰️🟢 Gaussian Cross BUY","check_fn":lambda ctx,ppo,ppo_sig,rsi:ctx.get("gaussian_cross_buy",False),"extra_fn":lambda ctx,ppo,ppo_sig,rsi,_:f"{ctx.get('gaussian_cross_reason') or 'Price reclaimed Gaussian line'}","requires":["gaussian_cross"]},
    {"key":"gaussian_cross_sell","title":"〰️🔴 Gaussian Cross SELL","check_fn":lambda ctx,ppo,ppo_sig,rsi:ctx.get("gaussian_cross_sell",False),"extra_fn":lambda ctx,ppo,ppo_sig,rsi,_:f"{ctx.get('gaussian_cross_reason') or 'Price lost Gaussian line'}","requires":["gaussian_cross"]},
    {"key":"pullback_confirm_buy","title":"↩️🟢 Pullback Trigger BUY","check_fn":lambda ctx,ppo,ppo_sig,rsi:ctx.get("pullback_confirm_buy",False),"extra_fn":lambda ctx,ppo,ppo_sig,rsi,_:f"{ctx.get('pullback_confirm_reason') or 'Trigger candle high broken'}","requires":[]},
    {"key":"pullback_confirm_sell","title":"↩️🔴 Pullback Trigger SELL","check_fn":lambda ctx,ppo,ppo_sig,rsi:ctx.get("pullback_confirm_sell",False),"extra_fn":lambda ctx,ppo,ppo_sig,rsi,_:f"{ctx.get('pullback_confirm_reason') or 'Trigger candle low broken'}","requires":[]},
    {"key":"mtf_sr_bounce_buy","title":"📐🟢 MTF S/R Bounce BUY","check_fn":lambda ctx,ppo,ppo_sig,rsi:ctx.get("mtf_sr_bounce_buy",False),"extra_fn":lambda ctx,ppo,ppo_sig,rsi,_:(ctx.get("mtf_sr_text") or {}).get("mtf_sr_bounce_buy",""),"requires":[]},
    {"key":"mtf_sr_bounce_sell","title":"📐🔴 MTF S/R Bounce SELL","check_fn":lambda ctx,ppo,ppo_sig,rsi:ctx.get("mtf_sr_bounce_sell",False),"extra_fn":lambda ctx,ppo,ppo_sig,rsi,_:(ctx.get("mtf_sr_text") or {}).get("mtf_sr_bounce_sell",""),"requires":[]},
    {"key":"mtf_sr_retest_buy","title":"📐🟢 MTF S/R Retest BUY","check_fn":lambda ctx,ppo,ppo_sig,rsi:ctx.get("mtf_sr_retest_buy",False),"extra_fn":lambda ctx,ppo,ppo_sig,rsi,_:(ctx.get("mtf_sr_text") or {}).get("mtf_sr_retest_buy",""),"requires":[]},
    {"key":"mtf_sr_retest_sell","title":"📐🔴 MTF S/R Retest SELL","check_fn":lambda ctx,ppo,ppo_sig,rsi:ctx.get("mtf_sr_retest_sell",False),"extra_fn":lambda ctx,ppo,ppo_sig,rsi,_:(ctx.get("mtf_sr_text") or {}).get("mtf_sr_retest_sell",""),"requires":[]},
    {"key":"mtf_sr_breakout_buy","title":"📐🟢 MTF S/R Breakout BUY","check_fn":lambda ctx,ppo,ppo_sig,rsi:ctx.get("mtf_sr_breakout_buy",False),"extra_fn":lambda ctx,ppo,ppo_sig,rsi,_:(ctx.get("mtf_sr_text") or {}).get("mtf_sr_breakout_buy",""),"requires":[]},
    {"key":"mtf_sr_breakdown_sell","title":"📐🔴 MTF S/R Breakdown SELL","check_fn":lambda ctx,ppo,ppo_sig,rsi:ctx.get("mtf_sr_breakdown_sell",False),"extra_fn":lambda ctx,ppo,ppo_sig,rsi,_:(ctx.get("mtf_sr_text") or {}).get("mtf_sr_breakdown_sell",""),"requires":[]},
    {"key":"pdh_retest_buy","title":"🏁🟢 PDH Retest BUY","check_fn":lambda ctx,ppo,ppo_sig,rsi:ctx.get("pdh_retest_buy",False),"extra_fn":lambda ctx,ppo,ppo_sig,rsi,_:(ctx.get("pdhl_text") or {}).get("pdh_retest_buy",""),"requires":[]},
    {"key":"pdl_retest_sell","title":"🏁🔴 PDL Retest SELL","check_fn":lambda ctx,ppo,ppo_sig,rsi:ctx.get("pdl_retest_sell",False),"extra_fn":lambda ctx,ppo,ppo_sig,rsi,_:(ctx.get("pdhl_text") or {}).get("pdl_retest_sell",""),"requires":[]},
    {"key":"ema21_retest_buy","title":"📈🟢 21 EMA Retest BUY","check_fn":lambda ctx,ppo,ppo_sig,rsi:ctx.get("ema21_retest_buy",False),"extra_fn":lambda ctx,ppo,ppo_sig,rsi,_:(ctx.get("line_retest_text") or {}).get("ema21_retest_buy",""),"requires":[]},
    {"key":"ema21_retest_sell","title":"📈🔴 21 EMA Retest SELL","check_fn":lambda ctx,ppo,ppo_sig,rsi:ctx.get("ema21_retest_sell",False),"extra_fn":lambda ctx,ppo,ppo_sig,rsi,_:(ctx.get("line_retest_text") or {}).get("ema21_retest_sell",""),"requires":[]}, 
    {"key":"vwap_retest_buy","title":"〰️🟢 VWAP Crossover BUY","check_fn":lambda ctx,ppo,ppo_sig,rsi:ctx.get("vwap_retest_buy",False),"extra_fn":lambda ctx,ppo,ppo_sig,rsi,_:(ctx.get("line_retest_text") or {}).get("vwap_retest_buy",""),"requires":[]},
    {"key":"vwap_retest_sell","title":"〰️🔴 VWAP Crossunder SELL","check_fn":lambda ctx,ppo,ppo_sig,rsi:ctx.get("vwap_retest_sell",False),"extra_fn":lambda ctx,ppo,ppo_sig,rsi,_:(ctx.get("line_retest_text") or {}).get("vwap_retest_sell",""),"requires":[]},
    {"key":"flow_retest_buy","title":"🌊🟢 Dynamic Flow Crossover BUY","check_fn":lambda ctx,ppo,ppo_sig,rsi:ctx.get("flow_retest_buy",False),"extra_fn":lambda ctx,ppo,ppo_sig,rsi,_:(ctx.get("line_retest_text") or {}).get("flow_retest_buy",""),"requires":[]},
    {"key":"flow_retest_sell","title":"🌊🔴 Dynamic Flow Crossunder SELL","check_fn":lambda ctx,ppo,ppo_sig,rsi:ctx.get("flow_retest_sell",False),"extra_fn":lambda ctx,ppo,ppo_sig,rsi,_:(ctx.get("line_retest_text") or {}).get("flow_retest_sell",""),"requires":[]},
    {"key":"cirrus_retest_buy","title":"☁️🟢 Cirrus Crossover BUY","check_fn":lambda ctx,ppo,ppo_sig,rsi:ctx.get("cirrus_retest_buy",False),"extra_fn":lambda ctx,ppo,ppo_sig,rsi,_:(ctx.get("line_retest_text") or {}).get("cirrus_retest_buy",""),"requires":[]},
    {"key":"cirrus_retest_sell","title":"☁️🔴 Cirrus Crossunder SELL","check_fn":lambda ctx,ppo,ppo_sig,rsi:ctx.get("cirrus_retest_sell",False),"extra_fn":lambda ctx,ppo,ppo_sig,rsi,_:(ctx.get("line_retest_text") or {}).get("cirrus_retest_sell",""),"requires":[]},
    {"key":"hidden_div_buy","title":"🔥🟢 Hidden Divergence BUY","check_fn":lambda ctx,ppo,ppo_sig,rsi:ctx.get("hidden_div_buy",False),"extra_fn":lambda ctx,ppo,ppo_sig,rsi,_:f"{ctx.get('hidden_div_reason') or 'Hidden divergence: trigger candle high broken'}","requires":[]},
    {"key":"hidden_div_sell","title":"🔥🔴 Hidden Divergence SELL","check_fn":lambda ctx,ppo,ppo_sig,rsi:ctx.get("hidden_div_sell",False),"extra_fn":lambda ctx,ppo,ppo_sig,rsi,_:f"{ctx.get('hidden_div_reason') or 'Hidden divergence: trigger candle low broken'}","requires":[]},
]

def _validate_pivot_cross(ctx: Dict[str, Any], level: str, is_buy: bool) -> Tuple[bool, Optional[str]]:
    pivots = ctx.get("pivots")
    if not pivots or level not in pivots:
        return False, "No pivot data"

    level_value = pivots[level]
    if level_value <= 0:
        return False, "Invalid pivot value"

    close_curr = ctx.get("close_curr")
    close_prev = ctx.get("close_prev")

    if close_curr is None or close_prev is None or np.isnan(close_curr) or np.isnan(close_prev):
        return False, "Missing or invalid close data"

    # Precise cross verification
    if is_buy:
        crossed = close_prev <= level_value < close_curr
    else:
        crossed = close_prev >= level_value > close_curr

    if not crossed:
        return False, "No pivot cross"

    price_diff_pct = (abs(level_value - close_curr) / level_value) * 100
    max_distance = cfg.PIVOT_MAX_DISTANCE_PCT

    if price_diff_pct > max_distance:
        return False, (
            f"Pivot too far: price {close_curr:.2f} is {price_diff_pct:.2f}% "
            f"away from {level} pivot {level_value:.2f} (max {max_distance}%)"
        )

    return True, None

def _build_resets(pair_name: str, context: dict, conditional_states: dict) -> List[StateChange]:
    """Generic cross-reset engine. Emits INACTIVE updates when a cross that was
    previously ACTIVE has now reversed."""
    resets: List[StateChange] = []
    def _add(up_key: str, down_key: str,
             curr: float, prev: float,
             up_thr_curr: float, up_thr_prev: float,
             down_thr_curr: float, down_thr_prev: float) -> None:
        if prev > up_thr_prev and curr <= up_thr_curr:
            rk = ALERT_KEYS.get(up_key)
            if rk and conditional_states.get(rk, False):
                resets.append((f"{pair_name}:{rk}", "INACTIVE", None))
        if prev < down_thr_prev and curr >= down_thr_curr:
            rk = ALERT_KEYS.get(down_key)
            if rk and conditional_states.get(rk, False):
                resets.append((f"{pair_name}:{rk}", "INACTIVE", None))

    # ── PPO ──
    ppo_c, ppo_p = context["ppo_curr"], context["ppo_prev"]
    ps_c,  ps_p  = context["ppo_sig_curr"], context["ppo_sig_prev"]
    thr = Constants.PPO_CROSS_STATIC
    _add(AlertKey.PPO_SIGNAL_UP, AlertKey.PPO_SIGNAL_DOWN, ppo_c, ppo_p, ps_c, ps_p, ps_c, ps_p)
    zlvl = Constants.PPO_CROSS_LEVEL
    _add(AlertKey.PPO_UP,   AlertKey.PPO_DOWN,   ppo_c, ppo_p, zlvl, zlvl, -zlvl, -zlvl)
    _add(AlertKey.PPO_ADAPTIVE_UP, AlertKey.PPO_ADAPTIVE_DOWN, ppo_c, ppo_p, thr, thr, -thr, -thr)

    #  RSI ──
    rsi_c, rsi_p = context["rsi_curr"], context["rsi_prev"]
    ema_c, ema_p = context["rsi_ema_curr"], context["rsi_ema_prev"]
    _add(AlertKey.RSI_EMA5_UP, AlertKey.RSI_EMA5_DOWN, rsi_c, rsi_p, ema_c, ema_p, ema_c, ema_p)
    buy_thr, sell_thr = Constants.RSI_CROSS_STATIC_BUY, Constants.RSI_CROSS_STATIC_SELL
    _add(AlertKey.RSI_CROSS_ADAPTIVE_UP, AlertKey.RSI_CROSS_ADAPTIVE_DOWN,
         rsi_c, rsi_p, buy_thr, buy_thr, sell_thr, sell_thr)

    # ── Cloud crosses (slow + fast) ─
    for up_k, down_k, cu, cu_p, cl, cl_p in (
        (AlertKey.CLOUD_CROSS_UP, AlertKey.CLOUD_CROSS_DOWN,
         "cloud_upper_curr", "cloud_upper_prev", "cloud_lower_curr", "cloud_lower_prev"),
    ):
        cu_c, cu_pr = context.get(cu), context.get(cu_p)
        cl_c, cl_pr = context.get(cl), context.get(cl_p)
        if all(v is not None and not np.isnan(v) for v in (cu_c, cu_pr, cl_c, cl_pr)):
            assert cu_c is not None and cu_pr is not None and cl_c is not None and cl_pr is not None
            _add(up_k, down_k, context["close_curr"], context["close_prev"], cu_c, cu_pr, cl_c, cl_pr)
        else:
            for k in (up_k, down_k):
                rk = ALERT_KEYS.get(k)
                if rk and conditional_states.get(rk, False):
                    resets.append((f"{pair_name}:{rk}", "INACTIVE", None))

    # ── Conversion / Kijun / Fast Tenkan ──
    for up_k, down_k, conv, conv_p in (
        (AlertKey.TK_CONVERSION_UP, AlertKey.TK_CONVERSION_DOWN, "tk_conversion_curr", "tk_conversion_prev"),
        (AlertKey.KIJUN_CROSS_UP,   AlertKey.KIJUN_CROSS_DOWN,   "tk_base_curr",       "tk_base_prev"),
    ):
        c_c, c_p = context.get(conv), context.get(conv_p)
        if c_c is not None and c_p is not None and not np.isnan(c_c) and not np.isnan(c_p):
            _add(up_k, down_k, context["close_curr"], context["close_prev"], c_c, c_p, c_c, c_p)
        else:
            for k in (up_k, down_k):
                rk = ALERT_KEYS.get(k)
                if rk and conditional_states.get(rk, False):
                    resets.append((f"{pair_name}:{rk}", "INACTIVE", None))

    # ── Hist RMA ──
    hist_c, hist_m1 = context["hist_curr"], context["hist_m1"]
    hist_eps = max(1e-10, abs(context["close_curr"]) * 1e-6)  # starting point — tune to your pairs
    for k, cond in ((AlertKey.HIST_RMA_BUY,  np.isnan(hist_c) or hist_c <= hist_eps or hist_c <= hist_m1),
                    (AlertKey.HIST_RMA_SELL, np.isnan(hist_c) or hist_c >= -hist_eps or hist_c >= hist_m1)):
        rk = ALERT_KEYS.get(k)
        if rk and conditional_states.get(rk, False) and cond:
            resets.append((f"{pair_name}:{rk}", "INACTIVE", None))

    ph_c, ph_m1 = context["ppohist_curr"], context["ppohist_m1"]
    for k, cond in ((AlertKey.PPOHIST_BUY,  np.isnan(ph_c) or ph_c <= 1e-8 or ph_c <= ph_m1),
                    (AlertKey.PPOHIST_SELL, np.isnan(ph_c) or ph_c >= -1e-8 or ph_c >= ph_m1)):
        rk = ALERT_KEYS.get(k)
        if rk and conditional_states.get(rk, False) and cond:
            resets.append((f"{pair_name}:{rk}", "INACTIVE", None))

    # ── Strong reversal candle (engulfing/piercing/star/soldiers/tweezer/harami/marubozu/pinbar) ──
    for k, ok_key in ((AlertKey.STRONG_REVERSAL_BUY, "strong_reversal_buy"), (AlertKey.STRONG_REVERSAL_SELL, "strong_reversal_sell")):
        rk = ALERT_KEYS.get(k)
        if rk and conditional_states.get(rk, False) and not context.get(ok_key):
            resets.append((f"{pair_name}:{rk}", "INACTIVE", None))

    # ── Auto Trendline (break / bounce / retest) ──
    for k, ok_key in (
        (AlertKey.TL_BREAK_BUY, "tl_break_buy"), (AlertKey.TL_BREAK_SELL, "tl_break_sell"),
        (AlertKey.TL_BOUNCE_BUY, "tl_bounce_buy"), (AlertKey.TL_BOUNCE_SELL, "tl_bounce_sell"),
        (AlertKey.TL_RETEST_BUY, "tl_retest_buy"), (AlertKey.TL_RETEST_SELL, "tl_retest_sell"),
    ):
        rk = ALERT_KEYS.get(k)
        if rk and conditional_states.get(rk, False) and not context.get(ok_key):
            resets.append((f"{pair_name}:{rk}", "INACTIVE", None))

    # ── Momentum Oscillator zero-line crossover ──
    for k, ok_key in ((AlertKey.MOMENTUM_CROSS_BUY, "momentum_cross_buy"), (AlertKey.MOMENTUM_CROSS_SELL, "momentum_cross_sell")):
        rk = ALERT_KEYS.get(k)
        if rk and conditional_states.get(rk, False) and not context.get(ok_key):
            resets.append((f"{pair_name}:{rk}", "INACTIVE", None))

    # ── Gaussian Filter Trend line crossover ──
    for k, ok_key in ((AlertKey.GAUSSIAN_CROSS_BUY, "gaussian_cross_buy"), (AlertKey.GAUSSIAN_CROSS_SELL, "gaussian_cross_sell")):
        rk = ALERT_KEYS.get(k)
        if rk and conditional_states.get(rk, False) and not context.get(ok_key):
            resets.append((f"{pair_name}:{rk}", "INACTIVE", None))

    # ── Line retests (21 EMA / VWAP / Dynamic Flow / Cirrus): flag is true on the breakout candle only ──
    for ok_key in sorted(RETEST_KEYS):
        rk = ALERT_KEYS.get(getattr(AlertKey, ok_key.upper()))
        if rk and conditional_states.get(rk, False) and not context.get(ok_key):
            resets.append((f"{pair_name}:{rk}", "INACTIVE", None))

    # ── S/R zones: flag is true on the event candle only ──
    for ok_key in sorted(EVENT_KEYS):
        rk = ALERT_KEYS.get(ok_key)
        if rk and conditional_states.get(rk, False) and not context.get(ok_key):
            resets.append((f"{pair_name}:{rk}", "INACTIVE", None))

    # ── Pullback trigger confirmation ──
    for k, ok_key in ((AlertKey.PULLBACK_CONFIRM_BUY, "pullback_confirm_buy"), (AlertKey.PULLBACK_CONFIRM_SELL, "pullback_confirm_sell")):
        rk = ALERT_KEYS.get(k)
        if rk and conditional_states.get(rk, False) and not context.get(ok_key):
            resets.append((f"{pair_name}:{rk}", "INACTIVE", None))

    # ── Hidden divergence continuation ──
    for k, ok_key in ((AlertKey.HIDDEN_DIV_BUY, "hidden_div_buy"), (AlertKey.HIDDEN_DIV_SELL, "hidden_div_sell")):
        rk = ALERT_KEYS.get(k)
        if rk and conditional_states.get(rk, False) and not context.get(ok_key):
            resets.append((f"{pair_name}:{rk}", "INACTIVE", None))

    # ── Fibonacci Pivot Reversal ──
    for k, ok_key in ((AlertKey.FIB_REVERSAL_BUY, "fib_reversal_buy"), (AlertKey.FIB_REVERSAL_SELL, "fib_reversal_sell")):
        rk = ALERT_KEYS.get(k)
        if rk and conditional_states.get(rk, False) and not context.get(ok_key):
            resets.append((f"{pair_name}:{rk}", "INACTIVE", None))

    # ── Pivots ──
    piv = context.get("pivots", {})
    close_c, close_p = context["close_curr"], context["close_prev"]
    if not piv:
        for lvl in set(PIVOT_LEVELS_BUY + PIVOT_LEVELS_SELL):
            for prefix in ("pivot_up_", "pivot_down_"):
                k = f"{prefix}{lvl}"
                rk = ALERT_KEYS.get(k)
                if rk and conditional_states.get(rk, False):
                    resets.append((f"{pair_name}:{rk}", "INACTIVE", None))
    else:
        for lvl, val in piv.items():
            up_k = f"pivot_up_{lvl}"
            rk = ALERT_KEYS.get(up_k)
            if rk and conditional_states.get(rk, False) and close_p > val and close_c <= val:
                resets.append((f"{pair_name}:{rk}", "INACTIVE", None))
            down_k = f"pivot_down_{lvl}"
            rk = ALERT_KEYS.get(down_k)
            if rk and conditional_states.get(rk, False) and close_p < val and close_c >= val:
                resets.append((f"{pair_name}:{rk}", "INACTIVE", None))

    return resets

def get_pivot_alert_info(ctx: Dict[str, Any], level: str, is_buy: bool) -> Tuple[bool, Optional[str]]:
    cache_key = f"_pivot_cache_{level}_{'buy' if is_buy else 'sell'}"
    
    if cache_key not in ctx:
        ctx[cache_key] = _validate_pivot_cross(ctx, level, is_buy)
    
    return ctx[cache_key]

BUY_PIVOT_DEFS = [AlertRule(**create_pivot_alert(level, is_buy=True))
                  for level in PIVOT_LEVELS_BUY]

SELL_PIVOT_DEFS = [AlertRule(**create_pivot_alert(level, is_buy=False))
                   for level in PIVOT_LEVELS_SELL]

ALERT_DEFINITIONS: List[AlertRule] = [AlertRule(**d) for d in _ALERT_DEFINITIONS_RAW]
ALERT_DEFINITIONS.extend(BUY_PIVOT_DEFS)
ALERT_DEFINITIONS.extend(SELL_PIVOT_DEFS)

ALERT_DEFINITIONS_MAP = {d.key: d for d in ALERT_DEFINITIONS}

ALERT_KEYS: Dict[str, str] = dict(_REGISTRY_ALERT_KEYS)
_AlertKeyRaw = StrEnum("AlertKey", {k.upper(): k for k in ALERT_KEYS})  # type: ignore[misc]
AlertKey = cast(Any, _AlertKeyRaw)

logger.debug("Alert keys initialized: %s mappings", len(ALERT_KEYS))

BUY_ALERT_KEYS: Set[str] = set(_REGISTRY_BUY_ALERT_KEYS)
SELL_ALERT_KEYS: Set[str] = set(_REGISTRY_SELL_ALERT_KEYS)
ALERT_CONFIG_MAP: Dict[str, str] = dict(_REGISTRY_ALERT_CONFIG_MAP)
ALERT_CONFIG_PREFIX_MAP: Dict[str, str] = dict(_REGISTRY_ALERT_CONFIG_PREFIX_MAP)

def resolve_alert_config_path(alert_key: str) -> Optional[str]:
    """Resolve alert_key → config enable flag. Single registry used by Brain."""
    return _registry_resolve_config_path(alert_key)

async def _run_post_send_hooks(p: AlertPayload, sdb: RedisStateStore, logger_run: logging.Logger) -> None:
    """Post-delivery bookkeeping for one payload. Each step is isolated so a
    Redis/outcome error on one pair cannot skip the candle-processed marker
    (which would allow a duplicate Telegram alert next run) or abort the
    remaining pairs in the batch."""
    for label, hook in (("record_win_rate", p.record_win_rate),
                        ("record_win_rate_after_send", p.record_win_rate_after_send)):
        if hook:
            try:
                await hook()
            except Exception as e:
                logger_run.error(
                    f"[{p.pair_name}] Post-send {label} failed AFTER Telegram delivery: {e}"
                )
    if p.mark_candle_processed:
        try:
            await sdb.set_last_processed_candle_ts(p.pair_name, p.ts)
        except Exception as e:
            logger_run.error(f"[{p.pair_name}] Failed to mark candle processed: {e}")

async def _record_auto_positions(sdb: RedisStateStore, payloads: List[AlertPayload]) -> None:
    """Heat gate without Telegram taps: remember delivered TAKE alerts as open positions."""
    if not (cfg.ENABLE_PORTFOLIO_HEAT_GATE
            and cfg.PORTFOLIO_POSITION_SOURCE in ("alerts", "both")
            and payloads and not getattr(sdb, "degraded", False)):
        return
    await record_auto_positions(
        sdb, [(p.pair_name, p.direction, p.ts, p.verdict) for p in payloads],
        verdicts=cfg.PORTFOLIO_AUTO_VERDICTS,
        max_age_sec=float(cfg.PORTFOLIO_POSITION_MAX_AGE_MIN) * 60.0,
    )

async def coalesce_window_for(sdb: RedisStateStore, alert_keys: List[str]) -> int:
    """Coalesce window for a pair+direction bundle. Fixed unless adaptive windows
    are enabled, in which case it can only be LENGTHENED (never below the
    configured COALESCE_DEDUP_WINDOW_SEC) up to ADAPTIVE_DEDUP_MAX_SEC."""
    base = int(cfg.COALESCE_DEDUP_WINDOW_SEC)
    windows = await sdb.get_adaptive_dedup_windows()
    if not windows:
        return base
    adaptive = max((windows.get(k, 0) for k in alert_keys), default=0)
    return max(base, min(adaptive, int(cfg.ADAPTIVE_DEDUP_MAX_SEC)))

async def queue_failed_alert(sdb: RedisStateStore, pair_name: str, message: str, ts: int, dedup_keys: List[str], source: str, log: logging.Logger, state_changes: Optional[List[Any]] = None, outcomes: Optional[List[Dict[str, Any]]] = None) -> bool:
    """Park an alert whose Telegram send failed so the next run re-sends it.
    state_changes / outcomes are the side effects that normally follow a
    successful send; they are stored with the entry and applied on replay.
    Returns True when the alert is safely stored in the dead-letter queue."""
    if not getattr(cfg, "ENABLE_TELEGRAM_DLQ", True) or cfg.DRY_RUN_MODE:
        return False
    try:      
        ok = await sdb.dlq_push(
            pair_name, message, ts, dedup_keys=dedup_keys, source=source,
            state_changes=state_changes, outcomes=outcomes,
        )
    except Exception as e:
        log.error(f"[{pair_name}] Telegram DLQ push raised: {e}")
        ok = False
    if ok:
        DLQ_STATS["queued"] += 1
        log.warning(f"[{pair_name}] Telegram send failed — alert parked in DLQ for retry ({source})")
    else:
        DLQ_STATS["queue_failed"] += 1
        log.error(f"[{pair_name}] Telegram send failed AND DLQ push failed — alert lost ({source})")
    return ok

# Replay is a catch-up step in front of the main scan, so it gets a hard time
# budget: a slow Telegram must not eat the 480s run deadline.
DLQ_REPLAY_BUDGET_SEC = 60.0

async def replay_telegram_dlq(sdb: Optional[RedisStateStore], telegram_queue: TelegramQueue, log: logging.Logger) -> None:
    """Re-send parked alerts. Stale and abandoned entries are dropped (their dedup
    claims have long expired, so nothing needs releasing). Stops at the first
    failed send (Telegram down) or when the time budget is spent.

    Delivery and its side effects are tracked separately in the entry:
      delivered=True   the message reached Telegram; it is never sent again.
      outcomes_done    how many owed outcome rows are already recorded.
      state_done       the owed state changes are already applied.
    The entry is deleted only when every side effect has succeeded, so a Redis
    failure after delivery is retried on the next run instead of being lost."""
    if not getattr(cfg, "ENABLE_TELEGRAM_DLQ", True) or cfg.DRY_RUN_MODE:
        return
    if sdb is None or sdb.degraded:
        return
    entries = await sdb.dlq_list(limit=int(cfg.TELEGRAM_DLQ_MAX_ITEMS_PER_RUN))
    if not entries:
        return
    started = time.monotonic()
    now = int(time.time())
    max_age = int(cfg.TELEGRAM_DLQ_MAX_AGE_SEC)
    max_attempts = int(cfg.TELEGRAM_DLQ_MAX_ATTEMPTS)
    prefix = escape_markdown_v2("⏳ Delayed alert — first send failed\n")

    for key, entry in entries:
        pair = str(entry.get("pair", ""))
        attempts = int(entry.get("attempts") or 0)
        age = now - int(entry.get("ts") or 0)
        delivered = bool(entry.get("delivered"))

        # Terminal repair records require explicit reconciliation.
        # Never automatically resend or repeat their side effects.
        if entry.get("status") == "NEEDS_REPAIR":
            DLQ_STATS["needs_repair"] = (
                DLQ_STATS.get("needs_repair", 0) + 1
            )
            continue

        if not delivered:
            if age > max_age:
                await sdb.dlq_delete(key)
                DLQ_STATS["expired"] += 1
                log.warning(f"[{pair}] DLQ alert expired (candle {age}s old) — dropped")
                continue
            if time.monotonic() - started > DLQ_REPLAY_BUDGET_SEC:
                log.warning(
                    f"DLQ replay time budget ({DLQ_REPLAY_BUDGET_SEC:.0f}s) spent — "
                    f"remaining entries wait for the next run"
                )
                break
            if not await telegram_queue.send(prefix + str(entry["message"])):
                DLQ_STATS["replayed_failed"] += 1
                if attempts + 1 >= max_attempts:
                    await sdb.dlq_delete(key)
                    DLQ_STATS["abandoned"] += 1
                    log.error(f"[{pair}] DLQ alert abandoned after {attempts + 1} failed attempts")
                else:
                    await sdb.dlq_set_attempts(key, entry, attempts + 1)
                break   # Telegram is down: do not hammer it with the rest
            # Telegram accepted the message. Persist delivery status before
            # attempting any outcome or state side effects.
            entry = dict(
                entry,
                delivered=True,
                attempts=attempts + 1,
            )

            if not await sdb.dlq_save_entry(key, entry):
                DLQ_STATS["marker_write_failed"] = (
                    DLQ_STATS.get("marker_write_failed", 0) + 1
                )

                log.critical(
                    "[%s] Telegram accepted DLQ message, but "
                    "the delivered marker could not be persisted. "
                    "Stopping replay to avoid further inconsistent "
                    "side effects; duplicate delivery remains possible.",
                    pair,
                )

                # Do not execute outcome/state side effects using an
                # entry whose delivered status was not persisted.
                # Stop processing further entries in this replay pass.
                break

        all_ok = True
        outcomes = list(entry.get("outcomes") or [])
        done = int(entry.get("outcomes_done") or 0)
        for i in range(done, len(outcomes)):
            try:
                recorded = await sdb.record_pending_outcome(**outcomes[i])
            except Exception as e:
                log.error(f"[{pair}] DLQ replay: outcome record failed: {e}")
                recorded = False
            if recorded is False:
                all_ok = False
                break
            done = i + 1
        _sc = [tuple(c) for c in (entry.get("state_changes") or [])]
        state_done = bool(entry.get("state_done"))
        if all_ok and _sc and not state_done:
            try:
                state_done = bool(await sdb.atomic_batch_update(_sc))
            except Exception as e:
                log.error(f"[{pair}] DLQ replay: state update raised: {e}")
                state_done = False
            all_ok = state_done

        if all_ok:
            await sdb.dlq_delete(key)
            DLQ_STATS["replayed_ok"] += 1
            log.info(f"[{pair}] DLQ alert delivered on retry (attempt {attempts + 1})")
            continue

        # Delivered, but a side effect failed: keep the entry (marked delivered)
        # and resume only the unfinished side effects next run, up to a limit.
        side_tries = int(entry.get("side_tries") or 0) + 1
        if side_tries >= max_attempts:
            repair_entry = dict(entry, outcomes_done=done, state_done=state_done, side_tries=side_tries, status="NEEDS_REPAIR", repair_reason="side_effect_retry_limit")
            saved = await sdb.dlq_save_entry(key, repair_entry)
            if saved:
                DLQ_STATS["needs_repair"] = DLQ_STATS.get("needs_repair", 0) + 1
                log.critical("[%s] DLQ side effects remain incomplete after %s attempts. Entry retained for repair: %s", pair, side_tries, key)
                continue
            # If we cannot persist the terminal repair marker, stop the pass:
            # every subsequent entry would be processed against a store that
            # just failed a write.
            DLQ_STATS["repair_marker_write_failed"] = DLQ_STATS.get("repair_marker_write_failed", 0) + 1
            log.critical("[%s] DLQ side effects remain incomplete and NEEDS_REPAIR could not be persisted: %s — stopping replay pass", pair, key)
            break

        saved = await sdb.dlq_save_entry(key, dict(entry, outcomes_done=done, state_done=state_done, side_tries=side_tries))
        if not saved:
            log.critical("[%s] Failed to persist DLQ side-effect progress for %s; the next replay may repeat work.", pair, key)
            break
        DLQ_STATS["replayed_failed"] += 1
        log.warning(
            f"[{pair}] DLQ alert delivered; side effects incomplete — will resume next run "
            f"({side_tries}/{max_attempts})"
        )

def _buttons_on(queue: Any) -> bool:
    """Took/Skip buttons only when switched on AND the sender supports markup."""
    return (getattr(cfg, "ENABLE_TAKE_SKIP_BUTTONS", False) is True

            and callable(getattr(queue, "send_with_markup", None)))

async def send_trade_close_notices(sdb: RedisStateStore, telegram_queue: TelegramQueue, logger_run: logging.Logger) -> int:
    """One Telegram message for every trade that touched its target or stop since
    the last run. Only Recorded trades are announced; Shadowed ones are included
    solely when TRADE_CLOSE_NOTICE_SHADOW is True (see RedisStateStore._publish_close_events).
    Returns the number of trades announced."""
    events = list(getattr(sdb, "trade_close_events", None) or [])
    if not events or not getattr(cfg, "ENABLE_TRADE_CLOSE_NOTICE", True):
        return 0

    # ── All-time close summary (from Redis stats, beginning of data collection) ──
    label = {
        "target": "Target Done",
        "stop": "Stop Loss Hit",
        "both": "Target and Stop both touched in one candle",
        "horizon": f"{cfg.OUTCOME_LOOKAHEAD_CANDLES * 15 / 60:g}h window ended, no target or stop",
    }
    icon = {"target": "✅", "stop": "🛑", "both": "⚠️", "horizon": "⏱"}
    events.sort(key=lambda e: (e["reason"] == "horizon", e["source"] != "Recorded", e["pair"], e["entry_ts"]))

    # A pair/candle can hold a Recorded row (alert A passed) and a Shadowed row
    # (alert B on the same candle was filtered). Same entry candle, same bracket,
    # so they close together: announce the trade once, as Recorded.
    # Key only on (pair, entry_ts) so minor direction/ts representation differences
    # cannot leak a second line for the same candle.
    _recorded = {(e["pair"], e["entry_ts"]) for e in events if e["source"] == "Recorded"}
    events = [
        e for e in events
        if e["source"] == "Recorded" or (e["pair"], e["entry_ts"]) not in _recorded
    ]

    lines = ["🎯 Trade updates"]
    for e in events[:30]:
        side = "BUY" if e["direction"] == "buy" else "SELL"
        src_txt = f"{e['source']} · Elliott" if e.get("elliott") else str(e["source"])
        if e["reason"] == "horizon":
            _pct = e.get("pct")
            _pct_txt = f", {_pct:+.2f}% at close" if isinstance(_pct, (int, float)) else ""
            _hicon = "✅" if e.get("win") is True else "⛔" if e.get("win") is False else icon["horizon"]
            lines.append(
                f"{_hicon} {e['pair']} ({src_txt}) {label['horizon']} — {side} from "
                f"{format_ist_time(int(e['entry_ts']), '%H:%M')} candle{_pct_txt}"
            )
            continue
        hit = e.get("hit_ts")
        when = (
            f"{format_ist_time(int(hit), '%H:%M')}–{format_ist_time(int(hit) + 900, '%H:%M')} candle"
            if hit else "latest candle"
        )
        lines.append(
            f"{icon.get(e['reason'], '•')} {e['pair']} ({src_txt}) "
            f"{label.get(e['reason'], 'Closed')} — {side} from "
            f"{format_ist_time(int(e['entry_ts']), '%H:%M')} candle, hit in {when}"
        )
    if len(events) > 30:
        lines.append(f"… and {len(events) - 30} more")
    text = "\n".join(lines)
    if cfg.DRY_RUN_MODE:
        logger_run.info(f"[DRY RUN] Would send trade updates:\n{text}")
        sdb.trade_close_events.clear()
        return len(events)
    message = escape_markdown_v2(text)
    try:
        ok = await telegram_queue.send(message)
    except Exception as e:
        logger_run.error(f"Trade-update notice failed to send: {e}")
        ok = False
    if ok:
        sdb.trade_close_events.clear()
        return len(events)
    # Not delivered. These closes are already resolved in Redis, so nothing will
    # ever re-create them: park the notice in the DLQ (re-sent next run) and keep
    # the in-memory events until it is safely stored.
    logger_run.error("Trade-update notice was not delivered (Telegram send failed)")
    if await queue_failed_alert(
        sdb, "TRADE_CLOSE", message, int(time.time()), [], "trade_close", logger_run,
    ):
        sdb.trade_close_events.clear()
    return 0

async def send_open_trades_notice(
    sdb: RedisStateStore,
    telegram_queue: TelegramQueue,
    bias_context: Optional[BiasContext],
    logger_run: logging.Logger,
    candle_ts: Optional[int] = None,
) -> int:
    """Send a notice of all open recorded trades if no other alerts fired.
    The caller decides "no other alerts"; this only builds and sends.
    candle_ts is the open time of the 15m candle this run alerts on (footer time,
    same as every other alert); None falls back to the last closed candle.
    Returns the number of trades announced."""
    if not getattr(cfg, "ENABLE_OPEN_TRADES_NOTICE", True):
        return 0
    if not getattr(cfg, "ENABLE_WIN_RATE_FILTER", True):
        return 0

    trades = await sdb.get_all_open_recorded_trades()
    if not trades:
        return 0

    # Sort: dominant bias side first (down > up -> SELL first, otherwise BUY first),
    # then first recorded, first served (entry_ts ascending) inside each side.
    dominant_sell = (
        bias_context is not None and bias_context.down_pct > bias_context.up_pct
    )

    def _is_sell(t: Dict[str, Any]) -> bool:
        return t["direction"] in ("sell", "short")

    def sort_key(t: Dict[str, Any]) -> Tuple[int, int]:
        first_side_is_sell = dominant_sell
        return (0 if _is_sell(t) == first_side_is_sell else 1, t["entry_ts"])

    trades.sort(key=sort_key)

    # One line per pair: keep the first-recorded open trade of each pair.
    _seen_pairs: set = set()
    enriched_trades = []
    for t in trades:
        if t["pair"] in _seen_pairs:
            continue
        _seen_pairs.add(t["pair"])
        enriched_trades.append(t)

    # Cap AFTER sorting, so the trades shown are the bias-first /
    # first-recorded-first-served ones, not whichever SCAN returned first.
    max_trades = int(getattr(cfg, "OPEN_TRADES_NOTICE_MAX", 5))
    if max_trades > 0 and len(enriched_trades) > max_trades:
        enriched_trades = enriched_trades[:max_trades]

    # Build message
    lines = ["🎯 Open(Recorded)Trades"]
    for t in enriched_trades:
        side = "SELL" if _is_sell(t) else "BUY"
        icon = "🔴" if side == "SELL" else "🟢"

        price = t["entry_price"]
        if price >= 1000:
            price_str = f"${price:.0f}"
        elif price >= 1:
            price_str = f"${price:.2f}"
        else:
            price_str = f"${price:.4f}"

        # Same confluence suffix as the live alerts: " - (22.5/29) 78%".
        # Rows without a stored total show no suffix rather than "(0)".
        _tot = t.get("confluence_total") or 0.0
        score_str = _fmt_score(t.get("confluence_score"), _tot) if _tot > 0 else ""
        src_str = " · Elliott" if is_elliott_key(str(t["alert_key"])) else ""
        lines.append(f"{icon} {t['pair']} — {side} | {price_str}{score_str}")
        lines.append(f"Trade open since {format_ist_time(t['entry_ts'], '%H:%M')} IST{src_str}")
        lines.append(DIVIDER)

    # Bias footer
    if cfg.ENABLE_BIAS_HEADER and bias_context is not None:
        lines.append(_format_bias_header(bias_context))

    # Date/Time footer: candle open time, like every other alert
    footer_ts = int(candle_ts) if candle_ts else (int(time.time()) // 900) * 900 - 900
    date_str = format_ist_time(footer_ts, "%d-%m-%Y")
    time_str = format_ist_time(footer_ts, "%H:%M IST")
    lines.append(f"📆  {date_str}                        ⏰ {time_str}")

    text = "\n".join(lines)

    if cfg.DRY_RUN_MODE:
        logger_run.info(f"[DRY RUN] Would send open trades notice:\n{text}")
        return len(enriched_trades)

    message = escape_markdown_v2(text)
    try:
        ok = await telegram_queue.send(message)
    except Exception as e:
        logger_run.error(f"Open trades notice failed to send: {e}")
        ok = False

    if ok:
        return len(enriched_trades)

    logger_run.error("Open trades notice was not delivered (Telegram send failed)")
    return 0

_SHADOW_REASON_TEXT = {
    "win_rate_filter": "win-rate filter",
    "verdict_firewall": "verdict firewall",
    "run_cap": "run cap",
    "global_budget": "alert budget",
    "playbook_veto": "playbook veto",
    "hypothesis_veto": "hypothesis veto",
    "brain_disabled": "alert disabled by Brain",
    "trendline_shadow": "trendline (shadow mode)",
    "early_reversal": "early reversal (shadow mode)",
    "exhaustion_veto": "late-trend exhaustion",
    "divergence_pullback_veto": "divergence-led pullback",
    "reversal_no_divergence": "reversal without confirming divergence",
    "divergence_reversal_off": "divergence-flagged reversal (switched off)",
    "divergence_trigger_off": "divergence-flagged pullback trigger (switched off)",
    "pbt_confirm_gate": "pullback trigger broke, legacy gate refused",
    "pbt_confirm_wick": "pullback trigger broke, wick/reversal test failed",
    "pb_first_wait": "reversal on its own candle (pullback-first: waits for the break)",
    "hidden_div_shadow": "hidden divergence alert (shadow, not delivered)",
    "hidden_div_gate": "hidden divergence trigger broke, legacy gate refused",
    "hidden_div_wick": "hidden divergence trigger broke, wick/reversal test failed",
    "confluence_gate": "confluence gate",
}

async def send_shadow_alert_notice(
    sdb: RedisStateStore,
    telegram_queue: TelegramQueue,
    bias_context: Optional[BiasContext],
    logger_run: logging.Logger,
    candle_ts: Optional[int] = None,
) -> int:
    """One informational Telegram message listing the alerts that were shadow-tracked
    (not sent as trade alerts) in this run. Never changes what is sent or recorded.
    Returns the number of alerts listed. A failed send is not retried: the shadow
    trades themselves are already stored, this message only lets you see them."""
    events = list(getattr(sdb, "shadow_notice_events", None) or [])
    if hasattr(sdb, "shadow_notice_events"):
        sdb.shadow_notice_events.clear()
    if not events or not getattr(cfg, "ENABLE_SHADOW_ALERT_NOTICE", False):
        return 0

    # One line per (pair, alert key, candle).
    _seen: set = set()
    uniq: List[Dict[str, Any]] = []
    for e in events:
        k = (e["pair"], e["alert_key"], e["entry_ts"])
        if k in _seen:
            continue
        _seen.add(k)
        uniq.append(e)

    dominant_sell = bias_context is not None and bias_context.down_pct > bias_context.up_pct

    def _is_sell(e: Dict[str, Any]) -> bool:
        return e["direction"] in ("sell", "short")

    def _ratio(e: Dict[str, Any]) -> float:
        tot = e.get("total") or 0.0
        sc = e.get("score")
        return float(sc) / float(tot) if sc is not None and tot > 0 else -1.0

    # Dominant bias side first, then strongest confluence first.
    uniq.sort(key=lambda e: (0 if _is_sell(e) == dominant_sell else 1, -_ratio(e), e["pair"]))

    max_rows = int(getattr(cfg, "SHADOW_ALERT_NOTICE_MAX", 10))
    shown = uniq[:max_rows] if max_rows > 0 else uniq
    lines = ["👁 Shadowed alerts (not sent as trade alerts)"]
    for e in shown:
        side = "SELL" if _is_sell(e) else "BUY"
        icon = "🔴" if side == "SELL" else "🟢"
        price = e["entry_price"]
        if price >= 1000:
            price_str = f"${price:.0f}"
        elif price >= 1:
            price_str = f"${price:.2f}"
        else:
            price_str = f"${price:.4f}"
        _tot = e.get("total") or 0.0
        score_str = _fmt_score(e.get("score"), _tot) if _tot > 0 else ""
        raw = str(e.get("reason") or "")
        why = _SHADOW_REASON_TEXT.get(raw) or raw.replace("rejected:", "rejected - ").replace("_", " ") or "shadow-tracked"
        src_str = " · Elliott" if is_elliott_key(str(e["alert_key"])) else ""
        lines.append(f"{icon} {e['pair']} — {side} | {price_str}{score_str}")
        lines.append(f"Why: {why}{src_str} · {format_ist_time(int(e['entry_ts']), '%H:%M')} IST candle")
        lines.append(DIVIDER)
    if len(uniq) > len(shown):
        lines.append(f"… and {len(uniq) - len(shown)} more")

    footer_ts = int(candle_ts) if candle_ts else (int(time.time()) // 900) * 900 - 900
    lines.append(f"📆  {format_ist_time(footer_ts, '%d-%m-%Y')}                        ⏰ {format_ist_time(footer_ts, '%H:%M IST')}")

    text = "\n".join(lines)
    if cfg.DRY_RUN_MODE:
        logger_run.info(f"[DRY RUN] Would send shadowed alerts notice:\n{text}")
        return len(shown)
    try:
        ok = await telegram_queue.send(escape_markdown_v2(text))
    except Exception as exc:
        logger_run.error(f"Shadowed alerts notice failed to send: {exc}")
        return 0
    if not ok:
        logger_run.error("Shadowed alerts notice was not delivered (Telegram send failed)")
        return 0
    return len(shown)

class _MergeMessage:
    """One sent combined Telegram message that later same-candle signals may be
    merged into. `blocks` are the pair blocks exactly as sent; `suffix` is the
    bias + date/time footer; together they rebuild the full text for an edit."""
    __slots__ = ("message_id", "blocks", "suffix", "markup", "lock", "keys", "dirs", "dominant_sell")
    def __init__(self, message_id: int, blocks: List[str], suffix: str, markup: Optional[Dict[str, Any]],
                 keys: Optional[List[Optional[Tuple[str, str, int]]]] = None,
                 dirs: Optional[List[Optional[str]]] = None, dominant_sell: bool = False):
        self.message_id = message_id
        self.blocks = blocks
        self.suffix = suffix
        self.markup = markup
        self.lock = asyncio.Lock()
        # Parallel to `blocks`: the (pair, direction, ts) of each block (None for a block that
        # holds several pairs) and its direction. Positions move when a block is inserted, so a
        # block is always found through `keys`, never through a stored index.
        self.keys = keys if keys is not None else [None] * len(blocks)
        self.dirs = dirs if dirs is not None else [None] * len(blocks)
        self.dominant_sell = dominant_sell

class _MergeSlot:
    __slots__ = ("msg", "key", "names")
    def __init__(self, msg: _MergeMessage, key: Tuple[str, str, int], names: List[str]):
        self.msg = msg
        self.key = key
        self.names = names

_MERGE_SLOTS: Dict[Tuple[str, str, int], _MergeSlot] = {}
# Every message this run has sent that later same-candle stage alerts may be appended to (see send_stage_message).
_MERGE_HOSTS: List[_MergeMessage] = []

def _merge_enabled() -> bool:
    return getattr(cfg, "ALERT_MERGE_SAME_CANDLE", False) is True

async def merge_into_confluence(tg: Any, pair: str, direction: str, ts: int, names: List[str]) -> bool:
    """Show later same-candle signals (Elliott) on the setup line of
    the confluence message already sent for the same pair, direction and candle,
    by editing that message. Display only: the caller still does all of its own
    claims, caps, one-trade verdicts and recording, and treats True as "delivered".

    Returns False (caller sends its own message as before) when the switch is
    off, no confluence message exists for this pair/side/candle, the edited text
    would exceed Telegram's limit, or the edit fails for any reason. Never raises."""
    try:
        if not _merge_enabled() or not names:
            return False
        slot = _MERGE_SLOTS.get((pair, direction, int(ts)))
        if slot is None or not callable(getattr(tg, "edit_message_text", None)):
            return False
        msg = slot.msg
        async with msg.lock:
            new_names = list(slot.names)
            for n in names:
                if n and n not in new_names:
                    new_names.append(n)
            if new_names == slot.names:
                return True
            old_line = escape_markdown_v2(_setup_line_from_names(slot.names))
            new_line = escape_markdown_v2(_setup_line_from_names(new_names))
            try:
                _pos = msg.keys.index(slot.key)
            except ValueError:
                return False
            lines = msg.blocks[_pos].split("\n")
            try:
                at = lines.index(old_line)
            except ValueError:
                return False
            lines[at] = new_line
            new_block = "\n".join(lines)
            blocks = list(msg.blocks)
            blocks[_pos] = new_block
            text = "\n".join(blocks) + msg.suffix
            if len(text) > 4096:
                return False
            if not await tg.edit_message_text(msg.message_id, text, msg.markup):
                return False
            msg.blocks[_pos] = new_block
            slot.names = new_names
            return True
    except asyncio.CancelledError:
        raise
    except Exception as e:
        logger.warning(f"merge_into_confluence failed for {pair}: {e}")
        return False

def _dominant_sell(bias_context: Optional[BiasContext]) -> bool:
    """True when the market bias is mostly SELL: SELL blocks then lead a message, otherwise BUY blocks do."""
    return bias_context is not None and bias_context.down_pct > bias_context.up_pct

async def append_to_pair_block(tg: Any, pair: str, ts: int, text: str) -> bool:
    """One alert per pair per candle (ALERT_MERGE_SAME_CANDLE): add `text` (already MarkdownV2
    escaped) to the block this pair already has in a message sent this run for candle `ts`, by
    editing that message. Works for either direction. Returns False when the switch is off, the
    pair has no block yet, the message would exceed Telegram's limit or the edit fails; the
    caller then sends as usual. Never raises."""
    if not _merge_enabled() or not text or not callable(getattr(tg, "edit_message_text", None)):
        return False
    try:
        stamp = escape_markdown_v2(format_ist_time(int(ts), "%H:%M IST"))
        token = re.compile(rf"(?<![A-Z0-9]){re.escape(escape_markdown_v2(pair))}(?![A-Z0-9])")
        for host in _MERGE_HOSTS:
            if stamp not in host.suffix:
                continue
            async with host.lock:
                for pos, block in enumerate(host.blocks):
                    body, sep, tail = block.rpartition("\n" + DIVIDER)
                    if not sep:
                        continue
                    key = host.keys[pos]
                    parts = body.split("\n\n")
                    if key is not None:
                        if key[0] != pair or key[2] != int(ts):
                            continue
                        at = len(parts) - 1
                    else:
                        # A stage block may hold several pairs: find this pair's heading.
                        at = next((n for n, part in enumerate(parts)
                                   if token.search("\n".join(part.split("\n")[:2]))), -1)
                        if at < 0:
                            continue
                    parts[at] += "\n" + text
                    blocks = list(host.blocks)
                    blocks[pos] = "\n\n".join(parts) + sep + tail
                    full = "\n".join(blocks) + host.suffix
                    if len(full) > 4096 or not await tg.edit_message_text(host.message_id, full, host.markup):
                        return False
                    host.blocks[pos] = blocks[pos]
                    return True
    except asyncio.CancelledError:
        raise
    except Exception as e:
        logger.warning(f"append_to_pair_block failed for {pair}: {e}")
    return False

async def send_stage_message(tg: Any, message: str, direction: Optional[str], bias_context: Optional[BiasContext]) -> bool:
    """Send a message built by the Elliott stage, as ONE message with the alerts
    already sent for the same candle (ALERT_MERGE_SAME_CANDLE). The stage message is cut into
    its pair block(s) (everything up to the last divider line) and its footer (bias bar and date
    line). When a message sent earlier in this run has the same footer, has no Took/Skip buttons
    and still fits Telegram's limit, the block is inserted into it by editing it: dominant-bias
    side first, otherwise after the blocks already there. Otherwise the stage message is sent
    as before and becomes the message later stage alerts are appended to.

    Display only. Returns True when the alert was delivered (appended or sent), False when it was
    not, exactly like TelegramQueue.send(); a failed edit falls back to a normal send, so an
    alert can never be lost here. Switch off with ALERT_MERGE_SAME_CANDLE=false (plain send)."""
    if (not _merge_enabled() or not callable(getattr(tg, "send_returning_id", None))
            or not callable(getattr(tg, "edit_message_text", None))):
        return bool(await tg.send(message))
    cut = message.rfind(DIVIDER)
    if cut < 0:
        return bool(await tg.send(message))
    block = message[:cut + len(DIVIDER)]
    suffix = message[cut + len(DIVIDER):]
    dominant = "sell" if _dominant_sell(bias_context) else "buy"
    for host in _MERGE_HOSTS:
        if host.markup is not None or host.suffix != suffix:
            continue
        try:
            async with host.lock:
                if direction == dominant:
                    _same = [i for i, d in enumerate(host.dirs) if d == dominant]
                    pos = _same[-1] + 1 if _same else 0
                else:
                    pos = len(host.blocks)
                blocks = list(host.blocks)
                blocks.insert(pos, block)
                text = "\n".join(blocks) + host.suffix
                if len(text) > 4096:
                    continue
                if not await tg.edit_message_text(host.message_id, text, None):
                    continue
                host.blocks.insert(pos, block)
                host.keys.insert(pos, None)
                host.dirs.insert(pos, direction)
                logger.info(f"Stage alert added to the message already sent for this candle (now {len(host.blocks)} block(s))")
                return True
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.warning(f"send_stage_message: append failed, sending separately: {e}")
    _mid = await tg.send_returning_id(message)
    if _mid is None:
        return False
    if _mid:
        _MERGE_HOSTS.append(_MergeMessage(int(_mid), [block], suffix, None, [None], [direction], dominant == "sell"))
    return True

async def dispatch_combined_alerts(payloads: List[AlertPayload], telegram_queue: TelegramQueue, bias_context: Optional[BiasContext], sdb: RedisStateStore, alerts_sent_ref: List[int], alerts_sent_lock: asyncio.Lock, max_alerts_per_run: int, logger_run: logging.Logger) -> int:
    """Assemble payloads into one (or split) combined message(s), send, and
    handle fallback to individual messages on failure."""
    if not payloads:
        return 0

    TELEGRAM_LIMIT = 4096

    # ── Order: sell first if dominant bias is sell, else buy first ─
    dominant_sell = (
        bias_context is not None and bias_context.down_pct > bias_context.up_pct
    )
    buys = [p for p in payloads if p.direction == "buy"]
    sells = [p for p in payloads if p.direction == "sell"]
    def _conf_pct(p: AlertPayload) -> float:
        # Totals differ per pair (27 vs 29 ...), so rank by score/total, not raw score
        if p.score is not None and p.total:
            return p.score / p.total
        return p.score or 0.0

    buys.sort(key=_conf_pct, reverse=True)
    sells.sort(key=_conf_pct, reverse=True)

    ordered = (sells + buys) if dominant_sell else (buys + sells)

    # ── Delivery firewall (restrict-only): verdict groups the learner has armed are not sent ──
    _fw_held = [p for p in ordered if p.firewall_drop]
    if _fw_held:
        _fw_ids = {id(p) for p in _fw_held}
        ordered = [p for p in ordered if id(p) not in _fw_ids]
        # Releases are independent deletes: send them together (one round trip, not one per key).
        await asyncio.gather(*(sdb.release_recent_alert(p.pair_name, dk) for p in _fw_held for dk in p.dedup_keys))
        for p in _fw_held:
            if p.record_shadow is not None:
                try:
                    await p.record_shadow("verdict_firewall")
                except Exception as e:
                    logger_run.debug(f"verdict_firewall shadow record failed for {p.pair_name}: {e}")
        logger_run.info(
            f"Firewall: held back {len(_fw_held)} ({', '.join(p.pair_name for p in _fw_held[:10])}), sending {len(ordered)}"
        )
        if not ordered:
            return 0

    # ── Per-run selectivity cap (restrict-only; off while both limits are 0) ──
    _cap_total = int(getattr(cfg, "ALERT_MAX_PAIRS_PER_RUN", 0))
    _cap_dir = int(getattr(cfg, "ALERT_MAX_PER_DIRECTION", 0))
    if ordered and (_cap_total > 0 or _cap_dir > 0):
        _kept: List[AlertPayload] = []
        _per_dir: Dict[str, int] = {"buy": 0, "sell": 0}
        # Strongest confluence first. Confluence margin has not predicted outcome
        # yet, so this order is a placeholder until some family validates.
        for p in sorted(ordered, key=lambda x: -_conf_pct(x)):
            if _cap_total > 0 and len(_kept) >= _cap_total:
                break
            if _cap_dir > 0 and _per_dir[p.direction] >= _cap_dir:
                continue
            _kept.append(p)
            _per_dir[p.direction] += 1
        _kept_ids = {id(p) for p in _kept}
        _capped = [p for p in ordered if id(p) not in _kept_ids]
        ordered = [p for p in ordered if id(p) in _kept_ids]
        await asyncio.gather(*(sdb.release_recent_alert(p.pair_name, dk) for p in _capped for dk in p.dedup_keys))
        for p in _capped:
            if p.record_shadow is not None:
                try:
                    await p.record_shadow("run_cap")
                except Exception as e:
                    logger_run.debug(f"run_cap shadow record failed for {p.pair_name}: {e}")
        if _capped:
            logger_run.info(
                f"Run cap: sent {len(ordered)}, held back {len(_capped)}: "
                f"{', '.join(p.pair_name for p in _capped[:10])}"
            )

    # ── Global budget enforcement ──
    total_budget = sum(p.budget_count for p in ordered)
    dropped_pairs: List[str] = []
    dropped_payloads: List[AlertPayload] = []
    async with alerts_sent_lock:
        if alerts_sent_ref[0] + total_budget > max_alerts_per_run:
            allowed = max_alerts_per_run - alerts_sent_ref[0]
            # Truncate ordered list greedily by budget_count
            kept, running = [], 0
            for p in ordered:
                if running + p.budget_count <= allowed:
                    kept.append(p)
                    running += p.budget_count
                else:
                    dropped_pairs.append(p.pair_name)
                    dropped_payloads.append(p)

            # Release dedup claims for dropped payloads (independent deletes, sent together)
            if dropped_payloads:
                await asyncio.gather(*(
                    sdb.release_recent_alert(p.pair_name, dk) for p in dropped_payloads for dk in p.dedup_keys
                ))
            ordered = kept
            logger_run.warning(
                f"Combined dispatch truncated to fit global limit "
                f"({sum(p.budget_count for p in ordered)}/{max_alerts_per_run})"
            )

    # Same as the firewall and the run cap: leave a shadow record for every payload the budget cut.
    for p in dropped_payloads:
        if p.record_shadow is not None:
            try:
                await p.record_shadow("global_budget")
            except Exception as e:
                logger_run.debug(f"global_budget shadow record failed for {p.pair_name}: {e}")

    if dropped_pairs:
        try:
            await telegram_queue.send(escape_markdown_v2(
                f"⚠️ Alert limit reached ({max_alerts_per_run}/run): "
                f"{len(dropped_pairs)} pair alert(s) NOT sent: {', '.join(dropped_pairs[:10])}"
            ))
        except Exception as e:
            logger_run.warning(f"Could not send truncation notice: {e}")

    if not ordered:
        return 0

     # ── Assemble atomic pair blocks ──
    bias_footer = ""
    if cfg.ENABLE_BIAS_HEADER and bias_context is not None:
        bias_footer = f"\n{_format_bias_header(bias_context)}"

    candle_ts = ordered[0].ts
    date_str = format_ist_time(candle_ts, '%d-%m-%Y')
    time_str = format_ist_time(candle_ts, '%H:%M IST')
    spacing = " " * 24
    datetime_footer = (
        f"📆  {escape_markdown_v2(date_str)}{spacing}⏰ {escape_markdown_v2(time_str)}"
    )

    # Pairs on the same underlying (e.g. PAXGUSD / XAUTUSD) are one trade:
    # flag every later same-direction member so it is not counted twice.
    for _grp in (getattr(cfg, "ALERT_CORRELATED_PAIRS", None) or []):
        _seen: List[str] = []
        _dir_seen: Dict[str, str] = {}
        for p in ordered:
            if p.pair_name in _grp:
                prev = _dir_seen.get(p.direction)
                if prev:
                    p.msg_body += "\n" + escape_markdown_v2(
                        f"🔗 Same underlying as {prev} — count as one trade"
                    )
                else:
                    _dir_seen[p.direction] = p.pair_name
                _seen.append(p.pair_name)

    # Crypto majors move together: several same-direction TAKEs on one candle
    # are one correlated bet, not N independent ones. Flag it on the first.
    _basket_min = int(getattr(cfg, "ALERT_BASKET_NOTE_MIN", 3))
    for _d in ("buy", "sell"):
        _takes = [p for p in ordered if p.direction == _d and p.verdict == "TAKE"]
        if len(_takes) >= _basket_min:
            _side = "BUY" if _d == "buy" else "SELL"
            _takes[0].msg_body += "\n" + escape_markdown_v2(
                f"🧺 {len(_takes)} {_side} TAKEs this candle move together — "
                f"size them as ONE basket, not {len(_takes)} full trades"
            )

    # Build atomic blocks so we never split inside a pair
    pair_blocks: List[Tuple[str, AlertPayload]] = []
    for p in ordered:
        block = p.msg_body + "\n" + DIVIDER
        pair_blocks.append((block, p))

    messages: List[str] = []
    message_payloads: List[List[AlertPayload]] = []  # parallel: which payloads are in each message
    message_blocks: List[List[str]] = []             # parallel: the pair blocks in each message (merge target)
    current_parts: List[str] = []
    current_payloads: List[AlertPayload] = []
    current_len = 0
    footer_len = len(bias_footer) + 1 + len(datetime_footer) + 1

    for block, p in pair_blocks:
        join_cost = 1 if current_parts else 0
        if current_parts and (current_len + join_cost + len(block) + footer_len > TELEGRAM_LIMIT):
            messages.append("\n".join(current_parts))
            message_payloads.append(current_payloads)
            message_blocks.append(current_parts)
            current_parts = [block]
            current_len = len(block)
            current_payloads = [p]
        else:
            current_parts.append(block)
            current_len += join_cost + len(block)
            current_payloads.append(p)
    if current_parts:
        messages.append("\n".join(current_parts))
        message_payloads.append(current_payloads)
        message_blocks.append(current_parts)

    for i in range(len(messages)):
        messages[i] = messages[i] + bias_footer + "\n" + datetime_footer

    # ── Attempt combined send ──
    combined_success = True
    sent_payloads: List[AlertPayload] = []
    all_changes: List[StateChange] = []

    _merge_on = (_merge_enabled()
                 and callable(getattr(telegram_queue, "send_returning_id", None))
                 and callable(getattr(telegram_queue, "edit_message_text", None)))
    for msg, msg_payloads, msg_blocks in zip(messages, message_payloads, message_blocks):
        _kb = (build_keyboard([(p.pair_name, p.direction, p.ts) for p in msg_payloads],
                              int(getattr(cfg, "TAKE_SKIP_MAX_ROWS", 8)))
               if _buttons_on(telegram_queue) else None)
        _mid: Optional[int] = None
        if _kb is not None:
            _mid = await telegram_queue.send_with_markup(msg, _kb)
            _sent = _mid is not None
        elif _merge_on:
            _mid = await telegram_queue.send_returning_id(msg)
            _sent = _mid is not None
        else:
            _sent = bool(await telegram_queue.send(msg))
        if _sent:
            if _merge_on and _mid:
                _mm = _MergeMessage(
                    _mid, msg_blocks, bias_footer + "\n" + datetime_footer, _kb,
                    [(_p.pair_name, _p.direction, int(_p.ts)) for _p in msg_payloads],
                    [_p.direction for _p in msg_payloads], dominant_sell)
                for _p in msg_payloads:
                    if _p.setup_names:
                        _k = (_p.pair_name, _p.direction, int(_p.ts))
                        _MERGE_SLOTS[_k] = _MergeSlot(_mm, _k, list(_p.setup_names))
                _MERGE_HOSTS.append(_mm)
            sent_payloads.extend(msg_payloads)
            for p in msg_payloads:
                all_changes.extend(p.state_changes)
        else:
            combined_success = False
            break

    if sent_payloads:
        if all_changes and not await sdb.atomic_batch_update(all_changes):
            # atomic_batch_update reports failure by returning False (it never
            # raises). One retry, then say so loudly: the alerts ARE delivered,
            # only the ACTIVE-state markers are missing.
            if not await sdb.atomic_batch_update(all_changes):
                logger_run.error(
                    f"Combined dispatch: state update FAILED after delivery for "
                    f"{[p.pair_name for p in sent_payloads]} — ACTIVE markers missing"
                )
        async with alerts_sent_lock:
            alerts_sent_ref[0] += sum(p.budget_count for p in sent_payloads)
        # Pairs are independent and each hook isolates its own errors, so run
        # them together: bookkeeping time is the slowest pair, not the sum.
        await asyncio.gather(
            *(_run_post_send_hooks(p, sdb, logger_run) for p in sent_payloads)
        )
        await _record_auto_positions(sdb, sent_payloads)
        logger_run.info(
            f"🔔 Combined dispatch sent {len(sent_payloads)} pair(s) in {len(messages)} message(s)"
        )
    already_sent = sum(p.budget_count for p in sent_payloads)

    if combined_success:
        return already_sent

    # ── Fallback: only for payloads that weren't already sent ──
    sent_ids = {id(p) for p in sent_payloads}
    unsent = [p for p in ordered if id(p) not in sent_ids]

    logger_run.warning(
        f"Combined dispatch failed part-way — falling back to individual sends "
        f"for {len(unsent)} unsent pair(s)"
    )
    fallback_sent = 0
    telegram_down = False   # circuit breaker: after one failed send, park the rest at once
    for p in unsent:
        date_str_p = format_ist_time(p.ts, '%d-%m-%Y')
        time_str_p = format_ist_time(p.ts, '%H:%M IST')
        spacing_p = " " * 24
        datetime_line_p = (
            f"📆  {escape_markdown_v2(date_str_p)}{spacing_p}⏰ {escape_markdown_v2(time_str_p)}"
        )
        full_msg = p.msg_body

        if cfg.ENABLE_BIAS_HEADER and bias_context is not None:
            full_msg += "\n" + DIVIDER + "\n" + _format_bias_header(bias_context)
        full_msg += "\n" + datetime_line_p
        if not telegram_down and await telegram_queue.send(full_msg):
            if p.state_changes and not await sdb.atomic_batch_update(p.state_changes):
                logger_run.error(
                    f"[{p.pair_name}] State update FAILED after delivery — ACTIVE marker missing"
                )
            async with alerts_sent_lock:
                alerts_sent_ref[0] += p.budget_count

            await _run_post_send_hooks(p, sdb, logger_run)
            await _record_auto_positions(sdb, [p])
            fallback_sent += p.budget_count
        else:
            telegram_down = True
            # Send failed. Park the message in the Telegram DLQ: the DLQ now
            # owns delivery, so keep the dedup claims and mark the candle
            # processed (no duplicate re-fire). If it cannot be parked, release
            _owed: List[Dict[str, Any]] = []
            if p.record_win_rate is not None:
                try:
                    await p.record_win_rate(_owed)   # sink mode: builds the rows, writes nothing
                except Exception as e:
                    logger_run.warning(f"[{p.pair_name}] could not capture outcome rows for DLQ: {e}")
                    _owed = []
            if await queue_failed_alert(
                sdb, p.pair_name, full_msg, p.ts, p.dedup_keys, "combined_fallback", logger_run,
                state_changes=list(p.state_changes), outcomes=_owed,
            ):
                await sdb.set_last_processed_candle_ts(p.pair_name, p.ts)
            else:
                for dk in p.dedup_keys:
                    await sdb.release_recent_alert(p.pair_name, dk)
                DEDUP_STATS["released"] += 1
                logger_run.warning(
                    f"Individual send failed for {p.pair_name} — dedup claims "
                    f"({p.dedup_keys}) released so it can retry next run"
                )
    return already_sent + fallback_sent

def validate_alert_definitions() -> None:
    errors = []

    keys_seen = set()
    for def_ in ALERT_DEFINITIONS:
        key = def_.key
        if key in keys_seen:
            errors.append(f"Duplicate alert key: {key}")
        keys_seen.add(key)

    for def_ in ALERT_DEFINITIONS:
        if def_.key not in ALERT_KEYS:
            errors.append(f"Alert key {def_.key} missing from ALERT_KEYS mapping")
        if def_.key not in BUY_ALERT_KEYS and def_.key not in SELL_ALERT_KEYS:
            errors.append(f"Alert key {def_.key} missing from BUY_ALERT_KEYS/SELL_ALERT_KEYS")

    _defined = {d.key for d in ALERT_DEFINITIONS}

    _stale = (BUY_ALERT_KEYS | SELL_ALERT_KEYS) - _defined
    if _stale:
        errors.append(f"BUY/SELL_ALERT_KEYS contain undefined keys: {sorted(_stale)}")
    # Registry and AlertRule definitions must describe exactly the same set of keys.
    _registered = set(_ALERT_REGISTRY)
    if _defined - _registered:
        errors.append(
            f"Alert definitions missing from alert_registry: {sorted(_defined - _registered)}"
        )
    if _registered - _defined:
        errors.append(
            f"alert_registry keys with no AlertRule definition: {sorted(_registered - _defined)}"
        )
    errors.extend(f"alert_registry: {p}" for p in _registry_problems())
    for _k in _registered & _defined:
        _flag = _ALERT_REGISTRY[_k].config_flag
        if _flag and not hasattr(cfg, _flag):
            errors.append(f"alert_registry: {_k} references unknown config flag {_flag}")
    _both = BUY_ALERT_KEYS & SELL_ALERT_KEYS

    if _both:
        errors.append(f"Keys in both BUY and SELL sets: {sorted(_both)}")

    # ── FIX: cross-check that every alert key resolves to a config path

    unmapped = [
        d.key for d in ALERT_DEFINITIONS
        if resolve_alert_config_path(d.key) is None
    ]
    if unmapped:
        logger.warning(
            f"⚠️ {len(unmapped)} alert key(s) have no ALERT_CONFIG_MAP entry "
            f"(Brain cannot auto-disable/reinstate them): {sorted(unmapped)}"
        )
    if errors:
        error_msg = "❌ ALERT DEFINITION VALIDATION FAILED:\n" + "\n".join(f"  - {e}" for e in errors)
        logger.critical(error_msg)
        raise ValueError(error_msg)
    
    logger.debug(f"✅ Validated {len(ALERT_DEFINITIONS)} alert definitions ({len(ALERT_KEYS)} keys)")

validate_alert_definitions()

# Alerts that can host the pullback-continuation tag / gate. Their own
# conditions are never changed; the layer only tags or (optionally) restricts.
_PULLBACK_HOST_KEYS = frozenset({
    "strong_reversal_buy", "strong_reversal_sell",
    "fib_reversal_buy", "fib_reversal_sell",
    "momentum_cross_buy", "momentum_cross_sell",
    "gaussian_cross_buy", "gaussian_cross_sell",
    "hist_rma_buy", "hist_rma_sell",
    "ppohist_buy", "ppohist_sell",
})
# Reversal alerts that may fire EARLY (EARLY_REVERSAL_MODE): structure / price-action triggers.
# The cross alerts (Gaussian, Momentum) are late by design and are not included.
_PBF_KEYS = frozenset({
    "strong_reversal_buy", "strong_reversal_sell", "fib_reversal_buy", "fib_reversal_sell",
})

_EARLY_REVERSAL_KEYS = frozenset({
    "strong_reversal_buy", "strong_reversal_sell",
    "fib_reversal_buy", "fib_reversal_sell",
})

def _posterior_win_rate_verdict(win_rate: float, sample: int, target: float, curve: Optional[Dict[str, Any]],
                                cohort_prior: Optional[Tuple[Optional[float], int]] = None,
                                cohort_name: str = "") -> Optional[Tuple[float, str]]:
    """Posterior-mode pair+key win-rate filter. Returns (win_rate, note) when the alert should
    be blocked, None when it may go ahead. Blocks only when the stats say the true rate probably
    misses the target, not merely when a noisy 20-sample point estimate does. A thin pair+key
    sample borrows strength from the SAME alert key on every pair (the overall rate on its
    calibration curve): a few pseudo-trades centred on that rate, so a noisy 20 trades neither
    condemn a good key nor excuse a bad one (WIN_RATE_PRIOR_STRENGTH, 0 = off)."""
    wins = int(round(win_rate * sample))
    prior_wr, prior_n, prior_src = None, 0, "overall"
    if cfg.WIN_RATE_PRIOR_STRENGTH > 0:
        # Most specific first: this alert on the OTHER pairs of this pair's class, then this
        # alert on every pair. Each needs WIN_RATE_PRIOR_MIN_POOLED_N outcomes behind it.
        if cohort_prior and cohort_prior[0] is not None and cohort_prior[1] >= cfg.WIN_RATE_PRIOR_MIN_POOLED_N:
            prior_wr, prior_n = float(cohort_prior[0]), int(cohort_prior[1])
            prior_src = f"on other {cohort_name or 'class'} pairs"
        elif curve:
            prior_wr, prior_n = engine.curve_pooled_wr(curve)
            if prior_n < cfg.WIN_RATE_PRIOR_MIN_POOLED_N:
                prior_wr = None
    p_reach = engine.shrunk_prob_wr_at_least(wins, sample - wins, target, prior_wr, cfg.WIN_RATE_PRIOR_STRENGTH)
    if p_reach >= cfg.WIN_RATE_FILTER_MIN_PROB:
        return None
    note = (
        f"{win_rate:.0%} over {sample} samples, only {p_reach:.0%} chance the "
        f"true rate reaches {target:.0%} (need >= {cfg.WIN_RATE_FILTER_MIN_PROB:.0%})"
    )
    if prior_wr is not None:
        _lab = f"overall {prior_wr:.0%}" if prior_src == "overall" else f"{prior_wr:.0%} {prior_src}"
        note += f"; pulled toward this alert's {_lab} (n={prior_n})"
    return win_rate, note

async def _fetch_cohort_priors(sdb: Any, pair_name: str, alert_keys: List[str]) -> Dict[str, Tuple[Optional[float], int]]:
    """This alert's win rate on the other pairs of the pair's class, per alert key. Skipped (empty)
    when the prior is off (WIN_RATE_PRIOR_STRENGTH = 0) or the pool is off (COHORT_POOL_WINDOW_DAYS = 0)."""
    if cfg.WIN_RATE_PRIOR_STRENGTH > 0 and cfg.COHORT_POOL_WINDOW_DAYS > 0:
        return await sdb.batch_get_cohort_priors(pair_name, alert_keys, timeout=3.0)
    return {}

def _pair_key_verdict(alert_key: str, pair_name: str, win_rate: float, sample: int, target: float,
                      calibration_curves: Optional[Dict[str, Any]],
                      cohort_priors: Dict[str, Tuple[Optional[float], int]]) -> Optional[Tuple[float, str]]:
    """Win-rate verdict for one alert key on one pair, with that key's curve and class prior."""
    return _posterior_win_rate_verdict(
        win_rate, sample, target, (calibration_curves or {}).get(alert_key),
        cohort_priors.get(alert_key), cfg.cohort_of(pair_name))

def _fmt_level(n: float) -> str:
    """A price LEVEL with the same precision rule as _format_price (no '$'). `_fmt_num`
    prints one decimal, which turned 0.0382 into '0.0' on cheap pairs."""
    a = abs(float(n))
    if a >= 10:
        return f"{n:,.2f}"
    if a >= 1:
        return f"{n:.3f}"
    if a >= 0.01:
        return f"{n:.4f}"
    return f"{n:.6g}"


def _watch_levels_problem(info: Dict[str, Any], close: Any, side: str) -> Optional[str]:
    """Why a pullback WATCH cannot state its own trigger and invalidation, or None when it can.
    A WATCH that cannot say what it waits for (or when it is void) is worse than none."""
    if not isinstance(close, (int, float)) or isinstance(close, bool) or not np.isfinite(close) or close <= 0:
        return "price unavailable"
    levels: Dict[str, float] = {}
    for name in ("trigger", "invalidation"):
        v = info.get(name)
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return f"{name} missing"
        if not np.isfinite(v) or v <= 0:
            return f"{name} is not a positive price ({v!r})"
        if abs(v - close) / close > 0.5:
            return f"{name} {v!r} is more than 50% away from price {close!r}"
        levels[name] = float(v)
    if side == "buy":
        if levels["trigger"] <= close:
            return "trigger is not above price"
        if levels["invalidation"] >= close:
            return "invalidation is not below price"
    else:
        if levels["trigger"] >= close:
            return "trigger is not below price"
        if levels["invalidation"] <= close:
            return "invalidation is not above price"
    return None


def _pullback_levels_text(info: Dict[str, Any]) -> str:
    trig, inv = info.get("trigger"), info.get("invalidation")
    parts = [f"pullback {info.get('depth_atr', 0):.1f} ATR ({info.get('retrace', 0) * 100:.0f}% of last leg)"]
    if isinstance(trig, (int, float)):
        parts.append(f"trigger {_fmt_level(trig)}")
    if isinstance(inv, (int, float)):
        parts.append(f"invalid beyond {_fmt_level(inv)}")
    return " | ".join(parts)

def pullback_message_line(context: Dict[str, Any], direction: str, keys: List[str]) -> Optional[str]:
    """Telegram line for a batch whose host alert fired on a CONFIRMED pullback."""
    if not cfg.ENABLE_PULLBACK_CONTINUATION or not any(k in _PULLBACK_HOST_KEYS for k in keys):
        return None
    side = "buy" if direction == "buy" else "sell"
    if context.get(f"pullback_state_{side}") != "confirmed":
        return None
    info = context.get(f"pullback_info_{side}") or {}
    return f"↩ Pullback continuation ✓ ({', '.join(info.get('votes', []))}) | {_pullback_levels_text(info)}"

def _exhaustion_applies(alert_key: str) -> bool:
    """Does the late-trend exhaustion filter cover this alert? EXHAUSTION_SCOPE 'all' = every
    alert (pivots, crosses, reversals...) except EXHAUSTION_EXCLUDE_KEYS; 'hosts' = only the
    pullback-layer host alerts. The score is always measured in the alert's own direction."""
    if alert_key in cfg.EXHAUSTION_EXCLUDE_KEYS:
        return False
    if cfg.EXHAUSTION_SCOPE == "all":
        return True
    return alert_key in _PULLBACK_HOST_KEYS

def exhaustion_vetoes(context: Dict[str, Any], alert_key: str) -> bool:
    """True when the live exhaustion veto must stop this alert (live mode, alert covered by the
    scope, and its side's score reached the veto rule). Shadow mode never vetoes."""
    if cfg.EXHAUSTION_MODE != "live" or not _exhaustion_applies(alert_key):
        return False
    side = "buy" if alert_key in BUY_ALERT_KEYS else "sell"
    return bool(context.get(f"exhaustion_veto_{side}"))

def exhaustion_trade_fields(context: Dict[str, Any], direction: str) -> Dict[str, Any]:
    """Flat numeric snapshot of the exhaustion score, stored with every Recorded and
    Shadowed trade so the Brain can study it. Empty when the filter is off/unknown."""
    side = "buy" if str(direction).lower() == "buy" else "sell"
    info = context.get(f"exhaustion_info_{side}") or {}
    if info.get("status") != "ok":
        return {}
    out: Dict[str, Any] = {
        "exh_score": info["score"], "exh_cats": info["cats"],
        "exh_ext_atr": info["ext_atr"], "exh_legs": info["legs"],
        "exh_ppo_div": info["ppo_div"], "exh_rsi_div": info["rsi_div"],
        "exh_top_wick": info["top_wick"], "exh_top_age": info["top_age"],
        "exh_ext_pts": info["ext_pts"], "exh_mom_pts": info["mom_pts"], "exh_fail_pts": info["fail_pts"],
        "exh_v_ext": info["v_ext"], "exh_v_legs": info["v_legs"], "exh_v_room": info["v_room"],
        "exh_rej_wick": info["rej_wick"], "exh_rej_break": info["rej_break"],
        "exh_mom_fade": info["mom_fade"],
    }
    if info.get("room_r") is not None:
        out["exh_room_r"] = info["room_r"]
    return out

def exhaustion_message_line(context: Dict[str, Any], direction: str, keys: List[str]) -> Optional[str]:
    """Warning line for an alert whose exhaustion score is elevated but not vetoed."""
    if cfg.EXHAUSTION_MODE == "off" or not cfg.EXHAUSTION_SHOW_MIN_SCORE:
        return None
    if not any(_exhaustion_applies(k) for k in keys):
        return None
    side = "buy" if direction == "buy" else "sell"
    info = context.get(f"exhaustion_info_{side}") or {}
    if info.get("status") != "ok" or info.get("score", 0) < cfg.EXHAUSTION_SHOW_MIN_SCORE:
        return None
    return (f"⏳ Late-trend risk {info['score']}/6 ({', '.join(info.get('reasons', []))}) | "
            f"{info['ext_atr']:.1f} ATR from EMA{cfg.EXHAUSTION_BASELINE_EMA}, {info['legs']} swing legs")

def _div_applies(alert_key: str) -> bool:
    """With-trend (continuation) alerts: everything except DIV_VETO_EXCLUDE_KEYS (the reversal family)."""
    return alert_key not in cfg.DIV_VETO_EXCLUDE_KEYS

def _div_flagged(info: Optional[Dict[str, Any]]) -> bool:
    """The condition that puts the divergence warning line on an alert: an active or pending
    against-trend divergence with enough diverging oscillators (DIV_VETO_SHOW_MIN_VOTES)."""
    return bool(info and info.get("status") == "ok" and info.get("state") in ("active", "pending")
                and int(info.get("votes", 0)) >= int(cfg.DIV_VETO_SHOW_MIN_VOTES))

def div_off_reason(context: Dict[str, Any], alert_key: str) -> Optional[str]:
    """Shadow reason when one of the two divergence off-switches stops this alert, else None.
    A reversal key (DIV_REVERSAL_KEYS) with ALERT_DIV_REVERSAL_ENABLED false gives
    'divergence_reversal_off'; a pullback_confirm key with ALERT_DIV_PULLBACK_TRIGGER_ENABLED
    false gives 'divergence_trigger_off'. Only when the alert carries the divergence warning
    (same test as the warning line), so what you see flagged is what a switch turns off.
    The caller has already checked every other condition. Needs DIV_VETO_MODE shadow or live."""
    if cfg.DIV_VETO_MODE == "off":
        return None
    side = _key_side(alert_key)
    if side is None:
        return None
    if alert_key in cfg.DIV_REVERSAL_KEYS:
        if getattr(cfg, "ALERT_DIV_REVERSAL_ENABLED", True):
            return None
        reason = "divergence_reversal_off"
    elif alert_key.startswith("pullback_confirm_"):
        if getattr(cfg, "ALERT_DIV_PULLBACK_TRIGGER_ENABLED", True):
            return None
        reason = "divergence_trigger_off"
    else:
        return None
    return reason if _div_flagged(context.get(f"div_info_{side}")) else None

def divergence_would_block(info: Optional[Dict[str, Any]], alert_key: str) -> bool:
    """The rule's verdict for one alert, whatever the mode: state active and the alert is covered."""
    return bool(info and info.get("status") == "ok" and info.get("veto") and _div_applies(alert_key))

def _key_side(alert_key: str) -> Optional[str]:
    """'buy' / 'sell' for a legacy, retest or Elliott alert key; None when the key carries no direction:
    the divergence rules never touch such a key."""
    if alert_key in BUY_ALERT_KEYS or (alert_key not in SELL_ALERT_KEYS and alert_key.endswith("_buy")):
        return "buy"
    if alert_key in SELL_ALERT_KEYS or alert_key.endswith("_sell"):
        return "sell"
    return None

def divergence_vetoes(context: Dict[str, Any], alert_key: str) -> bool:
    """True when the LIVE divergence veto must stop this alert. Off and shadow never block."""
    if cfg.DIV_VETO_MODE != "live":
        return False
    side = _key_side(alert_key)
    if side is None:
        return False
    return divergence_would_block(context.get(f"div_info_{side}"), alert_key) 


def reversal_divergence_support(context: Dict[str, Any], alert_key: str) -> Optional[Dict[str, Any]]:
    """Does a confirmed, still-valid divergence SUPPORT this reversal alert? A BUY reversal needs bullish
    divergence at swing lows (the SELL-side state), a SELL reversal bearish divergence at swing highs
    (the BUY-side state). None = feature off / alert not covered; verdict 'unknown' = data missing
    (the caller must not block); otherwise verdict 'yes' or 'no' plus the divergence info."""
    if cfg.DIV_REVERSAL_MODE == "off" or alert_key not in cfg.DIV_REVERSAL_KEYS:
        return None
    side = _key_side(alert_key)
    if side is None:
        return None
    info = context.get("div_info_" + ("sell" if side == "buy" else "buy")) or {}
    if info.get("status") != "ok":
        return {"verdict": "unknown", "info": info}
    ok = bool(info.get("state") in ("active", "pending")
              and int(info.get("votes", 0)) >= int(cfg.DIV_REVERSAL_MIN_VOTES)
              and int(info.get("j2_age", 10 ** 6)) <= int(cfg.DIV_REVERSAL_MAX_AGE_BARS))
    return {"verdict": "yes" if ok else "no", "info": info}

def reversal_divergence_blocks(context: Dict[str, Any], alert_key: str) -> bool:
    """True when the LIVE reversal rule must stop this alert: covered reversal key, live mode, and
    no confirming divergence. Off, shadow and unknown data never block."""
    if cfg.DIV_REVERSAL_MODE != "live":
        return False
    r = reversal_divergence_support(context, alert_key)
    return bool(r and r["verdict"] == "no")

def reversal_divergence_fields(context: Dict[str, Any], alert_key: str) -> Dict[str, Any]:
    """Flat fields stored with a Recorded / Shadowed reversal row so the Brain can compare reversals
    with and without a confirming divergence. rdiv_support is left out when the data is unknown."""
    r = reversal_divergence_support(context, alert_key)
    if not r or r["verdict"] == "unknown":
        return {}
    info = r["info"]
    out: Dict[str, Any] = {"rdiv_support": int(r["verdict"] == "yes"), "rdiv_state": info.get("state", "none")}
    if "votes" in info:
        out.update({"rdiv_ppo": info["ppo_div"], "rdiv_rsi": info["rsi_div"], "rdiv_mom": info.get("mom_div", 0),
                    "rdiv_age": info["j2_age"]})
        if info.get("vol_ratio") is not None:
            out.update({"rdiv_vol_ratio": info["vol_ratio"], "rdiv_vol_clx": info.get("vol_clx")})
    return out

def _div_momentum(h: Any, l: Any, c: Any) -> Optional[np.ndarray]:
    """15m Momentum Oscillator (AlgoAlpha vf, the one the gates already use) for the divergence votes. None when no
    divergence rule asks for it or anything fails (the vote is then simply absent)."""
    if not (cfg.DIV_USE_MOMENTUM or cfg.HIDDEN_DIV_USE_MOMENTUM):
        return None
    try:
        return np.asarray(calculate_momentum_oscillator_numpy(
            np.asarray(h, dtype=float), np.asarray(l, dtype=float), np.asarray(c, dtype=float),
            int(cfg.MOMENTUM_OSCILLATOR_LENGTH)), dtype=float)
    except Exception:
        return None

def divergence_contexts(o: Any, h: Any, l: Any, c: Any, idxs: List[int], v: Any = None) -> Dict[int, Dict[str, Any]]:
    """For the modules that run outside _eval_alerts (Elliott): {closed-candle index: {"div_info_buy": ...,
    "div_info_sell": ...}} from plain 15m OHLC arrays, using the same detector and oscillators as the main loop
    (PPO(7,16,5) histogram, Smoothed RSI(14,9,5)). Stateless: each index sees only candles up to itself.
    {} when both divergence rules are off, there is nothing to evaluate, or anything fails (callers then treat the
    state as unknown and never block)."""
    if (cfg.DIV_VETO_MODE == "off" and cfg.DIV_REVERSAL_MODE == "off" and cfg.HIDDEN_DIV_MODE == "off") or not idxs:
        return {}
    try:
        oo, hh, ll, cc = (np.asarray(x, dtype=float) for x in (o, h, l, c))
        vv = np.asarray(v, dtype=float) if v is not None else None
        mmv = _div_momentum(hh, ll, cc)
        ppo_a, ppo_s = calculate_ppo_numpy(cc, cfg.PPO_FAST, cfg.PPO_SLOW, cfg.PPO_SIGNAL)
        srsi, _srsi_ema = calculate_smooth_rsi_numpy(cc, cfg.SRSI_RSI_LEN, cfg.SRSI_KALMAN_LEN, cfg.SRSI_EMA_LEN)
        atr = calculate_atr_rma(hh, ll, cc, int(cfg.ATR_SHORT))
        hist = np.asarray(ppo_a, dtype=float) - np.asarray(ppo_s, dtype=float)
        out: Dict[int, Dict[str, Any]] = {}
        for i in sorted({int(x) for x in idxs}):
            out[i] = {f"div_info_{side}": _divergence_pullback_state(oo, hh, ll, cc, atr, hist, srsi, i, is_buy, cfg, vv, mmv)
                      for side, is_buy in (("buy", True), ("sell", False))}
            if cfg.HIDDEN_DIV_MODE != "off":
                for side, is_buy in (("buy", True), ("sell", False)):
                    out[i][f"hid_info_{side}"] = _hidden_divergence_state(oo, hh, ll, cc, atr, hist, srsi, i, is_buy, cfg, vv, mmv)
        return out
    except Exception as exc:
        logger.warning(f"divergence state for Elliott failed (not blocking): {exc!r}")
        return {}

def divergence_block_reason(context: Dict[str, Any], alert_key: str) -> Optional[str]:
    """The LIVE divergence verdict for one alert outside the main loop: 'reversal_no_divergence' (reversal rule),
    'divergence_pullback_veto' (with-trend rule) or None. Off, shadow and unknown data always give None."""
    if reversal_divergence_blocks(context, alert_key):
        return "reversal_no_divergence"
    if divergence_vetoes(context, alert_key):
        return "divergence_pullback_veto"
    return div_off_reason(context, alert_key)

def divergence_fields_from_info(info: Optional[Dict[str, Any]], alert_key: str, pb_state: Optional[str] = None) -> Dict[str, Any]:
    """Flat fields stored with a Recorded / Shadowed row (shared by the alert paths).
    div_would_block = 1 when the rule would stop this alert (it is only really stopped in live mode)."""
    out: Dict[str, Any] = {}
    if pb_state:
        out["pb_state"] = str(pb_state)
    if cfg.DIV_VETO_MODE == "off" or not info or info.get("status") != "ok":
        return out
    out["div_state"] = info.get("state", "none")
    if info.get("release"):
        out["div_release"] = info["release"]
    if "votes" in info:
        out.update({"div_ppo": info["ppo_div"], "div_rsi": info["rsi_div"], "div_mom": info.get("mom_div", 0),
                    "div_age": info["j2_age"], "div_struct": info.get("struct_break", 0)})
        if info.get("vol_ratio") is not None:
            out.update({"div_vol_ratio": info["vol_ratio"], "div_vol_clx": info.get("vol_clx")})
    out["div_would_block"] = int(divergence_would_block(info, alert_key))
    return out

def hidden_divergence_fields(context: Dict[str, Any], direction: str) -> Dict[str, Any]:
    """Flat hid_* fields stored with a Recorded / Shadowed row (shadow and live), so alerts with and without a
    hidden divergence can be compared. Only an ACTIVE hidden divergence adds fields: a row without hid_state was
    not in one (or the data was missing)."""
    if cfg.HIDDEN_DIV_MODE == "off":
        return {}
    info = context.get(f"hid_info_{'buy' if str(direction).lower() == 'buy' else 'sell'}") or {}
    if info.get("status") != "ok" or info.get("state") != "active":
        return {}
    out = {"hid_state": "active", "hid_ppo": info["ppo_div"], "hid_rsi": info["rsi_div"],
           "hid_mom": info.get("mom_div", 0), "hid_vol": info.get("vol_vote", 0), "hid_vol_div": info.get("vol_div", 0), "hid_age": info["j2_age"],
           "hid_sep": info["sep"], "hid_break": info.get("break", 0)}
    if info.get("vol_ratio") is not None:
        out["hid_vol_ratio"] = info["vol_ratio"]
    return out

def hidden_divergence_line(context: Dict[str, Any], direction: str) -> Optional[str]:
    """The line on a DELIVERED alert (HIDDEN_DIV_MODE live only) for an active hidden divergence in the alert's
    own direction. Information only."""
    if cfg.HIDDEN_DIV_MODE != "live":
        return None
    f = hidden_divergence_fields(context, direction)
    if not f:
        return None
    is_buy = str(direction).lower() == "buy"
    osc = "+".join(n for n, k in (("PPO", "hid_ppo"), ("RSI", "hid_rsi"), ("momentum", "hid_mom"), ("volume", "hid_vol")) if f.get(k))
    _lvl = (context.get(f"hid_info_{'buy' if is_buy else 'sell'}") or {}).get("level")
    _void = (f", void on a close {'below' if is_buy else 'above'} {_fmt_level(_lvl)}"
             if isinstance(_lvl, (int, float)) and not isinstance(_lvl, bool) else "")
    return (f"🔥 Hidden divergence: {'bullish' if is_buy else 'bearish'} {osc}, "
            f"{'higher low' if is_buy else 'lower high'} {f['hid_age']} candles ago. Trend continuation support{_void}")

def without_hidden_line(line: Optional[str]) -> Optional[str]:
    """A divergence line without its hidden-divergence line (heads-ups never carry it: their swing is not confirmed yet)."""
    if not line:
        return line
    kept = [x for x in str(line).split("\n") if not x.startswith("🔥")]
    return "\n".join(kept) if kept else None

def divergence_trade_fields(context: Dict[str, Any], direction: str, alert_key: str) -> Dict[str, Any]:
    side = "buy" if str(direction).lower() == "buy" else "sell"
    out = divergence_fields_from_info(context.get(f"div_info_{side}"), alert_key, context.get(f"pullback_state_{side}"))
    out.update(reversal_divergence_fields(context, alert_key))
    out.update(hidden_divergence_fields(context, direction))
    return out

def divergence_message_line(context: Dict[str, Any], direction: str, keys: List[str], hidden: bool = True) -> Optional[str]:
    """The divergence lines of a DELIVERED alert: the regular-divergence warning / support line, then (HIDDEN_DIV_MODE
    live, hidden=True) the hidden-divergence line. The 🚨 warning stays first, so callers that look for it still work."""
    _reg = _regular_divergence_line(context, direction, keys)
    return _join_lines(_reg, hidden_divergence_line(context, direction) if hidden else None)

def _regular_divergence_line(context: Dict[str, Any], direction: str, keys: List[str]) -> Optional[str]:
    """Warning line on a DELIVERED alert that sits in an active or pending against-trend divergence
    (shadow mode, or a pending structure break). A live-vetoed alert is never delivered."""
    for _k in keys:
        _r = reversal_divergence_support(context, _k)
        if _r and _r["verdict"] == "yes":
            _i = _r["info"]
            _osc = "+".join(n for n, f in (("PPO", _i.get("ppo_div")), ("RSI", _i.get("rsi_div")), ("momentum", _i.get("mom_div"))) if f)
            return (f"{'↗' if direction == 'buy' else '↘'} Divergence support: "
                    f"{'bullish' if direction == 'buy' else 'bearish'} {_osc} divergence {_i.get('j2_age')} candles ago")
    _rev_only = bool(cfg.DIV_WARN_ON_REVERSALS) and not any(_div_applies(k) for k in keys) \
        and any(k in cfg.DIV_REVERSAL_KEYS for k in keys)
    if cfg.DIV_VETO_MODE == "off" or not (any(_div_applies(k) for k in keys) or _rev_only):
        return None
    side = "buy" if direction == "buy" else "sell"
    info = context.get(f"div_info_{side}") or {}

    if info.get("status") != "ok" or info.get("state") not in ("active", "pending") \
            or int(info.get("votes", 0)) < int(cfg.DIV_VETO_SHOW_MIN_VOTES):
        return None
    kind = "bearish" if side == "buy" else "bullish"
    osc = "+".join(n for n, f in (("PPO", info.get("ppo_div")), ("RSI", info.get("rsi_div")), ("momentum", info.get("mom_div"))) if f)
    tail = ("structure break pending" if info.get("state") == "pending"
            else "not blocked (shadow)" if cfg.DIV_VETO_MODE == "shadow" else "not blocked")
    if _rev_only:
        return f"🚨↘ Divergence against this reversal: {kind} {osc} divergence {info.get('j2_age')} candles ago"
    return (f"🚨↘ Divergence-led pullback risk: {kind} {osc} divergence {info.get('j2_age')} candles ago, "
            f"no resumption yet — {tail}")

def setup_message_line(setup_by_key: Dict[str, Optional[Dict[str, Any]]], keys: List[str]) -> Optional[str]:
    """One advisory line when an alert matches a published historical setup. Information only."""
    hit = next((setup_by_key[k] for k in keys if setup_by_key.get(k)), None)
    if not hit:
        return None
    def _ev(v: Any) -> str:
        return f"{float(v):+.2f}%" if isinstance(v, (int, float)) else "n/a"
    if hit["kind"] == "win":
        return f"🧩 Historical setup match: {hit['text']} | later trades averaged {_ev(hit.get('ev'))} (n={hit.get('n')}). Advisory only."
    if hit["kind"] == "loss":
        return f"⚠️ Historical losing setup: {hit['text']} | later trades averaged {_ev(hit.get('ev'))} (n={hit.get('n')}). Advisory only."
    return (f"⚖️ Conflicting setup evidence: {hit['text']} ({_ev(hit.get('ev'))}) vs {hit.get('loss_text')} "
            f"({_ev(hit.get('loss_ev'))}). Advisory only.")

def exhaustion_info_for_verdict(context: Dict[str, Any], direction: str, keys: List[str]) -> Optional[Dict[str, Any]]:
    """Exhaustion info handed to the TAKE/WATCH/AVOID advisor (None = leave the verdict alone)."""
    if cfg.EXHAUSTION_MODE == "off" or cfg.EXHAUSTION_VERDICT_MODE == "off":
        return None
    if not any(_exhaustion_applies(k) for k in keys):
        return None
    return context.get(f"exhaustion_info_{'buy' if direction == 'buy' else 'sell'}") or None

def _join_lines(*parts: Optional[str]) -> Optional[str]:
    kept = [p for p in parts if p]
    return "\n".join(kept) if kept else None

# Pullback WATCH entries gathered during evaluation and sent as ONE message after the
# real alerts: (pair, dedup_key, escaped_block, side, candle_ts). One process = one run,
# so a module list is safe; it is emptied by flush_pullback_watch().
_PULLBACK_WATCH_QUEUE: List[Tuple[str, str, str, str, int]] = []
# Unescaped lines of the pullback TRIGGER ("pbt"), hidden-divergence TRIGGER ("hid") and reversal TRIGGER ("rev")
# heads-ups queued this run, keyed by (pair, side, candle ts). flush_pullback_watch() joins the ones of one
# pair, side and candle into ONE message.
_TRIGGER_PARTS: Dict[Tuple[str, str, int], Dict[str, Any]] = {}
# (pair, dedup key of the joined message) -> dedup keys of the other heads-ups, so a failed send releases every claim
_TRIGGER_EXTRA_KEYS: Dict[Tuple[str, str], List[str]] = {}

def _combine_trigger_parts(parts: Dict[str, Any]) -> str:
    """ONE heads-up for a candle that raised more than one trigger heads-up on the same pair and side: the pullback
    TRIGGER (pbt), the hidden-divergence TRIGGER (hid) and the reversal TRIGGER (rev: Strong / Fib
    reversal, or the Elliott stage). The hid lines (they already carry the pullback depth, the trigger candle and the
    entry level) are the base when present, else the pbt lines, else the rev lines. The pullback heading mark is added
    and the pullback's own notes (earlier trigger broken, divergence risk) are kept. The reversal adds one line:
    its own description, plus its trigger / void level when those differ from the base."""
    if "hid" in parts:
        lines = list(parts["hid"]["lines"])
        if "pbt" in parts:
            pbt = parts["pbt"]
            lines[0] = lines[0].replace("🔥", "🔥↩️", 1)
            if not any(x.startswith("Deep Pullback:") for x in lines):
                lines.insert(2 if len(lines) > 2 else len(lines), pbt["pb_line"])
            for x in pbt["extra"]:
                if x.startswith("🚨"):
                    lines.insert(0, x)
                else:
                    lines.insert(1, x)
    elif "pbt" in parts:
        lines = list(parts["pbt"]["lines"])
    else:
        lines = list(parts["rev"]["lines"])
    rev = parts.get("rev")
    if rev is not None and len(parts) > 1:
        h = next((i for i, x in enumerate(lines) if "heads-up, not an entry yet" in x), 0)
        for dot in ("🔵", "🟣"):
            if dot in lines[h]:
                lines[h] = lines[h].replace(dot, "🔁" + dot, 1)
                break
        buy = bool(rev["buy"])
        also = str(rev["also"])
        entry_line = next((x for x in lines if x.startswith(("Entry only if", "The alert comes", "Early-entry"))), "")
        v = next((i for i, x in enumerate(lines) if x.startswith("Void on a close")), len(lines))
        void_line = lines[v] if v < len(lines) else ""
        if str(rev["level_txt"]) not in entry_line:
            also += f" Its trigger level is {rev['level_txt']}."
        if str(rev["stop_txt"]) not in void_line:
            also += f" Void on a close {'below' if buy else 'above'} {rev['stop_txt']}."
        lines.insert(v, "🔁 " + also)
    return "\\n".join(escape_markdown_v2(x) for x in lines)

async def send_pullback_watch(context: Dict[str, Any], gr: GateResult, sdb: RedisStateStore, telegram_queue: "TelegramQueue", logger_pair: logging.Logger) -> int:
    """Informational WATCH: pullback shows exhaustion, trigger candle not closed yet.
    Queues (does not send) one entry per pair/direction/pullback-low candle after a
    Redis claim; flush_pullback_watch() sends them together once the real alerts are out.
    Never recorded as a trade and never touches alert state. Skipped in dry-run."""
    if not (cfg.ENABLE_PULLBACK_CONTINUATION and cfg.PULLBACK_SEND_WATCH) or cfg.DRY_RUN_MODE:
        return 0
    if not sdb or sdb.degraded:
        return 0
    if not any(context.get(f"pullback_state_{s}") == "exhaustion" for s in ("buy", "sell")):
        return 0

    # One recorded trade per pair (Elliott or MACD, either direction): a WATCH for a pair
    # that already has an open trade adds nothing. Logged as a candidate row so the choice
    # can be audited. Cooldown, an open shadow, or nothing open: the WATCH goes out.
    # (flush_pullback_watch repeats this check, because a trade can open later in the run.)
    if cfg.ENABLE_SINGLE_ACTIVE_TRADE and cfg.ENABLE_WIN_RATE_FILTER:
        _open = await sdb.get_active_trade(gr.pair_name)
        if _open:
            await _log_watch_suppressed(sdb, gr.pair_name, context, _open, int(gr.ts_curr), logger_pair)
            return 0
    queued = 0
    for side in ("buy", "sell"):
        if context.get(f"pullback_state_{side}") != "exhaustion":
            continue
        if candle_spike_veto(gr.pair_name, gr.data_15m, gr.i15, side)[0]:
            continue
        if len(_PULLBACK_WATCH_QUEUE) >= int(cfg.PULLBACK_WATCH_MAX_PER_RUN):
            break      # no claim taken, so the setup is offered again next run
        info = context.get(f"pullback_info_{side}") or {}
        _bad = _watch_levels_problem(info, gr.close_curr, side)
        if _bad:
            logger_pair.warning(f"[{gr.pair_name}] pullback {side.upper()} WATCH not sent: {_bad}")
            await sdb.log_candidate_event(
                gr.pair_name, "pullback_watch", side, int(gr.ts_curr), "watch_bad_levels",
                {"detail": _bad, "snap": candidate_snapshot(context, gr, ts=int(gr.ts_curr))})
            continue
        _dv_key = f"pullback_confirm_{side}"
        _dv_info = context.get(f"div_info_{side}")
        _dv_off = div_off_reason(context, _dv_key)
        if _dv_off:
            logger_pair.info(f"[{gr.pair_name}] pullback {side.upper()} WATCH not sent: carries the divergence "
                             f"warning and ALERT_DIV_PULLBACK_TRIGGER_ENABLED is off")
            await sdb.log_candidate_event(
                gr.pair_name, "pullback_watch", side, int(gr.ts_curr), _dv_off,
                {"div": divergence_fields_from_info(_dv_info, _dv_key),
                 "snap": candidate_snapshot(context, gr, ts=int(gr.ts_curr))})
            continue
        if cfg.DIV_VETO_MODE != "off" and divergence_would_block(_dv_info, _dv_key):
            await sdb.log_candidate_event(
                gr.pair_name, "pullback_watch", side, int(gr.ts_curr),
                "divergence_pullback_veto" if cfg.DIV_VETO_MODE == "live" else "divergence_would_suppress",
                {"div": divergence_fields_from_info(_dv_info, _dv_key),
                 "snap": candidate_snapshot(context, gr, ts=int(gr.ts_curr))})
            if divergence_vetoes(context, _dv_key):
                continue
        dedup_key = f"pbwatch_{side}_{info.get('low_ts')}"
        claim = await sdb.claim_recent_alert(
            gr.pair_name, dedup_key, gr.ts_curr, window_sec=int(cfg.PULLBACK_WATCH_DEDUP_SEC),
        )
        if claim is not True:
            continue
        word = "BUY" if side == "buy" else "SELL"
        trend = "uptrend" if side == "buy" else "downtrend"
        lines = [
            f"👀 {gr.pair_name} — {word} WATCH (not a signal yet)",
            f"Pullback in the {trend} is losing momentum ({', '.join(info.get('votes', []))}).",
            _pullback_levels_text(info),

            f"Waits for a 15m close beyond the trigger. Price {_format_price(gr.close_curr)}",
        ]
        _dv_line = divergence_message_line(context, side, [_dv_key], hidden=False)
        if _dv_line:
            if _dv_line.startswith("🚨"):
                lines.insert(0, _dv_line)      # the risk warning is the first line
            else:
                lines.append(_dv_line)
        if cfg.ENABLE_WIN_RATE_FILTER:
            _cd_hit = await sdb.in_trade_cooldown(gr.pair_name, int(gr.ts_curr), direction=side)
            if _cd_hit is not None:
                lines.append(
                    "⏸ Cooldown — recording paused until the "
                    f"{format_ist_time(_cd_hit + int(cfg.TRADE_CLOSE_COOLDOWN_CANDLES) * 900 + 900, '%H:%M IST')} candle")
        _PULLBACK_WATCH_QUEUE.append(
            (gr.pair_name, dedup_key, "\n".join(escape_markdown_v2(x) for x in lines),
             side, int(gr.ts_curr))
        )
        queued += 1
    return queued
        
async def send_pullback_trigger(context: Dict[str, Any], gr: GateResult, sdb: RedisStateStore, telegram_queue: "TelegramQueue", logger_pair: logging.Logger) -> int:
    """Prompt heads-up on the close of a pullback TRIGGER candle (see _pullback_trigger_at).
    Not an entry and never recorded: it names the level whose break (within PBT_CONFIRM_BARS
    candles, with the legacy common gate and the wick-or-reversal test) produces the real
    pullback_confirm_* alert, and the level that voids it. Same queue, claim and open-trade rules
    as the WATCH; flush_pullback_watch() sends the entries together after the real alerts."""
    if not cfg.PBT_SEND_TRIGGER or cfg.DRY_RUN_MODE:
        return 0
    if not sdb or sdb.degraded:
        return 0
    if not (context.get("pbt_trigger_buy") or context.get("pbt_trigger_sell")):
        return 0
    if cfg.ENABLE_SINGLE_ACTIVE_TRADE and cfg.ENABLE_WIN_RATE_FILTER:
        _open = await sdb.get_active_trade(gr.pair_name)
        if _open:
            for _s in ("buy", "sell"):
                if context.get(f"pbt_trigger_{_s}"):
                    await _log_watch_suppressed(sdb, gr.pair_name, context, _open, int(gr.ts_curr), logger_pair, side=_s)
            return 0
    queued = 0
    for side in ("buy", "sell"):
        info = context.get(f"pbt_trigger_{side}")
        if not info:
            continue
        if candle_spike_veto(gr.pair_name, gr.data_15m, gr.i15, side)[0]:
            continue
        if len(_PULLBACK_WATCH_QUEUE) >= int(cfg.PULLBACK_WATCH_MAX_PER_RUN):
            break      # no claim taken, so the trigger is offered again next run (while it is still the newest candle)
        level, stop = info.get("level"), info.get("stop_level")
        if (isinstance(level, bool) or isinstance(stop, bool)
                or not isinstance(level, (int, float)) or not isinstance(stop, (int, float))
                or not np.isfinite(level) or not np.isfinite(stop) or level <= 0 or stop <= 0):
            logger_pair.warning(f"[{gr.pair_name}] pullback {side.upper()} trigger not sent: bad levels {level!r}/{stop!r}")
            continue
        _dv_key = f"pullback_confirm_{side}"
        _dv_info = context.get(f"div_info_{side}")
        _dv_off = div_off_reason(context, _dv_key)
        if _dv_off:
            logger_pair.info(f"[{gr.pair_name}] pullback {side.upper()} trigger not sent: carries the divergence "
                             f"warning and ALERT_DIV_PULLBACK_TRIGGER_ENABLED is off")
            await sdb.log_candidate_event(
                gr.pair_name, "pullback_trigger", side, int(gr.ts_curr), _dv_off,
                {"div": divergence_fields_from_info(_dv_info, _dv_key),
                 "snap": candidate_snapshot(context, gr, ts=int(gr.ts_curr))})
            continue
        if cfg.DIV_VETO_MODE != "off" and divergence_would_block(_dv_info, _dv_key):
            logger_pair.info(f"[{gr.pair_name}] pullback {side.upper()} trigger "
                             + ("held back" if cfg.DIV_VETO_MODE == "live" else "would be held back (shadow)")
                             + " by the divergence veto")
            await sdb.log_candidate_event(
                gr.pair_name, "pullback_trigger", side, int(gr.ts_curr),
                "divergence_pullback_veto" if cfg.DIV_VETO_MODE == "live" else "divergence_would_suppress",
                {"div": divergence_fields_from_info(_dv_info, _dv_key),
                 "snap": candidate_snapshot(context, gr, ts=int(gr.ts_curr))})
            if divergence_vetoes(context, _dv_key):
                continue
        if not await _headsup_ichi_allows(
                sdb, gr.pair_name, side, int(gr.ts_curr), _headsup_ichi_from_gate(gr, side),
                {"level": float(level), "stop_level": float(stop), "snap": candidate_snapshot(context, gr, ts=int(gr.ts_curr))},
                logger_pair, kind="pullback_trigger", label="pullback trigger"):
            continue
        _q_ok, _q_why = _headsup_quality_from_context(context, gr, side)
        if not await _headsup_quality_allows(
                sdb, gr.pair_name, side, int(gr.ts_curr), _q_ok, _q_why,
                {"level": float(level), "stop_level": float(stop),
                 "snap": candidate_snapshot(context, gr, ts=int(gr.ts_curr))},
                logger_pair, kind="pullback_trigger", label="pullback trigger"):
            continue
        dedup_key = f"pbtrig_{side}_{info.get('ts')}"
        claim = await sdb.claim_recent_alert(
            gr.pair_name, dedup_key, gr.ts_curr, window_sec=int(cfg.PULLBACK_WATCH_DEDUP_SEC),
        )
        if claim is not True:
            continue
        is_buy = side == "buy"
        word = "BUY" if is_buy else "SELL"
        dot = "🔵" if is_buy else "🟣"
        trend = "uptrend" if is_buy else "downtrend"
        if info.get("kind") == "negates_prev":
            shape = ("closed above the previous red candle's high" if is_buy
                     else "closed below the previous green candle's low")
        else:
            shape = "is a strong " + ("bullish" if is_buy else "bearish") + " reversal candle"
        n = int(cfg.PBT_CONFIRM_BARS)
        by_high = str(cfg.PBT_BREAK_BY) == "high"
        lines = [
            f"↩️{dot} {gr.pair_name} — {word} PULLBACK TRIGGER (heads-up, not an entry yet)",
            f"Deep pullback in the {trend} ({info.get('retrace', 0) * 100:.0f}% of the last leg, {info.get('depth_atr', 0):.1f} ATR); the trigger candle {shape}.",
            f"Entry only if one of the next {n} candle{'s' if n > 1 else ''} " + (
                f"{'trades above' if by_high else 'closes above'} {_fmt_level(level)}" if is_buy
                else f"{'trades below' if by_high else 'closes below'} {_fmt_level(level)}")
            + " and passes the common-relaxed gate with a strong / low-wick candle.",
            f"Void on a close {'below' if is_buy else 'above'} {_fmt_level(stop)}. Price {_format_price(gr.close_curr)}",
        ]
        _blk = (context.get("pbt_confirm_blocked") or {}).get(side)
        if _blk:
            _why_txt = ("the wick / reversal-candle test failed" if _blk.get("why") == "wick"
                        else f"the common-relaxed gate failed ({_blk.get('why')})")
            lines.insert(1, f"ℹ️ The previous trigger's level {_fmt_level(_blk['level'])} was broken on this candle, "
                            f"but NO entry was taken: {_why_txt}.")
        _dv_line = divergence_message_line(context, side, [_dv_key], hidden=False)
        if _dv_line:
            if _dv_line.startswith("🚨"):
                lines.insert(0, _dv_line)      # the risk warning is the first line ...
                lines[1] = lines[1].replace("↩️", "", 1)   # ... and replaces the leading ↩️ of the heading
            else:
                lines.append(_dv_line)
        if cfg.ENABLE_WIN_RATE_FILTER:
            _cd_hit = await sdb.in_trade_cooldown(gr.pair_name, int(gr.ts_curr), direction=side)
            if _cd_hit is not None:
                lines.append(
                    "⏸ Cooldown — recording paused until the "
                    f"{format_ist_time(_cd_hit + int(cfg.TRADE_CLOSE_COOLDOWN_CANDLES) * 900 + 900, '%H:%M IST')} candle")

        _TRIGGER_PARTS.setdefault((gr.pair_name, side, int(gr.ts_curr)), {})["pbt"] = {
            "key": dedup_key,
            "lines": list(lines),
            "extra": [x for x in lines if x.startswith(("🚨", "ℹ️"))],
            "pb_line": (f"Deep Pullback: {float(info.get('retrace') or 0) * 100:.0f}% of the prior "
                        f"{'rise' if is_buy else 'fall'}, {float(info.get('depth_atr') or 0):.1f} ATR deep."),
        }
        _PULLBACK_WATCH_QUEUE.append(
            (gr.pair_name, dedup_key, "\n".join(escape_markdown_v2(x) for x in lines),
             side, int(gr.ts_curr))
        )
        queued += 1
    return queued

async def send_hidden_div_headsup(context: Dict[str, Any], gr: GateResult, sdb: RedisStateStore, telegram_queue: "TelegramQueue", logger_pair: logging.Logger) -> int:
    """WATCH and TRIGGER heads-ups for a hidden (continuation) divergence. Never an entry, never recorded.

    WATCH    the hidden divergence has just been confirmed (second swing at most HIDDEN_DIV_WATCH_MAX_AGE_BARS old).
    TRIGGER  the closed candle is the trigger candle off the second swing; the message names the level whose
             break (the real alert hidden_div_buy / hidden_div_sell) is the entry, and the level that voids it.
    One tier per pair, side and candle (TRIGGER beats WATCH), none when the real alert fires on this very candle.
    HIDDEN_DIV_DELIVER false: nothing is queued, each tier is logged as a candidate event (hidden_div_shadow).
    Same queue, claim, per-run cap, one-trade rule and regular-divergence veto as the pullback trigger heads-up;
    flush_pullback_watch() sends the entries together after the real alerts."""
    if not cfg.ENABLE_HIDDEN_DIV_ALERT or cfg.HIDDEN_DIV_MODE == "off" or cfg.DRY_RUN_MODE:
        return 0
    if not sdb or sdb.degraded:
        return 0
    if not (context.get("hid_scan_buy") or context.get("hid_scan_sell")):
        return 0
    deliver = bool(cfg.HIDDEN_DIV_DELIVER)
    queued = 0
    for side in ("buy", "sell"):
        scan = context.get(f"hid_scan_{side}") or {}
        watch, trig = scan.get("watch"), scan.get("fresh")
        if not (watch or trig):
            continue
        if candle_spike_veto(gr.pair_name, gr.data_15m, gr.i15, side)[0]:
            continue
        j2_ts = int((trig or watch or {}).get("j2_ts", 0))
        watch_key = f"hidwatch_{side}_{j2_ts}"
        if context.get(f"hidden_div_{side}"):
            # the real alert speaks on this candle: take the WATCH claim so a WATCH cannot follow it
            await sdb.claim_recent_alert(gr.pair_name, watch_key, gr.ts_curr, window_sec=int(cfg.PULLBACK_WATCH_DEDUP_SEC))
            continue
        if context.get("sell_trend_common_relaxed" if side == "buy" else "buy_trend_common_relaxed"):
            continue            # the opposite trend is fully on: not a continuation setup
        tier = ("trigger" if (trig and cfg.HIDDEN_DIV_SEND_TRIGGER)
                else "watch" if (watch and cfg.HIDDEN_DIV_SEND_WATCH) else None)
        if tier is None:
            continue

        pick = trig if tier == "trigger" else watch
        assert pick is not None
        # A TRIGGER heads-up may only describe a candle that closed in the alert's
        # direction (green for BUY, red for SELL). _trigger_at() already enforces this;
        # here it is a fail-closed backstop, checked BEFORE any dedup claim is taken.
        if tier == "trigger" and gr.data_15m is not None:
            _k = int(pick["idx"])
            if 0 <= _k < len(gr.data_15m):
                _o = float(gr.data_15m.open[_k])
                _c = float(gr.data_15m.close[_k])
                if not ((_c > _o) if side == "buy" else (_c < _o)):
                    logger_pair.error(
                        f"[{gr.pair_name}] hidden divergence TRIGGER on a non-"
                        f"{'green' if side == 'buy' else 'red'} candle "
                        f"(idx {_k}, O={_o:.8g} C={_c:.8g}) - suppressed"
                    )
                    continue
        _hd_key = f"hidden_div_{side}"
        _dv_info = context.get(f"div_info_{side}")
        _extra = {
            "tier": tier, "j2_age": pick.get("age"), "ppo_div": pick.get("ppo_div"), "rsi_div": pick.get("rsi_div"),
            "mom_div": pick.get("mom_div"), "vol_div": pick.get("vol_div"), "vol_vote": pick.get("vol_vote"),
            "vol_ratio": pick.get("vol_ratio"),
            "level": pick.get("level"), "kind": pick.get("kind"), "trigger_ts": pick.get("ts"),
            "snap": candidate_snapshot(context, gr, ts=int(gr.ts_curr)),
        }
        if cfg.DIV_VETO_MODE != "off" and divergence_would_block(_dv_info, _hd_key):
            logger_pair.info(f"[{gr.pair_name}] hidden divergence {tier} {side.upper()} "
                             + ("held back" if cfg.DIV_VETO_MODE == "live" else "would be held back (shadow)")
                             + " by the regular-divergence veto")
            await sdb.log_candidate_event(
                gr.pair_name, f"hidden_div_{tier}", side, int(gr.ts_curr),
                "divergence_pullback_veto" if cfg.DIV_VETO_MODE == "live" else "divergence_would_suppress", _extra)
            if divergence_vetoes(context, _hd_key):
                continue
        if deliver and cfg.ENABLE_SINGLE_ACTIVE_TRADE and cfg.ENABLE_WIN_RATE_FILTER:
            _open = await sdb.get_active_trade(gr.pair_name)
            if _open:
                _extra["open_key"] = _open.get("alert_key")
                await sdb.log_candidate_event(gr.pair_name, f"hidden_div_{tier}", side, int(gr.ts_curr),
                                              "hidden_div_suppressed_open_trade", _extra)
                continue
        if deliver and tier == "trigger" and not await _headsup_ichi_allows(
                sdb, gr.pair_name, side, int(gr.ts_curr), _headsup_ichi_from_gate(gr, side), _extra, logger_pair,
                kind="hidden_div_trigger", label="hidden divergence trigger"):
            continue
        if deliver and tier == "trigger":
            _q_ok, _q_why = _headsup_quality_from_context(
                context, gr, side, osc_group=bool(cfg.HIDDEN_DIV_REQUIRE_OSC_GROUP))
            if not await _headsup_quality_allows(
                    sdb, gr.pair_name, side, int(gr.ts_curr), _q_ok, _q_why, _extra, logger_pair,
                    kind="hidden_div_trigger", label="hidden divergence trigger"):
                continue
        if deliver and len(_PULLBACK_WATCH_QUEUE) >= int(cfg.PULLBACK_WATCH_MAX_PER_RUN):
            break               # no claim taken, so the heads-up is offered again next run
        dedup_key = f"hidtrig_{side}_{pick.get('ts')}" if tier == "trigger" else watch_key
        claim = await sdb.claim_recent_alert(
            gr.pair_name, dedup_key, gr.ts_curr, window_sec=int(cfg.PULLBACK_WATCH_DEDUP_SEC))
        if claim is not True:
            continue
        if tier == "trigger":
            await sdb.claim_recent_alert(gr.pair_name, watch_key, gr.ts_curr, window_sec=int(cfg.PULLBACK_WATCH_DEDUP_SEC))
        if not deliver:
            await sdb.log_candidate_event(gr.pair_name, f"hidden_div_{tier}", side, int(gr.ts_curr),
                                          "hidden_div_shadow", _extra)
            continue
        is_buy = side == "buy"
        word = "BUY" if is_buy else "SELL"
        dot = "🔵" if is_buy else "🟣"
        osc = "+".join(n for n, f in (("PPO", pick.get("ppo_div")), ("RSI", pick.get("rsi_div")), ("momentum", pick.get("mom_div")),
                                      ("volume", pick.get("vol_vote"))) if f) or "oscillator"
        level_void = pick.get("level") if tier == "watch" else pick.get("stop_level")
        div_txt = (f"Hidden {'bullish' if is_buy else 'bearish'} divergence ({osc}): price made a "
                   f"{'higher low' if is_buy else 'lower high'} {pick.get('age')} candles ago while the indicator made a "
                   f"{'lower low' if is_buy else 'higher high'}. The {'uptrend' if is_buy else 'downtrend'} may be resuming.")
        n = int(cfg.HIDDEN_DIV_CONFIRM_BARS)
        by_high = str(cfg.HIDDEN_DIV_BREAK_BY) == "high"
        if tier == "watch":
            lines = [
                f"🔥{dot} {gr.pair_name} — {word} HIDDEN DIVERGENCE WATCH (heads-up, not an entry yet)",
                div_txt,
                f"Waits for a {'green' if is_buy else 'red'} trigger candle, then a break of its {'high' if is_buy else 'low'}. "
                f"Void on a close {'below' if is_buy else 'above'} {_fmt_level(float(level_void))}. Price {_format_price(gr.close_curr)}",
            ]
        else:
            if pick.get("kind") == "negates_prev":
                shape = ("closed above the previous red candle's high" if is_buy
                         else "closed below the previous green candle's low")
            else:
                shape = "is a strong " + ("bullish" if is_buy else "bearish") + " reversal candle"
            _lv = float(pick["level"])
            _trig_line = ""
            _k = int(pick["idx"])
            if gr.data_15m is not None and 0 <= _k < len(gr.data_15m):
                _ts_k = int(gr.data_15m.ts[_k])
                _trig_line = (
                    f"Trigger candle {format_ist_time(_ts_k, '%H:%M')}-"
                    f"{format_ist_time(_ts_k + 900, '%H:%M IST')} "
                    f"(O {_fmt_level(float(gr.data_15m.open[_k]))} -> "
                    f"C {_fmt_level(float(gr.data_15m.close[_k]))})"
                )
            _pb_line = ""
            if pick.get("retrace") is not None and pick.get("depth_atr") is not None:
                _pb_line = (f"Deep Pullback: {float(pick['retrace']) * 100:.0f}% of the prior "
                            f"{'rise' if is_buy else 'fall'}, {float(pick['depth_atr']):.1f} ATR deep.")
            lines = [
                f"🔥{dot} {gr.pair_name} — {word} HIDDEN DIVERGENCE TRIGGER (heads-up, not an entry yet)",
                div_txt + f" The trigger candle {shape}.",
                *([_pb_line] if _pb_line else []),
                *([_trig_line] if _trig_line else []),
                f"Entry only if one of the next {n} candle{'s' if n > 1 else ''} "
                + (f"{'trades above' if by_high else 'closes above'} {_fmt_level(_lv)}" if is_buy
                   else f"{'trades below' if by_high else 'closes below'} {_fmt_level(_lv)}")
                + " and passes the common-relaxed gate with a strong / low-wick candle.",
                f"Void on a close {'below' if is_buy else 'above'} {_fmt_level(float(level_void))}. Price {_format_price(gr.close_curr)}",
            ]
        if cfg.ENABLE_WIN_RATE_FILTER:
            _cd_hit = await sdb.in_trade_cooldown(gr.pair_name, int(gr.ts_curr), direction=side)
            if _cd_hit is not None:
                lines.append(
                    "⏸ Cooldown — recording paused until the "
                    f"{format_ist_time(_cd_hit + int(cfg.TRADE_CLOSE_COOLDOWN_CANDLES) * 900 + 900, '%H:%M IST')} candle")
        if tier == "trigger":
            _TRIGGER_PARTS.setdefault((gr.pair_name, side, int(gr.ts_curr)), {})["hid"] = {"key": dedup_key, "lines": list(lines)}
        _PULLBACK_WATCH_QUEUE.append(
            (gr.pair_name, dedup_key, "\n".join(escape_markdown_v2(x) for x in lines), side, int(gr.ts_curr))
        )
        queued += 1
    return queued

def _pbf_headsup_line(is_buy: bool, level: Any, n: int) -> str:
    """Heads-up line of the pullback-first reversal (REVERSAL_PB_FIRST_MODE live): the alert is the break."""
    how = "closes" if str(cfg.REVERSAL_PB_BREAK_BY) == "close" else "trades"
    return (f"The alert comes only if one of the next {n} candle{'s' if n > 1 else ''} is {'green' if is_buy else 'red'} "
            f"and {how} {'above' if is_buy else 'below'} {_fmt_level(level)} (the usual gates still apply). "
            f"Not an entry yet.")

def _headsup_ichi_state(is_buy: bool, close: Any, cloud_upper: Any, cloud_lower: Any,
                        future_green: Any, future_red: Any) -> bool:
    """The Ichimoku test of HEADSUP_ICHIMOKU_FILTER: BUY = close above the cloud and the future cloud green,
    SELL = close below the cloud and the future cloud red. Same arithmetic as the Ichimoku common filter in
    gates.py. Anything not finite fails closed."""
    try:
        c, u, l = float(close), float(cloud_upper), float(cloud_lower)
    except (TypeError, ValueError):
        return False
    if not (np.isfinite(c) and np.isfinite(u) and np.isfinite(l)):
        return False
    return bool(c > u and bool(future_green)) if is_buy else bool(c < l and bool(future_red))

def _headsup_ichi_from_gate(gr: GateResult, side: str) -> Optional[bool]:
    """HEADSUP_ICHIMOKU_FILTER test on the gate candle of a GateResult (the pullback / hidden-divergence trigger
    heads-ups). None = filter off (nothing checked), False = cloud unreadable (fail closed)."""
    if str(cfg.HEADSUP_ICHIMOKU_FILTER) == "off":
        return None
    try:
        _gi, _k = gr.gate_indicators, int(gr.i15)
        return _headsup_ichi_state(
            side == "buy", gr.close_curr, _gi["ichimoku_cloud_upper"][_k], _gi["ichimoku_cloud_lower"][_k],
            _gi["ichimoku_future_green"][_k], _gi["ichimoku_future_red"][_k])
    except Exception:
        return False


def headsup_ichimoku_from_series(high: Any, low: Any, close: Any, idx: int, is_buy: bool) -> Optional[bool]:
    """HEADSUP_ICHIMOKU_FILTER for the heads-ups that have no GateResult (the Elliott stage): the Ichimoku test
    on candle idx, from that candle's own history (BIAS_ICHIMOKU_* periods, the cloud the gates use). None when
    the filter is off (nothing was checked), False when the cloud cannot be read (fail closed)."""
    if str(cfg.HEADSUP_ICHIMOKU_FILTER) == "off":
        return None
    try:
        n = len(close)
        k = int(idx)
        if k < 0 or k >= n:
            return False
        ich = calculate_ichimoku_numpy(
            np.asarray(high[:k + 1], dtype=np.float64), np.asarray(low[:k + 1], dtype=np.float64),
            np.asarray(close[:k + 1], dtype=np.float64),
            cfg.BIAS_ICHIMOKU_CONVERSION_PERIODS, cfg.BIAS_ICHIMOKU_BASE_PERIODS,
            cfg.BIAS_ICHIMOKU_SPANB_PERIODS, cfg.BIAS_ICHIMOKU_DISPLACEMENT,
        )
        return _headsup_ichi_state(
            is_buy, close[k], ich["cloud_upper"][k], ich["cloud_lower"][k], ich["future_green"][k], ich["future_red"][k])
    except Exception:
        return False

async def _headsup_ichi_allows(sdb: RedisStateStore, pair: str, side: str, ts: int, ok: Optional[bool],
                               extra: Dict[str, Any], logger_pair: logging.Logger,
                               kind: str = "reversal_trigger", label: str = "reversal") -> bool:
    """HEADSUP_ICHIMOKU_FILTER decision for one reversal heads-up that is about to be queued. ok None = not
    checked (filter off). A failing heads-up is still sent in shadow (one candidate row says the filter would
    have blocked it) and dropped in live (candidate row headsup_ichimoku_block). Returns True = go on."""
    mode = str(cfg.HEADSUP_ICHIMOKU_FILTER)
    if mode == "off" or ok is None:
        return True
    extra["ichi_ok"] = bool(ok)
    if ok:
        return True
    if mode == "shadow":
        await sdb.log_candidate_event(pair, kind, side, int(ts), "headsup_ichimoku_shadow", extra)
        return True
    logger_pair.info(f"[{pair}] {label} {side.upper()} heads-up not sent: HEADSUP_ICHIMOKU_FILTER "
                     f"(close not {'above the cloud with a green' if side == 'buy' else 'below the cloud with a red'} future cloud)")

    await sdb.log_candidate_event(pair, kind, side, int(ts), "headsup_ichimoku_block", extra)
    return False

def _headsup_quality_from_context(context: Dict[str, Any], gr: GateResult, side: str,
                                  osc_group: bool = True) -> Tuple[bool, str]:
    """(ok, why) for HEADSUP_QUALITY_GATE_MODE on the trigger candle of a legacy heads-up:
    the shared *_common_relaxed_wick verdict (common-relaxed gate AND the relaxed wick-or-
    reversal test). Common-relaxed already includes CPR (effective_cpr_ok), trend, Ichimoku,
    and the 45m Gaussian filter when enabled. why names the first failing component when
    blocked (preferring 'cpr' when that is the failing piece)."""
    ok = bool(context.get(f"{side}_common_relaxed_wick" if osc_group else f"{side}_no_osc_wick", False))
    if ok or str(cfg.HEADSUP_QUALITY_GATE_MODE) == "off":
        return ok, ""
    try:
        _detail = legacy_common_wick_check(gr.pair_name, gr.data_15m, gr.i15, osc_group=osc_group)[side]
        why = str(_detail[1] or "gate")
        # Prefer an explicit CPR label when the snapshot says CPR is the first failure.
        if why in ("gate", "relaxed_common") and not bool((_detail[2] or {}).get("cpr", True)):
            why = "cpr"
    except Exception:
        why = "gate_unavailable"
    return False, str(why)

async def _headsup_quality_allows(sdb: RedisStateStore, pair: str, side: str, ts: int,
                                  ok: Optional[bool], why: str,
                                  extra: Dict[str, Any], logger_pair: logging.Logger,
                                  kind: str, label: str) -> bool:
    """HEADSUP_QUALITY_GATE_MODE decision for one TRIGGER heads-up about to be queued. The
    trigger candle itself must pass the legacy common-relaxed gate AND the relaxed wick test
    (wick ratio <= MIN_WICK_RATIO OR a strong reversal candle); colour and reversal-candle
    shape are already enforced by the trigger detectors. ok None / False = failed (fails
    closed). shadow = still sent + candidate row headsup_quality_shadow; live = not sent +
    candidate row headsup_quality_block. Returns True = go on."""
    mode = str(cfg.HEADSUP_QUALITY_GATE_MODE)
    if mode == "off":
        return True
    extra["quality_ok"] = bool(ok)
    extra["quality_why"] = str(why or "")
    if ok:
        return True
    if mode == "shadow":
        await sdb.log_candidate_event(pair, kind, side, int(ts), "headsup_quality_shadow", extra)
        return True
    logger_pair.info(f"[{pair}] {label} {side.upper()} heads-up not sent: HEADSUP_QUALITY_GATE_MODE "
                     f"(common-relaxed + wick/reversal test failed: {why or 'gate_unavailable'})")
    await sdb.log_candidate_event(pair, kind, side, int(ts), "headsup_quality_block", extra)
    return False

async def send_reversal_trigger(context: Dict[str, Any], gr: GateResult, sdb: RedisStateStore, telegram_queue: "TelegramQueue", logger_pair: logging.Logger, raw_alerts: Optional[List[Tuple[str, str, str]]] = None) -> int:
    """Early heads-up on the close of a TURN candle while a reversal setup (Strong Reversal, Fib Pivot
    Reversal) is present on it (see _reversal_trigger_at and the 'rev_trigger_*'
    entries built in _eval_alerts). REVERSAL_TRIGGER_MODE: shadow = one candidate row per setup, nothing
    sent; live = the message below, queued with the pullback heads-ups and sent by flush_pullback_watch
    after the real alerts. Never an entry, never recorded, never touches alert state. Skipped when the
    pullback trigger already speaks for that side, or when a regular alert of the same families fires on
    this very candle. Divergence: the warning line is added as for any reversal alert, and with
    ALERT_DIV_REVERSAL_ENABLED false a heads-up that carries it is not sent (candidate row only)."""
    mode = str(cfg.REVERSAL_TRIGGER_MODE)
    if mode == "off" or cfg.DRY_RUN_MODE:
        return 0
    if not sdb or sdb.degraded:
        return 0
    if not (context.get("rev_trigger_buy") or context.get("rev_trigger_sell")):
        return 0
    fired = {str(a[2]) for a in (raw_alerts or []) if len(a) >= 3}
    queued = 0
    for side in ("buy", "sell"):
        info = context.get(f"rev_trigger_{side}")
        if not info:
            continue
        if candle_spike_veto(gr.pair_name, gr.data_15m, gr.i15, side)[0]:
            continue
        if context.get(f"pbt_trigger_{side}"):
            continue            # the pullback trigger heads-up already covers this candle and side
        fams = list(info.get("families") or [])
        if not fams or any(str(f.get("key")) in fired for f in fams):
            continue            # a regular alert of these families is firing now: no heads-up needed
        level, stop = info.get("level"), info.get("stop_level")
        if (isinstance(level, bool) or isinstance(stop, bool)
                or not isinstance(level, (int, float)) or not isinstance(stop, (int, float))
                or not np.isfinite(level) or not np.isfinite(stop) or level <= 0 or stop <= 0):
            logger_pair.warning(f"[{gr.pair_name}] reversal {side.upper()} heads-up not sent: bad levels {level!r}/{stop!r}")
            continue
        _keys = [str(f.get("key")) for f in fams]
        _dv_info = context.get(f"div_info_{side}")
        _dv_off = div_off_reason(context, _keys[0])
        _extra = {
            "families": [str(f.get("family")) for f in fams], "level": float(level), "stop_level": float(stop),
            "kind": info.get("kind"), "depth_atr": info.get("depth_atr"),
            "div": divergence_fields_from_info(_dv_info, _keys[0]),
            "snap": candidate_snapshot(context, gr, ts=int(gr.ts_curr)),
        }
        _ichi_ok: Optional[bool] = None
        if cfg.HEADSUP_ICHIMOKU_FILTER != "off":
            try:
                _gi, _k = gr.gate_indicators, int(gr.i15)
                _ichi_ok = _headsup_ichi_state(
                    side == "buy", gr.close_curr, _gi["ichimoku_cloud_upper"][_k], _gi["ichimoku_cloud_lower"][_k],
                    _gi["ichimoku_future_green"][_k], _gi["ichimoku_future_red"][_k])
            except Exception:
                _ichi_ok = False
            _extra["ichi_ok"] = _ichi_ok
        if mode == "shadow":
            _extra["div_off"] = _dv_off
            await sdb.log_candidate_event(gr.pair_name, "reversal_trigger", side, int(gr.ts_curr),
                                          "reversal_trigger_shadow", _extra)
            continue
        if _dv_off:
            logger_pair.info(f"[{gr.pair_name}] reversal {side.upper()} heads-up not sent: carries the divergence "
                             f"warning and ALERT_DIV_REVERSAL_ENABLED is off")
            await sdb.log_candidate_event(gr.pair_name, "reversal_trigger", side, int(gr.ts_curr), _dv_off, _extra)
            continue
        if cfg.ENABLE_SINGLE_ACTIVE_TRADE and cfg.ENABLE_WIN_RATE_FILTER:
            _open = await sdb.get_active_trade(gr.pair_name)
            if _open:
                _extra["open_key"] = _open.get("alert_key")
                await sdb.log_candidate_event(gr.pair_name, "reversal_trigger", side, int(gr.ts_curr),
                                              "reversal_trigger_suppressed_open_trade", _extra)
                continue
        if not await _headsup_ichi_allows(sdb, gr.pair_name, side, int(gr.ts_curr), _ichi_ok, _extra, logger_pair):
            continue
        _q_ok, _q_why = _headsup_quality_from_context(
            context, gr, side, osc_group=bool(cfg.EARLY_REVERSAL_REQUIRE_OSC_GROUP))
        if not await _headsup_quality_allows(
                sdb, gr.pair_name, side, int(gr.ts_curr), _q_ok, _q_why, _extra, logger_pair,
                kind="reversal_trigger", label="reversal"):
            continue
        if len(_PULLBACK_WATCH_QUEUE) >= int(cfg.PULLBACK_WATCH_MAX_PER_RUN):
            break      # no claim taken, so the heads-up is offered again next run (while it is the newest candle)
        dedup_key = f"revtrig_{side}_{info.get('ts')}"
        claim = await sdb.claim_recent_alert(
            gr.pair_name, dedup_key, gr.ts_curr, window_sec=int(cfg.PULLBACK_WATCH_DEDUP_SEC),
        )
        if claim is not True:
            continue
        is_buy = side == "buy"
        word = "BUY" if is_buy else "SELL"
        dot = "🔵" if is_buy else "🟣"
        if info.get("kind") == "negates_prev":
            shape = ("closed above the previous red candle's high" if is_buy
                     else "closed below the previous green candle's low")
        else:
            shape = "is a strong " + ("bullish" if is_buy else "bearish") + " reversal candle"
        n = int(cfg.PBT_CONFIRM_BARS)
        lines = [
            f"🔁{dot} {gr.pair_name} — {word} REVERSAL TRIGGER (heads-up, not an entry yet)",
            f"Turn after a {info.get('depth_atr', 0):.1f} ATR {'fall' if is_buy else 'rally'}: "
            + "; ".join(str(f.get("text")) for f in fams) + f". The turn candle {shape}.",
            f"Early-entry level (your call, not a bot alert): a close {'above' if is_buy else 'below'} {_fmt_level(level)} "
            f"within the next {n} candle{'s' if n > 1 else ''}. The regular alert still waits for the trend gates.",
            f"Void on a close {'below' if is_buy else 'above'} {_fmt_level(stop)}. Price {_format_price(gr.close_curr)}",
        ]
        if cfg.REVERSAL_PB_FIRST_MODE == "live":
            lines[2] = _pbf_headsup_line(is_buy, level, int(cfg.REVERSAL_PB_CONFIRM_BARS))
        _rev_also = lines[1]
        _dv_line = divergence_message_line(context, side, _keys, hidden=False)
        if _dv_line:
            if _dv_line.startswith("🚨"):
                lines.insert(0, _dv_line)      # the risk warning is the first line ...
                lines[1] = lines[1].replace("🔁", "", 1)   # ... and replaces the leading 🔁 of the heading
            else:
                lines.append(_dv_line)
        if cfg.ENABLE_WIN_RATE_FILTER:
            _cd_hit = await sdb.in_trade_cooldown(gr.pair_name, int(gr.ts_curr), direction=side)
            if _cd_hit is not None:
                lines.append(
                    "⏸ Cooldown — recording paused until the "
                    f"{format_ist_time(_cd_hit + int(cfg.TRADE_CLOSE_COOLDOWN_CANDLES) * 900 + 900, '%H:%M IST')} candle")
        _TRIGGER_PARTS.setdefault((gr.pair_name, side, int(gr.ts_curr)), {})["rev"] = {
            "key": dedup_key, "lines": list(lines), "also": _rev_also, "buy": is_buy,
            "level_txt": _fmt_level(level), "stop_txt": _fmt_level(stop),
        }
        _PULLBACK_WATCH_QUEUE.append(
            (gr.pair_name, dedup_key, "\n".join(escape_markdown_v2(x) for x in lines),
             side, int(gr.ts_curr))
        )
        queued += 1
    return queued

async def send_blocked_confirm_notices(context: Dict[str, Any], gr: GateResult, sdb: RedisStateStore, telegram_queue: "TelegramQueue", logger_pair: logging.Logger) -> int:
    """PBT_SEND_BLOCK_NOTICE: the trigger level WAS broken on this closed candle but the entry
    was refused (common-relaxed gate or the wick / reversal-candle test). Say so on Telegram
    instead of a silent candidate row, so a missing pullback_confirm / hidden_div alert is
    explainable. Skipped when a pullback heads-up on the same pair / side / candle already
    carries the ℹ️ line. Never an entry, never recorded."""
    if not cfg.PBT_SEND_BLOCK_NOTICE or cfg.DRY_RUN_MODE:
        return 0
    if not sdb or sdb.degraded:
        return 0
    queued = 0

    # Gate-component refusals (cpr / trend / ichimoku / …) are already filtered at
    # heads-up time by HEADSUP_QUALITY_GATE_MODE. Do not fire a second message when
    # the confirming candle fails the same common-relaxed conditions.
    _GATE_WHYS = frozenset({
        "cpr", "trend", "trend_gate", "ichimoku", "gaussian45",
        "relaxed_common", "gate", "gate_unavailable",
    })
    for _fam, _blocked, _emoji, _name in (
        ("pbt", context.get("pbt_confirm_blocked") or {}, "↩️", "Pullback trigger"),
        ("hid", context.get("hid_confirm_blocked") or {}, "🔥", "Hidden divergence trigger"),
    ):
        for _side, _blk in _blocked.items():
            if day_limits.is_blocked(gr.pair_name, _side):
                continue
            if _fam == "pbt" and "pbt" in (_TRIGGER_PARTS.get((gr.pair_name, _side, int(gr.ts_curr))) or {}):
                continue        # the heads-up on this candle already carries the ℹ️ line
            _why = str(_blk.get("why") or "gate")
            if _why in _GATE_WHYS:
                continue        # common-relaxed (incl. CPR) failed — no Telegram noise
            if len(_PULLBACK_WATCH_QUEUE) >= int(cfg.PULLBACK_WATCH_MAX_PER_RUN):
                break
            _lv = _blk.get("level")
            if (isinstance(_lv, bool) or not isinstance(_lv, (int, float))
                    or not np.isfinite(_lv) or _lv <= 0):
                continue
            _dedup = f"{_fam}blk_{_side}_{int(_blk.get('trigger_ts') or 0)}"
            _claim = await sdb.claim_recent_alert(
                gr.pair_name, _dedup, gr.ts_curr, window_sec=int(cfg.PULLBACK_WATCH_DEDUP_SEC))
            if _claim is not True:
                continue
            _is_buy = _side == "buy"
            _why_txt = ("the wick / reversal-candle test failed" if _why == "wick"
                        else f"the common-relaxed gate failed ({_why})")
            _lines = [
                f"{_emoji}{'🟢' if _is_buy else '🟣'} {gr.pair_name} — {_name} {'BUY' if _is_buy else 'SELL'}: level broken, NO entry",
                f"The trigger candle's {'high' if _is_buy else 'low'} {_fmt_level(_lv)} was broken on this closed candle, but {_why_txt}. Nothing is recorded.",
                f"Price {_format_price(gr.close_curr)}",
            ]
            _PULLBACK_WATCH_QUEUE.append(
                (gr.pair_name, _dedup, "\n".join(escape_markdown_v2(x) for x in _lines),
                 _side, int(gr.ts_curr))
            )
            queued += 1
    return queued

async def queue_stage_reversal_trigger(sdb: RedisStateStore, pair: str, side: str, ts: int,
        level: Any, stop: Any, price: Any, what: str, div_line: Optional[str], div_off: Optional[str],
        extra: Dict[str, Any], logger_pair: logging.Logger,
        ichi: Optional[bool] = None, quality: Optional[Tuple[bool, str]] = None) -> bool:
    """Reversal heads-up for a signal of the Elliott stage (Elliott Wave 3 / 5 pullback reversal candle, Elliott ABC)
    whose ONLY missing condition on its candle is the shared trend gate (the gate that holds the
    regular alert back). Same rules and the same message as send_reversal_trigger (REVERSAL_TRIGGER_MODE,
    never recorded, shared dedup claim per pair, side and candle, shared per-run cap, one-trade rule,
    divergence off-switch via div_off), queued for flush_pullback_watch. level / stop are the signal
    candle's high / low (SELL: low / high). Returns True when queued. Never raises into the caller."""
    mode = str(cfg.REVERSAL_TRIGGER_MODE)
    if mode == "off" or cfg.DRY_RUN_MODE or not sdb or sdb.degraded:
        return False
    for _v in (level, stop):
        if isinstance(_v, bool) or not isinstance(_v, (int, float)) or not np.isfinite(_v) or _v <= 0:
            logger_pair.warning(f"[{pair}] reversal {side.upper()} heads-up not sent: bad levels {level!r}/{stop!r}")
            return False
    _extra = dict(extra)
    _extra.update({"level": float(level), "stop_level": float(stop)})
    if ichi is not None:
        _extra["ichi_ok"] = bool(ichi)      # HEADSUP_ICHIMOKU_FILTER test on this candle (None = filter off / not checked)
    if mode == "shadow":
        _extra["div_off"] = div_off
        await sdb.log_candidate_event(pair, "reversal_trigger", side, int(ts), "reversal_trigger_shadow", _extra)
        return False
    if div_off:
        logger_pair.info(f"[{pair}] reversal {side.upper()} heads-up not sent: carries the divergence "
                         f"warning and ALERT_DIV_REVERSAL_ENABLED is off")
        await sdb.log_candidate_event(pair, "reversal_trigger", side, int(ts), str(div_off), _extra)
        return False
    if cfg.ENABLE_SINGLE_ACTIVE_TRADE and cfg.ENABLE_WIN_RATE_FILTER:
        _open = await sdb.get_active_trade(pair)
        if _open:
            _extra["open_key"] = _open.get("alert_key")
            await sdb.log_candidate_event(pair, "reversal_trigger", side, int(ts),
                                          "reversal_trigger_suppressed_open_trade", _extra)
            return False
    if not await _headsup_ichi_allows(sdb, pair, side, int(ts), ichi, _extra, logger_pair):
        return False
    if not await _headsup_quality_allows(
            sdb, pair, side, int(ts),
            None if quality is None else bool(quality[0]),
            "" if quality is None else str(quality[1]),
            _extra, logger_pair, kind="reversal_trigger", label="reversal"):
        return False
    if len(_PULLBACK_WATCH_QUEUE) >= int(cfg.PULLBACK_WATCH_MAX_PER_RUN):
        return False
    dedup_key = f"revtrig_{side}_{int(ts)}"
    claim = await sdb.claim_recent_alert(pair, dedup_key, int(ts), window_sec=int(cfg.PULLBACK_WATCH_DEDUP_SEC))
    if claim is not True:
        return False
    is_buy = side == "buy"
    dot = "🔵" if is_buy else "🟣"
    n = int(cfg.PBT_CONFIRM_BARS)
    lines = [
        f"🔁{dot} {pair} — {'BUY' if is_buy else 'SELL'} REVERSAL TRIGGER (heads-up, not an entry yet)",
        f"{what} on the closed candle; the shared trend gate has not agreed yet.",
        f"Early-entry level (your call, not a bot alert): a close {'above' if is_buy else 'below'} {_fmt_level(level)} "
        f"within the next {n} candle{'s' if n > 1 else ''}. The regular alert still waits for the trend gate.",
        f"Void on a close {'below' if is_buy else 'above'} {_fmt_level(stop)}. Price {_format_price(price)}",
    ]
    if _extra.get("pb_first"):
        _deep = _extra.get("deep_retrace")
        lines[1] = (f"{what} on the closed candle, after a {float(_extra.get('depth_atr') or 0):.1f} ATR {'fall' if is_buy else 'rally'}"
                    + (f" that gave back {float(_deep):.0%} of the prior {'rise' if is_buy else 'fall'}." if _deep else "."))
        lines[2] = _pbf_headsup_line(is_buy, level, int(cfg.REVERSAL_PB_CONFIRM_BARS))
    _rev_also = lines[1]
    div_line = without_hidden_line(div_line)
    if div_line:
        if str(div_line).startswith("🚨"):
            lines.insert(0, str(div_line))
            lines[1] = lines[1].replace("🔁", "", 1)
        else:
            lines.append(str(div_line))
    _TRIGGER_PARTS.setdefault((pair, side, int(ts)), {})["rev"] = {
        "key": dedup_key, "lines": list(lines), "also": _rev_also, "buy": is_buy,
        "level_txt": _fmt_level(level), "stop_txt": _fmt_level(stop),
    }
    _PULLBACK_WATCH_QUEUE.append((pair, dedup_key, "\n".join(escape_markdown_v2(x) for x in lines), side, int(ts)))
    return True

async def _log_watch_suppressed(sdb: RedisStateStore, pair: str, context: Dict[str, Any],
                                open_trade: Dict[str, Any], ts: int, logger_pair: logging.Logger,
                                side: Optional[str] = None) -> None:
    """Candidate row for a WATCH held back because a Recorded trade is open on the pair.
    The direction of both is stored, so 'opposite-direction suppression' can be audited
    later (does it predict stop-outs?)."""
    sides = [side] if side else [
        s for s in ("buy", "sell") if context.get(f"pullback_state_{s}") == "exhaustion"]
    for s in sides:
        same = str(open_trade.get("direction", "")).lower() in (("buy", "long") if s == "buy" else ("sell", "short"))
        logger_pair.info(
            f"[{pair}] pullback {s.upper()} WATCH suppressed: {open_trade.get('direction')} trade "
            f"({open_trade.get('alert_key')}) already open")
        await sdb.log_candidate_event(
            pair, "pullback_watch", s, ts, "watch_suppressed_open_trade",
            {"open_direction": open_trade.get("direction"), "open_key": open_trade.get("alert_key"),
             "same_direction": bool(same), "snap": candidate_snapshot(context, ts=ts)})

# ── MTF S/R zone heads-up triggers: notification only, never a trade, never recorded ──────
# (pair, claim name, text, side, candle ts); sent by flush_pullback_watch().
_MTF_TRIGGER_QUEUE: List[Tuple[str, str, str, str, int]] = []
MTF_TRIGGER_LOG_FIELD = "mtfsr_trig"
# Heads-up triggers: one message per pair, zone, side and type per UTC day, resetting at 00:00 UTC.
# The day is part of the claim name and filters the trigger log; this span only cleans the keys up.
MTF_TRIGGER_CLAIM_SEC = 24 * 3600
_MTF_TRIGGER_NAMES = {mtf_sr.BREAKOUT: "BREAKOUT", mtf_sr.RETEST: "RETEST", mtf_sr.BOUNCE: "BOUNCE"}

def _mtf_trigger_day(candle_ts: int) -> int:
    """UTC day of the message: a 15m candle is reported when it closes, so the one closing at
    00:00 UTC already counts for the new day."""
    return (candle_ts + mtf_sr.BAR_SEC) // 86400

def _mtf_trigger_claim(mode: str, side: str, zid: str, day: int) -> str:
    return f"mtfsr:trigger:{mode}:{side}:{zid}:{day}"

def _mtf_trigger_text(pair: str, x: mtf_sr.Hit, close: float) -> str:
    buy = x.side == mtf_sr.BUY
    icon = "🔥🚀" if buy else "🚨☄️"
    end = x.candle_ts + mtf_sr.BAR_SEC
    return "\n".join(escape_markdown_v2(line) for line in (
        f"{icon}{pair} | {x.side.upper()} {_MTF_TRIGGER_NAMES[x.mode]} TRIGGER",
        "Heads-up only: Not Recorded",
        f"{x.tfs} zone {_format_price(x.lo)} – {_format_price(x.hi)} | close {_format_price(close)}",
        f"15m candle closed {format_ist_time(end, '%H:%M IST')}",
    ))

async def _mtf_target_done(sdb: RedisStateStore, pair: str, side: str, ts: int) -> bool:
    day = day_limits.ist_day(ts)
    return any(r.get("dir") == side and r.get("result") == "target" and day_limits.ist_day(r["ts"]) == day
               for r in await day_limits.read_rows(sdb, pair))

async def send_mtf_sr_triggers(pair: str, data_15m: Any, sdb: RedisStateStore,
                               logger_pair: logging.Logger) -> int:
    """Queue this candle's zone triggers for one pair. A side needs its Common Relaxed gate on the
    same candle. Silent while a Recorded trade is open on the pair, and for a direction whose
    target was already hit today. One message per pair, zone, side and type per UTC day.
    Never raises."""
    if not cfg.ENABLE_MTF_SR_ZONE_TRIGGERS or cfg.DRY_RUN_MODE or not sdb or sdb.degraded:
        return 0
    try:
        snap = LEGACY_COMMON_SNAPSHOT.get(pair)
        if snap is None or data_15m is None:
            return 0
        i = int(snap["i15"])
        if i >= len(data_15m.ts) or int(data_15m.ts[i]) != int(snap["ts"]):
            return 0
        ts = int(snap["ts"])
        buy = bool(cfg.ENABLE_MTF_SR_ZONE_TRIGGER_BUY and snap["buy_relaxed"]
                   and not candle_spike_veto(pair, data_15m, i, mtf_sr.BUY)[0])
        sell = bool(cfg.ENABLE_MTF_SR_ZONE_TRIGGER_SELL and snap["sell_relaxed"]
                    and not candle_spike_veto(pair, data_15m, i, mtf_sr.SELL)[0])
        if not (buy or sell):
            return 0
        state = mtf_sr_zone_state(pair, data_15m, i)
        if state is None:
            return 0
        bull, bear, _, prior_leg = detect_reversal_candle_pattern_with_context(data_15m, i)
        limit = Constants.MIN_WICK_RATIO - 1e-9           # strictly under, as for the MTF S/R alerts
        hits = mtf_sr.trigger_hits(
            data_15m.open, data_15m.close, data_15m.high, data_15m.low, data_15m.ts, i, state[0],
            mtf_sr_params(), buy=buy, sell=sell,
            strong_buy=bool((bull and prior_leg == -1) or float(snap["buy_wick_ratio"]) < limit),
            strong_sell=bool((bear and prior_leg == 1) or float(snap["sell_wick_ratio"]) < limit))
        hits = [x for x in hits if _mtf_mode_on(x.mode)]
        if not hits or await sdb.get_active_trade(pair):
            return 0
        done = {s: await _mtf_target_done(sdb, pair, s, ts) for s in {x.side for x in hits}}
        log_key = f"{MTF_TRIGGER_LOG_FIELD}:{pair}"
        day = _mtf_trigger_day(ts)
        log = [v for v in mtf_sr.parse_trigger_log(await sdb.get_metadata(log_key))
               if _mtf_trigger_day(v[5]) == day]
        queued = 0
        for x in hits:
            if done[x.side]:
                continue
            renamed = False
            for old in mtf_sr.renamed_zids(log, x):
                # the old name is taken = that message went out; free = it never did
                name = _mtf_trigger_claim(x.mode, x.side, old, day)
                claim = await sdb.claim_recent_alert(
                    pair, name, ts, window_sec=MTF_TRIGGER_CLAIM_SEC)
                if claim is True:
                    await sdb.release_recent_alert(pair, name)
                else:
                    renamed = True
            if renamed:
                continue
            name = _mtf_trigger_claim(x.mode, x.side, x.zid, day)
            if await sdb.claim_recent_alert(
                    pair, name, ts, window_sec=MTF_TRIGGER_CLAIM_SEC) is not True:
                continue
            log.append([x.zid, x.mode, x.side, x.lo, x.hi, ts])
            _MTF_TRIGGER_QUEUE.append((pair, name, _mtf_trigger_text(pair, x, float(data_15m.close[i])), x.side, ts))
            queued += 1
            logger_pair.info(f"[{pair}] 📐 MTF S/R trigger | {x.mode} {x.side} | zone {x.zid} ({x.tfs})")
        if queued:
            await sdb.set_metadata(log_key, json_dumps(log), ttl=MTF_TRIGGER_CLAIM_SEC)
        return queued
    except Exception as e:
        logger_pair.warning(f"[{pair}] MTF S/R trigger failed (non-fatal): {e!r}")
        return 0

async def flush_pullback_watch(sdb: RedisStateStore, telegram_queue: "TelegramQueue", logger_run: logging.Logger, suppress: bool = False,
    bias_context: Optional[BiasContext] = None) -> int:
    """Send the queued WATCH entries as one (or, if long, a few) messages. A failed
    send or a suppressed flush (kill switch) releases the claims so nothing is lost
    silently. Never raises."""
    items = list(_PULLBACK_WATCH_QUEUE) + list(_MTF_TRIGGER_QUEUE)
    _PULLBACK_WATCH_QUEUE.clear()
    _MTF_TRIGGER_QUEUE.clear()
    parts_by_key: Dict[Tuple[str, str], Tuple[Tuple[str, str, int], Dict[str, Any]]] = {}
    for _pk, _pv in list(_TRIGGER_PARTS.items()):
        if len(_pv) >= 2:
            for _part in _pv.values():
                parts_by_key[(_pk[0], _part["key"])] = (_pk, _pv)
    _TRIGGER_PARTS.clear()
    if parts_by_key:
        # Pullback, hidden-divergence and reversal TRIGGER heads-ups on the same pair / side / candle are ONE heads-up.
        merged: List[Tuple[str, str, str, str, int]] = []
        seen_parts: Set[Tuple[str, str, int]] = set()
        for it in items:
            hit = parts_by_key.get((it[0], it[1]))
            if hit is None:
                merged.append(it)
                continue
            if hit[0] in seen_parts:
                continue
            seen_parts.add(hit[0])
            _hk = (hit[1].get("hid") or hit[1].get("pbt") or hit[1]["rev"])["key"]
            _TRIGGER_EXTRA_KEYS[(it[0], _hk)] = [p["key"] for p in hit[1].values() if p["key"] != _hk]
            merged.append((it[0], _hk, _combine_trigger_parts(hit[1]), it[3], it[4]))
        items = merged
    if not items:
        return 0

    # The real alerts are out by now: a trade may have been recorded on one of these pairs
    # AFTER its WATCH was queued (by the MACD path or by Elliott). Check again, and give the
    # dedup claim back so the WATCH can still be sent once that trade has closed.
    if cfg.ENABLE_SINGLE_ACTIVE_TRADE and cfg.ENABLE_WIN_RATE_FILTER and not sdb.degraded:
        kept: List[Tuple[str, str, str, str, int]] = []
        for it in items:
            _open = None
            try:
                _open = await sdb.get_active_trade(it[0])
            except Exception as e:
                logger_run.debug(f"[{it[0]}] pullback WATCH open-trade re-check failed: {e}")
            if not _open:
                kept.append(it)
                continue
            await _log_watch_suppressed(sdb, it[0], {}, _open, it[4], logger_run, side=it[3])
            try:
                await sdb.release_recent_alert(it[0], it[1])
                for _other in _TRIGGER_EXTRA_KEYS.pop((it[0], it[1]), None) or []:
                    await sdb.release_recent_alert(it[0], _other)
            except Exception as e:
                logger_run.debug(f"[{it[0]}] pullback WATCH claim release failed: {e}")
        items = kept
        if not items:
            return 0
    bias_footer = ""
    if cfg.ENABLE_BIAS_HEADER and bias_context is not None:
        bias_footer = "\n" + _format_bias_header(bias_context)
    # One alert per pair: a heads-up for a pair already alerted on this candle joins its block.
    appended = 0
    if not suppress:
        remaining: List[Tuple[str, str, str, str, int]] = []
        for it in items:
            if await append_to_pair_block(telegram_queue, it[0], it[4], it[2]):
                appended += 1
            else:
                remaining.append(it)
        items = remaining
    chunks: List[List[Tuple[str, str, str, str, int]]] = [[]]
    size = 0
    # Entries of the same pair sit next to each other and share one block (no divider between them).
    items.sort(key=lambda x: (x[0], x[4]))
    for it in items:
        cost = len(it[2]) + len(DIVIDER) + 2
        if chunks[-1] and size + cost > 3700:
            chunks.append([])
            size = 0
        chunks[-1].append(it)
        size += cost
    sent = 0
    for chunk in chunks:
        if not chunk:
            continue
        ok = False
        if not suppress:
            try:
                _ts = max(int(it[4]) for it in chunk)
                _datetime_line = (
                    f"📆  {escape_markdown_v2(format_ist_time(_ts, '%d-%m-%Y'))}" + " " * 24
                    + f"⏰ {escape_markdown_v2(format_ist_time(_ts, '%H:%M IST'))}")
                _blocks: Dict[Tuple[str, int], str] = {}
                for it in chunk:
                    _k = (it[0], int(it[4]))
                    _blocks[_k] = f"{_blocks[_k]}\n{it[2]}" if _k in _blocks else it[2]
                _msg = "\n".join(b + "\n" + DIVIDER for b in _blocks.values()) + bias_footer + "\n" + _datetime_line
                ok = bool(await telegram_queue.send(_msg))
            except Exception as e:
                logger_run.warning(f"pullback WATCH send failed: {e}")
        if ok:
            sent += len(chunk)
        else:
            for it in chunk:
                try:
                    await sdb.release_recent_alert(it[0], it[1])
                    for _other in _TRIGGER_EXTRA_KEYS.pop((it[0], it[1]), None) or []:
                        await sdb.release_recent_alert(it[0], _other)
                except Exception as e:
                    logger_run.debug(f"[{it[0]}] pullback WATCH claim release failed: {e}")
    _TRIGGER_EXTRA_KEYS.clear()
    return sent + appended

async def _eval_alerts(gr: GateResult, data_5m: PriceData, data_daily: Optional[Dict[str, np.ndarray]],
    reference_time: int, sdb: RedisStateStore, correlation_id: str, logger_pair: logging.Logger,
    disabled_alert_keys: Optional[Set[str]] = None,
    last_processed: Union[int, None, object] = _SENTINEL_UNSET,
) -> Union[Tuple[Dict[str, Any], Dict[str, bool], List[Tuple[str, str, str]]], Tuple[str, Dict[str, Any]], Tuple[str, Dict[str, Any], None], None]:
    pair_name = gr.pair_name
    i15 = gr.i15
    
    # ── CRITICAL FIX: Skip if this exact candle was already processed ──
    if last_processed is _SENTINEL_UNSET:
        last_processed = await sdb.get_last_processed_candle_ts(pair_name)
    if last_processed == gr.ts_curr:
        logger_pair.debug(f"[{pair_name}] Candle {gr.ts_curr} already processed — skipping")
        return pair_name, {
            "state": "SKIPPED_ALREADY_PROCESSED",
            "ts": int(time.time()),
            "summary": {
                "alerts": 0,
                "future_cloud": "neutral",
                "hist_rma": 0.0,
                "suppression": f"Already processed candle {gr.ts_curr}"
            }
        }, None
    
    data_15m = gr.data_15m
    close_curr = gr.close_curr
    close_prev = gr.close_prev
    is_green, is_red = gr.is_green, gr.is_red
    is_valid_for_buy, is_valid_for_sell = gr.is_valid_for_buy, gr.is_valid_for_sell
    buy_wick_ratio, sell_wick_ratio = gr.buy_wick_ratio, gr.sell_wick_ratio
    rma50_15_val, rma200_5_val = gr.rma50_15_val, gr.rma200_5_val
    cloud_up, cloud_down = gr.cloud_up, gr.cloud_down
    cloud_upper_val, cloud_lower_val = gr.cloud_upper_val, gr.cloud_lower_val
    cloud_upper_prev, cloud_lower_prev = gr.cloud_upper_prev, gr.cloud_lower_prev
    gaussian_gate_ok_buy, gaussian_gate_ok_sell = gr.gaussian_gate_ok_buy, gr.gaussian_gate_ok_sell
    cloud_group_ok_buy, cloud_group_ok_sell = gr.cloud_group_ok_buy, gr.cloud_group_ok_sell
    tk_conversion_curr, tk_conversion_prev = gr.tk_conversion_curr, gr.tk_conversion_prev
    tk_base_curr, tk_base_prev = gr.tk_base_curr, gr.tk_base_prev
    momentum_osc_ok_buy, momentum_osc_ok_sell = gr.momentum_osc_ok_buy, gr.momentum_osc_ok_sell
    momentum_osc_curr = gr.momentum_osc_curr
    oscillator_group_ok_buy, oscillator_group_ok_sell = gr.oscillator_group_ok_buy, gr.oscillator_group_ok_sell
    ppo_gate_arr, ppo_gate_signal_arr = gr.ppo_gate_arr, gr.ppo_gate_signal_arr
    ppo_gate_curr, ppo_gate_prev = gr.ppo_gate_curr, gr.ppo_gate_prev
    ppo_gate_sig_curr, ppo_gate_sig_prev = gr.ppo_gate_sig_curr, gr.ppo_gate_sig_prev
    rsi_guard_smooth_curr, rsi_guard_ema_curr = gr.rsi_guard_smooth_curr, gr.rsi_guard_ema_curr
    rma_cloud_fast_curr = gr.rma_cloud_fast_curr
    rma_cloud_slow_curr = gr.rma_cloud_slow_curr
    rma_cloud_ok_buy, rma_cloud_ok_sell = gr.rma_cloud_ok_buy, gr.rma_cloud_ok_sell
    trend_gate_ok_buy, trend_gate_ok_sell = gr.trend_gate_ok_buy, gr.trend_gate_ok_sell
    adx_adaptive_threshold = gr.adx_adaptive_threshold
    momentum_count = gr.momentum_count
    effective_cpr_ok = gr.effective_cpr_ok
    cpr_min_pct_move = gr.cpr_min_pct_move
    move_from_prev_close_ok = gr.move_from_prev_close_ok
    buy_common, sell_common = gr.buy_common, gr.sell_common
    buy_trend_common, sell_trend_common = gr.buy_trend_common, gr.sell_trend_common
    buy_trend_common_relaxed, sell_trend_common_relaxed = gr.buy_trend_common_relaxed, gr.sell_trend_common_relaxed
    close_prev_invalid = gr.close_prev_invalid
    momentum_cross_up, momentum_cross_down = gr.momentum_cross_up, gr.momentum_cross_down
    gaussian_cross_up, gaussian_cross_down = gr.gaussian_cross_up, gr.gaussian_cross_down
    try:
        alert_indicators = await asyncio.to_thread(
            calculate_alert_indicators_numpy, data_15m.as_dict(), data_5m.as_dict(), data_daily, reference_time
        )
        if alert_indicators is None:
            logger_pair.error(f"Skipping {pair_name}: alert indicators failed")
            return None

        indicators = IndicatorCache.from_dicts(gr.gate_indicators, alert_indicators)

        critical_indicators = ["ppo", "ppo_signal", "smooth_rsi", "smooth_rsi_ema"]
        is_valid, msg = validate_indicators_dict(indicators.as_dict(), critical_indicators)
        if not is_valid:
            logger_pair.warning(f"Skipping {pair_name}: {msg}")
            return None

        ppo = indicators.ppo
        ppo_signal = indicators.ppo_signal
        smooth_rsi = indicators.smooth_rsi
        smooth_rsi_ema = indicators.smooth_rsi_ema
        assert ppo is not None and ppo_signal is not None and smooth_rsi is not None and smooth_rsi_ema is not None
        vwap = indicators.vwap
        hist_rma = indicators.hist_rma
        assert hist_rma is not None
        piv = indicators.pivots or {}

        ppo_sig_curr = ppo_signal[i15]
        ppo_sig_prev = ppo_signal[i15 - 1] if i15 >= 1 else ppo_signal[i15]
        ppo_curr = ppo[i15]
        ppo_prev = ppo[i15 - 1] if i15 >= 1 else ppo[i15]
        ppohist_curr = ppo_gate_curr - ppo_gate_sig_curr
        rsi_curr = smooth_rsi[i15]
        rsi_prev = smooth_rsi[i15 - 1] if i15 >= 1 else smooth_rsi[i15]
        rsi_ema_curr = smooth_rsi_ema[i15]
        rsi_ema_prev = smooth_rsi_ema[i15 - 1] if i15 >= 1 else smooth_rsi_ema[i15]

        vwap_enabled = cfg.ENABLE_VWAP
        vwap_available = False
        vwap_curr = None
        vwap_prev = None
        if vwap_enabled and not close_prev_invalid and vwap is not None and len(vwap) > i15:
            try:
                vwap_curr = vwap[i15]
                vwap_prev = vwap[i15 - 1] if i15 >= 1 else vwap[i15]
                if (not np.isnan(vwap_curr) and not np.isnan(vwap_prev)
                        and vwap_curr > 0 and vwap_prev > 0):
                    vwap_available = True
                    if cfg.DEBUG_MODE:
                        logger_pair.debug(
                            f"[{pair_name}] VWAP OK: curr={vwap_curr:.4f}, prev={vwap_prev:.4f}"
                        )
                else:
                    if cfg.DEBUG_MODE:
                        logger_pair.debug(
                            f"[{pair_name}] VWAP invalid: curr={vwap_curr}, prev={vwap_prev}"
                        )
                    vwap_curr = None
                    vwap_prev = None
            except (IndexError, TypeError) as e:
                logger_pair.warning(f"[{pair_name}] VWAP access error: {e}")
                vwap_curr = None
                vwap_prev = None
        else:
            if vwap_enabled and cfg.DEBUG_MODE:
                logger_pair.debug(
                    f"[{pair_name}] VWAP unavailable: enabled={vwap_enabled}, "
                    f"vwap_is_none={vwap is None}, "
                    f"len={len(vwap) if vwap is not None else 0}, i15={i15}"
                )

        # Reversal-candle pattern is detected once, unconditionally, so that
        (reversal_bullish, reversal_bearish, reversal_pattern_name, reversal_prior_leg_direction) = detect_reversal_candle_pattern_with_context(data_15m, i15)


        # Shared "wick ratio OR strong reversal candle" condition, and the
        #   *_common_wick         = strict trend/volatility gate (buy_trend_common) + wick-or-pattern
        #   *_common_relaxed_wick = relaxed gate (buy_trend_common_relaxed, no volatility filter) + wick-or-pattern
        wick_or_pattern_buy = bool(buy_wick_ratio <= Constants.MIN_WICK_RATIO or reversal_bullish)
        wick_or_pattern_sell = bool(sell_wick_ratio <= Constants.MIN_WICK_RATIO or reversal_bearish)
        buy_common_wick = bool(buy_trend_common and wick_or_pattern_buy)
        sell_common_wick = bool(sell_trend_common and wick_or_pattern_sell)
        buy_common_relaxed_wick = bool(buy_trend_common_relaxed and wick_or_pattern_buy)
        sell_common_relaxed_wick = bool(sell_trend_common_relaxed and wick_or_pattern_sell)

        # EARLY_REVERSAL_MODE: a CONFIRMED pullback-continuation setup (trigger candle closed above the
        # pullback high) inside a trend whose relaxed gate was ON within the last
        # EARLY_REVERSAL_TREND_MEMORY_BARS candles lets the reversal alerts fire without waiting for the
        # clouds / oscillators / Ichimoku to re-align (unless EARLY_REVERSAL_ICHIMOKU asks for the cloud test on
        # this candle). Only used where the normal relaxed gate is closed.
        buy_early_ok = sell_early_ok = False
        if cfg.EARLY_REVERSAL_MODE != "off" and gr.atr_short_arr is not None:
            try:
                _er_ppohist = np.asarray(ppo_gate_arr, dtype=float) - np.asarray(ppo_gate_signal_arr, dtype=float)
                for _er_side, _er_buy, _er_trend, _er_relaxed, _er_rev in (
                    ("buy", True, gr.early_trend_buy, buy_trend_common_relaxed, reversal_bullish),
                    ("sell", False, gr.early_trend_sell, sell_trend_common_relaxed, reversal_bearish),
                ):
                    if _er_relaxed or not _er_trend:
                        continue
                    if cfg.EARLY_REVERSAL_ICHIMOKU:
                        # Cloud test on THIS candle (the relaxed-gate memory above only needs one earlier candle).
                        try:
                            _er_gi = gr.gate_indicators
                            if not _headsup_ichi_state(
                                    _er_buy, gr.close_curr, _er_gi["ichimoku_cloud_upper"][i15],
                                    _er_gi["ichimoku_cloud_lower"][i15], _er_gi["ichimoku_future_green"][i15],
                                    _er_gi["ichimoku_future_red"][i15]):
                                continue
                        except Exception:
                            continue
                    _er_state, _ = _pullback_continuation_state(
                        data_15m.open, data_15m.high, data_15m.low, data_15m.close, data_15m.ts,
                        gr.atr_short_arr, _er_ppohist, smooth_rsi, i15, _er_buy, True, cfg,
                        reversal_now=bool(_er_rev),
                    )
                    if _er_state == "confirmed":
                        if _er_buy:
                            buy_early_ok = True
                        else:
                            sell_early_ok = True
            except Exception as _er_err:
                logger_pair.warning(f"[{pair_name}] early-reversal state failed: {_er_err}", exc_info=cfg.DEBUG_MODE)
        # The relaxed + wick verdict without the oscillator group, for the families configured so.
        buy_no_osc_wick = bool(gr.buy_relaxed_no_osc and wick_or_pattern_buy)
        sell_no_osc_wick = bool(gr.sell_relaxed_no_osc and wick_or_pattern_sell)
        fib_osc = bool(cfg.FIB_REVERSAL_REQUIRE_OSC_GROUP)
        fib_gate_buy = buy_common_relaxed_wick if fib_osc else buy_no_osc_wick
        fib_gate_sell = sell_common_relaxed_wick if fib_osc else sell_no_osc_wick
        # Strong Reversal and Hidden Divergence: relaxed gate with or without the oscillator group.
        strong_osc = bool(cfg.STRONG_REVERSAL_REQUIRE_OSC_GROUP)
        strong_open_buy = bool(buy_trend_common_relaxed if strong_osc else gr.buy_relaxed_no_osc)
        strong_open_sell = bool(sell_trend_common_relaxed if strong_osc else gr.sell_relaxed_no_osc)
        # The reversal candle already passed the pattern test; optionally do not ask it of the breakout candle.
        strong_no_wick = bool(cfg.REVERSAL_PB_FIRST_MODE == "live" and not cfg.STRONG_REVERSAL_BREAKOUT_NEEDS_WICK)
        strong_gate_buy = bool((strong_open_buy or buy_early_ok) and (wick_or_pattern_buy or strong_no_wick))
        strong_gate_sell = bool((strong_open_sell or sell_early_ok) and (wick_or_pattern_sell or strong_no_wick))
        hidden_osc = bool(cfg.HIDDEN_DIV_REQUIRE_OSC_GROUP)
        hidden_gate_buy = buy_common_relaxed_wick if hidden_osc else buy_no_osc_wick
        hidden_gate_sell = sell_common_relaxed_wick if hidden_osc else sell_no_osc_wick
        buy_early_wick = bool(buy_early_ok and wick_or_pattern_buy)
        sell_early_wick = bool(sell_early_ok and wick_or_pattern_sell)
        # Publish the early-reversal verdict for the modules that read the legacy snapshot
        # (gates.legacy_common_wick_check). Same candle only; pure bookkeeping.
        _snap_er = LEGACY_COMMON_SNAPSHOT.get(pair_name)
        if _snap_er is not None and _snap_er.get("i15") == i15:
            _snap_er["early_buy"] = bool(buy_early_ok)
            _snap_er["early_sell"] = bool(sell_early_ok)
        hist_curr = hist_rma[i15]
        hist_m1 = hist_rma[i15 - 1] if i15 >= 1 else 0.0
        hist_m2 = hist_rma[i15 - 2] if i15 >= 2 else 0.0
        hist_m3 = hist_rma[i15 - 3] if i15 >= 3 else 0.0

        ppohist_m1 = (ppo_gate_arr[i15-1] - ppo_gate_signal_arr[i15-1]) if i15 >= 1 else 0.0
        ppohist_m2 = (ppo_gate_arr[i15-2] - ppo_gate_signal_arr[i15-2]) if i15 >= 2 else 0.0
        ppohist_m3 = (ppo_gate_arr[i15-3] - ppo_gate_signal_arr[i15-3]) if i15 >= 3 else 0.0

        MIN_HIST_RMA_BARS_VALID = cfg.HIST_RMA_SLOW * 3
        has_valid_hist_rma = (
            cfg.ENABLE_HIST_RMA and
            i15 >= MIN_HIST_RMA_BARS_VALID and
            not np.isnan(hist_curr) and not np.isnan(hist_m1) and
            not np.isnan(hist_m2) and not np.isnan(hist_m3)
        )

        if not has_valid_hist_rma and cfg.DEBUG_MODE and cfg.ENABLE_HIST_RMA:
            skip_reason = (
                "Hist RMA warmup" if i15 < MIN_HIST_RMA_BARS_VALID
                else f"Hist RMA NaN (idx={i15})"
            )
            logger_pair.debug(f"Skipping Hist RMA alerts: {skip_reason}")

        if not has_valid_hist_rma:
            hist_reversal_buy = False
            hist_reversal_sell = False
        else:
            hist_reversal_buy = (buy_common_wick and hist_curr > 0 and hist_m3 > hist_m2 > hist_m1 and hist_curr > hist_m1)
            hist_reversal_sell = (sell_common_wick and hist_curr < 0 and hist_m3 < hist_m2 < hist_m1 and hist_curr < hist_m1)

        min_ppohist_bars_valid = cfg.PPO_GATE_SLOW + cfg.PPO_GATE_SIGNAL + cfg.PPOHIST_WARMUP_BUFFER_BARS
        has_valid_ppohist = (
            cfg.ENABLE_PPO_GATE and
            i15 >= min_ppohist_bars_valid and
            not np.isnan(ppohist_curr) and not np.isnan(ppohist_m1) and
            not np.isnan(ppohist_m2) and not np.isnan(ppohist_m3)
        )
        if not has_valid_ppohist:
            ppohist_reversal_buy = False
            ppohist_reversal_sell = False
        else:
            ppohist_reversal_buy = (buy_common_wick and ppohist_curr > 0 and ppohist_m3 > ppohist_m2 > ppohist_m1 and ppohist_curr > ppohist_m1)
            ppohist_reversal_sell = (sell_common_wick and ppohist_curr < 0 and ppohist_m3 < ppohist_m2 < ppohist_m1 and ppohist_curr < ppohist_m1)

        if cfg.ENABLE_STRONG_REVERSAL_ALERT:
            strong_reversal_buy = bool((strong_open_buy or buy_early_ok) and reversal_bullish and reversal_prior_leg_direction == -1)
            strong_reversal_sell = bool((strong_open_sell or sell_early_ok) and reversal_bearish and reversal_prior_leg_direction == 1)
        else:
            strong_reversal_buy, strong_reversal_sell = False, False

        momentum_cross_buy, momentum_cross_sell = False, False
        momentum_cross_reason = None
        if cfg.ENABLE_MOMENTUM_CROSS_ALERT:
            momentum_cross_buy = bool(buy_common_relaxed_wick and momentum_cross_up)
            momentum_cross_sell = bool(sell_common_relaxed_wick and momentum_cross_down)

            if momentum_cross_buy:
                momentum_cross_reason = f"Momentum Oscillator crossed above 0 ({cfg.MOMENTUM_CROSS_TF})"
            elif momentum_cross_sell:
                momentum_cross_reason = f"Momentum Oscillator crossed below 0 ({cfg.MOMENTUM_CROSS_TF})"

        gaussian_cross_buy, gaussian_cross_sell = False, False
        gaussian_cross_reason = None
        if cfg.ENABLE_GAUSSIAN_CROSS_ALERT:
            gaussian_cross_buy = bool(buy_common_relaxed_wick and gaussian_cross_up)
            gaussian_cross_sell = bool(sell_common_relaxed_wick and gaussian_cross_down)

            if gaussian_cross_buy:
                gaussian_cross_reason = f"Price reclaimed Gaussian line (bullish, {cfg.GAUSSIAN_CROSS_TF})"
            elif gaussian_cross_sell:
                gaussian_cross_reason = f"Price lost Gaussian line (bearish, {cfg.GAUSSIAN_CROSS_TF})"

        # ── Line retests (21 EMA / VWAP / Dynamic Flow / Cirrus): crossover -> retest -> breakout ──
        # Detection is ema21_alerts.detect_signals (conditions unchanged, incl. the legacy common-wick
        # gate); a signal exists only when the breakout is the last closed candle. Each signal is then an
        # ordinary alert key: it goes through the same checks, state, divergence / exhaustion handling,
        # dispatch and message as every other alert.
        retest_flags: Dict[str, bool] = {k: False for k in RETEST_KEYS}
        retest_text: Dict[str, str] = {}
        if _enabled_retest_lines():
            try:
                for _sg in await asyncio.to_thread(_detect_line_retests, pair_name, data_15m, data_5m, i15):
                    retest_flags[_sg.key] = True
                    retest_text[_sg.key] = _retest_alert_text(_sg)
            except Exception as _rt_exc:
                logger_pair.warning(f"[{pair_name}] line retest evaluation failed: {_rt_exc!r}")

        # ── MTF S/R zones: the candle filters here, the events once the marks are read ──
        # Gaussian 45m, Ichimoku cloud and CPR are this candle's gate verdicts; candle = green with a
        # strong bullish reversal pattern OR an upper wick strictly under 20% (mirrored for SELL).
        mtf_buy = mtf_sell = False
        if cfg.ENABLE_MTF_SR_ALERTS:
            _mtf_open_buy, _mtf_open_sell = mtf_sr_filters_open(pair_name, i15)
            mtf_buy = bool(_mtf_open_buy and is_green and (
                (reversal_bullish and reversal_prior_leg_direction == -1)
                or buy_wick_ratio < Constants.MIN_WICK_RATIO - 1e-9))
            mtf_sell = bool(_mtf_open_sell and is_red and (
                (reversal_bearish and reversal_prior_leg_direction == 1)
                or sell_wick_ratio < Constants.MIN_WICK_RATIO - 1e-9))
        # ── PDH / PDL retest: effective CPR is the only gate; candle = colour + strong reversal
        # pattern OR wick strictly under 20% ──
        _pd_open_buy, _pd_open_sell = pdhl_filters_open(pair_name, i15)
        pdh_buy = bool(_pd_open_buy and is_green and (
            (reversal_bullish and reversal_prior_leg_direction == -1)
            or buy_wick_ratio < Constants.MIN_WICK_RATIO - 1e-9))
        pdl_sell = bool(_pd_open_sell and is_red and (
            (reversal_bearish and reversal_prior_leg_direction == 1)
            or sell_wick_ratio < Constants.MIN_WICK_RATIO - 1e-9))
        mtf_state: Optional[MtfState] = None
        if mtf_buy or mtf_sell or cfg.ENABLE_MTF_SR_ZONE_BLOCK:
            mtf_state = await asyncio.to_thread(mtf_sr_zone_state, pair_name, data_15m, i15)
            if mtf_state is None:
                logger_pair.warning(f"[{pair_name}] MTF S/R zones unavailable: no S/R events, no zone block")
        pullback_confirm_buy, pullback_confirm_sell = False, False
        pullback_confirm_reason = None

        if cfg.ENABLE_PULLBACK_CONFIRM_ALERT:
            pullback_confirm_buy = bool(buy_common_relaxed_wick and gr.pbt_confirm_buy)
            pullback_confirm_sell = bool(sell_common_relaxed_wick and gr.pbt_confirm_sell)
            _pbc = gr.pbt_confirm_buy if pullback_confirm_buy else gr.pbt_confirm_sell if pullback_confirm_sell else None
            if _pbc:
                _pbc_buy = bool(_pbc.get("is_buy"))
                pullback_confirm_reason = (
                    f"Trigger candle {format_ist_time(_pbc['ts'], '%H:%M')} "
                    f"({'closed above the previous red candle high' if _pbc.get('kind') == 'negates_prev' and _pbc_buy else 'closed below the previous green candle low' if _pbc.get('kind') == 'negates_prev' else 'strong reversal candle'}) "
                    f"after a {_pbc.get('retrace', 0) * 100:.0f}% / {_pbc.get('depth_atr', 0):.1f} ATR pullback; "
                    f"its {'high' if _pbc_buy else 'low'} {_fmt_level(_pbc['level'])} broken {_pbc.get('bars_after')} candle(s) later "
                    f"(void beyond {_fmt_level(_pbc['stop_level'])})")
        pullback_confirm_blocked: Dict[str, Dict[str, Any]] = {}
        if cfg.ENABLE_PULLBACK_CONFIRM_ALERT:
            for _pbs, _pbc_raw, _pbc_ok in (("buy", gr.pbt_confirm_buy, pullback_confirm_buy),
                                            ("sell", gr.pbt_confirm_sell, pullback_confirm_sell)):
                if not _pbc_raw or _pbc_ok:
                    continue
                _pb_why = "gate"
                try:
                    _pb_why = legacy_common_wick_check(pair_name, data_15m, i15)[_pbs][1] or "gate"
                except Exception as _pbw_err:
                    logger_pair.debug(f"[{pair_name}] pullback blocked-reason lookup failed: {_pbw_err}")
                pullback_confirm_blocked[_pbs] = {
                    "why": str(_pb_why), "level": _pbc_raw.get("level"), "trigger_ts": _pbc_raw.get("ts"),
                    "bars_after": _pbc_raw.get("bars_after"),
                }
        hidden_div_buy, hidden_div_sell = False, False
        hidden_div_reason: Optional[str] = None
        hid_scan_buy: Optional[Dict[str, Any]] = None
        hid_scan_sell: Optional[Dict[str, Any]] = None
        hidden_div_blocked: Dict[str, Dict[str, Any]] = {}
        if cfg.ENABLE_HIDDEN_DIV_ALERT and cfg.HIDDEN_DIV_MODE != "off" and gr.atr_short_arr is not None:
            try:
                _hs_ppohist = np.asarray(ppo, dtype=float) - np.asarray(ppo_signal, dtype=float)

                def _hs_rev(_k: int) -> Tuple[bool, bool]:
                    _b, _s, _n, _l = detect_reversal_candle_pattern_with_context(data_15m, int(_k))
                    return bool(_b), bool(_s)

                for _hs_buy, _hs_ok in ((True, hidden_gate_buy), (False, hidden_gate_sell)):
                    _hs_side = "buy" if _hs_buy else "sell"
                    _hs_scan = _hidden_div_trigger_scan(
                        data_15m.open, data_15m.high, data_15m.low, data_15m.close, data_15m.ts,
                        gr.atr_short_arr, _hs_ppohist, smooth_rsi, i15, _hs_buy, cfg, _hs_rev,
                        want_fresh=bool(cfg.HIDDEN_DIV_SEND_TRIGGER), vol=data_15m.volume,
                        mom=_div_momentum(data_15m.high, data_15m.low, data_15m.close))
                    if _hs_buy:
                        hid_scan_buy = _hs_scan
                    else:
                        hid_scan_sell = _hs_scan
                    _hs_conf = _hs_scan.get("confirmed")
                    if not _hs_conf:
                        continue
                    if _hs_ok:
                        if _hs_buy:
                            hidden_div_buy = True
                        else:
                            hidden_div_sell = True
                        _hs_osc = "+".join(n for n, f in (("PPO", _hs_conf.get("ppo_div")), ("RSI", _hs_conf.get("rsi_div")), ("momentum", _hs_conf.get("mom_div")),
                                                          ("volume", _hs_conf.get("vol_vote"))) if f)
                        hidden_div_reason = (
                            f"Hidden {'bullish' if _hs_buy else 'bearish'} divergence ({_hs_osc}, "
                            f"{'higher low' if _hs_buy else 'lower high'} {_hs_conf.get('age')} candles old); trigger candle "
                            f"{format_ist_time(_hs_conf['ts'], '%H:%M')} "
                            f"({'closed beyond the previous opposite candle' if _hs_conf.get('kind') == 'negates_prev' else 'strong reversal candle'}); "
                            f"its {'high' if _hs_buy else 'low'} {_fmt_level(_hs_conf['level'])} broken {_hs_conf.get('bars_after')} candle(s) later "
                            f"(void beyond {_fmt_level(_hs_conf['stop_level'])})")
                    else:
                        _hs_why = "gate"
                        try:
                            _hs_why = legacy_common_wick_check(
                                pair_name, data_15m, i15, osc_group=hidden_osc)[_hs_side][1] or "gate"
                        except Exception as _hsw_err:
                            logger_pair.debug(f"[{pair_name}] hidden divergence blocked-reason lookup failed: {_hsw_err}")
                        hidden_div_blocked[_hs_side] = {"why": str(_hs_why), "level": _hs_conf.get("level"), "trigger_ts": _hs_conf.get("ts")}
            except Exception as _hs_err:
                logger_pair.warning(f"[{pair_name}] hidden divergence scan failed: {_hs_err}", exc_info=cfg.DEBUG_MODE)
                hidden_div_buy = hidden_div_sell = False
                hid_scan_buy = hid_scan_sell = None
                hidden_div_blocked = {}

        fib_reversal_buy, fib_reversal_sell = False, False
        fib_reversal_reason = None
        fib_reversal_votes_buy = fib_reversal_votes_sell = None

        if cfg.ENABLE_FIB_REVERSAL_ALERT:
            if fib_gate_buy or buy_early_wick:
                vote_ok_buy, passed_buy, fib_reversal_votes_buy = _fib_reversal_confluence_vote(
                    data_15m.high, data_15m.low, data_15m.close, data_15m.volume, indicators.volume_ema,
                    smooth_rsi, ppo, i15, True, cfg, wick_or_pattern_buy,
                )
                fib_reversal_buy = bool(vote_ok_buy)
                if fib_reversal_buy:
                    passed_names = ", ".join(k for k, v in fib_reversal_votes_buy.items() if v)
                    fib_reversal_reason = f"Fib pivot reversal | {passed_buy}/4 confluence ({passed_names})"

            if fib_gate_sell or sell_early_wick:
                vote_ok_sell, passed_sell, fib_reversal_votes_sell = _fib_reversal_confluence_vote(
                    data_15m.high, data_15m.low, data_15m.close, data_15m.volume, indicators.volume_ema,
                    smooth_rsi, ppo, i15, False, cfg, wick_or_pattern_sell,
                )
                fib_reversal_sell = bool(vote_ok_sell)
                if fib_reversal_sell:
                    passed_names = ", ".join(k for k, v in fib_reversal_votes_sell.items() if v)
                    fib_reversal_reason = f"Fib pivot reversal | {passed_sell}/4 confluence ({passed_names})"

        tl_flags: Dict[str, bool] = {
            "tl_break_buy": False, "tl_break_sell": False,
            "tl_bounce_buy": False, "tl_bounce_sell": False,
            "tl_retest_buy": False, "tl_retest_sell": False,
        }
        if cfg.ENABLE_TRENDLINE_ALERTS and gr.tl_events:
            _tl_osc_buy = bool(ppo_curr < Constants.PPO_SIGNAL_CROSS_MAX_BUY or rsi_curr < Constants.RSI_SIGNAL_CROSS_MAX_BUY)
            _tl_osc_sell = bool(ppo_curr > Constants.PPO_SIGNAL_CROSS_MIN_SELL or rsi_curr > Constants.RSI_SIGNAL_CROSS_MIN_SELL)
            for _tl_key in tl_flags:
                if not gr.tl_events.get(_tl_key):
                    continue
                if _tl_key.endswith("_buy"):
                    tl_flags[_tl_key] = bool(buy_common_relaxed_wick and _tl_osc_buy)
                else:
                    tl_flags[_tl_key] = bool(sell_common_relaxed_wick and _tl_osc_sell)

        values_to_check = {
            'ppo_curr': ppo_curr, 'ppo_prev': ppo_prev,
            'rsi_curr': rsi_curr, 'rsi_prev': rsi_prev,
            'rsi_ema_curr': rsi_ema_curr, 'rsi_ema_prev': rsi_ema_prev,
            'ppo_sig_curr': ppo_sig_curr, 'ppo_sig_prev': ppo_sig_prev,
        }
        is_valid, msg = validate_indicator_values(values_to_check, list(values_to_check.keys()))
        if not is_valid:
            logger_pair.debug(msg)
            return None

        context = {
            "close_curr": close_curr, "close_prev": close_prev,
            "close_curr_cross": getattr(gr, "close_curr_cross", close_curr),
            "close_prev_cross": getattr(gr, "close_prev_cross", close_prev),
            "ppo_curr": ppo_curr, "ppo_prev": ppo_prev,
            "ppo_sig_curr": ppo_sig_curr, "ppo_sig_prev": ppo_sig_prev,
            "rsi_curr": rsi_curr, "rsi_prev": rsi_prev,
            "rsi_ema_curr": rsi_ema_curr, "rsi_ema_prev": rsi_ema_prev,
            "vwap_curr": vwap_curr, "vwap_prev": vwap_prev,
            "hist_curr": hist_curr, "hist_m1": hist_m1, "hist_m2": hist_m2, "hist_m3": hist_m3,
            "hist_reversal_buy": hist_reversal_buy, "hist_reversal_sell": hist_reversal_sell,
            "rma50_15_val": rma50_15_val, "rma200_5_val": rma200_5_val,
            "ppo_gate_curr": ppo_gate_curr, "ppo_gate_prev": ppo_gate_prev,
            "ppo_gate_sig_curr": ppo_gate_sig_curr, "ppo_gate_sig_prev": ppo_gate_sig_prev,
            "rsi_guard_smooth_curr": rsi_guard_smooth_curr, "rsi_guard_ema_curr": rsi_guard_ema_curr,
            "trend_gate_ok_buy": trend_gate_ok_buy, "trend_gate_ok_sell": trend_gate_ok_sell,
            "cloud_up": cloud_up, "cloud_down": cloud_down,
            "cloud_upper_curr": cloud_upper_val, "cloud_upper_prev": cloud_upper_prev,
            "cloud_lower_curr": cloud_lower_val, "cloud_lower_prev": cloud_lower_prev,
            "momentum_osc_ok_buy": momentum_osc_ok_buy, "momentum_osc_ok_sell": momentum_osc_ok_sell,
            "momentum_osc_curr": momentum_osc_curr,
            "tk_conversion_curr": tk_conversion_curr, "tk_conversion_prev": tk_conversion_prev, "tk_base_curr": tk_base_curr, "tk_base_prev": tk_base_prev,
            "rma_cloud_ok_buy": rma_cloud_ok_buy, "rma_cloud_ok_sell": rma_cloud_ok_sell,
            "rma_cloud_fast_curr": rma_cloud_fast_curr, "rma_cloud_slow_curr": rma_cloud_slow_curr,
            "gaussian_gate_ok_buy": gaussian_gate_ok_buy, "gaussian_gate_ok_sell": gaussian_gate_ok_sell, 
            "cloud_group_ok_buy": cloud_group_ok_buy, "cloud_group_ok_sell": cloud_group_ok_sell,
            "oscillator_group_ok_buy": oscillator_group_ok_buy, "oscillator_group_ok_sell": oscillator_group_ok_sell,
            "buy_common": buy_common, "sell_common": sell_common,
            "buy_trend_common": buy_trend_common, "sell_trend_common": sell_trend_common,
            "buy_trend_common_relaxed": buy_trend_common_relaxed, "sell_trend_common_relaxed": sell_trend_common_relaxed,
            "buy_early_ok": buy_early_ok, "sell_early_ok": sell_early_ok,
            "buy_early_wick": buy_early_wick, "sell_early_wick": sell_early_wick,
            "wick_or_pattern_buy": wick_or_pattern_buy, "wick_or_pattern_sell": wick_or_pattern_sell,
            "buy_common_wick": buy_common_wick, "sell_common_wick": sell_common_wick,
            "buy_common_relaxed_wick": buy_common_relaxed_wick, "sell_common_relaxed_wick": sell_common_relaxed_wick,
            "strong_gate_buy": strong_gate_buy, "strong_gate_sell": strong_gate_sell,
            "buy_no_osc_wick": buy_no_osc_wick, "sell_no_osc_wick": sell_no_osc_wick,
            "vwap_available": vwap_available,
            "vwap_enabled": cfg.ENABLE_VWAP and vwap_available,
            "ppohist_curr": ppohist_curr, "ppohist_m1": ppohist_m1,
            "ppohist_m2": ppohist_m2, "ppohist_m3": ppohist_m3,
            "ppohist_reversal_buy": ppohist_reversal_buy, "ppohist_reversal_sell": ppohist_reversal_sell,
            "adx_adaptive_threshold": adx_adaptive_threshold,
            "buy_wick_ratio": buy_wick_ratio,
            "sell_wick_ratio": sell_wick_ratio,
            "is_green": is_green, "is_red": is_red,
            "pivots": piv if piv else {},
            "pivot_suppressions": [],
            "nr_cpr": indicators.nr_cpr,
            "cpr_ok": effective_cpr_ok,
            "momentum_count": momentum_count,
            "move_from_prev_close_ok": move_from_prev_close_ok, 
            "cpr_min_pct_move": cpr_min_pct_move,
            "strong_reversal_buy": strong_reversal_buy, "strong_reversal_sell": strong_reversal_sell,
            "reversal_pattern_name": reversal_pattern_name,
            "reversal_bullish": reversal_bullish, "reversal_bearish": reversal_bearish,
            "fib_reversal_buy": fib_reversal_buy, "fib_reversal_sell": fib_reversal_sell,
            "fib_reversal_reason": fib_reversal_reason,
            **tl_flags,
            "tl_reasons": gr.tl_reasons or {},
            "momentum_cross_buy": momentum_cross_buy, "momentum_cross_sell": momentum_cross_sell,
            "momentum_cross_reason": momentum_cross_reason,
            "gaussian_cross_buy": gaussian_cross_buy, "gaussian_cross_sell": gaussian_cross_sell,
            "gaussian_cross_reason": gaussian_cross_reason,
            **retest_flags,
            "line_retest_text": retest_text,
            "pullback_confirm_buy": pullback_confirm_buy, "pullback_confirm_sell": pullback_confirm_sell,
            "pullback_confirm_reason": pullback_confirm_reason,
            "pbt_trigger_buy": gr.pbt_trigger_buy, "pbt_trigger_sell": gr.pbt_trigger_sell,
            "pbt_confirm_blocked": pullback_confirm_blocked,
            "hidden_div_buy": hidden_div_buy, "hidden_div_sell": hidden_div_sell,
            "hidden_div_reason": hidden_div_reason,
            "hid_scan_buy": hid_scan_buy, "hid_scan_sell": hid_scan_sell,
            "hid_confirm_blocked": hidden_div_blocked,
        }
        context["pullback_state_buy"] = context["pullback_state_sell"] = "none"
        context["pullback_info_buy"] = context["pullback_info_sell"] = {}
        if cfg.ENABLE_PULLBACK_CONTINUATION and gr.atr_short_arr is not None:
            try:
                _pb_ppohist = np.asarray(ppo_gate_arr, dtype=float) - np.asarray(ppo_gate_signal_arr, dtype=float)
                for _side, _is_buy, _trend, _rev in (
                    ("buy", True, buy_trend_common_relaxed, reversal_bullish),
                    ("sell", False, sell_trend_common_relaxed, reversal_bearish),
                ):
                    _st, _inf = _pullback_continuation_state(
                        data_15m.open, data_15m.high, data_15m.low, data_15m.close, data_15m.ts,
                        gr.atr_short_arr, _pb_ppohist, smooth_rsi, i15, _is_buy, bool(_trend), cfg,
                        reversal_now=bool(_rev),
                    )
                    context[f"pullback_state_{_side}"] = _st
                    context[f"pullback_info_{_side}"] = _inf
            except Exception as _pb_err:
                logger_pair.warning(f"[{pair_name}] pullback state failed: {_pb_err}", exc_info=cfg.DEBUG_MODE)
        context["exhaustion_info_buy"] = context["exhaustion_info_sell"] = {}
        context["exhaustion_veto_buy"] = context["exhaustion_veto_sell"] = False
        if cfg.EXHAUSTION_MODE != "off" and gr.atr_short_arr is not None:
            try:
                _ex_ppohist = np.asarray(ppo_gate_arr, dtype=float) - np.asarray(ppo_gate_signal_arr, dtype=float)
                for _side, _is_buy in (("buy", True), ("sell", False)):
                    _ex_score, _ex_info = _exhaustion_risk(
                        data_15m.open, data_15m.high, data_15m.low, data_15m.close,
                        gr.atr_short_arr, _ex_ppohist, smooth_rsi, i15, _is_buy, cfg,
                    )
                    context[f"exhaustion_info_{_side}"] = _ex_info
                    context[f"exhaustion_veto_{_side}"] = bool(_ex_info.get("veto"))
            except Exception as _ex_err:
                logger_pair.warning(f"[{pair_name}] exhaustion score failed: {_ex_err}", exc_info=cfg.DEBUG_MODE)

        context["div_info_buy"] = context["div_info_sell"] = {}
        if (cfg.DIV_VETO_MODE != "off" or cfg.DIV_REVERSAL_MODE != "off") and gr.atr_short_arr is not None:
            try:
                _dv_ppohist = np.asarray(ppo, dtype=float) - np.asarray(ppo_signal, dtype=float)
                for _side, _is_buy in (("buy", True), ("sell", False)):
                    context[f"div_info_{_side}"] = _divergence_pullback_state(
                        data_15m.open, data_15m.high, data_15m.low, data_15m.close,
                        gr.atr_short_arr, _dv_ppohist, smooth_rsi, i15, _is_buy, cfg, data_15m.volume,
                        _div_momentum(data_15m.high, data_15m.low, data_15m.close),
                    )
            except Exception as _dv_err:
                logger_pair.warning(f"[{pair_name}] divergence state failed: {_dv_err}", exc_info=cfg.DEBUG_MODE)
        context["hid_info_buy"] = context["hid_info_sell"] = {}
        if cfg.HIDDEN_DIV_MODE != "off" and gr.atr_short_arr is not None:
            try:
                _hd_ppohist = np.asarray(ppo, dtype=float) - np.asarray(ppo_signal, dtype=float)
                for _side, _is_buy in (("buy", True), ("sell", False)):
                    context[f"hid_info_{_side}"] = _hidden_divergence_state(
                        data_15m.open, data_15m.high, data_15m.low, data_15m.close,
                        gr.atr_short_arr, _hd_ppohist, smooth_rsi, i15, _is_buy, cfg, data_15m.volume,
                        _div_momentum(data_15m.high, data_15m.low, data_15m.close),
                    )
            except Exception as _hd_err:
                logger_pair.warning(f"[{pair_name}] hidden divergence state failed: {_hd_err}", exc_info=cfg.DEBUG_MODE)
        # Reversal heads-up (REVERSAL_TRIGGER_MODE): the candle is a TURN candle (gates.py) AND at least one
        # reversal family has its RAW event on it, i.e. the setup without its trend / cloud gate. The same
        # raw tests the regular alerts apply, minus the gate that has not agreed yet.
        context["rev_trigger_buy"] = context["rev_trigger_sell"] = None
        if cfg.REVERSAL_TRIGGER_MODE != "off":
            for _side, _is_buy, _turn, _rev, _wop in (
                ("buy", True, gr.rev_turn_buy, reversal_bullish, wick_or_pattern_buy),
                ("sell", False, gr.rev_turn_sell, reversal_bearish, wick_or_pattern_sell),
            ):
                if not _turn:
                    continue
                _fams: List[Dict[str, Any]] = []
                try:
                    if cfg.ENABLE_STRONG_REVERSAL_ALERT and _rev and reversal_prior_leg_direction == (-1 if _is_buy else 1):
                        _fams.append({"family": "strong_reversal", "key": f"strong_reversal_{_side}",
                                      "text": f"Strong Reversal ({reversal_pattern_name})"})
                    if cfg.ENABLE_FIB_REVERSAL_ALERT:
                        _fok, _fpassed, _ = _fib_reversal_confluence_vote(
                            data_15m.high, data_15m.low, data_15m.close, data_15m.volume, indicators.volume_ema,
                            smooth_rsi, ppo, i15, _is_buy, cfg, _wop,
                        )
                        if _fok:
                            _fams.append({"family": "fib_reversal", "key": f"fib_reversal_{_side}",
                                          "text": f"Fib Pivot Reversal ({_fpassed}/4 confluence)"})
                except Exception as _rt_err:
                    logger_pair.warning(f"[{pair_name}] reversal heads-up families failed: {_rt_err}", exc_info=cfg.DEBUG_MODE)
                    _fams = []
                if _fams:
                    context[f"rev_trigger_{_side}"] = {**_turn, "families": _fams}
        # REVERSAL_PB_FIRST_MODE live (pullback-first): the Strong / Fib reversal alerts do not fire on
        # the reversal candle itself. A TURN candle (a considerable fall into it, see _reversal_trigger_at) that
        # carried the family's raw event and was then broken by THIS candle (within REVERSAL_PB_CONFIRM_BARS) releases
        # the alert here; the usual gate / wick / oscillator tests still apply on this candle. What the old
        # same-candle rule would have sent is kept aside (pbf_raw_*) so the dispatch loop can shadow-track it.
        context["pbf_info"] = {}
        if cfg.REVERSAL_PB_FIRST_MODE == "live":
            _pbf_flags = {
                "buy": (("strong_reversal", "strong_reversal_buy"), ("fib_reversal", "fib_reversal_buy")),
                "sell": (("strong_reversal", "strong_reversal_sell"), ("fib_reversal", "fib_reversal_sell")),
            }
            try:
                if gr.atr_short_arr is None:
                    raise ValueError("ATR unavailable")

                def _pbf_rev(_k: int) -> Tuple[bool, bool]:
                    _b, _s, _n, _l = detect_reversal_candle_pattern_with_context(data_15m, int(_k))
                    return bool(_b), bool(_s)

                def _pbf_pat(_t: int, _buy: bool) -> Tuple[bool, str, int]:
                    _b, _s, _n, _l = detect_reversal_candle_pattern_with_context(data_15m, int(_t))
                    return bool(_b if _buy else _s), str(_n or ""), int(_l)

                for _side, _is_buy, _turn_now, _gate_strong, _gate_fib in (
                    ("buy", True, gr.rev_turn_buy, bool(strong_open_buy or buy_early_ok),
                     bool(fib_gate_buy or buy_early_wick)),
                    ("sell", False, gr.rev_turn_sell, bool(strong_open_sell or sell_early_ok),
                     bool(fib_gate_sell or sell_early_wick)),
                ):
                    _raw: Dict[str, Callable[[int], Optional[str]]] = {}
                    if cfg.ENABLE_STRONG_REVERSAL_ALERT:
                        def _raw_strong(_t: int, _buy: bool = _is_buy) -> Optional[str]:
                            _hit, _nm, _leg = _pbf_pat(_t, _buy)
                            return (_nm or "Reversal candle") if (_hit and _leg == (-1 if _buy else 1)) else None
                        _raw["strong_reversal"] = _raw_strong
                    if cfg.ENABLE_FIB_REVERSAL_ALERT:
                        def _raw_fib(_t: int, _buy: bool = _is_buy) -> Optional[str]:
                            _hit, _nm, _leg = _pbf_pat(_t, _buy)
                            _rng = float(data_15m.high[_t]) - float(data_15m.low[_t])
                            if _rng <= 0:
                                return None
                            _body_hi = max(float(data_15m.open[_t]), float(data_15m.close[_t]))
                            _body_lo = min(float(data_15m.open[_t]), float(data_15m.close[_t]))
                            _wick = ((float(data_15m.high[_t]) - _body_hi) if _buy else (_body_lo - float(data_15m.low[_t]))) / _rng
                            _ok, _passed, _votes = _fib_reversal_confluence_vote(
                                data_15m.high, data_15m.low, data_15m.close, data_15m.volume, indicators.volume_ema,
                                smooth_rsi, ppo, int(_t), _buy, cfg, bool(_wick <= Constants.MIN_WICK_RATIO or _hit),
                            )
                            if not _ok:
                                return None
                            return f"Fib pivot reversal | {_passed}/4 confluence ({', '.join(k for k, v in _votes.items() if v)})"
                        _raw["fib_reversal"] = _raw_fib
                    _pbf_res: Dict[str, Dict[str, Any]] = {}
                    if _raw:
                        _pbf_res = await asyncio.to_thread(
                            _reversal_pb_confirm_scan, data_15m.open, data_15m.high, data_15m.low, data_15m.close,
                            data_15m.ts, gr.atr_short_arr, i15, _is_buy, cfg, _pbf_rev, _raw)
                    for _fam, _flag in _pbf_flags[_side]:
                        if _fam not in _raw:
                            continue
                        _old = bool(context.get(_flag))
                        _conf = _fam in _pbf_res
                        _new = bool(_conf and (_gate_strong if _fam == "strong_reversal" else _gate_fib))
                        context[_flag] = _new
                        if _conf:
                            _pbf_i = _pbf_res[_fam]
                            context["pbf_info"][f"{_fam}_{_side}"] = _pbf_i
                            if _fam == "strong_reversal" and not context.get("reversal_pattern_name"):
                                context["reversal_pattern_name"] = _pbf_i["raw"]
                            elif _fam == "fib_reversal":
                                context["fib_reversal_reason"] = _pbf_i["raw"]
                        if _old and not _new and _turn_now:
                            context[f"pbf_raw_{_fam}_{_side}"] = {_flag: True}
            except asyncio.CancelledError:
                raise
            except Exception as _pbf_err:
                # Fail closed: an unconfirmed reversal is never sent when the confirmation could not be computed.
                logger_pair.warning(f"[{pair_name}] pullback-first reversal scan failed: {_pbf_err!r}", exc_info=cfg.DEBUG_MODE)
                for _side in ("buy", "sell"):
                    for _fam, _flag in _pbf_flags[_side]:
                        context[_flag] = False

            fib_reversal_buy = bool(context.get("fib_reversal_buy"))
            fib_reversal_sell = bool(context.get("fib_reversal_sell"))
        # ── Opposing zone: nothing new for a side whose candle closed inside / right next to it ──
        # Heads-ups and research rows are removed here; alerts are held back in the loop below.
        zone_blocked: Dict[str, str] = {}
        for _zs in ("buy", "sell"):
            _zr = zone_block_reason(pair_name, data_15m, i15, _zs)
            if not _zr:
                continue
            zone_blocked[_zs] = _zr
            context[f"pbt_trigger_{_zs}"] = context[f"hid_scan_{_zs}"] = context[f"rev_trigger_{_zs}"] = None
            context[f"pullback_state_{_zs}"] = "none"
            for _zk in ("pbt_confirm_blocked", "hid_confirm_blocked"):
                (context.get(_zk) or {}).pop(_zs, None)
        for _pbs, _pbb in (context.get("pbt_confirm_blocked") or {}).items():
            context.setdefault("pbt_blocked_wick_hits" if _pbb["why"] == "wick" else "pbt_blocked_gate_hits", []).append((
                f"↩️{'🟢' if _pbs == 'buy' else '🔴'} Pullback Trigger {_pbs.upper()}",
                f"Trigger level broken, entry blocked: {_pbb['why']}", f"pullback_confirm_{_pbs}"))
        for _hss, _hsb in (context.get("hid_confirm_blocked") or {}).items():
            context.setdefault("divergence_off_hits", {}).setdefault(
                "hidden_div_wick" if _hsb["why"] == "wick" else "hidden_div_gate", []).append((
                f"🔥{'🟢' if _hss == 'buy' else '🔴'} Hidden Divergence {_hss.upper()}",
                f"Trigger level broken, entry blocked: {_hsb['why']}", f"hidden_div_{_hss}"))
        ppo_ctx = {"curr": ppo_curr, "prev": ppo_prev}
        ppo_sig_ctx = {"curr": ppo_sig_curr, "prev": ppo_sig_prev}
        rsi_ctx = {"curr": rsi_curr, "prev": rsi_prev, "ema_curr": rsi_ema_curr, "ema_prev": rsi_ema_prev}

        alert_keys_to_check = []
        for d in ALERT_DEFINITIONS:
            key = d.key
            requires = d.requires
           
            skip = False
            if "pivots" in requires and (not cfg.ENABLE_PIVOT or not piv or not any(piv.values())):
                skip = True
            elif "strong_reversal" in requires and not cfg.ENABLE_STRONG_REVERSAL_ALERT:
                skip = True
            elif "fib_reversal" in requires and not cfg.ENABLE_FIB_REVERSAL_ALERT:
                skip = True
            elif "trendline" in requires and not cfg.ENABLE_TRENDLINE_ALERTS:
                skip = True
            elif "tl_break" in requires and not cfg.ENABLE_TL_BREAK_ALERT:
                skip = True
            elif "tl_bounce" in requires and not cfg.ENABLE_TL_BOUNCE_ALERT:
                skip = True
            elif "tl_retest" in requires and not cfg.ENABLE_TL_RETEST_ALERT:
                skip = True
            elif "ppo_alerts" in requires and not cfg.ENABLE_PPO_ALERTS:
                skip = True
            elif "rsi_alerts" in requires and not cfg.ENABLE_RSI_ALERTS:
                skip = True
            elif "ppohist" in requires and not cfg.ENABLE_PPOHIST_ALERT:
                skip = True
            elif "ppo" in requires and ppo_ctx is None:
                skip = True
            elif "ppo_signal" in requires and ppo_sig_ctx is None:
                skip = True
            elif "rsi" in requires and rsi_ctx is None:
                skip = True
            
            if not skip:
                alert_keys_to_check.append(key)

        all_redis_alert_keys = list(ALERT_KEYS.values())
        _need_marks = mtf_state is not None and (mtf_buy or mtf_sell)
        if _need_marks or pdh_buy or pdl_sell:
            sr_raw: Dict[str, Optional[str]] = {MTF_SR_MARKS_FIELD: None, **{f: None for f in PDHL_FIRED_FIELD.values()}}
            previous_states = await sdb.batch_get_all_alert_states(pair_name, all_redis_alert_keys, raw_sink=sr_raw)
        else:
            previous_states = await sdb.batch_get_all_alert_states(pair_name, all_redis_alert_keys)
        if pdh_buy or pdl_sell:
            _today = str(gr.ts_curr // pdhl.DAY_SEC)
            for _side, _on in (("buy", pdh_buy), ("sell", pdl_sell)):
                if _on and sr_raw[PDHL_FIRED_FIELD[_side]] != _today:
                    context[PDHL_KEY[_side]] = True
                    context.setdefault("pdhl_text", {})[PDHL_KEY[_side]] = _pdhl_text(pdhl.SETUPS[pair_name], _side)
        if mtf_state is not None and _need_marks:
            try:
                _mtf_apply(context, mtf_state, sr_raw[MTF_SR_MARKS_FIELD], data_15m, i15, buy=mtf_buy, sell=mtf_sell)
            except Exception as _mtf_exc:
                logger_pair.warning(f"[{pair_name}] MTF S/R evaluation failed: {_mtf_exc!r}")

        # disabled_alert_keys is normally pre-loaded once per run by the
        # caller and passed in (identical for every pair, so re-fetching it
        # per pair is pure waste); only fetch here if no caller ever passed it.
        if disabled_alert_keys is None:
            disabled_alert_keys = await sdb.get_disabled_alert_keys()
        # Brain-disabled keys are still evaluated (never dispatched) so the
        # Brain gets fresh post-disable evidence for its re-enable decision.
        _track_disabled = bool(
            disabled_alert_keys
            and getattr(cfg, "ENABLE_BRAIN", False)
            and getattr(cfg, "BRAIN_SHADOW_MODE", True)
            and not cfg.DRY_RUN_MODE
        )
        raw_alerts: List[Tuple[str, str, str]] = []

        # ── Registry for cross-based alerts (same pattern as _build_resets) ─
        _CROSS_HANDLERS: Dict[str, Dict[str, Any]] = {
            "cloud_cross": {
                "keys": {"cloud_cross_up", "cloud_cross_down"},
                "enabled": cfg.ENABLE_CLOUD_CROSS_ALERT,
                "validator": validate_cloud_cross,
                "ctx_args": ("close_prev_cross", "close_curr_cross", "cloud_upper_prev", "cloud_upper_curr",
                             "cloud_lower_prev", "cloud_lower_curr"),
            },
            "tk_conversion": {
                "keys": {"tk_conversion_up", "tk_conversion_down"},
                "enabled": cfg.ENABLE_TK_CONVERSION_CROSS,
                "validator": validate_conversion_cross,
                "ctx_args": ("close_prev_cross", "close_curr_cross", "tk_conversion_prev", "tk_conversion_curr"),
            },
            "kijun_cross": {
                "keys": {"kijun_cross_up", "kijun_cross_down"},
                "enabled": cfg.ENABLE_KIJUN_CROSS,
                "validator": validate_conversion_cross,
                "ctx_args": ("close_prev_cross", "close_curr_cross", "tk_base_prev", "tk_base_curr"),
            },
        }
        for alert_key in alert_keys_to_check:
            def_ = ALERT_DEFINITIONS_MAP.get(alert_key)
            if not def_:
                continue

            _brain_disabled = alert_key in disabled_alert_keys
            if _brain_disabled and not _track_disabled:
                if cfg.DEBUG_MODE:
                    logger_pair.debug(f"Skipping {alert_key}: brain-disabled (underperforming, per-key)")
                continue

            if alert_key in BUY_ALERT_KEYS:
                if not is_green:
                    logger_pair.debug(
                        f"[{pair_name}] 🚫 BLOCKED BUY: {alert_key} on RED candle! "
                        f"O={gr.open_curr:.2f} C={close_curr:.2f}"
                    )
                    continue

                momentum_cross_exception = (alert_key == "momentum_cross_buy" and momentum_cross_buy)
                gaussian_cross_exception = (alert_key == "gaussian_cross_buy" and gaussian_cross_buy)
                retest_exception = ((alert_key in RETEST_KEYS and retest_flags.get(alert_key, False))
                                    or bool(alert_key in EVENT_KEYS and context.get(alert_key)))
                pullback_confirm_exception = (alert_key == "pullback_confirm_buy" and pullback_confirm_buy)
                hidden_div_exception = (alert_key == "hidden_div_buy" and hidden_div_buy)
                fib_reversal_exception = ((alert_key == "fib_reversal_buy" and fib_reversal_buy)
                                          or (alert_key == "strong_reversal_buy" and strong_no_wick
                                              and bool(context.get("strong_reversal_buy"))))
                if not (is_valid_for_buy or reversal_bullish or momentum_cross_exception or gaussian_cross_exception or retest_exception or pullback_confirm_exception or hidden_div_exception or fib_reversal_exception):
                    if cfg.DEBUG_MODE:
                        logger_pair.debug(f"Skipping {alert_key}: not valid for buy (wick/body fail, no reversal pattern)")
                    continue

            if alert_key in SELL_ALERT_KEYS:
                if not is_red:
                    logger_pair.debug(
                        f"[{pair_name}] 🚫 BLOCKED SELL: {alert_key} on GREEN candle! "
                        f"O={gr.open_curr:.2f} C={close_curr:.2f}"
                    )
                    continue
                momentum_cross_exception = (alert_key == "momentum_cross_sell" and momentum_cross_sell)
                gaussian_cross_exception = (alert_key == "gaussian_cross_sell" and gaussian_cross_sell)
                retest_exception = ((alert_key in RETEST_KEYS and retest_flags.get(alert_key, False))
                                    or bool(alert_key in EVENT_KEYS and context.get(alert_key)))
                pullback_confirm_exception = (alert_key == "pullback_confirm_sell" and pullback_confirm_sell)
                hidden_div_exception = (alert_key == "hidden_div_sell" and hidden_div_sell)
                fib_reversal_exception = ((alert_key == "fib_reversal_sell" and fib_reversal_sell)
                                          or (alert_key == "strong_reversal_sell" and strong_no_wick
                                              and bool(context.get("strong_reversal_sell"))))
                if not (is_valid_for_sell or reversal_bearish or momentum_cross_exception or gaussian_cross_exception or retest_exception or pullback_confirm_exception or hidden_div_exception or fib_reversal_exception):
                    if cfg.DEBUG_MODE:
                        logger_pair.debug(f"Skipping {alert_key}: not valid for sell (wick/body fail, no reversal pattern)")
                    continue

            if is_green and alert_key.startswith("pivot_down"):
                logger_pair.debug(
                    f"[{pair_name}] LOGIC ERROR: GREEN candle firing pivot_down '{alert_key}'. "
                    f"Skipping to prevent false alert."
                )
                continue

            if is_red and alert_key.startswith("pivot_up"):
                logger_pair.debug(
                    f"[{pair_name}] LOGIC ERROR: RED candle firing pivot_up '{alert_key}'. "
                    f"Skipping to prevent false alert."
                )
                continue

            key = ALERT_KEYS[alert_key]
            trigger = False

            # ─ Cross-alert dispatch ──
            handled = False
            for handler in _CROSS_HANDLERS.values():
                if alert_key not in handler["keys"]:
                    continue
                if not handler["enabled"]:
                    if cfg.DEBUG_MODE:
                        logger_pair.debug(f"Skipping {alert_key}: cross prerequisite disabled")
                    handled = True
                    break
                try:
                    is_buy_side = alert_key.endswith("_up")
                    args = [context[k] for k in handler["ctx_args"]] + [is_buy_side]
                    valid_cross, cross_reason = handler["validator"](*args)
                    if valid_cross:
                        trigger = def_.check_fn(context, ppo_ctx, ppo_sig_ctx, rsi_ctx)
                    elif cfg.DEBUG_MODE:
                        logger_pair.debug(f"{alert_key} cross check: {cross_reason}")
                except Exception as e:
                    logger_pair.debug(f"{alert_key} cross check failed: {e}", exc_info=True)
                handled = True
                break

            if not handled:
                if alert_key.startswith("pivot_up_") or alert_key.startswith("pivot_down_"):
                    level = alert_key.split("_")[-1]
                    is_buy = alert_key.startswith("pivot_up_")
                    try:
                        valid_cross, reason = get_pivot_alert_info(context, level, is_buy)
                        if not valid_cross and reason and piv:
                             context["pivot_suppressions"].append(f"{alert_key}: {reason}")
                        trigger = def_.check_fn(context, ppo_ctx, ppo_sig_ctx, rsi_ctx)
                    except Exception as e:
                        logger_pair.debug(f"Pivot alert check failed for {alert_key}: {e}", exc_info=True)
                        trigger = False
                else:
                    try:
                        trigger = def_.check_fn(context, ppo_ctx, ppo_sig_ctx, rsi_ctx)
                    except Exception as e:
                        logger_pair.debug(f"Alert check failed for {alert_key}: {e}", exc_info=True)
                        trigger = False
                    _pbf_old = context.get(f"pbf_raw_{alert_key}") if alert_key in _PBF_KEYS else None
                    if (_pbf_old is not None and not trigger and not previous_states.get(key, False)
                            and not _brain_disabled
                            and not zone_blocked.get("buy" if alert_key in BUY_ALERT_KEYS else "sell")):
                        # Pullback-first: the old same-candle rule would have sent this now. It is not sent;
                        # it is shadow-tracked as pb_first_wait so the two rules can be compared.
                        try:
                            _pbf_ctx = {**context, **_pbf_old}
                            if def_.check_fn(_pbf_ctx, ppo_ctx, ppo_sig_ctx, rsi_ctx):
                                context.setdefault("divergence_off_hits", {}).setdefault("pb_first_wait", []).append(
                                    (def_.title, def_.extra_fn(_pbf_ctx, ppo_ctx, ppo_sig_ctx, rsi_ctx, None) or "", def_.key))
                        except Exception as _pbw_err:
                            logger_pair.debug(f"pullback-first wait check failed for {alert_key}: {_pbw_err}")

            # S/R zone events are de-duplicated by their own marks, and a second zone may
            # qualify on the very next candle, so the ACTIVE state must not hold them back.
            if trigger and alert_key not in MTF_SR_KEYS:
                _zb_side = "buy" if alert_key in BUY_ALERT_KEYS else "sell"
                if _zb_side in zone_blocked:
                    # Not sent, not recorded, not shadowed.
                    logger_pair.info(f"[{pair_name}] ⛔ {alert_key} held back: {zone_blocked[_zb_side]}")
                    continue
            if trigger and (alert_key in EVENT_KEYS or alert_key in RETEST_KEYS or alert_key.startswith("gaussian_cross_")
                    or not previous_states.get(key, False)):
                extra = ""
                try:
                    base_extra = def_.extra_fn(context, ppo_ctx, ppo_sig_ctx, rsi_ctx, None) or ""
                    extra = base_extra
                except Exception as e:
                    logger_pair.debug(f"Alert extra_fn failed for {alert_key}: {e}", exc_info=cfg.DEBUG_MODE)
                    extra = f"(Error: {str(e)[:100]})"
                _pbf_x = (context.get("pbf_info") or {}).get(alert_key)
                if _pbf_x:
                    _pbf_b = alert_key in BUY_ALERT_KEYS
                    try:
                        extra = (f"{extra} | " if extra else "") + (
                            f"Pullback-first: reversal candle {format_ist_time(_pbf_x['ts'], '%H:%M')} after a "
                            f"{float(_pbf_x['depth_atr']):.1f} ATR {'fall' if _pbf_b else 'rise'}; its "
                            f"{'high' if _pbf_b else 'low'} {_fmt_level(_pbf_x['level'])} broken {_pbf_x['bars_after']} "
                            f"candle(s) later (void beyond {_fmt_level(_pbf_x['stop_level'])})")
                    except Exception as _pbx_err:
                        logger_pair.debug(f"pullback-first text failed for {alert_key}: {_pbx_err}")

                if (cfg.ENABLE_PULLBACK_CONTINUATION and cfg.PULLBACK_REQUIRE_CONFIRMED
                        and alert_key in _PULLBACK_HOST_KEYS):
                    _pb_side = "buy" if alert_key in BUY_ALERT_KEYS else "sell"
                    if context.get(f"pullback_state_{_pb_side}") != "confirmed":
                        if cfg.DEBUG_MODE:
                            logger_pair.debug(f"Skipping {alert_key}: pullback not confirmed "
                                              f"(state={context.get(f'pullback_state_{_pb_side}')})")
                        if not _brain_disabled:
                            # Shadow-tracked at dispatch as "pullback_unconfirmed" so the
                            # gate's effect can be measured instead of invisible.
                            context.setdefault("pullback_unconfirmed_hits", []).append(
                                (def_.title, extra, def_.key)
                            )
                        continue

                if alert_key in _EARLY_REVERSAL_KEYS:
                    _er_s = "buy" if alert_key in BUY_ALERT_KEYS else "sell"
                    _er_open = context.get("buy_trend_common_relaxed" if _er_s == "buy" else "sell_trend_common_relaxed")
                    _er_fam_free = ((alert_key.startswith("fib_reversal") and not cfg.FIB_REVERSAL_REQUIRE_OSC_GROUP)
                                    or (alert_key.startswith("strong_reversal") and not cfg.STRONG_REVERSAL_REQUIRE_OSC_GROUP))
                    if _er_fam_free:
                        _er_open = gr.buy_relaxed_no_osc if _er_s == "buy" else gr.sell_relaxed_no_osc
                    if context.get(f"{_er_s}_early_ok") and not _er_open and cfg.EARLY_REVERSAL_MODE == "shadow":
                        # Fired only because of the early path and the mode is shadow: never sent,
                        # shadow-tracked at dispatch as "early_reversal" so its outcomes can be measured.
                        if not _brain_disabled:
                            context.setdefault("early_reversal_hits", []).append(
                                (def_.title, extra, def_.key)
                            )
                        continue

                if exhaustion_vetoes(context, alert_key):
                    _ex_side = "buy" if alert_key in BUY_ALERT_KEYS else "sell"

                    if cfg.DEBUG_MODE:
                        logger_pair.debug(f"Skipping {alert_key}: late-trend exhaustion "
                                          f"{(context.get(f'exhaustion_info_{_ex_side}') or {}).get('reasons')}")
                    if not _brain_disabled:
                        # Shadow-tracked at dispatch as "exhaustion_veto" so the
                        # veto's effect is measured, not invisible.
                        context.setdefault("exhaustion_veto_hits", []).append(
                            (def_.title, extra, def_.key)
                        )
                    continue

                if divergence_vetoes(context, alert_key):
                    _dv_side = "buy" if alert_key in BUY_ALERT_KEYS else "sell"
                    if cfg.DEBUG_MODE:
                        logger_pair.debug(f"Skipping {alert_key}: divergence-led pullback "
                                          f"{context.get(f'div_info_{_dv_side}')}")
                    if not _brain_disabled:
                        context.setdefault("divergence_veto_hits", []).append(
                            (def_.title, extra, def_.key)
                        )
                    continue

                if reversal_divergence_blocks(context, alert_key):
                    if cfg.DEBUG_MODE:
                        logger_pair.debug(f"Skipping {alert_key}: reversal has no confirming divergence")
                    if not _brain_disabled:
                        context.setdefault("reversal_div_hits", []).append(
                            (def_.title, extra, def_.key)
                        )
                    continue
                _dv_off = div_off_reason(context, alert_key)
                if _dv_off:
                    if cfg.DEBUG_MODE:
                        logger_pair.debug(f"Skipping {alert_key}: {_dv_off} (divergence off-switch)")
                    if not _brain_disabled:
                        context.setdefault("divergence_off_hits", {}).setdefault(_dv_off, []).append(
                            (def_.title, extra, def_.key)
                        )
                    continue
                if alert_key.startswith("hidden_div_") and not cfg.HIDDEN_DIV_DELIVER:
                    # Hidden-divergence alert in shadow: never sent, shadow-tracked at dispatch as
                    # "hidden_div_shadow" so its results can be reviewed before it goes live.
                    if not _brain_disabled:
                        context.setdefault("divergence_off_hits", {}).setdefault("hidden_div_shadow", []).append(
                            (def_.title, extra, def_.key)
                        )
                    continue
                if alert_key.startswith("tl_") and cfg.TRENDLINE_SHADOW_MODE:
                    # Trendline shadow mode: never sent; shadow-tracked at dispatch
                    # as "trendline_shadow" so results can be reviewed before going live.
                    if not _brain_disabled:
                        context.setdefault("trendline_shadow_hits", []).append(
                            (def_.title, extra, def_.key)
                        )
                    continue

                if _brain_disabled:
                    # Never dispatched: handed to the dispatch stage, which
                    # shadow-tracks it as "brain_disabled".
                    context.setdefault("brain_disabled_hits", []).append(
                        (def_.title, extra, def_.key)
                    )
                    continue
                raw_alerts.append((def_.title, extra, def_.key))
                
                if cfg.DEBUG_MODE:
                    logger_pair.debug(
                        f"✅ Alert FIRED: {alert_key} | "
                        f"buy_common={buy_common} sell_common={sell_common} | "
                        f"Candle: O={gr.open_curr:.2f} C={close_curr:.2f}"
                    )

        conditional_states = previous_states   
        return context, conditional_states, raw_alerts

    except asyncio.CancelledError:
        logger_pair.warning(f"Evaluation cancelled for {pair_name}")
        raise

    except RuntimeError as e:
        logger_pair.critical(f"🚨 INVARIANT VIOLATION in {pair_name}: {e}")
        return pair_name, {
            "state": "INVARIANT_VIOLATION",
            "ts": int(time.time()),
            "summary": {
                "alerts": 0,
                "future_cloud": "neutral",
                "hist_rma": 0.0,
                "error": str(e)
            }
        }
    except Exception as e:
        logger_pair.exception(
            f"❌ Error in _eval_alerts for {pair_name}: {e} | Correlation: {correlation_id}"
        )
        return None

def _pct_returns(closes: np.ndarray) -> np.ndarray:
    """Simple bar-over-bar percent returns. Empty/too-short input -> empty array."""
    if closes is None or len(closes) < 2:
        return np.array([])
    prior = closes[:-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        returns = np.diff(closes) / prior
    return returns[np.isfinite(returns)]

def rolling_correlation(alt_returns: np.ndarray, btc_returns: np.ndarray, window: int = 20) -> float:
    """Pearson correlation of the last `window` 15m bar-returns. NaN if either
    series is shorter than `window` or has ~zero variance (corrcoef undefined)."""
    if len(alt_returns) < window or len(btc_returns) < window:
        return float("nan")
    a, b = alt_returns[-window:], btc_returns[-window:]
    if np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])

async def _confirm_alert_candle_once(fetcher: DataFetcher, symbol: str, pair_name: str, ts_curr: int, cached_snapshot: CandleSnapshot, is_green: bool, is_red: bool, reference_time: int, logger_pair: logging.Logger) -> Tuple[Optional[bool], Optional[bool]]:
    """Run the candle re-confirmation and the mark-price check concurrently.

    Returns (reconfirmed, mark_agrees) with the same meaning the two sequential
    calls had: mark_agrees is only meaningful when reconfirmed is True and is
    reported as None otherwise, so callers' branch order is unchanged. Costs at
    most one wasted mark request on the (rare) repaint path, and saves one full
    HTTP round-trip on every alert that goes out."""
    reconfirmed, mark_agrees = await asyncio.gather(
        confirm_candle_unchanged(
            fetcher, symbol, pair_name, ts_curr, cached_snapshot, reference_time, logger_pair
        ),
        verify_mark_price_agrees(
            fetcher, pair_name, ts_curr, is_green, is_red, reference_time, logger_pair
        ),
        return_exceptions=True,
    )
    if isinstance(reconfirmed, BaseException):
        raise reconfirmed                      # same as the old sequential await
    if reconfirmed is not True:
        return reconfirmed, None               # old code never evaluated mark here
    if isinstance(mark_agrees, BaseException):
        raise mark_agrees                      # old code raised when reconfirmed was True
    return reconfirmed, mark_agrees

# An inconclusive confirmation (fetch error, candle not yet listed, mark price
# unavailable) is retried inside the run. The bot evaluates each 15m candle
# exactly once, so giving up on the first blip loses that signal for good.
CONFIRM_RETRY_ATTEMPTS = 3
CONFIRM_RETRY_DELAY_SEC = 3.0

async def _confirm_alert_candle(fetcher: DataFetcher, symbol: str, pair_name: str, ts_curr: int, cached_snapshot: CandleSnapshot, is_green: bool, is_red: bool, reference_time: int, logger_pair: logging.Logger) -> Tuple[Optional[bool], Optional[bool]]:
    """_confirm_alert_candle_once with bounded in-run retries. Only an
    inconclusive result (None) is retried; True/False answers return at once."""
    reconfirmed: Optional[bool] = None
    mark_agrees: Optional[bool] = None
    for attempt in range(1, CONFIRM_RETRY_ATTEMPTS + 1):
        reconfirmed, mark_agrees = await _confirm_alert_candle_once(
            fetcher, symbol, pair_name, ts_curr, cached_snapshot,
            is_green, is_red, reference_time, logger_pair,
        )
        inconclusive = reconfirmed is None or (reconfirmed is True and mark_agrees is None)
        if not inconclusive:
            break
        if attempt < CONFIRM_RETRY_ATTEMPTS:
            logger_pair.warning(
                f"[{pair_name}] Confirmation inconclusive (attempt {attempt}/"
                f"{CONFIRM_RETRY_ATTEMPTS}) — retrying in "
                f"{CONFIRM_RETRY_DELAY_SEC * attempt:.0f}s"
            )
            await asyncio.sleep(CONFIRM_RETRY_DELAY_SEC * attempt)
    return reconfirmed, mark_agrees

async def _notify_unconfirmed_signal(telegram_queue: "TelegramQueue", pair_name: str, alerts_to_send: List[Tuple[str, str, str]], ts_curr: int, reason: str, logger_pair: logging.Logger) -> None:
    """Tell the user a signal fired but could not be verified. This is NOT an
    alert: it carries no entry, records no outcome, marks no ACTIVE state and
    never feeds the heat gate. It exists so a signal lost to an exchange-data
    outage is visible instead of silent."""
    if cfg.DRY_RUN_MODE or not getattr(cfg, "ENABLE_UNCONFIRMED_SIGNAL_NOTICE", True):
        return
    side = "BUY" if alerts_to_send and alerts_to_send[0][2] in BUY_ALERT_KEYS else "SELL"
    text = (
        f"⚠️ UNCONFIRMED signal (not an alert, no trade recorded)\n"
        f"{pair_name} {side} — candle {format_ist_time(ts_curr, '%H:%M')} IST\n"
        f"Could not verify the candle ({reason}) after {CONFIRM_RETRY_ATTEMPTS} tries. "
        f"Check the chart yourself before acting."
    )
    try:
        await telegram_queue.send(escape_markdown_v2(text))
    except Exception as e:
        logger_pair.warning(f"[{pair_name}] Unconfirmed-signal notice failed: {e}")

async def _apply_and_dispatch_alerts(gr: GateResult, context: Dict[str, Any], conditional_states: Dict[str, bool],
    raw_alerts: List[Tuple[str, str, str]], sdb: RedisStateStore, telegram_queue: TelegramQueue,
    fetcher: DataFetcher, symbol: str, correlation_id: str, logger_pair: logging.Logger,
    alerts_sent_ref: List[int], alerts_sent_lock: asyncio.Lock, max_alerts_per_run: int,
    data_5m: PriceData,
    confluence_score_buy: Optional[float] = None, confluence_total_buy: Optional[float] = None,
    confluence_votes_buy: Optional[Dict[str, bool]] = None,
    confluence_score_sell: Optional[float] = None, confluence_total_sell: Optional[float] = None,
    confluence_votes_sell: Optional[Dict[str, bool]] = None,
    macro_context: Optional[BtcMacroContext] = None,
    cluster_context: Optional[ClusterContext] = None,
    bias_context: Optional[BiasContext] = None,
    calibration_curves: Optional[Dict[str, Any]] = None,
    ml_market_state_model: Optional[Dict[str, Any]] = None,
    ml_calibration_curve: Optional[Dict[str, Any]] = None,
    brain_engine: Optional[Any] = None,
    batch_mode: bool = False,
    pair_thresholds: Optional[Dict[str, float]] = None,
    open_positions_run: Union[List[Dict[str, Any]], None, object] = _SENTINEL_UNSET,
    last_processed: Union[int, None, object] = _SENTINEL_UNSET,
    kill_switch_active_run: Union[bool, object] = _SENTINEL_UNSET,
) -> Optional[Tuple[str, Dict[str, Any], Optional[AlertPayload]]]:
    def _confluence_for(alert_key: str) -> Tuple[Optional[float], Optional[float], Optional[Dict[str, bool]]]:
        if alert_key in BUY_ALERT_KEYS:
            return confluence_score_buy, confluence_total_buy, confluence_votes_buy
        return confluence_score_sell, confluence_total_sell, confluence_votes_sell

    pair_name = gr.pair_name
    _, ts_curr, reference_time = gr.i15, gr.ts_curr, gr.reference_time
    _disabled_hits = context.pop("brain_disabled_hits", None) or []
    _pb_hits = context.pop("pullback_unconfirmed_hits", None) or []
    _tl_hits = context.pop("trendline_shadow_hits", None) or []
    _ex_hits = context.pop("exhaustion_veto_hits", None) or []
    _dv_hits = context.pop("divergence_veto_hits", None) or []
    _rd_hits = context.pop("reversal_div_hits", None) or []
    _do_hits = context.pop("divergence_off_hits", None) or {}
    _pbg_hits = context.pop("pbt_blocked_gate_hits", None) or []
    _pbw_hits = context.pop("pbt_blocked_wick_hits", None) or []
    _er_hits = context.pop("early_reversal_hits", None) or []

    # ── Global 15m candle-spike guard (ALL families) ──
    # BUY invalid when the last closed 15m candle rose more than
    # CANDLE_SPIKE_GUARD_PCT % vs the previous closed close; SELL when it fell
    # more than that. Dropped HERE, before any send / Recorded row / shadow
    # row / candidate row / dedup claim is produced for it.
    if cfg.ENABLE_CANDLE_SPIKE_GUARD or cfg.ENABLE_DAY_LIMITS:
        _spike_buy, _spike_pct = candle_spike_veto(pair_name, gr.data_15m, gr.i15, "buy")
        _spike_sell, _ = candle_spike_veto(pair_name, gr.data_15m, gr.i15, "sell")
        if _spike_buy or _spike_sell:
            def _spiked(alert_key: str) -> bool:
                return _spike_buy if alert_key in BUY_ALERT_KEYS else _spike_sell
            _spike_dropped = [k for _, _, k in raw_alerts if _spiked(k)]
            raw_alerts = [t for t in raw_alerts if not _spiked(t[2])]
            _disabled_hits = [t for t in _disabled_hits if not _spiked(t[2])]
            _pb_hits = [t for t in _pb_hits if not _spiked(t[2])]
            _tl_hits = [t for t in _tl_hits if not _spiked(t[2])]
            _ex_hits = [t for t in _ex_hits if not _spiked(t[2])]
            _dv_hits = [t for t in _dv_hits if not _spiked(t[2])]
            _rd_hits = [t for t in _rd_hits if not _spiked(t[2])]
            _pbg_hits = [t for t in _pbg_hits if not _spiked(t[2])]
            _pbw_hits = [t for t in _pbw_hits if not _spiked(t[2])]
            _er_hits = [t for t in _er_hits if not _spiked(t[2])]
            _do_hits = {r: [t for t in lst if not _spiked(t[2])] for r, lst in _do_hits.items()}
            logger_pair.log(
                logging.INFO if _spike_dropped else logging.DEBUG,
                f"[{pair_name}] candle-spike guard / daily limit: 15m move {_spike_pct or 0.0:+.2f}% "
                f"(threshold {float(cfg.CANDLE_SPIKE_GUARD_PCT):.2f}%) — "
                f"{len(_spike_dropped)} signal(s) invalidated, not sent/recorded/shadowed"
                + (f": {', '.join(_spike_dropped)}" if _spike_dropped else "")
            )

    async def _persist_resets_when_blocked() -> None:
        """ACTIVE->INACTIVE resets are edge-triggered (they fire only on the
        cross-flip candle). The kill-switch / heat-gate returns below happen
        before the normal reset step, so a flip during a block would leave the
        key ACTIVE and silently swallow the next same-direction cross."""
        try:
            _resets = _build_resets(pair_name, context, conditional_states)
            if _resets:
                await sdb.atomic_batch_update(_resets)
        except Exception as e:
            logger_pair.warning(f"[{pair_name}] Reset persist on blocked path failed: {e}")

    if kill_switch_mode() == "live" and sdb and not sdb.degraded and sdb._redis:
        if kill_switch_active_run is _SENTINEL_UNSET:
            try:
                is_active = bool(await sdb._safe_redis_op(
                    lambda: _rc(sdb._redis).exists(KILL_SWITCH_KEY),
                    2.0, "kill_switch_poll",
                ))
            except Exception:
                is_active = False
        else:
            is_active = bool(kill_switch_active_run)
        if is_active:
            logger_pair.warning(f"[{pair_name}] Kill switch active — dispatch blocked")
            await _persist_resets_when_blocked()
            return pair_name, {
                "state": "KILL_SWITCH",
                "ts": int(time.time()),
                "summary": {"alerts": 0, "future_cloud": "neutral",
                            "hist_rma": 0.0, "suppression": "kill switch active"},
            }, None

    if cfg.ENABLE_PORTFOLIO_HEAT_GATE and sdb and not sdb.degraded and sdb._redis:
        # open_positions is normally pre-loaded once per run by the caller
        # and passed in — it doesn't change while the bot loops through
        # pairs, so a per-pair GET is pure waste. Only fetch here if no
        # caller ever passed it.
        open_positions: List[Dict[str, Any]]
        if open_positions_run is _SENTINEL_UNSET:
            open_positions = await load_open_positions(
                sdb, float(cfg.PORTFOLIO_POSITION_MAX_AGE_MIN) * 60.0,
                source=cfg.PORTFOLIO_POSITION_SOURCE,
            )
        else:
            open_positions = cast(List[Dict[str, Any]], open_positions_run or [])

        direction = "buy" if gr.buy_common else ("sell" if gr.sell_common else None)
        if direction:
            verdict = engine.portfolio_heat_check(
                open_positions, pair_name, direction,
                max_concurrent=cfg.MAX_CONCURRENT_POSITIONS,
                max_net_directional=cfg.MAX_NET_DIRECTIONAL_POSITIONS,
                max_same_direction_pct=cfg.PORTFOLIO_MAX_SAME_DIRECTION_PCT,
            )     
            if verdict["blocked"]:
                logger_pair.info(f"[{pair_name}] portfolio_heat: {verdict['reason']}")
                await _record_counterfactual_block(
                    sdb, pair_name, raw_alerts, ts_curr, gr.close_curr,
                    block_reason="portfolio_heat",
                    confluence_scores={ak: _confluence_for(ak) for _, _, ak in raw_alerts},
                    gr=gr, context=context,

                    logger_pair=logger_pair,
                )
                await _persist_resets_when_blocked()
                return pair_name, {
                    "state": "PORTFOLIO_HEAT",
                    "ts": int(time.time()),
                    "summary": {"alerts": 0, "future_cloud": "neutral",
                                "hist_rma": 0.0,
                                "suppression": f"portfolio_heat: {verdict['reason']}"},
                }, None

    # ── CRITICAL FIX: Skip if this exact candle was already processed ──
    if last_processed is _SENTINEL_UNSET:
        last_processed = await sdb.get_last_processed_candle_ts(pair_name)

    if last_processed == ts_curr:
        logger_pair.debug(f"[{pair_name}] Candle {ts_curr} already processed — skipping dispatch")
        return pair_name, {
            "state": "SKIPPED_ALREADY_PROCESSED",
            "ts": int(time.time()),
            "summary": {
                "alerts": 0,
                "future_cloud": "green" if gr.cloud_up else "red" if gr.cloud_down else "neutral",
                "hist_rma": 0.0,
                "suppression": f"Already processed candle {ts_curr}"
            }
        }, None
    
    data_15m = gr.data_15m
    candle_info = gr.candle_info
    o, h, l, c = gr.o, gr.h, gr.l, gr.c
    close_curr, close_prev = gr.close_curr, gr.close_prev
    is_green, is_red = gr.is_green, gr.is_red
    is_valid_for_buy, is_valid_for_sell = gr.is_valid_for_buy, gr.is_valid_for_sell
    base_buy_trend, base_sell_trend = gr.base_buy_trend, gr.base_sell_trend
    cloud_up, cloud_down = gr.cloud_up, gr.cloud_down
    gaussian_gate_ok_buy, gaussian_gate_ok_sell = gr.gaussian_gate_ok_buy, gr.gaussian_gate_ok_sell
    confirmation_buy, confirmation_sell = gr.confirmation_buy, gr.confirmation_sell
    cloud_group_ok_buy, cloud_group_ok_sell = gr.cloud_group_ok_buy, gr.cloud_group_ok_sell
    tk_conversion_curr, tk_conversion_prev = gr.tk_conversion_curr, gr.tk_conversion_prev
    tk_base_curr, tk_base_prev = gr.tk_base_curr, gr.tk_base_prev
    oscillator_group_ok_buy, oscillator_group_ok_sell = gr.oscillator_group_ok_buy, gr.oscillator_group_ok_sell
    ppo_gate_curr, ppo_gate_sig_curr = gr.ppo_gate_curr, gr.ppo_gate_sig_curr
    ppo_gate_ok_buy, ppo_gate_ok_sell = gr.ppo_gate_ok_buy, gr.ppo_gate_ok_sell
    rsi_guard_smooth_curr, rsi_guard_ema_curr = gr.rsi_guard_smooth_curr, gr.rsi_guard_ema_curr
    rsi_guard_ok_buy, rsi_guard_ok_sell = gr.rsi_guard_ok_buy, gr.rsi_guard_ok_sell
    rma_cloud_fast_curr = gr.rma_cloud_fast_curr
    rma_cloud_slow_curr = gr.rma_cloud_slow_curr
    rma_cloud_ok_buy, rma_cloud_ok_sell = gr.rma_cloud_ok_buy, gr.rma_cloud_ok_sell
    adx_val, adx_adaptive_threshold, adx_ok = gr.adx_val, gr.adx_adaptive_threshold, gr.adx_ok
    rvol_ok = gr.rvol_ok
    ppo_static_level = Constants.PPO_CROSS_STATIC
    ppo_cross_level = Constants.PPO_CROSS_LEVEL
    buy_common, sell_common = gr.buy_common, gr.sell_common
    hist_curr, hist_m1, hist_m2, hist_m3 = context["hist_curr"], context["hist_m1"], context["hist_m2"], context["hist_m3"]
    hist_reversal_buy, hist_reversal_sell = context["hist_reversal_buy"], context["hist_reversal_sell"]
    ppo_curr, ppo_prev = context["ppo_curr"], context["ppo_prev"]
    rsi_curr, rsi_prev = context["rsi_curr"], context["rsi_prev"]
    rsi_ema_curr, rsi_ema_prev = context["rsi_ema_curr"], context["rsi_ema_prev"]

    all_state_changes = []
    try:
        resets_to_apply = _build_resets(pair_name, context, conditional_states)
        all_state_changes.extend(resets_to_apply)

        pivot_count = sum(1 for _, _, k in raw_alerts if k.startswith("pivot_"))
        if pivot_count > 3:
            logger_pair.warning(
                f"Limiting pivot alerts for {pair_name}: {pivot_count} triggered, keeping 3"
            )
            pivot_alerts = [(t, e, k) for t, e, k in raw_alerts if k.startswith("pivot_")][:3]
            other_alerts = [(t, e, k) for t, e, k in raw_alerts if not k.startswith("pivot_")]
            capped_alerts = other_alerts + pivot_alerts
        else:
            capped_alerts = raw_alerts

        alerts_to_send = capped_alerts[:cfg.MAX_ALERTS_PER_PAIR]
        if _er_hits:
            # Early-reversal candidates are recorded with their confluence score but NOT filtered by
            # it, so the Brain can show which score level (if any) separates winners from losers.
            await _record_counterfactual_block(
                sdb, pair_name, _er_hits[:cfg.MAX_ALERTS_PER_PAIR], ts_curr, close_curr,
                block_reason="early_reversal",
                confluence_scores={ak: _confluence_for(ak) for _, _, ak in _er_hits},
                gr=gr, context=context,
                logger_pair=logger_pair,
            )
        if (_disabled_hits or _pb_hits or _tl_hits or _ex_hits
                or _dv_hits or _rd_hits or _do_hits or _pbg_hits or _pbw_hits):
            _dis_floor = cfg.CONFLUENCE_MIN_ABS_SCORE
            if getattr(cfg, "ENABLE_PAIR_THRESHOLDS", False):
                _pair_floor = (
                    pair_thresholds.get(pair_name) if pair_thresholds is not None
                    else await sdb.get_pair_threshold(pair_name)
                )
                if _pair_floor is not None:
                    _dis_floor = _pair_floor
            _dis_pass = _disabled_hits_passing_confluence(_disabled_hits, _confluence_for, _dis_floor)
            if _dis_pass:
                await _record_counterfactual_block(
                    sdb, pair_name, _dis_pass, ts_curr, close_curr,
                    block_reason="brain_disabled",
                    confluence_scores={ak: _confluence_for(ak) for _, _, ak in _dis_pass},
                    gr=gr, context=context,
                    logger_pair=logger_pair,
                )
            _pb_pass = _disabled_hits_passing_confluence(_pb_hits, _confluence_for, _dis_floor)
            if _pb_pass:
                await _record_counterfactual_block(
                    sdb, pair_name, _pb_pass, ts_curr, close_curr,
                    block_reason="pullback_unconfirmed",
                    confluence_scores={ak: _confluence_for(ak) for _, _, ak in _pb_pass},
                    gr=gr, context=context,
                    logger_pair=logger_pair,
                )
            _ex_pass = _disabled_hits_passing_confluence(_ex_hits, _confluence_for, _dis_floor)
            if _ex_pass:
                await _record_counterfactual_block(
                    sdb, pair_name, _ex_pass, ts_curr, close_curr,
                    block_reason="exhaustion_veto",
                    confluence_scores={ak: _confluence_for(ak) for _, _, ak in _ex_pass},
                    gr=gr, context=context,
                    logger_pair=logger_pair,
                )
            _dv_pass = _disabled_hits_passing_confluence(_dv_hits, _confluence_for, _dis_floor)
            if _dv_pass:
                await _record_counterfactual_block(
                    sdb, pair_name, _dv_pass, ts_curr, close_curr,
                    block_reason="divergence_pullback_veto",
                    confluence_scores={ak: _confluence_for(ak) for _, _, ak in _dv_pass},
                    gr=gr, context=context,
                    logger_pair=logger_pair,
                )
            _rd_pass = _disabled_hits_passing_confluence(_rd_hits, _confluence_for, _dis_floor)
            if _rd_pass:
                await _record_counterfactual_block(
                    sdb, pair_name, _rd_pass, ts_curr, close_curr,
                    block_reason="reversal_no_divergence",
                    confluence_scores={ak: _confluence_for(ak) for _, _, ak in _rd_pass},
                    gr=gr, context=context,
                    logger_pair=logger_pair,
                )
            for _do_reason, _do_list in _do_hits.items():
                _do_pass = _disabled_hits_passing_confluence(_do_list, _confluence_for, _dis_floor)
                if _do_pass:
                    await _record_counterfactual_block(
                        sdb, pair_name, _do_pass, ts_curr, close_curr,
                        block_reason=_do_reason,
                        confluence_scores={ak: _confluence_for(ak) for _, _, ak in _do_pass},
                        gr=gr, context=context,
                        logger_pair=logger_pair,
                    )
            for _pb_hits_x, _pb_reason in ((_pbg_hits, "pbt_confirm_gate"), (_pbw_hits, "pbt_confirm_wick")):
                _pbx_pass = _disabled_hits_passing_confluence(_pb_hits_x, _confluence_for, _dis_floor)
                if _pbx_pass:
                    await _record_counterfactual_block(
                        sdb, pair_name, _pbx_pass, ts_curr, close_curr,
                        block_reason=_pb_reason,
                        confluence_scores={ak: _confluence_for(ak) for _, _, ak in _pbx_pass},
                        gr=gr, context=context,
                        logger_pair=logger_pair,
                    )
            _tl_pass = _disabled_hits_passing_confluence(_tl_hits, _confluence_for, _dis_floor)
            if _tl_pass:
                await _record_counterfactual_block(
                    sdb, pair_name, _tl_pass, ts_curr, close_curr,
                    block_reason="trendline_shadow",
                    confluence_scores={ak: _confluence_for(ak) for _, _, ak in _tl_pass},
                    gr=gr, context=context,
                    logger_pair=logger_pair,
                )
        cached_snapshot: Optional[CandleSnapshot] = None
        if alerts_to_send:
            has_reversal_alert = any(
                k in ("strong_reversal_buy", "strong_reversal_sell") for _, _, k in alerts_to_send
            )
            cached_snapshot = CandleSnapshot(
                timestamp=ts_curr, open=o, high=h, low=l, close=c,
                volume=candle_info["volume"],
                is_green=is_green, is_red=is_red,
                is_valid_for_buy=is_valid_for_buy, is_valid_for_sell=is_valid_for_sell,
                reversal_pattern_name=context.get("reversal_pattern_name", "") if has_reversal_alert else "",
                reversal_bullish=context.get("reversal_bullish", False) if has_reversal_alert else False,
                reversal_bearish=context.get("reversal_bearish", False) if has_reversal_alert else False,
            )
            cross_check = cross_check_15m_against_5m(
                data_5m, ts_curr, cached_snapshot, pair_name, logger_pair
            )
            if cross_check is False:
                alerts_to_send = []

        is_buy_batch = any(ak in BUY_ALERT_KEYS for _, _, ak in alerts_to_send) if alerts_to_send else False
        confluence_score = confluence_score_buy if is_buy_batch else confluence_score_sell
        confluence_total = confluence_total_buy if is_buy_batch else confluence_total_sell

        # ── Macro Context Modifier (LIVE when MACRO_CONTEXT_LIVE=True) ─────
        macro_shadow: Optional[Dict[str, Any]] = None
        macro_multiplier = 1.0
        if alerts_to_send and getattr(cfg, "ENABLE_MACRO_CONTEXT_GATE", False) and macro_context is not None:
            btc_bearish = macro_context.confirmation_sell and macro_context.adx_ok
            btc_bullish = macro_context.confirmation_buy and macro_context.adx_ok
            macro_opposed = (is_buy_batch and btc_bearish) or (not is_buy_batch and btc_bullish)
            # Measure correlation / relative strength for EVERY batch, not only the
            # opposed ones, so the Brain has an unopposed baseline to compare the
            # opposed trades against. Only an opposed batch gets a multiplier != 1.0,
            # so live behaviour is unchanged.
            corr = rolling_correlation(
                _pct_returns(data_15m.close[:gr.i15 + 1]), _pct_returns(macro_context.closes),
                window=Constants.MACRO_CORR_WINDOW,
            )
            relative_strength = None
            if o not in (None, 0) and macro_context.open not in (None, 0):
                alt_return_15m = (c - o) / o
                btc_return_15m = (macro_context.close - macro_context.open) / macro_context.open
                relative_strength = alt_return_15m - btc_return_15m
            if macro_opposed:
                if not np.isnan(corr):
                    if corr < Constants.MACRO_CORR_LOW:
                        macro_multiplier = 1.0
                    elif corr < Constants.MACRO_CORR_HIGH:
                        macro_multiplier = Constants.MACRO_MULT_MODERATE
                    else:
                        macro_multiplier = Constants.MACRO_MULT_FULL
                _rs_dir = None if relative_strength is None else (relative_strength if is_buy_batch else -relative_strength)
                if _rs_dir is not None and _rs_dir > 0:
                    macro_multiplier = max(1.0, macro_multiplier * Constants.MACRO_RS_EASE_FACTOR)
            macro_shadow = {
                "correlation": None if np.isnan(corr) else round(corr, 3),
                "relative_strength": None if relative_strength is None else round(relative_strength, 5),
                "multiplier": round(macro_multiplier, 3),
                "btc_bullish": btc_bullish, "btc_bearish": btc_bearish,
                "opposed": macro_opposed,
            }
            logger_pair.info(
                f"[{pair_name}] 🌐 Macro context: opposed={macro_opposed}, corr={macro_shadow['correlation']}, "
                f"RS={macro_shadow['relative_strength']}, multiplier={macro_multiplier:.2f}"
                f"{' [LIVE]' if getattr(cfg, 'MACRO_CONTEXT_LIVE', False) else ' (SHADOW ONLY)'}"
            )
        _required_confluence_fn: Optional[Callable[[float], float]] = None   # set below only when the gate runs

        # ── Existing confluence gate, but with macro multiplier ───────────
        if alerts_to_send and cfg.ENABLE_CONFLUENCE_GATE and confluence_score is not None and confluence_total is not None:
            abs_floor = cfg.CONFLUENCE_MIN_ABS_SCORE
            if alerts_to_send and getattr(cfg, "ENABLE_PAIR_THRESHOLDS", False):
                pair_floor = (
                    pair_thresholds.get(pair_name) if pair_thresholds is not None
                    else await sdb.get_pair_threshold(pair_name)
                )
                if pair_floor is not None:
                    abs_floor = pair_floor

            def _required_confluence(total: float) -> float:
                pct_floor = total * (cfg.CONFLUENCE_MIN_PCT / 100.0)
                req = max(pct_floor, abs_floor)
                if getattr(cfg, "MACRO_CONTEXT_LIVE", False):
                    req = req * macro_multiplier
                return req

            _required_confluence_fn = _required_confluence

            def _macro_adjusted_required(req: float) -> float:
                # Requirement as the macro modifier would set it. `req` already carries
                # the multiplier when MACRO_CONTEXT_LIVE; in shadow it does not, which
                # made would_block just repeat the plain confluence verdict.
                return req if getattr(cfg, "MACRO_CONTEXT_LIVE", False) else req * macro_multiplier

            # Keep the alerts this gate rejects so the counterfactual recorder
            # below can still shadow them after alerts_to_send is cleared.
            _confluence_blocked_alerts: Optional[List[Tuple[str, str, str]]] = None

            if alerts_to_send and cfg.ENABLE_CONFLUENCE_GATE and confluence_score is not None and confluence_total is not None:
                required = _required_confluence(confluence_total)
                if macro_shadow is not None:
                    macro_shadow["would_block"] = confluence_score < _macro_adjusted_required(required)
                if confluence_score < required:
                    logger_pair.info(
                        f"[{pair_name}] Confluence gate blocked: {confluence_score:.1f}/{confluence_total:.1f} "
                        f"weighted score (need {required:.1f}, abs_floor={abs_floor:.1f}, "
                        f"macro_mult={macro_multiplier if getattr(cfg, 'MACRO_CONTEXT_LIVE', False) else 1.0:.2f})"
                    )
                    _confluence_blocked_alerts = list(alerts_to_send)
                    alerts_to_send = []

            # ── Correlation Cluster Penalty ("Beta Trap" filter) — LIVE ────────
            if (alerts_to_send and getattr(cfg, "ENABLE_CLUSTER_GATE", False)
                    and cluster_context is not None and confluence_score is not None):
                cluster_pct = cluster_context.buy_pct if is_buy_batch else cluster_context.sell_pct
                if cluster_pct > cfg.CLUSTER_PCT_THRESHOLD:
                    raw_score = confluence_score
                    confluence_score = confluence_score * (1 - cfg.CLUSTER_PENALTY_PCT)
                    logger_pair.info(
                        f"[{pair_name}] 🌐 Correlation cluster penalty: "
                        f"{'buy' if is_buy_batch else 'sell'} cluster at {cluster_pct:.0%} of "
                        f"{cluster_context.total_pairs} pairs (> {cfg.CLUSTER_PCT_THRESHOLD:.0%} threshold) — "
                        f"confluence score {raw_score:.1f} -> {confluence_score:.1f}"
                    )

            # Shadow-record whichever alerts the confluence gate rejected: the list
            # captured by the first gate, or the live list if only the post-cluster
            # re-check rejects them.
            _to_record = _confluence_blocked_alerts if _confluence_blocked_alerts is not None else alerts_to_send
            if _to_record and cfg.ENABLE_CONFLUENCE_GATE and confluence_score is not None and confluence_total is not None:
                required = _required_confluence(confluence_total)
                if macro_shadow is not None:
                    macro_shadow["would_block"] = confluence_score < _macro_adjusted_required(required)
                if confluence_score < required:
                    if _confluence_blocked_alerts is None:
                        logger_pair.info(
                            f"[{pair_name}] Confluence gate blocked dispatch: {confluence_score:.1f}/{confluence_total:.1f} weighted score (need {required:.1f}, abs_floor={abs_floor:.1f}, macro_mult={macro_multiplier if getattr(cfg, 'MACRO_CONTEXT_LIVE', False) else 1.0:.2f})"
                        )
                    await _record_counterfactual_block(
                        sdb, pair_name, _to_record, ts_curr, close_curr,
                        block_reason="confluence_gate",
                        confluence_scores={
                            ak: _confluence_for(ak) for _, _, ak in _to_record
                        },
                        macro_shadow=macro_shadow,
                        effective_score=confluence_score,
                        effective_required=required,
                        gr=gr, context=context,
                        logger_pair=logger_pair,
                    )
                    alerts_to_send = []

        if alerts_to_send and getattr(cfg, "BRAIN_OOD_ENABLED", True):
            ood_survivors = []
            # Fetch every distinct alert key's vote history in ONE concurrent
            # wave (results land in the per-run cache); the loop below then
            # reads them without a serial Redis round trip per alert.
            _ood_keys = list(dict.fromkeys(
                _ak for _, _, _ak in alerts_to_send
                if _confluence_for(_ak)[2] is not None
            ))
            if len(_ood_keys) > 1:
                await asyncio.gather(
                    *(sdb.get_vote_count_history(_ak) for _ak in _ood_keys),
                    return_exceptions=True,
                )
            for alert_title, alert_extra, alert_key in alerts_to_send:
                _, _, alert_votes = _confluence_for(alert_key)
                if alert_votes is None:
                    ood_survivors.append((alert_title, alert_extra, alert_key))
                    continue
                current_count = sum(1 for v in alert_votes.values() if v)
                hist = await sdb.get_vote_count_history(alert_key)
                is_ood, detail = engine.is_vote_count_ood(
                    current_count,
                    hist,
                    min_history=cfg.OOD_MIN_HISTORY,
                    margin=cfg.OOD_MARGIN,
                    p5=cfg.OOD_P5,
                    p95=cfg.OOD_P95,
                    relaxed_mode=cfg.OOD_RELAXED_MODE,
                )
                if is_ood:
                    logger_pair.warning(
                        f"[{pair_name}] ⚠️ Unusual vote pattern detected — trade blocked as precaution: "
                        f"{alert_key} vote count {detail['current_count']} outside historical range "
                        f"[{detail['hist_p5']:.1f}-{detail['hist_p95']:.1f}] (n={detail['n_history']})"
                    )
                    await _record_counterfactual_block(
                        sdb, pair_name,
                        [(alert_title, alert_extra, alert_key)],
                        ts_curr, close_curr,
                        block_reason="ood_gate",
                        confluence_scores={alert_key: _confluence_for(alert_key)},
                        gr=gr, context=context,
                        logger_pair=logger_pair,
                    )
                    _o_score, _o_total, _ = _confluence_for(alert_key)
                    await _notify_brain_filter(
                        telegram_queue, sdb,
                        pair_name=pair_name, alert_key=alert_key, gate="unusual vote pattern",
                        lines=[
                            f"vote count {detail['current_count']} outside historical range "
                            f"[{detail['hist_p5']:.1f}-{detail['hist_p95']:.1f}] (n={detail['n_history']})"
                        ],
                        score=_o_score, total=_o_total, logger_pair=logger_pair,
                    )
                    continue
                ood_survivors.append((alert_title, alert_extra, alert_key))
            alerts_to_send = ood_survivors

        # Structured Telegram metadata (filled during quality pass; used at send)
        alert_tq_by_key: Dict[str, Optional[Dict[str, Any]]] = {}
        alert_pb_by_key: Dict[str, Optional[Dict[str, Any]]] = {}
        alert_setup_by_key: Dict[str, Optional[Dict[str, Any]]] = {}
        win_rate_map: Dict[str, Tuple[Optional[float], int]] = {}

        if alerts_to_send and cfg.ENABLE_WIN_RATE_FILTER:
            alert_keys_to_check = [ak for _, _, ak in alerts_to_send]
            win_rate_map = await sdb.batch_get_alert_win_rates(
                pair_name, alert_keys_to_check, timeout=3.0
            )
            cohort_prior_map = await _fetch_cohort_priors(sdb, pair_name, alert_keys_to_check)
            current_session = _get_session_from_ts(ts_curr) if getattr(cfg, "ENABLE_SESSION_FILTER", False) else None
            # The ML models are trained with the real session, so score them with it whether or not the session filter is on.
            _session_now = _get_session_from_ts(ts_curr)
            surviving_alerts = []
          
            for alert_title, alert_extra, alert_key in alerts_to_send:
                direction = "buy" if alert_key in BUY_ALERT_KEYS else "sell"
                win_rate, sample = win_rate_map.get(alert_key, (None, 0))
                failing_rate, fail_note = None, None
                _gate_target = cfg.gate_target_wr()
                if win_rate is not None:
                    if cfg.WIN_RATE_FILTER_MODE == "posterior":
                        # Block only when the stats say the true rate probably misses the
                        # target, not merely when a noisy 20-sample point estimate does.
                        _verdict = _pair_key_verdict(
                            alert_key, pair_name, win_rate, sample, _gate_target, calibration_curves, cohort_prior_map)
                        if _verdict is not None:
                            failing_rate, fail_note = _verdict
                    elif win_rate < _gate_target:
                        failing_rate = win_rate
                        fail_note = f"{win_rate:.0%} over {sample} samples (need >= {_gate_target:.0%})"
                if current_session is not None:
                    session_win_rate, session_sample = await sdb.get_alert_win_rate_session(
                        pair_name, alert_key, current_session
                    )
                    if session_win_rate is not None and session_win_rate < _gate_target:
                        if failing_rate is None or session_win_rate < failing_rate:
                            failing_rate = session_win_rate
                            fail_note = (
                                f"{session_win_rate:.0%} in {current_session} session over "
                                f"{session_sample} samples (need >= {_gate_target:.0%})"
                            )

                alert_score, alert_total, alert_votes = _confluence_for(alert_key)
                
                # ── Calibration gate (independent of the win-rate filter) ──
                if (cfg.ENABLE_CALIBRATION_GATE
                        and calibration_curves is not None
                        and alert_total and alert_total > 0
                        and alert_score is not None):
                    curve = calibration_curves.get(alert_key)
                    if curve is not None:
                        conf_pct = alert_score / alert_total * 100.0
                        ok, cal_wr, _reason = engine.calibration_gate_decision(
                            curve, conf_pct, _gate_target,
                            min_sample=getattr(cfg, "CALIBRATION_MIN_SAMPLE", 15),
                            slack=getattr(cfg, "CALIBRATION_SLACK", 0.05),
                        )
                        if not ok:
                            logger_pair.info(
                                f"[{pair_name}] calibration gate dropped {alert_key}: "
                                f"calibrated WR {cal_wr:.0%} below {_gate_target:.0%} floor at conf {conf_pct:.0f}%"
                            )
                            await _record_counterfactual_block(
                                sdb, pair_name,
                                [(alert_title, alert_extra, alert_key)],
                                ts_curr, close_curr,
                                block_reason="calibration_gate",
                                confluence_scores={alert_key: _confluence_for(alert_key)},
                                gr=gr, context=context,
                                logger_pair=logger_pair,
                            )
                            await _notify_brain_filter(
                                telegram_queue, sdb,
                                pair_name=pair_name, alert_key=alert_key, gate="calibration gate",
                                lines=[
                                    f"calibrated WR {cal_wr:.0%} below {_gate_target:.0%} "
                                    f"floor at confluence {conf_pct:.0f}%"
                                ] if cal_wr is not None else [],
                                score=alert_score, total=alert_total, logger_pair=logger_pair,
                            )
                            continue

                if failing_rate is None:
                    # Passed both gates — keep it.
                    # ─ Trade-quality label (advisory; hard-blocks only when ENABLE_QUALITY_HARD_BLOCK) ─
                    if brain_engine and alert_total and alert_total > 0 and alert_score is not None:
                        hyp_ctx: Optional[Dict[str, Any]] = None
                        live_context: Optional[Dict[str, Any]] = None   # reset per alert so a failure below cannot reuse the previous alert's context
                        try:
                            live_context = {
                                "rsi_curr": context.get("rsi_curr"),
                                "ppo_curr": context.get("ppo_curr"),
                                "buy_wick_ratio": gr.buy_wick_ratio,
                                "sell_wick_ratio": gr.sell_wick_ratio,
                                "adx_val": adx_val,
                                "rr": float(getattr(cfg, "OUTCOME_RR_TARGET", 2.0)),
                                "sl_pct": float(getattr(cfg, "OUTCOME_MAE_LOSS_PCT", 0.5)) / 100.0,
                                "config_version": hash_config_state(
                                    CONFLUENCE_WEIGHTS, cfg.CONFLUENCE_MIN_ABS_SCORE, cfg.CONFLUENCE_MIN_PCT
                                ),
                                "macro_correlation": macro_shadow.get("correlation") if macro_shadow else None,
                                "macro_relative_strength": macro_shadow.get("relative_strength") if macro_shadow else None,
                                "macro_multiplier": macro_shadow.get("multiplier") if macro_shadow else None,
                                "macro_would_block": macro_shadow.get("would_block") if macro_shadow else None,
                                # ── FIX (pending item): match trigger_context's field set so
                                # live dispatch-time scoring uses the same features the
                                # market-state model is actually trained on. No new
                                # indicators — same values already on GateResult/context
                                # that trigger_context/shadow_context already carry. ──
                                "ppo_gate_curr": gr.ppo_gate_curr,
                                "rsi_guard_smooth_curr": gr.rsi_guard_smooth_curr,
                                "rma_cloud_fast_curr": gr.rma_cloud_fast_curr,
                                "tk_conversion_curr": gr.tk_conversion_curr,
                                "tk_base_curr": gr.tk_base_curr,
                                "adx_adaptive_threshold": gr.adx_adaptive_threshold,
                                "momentum_count": gr.momentum_count,
                                "atr_pctl": gr.atr_pctl,
                                "volume_pctl": gr.volume_pctl,
                                "adx_pctl": gr.adx_pctl,
                                "cloud_upper_curr": context.get("cloud_upper_curr"),
                                "cloud_lower_curr": context.get("cloud_lower_curr"),
                                "rsi_guard_ema_curr": gr.rsi_guard_ema_curr,
                                "rvol_ok": gr.rvol_ok,
                                "gaussian_gate_ok_buy": gr.gaussian_gate_ok_buy,
                                "gaussian_gate_ok_sell": gr.gaussian_gate_ok_sell,
                                # Same exhaustion fields trigger_context stores, so a rule mined from them can match live.
                                **exhaustion_trade_fields(
                                    context, "buy" if alert_key in BUY_ALERT_KEYS else "sell"),
                                **divergence_trade_fields(
                                    context, "buy" if alert_key in BUY_ALERT_KEYS else "sell", alert_key),
                            }
                            hyp_ctx = live_context
                            tq = await brain_engine.get_trade_quality(
                                pair_name, alert_key, direction,
                                alert_score / alert_total * 100.0, adx_val,
                                live_context=live_context,
                                votes=alert_votes,
                                session=_session_now or "unknown",
                            )

                        except Exception as e:
                            tq = None
                            logger_pair.debug(f"Trade quality lookup failed for {alert_key}: {e}")

                        # Always record (None is fine) so Step 6 can look up by key
                        alert_tq_by_key[alert_key] = tq
                        try:
                            alert_pb_by_key[alert_key] = await brain_engine.get_playbook_entry(alert_key, direction)
                        except Exception:
                            alert_pb_by_key[alert_key] = None

                        # ── Playbook veto (restrict-only delivery control) ──
                        if await _playbook_veto_drops(
                            sdb=sdb, pair_name=pair_name,
                            alert=(alert_title, alert_extra, alert_key),
                            pb=alert_pb_by_key.get(alert_key),
                            session=_get_session_from_ts(ts_curr),
                            conf_pct=alert_score / alert_total * 100.0,
                            adx=adx_val, ts_curr=ts_curr, close_curr=close_curr,
                            confluence_scores={alert_key: _confluence_for(alert_key)},
                            gr=gr, context=context, logger_pair=logger_pair,
                        ):
                            continue

                        # ── Forward-confirmed self-generated skip rules (restrict-only, fail-open) ──
                        if str(getattr(cfg, "ALERT_HYPOTHESIS_VETO_MODE", "off")) != "off" and hyp_ctx is not None:
                            try:
                                from hypothesis_gen import row_features as _hyp_features
                                _hyp_rules = brain_engine.playbook_extra("hyp_rules")
                                _hyp_feats = _hyp_features({
                                    "context": hyp_ctx, "votes": alert_votes,
                                    "session": _get_session_from_ts(ts_curr), "direction": direction,
                                    "alert_key": alert_key, "pair": pair_name,
                                }, setup=True) if _hyp_rules else None
                            except Exception:
                                _hyp_rules, _hyp_feats = None, None
                            if await _hypothesis_veto_drops(
                                sdb=sdb, pair_name=pair_name,
                                alert=(alert_title, alert_extra, alert_key),
                                rules=_hyp_rules, feats=_hyp_feats,
                                ts_curr=ts_curr, close_curr=close_curr,
                                confluence_scores={alert_key: _confluence_for(alert_key)},
                                gr=gr, context=context, extra_context=hyp_ctx,
                                logger_pair=logger_pair,
                            ):
                                continue

                        # ── Historical setup match (ADVISORY: annotates the alert, never drops, resizes or edits it) ──
                        alert_setup_by_key[alert_key] = None
                        if str(getattr(cfg, "ALERT_SETUP_ADVISORY_MODE", "off")) != "off" and hyp_ctx is not None:
                            try:
                                from hypothesis_gen import row_features as _setup_features, setup_advice as _setup_advice
                                _win_rules = brain_engine.playbook_extra("win_rules")
                                _loss_rules = brain_engine.playbook_extra("hyp_rules")
                                if _win_rules or _loss_rules:
                                    alert_setup_by_key[alert_key] = _setup_advice(_setup_features({
                                        "context": hyp_ctx, "votes": alert_votes,
                                        "session": _get_session_from_ts(ts_curr), "direction": direction,
                                        "alert_key": alert_key, "pair": pair_name,
                                    }, setup=True), _win_rules, _loss_rules)
                            except Exception as e:
                                alert_setup_by_key[alert_key] = None
                                logger_pair.debug(f"Setup advisory lookup failed for {alert_key}: {e}")
                        if tq and tq.get("verdict"):
                            if tq.get("market_state_p_win") is not None:
                                logger_pair.debug(
                                    f"[{pair_name}] {alert_key} market-state "
                                    f"P(win)={tq['market_state_p_win']:.3f} "
                                    f"(live={tq['market_state_live']}, "
                                    f"ev_bucket_p={tq.get('p_ev_positive', 0):.3f})"
                                )
                            if tq["verdict"] == "BLOCKED":
                                # tq is already stored in alert_tq_by_key; the pair
                                # message turns a BLOCKED verdict into AVOID.
                                if getattr(cfg, "ENABLE_QUALITY_HARD_BLOCK", False):
                                    _qr = (
                                        f"quality_hard_block|"
                                        f"P(profit)={tq.get('p_ev_positive', 0):.0%}|"
                                        f"netEV={tq.get('net_ev', 0):+.2f}%|"
                                        f"evidence={tq.get('evidence_strength', '?')}|"
                                        f"state={tq.get('evidence_state', '?')}|"
                                        f"reason={tq.get('reason', 'n/a')}"
                                    )
                                    logger_pair.info(
                                        f"🧠 BRAIN FILTER | {pair_name} {alert_key} | "
                                        f"Signal gates: PASS | Quality: BLOCKED | {_qr}"
                                    )
                                    await _record_counterfactual_block(
                                        sdb, pair_name,
                                        [(alert_title, alert_extra, alert_key)],
                                        ts_curr, close_curr,
                                        block_reason=_qr,
                                        confluence_scores={
                                            alert_key: _confluence_for(alert_key)
                                        },
                                        gr=gr, context=context,
                                        logger_pair=logger_pair,
                                    )
                                    await _notify_brain_filter(
                                        telegram_queue, sdb,
                                        pair_name=pair_name, alert_key=alert_key,
                                        gate="quality hard block",
                                        lines=[f"reason: {tq.get('reason', 'n/a')}"],
                                        tq=tq, score=alert_score, total=alert_total,
                                        logger_pair=logger_pair,
                                    )
                                    continue
                            else:
                                pass

                        # ─ ML-EV shadow / hard qualification ─
                        if (
                            (getattr(cfg, "ENABLE_ML_EV_SHADOW", False)
                             or getattr(cfg, "ENABLE_ML_EV_GATE", False))
                            and ml_market_state_model is not None
                            and live_context is not None
                        ):
                            try:
                                # Model + curve are pre-loaded once per run in
                                # macd_unified.process_pairs_with_workers() — no
                                # per-pair Redis GET or JSON parse here.
                                p_raw = engine.predict_market_state_proba(
                                    ml_market_state_model,
                                    votes=alert_votes,
                                    context=live_context,
                                    session=_session_now or "unknown",
                                    direction=direction,
                                )
                                if p_raw is not None:
                                    p_cal, cal_reason = (
                                        engine.ml_calibration_lookup(ml_calibration_curve, p_raw)
                                        if ml_calibration_curve else (None, "no_curve")
                                    )
                                    p_use = p_cal if p_cal is not None else p_raw
                                    _rr_raw = (live_context or {}).get("rr") or context.get("rr") or getattr(cfg, "OUTCOME_RR_TARGET", 2.0)
                                    _sl_raw = (live_context or {}).get("sl_pct") or context.get("sl_pct") or (float(getattr(cfg, "OUTCOME_MAE_LOSS_PCT", 0.5)) / 100.0)
                                    rr = float(_rr_raw)       # type: ignore[arg-type]
                                    sl_pct = float(_sl_raw)   # type: ignore[arg-type]
                                    ev = engine.per_trade_ev(p_use, reward_r=rr, risk_r=1.0, fee_pct=getattr(cfg, "BRAIN_FEE_PCT", 0.0006), slippage_pct=getattr(cfg, "BRAIN_SLIPPAGE_PCT", 0.0003), sl_pct=sl_pct)
                                    qualify = (
                                        ev.get("valid")
                                        and ev["net_ev"]
                                        >= getattr(cfg, "ML_EV_MIN_THRESHOLD", 0.0)
                                    )
                                    logger_pair.info(
                                        f"[{pair_name}] ML-EV {alert_key}: "
                                        f"p_raw={p_raw:.3f} p_cal={p_use:.3f} "
                                        f"({cal_reason}) EV={ev.get('net_ev')} "
                                        f"qualify={qualify}"
                                    )
                                    # Shadow annotation (never blocks)
                                    if getattr(cfg, "ENABLE_ML_EV_SHADOW", False):
                                        context.setdefault("ml_ev_shadow_by_alert", {})[
                                            alert_key
                                        ] = {
                                            "p_raw": round(p_raw, 4),
                                            "p_cal": round(p_use, 4),
                                            "cal_reason": cal_reason,
                                            "net_ev_r": ev.get("net_ev"),
                                            "rr": rr,
                                            "sl_pct": sl_pct,
                                            "would_block": not qualify,
                                            "baseline_proof": (
                                                (ml_market_state_model.get("ev_baseline_proof") or {}).get("status")
                                                if isinstance(ml_market_state_model, dict) else None
                                            ),
                                        }
                                        # Shadow stays in context/logs only, not in Telegram
                                        # (already stored on context["ml_ev_shadow_by_alert"])
                                    # Hard gate (only when explicitly enabled)
                                    if (
                                        getattr(cfg, "ENABLE_ML_EV_GATE", False)
                                        and not qualify
                                        and baseline_proof_ok(ml_market_state_model)
                                    ):
                                        logger_pair.info(
                                            f"[{pair_name}] ML-EV gate dropped {alert_key}: "
                                            f"EV={ev.get('net_ev')} < {cfg.ML_EV_MIN_THRESHOLD}"
                                        )
                                        await _record_counterfactual_block(
                                            sdb, pair_name,
                                            [(alert_title, alert_extra, alert_key)],
                                            ts_curr, close_curr,
                                            block_reason="ml_ev_gate",
                                            confluence_scores={
                                                alert_key: _confluence_for(alert_key)
                                            },
                                            gr=gr, context=context,
                                            logger_pair=logger_pair,
                                        )
                                        await _notify_brain_filter(
                                            telegram_queue, sdb,
                                            pair_name=pair_name, alert_key=alert_key,
                                            gate="ML expected value",
                                            lines=[
                                                f"ML EV {ev.get('net_ev')} below floor "
                                                f"{cfg.ML_EV_MIN_THRESHOLD}"
                                            ],
                                            tq=tq, score=alert_score, total=alert_total,
                                            logger_pair=logger_pair,
                                        )
                                        continue
                            except Exception as e:
                                logger_pair.debug(
                                    f"ML-EV path failed for {alert_key}: {e}"
                                )

                    surviving_alerts.append((alert_title, alert_extra, alert_key))
                    continue

                # ── Alert failed the win-rate filter ──
                # Check for a rewardable override before dropping.
                override_reason = None
                if brain_engine:
                    try:
                        override_reason = await brain_engine.check_rewardable_override(
                            alert_key, alert_score, alert_total
                        )
                    except Exception as e:
                        logger_pair.debug(f"Brain override check failed for {alert_key}: {e}")

                if override_reason:
                    logger_pair.info(
                        f"[{pair_name}] 🧠 Rewardable override for {alert_key}: "
                        f"WR={failing_rate:.0%} below {_gate_target:.0%}, but {override_reason}"
                    )
                    alert_extra = f"{alert_extra} | override: {override_reason}"
                    surviving_alerts.append((alert_title, alert_extra, alert_key))
                    continue

                # ── Shadow record for the counterfactual dataset ──
                shadow_context = {
                    "rsi_curr": context.get("rsi_curr"),
                    "ppo_curr": context.get("ppo_curr"),
                    "buy_wick_ratio": gr.buy_wick_ratio,
                    "sell_wick_ratio": gr.sell_wick_ratio,
                    "adx_val": gr.adx_val,
                    "config_version": hash_config_state(
                        CONFLUENCE_WEIGHTS, cfg.CONFLUENCE_MIN_ABS_SCORE, cfg.CONFLUENCE_MIN_PCT
                    ),
                    "rejection_reason": "win_rate_filter",
                    "failing_wr": failing_rate,
                    "fail_note": fail_note,      
                    # ── FIX (Priority 5): Same numeric state as real rows ─
                    "ppo_gate_curr": gr.ppo_gate_curr,
                    "rsi_guard_smooth_curr": gr.rsi_guard_smooth_curr,
                    "rma_cloud_fast_curr": gr.rma_cloud_fast_curr,
                    "tk_conversion_curr": gr.tk_conversion_curr,
                    "tk_base_curr": gr.tk_base_curr,
                    "adx_adaptive_threshold": gr.adx_adaptive_threshold,
                    "momentum_count": gr.momentum_count,
                    "atr_pctl": gr.atr_pctl,
                    "volume_pctl": gr.volume_pctl,
                    "adx_pctl": gr.adx_pctl,
                    "cloud_upper_curr": context.get("cloud_upper_curr"),
                    "cloud_lower_curr": context.get("cloud_lower_curr"),
                    "rsi_guard_ema_curr": gr.rsi_guard_ema_curr,
                    "rvol_ok": gr.rvol_ok,
                    "gaussian_gate_ok_buy": gr.gaussian_gate_ok_buy,
                    "gaussian_gate_ok_sell": gr.gaussian_gate_ok_sell,
                    **exhaustion_trade_fields(context, direction),
                    **divergence_trade_fields(context, direction, alert_key),
                }
                if cfg.ENABLE_BRAIN and cfg.BRAIN_SHADOW_MODE:
                    await sdb.record_shadow_pending_outcome(
                        pair_name, alert_key, direction, ts_curr, close_curr,
                        confluence_score=alert_score, confluence_total=alert_total,
                        confluence_votes=alert_votes,
                        context=shadow_context,
                    )
                    # No signal-only archive row is written here. Every reader
                    # (archive_reader, load_recent_outcomes) drops rows without a
                    # `win` field, and they inflate the Brain audit's "rejected"
                    # count. The resolved shadow row is archived at resolution.
                logger_pair.info(
                    f"[{pair_name}] Win-rate filter dropped {alert_key}: {fail_note}"
                )
                continue

            alerts_to_send = surviving_alerts
           
        async def _record_win_rates(sink: Optional[List[Dict[str, Any]]] = None) -> None:
            """Records this pair's fired alerts for later win-rate scoring.
            With `sink`, the rows are appended to it instead of written (DLQ capture)."""
            to_record = list(alerts_to_send)
            if record_status == "COOLDOWN":
                logger_pair.info(
                    f"[{pair_name}] NOT RECORDED ts={ts_curr}:  cooldown after trade close"
                    f"(hit candle {(record_active or {}).get('hit_ts')})"
                )
                DEDUP_STATS["unscored_cooldown"] += len(alerts_to_send)
                if sink is None:
                    for _t, _e, _k in alerts_to_send:
                        _cs, _ct, _cv = _confluence_for(_k)
                        await sdb.log_candidate_event(
                            pair_name, _k, "buy" if _k in BUY_ALERT_KEYS else "sell", int(ts_curr),
                            "ignored_cooldown",
                            {"hit_ts": (record_active or {}).get("hit_ts"),
                             "entry_price": float(close_curr) if close_curr else None,
                             "score": _cs, "total": _ct,
                             "votes_on": sorted(k for k, v in (_cv or {}).items() if v),
                             "snap": candidate_snapshot(context, gr, ts=int(ts_curr))})

                return

            if cfg.ENABLE_SINGLE_ACTIVE_TRADE:
                if record_status == "IGNORED":
                    _book_full = bool((record_active or {}).get("book_full"))
                    if _book_full:
                        logger_pair.info(
                            f"[{pair_name}] NOT RECORDED ts={ts_curr}: directional book full "
                            f"({(record_active or {}).get('open_n')}/{(record_active or {}).get('cap')} "
                            f"{(record_active or {}).get('direction')})"
                        )
                    else:
                        logger_pair.info(
                            f"[{pair_name}] NOT RECORDED ts={ts_curr}: trade already open "
                            f"({(record_active or {}).get('alert_key')} @ {(record_active or {}).get('entry_ts')})"
                        )
                    DEDUP_STATS["unscored_open_trade"] += len(alerts_to_send)
                    if sink is None:
                        for _t, _e, _k in alerts_to_send:
                            _cs, _ct, _cv = _confluence_for(_k)
                            await sdb.log_candidate_event(
                                pair_name, _k, "buy" if _k in BUY_ALERT_KEYS else "sell", int(ts_curr),
                                "ignored_book_full" if _book_full
                                else "ignored_day_limit" if (record_active or {}).get("day_reason")
                                else "ignored_open_trade",
                                {"open_key": (record_active or {}).get("alert_key"),
                                 "open_direction": (record_active or {}).get("direction"),
                                 "open_entry_ts": (record_active or {}).get("entry_ts"),
                                 "entry_price": float(close_curr) if close_curr else None,
                                 "score": _cs, "total": _ct,
                                 "votes_on": sorted(k for k, v in (_cv or {}).items() if v),
                                 "snap": candidate_snapshot(context, gr, ts=int(ts_curr))})

                    return

                # One trade per pair per candle: the strongest edge represents it.
                # Same-direction alerts on one candle share entry, stop and target, so
                # they all have the same outcome; the choice only decides whose
                # statistics get the credit. Known EV wins. With no EV for any key the
                # key with the FEWEST resolved samples on this pair is recorded, so
                # measurement rotates across keys instead of always crediting
                # whichever key is defined first (which left the rest never measured).
                def _edge(a: Tuple[str, str, str]) -> Tuple[float, int]:
                    v = (alert_tq_by_key.get(a[2]) or {}).get("net_ev")
                    ev = float(v) if isinstance(v, (int, float)) else -999.0
                    return ev, -int((win_rate_map.get(a[2]) or (None, 0))[1] or 0)
                to_record = [max(alerts_to_send, key=_edge)]

            recorded = [ak for _, _, ak in to_record]
            logger_pair.info(
                f"[{pair_name}] RECORD ts={ts_curr} keys={recorded}"
            )

            def _gate_shadow_for(alert_key: str) -> Optional[Dict[str, Any]]:
                """Gate annotations from this alert's trade-quality result (shadow
                'would act' entries and live 'applied' entries), or None."""
                _tq = alert_tq_by_key.get(alert_key)
                if not _tq:
                    return None
                _out = {
                    k: _tq[k]
                    for k in ("regime_gate_shadow", "ensemble_gate_shadow",
                              "epistemic_gate_shadow", "uncertainty_gate_shadow",
                              "regime_gate", "ensemble_gate", "epistemic_gate", "uncertainty_gate")

                    if _tq.get(k)
                }
                return _out or None

            def _prediction_seen_for(alert_key: str) -> Optional[Dict[str, Any]]:
                """What the Brain predicted when this alert fired. Stored with the
                pending outcome BEFORE the result is known, so the prediction
                track record can later compare it with what actually happened."""
                _tq = alert_tq_by_key.get(alert_key)
                if not _tq:
                    return None
                _out: Dict[str, Any] = {
                    k: _tq[k]
                    for k in ("verdict", "verdict_uncapped", "quality_score", "ensemble_p",
                              "p_ev_positive", "market_state_p_win", "market_state_p_win_raw",
                              "net_ev", "ev_p5", "n_oos", "evidence_state", "oos_validated")
                    if _tq.get(k) is not None
                }
                _epi = _tq.get("epistemic")
                if isinstance(_epi, dict):
                    _out["epistemic"] = {
                        k: _epi.get(k) for k in ("max_abs_z", "n_extreme", "missing_frac", "novel")
                    }
                _unc = _tq.get("uncertainty")
                if isinstance(_unc, dict):
                    _out["uncertainty"] = {
                        k: _unc.get(k) for k in ("aleatoric_sd", "epistemic_sd", "epistemic_share", "future_edge", "fes_status")
                    }
                return _out or None

            def _playbook_seen_for(alert_key: str) -> Optional[Dict[str, Any]]:
                """What the learner playbook said when this alert fired (audit trail)."""
                _pb = alert_pb_by_key.get(alert_key)
                if not _pb:
                    return None
                return {k: _pb.get(k) for k in ("key", "status", "plan", "restrict", "size_mult", "playbook_version", "via_family") if k in _pb}

            async def _record_one(alert_key: str):
                s, t, v = _confluence_for(alert_key)
                trigger_context = {
                    "rsi_curr": context.get("rsi_curr"),
                    "ppo_curr": context.get("ppo_curr"),
                    "buy_wick_ratio": gr.buy_wick_ratio,
                    "sell_wick_ratio": gr.sell_wick_ratio,
                    "adx_val": gr.adx_val,
                    "config_version": hash_config_state(
                        CONFLUENCE_WEIGHTS, cfg.CONFLUENCE_MIN_ABS_SCORE, cfg.CONFLUENCE_MIN_PCT
                    ),
                    "feature_version": FEATURE_SET_VERSION,
                    "macro_correlation": macro_shadow.get("correlation") if macro_shadow else None,
                    "macro_relative_strength": macro_shadow.get("relative_strength") if macro_shadow else None,
                    "macro_multiplier": macro_shadow.get("multiplier") if macro_shadow else None,
                    "macro_would_block": macro_shadow.get("would_block") if macro_shadow else None,          
                    # indicators — just preserving existing values. ──
                    "ppo_gate_curr": gr.ppo_gate_curr,
                    "rsi_guard_smooth_curr": gr.rsi_guard_smooth_curr,
                    "rma_cloud_fast_curr": gr.rma_cloud_fast_curr,
                    "tk_conversion_curr": gr.tk_conversion_curr,
                    "tk_base_curr": gr.tk_base_curr,
                    "adx_adaptive_threshold": gr.adx_adaptive_threshold,
                    "momentum_count": gr.momentum_count,
                    "atr_pctl": gr.atr_pctl,
                    "volume_pctl": gr.volume_pctl,
                    "adx_pctl": gr.adx_pctl,
                    # ── FIX (Priority 5): preserve already-computed state.
                    # No new indicators — these values already exist on
                    # GateResult or in the local `context` dict. Feeding
                    # them to build_market_state_features() gives the model
                    # richer numeric state without expanding the indicator set.
                    "cloud_upper_curr": context.get("cloud_upper_curr"),
                    "cloud_lower_curr": context.get("cloud_lower_curr"),
                    "rsi_guard_ema_curr": gr.rsi_guard_ema_curr,
                    "rvol_ok": gr.rvol_ok,
                    "gaussian_gate_ok_buy": gr.gaussian_gate_ok_buy,
                    "gaussian_gate_ok_sell": gr.gaussian_gate_ok_sell,
                    "ml_ev_shadow": (
                        (context.get("ml_ev_shadow_by_alert") or {}).get(alert_key)
                    ),
                    "gate_shadow": _gate_shadow_for(alert_key),
                    "playbook_seen": _playbook_seen_for(alert_key),
                    "setup_seen": alert_setup_by_key.get(alert_key),
                    "prediction_seen": _prediction_seen_for(alert_key),
                    "advisor_seen": (dict(advisor_seen) if advisor_seen else None),
                    "co_fired_keys": (
                        [ak for _, _, ak in alerts_to_send if ak != alert_key]
                        if cfg.ENABLE_SINGLE_ACTIVE_TRADE else None
                    ),
                    **exhaustion_trade_fields(
                        context, "buy" if alert_key in BUY_ALERT_KEYS else "sell"),
                    **divergence_trade_fields(
                        context, "buy" if alert_key in BUY_ALERT_KEYS else "sell", alert_key),
                }
                # ── NEW: compute effective score after macro/cluster ──
                eff_score = s
                eff_required = None
                macro_mult = None
                clust_pen = None
                if macro_shadow is not None:
                    macro_mult = macro_shadow.get("multiplier") 
                if cluster_context is not None:
                    # Per-alert direction, not the batch's. A mixed-direction
                    # batch must price each side against its own cluster pct.
                    alert_is_buy = alert_key in BUY_ALERT_KEYS
                    cluster_pct = (
                        cluster_context.buy_pct if alert_is_buy
                        else cluster_context.sell_pct
                    )
                    if cluster_pct > cfg.CLUSTER_PCT_THRESHOLD:
                        clust_pen = cfg.CLUSTER_PENALTY_PCT
                if clust_pen is not None and s is not None:
                    eff_score = s * (1 - clust_pen)

                if t is not None and t > 0:
                    abs_floor = cfg.CONFLUENCE_MIN_ABS_SCORE
                    if getattr(cfg, "ENABLE_PAIR_THRESHOLDS", False):
                        _pair_floor = (
                            pair_thresholds.get(pair_name) if pair_thresholds is not None
                            else await sdb.get_pair_threshold(pair_name)
                        )
                        if _pair_floor is not None:
                            abs_floor = _pair_floor
                    pct_floor = t * (cfg.CONFLUENCE_MIN_PCT / 100.0)

                    eff_required = max(pct_floor, abs_floor)
                    if macro_mult is not None and getattr(cfg, "MACRO_CONTEXT_LIVE", False):
                        eff_required = eff_required * macro_mult

                _outcome_kw: Dict[str, Any] = dict(
                    pair=pair_name, alert_key=alert_key,
                    direction="buy" if alert_key in BUY_ALERT_KEYS else "sell",
                    entry_ts=ts_curr, entry_price=close_curr,
                    confluence_score=s, confluence_total=t, confluence_votes=v,
                    adx_val=adx_val,
                    context=trigger_context,
                    signal_price=close_curr,
                    # ── NEW: effective gate state ──
                    effective_score=eff_score,
                    effective_required=eff_required,
                    macro_multiplier=macro_mult,
                    cluster_penalty=clust_pen,
                    gate_passed=True,
                )
                if sink is not None:
                    sink.append(_outcome_kw)
                else:
                    _rec_ok = await sdb.record_pending_outcome(**_outcome_kw)
                    if _rec_ok is False and not getattr(sdb, "degraded", False):
                        # Plain SET on a deterministic key: a retry is idempotent.
                        _rec_ok = await sdb.record_pending_outcome(**_outcome_kw)
                    if _rec_ok is False:
                        DEDUP_STATS["outcome_record_failed"] = DEDUP_STATS.get("outcome_record_failed", 0) + 1
                        logger_pair.error(
                            f"[{pair_name}] ALERT DELIVERED BUT OUTCOME NOT RECORDED: {alert_key} @ {ts_curr} "
                            f"(entry {close_curr}); it will be missing from Brain statistics"
                        )
            await asyncio.gather(*(_record_one(alert_key) for _, _, alert_key in to_record))

        coalesced_dedup_key: Optional[str] = None
        if alerts_to_send and cfg.ENABLE_ALERT_COALESCING:
            buy_present = any(ak in BUY_ALERT_KEYS for _, _, ak in alerts_to_send)
            sell_present = any(ak in SELL_ALERT_KEYS for _, _, ak in alerts_to_send)
            direction = "MIXED" if (buy_present and sell_present) else ("BUY" if buy_present else "SELL")
            coalesced_dedup_key = f"coalesced_{direction}"

            _coalesce_window = await coalesce_window_for(
                sdb, [ak for _, _, ak in alerts_to_send]
            )
            claim = await sdb.claim_coalesced_alert(
                pair_name, coalesced_dedup_key, ts_curr,
                window_sec=_coalesce_window,
            )
            if claim is None and await sdb.maybe_recover_from_degraded():
                # Redis is healthy again: retry the claim once instead of
                # silencing this alert for the whole run.
                claim = await sdb.claim_coalesced_alert(
                    pair_name, coalesced_dedup_key, ts_curr,
                    window_sec=_coalesce_window,
                )
                if claim is not None:
                    DEDUP_STATS["recovered_midrun"] += 1
                    logger_pair.info(
                        f"[{pair_name}] Redis recovered mid-run — coalesce claim retried"
                    )
            should_send = claim is True
            if should_send:
                DEDUP_STATS["claims_taken"] += 1
            elif claim is None:
                # Redis error/degraded: not a real duplicate. Do not mark the
                # candle processed, so a re-evaluation of this candle can retry.
                logger_pair.warning(
                    f"[{pair_name}] Coalesce claim failed (Redis error/degraded) — "
                    f"alert not sent; candle NOT marked processed"
                )
                return pair_name, {
                    "state": "SUPPRESSED_DEDUP_ERROR",
                    "ts": int(time.time()),
                    "summary": {
                        "alerts": 0,
                        "future_cloud": (
                            "green"
                            if cloud_up
                            else "red"
                            if cloud_down
                            else "neutral"
                        ),
                        "hist_rma": round(hist_curr, 4),
                        "suppression": "Dedup claim failed (Redis) — candle left open for retry",
                    },
                }, None
            else:
                DEDUP_STATS["coalesced_suppressed"] += 1
            if not should_send:
                logger_pair.info(
                    f"[{pair_name}] Coalesced {direction} dedup — "
                    f"Telegram send suppressed; no real-outcome record was written "
                    f"for this candle (records are written only after delivery)."
                )

                # Nothing to cancel: pending outcomes are only written AFTER Telegram
                # confirms delivery (deferred_record), so none exist for this candle.
                await _persist_resets_when_blocked()
                await sdb.set_last_processed_candle_ts(pair_name, ts_curr)
                return pair_name, {
                    "state": "COALESCED",
                    "ts": int(time.time()),
                    "summary": {
                        "alerts": 0,
                        "future_cloud": (
                            "green"
                            if cloud_up
                            else "red"
                            if cloud_down
                            else "neutral"
                        ),
                        "hist_rma": round(hist_curr, 4),
                        "suppression": (
                            f"Coalesced within "
                            f"{cfg.COALESCE_DEDUP_WINDOW_SEC}s — "
                            f"message suppressed; no real outcome recorded"
                        ),
                    },
                }, None

        elif alerts_to_send:
            keys_to_check = [alert_key for _, _, alert_key in alerts_to_send]
            if getattr(sdb, "degraded", False) and await sdb.maybe_recover_from_degraded():
                DEDUP_STATS["recovered_midrun"] += 1
                logger_pair.info(
                    f"[{pair_name}] Redis recovered mid-run — dedup claims proceed"
                )
            claim_results = await sdb.batch_check_recent_alerts(
                pair_name, keys_to_check, ts_curr,
                windows=await sdb.get_adaptive_dedup_windows(),
            )
            if claim_results is None:
                # Redis error/degraded: not a real duplicate. Do not mark the
                # candle processed, so a re-evaluation of this candle can retry.
                logger_pair.warning(
                    f"[{pair_name}] Dedup claim failed (Redis error/degraded) — "
                    f"alerts not sent; candle NOT marked processed"
                )
                return pair_name, {
                    "state": "SUPPRESSED_DEDUP_ERROR",
                    "ts": int(time.time()),
                    "summary": {
                        "alerts": 0,
                        "future_cloud": (
                            "green"
                            if cloud_up
                            else "red"
                            if cloud_down
                            else "neutral"
                        ),
                        "hist_rma": round(hist_curr, 4),
                        "suppression": "Dedup claim failed (Redis) — candle left open for retry",
                    },
                }, None
            deduped_alerts = []
            for alert_title, alert_extra, alert_key in alerts_to_send:
                if not claim_results.get(alert_key, False):
                    logger_pair.debug(f"Alert {alert_key} skipped (dedup window)")
                    DEDUP_STATS["duplicate_suppressed"] += 1
                    continue
                deduped_alerts.append((alert_title, alert_extra, alert_key))
            DEDUP_STATS["claims_taken"] += len(deduped_alerts)
            alerts_to_send = deduped_alerts

        # S/R events also claim their own identity (zone + candle, or zone + break for a retest).
        mtf_claims: List[str] = []
        if alerts_to_send and not cfg.DRY_RUN_MODE:
            mtf_claims, alerts_to_send = await _mtf_claim_events(sdb, pair_name, context, alerts_to_send, ts_curr)
            if alerts_to_send:
                _pd_claims, alerts_to_send = await _pdhl_claim(sdb, pair_name, alerts_to_send, ts_curr)
                mtf_claims += _pd_claims
            if not alerts_to_send and coalesced_dedup_key:
                await sdb.release_recent_alert(pair_name, coalesced_dedup_key)

        async def _release_dedup_claims() -> None:
            """Releases whichever kind of claim was taken in step 4 above."""
            DEDUP_STATS["released"] += 1
            sdb.book_release(pair_name)      # an alert that is not sent must not keep its directional-book slot
            for event_id in mtf_claims:
                await sdb.release_recent_alert(pair_name, event_id)
            if coalesced_dedup_key:
                await sdb.release_recent_alert(pair_name, coalesced_dedup_key)
            else:
                for _, _, alert_key in alerts_to_send:
                    await sdb.release_recent_alert(pair_name, alert_key)

        new_alert_activations: List[Tuple[str, str, Optional[int]]] = []
        for _, _, alert_key in alerts_to_send:
            new_alert_activations.append(
                (f"{pair_name}:{ALERT_KEYS[alert_key]}", "ACTIVE", None)
            )
        new_alert_activations.extend(
            _mtf_mark_changes(pair_name, context, [k for _, _, k in alerts_to_send]))
        new_alert_activations.extend(
            _pdhl_fired_changes(pair_name, [k for _, _, k in alerts_to_send], ts_curr))

        # One recorded trade per pair at a time. The alert is still sent; it is only
        # labelled and, when a trade is already open, not recorded for the Brain.
        record_status = "RECORDED"
        record_active: Optional[Dict[str, Any]] = None
        record_line: Optional[str] = None
        cloud_line: Optional[str] = None
        # Verdict + conviction exactly as shown on Telegram; stored with the trade
        # (context["advisor_seen"]) before the outcome exists, so the Trust Meter can
        # later grade them. Filled by build_pair_msg_and_verdict(decision_sink=...).
        advisor_seen: Dict[str, Any] = {}
        if alerts_to_send and cfg.ENABLE_WIN_RATE_FILTER and cfg.ENABLE_TRADE_CLOSE_NOTICE:
            _cd_fn = getattr(sdb, "in_trade_cooldown", None)
            _cd_hit = await _cd_fn(pair_name, ts_curr, direction="buy" if is_buy_batch else "sell") if _cd_fn else None
            if _cd_hit is not None:
                record_status = "COOLDOWN"
                record_active = {
                    "hit_ts": _cd_hit,
                    "until_ts": _cd_hit + int(cfg.TRADE_CLOSE_COOLDOWN_CANDLES) * 900,
                }
                record_line = _record_status_line(record_status, record_active)
        if (
            record_status != "COOLDOWN"
            and cfg.ENABLE_SINGLE_ACTIVE_TRADE and alerts_to_send and cfg.ENABLE_WIN_RATE_FILTER
        ):
            record_active = await sdb.get_active_trade(pair_name)
            if record_active:
                record_status = "IGNORED"
            record_line = _record_status_line(record_status, record_active)
        if record_status == "RECORDED" and alerts_to_send and cfg.ENABLE_WIN_RATE_FILTER and cfg.ENABLE_SINGLE_ACTIVE_TRADE:
            _bk_dir = "buy" if is_buy_batch else "sell"
            _bk_ok, _bk_n, _bk_cap = await sdb.book_check_and_reserve(pair_name, _bk_dir)
            if not _bk_ok:
                record_status = "IGNORED"
                record_active = {"pair": pair_name, "alert_key": "", "direction": _bk_dir,
                                 "entry_ts": int(ts_curr), "book_full": True, "open_n": _bk_n, "cap": _bk_cap}
                record_line = _record_status_line(record_status, record_active)
        if record_status == "RECORDED" and alerts_to_send and cfg.ENABLE_DAY_LIMITS and cfg.ENABLE_WIN_RATE_FILTER:
            _limited = await day_limits.record_status(sdb, pair_name, "buy" if is_buy_batch else "sell", int(ts_curr))
            if _limited is not None:
                sdb.book_release(pair_name)
                record_status, record_active = _limited
                record_line = _record_status_line(record_status, record_active)
        if record_status == "RECORDED" and alerts_to_send and cfg.ENABLE_BRAIN:
            # Never blocks anything: the alert is sent AND recorded. The open shadow row is
            # flagged overlapped_by_recorded when the trade is written (state.mark_shadow_overlap).
            try:
                _osh = await sdb.get_active_shadow_trade(pair_name, elliott=None)
            except Exception:
                _osh = None
            if _osh and int(_osh.get("entry_ts", 0)) < int(ts_curr):
                _base = record_line or _record_status_line("RECORDED", None)
                record_line = f"{_base} (👁 Shadow was open)"

        if alerts_to_send and cfg.ENABLE_CLOUD_VOTE_LINE and record_status != "IGNORED":
            _cloud_line = _cloud_vote_line(gr, bool(is_buy_batch))
            logger_pair.info(f"[{pair_name}] {_cloud_line}")
            cloud_line = _cloud_line

        if batch_mode and alerts_to_send:
            direction = "buy" if is_buy_batch else "sell"
            items = [(t, e) for t, e, _ in alerts_to_send[:25]]
            keys = [k for _, _, k in alerts_to_send[:25]]
            _req_msg = (
                _required_confluence_fn(confluence_total)
                if _required_confluence_fn is not None and cfg.ENABLE_CONFLUENCE_GATE and confluence_total else None
            )
            _evidence_cards = await _evidence_cards_for(brain_engine, keys, direction)
            _setup_sink: Dict[str, Any] = {}
            msg, pair_verdict = build_pair_msg_and_verdict(
                pair=pair_name,
                direction=direction,
                price=close_curr,
                ts=ts_curr,
                score=confluence_score,
                total=confluence_total,
                items=items,
                keys=keys,
                tq_by_key=alert_tq_by_key,
                pb_by_key=alert_pb_by_key,
                adx_val=adx_val,
                votes=confluence_votes_buy if is_buy_batch else confluence_votes_sell,
                required=_req_msg,
                bias_context=bias_context,
                logger_pair=logger_pair,
                record_line=record_line,
                cloud_line=cloud_line,
                pullback_line=_join_lines(
                    pullback_message_line(context, direction, keys),
                    exhaustion_message_line(context, direction, keys),
                    divergence_message_line(context, direction, keys),
                    mtf_sr_message_line(context, direction, keys),
                    setup_message_line(alert_setup_by_key, keys),
                ),
                decision_sink=advisor_seen,
                exhaustion=exhaustion_info_for_verdict(context, direction, keys),
                evidence_by_key=_evidence_cards,
                short=(record_status == "IGNORED"),
                setup_sink=_setup_sink,
            )
            msg_body = msg
            # Outcome recording and ACTIVE-state activation are DEFERRED to the
            # dispatcher, which runs them only after Telegram confirms delivery.
            # A failed or truncated send therefore never creates a phantom trade.
            deferred_activations: List[StateChange] = []
            deferred_record: Optional[Callable[[], Awaitable[None]]] = None
            if not cfg.DRY_RUN_MODE:
                assert cached_snapshot is not None
                reconfirmed, mark_agrees = await _confirm_alert_candle(
                    fetcher, symbol, pair_name, ts_curr, cached_snapshot,
                    is_green, is_red, reference_time, logger_pair,
                )
                if reconfirmed is None:
                    logger_pair.warning(
                        f"[{pair_name}] Confirmation still inconclusive after "
                        f"{CONFIRM_RETRY_ATTEMPTS} tries — NOT sent as an alert; dedup "
                        f"claim released; separate 'unconfirmed' notice sent instead"
                    )
                    await _release_dedup_claims()
                    await _persist_resets_when_blocked()
                    await _notify_unconfirmed_signal(
                        telegram_queue, pair_name, alerts_to_send, ts_curr,
                        "candle data unavailable", logger_pair,
                    )
                    return pair_name, {
                        "state": "SUPPRESSED_RECONFIRM_INCONCLUSIVE",
                        "ts": int(time.time()),
                        "summary": {
                            "alerts": 0,
                            "future_cloud": "green" if cloud_up else "red" if cloud_down else "neutral",
                            "hist_rma": round(hist_curr, 4),
                            "suppression": "Confirmation inconclusive after retries — unconfirmed notice sent, no alert",
                        },
                    }, None
                elif reconfirmed is False:
                    logger_pair.warning(
                        f"[{pair_name}] 🔁 Confirmed repaint in send-queue window — "
                        f"alert suppressed, dedup claim released (nothing was sent)"
                    )
                    DEDUP_STATS["kept_repaint"] += 1
                    await _release_dedup_claims()
                    await _persist_resets_when_blocked()
                    await sdb.set_last_processed_candle_ts(pair_name, ts_curr)
                    return pair_name, {
                        "state": "SUPPRESSED_REPAINT_CONFIRMED",
                        "ts": int(time.time()),
                        "summary": {
                            "alerts": 0,
                            "future_cloud": "green" if cloud_up else "red" if cloud_down else "neutral",
                            "hist_rma": round(hist_curr, 4),
                            "suppression": "Confirmed candle repaint — alert suppressed, claim released",
                        },
                    }, None
                elif mark_agrees is None:
                    logger_pair.warning(
                        f"[{pair_name}] Mark price check still inconclusive after "
                        f"{CONFIRM_RETRY_ATTEMPTS} tries — NOT sent as an alert; dedup "
                        f"claim released; separate 'unconfirmed' notice sent instead"
                    )
                    await _release_dedup_claims()
                    await _persist_resets_when_blocked()
                    await _notify_unconfirmed_signal(
                        telegram_queue, pair_name, alerts_to_send, ts_curr,
                        "mark price unavailable", logger_pair,
                    )
                    return pair_name, {
                        "state": "SUPPRESSED_MARK_INCONCLUSIVE",
                        "ts": int(time.time()),
                        "summary": {
                            "alerts": 0,
                            "future_cloud": "green" if cloud_up else "red" if cloud_down else "neutral",
                            "hist_rma": round(hist_curr, 4),
                            "suppression": "Mark price check inconclusive after retries — unconfirmed notice sent, no alert",
                        },
                    }, None

                elif mark_agrees is False:
                    logger_pair.warning(
                        f"[{pair_name}] Mark price disagreement confirmed — alert suppressed, "
                        f"dedup claim released (nothing was sent)"
                    )
                    DEDUP_STATS["kept_mark_disagree"] += 1
                    await _release_dedup_claims()
                    await _persist_resets_when_blocked()
                    await sdb.set_last_processed_candle_ts(pair_name, ts_curr)
                    return pair_name, {
                        "state": "SUPPRESSED_MARK_DISAGREEMENT",
                        "ts": int(time.time()),
                        "summary": {
                            "alerts": 0,
                            "future_cloud": "green" if cloud_up else "red" if cloud_down else "neutral",
                            "hist_rma": round(hist_curr, 4),
                            "suppression": "Mark price disagreement confirmed — alert suppressed, claim released",
                        },
                    }, None

                # ─ Reached only when reconfirm is True AND mark_agrees is True ──
                # 1. Hand outcome recording + ACTIVE activations to the dispatcher;
                #    it runs them only after the Telegram send succeeds.
                if cfg.ENABLE_WIN_RATE_FILTER:
                    deferred_record = _record_win_rates
                deferred_activations = list(new_alert_activations)

                # 2. Commit the remaining (non-activation) state changes now.
                if all_state_changes:
                    persist_ok = await sdb.atomic_batch_update(all_state_changes)
                    if not persist_ok:
                        logger_pair.error(
                            f"[{pair_name}] State persistence failed — alert state may be inconsistent this run"
                        )
                    # Clear the list to prevent double-writing later
                    all_state_changes.clear()

            logger_pair.info(
                f"🌐🎯🟢 Queued {len(alerts_to_send)} alert(s) for {pair_name} | "
                f"Keys: {[ak for _, _, ak in alerts_to_send]} → batch dispatch"
            )

            first_key = alerts_to_send[0][2]
            direction = "buy" if first_key in BUY_ALERT_KEYS else "sell"
            dedup_keys: List[str] = []
            if coalesced_dedup_key:
                dedup_keys.append(coalesced_dedup_key)
            else:
                for _, _, alert_key in alerts_to_send:
                    dedup_keys.append(alert_key)
            dedup_keys.extend(mtf_claims)

            async def _record_cap_shadow(reason: str, _alerts: List[Tuple[str, str, str]] = list(alerts_to_send), _adv: Dict[str, Any] = dict(advisor_seen)) -> None:
                await _record_counterfactual_block(
                    sdb, pair_name, _alerts, ts_curr, close_curr,
                    block_reason=reason,
                    confluence_scores={ak: _confluence_for(ak) for _, _, ak in _alerts},
                    gr=gr, context=context,
                    logger_pair=logger_pair,
                    extra_context={"advisor_seen": _adv} if _adv else None,
                )

            # ── Delivery firewall flag (restrict-only; live drops, shadow only logs; fail-open) ─
            _fw_drop = False
            _fw_mode = str(getattr(cfg, "ALERT_FIREWALL_MODE", "off"))
            if _fw_mode != "off" and pair_verdict and pair_verdict != "TAKE" and brain_engine is not None:
                try:
                    _fw = brain_engine.playbook_extra("firewall") or {}
                    if pair_verdict in set(_fw.get("armed") or []) and pair_verdict in set(str(cfg.ALERT_FIREWALL_DROP).split(",")):
                        if _fw_mode == "live":
                            _fw_drop = True
                        else:
                            logger_pair.info(f"[{pair_name}] 🛡️ FIREWALL (shadow, still sent) {pair_verdict} pair message")
                except Exception:
                    _fw_drop = False
            payload = AlertPayload(
                pair_name=pair_name,
                direction=direction,
                score=confluence_score,
                total=confluence_total,
                msg_body=msg_body,
                dedup_keys=dedup_keys,
                state_changes=deferred_activations,   # committed by the dispatcher after delivery
                budget_count=len(alerts_to_send),
                ts=ts_curr,
                macro_shadow=macro_shadow,
                alert_keys=[ak for _, _, ak in alerts_to_send],
                record_win_rate=deferred_record,      # runs only after Telegram confirms delivery
                record_win_rate_after_send=None,
                mark_candle_processed=True,    # dispatcher marks candle after delivery
                verdict=pair_verdict,
                record_shadow=_record_cap_shadow,
                firewall_drop=_fw_drop,
                setup_names=list(_setup_sink.get("names") or []),
            )
            return pair_name, {
                "state": "BATCHED",
                "ts": int(time.time()),
                "summary": {
                    "alerts": len(alerts_to_send),
                    "future_cloud": "green" if cloud_up else "red" if cloud_down else "neutral",
                    "hist_rma": round(hist_curr, 4),
                    "suppression": "Batched for combined dispatch"
                }
            }, payload

        # ═══════════════════════════════════════════════════════════
        # IMMEDIATE MODE  →  legacy per-pair Telegram send (unchanged logic)
        # ═══════════════════════════════════════════════════════════
        async def _refund_alert_budget(n: int) -> None:
            """Undo the optimistic budget reservation when a send does not go out."""
            if n > 0 and alerts_sent_ref is not None and alerts_sent_lock is not None:
                async with alerts_sent_lock:
                    alerts_sent_ref[0] = max(0, alerts_sent_ref[0] - n)

        limit_reached = False

        if alerts_to_send and alerts_sent_ref is not None and alerts_sent_lock is not None:
            async with alerts_sent_lock:
                current_total = alerts_sent_ref[0]
                if current_total >= max_alerts_per_run:
                    limit_reached = True
                else:
                    alerts_sent_ref[0] += len(alerts_to_send)

            if limit_reached:
                logger_pair.warning(
                    f"Global alert limit reached ({current_total}/{max_alerts_per_run}), "
                    f"skipping {len(alerts_to_send)} alerts for {pair_name}"
                )
                if all_state_changes:
                    persist_ok = await sdb.atomic_batch_update(all_state_changes)
                    if not persist_ok:
                        logger_pair.error(
                            f"[{pair_name}] State persistence failed — alert state may be inconsistent this run"
                        )
                await _release_dedup_claims()
                return pair_name, {
                    "state": "LIMIT_REACHED",
                    "ts": int(time.time()),
                    "summary": {
                        "alerts": 0,
                        "future_cloud": "green" if cloud_up else "red" if cloud_down else "neutral",
                        "hist_rma": round(hist_curr, 4),
                        "suppression": f"Global limit {max_alerts_per_run} reached"
                    }
                }, None
        if alerts_to_send:
            budget_refunded = False
            confirmation_blocked = False
            direction = "buy" if is_buy_batch else "sell"
            items = [(t, e) for t, e, _ in alerts_to_send[:25]]
            keys = [k for _, _, k in alerts_to_send[:25]]
            _req_msg = (
                _required_confluence_fn(confluence_total)
                if _required_confluence_fn is not None and cfg.ENABLE_CONFLUENCE_GATE and confluence_total else None
            )
            _evidence_cards = await _evidence_cards_for(brain_engine, keys, direction)
            msg, _ = build_pair_msg_and_verdict(
                pair=pair_name,
                direction=direction,
                price=close_curr,
                ts=ts_curr,
                score=confluence_score,
                total=confluence_total,
                items=items,
                keys=keys,
                tq_by_key=alert_tq_by_key,
                pb_by_key=alert_pb_by_key,
                adx_val=adx_val,
                votes=confluence_votes_buy if is_buy_batch else confluence_votes_sell,
                required=_req_msg,
                bias_context=bias_context,
                logger_pair=logger_pair,
                record_line=record_line,
                pullback_line=_join_lines(
                    pullback_message_line(context, direction, keys),
                    exhaustion_message_line(context, direction, keys),
                    divergence_message_line(context, direction, keys),
                    mtf_sr_message_line(context, direction, keys),
                    setup_message_line(alert_setup_by_key, keys),
                ),
                decision_sink=advisor_seen,
                exhaustion=exhaustion_info_for_verdict(context, direction, keys),
                evidence_by_key=_evidence_cards,
            )
            # Footer: candle OPEN time (e.g. 16:00 for the 16:00-16:15 candle,
            # delivered ~16:16). The timestamp is always present; the bias
            # header is optional.
            date_str = format_ist_time(ts_curr, '%d-%m-%Y')
            time_str = format_ist_time(ts_curr, '%H:%M IST')
            spacing = " " * 24
            datetime_line = (
                f"📆  {escape_markdown_v2(date_str)}"
                f"{spacing}⏰ {escape_markdown_v2(time_str)}"
            )
            if cfg.ENABLE_BIAS_HEADER and bias_context is not None:
                msg = (
                    f"{msg}\n{DIVIDER}\n"
                    f"{_format_bias_header(bias_context)}\n"
                    f"{datetime_line}"
                )
            else:
                msg = f"{msg}\n{DIVIDER}\n{datetime_line}"

            try:
                if not cfg.DRY_RUN_MODE:
                    assert cached_snapshot is not None
                    reconfirmed, mark_agrees = await _confirm_alert_candle(
                        fetcher, symbol, pair_name, ts_curr, cached_snapshot,
                        is_green, is_red, reference_time, logger_pair,
                    )

                    if reconfirmed is None:
                        logger_pair.warning(
                            f"[{pair_name}] Confirmation inconclusive — alert suppressed this run, "
                            f"dedup key RELEASED so it can retry next run"
                        )
                        await _release_dedup_claims()
                        await _refund_alert_budget(len(alerts_to_send))
                        budget_refunded = True
                        confirmation_blocked = True   # NEW
                        send_success = False
                    elif reconfirmed is False:
                        logger_pair.warning(
                            f"[{pair_name}] 🔁 Confirmed repaint in send-queue window — "
                            f"alert suppressed, dedup key KEPT to prevent duplicates"
                        )
                        DEDUP_STATS["kept_repaint"] += 1
                        for event_id in mtf_claims:
                            await sdb.release_recent_alert(pair_name, event_id)
                        await _refund_alert_budget(len(alerts_to_send))
                        budget_refunded = True
                        confirmation_blocked = True   # NEW
                        send_success = False
                    elif mark_agrees is None:
                        logger_pair.warning(
                            f"[{pair_name}] Mark price check inconclusive — alert suppressed this run, "
                            f"dedup key RELEASED so it can retry next run"
                        )
                        await _release_dedup_claims()
                        await _refund_alert_budget(len(alerts_to_send))
                        budget_refunded = True
                        confirmation_blocked = True   # NEW
                        send_success = False
                    elif mark_agrees is False:
                        logger_pair.warning(
                            f"[{pair_name}] Mark price disagreement confirmed — alert suppressed, "
                            f"dedup key KEPT to prevent duplicates"
                        )
                        DEDUP_STATS["kept_mark_disagree"] += 1
                        for event_id in mtf_claims:
                            await sdb.release_recent_alert(pair_name, event_id)
                        await _refund_alert_budget(len(alerts_to_send))
                        budget_refunded = True
                        confirmation_blocked = True   # NEW
                        send_success = False
                    else:
                        # Commit the non-activation state changes BEFORE the network I/O.
                        if all_state_changes:
                            persist_ok = await sdb.atomic_batch_update(all_state_changes)
                            if not persist_ok:
                                logger_pair.error(
                                    f"[{pair_name}] State persistence failed — alert state may be inconsistent this run"
                                )
                            all_state_changes.clear()

                        _kb1 = (build_keyboard([(pair_name, direction, ts_curr)],
                                               int(getattr(cfg, "TAKE_SKIP_MAX_ROWS", 8)))
                                if _buttons_on(telegram_queue) else None)
                        if _kb1 is not None:
                            send_success = (await telegram_queue.send_with_markup(msg, _kb1)) is not None
                        else:
                            send_success = await telegram_queue.send(msg)

                        # Outcome + ACTIVE state only once Telegram confirmed delivery,
                        # so a failed send never leaves a phantom trade behind.
                        if send_success:
                            if cfg.ENABLE_WIN_RATE_FILTER:
                                await _record_win_rates()
                            if new_alert_activations:
                                await sdb.atomic_batch_update(new_alert_activations)

                    if send_success:
                        # State and outcome were committed just above. Mark the candle
                        # as processed so this exact candle is not re-evaluated.
                        await sdb.set_last_processed_candle_ts(pair_name, ts_curr)
                        logger_pair.info(
                            f"🔔🎯🟢 Sent {len(alerts_to_send)} alerts for {pair_name} | "
                            f"Keys: {[ak for _, _, ak in alerts_to_send]}"
                        )
                    elif confirmation_blocked:
                        logger_pair.info(
                            f"Alert suppressed by confirmation check | {pair_name} | "
                            f"Outcome NOT recorded, state NOT committed, candle NOT marked "
                            f"processed — will retry next run"
                        )
                    else:
                        # The DLQ now owns delivery. Capture what normally follows a confirmed send
                        # (outcome rows + ACTIVE markers) and park it WITH the message, as the combined
                        # path does, so a replayed alert is recorded and tracked like any other one.
                        _owed: List[Dict[str, Any]] = []
                        if cfg.ENABLE_WIN_RATE_FILTER:
                            try:
                                await _record_win_rates(_owed)   # sink mode: builds the rows, writes nothing
                            except Exception as _owe:
                                logger_pair.warning(f"[{pair_name}] could not capture outcome rows for DLQ: {_owe}")
                                _owed = []
                        if await queue_failed_alert(
                            sdb, pair_name, msg, ts_curr,
                            ([coalesced_dedup_key] if coalesced_dedup_key
                             else [ak for _, _, ak in alerts_to_send]) + mtf_claims,
                            "single_path", logger_pair,
                            state_changes=list(new_alert_activations), outcomes=_owed,
                        ):
                            await sdb.set_last_processed_candle_ts(pair_name, ts_curr)
                        else:
                            await _release_dedup_claims()
                        logger_pair.error(
                            f"Alert send failed | {pair_name} | "
                            f"Outcome NOT recorded, state NOT activated, budget consumed | "
                            f"Dedup claim retained to prevent duplicate Telegram delivery"
                        )
                else:
                    all_state_changes.extend(new_alert_activations)
                    logger_pair.info(f"[DRY RUN] Would send: {msg[:100]}...")
            except Exception as e:
                if not budget_refunded:
                    await _refund_alert_budget(len(alerts_to_send))
                logger_pair.error(
                    f"Alert dispatch exception for {pair_name}: {e} | "
                    f"State NOT marked ACTIVE, dedup key retained, budget refunded — "
                    f"will not retry until window expires"
                )
        if all_state_changes:
            await sdb.atomic_batch_update(all_state_changes)

        failed_conditions = [
            name for name, val in [
                ("buy_common", buy_common),
                ("sell_common", sell_common),
            ] if not val
        ]
        reasons = []
        if not alerts_to_send:
            if not buy_common and not sell_common:
                reasons.append("Trend filter blocked")
            if context.get("pivot_suppressions"):
                reasons.extend(context["pivot_suppressions"])

            if ppo_prev <= 0 and ppo_curr > 0 and not buy_common:
                if not base_buy_trend:
                    reasons.append("PPO>0 blocked: base_buy_trend=False")
                elif not confirmation_buy:
                    reasons.append("PPO>0 blocked: confirmation_buy=False (future cloud)")
                elif not is_valid_for_buy:
                    reasons.append("PPO>0 blocked: Knox rejected candle (wick/color/timing)")
                else:
                    reasons.append(
                        f"PPO>0 blocked: market filter "
                        f"(adx_ok={adx_ok} [{adx_val:.1f} vs {adx_adaptive_threshold:.1f}], "
                        f"rvol_ok={rvol_ok})"
                    )
            if ppo_prev >= 0 and ppo_curr < 0 and not sell_common:
                if not base_sell_trend:
                    reasons.append("PPO<0 blocked: base_sell_trend=False")
                elif not confirmation_sell:
                    reasons.append("PPO<0 blocked: confirmation_sell=False (future cloud)")
                elif not is_valid_for_sell:
                    reasons.append("PPO<0 blocked: Knox rejected candle (wick/color/timing)")
                else:
                    reasons.append(
                        f"PPO<0 blocked: market filter "
                        f"(adx_ok={adx_ok} [{adx_val:.1f} vs {adx_adaptive_threshold:.1f}], "

                        f"rvol_ok={rvol_ok})"
                    )
       
            if ppo_prev <= ppo_static_level and ppo_curr > ppo_static_level and not buy_common:
                if not base_buy_trend:
                    reasons.append("PPO>+static blocked: base_buy_trend=False")
                elif not confirmation_buy:
                    reasons.append("PPO>+static blocked: confirmation_buy=False (future cloud)")
                elif not is_valid_for_buy:
                    reasons.append("PPO>+static blocked: Knox rejected candle")
                else:
                    reasons.append(
                        f"PPO>+{ppo_static_level:.2f} blocked: market filter "
                        f"(adx_ok={adx_ok} [{adx_val:.1f} vs {adx_adaptive_threshold:.1f}], "
                        f"rvol_ok={rvol_ok})"             
                    )
        
            if ppo_prev >= -ppo_static_level and ppo_curr < -ppo_static_level and not sell_common:
                if not base_sell_trend:
                    reasons.append("PPO<-static blocked: base_sell_trend=False")
                elif not confirmation_sell:
                    reasons.append("PPO<-static blocked: confirmation_sell=False (future cloud)")
                elif not is_valid_for_sell:
                    reasons.append("PPO<-static blocked: Knox rejected candle")
                else:
                    reasons.append(
                    f"PPO<-{ppo_static_level:.2f} blocked: market filter "
                    f"(adx_ok={adx_ok} [{adx_val:.1f} vs {adx_adaptive_threshold:.1f}], "
                    f"rvol_ok={rvol_ok})"
                )
            if ppo_prev <= ppo_cross_level and ppo_curr > ppo_cross_level and not buy_common:
                if not base_buy_trend:
                    reasons.append(f"PPO>+{ppo_cross_level:.2f} blocked: base_buy_trend=False")
                elif not confirmation_buy:
                    reasons.append(f"PPO>+{ppo_cross_level:.2f} blocked: confirmation_buy=False (future cloud)")
                elif not is_valid_for_buy:
                    reasons.append(f"PPO>+{ppo_cross_level:.2f} blocked: Knox rejected candle")
                else:
                    reasons.append(
                        f"PPO>+{ppo_cross_level:.2f} blocked: market filter "
                        f"(adx_ok={adx_ok} [{adx_val:.1f} vs {adx_adaptive_threshold:.1f}], "
                        f"rvol_ok={rvol_ok})"
                    )

            if ppo_prev >= -ppo_cross_level and ppo_curr < -ppo_cross_level and not sell_common:
                if not base_sell_trend:
                    reasons.append(f"PPO<-{ppo_cross_level:.2f} blocked: base_sell_trend=False")
                elif not confirmation_sell:
                    reasons.append(f"PPO<-{ppo_cross_level:.2f} blocked: confirmation_sell=False (future cloud)")
                elif not is_valid_for_sell:
                    reasons.append(f"PPO<-{ppo_cross_level:.2f} blocked: Knox rejected candle")
                else:
                    reasons.append(
                        f"PPO<-{ppo_cross_level:.2f} blocked: market filter "
                        f"(adx_ok={adx_ok} [{adx_val:.1f} vs {adx_adaptive_threshold:.1f}], "
                        f"rvol_ok={rvol_ok})"
                    )
            if rsi_prev <= rsi_ema_prev and rsi_curr > rsi_ema_curr:
                if rsi_curr >= Constants.RSI_SIGNAL_CROSS_MAX_BUY:
                    reasons.append(f"RSI>EMA5 blocked: RSI={rsi_curr:.2f} ≥ cap {Constants.RSI_SIGNAL_CROSS_MAX_BUY:g}")
                elif ppo_gate_curr >= Constants.PPO_RSI_GUARD_BUY:
                    reasons.append(f"RSI>EMA5 blocked: PPO={ppo_gate_curr:.2f} ≥ guard {Constants.PPO_RSI_GUARD_BUY}")
                elif not buy_common:
                    if not base_buy_trend:
                        reasons.append("RSI>EMA5 blocked: base_buy_trend=False")
                    elif not confirmation_buy:
                        reasons.append("RSI>EMA5 blocked: confirmation_buy=False (future cloud)")
                    elif not is_valid_for_buy:
                        reasons.append("RSI>EMA5 blocked: Knox rejected candle")
                    else:
                        reasons.append(
                            f"RSI>EMA5 blocked: market filter "
                            f"(adx_ok={adx_ok} [{adx_val:.1f} vs {adx_adaptive_threshold:.1f}], "
                            f"rvol_ok={rvol_ok})"
                        )

            if rsi_prev >= rsi_ema_prev and rsi_curr < rsi_ema_curr:
                if rsi_curr <= Constants.RSI_SIGNAL_CROSS_MIN_SELL:
                    reasons.append(f"RSI<EMA5 blocked: RSI={rsi_curr:.2f} ≤ cap {Constants.RSI_SIGNAL_CROSS_MIN_SELL:g}")
                elif ppo_gate_curr <= Constants.PPO_RSI_GUARD_SELL:
                    reasons.append(f"RSI<EMA5 blocked: PPO={ppo_gate_curr:.2f} ≤ guard {Constants.PPO_RSI_GUARD_SELL}")
                elif not sell_common:
                    if not base_sell_trend:
                        reasons.append("RSI<EMA5 blocked: base_sell_trend=False")
                    elif not confirmation_sell:
                        reasons.append("RSI<EMA5 blocked: confirmation_sell=False (future cloud)")
                    elif not is_valid_for_sell:
                        reasons.append("RSI<EMA5 blocked: Knox rejected candle")
                    else:
                        reasons.append(
                            f"RSI<EMA5 blocked: market filter "
                            f"(adx_ok={adx_ok} [{adx_val:.1f} vs {adx_adaptive_threshold:.1f}], "
                            f"rvol_ok={rvol_ok})"

                        )
    
            if cfg.ENABLE_PPO_GATE:
                if not ppo_gate_ok_buy:
                    reasons.append(f"PPO Gate buy: Gate({ppo_gate_curr:.2f}) <= Signal({ppo_gate_sig_curr:.2f})")
                if not ppo_gate_ok_sell:
                    reasons.append(f"PPO Gate sell: Gate({ppo_gate_curr:.2f}) >= Signal({ppo_gate_sig_curr:.2f})")

            if cfg.ENABLE_TK_CONVERSION_CROSS:
                if close_prev <= tk_conversion_prev and close_curr > tk_conversion_curr and not buy_common:
                    if not base_buy_trend:
                        reasons.append("Conversion up-cross blocked: base_buy_trend=False")
                    elif not confirmation_buy:
                        reasons.append("Conversion up-cross blocked: confirmation_buy=False")
                    elif not is_valid_for_buy:
                        reasons.append("Conversion up-cross blocked: Knox rejected candle")
                    else:
                        reasons.append(
                            f"Conversion up-cross blocked: market filter "
                            f"(adx_ok={adx_ok} [{adx_val:.1f} vs {adx_adaptive_threshold:.1f}], "
                            f"rvol_ok={rvol_ok})"
                        )

                if close_prev >= tk_conversion_prev and close_curr < tk_conversion_curr and not sell_common:
                    if not base_sell_trend:
                        reasons.append("Conversion down-cross blocked: base_sell_trend=False")
                    elif not confirmation_sell:
                        reasons.append("Conversion down-cross blocked: confirmation_sell=False")
                    elif not is_valid_for_sell:
                        reasons.append("Conversion down-cross blocked: Knox rejected candle")
                    else:
                        reasons.append(
                            f"Conversion down-cross blocked: market filter "
                            f"(adx_ok={adx_ok} [{adx_val:.1f} vs {adx_adaptive_threshold:.1f}], "
                            f"rvol_ok={rvol_ok})"
                        )

            if cfg.ENABLE_KIJUN_CROSS:
                if close_prev <= tk_base_prev and close_curr > tk_base_curr and not buy_common:
                    if not base_buy_trend:
                        reasons.append("Kijun up-cross blocked: base_buy_trend=False")
                    elif not confirmation_buy:
                        reasons.append("Kijun up-cross blocked: confirmation_buy=False")
                    elif not is_valid_for_buy:
                        reasons.append("Kijun up-cross blocked: Knox rejected candle")
                    else:
                        reasons.append(
                            f"Kijun up-cross blocked: market filter "
                            f"(adx_ok={adx_ok} [{adx_val:.1f} vs {adx_adaptive_threshold:.1f}], "
                            f"rvol_ok={rvol_ok})"
                        )

                if close_prev >= tk_base_prev and close_curr < tk_base_curr and not sell_common:
                    if not base_sell_trend:
                        reasons.append("Kijun down-cross blocked: base_sell_trend=False")
                    elif not confirmation_sell:
                        reasons.append("Kijun down-cross blocked: confirmation_sell=False")
                    elif not is_valid_for_sell:
                        reasons.append("Kijun down-cross blocked: Knox rejected candle")
                    else:
                        reasons.append(
                            f"Kijun down-cross blocked: market filter "
                            f"(adx_ok={adx_ok} [{adx_val:.1f} vs {adx_adaptive_threshold:.1f}], "
                            f"rvol_ok={rvol_ok})"
                        )

            if cfg.ENABLE_HIST_RMA:
                if buy_common and not hist_reversal_buy:
                    if np.isnan(hist_curr):
                        reasons.append("Hist RMA buy: NaN")
                    elif hist_curr <= 0:
                        reasons.append(f"Hist RMA buy: hist_curr={hist_curr:.2f} <= 0")
                    elif not (hist_m3 > hist_m2 > hist_m1):
                        reasons.append(f"Hist RMA buy: sequence not rising ({hist_m3:.2f} > {hist_m2:.2f} > {hist_m1:.2f})")
                    elif not (hist_curr > hist_m1):
                        reasons.append(f"Hist RMA buy: no acceleration ({hist_curr:.2f} <= {hist_m1:.2f})")
                if sell_common and not hist_reversal_sell:
                    if np.isnan(hist_curr):
                        reasons.append("Hist RMA sell: NaN")
                    elif hist_curr >= 0:
                        reasons.append(f"Hist RMA sell: hist_curr={hist_curr:.2f} >= 0")
                    elif not (hist_m3 < hist_m2 < hist_m1):
                        reasons.append(f"Hist RMA sell: sequence not falling ({hist_m3:.2f} < {hist_m2:.2f} < {hist_m1:.2f})")
                    elif not (hist_curr < hist_m1):
                        reasons.append(f"Hist RMA sell: no acceleration ({hist_curr:.2f} >= {hist_m1:.2f})")

            if cfg.RSI_GUARD_ENABLED:
                if not rsi_guard_ok_buy:
                    reasons.append(f"RSI Guard buy: RSI({rsi_guard_smooth_curr:.2f}) <= EMA({rsi_guard_ema_curr:.2f})")
                if not rsi_guard_ok_sell:
                    reasons.append(f"RSI Guard sell: RSI({rsi_guard_smooth_curr:.2f}) >= EMA({rsi_guard_ema_curr:.2f})")

            if cfg.CIRRUS_CLOUD_ENABLED:
                if gr.cirrus_ok_buy is not True:
                    reasons.append(f"Cirrus Cloud (5m) buy: {'not ready (warmup/NaN)' if gr.cirrus_ok_buy is None else 'trend not Up'}")
                if gr.cirrus_ok_sell is not True:
                    reasons.append(f"Cirrus Cloud (5m) sell: {'not ready (warmup/NaN)' if gr.cirrus_ok_sell is None else 'trend not Down'}")
            if cfg.RMA_CLOUD_ENABLED:
                if not rma_cloud_ok_buy:
                    reasons.append(f"RMA Cloud (5m) buy: RMA{cfg.RMA_CLOUD_FAST_PERIOD}({rma_cloud_fast_curr:.2f}) <= RMA{cfg.RMA_50_PERIOD}({rma_cloud_slow_curr:.2f})")
                if not rma_cloud_ok_sell:
                    reasons.append(f"RMA Cloud (5m) sell: RMA{cfg.RMA_CLOUD_FAST_PERIOD}({rma_cloud_fast_curr:.2f}) >= RMA{cfg.RMA_50_PERIOD}({rma_cloud_slow_curr:.2f})")
            if cfg.GAUSSIAN_TREND_ENABLED:
                if not gaussian_gate_ok_buy:
                    reasons.append("Gaussian Trend buy: trend not bullish (vote)")
                if not gaussian_gate_ok_sell:
                    reasons.append("Gaussian Trend sell: trend not bearish (vote)")
            _cg_need = (
                f"Gaussian 15m (veto) plus any {Constants.CLOUD_GROUP_MIN_VOTES - 1} of the other enabled clouds "
                "(RMA 5m / Cirrus 5m / Dynamic Flow 15m)"
                if Constants.CLOUD_GROUP_GAUSSIAN_VETO and cfg.GAUSSIAN_TREND_ENABLED else
                f"{Constants.CLOUD_GROUP_MIN_VOTES} of the enabled clouds "
                "(RMA 5m / Cirrus 5m / Dynamic Flow 15m / Gaussian 15m)"
            )
            if not cloud_group_ok_buy:
                reasons.append(f"Cloud group buy: need {_cg_need} — not met")
            if not cloud_group_ok_sell:
                reasons.append(f"Cloud group sell: need {_cg_need} — not met")
            if not oscillator_group_ok_buy:
                reasons.append(f"Oscillator group buy: need {Constants.OSCILLATOR_GROUP_MIN_VOTES}-of-3 (PPO/RSI/Momentum) — not met")
            if not oscillator_group_ok_sell:
                reasons.append(f"Oscillator group sell: need {Constants.OSCILLATOR_GROUP_MIN_VOTES}-of-3 (PPO/RSI/Momentum) — not met")

            logger_pair.debug(f"😒 {pair_name} | Suppression: {', '.join(reasons)}") 

        return pair_name, {
            "state": "ALERT_SENT" if alerts_to_send else "NO_SIGNAL",
            "ts": int(time.time()),
            "summary": {
                "alerts": len(alerts_to_send),
                "future_cloud": "green" if cloud_up else "red" if cloud_down else "neutral",
                "hist_rma": round(hist_curr, 4),
                "suppression": ", ".join(failed_conditions + reasons) if (failed_conditions or reasons) else "No conditions met"
            }
        }, None
    except asyncio.CancelledError:
        logger_pair.warning(f"Evaluation cancelled for {pair_name}")
        raise
    except RuntimeError as e:
        logger_pair.critical(f"🚨 INVARIANT VIOLATION in {pair_name}: {e}")
        return pair_name, {
            "state": "INVARIANT_VIOLATION",
            "ts": int(time.time()),
            "summary": {
                "alerts": 0,
                "future_cloud": "neutral",
                "hist_rma": 0.0,
                "error": str(e)
            }
        }, None
    except Exception as e:
        logger_pair.exception(
            f"❌ Error in _apply_and_dispatch_alerts for {pair_name}: {e} | Correlation: {correlation_id}"
        )
        return None