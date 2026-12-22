"""htf_sr_alerts - run-level wiring for the HTF Support / Resistance alerts.

Called once per run, after the legacy alerts. Alert only: nothing is recorded as
a trade and no legacy state is touched.

A side passes only when the candle has the right colour, passes the shared
legacy common-relaxed + wick gate (gates.legacy_common_wick_check), is not
spike-vetoed, and is a strong reversal candle OR has a small rejection-side wick
(BUY bounce: lower, BUY retest: upper, SELL bounce: upper, SELL retest: lower).

Redis: nothing at all when no level is touched; otherwise one HGETALL, the
per-alert dedup claim, and one pipeline for the changed levels.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict, List, Optional, Tuple

import htf_sr
from alerts import (
    DIVIDER, _format_bias_header, _format_price, escape_markdown_v2, queue_failed_alert,
    send_stage_message, append_to_pair_block,
)
from bot_config import Constants, cfg, format_ist_time, json_dumps, json_loads, logger
from fetcher import detect_reversal_candle_pattern_with_context, get_last_closed_index_from_array
from gates import candle_spike_veto, legacy_common_wick_check
from state import RedisStateStore, _rc

STATE_KEY = "htf_sr:state"
INTERVAL_MIN = 15


def _lengths() -> Dict[str, int]:
    return {"4H": int(cfg.HTF_SR_LEN_4H), "1H": int(cfg.HTF_SR_LEN_1H), "15m": int(cfg.HTF_SR_LEN_15M)}


def _scan_pair(pair: str, pd_15m: Any, reference_time: int) -> List[Dict[str, Any]]:
    """CPU only. At most one entry: a candle is either green or red."""
    if pd_15m is None or len(pd_15m) == 0:
        return []
    i = get_last_closed_index_from_array(pd_15m.ts, INTERVAL_MIN, reference_time, pair)
    if i is None:
        return []
    i = int(i)
    o, h, l, c = (float(pd_15m.open[i]), float(pd_15m.high[i]), float(pd_15m.low[i]), float(pd_15m.close[i]))
    if h <= l or c == o:
        return []
    side = "buy" if c > o else "sell"
    # Cheapest rejections first: the shared gate and spike guard, then the level maths.
    bull, bear, _name, _leg = detect_reversal_candle_pattern_with_context(pd_15m, i)
    if not legacy_common_wick_check(pair, pd_15m, i, reversal=(bool(bull), bool(bear)))[side][0]:
        return []
    if candle_spike_veto(pair, pd_15m, i, side)[0]:
        return []
    strong = bool(bull if side == "buy" else bear)
    ts, hi, lo, close = pd_15m.ts[:i + 1], pd_15m.high[:i + 1], pd_15m.low[:i + 1], pd_15m.close[:i + 1]
    touches: List[htf_sr.Touch] = []
    for tf, length in _lengths().items():
        levels = htf_sr.build_levels(ts, hi, lo, close, tf, length, int(cfg.HTF_SR_MAX_BARS))
        touches.extend(htf_sr.find_touches(levels, int(ts[i]), h, l, c, side))
    if not touches:
        return []
    upper = (h - max(o, c)) / (h - l)
    lower = (min(o, c) - l) / (h - l)
    limit = Constants.MIN_WICK_RATIO
    small = ({"BOUNCE": lower <= limit, "RETEST": upper <= limit} if side == "buy"
             else {"BOUNCE": upper <= limit, "RETEST": lower <= limit})
    return [{"pair": pair, "side": side, "ts": int(ts[i]), "price": c, "strong": strong,
             "small": small, "touches": touches, "t": ts, "close": close}]


def _select(cand: Dict[str, Any], state: Dict[str, List[int]]) -> List[Tuple[htf_sr.Level, str]]:
    picked: List[Tuple[htf_sr.Level, str]] = []
    for touch in cand["touches"]:
        mode = htf_sr.resolve_mode(
            touch, state.get(f"{cand['pair']}|{touch.level.level_id}"), cand["t"], cand["close"],
            retest_on=bool(cfg.ENABLE_RETEST_MODE), bounce_on=bool(cfg.ENABLE_BOUNCE_MODE),
            consumed_bounce=bool(cfg.HTF_SR_CONSUMED_BOUNCE), rearm_pct=float(cfg.REARM_PCT))
        if mode and (cand["strong"] or cand["small"][mode]):
            picked.append((touch.level, mode))
    picked.sort(key=lambda x: (htf_sr.TF_RANK[x[0].tf], x[0].price))     # 4H > 1H > 15m
    return picked


def _level_line(cand: Dict[str, Any], level: htf_sr.Level, mode: str) -> str:
    buy = cand["side"] == "buy"
    colour = "Green" if buy else "Red"
    shape = f"Strong Reversal {colour}" if cand["strong"] else f"Small-Wick {colour}"
    role = "Support" if buy else "Resistance"
    if mode == "RETEST":
        what = f"RETEST of {level.tf} {'Resistance→Support' if buy else 'Support→Resistance'}"
    else:
        what = f"BOUNCE off {level.tf} {role}"
    return f"{'🟢 BUY' if buy else '🔴 SELL'} — {what} @ {_format_price(level.price)} | 15m {shape}"


def _message(items: List[Tuple[Dict[str, Any], List[Tuple[htf_sr.Level, str]]]],
             bias_context: Optional[Any]) -> str:
    e = escape_markdown_v2
    blocks = []
    for cand, picked in items:
        head = f"🧱 {cand['pair']} | {_format_price(cand['price'])}"
        blocks.append("\n".join(e(x) for x in [head] + [_level_line(cand, lv, m) for lv, m in picked]))
    ts = max(cand["ts"] for cand, _ in items)
    tail = [DIVIDER]
    if cfg.ENABLE_BIAS_HEADER and bias_context is not None:
        tail.append(_format_bias_header(bias_context))
    tail.append(f"📆  {e(format_ist_time(ts, '%d-%m-%Y'))}{' ' * 24}⏰ {e(format_ist_time(ts, '%H:%M IST'))}")
    return "\n\n".join(blocks) + "\n" + "\n".join(tail)


async def _load_state(sdb: RedisStateStore, now: int) -> Optional[Tuple[Dict[str, List[int]], List[str]]]:
    """One HGETALL. Returns (live entries, expired fields), or None when it failed."""
    async def _get() -> Dict[str, Any]:
        return {"data": await _rc(sdb._redis).hgetall(STATE_KEY)}

    res = await sdb._safe_redis_op(_get, 3.0, "htf_sr_state_load")
    if res is None:
        return None
    live: Dict[str, List[int]] = {}
    expired: List[str] = []
    for field, raw in (res["data"] or {}).items():
        name = field.decode() if isinstance(field, bytes) else str(field)
        try:
            _pair, tf, _kind, pivot_ts = name.rsplit("|", 3)
            if now - int(pivot_ts) > int(cfg.HTF_SR_MAX_BARS) * htf_sr.TF_SECONDS[tf]:
                expired.append(name)
                continue
            value = json_loads(raw)
            live[name] = [int(value[0]), int(value[1])]
        except (KeyError, IndexError, TypeError, ValueError):
            expired.append(name)
    return live, expired


async def _save_state(sdb: RedisStateStore, changed: Dict[str, List[int]], expired: List[str]) -> None:
    async def _write() -> bool:
        pipe = _rc(sdb._redis).pipeline(transaction=False)
        if changed:
            pipe.hset(STATE_KEY, mapping={k: json_dumps(v) for k, v in changed.items()})
        if expired:
            pipe.hdel(STATE_KEY, *expired)
        await pipe.execute()
        return True

    if await sdb._safe_redis_op(_write, 3.0, "htf_sr_state_save") is None:
        logger.warning("HTF S/R: state write failed; a level may alert again")


async def run_htf_sr_scan(parsed_cache: Dict[str, Any], pairs: List[str], reference_time: int,
                          sdb: RedisStateStore, tg: Any, log: logging.Logger,
                          suppress_delivery: bool = False, bias_context: Optional[Any] = None) -> int:
    """Returns the number of pair alerts delivered. Never raises."""
    try:
        if suppress_delivery or cfg.DRY_RUN_MODE or not sdb or sdb.degraded:
            return 0
        cands: List[Dict[str, Any]] = []
        for pair in pairs:
            try:
                pd_15m = (parsed_cache.get(pair) or (None, None, None))[0]
                cands.extend(_scan_pair(pair, pd_15m, reference_time))
            except Exception as exc:
                log.warning(f"[{pair}] HTF S/R scan failed: {exc!r}")
        if not cands:
            return 0
        loaded = await _load_state(sdb, int(reference_time))
        if loaded is None:
            log.warning("HTF S/R: state unavailable, no alerts this run (fail-closed)")
            return 0
        state, expired = loaded
        items: List[Tuple[Dict[str, Any], List[Tuple[htf_sr.Level, str]]]] = []
        claims: List[Tuple[str, str]] = []
        # Optimistic durable marks: written BEFORE send so a second run for the
        # same candle cannot select the same levels even if the pair claim is lost.
        changed: Dict[str, List[int]] = {}
        for cand in cands:
            picked = _select(cand, state)
            if not picked:
                continue
            key = f"htfsr_{cand['side']}_{cand['ts']}"          # one per ticker, side, candle
            if await sdb.claim_recent_alert(cand["pair"], key, cand["ts"], window_sec=3600) is not True:
                continue
            # Mark every selected level as alerted in local state + pending Redis write
            # so a concurrent/next run sees retest_ts / bounce_ts already set.
            for level, mode in picked:
                name = f"{cand['pair']}|{level.level_id}"
                entry = list(changed.get(name) or state.get(name) or [0, 0])
                entry[0 if mode == "RETEST" else 1] = cand["ts"]
                changed[name] = entry
                state[name] = entry
            items.append((cand, picked))
            claims.append((cand["pair"], key))
        if not items:
            if expired:
                await _save_state(sdb, {}, expired)
            return 0
        # Persist marks before any Telegram call (fail-closed on Redis error).
        if changed or expired:
            await _save_state(sdb, changed, expired)
            expired = []
        items.sort(key=lambda x: htf_sr.TF_RANK[x[1][0][0].tf])
        delivered = 0
        for n, (cand, picked) in enumerate(items):
            # One alert per pair: join the block this pair already has for this candle, else send
            # (send_stage_message puts different pairs into the same Telegram message).
            lines = "\n".join(escape_markdown_v2(_level_line(cand, lv, m)) for lv, m in picked)
            message = _message([(cand, picked)], bias_context)
            try:
                sent = (await append_to_pair_block(tg, cand["pair"], cand["ts"], lines)
                        or bool(await send_stage_message(tg, message, cand["side"], bias_context)))
            except Exception as exc:
                log.error(f"HTF S/R Telegram send raised: {exc!r}")
                sent = False
            owed = sent or await queue_failed_alert(
                sdb, cand["pair"], message, int(reference_time), [], "htf_sr", log)
            if not owed:
                # Delivery failed and not queued: release pair claim so a later run can retry.
                # Leave durable level marks in place — better a missed retry than a double send.
                await sdb.release_recent_alert(*claims[n])
                continue
            delivered += 1 if sent else 0
        return delivered
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        log.error(f"HTF S/R stage failed (non-fatal): {exc!r}", exc_info=True)
        return 0