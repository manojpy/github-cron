"""htf_sr_alerts - run-level wiring for the HTF Support / Resistance alerts.

Called once per run, after the legacy and Elliott alerts.

A level touch (bounce or retest) qualifies only when ALL of these hold on the
closed 15m candle. The legacy common gate is not used here.

    BUY                                  SELL
    green candle                         red candle
    close above the Ichimoku cloud       close below the Ichimoku cloud
    future cloud green (A >= B)          future cloud red (A <= B)
    45m close above the 45m Gaussian     45m close below the 45m Gaussian
    CPR condition (same rule as the gate)
    strong reversal candle, OR upper (BUY) / lower (SELL) wick under 20%
    not stopped by the candle-spike veto (gates.candle_spike_veto)

A qualifying touch is sent and written as a Recorded outcome (one trade per pair
and cooldown apply). A touch that is not delivered (a condition failed, or
HTF_SR_DELIVER is off) is written as a Shadowed outcome, once per level.

Redis: nothing at all when no level is touched; otherwise one HGETALL, then only
what the candidates of this run need.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

import htf_sr
from alerts import (
    DIVIDER, _format_bias_header, _format_price, _record_status_line, escape_markdown_v2,
    queue_failed_alert, send_stage_message, append_to_pair_block,
)
from bot_config import Constants, cfg, format_ist_time, json_dumps, json_loads, logger
from config_base import CprNotReadyError
from fetcher import detect_reversal_candle_pattern_with_context, get_last_closed_index_from_array
from gates import candle_spike_veto
from indicators import (
    _find_closed_daily_candle, calculate_gaussian_45m_maps_numpy, calculate_ichimoku_numpy,
)
from state import RedisStateStore, _rc

STATE_KEY = "htf_sr:state"      # field = pair|tf|H/L|pivot_ts -> [retest, bounce, shadow retest, shadow bounce]
INTERVAL_MIN = 15
CONDITION_COUNT = 6


def _lengths() -> Dict[str, int]:
    return {"4H": int(cfg.HTF_SR_LEN_4H), "1H": int(cfg.HTF_SR_LEN_1H), "15m": int(cfg.HTF_SR_LEN_15M)}


def _cpr_ok(daily: Any, close: float, reference_time: int) -> bool:
    """Narrow CPR, or wide CPR with a minimum move from the previous close (as in gates.py)."""
    if not cfg.ENABLE_CPR:
        return True
    try:
        d_high, d_low, d_close, _ts = _find_closed_daily_candle(daily, reference_time)
    except (CprNotReadyError, ValueError) as exc:
        logger.debug(f"HTF S/R: CPR not ready: {exc}")
        return False
    pivot = (d_high + d_low + d_close) / 3.0
    bc = (d_high + d_low) / 2.0
    tc = (pivot - bc) + pivot
    if abs(tc - bc) < d_close * cfg.CPR_THRESHOLD_PCT:
        return True
    return bool(d_close > 0 and abs(close - d_close) / d_close * 100.0 >= cfg.CPR_WIDE_MIN_MOVE_PCT)

def _failed_conditions(pair: str, pd_15m: Any, daily: Any, i: int, side: str, strong: bool,
                       wick: float, reference_time: int) -> List[str]:
    """Names of the conditions this candle does not meet (colour already decided the side).
    Missing data counts as failed."""
    buy = side == "buy"
    close = float(pd_15m.close[i])
    failed: List[str] = []

    ichi = calculate_ichimoku_numpy(
        pd_15m.high[:i + 1], pd_15m.low[:i + 1], pd_15m.close[:i + 1],
        cfg.BIAS_ICHIMOKU_CONVERSION_PERIODS, cfg.BIAS_ICHIMOKU_BASE_PERIODS,
        cfg.BIAS_ICHIMOKU_SPANB_PERIODS, cfg.BIAS_ICHIMOKU_DISPLACEMENT)
    edge = float(ichi["cloud_upper" if buy else "cloud_lower"][i])
    if not (np.isfinite(edge) and (close > edge if buy else close < edge)):
        failed.append("cloud")
    if not bool(ichi["future_green" if buy else "future_red"][i]):
        failed.append("future cloud")

    line, close45, valid = calculate_gaussian_45m_maps_numpy(pd_15m.as_dict(), reference_time)
    if not (bool(valid[i]) and (close45[i] > line[i] if buy else close45[i] < line[i])):
        failed.append("Gaussian 45m")

    if not _cpr_ok(daily, close, reference_time):
        failed.append("CPR")

    if not (strong or wick < Constants.MIN_WICK_RATIO):
        failed.append("wick")

    if candle_spike_veto(pair, pd_15m, i, side)[0]:
        failed.append("candle spike")
    return failed

def _scan_pair(pair: str, pd_15m: Any, daily: Any, reference_time: int) -> List[Dict[str, Any]]:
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
    # Level touches first: the indicators are only needed for a pair that touched one.
    ts, hi, lo, close = pd_15m.ts[:i + 1], pd_15m.high[:i + 1], pd_15m.low[:i + 1], pd_15m.close[:i + 1]
    touches: List[htf_sr.Touch] = []
    for tf, length in _lengths().items():
        levels = htf_sr.build_levels(ts, hi, lo, close, tf, length, int(cfg.HTF_SR_MAX_BARS))
        touches.extend(htf_sr.find_touches(levels, int(ts[i]), h, l, c, side))
    if not touches:
        return []
    bull, bear, _name, _leg = detect_reversal_candle_pattern_with_context(pd_15m, i)
    strong = bool(bull if side == "buy" else bear)
    wick = (h - max(o, c)) / (h - l) if side == "buy" else (min(o, c) - l) / (h - l)
    failed = _failed_conditions(pair, pd_15m, daily, i, side, strong, wick, reference_time)
    return [{"pair": pair, "side": side, "ts": int(ts[i]), "price": c, "strong": strong,
             "failed": failed, "touches": touches, "t": ts, "close": close}]


def _select(cand: Dict[str, Any], state: Dict[str, List[int]],
            shadow: bool = False) -> List[Tuple[htf_sr.Level, str]]:
    """Every (level, mode) that may alert now. For a shadow row a level already delivered OR
    already shadowed is skipped."""
    picked: List[Tuple[htf_sr.Level, str]] = []
    for touch in cand["touches"]:
        entry = state.get(f"{cand['pair']}|{touch.level.level_id}")
        if entry and shadow:
            entry = [max(entry[0], entry[2]), max(entry[1], entry[3])]
        mode = htf_sr.resolve_mode(
            touch, entry, cand["t"], cand["close"],
            retest_on=bool(cfg.ENABLE_RETEST_MODE), bounce_on=bool(cfg.ENABLE_BOUNCE_MODE),
            consumed_bounce=bool(cfg.HTF_SR_CONSUMED_BOUNCE), rearm_pct=float(cfg.REARM_PCT))
        if mode:
            picked.append((touch.level, mode))
    return picked


def _display(picked: List[Tuple[htf_sr.Level, str]], price: float) -> List[Tuple[htf_sr.Level, str]]:
    """One line per timeframe and mode: the level nearest the close. 4H first, then 1H, 15m."""
    best: Dict[Tuple[str, str], Tuple[htf_sr.Level, str]] = {}
    for level, mode in picked:
        cur = best.get((level.tf, mode))
        if cur is None or abs(level.price - price) < abs(cur[0].price - price):
            best[(level.tf, mode)] = (level, mode)
    return sorted(best.values(), key=lambda x: (htf_sr.TF_RANK[x[0].tf], x[1]))


def _mark(state: Dict[str, List[int]], changed: Dict[str, List[int]], cand: Dict[str, Any],
          picked: List[Tuple[htf_sr.Level, str]], shadow: bool) -> None:
    """Mark EVERY picked level, including those not shown, so none of them alerts next candle."""
    for level, mode in picked:
        name = f"{cand['pair']}|{level.level_id}"
        entry = list(state.get(name) or [0, 0, 0, 0])
        entry[(2 if shadow else 0) + (0 if mode == "RETEST" else 1)] = cand["ts"]
        state[name] = changed[name] = entry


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


def _lines(cand: Dict[str, Any], shown: List[Tuple[htf_sr.Level, str]], record_line: Optional[str]) -> str:
    out = [_level_line(cand, lv, m) for lv, m in shown]
    if record_line:
        out.append(record_line)
    return "\n".join(escape_markdown_v2(x) for x in out)


def _message(cand: Dict[str, Any], body: str, bias_context: Optional[Any]) -> str:
    e = escape_markdown_v2
    tail = [DIVIDER]
    if cfg.ENABLE_BIAS_HEADER and bias_context is not None:
        tail.append(_format_bias_header(bias_context))
    ts = cand["ts"]
    tail.append(f"📆  {e(format_ist_time(ts, '%d-%m-%Y'))}{' ' * 24}⏰ {e(format_ist_time(ts, '%H:%M IST'))}")
    return f"{e('🧱 ' + cand['pair'] + ' | ' + _format_price(cand['price']))}\n{body}\n" + "\n".join(tail)


def _outcome_kwargs(cand: Dict[str, Any], picked: List[Tuple[htf_sr.Level, str]],
                    disposition: str) -> Dict[str, Any]:
    shown = _display(picked, cand["price"])
    context: Dict[str, Any] = {
        "htf_sr_disposition": disposition,
        "htf_sr_levels": [f"{lv.tf} {m} {float(lv.price):.8g}" for lv, m in shown],
        "htf_sr_modes": sorted({m for _, m in shown}),
        "htf_sr_timeframes": sorted({lv.tf for lv, _ in shown}),
        "htf_sr_strong": bool(cand["strong"]),
        "htf_sr_failed": list(cand["failed"]),
    }
    if disposition != "delivered":
        context["rejection_reason"] = disposition      # shown on the Shadowed notice
    return {
        "pair": cand["pair"],
        "alert_key": f"htf_sr_{cand['side']}",
        "direction": cand["side"],
        "entry_ts": int(cand["ts"]),
        "entry_price": float(cand["price"]),
        # The outcome store drops a row without score/total, so "conditions met" is stored.
        # It is not a confluence score: HTF rows have their own totals and no learner reads them.
        "confluence_score": float(CONDITION_COUNT - len(cand["failed"])),
        "confluence_total": float(CONDITION_COUNT),
        "context": context,
    }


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
            entry = [int(x) for x in value[:4]]
            if len(entry) < 2:
                raise ValueError("short entry")
            live[name] = entry + [0] * (4 - len(entry))      # old entries had two numbers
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


async def _record_state(sdb: RedisStateStore, cand: Dict[str, Any],
                        log: logging.Logger) -> Tuple[str, Optional[Dict[str, Any]]]:
    """('RECORDED' | 'IGNORED' | 'COOLDOWN', detail). Fails open to RECORDED."""
    if not (getattr(cfg, "ONE_TRADE_ACROSS_SOURCES", True) and cfg.ENABLE_WIN_RATE_FILTER):
        return "RECORDED", None
    try:
        return await sdb.pair_record_state(cand["pair"], cand["ts"], cand["side"])
    except Exception as exc:
        log.warning(f"[{cand['pair']}] HTF S/R one-trade check failed (recording normally): {exc!r}")
        return "RECORDED", None


async def run_htf_sr_scan(parsed_cache: Dict[str, Any], pairs: List[str], reference_time: int,
                          sdb: RedisStateStore, tg: Any, log: logging.Logger,
                          suppress_delivery: bool = False, bias_context: Optional[Any] = None) -> int:
    """Returns the number of pair alerts delivered. Never raises."""
    try:
        if cfg.DRY_RUN_MODE or not sdb or sdb.degraded:
            return 0
        deliver_on = bool(cfg.HTF_SR_DELIVER) and not suppress_delivery
        cands: List[Dict[str, Any]] = []
        for pair in pairs:
            try:
                pd_15m, _pd_5m, daily = parsed_cache.get(pair) or (None, None, None)
                cands.extend(_scan_pair(pair, pd_15m, daily, reference_time))
            except Exception as exc:
                log.warning(f"[{pair}] HTF S/R scan failed: {exc!r}")
        if not cands:
            return 0
        loaded = await _load_state(sdb, int(reference_time))
        if loaded is None:
            log.warning("HTF S/R: state unavailable, no alerts this run (fail-closed)")
            return 0
        state, expired = loaded
        # Marks are written BEFORE any send, so a second run for the same candle cannot
        # select the same levels even if the pair claim is lost.
        changed: Dict[str, List[int]] = {}
        items: List[Tuple[Dict[str, Any], List[Tuple[htf_sr.Level, str]], str]] = []
        shadowed = 0
        for cand in cands:
            deliver = deliver_on and not cand["failed"]
            if not deliver and not cfg.HTF_SR_SHADOW_MODE:
                continue
            picked = _select(cand, state, shadow=not deliver)
            if not picked:
                continue
            if deliver:
                key = f"htfsr_{cand['side']}_{cand['ts']}"      # one per ticker, side, candle
                if await sdb.claim_recent_alert(cand["pair"], key, cand["ts"], window_sec=3600) is not True:
                    continue
                _mark(state, changed, cand, picked, shadow=False)
                items.append((cand, picked, key))
                continue
            why = "rejected:" + ", ".join(cand["failed"]) if cand["failed"] else "delivery_off"
            try:
                result = await sdb.record_shadow_pending_outcome(**_outcome_kwargs(cand, picked, why))
            except Exception as exc:
                log.warning(f"[{cand['pair']}] HTF S/R shadow record failed: {exc!r}")
                result = "failed"
            if result != "failed":
                _mark(state, changed, cand, picked, shadow=True)
                shadowed += int(result == "created")
        if changed or expired:
            await _save_state(sdb, changed, expired)
        if shadowed:
            log.info(f"HTF S/R: {shadowed} shadowed")

        items.sort(key=lambda x: min(htf_sr.TF_RANK[lv.tf] for lv, _ in x[1]))
        delivered = 0
        for cand, picked, key in items:
            status, detail = await _record_state(sdb, cand, log)
            record_line = (_record_status_line(status, detail)
                           if status != "RECORDED" or cfg.ENABLE_WIN_RATE_FILTER else None)
            outcome = _outcome_kwargs(cand, picked, "delivered")
            # One alert per pair: join the block this pair already has for this candle, else send
            # (send_stage_message puts different pairs into the same Telegram message).
            body = _lines(cand, _display(picked, cand["price"]), record_line)
            message = _message(cand, body, bias_context)
            try:
                sent = (await append_to_pair_block(tg, cand["pair"], cand["ts"], body)
                        or bool(await send_stage_message(tg, message, cand["side"], bias_context)))
            except Exception as exc:
                log.error(f"HTF S/R Telegram send raised: {exc!r}")
                sent = False
            if not sent:
                queued = await queue_failed_alert(
                    sdb, cand["pair"], message, int(reference_time), [], "htf_sr", log,
                    outcomes=[outcome] if status == "RECORDED" else [])
                if not queued:
                    # Release the pair claim; keep the level marks (a missed retry beats a double send).
                    await sdb.release_recent_alert(cand["pair"], key)
                continue
            delivered += 1
            if status == "RECORDED":
                try:
                    ok = await sdb.record_pending_outcome(**outcome)
                except Exception as exc:
                    log.error(f"[{cand['pair']}] HTF S/R outcome record raised: {exc!r}")
                    ok = False
                if ok is False:
                    log.error(f"[{cand['pair']}] HTF S/R alert sent but its outcome row could not be recorded")
            else:
                log.info(f"[{cand['pair']}] HTF S/R NOT RECORDED ({status}): {outcome['alert_key']} @ {cand['ts']}")
                await sdb.log_candidate_event(
                    cand["pair"], outcome["alert_key"], cand["side"], cand["ts"],
                    "ignored_open_trade" if status == "IGNORED" else "ignored_cooldown",
                    {"open_key": (detail or {}).get("alert_key"),
                     "open_direction": (detail or {}).get("direction"),
                     "hit_ts": (detail or {}).get("hit_ts"), "entry_price": cand["price"],
                     "score": outcome["confluence_score"], "total": outcome["confluence_total"]})
        return delivered
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        log.error(f"HTF S/R stage failed (non-fatal): {exc!r}", exc_info=True)
        return 0