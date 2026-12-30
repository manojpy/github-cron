"""day_limits - daily trade limits per pair and direction (IST day).

One Redis hash per pair holds the day's Recorded trades, one field per direction and signal
candle. Rows are added when a Recorded trade is written and closed when its outcome is known.
Only Recorded trades count: shadow, candidate, ignored and duplicate signals never do.

Rules, checked in this order for a new signal:
  pair blocked      DAY_LIMIT_PAIR_FAILS unsuccessful trades today, or DAY_LIMIT_MAX_PER_PAIR
                    trades today with none still open
  direction locked  its target was reached today, or DAY_LIMIT_MAX_PER_DIRECTION trades today
                    with none still open
  open              an earlier trade (either direction, any day) is unresolved
  cooldown          the same direction hit its stop less than DAY_LIMIT_SL_COOLDOWN_MIN ago
  not fresh         the opposite trade closed on this same 15m candle
"pair blocked" and "direction locked" silence every message for that pair / direction. The
other three only stop the signal from being recorded.

Every Redis failure fails open (nothing is blocked).
"""
from __future__ import annotations

import asyncio
from typing import Any, Dict, List, Optional, Set, Tuple

from bot_config import cfg, logger, json_dumps, json_loads

BAR_SEC = 900
IST_OFFSET = 19800          # UTC+05:30
TTL_SEC = 3 * 86400

PAIR_BLOCKED, DIR_LOCKED, OPEN, COOLDOWN, NOT_FRESH = (
    "pair_blocked", "direction_locked", "open", "cooldown", "not_fresh")

# (pair, "buy"/"sell") that must get no message of any kind. Refreshed each run by load().
BLOCKED: Set[Tuple[str, str]] = set()


def side_of(direction: Any) -> str:
    return "buy" if str(direction).lower() in ("buy", "long") else "sell"


def ist_day(signal_ts: int) -> int:
    """IST calendar day of the signal, taken at the close of its 15m candle."""
    return (int(signal_ts) + BAR_SEC + IST_OFFSET) // 86400


def _is_stale(row: Dict[str, Any], now_ts: int) -> bool:
    """An open row that is well past its outcome horizon: the outcome was lost."""
    bars = max(0, int(cfg.OUTCOME_FILL_DELAY_CANDLES)) + int(cfg.OUTCOME_LOOKAHEAD_CANDLES) + 8
    return row.get("result") is None and int(now_ts) - int(row["ts"]) > bars * BAR_SEC


def verdict(rows: List[Dict[str, Any]], now_ts: int, direction: str) -> Optional[Tuple[str, str]]:
    """(state, reason) that stops a new `direction` trade signalled on candle `now_ts`,
    or None when it may be recorded. Pure."""
    side = side_of(direction)
    day = ist_day(now_ts)
    rows = [dict(r, result="fail") if _is_stale(r, now_ts) else r for r in rows]
    today = [r for r in rows if ist_day(r["ts"]) == day]
    any_open = any(r.get("result") is None for r in rows)
    fails = sum(1 for r in today if r.get("result") == "fail")
    if fails >= int(cfg.DAY_LIMIT_PAIR_FAILS):
        return PAIR_BLOCKED, f"{fails} unsuccessful trades today"
    if len(today) >= int(cfg.DAY_LIMIT_MAX_PER_PAIR) and not any_open:
        return PAIR_BLOCKED, f"{len(today)} trades recorded today"
    mine = [r for r in today if r["dir"] == side]
    if any(r.get("result") == "target" for r in mine):
        return DIR_LOCKED, f"{side.upper()} target already reached today"
    if (len(mine) >= int(cfg.DAY_LIMIT_MAX_PER_DIRECTION)
            and not any(r.get("result") is None for r in mine)):
        return DIR_LOCKED, f"{len(mine)} {side.upper()} attempts used today"
    if any_open:
        return OPEN, "an earlier trade is still open"
    wait = int(cfg.DAY_LIMIT_SL_COOLDOWN_MIN) * 60
    for r in rows:
        closed = r.get("closed")
        if closed is None:
            continue
        if r["dir"] == side and r.get("stopped") and int(now_ts) - int(closed) < wait:
            return COOLDOWN, f"stop hit less than {int(cfg.DAY_LIMIT_SL_COOLDOWN_MIN)} minutes ago"
        if r["dir"] != side and int(closed) >= int(now_ts):
            return NOT_FRESH, "the opposite trade closed on this candle"
    return None


# ── Redis ─────────────────────────────────────────────────────────────────
def _key(sdb: Any, pair: str) -> str:
    return f"{sdb.meta_prefix}daylimit:{pair}"


def _client(sdb: Any) -> Any:
    if not cfg.ENABLE_DAY_LIMITS or sdb is None or getattr(sdb, "degraded", True):
        return None
    return getattr(sdb, "_redis", None)


def _text(value: Any) -> str:
    return value.decode() if isinstance(value, (bytes, bytearray)) else str(value)


async def read_rows(sdb: Any, pair: str) -> List[Dict[str, Any]]:
    client = _client(sdb)
    if client is None:
        return []
    try:
        data = await asyncio.wait_for(client.hgetall(_key(sdb, pair)), timeout=2.0)
        return [json_loads(_text(v)) for v in (data or {}).values()]
    except Exception as e:
        logger.warning(f"[{pair}] daily limits not readable (not applied): {e!r}")
        return []


async def record_attempt(sdb: Any, pair: str, direction: str, entry_ts: int) -> None:
    """A Recorded trade was written. Idempotent: the same trade is one row."""
    client = _client(sdb)
    if client is None:
        return
    side = side_of(direction)
    row = {"dir": side, "ts": int(entry_ts), "result": None, "closed": None, "stopped": False}
    try:
        key = _key(sdb, pair)
        await asyncio.wait_for(client.hsetnx(key, f"{side}:{int(entry_ts)}", json_dumps(row)), timeout=2.0)
        await asyncio.wait_for(client.expire(key, TTL_SEC), timeout=2.0)
    except Exception as e:
        logger.warning(f"[{pair}] daily limits: trade not counted: {e!r}")


async def record_close(sdb: Any, pair: str, closed_rows: List[Dict[str, Any]]) -> None:
    """Outcomes of Recorded trades. Only a target is a success: stop, both-touched and
    timeout are failed attempts. The first result of a trade stands."""
    client = _client(sdb)
    if client is None or not closed_rows:
        return
    for d in closed_rows:
        try:
            key = _key(sdb, pair)
            entry_ts = int(d["entry_ts"])
            field = f"{side_of(d.get('direction'))}:{entry_ts}"
            raw = await asyncio.wait_for(client.hget(key, field), timeout=2.0)
            if raw is None:
                continue
            row = json_loads(_text(raw))
            if row.get("result") is not None:
                continue
            reason = str(d.get("closed_reason") or "")
            closed = d.get("closed_candle_ts")
            row["result"] = "target" if reason == "target" else "fail"
            row["closed"] = int(closed) if closed is not None else entry_ts
            row["stopped"] = reason in ("stop", "both")
            await asyncio.wait_for(client.hset(key, field, json_dumps(row)), timeout=2.0)
            await asyncio.wait_for(client.expire(key, TTL_SEC), timeout=2.0)
        except Exception as e:
            logger.warning(f"[{pair}] daily limits: outcome not counted: {e!r}")


async def load(sdb: Any, pair: str, now_ts: int) -> None:
    """Refresh BLOCKED for this pair. Call after its outcomes are resolved."""
    for side in ("buy", "sell"):
        BLOCKED.discard((pair, side))
    rows = await read_rows(sdb, pair)
    if not rows:
        return
    for side in ("buy", "sell"):
        got = verdict(rows, now_ts, side)
        if got and got[0] in (PAIR_BLOCKED, DIR_LOCKED):
            BLOCKED.add((pair, side))
            logger.info(f"[{pair}] daily limit: {side.upper()} silent until 00:00 IST ({got[1]})")


def is_blocked(pair: str, direction: str) -> bool:
    return bool(cfg.ENABLE_DAY_LIMITS) and (pair, side_of(direction)) in BLOCKED


async def record_status(sdb: Any, pair: str, direction: str,
                        entry_ts: int) -> Optional[Tuple[str, Dict[str, Any]]]:
    """('IGNORED', detail) when the limits say this signal must not be recorded, else None."""
    got = verdict(await read_rows(sdb, pair), entry_ts, direction)
    if got is None:
        return None
    return "IGNORED", {"pair": pair, "alert_key": "daily limit", "direction": side_of(direction),
                       "entry_ts": int(entry_ts), "day_reason": got[1]}
