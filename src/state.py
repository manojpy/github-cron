from __future__ import annotations
import time
import asyncio
import logging
import math
import uuid
from typing import Dict, Any, Optional, Tuple, List, ClassVar, Callable, TYPE_CHECKING, Set, Sequence, Awaitable, Union, cast
import hashlib
import numpy as np

import redis.asyncio as redis  # type: ignore[import-untyped]
from redis.exceptions import ConnectionError as RedisConnectionError, RedisError  # type: ignore[import-untyped]

from plan_replay import outcome_path_fields, outcome_path_stream_fields
from bot_config import cfg, logger, json_dumps, json_loads, JSONDecodeError, CONFIG_OVERRIDE_ALLOWED_FIELDS, CONFIG_OVERRIDE_METADATA_KEY, BRAIN_DISABLED_KEYS_METADATA_KEY, PAIR_THRESHOLDS_METADATA_KEY, _get_session_from_ts
from fetcher import compute_backoff
import day_limits
from alert_registry import direction_of, is_elliott_key, is_own_book_key, is_retired_key

StreamField = Union[bytes, memoryview, str, int, float]
BRAIN_KEY_HISTORY_METADATA_KEY = "brain_alert_key_history"

# Standing decisions (applied overrides, auto-disabled alert keys, learned
# per-pair floors, ...). With the default 7-day metadata TTL these silently
# lapse -- e.g. an auto-disabled alert re-enables itself after a week of
# quiet. Keep this set in sync with redis_audit.DURABLE_METADATA (a unit test
# enforces it).
DURABLE_METADATA_KEYS = frozenset({
    "config_override",
    "brain_disabled_alert_keys",
    "brain_alert_key_history",
    "pair_confluence_thresholds",
    "dynamic_weights",
    "brain_apply_snapshots",
})
DURABLE_METADATA_TTL_SEC = 90 * 86400

if TYPE_CHECKING:
    from fetcher import PriceData

def _lean_connect_kwargs() -> Dict[str, Any]:
    """redis-py sends extra commands on EVERY new connection that this bot does not use:
    CLIENT SETINFO LIB-NAME and LIB-VER (2 commands) and CLIENT MAINT_NOTIFICATIONS. A server
    that supports them counts each one, so a run that opens 12+ connections pays 24+ commands
    for nothing. Each option is passed only when the installed redis-py accepts it, so a
    redis-py upgrade can never turn this into a connection failure."""
    kw: Dict[str, Any] = {}
    try:
        # Looked up at runtime (importlib), not with `from redis... import`, so mypy does not
        # need stubs for these redis-py submodules.
        import importlib
        import inspect
        _conn_mod = importlib.import_module("redis.asyncio.connection")
        params = inspect.signature(_conn_mod.AbstractConnection.__init__).parameters
        if "driver_info" in params:
            kw["driver_info"] = None            # explicit None disables CLIENT SETINFO
        if "maint_notifications_config" in params:
            _mn_mod = importlib.import_module("redis.maint_notifications")
            kw["maint_notifications_config"] = _mn_mod.MaintNotificationsConfig(enabled=False)
    except Exception:
        return {}
    return kw

def _rc(client: "Optional[redis.Redis]") -> "redis.Redis":
    """Narrow an Optional Redis client for mypy at call sites that are
    already guarded by an `if not self._redis: return ...` / `if not
    sdb._redis: return ...` check one scope removed (inside a lambda
    passed to `_safe_redis_op`, a nested function, or right after a
    helper call whose truthy return implies the client is connected).
    No behavior change — the assert only documents an invariant these
    call sites already guarantee at runtime; it should never fire.
    """
    assert client is not None
    return client

def _is_quota_exceeded_error(exc: Optional[BaseException]) -> bool:
    """True for a fatal, retry-proof store error: Upstash's old monthly-
    request-quota error ('ERR max requests limit exceeded'), kept for
    provider portability, plus Aiven Valkey's out-of-memory error ('OOM
    command not allowed when used memory > maxmemory'), which fires once
    the plan's memory limit is hit. Both mean the store won't accept
    writes again until something external changes (Upstash's monthly
    reset, or freeing/raising memory on Aiven) — a connection retry
    cannot fix either, so callers use this to fail fast instead of
    burning more commands on retries."""
    if exc is None:
        return False
    msg = str(exc).lower()
    return "max requests limit exceeded" in msg or "oom command not allowed" in msg

async def _execute_pipeline(pipe: Any) -> Any:
    """Await a redis-py pipeline's execute() in a form mypy accepts.

    redis-py types Pipeline.execute() as `Awaitable[Dict] | Dict` because the
    method is shared with the sync Pipeline class. Passing that union directly
    to asyncio.wait_for fails overload resolution regardless of an inline
    cast. Awaiting it inside a plain coroutine narrows it to a single
    Coroutine[Any, Any, Any], which is unambiguously awaitable.
    """
    result = cast("Awaitable[Any]", pipe.execute())
    return await result

# Signal-time features kept on a candidate row, so that a skipped signal can later be
# explained: trend strength (adx_val against its static ADX_MIN_THRESHOLD, stored under the old key name adx_adaptive_threshold), volatility and
# volume rank (atr_pctl, volume_pctl, adx_pctl), oscillator state, cloud position and
# the cloud / trend votes. The same names the shadow and live feature dicts already use.
_CAND_SNAP_KEYS: Tuple[str, ...] = (
    "rsi_curr", "ppo_curr", "adx_val", "adx_adaptive_threshold", "adx_pctl", "atr_pctl",
    "volume_pctl", "buy_wick_ratio", "sell_wick_ratio", "ppo_gate_curr",
    "rsi_guard_smooth_curr", "rsi_guard_ema_curr", "rma_cloud_fast_curr",
    "tk_conversion_curr", "tk_base_curr",
    "cloud_upper_curr", "cloud_lower_curr", "cloud_up", "cloud_down",
    "trend_gate_ok_buy", "trend_gate_ok_sell", "cloud_group_ok_buy", "cloud_group_ok_sell",
    "gaussian_gate_ok_buy", "gaussian_gate_ok_sell", "momentum_count", "rvol_ok",
)

def candidate_snapshot(*sources: Any, ts: Optional[int] = None) -> Dict[str, Any]:
    """Small dict of signal-time features for a candidate row. Each source is a dict or an
    object (a GateResult); the first non-None value per key wins. Numbers are rounded to 6
    significant digits and non-finite values dropped; only bool / number / short-text
    values are kept. Never raises."""
    out: Dict[str, Any] = {}
    try:
        for k in _CAND_SNAP_KEYS:
            for src in sources:
                if src is None:
                    continue
                v = src.get(k) if isinstance(src, dict) else getattr(src, k, None)
                if v is None:
                    continue
                if isinstance(v, bool):
                    out[k] = v
                elif isinstance(v, (int, float)):
                    if math.isfinite(float(v)):
                        out[k] = float(f"{float(v):.6g}")
                else:
                    try:
                        f = float(v)           # numpy scalars
                        if math.isfinite(f):
                            out[k] = float(f"{f:.6g}")
                    except (TypeError, ValueError):
                        pass
                if k in out:
                    break
        if ts is not None:
            out["session"] = _get_session_from_ts(int(ts))
    except Exception:
        pass
    return out

async def _blanket_reset_pair(sdb: RedisStateStore, pair_name: str, logger_pair: logging.Logger) -> int:
    from alert_registry import ALERT_KEYS
    all_keys = list(ALERT_KEYS.values())
    previous_states = await sdb.batch_get_all_alert_states(pair_name, all_keys)
    resets = [
        (f"{pair_name}:{rk}", "INACTIVE", None)
        for rk in all_keys
        if previous_states.get(rk, False)
    ]
    if resets:
        await sdb.atomic_batch_update(resets)
        logger_pair.debug(
            f"[{pair_name}] Blanket reset: {len(resets)} active state(s) cleared"
        )
    return len(resets)

async def _redis_key_inventory(sdb: "RedisStateStore", max_keys: int = 20000) -> Dict[str, Dict[str, int]]:
    """Read-only Redis audit: key count and no-TTL key count per prefix
    (the text before the first ':'). Bounded by max_keys so it cannot
    run away on a large keyspace."""
    client = sdb._redis
    if client is None:
        return {}
    inventory: Dict[str, Dict[str, int]] = {}
    batch: List[str] = []

    async def _flush() -> None:
        if not batch:
            return
        pipe = client.pipeline()
        for key in batch:
            pipe.ttl(key)
        ttls = await pipe.execute()
        for key, ttl in zip(batch, ttls):
            entry = inventory.setdefault(str(key).split(":", 1)[0], {"keys": 0, "no_ttl": 0})
            entry["keys"] += 1
            if ttl == -1:
                entry["no_ttl"] += 1
        batch.clear()
    scanned = 0
    async for key in client.scan_iter(match="*", count=500):
        batch.append(key)
        scanned += 1
        if len(batch) >= 500:
            await _flush()
        if scanned >= max_keys:
            break
    await _flush()

    return inventory

def _tie_first_5m(data_5m: Optional["PriceData"], candle_ts: int, is_buy: bool, tp_level: float, sl_level: float) -> Optional[bool]:
    """Order of events inside ONE 15m candle that touched both the target and the stop.

    Walks the three 5m candles of that 15m candle in time order and returns True when the
    target was touched first, False when the stop was, None when it cannot be told: the 5m
    data for that candle is missing or incomplete, ONE 5m candle touched both levels, or the
    5m candles show no touch at all. None always means the old pessimistic grade (stop)."""
    try:
        if data_5m is None or len(data_5m.ts) < 3:
            return None
        ts = data_5m.ts
        lo = int(np.searchsorted(ts, candle_ts))
        if lo + 2 >= len(ts):
            return None
        if int(ts[lo]) != candle_ts or int(ts[lo + 1]) != candle_ts + 300 or int(ts[lo + 2]) != candle_ts + 600:
            return None
        for j in (lo, lo + 1, lo + 2):
            hi, lw = float(data_5m.high[j]), float(data_5m.low[j])
            tp = hi >= tp_level if is_buy else lw <= tp_level
            sl = lw <= sl_level if is_buy else hi >= sl_level
            if tp and sl:
                return None
            if tp:
                return True
            if sl:
                return False
        return None
    except Exception:
        return None


def _resolve_tie(data: Dict[str, Any], candle_ts: int, is_buy: bool, tp_level: float, sl_level: float, data_5m: Optional["PriceData"]) -> Optional[bool]:
    """True = target first, False = stop first, None = still ambiguous (grade as a stop).
    A decision already stored on the pending row for THIS candle wins, so a later run
    (or the horizon grading) can never flip it if the 5m data is not available then."""
    stored = data.get("tie_first")
    stored_ts = data.get("tie_candle_ts")
    if stored in ("tp", "sl") and stored_ts is not None and int(stored_ts) == int(candle_ts):
        return stored == "tp"
    if not getattr(cfg, "OUTCOME_TIE_USE_5M", True):
        return None
    return _tie_first_5m(data_5m, int(candle_ts), is_buy, tp_level, sl_level)

async def _clear_all_redis_states(sdb: RedisStateStore, pairs: List[str], logger: logging.Logger, *, clear_active_states: bool = True, clear_dedups: bool = True, clear_pending_outcomes: bool = True, clear_shadow_pending: bool = True, clear_alert_stats: bool = False, clear_shadow_stats: bool = False, clear_outcome_streams: bool = False, clear_daily_cache: bool = False, clear_brain_derived: bool = False) -> Tuple[int, int, int, int, int, int, int, int, int]:
    if sdb.degraded or not sdb._redis:
        logger.warning("Redis degraded — skipping mass state purge")
        return 0, 0, 0, 0, 0, 0, 0, 0, 0

    deleted_states = 0
    deleted_dedups = 0
    deleted_pending = 0
    deleted_shadow_pending = 0
    deleted_alert_stats = 0
    deleted_shadow_stats = 0
    deleted_shadow_hiconf = 0
    deleted_streams = 0
    deleted_daily_cache = 0
    deleted_brain_derived = 0

    incomplete_scans: List[str] = []

    async def _scan_keys_with_timeout(match: str, count: int = 100, timeout: float = 10.0) -> List[str]:
        """Consume an async scan_iter with a timeout. Keys found before a timeout are
        still returned (and purged); the prefix is recorded as incomplete."""
        found: List[str] = []

        async def _consume() -> None:
            async for k in _rc(sdb._redis).scan_iter(match=match, count=count):
                found.append(k)

        try:
            await asyncio.wait_for(_consume(), timeout=timeout)
        except asyncio.TimeoutError:
            incomplete_scans.append(match)
            logger.warning(f"⏱️ Redis scan for '{match}' timed out after {timeout}s; this prefix may not be fully purged.")
        return found

    async def _batch_unlink(keys: List[str], batch_size: int = 100) -> int:
        """Unlink keys in batches to avoid blocking Redis with massive argument lists."""
        if not keys:
            return 0
        total_deleted = 0
        for i in range(0, len(keys), batch_size):
            batch = keys[i:i + batch_size]
            try:
                # unlink() frees memory in a background thread on the Redis server
                total_deleted += await _rc(sdb._redis).unlink(*batch)
            except Exception as e:
                logger.error(f"Batch unlink failed for {len(batch)} keys: {e}")
        return total_deleted

    try:
        if clear_active_states:
            state_keys = await _scan_keys_with_timeout(f"{RedisKeyPrefix.PAIR_STATE}*", count=100)
            deleted_states = await _batch_unlink(state_keys)

        if clear_dedups:
            dedup_keys = await _scan_keys_with_timeout(f"{RedisKeyPrefix.RECENT_ALERT}*", count=500)
            deleted_dedups = await _batch_unlink(dedup_keys)

        if clear_pending_outcomes:
            pending_keys = await _scan_keys_with_timeout(f"{RedisKeyPrefix.OUTCOME_PENDING}*", count=100)
            deleted_pending = await _batch_unlink(pending_keys)

        if clear_shadow_pending:
            shadow_pending_keys = await _scan_keys_with_timeout(f"{RedisKeyPrefix.SHADOW_PENDING}*", count=100)
            deleted_shadow_pending = await _batch_unlink(shadow_pending_keys)

        if clear_alert_stats:
            alert_stats_keys = await _scan_keys_with_timeout(f"{RedisKeyPrefix.ALERT_STATS}*", count=100)
            alert_stats_keys = list(alert_stats_keys) + list(
                await _scan_keys_with_timeout(f"{RedisKeyPrefix.ALERT_STATS_CO}*", count=100)
            ) + list(
                await _scan_keys_with_timeout(f"{RedisKeyPrefix.COHORT_POOL}*", count=100)
            )
            deleted_alert_stats = await _batch_unlink(alert_stats_keys)
            await _batch_unlink([f"{RedisKeyPrefix.OUTCOME_TOTALS}Recorded",
                                 f"{RedisKeyPrefix.OUTCOME_TOTALS}Elliott",
                                 f"{RedisKeyPrefix.OUTCOME_TOTALS}HTF",
                                 f"{RedisKeyPrefix.OUTCOME_TOTALS}SMC"])

        if clear_shadow_stats:
            shadow_stats_keys = await _scan_keys_with_timeout(f"{RedisKeyPrefix.SHADOW_STATS}*", count=100)
            deleted_shadow_stats = await _batch_unlink(shadow_stats_keys)
            await _batch_unlink([f"{RedisKeyPrefix.OUTCOME_TOTALS}Shadowed",
                                 f"{RedisKeyPrefix.OUTCOME_TOTALS}Elliott",
                                 f"{RedisKeyPrefix.OUTCOME_TOTALS}HTF",
                                 f"{RedisKeyPrefix.OUTCOME_TOTALS}SMC"])
            hiconf_keys = await _scan_keys_with_timeout(f"{RedisKeyPrefix.SHADOW_HICONF_STATS}*", count=100)
            deleted_shadow_hiconf = await _batch_unlink(hiconf_keys)

        if clear_outcome_streams:
            exact_keys = [
                RedisKeyPrefix.OUTCOME_LOG_STREAM,
                RedisKeyPrefix.SHADOW_LOG_STREAM,
                RedisKeyPrefix.BRAIN_RUN_COUNTER,
            ]
            brain_report_keys = await _scan_keys_with_timeout("brain_report:*", count=50)
            all_stream_keys = exact_keys + brain_report_keys
            deleted_streams = await _batch_unlink(all_stream_keys)

        if clear_daily_cache:
            daily_cache_keys = await _scan_keys_with_timeout(
                f"{RedisKeyPrefix.METADATA}daily_cache:*", count=200
            )
            deleted_daily_cache = await _batch_unlink(daily_cache_keys)

        if clear_brain_derived:
            # State the Brain derived from the outcomes just wiped. Left behind, old CUSUM
            # alarms keep blocking the action gate and old history keeps showing in reports.
            # Standing decisions (config override, disabled keys, weights, kill switch) are NOT touched.
            derived_keys = []
            for prefix in (
                RedisKeyPrefix.CUSUM_STATE,
                RedisKeyPrefix.CUSUM_WATERMARK,
                RedisKeyPrefix.VOTE_COUNT_HISTORY,
                RedisKeyPrefix.THRESHOLD_HISTORY,
                RedisKeyPrefix.CANDIDATE_RESOLVED,
                RedisKeyPrefix.CANDIDATE_STATS,
            ):
                derived_keys += await _scan_keys_with_timeout(f"{prefix}*", count=200)
            derived_keys += [
                "brain:kill_switch_shadow_active",
                "brain:kill_switch_shadow_log",
                f"{RedisKeyPrefix.METADATA}brain_plan_history",
                f"{RedisKeyPrefix.METADATA}brain_plan_state",
            ]
            deleted_brain_derived = await _batch_unlink(derived_keys)
            logger.info(f"🧹 Brain-derived state cleared: {deleted_brain_derived} key(s)")


        sdb._last_purge_incomplete = list(incomplete_scans)
        (logger.warning if incomplete_scans else logger.info)(
            f"🧹 MASS RESET {'PARTIAL (scan timed out: ' + ', '.join(incomplete_scans) + ')' if incomplete_scans else 'complete'} | "
            f"States: {deleted_states} | Dedups: {deleted_dedups} | "
            f"Pending: {deleted_pending} | ShadowPending: {deleted_shadow_pending} | "
            f"AlertStats: {deleted_alert_stats} | ShadowStats: {deleted_shadow_stats} | "
            f"ShadowHiConf: {deleted_shadow_hiconf} | Streams: {deleted_streams} | "
            f"DailyCache: {deleted_daily_cache}"
        )
        return (deleted_states, deleted_dedups, deleted_pending, deleted_shadow_pending,
                deleted_alert_stats, deleted_shadow_stats, deleted_shadow_hiconf, deleted_streams,
                deleted_daily_cache)

    except Exception as e:
        logger.error(f"Mass reset failed: {e}")
        return 0, 0, 0, 0, 0, 0, 0, 0, 0

def build_products_map_from_cfg() -> Dict[str, dict]:
    products_map: Dict[str, dict] = {}
    for pair in cfg.PAIRS:
        products_map[pair] = {
            "id": pair,                 
            "symbol": pair,
            "contract_type": "perpetual_futures"
        }
    logger.info(
        f"📦 Product map built from cfg: {len(products_map)}/{len(cfg.PAIRS)} matched | "
        f"Coverage: {(len(products_map)/len(cfg.PAIRS))*100:.0f}%"
    )
    return products_map

def _compute_win_weight(rr_achieved: float, is_win: bool, timed_out: bool = False) -> float:
    """Continuous bonus weighting for a resolved outcome.
    Loss -> 0.0.
    Win at or below R:R target -> 1.0.
    Win between target and bonus R:R -> linearly interpolated from 1.0
        up to cfg.OUTCOME_BONUS_WEIGHT (replaces the old flat step where
        a 2.99R trade got nothing and 3.0R jumped to full bonus).
    Win at or above bonus R:R -> capped at cfg.OUTCOME_BONUS_WEIGHT.
    Timed-out win (neither target nor stop reached, closed on the right side
        of the fill) -> cfg.OUTCOME_TIMEOUT_WIN_WEIGHT, below a real target win.
    """
    if not is_win:
        return 0.0
    if timed_out:
        return float(getattr(cfg, "OUTCOME_TIMEOUT_WIN_WEIGHT", 0.5))
    target = cfg.OUTCOME_RR_TARGET
    bonus = cfg.OUTCOME_BONUS_RR
    cap = cfg.OUTCOME_BONUS_WEIGHT
    if rr_achieved <= target:
        return 1.0
    if rr_achieved >= bonus or bonus <= target:
        return cap
    frac = (rr_achieved - target) / (bonus - target)
    return 1.0 + (cap - 1.0) * frac

OUTCOME_WIN_LABEL = "Target Achieved"
OUTCOME_LOSS_LABEL = "Stop loss Hit"
OUTCOME_TIMEOUT_LABEL = "Timed out"

def outcome_totals_from_rows(rows: Optional[List[Dict[str, Any]]]) -> Dict[str, int]:
    """Totals in the same shape as the Redis counters, computed from archive rows."""
    out = {"wins": 0, "losses": 0, "timeouts": 0, "timeout_wins": 0, "total": 0}
    for r in rows or []:
        if "win" not in r:
            continue
        win = bool(r.get("win"))
        out["wins" if win else "losses"] += 1
        if r.get("outcome_class") == "timeout":
            out["timeout_wins" if win else "timeouts"] += 1
    out["total"] = out["wins"] + out["losses"]
    return out

def _totals_bucket(alert_key: Any, default: str) -> str:
    """Which running-total hash an outcome belongs to. Elliott keeps its own, so the Recorded /
    Shadowed win rates stay pure MACD. Rows of removed alerts go to "Retired", which nothing reads."""
    if is_elliott_key(str(alert_key)):
        return "Elliott"
    if is_retired_key(str(alert_key)):
        return "Retired"
    return default

def format_outcome_totals(source: str, stats: Optional[Dict[str, int]], icon: str = "") -> str:
    """One-line all-time Recorded/Shadowed totals, for example
    '👁 Shadowed - 18, Target Achieved - 13, Stop loss Hit - 5, Win Rate - 72%'.
    The per-run log and the Brain report both use this, so they always match."""
    s = stats or {}
    total = int(s.get("total", 0))
    wins = int(s.get("wins", 0))
    losses = int(s.get("losses", 0))
    timeouts = max(0, min(int(s.get("timeouts", 0)), losses))
    timeout_wins = max(0, min(int(s.get("timeout_wins", 0)), wins))
    win_rate = (wins / total * 100.0) if total else 0.0
    target_rate = ((wins - timeout_wins) / total * 100.0) if total else 0.0
    prefix = f"{icon} " if icon else ""
    return (
        f"{prefix}{source} - {total}, {OUTCOME_WIN_LABEL} - {wins - timeout_wins}, "
        f"{OUTCOME_LOSS_LABEL} - {losses - timeouts}, "
        f"{OUTCOME_TIMEOUT_LABEL} - {timeouts + timeout_wins}"
        f"{f' ({timeout_wins} won)' if timeout_wins else ''}, "
        f"Win Rate - {win_rate:.0f}% (target-only {target_rate:.0f}%)"
    )

class RedisKeyPrefix:
    """Centralized Redis key prefixes"""
    PAIR_STATE = "pair_state:"
    METADATA = "metadata:"
    ALERT = "alert:"
    RECENT_ALERT = "recent_alert:"
    LOCK = "lock:"
    OUTCOME_PENDING = "outcome_pending:"
    ALERT_STATS = "alert_stats:"
    # Credit for same-candle, same-direction keys that were NOT the recorded trade.
    # Deliberately NOT under "alert_stats:" so the totals reseed (which sums that
    # prefix) cannot double-count the one real trade.
    ALERT_STATS_CO = "alert_stats_co:"
    # Candidate-only rows: signals that were seen or sent but not recorded/shadowed.
    # A capped list per pair. Rows that carry an entry price are graded later into
    # CANDIDATE_RESOLVED (a hash per pair); neither is an outcome table.
    CANDIDATE_EVENTS = "candidate_events:"
    CANDIDATE_RESOLVED = "candidate_resolved:"
    # Counters for the candidate ledger, one hash per UTC day (candidate_stats:YYYY-MM-DD,
    # fields stored / failed / file_failed / graded, 9-day TTL). Read by the Brain report.
    CANDIDATE_STATS = "candidate_stats:"
    # Recorded outcomes pooled by pair class, in weekly buckets: cohort_pool:<class>:<alert_key>.
    # Deliberately NOT under "alert_stats:" so the totals reseed cannot count them twice.
    COHORT_POOL = "cohort_pool:"
    OUTCOME_LOG_STREAM = "outcome_log_stream"
    SHADOW_PENDING = "shadow_pending:"
    SHADOW_STATS = "shadow_stats:"
    SHADOW_LOG_STREAM = "shadow_log_stream"
    SHADOW_HICONF_STATS = "shadow_hiconf:"
    OUTCOME_TOTALS = "outcome_totals:"
    BRAIN_RUN_COUNTER = "brain_run_counter"
    CUSUM_STATE = "brain_cusum:"
    CUSUM_WATERMARK = "brain_cusum_watermark:"
    THRESHOLD_HISTORY = "brain_threshold_history:"
    VOTE_COUNT_HISTORY = "brain_vote_counts:"
    LAST_PROCESSED_CANDLE = "last_processed_candle:"  # NEW
    TRADE_COOLDOWN = "trade_cooldown:"
    TELEGRAM_DLQ = "telegram_dlq:"

class RedisStateStore:
    POOL_MAX_AGE_SECONDS = 3600
    SCRIPT_RELOAD_LOCK_TIMEOUT = 2.0
    PREWARM_CONNECTIONS = 12
    _global_pools: ClassVar[Dict[str, Optional[redis.Redis]]] = {}
    _pool_healthy: ClassVar[Dict[str, bool]] = {}
    _pool_created_at: ClassVar[Dict[str, float]] = {}
    _pool_reuse_count: ClassVar[Dict[str, int]] = {}
    _pool_lock: ClassVar[Optional[asyncio.Lock]] = None

    @classmethod
    def _get_pool_lock(cls) -> asyncio.Lock:
        if cls._pool_lock is None:
            cls._pool_lock = asyncio.Lock()
        return cls._pool_lock

    def __init__(self, redis_url: str):
        self.redis_url = redis_url
        self._redis: Optional[redis.Redis] = None

        self.state_prefix = RedisKeyPrefix.PAIR_STATE
        self.meta_prefix = RedisKeyPrefix.METADATA
        self.alert_prefix = RedisKeyPrefix.ALERT
        self.expiry_seconds = max(cfg.STATE_EXPIRY_DAYS * 86400 if cfg.STATE_EXPIRY_DAYS > 0 else 0, 7 * 86400)
        self.metadata_expiry_seconds = 7 * 86400
        self._pending_outcome_keys_by_pair: Optional[Dict[str, List[str]]] = None
        self._shadow_pending_outcome_keys_by_pair: Optional[Dict[str, List[str]]] = None
        self._last_purge_incomplete: List[str] = []
        # pair -> state hash read in one pipeline at run start; single-use (see preload_pair_states)
        self._pair_state_preload: Dict[str, Dict[Any, Any]] = {}
        # pair -> (entry_ts, confluence ratio, redis key) of the shadow trade created this run
        self._shadow_registered_this_run: Dict[str, Tuple[int, float, str]] = {}
        # pair -> the Recorded trade written THIS run. The pending-key pre-scan is taken once
        # at the start of the run, so without this a trade recorded by one module (MACD or
        # Elliott) would be invisible to the other module later in the same run.
        self._recorded_this_run: Dict[str, Dict[str, Any]] = {}
        self._dlq_empty_at_start: bool = False
        self._dlq_pushed_this_run: bool = False
        self.trade_close_events: List[Dict[str, Any]] = []
        # Shadow trades registered THIS run, for the optional "Shadowed alerts" Telegram notice
        # (ENABLE_SHADOW_ALERT_NOTICE). Filled only while that switch is on; cleared once sent.
        self.shadow_notice_events: List[Dict[str, Any]] = []
        self._close_event_ids: Set[Tuple[str, str, str, int]] = set()
        self._run_resolved_total: int = 0
        self._run_archived_total: int = 0
        self.degraded = False
        self.degraded_alerted = False
        self._connection_attempts = 0
        self._quota_exhausted: bool = False
        self._last_connect_error: Optional[Exception] = None
        self._last_recovery_attempt_ts: float = 0.0
        self._recovery_lock = asyncio.Lock()
        self.recovery_attempts: int = 0
        self.recovery_successes: int = 0
        self._claim_token: str = uuid.uuid4().hex[:12]

        if cfg.DEBUG_MODE and logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                f"RedisStateStore initialized | "
                f"State TTL: {cfg.STATE_EXPIRY_DAYS}d | "
                f"Metadata TTL: 7d"
            )
    async def _record_redis_failure(self, operation: str, exc: Exception) -> None:
        logger.error(f"Redis operation '{operation}' failed: {exc}")
        if _is_quota_exceeded_error(exc):
            self._quota_exhausted = True
        if self.degraded:
            return
        self.degraded = True
        if self._quota_exhausted:
            # A reconnect can't fix a quota/OOM error — it'll just fail the
            # same way and cost another command. Go straight to degraded mode.
            logger.critical(
                f"Redis store unavailable — quota exhausted or memory limit "
                f"hit (failure in '{operation}') — staying degraded for "
                "remainder of run, skipping reconnect attempt"
            )
            if self._redis:
                try:
                    await self._redis.aclose()
                except Exception:
                    pass
                self._redis = None
            return
        logger.warning(f"Redis marked degraded after failure in '{operation}' — attempting one reconnect")
        try:
            reconnected = await self._attempt_connect(timeout=5.0)
            if reconnected:
                logger.info(f"Redis reconnected after failure in '{operation}'")
                self.degraded = False
            else:
                logger.critical(f"Redis reconnect failed after '{operation}' — staying degraded for remainder of run")
        except Exception as reconnect_exc:
            logger.critical(f"Redis reconnect attempt itself failed: {reconnect_exc} — staying degraded")

    async def maybe_recover_from_degraded(self, cooldown_sec: Optional[float] = None) -> bool:
        """Mid-run health probe. _record_redis_failure only reconnects once,
        at the moment of the failure — if that single attempt doesn't land,
        the store stays degraded (dedup, state persistence, dynamic
        weights, etc. all soft-fail or fail-open/closed) for the rest of an
        8-minute run even if Redis recovers seconds later. Call this
        periodically (e.g. once per pair) from the run loop; it no-ops
        instantly unless currently degraded, and retries at most once every
        `cooldown_sec` even under concurrent callers. Returns True if the
        store is healthy (already, or as of this call).
        """
        if not self.degraded:
            return True
        if self._quota_exhausted:
            return False  # reconnecting can't fix a quota/OOM condition
        if cooldown_sec is None:
            cooldown_sec = float(cfg.REDIS_RECOVERY_COOLDOWN_SEC)
        async with self._recovery_lock:
            if not self.degraded:
                return True
            now = time.time()
            if now - self._last_recovery_attempt_ts < cooldown_sec:
                return False
            self._last_recovery_attempt_ts = now
            self.recovery_attempts += 1
            try:
                reconnected = await self._attempt_connect(timeout=3.0)
            except Exception as exc:
                logger.debug(f"Mid-run Redis recovery probe failed: {exc}")
                return False
            if reconnected:
                self.recovery_successes += 1
                logger.info("♻️ Redis recovered mid-run — degraded mode cleared")
            return reconnected

    async def _attempt_connect(self, timeout: float = 5.0, prewarm: bool = False) -> bool:
        try:
            self._redis = redis.from_url(
                self.redis_url,
                socket_connect_timeout=timeout,
                socket_timeout=timeout,
                retry_on_timeout=True,
                max_connections=32,
                decode_responses=True,
                **_lean_connect_kwargs(),
            )
            ok = await (self._ping_and_prewarm(timeout) if prewarm else self._ping_with_retry(timeout))
            if not ok:
                raise RedisConnectionError("ping failed after retries")
            logger.info("Redis connected")
            self.degraded = False
            self.degraded_alerted = False
            self._connection_attempts = 0

            async with RedisStateStore._get_pool_lock():
                existing_pool = RedisStateStore._global_pools.get(self.redis_url)
                pool_is_healthy = False
                if existing_pool:
                    try:
                        pool_is_healthy = await asyncio.wait_for(existing_pool.ping(), timeout=1.0)
                    except Exception:
                        pool_is_healthy = False

                if existing_pool and pool_is_healthy:
                    if self._redis is not existing_pool:
                        await _rc(self._redis).aclose()
                    self._redis = existing_pool
                    logger.debug("Using pool created by another coroutine")
                else:
                    if existing_pool and existing_pool is not self._redis:
                        try:
                            await existing_pool.aclose()
                        except Exception:
                            pass
                    RedisStateStore._global_pools[self.redis_url] = self._redis
                    RedisStateStore._pool_healthy[self.redis_url] = True
                    RedisStateStore._pool_created_at[self.redis_url] = time.time()
                    RedisStateStore._pool_reuse_count[self.redis_url] = 0
                    if cfg.DEBUG_MODE:
                        logger.debug("Redis connection saved to per-URL pool")

                return True
        except Exception as exc:
            logger.error(f"Redis connection attempt failed: {exc}")
            self._last_connect_error = exc
            if _is_quota_exceeded_error(exc):
                self._quota_exhausted = True
            if self._redis:
                try:
                    await self._redis.aclose()
                except Exception:
                    pass
                self._redis = None
            return False

    async def connect(self, timeout: float = 5.0) -> None:
        pool_reused = False

        async with RedisStateStore._get_pool_lock():
            pool = RedisStateStore._global_pools.get(self.redis_url)
            healthy = RedisStateStore._pool_healthy.get(self.redis_url, False)

            if pool and healthy:
                pool_age = time.time() - RedisStateStore._pool_created_at.get(self.redis_url, 0.0)
                if pool_age > self.POOL_MAX_AGE_SECONDS:
                    logger.info(f"Redis pool aged {pool_age:.0f}s, refreshing")
                    RedisStateStore._pool_healthy[self.redis_url] = False
                    try:
                        await pool.aclose()
                    except Exception:
                        pass
                    RedisStateStore._global_pools[self.redis_url] = None
                else:
                    try:
                        self._redis = pool
                        ok = await self._ping_with_retry(timeout)
                        if ok:
                            RedisStateStore._pool_reuse_count[self.redis_url] = \
                                RedisStateStore._pool_reuse_count.get(self.redis_url, 0) + 1
                            self.degraded = False
                            pool_reused = True
                            return
                    except Exception as e:
                        if cfg.DEBUG_MODE:
                            logger.debug(f"Pool health check failed: {e}, creating new pool")
                        RedisStateStore._pool_healthy[self.redis_url] = False
                        pool_reused = False

        if pool_reused:
            return

        for attempt in range(1, cfg.REDIS_CONNECTION_RETRIES + 1):
            if await self._attempt_connect(timeout, prewarm=True):
                max_conn = getattr(_rc(self._redis).connection_pool, "max_connections", "?")
                logger.info(f"✅ Redis connected ({max_conn} max)")
                self.degraded = False
                self.degraded_alerted = False
                return

            if self._quota_exhausted:
                logger.critical(
                    "❌ Redis store unavailable (quota exhausted or memory "
                    f"limit hit) — skipping remaining {cfg.REDIS_CONNECTION_RETRIES - attempt} "
                    f"connection retr{'y' if cfg.REDIS_CONNECTION_RETRIES - attempt == 1 else 'ies'} "
                    "(retrying can't help until the underlying limit changes)"
                )
                break

            if attempt < cfg.REDIS_CONNECTION_RETRIES:
                delay = compute_backoff(cfg.REDIS_RETRY_DELAY, attempt)
                logger.warning(f"Retrying Redis connection in {delay:.1f}s...")
                await asyncio.sleep(delay)

        logger.critical("❌ Redis connection failed after all retries")
        self.degraded = True
        if self._redis:
            try:
                await self._redis.aclose()
            except Exception:
                pass
        self._redis = None

        logger.warning("""
    🚨 REDIS DEGRADED MODE ACTIVE:
    - Alert deduplication:  UNAVAILABLE (claims fail closed)
    - State persistence:    DISABLED (alerts reset each run)
    - Trading alerts:       BLOCKED (no dedup claim possible, nothing is sent)
    """)

        if cfg.FAIL_ON_REDIS_DOWN:
            raise RedisConnectionError("Redis unavailable after all retries – FAIL_ON_REDIS_DOWN=true")
      
    async def close(self) -> None:
        self._redis = None

    @classmethod
    async def shutdown_global_pool(cls, redis_url: Optional[str] = None) -> None:
        async with cls._get_pool_lock():
            urls = [redis_url] if redis_url else list(cls._global_pools.keys())
            for url in urls:
                pool = cls._global_pools.get(url)
                if pool:
                    try:
                        pool_age = time.time() - cls._pool_created_at.get(url, 0.0)
                        reuse_count = cls._pool_reuse_count.get(url, 0)
                        logger.debug(f"Shutting down Redis pool | url={url} | Age: {pool_age:.1f}s | Reuses: {reuse_count}")

                        await pool.aclose()
                        # One loop tick (was a fixed 0.25s sleep on every run's
                        # critical path) lets the transport finish closing.
                        await asyncio.sleep(0.02)

                    except Exception as e:
                        logger.error(f"Error shutting down Redis pool {url}: {e}")

                cls._global_pools.pop(url, None)
                cls._pool_healthy.pop(url, None)
                cls._pool_created_at.pop(url, None)
                cls._pool_reuse_count.pop(url, None)
            
    async def _ping_with_retry(self, timeout: float) -> bool:
        result = await self._safe_redis_op(lambda: _rc(self._redis).ping(), timeout, "ping")

        return bool(result)

    async def _ping_and_prewarm(self, timeout: float) -> bool:
        """PING, and open PREWARM_CONNECTIONS - 1 more pooled connections at the same moment.

        A fresh process pays one TLS handshake per connection (about 1.5 s to Aiven Valkey from a
        GitHub runner). run_once then issues several startup reads together, and each needs its own
        connection, so without this the second wave of handshakes only starts after the first PING
        returns and costs another full handshake on the critical path. Starting them together makes
        the wait one handshake instead of two. The extra pings are best effort: any failure is ignored
        because the pool opens connections on demand anyway."""
        extra = max(0, int(self.PREWARM_CONNECTIONS) - 1)
        client = _rc(self._redis)
        pool = client.connection_pool

        async def _open() -> Any:
            # get_connection() performs the TLS + HELLO handshake itself, so no PING is needed
            # to open the connection. Every connection is held until all are open (otherwise
            # a released one would just be handed to the next task) and then returned.
            try:
                return await asyncio.wait_for(pool.get_connection(), timeout=timeout)
            except Exception:
                return None

        warm = [asyncio.ensure_future(_open()) for _ in range(extra)]
        try:
            return await self._ping_with_retry(timeout)
        finally:
            if warm:
                for conn in await asyncio.gather(*warm, return_exceptions=True):
                    if conn is not None and not isinstance(conn, BaseException):
                        try:
                            await pool.release(conn)
                        except Exception:
                            pass

    async def _safe_redis_op(self, fn: Callable[[], Any], timeout: float, op_name: str, parser: Optional[Callable[[Any], Any]] = None):
        if not self._redis:
            return None
        try:
            coro = fn()
            result = await asyncio.wait_for(coro, timeout=timeout)
            return parser(result) if parser else result
        except (asyncio.TimeoutError, RedisConnectionError, RedisError) as e:
            if _is_quota_exceeded_error(e):
                # Fatal, retry-proof condition (Aiven OOM / provider quota) —
                # route through the central handler so degraded mode and
                # _quota_exhausted engage even when this surfaces through a
                # plain get/set rather than one of the batch operations.
                await self._record_redis_failure(op_name, e)
            else:
                logger.error(f"Redis {op_name} failed: {e!r}")
            return None
        except Exception as e:
            if _is_quota_exceeded_error(e):
                await self._record_redis_failure(op_name, e)
            else:
                logger.error(f"Failed to {op_name}: {e!r}")
            return None

    async def get_valkey_usage_snapshot(self) -> Dict[str, Optional[float]]:
        """One-call snapshot of Valkey resource usage: total commands
        processed (server-wide, cumulative — diff two snapshots for a
        per-run delta) and current memory usage vs. the plan's maxmemory.
        Uses a single bare INFO call (no section arg, which returns every
        section) so one snapshot costs exactly one command, not two."""
        snapshot: Dict[str, Optional[float]] = {
            "total_commands_processed": None,
            "used_memory_bytes": None,
            "maxmemory_bytes": None,
            "memory_pct": None,
        }
        if self.degraded or not self._redis:
            return snapshot
        info = await self._safe_redis_op(
            lambda: _rc(self._redis).info(),
            2.0,
            "info",
        )
        if not isinstance(info, dict):
            return snapshot
        total_commands = info.get("total_commands_processed")
        if total_commands is not None:
            try:
                snapshot["total_commands_processed"] = float(total_commands)
            except (TypeError, ValueError):
                pass
        used = info.get("used_memory")
        maxmem = info.get("maxmemory")
        try:
            if used is not None:
                snapshot["used_memory_bytes"] = float(used)
        except (TypeError, ValueError):
            pass
        try:
            if maxmem is not None:
                snapshot["maxmemory_bytes"] = float(maxmem)
        except (TypeError, ValueError):
            pass
        if snapshot["used_memory_bytes"] is not None and snapshot["maxmemory_bytes"]:
            snapshot["memory_pct"] = round(
                (snapshot["used_memory_bytes"] / snapshot["maxmemory_bytes"]) * 100, 1
            )
        return snapshot

    async def get_valkey_commandstats(self) -> Dict[str, int]:
        """Server-wide per-command call counts (INFO commandstats, one command).
        Diff two snapshots to see WHICH commands make up a run's total."""
        if self.degraded or not self._redis:
            return {}
        info = await self._safe_redis_op(
            lambda: _rc(self._redis).info("commandstats"),
            2.0,
            "info_commandstats",
        )
        out: Dict[str, int] = {}
        if isinstance(info, dict):
            for name, row in info.items():
                calls = row.get("calls") if isinstance(row, dict) else None
                if calls is None:
                    continue
                try:
                    out[str(name).replace("cmdstat_", "")] = int(calls)
                except (TypeError, ValueError):
                    pass
        return out

    async def get_valkey_client_breakdown(self) -> Dict[str, Any]:
        """Who else is talking to Valkey right now. CLIENT LIST carries a per-connection
        command count (tot-cmds); connections from this runner's IP are 'own', the rest
        'foreign'. Returns {} when the server refuses CLIENT LIST. Never raises."""
        if self.degraded or not self._redis:
            return {}
        try:
            me = await asyncio.wait_for(_rc(self._redis).client_info(), timeout=2.0)
            rows = await asyncio.wait_for(_rc(self._redis).client_list(), timeout=2.0)
            my_ip = str((me or {}).get("addr", "")).rsplit(":", 1)[0]
            own = 0
            foreign: List[str] = []
            for r in rows or []:
                ip = str(r.get("addr", "")).rsplit(":", 1)[0]
                tot = int(r.get("tot-cmds", 0) or 0)
                if ip == my_ip:
                    own += tot
                else:
                    foreign.append(f"{ip} name={r.get('name') or '-'} age={r.get('age')}s tot-cmds={tot} last={r.get('cmd')}")
            return {"own": own, "foreign": foreign, "total_conns": len(rows or [])}
        except Exception as e:
            logger.debug(f"client breakdown unavailable: {e!r}")
            return {}

    async def get(self, key: str, timeout: float = 2.0) -> Optional[Dict[str, Any]]:
        return await self._safe_redis_op(
            lambda: _rc(self._redis).get(f"{self.state_prefix}{key}"),
            timeout,
            f"get {key}",
            parser=lambda r: json_loads(r) if r else None,
        )

    async def set(self, key: str, state: Optional[Any], ts: Optional[int] = None, timeout: float = 2.0) -> None:
        ts = int(ts or time.time())
        redis_key = f"{self.state_prefix}{key}"
        data = json_dumps({"state": state, "ts": ts})
        await self._safe_redis_op(
            lambda: _rc(self._redis).set(
                redis_key,
                data,
                ex=self.expiry_seconds if self.expiry_seconds > 0 else None,
            ),
            timeout,
            f"set {key}",
        )

    async def get_metadata(self, key: str, timeout: float = 2.0) -> Optional[str]:
        return await self._safe_redis_op(
            lambda: _rc(self._redis).get(f"{self.meta_prefix}{key}"),
            timeout,
            f"get_metadata {key}",
            parser=lambda r: r if r else None,
        )

    async def get_durable_metadata(self, key: str, timeout: float = 2.0) -> Optional[str]:
        """get_metadata for standing decisions: GETEX also pushes the 90-day TTL
        forward on every read, so an override the bot keeps using never lapses."""
        return await self._safe_redis_op(
            lambda: _rc(self._redis).getex(
                f"{self.meta_prefix}{key}", ex=DURABLE_METADATA_TTL_SEC
            ),
            timeout,
            f"getex_metadata {key}",
            parser=lambda r: r if r else None,
        )

    async def read_metadata_checked(self, key: str, timeout: float = 5.0, durable: bool = False) -> Tuple[bool, Optional[str]]:
        """(True, value) when Redis answered (value None = the key does not exist);
        (False, None) when the read failed, timed out or the store is degraded.
        Read-modify-write callers must stop on False: treating a failed read as
        'empty' and writing the result back overwrites the stored data."""
        if self.degraded or not self._redis:
            return False, None
        full_key = f"{self.meta_prefix}{key}"
        try:
            if durable:
                raw = await asyncio.wait_for(
                    _rc(self._redis).getex(full_key, ex=DURABLE_METADATA_TTL_SEC), timeout=timeout
                )
            else:
                raw = await asyncio.wait_for(_rc(self._redis).get(full_key), timeout=timeout)
        except Exception as e:
            logger.warning(f"Redis read of {key} failed; the update is skipped so stored data is not overwritten: {e}")
            return False, None
        return True, cast(Optional[str], raw if raw else None)

    async def set_metadata(self, key: str, value: str, timeout: float = 2.0, ttl: Optional[int] = None) -> bool:
        """True only when Redis confirmed the write. False on any failure or
        when the store is degraded (callers must not assume success)."""
        if ttl is None:
            ttl = (
                DURABLE_METADATA_TTL_SEC
                if key in DURABLE_METADATA_KEYS
                else self.metadata_expiry_seconds
            )
        result = await self._safe_redis_op(
            lambda: _rc(self._redis).set(
                f"{self.meta_prefix}{key}",
                value,
                ex=ttl
            ),
            timeout,
            f"set_metadata {key}",
        )
        return bool(result)

    async def _read_raw_config_override(self) -> Dict[str, Any]:
        """Parses the config_override metadata blob without applying it.
        Shared by load_config_override (startup-apply) and get_config_override
        (read-only inspection, e.g. brain.py checking a path's current state
        before deciding whether to auto-disable/auto-reinstate it)."""
        if self.degraded or not self._redis:
            return {}
        raw = await self.get_durable_metadata(CONFIG_OVERRIDE_METADATA_KEY)
        if not raw:
            return {}
        try:
            override = json_loads(raw)
        except (JSONDecodeError, TypeError, ValueError) as e:
            logger.warning(f"Ignoring malformed config_override in Redis: {e}")
            return {}
        if not isinstance(override, dict):
            logger.warning("Ignoring config_override in Redis: not a JSON object")
            return {}
        return override

    async def _read_raw_config_override_checked(self) -> Optional[Dict[str, Any]]:
        """Like _read_raw_config_override, but returns None when the read FAILED,
        so a writer can stop instead of overwriting the stored override."""
        _ok, _raw = await self.read_metadata_checked(CONFIG_OVERRIDE_METADATA_KEY, durable=True)
        if not _ok:
            return None
        if not _raw:
            return {}
        try:
            override = json_loads(_raw)
        except (JSONDecodeError, TypeError, ValueError) as e:
            logger.warning(f"Ignoring malformed config_override in Redis: {e}")
            return {}
        return override if isinstance(override, dict) else {}

    async def load_config_override(self) -> List[str]:
        override = await self._read_raw_config_override()
        applied = []
        for field, new_value in override.items():
            if field not in CONFIG_OVERRIDE_ALLOWED_FIELDS:
                logger.warning(f"Ignoring config_override field '{field}' — not in the allowed safelist")
                continue
            if not hasattr(cfg, field):
                continue
            old_value = getattr(cfg, field)
            try:
                coerced = type(old_value)(new_value)
                # enforces Field(ge/le) and model validators; a ValidationError (a ValueError) leaves cfg unchanged
                type(cfg).__pydantic_validator__.validate_assignment(cfg, field, coerced)
                applied.append(f"{field}: {old_value} -> {coerced}")
            except (TypeError, ValueError) as e:
                logger.warning(f"Ignoring config_override field '{field}' — could not coerce {new_value!r}: {e}")
        return applied

    async def get_config_override(self) -> Dict[str, Any]:
        """Read-only: current override dict, safelist-filtered, for inspection
        without mutating cfg. Used by brain.py to check whether a path is
        already disabled before deciding to (re)write it."""
        override = await self.get_config_override_checked()
        return override if override is not None else {}

    async def get_config_override_checked(self) -> Optional[Dict[str, Any]]:
        """None when the stored override could NOT be read (Redis failed, timed out or is
        degraded); {} means the read worked and nothing is overridden. Callers that decide
        something from the override (autotune, rollback snapshots) must stop on None."""
        override = await self._read_raw_config_override_checked()
        if override is None:
            return None
        return {k: v for k, v in override.items() if k in CONFIG_OVERRIDE_ALLOWED_FIELDS}

    async def write_config_override(self, field: str, value: Any) -> bool:
        """Merge one field into the live config_override blob (read-modify-write).
        Returns False (and writes nothing) if field isn't on the safelist —
        callers should not assume success without checking the return value."""
        if field not in CONFIG_OVERRIDE_ALLOWED_FIELDS:
            logger.warning(f"Refusing to write config_override field '{field}' — not in the allowed safelist")
            return False
        override = await self._read_raw_config_override_checked()
        if override is None:
            logger.warning(f"Not writing config_override field '{field}': could not read the stored override")
            return False
        override[field] = value
        try:
            if not await self.set_metadata(CONFIG_OVERRIDE_METADATA_KEY, json_dumps(override)):
                logger.warning(f"Failed to write config_override field '{field}': Redis write did not complete")
                return False
        except Exception as e:
            logger.warning(f"Failed to write config_override field '{field}': {e}")
            return False
        return True

    async def remove_config_override_field(self, field: str) -> bool:
        """Delete one field from the live config_override blob (read-modify-write).
        Used by the Brain auto-rollback to restore a field that had NO override
        before a plan wrote one. Returns True if the field is absent afterwards."""
        override = await self._read_raw_config_override_checked()
        if override is None:
            logger.warning(f"Not removing config_override field '{field}': could not read the stored override")
            return False
        if field not in override:
            return True
        override.pop(field, None)
        try:
            if not await self.set_metadata(CONFIG_OVERRIDE_METADATA_KEY, json_dumps(override)):
                logger.warning(f"Failed to remove config_override field '{field}': Redis write did not complete")
                return False
        except Exception as e:
            logger.warning(f"Failed to remove config_override field '{field}': {e}")
            return False
        return True

    async def get_disabled_alert_keys(self) -> Set[str]:
        keys = await self.get_disabled_alert_keys_checked()
        return keys if keys is not None else set()

    async def get_disabled_alert_keys_checked(self) -> Optional[Set[str]]:
        """None when the stored set could not be read; an empty set means nothing is disabled."""
        _ok, raw = await self.read_metadata_checked(BRAIN_DISABLED_KEYS_METADATA_KEY, timeout=3.0, durable=True)
        if not _ok:
            _ok, raw = await self.read_metadata_checked(BRAIN_DISABLED_KEYS_METADATA_KEY, timeout=3.0, durable=True)
        if not _ok:
            if not self.degraded:
                logger.error("Disabled alert-key set could NOT be read: Brain-disabled keys are not enforced this run")
            return None
        if not raw:
            return set()
        try:
            keys = json_loads(raw)
        except (JSONDecodeError, TypeError, ValueError) as e:
            logger.warning(f"Ignoring malformed {BRAIN_DISABLED_KEYS_METADATA_KEY} in Redis: {e}")
            return set()
        return set(keys) if isinstance(keys, list) else set()

    async def get_alert_key_history(self) -> Dict[str, Dict[str, float]]:
        """{'disabled_at': {alert_key: ts}, 'reenabled_at': {alert_key: ts}}.
        Missing or malformed data returns empty maps."""
        raw = await self.get_durable_metadata(BRAIN_KEY_HISTORY_METADATA_KEY)
        return self._parse_alert_key_history(raw)

    @staticmethod
    def _parse_alert_key_history(raw: Optional[str]) -> Dict[str, Dict[str, float]]:
        empty: Dict[str, Dict[str, float]] = {"disabled_at": {}, "reenabled_at": {}}
        if not raw:
            return empty
        try:
            data = json_loads(raw)
        except (JSONDecodeError, TypeError, ValueError) as e:
            logger.warning(f"Ignoring malformed {BRAIN_KEY_HISTORY_METADATA_KEY} in Redis: {e}")
            return empty
        if not isinstance(data, dict):
            return empty
        out: Dict[str, Dict[str, float]] = {}
        for bucket in ("disabled_at", "reenabled_at"):
            src = data.get(bucket)
            out[bucket] = (
                {k: float(v) for k, v in src.items() if isinstance(v, (int, float))}
                if isinstance(src, dict) else {}
            )
        return out

    async def set_alert_key_disabled(self, alert_key: str, disabled: bool) -> bool:
        # Read-modify-write: a FAILED read must stop here. Treating it as "no keys
        # disabled" and writing back would erase every other disabled key.
        _ok, _raw = await self.read_metadata_checked(BRAIN_DISABLED_KEYS_METADATA_KEY, durable=True)
        if not _ok:
            logger.warning(f"Not changing disabled-key set for '{alert_key}': could not read the stored set")
            return False
        try:
            _stored = json_loads(_raw) if _raw else []
        except (JSONDecodeError, TypeError, ValueError) as e:
            logger.warning(f"Ignoring malformed {BRAIN_DISABLED_KEYS_METADATA_KEY} in Redis: {e}")
            _stored = []
        current = set(_stored) if isinstance(_stored, list) else set()
        was_disabled = alert_key in current
        if disabled:
            current.add(alert_key)
        else:
            current.discard(alert_key)
        try:
            if not await self.set_metadata(BRAIN_DISABLED_KEYS_METADATA_KEY, json_dumps(sorted(current))):
                logger.warning(f"Failed to update disabled-key set for '{alert_key}': Redis write did not complete")
                return False
        except Exception as e:
            logger.warning(f"Failed to update disabled-key set for '{alert_key}': {e}")
            return False

        # Best-effort: record the transition time. A failure here must not
        # undo or fail the disable/enable itself.
        try:
            if disabled != was_disabled:
                _h_ok, _h_raw = await self.read_metadata_checked(BRAIN_KEY_HISTORY_METADATA_KEY, durable=True)
                if not _h_ok:
                    raise RuntimeError("history read failed; not overwriting stored history")
                hist = self._parse_alert_key_history(_h_raw)
                now_ts = time.time()
                if disabled:
                    hist["disabled_at"][alert_key] = now_ts
                    hist["reenabled_at"].pop(alert_key, None)
                else:
                    hist["reenabled_at"][alert_key] = now_ts
                    hist["disabled_at"].pop(alert_key, None)
                await self.set_metadata(BRAIN_KEY_HISTORY_METADATA_KEY, json_dumps(hist))
        except Exception as e:
            logger.warning(
                f"Could not record disable/enable time for '{alert_key}': {e} — "
                "the re-enable probation window (BRAIN_REENABLE_PROBATION_DAYS) "
                "will not apply correctly for this key until this succeeds"
            )
        return True

    async def get_pair_thresholds(self) -> Dict[str, float]:
        """All pair -> confluence-abs-score-floor overrides currently stored,
        as learned/written by the brain. Missing or malformed data returns {}."""

        raw = await self.get_durable_metadata(PAIR_THRESHOLDS_METADATA_KEY)
        if not raw:
            return {}
        try:
            data = json_loads(raw)
        except (JSONDecodeError, TypeError, ValueError) as e:
            logger.warning(f"Ignoring malformed {PAIR_THRESHOLDS_METADATA_KEY} in Redis: {e}")
            return {}
        if not isinstance(data, dict):
            logger.warning(f"Ignoring {PAIR_THRESHOLDS_METADATA_KEY} in Redis: not a JSON object")
            return {}
        return {k: float(v) for k, v in data.items() if isinstance(v, (int, float))}

    async def get_pair_threshold(self, pair: str) -> Optional[float]:
        """Single pair's stored abs-score floor, or None if not set — caller
        should fall back to cfg.CONFLUENCE_MIN_ABS_SCORE in that case."""
        thresholds = await self.get_pair_thresholds()
        return thresholds.get(pair)

    async def set_pair_threshold(self, pair: str, value: float) -> bool:
        # Read-modify-write: a failed read must not look like "no thresholds stored".
        _ok, _raw = await self.read_metadata_checked(PAIR_THRESHOLDS_METADATA_KEY, durable=True)
        if not _ok:
            logger.warning(f"Not changing pair threshold for '{pair}': could not read the stored thresholds")
            return False
        current: Dict[str, float] = {}
        if _raw:
            try:
                _d = json_loads(_raw)
                if isinstance(_d, dict):
                    current = {k: float(v) for k, v in _d.items() if isinstance(v, (int, float))}
            except (JSONDecodeError, TypeError, ValueError) as e:
                logger.warning(f"Ignoring malformed {PAIR_THRESHOLDS_METADATA_KEY} in Redis: {e}")
        current[pair] = value
        try:
            if not await self.set_metadata(PAIR_THRESHOLDS_METADATA_KEY, json_dumps(current)):
                logger.warning(f"Failed to update pair threshold for '{pair}': Redis write did not complete")
                return False
        except Exception as e:
            logger.warning(f"Failed to update pair threshold for '{pair}': {e}")
            return False
        return True

    async def get_dynamic_weights(self) -> Optional[Dict[str, float]]:
        """Load the Brain's optimized CONFLUENCE_WEIGHTS from Redis.
        Returns None if not stored yet (caller should fall back to static config)."""
        if self.degraded or not self._redis:
            return None
        raw = await self.get_metadata("dynamic_weights")
        if not raw:
            return None
        try:
            data = json_loads(raw)
            if not isinstance(data, dict):
                logger.warning("Ignoring malformed dynamic_weights in Redis: not a dict")
                return None
            # Validate: only float values, non-negative
            return {k: float(v) for k, v in data.items() if isinstance(v, (int, float)) and float(v) >= 0}
        except (JSONDecodeError, TypeError, ValueError) as e:
            logger.warning(f"Ignoring malformed dynamic_weights in Redis: {e}")
            return None

    # Only these callers may change live weights when ENFORCE_SINGLE_WEIGHT_PATH is on.
    _WEIGHT_WRITE_SOURCES: ClassVar[frozenset] = frozenset({"promotion", "rollback"})

    async def set_dynamic_weights(self, weights: Dict[str, float], ttl: int = 30 * 86400, *, source: str = "direct") -> bool:
        """Persist the Brain's optimized CONFLUENCE_WEIGHTS to Redis.
        TTL default 30 days — refresh on each Brain report.

        With cfg.ENFORCE_SINGLE_WEIGHT_PATH (default True) only source="promotion"
        (champion/challenger) or source="rollback" (restore) may write; any other
        caller is refused so there is exactly one controlled weight-change path."""
        if getattr(cfg, "ENFORCE_SINGLE_WEIGHT_PATH", True) and source not in self._WEIGHT_WRITE_SOURCES:
            logger.warning(
                f"Refused direct dynamic_weights write (source={source!r}): live weights "
                "change only via challenger promotion or rollback"
            )
            return False
        if self.degraded or not self._redis:
            return False
        try:
            return await self.set_metadata("dynamic_weights", json_dumps(weights), ttl=ttl)
        except Exception as e:
            logger.warning(f"Failed to persist dynamic_weights: {e}")
            return False

    async def clear_dynamic_weights(self) -> bool:
        """Remove stored dynamic weights (revert to static CONFLUENCE_WEIGHTS)."""
        if self.degraded or not self._redis:
            return False
        try:
            await self._redis.delete(f"{self.meta_prefix}dynamic_weights")
            return True
        except Exception as e:
            logger.warning(f"Failed to clear dynamic_weights: {e}")
            return False

    async def set_challenger_weights(self, weights: Dict[str, float], meta: Optional[Dict[str, Any]] = None, ttl: int = 30 * 86400) -> bool:
        """Store challenger weights + metadata. Never used as live weights
        unless explicitly promoted."""
        if self.degraded or not self._redis:
            return False
        try:
            payload = {"weights": weights, "meta": meta or {}, "stored_at": int(time.time())}
            return await self.set_metadata("challenger_weights", json_dumps(payload), ttl=ttl)
        except Exception as e:
            logger.warning(f"Failed to persist challenger_weights: {e}")
            return False

    async def get_challenger_weights(self) -> Optional[Dict[str, Any]]:
        if self.degraded or not self._redis:
            return None
        try:
            raw = await self.get_metadata("challenger_weights")
            if not raw:
                return None
            data = json_loads(raw)
            return data if isinstance(data, dict) else None
        except Exception as e:
            logger.warning(f"Failed to load challenger_weights: {e}")
            return None

    async def clear_challenger_weights(self) -> bool:
        if self.degraded or not self._redis:
            return False
        try:
            await self._redis.delete(f"{self.meta_prefix}challenger_weights")
            return True
        except Exception as e:
            logger.warning(f"Failed to clear challenger_weights: {e}")
            return False

    async def promote_challenger_to_champion(self) -> bool:
        """Copy challenger → dynamic_weights (live), then clear challenger.
        Call only after OOS gates pass and operator/plan approves."""
        blob = await self.get_challenger_weights()
        if not blob or not blob.get("weights"):
            return False
        ok = await self.set_dynamic_weights(blob["weights"], source="promotion")
        if ok:
            await self.clear_challenger_weights()
        return ok

    async def batch_get_metadata_checked(self, keys: List[str], timeout: float = 5.0) -> Tuple[bool, Dict[str, Optional[str]]]:
        """Fetch many metadata keys in ONE Redis round-trip. (True, map) when
        Redis answered (a missing key maps to None); (False, all None) when the
        read failed or the store is degraded, so a caller that writes back
        what it read can tell 'no history' from 'could not read'."""
        if not keys:
            return True, {}
        if not self._redis or self.degraded:
            return False, {k: None for k in keys}
        try:
            values = await asyncio.wait_for(
                _rc(self._redis).mget([f"{self.meta_prefix}{k}" for k in keys]),
                timeout=timeout,
            )
            if values is None or len(values) != len(keys):
                raise RedisError("MGET returned an incomplete response")
            return True, {k: v for k, v in zip(keys, cast(List[Optional[str]], values))}
        except Exception as e:
            logger.error(f"batch_get_metadata failed for {len(keys)} keys: {e}")
            return False, {k: None for k in keys}

    async def batch_get_metadata(self, keys: List[str], timeout: float = 5.0) -> Dict[str, Optional[str]]:
        return (await self.batch_get_metadata_checked(keys, timeout))[1]

    async def batch_set_metadata(self, items: Dict[str, str], timeout: float = 5.0, ttl: Optional[int] = None) -> bool:
        """Write many metadata keys in ONE Redis round-trip (pipeline)."""
        if not self._redis or self.degraded or not items:
            return True
        try:
            async with self._redis.pipeline(transaction=False) as pipe:
                for k, v in items.items():
                    pipe.set(
                        f"{self.meta_prefix}{k}", v,
                        ex=ttl if ttl is not None else (
                            DURABLE_METADATA_TTL_SEC if k in DURABLE_METADATA_KEYS
                            else self.metadata_expiry_seconds
                        ),
                    )
                await asyncio.wait_for(_execute_pipeline(pipe), timeout=timeout)
            return True
        except Exception as e:
            logger.error(f"batch_set_metadata failed: {e}")
            return False

    OI_HIST_HASH_KEY = "oi_hist_all"

    async def load_oi_history(self, pair_keys: List[str], timeout: float = 5.0) -> Tuple[bool, Dict[str, Optional[str]]]:
        """OI/funding history blobs for `pair_keys` ('oi_hist:<PAIR>') in ONE HMGET of the single
        history hash. Same return shape as batch_get_metadata_checked: (True, map) when Redis
        answered (a missing pair maps to None), (False, all None) when the read failed.
        A pair that is not in the hash yet falls back to its old per-pair key with one MGET, so
        the first runs after the switch keep their warm-up history (the old keys expire in 3h)."""
        if not pair_keys:
            return True, {}
        if not self._redis or self.degraded:
            return False, {k: None for k in pair_keys}
        try:
            vals = await asyncio.wait_for(
                _rc(self._redis).hmget(f"{self.meta_prefix}{self.OI_HIST_HASH_KEY}", pair_keys),
                timeout=timeout,
            )
            if vals is None or len(vals) != len(pair_keys):
                raise RedisError("HMGET returned an incomplete response")
            out: Dict[str, Optional[str]] = dict(zip(pair_keys, cast(List[Optional[str]], vals)))
            missing = [k for k, v in out.items() if v is None]
            if missing:
                legacy = await asyncio.wait_for(
                    _rc(self._redis).mget([f"{self.meta_prefix}{k}" for k in missing]), timeout=timeout,
                )
                if legacy is not None and len(legacy) == len(missing):
                    for k, v in zip(missing, cast(List[Optional[str]], legacy)):
                        if v is not None:
                            out[k] = v
            return True, out
        except Exception as e:
            logger.error(f"load_oi_history failed for {len(pair_keys)} pair(s): {e}")
            return False, {k: None for k in pair_keys}

    async def save_oi_history(self, items: Dict[str, str], ttl: int, timeout: float = 5.0) -> bool:
        """Write every pair's history in ONE HSET plus one EXPIRE (inside MULTI, so the hash can
        never be left without its TTL): 4 commands instead of 30 SETs."""
        if not self._redis or self.degraded or not items:
            return True
        hkey = f"{self.meta_prefix}{self.OI_HIST_HASH_KEY}"
        try:
            async with self._redis.pipeline(transaction=True) as pipe:
                pipe.hset(hkey, mapping=items)
                pipe.expire(hkey, int(ttl))
                await asyncio.wait_for(_execute_pipeline(pipe), timeout=timeout)
            return True
        except Exception as e:
            logger.error(f"save_oi_history failed: {e}")
            return False

    async def get_last_processed_candle_ts(self, pair_name: str) -> Optional[int]:
        """Get the last candle timestamp that was fully processed for this pair.
        Returns None if no candle has been processed yet, or if the key expired."""
        if self.degraded or not self._redis:
            return None
        key = f"{RedisKeyPrefix.LAST_PROCESSED_CANDLE}{pair_name}"
        raw = await self._safe_redis_op(
            lambda: _rc(self._redis).get(key),
            2.0,
            f"last_processed_candle_get:{pair_name}",
        )
        if raw is None:
            return None
        try:
            return int(raw)
        except (ValueError, TypeError):
            return None

    async def get_last_processed_candle_ts_bulk(self, pair_names: Sequence[str]) -> Dict[str, Optional[int]]:
        """Load the last-processed candle timestamp for all requested pairs
        with one MGET, instead of one GET per pair."""
        if self.degraded or not self._redis or not pair_names:
            return {pair: None for pair in pair_names}
        pairs = list(pair_names)
        keys = [f"{RedisKeyPrefix.LAST_PROCESSED_CANDLE}{pair}" for pair in pairs]
        raw_values = await self._safe_redis_op(
            lambda: _rc(self._redis).mget(keys),
            3.0,
            "last_processed_candle_mget",
        )
        if raw_values is None:
            return {pair: None for pair in pairs}
        result: Dict[str, Optional[int]] = {}
        for pair, raw in zip(pairs, raw_values):
            if raw is None:
                result[pair] = None
                continue
            try:
                result[pair] = int(raw)
            except (ValueError, TypeError):
                result[pair] = None
        return result

    async def set_last_processed_candle_ts(self, pair_name: str, ts: int) -> bool:
        """Mark a candle timestamp as processed for this pair."""
        if self.degraded or not self._redis:
            return False
        key = f"{RedisKeyPrefix.LAST_PROCESSED_CANDLE}{pair_name}"
        result = await self._safe_redis_op(
            lambda: _rc(self._redis).set(key, str(ts), ex=self.expiry_seconds),
            2.0,
            f"last_processed_candle_set:{pair_name}",
        )
        return bool(result)

    LAST_SUCCESSFUL_CANDLES_KEY = "last_successful_candles"

    async def claim_notice(self, name: str, ttl_sec: int) -> bool:
        """Once-per-`ttl_sec` claim for an operator notice (SET NX EX).

        True = this caller owns the claim and should send the notice. False = the
        notice was already sent inside the window, or Redis could not answer (the
        two cannot be told apart through _safe_redis_op; Redis trouble already has
        its own degraded-mode notice, so a lost reminder is the safe side).
        Returns True when Redis is unavailable from the start: with no claim store
        there is nothing to throttle against and the notice should go out."""
        if self.degraded or not self._redis:
            return True
        key = f"{self.meta_prefix}notice:{name}"
        res = await self._safe_redis_op(
            lambda: _rc(self._redis).set(key, "1", nx=True, ex=int(ttl_sec)),
            2.0, f"claim_notice:{name}",
        )
        return bool(res)

    async def merge_last_successful_candles(self, updates: Dict[str, int]) -> Dict[str, int]:
        """Merge this run's per-pair 'last successfully evaluated candle' into
        the persisted map (1 GET + 1 SET per run, never goes backwards) and
        return the merged map. Falls back to `updates` if Redis is unavailable."""
        merged: Dict[str, int] = {}
        if self.degraded or not self._redis:
            return dict(updates)
        _read_ok, raw = await self.read_metadata_checked(self.LAST_SUCCESSFUL_CANDLES_KEY)
        if not _read_ok:
            return dict(updates)     # a failed read must not turn into "empty" and overwrite the stored map
        if raw:
            try:
                data = json_loads(raw)
                if isinstance(data, dict):
                    merged = {str(k): int(v) for k, v in data.items()}
            except (JSONDecodeError, TypeError, ValueError):
                merged = {}
        changed = False
        for pair, ts in updates.items():
            if int(ts) > merged.get(pair, 0):
                merged[pair] = int(ts)
                changed = True
        if changed:
            await self.set_metadata(
                self.LAST_SUCCESSFUL_CANDLES_KEY, json_dumps(merged), ttl=30 * 86400,
            )
        return merged

    async def get_adaptive_dedup_windows(self) -> Dict[str, int]:
        """alert_key -> window seconds from the Brain's inter-arrival analysis.
        Empty unless ENABLE_ADAPTIVE_DEDUP_WINDOWS. Read once per run (cached on
        this per-run instance) and re-clamped to the configured hard bounds."""
        if not getattr(cfg, "ENABLE_ADAPTIVE_DEDUP_WINDOWS", False):
            return {}
        cached = getattr(self, "_adaptive_dedup_cache", None)
        if cached is not None:
            return cached
        out: Dict[str, int] = {}
        if not self.degraded and self._redis:
            raw = await self.get_metadata("adaptive_dedup_windows")
            if raw:
                try:
                    lo, hi = int(cfg.ADAPTIVE_DEDUP_MIN_SEC), int(cfg.ADAPTIVE_DEDUP_MAX_SEC)
                    for ak, v in json_loads(raw).items():
                        out[str(ak)] = int(min(max(int(v["window_sec"]), lo), hi))
                except (JSONDecodeError, TypeError, ValueError, KeyError, AttributeError):
                    out = {}
        self._adaptive_dedup_cache = out
        return out

    async def claim_recent_alert(self, pair: str, alert_key: str, ts: int, window_sec: Optional[int] = None) -> Optional[bool]:
        """Try to claim the dedup window for pair:alert_key.

        True  = claim taken (safe to send)
        False = key already exists (genuine duplicate)
        None  = Redis degraded or errored; outcome unknown (caller fails closed)
        """
        if self.degraded:
            logger.error(
                f"claim_recent_alert: Redis degraded — failing closed for {pair}:{alert_key} "
                f"(no dedup claim possible, alert blocked)"
            )
            return None
        if not self._redis:
            logger.critical(
                f"claim_recent_alert: degraded=False but _redis is None (state desync) — "
                f"failing closed for {pair}:{alert_key}, this alert will be blocked"
            )
            return None
        recent_key = f"{RedisKeyPrefix.RECENT_ALERT}{pair}:{alert_key}"
        effective_window = window_sec if window_sec is not None else cfg.ALERT_DEDUP_WINDOW_SEC
        claim_value = f"{ts}:{self._claim_token}"   # "ts:token" so a later release can verify ownership
        for attempt in (1, 2):
            try:
                if attempt == 2:
                    # Attempt 1 may have landed with only its reply lost. If the key
                    # already holds exactly OUR claim, this is not a duplicate.
                    existing = await asyncio.wait_for(self._redis.get(recent_key), timeout=2.0)
                    if existing is not None and (
                        existing.decode() if isinstance(existing, (bytes, bytearray)) else str(existing)
                    ) == claim_value:
                        return True
                result = await asyncio.wait_for(
                    self._redis.set(recent_key, claim_value, nx=True, ex=effective_window),
                    timeout=3.0
                )
                should_send = bool(result)
                if cfg.DEBUG_MODE and not should_send:
                    logger.debug(f"Dedup: Skipping duplicate {pair}:{alert_key}")
                return should_send
            except Exception as e:
                logger.error(
                    f"Dedup claim attempt {attempt}/2 FAILED for {pair}:{alert_key}: {e}"
                )
        return None

    # Delete a dedup claim only when its value ends with this run's token.
    RELEASE_CLAIM_LUA = """
    local v = redis.call("GET", KEYS[1])
    if v and string.sub(v, -string.len(ARGV[1])) == ARGV[1] then
        return redis.call("DEL", KEYS[1])
    end
    return 0
    """

    # Coalesce claim keyed on CANDLE time, not wall-clock. The stored value is
    # "candle_ts:token"; a claim is a duplicate when the new candle is not at
    # least ARGV[3] seconds newer. A value equal to our own claim means a
    # retry after a lost reply, so it counts as ours.
    COALESCE_CLAIM_LUA = """
    local prev = redis.call("GET", KEYS[1])
    if prev then
        if prev == ARGV[1] then
            return 1
        end
        local prev_sep = string.find(prev, ":", 1, true)
        local prev_ts = tonumber(prev_sep and string.sub(prev, 1, prev_sep - 1) or prev)
        local arg_sep = string.find(ARGV[1], ":", 1, true)
        local curr_ts = tonumber(arg_sep and string.sub(ARGV[1], 1, arg_sep - 1) or ARGV[1])
        if prev_ts and curr_ts and (curr_ts - prev_ts) < tonumber(ARGV[3]) then
            return 0
        end
    end
    redis.call("SET", KEYS[1], ARGV[1], "EX", ARGV[2])
    return 1
    """
    async def claim_coalesced_alert(self, pair: str, alert_key: str, ts: int, window_sec: int) -> Optional[bool]:
        """Candle-aware version of claim_recent_alert for the coalesced bundle key.

        True  = claim taken (this candle is new enough, safe to send)
        False = same/older candle, or newer by less than the window (duplicate)
        None  = Redis degraded or errored; outcome unknown (caller fails closed)
        """
        if self.degraded or not self._redis:
            logger.error(
                f"claim_coalesced_alert: Redis unavailable — failing closed for {pair}:{alert_key}"
            )
            return None
        recent_key = f"{RedisKeyPrefix.RECENT_ALERT}{pair}:{alert_key}"
        window = int(window_sec)
        claim_value = f"{int(ts)}:{self._claim_token}"
        for attempt in (1, 2):
            try:
                result = await asyncio.wait_for(
                    cast(Awaitable[Any], self._redis.eval(
                        self.COALESCE_CLAIM_LUA, 1, recent_key,
                        claim_value, str(window + 900), str(window),
                    )),
                    timeout=3.0,
                )
                return bool(int(result))
            except Exception as e:
                logger.error(
                    f"Coalesce claim attempt {attempt}/2 FAILED for {pair}:{alert_key}: {e}"
                )
        return None

    async def batch_check_recent_alerts(self, pair: str, alert_keys: List[str], ts: int, window_sec: Optional[int] = None, windows: Optional[Dict[str, int]] = None) -> Optional[Dict[str, bool]]:
        """Claim dedup windows for several alert keys on one pair in ONE Redis
        round-trip (pipeline). Each SET NX EX is still independently atomic —
        this only batches the network round-trip, not the semantics.
        Returns None when the claim could not be made (Redis degraded/error),
        so callers can tell a failure apart from a genuine duplicate."""
        if not alert_keys:
            return {}
        if self.degraded:
            logger.error(
                f"batch_check_recent_alerts: Redis degraded — failing closed for {pair} "
                f"(no dedup claim possible, {len(alert_keys)} alert(s) blocked)"
            )
            return None
        if not self._redis:
            logger.critical(
                f"batch_check_recent_alerts: degraded=False but _redis is None (state desync) — "
                f"failing closed for {pair}, these alerts will be blocked"
            )
            return None
        effective_window = window_sec if window_sec is not None else cfg.ALERT_DEDUP_WINDOW_SEC
        try:
            claim_value = f"{ts}:{self._claim_token}"
            # Each SET NX EX is atomic on its own; MULTI/EXEC only added 2 commands per call.
            # A partial pipeline failure is already handled below by _release_own_claims.
            async with self._redis.pipeline(transaction=False) as pipe:
                for alert_key in alert_keys:
                    recent_key = f"{RedisKeyPrefix.RECENT_ALERT}{pair}:{alert_key}"
                    pipe.set(
                        recent_key, claim_value, nx=True,
                        ex=int((windows or {}).get(alert_key, effective_window)),
                    )
                results = await asyncio.wait_for(_execute_pipeline(pipe), timeout=3.0)
            if not isinstance(results, (list, tuple)) or len(results) != len(alert_keys):
                raise RuntimeError(f"Dedup pipeline returned an unexpected result for {len(alert_keys)} alert keys")
            return {k: bool(r) for k, r in zip(alert_keys, results)}
        except Exception as e:
            logger.error(f"batch_check_recent_alerts FAILED for {pair} ({alert_keys}): {e}")
            # Partial pipeline success is possible. Recover by releasing only
            # the claims that belong to THIS run (matched by token).
            await self._release_own_claims(pair, alert_keys)
            return None  # claim state unknown -> caller must not count this as a duplicate

    async def release_recent_alert(self, pair: str, alert_key: str) -> None:
        """Undo a dedup claim if the message didn't actually get delivered.
        Only deletes the key when the stored value still belongs to this run.
        """
        if self.degraded or not self._redis:
            return
        recent_key = f"{RedisKeyPrefix.RECENT_ALERT}{pair}:{alert_key}"
        try:
            # One atomic round trip: delete only if the stored value ends with OUR token.
            await asyncio.wait_for(
                cast(Awaitable[Any], _rc(self._redis).eval(
                    self.RELEASE_CLAIM_LUA, 1, recent_key, f":{self._claim_token}",
                )),
                timeout=2.0,
            )
        except Exception as e:
            logger.warning(f"Failed to release dedup claim for {pair}:{alert_key}: {e}")

    async def _release_own_claims(self, pair: str, alert_keys: List[str]) -> None:
        """Best-effort cleanup after a failed batch claim. Only removes keys
        whose value ends with this instance's claim token."""
        if self.degraded or not self._redis or not alert_keys:
            return
        try:
            async with self._redis.pipeline(transaction=False) as pipe:
                for alert_key in alert_keys:
                    recent_key = f"{RedisKeyPrefix.RECENT_ALERT}{pair}:{alert_key}"
                    pipe.eval(self.RELEASE_CLAIM_LUA, 1, recent_key, f":{self._claim_token}")
                results = await asyncio.wait_for(_execute_pipeline(pipe), timeout=2.0)
            released = sum(int(r or 0) for r in (results or []))
            if released:
                logger.info(
                    f"Released {released} partial claim(s) for {pair} "
                    f"after batch failure (token={self._claim_token})"
                )
        except Exception as e:
            logger.warning(f"_release_own_claims failed for {pair}: {e}")

    # ── Telegram dead-letter queue ───────────────────────────────────────
    # One Redis key per parked alert: telegram_dlq:{pair}:{candle_ts}:{digest}.
    # The digest makes a re-park of the identical message idempotent.

    async def dlq_push(
        self, pair: str, message: str, ts: int, *,
        dedup_keys: Optional[List[str]] = None, source: str = "",
        state_changes: Optional[List[Any]] = None,
        outcomes: Optional[List[Dict[str, Any]]] = None,
    ) -> bool:
        """Park a failed-to-send alert. Returns True if it is (now) stored."""
        if self.degraded or not self._redis:
            return False
        self._dlq_pushed_this_run = True
        digest = hashlib.sha1(message.encode("utf-8")).hexdigest()[:10]
        key = f"{RedisKeyPrefix.TELEGRAM_DLQ}{pair}:{int(ts)}:{digest}"
        entry = {
            "pair": pair, "ts": int(ts), "message": message,
            "dedup_keys": list(dedup_keys or []), "source": source,
            # Side effects owed once the message is finally delivered: ACTIVE
            # alert state and the pending-outcome rows (see replay_telegram_dlq).
            "state_changes": [list(c) for c in (state_changes or [])],
            "outcomes": list(outcomes or []),
            "attempts": 0, "queued_at": int(time.time()),
        }
        ttl = int(cfg.TELEGRAM_DLQ_MAX_AGE_SEC) * 2
        result = await self._safe_redis_op(
            lambda: _rc(self._redis).set(key, json_dumps(entry), nx=True, ex=ttl),
            2.0, f"dlq_push:{pair}",
        )
        if result:
            # Keep a cheap ordered index so list/count never SCAN the whole
            # keyspace. If indexing fails, roll the SET NX back so the DLQ
            # never holds a data row its readers cannot see; the caller
            # treats this as a push failure and can retry / release claims.
            index_key = f"{RedisKeyPrefix.TELEGRAM_DLQ}index"
            indexed = await self._safe_redis_op(
                lambda: _rc(self._redis).zadd(index_key, {key: int(ts)}),
                1.5, f"dlq_index_add:{pair}",
            )
            # ZADD returns 0 for a member already in the index (stale entry from an
            # identical earlier push), which is still a success; only None = failure.
            if indexed is None:
                await self._safe_redis_op(
                    lambda: _rc(self._redis).delete(key),
                    1.5, f"dlq_push_rollback:{pair}",
                )
                return False
            return True
        # NX failed: either the identical entry is already parked (fine) or Redis failed.
        exists = await self._safe_redis_op(
            lambda: _rc(self._redis).exists(key), 2.0, f"dlq_exists:{pair}",
        )
        return bool(exists)

    async def dlq_list(self, limit: int = 10) -> List[Tuple[str, Dict[str, Any]]]:
        """Oldest-first parked alerts as (redis_key, entry), sourced from the
        secondary ZSET index rather than a keyspace SCAN.

        Index scope: the index only contains entries written by this version
        of the code. Any pre-existing `telegram_dlq:*` keys created before
        the index existed are NOT returned here and will be reaped by their
        TTL without being replayed. This is deliberate — a one-time SCAN at
        startup would be needed if those entries must be recovered.
        """
        if self.degraded or not self._redis:
            return []
        index_key = f"{RedisKeyPrefix.TELEGRAM_DLQ}index"
        # Oldest first, limited to the number we will actually replay.
        keys = await self._safe_redis_op(
            lambda: _rc(self._redis).zrange(index_key, 0, max(0, int(limit) - 1)),
            2.0, "dlq_list_zrange",
        )
        if not keys:
            self._dlq_empty_at_start = True
            return []
        # keys may be bytes when decode_responses is False on some paths
        keys = [k.decode() if isinstance(k, (bytes, bytearray)) else k for k in keys]
        raw_values = await self._safe_redis_op(
            lambda: _rc(self._redis).mget(keys), 3.0, "dlq_mget",
        )
        out: List[Tuple[str, Dict[str, Any]]] = []
        for k, raw in zip(keys, raw_values or []):
            if not raw:
                # Stale index entry — clean it up opportunistically
                await self._safe_redis_op(
                    lambda: _rc(self._redis).zrem(index_key, k), 1.0, "dlq_index_gc",
                )
                continue
            try:
                entry = json_loads(raw)
            except (JSONDecodeError, TypeError, ValueError):
                continue
            if isinstance(entry, dict) and entry.get("message"):
                out.append((k, entry))
        return out  # already ordered by the ZSET

    async def dlq_count(self) -> int:
        """Number of parked alerts (0 if Redis is unavailable)."""
        if self.degraded or not self._redis:
            return 0
        if getattr(self, "_dlq_empty_at_start", False) and not getattr(self, "_dlq_pushed_this_run", False):
            return 0  # list was empty at run start and nothing was parked since: skip the index
        index_key = f"{RedisKeyPrefix.TELEGRAM_DLQ}index"
        count = await self._safe_redis_op(
            lambda: _rc(self._redis).zcard(index_key), 1.5, "dlq_count_zcard",
        )
        return int(count or 0)

    async def dlq_set_attempts(self, key: str, entry: Dict[str, Any], attempts: int) -> bool:
        """Persist an incremented attempt counter (keeps the remaining TTL)."""
        return await self.dlq_save_entry(key, dict(entry, attempts=int(attempts)))

    async def dlq_save_entry(self, key: str, entry: Dict[str, Any]) -> bool:
        """Persist a modified DLQ entry in place (keeps the remaining TTL, never
        re-creates an entry that was already deleted). Used to record that a
        parked alert HAS been delivered and which of its side effects are done."""
        if self.degraded or not self._redis:
            return False
        result = await self._safe_redis_op(
            lambda: _rc(self._redis).set(key, json_dumps(entry), xx=True, keepttl=True),
            2.0, "dlq_save_entry",
        )
        return bool(result)

    async def dlq_delete(self, key: str) -> bool:
        if self.degraded or not self._redis:
            return False
        result = await self._safe_redis_op(
            lambda: _rc(self._redis).delete(key), 2.0, "dlq_delete",
        )
        deleted = bool(result)
        if deleted:
            # Keep the secondary index in sync. ZREM is idempotent, so a
            # later failure here only leaves a stale index entry that
            # dlq_list already GCs opportunistically.
            index_key = f"{RedisKeyPrefix.TELEGRAM_DLQ}index"
            await self._safe_redis_op(
                lambda: _rc(self._redis).zrem(index_key, key),
                1.5, "dlq_index_rem",
            )
        return deleted

    VOTE_COUNT_HISTORY_MAX = 500

    async def record_pending_outcome(
        self,
        pair: str,
        alert_key: str,
        direction: str,
        entry_ts: int,
        entry_price: float,
        confluence_score: Optional[float] = None,
        confluence_total: Optional[float] = None,
        confluence_votes: Optional[Dict[str, bool]] = None,
        adx_val: Optional[float] = None,
        context: Optional[Dict[str, Any]] = None,
        signal_price: Optional[float] = None,
        fill_price: Optional[float] = None,
        fees_paid_pct: Optional[float] = None,
        effective_score: Optional[float] = None,
        effective_required: Optional[float] = None,
        macro_multiplier: Optional[float] = None,
        cluster_penalty: Optional[float] = None,
        gate_passed: Optional[bool] = None,
    ) -> bool:
        """Record a pending real outcome.

        True  = recorded, or intentionally not recorded (win-rate filter off,
                post-target cooldown): nothing is owed.
        False = a recording that SHOULD have happened failed (Redis degraded,
                serialize or write error): the caller may retry; the write is a
                plain SET on a deterministic key, so a retry is idempotent."""

        if not cfg.ENABLE_WIN_RATE_FILTER:
            return True
        if self.degraded:
            return False

        # One trade per pair across sources (ONE_TRADE_ACROSS_SOURCES, default on): an
        # Elliott row honours the same re-entry cooldown as a MACD row. Turn the switch
        # off to restore the old isolation (Elliott exempt, own claims and caps only).
        _cd_hit = (
            None if (is_elliott_key(alert_key) and not getattr(cfg, "ONE_TRADE_ACROSS_SOURCES", True))
            else await self.in_trade_cooldown(pair, entry_ts, direction=direction)
        )
        if _cd_hit is not None:
            logger.info(
                f"[{pair}] Cooldown after target (hit candle {_cd_hit}) — "
                f"not recording {alert_key} @ {entry_ts}"
            )
            return True

        key = f"{RedisKeyPrefix.OUTCOME_PENDING}{pair}:{alert_key}:{entry_ts}"
        try:
            payload = json_dumps({
                "direction": direction,
                "entry_ts": entry_ts,
                "entry_price": entry_price,
                "confluence_score": confluence_score,
                "confluence_total": confluence_total,
                "confluence_votes": confluence_votes,
                "adx_val": adx_val,
                "context": context,
                "signal_price": signal_price,
                "fill_price": fill_price,
                "fees_paid_pct": fees_paid_pct,
                "effective_score": effective_score,
                "effective_required": effective_required,
                "macro_multiplier": macro_multiplier,
                "cluster_penalty": cluster_penalty,
                "gate_passed": gate_passed,
            })
        except Exception as e:
            logger.warning(
                f"Failed to serialize pending outcome for {pair}:{alert_key}: {e}"
            )
            return False
        ttl = max(
            (cfg.OUTCOME_LOOKAHEAD_CANDLES + 4) * 15 * 60,
            24 * 3600,
        )
        try:
            await asyncio.wait_for(
                _rc(self._redis).set(key, payload, ex=ttl),
                timeout=2.0,
            )
        except Exception as e:
            logger.warning(
                f"Failed to record pending outcome for {pair}:{alert_key}: {e}"
            )
            return False
        self.note_recorded_this_run(pair, alert_key, direction, int(entry_ts))
        await day_limits.record_attempt(self, pair, direction, int(entry_ts))
        await self.mark_shadow_overlap(pair, int(entry_ts))
        if confluence_votes is not None:
            await self.record_vote_count(alert_key, confluence_votes)
        return True

    async def record_shadow_pending_outcome(
        self,
        pair: str,
        alert_key: str,
        direction: str,
        entry_ts: int,
        entry_price: float,
        confluence_score: Optional[float] = None,
        confluence_total: Optional[float] = None,
        confluence_votes: Optional[Dict[str, bool]] = None,
        context: Optional[Dict[str, Any]] = None,

    ) -> str:
        """Returns one of: 'created', 'disabled', 'failed', 'skipped_active'.

        Shadow trades are registered even while the pair is inside the live
        cooldown; the row's context carries `cooldown_active` (and the hit
        candle in `cooldown_hit_ts`) so reports can include or exclude them.

        One open shadow trade per pair (ENABLE_SINGLE_ACTIVE_SHADOW): while a
        shadow trade for the pair has neither hit its stop/target nor reached
        its horizon, later signals are not registered, because they would be the
        same market move counted again. Inside ONE candle several alert keys can
        fire; the one with the highest confluence ratio represents the candle."""
        if self.degraded or not getattr(cfg, "ENABLE_BRAIN", False):
            return "disabled"

        # Live cooldown (Recorded trades only). It no longer blocks shadowing;
        # it is only stored as a flag on the row.
        # Elliott shadows never see the legacy cooldown and never share the
        # legacy "one open shadow trade per pair" slot (see below).
        _own_book = is_own_book_key(alert_key)

        key = f"{RedisKeyPrefix.SHADOW_PENDING}{pair}:{alert_key}:{entry_ts}"
        ratio = (
            float(confluence_score) / float(confluence_total)
            if confluence_score is not None and confluence_total else -1.0
        )
        replace_key: Optional[str] = None
        if getattr(cfg, "ENABLE_SINGLE_ACTIVE_SHADOW", True) and not _own_book:
            mine = self._shadow_registered_this_run.get(pair)
            if mine is not None and mine[0] == int(entry_ts):
                if ratio <= mine[1]:
                    await self.log_candidate_event(
                        pair, alert_key, direction, entry_ts, "same_candle_weaker",
                        {"stronger_key": mine[2], "entry_price": entry_price,
                         "score": confluence_score, "total": confluence_total,
                         "votes_on": sorted(k for k, v in (confluence_votes or {}).items() if v),
                         "snap": candidate_snapshot(context, ts=entry_ts)})
                    return "skipped_active"
                replace_key = mine[2]              # this key is stronger: it takes over
            else:
                active = await self.get_active_shadow_trade(pair)
                if active is not None:
                    logger.info(
                        f"[{pair}] Shadow skipped: {active['alert_key']} @ {active['entry_ts']} "
                        f"still open — not registering {alert_key} @ {entry_ts}"
                    )
                    await self.log_candidate_event(
                        pair, alert_key, direction, entry_ts, "skipped_active",
                        {"open_shadow_key": active["alert_key"], "open_shadow_ts": active["entry_ts"],
                         "entry_price": entry_price, "score": confluence_score, "total": confluence_total,
                         "votes_on": sorted(k for k, v in (confluence_votes or {}).items() if v),
                         "snap": candidate_snapshot(context, ts=entry_ts)})
                    return "skipped_active"
        # Only now is a row going to be written, so only now are the cooldown and the open
        # Recorded trade needed (they only become flags on the row). The two early returns
        # above (same_candle_weaker, skipped_active) used to pay for both reads first.
        _cd_hit = None if _own_book else await self.in_trade_cooldown(pair, entry_ts)
        cooldown_active = _cd_hit is not None
        # Mirror of cooldown_active: a Recorded trade (any source) is open on this pair, so
        # this shadow could not have been followed. Reports leave such rows out of the
        # "followable" book; gate evaluation keeps them.
        _ra = await self.get_active_trade(pair, elliott=None)
        recorded_active = _ra is not None
        try:
            payload = json_dumps({
                "direction": direction,
                "entry_ts": entry_ts,
                "entry_price": entry_price,
                "confluence_score": confluence_score,
                "confluence_total": confluence_total,
                "confluence_votes": confluence_votes,
                "context": {
                    **(context or {}),
                    "cooldown_active": cooldown_active,
                    "cooldown_hit_ts": _cd_hit,
                    "recorded_active": recorded_active,
                },
            })
        except Exception as e:
            logger.warning(
                f"Failed to serialize shadow pending outcome for {pair}:{alert_key}: {e}"
            )
            return "failed"

        ttl = max(
            (cfg.OUTCOME_LOOKAHEAD_CANDLES + 4) * 15 * 60,
            24 * 3600,
        )
        try:
            await asyncio.wait_for(
                _rc(self._redis).set(key, payload, ex=ttl),
                timeout=2.0,
            )

            self._shadow_registered_this_run[pair] = (int(entry_ts), ratio, key)

            if replace_key is not None and replace_key != key:
                try:
                    old_raw = await asyncio.wait_for(_rc(self._redis).get(replace_key), timeout=2.0)
                    if old_raw:
                        old = json_loads(old_raw)
                        await self.log_candidate_event(
                            pair, replace_key.split(":")[-2], str(old.get("direction", "")),
                            int(old.get("entry_ts", entry_ts)), "same_candle_weaker",
                            {"stronger_key": key, "entry_price": old.get("entry_price"),
                             "score": old.get("confluence_score"),
                             "total": old.get("confluence_total"),
                             "votes_on": sorted(k for k, v in (old.get("confluence_votes") or {}).items() if v),
                             "snap": candidate_snapshot(context, ts=int(old.get("entry_ts", entry_ts)))})
                except Exception as e:
                    logger.debug(f"[{pair}] replaced shadow not kept as candidate: {e}")
                try:
                    await asyncio.wait_for(_rc(self._redis).delete(replace_key), timeout=2.0)
                except Exception as e:
                    logger.warning(f"[{pair}] weaker shadow row {replace_key} not deleted (the stronger row is stored): {e}")
            if getattr(cfg, "ENABLE_SHADOW_ALERT_NOTICE", False):
                try:
                    _nctx = context or {}
                    if replace_key is not None:
                        # A stronger same-candle key took over: drop the weaker key's line.
                        _old_ak = replace_key.split(":")[-2]
                        self.shadow_notice_events = [
                            e for e in self.shadow_notice_events
                            if not (e["pair"] == pair and e["alert_key"] == _old_ak
                                    and e["entry_ts"] == int(entry_ts))
                        ]
                    self.shadow_notice_events.append({
                        "pair": pair, "alert_key": alert_key, "direction": direction,
                        "entry_ts": int(entry_ts), "entry_price": float(entry_price),
                        "score": confluence_score, "total": confluence_total,
                        "reason": str(_nctx.get("rejection_reason") or _nctx.get("elliott_disposition") or ""),
                    })
                except Exception as _ne:
                    logger.debug(f"[{pair}] shadow notice event not kept: {_ne}")
            logger.info(
                f"[{pair}] Shadow pending created: {alert_key} @ {entry_ts} → {key}"
                + (" (live cooldown active)" if cooldown_active else "")
                + (f" (replaced weaker {replace_key})" if replace_key else "")
            )
            return "created"
        except Exception as e:
            logger.warning(
                f"Failed to record shadow pending outcome for {pair}:{alert_key}: {e}"
            )
            return "failed"

    # ─ Vote-count history (OOD gate) ────────────────────────────────────

    async def record_vote_count(self, alert_key: str, votes: Dict[str, bool]) -> None:
        if self.degraded or not self._redis:
            return

        count = sum(1 for v in votes.values() if v)
        key = f"{RedisKeyPrefix.VOTE_COUNT_HISTORY}{alert_key}"

        try:
            async with self._redis.pipeline(transaction=False) as pipe:
                pipe.lpush(key, str(count))
                pipe.ltrim(key, 0, self.VOTE_COUNT_HISTORY_MAX - 1)
                pipe.expire(key, 30 * 86400)
                await self._safe_redis_op(
                    lambda: pipe.execute(),
                    2.0,
                    f"vote_count_save:{alert_key}",
                )
        except Exception as e:
            logger.warning(f"Vote-count history save failed for '{alert_key}': {e}")
        finally:
            self.__dict__.get("_vote_hist_cache", {}).pop(alert_key, None)

    async def get_vote_count_history(self, alert_key: str) -> List[int]:
        if self.degraded or not self._redis:
            return []
        cache = self.__dict__.setdefault("_vote_hist_cache", {})
        if alert_key in cache:
            return list(cache[alert_key])
        key = f"{RedisKeyPrefix.VOTE_COUNT_HISTORY}{alert_key}"

        try:
            raw_list = await self._safe_redis_op(
                lambda: _rc(self._redis).lrange(
                    key,
                    0,
                    self.VOTE_COUNT_HISTORY_MAX - 1,
                ),
                2.0,
                f"vote_count_load:{alert_key}",
            )
            parsed = [int(x) for x in raw_list] if raw_list else []
            if raw_list is not None:           # None = Redis failed: do not cache
                cache[alert_key] = parsed
            return list(parsed)
        except Exception:
            return []

    async def _fetch_pending_keys(self, pair: str, precomputed_attr: str, key_prefix: str, logger_pair: logging.Logger, label: str) -> List[str]:
        """Shared key-lookup for resolve_pending_outcomes / resolve_shadow_pending_outcomes:
        use the run-level pre-scan when available, else fall back to a per-pair scan."""
        precomputed = getattr(self, precomputed_attr, None)
        if precomputed is not None:
            return precomputed.get(pair, [])
        try:
            pattern = f"{key_prefix}{pair}:*"
            return [k async for k in _rc(self._redis).scan_iter(match=pattern, count=2000)]
        except Exception as e:
            logger_pair.debug(f"Failed to scan {label} outcomes for {pair}: {e}")
            return []

    def _parse_pending_outcome_row(self, key: str, raw: Optional[str], data_15m: "PriceData", i15: int, end_idx: Optional[int] = None, data_5m: Optional["PriceData"] = None) -> Tuple[Optional[Dict[str, Any]], str]:
        if raw is None:
            return None, "raced"
        data = json_loads(raw)
        entry_ts = int(data["entry_ts"])
        direction = data["direction"]
        entry_price = float(data["entry_price"])
        conf_score = data.get("confluence_score")
        conf_total = data.get("confluence_total")
        conf_votes = data.get("confluence_votes")
        adx_val = data.get("adx_val")

        if entry_price <= 0:
            return None, "bad_entry_price"
        direction_norm = str(direction).lower()
        if direction_norm in ("buy", "long"):
            is_buy = True
        elif direction_norm in ("sell", "short"):
            is_buy = False
        else:
            return None, "bad_direction"

        entry_idx = int(np.searchsorted(data_15m.ts, entry_ts))
        if entry_idx >= len(data_15m.ts) or data_15m.ts[entry_idx] != entry_ts:
            exact_matches = np.flatnonzero(data_15m.ts == entry_ts)
            if exact_matches.size == 0:
                return None, "ts_mismatch"
            entry_idx = int(exact_matches[-1])

        # ── Simulated executable fill: no live order exists, so use the     
        data.setdefault("signal_price", entry_price)
        fill_delay = max(0, int(getattr(cfg, "OUTCOME_FILL_DELAY_CANDLES", 1)))
        fill_idx = entry_idx + fill_delay
        if fill_delay > 0 and fill_idx < len(data_15m.open):
            data["fill_price"] = float(data_15m.open[fill_idx])
        else:
            data["fill_price"] = data.get("fill_price") or entry_price

        # ── FIX (Priority 1): Use fill_price as the anchor for all
        anchor_price = float(data["fill_price"])
        
        # FIX (Issue 2): Anchor lookahead horizon to the fill candle, not the signal candle.
        # This ensures the trade is evaluated over the full N candles post-execution.
        target_idx = fill_idx + cfg.OUTCOME_LOOKAHEAD_CANDLES
        if end_idx is not None:
            # Early grading: stop at the candle that touched target/stop.
            target_idx = min(int(end_idx), target_idx)
        if target_idx > i15:
            return None, "not_ready"
        future_price = float(data_15m.close[target_idx])
        pct_move = (future_price - anchor_price) / anchor_price * 100.0

        # ── R:R-BASED THRESHOLDS (anchored to fill_price) ──
        risk_pct = cfg.OUTCOME_MAE_LOSS_PCT / 100.0            # e.g. 0.005
        target_pct = risk_pct * cfg.OUTCOME_RR_TARGET           # e.g. 0.010 (1.0%)
        bonus_pct = risk_pct * cfg.OUTCOME_BONUS_RR             # e.g. 0.015 (1.5%)

        # ── METRIC 1: close_win (legacy point-in-time check) ──
        close_win = (
            pct_move >= cfg.OUTCOME_FAVORABLE_MOVE_PCT
            if is_buy
            else pct_move <= -cfg.OUTCOME_FAVORABLE_MOVE_PCT
        )
        # ── MAE / MFE from price path (anchored to fill_price) ──
        # FIX (Issue 1): Include the fill candle in the path. Since the simulated 
        # fill occurs at the open of fill_idx, the remainder of that candle's 
        # high/low is tradable and must be evaluated for TP/SL/MFE/MAE.
        path_start = fill_idx if fill_delay > 0 else entry_idx + 1
        path_end = min(target_idx + 1, len(data_15m.low))
        path_low = data_15m.low[path_start:path_end]
        path_high = data_15m.high[path_start:path_end]
        mae = mfe = None
        if len(path_low) and len(path_high):
            if is_buy:
                mae = max(0.0, (anchor_price - float(np.min(path_low))) / anchor_price)
                mfe = max(0.0, (float(np.max(path_high)) - anchor_price) / anchor_price)
            else:
                mae = max(0.0, (float(np.max(path_high)) - anchor_price) / anchor_price)
                mfe = max(0.0, (anchor_price - float(np.min(path_low))) / anchor_price)

        # ── PATH: candle-by-candle excursions in the TRADE's direction, in % of
        # fill price. Lets the Brain replay any other stop/target/horizon on this
        # exact trade later (see plan_replay.py). Index 0 = fill candle. ──
        path_fav = path_adv = path_close = None
        mfe_candle = mae_candle = None
        if len(path_low) and len(path_high):
            path_close_raw = data_15m.close[path_start:path_end]
            if is_buy:
                _fav = (path_high - anchor_price) / anchor_price * 100.0
                _adv = (anchor_price - path_low) / anchor_price * 100.0
                _cls = (path_close_raw - anchor_price) / anchor_price * 100.0
            else:
                _fav = (anchor_price - path_low) / anchor_price * 100.0
                _adv = (path_high - anchor_price) / anchor_price * 100.0
                _cls = (anchor_price - path_close_raw) / anchor_price * 100.0
            path_fav = [round(float(x), 4) for x in _fav]
            path_adv = [round(float(x), 4) for x in _adv]
            path_close = [round(float(x), 4) for x in _cls]
            mfe_candle = int(np.argmax(_fav))
            mae_candle = int(np.argmax(_adv))

        # ── METRIC 2: mfe_win (TP hit at 1:2 R:R) ──
        mfe_win = mfe is not None and mfe >= target_pct

        # ── METRIC 3: mae_loss (SL hit) ──
        mae_loss = mae is not None and mae >= risk_pct

        # ── BONUS: did price exceed the target R:R? ──
        bonus_win = mfe is not None and mfe >= bonus_pct

        # ── R-MULTIPLE ACHIEVED ──
        rr_achieved = (mfe / risk_pct) if (mfe is not None and risk_pct > 0) else 0.0

        # ── BONUS: tp_first ordering (candle-by-candle, anchored to fill_price) ──
        tp_first: Optional[bool] = None
        tp_hit_idx: Optional[int] = None
        sl_hit_idx: Optional[int] = None
        ambiguous_same_candle = False          # ← initialized BEFORE the loop
        tie_tp_candle: Optional[int] = None    # candle index where a same-candle tie was settled for the TARGET by the 5m candles
        if len(path_low) and len(path_high):
            tp_level = anchor_price * (1 + target_pct) if is_buy else anchor_price * (1 - target_pct)
            sl_level = anchor_price * (1 - risk_pct) if is_buy else anchor_price * (1 + risk_pct)

            for candle_offset in range(len(path_low)):
                idx = path_start + candle_offset

                candle_low = float(data_15m.low[idx])
                candle_high = float(data_15m.high[idx])

                tp_reached = candle_high >= tp_level if is_buy else candle_low <= tp_level
                sl_reached = candle_low <= sl_level if is_buy else candle_high >= sl_level

                if tp_reached and tp_hit_idx is None:
                    tp_hit_idx = candle_offset
                if sl_reached and sl_hit_idx is None:
                    sl_hit_idx = candle_offset

                # Early exit if both found
                if tp_hit_idx is not None and sl_hit_idx is not None:
                    if tp_hit_idx < sl_hit_idx:
                        tp_first = True
                    elif sl_hit_idx < tp_hit_idx:
                        tp_first = False
                    else:
                        # One 15m candle touched both levels. Ask the three 5m candles inside
                        # it which level came first; if that cannot be told it stays a stop.
                        _tf = _resolve_tie(data, int(data_15m.ts[idx]), is_buy, tp_level, sl_level, data_5m)
                        if _tf is None:
                            tp_first = False
                            ambiguous_same_candle = True
                        else:
                            tp_first = _tf
                            if _tf:
                                tie_tp_candle = tp_hit_idx
                    break
                elif tp_hit_idx is not None:
                    tp_first = True   # Only TP hit
                elif sl_hit_idx is not None:
                    tp_first = False  # Only SL hit
        # else: neither hit → tp_first stays None

        # ── OUTCOME REASON: human-readable label mirroring tp_first/mfe_win/
        # mae_loss, kept for archive_reader.py and any reporting that wants
        # a single descriptive field instead of the boolean trio ──
        if ambiguous_same_candle:
            outcome_reason = "ambiguous_same_candle"
        elif tp_first is True:
            outcome_reason = "target_hit"
        elif tp_first is False:
            outcome_reason = "stop_hit"
        elif mfe_win and mae_loss:
            outcome_reason = "both_hit"
        elif mfe_win:
            outcome_reason = "target_hit_ever"
        elif mae_loss:
            outcome_reason = "stop_hit_ever"
        else:
            outcome_reason = "no_hit"

        # ── NET P&L (cost-adjusted, fill-aware when available) ──
        # Moved ABOVE win determination so OUTCOME_PRIMARY_METRIC=
        # "net_pnl_pct" can actually use it as the win label.
        fee_pct = getattr(cfg, "BRAIN_FEE_PCT", 0.0006)
        slip_pct = getattr(cfg, "BRAIN_SLIPPAGE_PCT", 0.0003)
        base_cost_pct = (fee_pct * 2 + slip_pct * 2) * 100  # round-trip, in %
        sig_p = data.get("signal_price")
        fill_p = data.get("fill_price")
        if (
            str(getattr(cfg, "OUTCOME_COST_MODEL", "flat")) == "stored"
            and sig_p and fill_p and float(sig_p) > 0
        ):
            # Legacy model. P&L is already anchored at fill_price, so the
            # signal-to-fill gap is counted twice here (and a favourable gap
            # is charged as a cost). Kept only for OUTCOME_COST_MODEL=stored.
            sig_p = float(sig_p)
            fill_p = float(fill_p)
            if is_buy:
                entry_slip_pct = (fill_p - sig_p) / sig_p * 100
            else:
                entry_slip_pct = (sig_p - fill_p) / sig_p * 100

            realized_cost = (fee_pct * 2) * 100 + abs(entry_slip_pct) * 2
        else:
            realized_cost = base_cost_pct

        if is_buy:
            net_pnl_hold_pct = pct_move - realized_cost
        else:
            net_pnl_hold_pct = -pct_move - realized_cost

        # ── OUTCOME CLASS + PLAN P&L ──
        # net_pnl_pct now describes the SAME trade the label describes: the
        # stop/target bracket decides the exit; only a true timeout exits at the
        # horizon close. (Before, a trade that hit target on candle 7 but closed
        # below the stop on candle 12 was labelled WIN yet stored a LOSS here.)
        # The old hold-to-horizon figure is kept as net_pnl_hold_pct.
        if tp_first is True:
            outcome_class = "tp"
            net_pnl_pct = target_pct * 100.0 - realized_cost
        elif tp_first is False:
            outcome_class = "sl"
            net_pnl_pct = -risk_pct * 100.0 - realized_cost
        else:
            outcome_class = "timeout"
            net_pnl_pct = net_pnl_hold_pct

        # ── PRIMARY WIN: configurable ──
        primary_metric = getattr(cfg, "OUTCOME_PRIMARY_METRIC", "mfe")
        if primary_metric == "mfe":
            if tp_first is True:
                win = True
            elif tp_first is False:
                win = False
            elif mfe_win and not mae_loss:
                win = True       # hit TP, never hit SL
            elif mae_loss and not mfe_win:
                win = False      # hit SL, never hit TP
            elif outcome_class == "timeout":
                # Neither target nor stop was reached in the window: the
                # horizon close versus the FILL price decides. Long wins above
                # the fill, short wins below it (a flat close is a loss).
                win = pct_move > 0 if is_buy else pct_move < 0
            else:
                win = close_win  # ambiguous → fall back to close
        elif primary_metric == "net_pnl_pct":
            win = net_pnl_pct > 0
        else:
            win = close_win
        win_weight = _compute_win_weight(rr_achieved, win, timed_out=(outcome_class == "timeout"))
        return {
            "alert_key": key.split(":")[-2],
            "direction": direction,
            "entry_ts": entry_ts,
            "is_buy": is_buy,
            "pct_move": pct_move,
            "anchor_price": anchor_price,  # NEW: the fill_price used as measurement anchor
            # ── Primary win (used by ALL downstream: threshold_engine, CUSUM, brain) ──
            "win": win,
            # ── Three-metric breakdown (for reporting) ──
            "close_win": close_win,
            "mfe_win": mfe_win,
            "mae_loss": mae_loss,
            "tp_first": tp_first,
            "outcome_reason": outcome_reason,
            "mae": mae,
            "mfe": mfe,
            # ── R:R and Bonus fields ──
            "bonus_win": bonus_win,
            "rr_achieved": round(rr_achieved, 2),
            "win_weight": win_weight,
            "conf_score": conf_score,
            "conf_total": conf_total,
            "conf_votes": conf_votes,
            "adx_val": adx_val,
            "context": data.get("context"),
            "signal_price": data.get("signal_price"),
            "fill_price": data.get("fill_price"),
            "fees_paid_pct": data.get("fees_paid_pct"),
            "net_pnl_pct": round(net_pnl_pct, 6),
            "net_pnl_hold_pct": round(net_pnl_hold_pct, 6),
            "outcome_class": outcome_class,
            "tp_candle": tp_hit_idx,
            "sl_candle": sl_hit_idx,
            "tie_tp_candle": tie_tp_candle,
            "mfe_candle": mfe_candle,
            "mae_candle": mae_candle,
            "plan_sl_pct": round(risk_pct * 100.0, 4),
            "plan_tp_pct": round(target_pct * 100.0, 4),
            "plan_horizon": int(cfg.OUTCOME_LOOKAHEAD_CANDLES),
            "path_fav": path_fav,
            "path_adv": path_adv,
            "path_close": path_close,
            "realized_cost_pct": round(realized_cost, 6),
            "cost_basis": "measured_entry_slippage_plus_assumed_exit" if (sig_p and fill_p) else "flat_estimate",
            "effective_score": data.get("effective_score"),
            "effective_required": data.get("effective_required"),
            "macro_multiplier": data.get("macro_multiplier"),
            "cluster_penalty": data.get("cluster_penalty"),
            "gate_passed": data.get("gate_passed"),
        }, ""

    def _early_close_payload(self, raw: str, data_15m: "PriceData", i15: int, data_5m: Optional["PriceData"] = None) -> Optional[str]:
        """If this pending trade's stop or target has already been touched on a
        closed candle, return its JSON with closed_ts/closed_reason added; else None.
        Uses the same fill candle and R:R levels as the horizon resolution, so
        'closed' means exactly what the final outcome will later say."""
        try:
            data = json_loads(raw)
            if data.get("closed_ts") is not None:
                return None
            entry_ts = int(data["entry_ts"])
            entry_price = float(data["entry_price"])
            if entry_price <= 0:
                return None
            is_buy = str(data["direction"]).lower() in ("buy", "long")
            hits = np.flatnonzero(data_15m.ts == entry_ts)
            if hits.size == 0:
                return None
            entry_idx = int(hits[-1])
            fill_delay = max(0, int(getattr(cfg, "OUTCOME_FILL_DELAY_CANDLES", 1)))
            fill_idx = entry_idx + fill_delay
            if fill_delay > 0:
                if fill_idx > i15 or fill_idx >= len(data_15m.open):
                    return None
                anchor = float(data_15m.open[fill_idx])
                path_start = fill_idx
            else:
                anchor = float(data.get("fill_price") or entry_price)
                path_start = entry_idx + 1
            # Never look past the outcome window: a late run (cron outage) must not
            # turn a trade that expired flat into a stop/target from later candles.
            last_idx = min(i15, fill_idx + int(cfg.OUTCOME_LOOKAHEAD_CANDLES))
            lows = data_15m.low[path_start:last_idx + 1]
            highs = data_15m.high[path_start:last_idx + 1]
            if not len(lows):
                return None

            risk = cfg.OUTCOME_MAE_LOSS_PCT / 100.0
            target = risk * cfg.OUTCOME_RR_TARGET
            if is_buy:
                tp_mask = highs >= anchor * (1 + target)
                sl_mask = lows <= anchor * (1 - risk)
            else:
                tp_mask = lows <= anchor * (1 - target)
                sl_mask = highs >= anchor * (1 + risk)
            tp_hit = bool(tp_mask.any())
            sl_hit = bool(sl_mask.any())
            if not (tp_hit or sl_hit):
                return None
            n_path = len(lows)
            tp_idx = int(np.argmax(tp_mask)) if tp_hit else n_path
            sl_idx = int(np.argmax(sl_mask)) if sl_hit else n_path
            if tp_idx < sl_idx:
                reason, hit_idx = "target", tp_idx
            elif sl_idx < tp_idx:
                reason, hit_idx = "stop", sl_idx
            else:
                hit_idx = tp_idx                  # both touched inside the same 15m candle
                _tie_ts = int(data_15m.ts[path_start + hit_idx])
                if is_buy:
                    _tp_lvl, _sl_lvl = anchor * (1 + target), anchor * (1 - risk)
                else:
                    _tp_lvl, _sl_lvl = anchor * (1 - target), anchor * (1 + risk)
                _tf = _resolve_tie(data, _tie_ts, is_buy, _tp_lvl, _sl_lvl, data_5m)
                if _tf is None:
                    reason = "both"               # the 5m candles cannot tell: still graded as a stop
                else:
                    reason = "target" if _tf else "stop"
                    data["tie_first"] = "tp" if _tf else "sl"   # stored so the horizon grading repeats this decision
                    data["tie_candle_ts"] = _tie_ts
            data["closed_ts"] = int(time.time())
            data["closed_reason"] = reason
            data["closed_candle_ts"] = int(data_15m.ts[path_start + hit_idx])
            return json_dumps(data)
        except Exception:
            return None

    def _early_close_result(self, key: str, closed_json: str, data_15m: "PriceData", i15: int, data_5m: Optional["PriceData"] = None) -> Optional[Dict[str, Any]]:
        """Final outcome of a trade whose target/stop has already been touched,
        graded on the path up to the hit candle only (same rules as the full
        12-candle grading, which cannot change a win/loss that is already
        decided). Returns None when the hit candle cannot be located."""
        try:
            hit_ts = json_loads(closed_json).get("closed_candle_ts")
            if hit_ts is None:
                return None
            hits = np.flatnonzero(data_15m.ts == int(hit_ts))
            if hits.size == 0:
                return None
            result, skip_reason = self._parse_pending_outcome_row(
                key, closed_json, data_15m, i15, end_idx=int(hits[-1]), data_5m=data_5m,
            )
            return result if not skip_reason else None
        except Exception:
            return None

    @staticmethod
    def _early_archive_row(pair: str, result: Dict[str, Any], closed_json: str, shadow: bool, final: bool = False) -> Optional[Dict[str, Any]]:
        """Archive row for a trade that closed early. Win/loss, bracket P&L and
        conditions are final; anything that depends on the rest of the 12-candle
        path is left empty (never fabricated). The full row written at the
        horizon carries the same _stream_id and replaces this one in the reader."""
        conf_score = result.get("conf_score")
        conf_total = result.get("conf_total")
        if conf_score is None or conf_total is None:
            return None
        entry_ts = result["entry_ts"]
        row_context = result.get("context")
        _ctx = row_context if isinstance(row_context, dict) else {}
        path_scalars = outcome_path_fields(result, stream=False)
        path_scalars.update({
            "path": None, "mfe_candle": None, "mae_candle": None,
            "net_pnl_hold_pct": None,
        })
        try:
            closed_candle_ts = json_loads(closed_json).get("closed_candle_ts")
        except Exception:
            closed_candle_ts = None
        row: Dict[str, Any] = {
            "_stream_id": f"{pair}:{result['alert_key']}:{entry_ts}",
            "pair": str(pair),
            "alert_key": str(result["alert_key"]),
            "direction": str(result["direction"]),
            "entry_ts": entry_ts,
            "score": conf_score,
            "total": conf_total,
            "win": result["win"],
            "pct_move": result["pct_move"],
            "session": _get_session_from_ts(entry_ts) if entry_ts else "dead",
            "votes": result.get("conf_votes"),
            "context": row_context,
            # ── Final facts of an early close ──
            "tp_first": result.get("tp_first"),
            "outcome_reason": result.get("outcome_reason", "unknown"),
            "net_pnl_pct": result.get("net_pnl_pct", 0.0),
            "realized_cost_pct": result.get("realized_cost_pct", 0.0),
            "signal_price": result.get("signal_price"),
            "fill_price": result.get("fill_price"),
            "fees_paid_pct": result.get("fees_paid_pct"),
            "effective_score": result.get("effective_score"),
            "effective_required": result.get("effective_required"),
            "macro_multiplier": result.get("macro_multiplier"),
            "cluster_penalty": result.get("cluster_penalty"),
            "gate_passed": result.get("gate_passed"),
            # ── Needs the full path: left empty until the horizon row arrives ──
            "mae": None, "mfe": None,
            "close_win": None, "mfe_win": None, "mae_loss": None,
            "bonus_win": None, "rr_achieved": None, "win_weight": None,
            **path_scalars,
            "adx_val": result.get("adx_val"),
            "early_close": True,
            "path_complete": False,
            "closed_candle_ts": closed_candle_ts,
        }
        if final:
            # Trade is finished (stop hit, or target + bonus R:R reached): nothing
            # more will be learned from waiting, so this row is the last one.
            row["final"] = True
            row["bonus_win"] = result.get("bonus_win")
            row["rr_achieved"] = result.get("rr_achieved")
            row["win_weight"] = result.get("win_weight")
            # The path up to the hit candle is exactly what the outcome was graded on,
            # so these are the real values, not guesses. The full 12-candle path
            # (path / mfe_candle / mae_candle) stays empty: it does not exist.
            row["mae"] = result.get("mae")
            row["mfe"] = result.get("mfe")
            row["close_win"] = result.get("close_win", result.get("win"))
            row["mfe_win"] = result.get("mfe_win")
            row["mae_loss"] = result.get("mae_loss")
        if shadow:
            row["shadow"] = True
            row["adx_val"] = _ctx.get("adx_val")
            row["rejection_reason"] = _ctx.get("rejection_reason")
        return row

    @staticmethod
    def _bonus_hit_idx(closed: Dict[str, Any], data_15m: "PriceData", i15: int) -> Optional[int]:
        """Absolute candle index where a trade first reached the bonus R:R
        (OUTCOME_BONUS_RR) on or after its fill candle and inside the outcome
        horizon; None if it has not reached it yet."""
        try:
            entry_ts = int(closed["entry_ts"])
            entry_price = float(closed["entry_price"])
            is_buy = str(closed["direction"]).lower() in ("buy", "long")
            hits = np.flatnonzero(data_15m.ts == entry_ts)
            if hits.size == 0 or entry_price <= 0:
                return None
            entry_idx = int(hits[-1])
            fill_delay = max(0, int(getattr(cfg, "OUTCOME_FILL_DELAY_CANDLES", 1)))
            fill_idx = entry_idx + fill_delay
            if fill_delay > 0:
                if fill_idx > i15 or fill_idx >= len(data_15m.open):
                    return None
                anchor = float(data_15m.open[fill_idx])
                path_start = fill_idx
            else:
                anchor = float(closed.get("fill_price") or entry_price)
                path_start = entry_idx + 1
            last = min(i15, fill_idx + int(cfg.OUTCOME_LOOKAHEAD_CANDLES))
            if last < path_start:
                return None
            bonus = (cfg.OUTCOME_MAE_LOSS_PCT / 100.0) * cfg.OUTCOME_BONUS_RR
            if is_buy:
                mask = data_15m.high[path_start:last + 1] >= anchor * (1 + bonus)
            else:
                mask = data_15m.low[path_start:last + 1] <= anchor * (1 - bonus)
            if not bool(mask.any()):
                return None
            return path_start + int(np.argmax(mask))
        except Exception:
            return None

    def _early_finalize_plan(self, raw: Optional[str], data_15m: "PriceData", i15: int, data_5m: Optional["PriceData"] = None) -> Tuple[Optional[int], Optional[str], bool]:
        """Decide whether a pending trade is already finished.

        Returns (end_idx, closed_json, newly_closed):
          * stop / same-candle tie hit  -> finished at the hit candle.
          * target hit                  -> finished once the bonus R:R is reached;
                                           until then (end_idx None) it stays pending,
                                           already counted as a win, and is finished at
                                           the 12-candle horizon at the latest.
          * neither hit                 -> (None, None, False): waits for the horizon.
        newly_closed is True when this run is the first to see the hit."""
        if not raw:
            return None, None, False
        try:
            already = json_loads(raw).get("closed_ts") is not None
            closed_json = raw if already else self._early_close_payload(raw, data_15m, i15, data_5m)
            if closed_json is None:
                return None, None, False
            closed = json_loads(closed_json)
            hit_ts = closed.get("closed_candle_ts")
            if hit_ts is None:
                return None, None, False
            hits = np.flatnonzero(data_15m.ts == int(hit_ts))
            if hits.size == 0:
                return None, None, False
            hit_idx = int(hits[-1])
            reason = str(closed.get("closed_reason") or "")
            if reason in ("stop", "both"):
                return hit_idx, closed_json, not already
            if reason == "target":
                bonus_idx = self._bonus_hit_idx(closed, data_15m, i15)
                if bonus_idx is not None:
                    return max(hit_idx, bonus_idx), closed_json, not already
            return None, closed_json, not already

        except Exception:
            return None, None, False

    async def get_active_trade(self, pair: str, elliott: Optional[bool] = False) -> Optional[Dict[str, Any]]:
        """The open recorded trade for this pair, or None.

        `elliott=None` looks at every source. `elliott=True` looks only at Elliott
        rows. `elliott=False` (the default, used by every legacy caller) looks only
        at non-Elliott rows, EXCEPT that with ONE_TRADE_ACROSS_SOURCES on (default)
        it also means "every source": one recorded trade per pair, whoever opened it.

        Open = a pending-outcome row that exists and is not marked closed, or a trade
        this run has just recorded (the key pre-scan is taken once, at run start).
        Uses the run-level key pre-scan (no extra SCAN); costs one pipelined
        GET batch, and only when the pair has pending keys at all."""
        if elliott is False and getattr(cfg, "ONE_TRADE_ACROSS_SOURCES", True):
            elliott = None
        if self.degraded or not self._redis:
            return None
        best: Optional[Dict[str, Any]] = None
        try:
            keys = await self._fetch_pending_keys(
                pair, "_pending_outcome_keys_by_pair", RedisKeyPrefix.OUTCOME_PENDING,
                logger, "pending",
            )
            raws = await asyncio.wait_for(_rc(self._redis).mget(keys), timeout=2.0) if keys else []
            if raws is not None and len(raws) == len(keys):
                for k, raw in zip(keys, raws):
                    if not raw:
                        continue
                    d = json_loads(raw)
                    if d.get("closed_ts") is not None:
                        continue
                    ets = int(d["entry_ts"])
                    parts = str(k).split(":")
                    is_ew = is_elliott_key(parts[-2] if len(parts) >= 2 else "")
                    if elliott is not None and is_ew != elliott:
                        continue
                    if best is None or ets > best["entry_ts"]:
                        best = {"pair": pair, "alert_key": parts[-2] if len(parts) >= 2 else "",
                                "direction": str(d.get("direction", "")), "entry_ts": ets}
        except Exception as e:
            logger.warning(f"get_active_trade failed for {pair}: {e}")
            best = None
        # A trade written earlier in THIS run is open by definition (a Redis problem above
        # still leaves it valid).
        mine = self.__dict__.get("_recorded_this_run", {}).get(pair)
        if mine is not None and (elliott is None or bool(mine.get("elliott")) == elliott):
            if best is None or int(mine["entry_ts"]) >= int(best["entry_ts"]):
                best = {k: mine[k] for k in ("pair", "alert_key", "direction", "entry_ts")}
        return best

    async def open_recorded_directional(self, direction: str, exclude_pair: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
        """Open Recorded trades (every source except Elliott) pointing `direction`, keyed by pair.

        Open = a pending-outcome row that is not marked closed, a trade recorded earlier in this
        run, or a slot reserved earlier in this run (book_check_and_reserve). Uses the run-level
        key pre-scan, then ONE pipelined GET batch. Fails open: any Redis problem returns {}."""
        want = "buy" if str(direction).lower() in ("buy", "long") else "sell"
        out: Dict[str, Dict[str, Any]] = {}
        if self.degraded or not self._redis:
            return out
        try:
            prescan = getattr(self, "_pending_outcome_keys_by_pair", None)
            if prescan is None:
                prefix = RedisKeyPrefix.OUTCOME_PENDING
                prescan = {}
                async for _k in _rc(self._redis).scan_iter(match=f"{prefix}*", count=2000):
                    prescan.setdefault(str(_k)[len(prefix):].split(":")[0], []).append(_k)
            flat = [(p, k) for p, ks in prescan.items() if p != exclude_pair for k in ks]
            raws = await asyncio.wait_for(_rc(self._redis).mget([k for _, k in flat]), timeout=3.0) if flat else []
            if raws is not None and len(raws) == len(flat):
                for (p, k), raw in zip(flat, raws):
                    if not raw:
                        continue
                    d = json_loads(raw)
                    parts = str(k).split(":")
                    if d.get("closed_ts") is not None or is_elliott_key(parts[-2] if len(parts) >= 2 else ""):
                        continue
                    if ("buy" if str(d.get("direction", "")).lower() in ("buy", "long") else "sell") != want:
                        continue
                    ets = int(d["entry_ts"])
                    if p not in out or ets > out[p]["entry_ts"]:
                        out[p] = {"pair": p, "alert_key": parts[-2] if len(parts) >= 2 else "", "direction": want, "entry_ts": ets}
            for p, mine in self.__dict__.get("_recorded_this_run", {}).items():
                if p != exclude_pair and p not in out and not mine.get("elliott") \
                        and ("buy" if str(mine.get("direction", "")).lower() in ("buy", "long") else "sell") == want:
                    out[p] = {k: mine[k] for k in ("pair", "alert_key", "direction", "entry_ts")}
            for p, side in self.__dict__.get("_book_reserved", {}).items():
                if p != exclude_pair and p not in out and side == want:
                    out[p] = {"pair": p, "alert_key": "", "direction": want, "entry_ts": 0}
        except Exception as e:
            logger.warning(f"open_recorded_directional failed ({want}): {e}")
            return {}
        return out

    async def book_check_and_reserve(self, pair: str, direction: str) -> Tuple[bool, int, int]:
        """Directional book cap: (ok, open_same_direction_elsewhere, cap).

        ok=False when MAX_NET_DIRECTIONAL_POSITIONS other pairs already hold an open Recorded trade
        in this direction. ok=True reserves a slot for `pair` for the rest of this run (in memory),
        so concurrent pairs cannot both take the last one. Off switch, cap < 1 or any error = ok."""
        cap = int(getattr(cfg, "MAX_NET_DIRECTIONAL_POSITIONS", 0) or 0)
        if not getattr(cfg, "ENABLE_DIRECTIONAL_BOOK_CAP", False) or cap < 1:
            return True, 0, cap
        side = "buy" if str(direction).lower() in ("buy", "long") else "sell"
        try:
            lock = self.__dict__.setdefault("_book_lock", asyncio.Lock())
            async with lock:
                reserved = self.__dict__.setdefault("_book_reserved", {})
                if reserved.get(pair) == side:
                    return True, 0, cap
                n_open = len(await self.open_recorded_directional(side, exclude_pair=pair))
                if n_open >= cap:
                    return False, n_open, cap
                reserved[pair] = side
                return True, n_open, cap
        except Exception as e:
            logger.warning(f"[{pair}] book_check_and_reserve failed (fail open): {e}")
            return True, 0, cap

    def book_release(self, pair: str) -> None:
        """Give back the slot book_check_and_reserve() took for `pair` when its alert is not sent. No I/O."""
        self.__dict__.get("_book_reserved", {}).pop(pair, None)

    def note_recorded_this_run(self, pair: str, alert_key: str, direction: str, entry_ts: int) -> None:
        """Remember a Recorded trade written in this run (see get_active_trade). No I/O."""
        self.__dict__.setdefault("_recorded_this_run", {})[pair] = {
            "pair": pair, "alert_key": alert_key, "direction": str(direction),
            "entry_ts": int(entry_ts), "elliott": is_elliott_key(alert_key),
        }

    async def pair_record_state(self, pair: str, entry_ts: int, direction: str, book_cap: bool = False) -> Tuple[str, Optional[Dict[str, Any]]]:
        """The one-trade-per-pair verdict for a NEW alert on `pair`:
        ('COOLDOWN', {hit_ts, until_ts}) | ('IGNORED', open_trade) | ('RECORDED', None).
        Same order and meaning as the MACD path in alerts.py; used by the Elliott module.
        Fails open (a Redis problem means 'RECORDED')."""
        try:
            hit = await self.in_trade_cooldown(pair, entry_ts, direction=direction)
            if hit is not None:
                return "COOLDOWN", {
                    "hit_ts": hit,
                    "until_ts": hit + int(cfg.TRADE_CLOSE_COOLDOWN_CANDLES) * 900,
                }
            if cfg.ENABLE_SINGLE_ACTIVE_TRADE:
                active = await self.get_active_trade(pair, elliott=None)
                if active:
                    return "IGNORED", active
            if cfg.ENABLE_DAY_LIMITS:
                limited = await day_limits.record_status(self, pair, direction, entry_ts)
                if limited is not None:
                    return limited
            if book_cap:
                _ok, _n_open, _cap = await self.book_check_and_reserve(pair, direction)
                if not _ok:
                    return "IGNORED", {"pair": pair, "alert_key": "", "direction": direction,
                                       "entry_ts": int(entry_ts), "book_full": True,
                                       "open_n": _n_open, "cap": _cap}
        except Exception as e:
            logger.warning(f"pair_record_state failed for {pair}: {e}")
        return "RECORDED", None

    async def log_candidate_event(self, pair: str, alert_key: str, direction: str, entry_ts: int,
                                  reason: str, extra: Optional[Dict[str, Any]] = None) -> None:
        """Candidate-only row: a signal that was seen or sent but NOT recorded or shadowed
        (reason: ignored_open_trade, ignored_cooldown, skipped_active, ...). A capped
        list per pair; never an outcome row, so no report or Brain reader counts it.
        Never raises, never blocks."""
        cap = int(getattr(cfg, "CANDIDATE_LOG_MAX_PER_PAIR", 300))
        if cap <= 0:
            return
        stats_key = f"{RedisKeyPrefix.CANDIDATE_STATS}{time.strftime('%Y-%m-%d', time.gmtime())}"
        try:
            row_d = {
                "pair": pair, "alert_key": alert_key, "direction": direction,
                "entry_ts": int(entry_ts), "reason": reason, "logged_ts": int(time.time()),
                **(extra or {}),
            }
            row = json_dumps(row_d)
        except Exception as e:
            self.__dict__["_candidate_log_failed"] = self.__dict__.get("_candidate_log_failed", 0) + 1
            logger.warning(f"[{pair}] candidate event not logged ({reason}): {e}")
            return
        # File first, so the row survives a Redis outage or its 14-day expiry. Written even
        # while Redis is degraded. Readers drop repeats by `_cid`.
        file_failed = 0
        if getattr(cfg, "BRAIN_USE_FILE_STORAGE", False):
            try:
                from outcome_storage import append_candidate_batch
                _ok = await asyncio.to_thread(
                    append_candidate_batch,
                    [{"kind": "event", "_cid": f"{pair}|{alert_key}|{int(entry_ts)}|{reason}", **row_d}])
            except Exception:
                _ok = False
            if not _ok:
                file_failed = 1
                self.__dict__["_candidate_file_failed"] = self.__dict__.get("_candidate_file_failed", 0) + 1
        if self.degraded or not self._redis:
            self.__dict__["_candidate_log_skipped"] = self.__dict__.get("_candidate_log_skipped", 0) + 1
            return
        if getattr(cfg, "BRAIN_USE_FILE_STORAGE", False) and not file_failed:
            # The row is already safe in the candidates/<day>.jsonl archive, so the Redis copy
            # can wait for ONE write per pair at the end of the run (flush_candidate_events).
            self.__dict__.setdefault("_cand_buf", {}).setdefault(pair, []).append(row)
            return
        try:
            key = f"{RedisKeyPrefix.CANDIDATE_EVENTS}{pair}"
            async with _rc(self._redis).pipeline(transaction=False) as pipe:
                pipe.lpush(key, row)
                pipe.ltrim(key, 0, cap - 1)
                pipe.expire(key, 14 * 86400)
                pipe.hincrby(stats_key, "stored", 1)
                if file_failed:
                    pipe.hincrby(stats_key, "file_failed", 1)
                pipe.expire(stats_key, 9 * 86400)
                await asyncio.wait_for(_execute_pipeline(pipe), timeout=2.0)
        except Exception as e:
            self.__dict__["_candidate_log_failed"] = self.__dict__.get("_candidate_log_failed", 0) + 1
            logger.warning(f"[{pair}] candidate event not logged ({reason}): {e}")
            try:                                   # best effort: count the loss, if Redis answers at all
                async with _rc(self._redis).pipeline(transaction=False) as pipe:
                    pipe.hincrby(stats_key, "failed", 1)
                    pipe.expire(stats_key, 9 * 86400)
                    await asyncio.wait_for(_execute_pipeline(pipe), timeout=1.0)
            except Exception:
                pass
     
    async def flush_candidate_events(self) -> int:
        """Write the candidate rows buffered by log_candidate_event: per pair ONE LPUSH (all
        its rows, oldest first, so the newest row is still at the head), one LTRIM, one EXPIRE,
        and one HINCRBY for the day's counter. Same list, cap and TTLs as before; only the
        number of commands changes (5 per row -> 3 per pair + 2 per run). Safe to call many
        times: an empty buffer costs nothing. Rows are already in the file archive, so a
        failed flush only costs the Redis copy, and it is counted as 'failed'. Never raises."""
        buf = self.__dict__.get("_cand_buf")
        if not buf:
            return 0
        self.__dict__["_cand_buf"] = {}
        n_rows = sum(len(r) for r in buf.values())
        if self.degraded or not self._redis:
            self.__dict__["_candidate_log_skipped"] = self.__dict__.get("_candidate_log_skipped", 0) + n_rows
            return 0
        cap = max(1, int(getattr(cfg, "CANDIDATE_LOG_MAX_PER_PAIR", 300)))
        stats_key = f"{RedisKeyPrefix.CANDIDATE_STATS}{time.strftime('%Y-%m-%d', time.gmtime())}"
        try:
            async with _rc(self._redis).pipeline(transaction=False) as pipe:
                for pair, rows in buf.items():
                    key = f"{RedisKeyPrefix.CANDIDATE_EVENTS}{pair}"
                    pipe.lpush(key, *rows)
                    pipe.ltrim(key, 0, cap - 1)
                    pipe.expire(key, 14 * 86400)
                pipe.hincrby(stats_key, "stored", n_rows)
                pipe.expire(stats_key, 9 * 86400)
                await asyncio.wait_for(_execute_pipeline(pipe), timeout=5.0)
            return n_rows
        except Exception as e:
            self.__dict__["_candidate_log_failed"] = self.__dict__.get("_candidate_log_failed", 0) + n_rows
            logger.warning(f"candidate events not written to Redis ({n_rows} row(s), kept in the file archive): {e}")
            try:                                   # best effort: count the loss, if Redis answers at all
                async with _rc(self._redis).pipeline(transaction=False) as pipe:
                    pipe.hincrby(stats_key, "failed", n_rows)
                    pipe.expire(stats_key, 9 * 86400)
                    await asyncio.wait_for(_execute_pipeline(pipe), timeout=1.0)
            except Exception:
                pass
            return 0

    async def resolve_candidate_outcomes(self, pair: str, data_15m: "PriceData", i15: int,
                                         logger_pair: logging.Logger, data_5m: Optional["PriceData"] = None) -> None:
        """Grade this pair's candidate-only rows (alerts sent or seen but not recorded or
        shadowed) that carry an entry price, once their horizon has passed. Same grader and
        same stop / target / horizon / cost rules as a Recorded trade, but the result goes
        ONLY to the hash candidate_resolved:<pair>: never to the outcome streams, the file
        archive, the outcome totals or any win-rate statistic. A signal that did not become a
        trade therefore cannot leak into the numbers the gates and models learn from.
        Rows without an entry price (WATCH messages) are not gradable and are skipped.
        Never raises."""
        if (
            self.degraded or not self._redis
            or not getattr(cfg, "ENABLE_BRAIN", False)
            or not getattr(cfg, "CANDIDATE_RESOLVE_OUTCOMES", True)
            or int(getattr(cfg, "CANDIDATE_LOG_MAX_PER_PAIR", 300)) <= 0
        ):
            return
        list_key = f"{RedisKeyPrefix.CANDIDATE_EVENTS}{pair}"
        done_key = f"{RedisKeyPrefix.CANDIDATE_RESOLVED}{pair}"
        keep_sec = 30 * 86400
        try:
            async with _rc(self._redis).pipeline(transaction=False) as pipe:
                pipe.lrange(list_key, 0, -1)
                pipe.hkeys(done_key)
                raw_rows, done_ids = await asyncio.wait_for(_execute_pipeline(pipe), timeout=2.0)
            if not raw_rows:
                return
            done = {x.decode() if isinstance(x, bytes) else str(x) for x in (done_ids or [])}
            now = int(time.time())

            def _id_ts(rid: str) -> int:
                try:
                    return int(rid.rsplit("|", 1)[1])
                except Exception:
                    return 0

            stale = [rid for rid in done if _id_ts(rid) < now - keep_sec]
            seen = set(done)
            graded: List[Tuple[str, str]] = []
            for raw in raw_rows:
                if len(graded) >= 50:
                    break
                try:
                    d = json_loads(raw)
                    px = d.get("entry_price")
                    if not isinstance(px, (int, float)) or px <= 0:
                        continue
                    ak, et = str(d["alert_key"]), int(d["entry_ts"])
                    rid = f"{ak}|{et}"
                    if rid in seen:
                        continue
                    payload = json_dumps({
                        "direction": d["direction"], "entry_ts": et, "entry_price": float(px),
                        "confluence_score": d.get("score"), "confluence_total": d.get("total"),
                        "context": {},
                    })
                    result, _skip = self._parse_pending_outcome_row(
                        f"candidate_pending:{pair}:{ak}:{et}", payload, data_15m, i15, data_5m=data_5m)
                    if result is None:
                        continue              # not_ready yet, or the candle is outside the fetched window
                    seen.add(rid)
                    graded.append((rid, json_dumps({
                        "pair": pair, "alert_key": ak, "direction": result["direction"], "entry_ts": et,
                        "reason": d.get("reason"), "win": bool(result["win"]),
                        "pct_move": round(float(result["pct_move"]), 4),
                        "net_pnl_pct": result.get("net_pnl_pct"),
                        "realized_cost_pct": result.get("realized_cost_pct"),
                        "outcome_reason": result.get("outcome_reason"), "tp_first": result.get("tp_first"),
                        "mae": result.get("mae"), "mfe": result.get("mfe"),
                        "score": d.get("score"), "total": d.get("total"),
                        "votes_on": d.get("votes_on"), "snap": d.get("snap"), "resolved_ts": now,
                    })))
                except Exception as e:
                    logger_pair.debug(f"[{pair}] candidate row not graded: {e}")
            if not graded and not stale:
                return
            # Archive BEFORE the Redis write: a graded row is also kept in
            # candidates/<day>.jsonl, so it survives the 30-day expiry and a failed push
            # is recovered from the artifact. Readers drop repeats by `_cid`. A failed
            # file write is counted, not retried: the Redis result still feeds the report.
            file_failed = 0
            if graded and getattr(cfg, "BRAIN_USE_FILE_STORAGE", False):
                try:
                    from outcome_storage import append_candidate_batch
                    _file_rows = [{"kind": "resolved", "_cid": f"{pair}|{rid}", **json_loads(blob)}
                                  for rid, blob in graded]
                    if not await asyncio.to_thread(append_candidate_batch, _file_rows):
                        file_failed = len(graded)
                except Exception as e:
                    file_failed = len(graded)
                    logger_pair.warning(f"[{pair}] candidate archive not written: {e}")
                if file_failed:
                    self.__dict__["_candidate_file_failed"] = (
                        self.__dict__.get("_candidate_file_failed", 0) + file_failed)
            async with _rc(self._redis).pipeline(transaction=False) as pipe:
                for rid, blob in graded:
                    pipe.hset(done_key, rid, blob)
                if stale:
                    pipe.hdel(done_key, *stale)
                pipe.expire(done_key, keep_sec)
                if graded:
                    _sk = f"{RedisKeyPrefix.CANDIDATE_STATS}{time.strftime('%Y-%m-%d', time.gmtime())}"
                    pipe.hincrby(_sk, "graded", len(graded))
                    if file_failed:
                        pipe.hincrby(_sk, "file_failed", file_failed)
                    pipe.expire(_sk, 9 * 86400)
                await asyncio.wait_for(_execute_pipeline(pipe), timeout=2.0)
            if graded:
                logger_pair.info(f"[{pair}] Candidate outcomes graded: {len(graded)}")
        except Exception as e:
            logger_pair.debug(f"[{pair}] candidate outcome resolution skipped: {e}")

    async def load_candidate_resolved(self, limit: int = 5000) -> Optional[List[Dict[str, Any]]]:
        """Graded candidate rows across all pairs, newest first. None means the read failed
        (a caller must not read that as 'no data')."""
        if self.degraded or not self._redis:
            return None
        try:
            keys = [k async for k in _rc(self._redis).scan_iter(
                match=f"{RedisKeyPrefix.CANDIDATE_RESOLVED}*", count=500)]
            rows: List[Dict[str, Any]] = []
            if keys:
                async with _rc(self._redis).pipeline(transaction=False) as pipe:
                    for k in keys:
                        pipe.hgetall(k)
                    hashes = await asyncio.wait_for(_execute_pipeline(pipe), timeout=10.0)
                for h in hashes:
                    for blob in (h or {}).values():
                        try:
                            rows.append(json_loads(blob))
                        except Exception:
                            continue
            rows.sort(key=lambda r: int(r.get("entry_ts") or 0), reverse=True)
            return rows[: max(1, int(limit))]
        except Exception as e:
            logger.warning(f"Candidate outcome load failed: {e}")
            return None

    async def candidate_ledger_health(self, days: int = 7) -> Optional[Dict[str, Any]]:
        """Is the skipped-signal record complete? Counters of the last `days` UTC days
        (rows stored / lost / graded / not archived to file) plus the backlog now: rows that
        carry a price and are not graded yet, split into waiting (horizon not reached) and
        overdue (horizon passed, still ungraded: the candle left the fetched window or the
        grader skipped it). None means the read failed. Read-only; never raises."""
        if self.degraded or not self._redis:
            return None
        try:
            now = int(time.time())
            r = _rc(self._redis)
            day_keys = [f"{RedisKeyPrefix.CANDIDATE_STATS}{time.strftime('%Y-%m-%d', time.gmtime(now - i * 86400))}"
                        for i in range(max(1, int(days)))]
            ev_keys = sorted([k.decode() if isinstance(k, bytes) else str(k) async for k in r.scan_iter(
                match=f"{RedisKeyPrefix.CANDIDATE_EVENTS}*", count=500)])
            async with r.pipeline(transaction=False) as pipe:
                for k in day_keys:
                    pipe.hgetall(k)
                for k in ev_keys:
                    pipe.lrange(k, 0, -1)
                    pipe.hkeys(f"{RedisKeyPrefix.CANDIDATE_RESOLVED}{k[len(RedisKeyPrefix.CANDIDATE_EVENTS):]}")
                res = await asyncio.wait_for(_execute_pipeline(pipe), timeout=10.0)
            tot = {"stored": 0, "failed": 0, "file_failed": 0, "graded": 0}
            for h in res[:len(day_keys)]:
                for f, v in (h or {}).items():
                    name = f.decode() if isinstance(f, bytes) else str(f)
                    if name in tot:
                        tot[name] += int(v)
            horizon = (int(getattr(cfg, "OUTCOME_LOOKAHEAD_CANDLES", 12)) + 1) * 900
            cap = int(getattr(cfg, "CANDIDATE_LOG_MAX_PER_PAIR", 300))
            events = gradable = waiting = overdue = at_cap = 0
            oldest_overdue = 0
            for i in range(len(ev_keys)):
                rows, done_ids = res[len(day_keys) + 2 * i], res[len(day_keys) + 2 * i + 1]
                done = {x.decode() if isinstance(x, bytes) else str(x) for x in (done_ids or [])}
                events += len(rows or [])
                if cap > 0 and len(rows or []) >= cap:
                    at_cap += 1
                for raw in rows or []:
                    try:
                        d = json_loads(raw)
                        px = d.get("entry_price")
                        if not isinstance(px, (int, float)) or px <= 0:
                            continue
                        gradable += 1
                        et = int(d["entry_ts"])
                        if f"{d['alert_key']}|{et}" in done:
                            continue
                        if now - et < horizon:
                            waiting += 1
                        else:
                            overdue += 1
                            oldest_overdue = max(oldest_overdue, now - et)
                    except Exception:
                        continue
            return {
                "window_days": int(days), "attempted": tot["stored"] + tot["failed"], **tot,
                "events_now": events, "gradable_now": gradable, "waiting": waiting,
                "overdue": overdue, "oldest_overdue_h": round(oldest_overdue / 3600.0, 1),
                "pairs_at_cap": at_cap, "pairs": len(ev_keys), "cap": cap,
            }
        except Exception as e:
            logger.warning(f"Candidate ledger health read failed: {e}")
            return None

    async def mark_shadow_overlap(self, pair: str, entry_ts: int) -> None:
        """A Recorded trade has just opened. If a Shadowed trade from an EARLIER candle is
        still open on the pair, flag that shadow row `overlapped_by_recorded` so reports
        can see the two counted the same market move. Never blocks the recording; never raises."""
        try:
            sh = await self.get_active_shadow_trade(pair, elliott=None)
            if not sh or int(sh["entry_ts"]) >= int(entry_ts):
                return
            key = f"{RedisKeyPrefix.SHADOW_PENDING}{pair}:{sh['alert_key']}:{sh['entry_ts']}"
            raw = await asyncio.wait_for(_rc(self._redis).get(key), timeout=2.0)
            if not raw:
                return
            d = json_loads(raw)
            ctx = d.get("context") if isinstance(d.get("context"), dict) else {}
            if ctx.get("overlapped_by_recorded"):
                return
            ctx["overlapped_by_recorded"] = True
            ctx["overlapped_by_recorded_ts"] = int(entry_ts)
            d["context"] = ctx
            await asyncio.wait_for(
                _rc(self._redis).set(key, json_dumps(d), xx=True, keepttl=True), timeout=2.0)
        except Exception as e:
            logger.debug(f"[{pair}] shadow overlap flag failed (non-fatal): {e}")

    async def get_active_shadow_trade(self, pair: str, elliott: Optional[bool] = False) -> Optional[Dict[str, Any]]:
        """The open shadow trade for this pair, or None. Same meaning of 'open' as
        get_active_trade (pending row exists and is not marked closed), read from
        the shadow pending keys. Fails open: a Redis problem means 'none open'."""
        if self.degraded or not self._redis:
            return None
        try:
            keys = await self._fetch_pending_keys(
                pair, "_shadow_pending_outcome_keys_by_pair", RedisKeyPrefix.SHADOW_PENDING,
                logger, "shadow",
            )
            if not keys:
                return None
            raws = await asyncio.wait_for(_rc(self._redis).mget(keys), timeout=2.0)
            if raws is None or len(raws) != len(keys):
                return None
            best: Optional[Dict[str, Any]] = None
            for k, raw in zip(keys, raws):
                if not raw:
                    continue
                d = json_loads(raw)
                if d.get("closed_ts") is not None:
                    continue
                ets = int(d["entry_ts"])
                parts = str(k).split(":")
                if elliott is not None and is_elliott_key(parts[-2] if len(parts) >= 2 else "") != elliott:
                    continue
                if elliott is False and is_retired_key(parts[-2] if len(parts) >= 2 else ""):
                    continue                           # leftover rows never block a MACD shadow
                if best is None or ets > best["entry_ts"]:
                    best = {"pair": pair, "alert_key": parts[-2] if len(parts) >= 2 else "",
                            "direction": str(d.get("direction", "")), "entry_ts": ets}
            return best
        except Exception as e:
            logger.warning(f"get_active_shadow_trade failed for {pair}: {e}")
            return None

    async def get_all_open_recorded_trades(self) -> List[Dict[str, Any]]:
        """Return all open recorded trades across all pairs.
        Filters out trades that have already hit target or stop loss (closed_ts is set).
        Returns a list of dicts with keys: pair, alert_key, direction, entry_ts, entry_price, confluence_score, confluence_total.
        """
        if self.degraded or not self._redis:
            return []
        trades = []
        try:
            # Reuse the run-level pending-key pre-scan (one count=2000 walk already
            # done in process_pairs_with_workers). A second SCAN here at count=100
            # costs many extra round trips for keys we already hold.
            prescan = self.__dict__.get("_pending_outcome_keys_by_pair")
            if prescan is not None:
                keys_to_fetch = [k for keys in prescan.values() for k in keys]
            else:
                keys_to_fetch = [
                    k async for k in _rc(self._redis).scan_iter(
                        match=f"{RedisKeyPrefix.OUTCOME_PENDING}*", count=2000)
                ]
            if not keys_to_fetch:
                return []
            # Rows the resolver already read this run: don't MGET them again.
            seen = self.__dict__.get("_pending_rows_seen", {})
            missing = [k for k in keys_to_fetch if k not in seen]
            fetched = (
                await asyncio.wait_for(_rc(self._redis).mget(missing), timeout=2.0)
                if missing else []
            )
            row_map = dict(zip(missing, fetched))
            row_map.update({k: seen[k] for k in keys_to_fetch if k in seen})
            raws = [row_map.get(k) for k in keys_to_fetch]  
            for k, raw in zip(keys_to_fetch, raws):
                if not raw:
                    continue
                d = json_loads(raw)
                
                # Filter out trades that have already hit target or stop loss
                if d.get("closed_ts") is not None:
                    continue
                
                # Parse key: outcome:pending:PAIR:ALERT_KEY:ENTRY_TS
                # Use rsplit to safely handle pair names that might contain colons
                parts = str(k).rsplit(":", 2)
                if len(parts) == 3:
                    prefix_and_pair = parts[0]
                    alert_key = parts[1]
                    try:
                        entry_ts = int(parts[2])
                    except ValueError:
                        continue
                        
                    if prefix_and_pair.startswith(f"{RedisKeyPrefix.OUTCOME_PENDING}"):
                        pair = prefix_and_pair[len(RedisKeyPrefix.OUTCOME_PENDING):]
                    else:
                        continue
                else:
                    continue
                    
                trades.append({
                    "pair": pair,
                    "alert_key": alert_key,
                    "direction": str(d.get("direction", "")).lower(),
                    "entry_ts": entry_ts,
                    "entry_price": float(d.get("entry_price", 0.0)) if d.get("entry_price") else 0.0,
                    "confluence_score": float(d.get("confluence_score", 0.0)) if d.get("confluence_score") else 0.0,
                    "confluence_total": float(d.get("confluence_total", 0.0)) if d.get("confluence_total") else 0.0,
                })
                
        except Exception as e:
            logger.warning(f"get_all_open_recorded_trades failed: {e}")
            
        return trades

    @staticmethod
    def _cooldown_key(pair: str, source: str = "Recorded") -> str:
        """Recorded and Shadowed trades keep separate cooldowns, so a shadow
        (never-traded) target hit cannot put the live pair into cooldown.
        The Recorded key is unchanged from before."""
        if source == "Shadowed":
            return f"{RedisKeyPrefix.TRADE_COOLDOWN}shadow:{pair}"
        return f"{RedisKeyPrefix.TRADE_COOLDOWN}{pair}"

    async def in_trade_cooldown(self, pair: str, entry_ts: int, source: str = "Recorded", direction: Optional[str] = None) -> Optional[int]:
        """Return the closing candle ts when `entry_ts` is inside the pair's
        re-entry cooldown for `source` ('Recorded' or 'Shadowed'), else None.
        The cooldown only applies to a new signal in the SAME direction as the
        trade that closed; an opposite-direction signal is never held back.
        `direction=None` (unknown) keeps the old behaviour: any direction is held.
        Fails open (Redis problem = no cooldown)."""
        n = int(getattr(cfg, "TRADE_CLOSE_COOLDOWN_CANDLES", 0))
        if (
            n <= 0
            or not getattr(cfg, "ENABLE_TRADE_CLOSE_NOTICE", True)
            or self.degraded
            or not self._redis
        ):
            return None
        try:
            raw = await asyncio.wait_for(
                _rc(self._redis).get(self._cooldown_key(pair, source)),
                timeout=2.0,
            )
            if raw is None:
                return None
            if isinstance(raw, bytes):
                raw = raw.decode()
            ts_part, _, dir_part = str(raw).partition(":")
            hit_ts = int(ts_part)
        except Exception:
            return None
        if direction is not None and dir_part:
            want = "buy" if str(direction).lower() in ("buy", "long") else "sell"
            if want != dir_part:
                return None  # opposite direction: cooldown does not apply
        return hit_ts if int(entry_ts) <= hit_ts + n * 900 else None

    async def _start_trade_cooldown(self, pair: str, hit_ts: int, logger_pair: logging.Logger, source: str = "Recorded", direction: str = "") -> None:
        if self.degraded or not self._redis:
            return
        key = self._cooldown_key(pair, source)
        ttl = int((int(cfg.TRADE_CLOSE_COOLDOWN_CANDLES) + 4) * 900)
        try:
            raw = await asyncio.wait_for(_rc(self._redis).get(key), timeout=2.0)
            if raw is not None:
                if isinstance(raw, bytes):
                    raw = raw.decode()
                if int(str(raw).partition(":")[0]) >= int(hit_ts):
                    return  # never move the cooldown backwards
            value = f"{int(hit_ts)}:{direction}" if direction else str(int(hit_ts))
            await asyncio.wait_for(
                _rc(self._redis).set(key, value, ex=ttl), timeout=2.0
            )
        except Exception as e:
            logger_pair.warning(f"[{pair}] Could not start trade cooldown: {e}")

    @staticmethod
    def _horizon_close_event(raw: Optional[str], result: Dict[str, Any], fin_json: Optional[str],
                             fin_new: bool, early_final: bool) -> Optional[Dict[str, Any]]:
        """Close event for a trade that reaches its horizon resolution without a
        stop/target notice of its own. None when nothing new must be announced:
        already finished early (announced then), or its target was announced on an
        earlier run (closed_ts already stored in the pending row)."""
        if early_final or not raw or not getattr(cfg, "ENABLE_HORIZON_CLOSE_NOTICE", True):
            return None
        try:
            if fin_new and fin_json:
                # Target first seen on the very run that also reached the horizon.
                return json_loads(fin_json)
            data = json_loads(raw)
            if data.get("closed_ts") is not None:
                return None
            is_buy = str(data.get("direction", "")).lower() in ("buy", "long")
            move = float(result["pct_move"])
            fill_delay = max(0, int(getattr(cfg, "OUTCOME_FILL_DELAY_CANDLES", 1)))
            data["closed_reason"] = "horizon"
            data["closed_candle_ts"] = int(data["entry_ts"]) + (fill_delay + int(cfg.OUTCOME_LOOKAHEAD_CANDLES)) * 900
            data["horizon_pct"] = move if is_buy else -move
            data["horizon_win"] = bool(result.get("win"))
            return data
        except Exception:
            return None

    async def _publish_close_events(self, pair: str, rows: List[Dict[str, Any]], source: str, logger_pair: logging.Logger) -> None:
        """Queue 'Target Done / Stop Hit' notices for this run's Telegram update and
        start the re-entry cooldown. Call only AFTER the closed_ts write succeeded,
        so each trade is announced once. `source` is 'Recorded' or 'Shadowed'."""
        if source == "Recorded":
            await day_limits.record_close(self, pair, rows)
        if not getattr(cfg, "ENABLE_TRADE_CLOSE_NOTICE", True):
            return
        cooldown_hit_ts: Optional[int] = None
        cooldown_dir = ""
        for d in rows:
            raw_entry = d.get("entry_ts")
            if raw_entry is None:
                continue
            try:
                entry_ts = int(raw_entry)
            except (TypeError, ValueError):
                continue
            direction = "buy" if str(d.get("direction", "")).lower() in ("buy", "long") else "sell"
            ident = (pair, source, direction, entry_ts)

            if ident in self._close_event_ids:
                continue
            self._close_event_ids.add(ident)
            _ctx = d.get("context")
            is_ew = isinstance(_ctx, dict) and bool(_ctx.get("elliott_wave_family"))
            reason = str(d.get("closed_reason") or "")
            hit_ts = d.get("closed_candle_ts")
            logger_pair.info(
                f"[{pair}] {source} trade closed | {reason or 'closed'} | {direction} | "
                f"entry_ts={entry_ts} | hit_ts={hit_ts}"
            )
            # Shadowed outcomes are still tracked and reported by the Brain; they are
            # only left out of the Telegram "Trade updates" message unless
            # TRADE_CLOSE_NOTICE_SHADOW is switched on.
            if source != "Shadowed" or getattr(cfg, "TRADE_CLOSE_NOTICE_SHADOW", False):
                self.trade_close_events.append({
                    "pair": pair,
                    "source": source,
                    "direction": direction,
                    "entry_ts": entry_ts,
                    "reason": reason,
                    "hit_ts": int(hit_ts) if hit_ts is not None else None,
                    "pct": d.get("horizon_pct"),
                    "win": d.get("horizon_win"),
                    "elliott": is_ew,
                })
            # With ONE_TRADE_ACROSS_SOURCES (default) an Elliott close starts the same
            # re-entry cooldown as a MACD close; off = the old isolation.
            starts_cooldown = (not is_ew or getattr(cfg, "ONE_TRADE_ACROSS_SOURCES", True)) and (reason == "target" or (
                reason in ("stop", "both")
                and getattr(cfg, "TRADE_CLOSE_COOLDOWN_ON_STOP", False)
            ))
            if starts_cooldown and hit_ts is not None and int(hit_ts) >= (cooldown_hit_ts or 0):
                cooldown_hit_ts = int(hit_ts)
                cooldown_dir = direction

        # Only real (Recorded) trades start the live cooldown; a shadow target hit
        # never does, and shadow entries are no longer skipped during a cooldown.
        if (
            source == "Recorded"
            and cooldown_hit_ts is not None
            and int(getattr(cfg, "TRADE_CLOSE_COOLDOWN_CANDLES", 0)) > 0
        ):
            await self._start_trade_cooldown(pair, cooldown_hit_ts, logger_pair, source, cooldown_dir)

    @staticmethod
    def _cokey_credit_keys(primary: str, direction: Any, context: Optional[Dict[str, Any]]) -> List[str]:
        """Alert keys that fired on the same candle, in the same direction, as the
        recorded trade `primary`. Their entry, stop and target are the same, so the
        trade's result is also theirs. Opposite-direction keys and Elliott keys are
        never credited. Order is kept; duplicates and unknown keys are dropped."""
        if not isinstance(context, dict):
            return []
        want = str(direction).lower()
        out: List[str] = []
        for ck in context.get("co_fired_keys") or []:
            ck = str(ck)
            if ck == primary or ck in out or is_elliott_key(ck):
                continue
            if direction_of(ck) != want:
                continue
            out.append(ck)
        return out

    async def resolve_pending_outcomes(self, pair: str, data_15m: "PriceData", i15: int, logger_pair: logging.Logger, data_5m: Optional["PriceData"] = None) -> None:
        if self.degraded or not cfg.ENABLE_WIN_RATE_FILTER or not self._redis:
            return

        keys = await self._fetch_pending_keys(
            pair, "_pending_outcome_keys_by_pair", RedisKeyPrefix.OUTCOME_PENDING,
            logger_pair, "pending",
        )
        if not keys:
            return
        try:
            raw_values = cast(List[Optional[str]], await asyncio.wait_for(_rc(self._redis).mget(keys), timeout=2.0))
        except Exception as e:
            logger_pair.warning(f"Failed to batch-fetch pending outcomes for {pair}: {e}")
            return

        resolved_count = 0
        not_ready_count = 0
        ts_mismatch_count = 0
        missing_score_count = 0
        bad_payload_count = 0

        stats_ttl = cfg.stats_ttl_seconds()
        resolved_for_file: List[Dict[str, Any]] = []
        early_for_file: List[Dict[str, Any]] = []
        close_events: List[Dict[str, Any]] = []
        # key -> row as it stands AFTER this resolver (None = deleted). Merged into
        # the run-level cache only if the write pipeline commits, so the totals
        # step can skip re-MGETting rows we already hold.
        row_updates: Dict[str, Optional[str]] = {k: r for k, r in zip(keys, raw_values)}
        try:
            async with self._redis.pipeline() as write_pipe:
                pending_writes = 0

                for key, raw in zip(keys, raw_values):
                    try:
                        _fin_idx, _fin_json, _fin_new = self._early_finalize_plan(raw, data_15m, i15, data_5m)
                        _early_final = _fin_idx is not None
                        result, skip_reason = self._parse_pending_outcome_row(
                            key, raw, data_15m, i15, end_idx=_fin_idx, data_5m=data_5m,
                        )
                        if skip_reason == "raced":
                            continue
                        if skip_reason == "bad_entry_price":
                            logger_pair.debug(f"Invalid entry_price for pending outcome {key}; skipping")
                            bad_payload_count += 1
                            continue
                        if skip_reason == "bad_direction":
                            logger_pair.debug(f"Unknown direction for pending outcome {key}; skipping")
                            bad_payload_count += 1
                            continue
                        if skip_reason == "ts_mismatch":
                            ts_mismatch_count += 1
                            if cfg.DEBUG_MODE:
                                logger_pair.debug(
                                    f"[{pair}] Outcome entry_ts not found | "
                                    f"first_ts={data_15m.ts[0] if len(data_15m.ts) else None} | "
                                    f"last_ts={data_15m.ts[-1] if len(data_15m.ts) else None}"
                                )
                            continue

                        if skip_reason == "not_ready":
                            not_ready_count += 1
                            if (cfg.ENABLE_SINGLE_ACTIVE_TRADE or cfg.ENABLE_TRADE_CLOSE_NOTICE) and raw:
                                # Stop or target already hit: the trade is over for the
                                # one-active-trade rule. The row stays until its normal
                                # horizon resolution, so the Brain statistics are unchanged.
                                _closed = _fin_json if _fin_new else None

                                if _closed is not None:
                                    write_pipe.set(key, _closed, xx=True, keepttl=True)
                                    row_updates[key] = _closed
                                    pending_writes += 1

                                    if getattr(cfg, "BRAIN_USE_FILE_STORAGE", False):
                                        _er = self._early_close_result(key, _closed, data_15m, i15, data_5m)
                                        _erow = (
                                            self._early_archive_row(pair, _er, _closed, False)
                                            if _er else None
                                        )
                                        if _erow is not None:
                                            early_for_file.append(_erow)
                                    try:
                                        _d = json_loads(_closed)
                                        close_events.append(_d)
                                        logger_pair.info(
                                            f"[{pair}] Early-close for one-active-trade | "
                                            f"key={key} | "
                                            f"reason={_d.get('closed_reason')} | "
                                            f"entry_ts={_d.get('entry_ts')} | "
                                            f"closed_ts={_d.get('closed_ts')}"
                                        )
                                    except Exception:
                                        pass
                            continue
                        if result is None:
                            continue

                        if _early_final and _fin_new and _fin_json:
                            try:
                                close_events.append(json_loads(_fin_json))
                            except Exception:
                                pass
                        _hev = self._horizon_close_event(raw, result, _fin_json, _fin_new, _early_final)
                        if _hev is not None:
                            close_events.append(_hev)
                        alert_key = result["alert_key"]
                        direction = result["direction"]
                        entry_ts = result["entry_ts"]
                        pct_move = result["pct_move"]
                        win = result["win"]
                        mae = result["mae"]
                        mfe = result["mfe"]
                        conf_score = result["conf_score"]
                        conf_total = result["conf_total"]
                        conf_votes = result["conf_votes"]
                        adx_val = result["adx_val"]
                        row_context = result.get("context")
                        signal_price = result.get("signal_price")
                        fill_price = result.get("fill_price")
                        fees_paid_pct = result.get("fees_paid_pct")
                        stats_key = f"{RedisKeyPrefix.ALERT_STATS}{pair}:{alert_key}"
                        write_pipe.hincrby(stats_key, "wins" if win else "losses", 1)
                        if result.get("outcome_class") == "timeout":
                            write_pipe.hincrby(stats_key, "timeout_wins" if win else "timeouts", 1)
                        write_pipe.expire(stats_key, stats_ttl)
                        self._cohort_pool_write(write_pipe, pair, str(alert_key), bool(win), entry_ts)
                        if getattr(cfg, "ENABLE_COKEY_STATS_CREDIT", False) and not is_elliott_key(str(alert_key)):
                            # Same candle + same direction = same entry, stop and target = same
                            # result. Credited to a separate hash (see RedisKeyPrefix.ALERT_STATS_CO).
                            for _ck in self._cokey_credit_keys(str(alert_key), direction, row_context):
                                _co_stats = f"{RedisKeyPrefix.ALERT_STATS_CO}{pair}:{_ck}"
                                write_pipe.hincrby(_co_stats, "wins" if win else "losses", 1)
                                write_pipe.expire(_co_stats, stats_ttl)
                        # Elliott rows keep their own running totals so the
                        # legacy Recorded / Shadowed win rates stay pure MACD.
                        totals_key = f"{RedisKeyPrefix.OUTCOME_TOTALS}{_totals_bucket(alert_key, 'Recorded')}"
                        write_pipe.hincrby(totals_key, "wins" if win else "losses", 1)
                        if result.get("outcome_class") == "timeout":
                            write_pipe.hincrby(totals_key, "timeout_wins" if win else "timeouts", 1)
                        write_pipe.expire(totals_key, stats_ttl)
                        session = _get_session_from_ts(entry_ts) if entry_ts else "dead"
                        session_stats_key = f"{stats_key}:{session}"
                        write_pipe.hincrby(session_stats_key, "wins" if win else "losses", 1)
                        write_pipe.expire(session_stats_key, stats_ttl)
                        stream_fields: Optional[Dict[StreamField, StreamField]] = None
                        if conf_score is not None and conf_total is not None:
                            stream_fields = {
                                "pair": str(pair),
                                "alert_key": str(alert_key),
                                "direction": str(direction),
                                "score": str(conf_score),
                                "total": str(conf_total),
                                "pct_move": f"{pct_move:.4f}",
                                "win": "1" if win else "0",
                                "entry_ts": str(entry_ts),
                                "session": session,
                                "mae": f"{mae:.5f}" if mae is not None else "",
                                "mfe": f"{mfe:.5f}" if mfe is not None else "",
                                "close_win": "1" if result.get("close_win", win) else "0",
                                "mfe_win": "1" if result.get("mfe_win", False) else "0",
                                "mae_loss": "1" if result.get("mae_loss", False) else "0",
                                "tp_first": (
                                    "1" if result.get("tp_first") is True
                                    else "0" if result.get("tp_first") is False
                                    else ""
                                ),
                                "outcome_reason": result.get("outcome_reason", "unknown"),
                                # ── R:R and Bonus fields ──
                                "bonus_win": "1" if result.get("bonus_win", False) else "0",
                                "rr_achieved": f"{result.get('rr_achieved', 0):.2f}",
                                "win_weight": f"{result.get('win_weight', 1.0):.2f}",
                                "signal_price": f"{signal_price:.8f}" if signal_price is not None else "",
                                "fill_price": f"{fill_price:.8f}" if fill_price is not None else "",
                                "fees_paid_pct": f"{fees_paid_pct:.6f}" if fees_paid_pct is not None else "",
                                "net_pnl_pct": f"{result.get('net_pnl_pct', 0.0):.6f}",
                                "realized_cost_pct": f"{result.get('realized_cost_pct', 0.0):.6f}",
                                **outcome_path_stream_fields(result),
                                "votes": json_dumps(conf_votes) if conf_votes is not None else "",
                                "adx_val": str(adx_val) if adx_val is not None else "",
                                "context": json_dumps(row_context) if row_context is not None else "",
                            }
                        else:
                            missing_score_count += 1
                            logger_pair.debug(
                                f"[{pair}] Outcome for {alert_key} has no confluence score/total; "
                                f"stats updated but stream entry skipped"
                            )
                        if stream_fields is not None and (
                            not getattr(cfg, "BRAIN_USE_FILE_STORAGE", False)
                            or getattr(cfg, "ENABLE_OUTCOME_STREAM_TAIL", True)
                        ):
                            write_pipe.xadd(
                                RedisKeyPrefix.OUTCOME_LOG_STREAM,
                                cast(Any, stream_fields),
                                maxlen=int(getattr(cfg, "OUTCOME_STREAM_MAXLEN", 1000)),
                                approximate=True,
                            )
                        write_pipe.delete(key)
                        row_updates[key] = None
                        pending_writes += 1
                        resolved_count += 1

                        if getattr(cfg, "BRAIN_USE_FILE_STORAGE", False):
                            if conf_score is None or conf_total is None:
                                logger_pair.warning(
                                    f"[{pair}] Archived row for {alert_key} dropped: "
                                    f"score={conf_score} total={conf_total}. "
                                    f"Confluence was not computed for this alert's direction "
                                    f"(check ENABLE_CONFLUENCE_GATE and gate_passed)."
                                )
                            elif _early_final:
                                _frow = self._early_archive_row(
                                    pair, result, _fin_json or "", False, final=True,
                                )
                                if _frow is not None:
                                    resolved_for_file.append(_frow)
                            else:
                                resolved_for_file.append({
                                    # Stable per-outcome ID: archive_reader dedups on
                                    # `_stream_id`, so a retry after a partial failure
                                    # (archive written, Redis delete failed) cannot
                                    # double-count the trade.
                                    "_stream_id": f"{pair}:{alert_key}:{entry_ts}",
                                    "pair": str(pair),
                                    "alert_key": str(alert_key),
                                    "direction": str(direction),
                                    "entry_ts": entry_ts,
                                    "score": conf_score,
                                    "total": conf_total,
                                    "win": win,
                                    "pct_move": pct_move,
                                    "mae": mae,
                                    "mfe": mfe,
                                    "session": session,
                                    "votes": conf_votes,
                                    "adx_val": adx_val,
                                    "context": row_context,
                                    # ── Three-metric fields ──
                                    "close_win": result.get("close_win", win),
                                    "mfe_win": result.get("mfe_win", False),
                                    "mae_loss": result.get("mae_loss", False),
                                    "tp_first": result.get("tp_first"),
                                    "outcome_reason": result.get("outcome_reason", "unknown"),
                                    # ── R:R and Bonus fields ──
                                    "bonus_win": result.get("bonus_win", False),
                                    "rr_achieved": result.get("rr_achieved", 0.0),
                                    "win_weight": result.get("win_weight", 1.0),
                                    "signal_price": signal_price,
                                    "fill_price": fill_price,
                                    "fees_paid_pct": fees_paid_pct,
                                    "net_pnl_pct": result.get("net_pnl_pct", 0.0),
                                    "realized_cost_pct": result.get("realized_cost_pct", 0.0),
                                    **outcome_path_fields(result, stream=False),
                                    "effective_score": result.get("effective_score"),
                                    "effective_required": result.get("effective_required"),
                                    "macro_multiplier": result.get("macro_multiplier"),
                                    "cluster_penalty": result.get("cluster_penalty"),
                                    "gate_passed": result.get("gate_passed"),
                                })
                    except Exception as e:
                        logger_pair.debug(f"Failed to resolve pending outcome {key}: {e}")
                        bad_payload_count += 1
                        
                        continue

                if pending_writes:
                    # Archive FIRST, then delete pending + update stats. If the file
                    # write fails we bail out before the Redis pipeline executes, so
                    # the pending outcomes stay in Redis and are retried next run
                    # instead of being lost from the Brain archive.
                    if (resolved_for_file or early_for_file) and getattr(cfg, "BRAIN_USE_FILE_STORAGE", False):
                        try:                    
                            from outcome_storage import append_outcome_batch
                            await asyncio.to_thread(
                                append_outcome_batch, resolved_for_file + early_for_file, False
                            )
                            self._run_archived_total += len(resolved_for_file)
                        except Exception as e:
                            logger_pair.error(
                                f"[{pair}] File archive write failed — {resolved_count} "
                                f"resolved outcome(s) left PENDING in Redis for retry: {e}"
                            )
                            return
                    await asyncio.wait_for(
                        _execute_pipeline(write_pipe),
                        timeout=2.0,
                    )
                    self.__dict__.setdefault("_pending_rows_seen", {}).update(row_updates)
                else:
                    # Nothing was queued, so Redis still holds exactly the rows just read.
                    # This is the usual case (open trades, nothing resolved), so it is the one
                    # that lets the totals step skip its own read of the same rows.
                    self.__dict__.setdefault("_pending_rows_seen", {}).update(row_updates)

        except Exception as e:
            dup_risk = " — resolved_for_file was already archived, so a retry next run may re-append duplicate row(s)" if resolved_for_file else ""
            logger_pair.warning(
                f"[{pair}] Failed to persist resolved outcomes (Redis pipeline): {e}{dup_risk}"
            )
            return

        if close_events:
            await self._publish_close_events(pair, close_events, "Recorded", logger_pair)

        self._run_resolved_total += resolved_count
        logger_pair.debug(
            f"[{pair}] Outcome resolution | "
            f"pending={len(keys)} | "
            f"resolved={resolved_count} | "
            f"not_ready={not_ready_count} | "
            f"ts_mismatch={ts_mismatch_count} | "
            f"missing_score={missing_score_count} | "
            f"bad_payload={bad_payload_count}"
        )
        if bad_payload_count:
            logger_pair.warning(
                f"[{pair}] {bad_payload_count} pending outcome(s) had a malformed "
                "payload and were dropped this run (see prior debug lines for keys)"
            )

    async def resolve_shadow_pending_outcomes(self, pair: str, data_15m: "PriceData", i15: int, logger_pair: logging.Logger, data_5m: Optional["PriceData"] = None) -> None:
        """Twin of resolve_pending_outcomes for shadow (rejected) alerts. Same grading logic,
        writes to SHADOW_STATS/SHADOW_LOG_STREAM instead, and additionally pools outcomes whose
        confluence was in the 'rewardable' bucket into SHADOW_HICONF_STATS for override checks."""
        if (
            self.degraded
            or not getattr(cfg, "ENABLE_BRAIN", False)
            or not getattr(cfg, "BRAIN_SHADOW_MODE", True)
            or not self._redis
        ):
            return

        keys = await self._fetch_pending_keys(
            pair,
            "_shadow_pending_outcome_keys_by_pair",
            RedisKeyPrefix.SHADOW_PENDING,
            logger_pair,
            "shadow",
        )
        if not keys:
            return
        try:
            raw_values = cast(List[Optional[str]], await asyncio.wait_for(
                _rc(self._redis).mget(keys),
                timeout=2.0,
            ))
        except Exception as e:
            logger_pair.warning(
                f"Failed to batch-fetch shadow pending outcomes for {pair}: {e}"
            )
            return
        resolved_count = 0
        hiconf_pct = getattr(cfg, "BRAIN_REWARDABLE_MIN_CONFLUENCE_PCT", 80.0)
        stats_ttl = cfg.stats_ttl_seconds()
        resolved_for_file: List[Dict[str, Any]] = []
        early_for_file: List[Dict[str, Any]] = []
        close_events: List[Dict[str, Any]] = []
        # Twin of the recorded path: post-resolution row state for the totals step.
        row_updates: Dict[str, Optional[str]] = {k: r for k, r in zip(keys, raw_values)}

        try:
            async with self._redis.pipeline() as write_pipe:
                pending_writes = 0
                for key, raw in zip(keys, raw_values):
                    try:
                        _fin_idx, _fin_json, _fin_new = (
                            self._early_finalize_plan(raw, data_15m, i15, data_5m)
                            if cfg.ENABLE_TRADE_CLOSE_NOTICE else (None, None, False)
                        )
                        _early_final = _fin_idx is not None
                        result, skip_reason = self._parse_pending_outcome_row(
                            key, raw, data_15m, i15, end_idx=_fin_idx, data_5m=data_5m,
                        )
                        if skip_reason:
                            if skip_reason == "not_ready" and raw and cfg.ENABLE_TRADE_CLOSE_NOTICE:
                                _closed = _fin_json if _fin_new else None

                                if _closed is not None:
                                    write_pipe.set(key, _closed, xx=True, keepttl=True)
                                    row_updates[key] = _closed
                                    pending_writes += 1
                                    if getattr(cfg, "BRAIN_USE_FILE_STORAGE", False):
                                        _er = self._early_close_result(key, _closed, data_15m, i15, data_5m)
                                        _erow = (
                                            self._early_archive_row(pair, _er, _closed, True)
                                            if _er else None
                                        )
                                        if _erow is not None:
                                            early_for_file.append(_erow)
                                    try:
                                        close_events.append(json_loads(_closed))
                                    except Exception:
                                        pass
                            continue
                        if result is None:
                            continue

                        if _early_final and _fin_new and _fin_json:
                            try:
                                close_events.append(json_loads(_fin_json))
                            except Exception:
                                pass
                        _hev = self._horizon_close_event(raw, result, _fin_json, _fin_new, _early_final)
                        if _hev is not None:
                            close_events.append(_hev)
                        alert_key = result["alert_key"]
                        direction = result["direction"]
                        entry_ts = result["entry_ts"]
                        pct_move = result["pct_move"]
                        win = result["win"]
                        mae = result["mae"]
                        mfe = result["mfe"]
                        conf_score = result["conf_score"]
                        conf_total = result["conf_total"]
                        conf_votes = result["conf_votes"]
                        row_context = result.get("context") or {}
                        shadow_adx_val = row_context.get("adx_val")
                        shadow_rejection_reason = row_context.get("rejection_reason")
                        shadow_effective_score = row_context.get("effective_score")
                        shadow_effective_required = row_context.get("effective_required")
                        shadow_macro_multiplier = row_context.get("macro_multiplier")
                        shadow_cluster_penalty = row_context.get("cluster_penalty")

                        stats_key = f"{RedisKeyPrefix.SHADOW_STATS}{pair}:{alert_key}"
                        write_pipe.hincrby(stats_key, "wins" if win else "losses", 1)
                        if result.get("outcome_class") == "timeout":
                            write_pipe.hincrby(stats_key, "timeout_wins" if win else "timeouts", 1)
                        write_pipe.expire(stats_key, stats_ttl)
                        totals_key = f"{RedisKeyPrefix.OUTCOME_TOTALS}{_totals_bucket(alert_key, 'Shadowed')}"
                        write_pipe.hincrby(totals_key, "wins" if win else "losses", 1)
                        if result.get("outcome_class") == "timeout":
                            write_pipe.hincrby(totals_key, "timeout_wins" if win else "timeouts", 1)
                        write_pipe.expire(totals_key, stats_ttl)

                        if (
                            conf_score is not None
                            and conf_total is not None
                            and conf_total > 0
                        ):
                            conf_pct = (conf_score / conf_total) * 100.0
                            if (
                                not getattr(cfg, "BRAIN_USE_FILE_STORAGE", False)
                                or getattr(cfg, "ENABLE_OUTCOME_STREAM_TAIL", True)
                            ):
                                shadow_stream_fields: Dict[StreamField, StreamField] = {
                                    "pair": str(pair),
                                    "alert_key": str(alert_key),
                                    "direction": str(direction),
                                    "score": str(conf_score),
                                    "total": str(conf_total),
                                    "pct_move": f"{pct_move:.4f}",
                                    "win": "1" if win else "0",
                                    "entry_ts": str(entry_ts),
                                    "session": _get_session_from_ts(entry_ts) if entry_ts else "dead",
                                    "mae": f"{mae:.5f}" if mae is not None else "",
                                    "mfe": f"{mfe:.5f}" if mfe is not None else "",
                                    "close_win": "1" if result.get("close_win", win) else "0",
                                    "mfe_win": "1" if result.get("mfe_win", False) else "0",
                                    "mae_loss": "1" if result.get("mae_loss", False) else "0",
                                    "tp_first": (
                                        "1" if result.get("tp_first") is True
                                        else "0" if result.get("tp_first") is False
                                        else ""
                                    ),

                                    "outcome_reason": result.get("outcome_reason", "unknown"),
                                    "net_pnl_pct": f"{result.get('net_pnl_pct', 0.0):.6f}",
                                    "realized_cost_pct": f"{result.get('realized_cost_pct', 0.0):.6f}",
                                    **outcome_path_stream_fields(result),
                                    "votes": json_dumps(conf_votes) if conf_votes is not None else "",
                                    "adx_val": str(shadow_adx_val) if shadow_adx_val is not None else "",
                                    "rejection_reason": shadow_rejection_reason or "",
                                    "effective_score": str(shadow_effective_score) if shadow_effective_score is not None else "",
                                    "effective_required": str(shadow_effective_required) if shadow_effective_required is not None else "",
                                    "macro_multiplier": str(shadow_macro_multiplier) if shadow_macro_multiplier is not None else "",
                                    "cluster_penalty": str(shadow_cluster_penalty) if shadow_cluster_penalty is not None else "",
                                }
                                write_pipe.xadd(
                                    RedisKeyPrefix.SHADOW_LOG_STREAM,
                                    cast(Any, shadow_stream_fields),
                                    maxlen=int(getattr(cfg, "OUTCOME_STREAM_MAXLEN", 1000)),

                                    approximate=True,
                                )
                            if conf_pct >= hiconf_pct:
                                hiconf_key = f"{RedisKeyPrefix.SHADOW_HICONF_STATS}{alert_key}"
                                write_pipe.hincrby(
                                    hiconf_key,
                                    "wins" if win else "losses",
                                    1,
                                )
                                write_pipe.expire(hiconf_key, stats_ttl)
                        write_pipe.delete(key)
                        row_updates[key] = None
                        pending_writes += 1
                        resolved_count += 1

                        if getattr(cfg, "BRAIN_USE_FILE_STORAGE", False):
                            if conf_score is None or conf_total is None:
                                logger_pair.warning(
                                    f"[{pair}] Shadow archived row for {alert_key} dropped: "
                                    f"score={conf_score} total={conf_total}. "
                                    f"Confluence was not computed for this alert's direction "
                                    f"(check ENABLE_CONFLUENCE_GATE and gate_passed)."
                                )
                            elif _early_final:
                                _frow = self._early_archive_row(
                                    pair, result, _fin_json or "", True, final=True,
                                )
                                if _frow is not None:
                                    resolved_for_file.append(_frow)
                            else:
                                resolved_for_file.append({
                                    "pair": str(pair),
                                    "alert_key": str(alert_key),
                                    "direction": str(direction),
                                    "entry_ts": entry_ts,
                                    "score": conf_score,
                                    "total": conf_total,
                                    "win": win,
                                    "pct_move": pct_move,
                                    "mae": mae,
                                    "mfe": mfe,
                                    "session": _get_session_from_ts(entry_ts) if entry_ts else "dead",
                                    "votes": conf_votes,
                                    "shadow": True,
                                    "_stream_id": f"{pair}:{alert_key}:{entry_ts}",
                                    # ─ Three-metric fields ──
                                    "close_win": result.get("close_win", win),
                                    "mfe_win": result.get("mfe_win", False),
                                    "mae_loss": result.get("mae_loss", False),
                                    "tp_first": result.get("tp_first"),
                                    "outcome_reason": result.get("outcome_reason", "unknown"),
                                    # ── R:R and Bonus fields ──
                                    "bonus_win": result.get("bonus_win", False),
                                    "rr_achieved": result.get("rr_achieved", 0.0),
                                    "win_weight": result.get("win_weight", 1.0),
                                    "net_pnl_pct": result.get("net_pnl_pct", 0.0),
                                    "realized_cost_pct": result.get("realized_cost_pct", 0.0),
                                    **outcome_path_fields(result, stream=False),
                                    "adx_val": shadow_adx_val,
                                    "rejection_reason": shadow_rejection_reason,
                                    "effective_score": result.get("effective_score"),
                                    "effective_required": result.get("effective_required"),
                                    "macro_multiplier": result.get("macro_multiplier"),
                                    "cluster_penalty": result.get("cluster_penalty"),
                                    "gate_passed": result.get("gate_passed"),
                                    # The two replay-guard flags live in `context`, which most shadow rows drop.
                                    "cooldown_active": bool(row_context.get("cooldown_active")),
                                    "recorded_active": bool(row_context.get("recorded_active")),
                                    # Only the rows a delivery control dropped keep their context: the learner needs the
                                    # features / stored verdict to re-test the rule or verdict group that dropped them.
                                    **({"context": row_context} if shadow_rejection_reason in ("hypothesis_veto", "verdict_firewall") else {}),
                                })
                    except Exception as e:
                        logger_pair.debug(
                            f"Failed to resolve shadow pending outcome {key}: {e}"
                        )
                        continue

                if pending_writes:
                    # Archive FIRST, then delete pending + update stats — same
                    # safety ordering as the real-outcome path. If the file
                    # write fails we bail out before the Redis pipeline runs,
                    # so the shadow pending outcomes stay in Redis and are
                    # retried next run instead of being lost from the archive.
                    if (resolved_for_file or early_for_file) and getattr(cfg, "BRAIN_USE_FILE_STORAGE", False):
                        try:
                            from outcome_storage import append_outcome_batch
                            await asyncio.to_thread(
                                append_outcome_batch, resolved_for_file + early_for_file, True
                            )
                        except Exception as e:
                            logger_pair.error(
                                f"[{pair}] Shadow file archive write failed — {resolved_count} "
                                f"resolved shadow outcome(s) left PENDING in Redis for retry: {e}"
                            )
                            return
                    await asyncio.wait_for(_execute_pipeline(write_pipe), timeout=2.0)
                    self.__dict__.setdefault("_pending_rows_seen", {}).update(row_updates)
                else:
                    # Nothing queued: Redis still holds the rows just read (see the recorded resolver).
                    self.__dict__.setdefault("_pending_rows_seen", {}).update(row_updates)
        except Exception as e:
            dup_risk = " — resolved_for_file was already archived, so a retry next run may re-append duplicate row(s)" if resolved_for_file else ""
            logger_pair.warning(
                f"[{pair}] Failed to persist resolved shadow outcomes (Redis pipeline): {e}{dup_risk}"
            )
            return

        if close_events:
            await self._publish_close_events(pair, close_events, "Shadowed", logger_pair)

        if resolved_count:
            logger_pair.info(
                f"[{pair}] Shadow outcome resolution | resolved={resolved_count}"
            )

    async def get_alert_win_rate_session(self, pair: str, alert_key: str, session: str) -> Tuple[Optional[float], int]:
        """Session-scoped win rate (see batch_get_alert_win_rates for the all-session
        read). win_rate is None until MIN_WIN_RATE_SESSION_SAMPLE is reached for this
        pair:alert_key:session combo."""
        if self.degraded or not cfg.ENABLE_WIN_RATE_FILTER or not getattr(cfg, "ENABLE_SESSION_FILTER", False):
            return None, 0
        stats_key = f"{RedisKeyPrefix.ALERT_STATS}{pair}:{alert_key}:{session}"
        try:
            data = await asyncio.wait_for(cast("Awaitable[dict[Any, Any]]", _rc(self._redis).hgetall(stats_key)), timeout=2.0)
            wins = int(data.get("wins", 0))
            losses = int(data.get("losses", 0))
            total = wins + losses
            if total < getattr(cfg, "MIN_WIN_RATE_SESSION_SAMPLE", 15):
                return None, total
            return wins / total, total
        except Exception as e:
            logger.warning(f"Failed to read session win rate for {pair}:{alert_key}:{session}: {e}")
            return None, 0

    async def batch_get_alert_win_rates(self, pair: str, alert_keys: List[str], timeout: float = 3.0) -> Dict[str, Tuple[Optional[float], int]]:
        if self.degraded or not cfg.ENABLE_WIN_RATE_FILTER or not alert_keys:
            return {k: (None, 0) for k in alert_keys}
        try:
            _co_on = bool(getattr(cfg, "ENABLE_COKEY_STATS_CREDIT", False))
            async with _rc(self._redis).pipeline(transaction=False) as pipe:
                for ak in alert_keys:
                    pipe.hgetall(f"{RedisKeyPrefix.ALERT_STATS}{pair}:{ak}")
                if _co_on:
                    # Same round trip: the credited counts of keys that fired alongside a recorded trade.
                    for ak in alert_keys:
                        pipe.hgetall(f"{RedisKeyPrefix.ALERT_STATS_CO}{pair}:{ak}")
                raw_all = await asyncio.wait_for(_execute_pipeline(pipe), timeout=timeout)
            raw_results = raw_all[:len(alert_keys)]
            co_results = raw_all[len(alert_keys):] if _co_on else [None] * len(alert_keys)
            out: Dict[str, Tuple[Optional[float], int]] = {}
            for ak, data, co in zip(alert_keys, raw_results, co_results):
                if not data and not co:
                    out[ak] = (None, 0)
                    continue
                wins = int((data or {}).get("wins", 0)) + int((co or {}).get("wins", 0))
                losses = int((data or {}).get("losses", 0)) + int((co or {}).get("losses", 0))
                total = wins + losses
                _min_n = cfg.MIN_WIN_RATE_SAMPLE
                if cfg.WIN_RATE_FILTER_MODE == "posterior":
                    _min_n = min(_min_n, cfg.WIN_RATE_FILTER_MIN_SAMPLE)
                if total < _min_n:
                    out[ak] = (None, total)
                else:
                    out[ak] = (wins / total, total)
            return out
        except Exception as e:
            logger.warning(f"batch_get_alert_win_rates({pair}) failed for {len(alert_keys)} keys: {e}")
            return {k: (None, 0) for k in alert_keys}

    def _cohort_pool_write(self, pipe: Any, pair: str, alert_key: str, win: bool, entry_ts: Any) -> None:
        """Queue one Recorded outcome into the pair-class pool (same pipeline as the stats write).
        One hash per class and alert key; one counter per pair and week, so a read can leave the
        asking pair out and old weeks fall out of the window. Never touches alert_stats:*."""
        days = int(getattr(cfg, "COHORT_POOL_WINDOW_DAYS", 0) or 0)
        if days <= 0:
            return
        key = f"{RedisKeyPrefix.COHORT_POOL}{cfg.cohort_of(pair)}:{alert_key}"
        try:
            week = int(float(entry_ts)) // 604800 if entry_ts else int(time.time()) // 604800
        except (TypeError, ValueError):
            week = int(time.time()) // 604800
        stale = week - (-(-days // 7)) - 1
        pipe.hincrby(key, f"{pair}|{'w' if win else 'l'}|{week}", 1)
        pipe.hdel(key, f"{pair}|w|{stale}", f"{pair}|l|{stale}")
        pipe.expire(key, (days + 14) * 86400)

    async def batch_get_cohort_priors(self, pair: str, alert_keys: List[str], timeout: float = 3.0) -> Dict[str, Tuple[Optional[float], int]]:
        """Win rate and sample of each alert key on the OTHER pairs of this pair's class, over the
        pool window. (None, 0) when off, degraded or on a failed read, so callers fall back."""
        none: Dict[str, Tuple[Optional[float], int]] = {k: (None, 0) for k in alert_keys}
        days = int(getattr(cfg, "COHORT_POOL_WINDOW_DAYS", 0) or 0)
        if self.degraded or days <= 0 or not alert_keys:
            return none
        try:
            cohort = cfg.cohort_of(pair)
            first_week = int(time.time()) // 604800 - (-(-days // 7))
            async with _rc(self._redis).pipeline(transaction=False) as pipe:
                for ak in alert_keys:
                    pipe.hgetall(f"{RedisKeyPrefix.COHORT_POOL}{cohort}:{ak}")
                raw_all = await asyncio.wait_for(_execute_pipeline(pipe), timeout=timeout)
            out: Dict[str, Tuple[Optional[float], int]] = {}
            for ak, data in zip(alert_keys, raw_all):
                wins = losses = 0
                for field, val in (data or {}).items():
                    f = field.decode() if isinstance(field, bytes) else str(field)
                    p, _, rest = f.partition("|")
                    kind, _, wk = rest.partition("|")
                    if p == pair or not wk.lstrip("-").isdigit() or int(wk) < first_week:
                        continue
                    if kind == "w":
                        wins += int(val)
                    elif kind == "l":
                        losses += int(val)
                n = wins + losses
                out[ak] = (wins / n, n) if n else (None, 0)
            return out
        except Exception as e:
            logger.warning(f"batch_get_cohort_priors({pair}) failed for {len(alert_keys)} keys: {e}")
            return none

    OUTCOME_TOTALS_FIELDS: ClassVar[Tuple[str, ...]] = ("wins", "losses", "timeouts", "timeout_wins")
    OUTCOME_TOTALS_RECONCILE_SEC: ClassVar[int] = 7 * 86400

    async def get_cumulative_outcome_stats(self, force: bool = False, reuse_prescan: bool = False) -> Dict[str, Dict[str, int]]:
        """Return cumulative Recorded/Shadowed outcome totals.

        Resolved outcomes come from two small running-total hashes
        (OUTCOME_TOTALS:Recorded / :Shadowed) that the resolvers HINCRBY in the same
        MULTI pipeline that writes the per-key stats, so they always move together.
        The hashes are rebuilt from a full SCAN + HGETALL pass over the stats keys
        when they are missing or older than OUTCOME_TOTALS_RECONCILE_SEC (or when
        force=True). That pass also drops stats keys that have expired, which is
        what the old per-run scan did implicitly.

        Pending trades already closed early (they carry ``closed_reason``) are added
        on top until the normal resolver processes them; once resolved, the result is
        in the totals and the pending row is deleted in the same pipeline, so nothing
        is counted twice. Still-open pending trades are not counted.

        reuse_prescan=True takes the pending-key lists from the run-level pre-scan
        (see process_pairs_with_workers) instead of walking the whole keyspace again
        for each pending family. Keys resolved since the pre-scan are simply missing
        from the MGET and skipped; trades opened after it are open, not early-closed,
        so the totals are the same. Falls back to SCAN when no pre-scan was stored.
        """
        empty = {"wins": 0, "losses": 0, "timeouts": 0, "timeout_wins": 0, "total": 0}
        out: Dict[str, Dict[str, int]] = {
            "Recorded": dict(empty), "Shadowed": dict(empty), "Elliott": dict(empty),
        }
        if self.degraded or not self._redis:
            return out

        labels = ("Recorded", "Shadowed", "Elliott")
        try:
            rows: Dict[str, Dict[str, Any]] = {}
            if not force:
                async with _rc(self._redis).pipeline(transaction=False) as pipe:
                    for label in labels:
                        pipe.hgetall(f"{RedisKeyPrefix.OUTCOME_TOTALS}{label}")
                    fetched = await asyncio.wait_for(_execute_pipeline(pipe), timeout=3.0)
                rows = dict(zip(labels, fetched))

            now = time.time()
            stale = force or any(
                not rows.get(label)
                or (now - float(rows[label].get("_seeded_ts", 0) or 0)) > self.OUTCOME_TOTALS_RECONCILE_SEC
                for label in labels
            )
            if stale:
                rows = await self._reseed_outcome_totals(now, previous=rows)

            for label in labels:
                data = rows.get(label) or {}
                for field in self.OUTCOME_TOTALS_FIELDS:
                    out[label][field] = int(data.get(field, 0) or 0)
                if data.get("partial"):
                    out[label]["partial"] = 1

            await self._add_early_closed_pending(out, reuse_prescan=reuse_prescan)

            for label in labels:
                out[label]["total"] = out[label]["wins"] + out[label]["losses"]

        except Exception as e:
            logger.warning(f"get_cumulative_outcome_stats failed: {e}")
            for _row in out.values():            # keep total = wins + losses even when a later step failed
                _row["total"] = _row["wins"] + _row["losses"]
                _row["partial"] = 1

        return out

    async def _reseed_outcome_totals(
        self, now: float, previous: Optional[Dict[str, Dict[str, Any]]] = None
    ) -> Dict[str, Dict[str, Any]]:
        """Full SCAN + HGETALL over the stats keys (the expensive pass). Stores the
        result in the running-total hashes unless a scan failed, in which case the
        partial result is returned for display but NOT stored."""
        prefix_map = {"Recorded": RedisKeyPrefix.ALERT_STATS, "Shadowed": RedisKeyPrefix.SHADOW_STATS}
        result: Dict[str, Dict[str, Any]] = {}
        # Elliott outcomes (Recorded and Shadowed alike) are summed into their
        # own bucket and kept out of the two legacy ones.
        own_totals: Dict[str, Dict[str, Any]] = {
            name: {f: 0 for f in self.OUTCOME_TOTALS_FIELDS} for name in ("Elliott",)}

        for label, prefix in prefix_map.items():
            totals: Dict[str, Any] = {f: 0 for f in self.OUTCOME_TOTALS_FIELDS}
            async def _consume(p: str = prefix) -> List[str]:
                return [k async for k in self._redis.scan_iter(match=f"{p}*", count=2000)]  # type: ignore[union-attr]

            try:
                collected = await asyncio.wait_for(_consume(), timeout=8.0)
            except Exception as e:
                logger.warning(f"get_cumulative_outcome_stats: scan of '{prefix}*' failed ({e}) — totals are PARTIAL")
                totals["partial"] = 1
                for _own in own_totals.values():
                    _own["partial"] = 1
                result[label] = totals
                continue
            # Base key = exactly one ":" after the statistics prefix.
            # Session-scoped keys contain an additional ":" and must not be counted.
            base_keys = [k for k in collected if str(k)[len(prefix):].count(":") == 1]
            if base_keys:
                async with _rc(self._redis).pipeline(transaction=False) as pipe:
                    for k in base_keys:
                        pipe.hgetall(k)
                    stat_rows = await asyncio.wait_for(_execute_pipeline(pipe), timeout=5.0)
                for k, data in zip(base_keys, stat_rows):
                    if not data:
                        continue
                    _ak = str(k).rsplit(":", 1)[-1]
                    if _totals_bucket(_ak, "") == "Retired":
                        continue
                    bucket = own_totals.get(_totals_bucket(_ak, ""), totals)
                    for field in self.OUTCOME_TOTALS_FIELDS:
                        bucket[field] += int(data.get(field, 0) or 0)
            result[label] = totals

        result.update(own_totals)

        # Monotonic totals: the per-key stats hashes expire after STATE_EXPIRY_DAYS, so a
        # fresh SCAN only sees the recent window. A reconcile must never lower a total the
        # resolvers already incremented. force=True passes no `previous`, so an explicit
        # forced reseed still recomputes from scratch.
        for _label, _totals in result.items():
            _prev = (previous or {}).get(_label) or {}
            for _f in self.OUTCOME_TOTALS_FIELDS:
                try:
                    _totals[_f] = max(int(_totals.get(_f, 0) or 0), int(_prev.get(_f, 0) or 0))
                except (TypeError, ValueError):
                    pass

        if not any(v.get("partial") for v in result.values()):
            stats_ttl = max(cfg.STATE_EXPIRY_DAYS * 86400, 7 * 86400)
            try:
                async with self._redis.pipeline() as pipe:  # type: ignore[union-attr]
                    for label, totals in result.items():
                        key = f"{RedisKeyPrefix.OUTCOME_TOTALS}{label}"
                        seed_map: Dict[Any, Any] = {f: int(v) for f, v in totals.items()}
                        seed_map["_seeded_ts"] = int(now)
                        pipe.hset(key, mapping=seed_map)
                        pipe.expire(key, stats_ttl)
                    await asyncio.wait_for(_execute_pipeline(pipe), timeout=3.0)
            except Exception as e:
                logger.warning(f"get_cumulative_outcome_stats: could not store running totals ({e}); will retry next run")
        return result

    async def _add_early_closed_pending(self, out: Dict[str, Dict[str, int]], reuse_prescan: bool = False) -> None:
        """Add pending trades whose TP/SL was already hit (closed_reason set) to `out`."""
        pending_map = {RedisKeyPrefix.OUTCOME_PENDING: "Recorded", RedisKeyPrefix.SHADOW_PENDING: "Shadowed"}
        prescan_attr = {
            RedisKeyPrefix.OUTCOME_PENDING: "_pending_outcome_keys_by_pair",
            RedisKeyPrefix.SHADOW_PENDING: "_shadow_pending_outcome_keys_by_pair",
        }

        for prefix, label in pending_map.items():
            try:
                prescan = getattr(self, prescan_attr[prefix], None) if reuse_prescan else None
                if prescan is not None:
                    pending_keys = [k for keys in prescan.values() for k in keys]
                else:
                    pending_keys = [k async for k in self._redis.scan_iter(match=f"{prefix}*", count=2000)]  # type: ignore[union-attr]
            except Exception as e:
                logger.warning(f"get_cumulative_outcome_stats: pending scan for {label} failed ({e}) — totals are PARTIAL")
                out[label]["partial"] = 1
                continue
            if not pending_keys:
                continue
            seen = self.__dict__.get("_pending_rows_seen", {})
            missing = [k for k in pending_keys if k not in seen]
            fetched = dict(zip(
                missing,
                await asyncio.wait_for(_rc(self._redis).mget(missing), timeout=5.0)
                if missing else [],
            ))
            pending_rows = [seen[k] if k in seen else fetched.get(k) for k in pending_keys]
            for pkey, raw in zip(pending_keys, pending_rows):
                if not raw:
                    continue
                # pending key = <prefix><pair>:<alert_key>:<entry_ts>
                _pak = str(pkey).rsplit(":", 2)[-2]

                bucket_label = _totals_bucket(_pak, label)
                try:
                    data = json_loads(raw)
                except Exception:
                    continue

                # Only count trades whose TP/SL has actually been hit.
                closed_reason = str(data.get("closed_reason") or "").lower()
                if not closed_reason:
                    continue

                if closed_reason == "target":
                    out[bucket_label]["wins"] += 1
                elif closed_reason in ("stop", "both"):
                    # "both" means TP and SL were touched inside the same candle.
                    out[bucket_label]["losses"] += 1
    
    async def preload_pair_states(self, pairs: Sequence[str], timeout: float = 4.0) -> int:
        """Read every pair's alert-state hash in ONE pipelined round trip.

        Each pair's evaluation starts with HGETALL pair_state:<pair>; issued per pair that
        is one sequential round trip per pair (30 per run, 4 at a time). The hashes are
        read-only until the pair's own evaluation writes them, so reading them together
        up front returns exactly what the per-pair read would. Each entry is single-use:
        batch_get_all_alert_states pops it, and atomic_batch_update drops it on any write
        to that pair. Any failure leaves the cache empty and the per-pair read runs as before."""
        self._pair_state_preload = {}
        if not self._redis or self.degraded or not pairs:
            return 0
        try:
            names = list(dict.fromkeys(pairs))
            async with self._redis.pipeline(transaction=False) as pipe:
                for pair in names:
                    pipe.hgetall(f"{self.state_prefix}{pair}")
                results = await asyncio.wait_for(_execute_pipeline(pipe), timeout=timeout)
            if not isinstance(results, (list, tuple)) or len(results) != len(names):
                return 0
            self._pair_state_preload = {
                pair: (res if isinstance(res, dict) else {}) for pair, res in zip(names, results)
            }
            return len(names)
        except Exception as e:
            self._pair_state_preload = {}
            logger.debug(f"preload_pair_states skipped (per-pair reads will run): {e!r}")
            return 0

    async def batch_get_all_alert_states(self, pair: str, alert_keys: List[str], timeout: float = 3.0,
                                         raw_sink: Optional[Dict[str, Optional[str]]] = None) -> Dict[str, bool]:
        """raw_sink: extra fields of the same hash to return as stored strings ("" = not there).
        Its values are left untouched (None) when the read did not happen."""
        if not self._redis or self.degraded or not alert_keys:
            return {k: False for k in alert_keys}

        try:    
            hash_key = f"{self.state_prefix}{pair}"
            hash_data = getattr(self, "_pair_state_preload", {}).pop(pair, None)
            if hash_data is None:
                hash_data = await asyncio.wait_for(
                    cast("Awaitable[dict[Any, Any]]", _rc(self._redis).hgetall(hash_key)),
                    timeout=timeout,
                )
            if raw_sink is not None:
                for field in list(raw_sink):
                    try:
                        stored = hash_data.get(field)
                        raw_sink[field] = "" if stored is None else str(json_loads(stored).get("state") or "")
                    except (JSONDecodeError, TypeError, AttributeError):
                        raw_sink[field] = ""

            states: Dict[str, bool] = {}
            for key in alert_keys:
                val = hash_data.get(key)

                if val is None:
                    states[key] = False
                    continue

                try:
                    parsed_state = json_loads(val)
                    states[key] = parsed_state.get("state") == "ACTIVE"
                except (JSONDecodeError, TypeError) as e:
                    if cfg.DEBUG_MODE:
                        logger.debug(f"Failed to parse state for {pair}:{key}: {e}")
                    states[key] = False
                except Exception as e:
                    logger.error(f"Unexpected error parsing state for {pair}:{key}: {e}")
                    states[key] = False

            return states
        except asyncio.TimeoutError as e:
            await self._record_redis_failure(f"batch_get_all_alert_states({pair})", e)
            return {k: False for k in alert_keys}
        except Exception as e:
            await self._record_redis_failure(f"batch_get_all_alert_states({pair})", e)
            return {k: False for k in alert_keys}

    async def atomic_batch_update(self, updates: Sequence[Tuple[str, Any, Optional[int]]], deletes: Optional[List[str]] = None, timeout: float = 4.0, _retried: bool = False) -> bool:
        if self.degraded or not self._redis:
            return False
        if not updates and not deletes:
            return True
        try:
            now = int(time.time())

            # Validate and serialize every update before queuing any Redis command.
            validated_updates: List[Tuple[str, str, str]] = []
            update_fields: Set[Tuple[str, str]] = set()
            for key, state, custom_ts in (updates or []):
                if not isinstance(key, str):
                    logger.error("Invalid state update key type: %r", key)
                    return False
                pair, sep, field = key.partition(":")
                if not sep or not pair or not field:
                    logger.error("Invalid state update key: %r", key)
                    return False
                hash_key = f"{self.state_prefix}{pair}"
                ts = custom_ts if custom_ts is not None else now
                try:
                    data = json_dumps({"state": state, "ts": ts})
                except Exception:
                    logger.exception("Failed to serialize state for %r", key)
                    return False
                validated_updates.append((hash_key, field, data))
                update_fields.add((hash_key, field))

            # Validate every delete before queuing any Redis command.
            validated_deletes: List[Tuple[str, str]] = []
            delete_fields: Set[Tuple[str, str]] = set()
            for key in (deletes or []):
                if not isinstance(key, str):
                    logger.error("Invalid state delete key type: %r", key)
                    return False
                if not key:
                    logger.error("Empty state delete key is invalid")
                    return False
                raw_key = key[len(self.state_prefix):] if key.startswith(self.state_prefix) else key
                pair, sep, field = raw_key.partition(":")
                if not sep or not pair or not field:
                    logger.error("Invalid state delete key: %r", key)
                    return False
                hash_key = f"{self.state_prefix}{pair}"
                validated_deletes.append((hash_key, field))
                delete_fields.add((hash_key, field))

            # Reject requests that update and delete the same field.
            conflicts = update_fields.intersection(delete_fields)
            if conflicts:
                logger.error("Conflicting state updates and deletes: %r", sorted(conflicts))
                return False
            # All validation complete. Only now queue Redis commands.
            _pre = getattr(self, "_pair_state_preload", None)
            if _pre:
                for _hk, _f, _d in validated_updates:
                    _pre.pop(_hk[len(self.state_prefix):], None)
                for _hk, _f in validated_deletes:
                    _pre.pop(_hk[len(self.state_prefix):], None)
            async with self._redis.pipeline() as pipe:
                touched_hashes: Set[str] = set()
                # ONE HSET per hash carrying all of its fields: the alert keys of a pair are
                # fields of the SAME state hash, so k alerts used to cost k HSETs. Same final
                # content (a repeated field keeps its last value, as sequential HSETs did);
                # the server counts 1 command instead of k.
                hash_updates: Dict[str, Dict[str, str]] = {}
                for hash_key, field, data in validated_updates:
                    hash_updates.setdefault(hash_key, {})[field] = data
                for hash_key, mapping in hash_updates.items():
                    pipe.hset(hash_key, mapping=mapping)
                    touched_hashes.add(hash_key)
                hash_deletes: Dict[str, List[str]] = {}
                for hash_key, field in validated_deletes:
                    hash_deletes.setdefault(hash_key, []).append(field)
                for hash_key, fields in hash_deletes.items():
                    pipe.hdel(hash_key, *fields)
                    touched_hashes.add(hash_key)
                if self.expiry_seconds > 0:
                    for hash_key in touched_hashes:
                        pipe.expire(hash_key, self.expiry_seconds)

                # Expected result count is derived from the actual queued
                # commands, NOT from len(validated_deletes): N fields on the
                # same pair state hash collapse into ONE HDEL, and every
                # touched hash gets exactly one EXPIRE.
                expected_total = len(hash_updates) + len(hash_deletes)
                if self.expiry_seconds > 0:
                    expected_total += len(touched_hashes)

                results = await asyncio.wait_for(pipe.execute(), timeout=timeout)

            # (a) count check — a truncated response means part of the batch
            #     did not reach Redis.
            if not isinstance(results, (list, tuple)):
                logger.error(
                    "atomic_batch_update: pipeline returned %r (not a list) — treating as FAILURE",
                    type(results).__name__,
                )
                return False
            if len(results) != expected_total:
                logger.error(
                    "atomic_batch_update: pipeline returned %d results, expected %d "
                    "(hset=%d hdel_grouped=%d expire=%d) — treating as FAILURE",
                    len(results), expected_total,
                    len(hash_updates), len(hash_deletes),
                    len(touched_hashes) if self.expiry_seconds > 0 else 0,
                )
                return False

            # (b) per-command error scan — a full-length result list can still
            #     contain a Redis error object for a single command (WRONGTYPE,
            #     a per-command OOM reject, …). The length check above would
            #     not catch it.
            for i, r in enumerate(results):
                if isinstance(r, BaseException):
                    logger.error(
                        "atomic_batch_update: command %d/%d returned error %r — "
                        "treating the batch as FAILURE",
                        i + 1, expected_total, r,
                    )
                    return False

            return True
        except asyncio.TimeoutError as e:
            if not _retried:
                logger.warning("atomic_batch_update timed out; Redis execution status may be unknown. Retrying once under the existing policy.")
                return await self.atomic_batch_update(updates, deletes, timeout, _retried=True)
            await self._record_redis_failure("atomic_batch_update", e)
            return False
        except Exception as e:
            await self._record_redis_failure("atomic_batch_update", e)
            return False

    # ── CUSUM state persistence ───────────────────────────────────
    async def load_cusum_bulk(self, alert_keys: List[str]) -> Optional[Dict[str, Tuple[int, Optional[Dict[str, Any]]]]]:
        """(watermark, persisted_state) for every alert_key in ONE pipelined
        round-trip. Returns None when the read fails or Redis is degraded:
        callers must then skip the CUSUM update, because a fabricated 0
        watermark would replay the whole window into the detectors."""
        if not alert_keys:
            return {}
        if self.degraded or not self._redis:
            return None
        try:
            _rcl = _rc(self._redis)
            _n = len(alert_keys)
            _vals = await asyncio.wait_for(_rcl.mget(
                [f"{RedisKeyPrefix.CUSUM_WATERMARK}{ak}" for ak in alert_keys]
                + [f"{RedisKeyPrefix.CUSUM_STATE}{ak}" for ak in alert_keys]
            ), timeout=5.0)
            if _vals is None or len(_vals) != 2 * _n:
                raise RedisError("MGET returned an incomplete response")
            wm_vals, st_vals = _vals[:_n], _vals[_n:]
        except Exception as e:
            logger.warning(f"CUSUM bulk load failed: {e}")
            return None
        out: Dict[str, Tuple[int, Optional[Dict[str, Any]]]] = {}
        for idx, ak in enumerate(alert_keys):
            wm_raw, st_raw = wm_vals[idx], st_vals[idx]
            try:
                wm = int(wm_raw) if wm_raw else 0
            except (TypeError, ValueError):
                wm = 0
            try:
                st = json_loads(st_raw) if st_raw else None
            except Exception:
                st = None
            out[ak] = (wm, st)
        return out

    async def save_cusum_bulk(self, items: List[Tuple[str, Dict[str, Any], int]]) -> bool:
        """Persist (alert_key, state, watermark) triples in ONE round-trip."""
        if not items or self.degraded or not self._redis:
            return False
        try:
            async with self._redis.pipeline() as pipe:
                for ak, st, wm in items:
                    pipe.set(f"{RedisKeyPrefix.CUSUM_STATE}{ak}", json_dumps(st), ex=30 * 86400)
                    pipe.set(f"{RedisKeyPrefix.CUSUM_WATERMARK}{ak}", str(int(wm)), ex=30 * 86400)
                await asyncio.wait_for(_execute_pipeline(pipe), timeout=5.0)
            return True
        except Exception as e:
            logger.warning(f"CUSUM bulk save failed: {e}")
            return False

    async def load_threshold_history_checked(self, key_suffix: str = "") -> Tuple[bool, List[float]]:
        """key_suffix="" (default) is the existing global CONFLUENCE_MIN_ABS_SCORE
        history, unchanged. Pass a pair name to track that pair's own history
        under a separate list (used by per-pair threshold stability checks).
        (True, values) when Redis answered (a missing list is []); (False, [])
        when the read failed, so the stability gate is not fed an empty history
        that it would read as 'no history yet, approve'."""
        if self.degraded or not self._redis:
            return False, []
        key = f"{RedisKeyPrefix.THRESHOLD_HISTORY}{key_suffix}"
        try:
            raw_list = await self._safe_redis_op(
                lambda: _rc(self._redis).lrange(key, 0, 9),
                2.0, f"threshold_history_load:{key_suffix or 'global'}",
            )
            if raw_list is None:
                return False, []
            return True, [float(x) for x in raw_list]
        except Exception:
            return False, []

    async def load_threshold_history(self, key_suffix: str = "") -> List[float]:
        return (await self.load_threshold_history_checked(key_suffix))[1]

    async def save_threshold_value(self, value: float, key_suffix: str = "") -> None:
        if self.degraded or not self._redis:
            return
        key = f"{RedisKeyPrefix.THRESHOLD_HISTORY}{key_suffix}"
        try:
            async with self._redis.pipeline() as pipe:
                pipe.lpush(key, str(value))
                pipe.ltrim(key, 0, 9)
                pipe.expire(key, 30 * 86400)
                await self._safe_redis_op(
                    lambda: pipe.execute(), 2.0, f"threshold_history_save:{key_suffix or 'global'}",
                )
        except Exception as e:
            logger.warning(f"Threshold-history save failed for '{key_suffix or 'global'}': {e}")

class RedisLock:    
    RELEASE_LUA = """
    if redis.call("GET", KEYS[1]) == ARGV[1] then
        return redis.call("DEL", KEYS[1])
    else
        return 0
    end
    """
    EXTEND_LUA = """
    if redis.call("GET", KEYS[1]) == ARGV[1] then
        return redis.call("EXPIRE", KEYS[1], ARGV[2])
    else
        return 0
    end
    """
    def __init__(self, redis_client: Optional[redis.Redis], lock_key: str, expire: int | None = None, owner: Optional["RedisStateStore"] = None):
        self.redis = redis_client
        self.owner = owner          # when given, the CURRENT client of this store is always used
        self.error = False          # True when the last acquire() failed for a Redis reason, not because the lock is held
        self.lock_key = f"{RedisKeyPrefix.LOCK}{lock_key}"
        self.expire = expire or cfg.REDIS_LOCK_EXPIRY
        self.token: Optional[str] = None
        self.lost = False
        self.acquired_by_me = False
        self._attempt_token: Optional[str] = None   # token of an attempt whose SET may have landed
        self.last_extend_time = time.monotonic() 

    def _client(self) -> Optional[redis.Redis]:
        if self.owner is not None and self.owner._redis is not None:
            return self.owner._redis
        return self.redis

    async def acquire(self, timeout: float = 5.0) -> bool:
        self.error = False
        client = self._client()
        if not client:
            logger.warning("Redis not available; cannot acquire lock")
            self.error = True
            return False

        try:
            # Reuse the token of an earlier attempt that errored out: its SET may have
            # landed with only the reply lost. A fresh token would then find our OWN lock
            # and report "another instance is running", silently skipping the whole 15m run.
            token = self._attempt_token or str(uuid.uuid4())
            retrying = self._attempt_token is not None
            self._attempt_token = token
            ok = await asyncio.wait_for(
                client.set(self.lock_key, token, nx=True, ex=self.expire),
                timeout=timeout,
            )
            if not ok and retrying:
                current = await asyncio.wait_for(client.get(self.lock_key), timeout=timeout)
                if isinstance(current, (bytes, bytearray)):
                    current = current.decode()
                ok = (current == token)
            if ok:
                self._attempt_token = None
                self.token = token
                self.acquired_by_me = True
                self.lost = False
                self.last_extend_time = time.monotonic()
                
                logger.info(
                    f"🔐 Lock acquired: {self.lock_key.replace('lock:', '')} ({self.expire}s)"
                )
                return True

            self._attempt_token = None      # genuinely held by another instance
            logger.warning(f"Could not acquire Redis lock (held): {self.lock_key}")
            return False 
        except asyncio.TimeoutError:
            logger.error(f"Timeout acquiring lock {self.lock_key} after {timeout}s")
            self.error = True
            return False
        except Exception as e:
            logger.error(f"Redis lock acquisition failed: {e}")
            self.error = True
            return False

    async def extend(self, timeout: float = 3.0) -> bool:
        client = self._client()
        if not self.token or not client or not self.acquired_by_me:
            self.lost = True
            return False
        try:
            result = await asyncio.wait_for(
                cast(Awaitable[Any], client.eval(
                    self.EXTEND_LUA,
                    1,
                    self.lock_key,
                    self.token,
                    str(self.expire),
                )),
                timeout=timeout,
            )
            if result:
                self.last_extend_time = time.monotonic()
                if cfg.DEBUG_MODE:
                    logger.debug(f"Extended Redis lock: {self.lock_key} (now {self.expire}s)")
                return True
            else:
                logger.warning("Lock lost during extend (token mismatch or key missing)")
                self.lost = True
                self.acquired_by_me = False
                return False
                
        except asyncio.TimeoutError:
            logger.error(f"Timeout extending lock {self.lock_key} after {timeout}s")
            self.lost = True
            self.acquired_by_me = False
            return False
        except Exception as e:
            logger.error(f"Error extending Redis lock: {e}")
            self.lost = True
            self.acquired_by_me = False
            return False

    @classmethod
    def get_lock_extend_interval(cls) -> int:    
        extend_at = int(cfg.REDIS_LOCK_EXPIRY * 0.7)
        return max(60, min(extend_at, 540)) 

    def should_extend(self) -> bool:     
        if not self.acquired_by_me or self.lost:
            return False

        extend_threshold = self.__class__.get_lock_extend_interval()       
        elapsed = time.monotonic() - self.last_extend_time 
        should_extend = elapsed >= extend_threshold
        
        if cfg.DEBUG_MODE and should_extend:
            logger.debug(
                f"Lock extension eligible | "
                f"Elapsed: {elapsed:.0f}s | "
                f"Threshold: {extend_threshold}s"
            )
        
        return should_extend
   
    async def release(self, timeout: float = 3.0) -> None:
        client = self._client()
        if not self.token or not client or not self.acquired_by_me:
            return
        try:
            result = await asyncio.wait_for(
                cast(Awaitable[Any], client.eval(
                    self.RELEASE_LUA, 1, self.lock_key, self.token,
                )),
                timeout=timeout,
            )
            if result:
                logger.info(f"🔏 Lock released: {self.lock_key.replace('lock:', '')}")
                self.acquired_by_me = False
                self.token = None
            else:
                logger.warning(
                    f"Lock release failed (token mismatch): {self.lock_key} | "
                    f"Lock was stolen or lost"
                )
                self.lost = True
                self.acquired_by_me = False
    
        except asyncio.TimeoutError:
            logger.error(f"Timeout releasing lock {self.lock_key} after {timeout}s")
            self.lost = True
            self.acquired_by_me = False
        except Exception as e:
            logger.error(f"Error releasing Redis lock: {e}")
            self.lost = True
            self.acquired_by_me = False
    
        finally:
            self.token = None

    def __repr__(self) -> str:
        status = "HELD" if self.acquired_by_me else ("LOST" if self.lost else "RELEASED")
        token_display = self.token[:8] + "..." if self.token else "None"
        return f"RedisLock({self.lock_key}:{status}:{token_display})"

class TokenBucket:
    def __init__(self, rate: int, burst: int):
        self.rate = rate
        self.burst = burst
        self.tokens = float(burst)
        self.last_update = time.monotonic()
        self.lock = asyncio.Lock()

    async def acquire(self) -> None:
        while True:
            async with self.lock:
                now = time.monotonic()
                elapsed = now - self.last_update
                self.tokens = min(self.burst, self.tokens + elapsed * (self.rate / 60))
                self.last_update = now
                if self.tokens >= 1:
                    self.tokens -= 1
                    return
                wait_time = (1 - self.tokens) / (self.rate / 60)
            await asyncio.sleep(wait_time)

