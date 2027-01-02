from __future__ import annotations
import logging
import aot_bridge
import os
import sys
import time
import asyncio
import signal
import uuid
import argparse
import psutil
import gc
import hashlib

from typing import Dict, Any, Optional, Tuple, Set, List, Sequence, Callable, Awaitable, cast 

from datetime import datetime, timezone
import numpy as np
from bot_config import (
    Constants, TRACE_ID, PAIR_ID, cfg, logger, logger_main,
    format_ist_time, MEMORY_CHECK_INTERVAL_PAIRS, validate_runtime_config,
    json_dumps, json_loads, JSON_BACKEND, shutdown_event, __version__, BtcMacroContext,
    ClusterContext, BiasContext,
)
from fetcher import (
    SessionManager, DataFetcher, PriceData, parse_candles_to_numpy,
    get_last_closed_index_from_array,
)
from indicators import (
    get_utc_date_key, should_reset_daily_state, warmup_if_needed,
    _normalize_samples, _prune_stale_samples, _oi_funding_gate_reason,
    calculate_gaussian_trend_numpy, calculate_ichimoku_numpy,
    calculate_gaussian_45m_maps_numpy,
)
from state import (
    _blanket_reset_pair, _clear_all_redis_states, _redis_key_inventory, build_products_map_from_cfg,
    RedisKeyPrefix, RedisStateStore, RedisLock, _rc, format_outcome_totals,
)
from gates import GateResult, compute_confluence_score, osc_free_open, mtf_sr_filters_open, pdhl_filters_open, _eval_gate, _resolve_pair_outcomes
import mtf_sr
import pdhl
import threshold_engine as engine
from brain_engine import BrainEngine
from brain_helpers import KILL_SWITCH_KEY, kill_switch_mode, record_kill_switch_shadow

_ALERT_ONLY_MODE: bool = False

from feedback import load_open_positions, poll_feedback, release_closed_auto_positions

from alerts import (
    TelegramQueue, _eval_alerts, _apply_and_dispatch_alerts, escape_markdown_v2,
    DEDUP_STATS, reset_dedup_stats, DLQ_STATS, reset_dlq_stats, replay_telegram_dlq, format_dedup_summary,
    send_trade_close_notices, _record_counterfactual_block, send_pullback_watch, send_pullback_trigger, send_reversal_trigger, flush_pullback_watch, send_hidden_div_headsup, send_mtf_sr_triggers,
    send_blocked_confirm_notices,
    send_shadow_alert_notice,
    MTF_SR_STATE, mtf_sr_params,
)
from alert_registry import ALERT_KEYS, BUY_ALERT_KEYS, keys_for, is_own_book_key
from elliott_alerts import run_elliott_scan

_pair_eval_counter = 0
MTF_FETCH_CHUNK = 1500             # candles per history request
MTF_CHART_OVERLAP = 100            # older and live 15m candles overlap by this many
STALE_NOTICE_COOLDOWN_SEC = 7200   # repeat a stale-candle Telegram notice at most every 2h
_CLUSTER_CACHE_MISS = object()

LAST_CANDLE_OK_THIS_RUN: Dict[str, int] = {}
ELLIOTT_RUN_STATS: Dict[str, int] = {}   # last run_elliott_scan() stats, read by run_once() for the RUN COMPLETE line

def build_candle_freshness(pairs: Sequence[str], merged: Dict[str, int], this_run: Dict[str, int], now: int, stale_after_sec: int) -> Dict[str, Any]:
    """Per-pair last-successful-candle block for the structured run summary."""
    out: Dict[str, Any] = {}
    stale: List[str] = []
    for pair in pairs:
        ts = merged.get(pair)
        if ts is None:
            out[pair] = {"ts": None, "ist": None, "age_min": None,
                         "this_run": False, "status": "NEVER"}
            stale.append(pair)
            continue
        age = max(0, now - int(ts))
        status = "STALE" if age > stale_after_sec else "OK"
        if status == "STALE":
            stale.append(pair)
        out[pair] = {
            "ts": int(ts),
            "ist": format_ist_time(int(ts), "%d-%m-%Y %H:%M IST"),
            "age_min": round(age / 60, 1),
            "this_run": pair in this_run,
            "status": status,
        }
    return {"pairs": out, "stale": stale}

def _sync_signal_handler(sig: int, frame: Any) -> None:
    logger.warning(f"Received signal {sig}, initiating async shutdown...")
    try:
        loop = asyncio.get_running_loop()
        loop.call_soon_threadsafe(shutdown_event.set)
    except RuntimeError:
        pass

signal.signal(signal.SIGTERM, _sync_signal_handler)
signal.signal(signal.SIGINT, _sync_signal_handler)

_STARTUP_BANNER_PRINTED = False
def print_startup_banner_once() -> None:
    global _STARTUP_BANNER_PRINTED
    if _STARTUP_BANNER_PRINTED:
        return
    _STARTUP_BANNER_PRINTED = True
    logger.info(
        f"📡 Bot v{__version__} | Pairs: {len(cfg.PAIRS)} | Workers: {cfg.MAX_PARALLEL_FETCH} | "
        f"Timeout: {cfg.RUN_TIMEOUT_SECONDS}s | Redis Lock: {cfg.REDIS_LOCK_EXPIRY}s | "
        f"🧠 Brain: {'ON' if getattr(cfg, 'ENABLE_BRAIN', False) else 'OFF'} | "
        f"Shadow: {'ON' if getattr(cfg, 'BRAIN_SHADOW_MODE', True) else 'OFF'} | "
        f"Auto-apply: {'ON' if getattr(cfg, 'BRAIN_AUTO_APPLY_DYNAMIC_WEIGHTS', False) else 'OFF'} | "
        f"Auto-disable: {'ON' if getattr(cfg, 'BRAIN_AUTO_DISABLE_ENABLED', True) else 'OFF'} | "
        f"Primary metric: {getattr(cfg, 'OUTCOME_PRIMARY_METRIC', 'mfe')}"
    )
print_startup_banner_once()

def get_trigger_timestamp() -> int:
    trigger_ts_str = os.getenv("TRIGGER_TIMESTAMP")
    if trigger_ts_str:
        try:
            trigger_ts = int(trigger_ts_str)
            now = int(time.time())
            if abs(now - trigger_ts) > 600:
                logger.warning(f"TRIGGER_TIMESTAMP ({trigger_ts}) is >10 min from now ({now}), using current time")
                return now
            logger.debug(f"Using TRIGGER_TIMESTAMP from env: {trigger_ts}")
            return trigger_ts
        except (ValueError, TypeError):
            logger.warning(f"Invalid TRIGGER_TIMESTAMP: {trigger_ts_str}, using current time")
    
    return int(datetime.now(timezone.utc).timestamp())

async def _load_pdhl(state_db: RedisStateStore, parsed_cache: Dict[str, Any], reference_time: int) -> None:
    """Fill pdhl.SETUPS for this run. Zones are built once per pair and UTC day and cached; later
    runs only read them. Setup states are saved when they change. One batched read, at most two
    batched writes. A pair without clean data raises nothing. Never raises."""
    pdhl.SETUPS.clear()
    if not cfg.ENABLE_PDHL_RETEST_ALERTS:
        return
    try:
        signal_open = reference_time // pdhl.BAR_SEC * pdhl.BAR_SEC - pdhl.BAR_SEC
        day = signal_open // pdhl.DAY_SEC
        width = float(cfg.PDHL_ZONE_ATR)
        keys = {p: f"pdhl:v{pdhl.CACHE_SCHEMA}:{width:g}:{p}:{day}" for p in parsed_cache}
        states = {p: f"pdhl_state:{p}" for p in parsed_cache}
        got = await state_db.batch_get_metadata(list(keys.values()) + list(states.values()))
        # Yesterday's daily candle may still be settling right after midnight: use, do not cache yet.
        settled = reference_time % pdhl.DAY_SEC >= Constants.DAILY_CACHE_SETTLE_SEC
        new_levels: Dict[str, str] = {}
        new_states: Dict[str, str] = {}
        hits = built = invalid = unavailable = 0
        for pair, (d15, _, daily) in parsed_cache.items():
            if d15 is None:
                unavailable += 1
                continue
            found: Any = np.flatnonzero(d15.ts == signal_open)
            levels = None
            raw = got.get(keys[pair])
            if raw:
                try:
                    levels = pdhl.levels_from_json(raw, day)
                    hits += 1
                except (ValueError, KeyError, TypeError):
                    invalid += 1
            if levels is None and daily is not None:
                levels = pdhl.build_levels(daily, d15.high, d15.low, d15.close, d15.ts, day, width)
                if levels is not None:
                    built += 1
                    if settled:
                        new_levels[keys[pair]] = pdhl.levels_to_json(levels)
            if levels is None or found.size != 1:
                unavailable += 1
                continue
            i = int(found[0])
            setup: Dict[str, Any] = {"ts": signal_open, "levels": levels}
            record: Dict[str, Any] = {"day": day}
            for side in ("buy", "sell"):
                s = pdhl.scan(d15.open, d15.high, d15.low, d15.close, d15.ts, i, levels, side == "buy")
                setup[side] = s
                bot, top = levels.zone(side == "buy")
                record[side] = {"status": s.status, "bot": bot, "top": top,
                                "breakout_ts": s.breakout_ts, "invalid_ts": s.invalid_ts}
            pdhl.SETUPS[pair] = setup
            text = json_dumps(record)
            if got.get(states[pair]) != text:
                new_states[states[pair]] = text
        if new_levels:
            await state_db.batch_set_metadata(new_levels, ttl=2 * pdhl.DAY_SEC)
        if new_states:
            await state_db.batch_set_metadata(new_states, ttl=2 * pdhl.DAY_SEC)
        logger.info(f"📏 PDH/PDL zones: {hits} cache hit | {built} built | {invalid} invalid cache | "
                    f"{unavailable} unavailable | {len(new_states)} setup state(s) changed")
    except Exception as e:
        pdhl.SETUPS.clear()
        logger.warning(f"PDH/PDL unavailable this run: {e!r}")

async def _fetch_mtf_bars(fetcher: DataFetcher, symbol: str, resolution: str, sec: int, count: int,
                          end_time: int) -> Optional[mtf_sr.Bars]:
    """Up to `count` candles before `end_time`, asked for in pieces of MTF_FETCH_CHUNK. None when
    any piece fails; a piece from before the pair was listed is just empty."""
    requests = []
    for done in range(0, count, MTF_FETCH_CHUNK):
        requests.append(fetcher.fetch_candles(
            symbol, resolution, min(MTF_FETCH_CHUNK, count - done), end_time - done * sec))
    parts = []
    for response in await asyncio.gather(*requests):
        if not isinstance(response, dict):
            return None
        result = response.get("result") or {}
        if "t" in result and not result["t"]:
            continue
        data = parse_candles_to_numpy(response, label=f"{symbol} {resolution}")
        if data is None:
            return None
        parts.append((data.open, data.high, data.low, data.close, data.ts.astype(np.int64)))
    if not parts:
        return None
    o, h, l, c, ts = (np.concatenate(columns) for columns in zip(*parts))
    ts, first = np.unique(ts, return_index=True)              # sorted; the pieces overlap a little
    return o[first], h[first], l[first], c[first], ts

async def _load_mtf_sr_chart(fetcher: DataFetcher, symbols: List[str], signal_open: int,
                             chart_bars: int) -> None:
    """The 15m candles between the chart's first one and the ones the bot already evaluates. A pair
    whose older candles cannot be read falls back to the shorter history. Never raises."""
    have = Constants.FETCH_LIMIT_15M - MTF_CHART_OVERLAP
    if chart_bars <= Constants.FETCH_LIMIT_15M:
        return

    async def load(symbol: str) -> bool:
        try:
            bars = await _fetch_mtf_bars(
                fetcher, symbol, "15", mtf_sr.BAR_SEC, chart_bars - have,
                signal_open - have * mtf_sr.BAR_SEC)
            if bars is not None:
                mtf_sr.OLDER_15M[symbol] = bars
                return True
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(f"[{symbol}] MTF S/R older 15m candles failed: {exc!r}")
        return False

    ok = await asyncio.gather(*[load(s) for s in symbols])
    if not all(ok):
        logger.warning(f"MTF S/R: {ok.count(False)} pair(s) without older 15m candles, "
                       f"zones use about {Constants.FETCH_LIMIT_15M} candles")

async def _load_mtf_sr(fetcher: DataFetcher, state_db: RedisStateStore, symbols: List[str],
                       reference_time: int) -> None:
    """Fill mtf_sr.HTF_PIVOTS for this run. The 1H / 4H pivots of a pair are built once per 1H / 4H
    candle and cached; other runs only read them. One batched read and one batched write. A pair
    missing an enabled timeframe raises no S/R events and no zone block this run. Also fills
    mtf_sr.OLDER_15M when the chart is longer than the 15m history the bot evaluates. Never raises."""
    mtf_sr.HTF_PIVOTS.clear()
    mtf_sr.OLDER_15M.clear()
    MTF_SR_STATE.clear()
    try:
        params = mtf_sr_params()
        higher = [tf for tf in params.timeframes if tf != mtf_sr.TF_15M]
        signal_open = reference_time // mtf_sr.BAR_SEC * mtf_sr.BAR_SEC - mtf_sr.BAR_SEC
        chart_bars = int(cfg.MTF_SR_CHART_BARS)
        await _load_mtf_sr_chart(fetcher, symbols, signal_open, chart_bars)
        if not higher:
            return
        version = f"v{mtf_sr.CACHE_SCHEMA}:{params.left}:{params.right}:{params.atr_len}"
        keys: Dict[Tuple[str, str], Tuple[str, int]] = {}
        limits = {tf: mtf_sr.htf_limit(tf, chart_bars) for tf in higher}
        for tf in higher:
            # HTF candles closed when the signal candle opened: nothing forming can get in.
            anchor = signal_open // mtf_sr.TF_SEC[tf] * mtf_sr.TF_SEC[tf]
            for symbol in symbols:
                size = "" if limits[tf] == mtf_sr.HTF_HISTORY[tf] else f":{limits[tf]}"
                keys[(symbol, tf)] = (f"mtfsr:{version}:{symbol}:{tf}:{anchor}{size}", anchor)
        cached = await state_db.batch_get_metadata([k for k, _ in keys.values()])
        misses: List[Tuple[str, str]] = []
        for (symbol, tf), (key, _) in keys.items():
            raw = cached.get(key)
            try:
                if raw:
                    mtf_sr.HTF_PIVOTS.setdefault(symbol, {})[tf] = mtf_sr.pivots_from_json(raw, tf)
                    continue
            except (ValueError, KeyError, TypeError):
                pass
            misses.append((symbol, tf))

        async def build(symbol: str, tf: str) -> Optional[str]:
            try:
                sec, anchor = mtf_sr.TF_SEC[tf], keys[(symbol, tf)][1]
                bars = await _fetch_mtf_bars(
                    fetcher, symbol, mtf_sr.HTF_RESOLUTION[tf], sec, limits[tf], anchor)
                if bars is None:
                    return None
                _, high, low, close, ts = bars
                # gaps are kept, as the script keeps them; only a missing last candle is fatal
                end = int(np.searchsorted(ts, anchor - sec, side="right"))
                if end < mtf_sr.MIN_HTF_BARS or ts[end - 1] != anchor - sec:
                    return None
                found = await asyncio.to_thread(
                    mtf_sr.pivots, high[:end], low[:end], close[:end], ts[:end], tf, params)
                mtf_sr.HTF_PIVOTS.setdefault(symbol, {})[tf] = found
                return mtf_sr.pivots_to_json(found)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(f"[{symbol}] MTF S/R {tf} history failed: {exc!r}")
                return None

        built = await asyncio.gather(*[build(s, tf) for s, tf in misses])
        fresh = {keys[m][0]: value for m, value in zip(misses, built) if value}
        if fresh:
            # The anchor in the key decides what is current; the TTL only cleans up.
            await state_db.batch_set_metadata(fresh, ttl=2 * mtf_sr.TF_SEC[mtf_sr.TF_4H])
        parts = []
        for tf in higher:
            asked = sum(1 for _, t in misses if t == tf)
            ok = sum(1 for (_, t), v in zip(misses, built) if t == tf and v)
            parts.append(f"{tf} cached {len(symbols) - asked}, built {ok}, unavailable {asked - ok}")
        logger.info("📐 MTF S/R pivots: " + " | ".join(parts))
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        logger.warning(f"MTF S/R: higher-timeframe pivots unavailable this run: {exc!r}")

async def evaluate_pair_and_alert(pair_name: str, data_15m: PriceData, data_5m: PriceData,
    data_daily: Optional[Dict[str, np.ndarray]], sdb: RedisStateStore, telegram_queue: TelegramQueue, correlation_id: str,
    reference_time: int, fetcher: DataFetcher, symbol: str,
    alerts_sent_ref: Optional[List[int]] = None,
    alerts_sent_lock: Optional[asyncio.Lock] = None,
    max_alerts_per_run: int = cfg.MAX_ALERTS_PER_RUN,
    oi_gate_data: Optional[Dict[str, Dict[str, Any]]] = None,
    macro_context: Optional[BtcMacroContext] = None,
    cluster_context: Optional[ClusterContext] = None,
    bias_context: Optional[BiasContext] = None,
    gate_cache: Optional[Dict[str, Any]] = None,
    calibration_curves: Optional[Dict[str, Any]] = None,
    ml_market_state_model: Optional[Dict[str, Any]] = None,
    ml_calibration_curve: Optional[Dict[str, Any]] = None,
    brain_engine: Optional[Any] = None,
    disabled_alert_keys_run: Optional[Set[str]] = None,
    pair_thresholds_run: Optional[Dict[str, float]] = None,
    open_positions_run: Optional[List[Dict[str, Any]]] = None,
    kill_switch_active_run: bool = False,
    last_processed_candles_run: Optional[Dict[str, Optional[int]]] = None,
) -> Optional[Tuple[str, Dict[str, Any], Optional[Any]]]:

    logger_pair = logging.getLogger(f"macd_bot.{pair_name}.{correlation_id}")
    pair_oi = (oi_gate_data or {}).get(pair_name)
    PAIR_ID.set(pair_name)

    cached = gate_cache.get(pair_name, _CLUSTER_CACHE_MISS) if gate_cache is not None else _CLUSTER_CACHE_MISS

    # ── Outcome resolution runs for EVERY pair, every run ──
    # It only needs the candle array and i15 — a GateResult is not required.
    # Running it before the gate lets a pre-pass failure (or a missing cache
    # entry) still resolve the pair's pending outcomes instead of starving them.
    i15_for_resolve = get_last_closed_index_from_array(data_15m.ts, 15, reference_time, pair_name)
    if i15_for_resolve is not None and i15_for_resolve >= Constants.MIN_CLOSED_CANDLES_15M:
        LAST_CANDLE_OK_THIS_RUN[pair_name] = int(data_15m.ts[i15_for_resolve])
        await _resolve_pair_outcomes(pair_name, data_15m, i15_for_resolve, sdb, logger_pair, data_5m)

    gr: GateResult
    if cached is not _CLUSTER_CACHE_MISS:
        if isinstance(cached, tuple):
            pair_n, summary = cast(Tuple[str, Dict[str, Any]], cached)
            return pair_n, summary, None


        if cached is None:
            return None
        gr = cast(GateResult, cached)
    else:
        gr_result = await _eval_gate(
            pair_name, data_15m, data_5m, data_daily, sdb,
            correlation_id, reference_time, pair_oi,
            resolve_outcomes=False
        )
        if gr_result is None:
            return None
        if isinstance(gr_result, tuple):
            pair_n, summary = cast(Tuple[str, Dict[str, Any]], gr_result)
            return pair_n, summary, None
        gr = cast(GateResult, gr_result)

    reversal_eligible = (
        (cfg.ENABLE_STRONG_REVERSAL_ALERT
         or cfg.ENABLE_FIB_REVERSAL_ALERT
         or cfg.EMA21_RETEST_ENABLED or cfg.VWAP_RETEST_ENABLED
         or cfg.DYNAMIC_FLOW_RETEST_ENABLED or cfg.CIRRUS_RETEST_ENABLED
         or cfg.ENABLE_HIDDEN_DIV_ALERT
         or cfg.ENABLE_TRENDLINE_ALERTS)
        and (gr.buy_trend_common_relaxed or gr.sell_trend_common_relaxed
             or gr.early_trend_buy or gr.early_trend_sell)
    ) or bool(
        (gr.pbt_confirm_buy and gr.buy_trend_common_relaxed)
        or (gr.pbt_confirm_sell and gr.sell_trend_common_relaxed)
    )
    # Families configured without the oscillator group keep the pair in evaluation on their own.
    osc_free_buy, osc_free_sell = osc_free_open(gr.buy_relaxed_no_osc, gr.sell_relaxed_no_osc)
    mtf_buy, mtf_sell = mtf_sr_filters_open(pair_name, gr.i15)
    mtf_buy, mtf_sell = mtf_buy and gr.is_green, mtf_sell and gr.is_red
    pd_buy, pd_sell = pdhl_filters_open(pair_name, gr.i15)
    pd_buy, pd_sell = pd_buy and gr.is_green, pd_sell and gr.is_red
    gate_passed = (gr.buy_common or gr.sell_common or reversal_eligible or osc_free_buy or osc_free_sell
                   or mtf_buy or mtf_sell or pd_buy or pd_sell)
    buy_side = gr.buy_common or gr.buy_trend_common or gr.buy_trend_common_relaxed or osc_free_buy or mtf_buy or pd_buy
    # EARLY_REVERSAL_MODE: pair is only here because of the early path (no normal gate is open).
    # Both early sides true is ambiguous (cannot happen for a green/red candle): no early handling then.
    _early_pair_only = bool(
        cfg.EARLY_REVERSAL_MODE != "off"
        and not (gr.buy_common or gr.sell_common or gr.buy_trend_common_relaxed or gr.sell_trend_common_relaxed)
        and (gr.early_trend_buy != gr.early_trend_sell)
    )

    confluence_score_buy: Optional[float] = None
    confluence_total_buy: Optional[float] = None
    confluence_votes_buy: Optional[Dict[str, bool]] = None
    confluence_score_sell: Optional[float] = None
    confluence_total_sell: Optional[float] = None
    confluence_votes_sell: Optional[Dict[str, bool]] = None

    if cfg.ENABLE_CONFLUENCE_GATE and gate_passed:
        score_buy, total_buy, votes_buy = compute_confluence_score(gr, is_buy=True)
        score_sell, total_sell, votes_sell = compute_confluence_score(gr, is_buy=False)
        confluence_score_buy, confluence_total_buy, confluence_votes_buy = score_buy, total_buy, votes_buy
        confluence_score_sell, confluence_total_sell, confluence_votes_sell = score_sell, total_sell, votes_sell

        if _early_pair_only:
            buy_side = bool(gr.early_trend_buy)
        score, total = (score_buy, total_buy) if buy_side else (score_sell, total_sell)
        abs_floor = cfg.CONFLUENCE_MIN_ABS_SCORE
        if getattr(cfg, "ENABLE_PAIR_THRESHOLDS", False):
            pair_floor = (
                pair_thresholds_run.get(pair_name) if pair_thresholds_run is not None
                else await sdb.get_pair_threshold(pair_name)
            )
            if pair_floor is not None:
                abs_floor = pair_floor
        pct_floor = total * (cfg.CONFLUENCE_MIN_PCT / 100.0)
        required = max(pct_floor, abs_floor)
        # Shadow early-reversal pairs must reach alert evaluation even below the confluence floor,
        # so the Brain records what those trades would have done (nothing is sent in shadow mode).
        if score < required and not (_early_pair_only and cfg.EARLY_REVERSAL_MODE == "shadow"):

            logger_pair.debug(
                f"[{pair_name}] Confluence gate blocked: {score:.1f}/{total:.1f} weighted score "
                f"(need {required:.1f}, pct-floor={pct_floor:.1f}, "
                f"abs-floor={abs_floor:.1f}) — skipping Phase-2 indicators"
            )
            # Shadow-track what this gate blocks. Live behaviour is unchanged:
            # nothing is dispatched, the pair is still reset and returned below.
            if (
                getattr(cfg, "SHADOW_TRACK_CONFLUENCE_BLOCKS", True)
                and cfg.ENABLE_BRAIN and cfg.BRAIN_SHADOW_MODE
                and not cfg.DRY_RUN_MODE
            ):
                try:
                    _lp_kw: Dict[str, Any] = {}
                    if last_processed_candles_run is not None:
                        _lp_kw["last_processed"] = last_processed_candles_run.get(pair_name)
                    _sh = await _eval_alerts(
                        gr, data_5m, data_daily, reference_time, sdb, correlation_id,
                        logger_pair, disabled_alert_keys=disabled_alert_keys_run, **_lp_kw,
                    )
                    if isinstance(_sh, tuple) and len(_sh) == 3 and isinstance(_sh[0], dict) and _sh[2]:
                        _sh_ctx, _sh_raw = _sh[0], list(_sh[2])[:cfg.MAX_ALERTS_PER_PAIR]
                        _sh_scores: Dict[str, Tuple[Optional[float], Optional[float], Optional[Dict[str, bool]]]] = {}
                        _sh_blocked: List[Tuple[str, str, str]] = []
                        for _t, _e, _k in _sh_raw:
                            _own = (
                                (score_buy, total_buy, votes_buy) if _k in BUY_ALERT_KEYS
                                else (score_sell, total_sell, votes_sell)
                            )
                            _own_req = max((_own[1] or 0.0) * (cfg.CONFLUENCE_MIN_PCT / 100.0), abs_floor)
                            if _own[0] is not None and _own[0] < _own_req:
                                _sh_blocked.append((_t, _e, _k))
                                _sh_scores[_k] = _own
                        if _sh_blocked:
                            await _record_counterfactual_block(
                                sdb, pair_name, _sh_blocked, gr.ts_curr, gr.close_curr,
                                block_reason="confluence_gate",
                                confluence_scores=_sh_scores,
                                effective_score=score, effective_required=required,
                                gr=gr, context=_sh_ctx, logger_pair=logger_pair,
                            )
                except Exception as _sh_err:
                    logger_pair.debug(f"[{pair_name}] Early-gate shadow tracking failed: {_sh_err}")
            await _blanket_reset_pair(sdb, pair_name, logger_pair)
            return pair_name, {
                "state": "NO_SIGNAL",
                "ts": int(time.time()),
                "summary": {
                    "alerts": 0,
                    "future_cloud": "green" if gr.cloud_up else "red" if gr.cloud_down else "neutral",
                    "hist_rma": 0.0,
                    "suppression": f"Confluence gate: {score:.1f}/{total:.1f} weighted score, need {required:.1f}"
                }
            }, None

    if cfg.ENABLE_OI_FUNDING_FILTER and not cfg.ENABLE_CONFLUENCE_GATE and gate_passed:
        if pair_oi is not None:
            oi_reason = _oi_funding_gate_reason(
                pair_oi.get("oi_now"), pair_oi.get("oi_history", []),
                pair_oi.get("funding"), pair_oi.get("funding_history", []), is_buy=buy_side,
                oi_usd_now=pair_oi.get("oi_usd_now"),
                price_now=pair_oi.get("price_now"), price_history=pair_oi.get("price_history", []),
            )
            if oi_reason is not None:
                logger_pair.info(f"[{pair_name}] {oi_reason}")
                fetcher.fetch_stats["oi_funding_blocks"] += 1
                await _blanket_reset_pair(sdb, pair_name, logger_pair)
                return pair_name, {
                    "state": "NO_SIGNAL",
                    "ts": int(time.time()),
                    "summary": {
                        "alerts": 0,
                        "future_cloud": "green" if gr.cloud_up else "red" if gr.cloud_down else "neutral",
                        "hist_rma": 0.0,
                        "suppression": oi_reason
                    }
                }, None

    # _apply_and_dispatch_alerts requires non-Optional refs; bind them here so
    # callers that omit them (or pass None) still get a usable default.
    if alerts_sent_ref is None:
        alerts_sent_ref = []
    if alerts_sent_lock is None:
        alerts_sent_lock = asyncio.Lock()
    try:  
        if last_processed_candles_run is not None:
            last_processed = last_processed_candles_run.get(pair_name)
        else:
            last_processed = await sdb.get_last_processed_candle_ts(pair_name)
        
        alert_result = await _eval_alerts(
            gr, data_5m, data_daily, reference_time, sdb, correlation_id, logger_pair,
            disabled_alert_keys=disabled_alert_keys_run,
            last_processed=last_processed,
        )
        if alert_result is None:
            return None

        # Reserved: RuntimeError path inside _eval_alerts returns a 2-tuple
        # (pair_name, summary_dict). Surface it as a non-dispatched result.
        if len(alert_result) == 2:
            pair_n, summary = cast(Tuple[str, Dict[str, Any]], alert_result)
            return pair_n, summary, None

        # 3-tuple: either the successful (Dict, Dict, List) shape, or the
        # (str, Dict, None) error shape. Only the success shape is dispatched.
        first = alert_result[0]
        if not isinstance(first, dict):
            return cast(Tuple[str, Dict[str, Any], Optional[Any]], alert_result)

        context, conditional_states, raw_alerts = cast(
            Tuple[Dict[str, Any], Dict[str, bool], List[Tuple[str, str, str]]],
            alert_result,
        )
        if cfg.ENABLE_PULLBACK_CONTINUATION:
            await send_pullback_watch(context, gr, sdb, telegram_queue, logger_pair)
        if cfg.PBT_SEND_TRIGGER:
            await send_pullback_trigger(context, gr, sdb, telegram_queue, logger_pair)
        if cfg.ENABLE_HIDDEN_DIV_ALERT:
            await send_hidden_div_headsup(context, gr, sdb, telegram_queue, logger_pair)
        if cfg.REVERSAL_TRIGGER_MODE != "off":
            await send_reversal_trigger(context, gr, sdb, telegram_queue, logger_pair, raw_alerts)
        if cfg.PBT_SEND_BLOCK_NOTICE:
            await send_blocked_confirm_notices(context, gr, sdb, telegram_queue, logger_pair)
        return await _apply_and_dispatch_alerts(
            gr, context, conditional_states, raw_alerts, sdb, telegram_queue, fetcher, symbol,
            correlation_id, logger_pair, alerts_sent_ref, alerts_sent_lock, max_alerts_per_run,
            data_5m,
            confluence_score_buy=confluence_score_buy,
            confluence_total_buy=confluence_total_buy,
            confluence_votes_buy=confluence_votes_buy,
            confluence_score_sell=confluence_score_sell,
            confluence_total_sell=confluence_total_sell,
            confluence_votes_sell=confluence_votes_sell,
            macro_context=macro_context,
            cluster_context=cluster_context,
            bias_context=bias_context,
            calibration_curves=calibration_curves,
            ml_market_state_model=ml_market_state_model,
            ml_calibration_curve=ml_calibration_curve, 
            brain_engine=brain_engine,
            batch_mode=getattr(cfg, "ENABLE_BATCHED_ALERTS", True),
            pair_thresholds=pair_thresholds_run,
            open_positions_run=open_positions_run,
            last_processed=last_processed,
            kill_switch_active_run=kill_switch_active_run,
        )       
    finally:
        PAIR_ID.set("")
        global _pair_eval_counter
        _pair_eval_counter += 1
        if _pair_eval_counter % MEMORY_CHECK_INTERVAL_PAIRS == 0:
            try:
                process = psutil.Process()
                current_memory_mb = process.memory_info().rss / 1024 / 1024
                memory_limit_mb = cfg.MEMORY_LIMIT_BYTES / 1024 / 1024
                if current_memory_mb > (memory_limit_mb * 0.8):
                    logger_pair.warning(f"Memory spike: {current_memory_mb:.0f}MB / {memory_limit_mb:.0f}MB")
            except Exception as e:
                logger_pair.debug(f"Memory probe failed: {e}")

async def guarded_eval(task_data, state_db, telegram_queue, correlation_id, reference_time, fetcher,
                       alerts_sent_ref: Optional[List[int]] = None,
                       alerts_sent_lock: Optional[asyncio.Lock] = None,
                       max_alerts_per_run: int = cfg.MAX_ALERTS_PER_RUN,
                       oi_gate_data: Optional[Dict[str, Dict[str, Any]]] = None,
                       macro_context: Optional[BtcMacroContext] = None,
                       cluster_context: Optional[ClusterContext] = None,
                       bias_context: Optional[BiasContext] = None,
                       gate_cache: Optional[Dict[str, Any]] = None,
                       parsed_cache: Optional[Dict[str, Any]] = None,
                       calibration_curves: Optional[Dict[str, Any]] = None, 
                       ml_market_state_model: Optional[Dict[str, Any]] = None,
                       ml_calibration_curve: Optional[Dict[str, Any]] = None,
                       brain_engine: Optional[Any] = None,
                       disabled_alert_keys_run: Optional[Set[str]] = None,
                       pair_thresholds_run: Optional[Dict[str, float]] = None,
                       open_positions_run: Optional[List[Dict[str, Any]]] = None,
                       kill_switch_active_run: bool = False,
                       last_processed_candles_run: Optional[Dict[str, Optional[int]]] = None):
    p_name, symbol, candles = task_data                 
    try:
        pd_15m, pd_5m, data_daily = (parsed_cache or {}).get(p_name, (None, None, None))

        if pd_15m is None:
            logger_main.warning(f"Skipping {p_name}: 15m parse failed")
            return None
        
        if pd_5m is None:
            logger_main.warning(f"Skipping {p_name}: 5m parse failed")
            return None

        data_15m = pd_15m
        data_5m = pd_5m

        result = await evaluate_pair_and_alert(
            p_name, data_15m, data_5m, data_daily,
            state_db, telegram_queue, correlation_id, reference_time, fetcher, symbol,
            alerts_sent_ref, alerts_sent_lock, max_alerts_per_run,
            oi_gate_data=oi_gate_data,
            macro_context=macro_context,
            cluster_context=cluster_context,
            bias_context=bias_context,
            gate_cache=gate_cache,
            calibration_curves=calibration_curves,
            ml_market_state_model=ml_market_state_model,
            ml_calibration_curve=ml_calibration_curve,
            brain_engine=brain_engine,
            disabled_alert_keys_run=disabled_alert_keys_run,
            pair_thresholds_run=pair_thresholds_run,
            open_positions_run=open_positions_run,
            kill_switch_active_run=kill_switch_active_run,
            last_processed_candles_run=last_processed_candles_run,
        )
        return result
    except asyncio.CancelledError:
        logger_main.warning(f"Evaluation cancelled for {p_name}")
        raise
    
    except Exception as e:
        # exc_info=True: a bare "{e}" (often just a KeyError name) made
        # evaluation failures undiagnosable from the run log.
        logger_main.error(f"Error in {p_name} evaluation: {e!r}", exc_info=True)
        return None

async def _compute_directional_cluster(prepared_tasks: List[Tuple[str, str, Dict[str, Any]]], state_db: RedisStateStore, correlation_id: str, reference_time: int, oi_gate_data: Optional[Dict[str, Dict[str, Any]]], parsed_cache: Optional[Dict[str, Any]] = None) -> Tuple[Optional[ClusterContext], Dict[str, Any]]:
    """Pre-pass that returns both a ClusterContext and a gate cache mapping
    pair_name -> the full _eval_gate return value (GateResult | tuple | None)
    for every pair whose pre-pass ran cleanly. Phase 3 reuses the cache instead
    of recomputing the identical gate result. Pairs that errored out during
    parse/eval are omitted from the cache and re-evaluated in Phase 3."""
    parsed_cache = parsed_cache or {}
    semaphore = asyncio.Semaphore(cfg.EVAL_CONCURRENCY_LIMIT)

    async def _lean(task):
        p_name, symbol, candles = task
        async with semaphore:
            try:
                pd_15m, pd_5m, data_daily = parsed_cache.get(p_name, (None, None, None))
                if pd_15m is None or pd_5m is None:
                    return (None, p_name, _CLUSTER_CACHE_MISS)
                oi = oi_gate_data.get(p_name) if (oi_gate_data and cfg.ENABLE_OI_FUNDING_FILTER) else None
                gr = await _eval_gate(
                    p_name, pd_15m, pd_5m, data_daily, state_db, correlation_id, reference_time, oi,
                    resolve_outcomes=False,
                )
                if gr is None or isinstance(gr, tuple):
                    lean = None
                elif gr.confirmation_buy and gr.adx_ok:
                    lean = "buy"
                elif gr.confirmation_sell and gr.adx_ok:
                    lean = "sell"
                else:
                    lean = None
                return (lean, p_name, gr)
            except Exception as e:
                logger_main.debug(f"Cluster pre-pass eval failed for {p_name}: {e}")
                return (None, p_name, _CLUSTER_CACHE_MISS)

    total = len(prepared_tasks)
    if total == 0:
        return None, {}
    results = await asyncio.gather(*[_lean(t) for t in prepared_tasks])
    gate_cache: Dict[str, Any] = {}
    buy_count = sell_count = 0
    for lean, p_name, gr in results:
        if gr is not _CLUSTER_CACHE_MISS:
            gate_cache[p_name] = gr
        if lean == "buy":
            buy_count += 1
        elif lean == "sell":
            sell_count += 1
    return ClusterContext(
        buy_count=buy_count, sell_count=sell_count, total_pairs=total,
        buy_pct=buy_count / total, sell_pct=sell_count / total,
    ), gate_cache

async def compute_bias_context(prepared_tasks: List[Tuple[str, str, Dict[str, Any]]], reference_time: int, parsed_cache: Optional[Dict[str, Any]] = None) -> Optional[BiasContext]:
    """Pair-universe directional-bias pre-pass. Cosmetic only: feeds the bias line
    appended to every outgoing alert this run (cfg.ENABLE_BIAS_HEADER); never gates
    or filters an alert. See BiasContext docstring for the per-pair rule
    (any 2 of 3: last closed 45m close vs the 45m Gaussian line, 15m Ichimoku cloud
    + future cloud colour, 15m Gaussian line colour). The 45m vote is computed here
    whatever ENABLE_GAUSSIAN_45M_COMMON_FILTER says."""
    parsed_cache = parsed_cache or {}
    up = down = neutral = 0
    counted = 0

    for p_name, symbol, candles in prepared_tasks:
        try:
            pd_15m, _, _ = parsed_cache.get(p_name, (None, None, None))
            if pd_15m is None:
                continue

            i15 = get_last_closed_index_from_array(pd_15m.ts, 15, reference_time, p_name)
            if i15 is None or i15 < Constants.MIN_CLOSED_CANDLES_15M:
                continue
            price = float(pd_15m.close[i15])

            # ── 1) 45m Gaussian line: close of the last fully CLOSED 45m bar vs the line (colour ignored) ──
            # Computed here whatever ENABLE_GAUSSIAN_45M_COMMON_FILTER says (the gate only fills these maps
            # when that filter is on). Same function and same arrays as the gate, so a run that has both
            # reads the per-process memo, not a second calculation.
            g45_line, g45_close, g45_valid = calculate_gaussian_45m_maps_numpy(pd_15m.as_dict(), reference_time)
            if not bool(g45_valid[i15]):
                continue
            line45, close45 = float(g45_line[i15]), float(g45_close[i15])

            # ── 2) 15m Ichimoku cloud + future cloud colour ──
            ichi = calculate_ichimoku_numpy(
                pd_15m.high, pd_15m.low, pd_15m.close,
                cfg.BIAS_ICHIMOKU_CONVERSION_PERIODS, cfg.BIAS_ICHIMOKU_BASE_PERIODS,
                cfg.BIAS_ICHIMOKU_SPANB_PERIODS, cfg.BIAS_ICHIMOKU_DISPLACEMENT,
            )
            cloud_top = float(ichi['cloud_upper'][i15])
            cloud_bottom = float(ichi['cloud_lower'][i15])

            # ── 3) 15m Gaussian trend line colour ──
            if cfg.GAUSSIAN_SOURCE == 'hl2':
                g_src = (pd_15m.high + pd_15m.low) / 2.0
            elif cfg.GAUSSIAN_SOURCE == 'hlc3':
                g_src = (pd_15m.high + pd_15m.low + pd_15m.close) / 3.0
            else:
                g_src = pd_15m.close
            gauss = calculate_gaussian_trend_numpy(
                pd_15m.high, pd_15m.low, pd_15m.close, g_src,
                cfg.GAUSSIAN_PRESET, cfg.GAUSSIAN_LENGTH, cfg.GAUSSIAN_POLES,
                cfg.GAUSSIAN_ATR_LENGTH, cfg.GAUSSIAN_FIXED_MULTIPLIER,
                cfg.GAUSSIAN_ADAPTIVE_WIDTH, cfg.GAUSSIAN_EFFICIENCY_LENGTH,
                cfg.GAUSSIAN_TREND_MULTIPLIER, cfg.GAUSSIAN_CHOP_MULTIPLIER,
                cfg.GAUSSIAN_EFFICIENCY_SMOOTH,
            )

            # Missing price / 45m Gaussian / cloud -> the pair is skipped (not counted), never guessed.
            if (not np.isfinite(price) or not np.isfinite(line45) or not np.isfinite(close45)
                    or not np.isfinite(cloud_top) or not np.isfinite(cloud_bottom)):
                continue

            # A Gaussian line with no direction yet is neither green nor red (no vote).
            g_dir = int(gauss['trend_dir'][i15]) if bool(gauss['valid'][i15]) else 0

            # Each vote is up, down, or neither (45m close exactly on the line,
            # close inside the cloud / future cloud against the close, Gaussian flat).
            up_votes = (
                int(close45 > line45)
                + int(price > cloud_top and bool(ichi['future_green'][i15]))
                + int(g_dir == 1)
            )
            down_votes = (
                int(close45 < line45)
                + int(price < cloud_bottom and bool(ichi['future_red'][i15]))
                + int(g_dir == -1)
            )
            counted += 1
            if up_votes >= 2:
                up += 1
            elif down_votes >= 2:
                down += 1
            else:
                neutral += 1
        except Exception as e:
            logger_main.debug(f"Bias pre-pass failed for {p_name}: {e}")
            continue

    if counted == 0:
        return None

    return BiasContext(
        up_count=up, down_count=down, neutral_count=neutral, total_pairs=counted,
        up_pct=up / counted, down_pct=down / counted, neutral_pct=neutral / counted,
    )

class _Preloads:
    """Redis reads started early so they overlap the candle fetch, and collected
    at the spot where they used to run. A read that was not started (or whose
    result is not there) simply runs inline, so behaviour is unchanged; a read
    that failed re-raises at the collection point, inside the caller's own
    try/except."""

    def __init__(self) -> None:
        self._tasks: Dict[str, "asyncio.Future[Tuple[bool, Any]]"] = {}

    def start(self, name: str, factory: Callable[[], Awaitable[Any]]) -> None:
        async def _run() -> Tuple[bool, Any]:
            try:
                return True, await factory()
            except Exception as e:      # collected (and re-raised) in take()
                return False, e
        self._tasks[name] = asyncio.ensure_future(_run())

    async def take(self, name: str, factory: Callable[[], Awaitable[Any]]) -> Any:
        fut = self._tasks.pop(name, None)
        if fut is None:
            return await factory()
        ok, value = await fut
        if ok:
            return value
        raise value

    def cancel_all(self) -> None:
        for fut in self._tasks.values():
            fut.cancel()
        self._tasks.clear()

async def process_pairs_with_workers(fetcher: DataFetcher, products_map: Dict[str, dict],
    pairs_to_process: List[str], state_db: RedisStateStore, telegram_queue: TelegramQueue,
    correlation_id: str, lock: Optional[RedisLock], reference_time: int,
    alerts_sent_ref: Optional[List[int]] = None,
    alerts_sent_lock: Optional[asyncio.Lock] = None,
    max_alerts_per_run: int = cfg.MAX_ALERTS_PER_RUN) -> Tuple[List[Tuple[str, Dict[str, Any]]], List[str]]:

    # Narrow the Optional refs once here so the rest of the body (and the
    # dispatch_combined_alerts call in particular) can use them as non-Optional.
    if alerts_sent_ref is None:
        alerts_sent_ref = []
    if alerts_sent_lock is None:
        alerts_sent_lock = asyncio.Lock()

    deferred_pairs: List[str] = []
    memory_soft_stop = False
    soft_limit_ratio = cfg.MEMORY_SOFT_STOP_RATIO

    # ── Redis reads that do not depend on candle data: start them NOW so they
    # run during the candle fetch instead of one after another once it ends.
    # Each is collected (preloads.take) where it used to be read.
    preloads = _Preloads()
    _redis_ready = bool(state_db and not state_db.degraded and state_db._redis)
    _pending_scan: Dict[str, Any] = {}

    async def _scan_prefix(prefix: str) -> List[str]:
        # One SCAN walk serves both outcome_pending: and shadow_pending: lookups.
        # count=2000: SCAN walks the WHOLE keyspace for a MATCH, one round trip
        # per `count` keys, so a small count costs many round trips.
        client = state_db._redis
        if client is None:
            return []
        if "all" not in _pending_scan:
            async def _walk() -> List[str]:
                return [k async for k in client.scan_iter(match="*_pending:*", count=2000)]
            _pending_scan["all"] = asyncio.ensure_future(_walk())
        return [k for k in await _pending_scan["all"] if k.startswith(prefix)]

    async def _calibration_blob() -> Any:
        from brain import CALIBRATION_CURVES_KEY
        try:
            _calib_brain = BrainEngine(state_db)
            _refreshed = await _calib_brain.maybe_refresh_calibration(logger_main)
            if _refreshed is not None:
                return _refreshed   # the refresh already read/wrote it: no second GET
        except Exception as e:
            logger_main.warning(
                f"Calibration refresh step failed (continuing with existing curve): {e}"
            )
        return await state_db._safe_redis_op(
            lambda: _rc(state_db._redis).get(CALIBRATION_CURVES_KEY),
            2.0, "calibration_curves_runload",
        )
    async def _ml_blobs() -> Tuple[Any, Any]:
        from brain import MARKET_STATE_MODEL_KEY, ML_CALIBRATION_KEY
        return await asyncio.gather(
            state_db._safe_redis_op(
                lambda: _rc(state_db._redis).get(MARKET_STATE_MODEL_KEY),
                2.0, "ml_model_runload",
            ),
            state_db._safe_redis_op(
                lambda: _rc(state_db._redis).get(ML_CALIBRATION_KEY),
                2.0, "ml_calibration_runload",
            ),
        )
    async def _kill_switch_flag() -> bool:
        _ks_raw = await state_db._safe_redis_op(
            lambda: _rc(state_db._redis).exists(KILL_SWITCH_KEY),
            2.0, "kill_switch_poll_runload",
        )
        if _ks_raw is None:
            # _safe_redis_op swallows timeouts/errors and returns None; treat that as
            # "unknown" so the caller's fail-closed handler runs instead of reading it as "off".
            raise RuntimeError("kill-switch read failed (Redis timeout/error)")
        return bool(_ks_raw)

    async def _heat_positions() -> List[Dict[str, Any]]:
        return await load_open_positions(
            state_db, float(cfg.PORTFOLIO_POSITION_MAX_AGE_MIN) * 60.0,
            source=cfg.PORTFOLIO_POSITION_SOURCE,
        )

    def _oi_hist_keys() -> List[str]:
        return [f"oi_hist:{p}" for p in pairs_to_process if products_map.get(p)]

    async def _make_warm_brain_engine() -> Any:
        from brain import CALIBRATION_CURVES_KEY, MARKET_STATE_MODEL_KEY, ML_CALIBRATION_KEY
        _skip = []
        if cfg.ENABLE_CALIBRATION_GATE and cfg.ENABLE_BRAIN:
            _skip.append(CALIBRATION_CURVES_KEY)
        if getattr(cfg, "ENABLE_ML_EV_SHADOW", False) or getattr(cfg, "ENABLE_ML_EV_GATE", False):
            _skip.extend([MARKET_STATE_MODEL_KEY, ML_CALIBRATION_KEY])
        _eng = BrainEngine(state_db)
        await _eng.warm_dispatch_caches(skip=_skip)
        return _eng

    async def _make_brain_engine() -> Any:
        return BrainEngine(state_db)

    if _redis_ready:
        if cfg.ENABLE_WIN_RATE_FILTER:
            preloads.start("pending_scan", lambda: _scan_prefix(RedisKeyPrefix.OUTCOME_PENDING))
        if cfg.ENABLE_BRAIN and cfg.BRAIN_SHADOW_MODE:
            preloads.start("shadow_scan", lambda: _scan_prefix(RedisKeyPrefix.SHADOW_PENDING))
        if cfg.ENABLE_CALIBRATION_GATE and cfg.ENABLE_BRAIN:
            preloads.start("calibration", _calibration_blob)
        if getattr(cfg, "ENABLE_ML_EV_SHADOW", False) or getattr(cfg, "ENABLE_ML_EV_GATE", False):
            preloads.start("ml_blobs", _ml_blobs)
        preloads.start("disabled_keys", state_db.get_disabled_alert_keys)
        if cfg.ENABLE_PAIR_THRESHOLDS:
            preloads.start("pair_thresholds", state_db.get_pair_thresholds)
        if cfg.ENABLE_PORTFOLIO_HEAT_GATE:
            preloads.start("heat_positions", _heat_positions)
        if kill_switch_mode() == "live":
            preloads.start("kill_switch", _kill_switch_flag)
        preloads.start("last_processed",
                       lambda: state_db.get_last_processed_candle_ts_bulk(pairs_to_process))
        preloads.start("pair_states", lambda: state_db.preload_pair_states(pairs_to_process))
        if cfg.ENABLE_BRAIN:
            # Build the shared Brain engine and load its per-alert blobs
            # (calibration, market-state model, ML calibration, quality inputs)
            # concurrently while candles are being fetched, so the alert path
            # finds warm caches instead of paying 4 serial Redis round trips.
            preloads.start("brain_warm", _make_warm_brain_engine)
        if cfg.ENABLE_OI_FUNDING_FILTER:
            preloads.start("oi_hist", lambda: state_db.load_oi_history(_oi_hist_keys()))
    ticker_task = None
    if cfg.ENABLE_OI_FUNDING_FILTER:
        ticker_task = asyncio.create_task(fetcher.fetch_tickers_batch())

    logger_main.info(f"🔡 Phase 1: Fetching candles for {len(pairs_to_process)} pairs...")
    fetch_start = time.time()
    limit_15m = Constants.FETCH_LIMIT_15M
    limit_5m = max(
        Constants.FETCH_LIMIT_5M,
        Constants.MIN_CANDLES_FOR_INDICATORS + Constants.CANDLE_SAFETY_BUFFER,
        cfg.RMA_200_PERIOD * 3,
    )
    daily_limit = cfg.PIVOT_LOOKBACK_PERIOD if (cfg.ENABLE_PIVOT or cfg.ENABLE_CPR) else 0
    fetch_daily = cfg.ENABLE_PIVOT or cfg.ENABLE_CPR
    pair_requests = []
    valid_tasks = []     
    daily_symbols = []

    for pair_name in pairs_to_process:
        product_info = products_map.get(pair_name)
        if not product_info:
            continue

        resolutions = [("15", limit_15m), ("5", limit_5m)]
        pair_requests.append((pair_name, resolutions))
        valid_tasks.append((pair_name, pair_name))
        if fetch_daily:
            daily_symbols.append(pair_name)

    all_candles: Dict[str, Dict[str, Any]] = {}
    daily_task = None
    miss_symbols: List[str] = []
    daily_cache_hits = 0
    daily_cache_misses = 0
    daily_cache_bypassed = False

    # Start the 15m/5m candle fetch first so the daily-cache lookup below
    # (one Redis round trip) overlaps it instead of delaying it.
    live_task = asyncio.ensure_future(
        fetcher.fetch_all_candles_truly_parallel(pair_requests, reference_time)
    )
    sr_1h_task = None
    if (cfg.ENABLE_MTF_SR_ALERTS or cfg.ENABLE_MTF_SR_ZONE_BLOCK
            or cfg.ENABLE_MTF_SR_ZONE_TRIGGERS) and valid_tasks:
        sr_1h_task = asyncio.ensure_future(
            _load_mtf_sr(fetcher, state_db, [symbol for _, symbol in valid_tasks], reference_time))
    else:
        mtf_sr.HTF_PIVOTS.clear()
        mtf_sr.OLDER_15M.clear()
        MTF_SR_STATE.clear()
    if fetch_daily and daily_symbols:
        day_key = get_utc_date_key(reference_time)
        seconds_into_utc_day = reference_time % 86400
        daily_cache_settled = seconds_into_utc_day >= Constants.DAILY_CACHE_SETTLE_SEC

        if daily_cache_settled:
            cache_keys = [f"daily_cache:{sym}:{day_key}" for sym in daily_symbols]
            try:
                cached_map = await state_db.batch_get_metadata(cache_keys)
            except Exception as e:
                logger_main.warning(f"Daily cache read failed ({e}) — fetching all daily bars live")
                cached_map = {}

            for sym, ck in zip(daily_symbols, cache_keys):
                raw = cached_map.get(ck)
                cached_daily = None
                if raw:
                    try:
                        cached_daily = json_loads(raw)
                    except Exception as e:
                        logger_main.warning(f"Daily cache for {sym} unreadable ({e}) — refetching")
                if cached_daily:
                    all_candles.setdefault(sym, {})["D"] = cached_daily
                    daily_cache_hits += 1
                else:
                    miss_symbols.append(sym)
                    daily_cache_misses += 1
        else:
            daily_cache_bypassed = True
            logger_main.info(
                f"📅 Daily cache bypassed — {seconds_into_utc_day}s into UTC day "
                f"(< {Constants.DAILY_CACHE_SETTLE_SEC}s settle window), fetching {len(daily_symbols)} daily bar(s) live"
            )
            miss_symbols = list(daily_symbols)
            daily_cache_misses = len(miss_symbols)

        if miss_symbols:
            daily_task = asyncio.gather(*(
                fetcher.fetch_daily_and_cache(
                    state_db, sym, daily_limit, reference_time,
                    allow_cache_write=daily_cache_settled,
                )
                for sym in miss_symbols
            ), return_exceptions=True)

    live_candles = await live_task
    for sym, res in live_candles.items():
        all_candles.setdefault(sym, {}).update(res)

    if daily_task is not None:
        daily_results = await daily_task
        for symbol, daily_data in zip(miss_symbols, daily_results):
            if isinstance(daily_data, Exception):
                logger_main.warning(f"Daily fetch failed for {symbol}: {daily_data}")
                daily_data = None
            all_candles.setdefault(symbol, {})["D"] = daily_data
    if sr_1h_task is not None:
        await sr_1h_task

    # Expose cache stats for structured run summary
    _daily_cache_stats = {
        "hits": daily_cache_hits,
        "misses": daily_cache_misses,
        "bypassed_settle_window": daily_cache_bypassed,
        "symbols_requested": len(daily_symbols) if (fetch_daily and daily_symbols) else 0,
    }
    try:
        setattr(fetcher, "_last_daily_cache_stats", _daily_cache_stats)
    except Exception:
        pass
    if daily_cache_hits or daily_cache_misses:
        logger_main.info(
            f"📅 Daily cache: hits={daily_cache_hits} misses={daily_cache_misses}"
            + (" (settle bypass)" if daily_cache_bypassed else "")
        )
    fetch_elapsed = time.time() - fetch_start
    logger_main.info(f"🌀 Phase 1 complete: {fetch_elapsed:.1f}s")
    if state_db and state_db.degraded:
        # Valkey may have come back during the fetch; without this the run-level
        # reads below (kill switch, disabled keys, thresholds) are all skipped.
        await state_db.maybe_recover_from_degraded()
    oi_gate_data: Dict[str, Dict[str, Any]] = {}

    if cfg.ENABLE_OI_FUNDING_FILTER:
        oi_funding_map = await ticker_task if ticker_task else {}
        matched_oi = sum(
            1 for p in pairs_to_process
            if (oi_funding_map.get(products_map.get(p, {}).get("symbol", p)) or {}).get("oi") is not None
        )
        logger_main.info(
            f"📈 OI/funding: {matched_oi}/{len(pairs_to_process)} pairs have OI data this run"
        )

        now_ts = int(time.time())

        # Pass 1 — which pairs actually have OI data?
        oi_entries = []                 # (pair_name, current, meta_key)
        meta_keys_to_read = []

        for pair_name in pairs_to_process:
            product_info = products_map.get(pair_name)
            if not product_info:
                continue
            current = oi_funding_map.get(pair_name)
            if not current or current.get("oi") is None:
                continue
            meta_key = f"oi_hist:{pair_name}"
            oi_entries.append((pair_name, current, meta_key))
            meta_keys_to_read.append(meta_key)

        # Pass 2 — ONE round-trip for ALL history reads
        hist_read_ok, prev_raw_map = await preloads.take(
            "oi_hist", lambda: state_db.load_oi_history(meta_keys_to_read)
        )
        new_histories: Dict[str, str] = {}
        for (pair_name, current, meta_key) in oi_entries:
            oi_hist, funding_hist, price_hist = [], [], []
            prev_raw = prev_raw_map.get(meta_key)
            if prev_raw:
                try:
                    payload = json_loads(prev_raw)
                    oi_hist      = _normalize_samples(payload.get("oi_samples", []) or [])
                    funding_hist = _normalize_samples(payload.get("funding_samples", []) or [])
                    price_hist   = _normalize_samples(payload.get("price_samples", []) or [])
                except Exception:
                    oi_hist, funding_hist, price_hist = [], [], []

            oi_hist      = _prune_stale_samples(oi_hist, cfg.OI_FUNDING_MAX_SAMPLE_AGE_SEC, now_ts)
            funding_hist = _prune_stale_samples(funding_hist, cfg.OI_FUNDING_MAX_SAMPLE_AGE_SEC, now_ts)
            price_hist   = _prune_stale_samples(price_hist, cfg.OI_FUNDING_MAX_SAMPLE_AGE_SEC, now_ts)

            oi_gate_data[pair_name] = {
                "oi_now": current["oi"],
                "oi_usd_now": current.get("oi_value_usd"),
                "oi_history": oi_hist,
                "funding": current.get("funding"),
                "funding_history": funding_hist,
                "price_now": current.get("price"),
                "price_history": price_hist,
            }
            new_oi_hist = (oi_hist + [[now_ts, current.get("oi")]])[-cfg.OI_FUNDING_HISTORY_LEN:]
            new_funding_hist = (funding_hist + [[now_ts, current.get("funding")]])[-cfg.OI_FUNDING_HISTORY_LEN:]
            new_price_hist = (price_hist + [[now_ts, current.get("price")]])[-cfg.OI_FUNDING_HISTORY_LEN:]
            if hist_read_ok:
                new_histories[meta_key] = json_dumps({
                    "oi_samples": new_oi_hist, "funding_samples": new_funding_hist,
                    "price_samples": new_price_hist, "ts": now_ts,
                })
        # ONE round-trip for ALL writes
        if new_histories:
            await state_db.save_oi_history(new_histories, ttl=3 * 3600)

    if cfg.ENABLE_WIN_RATE_FILTER and not state_db.degraded and state_db._redis:
        try:
            keys = await preloads.take(
                "pending_scan", lambda: _scan_prefix(RedisKeyPrefix.OUTCOME_PENDING)
            )
            prefix_len = len(RedisKeyPrefix.OUTCOME_PENDING)
            pending_by_pair: Dict[str, List[str]] = {}
            for k in keys:
                pair = k[prefix_len:].split(":", 1)[0]
                pending_by_pair.setdefault(pair, []).append(k)

            state_db._pending_outcome_keys_by_pair = pending_by_pair
            total = sum(len(v) for v in pending_by_pair.values())
            if total:
                logger_main.info(f"⏳ Pre-scanned {total} pending outcome(s) across {len(pending_by_pair)} pair(s)")
        except Exception as e:
            logger_main.warning(f"Pending outcome pre-scan failed: {e}")
            state_db._pending_outcome_keys_by_pair = None
    else:
        state_db._pending_outcome_keys_by_pair = None

    if cfg.ENABLE_BRAIN and cfg.BRAIN_SHADOW_MODE and not state_db.degraded and state_db._redis:
        try:
            keys = await preloads.take(
                "shadow_scan", lambda: _scan_prefix(RedisKeyPrefix.SHADOW_PENDING)
            )
            prefix_len = len(RedisKeyPrefix.SHADOW_PENDING)
            shadow_by_pair: Dict[str, List[str]] = {}
            for k in keys:
                pair = k[prefix_len:].split(":", 1)[0]
                shadow_by_pair.setdefault(pair, []).append(k)

            state_db._shadow_pending_outcome_keys_by_pair = shadow_by_pair
            total = sum(len(v) for v in shadow_by_pair.values())
            if total:   # same rule as the real-pending line above: quiet when empty
                logger_main.info(f"👻 Pre-scanned {total} shadow pending outcome(s) across {len(shadow_by_pair)} pair(s)")
        except Exception as e:
            logger_main.warning(f"Shadow pending outcome pre-scan failed: {e}")
            state_db._shadow_pending_outcome_keys_by_pair = None
    else:
        state_db._shadow_pending_outcome_keys_by_pair = None

    # ── Calibration curves: optional lightweight refresh, then load ONCE ──
    calibration_curves: Dict[str, Any] = {}

    if (cfg.ENABLE_CALIBRATION_GATE and cfg.ENABLE_BRAIN
            and state_db and not state_db.degraded and state_db._redis):
        try:
            # The refresh (so this run's gate uses a fresh curve when needed) and
            # the load both ran in the background during the candle fetch.
            raw = await preloads.take("calibration", _calibration_blob)
            if raw:
                payload = json_loads(raw)
                # Live gate input = the live (recorded-only) population, nothing else.
                # A legacy, shadow, mixed or unlabelled payload yields {} -> fail open.
                calibration_curves, _cal_status = engine.extract_live_gate_curves(payload)
                if _cal_status != "ok":
                    logger_main.warning(
                        f"🎯 Calibration gate has no live curves this run ({_cal_status}); "
                        f"it fails open until a live-population payload is stored"
                    )
                built_at = payload.get("built_at")
                built_age_hr = (
                    round((time.time() - built_at) / 3600, 1)
                    if built_at else None
                )
                _expected_cadence_hr = float(
                    getattr(cfg, "CALIBRATION_REFRESH_MAX_AGE_HOURS", 2.0)
                )
                _comp = payload.get("completeness") or {}
                if (getattr(cfg, "BRAIN_ARCHIVE_SHALLOW", False)
                        and _comp.get("source") == "ledger"
                        and _comp.get("status") == "COMPLETE"):
                    # Same rule as maybe_refresh_calibration(): a shallow-archive run keeps a
                    # ledger-built payload for CALIBRATION_LEDGER_MAX_AGE_HOURS and folds new
                    # outcomes into it, so the 2h cadence is not its staleness limit.
                    _expected_cadence_hr = max(
                        _expected_cadence_hr,
                        float(getattr(cfg, "CALIBRATION_LEDGER_MAX_AGE_HOURS", 48.0)),
                    )
                if built_age_hr is not None and built_age_hr > _expected_cadence_hr + 0.5:
                    _missed_cycles = int(built_age_hr // _expected_cadence_hr) - 1
                    if built_age_hr >= (_expected_cadence_hr * 2):
                        logger_main.error(
                            f"🚨 Calibration curves are {built_age_hr}h old — "
                            f"approximately {_missed_cycles} expected refresh cycle(s) "
                            f"without a successful rebuild. See earlier "
                            f"'Calibration refresh' logs (often insufficient samples "
                            f"or persist failure). Live gate is using STALE calibration."
                        )
                    else:
                        logger_main.warning(
                            f"⚠️ Calibration curves are stale: "
                            f"built {built_age_hr}h ago "
                            f"(expected refresh is approximately {_expected_cadence_hr:.0f}h). "
                            f"Live calibration gate remains active."
                        )
                _ece_v = payload.get("ece_mean")
                _ece_s = f"{_ece_v:.4f}" if isinstance(_ece_v, (int, float)) else "n/a"
                logger_main.info(
                    f"🎯 Calibration curves pre-loaded: "
                    f"{len(calibration_curves)} alert_key(s) "
                    f"(mean-per-alert ECE={_ece_s}, "
                    f"built {built_age_hr}h ago)"
                )
            else:
                logger_main.info(
                    "🎯 Calibration curves: none stored yet (gate will fail-open)"
                )
        except Exception as e:
            logger_main.warning(f"Calibration curve pre-load failed (fail-open): {e}")
            calibration_curves = {}

    # ML-EV: market-state model + ML calibration curve, also loaded
    # ONCE per run. Both blobs are immutable within a run, so per-pair
    # re-loads (30 pairs × 2 GETs × JSON parses) are pure waste.
    ml_market_state_model: Optional[Dict[str, Any]] = None
    ml_calibration_curve: Optional[Dict[str, Any]] = None
    if (
        (getattr(cfg, "ENABLE_ML_EV_SHADOW", False)
         or getattr(cfg, "ENABLE_ML_EV_GATE", False))
        and state_db and not state_db.degraded and state_db._redis
    ):
        try:
            raw_model, raw_curve = await preloads.take("ml_blobs", _ml_blobs)
            if raw_model:
                _m = json_loads(raw_model)
                if _m.get("valid"):
                    ml_market_state_model = _m
            if raw_curve:
                ml_calibration_curve = json_loads(raw_curve)
            logger_main.info(
                f"🤖 ML-EV pre-loaded: "
                f"model={'yes' if ml_market_state_model else 'no'}, "
                f"calibration={'yes' if ml_calibration_curve else 'no'}"
            )
        except Exception as e:
            logger_main.warning(f"ML-EV pre-load failed (fail-open): {e}")

            ml_market_state_model = None
            ml_calibration_curve = None

    brain_engine_shared: Optional[Any] = None
    if cfg.ENABLE_BRAIN and state_db and not state_db.degraded:
        try:
            brain_engine_shared = await preloads.take("brain_warm", _make_brain_engine)
        except Exception as e:
            logger_main.warning(
                f"Shared brain engine init failed (fail-open): {e}"
            )
            brain_engine_shared = None

    # Seed the shared engine's per-alert caches from the run-level blobs so the
    # alert path never re-GETs calibration / market-state / ML calibration. This
    # also pins the POST-refresh curve, removing the warm-vs-refresh race.
    if brain_engine_shared is not None:
        _now = time.time()
        if cfg.ENABLE_CALIBRATION_GATE and cfg.ENABLE_BRAIN:
            brain_engine_shared._calib_cache = calibration_curves
            brain_engine_shared._calib_cache_ts = _now
        if ml_market_state_model is not None:
            brain_engine_shared._market_model_cache = ml_market_state_model
            brain_engine_shared._market_model_cache_ts = _now
        if ml_calibration_curve is not None:
            brain_engine_shared._ml_calib_cache = ml_calibration_curve
            brain_engine_shared._ml_calib_cache_ts = _now

    # ── Disabled-alert-keys, pair-thresholds, open-positions: loaded ONCE
    disabled_alert_keys_run: Set[str] = set()
    if state_db and not state_db.degraded:
        try:
            disabled_alert_keys_run = await preloads.take("disabled_keys", state_db.get_disabled_alert_keys)
        except Exception as e:
            logger_main.warning(f"Disabled-alert-keys pre-load failed (fail-open): {e}")
            disabled_alert_keys_run = set()

    pair_thresholds_run: Dict[str, float] = {}
    if cfg.ENABLE_PAIR_THRESHOLDS and state_db and not state_db.degraded:
        try:
            pair_thresholds_run = await preloads.take("pair_thresholds", state_db.get_pair_thresholds)
        except Exception as e:
            logger_main.warning(f"Pair-thresholds pre-load failed (fail-open): {e}")
            pair_thresholds_run = {}

    open_positions_run: List[Dict[str, Any]] = []

    if cfg.ENABLE_PORTFOLIO_HEAT_GATE and state_db and not state_db.degraded and state_db._redis:
        if (cfg.PORTFOLIO_POSITION_SOURCE == "taps"
                and not getattr(cfg, "ENABLE_TAKE_SKIP_BUTTONS", False)):
            logger_main.warning(
                "Portfolio heat gate is ON with PORTFOLIO_POSITION_SOURCE='taps' but "

                "ENABLE_TAKE_SKIP_BUTTONS is off: no 'Took' taps can be recorded, so the "
                "gate has no positions to count (use PORTFOLIO_POSITION_SOURCE='alerts')"
            )     
        try:
            open_positions_run = await preloads.take("heat_positions", _heat_positions)
        except Exception as e:
            logger_main.warning(
                f"Heat-gate positions pre-load failed (fail-open, gate sees no positions): {e}"
            )
            open_positions_run = [] 
        if open_positions_run:
            logger_main.info(
                f"Heat gate: {len(open_positions_run)} open position(s) "
                f"(source={cfg.PORTFOLIO_POSITION_SOURCE}): "
                + ", ".join(f"{p['pair']} {p['direction']}" for p in open_positions_run)
            )

    kill_switch_active_run: bool = False
    if kill_switch_mode() == "live" and state_db and not state_db.degraded and state_db._redis:
        try:
            kill_switch_active_run = bool(await preloads.take("kill_switch", _kill_switch_flag))
        except Exception as e:
            logger_main.critical(f"Kill-switch pre-load failed — blocking dispatch this run (fail-closed): {e}")
            kill_switch_active_run = True

    # ── Last-processed candle timestamps: load ONCE per run ──
    # One MGET replaces one GET per pair during evaluation.

    last_processed_candles_run: Dict[str, Optional[int]] = {}
    if state_db and not state_db.degraded:
        try:
            last_processed_candles_run = await preloads.take(
                "last_processed",
                lambda: state_db.get_last_processed_candle_ts_bulk(pairs_to_process),
            )
        except Exception as e:
            logger_main.warning(f"Last-processed-candle bulk pre-load failed (fail-open): {e}")
            last_processed_candles_run = {}
    if _redis_ready:
        try:
            await preloads.take("pair_states", lambda: state_db.preload_pair_states(pairs_to_process))
        except Exception as _ps_err:
            logger_main.debug(f"pair-state preload failed (per-pair reads will run): {_ps_err!r}")
    preloads.cancel_all()   # anything started but not needed (flag flipped mid-run)
    logger_main.debug("⚙️ Phase 2: Preparing evaluation tasks...")
    prepared_tasks = []

    parsed_cache: Dict[str, Tuple[Optional[PriceData], Optional[PriceData], Optional[Dict[str, np.ndarray]]]] = {}
    for pair_name, symbol in valid_tasks:
        candles = all_candles.get(symbol, {})
        prepared_tasks.append((pair_name, symbol, candles))
        pd_15m = parse_candles_to_numpy(candles.get("15"), label=f"{pair_name} 15m")
        pd_5m = parse_candles_to_numpy(candles.get("5"), label=f"{pair_name} 5m")
        pd_daily = (
            parse_candles_to_numpy(candles.get("D"), label=f"{pair_name} 1d")
            if (cfg.ENABLE_PIVOT or cfg.ENABLE_CPR) else None
        )
        parsed_cache[pair_name] = (pd_15m, pd_5m, pd_daily.as_dict() if pd_daily is not None else None)
    await _load_pdhl(state_db, parsed_cache, reference_time)

    logger_main.debug(f"Ready to evaluate {len(prepared_tasks)} pairs")

    # ── Correlation Cluster Detection (LIVE — see ClusterContext docstring) ──
    # FIX: this block runs BEFORE the macro-context block below, because it
    # is what populates gate_cache. The macro block reuses the cached BTCUSD
    # GateResult to avoid a redundant _eval_gate() call when both gates are on.
    cluster_context: Optional[ClusterContext] = None
    gate_cache: Dict[str, Any] = {}
    if cfg.ENABLE_CLUSTER_GATE:
        try:
            cluster_context, gate_cache = await _compute_directional_cluster(
                prepared_tasks, state_db, correlation_id, reference_time, oi_gate_data, parsed_cache,
            )
            if cluster_context:
                logger_main.info(
                    f"📊 Directional cluster: buy={cluster_context.buy_count}/{cluster_context.total_pairs} "
                    f"({cluster_context.buy_pct:.0%}), sell={cluster_context.sell_count}/{cluster_context.total_pairs} "
                    f"({cluster_context.sell_pct:.0%}) | "
                    f"gate-cache: {len(gate_cache)}/{len(prepared_tasks)} pairs"
                )
        except Exception as e:
            logger_main.warning(f"Cluster pre-pass failed, disabling cluster gate this run: {e}")
            cluster_context = None
            gate_cache = {}

    # ── Macro Context (BTC trend-alignment gate — shadow mode) ─────────
    btc_context: Optional[BtcMacroContext] = None
    if cfg.ENABLE_MACRO_CONTEXT_GATE:
        ref_pair = cfg.MACRO_REFERENCE_PAIR
        ref_candles = all_candles.get(ref_pair)
        if ref_pair not in pairs_to_process or not ref_candles:
            logger_main.debug(
                f"Macro context: {ref_pair} not in this run's pairs/candles — macro shadow gate skipped"
            )
        else:
            try:
                btc_15m = parse_candles_to_numpy(ref_candles.get("15"))
                btc_5m = parse_candles_to_numpy(ref_candles.get("5"))
                btc_daily_pd = (
                    parse_candles_to_numpy(ref_candles.get("D"))
                    if (cfg.ENABLE_PIVOT or cfg.ENABLE_CPR) else None
                )
                if btc_15m is None or btc_5m is None:
                    logger_main.warning(f"Macro context: {ref_pair} candle parse failed — macro shadow gate skipped")
                else:
                    btc_daily = btc_daily_pd.as_dict() if btc_daily_pd is not None else None
                    btc_oi = oi_gate_data.get(ref_pair) if cfg.ENABLE_OI_FUNDING_FILTER else None

                    # Reuse the cluster pre-pass's GateResult for the reference
                    # pair when it's already cached. With both ENABLE_CLUSTER_GATE
                    # and ENABLE_MACRO_CONTEXT_GATE on, this avoids evaluating
                    # BTC's gate a second time in the same run.
                    _cached_btc = gate_cache.get(ref_pair, _CLUSTER_CACHE_MISS)
                    if _cached_btc is not _CLUSTER_CACHE_MISS and _cached_btc is not None:
                        # A cached early-exit tuple is reused too: re-evaluating it
                        # would repeat the same work and the same Redis reset.
                        btc_gr = _cached_btc
                    else:
                        btc_gr = await _eval_gate(
                            ref_pair, btc_15m, btc_5m, btc_daily, state_db, correlation_id, reference_time, btc_oi,
                            resolve_outcomes=False,
                        )
                    # Correlation input: closed candles only. The fetched array also holds
                    # the candle that has just opened, which would repaint the value.
                    _btc_i15 = get_last_closed_index_from_array(btc_15m.ts, 15, reference_time, ref_pair)
                    _btc_closes = btc_15m.close if _btc_i15 is None else btc_15m.close[:_btc_i15 + 1]
                    _mref = (
                        btc_gr[1].get("macro_ref")
                        if isinstance(btc_gr, tuple) and len(btc_gr) == 2 and isinstance(btc_gr[1], dict)
                        else None
                    )
                    if btc_gr is not None and not isinstance(btc_gr, tuple):
                        btc_context = BtcMacroContext(
                            confirmation_buy=btc_gr.confirmation_buy,
                            confirmation_sell=btc_gr.confirmation_sell,
                            adx_ok=btc_gr.adx_ok,
                            close=btc_gr.c,
                            open=btc_gr.o,
                            closes=_btc_closes,
                        )
                    elif _mref:
                        # BTC's own gate exited early (NO_SIGNAL) but still knows its
                        # cloud direction and ADX state: that is all the macro modifier uses.
                        btc_context = BtcMacroContext(
                            confirmation_buy=bool(_mref["confirmation_buy"]),
                            confirmation_sell=bool(_mref["confirmation_sell"]),
                            adx_ok=bool(_mref["adx_ok"]),
                            close=float(_mref["close"]),
                            open=float(_mref["open"]),
                            closes=_btc_closes,
                        )
                        logger_main.info(
                            f"Macro context: {ref_pair} built from its early-exit gate "
                            f"(cloud buy={btc_context.confirmation_buy} sell={btc_context.confirmation_sell} "
                            f"adx_ok={btc_context.adx_ok})"
                        )
                    else:
                        _cached_kind = (
                            "miss" if _cached_btc is _CLUSTER_CACHE_MISS
                            else "tuple" if isinstance(_cached_btc, tuple)
                            else type(_cached_btc).__name__
                        )
                        _fresh_kind = (
                            "tuple" if isinstance(btc_gr, tuple)
                            else type(btc_gr).__name__
                        )
                        # A tuple here is an early-exit summary from _eval_gate
                        # (HARD_REJECT / NO_SIGNAL / ...), not a failure. Say
                        # which, so "no result" can be told apart from a bug.
                        _src = _cached_btc if isinstance(_cached_btc, tuple) else btc_gr
                        _why = ""
                        if isinstance(_src, tuple) and len(_src) == 2 and isinstance(_src[1], dict):
                            _early = _src[1]
                            # _eval_gate's NO_SIGNAL suppression string can be
                            # a bare "Gate blocked: " (empty detail). Strip the
                            # trailing colon/space so the log line does not
                            # render as "Gate blocked:  — macro…".
                            _supp = ((_early.get("summary") or {}).get("suppression") or "").rstrip(" :")
                            _why = f" | reason: state={_early.get('state')}"
                            if _supp:
                                _why += f", {_supp}"
                        logger_main.info(
                            f"Macro context: {ref_pair} gate returned no result this run "
                            f"(cache={_cached_kind}, fresh={_fresh_kind}){_why} — "
                            f"macro shadow gate skipped"
                        )
            except Exception as e:
                logger_main.warning(f"Macro context ({ref_pair}) eval failed, disabling macro gate this run: {e}")
                btc_context = None

    # ─ Pair-Universe Bias Line (cosmetic only — see BiasContext docstring) ──
    bias_context: Optional[BiasContext] = None
    if cfg.ENABLE_BIAS_HEADER:
        try:
            _bias_t0 = time.perf_counter()
            bias_context = await compute_bias_context(prepared_tasks, reference_time, parsed_cache)
            logger_main.info(f"⏱️ Bias pre-pass: {time.perf_counter() - _bias_t0:.2f}s for {len(prepared_tasks)} pairs")
            if bias_context:
                logger_main.info(
                    f"🧭 Bias: up={bias_context.up_count}/{bias_context.total_pairs} "
                    f"({bias_context.up_pct:.0%}), down={bias_context.down_count}/{bias_context.total_pairs} "
                    f"({bias_context.down_pct:.0%}), neutral={bias_context.neutral_count}/{bias_context.total_pairs} "
                    f"({bias_context.neutral_pct:.0%})"
                )
        except Exception as e:
            logger_main.warning(f"Bias pre-pass failed, disabling bias header this run: {e}")
            bias_context = None

    logger_main.debug(f"🧠 Phase 3: Evaluating {len(prepared_tasks)} pairs...")
    eval_start = time.time()
    eval_semaphore = asyncio.Semaphore(cfg.EVAL_CONCURRENCY_LIMIT)  # NEW, e.g. 5

    async def _bounded_eval(t):
        nonlocal memory_soft_stop
        pair_name = t[0]
        async with eval_semaphore:
            await state_db.maybe_recover_from_degraded()

            # Soft pair budget: skip remaining pairs if RSS is already high
            try:
                _rss_mb = psutil.Process().memory_info().rss / (1024 * 1024)
                _lim_mb = cfg.MEMORY_LIMIT_BYTES / (1024 * 1024)
                if _lim_mb > 0 and (_rss_mb / _lim_mb) >= soft_limit_ratio:
                    memory_soft_stop = True
            except Exception as e:
                logger_main.warning(f"Soft pair budget probe failed (memory guard inactive): {e}")

            if memory_soft_stop:
                deferred_pairs.append(pair_name)
                logger_main.warning(
                    f"⏸️ Soft pair budget — deferring {pair_name} "
                    f"(RSS high, will not schedule more pairs this run)"
                )
                return None
            return await guarded_eval(
                t, state_db, telegram_queue, correlation_id,
                reference_time, fetcher, alerts_sent_ref, alerts_sent_lock, max_alerts_per_run,
                oi_gate_data=oi_gate_data,
                macro_context=btc_context,
                cluster_context=cluster_context,
                bias_context=bias_context,
                gate_cache=gate_cache,
                parsed_cache=parsed_cache,
                calibration_curves=calibration_curves,
                ml_market_state_model=ml_market_state_model,
                ml_calibration_curve=ml_calibration_curve,
                brain_engine=brain_engine_shared,
                disabled_alert_keys_run=disabled_alert_keys_run,
                pair_thresholds_run=pair_thresholds_run,
                open_positions_run=open_positions_run,
                kill_switch_active_run=kill_switch_active_run,
                last_processed_candles_run=last_processed_candles_run,
            )
    results = await asyncio.gather(
        *[_bounded_eval(t) for t in prepared_tasks],
        return_exceptions=True,
    )
    eval_elapsed = time.time() - eval_start
    logger_main.debug(f"Evaluation complete: {eval_elapsed:.1f}s")
    kill_switch_tripped_this_run = False
    _ks_mode = kill_switch_mode()
    if (_ks_mode != "off" and not kill_switch_active_run
            and state_db and not state_db.degraded and state_db._redis):
        try:      
            from outcome_storage import load_recent_outcomes
            recent = await asyncio.to_thread(
                load_recent_outcomes, hours=cfg.KILL_SWITCH_LOOKBACK_HOURS
            )
            # Elliott runs on its own switch and is quarantined from the legacy
            # kill switch, so their losses can never pause the MACD alerts.
            recent = [r for r in recent if not is_own_book_key(str(r.get("alert_key") or ""))]
            ks_state = engine.KillSwitch(
                max_consecutive_losses=cfg.KILL_SWITCH_MAX_CONSECUTIVE_LOSSES,
                max_drawdown_pct=cfg.KILL_SWITCH_MAX_DRAWDOWN_PCT,
                lookback_hours=cfg.KILL_SWITCH_LOOKBACK_HOURS,
                fee_pct=cfg.BRAIN_FEE_PCT,
                slippage_pct=cfg.BRAIN_SLIPPAGE_PCT,
            ).evaluate(recent)
            # ── NEW: also check net EV before tripping ──
            if ks_state["tripped"] and recent:
                ev_obj = engine.ev_first_objective(recent, min_sample=5)
                if ev_obj.get("valid") and ev_obj["net_ev"] > 0:
                    logger_main.warning(
                        f"Kill switch would trip but net EV is positive "
                        f"({ev_obj['net_ev']:+.3f}%) — downgrading to warning"
                    )
                    ks_state["tripped"] = False
                    ks_state["reason"] = f"DOWNGRADED: {ks_state['reason']} (EV positive)"

            if ks_state["tripped"] and _ks_mode == "shadow":
                if await record_kill_switch_shadow(state_db, ks_state, cfg.KILL_SWITCH_COOLDOWN_HOURS):
                    logger_main.warning(
                        f"🧠 Kill-switch would have fired (shadow, not blocking): {ks_state['reason']}"
                    )
            elif ks_state["tripped"]:
                kill_switch_tripped_this_run = True
                ttl = int(cfg.KILL_SWITCH_COOLDOWN_HOURS * 3600)
                _ks_saved = await state_db._safe_redis_op(
                    lambda: _rc(state_db._redis).set(
                        KILL_SWITCH_KEY, json_dumps(ks_state), ex=ttl,
                    ),
                    2.0, "kill_switch_set",
                )
                logger_main.critical(f" KILL SWITCH: {ks_state['reason']}")
                if not _ks_saved:
                    logger_main.error(
                        "Kill switch flag could NOT be written to Redis: this run's alerts "
                        "are blocked, the next run re-evaluates it"
                    )
                try:
                    await telegram_queue.send(escape_markdown_v2(
                        f"🛑 KILL SWITCH TRIPPED: {ks_state['reason']}\n"
                        + (
                            f"Dispatch blocked for {ttl // 3600}h."
                            if _ks_saved else
                            "Dispatch blocked for THIS run only: the block could not be saved "
                            "to Redis, so the next run re-evaluates it."
                        )
                    ))
                except Exception as e:
                    logger_main.error(
                        f"Kill switch tripped ({ks_state['reason']}) but the "
                        f"Telegram notification failed to send: {e} — dispatch "
                        "IS blocked, but no alert was sent about it"
                    )           
        except Exception as e:
            logger_main.warning(f"Kill switch evaluation failed (fail-open): {e}")

    valid_results = []
    batched_payloads = []
    for r in results:
        if isinstance(r, Exception):
            logger_main.warning(f"Evaluation raised exception: {r}")
            continue
        if r is None:
            continue
        # r is now (pair_name, summary_dict, payload_or_none)
        if isinstance(r, tuple) and len(r) >= 2:
            if isinstance(r[1], dict) and r[1].get("state") == "SUPPRESSED_DEDUP_ERROR":
                if r[0] not in deferred_pairs:
                    deferred_pairs.append(r[0])
                logger_main.warning(f"[{r[0]}] Deferred: dedup claim failed; candle remains eligible for retry")
                continue

            valid_results.append((r[0], r[1]))
            if len(r) >= 3 and r[2] is not None:
                batched_payloads.append(r[2])

    # Late start: when GitHub queueing delays the run past the staleness limit, every
    # pair is rejected as a stale candle, the run still exits 0 and nothing tells you
    # that candle was never scanned. Send one notice per 15m slot.
    _late_n = sum(
        1 for _lp, _ls in valid_results
        if isinstance(_ls, dict) and _ls.get("state") == "HARD_REJECT"
        and "stale candle" in str((_ls.get("summary") or {}).get("suppression", ""))
    )
    if _late_n and _late_n * 2 >= len(pairs_to_process):
        try:
            if await state_db.claim_notice(f"late_start:{reference_time // 900}", 900):
                await telegram_queue.send(escape_markdown_v2(
                    f"⏰ {cfg.BOT_NAME}: late start - {_late_n}/{len(pairs_to_process)} pairs "
                    f"skipped as stale. The run began {reference_time % 900}s after the 15m close "
                    f"(limit {int(cfg.MAX_CANDLE_STALENESS_SEC) - 900}s), so this candle was not scanned."
                ))

        except Exception as _late_err:
            logger_main.warning(f"Late-start notice failed (non-fatal): {_late_err}")

    # Learner heartbeat. A playbook older than PLAYBOOK_MAX_AGE_HOURS (or missing) is ignored,
    # so the playbook veto and the hypothesis veto silently fail open and nothing else says so.
    # Loads the playbook if no alert has yet (cached; at most one GET), so quiet runs are covered.
    # One notice per window.
    _stale_notice_h = float(getattr(cfg, "LEARNER_STALE_NOTICE_HOURS", 12.0))
    if _stale_notice_h > 0 and brain_engine_shared is not None:
        try:
            await brain_engine_shared.ensure_playbook_loaded()
            _pb_age_h = brain_engine_shared.playbook_age_hours()
            _pb_limit_h = float(getattr(cfg, "PLAYBOOK_MAX_AGE_HOURS", 36.0))
            if _pb_age_h is not None and _pb_age_h > _pb_limit_h:
                if await state_db.claim_notice("learner_stale", int(_stale_notice_h * 3600)):
                    _pb_what = (
                        "no learner playbook found"
                        if _pb_age_h == float("inf") else
                        f"learner playbook is {_pb_age_h:.0f}h old (limit {_pb_limit_h:.0f}h)"
                    )
                    await telegram_queue.send(escape_markdown_v2(
                        f"⚠️ {cfg.BOT_NAME}: {_pb_what}.\n"
                        "The playbook veto and the hypothesis veto are inactive (fail open) "
                        "until the learner runs again. Check the learner workflow and its scheduler job."
                    ))
        except Exception as _lrn_err:
            logger_main.warning(f"Learner-stale notice failed (non-fatal): {_lrn_err}")

    # A kill switch that tripped during THIS run must also stop this run's queued
    # alerts. Give their dedup claims back so nothing stays suppressed afterwards.
    if kill_switch_tripped_this_run and batched_payloads:
        logger_main.critical(
            f"🛑 Kill switch tripped this run — discarding {len(batched_payloads)} queued alert payload(s)"
        )
        for _pl in batched_payloads:
            for _dk in _pl.dedup_keys:
                await state_db.release_recent_alert(_pl.pair_name, _dk)
        batched_payloads = []

    # ── Run-level combined dispatch ──
    sent = 0
    if batched_payloads:
        from alerts import dispatch_combined_alerts
        sent = await dispatch_combined_alerts(
            batched_payloads,
            telegram_queue,
            bias_context,          # already computed earlier in this function
            state_db,
            alerts_sent_ref,
            alerts_sent_lock,
            max_alerts_per_run,
            logger_main,
        )
        if sent:
            logger_main.info(f"🎯 Batch dispatch delivered {sent} alert(s)")

    # Pullback WATCH / reversal heads-up entries go out AFTER the real alerts and the Elliott
    # stage (it also queues heads-ups and can record trades), in one message: see below.
    pullback_sent = 0

    # A Recorded trade that hit target/stop is no longer an open position: free its
    # heat-gate slot now instead of holding it for the full PORTFOLIO_POSITION_MAX_AGE_MIN.
    # Must run BEFORE send_trade_close_notices, which clears trade_close_events.
    if (cfg.ENABLE_PORTFOLIO_HEAT_GATE
            and cfg.PORTFOLIO_POSITION_SOURCE in ("alerts", "both")
            and not state_db.degraded):
        # Elliott trades never occupied a heat-gate slot, so they free none.
        _closed = [(e["pair"], int(e["entry_ts"])) for e in state_db.trade_close_events
                   if e.get("source") == "Recorded" and not e.get("elliott")]
        if _closed:
            _freed = await release_closed_auto_positions(
                state_db, _closed,
                max_age_sec=float(cfg.PORTFOLIO_POSITION_MAX_AGE_MIN) * 60.0,
            )
            if _freed:
                logger_main.info(f"🔓 Heat gate: freed {_freed} closed position(s)")

    # The "Trade updates" message is sent after the Elliott stage below, so every
    # alert of this candle comes first (and the stage alerts can join the one combined message).
    trade_close_sent = 0

    # Elliott Wave module: independent of every legacy alert above, runs last and
    # once per run. It bypasses the legacy one-open-trade / cooldown logic BY DESIGN
    # but keeps its own dedup (one claim per wave structure) and per-run cap.
    # Switch off with ENABLE_ELLIOTT_WAVE=false: nothing above changes either way.
    if cfg.ENABLE_ELLIOTT_WAVE:
        _ew_stats = await run_elliott_scan(
            parsed_cache, [t[0] for t in prepared_tasks], reference_time,
            state_db, telegram_queue, logger_main,
            suppress_delivery=bool(kill_switch_active_run or kill_switch_tripped_this_run),
            bias_context=bias_context,
        )
        ELLIOTT_RUN_STATS.clear()
        ELLIOTT_RUN_STATS.update(_ew_stats or {})

    if cfg.ENABLE_MTF_SR_ZONE_TRIGGERS:
        # After the real alerts, so a trade recorded on this candle silences its own trigger.
        for _pair, _ in valid_tasks:
            await send_mtf_sr_triggers(_pair, parsed_cache.get(_pair, (None, None, None))[0], state_db, logger_main)

    if (cfg.ENABLE_PULLBACK_CONTINUATION or cfg.REVERSAL_TRIGGER_MODE == "live"
            or cfg.ENABLE_MTF_SR_ZONE_TRIGGERS):
        pullback_sent = await flush_pullback_watch(
            state_db, telegram_queue, logger_main,
            suppress=bool(kill_switch_active_run or kill_switch_tripped_this_run),
            bias_context=bias_context,
        )
        if pullback_sent:
            logger_main.info(f"👀 Pullback WATCH: {pullback_sent} setup(s) sent in one message")

    try:
        trade_close_sent = await send_trade_close_notices(state_db, telegram_queue, logger_main)
        if trade_close_sent:
            logger_main.info(f"🎯 Trade-update notice sent for {trade_close_sent} closed trade(s)")
    except Exception as e:
        logger_main.warning(f"Trade-update notice failed (non-fatal): {e}")

    # ── Open (Recorded) Trades notice ──
    # Only when NOTHING else was delivered this 15m run: main alerts, pullback WATCH,
    # trade updates (target / stop / horizon) and Elliott alerts. It must sit after
    # the Elliott scan, which is the last thing that can send an alert.
    _ew_delivered = int((_ew_stats or {}).get("delivered", 0)) if cfg.ENABLE_ELLIOTT_WAVE else 0
    any_notification_sent = (
        (sent > 0) or (pullback_sent > 0) or (trade_close_sent > 0) or (_ew_delivered > 0)
    )
    if not any_notification_sent:
        try:
            from alerts import send_open_trades_notice
            open_announced = await send_open_trades_notice(
                state_db, telegram_queue, bias_context, logger_main,
                candle_ts=(int(reference_time) // 900) * 900 - 900,
            )
            if open_announced:
                logger_main.info(f"🎯 Open trades notice sent for {open_announced} trade(s)")
        except Exception as e:
            logger_main.warning(f"Open trades notice failed (non-fatal): {e}")

    # ── Shadowed alerts notice ──
    # Informational only. Deliberately NOT part of any_notification_sent above, so it
    # never suppresses the Open Trades notice. After the Elliott scan, the last place
    # a shadow trade can be registered.
    if cfg.ENABLE_SHADOW_ALERT_NOTICE:
        try:
            _shadow_announced = await send_shadow_alert_notice(
                state_db, telegram_queue, bias_context, logger_main,
                candle_ts=(int(reference_time) // 900) * 900 - 900,
            )
            if _shadow_announced:
                logger_main.info(f"👁 Shadowed alerts notice sent for {_shadow_announced} alert(s)")
        except Exception as e:
            logger_main.warning(f"Shadowed alerts notice failed (non-fatal): {e}")

    # All-time Recorded / Shadowed totals (from beginning of data collection).
    # Always log on every run so operators see the current win-rate snapshot
    # even when no trade resolved this cycle.
    try:
        cum = await state_db.get_cumulative_outcome_stats(reuse_prescan=True)
        for source, icon in (("Recorded", "📝"), ("Shadowed", "👁"), ("Elliott", "🌊")):
            _line = format_outcome_totals(source, cum.get(source), icon)
            if source == "Elliott":
                # This bucket holds delivered AND shadowed Elliott outcomes; the Brain brief
                # counts delivered ones only, so say which this is.
                _line = _line.replace("Elliott -", "Elliott (delivered + shadow) -", 1)
            logger_main.info(_line)
    except Exception as exc:
        logger_main.warning(f"Cumulative outcome stats log failed: {exc}")
    logger_main.debug(
        f"Results: {len(valid_results)} successful, {len(results) - len(valid_results)} failed"
    )
    del results, prepared_tasks, pair_requests, valid_tasks
    
    process = psutil.Process()

    def log_memory_usage(stage: str):
        try:
            mem_mb = process.memory_info().rss / 1024 / 1024
            limit_mb = cfg.MEMORY_LIMIT_BYTES / 1024 / 1024
            usage_pct = (mem_mb / limit_mb) * 100
            if cfg.DEBUG_MODE:
                logger_main.debug(
                    f"{stage}: {mem_mb:.0f}MB / {limit_mb:.0f}MB ({usage_pct:.0f}%)"
                )
            return mem_mb, limit_mb, usage_pct
        except Exception as e:
            logger_main.debug(f"Memory reporting failed at {stage}: {e}")
            return None, None, None

    peak_memory_mb, limit_mb, usage_pct = log_memory_usage("⚠️ Peak memory after batch")
    if peak_memory_mb and peak_memory_mb > limit_mb * 0.7:
        logger_main.warning(
            f"⚠️ High memory after batch: {peak_memory_mb:.0f}MB / {limit_mb:.0f}MB "
            f"({usage_pct:.0f}%)"
        )
    logger_main.debug("🧹 Fetch-phase data deleted, GC forced")
    current_memory_mb, limit_mb, usage_pct = log_memory_usage("💾 Memory after batch cleanup")
    if current_memory_mb and current_memory_mb > limit_mb * 0.8:
        logger_main.warning(
            f"⚠️ Memory still high after cleanup: {current_memory_mb:.0f}MB ({usage_pct:.0f}%). "
            f"Possible memory leak?"
        )
    completed = len(valid_results)
    total = len(pairs_to_process)
    errored = total - completed - len(deferred_pairs)
    logger_main.info(
        f"🎯🧠 Evaluation: {completed} completed, {errored} errored, "
        f"{len(deferred_pairs)} deferred ({total} total)"
    )
    return valid_results, deferred_pairs

async def run_once() -> Optional[bool]:
    MAX_ALERTS_PER_RUN = cfg.MAX_ALERTS_PER_RUN
    all_results: List[Tuple[str, Dict[str, Any]]] = []
    correlation_id = uuid.uuid4().hex[:8]
    TRACE_ID.set(correlation_id)
    logger_run = logging.getLogger(f"macd_bot.run.{correlation_id}")
    start_time = time.time()
    sdb: Optional[RedisStateStore] = None
    lock: Optional[RedisLock] = None
    fetcher: Optional[DataFetcher] = None
    telegram_queue: Optional[TelegramQueue] = None
    lock_acquired = False
    lock_extension_task: Optional[asyncio.Task] = None
    alerts_sent_lock = asyncio.Lock()

    products_map: Optional[Dict[str, dict]] = None
    pairs_to_process: List[str] = []
    
    reference_time = get_trigger_timestamp()

    logger_run.info(
        f"🎯 Run started | Correlation ID: {correlation_id} | "
        f"Reference time: {reference_time} ({format_ist_time(reference_time)})"
    )
    logger_run.debug(
        f"Momentum gate active (all alerts) | 3-of-6 vote | "
        f"body_ratio_min={cfg.CPR_MOMENTUM_BODY_RATIO_MIN}"
    )
    if cfg.ENABLE_CPR:
        logger_run.info(
            f"CPR gate active | narrow below {cfg.CPR_THRESHOLD_PCT * 100:.2f}% of prev close | "
            f"wide CPR requires a move of at least {cfg.CPR_WIDE_MIN_MOVE_PCT:.2f}% from prev close"
        )
    else:
        logger_run.debug("CPR gate disabled")
    try:
        process = psutil.Process()
        container_memory_mb = process.memory_info().rss / 1024 / 1024
        limit_mb = cfg.MEMORY_LIMIT_BYTES / 1024 / 1024

        if container_memory_mb >= limit_mb:
            logger_run.critical(
                f"🚨 Memory limit exceeded at startup "
                f"({container_memory_mb:.1f}MB / {limit_mb:.1f}MB)"
            )
            return False

        logger_run.debug("📦 Initializing HTTP fetcher...")
        fetcher = DataFetcher(cfg.DELTA_API_BASE)
        pairs_to_process = list(cfg.PAIRS)
        products_map = build_products_map_from_cfg()

        if not pairs_to_process:
            logger_run.error("❌ No pairs configured - aborting")
            return False

        logger_run.info(f"🔄 Processing {len(pairs_to_process)} pairs from config")

        logger_run.debug("Connecting to Redis...")
        sdb = RedisStateStore(cfg.REDIS_URL)
        await sdb.connect()

        # Took / Skip button taps from earlier alerts: one getUpdates call, never fatal.
        if getattr(cfg, "ENABLE_TAKE_SKIP_BUTTONS", False) and not sdb.degraded:
            try:
                _fb = await asyncio.wait_for(
                    poll_feedback(sdb, cfg.TELEGRAM_BOT_TOKEN, cfg.TELEGRAM_CHAT_ID, list(cfg.PAIRS)), timeout=12.0,
                )
                if _fb:
                    logger_run.info(f"📝 Recorded {_fb} Took/Skip decision(s) from Telegram")

            except Exception as e:
                logger_run.debug(f"feedback poll skipped: {e}")

        # Three independent startup reads, issued together (one wait instead of three).
        valkey_usage_start: Dict[str, Optional[float]] = {}
        valkey_cmds_start: Dict[str, int] = {}
        _reset_prefetch_ok = False
        _reset_prefetch_val: Optional[str] = None
        if sdb and not sdb.degraded:
            async def _no_read() -> None:
                return None
            # The run lock is taken in the same round trip as the start-up reads below. They
            # only read; nothing state-changing runs until the lock result has been checked.
            lock = RedisLock(sdb._redis, "macd_bot_run", owner=sdb)
            _snap_r, _cb_r, _ovr_r, _reset_r, _cmds_r, _lock_r = await asyncio.gather(
                sdb.get_valkey_usage_snapshot(),
                sdb.get_metadata("circuit_breaker_state"),
                sdb.load_config_override(),
                # Daily-reset marker: needed ~100 lines later; read it in the
                # same round trip instead of a separate serial one.
                sdb.get_metadata("global:last_reset_date")
                if (cfg.ENABLE_PIVOT or cfg.ENABLE_VWAP) else _no_read(),
                sdb.get_valkey_commandstats(),
                lock.acquire(timeout=5.0),
                return_exceptions=True,
            )
            if isinstance(_lock_r, BaseException):
                lock.error = True
                lock_acquired = False
            else:
                lock_acquired = bool(_lock_r)
            valkey_cmds_start = {} if isinstance(_cmds_r, BaseException) else _cmds_r
            if not isinstance(_reset_r, BaseException):
                _reset_prefetch_ok = True
                _reset_prefetch_val = _reset_r
            if isinstance(_snap_r, BaseException):
                logger_run.debug(f"Valkey start snapshot unavailable: {_snap_r}")
            else:
                valkey_usage_start = _snap_r

            try:
                if isinstance(_cb_r, BaseException):
                    raise _cb_r
                if _cb_r:
                    await fetcher.circuit_breaker.restore(json_loads(_cb_r))
            except Exception as e:
                logger_run.warning(f"Could not restore circuit breaker state from Redis: {e}")

            if isinstance(_ovr_r, BaseException):
                logger_run.warning(f"Could not load config override from Redis (non-fatal): {_ovr_r}")
            elif _ovr_r:
                logger_run.warning(
                    "⚙️ Config override active from Redis this run: " + "; ".join(_ovr_r)
                )

        # ── Dynamic Vote Weights (Brain Phase 1.5 productionization) ────────
        if getattr(cfg, "BRAIN_AUTO_APPLY_DYNAMIC_WEIGHTS", False) and sdb and not sdb.degraded:
            try:
                dynamic_weights = await sdb.get_dynamic_weights()
                if dynamic_weights:
                    # Update CONFLUENCE_WEIGHTS in-place (gates.py already imports this)
                    from bot_config import CONFLUENCE_WEIGHTS
                    CONFLUENCE_WEIGHTS.update(dynamic_weights)
                    logger_run.info(
                        f"⚙️ Dynamic vote weights loaded from Redis: {len(dynamic_weights)} override(s)"
                    )
                else:
                    logger_run.info("No dynamic weights in Redis — using static CONFLUENCE_WEIGHTS")
            except Exception as e:
                logger_run.warning(f"Failed to load dynamic weights: {e} — using static CONFLUENCE_WEIGHTS")

        # Take the run lock BEFORE any destructive or state-changing start-up step
        # (Redis purge, daily reset, kill-switch clear): a second instance must not
        # touch shared state. The `finally` at the end of run_once releases it.
        if telegram_queue is None:
            telegram_queue = TelegramQueue(cfg.TELEGRAM_BOT_TOKEN, cfg.TELEGRAM_CHAT_ID)
        if sdb.degraded and not lock_acquired:
            logger_run.warning(
                "⚠️ Redis degraded — skipping distributed lock; "
                "no duplicate-run protection. Alerts remain fail-closed "
                "(dedup cannot claim keys)"
            )
            lock = None
            lock_acquired = False
        else:
            if lock is None:   # the start-up gather did not run (Redis degraded then)
                lock = RedisLock(sdb._redis, "macd_bot_run", owner=sdb)
                lock_acquired = await lock.acquire(timeout=5.0)
            if not lock_acquired and lock.error:
                await asyncio.sleep(1.0)
                lock_acquired = await lock.acquire(timeout=5.0)   # one retry on a Redis error only
            if not lock_acquired:
                logger_run.warning(
                    "⚠️ Could not take the run lock "
                    + ("(Redis error)" if lock.error else "(another instance is running)")
                    + " - exiting gracefully"
                )
                # Another instance running is a normal skip (exit 0). A Redis error is not: the
                # run did not happen, and an exit 0 would show as a success in GitHub and to the watchdog.
                return False if lock.error else None

        async def extend_lock_periodically(lock_obj: RedisLock, telegram_queue: TelegramQueue):
            while not shutdown_event.is_set():
                try:
                    if lock_obj.should_extend():
                        success = await lock_obj.extend(timeout=3.0)
                        if success:
                            logger_run.debug("🔒 Lock extended successfully")
                        else:
                            logger_run.critical("✘ Lock extension failed...")
                            try:
                                await telegram_queue.send(escape_markdown_v2(
                                    f"⚠️ Lock extension failed for {lock_obj.lock_key}"
                                ))
                            except Exception as e:
                                logger_run.error(f"Failed to send lock failure alert: {e}")
                            shutdown_event.set()
                            return

                    time_since_extend = time.monotonic() - lock_obj.last_extend_time
                    time_until_threshold = max(0, lock_obj.get_lock_extend_interval() - time_since_extend)
                    sleep_time = max(30, min(180, int(time_until_threshold * 0.75)))

                    try:
                        await asyncio.wait_for(shutdown_event.wait(), timeout=sleep_time)
                    except asyncio.TimeoutError:
                        pass
            
                except asyncio.CancelledError:
                    break

                except Exception as e:
                    logger_run.error(f"Lock extension task error: {e}")
                    await asyncio.sleep(60)

        lock_extension_task = (
            asyncio.create_task(extend_lock_periodically(lock, telegram_queue))
            if lock is not None else None
        )

        if os.getenv("REDIS_INVENTORY", "false").lower() == "true":
            if sdb and not sdb.degraded:
                try:
                    inv = await asyncio.wait_for(_redis_key_inventory(sdb), timeout=30.0)
                    logger_run.info("🗄️ Redis key inventory (prefix: keys / without TTL):")
                    for prefix, entry in sorted(inv.items(), key=lambda kv: -kv[1]["keys"]):
                        flag = "  ⚠️ no TTL" if entry["no_ttl"] else ""
                        logger_run.info(f"   {prefix}: {entry['keys']} / {entry['no_ttl']}{flag}")
                except Exception as e:
                    logger_run.warning(f"Redis inventory failed: {e}")
            else:
                logger_run.error("REDIS_INVENTORY=true but Redis is unavailable/degraded")

        if sdb.degraded and not sdb.degraded_alerted:
            logger_run.critical(
                "🚨 Redis is in degraded mode – dedup claims unavailable; "
                "alerts are blocked (fail-closed) until Redis recovers"
            )
        if sdb and not sdb.degraded and (cfg.ENABLE_PIVOT or cfg.ENABLE_VWAP):
            logger_run.debug("Checking daily reset conditions...")
            day_tracker_key = "global:last_reset_date"
            current_date_str = get_utc_date_key(reference_time)
            
            last_reset_date_str = None
            try:
                if _reset_prefetch_ok:
                    last_reset_date_str = _reset_prefetch_val
                else:
                    last_reset_date_str = await sdb.get_metadata(day_tracker_key)
            except Exception as e:
                logger_run.warning(f"Failed to get last reset date: {e}")

            if should_reset_daily_state(reference_time, last_reset_date_str):
                logger_run.info(f"🔄 New day detected ({current_date_str}). Resetting daily states...")
    
                all_delete_keys = []
    
                if cfg.ENABLE_PIVOT:
                    pivot_alerts = keys_for(kind="pivot")

                    for pair in pairs_to_process:
                        for alert_key in pivot_alerts:
                            redis_key = ALERT_KEYS.get(alert_key)
                            if redis_key:
                                all_delete_keys.append(f"{pair}:{redis_key}")
    
                if cfg.ENABLE_VWAP:
                    vwap_alerts = keys_for(config_flag="VWAP_RETEST_ENABLED")
                    for pair in pairs_to_process:
                        for alert_key in vwap_alerts:
                            redis_key = ALERT_KEYS.get(alert_key)
                            if redis_key:
                                all_delete_keys.append(f"{pair}:{redis_key}")
   
                reset_deleted_ok = True
                if all_delete_keys:
                    try:
                        # atomic_batch_update reports failure by returning False,
                        # it does not raise; check it so a failed delete is not
                        # recorded as a completed daily reset.
                        reset_deleted_ok = bool(
                            await sdb.atomic_batch_update([], deletes=all_delete_keys)
                        )
                    except Exception as e:
                        logger_run.error(
                            f"❌ Failed to delete daily reset keys: {e} — NOT marking the day as reset; "
                            "it will be retried on the next run"
                        )
                        reset_deleted_ok = False
                    if reset_deleted_ok:
                        logger_run.info(
                            f"✅ Cleared {len(all_delete_keys)} daily alert keys "
                            f"from {len(pairs_to_process)} pairs"
                        )
                    else:
                        logger_run.error(
                            "❌ Daily reset delete did not complete — NOT marking the day as reset; "
                            "it will be retried on the next run"
                        )

                if reset_deleted_ok:
                    try:
                        await sdb.set_metadata(day_tracker_key, current_date_str)
                        logger_run.info(f"✅ Daily reset complete ({current_date_str})")
                    except Exception as e:
                        logger_run.error(f"❌Failed to save reset date: {e}")
            else:
                logger_run.debug(f"No daily reset needed (last reset: {last_reset_date_str})")

        if sdb.degraded and not sdb.degraded_alerted:
            if telegram_queue is None:
                telegram_queue = TelegramQueue(cfg.TELEGRAM_BOT_TOKEN, cfg.TELEGRAM_CHAT_ID)
            await telegram_queue.send(escape_markdown_v2(
                f"⚠️ {cfg.BOT_NAME} - REDIS DEGRADED MODE\n"
                f"Dedup claims cannot be taken, so ALL alerts are blocked (fail-closed) "
                f"until Redis recovers. No alerts will be sent.\n"
                f"Time: {format_ist_time()}"
            ))
            sdb.degraded_alerted = True

        if cfg.SEND_TEST_MESSAGE:
            await telegram_queue.send(escape_markdown_v2(
                f"🔥 {cfg.BOT_NAME} - Run Started\n"
                f"Date: {format_ist_time(datetime.now(timezone.utc))}\n"
                f"Correlation ID: {correlation_id}\n"
                f"Pairs: {len(pairs_to_process)}"
            ))

        logger_run.debug(
            f"🔔 Processing {len(pairs_to_process)} pairs using optimized parallel architecture"
        )

        logger_run.info("Starting evaluation phase...")      
        alerts_sent_ref = [0] 
        reset_dedup_stats()
        reset_dlq_stats()
        LAST_CANDLE_OK_THIS_RUN.clear()
        try:
            await replay_telegram_dlq(sdb, telegram_queue, logger_run)
        except Exception as e:
            logger_run.warning(f"Telegram DLQ replay failed (non-fatal): {e}")
        all_results, deferred_pairs = await process_pairs_with_workers(
            fetcher, products_map, pairs_to_process, sdb, telegram_queue, 
            correlation_id, lock, reference_time,
            alerts_sent_ref, alerts_sent_lock, MAX_ALERTS_PER_RUN
        )
        try:
            await sdb.flush_candidate_events()
        except Exception as e:
            logger_run.warning(f"Candidate event flush failed (non-fatal, rows are in the file archive): {e}")
        logger_run.debug("Cleanup phase with normal garbage collection...")
        fetcher_stats = fetcher.get_stats()

        total_required = fetcher_stats['candles']['success'] + fetcher_stats['candles']['failed']
        candles_str = f"{fetcher_stats['candles']['success']}/{total_required}"

        logger_run.info(
            f"Fetch Stats | "
            f"Products: config only | "
            f"Candles: {candles_str}"
        )
        if "rate_limiter" in fetcher_stats and fetcher_stats["rate_limiter"].get("total_waits", 0) > 0:
            rate_stats = fetcher_stats["rate_limiter"]
            logger_run.info(
                f"🚦 Rate limiting | "
                f"Waits: {rate_stats['total_waits']} | "
                f"Total wait: {rate_stats['total_wait_time_seconds']:.1f}s"
            )
        final_memory_mb = process.memory_info().rss / 1024 / 1024
        memory_delta = final_memory_mb - container_memory_mb
        try:
            if sdb:
                await sdb.flush_candidate_events()      # no-op (0 commands) when the buffer is empty
        except Exception as e:
            logger_run.warning(f"Candidate event flush failed (non-fatal, rows are in the file archive): {e}")
        run_duration = time.time() - start_time
        redis_status = "OK" if (sdb and not sdb.degraded) else "DEGRADED"
        valkey_usage_end: Dict[str, Optional[float]] = {}
        _cmds_end_r: Any = None   # end commandstats, read in the same round trip as the end snapshot
        if sdb and not sdb.degraded:
            try:
                _snap_end_r, _cmds_end_r = await asyncio.gather(
                    sdb.get_valkey_usage_snapshot(),
                    sdb.get_valkey_commandstats(),
                    return_exceptions=True,
                )
                if isinstance(_snap_end_r, BaseException):
                    raise _snap_end_r
                valkey_usage_end = _snap_end_r
            except Exception as e:
                logger_run.debug(f"Valkey end snapshot unavailable: {e}")
                valkey_usage_end = {}
        redis_mem_pct = valkey_usage_end.get("memory_pct")
        redis_mem_field = f" ({redis_mem_pct}% mem)" if redis_mem_pct is not None else ""

        deferred_n = len(deferred_pairs)
        summary = (
            f"🎯🌏 RUN COMPLETE | "
            f"Duration: {run_duration:.1f}s | "
            f"Pairs: {len(all_results)}/{len(pairs_to_process)} | "
            f"Deferred: {deferred_n} | "
            f"Alerts: {alerts_sent_ref[0]} (+{int(ELLIOTT_RUN_STATS.get('delivered', 0))} Elliott) | "
            f"OI/Funding blocks: {fetcher_stats.get('oi_funding_blocks', 0)} | "
            f"Memory: {int(final_memory_mb)}MB (Δ{memory_delta:+.0f}MB) | "
            f"Redis: {redis_status}{redis_mem_field}"
        )
        logger_run.info(summary)
        if sdb is not None and sdb.degraded and not sdb.degraded_alerted:
            try:
                await telegram_queue.send(escape_markdown_v2(
                    f"⚠️ {cfg.BOT_NAME} - Redis degraded DURING this run. "
                    f"Alerts evaluated after the failure were blocked (fail-closed).\n"
                    f"Time: {format_ist_time()}"
                ))
                sdb.degraded_alerted = True
            except Exception as e:
                logger_run.warning(f"Mid-run degraded notice failed: {e}")
        _dedup_line = format_dedup_summary(DEDUP_STATS)
        logger_run.info(f"🔁 {_dedup_line}")
        if any(DLQ_STATS.values()):
            logger_run.info(
                "📮 Telegram DLQ | " + " | ".join(f"{k} {v}" for k, v in DLQ_STATS.items() if v)
            )
        if deferred_n:
            logger_run.warning(
                f"⏸️ Deferred pairs this run (memory soft-stop): {deferred_pairs[:20]}"
                + (" ..." if deferred_n > 20 else "")
            )

        # Structured summary for workflow artifacts / external monitors
        candle_freshness: Dict[str, Any] = {"pairs": {}, "stale": []}
        try:
            _tail_live = bool(sdb and not sdb.degraded)

            async def _no_plan_state() -> None:
                return None

            async def _no_dlq() -> None:
                return None

            async def _local_candles() -> Dict[str, int]:
                return dict(LAST_CANDLE_OK_THIS_RUN)

            # Independent reads for the summary, issued together.
            _merged_r, _ps_raw_r, _dlq_pending_r = await asyncio.gather(
                (sdb.merge_last_successful_candles(dict(LAST_CANDLE_OK_THIS_RUN))
                 if _tail_live else _local_candles()),
                (sdb.get_metadata("brain_plan_state") if _tail_live else _no_plan_state()),
                (sdb.dlq_count() if _tail_live else _no_dlq()),
                return_exceptions=True,
            )
            if isinstance(_merged_r, BaseException):
                raise _merged_r
            _merged_candles = _merged_r
            candle_freshness = build_candle_freshness(
                pairs_to_process, _merged_candles, LAST_CANDLE_OK_THIS_RUN,
                int(time.time()), int(cfg.LAST_CANDLE_STALE_AFTER_SEC),
            )
            if candle_freshness["stale"] and sdb and not sdb.degraded:
                try:
                    # One Telegram notice per distinct stale set per cooldown window:
                    # a pair that stays dead (delisted, API gap) used to message every
                    # 15 minutes. A change in the set gets a new signature, so a newly
                    # stale pair is still reported straight away.
                    _stale_sig = hashlib.sha1(
                        ",".join(sorted(candle_freshness["stale"])).encode("utf-8")
                    ).hexdigest()[:10]
                    if await sdb.claim_notice(f"stale_candles:{_stale_sig}", STALE_NOTICE_COOLDOWN_SEC):
                        await telegram_queue.send(escape_markdown_v2(
                            f"🕒 {cfg.BOT_NAME}: no fresh candle for {len(candle_freshness['stale'])} pair(s): "
                            f"{', '.join(candle_freshness['stale'][:8])}"
                        ))
                except Exception:
                    pass
            if candle_freshness["stale"]:
                logger_run.warning(
                    f"🕒 Pairs without a fresh successful candle: "
                    f"{candle_freshness['stale'][:20]}"
                )
            _plan_state = None
            try:
                if isinstance(_ps_raw_r, BaseException):
                    raise _ps_raw_r
                _plan_state = json_loads(_ps_raw_r) if _ps_raw_r else None
            except Exception as _ps_err:
                logger_run.debug(f"Could not read brain plan state: {_ps_err}")
            structured = {
                "correlation_id": correlation_id,
                "duration_sec": round(run_duration, 2),
                "pairs_configured": len(pairs_to_process),
                "pairs_completed": len(all_results),
                "pairs_deferred": deferred_n,
                "deferred_pairs": deferred_pairs[:50],
                "alerts_sent": alerts_sent_ref[0],
                "elliott_alerts_sent": int(ELLIOTT_RUN_STATS.get("delivered", 0)),
                "oi_funding_blocks": fetcher_stats.get("oi_funding_blocks", 0),
                "memory_mb_start": round(container_memory_mb, 1),
                "memory_mb_end": round(final_memory_mb, 1),
                "memory_delta_mb": round(memory_delta, 1),
                "redis_status": redis_status,
                "redis_recovery": {
                    "attempts": getattr(sdb, "recovery_attempts", 0),
                    "successes": getattr(sdb, "recovery_successes", 0),
                },
                "redis_mem_pct": redis_mem_pct,
                "brain_enabled": bool(getattr(cfg, "ENABLE_BRAIN", False)),
                "daily_cache": getattr(fetcher, "_last_daily_cache_stats", None),
                "telegram": {
                    "sent_ok": getattr(telegram_queue, "sent_ok", 0),
                    "sent_failed": getattr(telegram_queue, "sent_failed", 0),
                },
                "dedup": dict(DEDUP_STATS),
                "dedup_text": _dedup_line,
                "telegram_dlq": {
                    **DLQ_STATS,
                    "pending": (None if isinstance(_dlq_pending_r, BaseException) else _dlq_pending_r),
                },
                "last_successful_candle": candle_freshness["pairs"],
                "stale_candle_pairs": candle_freshness["stale"],
                "brain_plan_state": _plan_state,
                "timestamp": int(time.time()),
            }
            summary_path = os.environ.get(
                "RUN_SUMMARY_PATH", "/tmp/data-repo/run_summary.json"
            )
            try:
                os.makedirs(os.path.dirname(summary_path) or ".", exist_ok=True)
            except Exception:
                pass
            with open(summary_path, "w", encoding="utf-8") as fh:
                fh.write(json_dumps(structured))
            logger_run.info(f"Structured run summary written → {summary_path}")
        except Exception as e:
            logger_run.debug(f"Could not write structured run summary: {e}")

        start_commands = valkey_usage_start.get("total_commands_processed")
        end_commands = valkey_usage_end.get("total_commands_processed")
        if start_commands is not None and end_commands is not None and end_commands >= start_commands:
            logger_run.info(f"🗄️ Valkey commands this run: {int(end_commands - start_commands)}")
            try:
                _cmds_end = {} if (not sdb or isinstance(_cmds_end_r, BaseException) or _cmds_end_r is None) else _cmds_end_r
                _delta = {c: n - valkey_cmds_start.get(c, 0) for c, n in _cmds_end.items()
                          if n - valkey_cmds_start.get(c, 0) > 0}
                if _delta:
                    _top = sorted(_delta.items(), key=lambda kv: -kv[1])[:8]
                    logger_run.info("🗄️ Valkey by command (server-wide): " + ", ".join(f"{c}={n}" for c, n in _top))
                # CLIENT INFO + CLIENT LIST cost 2 commands and have said "foreign: none" on every run;
                # one look every 8th 15-minute slot (2 hours) keeps the watch without paying each run.
                _cb = (await sdb.get_valkey_client_breakdown()
                       if sdb and (int(time.time()) // 900) % 8 == 0 else {})
                if _cb:
                    logger_run.info(
                        f"🗄️ Valkey clients: own tot-cmds={_cb['own']} | {_cb['total_conns']} conn(s) | "
                        f"foreign: {'; '.join(_cb['foreign'][:6]) or 'none'}"
                    )
            except Exception as e:
                logger_run.debug(f"Valkey breakdown skipped: {e}")

        if redis_mem_pct is not None:
            if redis_mem_pct >= 90:
                logger_run.critical(f"🚨 Redis/Valkey memory CRITICAL — {redis_mem_pct}% of plan limit")
            elif redis_mem_pct >= 80:
                logger_run.warning(f"⚠️ Redis/Valkey memory high — {redis_mem_pct}% of plan limit")

        # The Brain report no longer runs here: the learner workflow generates it
        # (see learner.py --brain-report / BRAIN_REPORT_EVERY_HOURS), so this run ends
        # right after the alerts are delivered.

        if getattr(cfg, "ENABLE_RUN_DIAGNOSTIC_TELEGRAM", False):
            try:
                _stale = candle_freshness["stale"]
                if _stale or any(DLQ_STATS.values()) or any(DEDUP_STATS.values()):
                    _diag = [f"🩺 Run diagnostic | {format_ist_time()}", _dedup_line]
                    if any(DLQ_STATS.values()):
                        _diag.append(
                            "Telegram DLQ: "
                            + ", ".join(f"{k} {v}" for k, v in DLQ_STATS.items() if v)
                        )
                    if _stale:
                        _diag.append(f"Stale candles: {', '.join(_stale[:10])}")
                    await telegram_queue.send(escape_markdown_v2("\n".join(_diag)))
            except Exception as e:
                logger_run.debug(f"Run diagnostic Telegram failed: {e}")

        if pairs_to_process and not all_results and not deferred_pairs:
            logger_run.critical("🚨 0 pairs completed evaluation this run (fetch/parse/evaluation all failed) - marking run failed")
            try:
                if await sdb.claim_notice("zero_pairs_completed", 3600):
                    await telegram_queue.send(escape_markdown_v2(
                        f"🚨 {cfg.BOT_NAME}: 0/{len(pairs_to_process)} pairs completed evaluation this run. Check the run log."
                    ))
            except Exception as e:
                logger_run.warning(f"Zero-completed notice failed: {e}")
            return False
        return True

    except asyncio.TimeoutError:
        logger_run.error("⚠️ Run timed out - exceeded RUN_TIMEOUT_SECONDS")
        return False

    except asyncio.CancelledError:
        # Re-raise: asyncio.timeout() in main_with_cleanup cancels this task when
        # RUN_TIMEOUT_SECONDS expires and can only turn that cancellation into its
        # TimeoutError if it propagates. Swallowing it here made the hard-deadline
        # handler dead code and logged a deadline hit as "shutdown signal received".
        # The finally block below still runs the full resource cleanup.
        logger_run.warning("❌ Run cancelled (hard deadline or shutdown) - cleaning up")
        raise

    except Exception as e:
        logger_run.exception(f"❌ Fatal error in run_once: {e}")

        if telegram_queue:
            try:
                await telegram_queue.send(escape_markdown_v2(
                    f"❌ {cfg.BOT_NAME} - FATAL ERROR\n"
                    f"Error: {str(e)[:200]}\n"
                    f"Correlation ID: {correlation_id}\n"
                    f"Time: {format_ist_time()}"
                ))
            except Exception:
                logger_run.error("Failed to send error notification")
     
        return False

    finally:
        logger_run.debug("🧹 Starting resource cleanup...")
        if lock_extension_task:
            try:
                lock_extension_task.cancel()
                await asyncio.wait_for(lock_extension_task, timeout=1.0)
            except (asyncio.CancelledError, asyncio.TimeoutError):
                pass

            except Exception as e:
                logger_run.error(f"Error cancelling lock extension task: {e}")

        async def _release_lock() -> None:
            if lock_acquired and lock and lock.acquired_by_me:
                try:
                    await asyncio.wait_for(lock.release(timeout=3.0), timeout=4.0)
                    logger_run.debug("🔏 Redis lock released")
                except asyncio.TimeoutError:
                    logger_run.error("Timeout releasing lock")
                except Exception as e:
                    logger_run.error(f"Error releasing lock: {e}", exc_info=False)

        async def _persist_breaker() -> None:
            if sdb and not sdb.degraded and fetcher:
                try:
                    cb_snapshot = await fetcher.circuit_breaker.snapshot()
                    await asyncio.wait_for(
                        sdb.set_metadata("circuit_breaker_state", json_dumps(cb_snapshot), ttl=3600),
                        timeout=2.0
                    )
                except asyncio.TimeoutError:
                    logger_run.error("Timeout persisting circuit breaker state")
                except Exception as e:
                    logger_run.error(f"Error persisting circuit breaker state: {e}", exc_info=False)

        # Two independent Redis writes: one wait instead of two.
        await asyncio.gather(_release_lock(), _persist_breaker())

        if sdb:
            try:
                await asyncio.wait_for(sdb.close(), timeout=3.0)
                logger_run.debug("✅ Redis connection closed")
            except asyncio.TimeoutError:
                logger_run.error("Timeout closing Redis")
            except Exception as e:
                logger_run.error(f"Error closing Redis: {e}", exc_info=False)
                
        try:
            await asyncio.wait_for(
                RedisStateStore.shutdown_global_pool(),
                timeout=5.0
            )
        except asyncio.TimeoutError:
            logger_run.error("Timeout shutting down Redis pool")
        except Exception as e:
            logger_run.error(f"Error shutting down Redis pool: {e}")

        try:
            await asyncio.wait_for(
                SessionManager.close_session(),
                timeout=5.0
            )
            logger_run.debug("HTTP session closed")
        except asyncio.TimeoutError:
            logger_run.error("Timeout closing HTTP session")
        except Exception as e:
            logger_run.error(f"Error closing HTTP session: {e}", exc_info=False)

        try:
            TRACE_ID.set("")
            PAIR_ID.set("")
        except Exception:
            pass

        try:
            gc.collect()
            if cfg.DEBUG_MODE:
                logger_run.debug("🥃 Final garbage collection completed")
        except Exception as e:
            logger_run.debug(f"GC error: {e}")

        logger_run.debug("🧹 Resource cleanup finished")

_UVLOOP_AVAILABLE = False
try:
    import uvloop
    _UVLOOP_AVAILABLE = True
    try:
        import hiredis
        _hiredis_status = f"hiredis {hiredis.__version__} enabled"
    except ImportError:
        _hiredis_status = "hiredis NOT found (redis-py using pure-python parser)"
    logger.info(f"🌎 uvloop ready (loop_factory) | orjson enabled | {_hiredis_status}")

except ImportError:
    logger.info(f"❌ uvloop not available (using default) | {JSON_BACKEND} enabled")

async def run_maintenance(clear_redis: bool, clear_kill_switch: bool) -> bool:
    """One-shot maintenance, started by the 'Cleanup outcome archives' workflow
    (--clear-redis / --clear-kill-switch). These used to be toggles on the 15-minute
    alert run; they now run in their own short job so the alert run stays lean.
    Holds the same run lock as the alert run, so a purge never interleaves with one."""
    sdb = RedisStateStore(cfg.REDIS_URL)
    await sdb.connect()
    lock: Optional[RedisLock] = None
    ok = True
    telegram_queue = TelegramQueue(cfg.TELEGRAM_BOT_TOKEN, cfg.TELEGRAM_CHAT_ID)
    try:
        if sdb.degraded or not sdb._redis:
            logger_main.error("Maintenance: Redis is unavailable/degraded - nothing done")
            return False

        # Wait up to ~90s for a running alert run to finish (they last about 20s).
        lock = RedisLock(sdb._redis, "macd_bot_run", owner=sdb)
        got = False
        for _ in range(30):
            got = await lock.acquire(timeout=5.0)
            if got:
                break
            await asyncio.sleep(3.0)
        if not got:
            logger_main.error(
                "Maintenance: could not take the run lock within ~90s "
                "(an alert run is busy, or Redis errored) - nothing done"
            )
            return False

        if clear_redis:
            logger_main.warning("🚨 --clear-redis requested — purging outcomes + Brain-derived state...")
            try:
                st, dd, pend, sp, ast, sst, shc, strm, dcache = await _clear_all_redis_states(
                    sdb, list(cfg.PAIRS), logger_main,
                    clear_active_states=True,
                    clear_dedups=True,
                    clear_pending_outcomes=True,
                    clear_shadow_pending=True,
                    clear_alert_stats=True,
                    clear_shadow_stats=True,
                    clear_outcome_streams=True,
                    clear_daily_cache=True,
                    clear_brain_derived=True,
                )
                parts = []
                if st: parts.append(f"States: {st}")
                if dd: parts.append(f"Dedups: {dd}")
                if pend: parts.append(f"Pending: {pend}")
                if sp: parts.append(f"ShadowPending: {sp}")
                if ast: parts.append(f"AlertStats: {ast}")
                if sst: parts.append(f"ShadowStats: {sst}")
                if shc: parts.append(f"ShadowHiConf: {shc}")
                if strm: parts.append(f"Streams: {strm}")
                if dcache: parts.append(f"DailyCache: {dcache}")
                cleared_str = " | ".join(parts) if parts else "Nothing cleared"
                partial = bool(getattr(sdb, "_last_purge_incomplete", None))
                if partial:
                    ok = False
                await telegram_queue.send(escape_markdown_v2(
                    f"🧹 {cfg.BOT_NAME} Redis purge {'PARTIAL' if partial else 'complete'}\n"
                    f"{cleared_str}\n"
                    f"Time: {format_ist_time()}"
                ))
            except Exception as e:
                ok = False
                logger_main.error(f"Redis purge failed: {e!r}")

        if clear_kill_switch:
            logger_main.warning("🔓 --clear-kill-switch requested — manually clearing kill switch...")
            try:
                cleared = await BrainEngine(sdb).clear_kill_switch()
            except Exception as e:
                logger_main.error(f"Kill switch clear raised an exception: {e!r}")
                cleared = False
            if cleared:
                await telegram_queue.send(escape_markdown_v2(
                    f"🔓 {cfg.BOT_NAME} Kill switch manually cleared\n"
                    f"Time: {format_ist_time()}"
                ))
            else:
                ok = False
                logger_main.error("Kill switch clear failed (see logs above)")
                await telegram_queue.send(escape_markdown_v2(
                    f"⚠️ {cfg.BOT_NAME} Kill switch clear FAILED — check Redis/logs\n"
                    f"Time: {format_ist_time()}"
                ))
        return ok
    finally:
        if lock is not None:
            try:
                await lock.release()
            except Exception as e:
                logger_main.warning(f"Maintenance: lock release failed: {e!r}")
        try:
            await asyncio.wait_for(sdb.close(), timeout=3.0)
        except Exception:
            pass
        try:
            await asyncio.wait_for(SessionManager.close_session(), timeout=5.0)
        except Exception:
            pass

def run_async(coro):
    """asyncio.run() using uvloop's loop factory instead of a global policy.

    asyncio.set_event_loop_policy() is deprecated in Python 3.15 and removed in
    3.16. loop_factory= is the supported replacement (Python 3.12+). On older
    interpreters we fall back to uvloop.run(), and to plain asyncio.run() when
    uvloop is not installed at all.
    """
    if not _UVLOOP_AVAILABLE:
        return asyncio.run(coro)
    if sys.version_info >= (3, 12):
        return asyncio.run(coro, loop_factory=uvloop.new_event_loop)
    return uvloop.run(coro)

if __name__ == "__main__":
    aot_bridge.ensure_initialized()

    if not aot_bridge.is_using_aot():
        reason = aot_bridge.get_fallback_reason() or "Unknown"
        logger.warning("❌ AOT not available, using JIT fallback. Reason: %s", reason)
        logger.warning("⚠️ Performance may be degraded. First run may be slow.")

        if os.getenv("REQUIRE_AOT", "false").lower() == "true":
            logger.critical("❌ REQUIRE_AOT=true but AOT unavailable - exiting")
            sys.exit(1)
    else:
        logger.info("✅ Verified: AOT artifacts loaded successfully")

    if os.getenv("NUMERIC_SELFTEST_ENABLED", "true").lower() == "true":
        import numeric_selftest
        selftest_ok, selftest_failures = numeric_selftest.run_self_test()
        if selftest_ok:
            logger.info(
                "✅ Numeric self-test passed (%s backend)",
                aot_bridge.active_backend_module()
            )
        else:
            for msg in selftest_failures:
                logger.critical("❌ Numeric self-test failure: %s", msg)
            if os.getenv("NUMERIC_SELFTEST_STRICT", "true").lower() == "true":
                logger.critical("❌ NUMERIC_SELFTEST_STRICT=true and self-test failed - exiting")
                sys.exit(1)
            else:
                logger.warning("⚠️ Continuing despite self-test failure (NUMERIC_SELFTEST_STRICT=false)")

    parser = argparse.ArgumentParser(
        prog="macd_unified",
        description="Unified MACD/alerts runner with NumPy optimization"
    )
    parser.add_argument("--debug", action="store_true", help="Enable DEBUG logging")
    parser.add_argument("--validate-only", action="store_true", help="Validate config and exit")
    parser.add_argument("--skip-warmup", action="store_true", help="Skip Numba JIT warmup")
    parser.add_argument("--apply-brain", action="store_true", help="Apply the last Brain action plan and exit")
    parser.add_argument("--clear-redis", action="store_true",
                        help="Purge outcomes + Brain-derived Redis state and exit (used by the cleanup workflow)")
    parser.add_argument("--clear-kill-switch", action="store_true",
                        help="Clear the kill switch and exit (used by the cleanup workflow)")
    parser.add_argument("--alert-only", action="store_true",
                        help="Run ONLY the alert path (fetch → evaluate → resolve → dispatch). "
                             "Skips Brain analysis entirely. "
                             "Default behaviour (no flag) still runs both for backward compatibility.")
    args = parser.parse_args()

    if args.debug:
        logger.setLevel(logging.DEBUG)
        for h in logger.handlers:
            h.setLevel(logging.DEBUG)
        logger.info("Debug mode enabled via CLI flag")

    try:
        validate_runtime_config()
    except ValueError as e:
        logger.critical(f"Configuration validation failed: {e}")
        sys.exit(1)

    if args.apply_brain:
        async def apply_brain_and_exit():
            from alerts import TelegramQueue

            sdb = RedisStateStore(cfg.REDIS_URL)
            await sdb.connect()
            telegram_queue = TelegramQueue(cfg.TELEGRAM_BOT_TOKEN, cfg.TELEGRAM_CHAT_ID)

            try:
                brain = BrainEngine(sdb)
                return await brain.apply_pending_plan(telegram_queue, logger_main)
            except Exception as e:
                logger_main.critical(f"Apply brain failed: {e}")
                return False
            finally:
                await sdb.close()

        success = run_async(apply_brain_and_exit())
        sys.exit(0 if success else 1)

    if args.clear_redis or args.clear_kill_switch:
        success = run_async(run_maintenance(args.clear_redis, args.clear_kill_switch))
        sys.exit(0 if success else 1)

    if args.alert_only:
        _ALERT_ONLY_MODE = True

    if args.validate_only:
        logger.info("Configuration validation passed - exiting (--validate-only mode)")
        sys.exit(0)

    if not args.skip_warmup:
        warmup_if_needed()
    else:
        logger.info("Skipping Numba warmup (faster startup)")

    async def main_with_cleanup():
        # SIGTERM/SIGINT (workflow `timeout`, docker stop) and a lost run lock only
        # SET shutdown_event; nothing used to stop the run itself, so it kept going
        # until the 15s SIGKILL grace ended and skipped the cleanup in run_once's
        # finally block (lock release, breaker snapshot, Redis/HTTP close).
        # Cancel the run as soon as the event is set so that cleanup does run.
        main_task = asyncio.current_task()

        async def _cancel_on_shutdown() -> None:
            await shutdown_event.wait()
            logger.warning("Shutdown requested - cancelling the run so cleanup can finish")
            if main_task is not None:
                main_task.cancel()

        watcher = asyncio.ensure_future(_cancel_on_shutdown())
        try:
            async with asyncio.timeout(cfg.RUN_TIMEOUT_SECONDS):
                return await run_once()
        except TimeoutError:
            logger.critical(
                "Run exceeded hard deadline: %ss",
                cfg.RUN_TIMEOUT_SECONDS
            )
            return False
        finally:
            watcher.cancel()
    try:
        success = run_async(main_with_cleanup())
        if success is None:
            logger.info(" Run skipped (another instance already running) — not a failure")
            sys.exit(0)
        elif success:
            sys.exit(0)
        else:
            logger.error("❌ Bot run failed")
            sys.exit(1)
    except (asyncio.CancelledError, KeyboardInterrupt):
        logger.info("Bot stopped by timeout or user interrupt")
        sys.exit(130)
    except Exception as exc:
        logger.critical(f"Fatal error: {exc}", exc_info=True)
        sys.exit(1)