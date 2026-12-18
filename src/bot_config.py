"""bot_config — the BotConfig settings model, load_config()/cfg singleton, logger setup and runtime validation. Static building blocks live in config_base and are re-exported here.

Split out of the original module without logic changes; the original
module remains as a facade re-exporting every name."""
from __future__ import annotations
import os
import sys
import re
import logging
import asyncio
from pathlib import Path
from typing import Dict, Any, List, Literal, Optional
from datetime import datetime, timezone
from pydantic import BaseModel, Field, field_validator, model_validator, ConfigDict, PrivateAttr
from config_base import (
    CONFLUENCE_WEIGHTS,
    Constants,
    SafeFormatter,
    TraceContextFilter,
    _IST_TZ,
    json_loads,
)

class BotConfig(BaseModel):
    model_config = ConfigDict(extra='forbid')
    _validation_warnings: List[str] = PrivateAttr(default_factory=list)
    TELEGRAM_BOT_TOKEN: str = Field(..., min_length=1)
    TELEGRAM_CHAT_ID: str = Field(..., min_length=1)
    REDIS_URL: str = Field(..., min_length=1)
    DELTA_API_BASE: str = Field(..., min_length=1)
    DEBUG_MODE: bool = Field(default=False)
    SEND_TEST_MESSAGE: bool = Field(default=False, description="Send test message on startup")
    BOT_NAME: str = "Unified Alert Bot"
    PAIRS: List[str] = Field(default=["ETHUSD", "AVAXUSD", "XRPUSD", "BNBUSD", "LTCUSD", "DOTUSD", "ADAUSD", "SUIUSD", "AAVEUSD", "SOLUSD", "PAXGUSD", "PIPPINUSD", "RIVERUSD", "BLESSUSD", "BASEDUSD","SKYAIUSD","HUSD","EDENUSD","XAUTUSD", "ZECUSD", "LABUSD", "BTCUSD", "LINKUSD", "ARBUSD", "KITEUSD", "VVVUSD", "BEATUSD", "BILLUSD", "BCHUSD", "WLDUSD" ], min_length=1) 
    PPO_FAST: int = Field(default=7, ge=1, le=50, description="PPO fast period")
    PPO_SLOW: int = Field(default=16, ge=2, le=100, description="PPO slow period")
    PPO_SIGNAL: int = Field(default=5, ge=1, le=25, description="PPO signal period")
    RMA_50_PERIOD: int = Field(default=50, ge=10, le=200, description="RMA 50 period")
    RMA_200_PERIOD: int = Field(default=200, ge=50, le=500, description="RMA 200 period")
    VOLUME_EMA_LENGTH: int = Field(default=20, ge=2, le=100, description="EMA period for 15m volume, used as wide-CPR confirmation (candle volume > EMA)")
    ENABLE_PPO_ALERTS: bool = Field(default=True, description="Master switch for PPO cross alerts: signal-line cross, zero-line cross, adaptive-threshold cross (6 alert types)")
    ENABLE_PPOHIST_ALERT: bool = Field(default=True, description="Enable PPO Histogram Reversal alerts (ppohist_buy/sell). Independent of ENABLE_PPO_GATE, which drives the unrelated PPO trend-gate/confluence logic")   
    ENABLE_RSI_ALERTS: bool = Field(default=True, description="Master switch for RSI cross alerts: EMA5 cross, adaptive-threshold cross (4 alert types). Independent of RSI_GUARD_ENABLED, which is an unrelated trend gate")
    ENABLE_HIST_RMA: bool = Field(default=True, description="Enable RMA 10/30 histogram reversal alerts")
    HIST_RMA_FAST: int = Field(default=10, ge=2, le=100, description="Histogram RMA fast period")
    HIST_RMA_SLOW: int = Field(default=30, ge=5, le=200, description="Histogram RMA slow period")
    ENABLE_PPO_GATE: bool = Field(default=True, description="Enable PPO(32,84,20) as trend gate")
    PPO_GATE_FAST: int = Field(default=32, ge=1, le=100, description="Gate PPO fast period")
    PPO_GATE_SLOW: int = Field(default=84, ge=2, le=200, description="Gate PPO slow period")
    PPO_GATE_SIGNAL: int = Field(default=20, ge=1, le=50, description="Gate PPO signal period")
    PPOHIST_WARMUP_BUFFER_BARS: int = Field(default=56, ge=0, le=200)
    RSI_GUARD_ENABLED: bool = Field(default=False, description="Enable RSI(89) Kalman-smoothed vs EMA(50) as an alternate trend gate, OR'd with PPO gate")
    RSI_GUARD_RSI_LEN: int = Field(default=89, ge=2, le=200, description="RSI Guard RSI length")
    RSI_GUARD_KALMAN_LEN: int = Field(default=9, ge=1, le=50, description="RSI Guard Kalman smoothing length")
    RSI_GUARD_EMA_LEN: int = Field(default=50, ge=1, le=200, description="RSI Guard EMA length applied to Kalman-smoothed RSI")
    MOMENTUM_OSCILLATOR_ENABLED: bool = Field(default=True, description="Enable the AlgoAlpha Momentum Oscillator as the third oscillator-group vote (buy: vf > 0, sell: vf < 0). Replaces the removed Tenkan/Kijun guard")
    MOMENTUM_OSCILLATOR_LENGTH: int = Field(default=10, ge=2, le=200, description="Underlying Momentum Oscillator length (Pine: Underlying Momentum Oscillator Length)")
    SRSI_RSI_LEN: int = 14
    SRSI_KALMAN_LEN: int = 9
    SRSI_EMA_LEN: int = 5
    ATR_SHORT: int = Field(default=5, ge=1, le=50)
    ATR_LONG: int = Field(default=14, ge=2, le=200)
    MAX_PARALLEL_FETCH: int = Field(15, ge=1, le=20)
    HTTP_TIMEOUT: int = 15
    CANDLE_FETCH_RETRIES: int = 3
    CANDLE_FETCH_BACKOFF: float = 1.5
    RUN_TIMEOUT_SECONDS: int = 480
    FETCH_PHASE_TIMEOUT_SEC: int = 90
    TCP_CONN_LIMIT: int = 16
    TCP_CONN_LIMIT_PER_HOST: int = 16
    TELEGRAM_RETRIES: int = 3
    MEMORY_LIMIT_BYTES: int = 400_000_000
    STATE_EXPIRY_DAYS: int = 11
    STATS_TTL_DAYS: int = Field(default=0, ge=0, le=365, description="Expiry of the win/loss counter hashes (alert_stats, shadow_stats and their session and high-confidence variants). 0 = use STATE_EXPIRY_DAYS. A counter only gets its expiry refreshed when that pair+key resolves a trade, so a key that trades less often than the expiry loses its whole history; set this at or above BRAIN_ANALYSIS_WINDOW_DAYS")
    LOG_LEVEL: str = "INFO"
    ENABLE_BATCHED_ALERTS: bool = Field(default=True, description="Combine all pair alerts into one run-level message instead of sending per-pair")
    ALERT_MERGE_SAME_CANDLE: bool = Field(default=False, description="Put every alert of one candle into ONE Telegram message with one footer, by editing the message already sent. EMA21 / SMC / Elliott signals for the same pair and side go on the setup line of its confluence block; the same signals for another pair are added as a block of their own, bias-dominant side first. Display only: claims, caps, recording and outcomes are unchanged. Off = a separate message per stage, as before")
    ENABLE_ADX_FILTER: bool = Field(default=True)
    ENABLE_RVOL_ALERT: bool = Field(default=True)
    ENABLE_VWAP: bool = Field(default=True)
    ENABLE_VWAP_CROSS_ALERT: bool = Field(default=True, description="Legacy VWAP cross alerts (vwap_up / vwap_down). Retired in favour of the VWAP breakout-retest alert (VWAP_RETEST_ENABLED) when False. Does not affect the VWAP indicator or its use in confluence (ENABLE_VWAP).")
    ENABLE_PIVOT: bool = Field(default=True)
    ENABLE_CPR: bool = Field(default=False)
    CPR_THRESHOLD_PCT: float = Field(default=0.010, ge=0.001, le=0.10, description="Narrow-CPR limit as a FRACTION of the previous day's close (0.010 = 1%): CPR width below this is narrow and passes")
    CPR_WIDE_MIN_MOVE_PCT: float = Field(default=2.0, ge=0.1, le=20.0, description="Wide CPR only: the close must be at least this many PERCENT away from the previous day's close (static, 2.0 = 2%). If the daily candle is not ready the CPR gate fails closed")
    CPR_MOMENTUM_BODY_RATIO_MIN: float = Field(default=0.50, ge=0.0, le=1.0, description="Min |close-open|/range for candle-body-conviction momentum vote")
    PIVOT_LOOKBACK_PERIOD: int = 15
    FAIL_ON_REDIS_DOWN: bool = False
    FAIL_ON_TELEGRAM_DOWN: bool = False
    TELEGRAM_RATE_LIMIT_PER_MINUTE: int = 20
    TELEGRAM_BURST_SIZE: int = 5
    REDIS_CONNECTION_RETRIES: int = 3
    REDIS_RETRY_DELAY: float = 2.0
    REDIS_RECOVERY_COOLDOWN_SEC: float = Field(default=30.0, ge=1.0, le=300.0, description="Minimum seconds between mid-run Redis recovery probes while degraded")
    REDIS_LOCK_EXPIRY: int = Field(default=600, ge=300, description="Redis lock TTL in seconds")
    ALERT_DEDUP_WINDOW_SEC: int = Field(default=120, ge=0, description="Dedup window for repeat alerts")
    ENABLE_ALERT_COALESCING: bool = Field(default=True) 
    ENABLE_SINGLE_ACTIVE_SHADOW: bool = Field(default=True, description="One open shadow trade per pair, like Recorded trades (no cooldown). While a shadow trade for a pair has not hit its stop/target or reached its horizon, later signals on that pair are not registered as shadow trades, so one market move is counted once. Within one candle the alert key with the highest confluence ratio represents the pair.")
    ENABLE_SINGLE_ACTIVE_TRADE: bool = Field(default=True, description="One recorded trade per pair at a time. While a recorded trade for a pair is still open (its stop or target not yet hit, and its outcome horizon not yet reached), further alerts for that pair are still sent but are labelled 'Ignored' and NOT recorded for the Brain. A same-candle batch of several alert keys records only one trade (the strongest edge), with the other keys kept in its context.")
    ENABLE_TRADE_CLOSE_NOTICE: bool = Field(default=True, description="When a Recorded or Shadowed trade touches its target or stop, send one 'Trade updates' Telegram message after the run's alerts, and start the pair's re-entry cooldown.")
    ENABLE_HORIZON_CLOSE_NOTICE: bool = Field(default=True, description="Also list in the 'Trade updates' message every Recorded or Shadowed trade that reached the end of its OUTCOME_LOOKAHEAD_CANDLES window without touching target or stop, with its directional % move at the close. Needs ENABLE_TRADE_CLOSE_NOTICE")
    TRADE_CLOSE_NOTICE_SHADOW: bool = Field(default=False, description="If True, Shadowed trades that touch target/stop or reach their horizon are also listed in the 'Trade updates' Telegram message. Default False: only Recorded trades are announced; Shadowed outcomes are still tracked and reported by the Brain.")
    ENABLE_SHADOW_ALERT_NOTICE: bool = Field(default=False, description="If True, a 'Shadowed alerts' Telegram message lists the alerts that were shadow-tracked in this run instead of being sent as trade alerts (win-rate filter, vetoes, firewall, run cap, shadow-mode families, Elliott candidates not delivered). Informational only: it never changes whether or how a trade alert is sent, and it does not count as an alert for the Open Trades notice. Needs ENABLE_BRAIN and BRAIN_SHADOW_MODE (shadow trades only exist then). Default False")
    SHADOW_ALERT_NOTICE_MAX: int = Field(default=10, ge=1, le=40, description="Most shadowed alerts listed in one 'Shadowed alerts' message; the rest are summarised as '... and N more'")
    TRADE_CLOSE_COOLDOWN_CANDLES: int = Field(default=3, ge=0, le=96, description="After a target is hit, the pair is not recorded for the hit candle plus this many following 15m candles. Shadow trades are still registered in that window and flagged cooldown_active. 0 disables the cooldown.")
    TRADE_CLOSE_COOLDOWN_ON_STOP: bool = Field(default=True, description="If True (default), a stop-loss or same-candle both-touched close also starts the re-entry cooldown, like a target hit.")
    SHADOW_TRACK_CONFLUENCE_BLOCKS: bool = Field(default=True, description="When the early confluence gate blocks a pair, still evaluate which alerts would have fired and shadow-track them (rejection_reason=confluence_gate). Needs ENABLE_BRAIN and BRAIN_SHADOW_MODE. Costs one extra alert evaluation for each blocked pair; set False to skip it.")
    ENABLE_FETCH_COALESCING: bool = Field(default=True, description="If True, identical candle requests (same symbol, resolution, limit and reference time) inside one run share a single API call. Confirmation re-fetches are never coalesced.")
    ENABLE_ADAPTIVE_DEDUP_WINDOWS: bool = Field(default=False, description="If True, the live dedup window per alert key comes from the Brain's historical inter-arrival analysis (metadata:adaptive_dedup_windows) instead of the fixed ALERT_DEDUP_WINDOW_SEC; the coalesce window may only be LENGTHENED above COALESCE_DEDUP_WINDOW_SEC. The Brain always computes and persists the windows so they can be inspected before enabling.")
    ADAPTIVE_DEDUP_MIN_GAPS: int = Field(default=30, ge=10, le=1000, description="Minimum same-pair inter-arrival gaps for an alert key before an adaptive window is derived; below this the fixed window is used.")
    ADAPTIVE_DEDUP_PERCENTILE: float = Field(default=10.0, ge=1.0, le=50.0, description="Percentile of the inter-arrival gap distribution used as the window (low = only suppress the fast repeats).")
    ADAPTIVE_DEDUP_MIN_SEC: int = Field(default=120, ge=0, le=3600, description="Hard lower bound for an adaptive window.")
    ADAPTIVE_DEDUP_MAX_SEC: int = Field(default=1800, ge=300, le=7200, description="Hard upper bound for an adaptive window.")
    COALESCE_DEDUP_WINDOW_SEC: int = Field(default=1800, ge=0)
    ENABLE_UNCONFIRMED_SIGNAL_NOTICE: bool = Field(default=True, description="If True, a signal whose candle/mark-price confirmation stays inconclusive after in-run retries is reported as a clearly labelled UNCONFIRMED notice (never as an actionable alert, no trade recorded) instead of being dropped silently.")
    ENABLE_TELEGRAM_DLQ: bool = Field(default=True, description="If True, an alert whose Telegram send failed is parked in a Redis dead-letter queue and re-sent on the next run instead of being lost.")
    ENABLE_RUN_DIAGNOSTIC_TELEGRAM: bool = Field(default=False, description="If True, send one compact operator diagnostic (dedup claims, DLQ, stale candles) to Telegram at the end of a run that had any dedup/DLQ/stale activity.")
    TELEGRAM_DLQ_MAX_AGE_SEC: int = Field(default=1800, ge=300, le=86400, description="A parked alert whose candle is older than this is dropped (stale) and its dedup claim released.")
    TELEGRAM_DLQ_MAX_ATTEMPTS: int = Field(default=3, ge=1, le=10, description="Replay attempts before a parked alert is abandoned and its dedup claim released.")
    TELEGRAM_DLQ_MAX_ITEMS_PER_RUN: int = Field(default=10, ge=1, le=100, description="Cap on parked alerts replayed per run.")
    ENABLE_CONFLUENCE_GATE: bool = Field(default=False) 
    CONFLUENCE_MIN_PCT: float = Field(default=60.0, ge=1.0, le=100.0, description="Min percentage of the achievable confluence total required to pass. Denominator = sum of weights of enabled, non-abstaining votes this cycle, so the threshold auto-scales when votes are enabled/disabled — no manual retuning needed")
    CONFLUENCE_MIN_ABS_SCORE: float = Field(default=18.0, ge=0.0, le=50.0, description="Absolute weighted-score floor required to pass the confluence gate, applied alongside CONFLUENCE_MIN_PCT. The stricter of the two (percentage-of-total vs this fixed floor) wins, so a low-vote-count cycle can't clear the gate on percentage alone")
    ENABLE_PAIR_THRESHOLDS: bool = Field(default=False, description="If true, a per-pair abs-score floor learned by the brain and stored in Redis (metadata:pair_confluence_thresholds) is used in place of CONFLUENCE_MIN_ABS_SCORE for that pair's confluence gate. Falls back to CONFLUENCE_MIN_ABS_SCORE when no pair-specific value is stored yet, or when this is off")
    BRAIN_PAIR_THRESHOLD_MIN_SAMPLE: int = Field(default=30, ge=1, description="Minimum resolved-outcome sample size a pair needs before the brain will compute/apply a per-pair confluence threshold for it")
    BRAIN_AUTO_APPLY_DYNAMIC_WEIGHTS: bool = Field(default=False, description="If True, the Brain persists optimized CONFLUENCE_WEIGHTS to Redis (metadata:dynamic_weights) after each report. The bot loads them at startup and uses them instead of the static config. Should only be enabled after shadow-validating the weights for at least one full analysis window.")
    BRAIN_USE_FILE_STORAGE: bool = Field(default=True)
    OUTCOME_DATA_DIR: str = Field(default="outcome-data", min_length=1)
    OB_MIN_OTHER_SCORE: float = Field(default=3.0, ge=0.0, le=50.0, description="Min weighted score from votes OTHER than base_trend and order_block required before the OB vote is allowed to count toward the confluence score and total. When the guard trips, the OB weight is removed from both score and total, so conf_pct is unaffected. base_trend is excluded because it's a precondition for evaluation, not independent confluence. Default 3.0 is set above oi_funding's 2.0 weight so oi_funding alone can't pair with OB to clear the gate")
    ENABLE_MACRO_CONTEXT_GATE: bool = Field(default=False, description="Computes a BTC-trend-alignment confluence multiplier (correlation + relative-strength based) for every alt-pair alert and records it alongside the outcome for later brain analysis. SHADOW MODE ONLY — the multiplier is never applied to the live confluence 'required' floor yet; see MACRO_CONTEXT_LIVE")
    MACRO_CONTEXT_LIVE: bool = Field(default=False, description="If True, the macro multiplier is APPLIED to the confluence 'required' floor. If False (default), it's computed and logged in shadow mode only.")
    MACRO_REFERENCE_PAIR: str = Field(default="BTCUSD", description="Which pair's GateResult is treated as macro/BTC trend context. Must be present in cfg.PAIRS and included in the current run's pairs_to_process for the gate to compute anything")
    ENABLE_CLUSTER_GATE: bool = Field(default=False, description="If true, before dispatch a same-run gate-only pre-pass counts how many pairs are directionally aligned (buy vs sell) across the whole universe. If more than CLUSTER_PCT_THRESHOLD of pairs lean the same way as an alert's direction, that alert's confluence score is reduced by CLUSTER_PENALTY_PCT before the confluence gate check — a systemic 'beta trap' veto (BTC pumps, 8 correlated alts fire as one trade). LIVE — roughly doubles gate-eval cost per run (a lightweight pre-pass over every pair)")
    CLUSTER_PCT_THRESHOLD: float = Field(default=0.25, ge=0.0, le=1.0, description="Fraction of the pair universe leaning the same direction (gate-level confirmation_buy/sell + adx_ok) before the cluster penalty kicks in")
    CLUSTER_PENALTY_PCT: float = Field(default=0.15, ge=0.0, le=0.9, description="Fractional haircut applied to an alert's confluence score when its direction matches a detected cluster above CLUSTER_PCT_THRESHOLD")
    ENABLE_RECENCY_WEIGHTING: bool = Field(default=False, description="If true, the Brain's per-alert auto-disable/recovery win-rate check (generate_recommendations) uses an exponentially recency-weighted win rate instead of a flat count — a trade from today counts ~e (2.72x) more than one exactly RECENCY_DECAY_DAYS old, and one 3x that age is nearly discarded. Reacts to regime shifts faster than the flat BRAIN_ANALYSIS_WINDOW_DAYS window. Does NOT yet apply to threshold-optimization (recommend_threshold's bucket/knee/EV machinery) — that stays unweighted for now")
    RECENCY_DECAY_DAYS: float = Field(default=7.0, gt=0, description="Exponential time-constant for recency weighting: weight = exp(-age_days / this). Not a strict half-life (that would be this * ln(2), ~4.85 days at the default) — matches the simple exp(-age/decay) formulation")
    OB_MIN_PENETRATION_ATR_MULT: float = Field(default=0.05, ge=0.0, le=2.0, description="Minimum close penetration beyond the zone edge (top for demand, bottom for supply), scaled by ATR_SHORT, required to count as a confirmed reversal. 0 disables the check. Prevents a close a fraction of a tick beyond the zone from counting as 'reversed'")
    OB_CONFIRM_LOOKAHEAD_CANDLES: int = Field(default=5, ge=0, le=10, description="Candles of grace after a zone is first touched during which a close beyond the opposite edge (+ OB_MIN_PENETRATION_ATR_MULT) still counts as a confirmed reversal. 0 restores the old same-candle-only behavior. A close that fully breaks the zone in the invalidating direction during the grace window kills it immediately")
    OB_PERSISTENCE_CANDLES: int = Field(default=2, ge=0, le=10, description="How many additional closed 15m candles after an OB confirmation to keep the gate valid. 0 = exact-candle-only (legacy).")
    ENABLE_WIN_RATE_FILTER: bool = Field(default=False)
    ENABLE_OPEN_TRADES_NOTICE: bool = True
    OPEN_TRADES_NOTICE_MAX: int = 5
    ENABLE_OI_FUNDING_FILTER: bool = Field(default=False, description="Block BUY/SELL when OI isn't rising (vs pair's own history) AND funding is crowded (vs pair's own history) in the alert direction")
    OI_FUNDING_HISTORY_LEN: int = Field(default=30, ge=5, le=200, description="Rolling window of past OI/funding samples kept per pair (in run cycles, e.g. 30 runs @ 15m cadence ≈ 7.5h)")
    MIN_OI_FUNDING_SAMPLES: int = Field(default=8, ge=3, description="Min warm-up samples before the adaptive gate activates for a pair; fail-open until then")
    OI_RISING_PERCENTILE: float = Field(default=0.50, ge=0.0, le=1.0, description="OI delta must exceed this percentile of the pair's own recent |delta| history to count as 'rising with conviction'")
    OI_DELTA_REF_SAMPLES: int = Field(default=3, ge=1, le=20, description="Number of most-recent OI history samples averaged to form the reference point for oi_delta, instead of comparing oi_now against only the single last sample. Smooths out a single anomalous tick (exchange glitch, brief liquidation cascade spike) from distorting the delta. 1 reproduces the old single-sample behavior")
    FUNDING_CROWDED_PERCENTILE: float = Field(default=0.80, ge=0.5, le=1.0, description="Current funding must be at/above this percentile (BUY) or at/below its complement (SELL) of the pair's own recent funding history to count as 'crowded'")
    FUNDING_ABS_FLOOR: float = Field(default=0.0005, ge=0.0, description="Min |funding| required before percentile-crowding applies at all, so a flat near-zero history can't self-trigger 'crowded'")
    MIN_OI_USD: float = Field(default=75000, ge=0.0, description="Ignore the OI/funding gate entirely for pairs whose current OI is below this floor (quote currency). 0 disables the floor")
    OI_FUNDING_MAX_SAMPLE_AGE_SEC: int = Field(default=10800, ge=300, description="Prune OI/funding samples older than this (default 180min ≈ 12 cycles @15m, matching OI_DIVERGENCE_LOOKBACK_SAMPLES). Prevents comparing a stale pre-outage sample as if only one cycle passed")
    ENABLE_OI_PRICE_DIVERGENCE: bool = Field(default=False, description="Block BUY when price is rising but OI is falling (short-covering, not new demand); block SELL when price is falling but OI is falling (long liquidation, not new supply). Requires ticker mark price to be available.")
    OI_DIVERGENCE_LOOKBACK_SAMPLES: int = Field(default=12, ge=2, le=200, description="How many OI/price history samples back to compare against for divergence (default 12 runs @15m ≈ 3h)")
    OI_DIVERGENCE_MIN_PRICE_ROC_PCT: float = Field(default=0.3, ge=0.0, le=50.0, description="Min absolute price move (%) over the lookback window before divergence logic applies at all")
    OI_DIVERGENCE_MIN_OI_FALL_PCT: float = Field(default=2.0, ge=0.0, le=100.0, description="Min OI decline (%) over the lookback window to count as 'falling with conviction' (closing/covering, not new positioning)")
    ENABLE_OB_GATE: bool = Field(default=False, description="Add institutional order-block (supply/demand) reversal on 15m as a confluence vote. Abstains (None) unless a fresh, first-touch reversal off an unmitigated zone confirms this cycle")
    OB_FILTER_CONFLUENCE: bool = Field(default=False) 
    OB_MITIGATION: Literal['High/Low', 'Close'] = Field(default='High/Low', description="Order-block mitigation source, same as the Pine 'Order Block Mitigation' input. High/Low (Pine default): a bearish OB is removed when a candle HIGH exceeds its top, a bullish OB when a candle LOW drops below its bottom. Close: uses the candle close instead")
    OB_LOOKBACK_CANDLES: int = Field(default=50, ge=20, le=500, description="How many closed 15m candles back to scan for order-block zones (default 96 ≈ 24h)")
    OB_IMPULSE_LOOKAHEAD: int = Field(default=3, ge=1, le=10, description="Candles after a candidate base candle checked for the impulsive displacement that confirms it as an order block")
    ENABLE_OB_PREMIUM_DISCOUNT_FILTER: bool = Field(default=False, description="Only accept demand-zone OB reversals below the 50% equilibrium of the OB_LOOKBACK_CANDLES dealing range (discount), and supply-zone reversals above it (premium). Zones on the wrong side are skipped entirely.")
    OUTCOME_LOOKAHEAD_CANDLES: int = Field(default=12, ge=1, le=96) 
    OUTCOME_FAVORABLE_MOVE_PCT: float = Field(default=0.5, ge=0.01, le=10.0) 
    OUTCOME_FILL_DELAY_CANDLES: int = Field(default=1, ge=0, le=4, description="15m candles of latency assumed between signal and simulated fill, used to compute fill_price/entry_slip_pct for realistic net P&L. 0 = no live-order bot exists, so this can never be a real broker fill.")
    MIN_WIN_RATE_SAMPLE: int = Field(default=20, ge=1)
    WIN_RATE_FILTER_MIN_SAMPLE: int = Field(default=20, ge=1, description="posterior mode only: smallest pair+key sample the live win-rate filter will judge. Default 20 keeps today's behaviour (the filter is silent until a pair+key has MIN_WIN_RATE_SAMPLE results, which none has reached). Lower it (for example 8) to let the class and alert-key priors judge thin samples; expect many more blocks at the current win rate") 
    MIN_WIN_RATE: float = Field(default=0.55, ge=0.0, le=1.0)    
    GATE_TARGET_MODE: str = Field(default="fixed", pattern="^(fixed|breakeven)$", description="Win-rate target the LIVE gates (pair+key win-rate filter, calibration gate, trade-quality calibration layer) compare against. fixed = MIN_WIN_RATE. breakeven = the cost-aware break-even win rate of the fixed bracket (stop OUTCOME_MAE_LOSS_PCT, reward OUTCOME_RR_TARGET, round-trip fees and slippage) plus GATE_BREAKEVEN_MARGIN, never above MIN_WIN_RATE. Reports keep using MIN_WIN_RATE")
    GATE_BREAKEVEN_MARGIN: float = Field(default=0.05, ge=0.0, le=0.30, description="Safety margin added to the break-even win rate when GATE_TARGET_MODE = breakeven")
    WIN_RATE_FILTER_MODE: str = Field(default="point", pattern="^(point|posterior)$", description="How the pair+key win-rate filter judges its Redis stats. point = block when the observed win rate is below the gate target (noisy at 20 samples). posterior = block only when the chance that the true win rate reaches the gate target is below WIN_RATE_FILTER_MIN_PROB (flat Beta prior)")
    WIN_RATE_FILTER_MIN_PROB: float = Field(default=0.20, ge=0.01, le=0.50, description="posterior mode: block when P(true win rate >= gate target) is below this")
    WIN_RATE_PRIOR_STRENGTH: float = Field(default=10.0, ge=0.0, le=100.0, description="posterior mode: a pair+key sample borrows strength from the SAME alert key on every pair (its calibration-curve win rate), worth this many pseudo-trades. A noisy 20-trade sample then neither condemns a good key nor excuses a bad one. 0 = no borrowing (flat prior, the earlier behaviour)")
    WIN_RATE_PRIOR_MIN_POOLED_N: int = Field(default=50, ge=10, le=2000, description="The overall win rate of an alert key is used as the prior only when its calibration curve rests on at least this many outcomes")
    ACTION_GATE_DRIFT_SCOPE: str = Field(default="per_key", pattern="^(global|per_key)$", description="What a CUSUM edge-decay alarm freezes. global = any alarm closes the action gate for everything (config patches AND re-enables). per_key = when the CUSUM layer is the ONLY failing layer, re-enabling an alert key whose own detector has no alarm may proceed; config patches stay frozen either way (they change settings shared by every key), and every other layer still blocks")
    PAIR_COHORTS: Dict[str, List[str]] = Field(
        default_factory=lambda: {
            "large_cap": ["BTCUSD", "ETHUSD", "BNBUSD", "SOLUSD", "XRPUSD", "ADAUSD", "AVAXUSD", "LINKUSD", "DOTUSD", "LTCUSD", "BCHUSD"],
            "mid_cap": ["SUIUSD", "AAVEUSD", "ARBUSD", "WLDUSD", "ZECUSD"],
            "gold_token": ["PAXGUSD", "XAUTUSD"],
            "low_cap": ["PIPPINUSD", "RIVERUSD", "BLESSUSD", "BASEDUSD", "SKYAIUSD", "HUSD", "EDENUSD", "LABUSD", "KITEUSD", "VVVUSD", "BEATUSD", "BILLUSD"],
        },
        description="Pair classes used to pool evidence: pairs in one class behave alike enough that an alert key's results on the OTHER pairs of the class are a fair starting guess for this pair. Any pair not listed falls in class 'other'. Edit freely; the pools are keyed by class name, so renaming or moving a pair starts that pool afresh")
    COHORT_POOL_WINDOW_DAYS: int = Field(default=60, ge=0, le=365, description="Per-class results of each alert key are kept for this many days (in weekly buckets, so old regimes drop out) and used as the win-rate prior when the pair's own sample is thin. 0 = off (the win-rate prior then comes only from the alert key's overall calibration curve)")
    BRAIN_REWARDABLE_REQUIRE_PROVEN_EDGE: bool = Field(default=True, description="A rewardable override additionally needs the Wilson 95% LOWER bound of the high-confluence shadow win rate to be at or above the cost-aware break-even win rate, so 10 lucky shadow samples cannot override a recorded-trade block")
    LEARNER_STALE_NOTICE_HOURS: float = Field(default=12.0, ge=0.0, le=168.0, description="Send one Telegram notice per this many hours while the learner playbook is older than PLAYBOOK_MAX_AGE_HOURS or missing (both live vetoes fail open then). 0 = off")
    ENABLE_COKEY_STATS_CREDIT: bool = Field(default=False, description="When one alert key is recorded as the trade for a pair and candle (ENABLE_SINGLE_ACTIVE_TRADE), also credit its resolved win or loss to every SAME-DIRECTION key that fired on that candle, in a separate hash (alert_stats_co:). Their entry, stop and target are identical, so the outcome is theirs too. Read by the pair+key win-rate filter only; Recorded totals, the stream and the archive still count the trade once")
    ML_REQUIRE_BASELINE_PROOF: bool = Field(default=True, description="The market-state model may drive LIVE scoring (ENABLE_MARKET_STATE_LIVE_SCORE) or the ML-EV hard gate (ENABLE_ML_EV_GATE) only while the Brain's net-EV baseline audit says it beat the simple chronological baselines on newer trades (status 'validated', not older than ML_BASELINE_PROOF_MAX_AGE_HOURS). Shadow scoring is unaffected")
    ML_BASELINE_PROOF_MAX_AGE_HOURS: float = Field(default=72.0, ge=1.0, le=720.0, description="Maximum age of the net-EV baseline proof when ML_REQUIRE_BASELINE_PROOF is on")
    ONE_TRADE_ACROSS_SOURCES: bool = Field(default=True, description="One Recorded trade per pair across ALL sources. While an Elliott OR a MACD trade is open on a pair (until target, stop or horizon), no other alert on that pair is recorded; it is still sent, labelled 'Ignored'. A target hit starts the same-direction cooldown for both sources. Off = the old isolation (Elliott and MACD never block each other). Needs ENABLE_SINGLE_ACTIVE_TRADE for the open-trade rule and ENABLE_TRADE_CLOSE_NOTICE for the cooldown")
    CANDIDATE_LOG_MAX_PER_PAIR: int = Field(default=300, ge=0, le=5000, description="Candidate-only rows kept per pair (Redis list candidate_events:<pair>, 14-day TTL): alerts that were sent or seen but NOT recorded or shadowed (reason ignored_open_trade, ignored_cooldown, skipped_active, watch_suppressed_open_trade, watch_bad_levels). Never outcome rows, so reports and the Brain never count them. 0 = off")
    CANDIDATE_RESOLVE_EVERY_N_RUNS: int = Field(default=4, ge=1, le=96, description="Grade a pair's candidate-only rows once every N runs instead of every run. Each grading pass reads the pair's WHOLE candidate list (up to CANDIDATE_LOG_MAX_PER_PAIR rows) even when nothing is due, so doing it every 15 minutes for every pair re-reads the same rows about 100 times a day. Pairs are spread over the N runs so the load stays even. Candidate grades only feed the Brain report's 'skipped signals' block, so a delay of up to N-1 runs changes nothing that is acted on. 1 = every run (the previous behaviour)")
    CANDIDATE_RESOLVE_OUTCOMES: bool = Field(default=True, description="Grade candidate-only rows that carry an entry price (ignored_open_trade, ignored_cooldown, skipped_active) with the same stop/target/horizon rules as Recorded trades, once their horizon has passed. Results go to the separate Redis hash candidate_resolved:<pair> (30-day TTL), never to the outcome streams, archive, totals or win-rate stats, and feed only the Brain report's 'skipped signals' block. Needs CANDIDATE_LOG_MAX_PER_PAIR above 0")
    OUTCOME_MAE_LOSS_PCT: float = Field(default=0.5, ge=0.01, le=10.0)   
    OUTCOME_PRIMARY_METRIC: str = Field(default="mfe", pattern="^(mfe|net_pnl_pct|close)$")
    OUTCOME_BREAKEVEN_WR: Optional[float] = Field(default=None, ge=0.05, le=0.95, description="Break-even win rate to use instead of the one computed from the bracket. The computed figure (39.3% for stop 1%, target 2R, 0.18% costs) assumes every trade ends at the target or the stop. With OUTCOME_PRIMARY_METRIC = net_pnl_pct, timeouts that close in profit count as wins, and the break-even is higher (about 44% on the Oct-Nov archive). None = use the computed figure")
    OUTCOME_RR_TARGET: float = Field(default=2.0, ge=1.0, le=5.0) 
    OUTCOME_TIE_USE_5M: bool = Field(default=True, description="When ONE 15m candle touched both the target and the stop, walk its three 5m candles in time order and grade the trade by whichever level was touched first. If the 5m data is missing or incomplete, or a single 5m candle touched both, the trade is still graded as a stop (the old pessimistic rule). Affects only trades graded after the change; earlier rows keep their label")
    OUTCOME_BONUS_RR: float = Field(default=3.0, ge=2.0, le=10.0) 
    OUTCOME_BONUS_WEIGHT: float = Field(default=1.5, ge=1.0, le=3.0) 
    OUTCOME_TIMEOUT_WIN_WEIGHT: float = Field(default=0.5, ge=0.0, le=1.0, description="Weight of a timed-out win (neither target nor stop hit; closed on the right side of the fill) in weighted win rate and model training. A real target win weighs 1.0 or more.") 
    ENABLE_SESSION_FILTER: bool = Field(default=False, description="If true, alerts are also checked against a pair:alert_key:session win-rate (session = asian/london/ny/dead per IST trading hours). Blocks alongside the existing pair:alert_key MIN_WIN_RATE check — whichever of the two is lower decides. Requires ENABLE_WIN_RATE_FILTER")
    MIN_WIN_RATE_SESSION_SAMPLE: int = Field(default=15, ge=1, description="Minimum resolved-outcome sample size for a pair:alert_key:session combo before its win rate is trusted enough to block dispatch")
    ENABLE_BRAIN: bool = Field(default=False, description="Master switch for the Brain analysis/shadow-mode/reporting layer. Requires ENABLE_WIN_RATE_FILTER to be meaningful")
    BRAIN_SHADOW_MODE: bool = Field(default=True, description="When an alert is rejected by the win-rate filter, keep tracking what would have happened instead of discarding it")
    BRAIN_REPORT_INTERVAL_RUNS: int = Field(default=1, ge=1, le=2000) 
    BRAIN_REWARDABLE_MIN_CONFLUENCE_PCT: float = Field(default=80.0, ge=50.0, le=100.0, description="Min confluence % required for a win-rate-rejected alert to be eligible for a rewardable override")
    BRAIN_REWARDABLE_MIN_SHADOW_SAMPLE: int = Field(default=10, ge=3, description="Min resolved shadow samples in the high-confluence bucket for this alert_key before an override is trusted")
    BRAIN_REWARDABLE_MIN_SHADOW_WR: float = Field(default=0.60, ge=0.5, le=1.0, description="Shadow win rate required in the high-confluence bucket to allow rewardable overrides through")
    BRAIN_REPORT_STREAM_SAMPLE: int = Field(default=5000, ge=100, le=50000, description="Max recent OUTCOME_LOG_STREAM/SHADOW_LOG_STREAM entries the brain reads per report")
    BRAIN_ALERT_DISABLE_THRESHOLD_WR: float = Field(default=0.40, ge=0.0, le=1.0, description="Pooled win rate (across all pairs) below which the brain recommends disabling an alert_key entirely in its report")
    BRAIN_OVERRIDE_COOLDOWN_SECONDS: int = Field(default=14400, ge=600, le=86400, description="Min seconds between rewardable overrides for the same alert_key")
    BRAIN_STAR_ALERT_WR: float = Field(default=0.70, ge=0.5, le=1.0, description="Win rate above which an alert is flagged as a star performer")
    BRAIN_ANALYSIS_WINDOW_DAYS: int = Field(default=30, ge=7, le=365, description="Only analyze outcomes from the last N days")
    BRAIN_BOOTSTRAP_BLOCK_HOURS: float = Field(default=6.0, ge=0.25, le=72.0, description="Length of the clock-time blocks the EV bootstrap resamples. Trades that open close together in time move together, so whole blocks are resampled, not single trades")
    BRAIN_MEDIUM_WINDOW_DAYS: int = Field(default=90, ge=7, le=365, description="Medium-history window for layered_window_analysis — compared against BRAIN_ANALYSIS_WINDOW_DAYS (recent) and BRAIN_LONG_WINDOW_DAYS (long) to tell 'historically good but currently weak' apart from 'always weak'")
    BRAIN_LONG_WINDOW_DAYS: int = Field(default=180, ge=7, le=730, description="Long-history window for layered_window_analysis — see BRAIN_MEDIUM_WINDOW_DAYS")
    ENABLE_LAYERED_WINDOW_ANALYSIS: bool = Field(default=True, description="Adds a recent/medium/long-history (30d/90d/180d by default) per-alert net-EV comparison to the brain report. Purely diagnostic — never changes live gating on its own")
    BRAIN_LONG_WINDOW_STREAM_SAMPLE: int = Field(default=15000, ge=100, le=100000, description="Max OUTCOME_LOG_STREAM entries fetched for the long-history layer of layered_window_analysis — needs to be large enough to actually reach BRAIN_LONG_WINDOW_DAYS back, unlike BRAIN_REPORT_STREAM_SAMPLE which only needs to cover BRAIN_ANALYSIS_WINDOW_DAYS")
    ENABLE_MARKET_STATE_MODEL: bool = Field(default=True, description="Train a logistic market-state model (votes + RSI/PPO/ADX/wick/session/direction context) each report cycle and persist it if it clears OOS validation. Report-only: see ENABLE_MARKET_STATE_LIVE_SCORE for whether dispatch actually uses it.")
    MARKET_STATE_MODEL_MIN_SAMPLE: int = Field(default=150, ge=50, description="Minimum pooled rows before attempting to train/refresh the market-state model. Below this, the previous persisted model (if any) is left in place rather than overwritten by a noisy fit.")
    MARKET_STATE_MODEL_MIN_OOS_P: float = Field(default=0.70, ge=0.5, le=0.99, description="Minimum OOS P(net EV > 0) on the holdout split required before a freshly trained market-state model is accepted/persisted. A model that fails this is discarded, not persisted — the previous one keeps serving live predictions.")
    ENABLE_MARKET_STATE_LIVE_SCORE: bool = Field(default=False, description="If True, get_trade_quality() blends the persisted market-state model's live P(win) into the dispatch-time quality verdict. Keep False (report-only, logged but not shown/used) until the model has been observed passing OOS validation for at least one full BRAIN_ANALYSIS_WINDOW_DAYS window.")
    ENABLE_PNL_WEIGHTED_TRAINING: bool = Field(default=True, description="Weight each training row in train_market_state_model()/oos_permutation_importance() by |net_pnl_pct| instead of counting every row equally, so the fit is pulled toward correctly classifying economically significant trades rather than just maximizing hit-rate. Set False to fall back to uniform weighting for comparison.")
    BRAIN_AUTO_DISABLE_ENABLED: bool = Field(default=True, description="If True, the brain writes disable_alert/reinstate verdicts directly to the live config_override in Redis instead of only reporting them")
    BRAIN_AUTO_DISABLE_MIN_SAMPLE: int = Field(default=200, ge=50, description="Min samples per individual alert_key (not pooled) before the brain will auto-disable or auto-reinstate its shared config path")
    BRAIN_MAX_DISABLED_KEYS: int = Field(default=6, ge=1, le=46, description="Hard cap on how many alert keys can be disabled at the same time. Once this many are disabled, further Brain auto-disables are skipped (and reported as NOT APPLIED) until a key is re-enabled. Re-enables are never blocked by this cap.")
    BRAIN_REENABLE_COOLDOWN_HOURS: int = Field(default=72, ge=0, le=720, description="Minimum hours an alert key stays brain-disabled before it can be auto re-enabled")
    BRAIN_REENABLE_MIN_NEW_SAMPLES: int = Field(default=30, ge=10, le=500, description="Min post-disable shadow outcomes (de-clustered to one per pair per outcome horizon) before a disabled alert key can be auto re-enabled")
    BRAIN_REENABLE_MIN_WR_LO: float = Field(default=0.40, ge=0.30, le=0.90, description="Wilson lower bound of the post-disable shadow win rate required to re-enable. Disable fires when the upper bound is below BRAIN_ALERT_DISABLE_THRESHOLD_WR; re-enable needs the lower bound above this, so there is a dead band between the two")
    BRAIN_REENABLE_PROBATION_DAYS: int = Field(default=30, ge=0, le=180, description="After a re-enable, the disable verdict only counts outcomes recorded after the re-enable for this many days (0 = off). The re-enable was justified by fresher evidence, so the pre-disable losses are superseded; 30 matches how long they stay in the analysis window. Auto-disable still needs BRAIN_AUTO_DISABLE_MIN_SAMPLE post-re-enable outcomes")
    BRAIN_MC_SIMULATIONS: int = Field(default=50, ge=0, le=500, description="Block-bootstrap Monte Carlo simulations for the robustness check in the periodic brain report. 0 disables it (offline-only, never affects live gating).")
    BRAIN_COUNTERFACTUAL_PROMOTE_MIN_SHADOW: int = Field(default=15, ge=5, le=200, description="Min shadow (rejected-path) sample a counterfactual scenario needs, in addition to shadow_validated=True, before the SIMULATIONS report section marks it PROMOTION-ELIGIBLE instead of NOT YET. Matches the min_n=15 that _shadow_weight_check already uses for the same class of decision (shadow-validating a proposed change before trusting it)")
    BRAIN_WEIGHT_OPTIMIZER_MAX_DELTA: float = Field(default=2.0, ge=0.5, le=5.0)
    BRAIN_WEIGHT_OPTIMIZER_WALK_FORWARD: bool = Field(default=True) 
    BRAIN_WEIGHT_OPTIMIZER_MIN_CONFIDENCE: float = Field(default=0.4, ge=0.0, le=1.0)      
    BRAIN_PERMUTATION_IMPORTANCE: bool = Field(default=True) 
    DRY_RUN_MODE: bool = Field(default=False)
    SKIP_WARMUP: bool = Field(default=False)
    REJECT_HIGH_DEVIATION: bool = Field( default=False)
    SANITIZE_BAD_CANDLES: bool = Field(default=False, description="If True, drop individual invalid candles instead of rejecting the whole fetch")
    ICHIMOKU_CLOUD_ENABLED: bool = Field(default=True, description="Compute the Ichimoku cloud (BIAS_ICHIMOKU_* = 9/26/52/26) used by the cloud-cross alerts. It no longer votes in the cloud group (Gaussian Trend does)")
    ENABLE_ICHIMOKU_COMMON_FILTER: bool = Field(default=False, description="When True, every buy alert additionally requires 15m close above the Ichimoku cloud (close > cloud_upper) AND future cloud green (Span A >= Span B). Every sell alert requires 15m close below the cloud (close < cloud_lower) AND future cloud red (Span A <= Span B). Uses the same 9/26/52/26 periods as ICHIMOKU_CLOUD_ENABLED. Fails closed (blocks) when cloud data is not ready.")
    GAUSSIAN_TREND_ENABLED: bool = Field(default=True, description="Gaussian Filter Trend (QuantAlgo Pine port) as the trend-cloud vote of the cloud group; replaces the old Ichimoku 9/26/52/26 cloud vote")
    GAUSSIAN_PRESET: Literal['Default', 'Fast Response', 'Smooth Trend'] = Field(default='Default', description="Pine preset. Anything other than Default overrides the GAUSSIAN_* length/pole/ATR/efficiency inputs below, exactly like the Pine script")
    GAUSSIAN_SOURCE: Literal['close', 'hl2', 'hlc3'] = Field(default='close', description="Price source passed through the Gaussian filter (Pine: Price Source)")
    GAUSSIAN_LENGTH: int = Field(default=14, ge=2, le=200, description="Gaussian filter sampling length in bars (Pine: Length)")
    GAUSSIAN_POLES: int = Field(default=4, ge=1, le=4, description="Number of cascaded filter poles (Pine: Poles)")
    GAUSSIAN_ATR_LENGTH: int = Field(default=14, ge=1, le=200, description="ATR length for the trend dead-band (Pine: ATR Length)")
    GAUSSIAN_FIXED_MULTIPLIER: float = Field(default=1.5, ge=0.1, le=20.0, description="Fixed dead-band width in ATR units; only used when GAUSSIAN_ADAPTIVE_WIDTH is False")
    GAUSSIAN_ADAPTIVE_WIDTH: bool = Field(default=True, description="Scale the dead-band by the smoothed Efficiency Ratio (Pine: Adaptive Width)")
    GAUSSIAN_EFFICIENCY_LENGTH: int = Field(default=10, ge=2, le=200, description="Efficiency Ratio lookback (Pine: Efficiency Length)")
    GAUSSIAN_TREND_MULTIPLIER: float = Field(default=0.8, ge=0.1, le=20.0, description="ATR width when efficiency is high (Pine: Adaptive Trend Multiplier)")
    GAUSSIAN_CHOP_MULTIPLIER: float = Field(default=2.5, ge=0.1, le=20.0, description="ATR width when efficiency is low (Pine: Adaptive Chop Multiplier)")
    GAUSSIAN_EFFICIENCY_SMOOTH: int = Field(default=5, ge=1, le=200, description="EMA length applied to the Efficiency Ratio (Pine: Efficiency Smoothing)")
    ENABLE_GAUSSIAN_45M_COMMON_FILTER: bool = Field(default=False, description="When True, every buy alert additionally requires the last fully CLOSED 45m candle's close to be ABOVE the 45m Gaussian Filter Trend line, and every sell alert requires it to be BELOW the line — the line colour (trend_dir) is ignored. 45m candles are aggregated from closed 15m candles (3 per bar; the forming 45m bar is never used). Same GAUSSIAN_* parameters as the 15m Gaussian. Applies to buy/sell_trend_common and buy/sell_trend_common_relaxed (all legacy alert families, the early-reversal trend memory, and, through the legacy snapshot and gates.legacy_common_wick_check, Elliott, the EMA21 / VWAP / Dynamic Flow / Cirrus retests and SMC delivery). The pair-universe bias header uses the same 45m line whatever this switch says. Fails closed (blocks) when the 45m line is not ready.")
    GAUSSIAN_45M_MIN_BARS: int = Field(default=70, ge=20, le=480, description="Minimum number of completed 45m bars required before the 45m Gaussian common filter produces a verdict; below this it fails closed (same convention as the SMC 4H Gaussian context)")
    GAUSSIAN_45M_MAX_BARS: int = Field(default=300, ge=80, le=480, description="Maximum number of completed 45m bars fed to the 45m Gaussian, newest first (FETCH_LIMIT_15M=1500 holds at most 500 completed 45m bars)")
    ICHIMOKU_TK_CONVERSION_PERIODS: int = Field(default=23, ge=1, le=300, description="Tenkan (conversion) length used for TK guard + cross alerts, independent of cloud conversion length")
    ICHIMOKU_TK_BASE_PERIODS: int = Field(default=65, ge=1, le=400, description="Kijun (base) length used for TK guard + cross alerts, independent of cloud base length")
    ENABLE_BIAS_HEADER: bool = Field(default=True, description="Add the pair-universe bias bar (share of pairs in Uptrend / Downtrend / Neutral: any 2 of 3 of last closed 45m close vs the 45m Gaussian line, 15m Ichimoku cloud + future cloud colour, 15m Gaussian line colour; cosmetic only, does not gate alerts) to every outgoing Telegram message")
    ALERT_TAKE_MIN_CONVICTION: float = Field(default=70.0, ge=0.0, le=100.0, description="Telegram alert verdict: conviction % at or above which an alert reads TAKE")
    ALERT_WATCH_MIN_CONVICTION: float = Field(default=50.0, ge=0.0, le=100.0, description="Telegram alert verdict: conviction % at or above which an alert reads WATCH (below = AVOID)")
    ALERT_SHADOW_CONVICTION_CAP: float = Field(default=55.0, ge=0.0, le=100.0, description="Conviction ceiling while the only evidence is SHADOW/INSUFFICIENT, so nothing reads TAKE before it has real results")
    ALERT_BIAS_MIN_EDGE: float = Field(default=0.10, ge=0.0, le=1.0, description="Fraction of pairs by which the dominant bias bucket must lead the opposite one before an alert counts as with/against the market; otherwise the alert is treated as neutral")
    ENABLE_TAKE_SKIP_BUTTONS: bool = Field(default=False, description="Attach Took/Skip buttons to alerts and read the taps at the start of each run (one getUpdates call). Needs no webhook on the bot; off by default.")
    TAKE_SKIP_MAX_ROWS: int = Field(default=8, ge=1, le=20, description="Maximum pairs (button rows) per alert message")
    PLAYBOOK_MODE: str = Field(default="shadow", pattern="^(off|shadow|live)$", description="Learner playbook in alerts: off | shadow (record only) | live (restrict-only overlay)")
    PLAYBOOK_ALLOW_UPGRADE: bool = Field(default=False, description="Live mode may lift WATCH to TAKE for a VALIDATED champion plan (off = restrict-only)")
    PLAYBOOK_MAX_AGE_HOURS: float = Field(default=36.0, gt=0, description="Ignore a playbook older than this (learner outage = no change)")
    PLAYBOOK_WINDOW_DAYS: int = Field(default=90, ge=7, description="Learner looks back this many days of outcome archives")
    PLAYBOOK_MIN_N: int = Field(default=40, ge=20, description="Path rows a group needs before the learner tests it")
    PLAYBOOK_MIN_HOLDOUT: int = Field(default=15, ge=5, description="Minimum out-of-sample rows")
    PLAYBOOK_PROMOTE_CONSECUTIVE: int = Field(default=3, ge=1, description="Consecutive re-validations of a frozen plan before promotion")
    PLAYBOOK_MIN_FORWARD: int = Field(default=15, ge=5, description="Forward-only rows (after the plan was frozen) required to promote")
    PLAYBOOK_REQUIRE_CONTROL: bool = Field(default=True, description="Promotion needs positive alpha against the no-alert control baseline")
    PLAYBOOK_CONTROL_DAYS: int = Field(default=14, ge=3, le=30, description="Days of 15m candles used for the no-alert control")
    PLAYBOOK_FAMILY_ALPHA: float = Field(default=0.2, gt=0, lt=1, description="Family-wise false-positive budget across all groups tested")
    PLAYBOOK_RECONFIRM_DAYS: float = Field(default=7.0, gt=0, description="Champion flagged RECONFIRM_DUE after this many days without fresh confirmation")
    PLAYBOOK_EXPIRE_DAYS: float = Field(default=14.0, gt=0, description="Champion expires after this many days without confirmation")
    PLAYBOOK_MAX_DD_R: float = Field(default=15.0, gt=0, description="A plan's out-of-sample drawdown may not exceed this many stops (promotion criterion and scoreboard T4)")
    PLAYBOOK_STAB_FLOOR_R: float = Field(default=0.25, ge=0, description="Neither half of the holdout may average worse than minus this many stops")
    PLAYBOOK_AVOID_CONSECUTIVE: int = Field(default=2, ge=1, description="Consecutive learner cycles of proof before a group is restricted to AVOID")
    PLAYBOOK_MAX_RULES: int = Field(default=120, ge=10, le=500, description="Cap on 'do not take when' rule candidates scored per group per cycle")
    PLAYBOOK_SIZE_FULL_LCB: float = Field(default=0.30, gt=0, description="EV lower bound (pct) that earns a full advisory size multiple")
    PLAYBOOK_SB_TAKE_MIN_BLOCKS: int = Field(default=60, ge=1, description="Scoreboard T1: independent 3h blocks of forward trades needed")
    PLAYBOOK_SB_AVOID_MIN_BLOCKS: int = Field(default=30, ge=1, description="Scoreboard A1: independent 3h blocks of forward trades needed")
    PLAYBOOK_SB_CALIB_TOL: float = Field(default=0.10, gt=0, lt=1, description="Scoreboard T3: allowed gap between realized and predicted win share")
    PLAYBOOK_MIN_PATH_COVERAGE: float = Field(default=0.85, ge=0.0, le=1.0, description="The learner writes the playbook, the scoreboard and its state only when at least this share of archived rows old enough to have one carries a full-length candle path. Trades that closed early (stop or target) are stored without a path and get it back only from path recovery; below this share the playbook would be built mostly from trades that were never stopped out. 0 = never block")
    PLAYBOOK_RECON_MAX_CALLS: int = Field(default=120, ge=0, le=600, description="Candle-history requests per learner run used to rebuild missing paths of old real alerts (0 = off)")
    PLAYBOOK_NOTIFY: str = Field(default="changes", pattern="^(changes|always|never)$", description="Learner Telegram summary: changes | always | never")
    ENABLE_TRADE_AUTOPSY: bool = Field(default=True, description="Learner also builds the per-trade autopsy, edge map, shadow rejection audit and Trust Meter (report only, never changes a verdict) and stores it under the brain_autopsy metadata key")
    AUTOPSY_NOTIFY_HOURS: float = Field(default=24.0, ge=0.0, description="Send the autopsy digest to Telegram at most this often (0 = never send, still stored)")
    AUTOPSY_MIN_N: int = Field(default=12, ge=5, description="Earlier trades a condition needs before it can count as a strength or weakness of a trade")
    AUTOPSY_EDGE_MIN_N: int = Field(default=20, ge=10, description="Trades on each side a condition needs to enter the edge map")
    AUTOPSY_REJECT_MIN_N: int = Field(default=20, ge=5, description="Independent shadow trades a rejection reason needs before it is judged")
    AUTOPSY_SHRINK_K: float = Field(default=10.0, gt=0, description="Shrinkage strength: a condition with n trades is pulled toward its baseline with weight k/(n+k)")
    TRUST_TARGET_PRECISION: float = Field(default=0.80, gt=0, lt=1, description="TAKE precision target. Reported as met only when the 95% Wilson lower bound reaches it")
    TRUST_MIN_TAKE_N: int = Field(default=100, ge=30, description="Resolved TAKE trades needed before the Trust Meter can reach level L2 or L3")
    TRUST_WINDOWS: int = Field(default=4, ge=2, le=8, description="Chronological periods TAKE trades are split into to test stability")
    ENABLE_ALERT_UNPROVEN_TAKE: bool = Field(default=True, description="Let a very strong technical setup with no brain history read TAKE (small size) instead of always WATCH")
    ALERT_UNPROVEN_MIN_CONFLUENCE_PCT: float = Field(default=90.0, ge=0.0, le=100.0, description="Confluence % needed for an unproven (no brain history) alert to read TAKE (small size)")
    ALERT_UNPROVEN_SIZE_MULT: float = Field(default=0.25, ge=0.0, le=1.0, description="Advisory size multiple shown for unproven TAKE alerts")
    ALERT_BASKET_NOTE_MIN: int = Field(default=3, ge=2, le=50, description="Add a 'size as one basket' note when this many same-direction TAKE alerts land in one batch")
    ALERT_VETO_MODE: str = Field(default="off", pattern="^(off|shadow|live)$", description="Delivery veto from the learner playbook. off = not evaluated; shadow = log what WOULD be vetoed, everything is still sent; live = an alert whose playbook entry says AVOID (proven loser on two consecutive learner cycles) is not sent and is shadow-tracked as 'playbook_veto'. Restrict-only: never adds or upgrades an alert. Needs PLAYBOOK_MODE shadow or live (the playbook must be loaded). Fails open: a missing or stale playbook vetoes nothing")
    ALERT_VETO_ON_RULES: bool = Field(default=False, description="Also veto when the playbook's 'do not take when ...' rule (session / confluence / ADX) matches. Off by default: those rules rest on small samples")
    ENABLE_INTELLIGENCE: bool = Field(default=True, description="Learner also builds the intelligence report (veto monitor, delivered-alert trend, ranked issue list). Read-only; stored under the intel_report metadata key")
    INTEL_NOTIFY_HOURS: float = Field(default=24.0, ge=0.0, description="Send the intelligence report to Telegram at most this often (0 = never send, still stored). A veto suspend / resume is always sent at once")
    VETO_MONITOR_MODE: str = Field(default="shadow", pattern="^(off|shadow|live)$", description="Closed-loop check of the playbook veto. off = not evaluated; shadow = evaluated and reported, never acts; live = when the restricted alerts are proven NOT to be losers (or beat the delivered ones) on VETO_MONITOR_HARM_CYCLES consecutive learner cycles, the veto is suspended (it logs but still sends) until the restriction is proven useful again. Never blocks an alert, never edits config")
    VETO_MONITOR_MIN_BLOCKS: int = Field(default=20, ge=5, description="Independent 3h blocks of restricted trades needed before the veto monitor judges anything")
    VETO_MONITOR_HARM_CYCLES: int = Field(default=2, ge=1, description="Consecutive learner cycles of proven harm before the veto is suspended")
    VETO_MONITOR_RESUME_CYCLES: int = Field(default=4, ge=1, description="Consecutive learner cycles of proven benefit before a suspended veto resumes")
    ALERT_HYPOTHESIS_VETO_MODE: str = Field(default="off", pattern="^(off|shadow|live)$", description="Use the learner's forward-confirmed self-generated 'skip when' rules at delivery. off = not evaluated; shadow = log which alerts a rule WOULD drop, everything is still sent; live = an alert matching a confirmed rule is not sent and is shadow-tracked as 'hypothesis_veto' (so the rule keeps being re-tested and can be revoked). Restrict-only; fails open (no rules, stale playbook or any error = nothing dropped)")
    ALERT_HYPOTHESIS_MAX_RULES: int = Field(default=5, ge=1, le=20, description="Most confirmed rules the learner publishes to the delivery path (best forward evidence first)")
    ALERT_FIREWALL_MODE: str = Field(default="off", pattern="^(off|shadow|live)$", description="Delivery firewall on the advisor verdict. off = not evaluated; shadow = log what WOULD be dropped, everything is still sent; live = a pair message whose verdict group the learner has ARMED (see ALERT_FIREWALL_DROP) is not sent and is shadow-tracked as 'verdict_firewall'. A group is armed only after it passes the learner's readiness contract (fresh data, outcome coverage, enough blocks, proven loser stable over time, improves the delivered book, bounded share) on consecutive cycles, and disarms immediately otherwise. Restrict-only; fails open")
    ALERT_FIREWALL_DROP: str = Field(default="AVOID", pattern="^(AVOID|WATCH|AVOID,WATCH)$", description="Verdict groups the firewall may drop once armed. TAKE is never dropped. WATCH is delivered unless you add it here AND it independently passes the readiness contract")
    AUTOTUNE_MODE: str = Field(default="off", pattern="^(off|shadow|live)$", description="Bounded self-tightening of CONFLUENCE_MIN_PCT only. off = not evaluated; shadow = reported (WOULD_APPLY), nothing written; live = the learner raises the field by AUTOTUNE_STEP_PCT through the config-override safelist when every readiness check passes on consecutive cycles, judges it after AUTOTUNE_EVAL_HOURS and rolls it back on clear harm. Never relaxes, never exceeds AUTOTUNE_CEILING_PCT")
    AUTOTUNE_STEP_PCT: float = Field(default=1.0, gt=0.0, le=3.0, description="Points added to CONFLUENCE_MIN_PCT per autotune change")
    AUTOTUNE_CEILING_PCT: float = Field(default=70.0, ge=1.0, le=100.0, description="Autotune never raises CONFLUENCE_MIN_PCT above this")
    AUTOTUNE_COOLDOWN_HOURS: float = Field(default=72.0, ge=6.0, description="Minimum hours between autotune changes (also the stand-down after someone else changes the field)")
    AUTOTUNE_EVAL_HOURS: float = Field(default=72.0, ge=6.0, description="Hours a change is observed before it is judged (kept or rolled back)")
    CONFIG_ADVISOR_MODE: str = Field(default="shadow", pattern="^(off|shadow|on)$", description="Read-only configuration adviser (config_advisor.py, runs at the end of every learner cycle). off = not run; shadow = evaluated, printed in the learner log and stored, nothing is sent; on = a recommendation that clears every evidence gate is sent to Telegram. It NEVER edits config: every change is yours to make in config_macd.json")
    CONFIG_ADVISOR_SEND_TIER: str = Field(default="E4", pattern="^(E3|E4)$", description="Weakest evidence tier that is sent. E4 = every gate passed on CONFIG_ADVISOR_PROMOTE_CYCLES (or _DEMOTE_CYCLES) consecutive evidence refreshes; E3 = every gate passed once")
    CONFIG_ADVISOR_MIN_BLOCKS: int = Field(default=30, ge=10, le=500, description="Independent 3-hour blocks of trades a recommendation needs behind it")
    CONFIG_ADVISOR_PROMOTE_CYCLES: int = Field(default=3, ge=1, le=10, description="Consecutive evidence refreshes (cycles that brought newer trades) a restriction must pass before it is recommended")
    CONFIG_ADVISOR_DEMOTE_CYCLES: int = Field(default=2, ge=1, le=10, description="Same for removing a restriction that is costing money (a lower bar: it is the safer direction)")
    CONFIG_ADVISOR_EXPIRY_DAYS: float = Field(default=7.0, ge=1.0, le=60.0, description="A recommendation expires after this many days and is re-checked from scratch")
    CONFIG_ADVISOR_COOLDOWN_HOURS: float = Field(default=72.0, ge=6.0, description="The same recommendation is not sent again within this many hours")
    CONFIG_ADVISOR_MAX_PER_DAY: int = Field(default=3, ge=1, le=10, description="Most recommendations sent in 24 hours")
    CONFIG_ADVISOR_VERIFY_DAYS: float = Field(default=7.0, ge=2.0, le=60.0, description="After a recommended value reaches the config, delivered trades are compared with the same span before it once this many days have passed")
    CONFIG_ADVISOR_DIGEST_HOURS: float = Field(default=24.0, ge=0.0, description="Send the advisor digest (open recommendations, watchlist, verification, track record) at most this often and only when it changed (0 = never)")
    CONFIG_ADVISOR_MUTE: str = Field(default="", description="Comma-separated config fields the adviser must stay silent about (a deliberate choice of yours)")
    INTEL_WIN_SEARCH_DAYS: int = Field(default=7, ge=0, le=60, description="Take-side combination search cadence in days (0 = off). Runs the same gated ladder as the skip-rule search on negated P&L; confirmed rules are REPORTED as take-side candidates and never applied")
    ALERT_SETUP_ADVISORY_MODE: str = Field(default="off", pattern="^(off|on)$", description="Historical setup library. off = nothing published or shown; on = the learner publishes forward-confirmed take-side setups that beat the rest of the delivered book, and an alert that matches a published setup (take-side, or a skip setup that did not veto because ALERT_HYPOTHESIS_VETO_MODE is not live) gets one advisory line in its Telegram message and a record on the stored trade. It never drops, resizes or edits an alert.")
    ALERT_SETUP_MAX_RULES: int = Field(default=5, ge=1, le=20, description="Most take-side setups the learner publishes to the alert path (best forward evidence first)")  
    INTEL_WIN_BUDGET: int = Field(default=300, ge=20, le=3000, description="Candidate take-side rules tried per weekly search")
    ALERT_MAX_PAIRS_PER_RUN: int = Field(default=0, ge=0, le=50, description="Most pair blocks sent in one run. 0 = no cap. Extra pairs are not sent and are shadow-tracked as 'run_cap'")
    ALERT_MAX_PER_DIRECTION: int = Field(default=0, ge=0, le=50, description="Most BUY (and most SELL) pair blocks sent in one run. 0 = no cap") 
    ALERT_CORRELATED_PAIRS: List[List[str]] = Field(default_factory=lambda: [["PAXGUSD", "XAUTUSD"]], description="Groups of pairs on the same underlying; later same-direction members of a group get a 'count as one trade' note")
    BIAS_ICHIMOKU_CONVERSION_PERIODS: int = Field(default=23, ge=1, le=300, description="Conversion (Tenkan) length for the standalone bias-header Ichimoku cloud, independent of the alert-gate cloud")
    BIAS_ICHIMOKU_BASE_PERIODS: int = Field(default=65, ge=1, le=400, description="Base (Kijun) length for the bias-header cloud")
    BIAS_ICHIMOKU_SPANB_PERIODS: int = Field(default=130, ge=1, le=500, description="Leading Span B length for the bias-header cloud")
    BIAS_ICHIMOKU_DISPLACEMENT: int = Field(default=65, ge=1, le=400, description="Forward displacement for the bias-header cloud")
    RMA_CLOUD_ENABLED: bool = Field(default=True, description="Enable the 5m RMA(fast)/RMA(slow) cloud as one of the cloud-group votes; green (buy) when RMA_fast>RMA_slow, red (sell) when RMA_fast<RMA_slow, both computed on 5m closes (fast = RMA_CLOUD_FAST_PERIOD, slow = RMA_50_PERIOD). Independent of the 15m RMA50 used for base trend.")
    RMA_CLOUD_FAST_PERIOD: int = Field(default=20, ge=2, le=200, description="RMA Cloud fast period (5m). Slow leg reuses RMA_50_PERIOD (also on 5m).")
    CIRRUS_CLOUD_ENABLED: bool = Field(default=True, description="Cirrus Cloud (Pine port), calculated on 5m closes, as one of the cloud-group votes: buy needs Trend Up, sell needs Trend Down. The cloud group passes when at least CLOUD_GROUP_MIN_VOTES of the enabled clouds (RMA 5m, Cirrus 5m, Dynamic Flow 15m, Gaussian 15m) agree")
    CIRRUS_X1: int = Field(default=22, ge=1, le=200, description="Cirrus Cloud slow range EMA length (Pine x1)")
    CIRRUS_X2: float = Field(default=9.0, gt=0.0, le=100.0, description="Cirrus Cloud slow range multiplier (Pine x2)")
    CIRRUS_X3: int = Field(default=15, ge=1, le=200, description="Cirrus Cloud fast range EMA length (Pine x3)")
    CIRRUS_X4: float = Field(default=5.0, gt=0.0, le=100.0, description="Cirrus Cloud fast range multiplier (Pine x4)")
    CIRRUS_MIN_GAP_PCT: float = Field(default=0.0, ge=0.0, le=5.0, description="Neutral band for Cirrus Cloud: when the two filter lines are closer than this percent of price, the trend is neither Up nor Down (the Cirrus vote abstains). 0 = exact Pine replica. Near-parallel lines flip on tiny price differences between the bot's data and TradingView's, so a small band (e.g. 0.10) removes those edge-case votes")
    ENABLE_CLOUD_VOTE_LINE: bool = Field(default=True, description="Add one line to every alert showing how each of the four clouds (Cirrus 5m, Dynamic Flow 15m, Gaussian 15m, RMA 5m) voted at decision time")
    DYNAMIC_FLOW_RIBBON_ENABLED: bool = Field(default=True, description="Enable the 15m Dynamic Flow Ribbon (BigBeluga) as a third cloud-group trend gate alongside Ichimoku Cloud and RMA Cloud; green (buy) when the band-flip direction is bullish, red (sell) when bearish")
    DYNAMIC_FLOW_FACTOR: float = Field(default=3.0, ge=0.1, le=20.0, description="Dynamic Flow Ribbon band-width multiplier (Pine 'Length' input) — bands sit at basis \u00b1 factor*dist")
    DYNAMIC_FLOW_BASIS_LENGTH: int = Field(default=15, ge=2, le=200, description="Dynamic Flow Ribbon basis EMA period (15m, applied to hlc3)")
    DYNAMIC_FLOW_DIST_LENGTH: int = Field(default=200, ge=10, le=500, description="Dynamic Flow Ribbon distance SMA period (15m, applied to high-low) used to size the bands")
    ENABLE_DYNAMIC_FLOW_CROSS_ALERT: bool = Field(default=False, description="Add Dynamic Flow Ribbon crossover/cross-under alert: fires on the candle where price crosses the ribbon line while the ribbon direction is aligned, gated by buy_trend_common_relaxed/sell_trend_common_relaxed plus a wick-ratio-or-reversal-pattern condition — same gating style as CHoCH. Requires DYNAMIC_FLOW_RIBBON_ENABLED. Timeframe controlled by CROSS_ALERT_TF.")
    ENABLE_TK_CONVERSION_CROSS: bool = Field(default=True, description="Enable alert when close crosses above/below the Ichimoku conversion (Tenkan) line, subject to all other buy/sell common conditions. Timeframe controlled by ICHIMOKU_CROSS_ALERT_TF.")
    ENABLE_CLOUD_CROSS_ALERT: bool = Field(default=True, description="Enable alert when close crosses above/below the Ichimoku cloud, subject to all other buy/sell common conditions. Timeframe controlled by ICHIMOKU_CROSS_ALERT_TF.")
    ENABLE_KIJUN_CROSS: bool = Field(default=True, description="Enable alert when close crosses above/below the Ichimoku base (Kijun) line, subject to all other buy/sell common conditions. Timeframe controlled by ICHIMOKU_CROSS_ALERT_TF.")
    ENABLE_MOMENTUM_CROSS_ALERT: bool = Field(default=False, description="Add Momentum Oscillator zero-line crossover/cross-under alert: fires on the candle where the Momentum Oscillator (vf) crosses above/below 0, gated exactly like the Dynamic Flow cross (buy_trend_common_relaxed/sell_trend_common_relaxed plus a wick-ratio-or-reversal-pattern condition). When MOMENTUM_CROSS_TF is '5m' the 15m oscillator must also be on the same side of 0. Requires MOMENTUM_OSCILLATOR_ENABLED.")
    MOMENTUM_CROSS_TF: str = Field(default="5m", pattern="^(5m|15m)$", description="Timeframe for the Momentum cross alert: '5m' (cross detected on 5m data and additionally requires the 15m oscillator to be on the favourable side of 0) or '15m' (cross detected on 15m data).")
    ENABLE_GAUSSIAN_CROSS_ALERT: bool = Field(default=False, description="Add Gaussian Filter Trend line crossover/cross-under alert: fires on the candle where price crosses the Gaussian trend line while the Gaussian direction is aligned, gated exactly like the Dynamic Flow cross (buy_trend_common_relaxed/sell_trend_common_relaxed plus a wick-ratio-or-reversal-pattern condition). Requires GAUSSIAN_TREND_ENABLED. Timeframe controlled by GAUSSIAN_CROSS_TF.")
    GAUSSIAN_CROSS_TF: str = Field(default="5m", pattern="^(5m|15m)$", description="Timeframe for the Gaussian cross alert: '5m' (cross detected on a 5m Gaussian line and additionally requires the 15m Gaussian trend to be in the favourable direction) or '15m' (cross detected on the 15m Gaussian line).")
    ENABLE_CIRRUS_CROSS_ALERT: bool = Field(default=False, description="Add Cirrus Cloud cross alerts: BUY when the Cirrus Cloud is green (Trend Up) and the 15m close crosses above the TOP Cirrus line; SELL when it is red (Trend Down) and the 15m close crosses below the BOTTOM Cirrus line. Gated exactly like the Dynamic Flow / Gaussian cross. Requires CIRRUS_CLOUD_ENABLED. Timeframe controlled by CIRRUS_CROSS_TF.")
    CIRRUS_CROSS_TF: str = Field(default="5m", pattern="^(5m|15m)$", description="Timeframe for the Cirrus Cloud cross alert: '5m' (cross detected against the 5m Cirrus lines at the 5m bars that close with this/previous 15m candle) or '15m' (Cirrus calculated on 15m closes). Independent of CROSS_ALERT_TF (Dynamic Flow) and ICHIMOKU_CROSS_ALERT_TF.")
    ICHIMOKU_CROSS_ALERT_TF: str = Field(default="5m", pattern="^(5m|15m)$", description="Timeframe for Ichimoku cloud_cross / tk_conversion / kijun_cross detection: '5m' (default) or '15m'. Independent of CROSS_ALERT_TF (Dynamic Flow) and CIRRUS_CROSS_TF.")
    CROSS_ALERT_TF: str = Field(default="5m", pattern="^(5m|15m)$", description="Timeframe for dynamic_flow_cross detection only: '5m' (default) or '15m'. When '5m', the cross is detected on 5m data and additionally requires the 15m Dynamic Flow to be in the favourable direction. Ichimoku crosses use ICHIMOKU_CROSS_ALERT_TF; Cirrus crosses use CIRRUS_CROSS_TF.")
    ENABLE_STRONG_REVERSAL_ALERT: bool = Field(default=True, description="Enable candlestick reversal-pattern alert (Engulfing/Piercing/Star/Soldiers-Crows/Tweezer/Harami/Marubozu/Pinbar) on top of full buy_common/sell_common confluence")
    ENABLE_EQUILIBRIUM_CROSS: bool = Field(default=False, description="Add 15m SMC Equilibrium cross alert: fires when close crosses the 50% midpoint (equilibrium) of the OB_LOOKBACK_CANDLES dealing range — same premium/discount equilibrium used by ENABLE_OB_PREMIUM_DISCOUNT_FILTER — gated by buy_trend_common_relaxed/sell_trend_common_relaxed plus a wick-ratio-or-reversal-pattern condition and the PPO/RSI signal-cross guard, same relaxed gating style as CHoCH")
    ENABLE_CHOCH_ALERT: bool = Field(default=False, description="Add 15m Change-of-Character (CHoCH) alert: fires on the Smart Money Concepts [LuxAlgo] CHoCH, a close that breaks the last internal / swing pivot against the current structure trend, gated by buy_trend_common/sell_trend_common plus a wick or reversal-pattern condition")
    CHOCH_SMC_SCOPE: Literal['internal', 'swing', 'both'] = Field(default='internal', description="Which Pine structure the CHoCH comes from: internal (length 5, the dashed lines), swing (OB_LOOKBACK_CANDLES, the solid lines) or both (the newest CHoCH of either)")
    CHOCH_INTERNAL_CONFLUENCE_FILTER: bool = Field(default=False, description="Pine 'Confluence Filter' for internal structure: an internal break only counts when the break candle's upper wick is larger (bullish) or smaller (bearish) than min(close, open - low). Pine default is off")
    CHOCH_REQUIRE_FVG: bool = Field(default=False, description="If True, an unfilled direction-specific Fair Value Gap must also exist between the broken pivot and the break candle for the CHoCH to qualify. If False, FVG presence is still detected and reported in the alert reason as a bonus, not a requirement")
    CHOCH_CHECK_POI_TAP: bool = Field(default=False, description="Bonus confluence only, not a hard requirement: also check whether the candles between the broken pivot and the break candle touched an existing demand/supply order-block zone (POI). Reuses the OB gate's zone detection (same OB_LOOKBACK_CANDLES/OB_FILTER_CONFLUENCE/OB_MITIGATION settings) and appends 'POI tap' to the CHoCH alert reason when true")
    CHOCH_PERSISTENCE_CANDLES: int = Field(default=1, ge=0, le=9, description="How many additional closed 15m candles after the CHoCH break candle to keep the gate valid while the close stays beyond the broken level. 0 = exact-candle-only (a fresh break is required every cycle)")
    CHOCH_FVG_REJECT: bool = Field(default=False, description="Run the legacy CHoCH alert (choch_buy / choch_sell) on the CHoCH FVG Rejection rule instead of the plain Pine CHoCH: after the CHoCH, a Fair Value Gap forms at / after the CHoCH candle, price returns into it, and the first candle that touches it and closes green (BUY) / red (SELL) as a rejection candle of at least CHOCH_FVG_MIN_QUALITY is the signal, live on that candle only. CHOCH_PERSISTENCE_CANDLES, CHOCH_REQUIRE_FVG and CHOCH_CHECK_POI_TAP do not apply in this mode. The legacy gate, wick and oscillator tests are unchanged. False = the plain Pine CHoCH, nothing changes")
    CHOCH_FVG_MIN_QUALITY: Literal["basic", "moderate", "strong"] = Field(default="strong", description="CHOCH_FVG_REJECT only: minimum rejection-candle quality (strong = big body closing near its end with a rejection wick, engulfing or reversal pattern; moderate = any rejection wick, engulfing, pin bar or pattern with enough body)")
    CHOCH_FVG_MAX_AGE: int = Field(default=8, ge=2, le=30, description="CHOCH_FVG_REJECT only: the rejection candle must come at most this many candles after the CHoCH candle")
    CHOCH_FVG_ASSOC_WINDOW: int = Field(default=3, ge=1, le=10, description="CHOCH_FVG_REJECT only: the Fair Value Gap must complete within this many candles of the CHoCH candle")
    CHOCH_FVG_MIN_ATR: float = Field(default=0.25, ge=0.0, le=3.0, description="CHOCH_FVG_REJECT only: minimum Fair Value Gap size in ATR")
    CHOCH_FVG_INVALIDATE_ON: Literal["far_edge", "ce"] = Field(default="far_edge", description="CHOCH_FVG_REJECT only: the setup is cancelled when a candle closes through the far edge of the gap (far_edge) or through its midpoint (ce)")
    CHOCH_FVG_ATR_LEN: int = Field(default=14, ge=2, le=100, description="CHOCH_FVG_REJECT only: ATR length for gap size and candle body size")
    CHOCH_FVG_MIN_REJECT_WICK_PCT: float = Field(default=0.15, ge=0.0, le=1.0, description="CHOCH_FVG_REJECT candle quality: rejection wick (lower for BUY, upper for SELL) as a share of the candle range for a moderate candle")
    CHOCH_FVG_MIN_BODY_PCT: float = Field(default=0.20, ge=0.0, le=1.0, description="CHOCH_FVG_REJECT candle quality: minimum body as a share of the range (engulfing candles are exempt)")
    CHOCH_FVG_MAX_OPPOSITE_WICK_PCT: float = Field(default=0.55, ge=0.0, le=1.0, description="CHOCH_FVG_REJECT candle quality: the wick on the other side may not exceed this share of the range")
    CHOCH_FVG_STRONG_BODY_PCT: float = Field(default=0.50, ge=0.0, le=1.0, description="CHOCH_FVG_REJECT candle quality: body share of the range needed for a strong candle")
    CHOCH_FVG_STRONG_CLOSE_LOC: float = Field(default=0.70, ge=0.0, le=1.0, description="CHOCH_FVG_REJECT candle quality: a strong candle closes in the top (BUY) / bottom (SELL) share of its range at least this far along")
    CHOCH_FVG_MIN_BODY_ATR: float = Field(default=0.50, ge=0.0, le=5.0, description="CHOCH_FVG_REJECT candle quality: minimum body in ATR for a moderate candle")
    ENABLE_FIB_REVERSAL_ALERT: bool = Field(default=False, description="Enable Fibonacci Pivot Reversal alerts: price retraces into the 50-78.6% zone of the last major swing leg, with a confluence vote across the zone touch, oscillator divergence, wick/pattern rejection, and volume exhaustion")
    FIB_REVERSAL_CONFLUENCE_REQUIRED: int = Field(default=3, ge=1, le=4, description="Minimum number of the 4 confluence checks (wick/pattern rejection, Fibonacci zone, oscillator divergence, volume exhaustion) that must pass for a Fib Reversal alert to fire")
    FIB_REVERSAL_SWING_LENGTH: int = Field(default=5, ge=2, le=200, description="Bars on each side used to confirm a major swing pivot for the Fibonacci leg — matches the OB detection swing_len so the zone is anchored to the same structural swings")
    FIB_REVERSAL_SWING_LOOKBACK_CANDLES: int = Field(default=150, ge=20, le=2000, description="How many candles back to search for the swing pivots that anchor the Fibonacci leg and the divergence comparison")
    FIB_REVERSAL_ZONE_LOW: float = Field(default=0.5, ge=0.0, le=1.0, description="Lower bound of the Fibonacci retracement zone (as a fraction of the leg from the anchor swing to the extreme reached since) that counts as a zone touch")
    FIB_REVERSAL_ZONE_HIGH: float = Field(default=0.786, ge=0.0, le=1.0, description="Upper bound of the Fibonacci retracement zone — default 0.5-0.786 is the conventional 'golden zone'")
    FIB_REVERSAL_VOL_DRYUP_LOOKBACK: int = Field(default=6, ge=2, le=50, description="Number of candles compared for the volume dry-up check: mean volume over the N candles before the touch candle vs mean volume over the N candles before that")
    FIB_REVERSAL_VOL_SPIKE_MULT: float = Field(default=1.3, ge=1.0, le=5.0, description="Touch candle's volume must exceed its volume EMA by this multiple to count as an exhaustion/reversal spike") 
    FIB_REVERSAL_MAX_DIVERGENCE_AGE_BARS: int = Field(default=50, ge=5, le=500, description="Max bars between the anchor swing and the prior swing for divergence comparison")
    FIB_REVERSAL_MAJOR_SWING_LENGTH: int = Field(default=50, ge=2, le=200, description="Fallback swing length (bars each side) used for the Fibonacci leg anchor only when no pivot is found with FIB_REVERSAL_SWING_LENGTH inside the lookback window")
    ENABLE_TRENDLINE_ALERTS: bool = Field(default=False, description="Master toggle for Auto Trendline alerts (tl_break / tl_bounce / tl_retest). Trendlines join the two most recent confirmed 15m fractal highs (resistance) and lows (support), exactly as the Pine 'Auto Trendline' indicator does. Off by default.")
    TRENDLINE_SHADOW_MODE: bool = Field(default=True, description="While True, trendline alerts are evaluated and recorded as counterfactual (shadow) trades but NEVER sent to Telegram. Set False only after reviewing the shadow results.")
    ENABLE_TL_BREAK_ALERT: bool = Field(default=True, description="Trendline break alert: a closed candle crosses the line after the previous close was on the other side. Only active when ENABLE_TRENDLINE_ALERTS is True.")
    ENABLE_TL_BOUNCE_ALERT: bool = Field(default=True, description="Trendline bounce alert: price wicks into the support (BUY) / resistance (SELL) line and closes back on the right side. Only active when ENABLE_TRENDLINE_ALERTS is True.")
    ENABLE_TL_RETEST_ALERT: bool = Field(default=True, description="Trendline retest alert: after a confirmed break, price returns to the broken line for its first retest and holds. Only active when ENABLE_TRENDLINE_ALERTS is True.")
    TRENDLINE_BREAK_MODE: str = Field(default="legacy", pattern="^(legacy|pine)$", description="How the trendline BREAK event detects the cross. legacy = the original rule (one fixed line known one candle earlier, used for both the previous and the current close). pine = the cross comes from the Pine-exact Auto Trendline replica (ta.cross(close, line), each bar using its own line); the ATR-distance, body-ratio, slope, touch, age and violation filters are still applied on top. Bounce and retest are unchanged in both modes.")
    TRENDLINE_FRACTAL_PERIOD: int = Field(default=20, ge=2, le=100, description="Bars on each side of a fractal pivot (Pine ta.pivothigh(n, n)). A pivot is usable only n+1 closed bars after it forms, matching the Pine indicator's [1] shift, so lines never repaint.")
    TRENDLINE_LOOKBACK_CANDLES: int = Field(default=300, ge=60, le=2000, description="How many closed 15m candles back to search for pivots. Raised automatically to at least 6x the fractal period.")
    TRENDLINE_MIN_SLOPE_PCT: float = Field(default=0.0001, ge=0.0, le=0.05, description="Ignore lines flatter than this, as a fraction of price per bar (0.0001 = 0.01% per bar). 0 disables the filter and allows horizontal lines.")
    TRENDLINE_BREAK_MIN_ATR: float = Field(default=0.0, ge=0.0, le=3.0, description="Minimum distance (ATR_SHORT multiples) the breakout close must be beyond the line. 0 = any close beyond the line.")
    TRENDLINE_BREAK_MAX_ATR: float = Field(default=1.5, ge=0.1, le=10.0, description="Anti-chase limit: a break is only an EARLY signal if the close is no further than this many ATR_SHORT beyond the line. A candle that already ran further is skipped.")
    TRENDLINE_BREAK_MIN_BODY_RATIO: float = Field(default=0.4, ge=0.0, le=1.0, description="False-breakout guard: the break candle's body must be at least this fraction of its range, so a wick-only poke or a doji through the line does not count.")
    TRENDLINE_REJECT_MIN_CLOSE_POS: float = Field(default=0.5, ge=0.0, le=1.0, description="False-bounce guard for bounce and retest: the candle must close in the favourable part of its range (BUY: at/above this fraction from the low; SELL: from the high). 0.5 = closing in the better half.")
    TRENDLINE_BOUNCE_ATR_MULT: float = Field(default=0.25, ge=0.0, le=3.0, description="Touch tolerance (ATR_SHORT multiples) for bounce and retest: the wick must come within this distance of the line.")
    TRENDLINE_BOUNCE_MAX_PIERCE_ATR: float = Field(default=0.5, ge=0.0, le=3.0, description="Maximum distance (ATR_SHORT multiples) the wick may pierce THROUGH the line while still counting as a bounce/retest. Deeper wicks are treated as a failed line.")
    TRENDLINE_RETEST_ATR_MULT: float = Field(default=0.15, ge=0.0, le=3.0, description="Touch tolerance (ATR_SHORT multiples) for the retest of a broken line.")
    TRENDLINE_RETEST_MAX_BARS: int = Field(default=12, ge=2, le=96, description="A retest is only accepted within this many closed candles after the break candle.")
    TRENDLINE_MIN_TOUCHES: int = Field(default=2, ge=2, le=10, description="Minimum touch points a line needs. The 2 anchor pivots count as 2, so 2 = anchors only; 3 requires one more separate touch (wick within TRENDLINE_TOUCH_ATR_MULT*ATR of the line without closing through it) between the anchors and the signal candle.")
    TRENDLINE_TOUCH_ATR_MULT: float = Field(default=0.25, ge=0.0, le=3.0, description="How close (ATR_SHORT multiples) a wick must come to the line to count as an extra touch.")
    TRENDLINE_MAX_AGE_BARS: int = Field(default=200, ge=20, le=2000, description="Reject a line whose newest anchor is older than this many closed candles.")
    TRENDLINE_REJECT_VIOLATED: bool = Field(default=True, description="Reject a line if any candle CLOSED through it between its first anchor and the signal. A line price has already closed through is not a valid support/resistance.")
    ENABLE_PULLBACK_CONTINUATION: bool = Field(default=False, description="Master toggle for the trend-aligned pullback-continuation layer (Trend -> Pullback Exhaustion -> Confirmed Continuation). When True, reversal-family and RMA/PPO histogram-reversal alerts are tagged when they fire as a confirmed pullback continuation, and an informational WATCH message can be sent. Existing alert conditions are never loosened. False = layer fully off")
    PULLBACK_REQUIRE_CONFIRMED: bool = Field(default=False, description="Restrict-only gate mode: if True, the host alerts (strong_reversal, choch, fib_reversal, ob_reversal, dynamic_flow_cross, hist_rma, ppohist) fire only when the pullback setup is CONFIRMED. If False (default) they fire as today and are merely tagged")
    PULLBACK_SEND_WATCH: bool = Field(default=True, description="Send a separate, non-actionable WATCH Telegram message when a pullback shows exhaustion but the trigger candle has not closed yet")
    PULLBACK_WATCH_MAX_PER_RUN: int = Field(default=6, ge=1, le=30, description="Max pullback WATCH entries per run (all go out in ONE message after the real alerts). Extra setups are released and retried next run")
    PULLBACK_WATCH_DEDUP_SEC: int = Field(default=10800, ge=900, le=86400, description="Dedup window for one WATCH message per pair/direction/pullback-low candle")
    PULLBACK_LOOKBACK_CANDLES: int = Field(default=24, ge=8, le=96, description="Closed 15m candles scanned back from the current candle for the impulse top and the pullback low")
    PULLBACK_IMPULSE_LOOKBACK_CANDLES: int = Field(default=24, ge=8, le=96, description="Candles before the impulse top searched for the impulse start (swing low for BUY, swing high for SELL); that level is also the invalidation level")
    PULLBACK_MIN_IMPULSE_ATR: float = Field(default=2.0, ge=0.5, le=20.0, description="Minimum size of the trend leg before the pullback, in ATR_SHORT multiples")
    PULLBACK_MIN_DEPTH_ATR: float = Field(default=0.8, ge=0.2, le=10.0, description="Minimum pullback depth in ATR_SHORT multiples, so tiny wiggles are not treated as pullbacks")
    PULLBACK_MIN_RETRACE: float = Field(default=0.2, ge=0.05, le=0.9, description="Minimum pullback depth as a fraction of the preceding trend leg")
    PULLBACK_MAX_RETRACE: float = Field(default=0.786, ge=0.2, le=0.99, description="Maximum pullback depth as a fraction of the preceding trend leg. Deeper pullbacks are treated as a weak trend and not tagged")
    PULLBACK_MIN_BARS: int = Field(default=2, ge=1, le=20, description="Minimum candles between the impulse top and the pullback low")
    PULLBACK_MAX_AGE_BARS: int = Field(default=8, ge=1, le=48, description="A setup expires when the pullback low is more than this many candles old")
    PULLBACK_EXHAUSTION_MIN_VOTES: int = Field(default=2, ge=1, le=3, description="Exhaustion votes needed out of 3: rejection wick/pattern, PPO histogram turning up off its pullback trough, RSI turning up")
    PULLBACK_REJECTION_WICK_RATIO: float = Field(default=0.40, ge=0.1, le=0.9, description="Lower-wick (BUY) / upper-wick (SELL) share of the candle range that counts as a rejection candle")
    PULLBACK_TRIGGER_BUFFER_ATR: float = Field(default=0.0, ge=0.0, le=2.0, description="Extra distance (ATR_SHORT multiples) the trigger candle must close beyond the pullback trigger level")
    PULLBACK_MIN_BARS_AFTER_LOW: int = Field(default=1, ge=0, le=6, description="Exhaustion (WATCH) needs at least this many closed candles after the pullback extreme, so a one-candle bounce top/bottom cannot qualify and the trigger level always exists. 0 = old behaviour (exhaustion allowed on the extreme candle itself)")
    PULLBACK_CONFIRM_WINDOW_BARS: int = Field(default=1, ge=1, le=4, description="A trigger close on any of the last N candles confirms the setup. 1 = the current candle only (strict). 2 lets a host alert that fires one candle after the trigger still be tagged")
    ENABLE_PULLBACK_CONFIRM_ALERT: bool = Field(default=False, description="Legacy alert pullback_confirm_buy / pullback_confirm_sell. BUY: in the main trend a deep retracement ends with a TRIGGER candle (a green candle closing above the previous red candle's high, or a strong bullish reversal candle); if a candle within the next PBT_CONFIRM_BARS candles breaks the trigger candle's high (see PBT_BREAK_BY), is green, and passes buy_trend_common_relaxed AND the wick-or-reversal test, the alert fires and the trade is Recorded (or Shadowed) like every legacy alert. SELL mirrors it. Goes through the normal legacy pipeline: cooldown, one trade per pair, Recorded/Shadowed rows, DLQ.")
    PBT_SEND_TRIGGER: bool = Field(default=False, description="Send a prompt heads-up Telegram message on the close of the trigger candle (not an entry; it states the level to break and the level that voids it). Replaces the old exhaustion WATCH (PULLBACK_SEND_WATCH should be off). Uses PULLBACK_WATCH_MAX_PER_RUN / PULLBACK_WATCH_DEDUP_SEC.")
    PBT_MIN_RETRACE: float = Field(default=0.382, ge=0.05, le=0.9, description="Minimum depth of the retracement as a fraction of the trend leg for a trigger (0.382 = first Fibonacci level, 0.5 = half, 0.618 = golden ratio). The upper bound is PULLBACK_MAX_RETRACE.")
    PBT_MIN_DEPTH_ATR: float = Field(default=1.5, ge=0.2, le=10.0, description="Minimum retracement depth in ATR_SHORT multiples for a trigger, so a shallow wiggle is not a deep pullback.")
    PBT_MAX_BARS_FROM_LOW: int = Field(default=2, ge=0, le=6, description="The pullback low must be the trigger candle itself or at most this many candles before it, so the trigger is the first turn out of the low and not a late bounce.")
    PBT_CONFIRM_BARS: int = Field(default=2, ge=1, le=4, description="A trigger is confirmed only by a break of its level within this many candles after the trigger candle.")
    REVERSAL_TRIGGER_MODE: str = Field(default="off", pattern="^(off|shadow|live)$", description="Early heads-up for the REVERSAL alerts (Strong Reversal, Fib Pivot Reversal, Order Block Reversal), the same idea as the pullback trigger. On the close of the candle that turns a fall into a rise (SELL: a rally into a fall) while at least one of those reversal setups is present, BEFORE the trend / cloud / oscillator gate agrees, it names the level whose break confirms the turn and the level that voids it. Never an entry, never recorded, never changes when the normal alerts fire. off = nothing; shadow = candidate rows only, no Telegram; live = one heads-up message (sent with the pullback heads-ups)")
    REVTRIG_LOOKBACK_CANDLES: int = Field(default=24, ge=8, le=96, description="Closed 15m candles searched for the top of the move that the turn candle ends (the highest high for a BUY turn).")
    REVTRIG_MIN_LEG_ATR: float = Field(default=3.0, ge=0.5, le=20.0, description="The fall from that top to the low must be at least this many ATR_SHORT, so a small wiggle is not a reversal.")
    REVTRIG_MIN_LEG_BARS: int = Field(default=3, ge=1, le=20, description="Fewest candles between the top and the low of the move.")
    REVTRIG_MAX_BARS_FROM_LOW: int = Field(default=2, ge=0, le=6, description="The low must be the turn candle itself or at most this many candles before it, so the heads-up is the FIRST turn candle.")
    HEADSUP_ICHIMOKU_FILTER: str = Field(default="off", pattern="^(off|shadow|live)$", description="Ichimoku cloud filter for the EARLY REVERSAL heads-ups (Strong / Fib / Order Block reversal heads-up, Elliott Wave 3 / 5 pullback reversal-candle heads-up, Elliott ABC heads-up). BUY needs the heads-up candle close ABOVE the 15m Ichimoku cloud and the future cloud green (Span A >= Span B); SELL needs the close BELOW the cloud and the future cloud red (Span A <= Span B). Same cloud and periods as ENABLE_ICHIMOKU_COMMON_FILTER (BIAS_ICHIMOKU_*), but this switch is independent of it and needs ICHIMOKU_CLOUD_ENABLED. Fails closed when the cloud is not ready. off = no filter. shadow = the heads-up is still sent, and a candidate row (headsup_ichimoku_shadow) records each one the filter would have blocked. live = a heads-up that fails the test is not sent (candidate row headsup_ichimoku_block). Pullback-trigger and hidden-divergence heads-ups are not affected")
    REVERSAL_PB_FIRST_MODE: str = Field(default="off", pattern="^(off|live)$", description="off = the Strong / Fib / Order Block reversal alerts fire on the reversal candle itself, as before. live = pullback-first: the alert waits. The reversal candle must be a TURN candle (a considerable fall into it, see REVTRIG_*; heads-up via REVERSAL_TRIGGER_MODE), and the real alert fires only when a later candle, within REVERSAL_PB_CONFIRM_BARS candles, is green (red for SELL) and breaks that candle's high (low) with the usual gate and wick test passing on the breaking candle. The old same-candle alert is not sent; it is shadow-tracked as pb_first_wait. Set REVERSAL_TRIGGER_MODE to live to receive the heads-ups")
    REVERSAL_PB_CONFIRM_BARS: int = Field(default=2, ge=1, le=4, description="Pullback-first reversals: the breaking candle must come at most this many candles after the reversal (turn) candle")
    REVERSAL_PB_BREAK_BY: str = Field(default="close", pattern="^(close|high)$", description="Pullback-first reversals: close = the breaking candle must CLOSE beyond the turn candle's high (low for SELL); high = its high / low beyond it is enough")
    PBT_BREAK_BY: str = Field(default="close", pattern="^(close|high)$", description="How the trigger candle's level counts as broken: 'close' = the confirming candle CLOSES beyond the trigger candle's high (BUY) / low (SELL); 'high' = its high/low trades beyond it.")
    EARLY_REVERSAL_MODE: str = Field(default="off", pattern="^(off|shadow|live)$", description="Catch pullback reversals early. The normal gate needs the trend clouds, oscillators and Ichimoku to RE-ALIGN after a pullback, which happens many candles after the low. When a CONFIRMED pullback-continuation setup exists (ENABLE_PULLBACK_CONTINUATION states, trigger close above the pullback high) and the relaxed trend gate was ON within the last EARLY_REVERSAL_TREND_MEMORY_BARS candles, the host alerts may fire without waiting for that re-alignment. off = nothing changes; shadow = such alerts are NEVER sent, they are shadow-tracked as early_reversal so the Brain can measure them; live = they are delivered through the normal pipeline (confluence gate, veto, caps all still apply).")
    EARLY_REVERSAL_TREND_MEMORY_BARS: int = Field(default=24, ge=4, le=96, description="How many closed 15m candles back (including the current one) the relaxed trend gate must have been ON for a pullback to count as a pullback inside a trend (24 = 6 hours). Used by EARLY_REVERSAL_MODE.")
    ENABLE_ELLIOTT_WAVE: bool = Field(default=False, description="Master switch for the independent Elliott Wave module (Wave 3 / Wave 5 / ABC). It never changes any legacy alert condition; False = module fully off")
    ELLIOTT_WAVE_TELEGRAM_ENABLED: bool = Field(default=True, description="Send qualified Elliott Wave alerts to Telegram (own per-run cap, own dedup). False = detect and record only")
    ELLIOTT_WAVE_SHADOW_MODE: bool = Field(default=True, description="Record every triggered Elliott candidate that is not delivered (WATCH, rejected, over the cap, delivery off) as a Shadowed outcome, once per wave structure, so the Brain can learn from them")
    ELLIOTT_WAVE_SHADOW_REJECTED: bool = Field(default=True, description="Also record triggered candidates that failed a filter (late entry, reward/risk, score below WATCH) as Shadowed, with the reason in the row. False = only WATCH / eligible-but-undelivered candidates are recorded")
    ELLIOTT_WAVE_ENABLE_WAVE3: bool = Field(default=True, description="Detect Wave 3 starts (Wave 1-2 complete, internal high of Wave 2 broken)")
    ELLIOTT_WAVE_ENABLE_WAVE5: bool = Field(default=True, description="Detect Wave 5 starts (Waves 1-4 complete, Wave 3 extreme broken)")
    ELLIOTT_WAVE_ENABLE_ABC: bool = Field(default=True, description="Detect completed A-B-C zigzag corrections")
    ELLIOTT_WAVE_DELIVER_WAVE3: bool = Field(default=True, description="Telegram delivery switch for Wave 3 alerts (detection and shadow recording continue when False)")
    ELLIOTT_WAVE_DELIVER_WAVE5: bool = Field(default=True, description="Telegram delivery switch for Wave 5 alerts")
    ELLIOTT_WAVE_DELIVER_ABC: bool = Field(default=True, description="Telegram delivery switch for ABC completion alerts")
    ELLIOTT_WAVE_MIN_SCORE: float = Field(default=80.0, ge=40.0, le=100.0, description="Quality score (0-100) at or above which a valid, triggered Elliott setup is eligible for Telegram. A research starting value, not an optimised one")
    ELLIOTT_WAVE_WATCH_SCORE: float = Field(default=70.0, ge=0.0, le=100.0, description="Scores from this value up to MIN_SCORE are WATCH: recorded as Shadowed, never delivered")
    ELLIOTT_WAVE_MAX_ALERTS_PER_RUN: int = Field(default=3, ge=1, le=3, description="Max Elliott Telegram messages per run across all pairs. Separate from MAX_ALERTS_PER_RUN, so Elliott can never displace a legacy alert")
    ELLIOTT_WAVE_PIVOT_LENGTH: int = Field(default=3, ge=2, le=8, description="Candles on each side that confirm a swing pivot. A pivot is usable only after these candles have closed")
    ELLIOTT_WAVE_LOOKBACK: int = Field(default=240, ge=60, le=600, description="Structural lookback in closed 15m candles")
    ELLIOTT_WAVE_MIN_SWING_ATR: float = Field(default=1.0, ge=0.3, le=5.0, description="Minimum swing between consecutive pivots, in ATR multiples; smaller moves are noise")
    ELLIOTT_WAVE_ATR_LEN: int = Field(default=14, ge=3, le=50, description="ATR length used by the Elliott module (Wilder)")
    ELLIOTT_WAVE_MAX_ENTRY_DISTANCE_ATR: float = Field(default=1.5, ge=0.2, le=6.0, description="Anti-chase: reject a setup whose close is more than this many ATR beyond the breakout level")
    ELLIOTT_WAVE_MAX_AGE_BARS: int = Field(default=16, ge=2, le=96, description="A Wave 3 / ABC structure expires this many candles after its last pivot was confirmed (Wave 5 gets twice this)")
    ELLIOTT_WAVE_MIN_RR: float = Field(default=1.5, ge=0.5, le=10.0, description="Minimum reward/risk from the entry to the structural stop and first target; below it the setup is rejected")
    ELLIOTT_WAVE_EARLY_TRIGGER: bool = Field(default=False, description="Wave 3 may fire on the FIRST REVERSAL CANDLE: a close above the high of the first bullish candle after the Wave 2 low (mirrored for sells), instead of waiting for the low to be confirmed (ELLIOTT_WAVE_PIVOT_LENGTH candles) and then for a close above the last minor swing high. Same structure rules, scoring, legacy gate, anti-chase and reward/risk. The structure id is shared with the normal path, so the same structure is never alerted twice. Rows carry elliott_trigger_mode=early in their context so early and normal results can be compared. False = nothing changes")
    ELLIOTT_WAVE_EARLY_MAX_DELAY: int = Field(default=5, ge=2, le=12, description="Early trigger only: the signal candle may be at most this many candles after the Wave 2 low (the normal path takes over later). Used by ELLIOTT_WAVE_EARLY_TRIGGER")
    ELLIOTT_WAVE_PB_FIRST: bool = Field(default=False, description="Pullback-first Wave 3 and Wave 5. The Wave 2 (Wave 3 setup) or Wave 4 (Wave 5 setup) pullback must be considerable: at least ELLIOTT_WAVE_PB_MIN_DEPTH_ATR ATR deep and at least ELLIOTT_WAVE_PB_MIN_RETR2 of Wave 1 (Wave 2) or ELLIOTT_WAVE_PB_MIN_RETR4 of Wave 3 (Wave 4). The trigger is then a reversal candle (green, closing above the previous red candle's high) after the low, and a green candle within REVERSAL_PB_CONFIRM_BARS candles closing above the reversal candle's high, with no close below its low in between. This replaces the old Wave 3 / Wave 5 triggers (internal swing high, first green candle, Wave 3 high). A heads-up goes out on the reversal candle when REVERSAL_TRIGGER_MODE is live. ABC is untouched. False = nothing changes")
    ELLIOTT_WAVE_PB_MIN_DEPTH_ATR: float = Field(default=1.5, ge=0.0, le=10.0, description="Pullback-first Elliott only: minimum depth of the Wave 2 / Wave 4 pullback, in ATR")
    ELLIOTT_WAVE_PB_MIN_RETR2: float = Field(default=0.382, ge=0.0, le=1.0, description="Pullback-first Elliott only: minimum Wave 2 retracement of Wave 1")
    ELLIOTT_WAVE_PB_MIN_RETR4: float = Field(default=0.236, ge=0.0, le=1.0, description="Pullback-first Elliott only: minimum Wave 4 retracement of Wave 3")
    ELLIOTT_WAVE_EARLY_EXTRA_SCORE: float = Field(default=5.0, ge=0.0, le=20.0, description="Early trigger only: an early setup must reach ELLIOTT_WAVE_MIN_SCORE plus this many points before it is eligible (a weaker trigger has to be clearer on the other pillars). A research starting value, not an optimised one")
    ELLIOTT_WAVE_EVENT_TTL_HOURS: int = Field(default=48, ge=1, le=336, description="How long a delivered / recorded wave structure is remembered, so a count that persists never re-alerts")
    ELLIOTT_WAVE_PRIMARY_ENTRY: str = Field(default="wave3", pattern="^(wave3|wave5|abc)$", description="Wave family preferred when one pair has several triggered counts on the same candle. Wave 3 is the primary entry; Wave 5 and ABC are secondary")
    ELLIOTT_WAVE_MAX_ALERTS_PER_PAIR: int = Field(default=1, ge=1, le=5, description="Max Elliott Telegram alerts per pair inside ELLIOTT_WAVE_PAIR_WINDOW_HOURS. Separate from the structure dedup, so a fast sequence of different counts on one pair cannot spam")
    ELLIOTT_WAVE_PAIR_WINDOW_HOURS: int = Field(default=4, ge=1, le=48, description="Rolling window for ELLIOTT_WAVE_MAX_ALERTS_PER_PAIR")
    ELLIOTT_WAVE_ENABLE_EXHAUSTION_EVENTS: bool = Field(default=True, description="Detect and record Wave 5 exhaustion events (finished impulse with divergence or a truncated fifth). Never delivered to Telegram and never an outcome row: tracked and archived only, to measure reversal behaviour")
    ELLIOTT_WAVE_TRACK_MAX_BARS: int = Field(default=48, ge=8, le=288, description="How many closed 15m candles a structure is followed after its signal (structural stop / invalidation / targets, MFE / MAE, volume) before it is recorded as expired")
    ELLIOTT_WAVE_VERDICT_MIN_SAMPLES: int = Field(default=30, ge=5, le=500, description="Decided structures (first target before invalidation, or the reverse) a wave family needs before the Telegram alert shows TAKE / WATCH / AVOID instead of LEARNING")
    SMC_ENGINE_ENABLED: bool = Field(default=False, description="Master switch for the independent SMC engine (OB reversal, equilibrium cross, CHoCH, CHoCH + FVG rejection, liquidity sweep, reversal candle, RSI divergence, FVG, BOS, breaker / mitigation retest, optional POI tap and SMT). It never changes any legacy alert; False = module fully off. Every smc_* alert starts in shadow (recorded and graded, not sent) until its SMC_DELIVER_* switch is turned on")
    SMC_TELEGRAM_ENABLED: bool = Field(default=True, description="Global delivery switch for the SMC engine. False = shadow recording only, whatever the per-family SMC_DELIVER_* switches say")
    SMC_LEGACY_GATE_ALLOW_EARLY: bool = Field(default=True, description="Besides the normal relaxed gate, also accept the legacy early-reversal verdict (a confirmed pullback continuation inside a trend whose relaxed gate held within EARLY_REVERSAL_TREND_MEMORY_BARS candles) when the relaxed gate is closed. That path still needs wick-or-reversal and the 45m Gaussian of the alert candle. Only used when EARLY_REVERSAL_MODE is not off")
    SMC_WRITE_RECORDED_TRADES: bool = Field(default=False, description="Write a delivered SMC / EMA21 / VWAP / Dynamic Flow / Cirrus retest alert as a Recorded outcome row (needs ENABLE_WIN_RATE_FILTER), under the one-trade-per-pair rule shared with the MACD and Elliott alerts: an open trade or a cooldown on the pair still lets the alert go out, labelled Ignored / Cooldown, but no Recorded row is written (a Shadowed row is). A recorded signal gets no Shadowed row, so it is never counted twice. False = shadow rows only, as before.")
    SMC_ENABLE_OB: bool = Field(default=True, description="Detect smc_ob_reversal_buy/sell (unmitigated Pine order block revisited, directional close, no indicator gates)")
    SMC_ENABLE_EQ: bool = Field(default=True, description="Detect smc_eq_cross_buy/sell (close crosses the equilibrium on a directional candle)")
    SMC_ENABLE_CHOCH_INTERNAL: bool = Field(default=True, description="Detect smc_choch_internal_buy/sell (first close breaking the confirmed internal pivot against the internal trend)")
    SMC_ENABLE_CHOCH_SWING: bool = Field(default=True, description="Detect smc_choch_swing_buy/sell (same, on swing structure)")
    SMC_ENABLE_CHOCH_FVG: bool = Field(default=True, description="Detect smc_choch_fvg_reject_buy/sell (CHoCH, then a rejection from the FVG created in the displacement leg). A separate stage from the CHoCH event alert")
    SMC_ENABLE_CHOCH_IMMEDIATE: bool = Field(default=True, description="Detect smc_choch_immediate_reversal_buy/sell (the CHoCH break candle itself closes with a qualifying rejection)")
    SMC_DELIVER_OB: bool = Field(default=False, description="Send smc_ob_reversal_* to Telegram. False = shadow only")
    SMC_DELIVER_EQ: bool = Field(default=False, description="Send smc_eq_cross_* to Telegram. False = shadow only")
    SMC_DELIVER_CHOCH_INTERNAL: bool = Field(default=False, description="Send smc_choch_internal_* to Telegram. False = shadow only")
    SMC_DELIVER_CHOCH_SWING: bool = Field(default=False, description="Send smc_choch_swing_* to Telegram. False = shadow only")
    SMC_DELIVER_CHOCH_FVG: bool = Field(default=False, description="Send smc_choch_fvg_reject_* to Telegram. False = shadow only")
    SMC_DELIVER_CHOCH_IMMEDIATE: bool = Field(default=False, description="Send smc_choch_immediate_reversal_* to Telegram. False = shadow only")
    SMC_MIN_REJECT_WICK_PCT: float = Field(default=0.15, ge=0.0, le=1.0, description="Candle quality: rejection wick (lower for BUY, upper for SELL) as a share of the candle range needed for Moderate. Starting hypothesis, not an optimised value")
    SMC_MIN_BODY_PCT: float = Field(default=0.20, ge=0.0, le=1.0, description="Candle quality: minimum body as a share of the range for any tier (an engulfing candle is exempt)")
    SMC_MAX_OPPOSITE_WICK_PCT: float = Field(default=0.55, ge=0.0, le=1.0, description="Candle quality: the wick on the far side of the close may not exceed this share of the range")
    SMC_STRONG_BODY_PCT: float = Field(default=0.50, ge=0.0, le=1.0, description="Candle quality: body share needed for Strong (with SMC_STRONG_CLOSE_LOC and a rejection wick or pattern)")
    SMC_STRONG_CLOSE_LOC: float = Field(default=0.70, ge=0.0, le=1.0, description="Candle quality: close location (0 = worst end of the range, 1 = best end) needed for Strong")
    SMC_MIN_BODY_ATR: float = Field(default=0.50, ge=0.0, le=5.0, description="Candle quality: body / ATR needed for Moderate. A body of 1.0 x ATR qualifies as Strong even with small wicks")
    SMC_ATR_LEN: int = Field(default=14, ge=2, le=100, description="ATR length used for candle body size, FVG size and displacement")
    SMC_OB_MIN_QUALITY: Literal['basic', 'moderate', 'strong'] = Field(default='basic', description="Minimum candle quality for smc_ob_reversal_* (the tier is labelled on the alert)")
    SMC_EQ_MIN_QUALITY: Literal['basic', 'moderate', 'strong'] = Field(default='basic', description="Minimum candle quality for smc_eq_cross_*")
    SMC_CHOCH_FVG_MIN_QUALITY: Literal['basic', 'moderate', 'strong'] = Field(default='moderate', description="Minimum candle quality for the FVG rejection candle of smc_choch_fvg_reject_*")
    SMC_CHOCH_IMMEDIATE_MIN_QUALITY: Literal['basic', 'moderate', 'strong'] = Field(default='moderate', description="Minimum candle quality of the break candle for smc_choch_immediate_reversal_*")
    SMC_OB_TOUCH_WINDOW: int = Field(default=8, ge=0, le=30, description="Candles after the first touch of an order block in which a qualifying rejection candle may still fire. Independent of the legacy OB_CONFIRM_LOOKAHEAD_CANDLES")
    SMC_OB_MAX_AGE: int = Field(default=200, ge=10, le=1000, description="An order block stops being eligible this many candles after the candle that created it (its structure break)")
    SMC_OB_MAX_DISTANCE_ATR: float = Field(default=1.0, ge=0.0, le=10.0, description="The rejection candle's low (high for SELL) may be at most this many ATR from the zone, so a candle that already left the zone does not count as a rejection of it")
    SMC_OB_SUBSEQUENT_DELIVER: bool = Field(default=False, description="Also send second and later touches of the same order block. False = they are labelled 'Subsequent' and shadow-recorded only")
    SMC_EQ_RANGE_MODE: Literal['swing', 'rolling'] = Field(default='swing', description="swing = the live LuxAlgo trailing equilibrium, avg(trailing top, trailing bottom) (what calculate_smc_equilibrium returns today); rolling = midpoint of the last SMC_EQ_ROLLING_LOOKBACK candles' range")
    SMC_EQ_ROLLING_LOOKBACK: int = Field(default=50, ge=10, le=500, description="Lookback of the rolling equilibrium (SMC_EQ_RANGE_MODE=rolling)")
    SMC_EQ_MIN_SEPARATION_PCT: float = Field(default=0.0, ge=0.0, le=5.0, description="Minimum distance of the crossing close from the equilibrium, in percent of the equilibrium. 0 = any close beyond it")
    SMC_INTERNAL_PIVOT_LEN: int = Field(default=5, ge=2, le=20, description="Pivot length of the internal structure (early CHoCH)")
    SMC_SWING_PIVOT_LEN: int = Field(default=50, ge=10, le=200, description="Pivot length of the swing structure and of the order-block detection")
    SMC_INTERNAL_CONFLUENCE_FILTER: bool = Field(default=False, description="Pine 'Confluence Filter' for internal breaks. Off by default: the SMC engine does not require candle-shape confluence")
    SMC_DISPLACEMENT_ATR: float = Field(default=0.8, ge=0.0, le=5.0, description="A CHoCH break candle whose body is at least this many ATR is tagged 'displacement', else 'weak break' (a tag, never a gate)")
    SMC_FVG_MIN_ATR: float = Field(default=0.25, ge=0.0, le=3.0, description="Smallest FVG (gap size in ATR) that can be associated with a CHoCH; filters micro-gaps")
    SMC_FVG_ASSOC_WINDOW: int = Field(default=3, ge=0, le=10, description="The FVG must complete on the CHoCH candle or at most this many candles after it")
    SMC_CHOCH_FVG_MAX_AGE: int = Field(default=8, ge=2, le=40, description="Candles after the CHoCH within which the FVG rejection may still fire. Independent of the legacy CHOCH_PERSISTENCE_CANDLES")
    SMC_FVG_INVALIDATE_ON: Literal['far_edge', 'ce'] = Field(default='far_edge', description="The CHoCH + FVG setup is cancelled by a close beyond the FVG far edge (default) or beyond its consequent encroachment (50% midpoint). A close beyond the broken structural level always cancels it")
    SMC_HISTORY_BARS: int = Field(default=1000, ge=200, le=1500, description="Most recent contiguous 15m candles fed to the structure and order-block engines. A timestamp gap shortens the window to the candles after the gap")
    SMC_MIN_HISTORY_BARS: int = Field(default=150, ge=60, le=1000, description="A pair is skipped (and counted) when fewer contiguous candles than this are available")
    SMC_BACKFILL_CANDLES: int = Field(default=1, ge=0, le=4, description="Candles of catch-up after a missed run: events confirmed this many candles ago are evaluated once and flagged late. Identity claims make Cloudflare retries idempotent")
    SMC_EVENT_TTL_HOURS: int = Field(default=24, ge=1, le=168, description="How long a delivered or shadow-recorded event identity is remembered, so a replayed sequence never alerts twice")
    SMC_MAX_PER_PAIR: int = Field(default=3, ge=1, le=15, description="Most SMC Telegram alerts per pair per run (inside the global MAX_ALERTS_PER_PAIR)")
    SMC_MAX_PER_RUN: int = Field(default=10, ge=1, le=50, description="Most SMC Telegram alerts per run. The legacy alerts sent in the same run also count against MAX_ALERTS_PER_RUN, so SMC never exceeds the global cap. Priority: actionable, then event, then informational")
    SMC_SHADOW_FAMILY_OPEN_CAP: bool = Field(default=True, description="At most one open shadow row per pair, alert key and direction: a second event of the same family while the first is still inside the outcome horizon is logged as a candidate row, not graded again. SMC rows never use the legacy one-open-shadow-per-pair slot")
    SMC_FAMILY_OPEN_LOG_ALL: bool = Field(default=False, description="False = of the cap-blocked repeats (smc_family_open) log ONE candidate row per pair and alert key per outcome horizon and only count the rest. True = log every one (the old behaviour). The repeats grade like the first open shadow row (same setup seen again), so the extra rows add Redis commands and archive size but little information")
    SMC_SUPERSEDE_LEGACY_KEYS: List[str] = Field(default_factory=list, description="Legacy alert keys retired in favour of the SMC engine, e.g. [\"ob_reversal_buy\", \"ob_reversal_sell\"]. Empty (default) = every legacy alert behaves exactly as before. A listed key is merged into the run's disabled-key set: it is skipped for delivery but still tracked as shadow, like a Brain-disabled key. Only retire a key after its SMC family is delivering live and has resolved shadow outcomes")
    # ── SMC HTF context (metadata only: describes the market a signal occurred in, never gates, delays or removes a signal) ──
    SMC_CTX_ENABLED: bool = Field(default=True, description="Attach the higher-timeframe context (4H Gaussian price-vs-line, 15m EMA200, 4H/1H structure, 1H ADX, ATR-normalised measures, RVOL) to every SMC signal. Metadata only: a missing or invalid input becomes UNKNOWN and never blocks, delays or changes an SMC signal. False = no context is computed")
    SMC_CTX_TELEGRAM: bool = Field(default=True, description="Show the context lines (HTF / Structure / ADX / ATR / RVOL) under each delivered SMC alert. Informational only; never changes whether an alert is sent")
    SMC_CTX_4H_BARS: int = Field(default=90, ge=40, le=93, description="Completed 4H bars fed to the Gaussian and 4H structure. A fixed count keeps the 4H values identical on every run until the next 4H candle closes (about 93 complete 4H bars fit in FETCH_LIMIT_15M)")
    SMC_CTX_4H_MIN_BARS: int = Field(default=70, ge=30, le=93, description="Fewer completed 4H bars than this = 4H Gaussian UNKNOWN. Measured on synthetic data: price-vs-line matched the full-history answer in 668 of 670 samples at 70 bars")
    SMC_CTX_1H_BARS: int = Field(default=300, ge=60, le=375, description="Completed 1H bars used for 1H structure and ADX")
    SMC_CTX_1H_MIN_BARS: int = Field(default=60, ge=30, le=375, description="Fewer completed 1H bars than this = 1H ADX / structure UNKNOWN")
    SMC_CTX_4H_STRUCT_LEN: int = Field(default=5, ge=2, le=20, description="Swing pivot length of the 4H structure (the 4H window is short, so this is far below the 50 of the 15m swing structure)")
    SMC_CTX_1H_STRUCT_LEN: int = Field(default=10, ge=2, le=30, description="Swing pivot length of the 1H structure")
    SMC_CTX_INTERNAL_LEN: int = Field(default=3, ge=2, le=10, description="Internal pivot length used by the 1H and 4H structure (a disagreement with the swing trend is labelled TRANSITIONING)")
    SMC_CTX_TRANSITION_BARS: int = Field(default=6, ge=1, le=30, description="A swing CHoCH this recent (in 1H / 4H bars) labels the structure TRANSITIONING instead of BULLISH / BEARISH")
    SMC_CTX_ADX_LEN: int = Field(default=14, ge=5, le=50, description="ADX length on completed 1H bars. Strength only: ADX never supplies a direction")
    SMC_CTX_ADX_WEAK_MAX: float = Field(default=18.0, ge=5.0, le=40.0, description="ADX below this = WEAK/RANGING (initial research band, not a threshold)")
    SMC_CTX_ADX_STRONG_MIN: float = Field(default=25.0, ge=10.0, le=60.0, description="ADX above this = STRONG trend; between the two = DEVELOPING (initial research band)")
    SMC_CTX_EMA_LEN: int = Field(default=200, ge=20, le=500, description="EMA length on 15m closes for the intermediate-trend reference")
    SMC_CTX_EMA_MIN_BARS: int = Field(default=400, ge=100, le=1400, description="Fewer closed 15m candles than this = EMA200 UNKNOWN (the seed weight is below 2 % at 400 bars)")
    SMC_CTX_ATR_STRONG: float = Field(default=1.0, ge=0.1, le=5.0, description="ATR-normalised measure (displacement for CHoCH, rejection wick for OB, candle body for EQ) at or above this = STRONG. A label, never a gate")
    SMC_CTX_ATR_WEAK: float = Field(default=0.5, ge=0.0, le=5.0, description="Below this = WEAK; between WEAK and STRONG = NORMAL")
    SMC_CTX_VOL_HIGH_PCTL: float = Field(default=0.80, ge=0.5, le=0.99, description="ATR% at or above this percentile of the pair's own last 200 candles = HIGH volatility regime")
    SMC_CTX_VOL_LOW_PCTL: float = Field(default=0.20, ge=0.01, le=0.5, description="ATR% at or below this percentile = LOW volatility regime")
    SMC_CTX_RVOL_LOOKBACK: int = Field(default=20, ge=5, le=100, description="Previous closed 15m candles in the recent-volume baseline")
    SMC_CTX_RVOL_TOD_DAYS: int = Field(default=14, ge=0, le=15, description="Previous days whose same 15m time-of-day volume forms the time-of-day baseline (0 = recent baseline only)")
    SMC_CTX_RVOL_TOD_MIN_SAMPLES: int = Field(default=5, ge=2, le=15, description="Fewer same-slot samples than this = the time-of-day baseline is not used")
    SMC_CTX_RVOL_LOW: float = Field(default=0.7, ge=0.1, le=1.0, description="RVOL below this = LOW")
    SMC_CTX_RVOL_ELEVATED: float = Field(default=1.5, ge=1.0, le=5.0, description="RVOL at or above this = ELEVATED (below = NORMAL)")
    SMC_CTX_RVOL_HIGH: float = Field(default=2.5, ge=1.0, le=10.0, description="RVOL at or above this = HIGH")
    SMC_CTX_4H_ANCHOR_SEC: int = Field(default=0, ge=0, le=14399, description="Seconds after 00:00 UTC at which the 4H grid starts. 0 = candles open 00/04/08/12/16/20 UTC. Verify against the exchange's 4H candles before trusting the 4H values")
    SMC_CTX_1H_ANCHOR_SEC: int = Field(default=0, ge=0, le=3599, description="Seconds after the top of the hour at which the 1H grid starts (0 for exchange-aligned hours)")
    EMA21_RETEST_ENABLED: bool = Field(default=False, description="Master switch for the independent 21 EMA breakout-retest alert (ema21_retest_buy / ema21_retest_sell, 15m). It never changes a legacy alert; False = this line is off. Shadow-first: nothing is sent to Telegram until EMA21_RETEST_DELIVER is turned on")
    EMA21_RETEST_BUY_ENABLED: bool = Field(default=True, description="Detect the BUY side of every enabled retest line (green crossover above the line, red retest that closes above it, then a qualifying green breakout of the retest high)")
    EMA21_RETEST_SELL_ENABLED: bool = Field(default=True, description="Detect the SELL side of every enabled retest line (red crossunder, green retest that closes below the line, then a qualifying red breakdown of the retest low)")
    EMA21_RETEST_DELIVER: bool = Field(default=False, description="Send ema21_retest_* to Telegram. False = shadow only (every signal is still recorded and graded like a delivered one)")
    EMA21_RETEST_PERIOD: int = Field(default=21, ge=5, le=100, description="EMA length (Pine ta.ema(close, n) on closed 15m candles)")
    EMA21_RETEST_WINDOW_CANDLES: int = Field(default=2, ge=1, le=4, description="Closed candles after the crossover in which the retest must appear: ANY red candle (green for SELL) that closes on the right side of the line, whatever its size, wick or pattern. The first one is used. Capped at EMA21_RETEST_MAX_CANDLES - 2")
    EMA21_RETEST_MAX_CANDLES: int = Field(default=5, ge=4, le=12, description="Horizon of a setup, COUNTING THE CROSSOVER CANDLE AS CANDLE 1: the qualifying breakout candle must be no later than the 5th candle (default). No qualifying breakout by then expires the setup. Replaces EMA21_RETEST_EXPIRY_CANDLES")
    EMA21_RETEST_HISTORY_BARS: int = Field(default=300, ge=100, le=1000, description="Most recent contiguous 15m candles used to seed the lines (a timestamp gap or a corrupt candle shortens the window to the candles after it)")
    EMA21_RETEST_MIN_HISTORY_BARS: int = Field(default=100, ge=50, le=500, description="A pair is skipped (and counted) when fewer clean contiguous candles than this are available")
    EMA21_RETEST_EVENT_TTL_HOURS: int = Field(default=24, ge=1, le=168, description="How long a setup identity (pair, key, retest candle) is remembered, so a replayed run never alerts or records twice")
    EMA21_RETEST_MAX_PER_RUN: int = Field(default=5, ge=1, le=20, description="Most retest Telegram alerts per run, all lines together (inside the global MAX_ALERTS_PER_RUN). Irrelevant while delivery is off")
    VWAP_RETEST_ENABLED: bool = Field(default=False, description="Same crossover -> retest -> breakout alert, with the daily-anchored VWAP (15m candles) as the line: vwap_retest_buy / vwap_retest_sell. Uses every EMA21_RETEST_* setting except the period; delivery follows LINE_RETEST_DELIVER")
    DYNAMIC_FLOW_RETEST_ENABLED: bool = Field(default=False, description="Same alert with the Dynamic Flow Ribbon line (15m candles): flow_retest_buy / flow_retest_sell. The crossover candle must also have the ribbon in the matching colour (green for BUY, red for SELL), as the Dynamic Flow cross alert requires. Delivery follows LINE_RETEST_DELIVER")
    CIRRUS_RETEST_ENABLED: bool = Field(default=False, description="Same alert with the Cirrus Cloud: BUY crosses the TOP Cirrus line while the cloud is green, SELL crosses the BOTTOM line while it is red: cirrus_retest_buy / cirrus_retest_sell. The Cirrus follows CIRRUS_CROSS_TF (5m = read at the 5m bar that closes with each 15m candle); the candles analysed are always 15m. Delivery follows LINE_RETEST_DELIVER")
    LINE_RETEST_DELIVER: bool = Field(default=False, description="Send vwap_retest_*, flow_retest_* and cirrus_retest_* to Telegram. False = shadow only. The EMA21 line has its own switch, EMA21_RETEST_DELIVER")
    SMC_ENABLE_SWEEP: bool = Field(default=True, description="Detect smc_liq_sweep_buy/sell (a confirmed pivot low/high taken by the wick and reclaimed by the close of the same candle, with a qualifying rejection)")
    SMC_ENABLE_REVERSAL: bool = Field(default=True, description="Detect smc_reversal_candle_buy/sell (a qualifying named-pattern candle after an opposing move, no structure or zone required)")
    SMC_ENABLE_DIV_RSI: bool = Field(default=True, description="Detect smc_div_rsi_bull/bear (early RSI divergence on the latest confirmed pivot pair; information only)")
    SMC_ENABLE_DIV_RSI_STRONG: bool = Field(default=True, description="Detect smc_div_rsi_strong_bull/bear (RSI divergence followed by a qualifying confirmation candle)")
    SMC_ENABLE_FVG_CREATE: bool = Field(default=True, description="Detect smc_fvg_create_bull/bear (a new fair value gap; information only)")
    SMC_ENABLE_FVG_REJECT: bool = Field(default=True, description="Detect smc_fvg_reject_bull/bear (first retest of a standalone FVG closed with a qualifying rejection)")
    SMC_ENABLE_BOS: bool = Field(default=True, description="Detect smc_bos_buy/sell (continuation break of structure; information only)")
    SMC_ENABLE_BREAKER: bool = Field(default=True, description="Detect smc_breaker_retest_buy/sell (retest of an order block that failed by displacement after a liquidity sweep, polarity flipped)")
    SMC_ENABLE_MITIGATION: bool = Field(default=True, description="Detect smc_mitigation_retest_buy/sell (retest of an order block that failed without a prior liquidity sweep, polarity flipped)")
    SMC_ENABLE_POI_TAP: bool = Field(default=False, description="Record smc_poi_tap_buy/sell (price first enters an order-block zone: an early-warning event, shadow only, never delivered)")
    SMC_ENABLE_SMT: bool = Field(default=False, description="Record smc_smt_div_bull/bear (two correlated pairs, SMC_SMT_PAIRS, make a different swing extreme; shadow only, never delivered)")
    SMC_DELIVER_SWEEP: bool = Field(default=False, description="Send smc_liq_sweep_* to Telegram. False = shadow only")
    SMC_DELIVER_REVERSAL: bool = Field(default=False, description="Send smc_reversal_candle_* to Telegram. False = shadow only")
    SMC_DELIVER_DIV_RSI: bool = Field(default=False, description="Send smc_div_rsi_* (early divergence) to Telegram. False = shadow only")
    SMC_DELIVER_DIV_RSI_STRONG: bool = Field(default=False, description="Send smc_div_rsi_strong_* to Telegram. False = shadow only")
    SMC_DELIVER_FVG_CREATE: bool = Field(default=False, description="Send smc_fvg_create_* to Telegram. False = shadow only")
    SMC_DELIVER_FVG_REJECT: bool = Field(default=False, description="Send smc_fvg_reject_* to Telegram. False = shadow only")
    SMC_DELIVER_BOS: bool = Field(default=False, description="Send smc_bos_* to Telegram. False = shadow only")
    SMC_DELIVER_BREAKER: bool = Field(default=False, description="Send smc_breaker_retest_* to Telegram. False = shadow only")
    SMC_DELIVER_MITIGATION: bool = Field(default=False, description="Send smc_mitigation_retest_* to Telegram. False = shadow only")
    SMC_SWEEP_MIN_QUALITY: Literal['basic', 'moderate', 'strong'] = Field(default='moderate', description="Minimum candle quality for the sweep candle of smc_liq_sweep_*")
    SMC_REVERSAL_MIN_QUALITY: Literal['basic', 'moderate', 'strong'] = Field(default='moderate', description="Minimum candle quality for the candle of smc_reversal_candle_*")
    SMC_DIV_CONFIRM_MIN_QUALITY: Literal['basic', 'moderate', 'strong'] = Field(default='moderate', description="Minimum candle quality for the confirmation candle of smc_div_rsi_strong_*")
    SMC_FVG_REJECT_MIN_QUALITY: Literal['basic', 'moderate', 'strong'] = Field(default='moderate', description="Minimum candle quality for the rejection candle of smc_fvg_reject_*")
    SMC_BREAKER_MIN_QUALITY: Literal['basic', 'moderate', 'strong'] = Field(default='moderate', description="Minimum candle quality for the retest rejection candle of smc_breaker_retest_*")
    SMC_MITIGATION_MIN_QUALITY: Literal['basic', 'moderate', 'strong'] = Field(default='moderate', description="Minimum candle quality for the retest rejection candle of smc_mitigation_retest_*")
    SMC_EQ_LEVEL_TOL_ATR: float = Field(default=0.05, ge=0.0, le=1.0, description="Two liquidity levels within this many ATR count as equal highs / lows (a tag on the sweep, never a gate)")
    SMC_SWEEP_PIVOT_LEN: int = Field(default=5, ge=2, le=20, description="Pivot length of the liquidity levels a sweep can take (a pivot is only used from the candle after its confirmation)")
    SMC_SWEEP_LOOKBACK: int = Field(default=60, ge=10, le=300, description="A pivot level older than this many candles is no longer treated as resting liquidity")
    SMC_REVERSAL_PRIOR_BARS: int = Field(default=3, ge=1, le=20, description="Candles before a standalone reversal candle that must contain the opposing move")
    SMC_REVERSAL_PRIOR_MOVE_ATR: float = Field(default=1.0, ge=0.0, le=10.0, description="Opposing move (in ATR) required over those candles before a standalone reversal candle counts. A definition choice, not an optimised value")
    SMC_DIV_RSI_LEN: int = Field(default=14, ge=2, le=100, description="RSI length used by the divergence families (independent of the bot's other RSI settings)")
    SMC_DIV_PIVOT_LEN: int = Field(default=4, ge=2, le=15, description="Pivot length on price and RSI for divergence")
    SMC_DIV_MIN_SEP: int = Field(default=5, ge=2, le=50, description="Fewest candles between the two pivots of a divergence")
    SMC_DIV_MAX_SEP: int = Field(default=60, ge=10, le=300, description="Most candles between the two pivots of a divergence")
    SMC_DIV_CONFIRM_WINDOW: int = Field(default=5, ge=1, le=20, description="Candles after the second pivot's confirmation in which a confirmation candle may still fire")
    SMC_DIV_MIN_RSI_DIFF: float = Field(default=1.0, ge=0.0, le=30.0, description="Smallest RSI difference between the two pivots for a divergence")
    SMC_FVG_TTL_BARS: int = Field(default=50, ge=5, le=300, description="A standalone FVG stops being eligible for a rejection this many candles after it formed")
    SMC_FVG_TOUCH_WINDOW: int = Field(default=8, ge=0, le=30, description="Candles after the first retest of an FVG in which a qualifying rejection candle may still fire")
    SMC_BREAKER_MAX_AGE: int = Field(default=50, ge=5, le=300, description="A failed order block is retestable for this many candles after its failure")
    SMC_BREAKER_SWEEP_WINDOW: int = Field(default=30, ge=1, le=200, description="A liquidity sweep within this many candles before the failure makes the failed block a breaker (otherwise a mitigation block)")
    SMC_ZONE_STRIDE: int = Field(default=8, ge=1, le=50, description="Candles between order-block snapshots used to find failed zones (smaller = more exact, slower)")
    SMC_SMT_PAIRS: List[str] = Field(default_factory=lambda: ["BTCUSD", "ETHUSD"], description="The two correlated pairs compared by smc_smt_div_*. Needs data for both pairs and the same last closed candle, otherwise the step is skipped and counted")
    SMC_SMT_PIVOT_LEN: int = Field(default=4, ge=2, le=15, description="Pivot length of the swing extremes compared for SMT divergence")
    EXHAUSTION_MODE: str = Field(default="shadow", pattern="^(off|shadow|live)$", description="Late-trend exhaustion filter for the host alerts (same list as the pullback layer). off = not computed; shadow = score computed, stored with every Recorded/Shadowed trade and shown on the alert, nothing blocked; live = a host alert whose exhaustion score reaches EXHAUSTION_VETO_SCORE (in at least EXHAUSTION_MIN_CATEGORIES categories) is not sent and is shadow-tracked as 'exhaustion_veto'. Existing alert conditions are never changed. Keep shadow until the Brain's exhaustion study shows the veto catches early stops without losing winners")
    EXHAUSTION_SCOPE: str = Field(default="all", pattern="^(all|hosts)$", description="Which alerts the exhaustion filter covers. all = every alert (pivot, cross, reversal, trendline...), measured in the alert's own direction; hosts = only the pullback-layer host alerts")
    EXHAUSTION_EXCLUDE_KEYS: List[str] = Field(default_factory=list, description="Alert keys the exhaustion filter never touches, e.g. [\"tl_break_buy\"]. Empty = none excluded")
    EXHAUSTION_VETO_SCORE: int = Field(default=4, ge=1, le=6, description="Exhaustion score (0-6) at which a host alert is vetoed in live mode")
    EXHAUSTION_MIN_CATEGORIES: int = Field(default=2, ge=1, le=3, description="Independent categories (extension, momentum, failed continuation) that must each score at least 1 before a veto, so one noisy indicator can never block a trade alone")
    EXHAUSTION_SHOW_MIN_SCORE: int = Field(default=3, ge=0, le=6, description="Show a warning line on the Telegram alert when the exhaustion score is at least this. 0 = never show")
    EXHAUSTION_LOOKBACK_CANDLES: int = Field(default=96, ge=40, le=300, description="Closed 15m candles scanned for swing highs/lows, leg count and divergence")
    EXHAUSTION_RUN_BARS: int = Field(default=24, ge=8, le=96, description="Candles scanned back for the latest run extreme used by the extension and rejection tests")
    EXHAUSTION_BASELINE_EMA: int = Field(default=50, ge=10, le=200, description="EMA period of the trend baseline that extension is measured from")
    EXHAUSTION_EXT_ATR: float = Field(default=3.5, ge=1.0, le=15.0, description="Extension vote: run extreme is at least this many ATR_SHORT from the baseline EMA")
    EXHAUSTION_SWING_BARS: int = Field(default=2, ge=1, le=5, description="Bars on each side that confirm a swing high/low (a swing is only used after it is confirmed, so nothing repaints)")
    EXHAUSTION_MIN_LEGS: int = Field(default=4, ge=2, le=12, description="Maturity vote: this many consecutive higher swing highs (lower swing lows for SELL) ending at the latest confirmed swing")
    EXHAUSTION_DIV_MAX_AGE_BARS: int = Field(default=30, ge=6, le=96, description="Divergence only counts when the latest swing is at most this many candles old")
    EXHAUSTION_RSI_DIV_MIN: float = Field(default=1.0, ge=0.0, le=20.0, description="RSI must be lower at the latest swing than at the previous one by at least this many points to count as divergence")
    EXHAUSTION_MIN_ROOM_R: float = Field(default=0.75, ge=0.1, le=5.0, description="No-room vote: distance from entry close to the run extreme is less than this many stop distances (OUTCOME_MAE_LOSS_PCT)")
    EXHAUSTION_TOP_WICK_RATIO: float = Field(default=0.5, ge=0.2, le=0.95, description="Rejection vote: the run-extreme candle has an upper (BUY) / lower (SELL) wick of at least this share of its range, or broke the previous swing and closed back inside it")
    EXHAUSTION_VERDICT_MODE: str = Field(default="shadow", pattern="^(off|shadow|live)$", description="Feed the exhaustion score into the TAKE/WATCH/AVOID verdict. off = ignored; shadow = what it WOULD change is stored with the trade (advisor_seen.exhaustion_adj) but the verdict is untouched; live = restrict-only: lowers conviction and can turn TAKE into WATCH or AVOID, never raises. Needs EXHAUSTION_MODE shadow or live (the score must be computed)")
    EXHAUSTION_VERDICT_WATCH_SCORE: int = Field(default=3, ge=1, le=6, description="With at least EXHAUSTION_MIN_CATEGORIES categories scoring, this score turns a TAKE into WATCH (live verdict mode)")
    EXHAUSTION_VERDICT_AVOID_SCORE: int = Field(default=5, ge=1, le=6, description="With at least EXHAUSTION_MIN_CATEGORIES categories scoring, this score turns TAKE/WATCH into AVOID (live verdict mode). Must be >= the WATCH score")
    EXHAUSTION_VERDICT_PENALTY_PER_POINT: float = Field(default=5.0, ge=0.0, le=20.0, description="Conviction points removed for every exhaustion score point above 2 (live verdict mode). 0 = no conviction penalty")
    EXHAUSTION_TOP_MAX_AGE_BARS: int = Field(default=12, ge=1, le=96, description="Rejection vote only counts when the run-extreme candle is at most this many candles old (an older rejection is stale evidence)")
    EXHAUSTION_PROVISIONAL_MOMENTUM: bool = Field(default=False, description="Count the provisional momentum-fade vote (fresh run high, not yet confirmable as a swing, with PPO histogram and RSI already below their recent peak) inside the momentum category. Always measured and stored (exh_mom_fade) so the Brain can test it; only scored when True. The momentum category stays capped at 2 points")
    EXHAUSTION_MOM_FADE_BARS: int = Field(default=12, ge=4, le=48, description="Window before the fresh run high whose PPO-histogram and RSI peak the provisional fade vote compares against")
    EXHAUSTION_EARLY_STOP_BARS: int = Field(default=2, ge=1, le=6, description="A trade stopped within this many candles after fill counts as an early stop in the Brain's exhaustion study")
    DIV_VETO_MODE: str = Field(default="off", pattern="^(off|shadow|live)$", description="Divergence-led pullback veto. A with-trend alert is stopped while a CONFIRMED against-trend divergence (bearish at swing highs for a BUY, bullish at swing lows for a SELL; Smoothed RSI and/or PPO histogram) is still valid and no confirmed resumption has printed since. off = not computed; shadow = state stored with every Recorded/Shadowed trade and the rows the rule would have blocked are labelled, nothing blocked; live = blocked alerts are not sent and are shadow-tracked as 'divergence_pullback_veto'. Fails open (never blocks) when the data is missing")
    DIV_VETO_EXCLUDE_KEYS: List[str] = Field(default_factory=lambda: ["strong_reversal_buy", "strong_reversal_sell", "choch_buy", "choch_sell", "fib_reversal_buy", "fib_reversal_sell", "ob_reversal_buy", "ob_reversal_sell", "smc_ob_reversal_buy", "smc_ob_reversal_sell", "smc_choch_internal_buy", "smc_choch_internal_sell", "smc_choch_swing_buy", "smc_choch_swing_sell", "smc_choch_fvg_reject_buy", "smc_choch_fvg_reject_sell", "smc_choch_immediate_reversal_buy", "smc_choch_immediate_reversal_sell", "smc_liq_sweep_buy", "smc_liq_sweep_sell", "smc_reversal_candle_buy", "smc_reversal_candle_sell", "elliott_abc_buy", "elliott_abc_sell"], description="Alert keys the divergence veto never touches. Default = the reversal family, legacy and SMC / Elliott (they are the counter-trend entries the divergence itself argues for). Everything else is treated as with-trend continuation (crosses, retests, pivots, histogram, kijun/tenkan, VWAP, pullback triggers, Elliott wave 3 / wave 5, SMC BOS / breaker / mitigation / equilibrium cross). Empty list = veto every alert")
    DIV_VETO_TTL_BARS: int = Field(default=16, ge=4, le=96, description="A divergence stops vetoing once its second swing is more than this many closed 15m candles old (16 = 4 hours)")
    DIV_VETO_MIN_VOTES: int = Field(default=1, ge=1, le=2, description="Oscillators that must diverge at the two swings: 1 = PPO histogram or Smoothed RSI, 2 = both (stricter)")
    DIV_VETO_REQUIRE_STRUCTURE: bool = Field(default=False, description="When true a divergence only vetoes after a candle has CLOSED through the neckline (the lowest low between the two swing highs; highest high for a SELL), i.e. divergence plus a micro structure break, not divergence alone")
    DIV_VETO_INVALIDATE_ATR: float = Field(default=0.0, ge=0.0, le=3.0, description="The divergence is invalidated by a close beyond its swing extreme plus this many ATR_SHORT (0 = any close beyond it)")
    DIV_VETO_SHOW_MIN_VOTES: int = Field(default=1, ge=1, le=2, description="Show the divergence line on a delivered alert when the state is active/pending with at least this many diverging oscillators")
    DIV_REVERSAL_MODE: str = Field(default="off", pattern="^(off|shadow|live)$", description="Divergence support for REVERSAL alerts. A BUY reversal is supported by a confirmed bullish divergence at swing lows (price equal/lower low while the PPO(7,16,5) histogram and/or the Smoothed RSI(14,9,5) makes a higher low) that is still valid; a SELL reversal by the bearish mirror. off = not used; shadow = stored on every reversal row (rdiv_*) and shown on delivered alerts, nothing blocked; live = a reversal alert without that support is not sent and is shadow-tracked as reversal_no_divergence")
    DIV_REVERSAL_KEYS: List[str] = Field(default_factory=lambda: ["strong_reversal_buy", "strong_reversal_sell", "choch_buy", "choch_sell", "fib_reversal_buy", "fib_reversal_sell", "ob_reversal_buy", "ob_reversal_sell", "smc_ob_reversal_buy", "smc_ob_reversal_sell", "smc_choch_internal_buy", "smc_choch_internal_sell", "smc_choch_swing_buy", "smc_choch_swing_sell", "smc_choch_fvg_reject_buy", "smc_choch_fvg_reject_sell", "smc_choch_immediate_reversal_buy", "smc_choch_immediate_reversal_sell", "smc_liq_sweep_buy", "smc_liq_sweep_sell", "smc_reversal_candle_buy", "smc_reversal_candle_sell", "elliott_abc_buy", "elliott_abc_sell"], description="Reversal alert keys that DIV_REVERSAL_MODE applies to (legacy, SMC and Elliott ABC)")
    DIV_REVERSAL_MAX_AGE_BARS: int = Field(default=8, ge=2, le=48, description="The second swing of the supporting divergence must be at most this many closed 15m candles old when the reversal alert fires (8 = 2 hours)")
    DIV_REVERSAL_MIN_VOTES: int = Field(default=1, ge=1, le=3, description="Votes needed for a reversal to count as supported by a regular divergence: PPO histogram diverges, Smoothed RSI diverges and (DIV_USE_MOMENTUM) the 15m Momentum Oscillator diverges. 1 = any one; 2 = any two; 3 = all three. The divergence itself is still found by PPO / RSI only (DIV_VETO_MIN_VOTES), so the veto and the warnings never change. Without DIV_USE_MOMENTUM the most that can be met is 2")
    DIV_USE_MOMENTUM: bool = Field(default=False, description="True = the 15m Momentum Oscillator (AlgoAlpha vf) is counted as a third vote for a regular divergence (second swing high lower than the first for a bearish divergence, higher low for a bullish one). It is counted by DIV_REVERSAL_MIN_VOTES and DIV_VETO_SHOW_MIN_VOTES and shown in the message line, but it never makes a divergence on its own and never changes whether the divergence veto fires")
    DIV_WARN_ON_REVERSALS: bool = Field(default=True, description="Put the divergence warning line on REVERSAL alerts (DIV_REVERSAL_KEYS) too when a confirmed divergence still argues against them (a bearish divergence while a BUY reversal fires, a bullish one while a SELL reversal fires). Display only: it needs DIV_VETO_MODE shadow or live (the divergence state is not computed when it is off) and blocks nothing")
    ALERT_DIV_REVERSAL_ENABLED: bool = Field(default=True, description="False = a reversal alert (DIV_REVERSAL_KEYS) that carries the divergence warning is NOT sent. It is shadow-tracked as divergence_reversal_off, every other condition having passed, so its result can still be measured. Needs DIV_VETO_MODE shadow or live. True = no change")
    ALERT_DIV_PULLBACK_TRIGGER_ENABLED: bool = Field(default=True, description="False = a pullback trigger heads-up, a pullback WATCH and a pullback_confirm alert that carry the divergence warning are NOT sent. The alert is shadow-tracked as divergence_trigger_off (the heads-up messages are logged as candidate events with that reason), every other condition having passed. Needs DIV_VETO_MODE shadow or live. True = no change")
    HIDDEN_DIV_MODE: str = Field(default="off", pattern="^(off|shadow|live)$", description="Hidden (continuation) divergence on the 15m chart, the mirror of the regular divergence warning. BUY: two CONFIRMED swing lows where price makes a HIGHER low while the PPO(7,16,5) histogram and/or the Smoothed RSI(14,9,5) makes a LOWER low, inside a rising structure (the last two confirmed swing highs also rising), not yet broken by a close below the second low. SELL is the mirror. off = not computed; shadow = state stored with every Recorded / Shadowed row (hid_* fields) so the lift of alerts with vs without it can be measured, nothing shown; live = additionally a line on the alert. Display and statistics only: it never blocks, vetoes or changes an alert, a gate, a threshold, a trade record or the one-trade rule. Never shown on the pullback / reversal heads-up messages (their swing is not confirmed yet). Fails open")
    HIDDEN_DIV_TTL_BARS: int = Field(default=16, ge=4, le=96, description="A hidden divergence stops counting once its second swing is more than this many closed 15m candles old (16 = 4 hours)")
    HIDDEN_DIV_MIN_VOTES: int = Field(default=1, ge=1, le=4, description="Votes needed at the two swings: PPO histogram makes a lower low, Smoothed RSI makes a lower low, (HIDDEN_DIV_USE_MOMENTUM) the 15m Momentum Oscillator makes a lower low and, only when HIDDEN_DIV_USE_VOLUME is true, the pullback has weaker relative volume than the impulse before it. At least one oscillator (PPO, RSI or momentum) must always be among the votes. 1 = any oscillator; 2 = any two; 3 = any three; 4 = all four. The most that can be met is the number of votes switched on")
    HIDDEN_DIV_USE_MOMENTUM: bool = Field(default=False, description="True = the 15m Momentum Oscillator (AlgoAlpha vf, MOMENTUM_OSCILLATOR_LENGTH) counts as an extra oscillator vote for a hidden divergence: it is lower at the second swing low than at the first (higher at the second swing high for a SELL). It can make a hidden divergence together with another vote but its own vote is only an oscillator vote, never volume. False = as before")
    HIDDEN_DIV_USE_VOLUME: bool = Field(default=False, description="False = the volume read is only RECORDED (hid_vol_div / hid_vol_ratio on every row, so it can be judged on outcomes) and never counts. True = it counts as a third vote. Volume alone never makes a hidden divergence")
    HIDDEN_DIV_VOL_RATIO: float = Field(default=0.9, gt=0.0, le=1.5, description="Volume read: between the two swings the move away from the first swing is the impulse and the move into the second swing is the pullback. Each candle's volume is divided by the median of the HIDDEN_DIV_VOL_BASELINE_BARS candles before it; the read is positive when the pullback's average relative volume is at most this fraction of the impulse's. 0.9 = at least 10% weaker; 1.0 = any decrease")
    HIDDEN_DIV_VOL_BASELINE_BARS: int = Field(default=96, ge=24, le=480, description="Candles before each candle whose median volume is the baseline for relative volume (96 = 24 hours of 15m candles). Also used for the recorded volume fields of regular divergence")
    HIDDEN_DIV_REQUIRE_TREND: bool = Field(default=True, description="True = the last two confirmed swing highs (lows for a SELL) must also be rising (falling), so the pattern sits inside a trend and is not a random wiggle. False = the two swing lows alone")
    HIDDEN_DIV_MIN_SEP_BARS: int = Field(default=4, ge=2, le=30, description="The two swings must be at least this many candles apart")
    HIDDEN_DIV_MAX_SEP_BARS: int = Field(default=60, ge=10, le=200, description="... and at most this many candles apart")
    ENABLE_HIDDEN_DIV_ALERT: bool = Field(default=False, description="Hidden-divergence continuation flow: a WATCH heads-up (hidden divergence confirmed), a TRIGGER heads-up (a green / red turn candle off the second swing) and the real alert hidden_div_buy / hidden_div_sell (the trigger candle's high / low broken within HIDDEN_DIV_CONFIRM_BARS candles, common-relaxed gate and wick-or-reversal test passed). The alert goes through the normal legacy pipeline: confluence, regular-divergence veto, cooldown, one trade per pair, Recorded / Shadowed rows. Needs HIDDEN_DIV_MODE shadow or live, because that is where the hidden divergence is computed")
    HIDDEN_DIV_DELIVER: bool = Field(default=False, description="False = the flow runs but nothing is sent: the heads-ups are logged as candidate events and the alert is shadow-tracked as hidden_div_shadow. True = Telegram delivery (heads-ups and the real alert). Only used when ENABLE_HIDDEN_DIV_ALERT is true")
    HIDDEN_DIV_SEND_WATCH: bool = Field(default=False, description="Send the WATCH heads-up as soon as a hidden divergence is confirmed (second swing at most HIDDEN_DIV_WATCH_MAX_AGE_BARS candles old), BEFORE any reversal candle and without the pullback-depth test. Leave False if you only want the TRIGGER heads-up (a reversal candle after a considerable pullback). One per pair, side and second swing. Needs HIDDEN_DIV_DELIVER")
    HIDDEN_DIV_SEND_TRIGGER: bool = Field(default=True, description="Send the TRIGGER heads-up when the closed candle is the trigger candle (green for BUY closing above the previous red candle's high, or a strong bullish reversal candle; SELL mirrors it) inside an active hidden divergence. Needs HIDDEN_DIV_DELIVER")
    HIDDEN_DIV_WATCH_MAX_AGE_BARS: int = Field(default=3, ge=2, le=16, description="A WATCH is only offered while the second swing is at most this many closed 15m candles old (a swing is confirmed after EXHAUSTION_SWING_BARS candles, so 2 is the earliest)")
    HIDDEN_DIV_TRIGGER_MAX_AGE_BARS: int = Field(default=2, ge=2, le=16, description="The trigger candle must close at most this many candles after the second swing (a later turn is a different move, and by then the move is usually over). A swing is confirmed EXHAUSTION_SWING_BARS (2) candles after it forms, so 2 is the earliest possible: the heads-up comes on the candle that confirms the swing")
    HIDDEN_DIV_CONFIRM_BARS: int = Field(default=2, ge=1, le=4, description="The alert fires when one of the next N candles after the trigger candle breaks the trigger level (and is green for BUY / red for SELL)")
    HIDDEN_DIV_BREAK_BY: str = Field(default="close", pattern="^(close|high)$", description="close = the confirming candle must CLOSE beyond the trigger candle's high (low for SELL); high = its high / low beyond it is enough")
    HIDDEN_DIV_REQUIRE_PULLBACK: bool = Field(default=True, description="True = pullback-first: a hidden-divergence TRIGGER heads-up and its real alert need a CONSIDERABLE pullback into the second swing (the same deep-retracement test as the pullback trigger: HIDDEN_DIV_PB_MIN_RETRACE of the preceding leg and HIDDEN_DIV_PB_MIN_DEPTH_ATR ATRs deep), and the second swing must be the bottom of that pullback (top for a SELL). A swing is only confirmed EXHAUSTION_SWING_BARS candles after it forms, so the TRIGGER heads-up comes on the 2nd candle after the bottom at the earliest; a reversal candle on the very 1st candle after the bottom still counts as the trigger candle for the real alert. False = the older behaviour (any higher low / lower high with a divergence)")
    HIDDEN_DIV_PB_MIN_RETRACE: float = Field(default=0.382, ge=0.05, le=0.9, description="Pullback-first: minimum depth of the pullback as a fraction of the preceding trend leg (0.382 = first Fibonacci level, 0.5 = half, 0.618 = golden ratio). The maximum is PULLBACK_MAX_RETRACE")
    HIDDEN_DIV_PB_MIN_DEPTH_ATR: float = Field(default=1.5, ge=0.2, le=10.0, description="Pullback-first: minimum pullback depth in ATR_SHORT multiples, so a shallow wiggle is not a pullback")
    HIDDEN_DIV_PB_MAX_BARS_FROM_LOW: int = Field(default=4, ge=2, le=8, description="Pullback-first: the pullback bottom (the second swing) must be at most this many candles before the trigger candle. A swing is confirmed EXHAUSTION_SWING_BARS candles after it forms, so values below 2 can never fire; 4 allows the reversal candle to be the 2nd, 3rd or 4th candle after the bottom")
    EVAL_CONCURRENCY_LIMIT: int = Field(default=2, ge=1, le=30, description="Max pairs evaluated concurrently")
    MIN_RUN_TIMEOUT: int = Field(default=480, ge=300, le=1800)  # Min/max run timeout in seconds (5-30 min)
    MAX_ALERTS_PER_PAIR: int = Field(default=8, ge=5, le=15)  # Max alerts per pair per run    
    MAX_ALERTS_PER_RUN: int = Field(default=50, ge=10, le=200)  
    PIVOT_MAX_DISTANCE_PCT: float = Field(default=1.0)  # Max distance from pivot to trigger alert (1.5%)
    RVOL_THRESHOLD: float = Field(default=1.0, ge=0.5, le=2.0)  # Volatility expansion threshold (1.0=baseline, 1.5=50% expansion required) 
    ATR_ADAPTIVE_ENABLED: bool = Field(default=True)
    ATR_PCTL_LOOKBACK: int = Field(default=96, ge=20, le=500)
    ATR_PCTL_MIN_HISTORY: int = Field(default=50, ge=10, le=400)
    ADAPTIVE_MULT_CALM: float = Field(default=0.85, ge=0.1, le=2.0)
    ADAPTIVE_MULT_VOLATILE: float = Field(default=1.4, ge=0.5, le=3.0)
    ADX_DI_LENGTH: int = Field(default=14, ge=5, le=30)
    ADX_SMOOTHING_LENGTH: int = Field(default=14, ge=5, le=30)
    ADX_MIN_THRESHOLD: float = Field(default=18.0, ge=5.0, le=50.0, description="Static ADX threshold for the ADX gate (adx_ok), momentum vote #1 and the confluence 'adx' vote: ADX at or above this passes. Same value for every pair")
    ENABLE_ADX_STRENGTH_VOTE: bool = Field(default=False, description="Confluence vote: ADX in top ADX_STRENGTH_PCTL of its own history  a stricter secondary bar on top of the existing adx_ok gate, not a duplicate of it")
    ADX_STRENGTH_PCTL: float = Field(default=80.0, ge=1.0, le=99.0, description="Percentile threshold for the adx_strength confluence vote: ADX rank against the pair's own trailing history. Independent of the static ADX_MIN_THRESHOLD")
    ENABLE_ATR_PCTL_VOTE: bool = Field(default=False, description="Confluence vote: current volatility (ATR) in top ATR_PCTL_VOTE_MIN of its own history — a volatility-regime check, distinct from the existing rvol vote which checks short/long ATR expansion trend")
    ATR_PCTL_VOTE_MIN: float = Field(default=0.60, ge=0.0, le=1.0, description="Min ATR percentile rank (0-1) required for the atr_percentile confluence vote to pass")
    ENABLE_VOLUME_PCTL_VOTE: bool = Field(default=False, description="Confluence vote: current volume in top VOLUME_PCTL_VOTE_MIN of its own trailing history — more robust than the existing EMA-based volume_above_ema_ok check, which a single spike can drag upward for several bars")
    VOLUME_PCTL_VOTE_MIN: float = Field(default=0.70, ge=0.0, le=1.0, description="Min volume percentile rank (0-1) required for the volume_percentile confluence vote to pass")
    VOLUME_PCTL_LOOKBACK: int = Field(default=96, ge=20, le=500, description="Rolling window (in 15m candles) for volume percentile ranking")
    VOLUME_PCTL_MIN_HISTORY: int = Field(default=50, ge=10, le=400, description="Min warm-up samples before volume percentile activates; fails open (vote excluded) until then")
    MAX_CANDLE_STALENESS_SEC: int = Field(default=1200, ge=600, le=3600)  # Max candle age in seconds (10-60 min)
    LAST_CANDLE_STALE_AFTER_SEC: int = Field(default=2700, ge=900, le=86400, description="Run summary flags a pair as STALE when its last successfully evaluated 15m candle opened more than this many seconds ago (default 2700 = 3 candles).")
    RATE_LIMIT_PER_MINUTE: int = Field(default=400, ge=90, le=600)
    CONFIRM_RATE_LIMIT_PER_MINUTE: int = Field(default=20, ge=5, le=60)
    CB_FAILURE_THRESHOLD: int = Field(default=3, ge=1, le=10)  # Failures before circuit breaker opens
    CB_RECOVERY_TIMEOUT: int = Field(default=60, ge=10, le=600)  # Circuit breaker recovery wait time (seconds)
    DAILY_RESET_BUFFER_SEC: int = Field(default=300, ge=0, le=3600)  # Buffer after midnight before allowing daily resets (VWAP/pivots)
    MIN_CANDLES_PER_DAY: int = Field(default=94, ge=50, le=100)  # Minimum candles for complete day (94=23h for 15m candles)
    CANDLE_MIN_AGE_BUFFER: int = Field(default=60, ge=0, le=600)  # Seconds to wait after candle interval before using (ensures finalized data)
    ENABLE_PPO_GATE_MOMENTUM_VOTE: bool = Field(default=False) 
    ENABLE_RSI_GUARD_MOMENTUM_VOTE: bool = Field(default=False) 
    ENABLE_RMA_CLOUD_MOMENTUM_VOTE: bool = Field(default=False) 
    ENABLE_VWAP_MOMENTUM_VOTE: bool = Field(default=False)
    BRAIN_STABILITY_MIN_HISTORY: int = Field(default=3, ge=1, le=20, description="StabilityGate: min threshold history entries before gating kicks in")
    BRAIN_STABILITY_MAX_JUMP: float = Field(default=2.0, ge=0.1, le=10.0, description="StabilityGate: max allowed deviation (in score points) from median history")
    BRAIN_CUSUM_DRIFT_DELTA: float = Field(default=0.15, ge=0.01, le=0.50, description="CUSUM: win-rate drop it is tuned to catch (slack = half of it)")
    BRAIN_CUSUM_THRESHOLD: float = Field(default=8.0, ge=0.5, le=10.0, description="CUSUM: alarm threshold (h). Simulated on 40% win-rate trades: h=2 alarms on virtually every key within 30 trades even when nothing has changed; h=8 with delta 0.15 gives ~4% false alarms in 400 trades and catches a fall to 25% in under ~80 trades")
    BRAIN_CUSUM_MIN_SAMPLE: int = 30
    BRAIN_CUSUM_TARGET_WR: float = Field(default=0.40, ge=0.05, le=0.95, description="CUSUM reference win rate (headline win rate, timeouts counted). Drift is flagged only when an alert key stays persistently BELOW this level. It was MIN_WIN_RATE (0.55), which sits above every key's real win rate, so every key with 20+ trades alarmed permanently")
    BRAIN_TRUST_MIN_DAYS: float = Field(default=30.0, ge=1.0, le=365.0, description="Brain report: below this many days of history the report never calls a result 'long enough to take seriously', whatever the trade count")
    BRAIN_REPORT_BRIEF: bool = Field(default=True, description="True: Telegram gets the short plain-language Brain brief (1-2 messages). False: the full 16-section report as before. The full report is archived as Markdown either way")
    ALERT_EVIDENCE_BLOCK: bool = Field(default=True, description="Add a compact TRADE EVIDENCE block (family status, break-even target WR, recent target WR, net EV, trend) to every Telegram alert. Informational only: it is never read by any gate, filter or veto and cannot change whether an alert is sent")
    ALERT_EVIDENCE_WINDOW: int = Field(default=50, ge=10, le=500, description="Trades per evidence window. 'Recent' is the newest window of a family+direction, 'prior' the one before it")
    ALERT_EVIDENCE_MIN_TRADES: int = Field(default=30, ge=10, le=500, description="Fewer recent trades than this reads INSUFFICIENT DATA, never NOT VALIDATED")
    ALERT_EVIDENCE_MIN_BLOCKS: int = Field(default=8, ge=2, le=100, description="Minimum independent 3-hour blocks in the recent window (pairs move together, so ten alerts from one swing are close to one observation)")
    ALERT_EVIDENCE_Z: float = Field(default=1.96, ge=0.5, le=4.0, description="VALIDATED needs the recent net-EV lower bound (mean - Z x cluster-robust SE) above zero")
    ALERT_EVIDENCE_MAX_AGE_HOURS: float = Field(default=36.0, ge=0.5, le=720.0, description="Evidence cards older than this are ignored and the block reads INSUFFICIENT DATA")
    BRAIN_FEE_PCT: float = Field(default=0.0006, ge=0.0, le=0.01, description="Taker fee per side (0.06%) used in EV/Kelly calculations")
    BRAIN_MAKER_FEE_PCT: float = Field(default=0.0006, ge=0.0, le=0.01, description="Maker fee per side for the limit-order replay. The default equals the taker fee, so no fee discount is assumed until you set your real maker rate")
    BRAIN_SLIPPAGE_PCT: float = Field(default=0.0003, ge=0.0, le=0.01, description="Estimated slippage per side used in EV/Kelly calculations")
    OUTCOME_COST_MODEL: str = Field(default="flat", pattern="^(flat|stored)$", description="How a trade's round-trip cost is charged. flat = 2 x (BRAIN_FEE_PCT + BRAIN_SLIPPAGE_PCT) for every trade, and older stored rows are re-costed to the same figure when they are loaded (their gross P&L is untouched). stored = legacy behaviour: fees plus twice the absolute signal-to-fill gap, which double-counts a move already inside the fill-anchored P&L")
    BRAIN_OOD_ENABLED: bool = Field(default=True, description="Vote-count OOD gate on/off")
    BRAIN_REPORT_ON_DEMAND: bool = Field(default=False, description="If true, force a brain report to be generated and sent on this run regardless of the normal BRAIN_REPORT_INTERVAL_RUNS cadence")
    BRAIN_REPORT_EVERY_HOURS: float = Field(default=12.0, ge=0.0, le=720.0, description="The Brain report is generated by the learner workflow, not by the 15-minute alert run. The learner starts a report when the newest archived one is at least this many hours old (or none exists). 0 turns the automatic report off; a manual learner dispatch with 'brain_report' always forces one")
    BRAIN_ARCHIVE_SHALLOW: bool = Field(default=False, description="Set by the workflow on alert-only runs that check out just a few days of the outcome archive. The Brain must never analyse a truncated archive, so report generation is skipped when this is true")
    BRAIN_MAX_PLAN_ENTRIES: int = Field(default=3, ge=0, le=50) 
    BRAIN_REPAIR_SHOP_MAX: int = Field(default=3, ge=1, le=10) 
    BRAIN_EV_GATE_P_THRESHOLD: float = Field(default=0.85, ge=0.5, le=1.0, description="Min P(EV>0) required for a threshold to clear the EV gate")
    BRAIN_EV_GATE_P5_FLOOR: float = Field(default=-0.10, ge=-1.0, le=0.0, description="5th-percentile EV must be above this for the EV gate to pass")
    BRAIN_ACTION_GATE_ENABLED: bool = Field(default=True, description="If True, config patches are suppressed unless the multi-layer action gate passes")
    BRAIN_AUDIT_MIN_ROWS_FOR_RECOMMENDATION: int = Field(default=100, ge=20, le=1000, description="Minimum resolved rows before any recommendation can reach ACTIONABLE tier")
    OOD_MIN_HISTORY: int = Field(default=10, ge=5, le=100, description="Min historical samples before OOD gate activates")
    OOD_MARGIN: int = Field(default=2, ge=0, le=10, description="Extra votes allowed beyond 5th-95th percentile before flagging as OOD")
    OOD_RELAXED_MODE: bool = Field(default=True, description="If True, use margin-based OOD check (tolerant of small deviations); if False, use strict percentile check")
    OOD_P5: int = Field(default=5, ge=1, le=50, description="Lower percentile for OOD range (5th)")
    OOD_P95: int = Field(default=95, ge=50, le=99, description="Upper percentile for OOD range (95th)")
    ENABLE_CALIBRATION_GATE: bool = Field(default=False) 
    CALIBRATION_BUCKET_PCT: float = Field(default=5.0, ge=1.0, le=20.0)
    CALIBRATION_MIN_SAMPLE: int = Field(default=15, ge=5, le=200)
    CALIBRATION_INCREMENTAL_MAX_ROWS: int = Field(default=80, ge=10, le=500)     
    CALIBRATION_SLACK: float = Field(default=0.05, ge=0.0, le=0.20) 
    ENABLE_ONLINE_CALIBRATION: bool = Field(default=True, description="Between full rebuilds, fold newly resolved outcomes into the existing calibration buckets.")
    ENABLE_OUTCOME_STREAM_TAIL: bool = Field(default=True, description="When BRAIN_USE_FILE_STORAGE is on, still write each resolved outcome to the capped (2000) Redis outcome/shadow streams. The online calibration fold reads only these streams, so without this it folds nothing. Set False to save Redis memory (online calibration then does nothing; the 2-hourly rebuild still works).")
    CALIBRATION_REFRESH_MAX_AGE_HOURS: float = Field(default=2.0, ge=0.5, le=48.0)
    # Calibration populations / stream retention (all defaults keep current behaviour)
    CALIBRATION_INCLUDE_MIXED: bool = Field(default=True)                   # store the MIXED_RESEARCH_ONLY copy beside live + shadow
    CALIBRATION_FOLD_KEY_WINDOW: int = Field(default=2000, ge=200, le=20000)    # recent event keys kept so a row is never folded twice
    CALIBRATION_LEDGER_MAX_AGE_HOURS: float = Field(default=48.0, ge=2.0, le=336.0)  # shallow-archive runs keep a ledger-built payload this long
    CALIBRATION_RECONCILE_TOLERANCE_ROWS: int = Field(default=5, ge=0, le=100)   # per-alert-key |curve n - ledger n| allowed before MISMATCH
    OUTCOME_STREAM_MAXLEN: int = Field(default=1000, ge=200, le=100000)     # approximate XADD MAXLEN of the outcome + shadow streams 
    ENABLE_PORTFOLIO_HEAT_GATE: bool = Field(default=False) 
    ENABLE_DIRECTIONAL_BOOK_CAP: bool = Field(default=True, description="Record-time guard: once MAX_NET_DIRECTIONAL_POSITIONS open Recorded trades (any source except Elliott) point the same way, a new same-direction alert is still sent but labelled 'Ignored — directional book full' and not recorded. Staggered entries count: every open Recorded trade counts, whenever it was opened")
    MAX_CONCURRENT_POSITIONS: int = Field(default=6, ge=1, le=50)
    MAX_NET_DIRECTIONAL_POSITIONS: int = Field(default=2, ge=1, le=50)
    PORTFOLIO_MAX_SAME_DIRECTION_PCT: float = Field(default=1.0, ge=0.10, le=1.0) 
    PORTFOLIO_POSITION_MAX_AGE_MIN: int = Field(default=180, ge=15, le=1440, description="A trade you tapped 'Took' counts as open for the heat gate until you reply with an exit price or this many minutes pass (default 180 = the 12-candle outcome horizon). Needs ENABLE_TAKE_SKIP_BUTTONS.")
    KILL_SWITCH_MODE: str = Field(default="off", pattern="^(off|shadow|live)$", description="off = kill switch not evaluated (unless the legacy ENABLE_KILL_SWITCH is true, which means live); shadow = evaluate and record would-be trips but never block dispatch; live = block dispatch while tripped")
    ENABLE_KILL_SWITCH: bool = Field(default=False)
    KILL_SWITCH_MAX_CONSECUTIVE_LOSSES: int = Field(default=6, ge=2, le=20)
    KILL_SWITCH_MAX_DRAWDOWN_PCT: float = Field(default=3.0, ge=0.5, le=20.0) 
    KILL_SWITCH_LOOKBACK_HOURS: int = Field(default=24, ge=1, le=168)
    KILL_SWITCH_COOLDOWN_HOURS: int = Field(default=12, ge=1, le=168) 
    ENABLE_FILL_RECONCILIATION: bool = Field(default=False) 
    ENABLE_HIERARCHICAL_COMBINATION_ANALYSIS: bool = Field(default=True, description="Adds a pair+direction+alert_key+regime breakdown to the brain report, using empirical-Bayes shrinkage toward each combo's alert+direction+regime parent so small leaf combinations don't overfit. Purely diagnostic — never changes live gating on its own")
    FAMILY_POOLING_MIN_SAMPLE: int = Field(default=25, ge=10, le=500, description="Minimum de-clustered outcomes a family+direction(+regime) pool needs before it can stand in for an alert key that has no EV model of its own")
    HIERARCHICAL_MIN_LEAF_SAMPLE: int = Field(default=15, ge=1, le=1000, description="Minimum raw sample size for a pair+direction+alert+regime leaf to be reported at all in hierarchical_combination_analysis — shrinkage still pulls it toward its parent above this floor, this just filters out leaves too thin to report on")
    HIERARCHICAL_SHRINKAGE_K: float = Field(default=20.0, ge=1.0, le=500.0, description="Equivalent-sample-size prior strength for hierarchical_combination_analysis's empirical-Bayes shrinkage — higher pulls leaf estimates harder toward their parent bucket regardless of the leaf's own sample size")
    ENABLE_ALERT_FAMILY_ANALYSIS: bool = Field(default=True, description="Treat alert families as separate learning entities with hierarchical family→pair→regime stats. Purely diagnostic.")
    ALERT_FAMILY_MIN_SAMPLE: int = Field(default=20, ge=5, le=1000, description="Minimum sample size for an alert-family bucket to be reported.")
    ENABLE_REGIME_TRANSITION_ANALYSIS: bool = Field(default=True, description="Detect regime transitions (TREND↔RANGE) and compare post-transition vs stable-regime alert outcomes. Purely diagnostic.")
    REGIME_TRANSITION_LOOKBACK_BARS: int = Field(default=4, ge=1, le=48, description="Consecutive same-regime outcomes required before a flip counts as a transition.")
    REGIME_TRANSITION_POST_WINDOW_HOURS: int = Field(default=6, ge=1, le=72, description="Hours after a transition during which an alert is tagged post-transition.")
    ENABLE_STRATEGY_VS_REGIME_ATTRIBUTION: bool = Field(default=True, description="When recent performance drops, attribute to strategy degradation vs under-represented current regime. Purely diagnostic.")
    STRATEGY_VS_REGIME_MIN_SAMPLE: int = Field(default=30, ge=10, le=1000, description="Minimum sample for strategy-vs-regime attribution buckets.")
    ENABLE_ENSEMBLE_DECISION: bool = Field(default=True, description="Blend hierarchical Bayesian + ML P(profit) + EV model + recent performance into one calibrated ensemble layer. Advisory by default.")
    ENSEMBLE_WEIGHT_BAYESIAN: float = Field(default=0.30, ge=0.0, le=1.0)
    ENSEMBLE_WEIGHT_ML: float = Field(default=0.30, ge=0.0, le=1.0)
    ENSEMBLE_WEIGHT_EV: float = Field(default=0.25, ge=0.0, le=1.0)
    ENSEMBLE_WEIGHT_RECENT: float = Field(default=0.15, ge=0.0, le=1.0)
    ENSEMBLE_GATE_MODE: str = Field(default="shadow", pattern="^(off|shadow|live)$", description="Ensemble quality gate. off = ignored; shadow = annotate the trade-quality result with what the gate WOULD do but change nothing; live = a low ensemble probability lowers the verdict one step (HIGH->MEDIUM, MEDIUM->LOW). Restrict-only: never raises a verdict and never overrides a BLOCKED/LOW verdict. Needs OOS-validated evidence and ENSEMBLE_GATE_MIN_N resolved trades.")
    ENSEMBLE_GATE_MIN_N: int = Field(default=100, ge=30, le=5000, description="Minimum out-of-sample resolved trades before the ensemble gate may act.")
    ENSEMBLE_GATE_MAX_P: float = Field(default=0.40, ge=0.05, le=0.60, description="Ensemble probability at or below this lowers the verdict one step (when the gate is eligible and not off).")
    EPISTEMIC_GATE_MODE: str = Field(default="shadow", pattern="^(off|shadow|live)$", description="Novelty / missing-feature check on the market-state model input. off = ignored; shadow = annotate what the check WOULD do but change nothing; live = a novel input lowers the verdict one step (HIGH->MEDIUM, MEDIUM->LOW). Restrict-only: never raises a verdict.")
    UNCERTAINTY_GATE_MODE: str = Field(default="shadow", pattern="^(off|shadow|live)$", description="Future Edge Score gate. The score is net EV minus its uncertainty (sampling error of the EV estimate plus disagreement between the probability sources). off = not computed; shadow = annotate what the gate WOULD do; live = a verdict whose edge does not survive the uncertainty is lowered one step (HIGH->MEDIUM when the score is not positive; MEDIUM->LOW when net EV itself is not positive). Restrict-only: never raises a verdict.")
    UNCERTAINTY_GATE_MIN_N: int = Field(default=100, ge=20, le=5000, description="Minimum out-of-sample trades behind an alert key before the Future Edge Score gate may act (thin evidence is already handled by the evidence cap).")
    HYPOTHESIS_GEN_MODE: str = Field(default="shadow", pattern="^(off|shadow)$", description="Self-generated 'skip when' hypotheses. off = nothing is generated; shadow = each report proposes up to HYPOTHESIS_BUDGET new candidate rules, tests them on older-then-newer trades with a confidence level tightened for every rule ever tried, and follows survivors forward in time. Reported only: a confirmed rule is a candidate for human review and is never applied.")
    HYPOTHESIS_BUDGET: int = Field(default=300, ge=20, le=3000, description="Maximum new candidate rules proposed per report. Every one counts toward the experiment ledger and tightens the evidence needed for all later rules.")
    HYPOTHESIS_SHADOW_MAX: int = Field(default=10, ge=1, le=50, description="Maximum rules followed forward at once.")
    HYPOTHESIS_FORWARD_MIN_N: int = Field(default=30, ge=10, le=500, description="Forward trades a followed rule needs before it can be confirmed or rejected.")
    HYPOTHESIS_EXPIRE_DAYS: int = Field(default=30, ge=7, le=180, description="A followed rule that has not gathered enough forward trades within this many days is dropped.")
    LAYER_BOUNDARY_MODE: str = Field(default="report", pattern="^(off|report|block)$", description="Research / Validation / Policy boundary check (brain_layers.py). off = not run; report = the Brain report lists any research or validation module that changes live behaviour outside the documented exceptions; block = additionally, a stored plan is NOT applied while such a violation exists. Never loosens anything.")
    EPISTEMIC_Z_LIMIT: float = Field(default=4.0, ge=2.0, le=10.0, description="A numeric feature further than this many training standard deviations from its training mean counts as extreme.")
    EPISTEMIC_MAX_EXTREME: int = Field(default=2, ge=1, le=20, description="This many extreme features (or more) marks the input as novel.")
    EPISTEMIC_MAX_MISSING_FRAC: float = Field(default=0.34, ge=0.05, le=1.0, description="A larger share of missing numeric features than this marks the input as novel.")
    MARKET_STATE_REQUIRE_BASELINE_SKILL: bool = Field(default=False, description="When True, a retrained market-state model is only accepted if its holdout Brier score beats the plain base-rate baseline. The skill figure is always recorded on the model, whatever this is set to.")
    MARKET_STATE_MIN_HORIZONS_POSITIVE: int = Field(default=0, ge=0, le=4, description="A retrained market-state model is only accepted when its edge is positive at this many of the four label horizons (4/6/8/12 candles) on newer trades. 0 = the check is recorded and reported but never rejects a model.")
    FAMILY_ACCOUNTABILITY_MODE: str = Field(default="shadow", pattern="^(off|shadow|live)$", description="Recommendation-family accountability. off = ignored; shadow = report which families WOULD be suspended and tag plan items, change nothing; live = items from a suspended family are dropped from the stored plan. Restrict-only: never adds a change.")
    ACCOUNTABILITY_CONTROL_MODE: str = Field(default="shadow", pattern="^(off|shadow|live)$", description="Same-period comparison group for repair verdicts. off = not computed; shadow = each measured repair also gets a difference-in-differences check against trades the repair did not touch (stored and reported, verdicts unchanged); live = family accountability treats a verdict as neutral when the comparison group moved the same way. Never changes auto-rollback.")
    FAMILY_ACCOUNTABILITY_WINDOW_DAYS: int = Field(default=60, ge=7, le=365, description="Only repair verdicts from the last N days count toward a family's record.")
    FAMILY_HURT_STREAK: int = Field(default=3, ge=2, le=10, description="This many most-recent verdicts in a row all 'hurt' suspends the family.")
    FAMILY_SUSPEND_DAYS: int = Field(default=14, ge=1, le=180, description="A suspended family returns to probation this many days after its last 'hurt' verdict.")
    PREDICTION_AUDIT_MIN_N: int = Field(default=30, ge=10, le=1000, description="Minimum resolved alerts carrying a stored prediction before the prediction track record states a skill verdict.")
    NET_EV_AUDIT_MIN_TEST: int = Field(default=40, ge=20, le=2000, description="Minimum newest (test) trades before the market-state model is compared with the chronological baselines in net P&L terms. Report-only; changes no decision.")
    NET_EV_AUDIT_HORIZON: int = Field(default=12, ge=4, le=12, description="Candles after the fill at which the net-EV audit scores each trade (the stored path is 12 candles long).")
    ENABLE_BRAIN_PLAN_IDS: bool = Field(default=True, description="Stamp every Brain pending plan with an explicit PLAN-NNN id, model version, data window, and parameter diffs.")
    ENABLE_ALERT_WHY_REJECTED: bool = Field(default=True, description="When Brain/quality/ML-EV blocks an alert, emit structured 'why rejected' reason (symmetric to ENABLE_ALERT_WHY_SURVIVED).")
    SAMPLE_INSUFFICIENT_N: int = Field(default=15, ge=1, le=500, description="n < this → INSUFFICIENT evidence state (no adjustment).")
    SAMPLE_SHADOW_N: int = Field(default=50, ge=5, le=2000, description="minimum ≤ n < this → SHADOW (monitor / simulate only).")
    SAMPLE_ELIGIBLE_N: int = Field(default=100, ge=20, le=5000, description="robust sample floor; with OOS validation becomes ACTIONABLE.")
    ENABLE_MAE_MFE_TRADE_PLAN: bool = Field(default=True, description="Attach a historical-MAE/MFE-derived SL/TP1/TP2 suggestion ... Advisory only — never changes the bracket used to grade an alert's own win/loss.")
    MAE_MFE_MIN_SAMPLE: int = Field(default=15, ge=1, le=1000, description="Minimum sample per bucket before falling back to the next-broader one, down to global.")
    MAE_MFE_SL_PERCENTILE: float = Field(default=70.0, ge=50.0, le=95.0, description="...")
    MAE_MFE_TP1_PERCENTILE: float = Field(default=60.0, ge=40.0, le=90.0, description="...")
    MAE_MFE_TP2_PERCENTILE: float = Field(default=85.0, ge=60.0, le=99.0, description="...")
    MAE_MFE_SL_MIN_PCT: float = Field(default=0.15, ge=0.01, le=5.0, description="Safety floor ...")
    MAE_MFE_SL_MAX_PCT: float = Field(default=3.0, ge=0.1, le=20.0, description="Safety ceiling ...")
    ENABLE_ML_EV_SHADOW: bool = Field(default=False, description="If True, compute per-trade calibrated EV + qualification at dispatch and log it; never blocks. Requires a persisted ML calibration curve with acceptable ECE.")
    ML_EV_MIN_THRESHOLD: float = Field(default=0.0, ge=-1.0, le=2.0, description="Shadow-only EV floor used for the qualification verdict label (not a hard gate yet).")
    ENABLE_ML_EV_GATE: bool = Field(default=False, description="HARD gate: block dispatch when per-trade calibrated EV < ML_EV_MIN_THRESHOLD. Keep False until shadow mode has been observed for a full analysis window.")
    BRAIN_AUTO_ROLLBACK_HURT: bool = Field(default=True) 
    BRAIN_ROLLBACK_MIN_HOURS: float = Field(default=24.0, ge=1.0, le=720.0, description="Do not judge an applied plan until this many hours have passed.")
    BRAIN_ROLLBACK_MONITOR_DAYS: float = Field(default=14.0, ge=1.0, le=90.0, description="How long an applied plan stays under watch before it is marked cleared.")
    BRAIN_ROLLBACK_MIN_N: int = Field(default=30, ge=10, le=500, description="Minimum outcomes required BOTH before and after the apply to judge harm.")
    BRAIN_ROLLBACK_MIN_WR_DROP: float = Field(default=0.08, ge=0.02, le=0.5, description="Minimum win-rate drop (absolute) after apply to count as harm.")
    BRAIN_ROLLBACK_ALPHA: float = Field(default=0.05, ge=0.001, le=0.2, description="One-sided significance level for the post-apply win-rate drop.")
    BRAIN_ROLLBACK_MAX_PER_DAY: int = Field(default=1, ge=1, le=10, description="Hard cap on automatic rollbacks per rolling 24h.")
    ENABLE_ALERT_WHY_SURVIVED: bool = Field(default=True, description="Learner digest adds a 'gate margin' section: do alerts that clear the confluence floor by more actually do better? Evidence for why an alert survives, not a Telegram line.")
    BRAIN_FILTER_TELEGRAM_COOLDOWN_SEC: int = Field(default=3600, ge=60, le=86400, description="Minimum seconds between BRAIN FILTER messages for the same pair + alert + gate.")
    ENABLE_BRAIN_FILTER_TELEGRAM: bool = Field(default=False, description="Send a Telegram 'BRAIN FILTER' message when the quality, calibration, ML-EV or OOD gate blocks an alert that passed the signal gates.")
    BRAIN_FILTER_TELEGRAM_MAX_PER_RUN: int = Field(default=3, ge=1, le=20, description="Cap on BRAIN FILTER Telegram messages per bot run.")
    ENABLE_EVIDENCE_VERDICT_CAP: bool = Field(default=True, description="If True, a trade-quality verdict is capped by sample evidence: INSUFFICIENT evidence → LOW, SHADOW evidence → at most MEDIUM. Advisory label only — never changes signal gates.") 
    MEMORY_SOFT_STOP_RATIO: float = Field(default=0.80, ge=0.5, le=0.95) 
    ENABLE_CHAMPION_CHALLENGER: bool = Field(default=False, description="If True, weight-optimizer / root-cause weight changes are stored as challenger weights in Redis instead of going live. Periodic promotion is checked at the end of each Brain report via maybe_promote_challenger().")
    CHALLENGER_MIN_OOS_SAMPLE: int = Field(default=80, ge=20, le=5000, description="Minimum OOS sample size required before challenger can promote to champion.")
    CHALLENGER_MIN_EV_LIFT: float = Field(default=0.02, ge=0.0, le=1.0, description="Minimum net-EV lift (challenger - champion) required for auto-promotion.")
    CHALLENGER_SHADOW_ONLY: bool = Field(default=True, description="If True, maybe_promote_challenger() never auto-applies (returns shadow_only_requires_force). Set False to allow gated auto-promotion when ENABLE_CHAMPION_CHALLENGER is on.")
    ENFORCE_SINGLE_WEIGHT_PATH: bool = Field(default=True, description="If True, live CONFLUENCE_WEIGHTS (Redis dynamic_weights) can ONLY change through champion/challenger promotion or an auto-rollback restore. Brain plan-apply never writes live weights directly; it stores a challenger instead. Hard signal rules stay fixed.")
    ENABLE_BRAIN_SIZE_HINT: bool = Field(default=False)
    BRAIN_SIZE_HINT_HIGH: float = Field(default=1.0, ge=0.0, le=1.0)
    BRAIN_SIZE_HINT_MEDIUM: float = Field(default=0.5, ge=0.0, le=1.0)
    BRAIN_SIZE_HINT_LOW: float = Field(default=0.25, ge=0.0, le=1.0)
    BRAIN_SIZE_HINT_BLOCKED: float = Field(default=0.0, ge=0.0, le=1.0)
    ZONE_MODE: str = Field(default="live", pattern="^(off|advisory|live)$", description="Validated TP/SL zones. off = not computed; advisory = computed, persisted and reported but NOT attached to alerts; live = a PROMOTED zone replaces the advisory MAE/MFE plan in the alert and is labelled validated. Zones never change the fixed outcome bracket (OUTCOME_MAE_LOSS_PCT / OUTCOME_RR_TARGET) used for labels, and never place orders.")
    ZONE_MIN_N: int = Field(default=60, ge=30, le=5000, description="Minimum resolved trades with MAE/MFE in a bucket before a zone candidate is built.")
    ZONE_MIN_HOLDOUT: int = Field(default=20, ge=10, le=500, description="Minimum chronological holdout trades (after purge/embargo) used to validate a candidate out-of-sample.")
    ZONE_MIN_DELTA_PCT: float = Field(default=0.05, ge=0.0, le=2.0, description="Holdout mean net P&L per trade under the zone must beat the fixed bracket by at least this many percentage points.")
    ZONE_MIN_P_BETTER: float = Field(default=0.80, ge=0.5, le=0.99, description="Paired-difference probability that the zone truly beats the fixed bracket on the holdout.")
    ZONE_STABILITY_TOL: float = Field(default=0.35, ge=0.05, le=1.0, description="Max relative disagreement between the SL/TP1 learned on the training split and on the holdout split.")
    ZONE_MAX_DEVIATION: float = Field(default=2.0, ge=1.0, le=5.0, description="Safety rail: zone SL and TP1 must stay within [1/x, x] times the fixed bracket levels.")
    ZONE_MIN_RR: float = Field(default=1.0, ge=0.5, le=5.0, description="Safety rail: zone TP1 / SL must be at least this.")
    ZONE_PROMOTE_CONSECUTIVE: int = Field(default=2, ge=1, le=10, description="A candidate must pass validation on this many consecutive Brain reports before it is promoted; any failure resets the streak (demotes).")
    REGIME_GATE_MODE: str = Field(default="live", pattern="^(off|shadow|live)$", description="Regime-aware quality gate. off = ignored; shadow = annotate the trade-quality result with what the gate WOULD do but change nothing; live = the gate can lower the quality verdict (never raise it, never touch the hard signal gates). Inert until a segment has enough rows AND out-of-sample confirmation.")
    REGIME_GATE_MIN_N_DOWNGRADE: int = Field(default=50, ge=15, le=2000, description="Minimum resolved trades in an alert+direction+regime segment before it can DOWNGRADE a verdict to LOW.")
    REGIME_GATE_MIN_N_BLOCK: int = Field(default=100, ge=30, le=5000, description="Minimum resolved trades in the segment before it can BLOCK (also needs out-of-sample confirmation).")
    REGIME_GATE_MIN_HOLDOUT: int = Field(default=20, ge=10, le=500, description="Minimum chronological holdout rows (after purge/embargo) needed to confirm a BLOCK out-of-sample.")
    REGIME_GATE_DOWNGRADE_P: float = Field(default=0.35, ge=0.01, le=0.5, description="Segment P(net EV > 0) must be at or below this to DOWNGRADE.")
    REGIME_GATE_BLOCK_P: float = Field(default=0.20, ge=0.01, le=0.5, description="Segment AND holdout P(net EV > 0) must be at or below this to BLOCK.")
    REGIME_GATE_MIN_GAP_PCT: float = Field(default=0.10, ge=0.0, le=5.0, description="Segment net EV must be at least this many percentage points WORSE than the same alert+direction across all regimes. Keeps the gate regime-specific: an alert that is simply bad everywhere is the alert-level gate's job.")
    ENABLE_QUALITY_HARD_BLOCK: bool = Field(default=False, description="HARD gate: when trade-quality verdict is BLOCKED, suppress Telegram dispatch and record a counterfactual instead of only annotating the message. Keep False until quality labels have been observed in shadow for a full analysis window.")
    CHALLENGER_MIN_CONSECUTIVE_PASSES: int = Field(default=3, ge=1, le=20, description="Consecutive, separately-spaced Brain evaluations the SAME challenger must pass before auto-promotion. A failed evaluation or a new challenger resets the streak.")
    CHALLENGER_STREAK_MIN_GAP_SEC: int = Field(default=3600, ge=60, le=86400, description="Minimum seconds between two evaluations that count toward the streak (maybe_promote_challenger runs more than once per Brain run).")
    ONLINE_MODEL_MODE: str = Field(default="shadow", pattern="^(off|shadow|live)$", description="Online-updated copy of the market-state model, compared with the batch model that was being served. off = not run; shadow = learn and compare each Brain report, record what WOULD be promoted, serve nothing; live = a copy that passes the gates is served instead of the batch model (only matters while ENABLE_MARKET_STATE_LIVE_SCORE is on). Updates happen in the Brain report job only, never on the 15-minute alert path.")
    ONLINE_MODEL_MIN_EVAL: int = Field(default=60, ge=20, le=2000, description="Minimum newly resolved trades scored by both models before the online copy can be judged.")
    ONLINE_MODEL_MAX_AGE_DAYS: int = Field(default=14, ge=1, le=90, description="The online copy restarts from the current batch model after this many days (and is demoted if it was promoted).")
    ONLINE_MODEL_MAX_DRIFT: float = Field(default=1.0, ge=0.1, le=10.0, description="Largest allowed change of any coefficient of the online copy from its starting batch model; beyond this it cannot be promoted and is demoted.")
    ENABLE_FEATURE_DATASET_CACHE: bool = Field(default=True, description="Keep the materialised point-in-time dataset in Redis (keyed by feature-set version and feature hash) and only build rows for newly resolved trades. A sample of reused rows is recomputed every run; any mismatch discards the cache.")
    FEATURE_DATASET_MAX_BYTES: int = Field(default=3000000, ge=100000, le=20000000, description="Largest packed dataset the cache will store. Bigger datasets are rebuilt each run instead.")
    ABLATION_NOISE_THRESHOLD: float = Field(default=0.01, ge=0.0, le=0.20, description="Permutation importance |imp| below this → condition treated as noise " "(candidate for weight reduction). Advisory until plan gate passes.") 
    ABLATION_EDGE_THRESHOLD: float = Field(default=0.03, ge=0.0, le=0.50, description="Permutation importance above this → condition treated as carrying real edge.") 
    PORTFOLIO_POSITION_SOURCE: str = Field(default="taps", pattern="^(taps|alerts|both)$", description="Where the heat gate learns which positions are open: 'taps' = trades you tapped Took on (needs ENABLE_TAKE_SKIP_BUTTONS); 'alerts' = alerts the bot actually delivered with a verdict in PORTFOLIO_AUTO_VERDICTS, assumed open for PORTFOLIO_POSITION_MAX_AGE_MIN; 'both' = union of the two.")
    PORTFOLIO_AUTO_VERDICTS: List[str] = Field(default_factory=lambda: ["TAKE"], description="Verdicts that count as an open position when PORTFOLIO_POSITION_SOURCE is 'alerts' or 'both'. AVOID/WATCH alerts are not trades you were told to take, so they do not fill the book by default.")

    @field_validator('TELEGRAM_BOT_TOKEN')
    def validate_token(cls, v: str) -> str:
        if not re.match(r'^\d+:[A-Za-z0-9_-]+$', v):
            raise ValueError('Invalid Telegram bot token format')
        return v

    @field_validator('TELEGRAM_CHAT_ID')
    def validate_chat_id(cls, v: str) -> str:
        if not v.strip():
            raise ValueError('Chat ID cannot be empty')
        return v.strip()

    @field_validator('PIVOT_LOOKBACK_PERIOD')
    def validate_pivot_lookback(cls, v: int) -> int:
        if v < 5:
            raise ValueError(
                f'PIVOT_LOOKBACK_PERIOD must be >= 5 (need minimum historical data), got {v}'
            )
        if v > 365:
            raise ValueError(
                f'PIVOT_LOOKBACK_PERIOD > 365 days is excessive, got {v}'
            )
        return v

    @field_validator('DELTA_API_BASE')
    def validate_api_base(cls, v: str) -> str:
        if not re.match(r'^(https?://)[A-Za-z0-9\.\-:_/]+$', v.strip()):
            raise ValueError('DELTA_API_BASE must be a valid http(s) URL')
        return v.strip().rstrip('/')

    @field_validator('PPO_FAST', 'PPO_SLOW', 'PPO_SIGNAL')
    @classmethod
    def validate_ppo_params(cls, v):
        if not (1 <= v <= 100):
            raise ValueError(f'PPO parameter must be 1-100, got {v}')
        return v

    @model_validator(mode='after')
    def validate_adaptive_rvol(self) -> 'BotConfig':
        if self.ATR_SHORT >= self.ATR_LONG:
            raise ValueError(
                f'ATR_SHORT ({self.ATR_SHORT}) must be < ATR_LONG ({self.ATR_LONG}) '
                f'— the RVOL ratio assumes short-period ATR is compared against a longer baseline'
            )
        if self.ATR_ADAPTIVE_ENABLED:
            if self.ATR_PCTL_MIN_HISTORY >= self.ATR_PCTL_LOOKBACK:
                raise ValueError(
                    f'ATR_PCTL_MIN_HISTORY ({self.ATR_PCTL_MIN_HISTORY}) must be < '
                    f'ATR_PCTL_LOOKBACK ({self.ATR_PCTL_LOOKBACK})'
                )
        if self.ENABLE_VOLUME_PCTL_VOTE and self.VOLUME_PCTL_MIN_HISTORY >= self.VOLUME_PCTL_LOOKBACK:
            raise ValueError(
                f'VOLUME_PCTL_MIN_HISTORY ({self.VOLUME_PCTL_MIN_HISTORY}) must be < '
                f'VOLUME_PCTL_LOOKBACK ({self.VOLUME_PCTL_LOOKBACK})'
            )
        if self.ADAPTIVE_MULT_CALM >= self.ADAPTIVE_MULT_VOLATILE:
            raise ValueError(
                f'ADAPTIVE_MULT_CALM ({self.ADAPTIVE_MULT_CALM}) must be < '
                f'ADAPTIVE_MULT_VOLATILE ({self.ADAPTIVE_MULT_VOLATILE})'
            )
        return self
    @model_validator(mode='after')
    def validate_oi_divergence_window(self) -> 'BotConfig':
        if self.ENABLE_OI_PRICE_DIVERGENCE:
            required_age_sec = self.OI_DIVERGENCE_LOOKBACK_SAMPLES * 900  # 900s = 1 cycle @15m
            if self.OI_FUNDING_MAX_SAMPLE_AGE_SEC < required_age_sec:
                raise ValueError(
                    f'OI_FUNDING_MAX_SAMPLE_AGE_SEC ({self.OI_FUNDING_MAX_SAMPLE_AGE_SEC}s) is less than '
                    f'OI_DIVERGENCE_LOOKBACK_SAMPLES * 900 ({required_age_sec}s) — history will be pruned '
                    f'before the divergence lookback can be satisfied, so ENABLE_OI_PRICE_DIVERGENCE will '
                    f'silently never fire. Raise OI_FUNDING_MAX_SAMPLE_AGE_SEC or lower OI_DIVERGENCE_LOOKBACK_SAMPLES.'
                )
        return self

    @model_validator(mode='after')
    def validate_reenable_deadband(self) -> 'BotConfig':
        if self.BRAIN_REENABLE_MIN_WR_LO < self.BRAIN_ALERT_DISABLE_THRESHOLD_WR:
            raise ValueError(
                f'BRAIN_REENABLE_MIN_WR_LO ({self.BRAIN_REENABLE_MIN_WR_LO}) must be >= '
                f'BRAIN_ALERT_DISABLE_THRESHOLD_WR ({self.BRAIN_ALERT_DISABLE_THRESHOLD_WR}); '
                f'otherwise an alert key can be disabled and re-enabled on the same evidence.'
            )
        return self

    @model_validator(mode='after')
    def validate_verdict_thresholds(self) -> 'BotConfig':
        if self.ALERT_WATCH_MIN_CONVICTION > self.ALERT_TAKE_MIN_CONVICTION:
            raise ValueError(
                f'ALERT_WATCH_MIN_CONVICTION ({self.ALERT_WATCH_MIN_CONVICTION}) must be <= '
                f'ALERT_TAKE_MIN_CONVICTION ({self.ALERT_TAKE_MIN_CONVICTION})'
            )
        if self.ALERT_SHADOW_CONVICTION_CAP >= self.ALERT_TAKE_MIN_CONVICTION:
            raise ValueError(
                f'ALERT_SHADOW_CONVICTION_CAP ({self.ALERT_SHADOW_CONVICTION_CAP}) must be < '
                f'ALERT_TAKE_MIN_CONVICTION ({self.ALERT_TAKE_MIN_CONVICTION}); otherwise an alert '
                f'with only shadow/insufficient evidence could read TAKE'
            )
        return self

    @model_validator(mode='after')
    def validate_ppo_ordering(self) -> 'BotConfig':
        if self.PPO_FAST >= self.PPO_SLOW:
            raise ValueError(
                f'PPO_FAST ({self.PPO_FAST}) must be strictly less than '
                f'PPO_SLOW ({self.PPO_SLOW})'
            )

        if self.PPO_GATE_FAST >= self.PPO_GATE_SLOW:
            raise ValueError(
                f'PPO_GATE_FAST ({self.PPO_GATE_FAST}) must be strictly less than '
                f'PPO_GATE_SLOW ({self.PPO_GATE_SLOW})'
            )
        if self.ENABLE_HIST_RMA and self.HIST_RMA_FAST >= self.HIST_RMA_SLOW:
            raise ValueError(
                f'HIST_RMA_FAST ({self.HIST_RMA_FAST}) must be strictly less than '
                f'HIST_RMA_SLOW ({self.HIST_RMA_SLOW})'
            )

        if self.PULLBACK_MIN_RETRACE >= self.PULLBACK_MAX_RETRACE:
            raise ValueError(
                f'PULLBACK_MIN_RETRACE ({self.PULLBACK_MIN_RETRACE}) must be strictly less than '
                f'PULLBACK_MAX_RETRACE ({self.PULLBACK_MAX_RETRACE})'
            )
        if self.EXHAUSTION_VERDICT_WATCH_SCORE > self.EXHAUSTION_VERDICT_AVOID_SCORE:
            raise ValueError(
                f'EXHAUSTION_VERDICT_WATCH_SCORE ({self.EXHAUSTION_VERDICT_WATCH_SCORE}) must not exceed '
                f'EXHAUSTION_VERDICT_AVOID_SCORE ({self.EXHAUSTION_VERDICT_AVOID_SCORE})'
            ) 
        if self.RMA_CLOUD_ENABLED and self.RMA_CLOUD_FAST_PERIOD >= self.RMA_50_PERIOD:
            raise ValueError(
                f'RMA_CLOUD_FAST_PERIOD ({self.RMA_CLOUD_FAST_PERIOD}) must be strictly less than '
                f'RMA_50_PERIOD ({self.RMA_50_PERIOD}), since the cloud slow leg reuses RMA_50_PERIOD'
            )
        return self

    @model_validator(mode='after')
    def validate_confluence_floor(self) -> 'BotConfig':
        if self.ENABLE_CONFLUENCE_GATE:
            max_achievable = sum(CONFLUENCE_WEIGHTS.values())
            if self.CONFLUENCE_MIN_ABS_SCORE > max_achievable:
                raise ValueError(
                    f'CONFLUENCE_MIN_ABS_SCORE ({self.CONFLUENCE_MIN_ABS_SCORE}) exceeds the max '
                    f'achievable weighted total ({max_achievable}) — every alert would be blocked forever'
                )
        return self

    @model_validator(mode='after')
    def validate_rr_consistency(self) -> 'BotConfig':
       
        if self.OUTCOME_MAE_LOSS_PCT <= 0:
            raise ValueError(
                f'OUTCOME_MAE_LOSS_PCT ({self.OUTCOME_MAE_LOSS_PCT}) '
                f'must be > 0 — it defines the stop-loss distance'
            )
        if self.OUTCOME_RR_TARGET < 1.0:
            raise ValueError(
                f'OUTCOME_RR_TARGET ({self.OUTCOME_RR_TARGET}) '
                f'must be >= 1.0'
            )
        if self.OUTCOME_BONUS_RR <= self.OUTCOME_RR_TARGET:
            raise ValueError(
                f'OUTCOME_BONUS_RR ({self.OUTCOME_BONUS_RR}) must be > '
                f'OUTCOME_RR_TARGET ({self.OUTCOME_RR_TARGET})'
            )
        return self

    def breakeven_wr(self) -> float:
        """Win rate at which the fixed bracket earns zero after costs.

        Stop = 1R, target = OUTCOME_RR_TARGET R, round-trip cost =
        2 x (fee + slippage) as a share of the stop distance:
            breakeven = (1 + cost_R) / (1 + RR)
        With a 1% stop, RR 2.0 and 0.06% fee + 0.03% slippage per side this is 39.3%."""
        if self.OUTCOME_BREAKEVEN_WR is not None:
            return float(self.OUTCOME_BREAKEVEN_WR)
        stop_pct = max(float(self.OUTCOME_MAE_LOSS_PCT), 1e-6)
        cost_r = 2.0 * (float(self.BRAIN_FEE_PCT) + float(self.BRAIN_SLIPPAGE_PCT)) * 100.0 / stop_pct
        return min(0.95, max(0.05, (1.0 + cost_r) / (1.0 + float(self.OUTCOME_RR_TARGET))))

    def cohort_of(self, pair: str) -> str:
        """Name of the pair class a pair belongs to (see PAIR_COHORTS); 'other' when unlisted."""
        for name, members in self.PAIR_COHORTS.items():
            if pair in members:
                return str(name)
        return "other"

    def stats_ttl_seconds(self) -> int:
        """Expiry for the win/loss counter hashes: STATS_TTL_DAYS, else STATE_EXPIRY_DAYS, never under 7 days."""
        days = int(self.STATS_TTL_DAYS) if int(self.STATS_TTL_DAYS) > 0 else int(self.STATE_EXPIRY_DAYS)
        return max(days * 86400, 7 * 86400)

    def gate_target_wr(self) -> float:
        """Win-rate target for the live gates (see GATE_TARGET_MODE)."""
        if self.GATE_TARGET_MODE == "breakeven":
            return min(float(self.MIN_WIN_RATE), self.breakeven_wr() + float(self.GATE_BREAKEVEN_MARGIN))
        return float(self.MIN_WIN_RATE)

    @model_validator(mode='after')
    def validate_logic(self) -> 'BotConfig':
        errors = []
        warnings = []

        if self.RUN_TIMEOUT_SECONDS < self.MIN_RUN_TIMEOUT:
            errors.append(
                f'RUN_TIMEOUT_SECONDS ({self.RUN_TIMEOUT_SECONDS}s) must be >= '
                f'MIN_RUN_TIMEOUT ({self.MIN_RUN_TIMEOUT}s)'
            )

        if self.RUN_TIMEOUT_SECONDS >= self.REDIS_LOCK_EXPIRY:
            errors.append(
                f'REDIS_LOCK_EXPIRY ({self.REDIS_LOCK_EXPIRY}s) must be > '
                f'RUN_TIMEOUT_SECONDS ({self.RUN_TIMEOUT_SECONDS}s)'
            )

        if self.TELEGRAM_RATE_LIMIT_PER_MINUTE < 10 or self.TELEGRAM_RATE_LIMIT_PER_MINUTE > 30:
            errors.append('TELEGRAM_RATE_LIMIT_PER_MINUTE must be 10-30')

        if self.ENABLE_PIVOT and self.PIVOT_MAX_DISTANCE_PCT < 1.0:
            errors.append('PIVOT_MAX_DISTANCE_PCT should be >= 1.0 for meaningful alerts')

        ranges = {
            'RMA_50_PERIOD': (self.RMA_50_PERIOD, 20, 100),
            'RMA_200_PERIOD': (self.RMA_200_PERIOD, 100, 300),
            'SRSI_RSI_LEN': (self.SRSI_RSI_LEN, 5, 50),
            'SRSI_KALMAN_LEN': (self.SRSI_KALMAN_LEN, 2, 20),
        }
        
        for name, (val, min_v, max_v) in ranges.items():
            if not (min_v <= val <= max_v):
                errors.append(f'{name} must be {min_v}-{max_v}, got {val}')

        if self.ENABLE_ALERT_COALESCING and self.COALESCE_DEDUP_WINDOW_SEC > 900:
            warnings.append(
                f'COALESCE_DEDUP_WINDOW_SEC={self.COALESCE_DEDUP_WINDOW_SEC} is longer than one 15m candle: '
                f'a same-direction alert on the NEXT candle is suppressed. Use <= 900 to dedup within a candle only.'
            )
        if self.ENABLE_ICHIMOKU_COMMON_FILTER and not self.ICHIMOKU_CLOUD_ENABLED:
            warnings.append(
                "ENABLE_ICHIMOKU_COMMON_FILTER is True but ICHIMOKU_CLOUD_ENABLED is False — "
                "the Ichimoku common filter will have no effect"
            )
        if self.HEADSUP_ICHIMOKU_FILTER != "off" and not self.ICHIMOKU_CLOUD_ENABLED:
            warnings.append(
                f"HEADSUP_ICHIMOKU_FILTER={self.HEADSUP_ICHIMOKU_FILTER} but ICHIMOKU_CLOUD_ENABLED is False — "
                "the filter cannot read the cloud and will treat every heads-up as failing"
            )
        if self.ENABLE_GAUSSIAN_45M_COMMON_FILTER and self.GAUSSIAN_45M_MIN_BARS > self.GAUSSIAN_45M_MAX_BARS:
            errors.append(
                f"GAUSSIAN_45M_MIN_BARS ({self.GAUSSIAN_45M_MIN_BARS}) must be <= "
                f"GAUSSIAN_45M_MAX_BARS ({self.GAUSSIAN_45M_MAX_BARS})"
            )
        if not self.ENABLE_WIN_RATE_FILTER and (self.ENABLE_BRAIN or self.ENABLE_SINGLE_ACTIVE_TRADE or self.ENABLE_CALIBRATION_GATE):
            warnings.append(
                "ENABLE_WIN_RATE_FILTER is False: this also stops Recorded outcomes, outcome resolution, "
                "the calibration gate, Brain vetoes and trade quality, and the one-open-trade-per-pair rule "
                "(they are all tied to this one switch)"
            )
        if self.MAX_ALERTS_PER_PAIR > 15:
            warnings.append(
                f'MAX_ALERTS_PER_PAIR={self.MAX_ALERTS_PER_PAIR} is very high, may cause spam'
            )

        if self.MAX_PARALLEL_FETCH < 1 or self.MAX_PARALLEL_FETCH > 20:
            warnings.append(
                f'MAX_PARALLEL_FETCH={self.MAX_PARALLEL_FETCH} is outside recommended range (1-20)'
            )

        if self.HTTP_TIMEOUT < 5 or self.HTTP_TIMEOUT > 60:
            warnings.append(
                f'HTTP_TIMEOUT={self.HTTP_TIMEOUT}s is outside recommended range (5-60s)'
            )

        min_batches = -(-len(self.PAIRS) // self.MAX_PARALLEL_FETCH)  # ceil division
        estimated_runtime = min_batches * Constants.INTER_BATCH_DELAY * 100  # heuristic, recalibrate with observed data
        safe_fraction = 0.8

        if min_batches > 3 or estimated_runtime > self.RUN_TIMEOUT_SECONDS * safe_fraction:
            warnings.append(
                f"PAIRS={len(self.PAIRS)} with MAX_PARALLEL_FETCH={self.MAX_PARALLEL_FETCH} "
                f"requires {min_batches} sequential fetch batches. "
                f"Estimated runtime ~{int(estimated_runtime)}s may exceed safe window "
                f"({int(self.RUN_TIMEOUT_SECONDS * safe_fraction)}s of RUN_TIMEOUT_SECONDS={self.RUN_TIMEOUT_SECONDS}s). "
                f"Verify actual runtime before adding more pairs."  
            )

        if self.MEMORY_LIMIT_BYTES < 200_000_000:
            warnings.append(
                f'MEMORY_LIMIT_BYTES={self.MEMORY_LIMIT_BYTES} is very low '
                f'(minimum recommended: 200MB)'
            )

        if self.RVOL_THRESHOLD < 0.5 or self.RVOL_THRESHOLD > 2.0:
            errors.append(f'RVOL_THRESHOLD {self.RVOL_THRESHOLD} outside range [0.5, 2.0]')

        if self.MAX_CANDLE_STALENESS_SEC < 300:
            warnings.append(f'MAX_CANDLE_STALENESS_SEC very low ({self.MAX_CANDLE_STALENESS_SEC}s)')

        # Every 15m indicator must produce a valid value at the last closed candle
        # (index FETCH_LIMIT_15M - 2) inside the fetched window. Otherwise it is
        # silently NaN and its gate evaluates False for every pair.
        last_idx = Constants.FETCH_LIMIT_15M - 2
        warmups = {
            'ICHIMOKU cloud BIAS_ICHIMOKU_* (SPANB+DISPLACEMENT-2)':
                self.BIAS_ICHIMOKU_SPANB_PERIODS + self.BIAS_ICHIMOKU_DISPLACEMENT - 2
                if (self.ICHIMOKU_CLOUD_ENABLED or self.ENABLE_BIAS_HEADER) else 0,
            'GAUSSIAN trend (5 x LENGTH + EFF_LEN + 3 x EFF_SMOOTH + ATR_LEN)':
                5 * self.GAUSSIAN_LENGTH + self.GAUSSIAN_EFFICIENCY_LENGTH
                + 3 * self.GAUSSIAN_EFFICIENCY_SMOOTH + self.GAUSSIAN_ATR_LENGTH
                if (self.GAUSSIAN_TREND_ENABLED or self.ENABLE_BIAS_HEADER) else 0,
            'ICHIMOKU TK lines (TK_BASE-1)':
                self.ICHIMOKU_TK_BASE_PERIODS - 1
                if (self.ENABLE_TK_CONVERSION_CROSS or self.ENABLE_KIJUN_CROSS) else 0,
            'MOMENTUM_OSCILLATOR (2 x LENGTH + sqrt(LENGTH))':
                2 * self.MOMENTUM_OSCILLATOR_LENGTH + int(round(self.MOMENTUM_OSCILLATOR_LENGTH ** 0.5))
                if self.MOMENTUM_OSCILLATOR_ENABLED else 0,
            'CIRRUS cloud (3 x slowest EMA span to settle)':
                3 * (2 * max(self.CIRRUS_X1, self.CIRRUS_X3) - 1)
                if self.CIRRUS_CLOUD_ENABLED else 0,
            'RSI_GUARD (RSI+KALMAN+EMA lengths)':
                self.RSI_GUARD_RSI_LEN + self.RSI_GUARD_KALMAN_LEN + self.RSI_GUARD_EMA_LEN
                if self.RSI_GUARD_ENABLED else 0,
            'DYNAMIC_FLOW_DIST_LENGTH':
                self.DYNAMIC_FLOW_DIST_LENGTH if self.DYNAMIC_FLOW_RIBBON_ENABLED else 0,
        }
        for label, needed in warmups.items():
            if needed > last_idx:
                errors.append(
                    f'{label} needs {needed} candles but only {Constants.FETCH_LIMIT_15M} 15m candles '
                    f'are fetched (Constants.FETCH_LIMIT_15M); the gate would be permanently false'
                )
            elif needed > last_idx - 50:
                warnings.append(
                    f'{label} needs {needed} of {Constants.FETCH_LIMIT_15M} fetched 15m candles '
                    f'(< 50 spare); raise Constants.FETCH_LIMIT_15M before lengthening it further'
                )

        if errors:
            error_msg = 'Configuration validation failed:\n  ' + '\n  '.join(errors)
            raise ValueError(error_msg)

        self._validation_warnings = warnings

        return self

def load_config() -> BotConfig:
    config_file = os.getenv("CONFIG_FILE", "config_macd.json")
    data: Dict[str, Any] = {}
    if Path(config_file).exists():
        try:
            with open(config_file, 'r', encoding='utf-8') as f:
                data = json_loads(f.read())

        except Exception as exc:
            error_msg = f"❌ ERROR: Config file {config_file} is not valid JSON: {exc}"
            print(error_msg, file=sys.stderr)
            sys.exit(1)    
    else:
        print(f"⚠️ WARNING: Config file {config_file} not found, using environment variables only", file=sys.stderr)

    for field_name, field_info in BotConfig.model_fields.items():
        env_value = os.getenv(field_name)
        if env_value is None:
            continue
        if field_info.annotation is str:
            data[field_name] = env_value  # never JSON-decode str fields (e.g. all-digit chat IDs)
        else:
            try:
                data[field_name] = json_loads(env_value)
            except Exception:
                data[field_name] = env_value

    for key in ("TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID", "REDIS_URL", "DELTA_API_BASE"):
        val = data.get(key, "")
        if not val or val.startswith("__SET_IN_"):
            print(f"❌ ERROR: Missing required config: {key}", file=sys.stderr)
            print("❌ Set this in your CI/CD secrets (GitHub Actions → Secrets, GitLab → Variables)", file=sys.stderr)
            sys.exit(1)
    try:
        return BotConfig(**data)
    except Exception as exc:
        print("❌ ERROR: Pydantic validation failed", file=sys.stderr)
        print(f"❌ Details: {exc}", file=sys.stderr)
        sys.exit(1)

cfg = load_config()

def setup_logging() -> logging.Logger:
    logger = logging.getLogger("macd_bot")
    for h in logger.handlers[:]:
        logger.removeHandler(h)

    level = logging.DEBUG if cfg.DEBUG_MODE else getattr(logging, cfg.LOG_LEVEL, logging.INFO)
    logger.setLevel(level)
    logger.propagate = False
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(level)    
    console.setFormatter(SafeFormatter(
        fmt='%(asctime)s.%(msecs)03d | %(levelname)-8s | %(name)s | [%(trace_id)s] | %(funcName)s:%(lineno)d | %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    ))
    # REMOVED: console.addFilter(SecretFilter())  -- SafeFormatter already redacts
    console.addFilter(TraceContextFilter())  
    logger.addHandler(console)
    logger.debug(
        f"Logging configured | Level: {logging.getLevelName(level)} | "
        f"Format: structured with trace_id | Output: stdout"
    )
    return logger

logger = setup_logging()

logger_main = logger

def format_ist_time(dt_or_ts: Any = None, fmt: str = "%Y-%m-%d %H:%M:%S IST") -> str:
    try:
        if dt_or_ts is None:
            dt = datetime.now(timezone.utc)

        elif isinstance(dt_or_ts, datetime):
            dt = dt_or_ts
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
        else:
            try:
                ts = float(dt_or_ts)
                if ts > 1_000_000_000_000:
                    ts /= 1000
                dt = datetime.fromtimestamp(ts, tz=timezone.utc)
            except (ValueError, TypeError):
                dt = datetime.fromisoformat(str(dt_or_ts))
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(_IST_TZ).strftime(fmt)
    except Exception as e:
        if cfg.DEBUG_MODE:
            logger.debug(f"format_ist_time parsing failed for '{dt_or_ts}': {e}")
        return str(dt_or_ts)

def _get_session_from_ts(ts: Any) -> str:
    """Maps a unix timestamp (or datetime) to its IST trading session:
    asian / london / ny / dead. The four ranges below overlap by design
    (liquidity handoffs between sessions aren't clean cuts) — resolved by
    checking Asian -> London -> NY in that order, so e.g. 14:00 IST (inside
    both Asian 09:30-15:30 and London 13:30-22:00) tags as 'asian'. Anything
    not covered by the first three (03:00-09:30 IST) is the Dead Zone."""
    try:
        if isinstance(ts, datetime):
            dt = ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)
        else:
            t = float(ts)
            if t > 1_000_000_000_000:
                t /= 1000
            dt = datetime.fromtimestamp(t, tz=timezone.utc)
        ist = dt.astimezone(_IST_TZ)
        minutes = ist.hour * 60 + ist.minute

        def _in_range(start_h: int, start_m: int, end_h: int, end_m: int) -> bool:
            start, end = start_h * 60 + start_m, end_h * 60 + end_m
            if start <= end:
                return start <= minutes < end
            return minutes >= start or minutes < end  # wraps past midnight (NY session)

        if _in_range(9, 30, 15, 30):
            return "asian"
        if _in_range(13, 30, 22, 0):
            return "london"
        if _in_range(18, 0, 3, 0):
            return "ny"
        return "dead"
    except Exception as e:
        if cfg.DEBUG_MODE:
            logger.debug(f"_get_session_from_ts parsing failed for '{ts}': {e}")
        return "dead"

shutdown_event = asyncio.Event()

_pair_eval_counter = 0

_VALIDATION_DONE = False

def validate_runtime_config() -> None:
    global _VALIDATION_DONE
    if _VALIDATION_DONE:       
        return   
    errors = []
    warnings = []
    if hasattr(cfg, '_validation_warnings'):
        warnings.extend(cfg._validation_warnings)
    
    try:
        from urllib.parse import urlparse
        parsed = urlparse(cfg.REDIS_URL)
        if parsed.scheme not in ('redis', 'rediss'):
            errors.append(f"Invalid REDIS_URL scheme: {parsed.scheme} (must be redis:// or rediss://)")
        if not parsed.hostname:
            errors.append("REDIS_URL missing hostname")
    except Exception as e:
        errors.append(f"Failed to parse REDIS_URL: {e}")
    
    if errors:
        logger.critical("Configuration validation FAILED:")
        for error in errors:
            logger.critical(f"  ERROR: {error}")
        raise ValueError(f"Configuration validation failed with {len(errors)} error(s)")
    
    if warnings:
        logger.warning("Configuration warnings:")
        for warning in warnings:
            logger.warning(f"  WARNING: {warning}")
    
    logger.info(
        f"Configuration validated successfully | "
        f"Pairs: {len(cfg.PAIRS)} | Workers: {cfg.MAX_PARALLEL_FETCH} | "
        f"Timeout: {cfg.RUN_TIMEOUT_SECONDS}s"
    )    
    _VALIDATION_DONE = True

# Names moved to other modules, re-exported for backward compatibility.
from config_base import (
    JSONDecodeError,
    JSON_BACKEND,
    json_dumps,
    normalize_timestamp,
    normalize_timestamp_array,
    CprNotReadyError,
    __version__,
    CONFIG_OVERRIDE_ALLOWED_FIELDS,
    BRAIN_DISABLED_KEYS_METADATA_KEY,
    CONFIG_OVERRIDE_METADATA_KEY,
    PAIR_THRESHOLDS_METADATA_KEY,
    PIVOT_LEVELS_BUY,
    PIVOT_LEVELS_SELL,
    BtcMacroContext,
    ClusterContext,
    BiasContext,
    CompiledPatterns,
    TRACE_ID,
    PAIR_ID,
    MEMORY_CHECK_INTERVAL_PAIRS,
)

__all__ = [
    "JSONDecodeError",
    "JSON_BACKEND",
    "json_dumps",
    "json_loads",
    "normalize_timestamp",
    "normalize_timestamp_array",
    "CprNotReadyError",
    "__version__",
    "CONFLUENCE_WEIGHTS",
    "CONFIG_OVERRIDE_ALLOWED_FIELDS",
    "BRAIN_DISABLED_KEYS_METADATA_KEY",
    "CONFIG_OVERRIDE_METADATA_KEY",
    "PAIR_THRESHOLDS_METADATA_KEY",
    "Constants",
    "PIVOT_LEVELS_BUY",
    "PIVOT_LEVELS_SELL",
    "BtcMacroContext",
    "ClusterContext",
    "BiasContext",
    "CompiledPatterns",
    "TRACE_ID",
    "PAIR_ID",
    "BotConfig",
    "load_config",
    "cfg",
    "TraceContextFilter",
    "SafeFormatter",
    "setup_logging",
    "logger",
    "logger_main",
    "_IST_TZ",
    "format_ist_time",
    "_get_session_from_ts",
    "shutdown_event",
    "_pair_eval_counter",
    "MEMORY_CHECK_INTERVAL_PAIRS",
    "_VALIDATION_DONE",
    "validate_runtime_config",
]