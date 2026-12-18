from __future__ import annotations
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from collections import OrderedDict
from typing import Callable, Dict, Any, Optional, Tuple, List, cast
import numpy as np
import aot_bridge
from bot_config import cfg, logger, Constants, CprNotReadyError, BotConfig, PAIR_ID, normalize_timestamp, normalize_timestamp_array

from aot_bridge import (
    sanitize_array_numba, ema_loop_alpha, kalman_loop, ema_loop_pine,
    vwap_daily_loop_safe, rolling_min_max_numba, rolling_mean_numba,
    calculate_ppo_core, calculate_rsi_core, calculate_atr_rma,
    calculate_adx_core, percentile_rank_numba, dynamic_flow_direction_loop,
    smoothrng_loop, range_filter_loop,
    gaussian_filter_loop, efficiency_ratio_loop, gaussian_trend_line_loop,
    momentum_oscillator_core, auto_trendline_loop,
)

def validate_indicator_array(arr: Optional[np.ndarray], name: str, min_valid_values: int = 1) -> Tuple[bool, Optional[str]]:
    if arr is None:
        return False, f"{name} is None"
    
    if len(arr) == 0:
        return False, f"{name} is empty array"
    
    if np.all(np.isnan(arr)):
        return False, f"{name} is all NaN values"
    
    valid_count = np.sum(~np.isnan(arr))
    if valid_count < min_valid_values:
        return False, f"{name} has only {valid_count} valid values (need {min_valid_values})"
    
    return True, None

def validate_indicators_dict(indicators: Optional[dict], required_keys: List[str]) -> Tuple[bool, Optional[str]]:   
    if indicators is None:
        return False, "Indicators dict is None"
    
    if not isinstance(indicators, dict):
        return False, f"Indicators is {type(indicators)}, not dict"
    
    missing_keys = set(required_keys) - set(indicators.keys())
    if missing_keys:
        return False, f"Missing indicator keys: {missing_keys}"
    
    for key in required_keys:
        is_valid, msg = validate_indicator_array(indicators[key], f"indicators[{key}]")
        if not is_valid:
            return False, msg
    
    return True, None

def is_previous_day_complete(timestamps: np.ndarray, current_time: int, min_candles: int = 90, buffer_seconds: int = 300) -> Tuple[bool, str]:
    if len(timestamps) == 0:
        return False, "No timestamp data available"
    
    days = timestamps // 86400
    current_day_number = current_time // 86400
    unique_days = np.unique(days)
    past_days = unique_days[unique_days < current_day_number]
    
    if len(past_days) == 0:
        return False, f"No previous days found before {current_day_number}"
        
    previous_day_number = past_days[-1]
    
    previous_day_mask = (days == previous_day_number)
    previous_day_candles = timestamps[previous_day_mask]
    
    if len(previous_day_candles) == 0:
        return False, f"No candles for day #{previous_day_number}"
    
    if len(previous_day_candles) < min_candles:
        return False, (
            f"Insufficient candles: {len(previous_day_candles)} "
            f"(need >={min_candles})"
        )
    
    seconds_into_day = current_time % 86400
    if seconds_into_day < buffer_seconds:
        return False, (
            f"Within buffer: {seconds_into_day}s < {buffer_seconds}s"
        )
    
    last_candle_day = previous_day_candles[-1] // 86400
    if last_candle_day != previous_day_number:
        return False, "Last candle has wrong day number"
    
    return True, "Complete"

def _find_closed_daily_candle(data_daily: Dict[str, np.ndarray], reference_time: int):
    if data_daily is None:
        raise CprNotReadyError("data_daily is None")

    ts_arr = data_daily.get("timestamp")
    hi_arr = data_daily.get("high")
    lo_arr = data_daily.get("low")
    cl_arr = data_daily.get("close")

    for name, arr in (("timestamp", ts_arr), ("high", hi_arr),
                      ("low", lo_arr), ("close", cl_arr)):
        if arr is None or len(arr) == 0:
            raise CprNotReadyError(f"daily {name} array empty or missing")

    assert ts_arr is not None and hi_arr is not None and lo_arr is not None and cl_arr is not None

    for name, arr in (("high", hi_arr), ("low", lo_arr), ("close", cl_arr)):
        if np.any(np.isnan(arr)) or np.any(np.isinf(arr)):
            raise ValueError(f"daily {name} contains NaN/Inf — data corrupt")

    day_numbers   = ts_arr // 86400
    yesterday_num = (reference_time // 86400) - 1

    mask = (day_numbers == yesterday_num)
    if not np.any(mask):
        yesterday_date = datetime.fromtimestamp(
            yesterday_num * 86400, tz=timezone.utc
        ).date()
        raise CprNotReadyError(
            f"Yesterday's candle ({yesterday_date}) not yet in daily array "
            f"({len(ts_arr)} candles, newest day={int(day_numbers[-1])}). "
            f"Will retry next run."
        )

    idx       = int(np.where(mask)[0][-1])  # last bar of that day
    candle_ts = int(ts_arr[idx])
    d_high    = float(hi_arr[idx])
    d_low     = float(lo_arr[idx])
    d_close   = float(cl_arr[idx])

    if d_high < d_low:
        raise ValueError(f"Corrupt candle: high({d_high}) < low({d_low})")
    if d_low <= 0 or d_high <= 0 or d_close <= 0:
        raise ValueError(f"Non-positive OHLC: H={d_high} L={d_low} C={d_close}")
    if (d_high - d_low) < 1e-8:
        raise ValueError(f"Degenerate candle: range={d_high - d_low:.2e}")
    if not (d_low <= d_close <= d_high):
        raise ValueError(f"Close outside H/L: H={d_high} L={d_low} C={d_close}")

    return d_high, d_low, d_close, candle_ts

def validate_conversion_cross(close_prev: float, close_curr: float, conv_prev: float, conv_curr: float, is_buy: bool) -> Tuple[bool, Optional[str]]:
    vals = [close_prev, close_curr, conv_prev, conv_curr]
    if any(np.isnan(v) for v in vals):
        return False, "NaN in inputs"
    if close_prev <= 0 or close_curr <= 0:
        return False, "Non-positive close"

    if is_buy:
        crossed = (close_prev <= conv_prev) and (close_curr > conv_curr)
        if not crossed:
            return False, "No bullish conversion-line cross"
        return True, None
    else:
        crossed = (close_prev >= conv_prev) and (close_curr < conv_curr)
        if not crossed:
            return False, "No bearish conversion-line cross"
        return True, None

def validate_equilibrium_cross(close_prev: float, close_curr: float, eq_prev: float, eq_curr: float, is_buy: bool, min_deviation: float = 0.001) -> Tuple[bool, Optional[str]]:
    vals = [close_prev, close_curr, eq_prev, eq_curr]
    if any(np.isnan(v) for v in vals):
        return False, "NaN in inputs"
    if any(v <= 0 for v in vals):
        return False, "Non-positive values"
    if is_buy:
        crossed = (close_prev <= eq_prev) and (close_curr > eq_curr)
        if not crossed:
            return False, "No bullish equilibrium cross"
        sep = (close_curr - eq_curr) / eq_curr
        if sep < min_deviation:
            return False, f"Separation {sep*100:.3f}% < {min_deviation*100:.1f}% — still hugging equilibrium"
        return True, None
    else:
        crossed = (close_prev >= eq_prev) and (close_curr < eq_curr)
        if not crossed:
            return False, "No bearish equilibrium cross"
        sep = (eq_curr - close_curr) / eq_curr
        if sep < min_deviation:
            return False, f"Separation {sep*100:.3f}% < {min_deviation*100:.1f}% — still hugging equilibrium"
        return True, None

def validate_cloud_cross(close_prev: float, close_curr: float, cloud_upper_prev: float, cloud_upper_curr: float, cloud_lower_prev: float, cloud_lower_curr: float, is_buy: bool) -> Tuple[bool, Optional[str]]:
    vals = [close_prev, close_curr, cloud_upper_prev, cloud_upper_curr, cloud_lower_prev, cloud_lower_curr]
    if any(np.isnan(v) for v in vals):
        return False, "NaN in inputs"
    if close_prev <= 0 or close_curr <= 0:
        return False, "Non-positive close"

    if is_buy:
        crossed = (close_prev <= cloud_upper_prev) and (close_curr > cloud_upper_curr)
        if not crossed:
            return False, "No bullish cloud cross"
        return True, None
    else:
        crossed = (close_prev >= cloud_lower_prev) and (close_curr < cloud_lower_curr)
        if not crossed:
            return False, "No bearish cloud cross"
        return True, None

def validate_vwap_cross(close_prev: float, close_curr: float, vwap_prev: float, vwap_curr: float, is_buy: bool, min_deviation: float = 0.001, max_deviation_pct: float = Constants.VWAP_MAX_DISTANCE_PCT) -> Tuple[bool, Optional[str]]:
    vals = [close_prev, close_curr, vwap_prev, vwap_curr]
    
    if any(np.isnan(v) for v in vals):
        return False, "NaN in inputs"
    
    if any(v <= 0 for v in vals):
        return False, "Non-positive values"

    if is_buy:
        crossed = (close_prev <= vwap_prev) and (close_curr > vwap_curr)
        if not crossed:
            return False, "No bullish cross"
        
        sep = (close_curr - vwap_curr) / vwap_curr
        if sep < min_deviation:
            return False, f"Separation {sep*100:.3f}% < {min_deviation*100:.1f}%"
        if sep * 100 > max_deviation_pct:
            return False, f"Separation {sep*100:.3f}% > max {max_deviation_pct:.1f}% — likely bad candle"
        return True, None
    
    else:
        crossed = (close_prev >= vwap_prev) and (close_curr < vwap_curr)
        if not crossed:
            return False, "No bearish cross"
        
        sep = (vwap_curr - close_curr) / vwap_curr
        if sep < min_deviation:
            return False, f"Separation {sep*100:.3f}% < {min_deviation*100:.1f}%"
        if sep * 100 > max_deviation_pct:
            return False, f"Separation {sep*100:.3f}% > max {max_deviation_pct:.1f}% — likely bad candle"
        return True, None

def get_utc_date_key(timestamp: int) -> str:
    utc_dt = datetime.fromtimestamp(timestamp, tz=timezone.utc)
    return utc_dt.date().isoformat()

def should_reset_daily_state(current_timestamp: int, last_reset_timestamp_str: Optional[str]) -> bool:
    current_date_str = get_utc_date_key(current_timestamp)
    
    if not last_reset_timestamp_str:
        return True  # Never reset before
    
    return last_reset_timestamp_str != current_date_str

def calculate_smooth_rsi_numpy(close: np.ndarray, rsi_len: int, kalman_len: int, ema_len: int) -> Tuple[np.ndarray, np.ndarray]:
    try:
        if close is None:
            logger.warning("Smooth RSI: Input close array is None")
            flat = np.full(1, 50.0, dtype=np.float64)
            return flat, flat.copy()

        if len(close) < rsi_len + kalman_len + ema_len:
            logger.warning(f"Smooth RSI: Insufficient data (len={len(close)}, required={rsi_len + kalman_len + ema_len})")
            flat = np.full(len(close), 50.0, dtype=np.float64)
            return flat, flat.copy()

        rsi = calculate_rsi_core(close, rsi_len)
        smooth_rsi = kalman_loop(rsi, kalman_len, 0.01, 0.1)
        rsi_ema = ema_loop_pine(smooth_rsi, float(ema_len))
        smooth_rsi = sanitize_array_numba(smooth_rsi, 50.0)
        rsi_ema    = sanitize_array_numba(rsi_ema, 50.0)

        return smooth_rsi, rsi_ema
    except Exception as e:
        logger.error(f"Smooth RSI calculation failed: {e}")
        default_len = len(close) if close is not None else 1
        flat = np.full(default_len, 50.0, dtype=np.float64)
        return flat, flat.copy()

def calculate_volume_ema_numpy(volume: np.ndarray, length: int) -> np.ndarray:
    try:
        if volume is None or len(volume) < length:
            logger.warning(f"Volume EMA: Insufficient data (len={len(volume) if volume is not None else 0}, required={length})")
            default_len = len(volume) if volume is not None else 1
            return np.full(default_len, np.nan, dtype=np.float64)

        # ema_loop_pine: Pine ta.ema() seeds with the first value (not an SMA)
        vol_ema = ema_loop_pine(volume.astype(np.float64), float(length))
        vol_ema = sanitize_array_numba(vol_ema, np.nan)

        return vol_ema

    except Exception as e:
        logger.error(f"Volume EMA calculation failed: {e}")
        default_len = len(volume) if volume is not None else 1
        return np.full(default_len, np.nan, dtype=np.float64)

def calculate_ppo_numpy(close: np.ndarray, fast: int, slow: int, signal: int) -> Tuple[np.ndarray, np.ndarray]:
    try:
        if close is None or len(close) < max(fast, slow):
            logger.warning("PPO: Insufficient data")
            default_len = len(close) if close is not None else 1
            return np.full(default_len, np.nan, dtype=np.float64), np.full(default_len, np.nan, dtype=np.float64)

        ppo, ppo_sig = calculate_ppo_core(close, fast, slow, signal)
        ppo     = sanitize_array_numba(ppo,     np.nan)
        ppo_sig = sanitize_array_numba(ppo_sig, np.nan)

        return ppo, ppo_sig

    except Exception as e:
        logger.error(f"PPO calculation failed: {e}")
        default_len = len(close) if close is not None else 1
        return np.full(default_len, np.nan, dtype=np.float64), np.full(default_len, np.nan, dtype=np.float64)
    
def calculate_vwap_numpy(high: np.ndarray, low: np.ndarray, close: np.ndarray, volume: np.ndarray, timestamps: np.ndarray) -> np.ndarray:
    try:
        hlc3 = (high + low + close) / 3.0
        
        if len(timestamps) > 1 and np.any(np.diff(timestamps) < 0):
            logger.warning(
                "[%s] Timestamps not sorted — VWAP may be incorrect",
                PAIR_ID.get() or "?"
            )  
        return vwap_daily_loop_safe(hlc3, volume, timestamps)
    except Exception as e:
        logger.error(f"VWAP calculation failed: {e}", exc_info=True)
        return np.full(len(close), np.nan, dtype=np.float64)

def calculate_rma_numpy(data: np.ndarray, period: int) -> np.ndarray:
    try:
        if data is None or len(data) < period:
            return np.full_like(data, np.nan) if data is not None else np.array([np.nan])

        alpha = 1.0 / period
        rma = ema_loop_alpha(data, alpha)
        rma = sanitize_array_numba(rma, np.nan)
        return rma
    except Exception as e:
        logger.error(f"RMA calculation failed: {e}")
        return np.full_like(data, np.nan) if data is not None else np.array([np.nan]) 

def calculate_ichimoku_numpy(high: np.ndarray, low: np.ndarray, close: np.ndarray, conversion_periods: int = 9, base_periods: int = 26, span_b_periods: int = 52, displacement: int = 26) -> Dict[str, np.ndarray]:
    try:
        n = len(high)
        if n == 0:
            raise ValueError("Empty input arrays")

        # Conversion Line (Tenkan-sen): (highest high + lowest low) / 2
        _, hh_conv = rolling_min_max_numba(high, conversion_periods)
        ll_conv, _ = rolling_min_max_numba(low, conversion_periods)
        conversion_line = (hh_conv + ll_conv) / 2.0

        # Base Line (Kijun-sen): (highest high + lowest low) / 2
        _, hh_base = rolling_min_max_numba(high, base_periods)
        ll_base, _ = rolling_min_max_numba(low, base_periods)
        base_line = (hh_base + ll_base) / 2.0

        # Leading Span A (Senkou Span A): (Conversion + Base) / 2
        lead_line1 = (conversion_line + base_line) / 2.0

        # Leading Span B (Senkou Span B): (highest high + lowest low) / 2
        _, hh_spanb = rolling_min_max_numba(high, span_b_periods)
        ll_spanb, _ = rolling_min_max_numba(low, span_b_periods)
        lead_line2 = (hh_spanb + ll_spanb) / 2.0

        # Displace cloud forward (Pine: offset = displacement - 1)
        lag = max(0, int(displacement) - 1)  # Pine input minval=1
        # Pine hidden plots are ternaries, not max/min: on a na/false
        # condition they fall back to leadLine2. np.where reproduces that
        # exactly; np.maximum/np.minimum would propagate NaN instead.
        raw_upper = np.where(lead_line1 > lead_line2, lead_line1, lead_line2)
        raw_lower = np.where(lead_line1 < lead_line2, lead_line1, lead_line2)
        cloud_upper = np.full(n, np.nan, dtype=np.float64)
        cloud_lower = np.full(n, np.nan, dtype=np.float64)

        if lag > 0 and n > lag:
            cloud_upper[lag:] = raw_upper[:-lag]
            cloud_lower[lag:] = raw_lower[:-lag]
        elif lag == 0:
            cloud_upper[:] = raw_upper
            cloud_lower[:] = raw_lower
        return {
            'cloud_upper': cloud_upper,
            'cloud_lower': cloud_lower,
            'future_green': lead_line1 >= lead_line2,
            'future_red': lead_line1 <= lead_line2,
            'conversion_line': conversion_line,
            'base_line': base_line,
            'lead_line1': lead_line1,
            'lead_line2': lead_line2,
        }

    except Exception as e:
        logger.error(f"Ichimoku calculation failed: {e}", exc_info=True)
        n = len(high) if high is not None else 1
        return {
            'cloud_upper': np.full(n, np.nan, dtype=np.float64),
            'cloud_lower': np.full(n, np.nan, dtype=np.float64),
            'future_green': np.zeros(n, dtype=bool),
            'future_red': np.zeros(n, dtype=bool),
            'conversion_line': np.full(n, np.nan, dtype=np.float64),
            'base_line': np.full(n, np.nan, dtype=np.float64),
            'lead_line1': np.full(n, np.nan, dtype=np.float64),
            'lead_line2': np.full(n, np.nan, dtype=np.float64),
        }

def calculate_dynamic_flow_ribbon_numpy(high: np.ndarray, low: np.ndarray, close: np.ndarray, factor: float, basis_length: int, dist_length: int) -> Tuple[np.ndarray, np.ndarray]:
    try:
        n = len(close)
        if n == 0:
            raise ValueError("Empty input arrays")

        hlc3 = (high + low + close) / 3.0
        basis = ema_loop_pine(hlc3, float(basis_length))
        dist = rolling_mean_numba(high - low, dist_length)

        direction, line_ = dynamic_flow_direction_loop(hlc3, basis, dist, float(factor))
        return direction, line_

    except Exception as e:
        logger.error(f"Dynamic Flow Ribbon calculation failed: {e}", exc_info=True)
        n = len(close) if close is not None else 1
        nan_arr = np.full(n, np.nan, dtype=np.float64)
        return nan_arr, nan_arr.copy()

def calculate_cirrus_cloud_numpy(close: np.ndarray, x1: int = 22, x2: float = 9.0,
                                 x3: int = 15, x4: float = 5.0,
                                 min_gap_pct: float = 0.0) -> Dict[str, np.ndarray]:
    """Cirrus Cloud — exact port of the Pine indicator (uses close only).

    smoothrngX1(x, t, m) => ta.ema(ta.ema(|x - x[1]|, t), 2t-1) * m
    filtx1  = rngfiltx1x1(close, smoothrngX1(close, x1, x2))
    filtx12 = rngfiltx1x1(close, smoothrngX1(close, x3, x4))
    trend_up = filtx1 < filtx12 ;  trend_dn = NOT trend_up (Pine's else branch,
    so filtx1 == filtx12 is bearish, matching 'trend_up ? bull : bear').

    'valid' is True where both filters are finite; trend flags are False
    wherever valid is False, so callers must fail closed on valid == False.
    """
    try:
        c = np.ascontiguousarray(close, dtype=np.float64)
        n = len(c)
        if n == 0:
            raise ValueError("Empty input array for Cirrus Cloud")

        smrngx1x = smoothrng_loop(c, int(x1), float(x2))
        smrngx1x2 = smoothrng_loop(c, int(x3), float(x4))
        filtx1 = range_filter_loop(c, smrngx1x)
        filtx12 = range_filter_loop(c, smrngx1x2)

        valid = np.isfinite(filtx1) & np.isfinite(filtx12)
        gap_ok = np.ones(n, dtype=bool)
        if min_gap_pct > 0.0:
            with np.errstate(invalid='ignore'):
                gap_ok = np.abs(filtx1 - filtx12) >= (min_gap_pct / 100.0) * np.abs(c)

        bull = filtx1 < filtx12          # Pine: trend_up = filtx1 < filtx12

        return {
            'filtx1': filtx1,
            'filtx12': filtx12,
            'trend_up': valid & gap_ok & bull,
            # Pine paints/uses the complement of trend_up for every bearish
            # branch, so equality is bearish. NaN comparisons are False, and
            # `valid` masks warmup/na bars out anyway.
            'trend_dn': valid & gap_ok & ~bull,
            'valid': valid,
            'smrngx1x': smrngx1x,
            'smrngx1x2': smrngx1x2,
        }
    except Exception as e:
        logger.error(f"Cirrus Cloud calculation failed: {e}", exc_info=True)
        n = len(close) if close is not None else 1
        return {
            'filtx1': np.full(n, np.nan, dtype=np.float64),
            'filtx12': np.full(n, np.nan, dtype=np.float64),
            'trend_up': np.zeros(n, dtype=bool),
            'trend_dn': np.zeros(n, dtype=bool),
            'valid': np.zeros(n, dtype=bool),
            'smrngx1x': np.full(n, np.nan, dtype=np.float64),
            'smrngx1x2': np.full(n, np.nan, dtype=np.float64),
        }


def calculate_gaussian_trend_numpy(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    gaussian_source: Optional[np.ndarray] = None,
    preset: str = 'Default',
    gaussian_length: int = 14,
    gaussian_poles: int = 4,
    atr_length: int = 14,
    fixed_multiplier: float = 1.5,
    adaptive_width: bool = True,
    efficiency_length: int = 10,
    trend_multiplier: float = 0.8,
    chop_multiplier: float = 2.5,
    efficiency_smooth: int = 5,
) -> Dict[str, np.ndarray]:
    """Python port of 'Gaussian Filter Trend [QuantAlgo]'."""
    try:
        n = len(close)
        if n == 0:
            raise ValueError("Empty input array")
        if preset == 'Fast Response':
            gaussian_length, gaussian_poles, atr_length = 8, 2, 10
            fixed_multiplier, efficiency_length = 1.2, 7
            trend_multiplier, chop_multiplier, efficiency_smooth = 0.6, 1.8, 3
        elif preset == 'Smooth Trend':
            gaussian_length, gaussian_poles, atr_length = 21, 4, 21
            fixed_multiplier, efficiency_length = 2.0, 18
            trend_multiplier, chop_multiplier, efficiency_smooth = 1.0, 3.2, 8
        elif preset != 'Default':
            # Pine's input.string only allows the three options; a typo here
            # would silently run the manual values instead of the preset.
            logger.warning(
                "Gaussian Trend: unknown preset %r — using manual inputs", preset
            )

        # Pine input domain: length minval=2, poles 1..4, atr/smooth >=1,
        # efficiency minval=2, multipliers minval=0.1. Presets already satisfy
        # these; the clamps only bite on hand-edited config values.
        gaussian_length   = max(2, int(gaussian_length))
        gaussian_poles    = min(4, max(1, int(gaussian_poles)))
        atr_length        = max(1, int(atr_length))
        efficiency_length = max(2, int(efficiency_length))
        efficiency_smooth = max(1, int(efficiency_smooth))
        fixed_multiplier  = max(0.1, float(fixed_multiplier))
        trend_multiplier  = max(0.1, float(trend_multiplier))
        chop_multiplier   = max(0.1, float(chop_multiplier))

        h = np.ascontiguousarray(high, dtype=np.float64)
        l = np.ascontiguousarray(low,  dtype=np.float64)
        c = np.ascontiguousarray(close, dtype=np.float64)
        src = c if gaussian_source is None else np.ascontiguousarray(gaussian_source, dtype=np.float64)

        # A source array of a different length would broadcast silently against
        # the ATR/band arrays. Fail closed instead: the outer try/except turns
        # this into the all-NaN result dict, so the gate abstains.
        if len(h) != n or len(l) != n or len(src) != n:
            raise ValueError(
                f"Gaussian Trend: length mismatch — close={n}, high={len(h)}, "
                f"low={len(l)}, source={len(src)}"
            )

        filtered_price = gaussian_filter_loop(src, gaussian_length, gaussian_poles)
        er_raw = efficiency_ratio_loop(src, efficiency_length)
        smoothed_eff = ema_loop_pine(er_raw, float(efficiency_smooth))
        
        atr_arr = calculate_atr_rma(h, l, c, atr_length)
        if adaptive_width:
            width_multiplier = chop_multiplier + (trend_multiplier - chop_multiplier) * smoothed_eff
        else:
            width_multiplier = np.full(n, fixed_multiplier, dtype=np.float64)
            
        trend_width = atr_arr * width_multiplier
        upper_band  = filtered_price + trend_width
        lower_band  = filtered_price - trend_width
        
        trend_line, trend_dir = gaussian_trend_line_loop(filtered_price, upper_band, lower_band)
        
        prev_dir = np.zeros_like(trend_dir)
        if n > 1:
            prev_dir[1:] = trend_dir[:-1]
        turned_bull = (trend_dir == 1) & (prev_dir != 1)
        turned_bear = (trend_dir == -1) & (prev_dir != -1)

        results: Dict[str, np.ndarray] = {
            'filtered_price': filtered_price,
            'efficiency_ratio': er_raw,
            'smoothed_efficiency': smoothed_eff,
            'upper_band': upper_band,
            'lower_band': lower_band,
            'trend_line': trend_line,
            'trend_dir': trend_dir,
            'turned_bull': turned_bull,
            'turned_bear': turned_bear,
            'valid': np.isfinite(trend_line) & (trend_dir != 0),
        }
        for key in ('filtered_price', 'efficiency_ratio', 'smoothed_efficiency',
                    'upper_band', 'lower_band', 'trend_line'):
            arr = results[key]
            if np.any(np.isinf(arr)):
                results[key] = np.clip(arr, -Constants.INFINITY_CLAMP, Constants.INFINITY_CLAMP)
                
        return results

    except Exception as e:
        logger.error(f"Gaussian Trend calculation failed: {e}", exc_info=True)
        default_len = len(close) if close is not None else 1
        return {
            'filtered_price': np.full(default_len, np.nan, dtype=np.float64),
            'efficiency_ratio': np.full(default_len, np.nan, dtype=np.float64),
            'smoothed_efficiency': np.full(default_len, np.nan, dtype=np.float64),
            'upper_band': np.full(default_len, np.nan, dtype=np.float64),
            'lower_band': np.full(default_len, np.nan, dtype=np.float64),
            'trend_line': np.full(default_len, np.nan, dtype=np.float64),
            'trend_dir': np.zeros(default_len, dtype=np.int32),
            'turned_bull': np.zeros(default_len, dtype=bool),
            'turned_bear': np.zeros(default_len, dtype=bool),
            'valid': np.zeros(default_len, dtype=bool),
        }

# ── 45m Gaussian common filter: per-15m maps of the last CLOSED 45m Gaussian line ──
_GAUSSIAN_45M_CACHE_MAXSIZE = 64
_gaussian_45m_cache: "OrderedDict[tuple, Tuple[np.ndarray, np.ndarray, np.ndarray]]" = OrderedDict()
_GAUSSIAN_45M_CACHE_MISS = object()


def calculate_gaussian_45m_maps_numpy(
    data_15m: Dict[str, np.ndarray], reference_time: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(line, close, valid) maps aligned to the 15m array, for the 45m Gaussian
    common filter. Entry k describes the last fully CLOSED 45m bar at the moment
    15m candle k closes (bar_end <= ts[k] + 900); the forming 45m bar is never
    used, and a missing/gapped bar fails closed (valid=False).

    45m bars are aggregated from closed 15m candles (3 per bar, exact 900 s
    spacing, valid OHLC). Only the most recent run of CONSECUTIVE complete bars
    feeds the Gaussian — a gap shortens history, never bridges it (same rule as
    smc_context.aggregate). The line colour (trend_dir) is intentionally NOT
    part of the output: the filter compares close vs line only.

    Per-process LRU memo (same pattern as _pctl_rank_cache): within one run the
    gate, the early-reversal memory helper and any retry read the same arrays.
    Deterministic from the fetched candles, so no Redis cache is needed.
    """
    n = len(data_15m["close"])
    nan_map = np.full(n, np.nan, dtype=np.float64)
    invalid = np.zeros(n, dtype=bool)
    try:
        ts_all = normalize_timestamp_array(np.asarray(data_15m["timestamp"], dtype=np.int64))
        ref = normalize_timestamp(reference_time)
        closed = np.flatnonzero(ts_all + 900 <= ref)
        if closed.size == 0:
            return nan_map, nan_map.copy(), invalid
        end = int(closed[-1])
        ts = ts_all[: end + 1]
        o = np.asarray(data_15m["open"][: end + 1], dtype=np.float64)
        h = np.asarray(data_15m["high"][: end + 1], dtype=np.float64)
        l = np.asarray(data_15m["low"][: end + 1], dtype=np.float64)
        c = np.asarray(data_15m["close"][: end + 1], dtype=np.float64)

        params = (
            cfg.GAUSSIAN_PRESET, cfg.GAUSSIAN_SOURCE, int(cfg.GAUSSIAN_LENGTH),
            int(cfg.GAUSSIAN_POLES), int(cfg.GAUSSIAN_ATR_LENGTH),
            float(cfg.GAUSSIAN_FIXED_MULTIPLIER), bool(cfg.GAUSSIAN_ADAPTIVE_WIDTH),
            int(cfg.GAUSSIAN_EFFICIENCY_LENGTH), float(cfg.GAUSSIAN_TREND_MULTIPLIER),
            float(cfg.GAUSSIAN_CHOP_MULTIPLIER), int(cfg.GAUSSIAN_EFFICIENCY_SMOOTH),
            int(cfg.GAUSSIAN_45M_MIN_BARS), int(cfg.GAUSSIAN_45M_MAX_BARS),
        )
        cache_key = (
            hash(ts.tobytes()), hash(o.tobytes()), hash(h.tobytes()),
            hash(l.tobytes()), hash(c.tobytes()), end, n, params,
        )
        cached = _gaussian_45m_cache.get(cache_key, _GAUSSIAN_45M_CACHE_MISS)
        if cached is not _GAUSSIAN_45M_CACHE_MISS:
            _gaussian_45m_cache.move_to_end(cache_key)
            return cast(Tuple[np.ndarray, np.ndarray, np.ndarray], cached)

        result = (nan_map, nan_map.copy(), invalid)
        k = 3                      # 3 x 15m = 45m
        tf_sec = 2700
        max_bars = int(cfg.GAUSSIAN_45M_MAX_BARS)
        if len(ts) >= k and not np.any(np.diff(ts) <= 0):
            bid = ts // tf_sec
            uniq, first, counts = np.unique(bid, return_index=True, return_counts=True)
            # The LAST bucket may simply still be developing (its close time lies
            # after the last closed 15m close) — drop it, do not treat it as a gap.
            last_j = len(uniq) - 1
            if (int(uniq[last_j]) + 1) * tf_sec > int(ts[-1]) + 900:
                last_j -= 1
            complete: List[bool] = []
            for f, cnt in zip(first, counts):
                if cnt != k:
                    complete.append(False)
                    continue
                seg = ts[f: f + k]
                complete.append(bool(seg[-1] - seg[0] == (k - 1) * 900))
            sel: List[int] = []
            for j in range(last_j, -1, -1):
                if not complete[j]:
                    break
                if sel and uniq[j] != uniq[sel[-1]] - 1:
                    break
                sel.append(j)
                if len(sel) >= max_bars:
                    break
            if sel and len(sel) >= int(cfg.GAUSSIAN_45M_MIN_BARS):
                sel.reverse()
                rows: List[Tuple[int, float, float, float, float]] = []
                bad = False
                for j in sel:
                    f = int(first[j])
                    sl = slice(f, f + k)
                    bo, bh, bl, bc = o[f], float(np.max(h[sl])), float(np.min(l[sl])), c[f + k - 1]
                    if not all(np.isfinite(x) and x > 0 for x in (bo, bh, bl, bc)) or not (bl <= bo <= bh and bl <= bc <= bh):
                        bad = True
                        break
                    rows.append((int(ts[f]), float(bo), bh, bl, float(bc)))
                if not bad and rows:
                    a = np.array(rows, dtype=np.float64)
                    b_ts = a[:, 0].astype(np.int64)
                    b_h, b_l, b_c = a[:, 2], a[:, 3], a[:, 4]
                    if cfg.GAUSSIAN_SOURCE == 'hl2':
                        src45 = (b_h + b_l) / 2.0
                    elif cfg.GAUSSIAN_SOURCE == 'hlc3':
                        src45 = (b_h + b_l + b_c) / 3.0
                    else:
                        src45 = b_c
                    g = calculate_gaussian_trend_numpy(
                        b_h, b_l, b_c, src45,
                        cfg.GAUSSIAN_PRESET, cfg.GAUSSIAN_LENGTH, cfg.GAUSSIAN_POLES,
                        cfg.GAUSSIAN_ATR_LENGTH, cfg.GAUSSIAN_FIXED_MULTIPLIER,
                        cfg.GAUSSIAN_ADAPTIVE_WIDTH, cfg.GAUSSIAN_EFFICIENCY_LENGTH,
                        cfg.GAUSSIAN_TREND_MULTIPLIER, cfg.GAUSSIAN_CHOP_MULTIPLIER,
                        cfg.GAUSSIAN_EFFICIENCY_SMOOTH,
                    )
                    line45, close45, valid45 = g['trend_line'], b_c, g['valid']
                    # Map each 15m candle to the last 45m bar CLOSED at its close time.
                    idx = np.searchsorted(b_ts, ts_all - 1800, side="right") - 1
                    ok = idx >= 0
                    idx_c = np.clip(idx, 0, len(b_ts) - 1)
                    expected_bucket = (ts_all + 900) // tf_sec - 1
                    fresh = ok & ((b_ts[idx_c] // tf_sec) == expected_bucket)
                    line_map = np.where(fresh, line45[idx_c], np.nan)
                    close_map = np.where(fresh, close45[idx_c], np.nan)
                    valid_map = fresh & valid45[idx_c]
                    valid_map[end + 1:] = False      # never serve the forming 15m candle
                    line_map[end + 1:] = np.nan
                    close_map[end + 1:] = np.nan
                    result = (line_map, close_map, valid_map)
        _gaussian_45m_cache[cache_key] = result
        if len(_gaussian_45m_cache) > _GAUSSIAN_45M_CACHE_MAXSIZE:
            _gaussian_45m_cache.popitem(last=False)
        return result
    except Exception as e:
        logger.error(f"45m Gaussian maps failed: {e}", exc_info=True)
        return nan_map, nan_map.copy(), invalid

def calculate_rsi_guard_numpy(close: np.ndarray, rsi_len: int, kalman_len: int, ema_len: int) -> Tuple[np.ndarray, np.ndarray]:
    try:
        if close is None or len(close) < rsi_len + kalman_len + ema_len:
            default_len = len(close) if close is not None else 1
            logger.warning(
                f"RSI Guard: Insufficient data (len={default_len}, "
                f"required={rsi_len + kalman_len + ema_len})"
            )
            return (np.full(default_len, np.nan, dtype=np.float64),
                    np.full(default_len, np.nan, dtype=np.float64))

        rsi = calculate_rsi_core(close, rsi_len)
        smooth_rsi = kalman_loop(rsi, kalman_len, 0.01, 0.1)
        rsi_ema = ema_loop_pine(smooth_rsi, float(ema_len))
        smooth_rsi = sanitize_array_numba(smooth_rsi, np.nan)
        rsi_ema    = sanitize_array_numba(rsi_ema, np.nan)

        return smooth_rsi, rsi_ema

    except Exception as e:
        logger.error(f"RSI Guard calculation failed: {e}")
        default_len = len(close) if close is not None else 1
        return (np.full(default_len, np.nan, dtype=np.float64),
                np.full(default_len, np.nan, dtype=np.float64))

def calculate_momentum_oscillator_numpy(high: np.ndarray, low: np.ndarray, close: np.ndarray, length: int) -> np.ndarray:
    """AlgoAlpha Momentum Oscillator (vf) — exact port of the Pine indicator.

    Zero line = 0: vf > 0 is bullish momentum, vf < 0 bearish. NaN until the
    window has warmed up (about 2 x length bars); callers must treat NaN as
    "abstain", never as a pass.
    """
    try:
        if close is None or len(close) == 0:
            raise ValueError("Empty input arrays")
        h = np.ascontiguousarray(high, dtype=np.float64)
        l = np.ascontiguousarray(low, dtype=np.float64)
        c = np.ascontiguousarray(close, dtype=np.float64)

        vf = momentum_oscillator_core(h, l, c, int(length))
        return sanitize_array_numba(vf, np.nan)
    except Exception as e:
        logger.error(f"Momentum Oscillator calculation failed: {e}", exc_info=True)
        default_len = len(close) if close is not None else 1
        return np.full(default_len, np.nan, dtype=np.float64)

def warmup_if_needed() -> None:
    """Hybrid warmup with comprehensive coverage & better logging"""

    if aot_bridge.is_using_aot() or getattr(cfg, 'SKIP_WARMUP', False):
        reason = ("AOT active" if aot_bridge.is_using_aot() else
                  "Explicitly disabled")
        logger.info(f"🚨 Skipping JIT warmup ({reason})")
        if aot_bridge.is_using_aot():
            logger.debug("Native library status: Operational (Zero-warmup mode)")
        return

    logger.info("🔥 AOT not found. Warming up JIT (core indicators)...")
    warmup_start = time.time()
    
    try:
        test_data = np.random.random(150).astype(np.float64) * 1000.0
        
        now_ts = int(time.time())
        test_ts = np.arange(now_ts - (150 * 900), now_ts, 900, dtype=np.int64)
        
        _ = aot_bridge.ema_loop(test_data, 7.0)
        _ = aot_bridge.ema_loop_alpha(test_data, 0.2)
        _ = aot_bridge.ema_loop_pine(test_data, 7.0) 
        _ = aot_bridge.calculate_ppo_core(test_data, 7, 16, 5)
        _ = aot_bridge.calculate_rsi_core(test_data, 21)
        _ = aot_bridge.rolling_mean_numba(test_data, 14)
        _ = aot_bridge.kalman_loop(test_data, 10, 0.1, 0.01)
        _ = aot_bridge.rolling_min_max_numba(test_data, 23)
        _ = aot_bridge.calculate_atr_rma(test_data, test_data * 0.8, test_data, 5)
        _ = aot_bridge.calculate_adx_core(test_data, test_data * 0.8, test_data * 0.9, 14, 14)
        _ = aot_bridge.vwap_daily_loop_safe(test_data, test_data, test_ts)
        _ = aot_bridge.sanitize_array_numba(test_data, 50.0)
        _ = aot_bridge.percentile_rank_numba(test_data, 75, 50, 10, False)
        _ = aot_bridge.dynamic_flow_direction_loop(test_data, test_data, test_data * 0.01, 1.0) 
        _ = aot_bridge.smoothrng_loop(test_data, 22, 9.0)
        _ = aot_bridge.range_filter_loop(test_data, test_data * 0.01)
        _ = aot_bridge.gaussian_filter_loop(test_data, 14, 4)
        _ = aot_bridge.efficiency_ratio_loop(test_data, 10)
        _ = aot_bridge.gaussian_trend_line_loop(test_data, test_data * 1.01, test_data * 0.99)
        _ = aot_bridge.momentum_oscillator_core(test_data, test_data * 0.8, test_data, 10)
        _ = aot_bridge.auto_trendline_loop(test_data, test_data * 0.8, test_data * 0.9, 5)

        warmup_elapsed = time.time() - warmup_start
        logger.info(f"✅ JIT warmup complete ({warmup_elapsed:.2f}s)")

    except Exception as e:
        warmup_elapsed = time.time() - warmup_start
        logger.warning(f"🚫 Warmup failed (non-fatal, {warmup_elapsed:.2f}s): {e}")

def calculate_pivot_levels_numpy(high: np.ndarray, low: np.ndarray, close: np.ndarray, timestamps_daily: np.ndarray, timestamps_15m: np.ndarray, reference_time: int) -> Dict[str, float]:   
    piv = {k: 0.0 for k in ["P", "R1", "R2", "R3", "S1", "S2", "S3"]}
    
    try:
        if len(timestamps_daily) < 2:
            logger.warning("Pivot calc: insufficient data (< 2 daily candles)")
            return piv

        if np.any(np.isnan(high)) or np.any(np.isnan(low)) or np.any(np.isnan(close)):
            logger.warning("Pivot calc: NaN values in OHLC")
            return piv

        is_complete, reason = is_previous_day_complete(
            timestamps_15m,  # Use 15m for validation
            reference_time,
            
            min_candles=cfg.MIN_CANDLES_PER_DAY,
            buffer_seconds=cfg.DAILY_RESET_BUFFER_SEC
        )
        
        if not is_complete:
            if cfg.DEBUG_MODE:
                logger.debug(f"Pivot calc skipped: {reason}")
            return piv

        days = timestamps_daily // 86400
        current_day_number = reference_time // 86400
        # Strictly yesterday (UTC), exactly like _find_closed_daily_candle() used by CPR:
        # a missing daily candle must fail closed (zero pivots), never fall back to an older day.
        yesterday_day_number = current_day_number - 1

        yesterday_mask = (days == yesterday_day_number)
        if not np.any(yesterday_mask):
            logger.warning(f"No daily candle for day #{yesterday_day_number}")
            return piv

        yesterday_high = high[yesterday_mask]
        yesterday_low = low[yesterday_mask]
        yesterday_close = close[yesterday_mask]

        if len(yesterday_high) == 0:
            logger.warning("No candles for pivot day")
            return piv

        H_prev = np.max(yesterday_high)
        L_prev = np.min(yesterday_low)
        C_prev = yesterday_close[-1]
        rng_prev = H_prev - L_prev
        
        if rng_prev < 1e-8:
            logger.warning(f"Invalid pivot range: {rng_prev}")
            return piv

        P = (H_prev + L_prev + C_prev) / 3.0
        piv.update({
            "P": P,
            "R1": P + rng_prev * 0.382,
            "R2": P + rng_prev * 0.618,
            "R3": P + rng_prev,
            "S1": P - rng_prev * 0.382,
            "S2": P - rng_prev * 0.618,
            "S3": P - rng_prev,
        })

        if cfg.DEBUG_MODE:
            logger.debug(
                f"✅ Pivots calculated | H={H_prev:.2f} L={L_prev:.2f} "
                f"C={C_prev:.2f} | P={P:.2f}"
            )

    except Exception as e:
        logger.error(f"Pivot calculation failed: {e}", exc_info=True)

    for k, val in piv.items():
        if np.isnan(val) or np.isinf(val) or val <= 0:
            logger.warning(f"Invalid pivot {k}: {val}, reset to 0.0")
            piv[k] = 0.0

    return piv

def calculate_gate_indicators_numpy(data_15m: Dict[str, np.ndarray], data_5m: Dict[str, np.ndarray], data_daily: Optional[Dict[str, np.ndarray]], reference_time: int) -> Optional[Dict[str, np.ndarray]]:
    """Cheap indicators needed ONLY for the main buy/sell gate."""
    try:
        close_15m = data_15m["close"]
        close_5m = data_5m["close"]
        n_15m = len(close_15m)
        n_5m = len(close_5m)

        ok, msg = _validate_ohlc_arrays(data_15m, n_15m)
        if not ok:
            logger.error(f"Gate indicators: 15m OHLC validation failed — {msg}")
            return None

        ok, msg = _validate_ohlc_arrays(data_5m, n_5m)
        if not ok:
            logger.error(f"Gate indicators: 5m OHLC validation failed — {msg}")
            return None

        results: Dict[str, Any] = {}

        # ── Trend: RMA 50/200 ──
        results['rma50_15'] = calculate_rma_numpy(close_15m, cfg.RMA_50_PERIOD)
        results['rma200_5'] = calculate_rma_numpy(close_5m, cfg.RMA_200_PERIOD)

        # ── Gaussian Filter Trend (QuantAlgo) — replaces the old Ichimoku 9/26/52/26 cloud vote ──
        if cfg.GAUSSIAN_TREND_ENABLED:
            if cfg.GAUSSIAN_SOURCE == 'hl2':
                _gauss_src = (data_15m["high"] + data_15m["low"]) / 2.0
            elif cfg.GAUSSIAN_SOURCE == 'hlc3':
                _gauss_src = (data_15m["high"] + data_15m["low"] + close_15m) / 3.0
            else:
                _gauss_src = close_15m
            _gauss = calculate_gaussian_trend_numpy(
                data_15m["high"], data_15m["low"], close_15m, _gauss_src,
                cfg.GAUSSIAN_PRESET, cfg.GAUSSIAN_LENGTH, cfg.GAUSSIAN_POLES,
                cfg.GAUSSIAN_ATR_LENGTH, cfg.GAUSSIAN_FIXED_MULTIPLIER,
                cfg.GAUSSIAN_ADAPTIVE_WIDTH, cfg.GAUSSIAN_EFFICIENCY_LENGTH,
                cfg.GAUSSIAN_TREND_MULTIPLIER, cfg.GAUSSIAN_CHOP_MULTIPLIER,
                cfg.GAUSSIAN_EFFICIENCY_SMOOTH,
            )
            results['gaussian_trend_dir_15'] = _gauss['trend_dir']
            results['gaussian_valid_15'] = _gauss['valid']
            results['gaussian_line_15'] = _gauss['trend_line']
        else:
            results['gaussian_trend_dir_15'] = np.zeros(n_15m, dtype=np.int32)
            results['gaussian_valid_15'] = np.zeros(n_15m, dtype=bool)
            results['gaussian_line_15'] = np.full(n_15m, np.nan, dtype=np.float64)

        # ── 45m Gaussian common filter maps (togglable; last CLOSED 45m bar, colour ignored) ──
        if cfg.ENABLE_GAUSSIAN_45M_COMMON_FILTER:
            (_g45_line, _g45_close, _g45_valid) = calculate_gaussian_45m_maps_numpy(data_15m, reference_time)
            results['gaussian45_line_15'] = _g45_line
            results['gaussian45_close_15'] = _g45_close
            results['gaussian45_valid_15'] = _g45_valid
        else:
            results['gaussian45_line_15'] = np.full(n_15m, np.nan, dtype=np.float64)
            results['gaussian45_close_15'] = np.full(n_15m, np.nan, dtype=np.float64)
            results['gaussian45_valid_15'] = np.zeros(n_15m, dtype=bool)

        # ── Ichimoku cloud (cloud-cross alerts + alternate bias header) ──
        # Same BIAS_ICHIMOKU_* periods as the alternate bias header in macd_unified.py.
        if cfg.ICHIMOKU_CLOUD_ENABLED:
            ichimoku = calculate_ichimoku_numpy(
                data_15m["high"], data_15m["low"], close_15m,
                cfg.BIAS_ICHIMOKU_CONVERSION_PERIODS,
                cfg.BIAS_ICHIMOKU_BASE_PERIODS,
                cfg.BIAS_ICHIMOKU_SPANB_PERIODS,
                cfg.BIAS_ICHIMOKU_DISPLACEMENT,
            )
            results['ichimoku_cloud_upper'] = ichimoku['cloud_upper']
            results['ichimoku_cloud_lower'] = ichimoku['cloud_lower']
            results['ichimoku_future_green'] = ichimoku['future_green']
            results['ichimoku_future_red'] = ichimoku['future_red']
        else:
            nan_arr = np.full(n_15m, np.nan, dtype=np.float64)
            bool_arr = np.zeros(n_15m, dtype=bool)
            results['ichimoku_cloud_upper'] = nan_arr.copy()
            results['ichimoku_cloud_lower'] = nan_arr.copy()
            results['ichimoku_future_green'] = bool_arr.copy()
            results['ichimoku_future_red'] = bool_arr.copy()

        # ── Tenkan/Kijun (23/65 — Tenkan/Kijun cross alerts only; the TK guard was removed) ──
        # Separate lengths from the Ichimoku cloud above (TK 23/65 vs cloud 9/26/52/26); own config keys.
        if cfg.ENABLE_TK_CONVERSION_CROSS or cfg.ENABLE_KIJUN_CROSS:
            _, hh_tk_conv = rolling_min_max_numba(data_15m["high"], cfg.ICHIMOKU_TK_CONVERSION_PERIODS)
            ll_tk_conv, _ = rolling_min_max_numba(data_15m["low"], cfg.ICHIMOKU_TK_CONVERSION_PERIODS)
            results['ichimoku_conversion_line'] = (hh_tk_conv + ll_tk_conv) / 2.0

            _, hh_tk_base = rolling_min_max_numba(data_15m["high"], cfg.ICHIMOKU_TK_BASE_PERIODS)
            ll_tk_base, _ = rolling_min_max_numba(data_15m["low"], cfg.ICHIMOKU_TK_BASE_PERIODS)
            results['ichimoku_base_line'] = (hh_tk_base + ll_tk_base) / 2.0
        else:
            nan_arr_tk = np.full(n_15m, np.nan, dtype=np.float64)
            results['ichimoku_conversion_line'] = nan_arr_tk.copy()
            results['ichimoku_base_line'] = nan_arr_tk.copy()

        # ── Volatility: ATR + ADX ──
        results['atr_short'] = calculate_atr_rma(
            data_15m["high"], data_15m["low"], data_15m["close"], cfg.ATR_SHORT
        )
        results['atr_long'] = calculate_atr_rma(
            data_15m["high"], data_15m["low"], data_15m["close"], cfg.ATR_LONG
        )
        results['adx'] = calculate_adx_core(
            data_15m["high"], data_15m["low"], data_15m["close"],
            cfg.ADX_DI_LENGTH, cfg.ADX_SMOOTHING_LENGTH
        )

        ok, msg = _validate_atr_arrays(results['atr_short'], results['atr_long'], n_15m)
        if not ok:
            logger.warning(f"Gate indicators: ATR validation — {msg}")

        # ── Volume EMA (used by CPR bypass) ──
        results['volume_ema'] = calculate_volume_ema_numpy(
            data_15m["volume"], cfg.VOLUME_EMA_LENGTH
        )

        # ── Trend gates ─
        if cfg.ENABLE_PPO_GATE:
            pg, pgs = calculate_ppo_numpy(
                close_15m, cfg.PPO_GATE_FAST, cfg.PPO_GATE_SLOW, cfg.PPO_GATE_SIGNAL
            )
            results['ppo_gate'] = pg
            results['ppo_gate_signal'] = pgs
        else:
            results['ppo_gate'] = np.full(n_15m, np.nan, dtype=np.float64)
            results['ppo_gate_signal'] = np.full(n_15m, np.nan, dtype=np.float64)

        if cfg.RSI_GUARD_ENABLED:
            rgs, rge = calculate_rsi_guard_numpy(
                close_15m, cfg.RSI_GUARD_RSI_LEN,
                cfg.RSI_GUARD_KALMAN_LEN, cfg.RSI_GUARD_EMA_LEN
            )
            results['rsi_guard_smooth'] = rgs
            results['rsi_guard_ema'] = rge
        else:
            results['rsi_guard_smooth'] = np.full(n_15m, np.nan, dtype=np.float64)
            results['rsi_guard_ema'] = np.full(n_15m, np.nan, dtype=np.float64)

        # ── Momentum Oscillator (AlgoAlpha) — third oscillator-group vote, replaces the TK guard ──
        if cfg.MOMENTUM_OSCILLATOR_ENABLED:
            results['momentum_osc'] = calculate_momentum_oscillator_numpy(
                data_15m["high"], data_15m["low"], close_15m, cfg.MOMENTUM_OSCILLATOR_LENGTH
            )
        else:
            results['momentum_osc'] = np.full(n_15m, np.nan, dtype=np.float64)

        # RMA fast leg (15m) is still needed by the RMA-cloud momentum vote.
        if cfg.RMA_CLOUD_ENABLED or cfg.ENABLE_RMA_CLOUD_MOMENTUM_VOTE:
            results['rma_cloud_fast_15'] = calculate_rma_numpy(close_15m, cfg.RMA_CLOUD_FAST_PERIOD)
        else:
            results['rma_cloud_fast_15'] = np.full(n_15m, np.nan, dtype=np.float64)

        # ── RMA Cloud (5m): RMA fast vs RMA slow, both on 5m closes ──
        if cfg.RMA_CLOUD_ENABLED:
            results['rma_cloud_fast_5m'] = calculate_rma_numpy(close_5m, cfg.RMA_CLOUD_FAST_PERIOD)
            results['rma_cloud_slow_5m'] = calculate_rma_numpy(close_5m, cfg.RMA_50_PERIOD)
        else:
            results['rma_cloud_fast_5m'] = np.full(len(close_5m), np.nan, dtype=np.float64)
            results['rma_cloud_slow_5m'] = np.full(len(close_5m), np.nan, dtype=np.float64)

        # ── Cirrus Cloud (5m) — one of the cloud-group votes ──
        if cfg.CIRRUS_CLOUD_ENABLED:
            _cirrus = calculate_cirrus_cloud_numpy(
                close_5m, cfg.CIRRUS_X1, cfg.CIRRUS_X2, cfg.CIRRUS_X3, cfg.CIRRUS_X4,
                cfg.CIRRUS_MIN_GAP_PCT
            )
            results['cirrus_trend_up_5m'] = _cirrus['trend_up']
            results['cirrus_trend_dn_5m'] = _cirrus['trend_dn']
            results['cirrus_valid_5m'] = _cirrus['valid']
            # Top / bottom of the two Cirrus lines (used by the Cirrus cross alert).
            results['cirrus_top_5m'] = np.where(
                _cirrus['valid'], np.maximum(_cirrus['filtx1'], _cirrus['filtx12']), np.nan)
            results['cirrus_bot_5m'] = np.where(
                _cirrus['valid'], np.minimum(_cirrus['filtx1'], _cirrus['filtx12']), np.nan)
        else:
            results['cirrus_trend_up_5m'] = np.zeros(len(close_5m), dtype=bool)
            results['cirrus_trend_dn_5m'] = np.zeros(len(close_5m), dtype=bool)
            results['cirrus_valid_5m'] = np.zeros(len(close_5m), dtype=bool)
            results['cirrus_top_5m'] = np.full(len(close_5m), np.nan, dtype=np.float64)
            results['cirrus_bot_5m'] = np.full(len(close_5m), np.nan, dtype=np.float64)

        # ── Cirrus Cloud on 15m closes (only for the Cirrus cross alert when CIRRUS_CROSS_TF is 15m) ──
        if cfg.CIRRUS_CLOUD_ENABLED and cfg.ENABLE_CIRRUS_CROSS_ALERT and cfg.CIRRUS_CROSS_TF == "15m":
            _cirrus_15 = calculate_cirrus_cloud_numpy(
                close_15m, cfg.CIRRUS_X1, cfg.CIRRUS_X2, cfg.CIRRUS_X3, cfg.CIRRUS_X4,
                cfg.CIRRUS_MIN_GAP_PCT
            )
            results['cirrus_up_15'] = _cirrus_15['trend_up']
            results['cirrus_dn_15'] = _cirrus_15['trend_dn']
            results['cirrus_valid_15'] = _cirrus_15['valid']
            results['cirrus_top_15'] = np.where(
                _cirrus_15['valid'], np.maximum(_cirrus_15['filtx1'], _cirrus_15['filtx12']), np.nan)
            results['cirrus_bot_15'] = np.where(
                _cirrus_15['valid'], np.minimum(_cirrus_15['filtx1'], _cirrus_15['filtx12']), np.nan)
        else:
            results['cirrus_up_15'] = np.zeros(n_15m, dtype=bool)
            results['cirrus_dn_15'] = np.zeros(n_15m, dtype=bool)
            results['cirrus_valid_15'] = np.zeros(n_15m, dtype=bool)
            results['cirrus_top_15'] = np.full(n_15m, np.nan, dtype=np.float64)
            results['cirrus_bot_15'] = np.full(n_15m, np.nan, dtype=np.float64)

        # ── Dynamic Flow Ribbon (BigBeluga) — third cloud-group trend gate ──
        if cfg.DYNAMIC_FLOW_RIBBON_ENABLED:
            results['dynamic_flow_trend_15'], results['dynamic_flow_line_15'] = calculate_dynamic_flow_ribbon_numpy(
                data_15m["high"], data_15m["low"], close_15m,
                cfg.DYNAMIC_FLOW_FACTOR, cfg.DYNAMIC_FLOW_BASIS_LENGTH, cfg.DYNAMIC_FLOW_DIST_LENGTH
            )
        else:
            results['dynamic_flow_trend_15'] = np.full(n_15m, np.nan, dtype=np.float64)
            results['dynamic_flow_line_15'] = np.full(n_15m, np.nan, dtype=np.float64)

        # ── 5m versions of Ichimoku + Dynamic Flow ────────────────────────────
        # Ichimoku (cloud / TK / kijun) is controlled by ICHIMOKU_CROSS_ALERT_TF.
        # Dynamic Flow is controlled by CROSS_ALERT_TF.
        # They are independent so you can run Ichimoku on 15m while Dynamic Flow stays on 5m (or vice-versa).
        close_5m = data_5m["close"]
        n_5m = len(close_5m)

        _need_5m_ichimoku = (
            getattr(cfg, "ICHIMOKU_CROSS_ALERT_TF", "5m") == "5m"
            and (
                cfg.ENABLE_CLOUD_CROSS_ALERT
                or cfg.ENABLE_TK_CONVERSION_CROSS
                or cfg.ENABLE_KIJUN_CROSS
            )
        )
        _need_5m_df = (
            getattr(cfg, "CROSS_ALERT_TF", "5m") == "5m"
            and cfg.ENABLE_DYNAMIC_FLOW_CROSS_ALERT
        )
        if _need_5m_ichimoku:
            if cfg.ICHIMOKU_CLOUD_ENABLED or cfg.ENABLE_CLOUD_CROSS_ALERT:
                ichimoku_5m = calculate_ichimoku_numpy(
                    data_5m["high"], data_5m["low"], close_5m,
                    cfg.BIAS_ICHIMOKU_CONVERSION_PERIODS,
                    cfg.BIAS_ICHIMOKU_BASE_PERIODS,
                    cfg.BIAS_ICHIMOKU_SPANB_PERIODS,
                    cfg.BIAS_ICHIMOKU_DISPLACEMENT,
                )
                results['ichimoku_cloud_upper_5m'] = ichimoku_5m['cloud_upper']
                results['ichimoku_cloud_lower_5m'] = ichimoku_5m['cloud_lower']
            else:
                results['ichimoku_cloud_upper_5m'] = np.full(n_5m, np.nan, dtype=np.float64)
                results['ichimoku_cloud_lower_5m'] = np.full(n_5m, np.nan, dtype=np.float64)

            if cfg.ENABLE_TK_CONVERSION_CROSS or cfg.ENABLE_KIJUN_CROSS:
                _, hh_tk_conv_5 = rolling_min_max_numba(data_5m["high"], cfg.ICHIMOKU_TK_CONVERSION_PERIODS)
                ll_tk_conv_5, _ = rolling_min_max_numba(data_5m["low"], cfg.ICHIMOKU_TK_CONVERSION_PERIODS)
                results['ichimoku_conversion_line_5m'] = (hh_tk_conv_5 + ll_tk_conv_5) / 2.0

                _, hh_tk_base_5 = rolling_min_max_numba(data_5m["high"], cfg.ICHIMOKU_TK_BASE_PERIODS)
                ll_tk_base_5, _ = rolling_min_max_numba(data_5m["low"], cfg.ICHIMOKU_TK_BASE_PERIODS)
                results['ichimoku_base_line_5m'] = (hh_tk_base_5 + ll_tk_base_5) / 2.0
            else:
                results['ichimoku_conversion_line_5m'] = np.full(n_5m, np.nan, dtype=np.float64)
                results['ichimoku_base_line_5m'] = np.full(n_5m, np.nan, dtype=np.float64)
        else:
            results['ichimoku_cloud_upper_5m'] = np.full(n_5m, np.nan, dtype=np.float64)
            results['ichimoku_cloud_lower_5m'] = np.full(n_5m, np.nan, dtype=np.float64)
            results['ichimoku_conversion_line_5m'] = np.full(n_5m, np.nan, dtype=np.float64)
            results['ichimoku_base_line_5m'] = np.full(n_5m, np.nan, dtype=np.float64)

        if _need_5m_df and (cfg.DYNAMIC_FLOW_RIBBON_ENABLED or cfg.ENABLE_DYNAMIC_FLOW_CROSS_ALERT):
            results['dynamic_flow_trend_5m'], results['dynamic_flow_line_5m'] = calculate_dynamic_flow_ribbon_numpy(
                data_5m["high"], data_5m["low"], close_5m,
                cfg.DYNAMIC_FLOW_FACTOR, cfg.DYNAMIC_FLOW_BASIS_LENGTH, cfg.DYNAMIC_FLOW_DIST_LENGTH
            )
        else:
            results['dynamic_flow_trend_5m'] = np.full(n_5m, np.nan, dtype=np.float64)
            results['dynamic_flow_line_5m'] = np.full(n_5m, np.nan, dtype=np.float64)

        # ── 5m Momentum Oscillator (only for the Momentum cross alert on 5m) ──
        if (cfg.ENABLE_MOMENTUM_CROSS_ALERT and cfg.MOMENTUM_OSCILLATOR_ENABLED
                and cfg.MOMENTUM_CROSS_TF == "5m"):
            results['momentum_osc_5m'] = calculate_momentum_oscillator_numpy(
                data_5m["high"], data_5m["low"], close_5m, cfg.MOMENTUM_OSCILLATOR_LENGTH
            )
        else:
            results['momentum_osc_5m'] = np.full(n_5m, np.nan, dtype=np.float64)

        # ── 5m Gaussian Filter Trend (only for the Gaussian cross alert on 5m) ──
        if (cfg.ENABLE_GAUSSIAN_CROSS_ALERT and cfg.GAUSSIAN_TREND_ENABLED
                and cfg.GAUSSIAN_CROSS_TF == "5m"):
            if cfg.GAUSSIAN_SOURCE == 'hl2':
                _gauss_src_5m = (data_5m["high"] + data_5m["low"]) / 2.0
            elif cfg.GAUSSIAN_SOURCE == 'hlc3':
                _gauss_src_5m = (data_5m["high"] + data_5m["low"] + close_5m) / 3.0
            else:
                _gauss_src_5m = close_5m
            _gauss_5m = calculate_gaussian_trend_numpy(
                data_5m["high"], data_5m["low"], close_5m, _gauss_src_5m,
                cfg.GAUSSIAN_PRESET, cfg.GAUSSIAN_LENGTH, cfg.GAUSSIAN_POLES,
                cfg.GAUSSIAN_ATR_LENGTH, cfg.GAUSSIAN_FIXED_MULTIPLIER,
                cfg.GAUSSIAN_ADAPTIVE_WIDTH, cfg.GAUSSIAN_EFFICIENCY_LENGTH,
                cfg.GAUSSIAN_TREND_MULTIPLIER, cfg.GAUSSIAN_CHOP_MULTIPLIER,
                cfg.GAUSSIAN_EFFICIENCY_SMOOTH,
            )
            results['gaussian_trend_dir_5m'] = _gauss_5m['trend_dir']
            results['gaussian_valid_5m'] = _gauss_5m['valid']
            results['gaussian_line_5m'] = _gauss_5m['trend_line']
        else:
            results['gaussian_trend_dir_5m'] = np.zeros(n_5m, dtype=np.int32)
            results['gaussian_valid_5m'] = np.zeros(n_5m, dtype=bool)
            results['gaussian_line_5m'] = np.full(n_5m, np.nan, dtype=np.float64)

        if cfg.ENABLE_VWAP:
            results['vwap_gate'] = calculate_vwap_numpy(
                data_15m["high"], data_15m["low"], close_15m,
                data_15m["volume"], data_15m["timestamp"]
            )
        else:
            results['vwap_gate'] = np.full(n_15m, np.nan, dtype=np.float64)

        # ── CPR (daily) ──
        if cfg.ENABLE_CPR and data_daily is not None:
            try:
                d_high, d_low, d_close, d_ts = _find_closed_daily_candle(
                    data_daily, reference_time
                )
                _pivot = (d_high + d_low + d_close) / 3.0
                _bc = (d_high + d_low) / 2.0
                _tc = (_pivot - _bc) + _pivot
                results['nr_cpr'] = abs(_tc - _bc)
                results['cpr_ok'] = results['nr_cpr'] < (d_close * cfg.CPR_THRESHOLD_PCT)
                results['prev_day_close'] = d_close
            except CprNotReadyError as e:
                logger.debug(f"CPR not ready: {e}")
                results['nr_cpr'] = float('nan')
                results['cpr_ok'] = False
            except ValueError as e:
                logger.warning(f"CPR skipped — bad candle: {e}")
                results['nr_cpr'] = float('nan')
                results['cpr_ok'] = False
            except Exception as e:
                logger.error(f"CPR unexpected error: {e}", exc_info=True)
                results['nr_cpr'] = float('nan')
                results['cpr_ok'] = False
        elif not cfg.ENABLE_CPR:
            results['nr_cpr'] = float('nan')
            results['cpr_ok'] = True
        else:
            logger.warning("CPR gate: ENABLE_CPR=True but data_daily is None")
            results['nr_cpr'] = float('nan')
            results['cpr_ok'] = False

        # Sanitize
        for key in ('rma50_15', 'rma200_5', 'adx', 'atr_short', 'atr_long',
                    'ppo_gate', 'ppo_gate_signal', 'rsi_guard_smooth',
                    'rsi_guard_ema', 'volume_ema', 'rma_cloud_fast_15', 'vwap_gate',
                    'momentum_osc'):
            arr = results[key]
            if np.any(np.isinf(arr)):
                results[key] = np.clip(arr, -Constants.INFINITY_CLAMP, Constants.INFINITY_CLAMP)

        return results

    except Exception as e:
        logger.error(f"calculate_gate_indicators_numpy failed: {e}", exc_info=True)
        return None

def calculate_alert_indicators_numpy(data_15m: Dict[str, np.ndarray], data_5m: Dict[str, np.ndarray], data_daily: Optional[Dict[str, np.ndarray]], reference_time: int) -> Optional[Dict[str, np.ndarray]]:
    """Expensive indicators needed ONLY when a pair passes the main gate."""
    try:
        close_15m = data_15m["close"]
        n_15m = len(close_15m)

        results: Dict[str, Any] = {}

        # PPO (fast) — used by alert triggers
        ppo, ppo_signal = calculate_ppo_numpy(
            close_15m, cfg.PPO_FAST, cfg.PPO_SLOW, cfg.PPO_SIGNAL
        )
        results['ppo'] = ppo
        results['ppo_signal'] = ppo_signal

        # Smooth RSI — used by alert triggers
        results['smooth_rsi'], results['smooth_rsi_ema'] = calculate_smooth_rsi_numpy(
            close_15m, cfg.SRSI_RSI_LEN, cfg.SRSI_KALMAN_LEN, cfg.SRSI_EMA_LEN
        )
        # VWAP — used by VWAP alerts
        if cfg.ENABLE_VWAP:
            results['vwap'] = calculate_vwap_numpy(
                data_15m["high"], data_15m["low"], close_15m,
                data_15m["volume"], data_15m["timestamp"]
            )
        else:
            results['vwap'] = np.full(n_15m, np.nan, dtype=np.float64)

        if cfg.ENABLE_HIST_RMA:
            rma_fast = calculate_rma_numpy(close_15m, cfg.HIST_RMA_FAST)
            rma_slow = calculate_rma_numpy(close_15m, cfg.HIST_RMA_SLOW)
            results['hist_rma'] = rma_fast - rma_slow
        else:
            results['hist_rma'] = np.full(n_15m, np.nan, dtype=np.float64)

        if cfg.ENABLE_PIVOT and data_daily is not None:
            results['pivots'] = calculate_pivot_levels_numpy(
                data_daily["high"], data_daily["low"], data_daily["close"],
                data_daily["timestamp"], data_15m["timestamp"], reference_time
            )
        else:
            results['pivots'] = {}

        # Sanitize
        for key in ('ppo', 'ppo_signal', 'smooth_rsi', 'smooth_rsi_ema', 'hist_rma'):
            arr = results[key]
            if np.any(np.isinf(arr)):
                results[key] = np.clip(arr, -Constants.INFINITY_CLAMP, Constants.INFINITY_CLAMP)

        return results

    except Exception as e:
        logger.error(f"calculate_alert_indicators_numpy failed: {e}", exc_info=True)
        return None

def _normalize_samples(raw: List[Any]) -> List[List[float]]:
    """Accepts either the new [ts, value] format or the old bare-float format
    (pre-migration Redis payloads). Old entries get ts=0 so the staleness
    prune below drops them on the next run instead of crashing on them."""
    out: List[List[float]] = []
    for item in raw:
        if isinstance(item, (list, tuple)) and len(item) == 2:
            out.append([item[0], item[1]])
        elif isinstance(item, (int, float)):
            out.append([0, item])
    return out

def _prune_stale_samples(samples: List[List[float]], max_age_sec: int, now_ts: int) -> List[List[float]]:
    if max_age_sec <= 0:
        return samples
    return [s for s in samples if (now_ts - s[0]) <= max_age_sec]

def _percentile_rank(value: float, history: List[float]) -> float:
    if not history:
        return 0.5
    less = sum(1 for h in history if h < value)
    equal = sum(1 for h in history if h == value)
    return (less + 0.5 * equal) / len(history)

@dataclass(slots=True)
class OrderBlock:
    index: int
    top: float
    bottom: float
    is_demand: bool
    is_internal: bool = False 
    break_bar: int = -1   # bar whose close broke the pivot and so CREATED the zone (-1 = unknown)

def find_pine_ob(parsed_h, parsed_l, break_idx, pivot_idx, is_bullish_break):
    """LuxAlgo SMC storeOrdeBlock(): scan parsedLows (bullish) / parsedHighs (bearish)
    over array.slice(pivotBar, breakBar) = bars [pivot_idx .. break_idx-1] (pivot bar
    INCLUDED, break bar excluded). array.indexof() returns the FIRST (oldest) match.
    The box is parsedHighs[idx] / parsedLows[idx] of that bar."""
    if break_idx <= pivot_idx:
        return None
    if is_bullish_break:
        seg = parsed_l[pivot_idx:break_idx]
        if np.all(np.isnan(seg)):
            return None
        idx = pivot_idx + int(np.nanargmin(seg))
    else:
        seg = parsed_h[pivot_idx:break_idx]
        if np.all(np.isnan(seg)):
            return None
        idx = pivot_idx + int(np.nanargmax(seg))
    return OrderBlock(
        index=idx,
        top=parsed_h[idx],
        bottom=parsed_l[idx],
        is_demand=is_bullish_break,
        is_internal=False,            # caller overrides
    )

def _pine_swings(h, l, length):
    """LuxAlgo SMC leg()/getCurrentStructure(): returns (tops, btms) as lists of
    (detection_bar, pivot_price, pivot_bar). A pivot is registered on the bar where the
    leg flips (high[size] > highest(size) -> bearish leg = pivot high; low[size] <
    lowest(size) -> bullish leg = pivot low). No left-side check, as in Pine."""
    n = len(h)
    tops = []
    btms = []
    swing_state = 0
    _, upper_arr = rolling_min_max_numba(h, length)
    lower_arr, _ = rolling_min_max_numba(l, length)
    for i in range(length, n):
        upper = upper_arr[i]
        lower = lower_arr[i]
        h_len = h[i - length]
        l_len = l[i - length]
        prev_swing_state = swing_state
        if h_len > upper:
            swing_state = 0
        elif l_len < lower:
            swing_state = 1
        if swing_state == 0 and prev_swing_state != 0:
            tops.append((i, h_len, i - length))
        elif swing_state == 1 and prev_swing_state != 1:
            btms.append((i, l_len, i - length))
    return tops, btms

def _pine_delete_order_blocks(blocks, bear_src, bull_src):
    """LuxAlgo SMC deleteOrderBlocks(): `for [index, ob] in orderBlocks` + orderBlocks.remove(index).
    The Pine loop header re-reads the array size every iteration, so after a removal the
    next element slides into `index` and is SKIPPED until the following bar. `blocks`
    is newest-first (Pine unshift order). Mitigated: bearish OB -> bear_src > top,
    bullish OB -> bull_src < bottom."""
    k = 0
    while k < len(blocks):
        ob = blocks[k]
        if (not ob.is_demand and bear_src > ob.top) or (ob.is_demand and bull_src < ob.bottom):
            del blocks[k]
        k += 1

def calculate_pine_order_blocks(o, h, l, c, atr200, ob_filter: str = 'Atr', swing_len: int = 50, internal_len: int = 5, filter_confluence: bool = False, show_iob: bool = True, iob_showlast: int = 5, show_ob: bool = True, ob_showlast: int = 5, ob_mitigation: str = 'High/Low'):
    """
    Exact Python port of the order-block part of Smart Money Concepts [LuxAlgo]
    (internal + swing structure, parsed high/low arrays, mitigation, 100-block cap).
    ob_mitigation: 'High/Low' (Pine default) or 'Close'.
    """
    n = len(h)
    if n < max(swing_len, internal_len) + 2:
        return [], []
    bar_idx = np.arange(n, dtype=np.float64)

    # Pine: volatilityMeasure = ATR(200)  or  ta.cum(ta.tr) / bar_index
    if ob_filter == 'Atr':
        volatility_measure = atr200
    else:
        prev_close = np.concatenate(([np.nan], c[:-1]))
        tr = np.maximum.reduce([h - l, np.abs(h - prev_close), np.abs(l - prev_close)])
        with np.errstate(divide='ignore', invalid='ignore'):
            volatility_measure = np.cumsum(np.nan_to_num(tr, nan=0.0)) / bar_idx
        volatility_measure[0] = np.nan

    # Pine: highVolatilityBar = (high - low) >= 2 * volatilityMeasure   (na -> false)
    # parsedHigh = highVolatilityBar ? low : high ; parsedLow = highVolatilityBar ? high : low
    with np.errstate(invalid='ignore'):
        high_vol = (h - l) >= (2.0 * volatility_measure)
    parsed_h = np.where(high_vol, l, h)
    parsed_l = np.where(high_vol, h, l)

    swing_tops, swing_btms = _pine_swings(h, l, swing_len)
    int_tops, int_btms = _pine_swings(h, l, internal_len)

    swing_top_map = {idx: (price, piv_idx) for idx, price, piv_idx in swing_tops}
    swing_btm_map = {idx: (price, piv_idx) for idx, price, piv_idx in swing_btms}
    int_top_map     = {idx: (price, piv_idx) for idx, price, piv_idx in int_tops}
    int_btm_map     = {idx: (price, piv_idx) for idx, price, piv_idx in int_btms}

    active_iobs: List[OrderBlock] = []
    active_obs: List[OrderBlock] = []

    top_y = np.nan;  top_x = -1;   top_cross = True
    btm_y = np.nan;  btm_x = -1;   btm_cross = True
    itop_y = np.nan; itop_x = -1;  itop_cross = True
    ibtm_y = np.nan; ibtm_x = -1;  ibtm_cross = True

    # --- Concordant filters (Pine: bull_concordant / bear_concordant) --------
    # The Pine source reads `math.min(close, open - low)` (NOT `math.min(close, open) - low`);
    # it is reproduced verbatim so the filter matches the indicator exactly.
    def _bull_concordant(idx: int) -> bool:
        if not filter_confluence:
            return True
        # Pine: high - math.max(close, open) > math.min(close, open - low)
        return (h[idx] - max(c[idx], o[idx])) > min(c[idx], o[idx] - l[idx])

    def _bear_concordant(idx: int) -> bool:
        if not filter_confluence:
            return True
        # Pine: high - math.max(close, open) < math.min(close, open - low)
        return (h[idx] - max(c[idx], o[idx])) < min(c[idx], o[idx] - l[idx])

    # --- Main bar loop -------------------------------------------------------
    for i in range(1, n):
        # Update confirmed swings
        if i in swing_top_map:
            top_y, top_x = swing_top_map[i]
            top_cross = True
        if i in swing_btm_map:
            btm_y, btm_x = swing_btm_map[i]
            btm_cross = True
        if i in int_top_map:
            itop_y, itop_x = int_top_map[i]
            itop_cross = True
        if i in int_btm_map:
            ibtm_y, ibtm_x = int_btm_map[i]
            ibtm_cross = True

        c_curr = c[i]
        c_prev = c[i - 1]

        # ---- Internal Bullish Structure Break (crossover close, itop_y) ----
        if (show_iob and not np.isnan(itop_y) and itop_cross
                and c_curr > itop_y and c_prev <= itop_y):
            if not np.isnan(top_y) and top_y == itop_y:
                pass                                   # Pine: top_y != itop_y
            elif _bull_concordant(i):
                itop_cross = False
                ob = find_pine_ob(parsed_h, parsed_l, i, itop_x,
                                  is_bullish_break=True)
                if ob:
                    ob.is_internal = True
                    ob.break_bar = i
                    if len(active_iobs) >= 100:
                        active_iobs.pop()
                    active_iobs.insert(0, ob)

        # ---- Internal Bearish Structure Break (crossunder close, ibtm_y) ---
        if (show_iob and not np.isnan(ibtm_y) and ibtm_cross
                and c_curr < ibtm_y and c_prev >= ibtm_y):
            if not np.isnan(btm_y) and btm_y == ibtm_y:
                pass
            elif _bear_concordant(i):
                ibtm_cross = False
                ob = find_pine_ob(parsed_h, parsed_l, i, ibtm_x,
                                  is_bullish_break=False)
                if ob:
                    ob.is_internal = True
                    ob.break_bar = i
                    if len(active_iobs) >= 100:
                        active_iobs.pop()
                    active_iobs.insert(0, ob)

        # ---- Swing Bullish Structure Break ---------------------------------
        if (show_ob and not np.isnan(top_y) and top_cross
                and c_curr > top_y and c_prev <= top_y):
            top_cross = False
            ob = find_pine_ob(parsed_h, parsed_l, i, top_x,
                              is_bullish_break=True)
            if ob:
                ob.is_internal = False
                ob.break_bar = i
                if len(active_obs) >= 100:
                    active_obs.pop()
                active_obs.insert(0, ob)                            

        # ---- Swing Bearish Structure Break ---------------------------------
        if (show_ob and not np.isnan(btm_y) and btm_cross
                and c_curr < btm_y and c_prev >= btm_y):
            btm_cross = False
            ob = find_pine_ob(parsed_h, parsed_l, i, btm_x,
                              is_bullish_break=False)
            if ob:
                ob.is_internal = False
                ob.break_bar = i
                if len(active_obs) >= 100:
                    active_obs.pop()
                active_obs.insert(0, ob)

        # ---- Mitigation (Pine deleteOrderBlocks: internal first, then swing) ----
        bear_src = c_curr if ob_mitigation == 'Close' else h[i]
        bull_src = c_curr if ob_mitigation == 'Close' else l[i]
        _pine_delete_order_blocks(active_iobs, bear_src, bull_src)
        _pine_delete_order_blocks(active_obs, bear_src, bull_src)

    # Pine draws the newest N (orderBlocks is newest-first). Return them oldest -> newest,
    # which is the order callers already receive.
    final_iobs = active_iobs[:iob_showlast][::-1] if iob_showlast > 0 else []
    final_obs  = active_obs[:ob_showlast][::-1]   if ob_showlast  > 0 else []
    return final_iobs, final_obs

def calculate_ob_equilibrium(h: np.ndarray, l: np.ndarray, i: int, lookback: int) -> float:
    """SMC dealing-range equilibrium: the 50% midpoint of the high/low range over
    the trailing `lookback` closed candles before index i. Same definition already
    used by the OB premium/discount filter — factored out so other callers (e.g.
    the equilibrium-cross alert) share one source of truth. NaN if not enough
    history yet."""
    if i < lookback:
        return float("nan")
    range_high = np.max(h[i - lookback:i])
    range_low = np.min(l[i - lookback:i])
    return (range_high + range_low) / 2.0

def _smc_trailing(h: np.ndarray, l: np.ndarray, swing_len: int):
    """LuxAlgo SMC trailing extremes (updateTrailingExtremes + swing-pivot resets).
    Returns per-bar arrays (top, bottom, top_bar, bottom_bar, anchor_bar) holding the state
    Pine uses when it draws on that bar: after `top = max(high, top)` / `bottom = min(low, bottom)`
    and BEFORE that bar's swing pivot resets them. top / bottom stay NaN until a swing high
    and a swing low (length `swing_len`) are confirmed (math.max / math.min with na give na).
    top_bar / bottom_bar = bar of the last trailing high / low (Pine lastTopTime / lastBottomTime),
    anchor_bar = bar of the last swing pivot (Pine trailing.barIndex), -1 = none yet."""
    n = len(h)
    top = np.full(n, np.nan, dtype=np.float64)
    bottom = np.full(n, np.nan, dtype=np.float64)
    top_bar = np.full(n, -1, dtype=np.int64)
    bottom_bar = np.full(n, -1, dtype=np.int64)
    anchor_bar = np.full(n, -1, dtype=np.int64)
    tops, btms = _pine_swings(h, l, swing_len)
    top_at = {det: (price, pbar) for det, price, pbar in tops}
    btm_at = {det: (price, pbar) for det, price, pbar in btms}
    t_top = np.nan
    t_bot = np.nan
    t_top_bar = -1
    t_bot_bar = -1
    t_anchor = -1
    for i in range(n):
        if not np.isnan(t_top):
            t_top = max(h[i], t_top)
            if t_top == h[i]:
                t_top_bar = i
        if not np.isnan(t_bot):
            t_bot = min(l[i], t_bot)
            if t_bot == l[i]:
                t_bot_bar = i
        top[i] = t_top
        bottom[i] = t_bot
        top_bar[i] = t_top_bar
        bottom_bar[i] = t_bot_bar
        anchor_bar[i] = t_anchor
        if i in top_at:
            t_top, t_top_bar = top_at[i]
            t_anchor = t_top_bar
        if i in btm_at:
            t_bot, t_bot_bar = btm_at[i]
            t_anchor = t_bot_bar
    return top, bottom, top_bar, bottom_bar, anchor_bar

def calculate_smc_equilibrium(h: np.ndarray, l: np.ndarray, swing_len: int) -> np.ndarray:
    """Exact LuxAlgo SMC equilibrium for EVERY bar: avg(trailing.top, trailing.bottom)."""
    top, bottom = _smc_trailing(h, l, swing_len)[:2]
    with np.errstate(invalid='ignore'):
        return (top + bottom) / 2.0

@dataclass(slots=True)
class SmcEvent:
    bar: int            # bar whose close broke the level
    tag: str            # 'BOS' or 'CHoCH'
    bias: int           # +1 bullish break, -1 bearish break
    internal: bool      # True = internal structure (length 5), False = swing structure
    level: float        # broken pivot price
    pivot_bar: int      # bar index of the broken pivot

@dataclass(slots=True)
class SmcEqual:
    bar: int            # bar on which the equal high / low was confirmed
    kind: str           # 'EQH' or 'EQL'
    level: float        # new pivot price
    prev_level: float   # previous pivot price it matched
    prev_bar: int       # bar index of the previous pivot
    pivot_bar: int      # bar index of the new pivot

@dataclass(slots=True)
class SmcStructure:
    events: List[SmcEvent]
    equal_events: List[SmcEqual]
    internal_trend: np.ndarray      # bias (+1 / -1 / 0) after each bar
    swing_trend: np.ndarray
    strong_high: np.ndarray         # bool: Pine labels the trailing high 'Strong High' (else 'Weak High')
    strong_low: np.ndarray          # bool: Pine labels the trailing low 'Strong Low' (else 'Weak Low')
    trailing_top: np.ndarray
    trailing_bottom: np.ndarray
    trailing_top_bar: np.ndarray
    trailing_bottom_bar: np.ndarray
    trailing_anchor_bar: np.ndarray

class _SmcPivot:
    __slots__ = ('level', 'bar', 'crossed')

    def __init__(self):
        self.level = np.nan
        self.bar = 0
        self.crossed = False

def calculate_smc_structure(o, h, l, c, swing_len: int = 50, internal_len: int = 5,
                            equal_len: int = 3, equal_threshold: float = 0.1,
                            internal_confluence: bool = False, atr200=None) -> SmcStructure:
    """Exact port of Smart Money Concepts [LuxAlgo] market structure, in Pine bar order:
    swing / internal pivots (leg()), BOS / CHoCH (displayStructure), equal highs / lows,
    Strong / Weak High-Low and the trailing extremes used by the Premium / Discount zones.
    All defaults are the Pine defaults. Causal: values at bar i use bars 0..i only."""
    n = len(h)
    if atr200 is None:
        atr200 = calculate_atr_rma(h, l, c, 200)
    sw_tops, sw_btms = _pine_swings(h, l, swing_len)
    in_tops, in_btms = _pine_swings(h, l, internal_len)
    eq_tops, eq_btms = _pine_swings(h, l, equal_len)
    sw_top_at = {det: (price, pbar) for det, price, pbar in sw_tops}
    sw_btm_at = {det: (price, pbar) for det, price, pbar in sw_btms}
    in_top_at = {det: (price, pbar) for det, price, pbar in in_tops}
    in_btm_at = {det: (price, pbar) for det, price, pbar in in_btms}
    eq_top_at = {det: (price, pbar) for det, price, pbar in eq_tops}
    eq_btm_at = {det: (price, pbar) for det, price, pbar in eq_btms}

    t_top, t_bottom, t_top_bar, t_bottom_bar, t_anchor = _smc_trailing(h, l, swing_len)
    internal_trend = np.zeros(n, dtype=np.int8)
    swing_trend = np.zeros(n, dtype=np.int8)
    strong_high = np.zeros(n, dtype=bool)
    strong_low = np.zeros(n, dtype=bool)
    events: List[SmcEvent] = []
    equal_events: List[SmcEqual] = []

    sw_high, sw_low = _SmcPivot(), _SmcPivot()
    in_high, in_low = _SmcPivot(), _SmcPivot()
    eq_high, eq_low = _SmcPivot(), _SmcPivot()
    sw_bias = 0
    in_bias = 0
    bullish_bar = True
    bearish_bar = True

    for i in range(n):
        # drawHighLowSwings() runs before the structure code: it sees last bar's swing trend
        strong_high[i] = (sw_bias == -1)
        strong_low[i] = (sw_bias == 1)

        # getCurrentStructure(swing), getCurrentStructure(internal)
        if i in sw_top_at:
            sw_high.level, sw_high.bar = sw_top_at[i]
            sw_high.crossed = False
        if i in sw_btm_at:
            sw_low.level, sw_low.bar = sw_btm_at[i]
            sw_low.crossed = False
        if i in in_top_at:
            in_high.level, in_high.bar = in_top_at[i]
            in_high.crossed = False
        if i in in_btm_at:
            in_low.level, in_low.bar = in_btm_at[i]
            in_low.crossed = False

        # getCurrentStructure(equalLen, equalHighLow = true)
        if i in eq_btm_at:
            price, pbar = eq_btm_at[i]
            if abs(eq_low.level - price) < equal_threshold * atr200[i]:
                equal_events.append(SmcEqual(i, 'EQL', price, eq_low.level, eq_low.bar, pbar))
            eq_low.level, eq_low.bar = price, pbar
        if i in eq_top_at:
            price, pbar = eq_top_at[i]
            if abs(eq_high.level - price) < equal_threshold * atr200[i]:
                equal_events.append(SmcEqual(i, 'EQH', price, eq_high.level, eq_high.bar, pbar))
            eq_high.level, eq_high.bar = price, pbar

        # displayStructure(true), then displayStructure()
        if internal_confluence:
            upper_wick = h[i] - max(c[i], o[i])
            bullish_bar = upper_wick > min(c[i], o[i] - l[i])
            bearish_bar = upper_wick < min(c[i], o[i] - l[i])
        for internal in (True, False):
            hi_p, lo_p = (in_high, in_low) if internal else (sw_high, sw_low)
            bias = in_bias if internal else sw_bias

            extra = ((in_high.level != sw_high.level) and bullish_bar) if internal else True
            if i > 0 and c[i] > hi_p.level and c[i - 1] <= hi_p.level and not hi_p.crossed and extra:
                tag = 'CHoCH' if bias == -1 else 'BOS'
                hi_p.crossed = True
                bias = 1
                events.append(SmcEvent(i, tag, 1, internal, hi_p.level, hi_p.bar))

            extra = ((in_low.level != sw_low.level) and bearish_bar) if internal else True
            if i > 0 and c[i] < lo_p.level and c[i - 1] >= lo_p.level and not lo_p.crossed and extra:
                tag = 'CHoCH' if bias == 1 else 'BOS'
                lo_p.crossed = True
                bias = -1
                events.append(SmcEvent(i, tag, -1, internal, lo_p.level, lo_p.bar))

            if internal:
                in_bias = bias
            else:
                sw_bias = bias
        internal_trend[i] = in_bias
        swing_trend[i] = sw_bias

    return SmcStructure(events, equal_events, internal_trend, swing_trend, strong_high, strong_low,
                        t_top, t_bottom, t_top_bar, t_bottom_bar, t_anchor)

def _order_block_gate_reason(o, h, l, c, atr_short_arr, i15, cfg_obj):
    atr200 = calculate_atr_rma(h[:i15+1], l[:i15+1], c[:i15+1], 200)
    active_iobs, active_obs = calculate_pine_order_blocks(
        o[:i15 + 1], h[:i15 + 1], l[:i15 + 1], c[:i15 + 1], atr200[:i15 + 1],
        swing_len=cfg_obj.OB_LOOKBACK_CANDLES,
        internal_len=5,
        filter_confluence=cfg_obj.OB_FILTER_CONFLUENCE,
        iob_showlast=10,
        ob_showlast=10,
        ob_mitigation=cfg_obj.OB_MITIGATION,
    )
    zones = active_obs + active_iobs
    equilibrium = None
    lookback = cfg_obj.OB_LOOKBACK_CANDLES
    if cfg_obj.ENABLE_OB_PREMIUM_DISCOUNT_FILTER:
        eq_val = float(calculate_smc_equilibrium(h, l, lookback)[i15])
        if not np.isnan(eq_val):
            equilibrium = eq_val
 
    ob_ok_buy = ob_ok_sell = None
    reason_buy = reason_sell = None
    grace = cfg_obj.OB_CONFIRM_LOOKAHEAD_CANDLES
    persistence = getattr(cfg_obj, "OB_PERSISTENCE_CANDLES", 2)

    # Track recent confirmations so the gate stays valid for a couple of candles
    last_buy_confirm_idx = -1
    last_sell_confirm_idx = -1
    last_buy_zone = None
    last_sell_zone = None
    
    for z in zones:
        if equilibrium is not None:
            if z.is_demand and z.top >= equilibrium:
                continue
            if not z.is_demand and z.bottom <= equilibrium:
                continue

        confirm_end = min(z.index + cfg_obj.OB_IMPULSE_LOOKAHEAD, i15 - 1)
        test_start = confirm_end + 1
        if test_start > i15:
            continue

        touch_idx = -1
        zone_dead = False
        confirmed_idx = -1
        for idx in range(test_start, i15 + 1):
            touched = (l[idx] <= z.top) and (h[idx] >= z.bottom)
            if touch_idx == -1:
                if not touched:
                    continue
                touch_idx = idx
            elif idx - touch_idx > grace:
                zone_dead = True
                break
            atr_idx = atr_short_arr[idx]
            min_penetration = (
                cfg_obj.OB_MIN_PENETRATION_ATR_MULT * atr_idx
                if cfg_obj.OB_MIN_PENETRATION_ATR_MULT > 0 and not np.isnan(atr_idx) and atr_idx > 0
                else 0.0
            )
            if z.is_demand:
                if c[idx] > z.top + min_penetration:
                    confirmed_idx = idx
                    break
                if c[idx] < z.bottom:
                    zone_dead = True
                    break
            else:
                if c[idx] < z.bottom - min_penetration:
                    confirmed_idx = idx
                    break
                if c[idx] > z.top:
                    zone_dead = True
                    break

        if touch_idx == -1 or zone_dead:
            continue

        # Compute prior leg for any confirmation (current or recent)
        leg_ref = touch_idx - 1
        zone_prior_leg = _prior_leg_direction(
            c, h, l, leg_ref, Constants.REVERSAL_PRIOR_LEG_LOOKBACK
        )
        if confirmed_idx == i15:
            if z.is_demand and zone_prior_leg == -1 and ob_ok_buy is not True:
                ob_ok_buy = True
                zone_type = "Internal" if z.is_internal else "Swing"
                reason_buy = (
                    f"Pine {zone_type} Demand OB {z.bottom:.4g}-{z.top:.4g} (idx {z.index}) "
                    f"reversed after down-leg, touched idx {touch_idx}"
                )
            elif (not z.is_demand) and zone_prior_leg == 1 and ob_ok_sell is not True:
                ob_ok_sell = True
                zone_type = "Internal" if z.is_internal else "Swing"
                reason_sell = (
                    f"Pine {zone_type} Supply OB {z.bottom:.4g}-{z.top:.4g} (idx {z.index}) "
                    f"reversed after up-leg, touched idx {touch_idx}"
                )
            else:
                zone_type = "Internal" if z.is_internal else "Swing"
                logger.debug(
                    f"[{PAIR_ID.get() or '?'}] Pine {zone_type} OB "
                    f"{'demand' if z.is_demand else 'supply'} "
                    f"idx {z.index} closed beyond edge but prior leg is {zone_prior_leg} "
                    f"(need {-1 if z.is_demand else 1}) — vote withheld"
                )

        elif confirmed_idx != -1:
            # Remember recent confirmation for persistence across subsequent candles
            if z.is_demand and zone_prior_leg == -1:
                if confirmed_idx > last_buy_confirm_idx:
                    last_buy_confirm_idx = confirmed_idx
                    last_buy_zone = z
            elif not z.is_demand and zone_prior_leg == 1:
                if confirmed_idx > last_sell_confirm_idx:
                    last_sell_confirm_idx = confirmed_idx
                    last_sell_zone = z
            continue     
        else:
            zone_type = "Internal" if z.is_internal else "Swing"
            if z.is_demand and ob_ok_buy is not True:
                ob_ok_buy = False
                reason_buy = (
                    f"Pine {zone_type} Demand OB {z.bottom:.4g}-{z.top:.4g} (idx {z.index}) "
                    f"touched idx {touch_idx}, awaiting reversal ({i15 - touch_idx}/{grace})"
                )
            elif not z.is_demand and ob_ok_sell is not True:
                ob_ok_sell = False
                reason_sell = (
                    f"Pine {zone_type} Supply OB {z.bottom:.4g}-{z.top:.4g} (idx {z.index}) "
                    f"touched idx {touch_idx}, awaiting reversal ({i15 - touch_idx}/{grace})"
                )

    # Persistence: if no current confirmation, allow recent ones to stay valid
    if ob_ok_buy is not True and last_buy_confirm_idx >= 0 and (i15 - last_buy_confirm_idx) <= persistence:
        ob_ok_buy = True
        zone_type = "Internal" if last_buy_zone.is_internal else "Swing"
        reason_buy = (
            f"Pine {zone_type} Demand OB {last_buy_zone.bottom:.4g}-{last_buy_zone.top:.4g} (idx {last_buy_zone.index}) "
            f"confirmed idx {last_buy_confirm_idx}, still valid ({i15 - last_buy_confirm_idx}/{persistence})"
        )

    if ob_ok_sell is not True and last_sell_confirm_idx >= 0 and (i15 - last_sell_confirm_idx) <= persistence:
        ob_ok_sell = True
        zone_type = "Internal" if last_sell_zone.is_internal else "Swing"
        reason_sell = (
            f"Pine {zone_type} Supply OB {last_sell_zone.bottom:.4g}-{last_sell_zone.top:.4g} (idx {last_sell_zone.index}) "
            f"confirmed idx {last_sell_confirm_idx}, still valid ({i15 - last_sell_confirm_idx}/{persistence})"
        )

    reason = reason_buy if ob_ok_buy else (reason_sell if ob_ok_sell else (reason_buy or reason_sell))
    logger.debug(
        f"[{PAIR_ID.get() or '?'}] Pine OB diag | zones found: {len(zones)} | "
        f"equilibrium={'%.4f' % equilibrium if equilibrium is not None else 'N/A'} | "
        f"ob_ok_buy={ob_ok_buy} ob_ok_sell={ob_ok_sell} | "
        f"reason={reason or 'no zone touched/confirmed'}"
    )
    return ob_ok_buy, ob_ok_sell, reason

def _get_minor_swings(h: np.ndarray, l: np.ndarray, length: int, start: int, end: int):
    tops: List[Tuple[int, float, int]] = []
    btms: List[Tuple[int, float, int]] = []
    n = len(h)
    if n == 0 or length < 1:
        return tops, btms
    end = min(end, n - 1)
    if end < length:
        return tops, btms

    _, upper_arr = rolling_min_max_numba(h, length)
    lower_arr, _ = rolling_min_max_numba(l, length)

    swing_state = None
    for i in range(length, end + 1):
        k = i - length
        right_upper = upper_arr[i]
        right_lower = lower_arr[i]
        h_len = h[k]
        l_len = l[k]
        if np.isnan(right_upper) or np.isnan(right_lower) or np.isnan(h_len) or np.isnan(l_len):
            continue
        # Symmetric check: candidate pivot must also beat the `length` bars to
        # its LEFT, matching Pine's ta.pivothigh(length, length) / pivotlow.
        if k - 1 < 0 or np.isnan(upper_arr[k - 1]) or np.isnan(lower_arr[k - 1]):
            continue
        left_upper = upper_arr[k - 1]
        left_lower = lower_arr[k - 1]

        prev_swing_state = swing_state
        if h_len > right_upper and h_len > left_upper:
            swing_state = 0
        elif l_len < right_lower and l_len < left_lower:
            swing_state = 1
        else:
            swing_state = prev_swing_state

        if i < start:
            continue
        if swing_state == 0 and prev_swing_state != 0:
            tops.append((i, h_len, k))
        elif swing_state == 1 and prev_swing_state != 1:
            btms.append((i, l_len, k))
    return tops, btms

def _pine_fvg_flags(o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray):
    """Smart Money Concepts [LuxAlgo] Fair Value Gap conditions for every bar k
    (chart timeframe, Auto Threshold on). Returns (bull, bear) boolean arrays.

        delta_per = (close[1] - open[1]) / open[1] * 100
        threshold = ta.cum(abs(delta_per)) / bar_index * 2
        bull = low > high[2] and close[1] > high[2] and  delta_per > threshold
        bear = high < low[2] and close[1] < low[2]  and -delta_per > threshold
    """
    n = len(h)
    bull = np.zeros(n, dtype=bool)
    bear = np.zeros(n, dtype=bool)
    if n < 3:
        return bull, bear
    with np.errstate(divide='ignore', invalid='ignore'):
        dp = np.full(n, np.nan, dtype=np.float64)
        dp[1:] = (c[:-1] - o[:-1]) / o[:-1] * 100.0
        cum = np.cumsum(np.nan_to_num(np.abs(dp), nan=0.0))
        thr = np.full(n, np.nan, dtype=np.float64)
        thr[1:] = cum[1:] / np.arange(1, n, dtype=np.float64) * 2.0
        bull[2:] = (l[2:] > h[:-2]) & (c[1:-1] > h[:-2]) & (dp[2:] > thr[2:])
        bear[2:] = (h[2:] < l[:-2]) & (c[1:-1] < l[:-2]) & (-dp[2:] > thr[2:])
    return bull, bear

def _pine_fvg_removal_bars(h: np.ndarray, l: np.ndarray, bull: np.ndarray, bear: np.ndarray, end: int) -> np.ndarray:
    """Replays LuxAlgo SMC deleteFairValueGaps() over bars 0..end and returns, per bar k,
    the bar at which the FVG created at k was deleted (-1 = still alive at `end`).
    Pine order per bar: delete first, then create. A bullish FVG (top = low[k],
    bottom = high[k-2]) dies when low < bottom; a bearish one (top = high[k],
    bottom = low[k-2]) dies when high > top. Like the order blocks, the Pine
    `for ... in` + remove(index) loop skips the element that slides into a removed slot."""
    removed = np.full(len(h), -1, dtype=np.int64)
    alive: List[Tuple[int, float, float, bool]] = []      # newest first: (k, top, bottom, is_bull)
    for t in range(min(end, len(h) - 1) + 1):
        j = 0
        while j < len(alive):
            k, top, bottom, is_bull = alive[j]
            if (is_bull and l[t] < bottom) or ((not is_bull) and h[t] > top):
                removed[k] = t
                del alive[j]
            j += 1
        if t >= 2:
            if bull[t]:
                alive.insert(0, (t, l[t], h[t - 2], True))
            elif bear[t]:
                alive.insert(0, (t, h[t], l[t - 2], False))
    return removed

def _choch_poi_tap(o, h, l, c, br, sweep_idx, is_buy, cfg_obj):
    try:
        atr200 = calculate_atr_rma(h[:br + 1], l[:br + 1], c[:br + 1], 200)
        active_iobs, active_obs = calculate_pine_order_blocks(
            o[:br + 1], h[:br + 1], l[:br + 1], c[:br + 1], atr200,
            swing_len=cfg_obj.OB_LOOKBACK_CANDLES,
            internal_len=5,
            filter_confluence=cfg_obj.OB_FILTER_CONFLUENCE,
            iob_showlast=10, ob_showlast=10,
            ob_mitigation=cfg_obj.OB_MITIGATION,
        )
    except Exception:
        logger.error(
            f"[{PAIR_ID.get() or '?'}] CHoCH POI-tap check failed (treated as no tap)",
            exc_info=True,
        )
        return False
    for z in (active_obs + active_iobs):
        if z.is_demand != is_buy:
            continue
        for idx in range(sweep_idx, br + 1):
            if l[idx] <= z.top and h[idx] >= z.bottom:
                return True
    return False

_CHOCH_Q_RANK = {"basic": 1, "moderate": 2, "strong": 3}
_CHOCH_Q_NAME = {1: "basic", 2: "moderate", 3: "strong"}


def _choch_candle_quality(o: float, h: float, l: float, c: float, prev: Optional[Tuple[float, float, float, float]],
                          atr: float, is_buy: bool, cfg_obj: BotConfig,
                          pattern_name: str = "", pattern_ok: bool = False) -> Tuple[int, List[str]]:
    """Rejection-candle quality for the CHoCH FVG rejection: (rank, tags), rank 0 none / 1 basic / 2 moderate / 3 strong.
    BUY needs a green close, SELL a red close. `prev` = (o, h, l, c) of the previous candle (engulfing);
    `pattern_name` / `pattern_ok` carry a detect_reversal_candle_pattern hit that points this way."""
    rng = h - l
    vals = (o, h, l, c)
    if not all(np.isfinite(x) for x in vals) or rng <= 0:
        return 0, []
    body = abs(c - o)
    upper = h - max(o, c)
    lower = min(o, c) - l
    rej = lower if is_buy else upper
    opp = upper if is_buy else lower
    body_pct, rej_pct, opp_pct = body / rng, rej / rng, opp / rng
    close_loc = (c - l) / rng if is_buy else (h - c) / rng
    body_atr = body / atr if np.isfinite(atr) and atr > 0 else float("nan")
    if not ((c > o) if is_buy else (c < o)):
        return 0, []
    tags: List[str] = []
    engulf = False
    if prev is not None and all(np.isfinite(x) for x in prev):
        po, _ph, _pl, pc = prev
        if is_buy:
            engulf = bool(pc < po and c >= po and o <= pc and (c > po or o < pc))
        else:
            engulf = bool(pc > po and c <= po and o >= pc and (c < po or o > pc))
    pin = bool(rej_pct >= 0.60 and opp_pct <= 0.25)
    pat = bool(pattern_name) and bool(pattern_ok)
    if engulf:
        tags.append("engulfing")
    if pin:
        tags.append("pin_bar")
    if pat:
        tags.append(pattern_name)
    if body_pct < float(cfg_obj.CHOCH_FVG_MIN_BODY_PCT) and not engulf:
        return 0, tags
    if opp_pct > float(cfg_obj.CHOCH_FVG_MAX_OPPOSITE_WICK_PCT):
        return 0, tags
    rank = 1
    atr_ok = (not np.isfinite(body_atr)) or body_atr >= float(cfg_obj.CHOCH_FVG_MIN_BODY_ATR)
    rejection = rej_pct >= float(cfg_obj.CHOCH_FVG_MIN_REJECT_WICK_PCT)
    if rejection:
        tags.append("rejection_wick")
    if (engulf or pin or pat or rejection) and atr_ok:
        rank = 2
    near_end = close_loc >= float(cfg_obj.CHOCH_FVG_STRONG_CLOSE_LOC)
    strong_geom = body_pct >= float(cfg_obj.CHOCH_FVG_STRONG_BODY_PCT) and near_end and (rejection or engulf or pat)
    big_body = bool(np.isfinite(body_atr) and body_atr >= 1.0 and near_end)
    if big_body:
        tags.append("big_body")
    if strong_geom or big_body:
        rank = 3
    return rank, tags


def _choch_fvg_reject_reason(o, h, l, c, ts, i15, cfg_obj, pattern_fn=None):
    """CHOCH_FVG_REJECT: the legacy CHoCH alert on the CHoCH FVG Rejection rule. Same return shape as
    _choch_gate_reason. A Smart Money Concepts CHoCH (same structure as the Pine CHoCH, scope CHOCH_SMC_SCOPE)
    confirms; a 3-candle Fair Value Gap (at least CHOCH_FVG_MIN_ATR ATR) is created at / after the CHoCH candle
    (within CHOCH_FVG_ASSOC_WINDOW candles); price returns into the gap; and the FIRST candle that touches
    it and closes green (red for SELL) as a rejection candle of at least CHOCH_FVG_MIN_QUALITY (default strong)
    is the signal. It is only live on that candle (i15). The setup is cancelled when a close loses the
    broken level, or closes through the gap (far edge, or its midpoint when CHOCH_FVG_INVALIDATE_ON is ce).
    A later run reaches the same verdict for the same closed candles. Returns
    (ok_buy, ok_sell, reason, fvg_buy, fvg_sell, False, False)."""
    pair = PAIR_ID.get() or "?"
    n = len(c)
    if i15 is None or i15 >= n or i15 < 10:
        return None, None, None, False, False, False, False
    end = i15 + 1
    st = calculate_smc_structure(
        o[:end], h[:end], l[:end], c[:end],
        swing_len=cfg_obj.OB_LOOKBACK_CANDLES, internal_len=5,
        internal_confluence=cfg_obj.CHOCH_INTERNAL_CONFLUENCE_FILTER,
    )
    scope = cfg_obj.CHOCH_SMC_SCOPE
    atr = calculate_atr_rma(h[:end], l[:end], c[:end], int(cfg_obj.CHOCH_FVG_ATR_LEN))
    need = _CHOCH_Q_RANK.get(str(cfg_obj.CHOCH_FVG_MIN_QUALITY), 3)
    assoc = int(cfg_obj.CHOCH_FVG_ASSOC_WINDOW)
    max_age = int(cfg_obj.CHOCH_FVG_MAX_AGE)
    far_edge = str(cfg_obj.CHOCH_FVG_INVALIDATE_ON) == "far_edge"
    min_gap = float(cfg_obj.CHOCH_FVG_MIN_ATR)
    qcache: Dict[Tuple[int, bool], Tuple[int, List[str]]] = {}

    def _quality(j: int, is_buy: bool) -> Tuple[int, List[str]]:
        key = (j, is_buy)
        got = qcache.get(key)
        if got is None:
            prev = (float(o[j - 1]), float(h[j - 1]), float(l[j - 1]), float(c[j - 1])) if j >= 1 else None
            name, ok = "", False
            if pattern_fn is not None:
                try:
                    bull, bear, nm = pattern_fn(j)
                    name, ok = (nm or ""), bool(bull if is_buy else bear)
                except Exception:
                    name, ok = "", False
            a_j = float(atr[j]) if j < len(atr) else float("nan")
            got = _choch_candle_quality(float(o[j]), float(h[j]), float(l[j]), float(c[j]), prev, a_j,
                                        is_buy, cfg_obj, name, ok)
            qcache[key] = got
        return got

    def _fvg(k: int, bullish: bool) -> Optional[Tuple[float, float]]:
        if k < 2:
            return None
        bottom, top = (float(h[k - 2]), float(l[k])) if bullish else (float(h[k]), float(l[k - 2]))
        if not (np.isfinite(bottom) and np.isfinite(top)) or top <= bottom:
            return None
        a_k = float(atr[k]) if k < len(atr) else float("nan")
        if np.isfinite(a_k) and a_k > 0 and (top - bottom) < min_gap * a_k:
            return None
        return bottom, top

    def _continuity_ok(start_idx: int, end_idx: int) -> bool:
        return all((ts[x] - ts[x - 1]) == 900 for x in range(start_idx + 1, end_idx + 1))

    def _scan(is_buy: bool):
        bias = 1 if is_buy else -1
        horizon = max_age + assoc + 1
        for ev in reversed(st.events):                      # newest CHoCH first
            if ev.tag != "CHoCH" or ev.bias != bias:
                continue
            if (scope == "internal" and not ev.internal) or (scope == "swing" and ev.internal):
                continue
            b = int(ev.bar)
            if b > i15 or i15 - b > horizon:
                continue
            level = float(ev.level)
            fvg, k_fvg = None, -1
            for k in range(max(b, 2), min(b + assoc, i15) + 1):
                g = _fvg(k, is_buy)
                if g is not None:
                    fvg, k_fvg = g, k
                    break
            if fvg is None:
                continue
            bottom, top = fvg
            ce = (bottom + top) / 2.0
            touch_bar = -1
            for j in range(k_fvg + 1, min(i15, b + max_age) + 1):
                if is_buy:
                    if c[j] < level or c[j] < (bottom if far_edge else ce):
                        break                               # structure lost / gap violated by a close
                    touched = bool(l[j] <= top)
                else:
                    if c[j] > level or c[j] > (top if far_edge else ce):
                        break
                    touched = bool(h[j] >= bottom)
                if touched and touch_bar < 0:
                    touch_bar = j
                if touch_bar < 0:
                    continue
                rank, tags = _quality(j, is_buy)
                if rank >= need and rank > 0:
                    if j != i15:
                        break                               # it fired on an earlier candle: not this candle's event
                    if not _continuity_ok(int(ev.pivot_bar), i15):
                        break
                    reason = (f"{'Bullish' if is_buy else 'Bearish'} {'internal' if ev.internal else 'swing'} CHoCH "
                              f"@ {level:.4g}, then FVG {bottom:.4g}-{top:.4g} rejected "
                              f"({_CHOCH_Q_NAME[rank]}{': ' + ', '.join(tags) if tags else ''}) {j - b} candle(s) later")
                    return True, reason, True
            continue
        return False, None, False

    ok_buy, reason_buy, fvg_buy = _scan(True)
    ok_sell, reason_sell, fvg_sell = _scan(False)
    reason = reason_buy if ok_buy else (reason_sell if ok_sell else None)
    logger.debug(f"[{pair}] CHoCH FVG rejection | ok_buy={ok_buy} ok_sell={ok_sell} | reason={reason or 'none'}")
    return ok_buy, ok_sell, reason, fvg_buy, fvg_sell, False, False


def _choch_gate_reason(o, h, l, c, ts, atr_short_arr, i15, cfg_obj, pattern_fn=None):
    """CHoCH alert = the Smart Money Concepts [LuxAlgo] CHoCH, exactly: a close that breaks the
    last internal (length 5) and/or swing (OB_LOOKBACK_CANDLES) pivot AGAINST the current
    structure trend (calculate_smc_structure). The signal is live for CHOCH_PERSISTENCE_CANDLES
    closed candles after the break while the close stays beyond the broken level.
    CHOCH_REQUIRE_FVG / CHOCH_CHECK_POI_TAP stay as the bot's own optional confluence
    (an unfilled Pine FVG, or an order-block tap, between the broken pivot and the break).
    atr_short_arr is unused; kept so the gates.py call does not change."""
    pair = PAIR_ID.get() or "?"
    n = len(c)
    persistence = cfg_obj.CHOCH_PERSISTENCE_CANDLES
    scope = cfg_obj.CHOCH_SMC_SCOPE
    check_poi = getattr(cfg_obj, "CHOCH_CHECK_POI_TAP", False)

    if i15 is None or i15 >= n or i15 < 10:
        return None, None, None, False, False, False, False
    if cfg_obj.CHOCH_FVG_REJECT:
        return _choch_fvg_reject_reason(o, h, l, c, ts, i15, cfg_obj, pattern_fn)

    # Closed candles only: the engine is causal, so slicing at i15 cannot repaint.
    end = i15 + 1
    st = calculate_smc_structure(
        o[:end], h[:end], l[:end], c[:end],
        swing_len=cfg_obj.OB_LOOKBACK_CANDLES, internal_len=5,
        internal_confluence=cfg_obj.CHOCH_INTERNAL_CONFLUENCE_FILTER,
    )
    fvg_bull, fvg_bear = _pine_fvg_flags(o, h, l, c)
    fvg_removed = _pine_fvg_removal_bars(h, l, fvg_bull, fvg_bear, i15)

    def _continuity_ok(start_idx, end_idx) -> bool:
        """Verify no timestamp gaps in [start_idx, end_idx]."""
        for idx in range(start_idx + 1, end_idx + 1):
            if (ts[idx] - ts[idx - 1]) != 900:
                logger.debug(
                    f"[{pair}] CHoCH: candle gap at idx {idx} "
                    f"({ts[idx]} - {ts[idx-1]} != 900)"
                )
                return False
        return True

    def _latest_choch(is_buy: bool):
        bias = 1 if is_buy else -1
        for ev in reversed(st.events):          # newest first
            if ev.tag != 'CHoCH' or ev.bias != bias:
                continue
            if scope == 'internal' and not ev.internal:
                continue
            if scope == 'swing' and ev.internal:
                continue
            return ev
        return None

    def _scan(is_buy: bool):
        ev = _latest_choch(is_buy)
        if ev is None:
            return None, None, False, False
        reason = (
            f"{'Bullish' if is_buy else 'Bearish'} {'internal' if ev.internal else 'swing'} CHoCH (SMC): "
            f"close {c[ev.bar]:.4g} broke {ev.level:.4g} (pivot idx {ev.pivot_bar}) @idx{ev.bar}"
        )
        age = i15 - ev.bar
        if age > persistence:
            return False, f"{reason} (stale, {age} candles old > persistence {persistence})", False, False
        if not _continuity_ok(ev.pivot_bar, i15):
            return False, f"{reason} (data gap between pivot @{ev.pivot_bar} and now @{i15})", False, False

        # Pine FVG between the broken pivot and the break candle (a gap whose third candle
        # closes later is picked up on the next run). Never read past i15.
        fvg_arr = fvg_bull if is_buy else fvg_bear
        has_fvg = any(
            bool(fvg_arr[k]) and fvg_removed[k] < 0
            for k in range(max(ev.pivot_bar, 2), min(ev.bar + 2, i15 + 1, len(h)))
        )
        if has_fvg:
            reason = f"{reason} | FVG"
        if cfg_obj.CHOCH_REQUIRE_FVG and not has_fvg:
            return False, f"{reason} (no unfilled FVG)", has_fvg, False

        poi_tap = False
        if check_poi:
            poi_tap = _choch_poi_tap(o, h, l, c, ev.bar, ev.pivot_bar, is_buy, cfg_obj)
            if poi_tap:
                reason = f"{reason} | POI tap"

        if age > 0:
            if is_buy and c[i15] <= ev.level:
                return False, f"Bullish CHoCH stale: close {c[i15]:.4g} back below broken level {ev.level:.4g}", has_fvg, poi_tap
            if not is_buy and c[i15] >= ev.level:
                return False, f"Bearish CHoCH stale: close {c[i15]:.4g} back above broken level {ev.level:.4g}", has_fvg, poi_tap
        return True, reason, has_fvg, poi_tap

    choch_ok_buy, reason_buy, fvg_buy, poi_tap_buy = _scan(is_buy=True)
    choch_ok_sell, reason_sell, fvg_sell, poi_tap_sell = _scan(is_buy=False)

    reason = (
        reason_buy if choch_ok_buy
        else (reason_sell if choch_ok_sell else (reason_buy or reason_sell))
    )
    logger.debug(
        f"[{pair}] CHoCH diag | ok_buy={choch_ok_buy} ok_sell={choch_ok_sell} | "
        f"reason={reason or 'no SMC CHoCH found'}"
    )
    return (
        choch_ok_buy, choch_ok_sell, reason,
        fvg_buy, fvg_sell, poi_tap_buy, poi_tap_sell
    )

def _oi_price_divergence_reason(oi_now: float, oi_history: List[List[float]], price_now: Optional[float], price_history: List[List[float]], is_buy: bool) -> Optional[str]:
    if not cfg.ENABLE_OI_PRICE_DIVERGENCE or price_now is None:
        return None
    lookback = cfg.OI_DIVERGENCE_LOOKBACK_SAMPLES
    if len(oi_history) < lookback or len(price_history) < lookback:
        return None

    oi_ref = oi_history[-lookback][1]
    price_ref = price_history[-lookback][1]
    if oi_ref is None or price_ref is None or oi_ref <= 0 or price_ref <= 0:
        return None

    oi_roc_pct = (oi_now - oi_ref) / oi_ref * 100.0
    price_roc_pct = (price_now - price_ref) / price_ref * 100.0

    if oi_roc_pct > -cfg.OI_DIVERGENCE_MIN_OI_FALL_PCT:
        return None  # OI isn't falling with conviction — no divergence signal

    if is_buy and price_roc_pct >= cfg.OI_DIVERGENCE_MIN_PRICE_ROC_PCT:
        return (
            f"OI/price divergence: BUY blocked | price {price_ref:.4g}→{price_now:.4g} "
            f"({price_roc_pct:+.2f}%) rising on falling OI ({oi_roc_pct:+.2f}%) — "
            f"looks like short-covering, not new demand"
        )
    if not is_buy and price_roc_pct <= -cfg.OI_DIVERGENCE_MIN_PRICE_ROC_PCT:
        return (
            f"OI/price divergence: SELL blocked | price {price_ref:.4g}→{price_now:.4g} "
            f"({price_roc_pct:+.2f}%) falling on falling OI ({oi_roc_pct:+.2f}%) — "
            f"looks like long-liquidation, not new supply"
        )
    return None

def _oi_funding_gate_reason(oi_now: Optional[float], oi_history: List[List[float]], funding: Optional[float], funding_history: List[List[float]], is_buy: bool, oi_usd_now: Optional[float] = None, price_now: Optional[float] = None, price_history: Optional[List[List[float]]] = None) -> Optional[str]:
    if oi_now is None:
        return None
    if cfg.MIN_OI_USD > 0 and (oi_usd_now is None or oi_usd_now < cfg.MIN_OI_USD):
        return None 
    if len(oi_history) < cfg.MIN_OI_FUNDING_SAMPLES:
        return None

    divergence_reason = _oi_price_divergence_reason(oi_now, oi_history, price_now, price_history or [], is_buy)
    if divergence_reason is not None:
        return divergence_reason

    oi_values = [v for _, v in oi_history if v is not None]
    if len(oi_values) < cfg.MIN_OI_FUNDING_SAMPLES:
        return None

    ref_n = min(cfg.OI_DELTA_REF_SAMPLES, len(oi_values))
    recent_ref = oi_values[-ref_n:]
    prev_oi = sum(recent_ref) / len(recent_ref)
    oi_delta = oi_now - prev_oi

    delta_history = [abs(b - a) for a, b in zip(oi_values[:-1], oi_values[1:])]
    adaptive_min_rise = 0.0
    if delta_history:
        sorted_deltas = sorted(delta_history)
        idx = min(int(cfg.OI_RISING_PERCENTILE * len(sorted_deltas)), len(sorted_deltas) - 1)
        adaptive_min_rise = sorted_deltas[idx]
    oi_rising = oi_delta > adaptive_min_rise

    not_crowded = True
    funding_pctile = None
    funding_values = [v for _, v in funding_history if v is not None]
    if funding is not None and len(funding_values) >= cfg.MIN_OI_FUNDING_SAMPLES:
        funding_pctile = _percentile_rank(funding, funding_values)
        above_floor = abs(funding) >= cfg.FUNDING_ABS_FLOOR
        if is_buy:
            crowded = above_floor and funding > 0 and funding_pctile >= cfg.FUNDING_CROWDED_PERCENTILE
        else:
            crowded = above_floor and funding < 0 and funding_pctile <= (1.0 - cfg.FUNDING_CROWDED_PERCENTILE)
        not_crowded = not crowded

    if oi_rising or not_crowded:
        return None

    side = "BUY" if is_buy else "SELL"
    fp_str = f"{funding_pctile:.2f}" if funding_pctile is not None else "n/a"
    return (
        f"OI/funding gate: {side} blocked | OI {ref_n}-smpl avg {prev_oi:.0f}→{oi_now:.0f} "
        f"(delta {oi_delta:+.0f} vs pair's own adaptive min {adaptive_min_rise:.0f}) "
        f"| funding {funding:.4f} self-pctile={fp_str} (crowded vs own history)"
    )

def _validate_ohlc_arrays(data_15m: Dict[str, np.ndarray], expected_len: int) -> Tuple[bool, Optional[str]]:
    required_keys = ["open", "high", "low", "close"]    
    for key in required_keys:
        if key not in data_15m:
            return False, f"Missing OHLC key '{key}'"
        
        arr = data_15m[key]
        if arr is None or len(arr) == 0:
            return False, f"OHLC '{key}' is None or empty"
      
        if len(arr) != expected_len:
            return False, f"Length mismatch in '{key}': {len(arr)} != {expected_len}"

        if not np.all(np.isfinite(arr)):
            return False, f"OHLC '{key}' contains NaN/Inf"

    return True, None

def get_atr_percentile_smoothed(atr_long_arr: np.ndarray, i15: int, cfg: BotConfig, ema_period: int = 5) -> Optional[float]:
    required_depth = cfg.ATR_PCTL_LOOKBACK + ema_period
    if i15 < required_depth:
        return get_atr_percentile(atr_long_arr, i15, cfg)  # unsmoothed during warmup

    pctl_values = []
    for j in range(i15 - ema_period + 1, i15 + 1):
        p = get_atr_percentile(atr_long_arr, j, cfg)
        if p is not None:
            pctl_values.append(p)

    if not pctl_values:
        return None

    alpha = 2.0 / (ema_period + 1)
    ema = pctl_values[0]
    for val in pctl_values[1:]:
        ema = alpha * val + (1.0 - alpha) * ema
    return ema

_PCTL_RANK_CACHE_MAXSIZE = 256
_pctl_rank_cache: "OrderedDict[tuple, Optional[float]]" = OrderedDict()
_PCTL_CACHE_MISS = object()

def _array_percentile_rank(arr: np.ndarray, i: int, lookback: int, min_history: int, allow_zero: bool = False) -> Optional[float]:
    start = i - lookback
    if start < 0:
        return None

    cache_key = (hash(arr[start:i + 1].tobytes()), i, lookback, min_history, allow_zero)
    cached = _pctl_rank_cache.get(cache_key, _PCTL_CACHE_MISS)
    if cached is not _PCTL_CACHE_MISS:
        _pctl_rank_cache.move_to_end(cache_key)
        return cast(Optional[float], cached)
    raw = percentile_rank_numba(arr, int(i), int(lookback), int(min_history), bool(allow_zero))
    result = None if np.isnan(raw) else float(raw)

    _pctl_rank_cache[cache_key] = result
    if len(_pctl_rank_cache) > _PCTL_RANK_CACHE_MAXSIZE:
        _pctl_rank_cache.popitem(last=False)
    return result

def get_atr_percentile(atr_long_arr: np.ndarray, i15: int, cfg: BotConfig) -> Optional[float]:
    """Percentile rank (0.0=calmest .. 1.0=most volatile) of current long-ATR
    against its trailing ATR_PCTL_LOOKBACK window. None if insufficient history."""
    return _array_percentile_rank(atr_long_arr, i15, cfg.ATR_PCTL_LOOKBACK, cfg.ATR_PCTL_MIN_HISTORY)

def get_adx_percentile(adx_arr: np.ndarray, i15: int, cfg: BotConfig) -> Optional[float]:
    """Percentile rank (0.0=weakest .. 1.0=strongest) of current ADX against its
    trailing ATR_PCTL_LOOKBACK window (reuses the same lookback as ATR for consistency)."""
    return _array_percentile_rank(adx_arr, i15, cfg.ATR_PCTL_LOOKBACK, cfg.ATR_PCTL_MIN_HISTORY, allow_zero=True)

def get_volume_percentile(volume_arr: np.ndarray, i15: int, cfg: BotConfig) -> Optional[float]:
    """Percentile rank (0.0=quietest .. 1.0=busiest) of current volume against its
    trailing VOLUME_PCTL_LOOKBACK window."""
    return _array_percentile_rank(volume_arr, i15, cfg.VOLUME_PCTL_LOOKBACK, cfg.VOLUME_PCTL_MIN_HISTORY)

def _scale_by_pctl(pctl: Optional[float], calm: float, volatile: float, fallback_pctl: float = 0.5) -> float:
    """Linearly scales a [calm, volatile] range by pctl. Falls back to fallback_pctl
    (midpoint by default) when pctl is unavailable, so callers always get a usable value."""
    p = pctl if pctl is not None else fallback_pctl
    val = calm + p * (volatile - calm)
    lo, hi = min(calm, volatile), max(calm, volatile)
    return max(lo, min(hi, val))

def get_adaptive_rvol_threshold(atr_long_arr: np.ndarray, i15: int, cfg: BotConfig, pctl: Optional[float] = None) -> Optional[float]:
    if not cfg.ATR_ADAPTIVE_ENABLED:
        return None
    if pctl is None:
        pctl = _get_smoothed_pctl(atr_long_arr, i15, cfg)
    if pctl is None:
        return None
    return _scale_by_pctl(pctl, cfg.ADAPTIVE_MULT_CALM, cfg.ADAPTIVE_MULT_VOLATILE)

def _get_smoothed_pctl(atr_long_arr, i15, cfg) -> Optional[float]:
    return get_atr_percentile_smoothed(atr_long_arr, i15, cfg) if cfg.ATR_ADAPTIVE_ENABLED else None

def _validate_atr_arrays(atr_short: np.ndarray, atr_long: np.ndarray, expected_len: int) -> Tuple[bool, Optional[str]]:
    if atr_short is None or atr_long is None:
        return False, "ATR arrays are None"
    
    if len(atr_short) == 0 or len(atr_long) == 0:
        return False, "ATR arrays are empty"
    
    if len(atr_short) != expected_len:
        return False, f"atr_short length mismatch: {len(atr_short)} != {expected_len}"
    
    if len(atr_long) != expected_len:
        return False, f"atr_long length mismatch: {len(atr_long)} != {expected_len}"
    
    return True, None

def _pullback_continuation_state(o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray,
    ts: np.ndarray, atr: np.ndarray, ppohist: np.ndarray, rsi: np.ndarray, i15: int,
    is_buy: bool, trend_ok: bool, cfg_obj: BotConfig, reversal_now: bool = False) -> Tuple[str, Dict[str, Any]]:
    """Stateless Trend -> Pullback Exhaustion -> Confirmed Continuation detector.

    Recomputed from closed candles <= i15 on every run (no Redis state, so no
    drift between cron runs and no look-ahead). SELL is evaluated by mirroring
    the arrays so a single BUY implementation serves both sides.

    Returns (state, info). state is one of:
      "none"       no valid trend-aligned pullback
      "pullback"   pullback in progress, exhaustion not yet evidenced
      "exhaustion" momentum fading, trigger not yet closed (WATCH)
      "confirmed"  trigger candle closed in the trend direction
      "invalid"    pullback broke the impulse start (structure failed)
    info carries levels/ratios for messages and logs (empty for "none").
    """
    none: Tuple[str, Dict[str, Any]] = ("none", {})
    if not trend_ok:
        return none
    lb = int(cfg_obj.PULLBACK_LOOKBACK_CANDLES)
    if i15 < 3 or i15 >= len(c) or i15 - lb < 0:
        return none
    if is_buy:
        oo, hh, ll, cc, ph, rr = o, h, l, c, ppohist, rsi
    else:
        oo, hh, ll, cc, ph, rr = -o, -l, -h, -c, -ppohist, -rsi
    a = atr[i15]
    if not np.isfinite(a) or a <= 0:
        return none
    lo_idx = i15 - lb
    win_h = hh[lo_idx:i15]
    if len(win_h) < 3 or not np.all(np.isfinite(win_h)):
        return none
    # impulse top: most recent highest high before the current candle
    ih = lo_idx + int(len(win_h) - 1 - np.argmax(win_h[::-1]))
    if i15 - ih < int(cfg_obj.PULLBACK_MIN_BARS):
        return none
    seg_l = ll[ih + 1:i15 + 1]
    if len(seg_l) == 0 or not np.all(np.isfinite(seg_l)):
        return none
    il = ih + 1 + int(len(seg_l) - 1 - np.argmin(seg_l[::-1]))   # pullback low
    if il - ih < int(cfg_obj.PULLBACK_MIN_BARS):
        return none
    top = float(hh[ih])
    low = float(ll[il])
    imp_lo = max(0, ih - int(cfg_obj.PULLBACK_IMPULSE_LOOKBACK_CANDLES))
    imp_l = ll[imp_lo:ih + 1]
    if len(imp_l) == 0 or not np.all(np.isfinite(imp_l)):
        return none
    start = float(np.min(imp_l))
    impulse = top - start
    depth = top - low
    if impulse < float(cfg_obj.PULLBACK_MIN_IMPULSE_ATR) * a:
        return none
    if depth < float(cfg_obj.PULLBACK_MIN_DEPTH_ATR) * a:
        return none
    sign = 1.0 if is_buy else -1.0
    info: Dict[str, Any] = {
        "is_buy": bool(is_buy),
        "low_ts": int(ts[il]),
        "low_idx": int(il),
        "age_bars": int(i15 - il),
        "depth_atr": round(depth / a, 2),
        "retrace": round(depth / impulse, 3),
        "invalidation": float(sign * start),
        "impulse_top": float(sign * top),
        "pullback_low": float(sign * low),
        "votes": [],
        "trigger": None,
    }
    if low <= start:
        return "invalid", info
    if depth / impulse > float(cfg_obj.PULLBACK_MAX_RETRACE) or depth / impulse < float(cfg_obj.PULLBACK_MIN_RETRACE):
        return none
    if i15 - il > int(cfg_obj.PULLBACK_MAX_AGE_BARS):
        return none

    # ── exhaustion votes (closed candles only) ──
    votes: List[str] = []
    wick_min = float(cfg_obj.PULLBACK_REJECTION_WICK_RATIO)
    rejected = bool(reversal_now)
    for k in range(il, min(il + 2, i15 + 1)):    # pullback-low candle and the one after it
        rng = hh[k] - ll[k]
        if np.isfinite(rng) and rng > 0:
            lower_wick = min(oo[k], cc[k]) - ll[k]
            if lower_wick / rng >= wick_min:
                rejected = True
    if rejected:
        votes.append("rejection")
    ph_seg = ph[ih:i15 + 1]
    if (np.all(np.isfinite(ph_seg)) and len(ph_seg) >= 2
            and ph[i15] > ph[i15 - 1] and ph[i15] > float(np.min(ph_seg)) and ph[ih] > float(np.min(ph_seg))):
        votes.append("ppo_hist_turn")
    rr_seg = rr[ih:i15 + 1]
    if (np.all(np.isfinite(rr_seg)) and len(rr_seg) >= 2
            and rr[i15] > rr[i15 - 1] and rr[i15] > float(np.min(rr_seg))):
        votes.append("rsi_turn")
    info["votes"] = votes
    exhausted = (
        len(votes) >= int(cfg_obj.PULLBACK_EXHAUSTION_MIN_VOTES)
        and (i15 - il) >= int(getattr(cfg_obj, "PULLBACK_MIN_BARS_AFTER_LOW", 0))
    )
    # ── trigger: close above the highest high since the pullback low ──
    trig_seg = hh[il:i15]
    if len(trig_seg) and np.all(np.isfinite(trig_seg)):
        buf = float(cfg_obj.PULLBACK_TRIGGER_BUFFER_ATR) * a
        trigger = float(np.max(trig_seg)) + buf
        info["trigger"] = float(sign * trigger)
        if exhausted:
            # A trigger close on any of the last PULLBACK_CONFIRM_WINDOW_BARS candles counts
            # (1 = current candle only). Each candle uses the highest high before it.
            win = int(cfg_obj.PULLBACK_CONFIRM_WINDOW_BARS)
            for k in range(max(il + 1, i15 - win + 1), i15 + 1):
                trig_k = float(np.max(hh[il:k])) + buf
                if cc[k] > trig_k and cc[k] > oo[k]:
                    return "confirmed", info

    if exhausted:
        return "exhaustion", info
    return "pullback", info

def _pullback_trigger_at(o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray, ts: np.ndarray,
    atr: np.ndarray, k: int, is_buy: bool, cfg_obj: BotConfig,
    rev_fn: Optional[Callable[[int], Tuple[bool, bool]]] = None,
    min_retrace: Optional[float] = None, min_depth_atr: Optional[float] = None,
    max_bars_from_low: Optional[int] = None) -> Optional[Dict[str, Any]]:
    """Stateless: is CLOSED 15m candle k the TRIGGER candle of a deep pullback? (None = no)
    BUY (SELL is the mirror, handled by flipping the arrays):
      1. a trend leg (impulse) followed by a deep retracement: at least PBT_MIN_RETRACE of the leg
         (0.382 = the first Fibonacci level) and PBT_MIN_DEPTH_ATR ATRs deep, but not past
         PULLBACK_MAX_RETRACE and never through the start of the leg;
      2. the pullback low is candle k itself or at most PBT_MAX_BARS_FROM_LOW candles before it;
      3. candle k is green and EITHER closes above the high of the previous RED candle (it negates
         it) OR is a strong bullish reversal candle (rev_fn, the legacy pattern detector).
    The caller decides whether the trend is still "the main trend". Uses closed candles <= k only,
    so the verdict for candle k never changes when later candles arrive.
    Returned dict: level = the trigger candle's high (BUY) / low (SELL), the price a later candle
    has to break; stop_level = its opposite extreme (a close beyond it voids the setup)."""
    lb = int(cfg_obj.PULLBACK_LOOKBACK_CANDLES)
    if k < 3 or k >= len(c) or k - lb < 0:
        return None
    if is_buy:
        oo, hh, ll, cc = o, h, l, c
    else:
        oo, hh, ll, cc = -o, -l, -h, -c
    a = atr[k]
    if not np.isfinite(a) or a <= 0:
        return None
    if not (np.isfinite(oo[k]) and np.isfinite(cc[k]) and np.isfinite(hh[k]) and np.isfinite(ll[k])
            and np.isfinite(oo[k - 1]) and np.isfinite(cc[k - 1]) and np.isfinite(hh[k - 1])):
        return None
    if not cc[k] > oo[k]:
        return None
    negates_prev = bool(cc[k - 1] < oo[k - 1] and cc[k] > hh[k - 1])
    lo_idx = k - lb
    win_h = hh[lo_idx:k]
    if len(win_h) < 3 or not np.all(np.isfinite(win_h)):
        return None
    ih = lo_idx + int(len(win_h) - 1 - np.argmax(win_h[::-1]))          # impulse top
    seg_l = ll[ih + 1:k + 1]
    if len(seg_l) == 0 or not np.all(np.isfinite(seg_l)):
        return None
    il = ih + 1 + int(len(seg_l) - 1 - np.argmin(seg_l[::-1]))          # pullback low
    min_bars = int(cfg_obj.PULLBACK_MIN_BARS)
    _max_from_low = int(cfg_obj.PBT_MAX_BARS_FROM_LOW if max_bars_from_low is None else max_bars_from_low)
    if k - ih < min_bars or il - ih < min_bars or k - il > _max_from_low:
        return None
    top, low = float(hh[ih]), float(ll[il])
    imp_lo = max(0, ih - int(cfg_obj.PULLBACK_IMPULSE_LOOKBACK_CANDLES))
    imp_l = ll[imp_lo:ih + 1]
    if len(imp_l) == 0 or not np.all(np.isfinite(imp_l)):
        return None
    start = float(np.min(imp_l))
    impulse, depth = top - start, top - low
    if impulse <= 0 or low <= start:
        return None
    _min_depth = float(cfg_obj.PBT_MIN_DEPTH_ATR if min_depth_atr is None else min_depth_atr)
    _min_retr = float(cfg_obj.PBT_MIN_RETRACE if min_retrace is None else min_retrace)
    if impulse < float(cfg_obj.PULLBACK_MIN_IMPULSE_ATR) * a or depth < _min_depth * a:
        return None
    retrace = depth / impulse
    if retrace < _min_retr or retrace > float(cfg_obj.PULLBACK_MAX_RETRACE):
        return None
    kind = "negates_prev" if negates_prev else ""
    if not kind and rev_fn is not None:
        rev_bull, rev_bear = rev_fn(k)
        if bool(rev_bull if is_buy else rev_bear):
            kind = "reversal_candle"
    if not kind:
        return None
    sign = 1.0 if is_buy else -1.0
    return {
        "is_buy": bool(is_buy), "idx": int(k), "ts": int(ts[k]), "kind": kind,
        "level": float(sign * hh[k]), "stop_level": float(sign * ll[k]),
        "depth_atr": round(float(depth / a), 2), "retrace": round(float(retrace), 3),
        "pullback_low": float(sign * low), "impulse_top": float(sign * top),
        "invalidation": float(sign * start),
    }

def _reversal_trigger_at(o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray, ts: np.ndarray,
    atr: np.ndarray, k: int, is_buy: bool, cfg_obj: BotConfig,
    rev_fn: Optional[Callable[[int], Tuple[bool, bool]]] = None) -> Optional[Dict[str, Any]]:
    """Stateless: is CLOSED 15m candle k the TURN candle of a fall? (None = no)

    BUY (SELL is the mirror, handled by flipping the arrays). No trend is required: this is the
    candle that ENDS a move, before any trend / cloud / oscillator gate can agree.
      1. a fall: the highest high of the last REVTRIG_LOOKBACK_CANDLES candles before k, then a low
         at least REVTRIG_MIN_LEG_BARS candles later, at least REVTRIG_MIN_LEG_ATR ATR below that top;
      2. that low is candle k itself or at most REVTRIG_MAX_BARS_FROM_LOW candles before it, so k is
         the first turn candle;
      3. candle k is green and EITHER closes above the high of the previous RED candle (it negates
         it) OR is a strong bullish reversal candle (rev_fn, the legacy pattern detector).
    Uses closed candles <= k only, so the verdict for candle k never changes when later candles
    arrive. Returned dict: level = the turn candle's high (BUY) / low (SELL), the price a later candle
    has to break; stop_level = its opposite extreme (a close beyond it voids the turn)."""
    lb = int(cfg_obj.REVTRIG_LOOKBACK_CANDLES)
    if k < 3 or k >= len(c) or k - lb < 0:
        return None
    if is_buy:
        oo, hh, ll, cc = o, h, l, c
    else:
        oo, hh, ll, cc = -o, -l, -h, -c
    a = atr[k]
    if not np.isfinite(a) or a <= 0:
        return None
    if not (np.isfinite(oo[k]) and np.isfinite(cc[k]) and np.isfinite(hh[k]) and np.isfinite(ll[k])
            and np.isfinite(oo[k - 1]) and np.isfinite(cc[k - 1]) and np.isfinite(hh[k - 1])):
        return None
    if not cc[k] > oo[k]:
        return None
    negates_prev = bool(cc[k - 1] < oo[k - 1] and cc[k] > hh[k - 1])
    lo_idx = k - lb
    win_h = hh[lo_idx:k]
    if len(win_h) < 3 or not np.all(np.isfinite(win_h)):
        return None
    ih = lo_idx + int(len(win_h) - 1 - np.argmax(win_h[::-1]))          # top of the fall
    seg_l = ll[ih + 1:k + 1]
    if len(seg_l) == 0 or not np.all(np.isfinite(seg_l)):
        return None
    il = ih + 1 + int(len(seg_l) - 1 - np.argmin(seg_l[::-1]))          # low of the fall
    if il - ih < int(cfg_obj.REVTRIG_MIN_LEG_BARS) or k - il > int(cfg_obj.REVTRIG_MAX_BARS_FROM_LOW):
        return None
    top, low = float(hh[ih]), float(ll[il])
    depth = top - low
    if depth <= 0 or depth < float(cfg_obj.REVTRIG_MIN_LEG_ATR) * a:
        return None
    kind = "negates_prev" if negates_prev else ""
    if not kind and rev_fn is not None:
        rev_bull, rev_bear = rev_fn(k)
        if bool(rev_bull if is_buy else rev_bear):
            kind = "reversal_candle"
    if not kind:
        return None
    sign = 1.0 if is_buy else -1.0
    return {
        "is_buy": bool(is_buy), "idx": int(k), "ts": int(ts[k]), "kind": kind,
        "level": float(sign * hh[k]), "stop_level": float(sign * ll[k]),
        "depth_atr": round(float(depth / a), 2), "leg_top": float(sign * top), "leg_low": float(sign * low),

    }

def _reversal_pb_confirm_scan(o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray, ts: np.ndarray,
    atr: np.ndarray, i15: int, is_buy: bool, cfg_obj: BotConfig,
    rev_fn: Optional[Callable[[int], Tuple[bool, bool]]],
    raw_fns: Dict[str, Callable[[int], Optional[str]]]) -> Dict[str, Dict[str, Any]]:
    """REVERSAL_PB_FIRST_MODE: which reversal families are CONFIRMED on the candle i15 that has just closed?

    A family is confirmed when a TURN candle t (see _reversal_trigger_at: a considerable fall into it, green
    for BUY, then a close above the previous red candle's high or a strong reversal candle),
    1..REVERSAL_PB_CONFIRM_BARS candles before i15, carried that family's raw event (raw_fns[family](t)
    returns a short description, or None), no candle after t closed beyond t's far end, and candle i15 is
    green (red for SELL) and breaks t's high (low): its CLOSE (REVERSAL_PB_BREAK_BY = close) or its HIGH
    (= high). Returns {family: trigger info + "bars_after" + "raw"}; the nearest turn candle wins.
    The caller applies the legacy gate / wick test on candle i15. Stateless: closed candles <= i15 only."""
    out: Dict[str, Dict[str, Any]] = {}
    if is_buy:
        oo, hh, ll, cc = o, h, l, c
    else:
        oo, hh, ll, cc = -o, -l, -h, -c
    if not (np.isfinite(cc[i15]) and np.isfinite(oo[i15]) and np.isfinite(hh[i15])) or not cc[i15] > oo[i15]:
        return out
    by_high = str(cfg_obj.REVERSAL_PB_BREAK_BY) == "high"
    for back in range(1, int(cfg_obj.REVERSAL_PB_CONFIRM_BARS) + 1):
        t = i15 - back
        if t < 3:
            break
        trig = _reversal_trigger_at(o, h, l, c, ts, atr, t, is_buy, cfg_obj, rev_fn)
        if trig is None:
            continue
        trig_hi, trig_lo = float(hh[t]), float(ll[t])
        between = cc[t + 1:i15]
        if len(between) and (not np.all(np.isfinite(between)) or float(np.min(between)) < trig_lo):
            continue                                   # a close beyond the turn candle's far end voids it
        if cc[i15] < trig_lo:
            continue
        broke = (hh[i15] > trig_hi) if by_high else (cc[i15] > trig_hi)
        if not broke:
            continue
        for fam, fn in raw_fns.items():
            if fam in out:
                continue
            try:
                raw = fn(t)
            except Exception:
                raw = None
            if raw:
                out[fam] = {**trig, "bars_after": int(back), "raw": str(raw)}
    return out

def _pullback_trigger_scan(o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray, ts: np.ndarray,
    atr: np.ndarray, i15: int, is_buy: bool, cfg_obj: BotConfig,
    trend_fn: Callable[[int], bool],
    rev_fn: Optional[Callable[[int], Tuple[bool, bool]]] = None,
    want_fresh: bool = True) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Returns (fresh, confirmed) for the candle i15 that has just closed.

    fresh      the trigger info when i15 itself is a trigger candle in the main trend
               (trend_fn(i15) True): this is the prompt "pullback trigger" notice;
    confirmed  the trigger info (+ "bars_after") when a trigger candle t, 1..PBT_CONFIRM_BARS
               candles before i15, qualified at its own close (trend_fn(t) True), no candle
               after it closed beyond its stop_level, and candle i15 is green (red for SELL) and
               breaks the trigger level: its CLOSE above the trigger high (PBT_BREAK_BY = close) or
               its HIGH above it (PBT_BREAK_BY = high). The legacy common gate and the wick /
               reversal test are applied by the caller on candle i15.
    Stateless, so every cron run reaches the same verdict for the same closed candles."""
    if is_buy:
        oo, hh, ll, cc = o, h, l, c
    else:
        oo, hh, ll, cc = -o, -l, -h, -c
    fresh: Optional[Dict[str, Any]] = None
    if want_fresh and trend_fn(i15):
        fresh = _pullback_trigger_at(o, h, l, c, ts, atr, i15, is_buy, cfg_obj, rev_fn)
    confirmed: Optional[Dict[str, Any]] = None
    if not (np.isfinite(cc[i15]) and np.isfinite(oo[i15]) and np.isfinite(hh[i15])) or not cc[i15] > oo[i15]:
        return fresh, None
    by_high = str(cfg_obj.PBT_BREAK_BY) == "high"
    for back in range(1, int(cfg_obj.PBT_CONFIRM_BARS) + 1):
        t = i15 - back
        if t < 3:
            break
        if not trend_fn(t):
            continue
        trig = _pullback_trigger_at(o, h, l, c, ts, atr, t, is_buy, cfg_obj, rev_fn)
        if trig is None:
            continue
        trig_hi, trig_lo = float(hh[t]), float(ll[t])
        between = cc[t + 1:i15]
        if len(between) and (not np.all(np.isfinite(between)) or float(np.min(between)) < trig_lo):
            continue                                   # a close beyond the trigger candle's far end voids it
        if cc[i15] < trig_lo:
            continue
        broke = (hh[i15] > trig_hi) if by_high else (cc[i15] > trig_hi)
        if broke:
            confirmed = dict(trig)
            confirmed["bars_after"] = int(back)
            break
    return fresh, confirmed

def _divergence_pullback_state(o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray,
    atr: np.ndarray, ppohist: np.ndarray, rsi: np.ndarray, i15: int,
    is_buy: bool, cfg_obj: BotConfig, vol: Optional[np.ndarray] = None,
    mom: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """Stateless: is a with-trend entry on closed candle i15 firing into a divergence-led pullback?

    is_buy=True asks about a BUY (continuation of an up-move): is there a CONFIRMED bearish
    divergence (price makes an equal/higher swing high while the PPO histogram and/or the
    smoothed RSI makes a lower one) that is still valid, with no confirmed resumption since?
    is_buy=False is the exact mirror (bullish divergence at swing lows, for a SELL).

    state   "active"   divergence valid, not released            -> veto when the rule is live
            "pending"  divergence valid but DIV_VETO_REQUIRE_STRUCTURE is on and the neckline
                       (lowest low between the two swing highs) has not been closed through yet
            "released" a divergence was found and has been released; info["release"] says why:
                       "invalidated" a close beyond the divergence extreme (+ DIV_VETO_INVALIDATE_ATR ATR),
                       "resumed" a close beyond ANY lower swing high formed after it
                       (confirmed swing break = the trend moves again), "ttl" older than DIV_VETO_TTL_BARS
            "none"     no divergence in the TTL window
            status "unknown" = missing / non-finite data: the caller treats it as no veto (fail open).
    Closed candles <= i15 only; swings are confirmed by EXHAUSTION_SWING_BARS candles on each side
    (same pivot rule, lookback and RSI threshold as _exhaustion_risk), so the verdict for a candle
    never changes when later candles arrive. No state is stored anywhere."""
    base: Dict[str, Any] = {"status": "unknown", "state": "none", "veto": False, "release": ""}
    lb = int(cfg_obj.EXHAUSTION_LOOKBACK_CANDLES)
    swing = int(cfg_obj.EXHAUSTION_SWING_BARS)
    ttl = int(cfg_obj.DIV_VETO_TTL_BARS)
    if i15 < 30 or i15 >= len(c):
        return base
    start = max(0, i15 - lb)
    if i15 - start < 30:
        return base
    a = float(atr[i15])
    if not np.isfinite(a) or a <= 0:
        return base
    if is_buy:
        hh, ll, cc, ph, rr = h, l, c, ppohist, rsi
    else:
        hh, ll, cc, ph, rr = -l, -h, -c, -ppohist, -rsi
    if not (np.all(np.isfinite(hh[start:i15 + 1])) and np.all(np.isfinite(ll[start:i15 + 1]))
            and np.all(np.isfinite(cc[start:i15 + 1]))):
        return base
    out = dict(base)
    out["status"] = "ok"
    sh: List[int] = []
    for j in range(start + swing, i15 - swing + 1):
        hj = hh[j]
        if hj > np.max(hh[j - swing:j]) and hj >= np.max(hh[j + 1:j + swing + 1]):
            sh.append(j)
    min_votes = int(cfg_obj.DIV_VETO_MIN_VOTES)
    rsi_min = float(cfg_obj.EXHAUSTION_RSI_DIV_MIN)
    mm: Optional[np.ndarray] = None
    if bool(cfg_obj.DIV_USE_MOMENTUM) and mom is not None and len(mom) > i15:
        mm = np.asarray(mom, dtype=float) if is_buy else -np.asarray(mom, dtype=float)
    found: Optional[Tuple[int, int, bool, bool]] = None
    expired = False
    for k in range(len(sh) - 1, 0, -1):
        j1, j2 = sh[k - 1], sh[k]
        if i15 - j2 > ttl:
            expired = True
            break
        if hh[j2] < hh[j1]:
            continue
        ppo_div = bool(np.isfinite(ph[j1]) and np.isfinite(ph[j2]) and ph[j2] < ph[j1])
        rsi_div = bool(np.isfinite(rr[j1]) and np.isfinite(rr[j2]) and rr[j2] < rr[j1] - rsi_min)
        if int(ppo_div) + int(rsi_div) >= min_votes:
            found = (j1, j2, ppo_div, rsi_div)
            break
    if found is None:
        if expired:
            out["release"] = "ttl"
            out["state"] = "released"
        return out
    j1, j2, ppo_div, rsi_div = found
    # Volume is only RECORDED here (never a vote, never changes the veto): relative volume of the move into the second
    # extreme versus the move away from the first (vol_ratio), and how busy the second extreme itself was (vol_clx).
    if vol is not None:
        _lv = _leg_volume(h, l, vol, j1, j2, not is_buy, int(cfg_obj.HIDDEN_DIV_VOL_BASELINE_BARS))
        if _lv["ok"]:
            out["vol_ratio"], out["vol_clx"] = round(float(_lv["ratio"]), 3), round(float(_lv["clx"]), 3)
    # The 15m Momentum Oscillator is a third vote counted AFTER the divergence is found by PPO / RSI (so the veto
    # never changes); it is used by DIV_REVERSAL_MIN_VOTES, DIV_VETO_SHOW_MIN_VOTES and the message line.
    mom_div = bool(mm is not None and np.isfinite(mm[j1]) and np.isfinite(mm[j2]) and mm[j2] < mm[j1])
    ext = float(hh[j2])
    sign = 1.0 if is_buy else -1.0
    out.update({
        "j2_age": int(i15 - j2), "ppo_div": int(ppo_div), "rsi_div": int(rsi_div), "mom_div": int(mom_div),
        "votes": int(ppo_div) + int(rsi_div) + int(mom_div), "level": round(sign * ext, 8),
    })
    after = cc[j2 + 1:i15 + 1]
    buf = float(cfg_obj.DIV_VETO_INVALIDATE_ATR) * a
    if len(after) and float(np.max(after)) > ext + buf:
        out["state"], out["release"] = "released", "invalidated"
        return out
    for jr in (j for j in sh if j > j2 and hh[j] < ext):
        if i15 > jr and float(np.max(cc[jr + 1:i15 + 1])) > float(hh[jr]):
            out["state"], out["release"] = "released", "resumed"
            return out
    neck = float(np.min(ll[j1:j2 + 1]))
    out["neckline"] = round(sign * neck, 8)
    struck = bool(len(after) and float(np.min(after)) < neck)
    out["struct_break"] = int(struck)
    if bool(cfg_obj.DIV_VETO_REQUIRE_STRUCTURE) and not struck:
        out["state"] = "pending"
        return out
    out["state"], out["veto"] = "active", True

    return out

def _leg_volume(h: np.ndarray, l: np.ndarray, vol: Optional[np.ndarray], j1: int, j2: int,
                between_high: bool, base_bars: int) -> Dict[str, Any]:
    """Relative-volume read of the two legs between confirmed swings j1 < j2 (closed candles only). The turn between
    them, jm, is the highest high (between_high True: swing LOWS j1 / j2) or the lowest low (False: swing HIGHS) in
    j1..j2. Leg A = candles j1+1..jm (the move away from the first swing), leg B = candles jm+1..j2 (the move into
    the second swing): they never overlap and nothing after j2 is used. Each candle's volume is divided by the median
    volume of the `base_bars` candles before it (at least 20 needed), so a quiet session or a busy hour does not
    bias the comparison. Returns ok (False when volume is missing, has a gap or there is no turn between the swings),
    a / b = mean relative volume of leg A / leg B, ratio = b / a and clx = relative volume of the candle at j2."""
    out: Dict[str, Any] = {"ok": False, "a": float("nan"), "b": float("nan"), "ratio": float("nan"), "clx": float("nan")}
    if vol is None or not (0 <= j1 < j2 < len(vol)):
        return out
    seg = h[j1:j2 + 1] if between_high else l[j1:j2 + 1]
    jm = j1 + int(np.argmax(seg) if between_high else np.argmin(seg))
    if not (j1 < jm < j2):
        return out
    v = np.asarray(vol, dtype=float)

    def _rel(k: int) -> float:
        base = v[max(0, k - base_bars):k]
        base = base[np.isfinite(base)]
        if len(base) < 20 or not np.isfinite(v[k]):
            return float("nan")
        med = float(np.median(base))
        return float(v[k]) / med if med > 0 else float("nan")

    ra = [_rel(k) for k in range(j1 + 1, jm + 1)]
    rb = [_rel(k) for k in range(jm + 1, j2 + 1)]
    if not (bool(np.all(np.isfinite(ra))) and bool(np.all(np.isfinite(rb)))):
        return out
    a, b = float(np.mean(ra)), float(np.mean(rb))
    if a > 0:
        out.update({"ok": True, "a": a, "b": b, "ratio": b / a, "clx": _rel(j2)})
    return out

def _hidden_divergence_state(o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray,
    atr: np.ndarray, ppohist: np.ndarray, rsi: np.ndarray, i15: int,
    is_buy: bool, cfg_obj: BotConfig, vol: Optional[np.ndarray] = None,
    mom: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """Stateless: is there a CONFIRMED hidden (continuation) divergence in force on closed candle i15?
    is_buy=True: two consecutive confirmed swing lows j1 < j2 where price makes a HIGHER low while the
    PPO histogram and/or the smoothed RSI makes a LOWER low, and (HIDDEN_DIV_USE_MOMENTUM) the 15m Momentum Oscillator
    makes a lower low, and (HIDDEN_DIV_USE_VOLUME) the pullback into the second swing has weaker relative volume than
    the impulse before it: HIDDEN_DIV_MIN_VOTES of those votes, at least one of them an oscillator, inside a rising
    structure (HIDDEN_DIV_REQUIRE_TREND: the last two confirmed swing highs also rising). is_buy=False is the
    exact mirror (lower high in price, higher high in the oscillator).

    state   "active"   in force: second swing not older than HIDDEN_DIV_TTL_BARS and no close beyond it
            "released" it was found and is over; info["release"] says why: "invalidated" (a close below the
                       second swing low, above the second swing high for a SELL) or "ttl"
            "none"     nothing found (info["release"] = "no_trend" when it was found but the structure is not
                       rising)
            status "unknown" = missing / non-finite data: callers show and store nothing (fail open).
    Closed candles <= i15 only; swings are confirmed by EXHAUSTION_SWING_BARS candles on each side (same pivot
    rule, lookback and RSI threshold as _divergence_pullback_state), so the verdict for a candle never changes
    when later candles arrive. Nothing is stored anywhere. info["break"] = 1 when a close after the second swing
    is already beyond the top of the pattern (price has resumed)."""
    base: Dict[str, Any] = {"status": "unknown", "state": "none", "release": ""}
    lb = int(cfg_obj.EXHAUSTION_LOOKBACK_CANDLES)
    swing = int(cfg_obj.EXHAUSTION_SWING_BARS)
    ttl = int(cfg_obj.HIDDEN_DIV_TTL_BARS)
    if i15 < 30 or i15 >= len(c):
        return base
    start = max(0, i15 - lb)
    if i15 - start < 30:
        return base
    a = float(atr[i15])
    if not np.isfinite(a) or a <= 0:
        return base
    if is_buy:
        lo, hi, cc, ph, rr = l, h, c, ppohist, rsi
    else:
        lo, hi, cc, ph, rr = -h, -l, -c, -ppohist, -rsi
    if not (np.all(np.isfinite(lo[start:i15 + 1])) and np.all(np.isfinite(hi[start:i15 + 1]))
            and np.all(np.isfinite(cc[start:i15 + 1]))):
        return base
    out = dict(base)
    out["status"] = "ok"
    lows: List[int] = []
    highs: List[int] = []
    for j in range(start + swing, i15 - swing + 1):
        if lo[j] < np.min(lo[j - swing:j]) and lo[j] <= np.min(lo[j + 1:j + swing + 1]):
            lows.append(j)
        if hi[j] > np.max(hi[j - swing:j]) and hi[j] >= np.max(hi[j + 1:j + swing + 1]):
            highs.append(j)
    vol_ok = vol is not None and len(vol) > i15
    use_vol = bool(cfg_obj.HIDDEN_DIV_USE_VOLUME) and vol_ok
    mm: Optional[np.ndarray] = None
    if bool(cfg_obj.HIDDEN_DIV_USE_MOMENTUM) and mom is not None and len(mom) > i15:
        mm = np.asarray(mom, dtype=float) if is_buy else -np.asarray(mom, dtype=float)
    min_votes = min(int(cfg_obj.HIDDEN_DIV_MIN_VOTES), 2 + int(mm is not None) + int(use_vol))
    vol_ratio = float(cfg_obj.HIDDEN_DIV_VOL_RATIO)
    vol_base = int(cfg_obj.HIDDEN_DIV_VOL_BASELINE_BARS)
    rsi_min = float(cfg_obj.EXHAUSTION_RSI_DIV_MIN)
    min_sep = int(cfg_obj.HIDDEN_DIV_MIN_SEP_BARS)
    max_sep = int(cfg_obj.HIDDEN_DIV_MAX_SEP_BARS)
    found: Optional[Tuple[int, int, bool, bool, bool, bool, Optional[float]]] = None
    expired = False
    for k in range(len(lows) - 1, 0, -1):
        j1, j2 = lows[k - 1], lows[k]
        if i15 - j2 > ttl:
            expired = True
            break
        if not (min_sep <= j2 - j1 <= max_sep) or not lo[j2] > lo[j1]:
            continue
        ppo_div = bool(np.isfinite(ph[j1]) and np.isfinite(ph[j2]) and ph[j2] < ph[j1])
        rsi_div = bool(np.isfinite(rr[j1]) and np.isfinite(rr[j2]) and rr[j2] < rr[j1] - rsi_min)
        mom_div = bool(mm is not None and np.isfinite(mm[j1]) and np.isfinite(mm[j2]) and mm[j2] < mm[j1])
        vol_div = False
        vol_rat: Optional[float] = None
        if vol_ok:
            _lv = _leg_volume(h, l, vol, j1, j2, is_buy, vol_base)
            if _lv["ok"]:
                vol_rat = float(_lv["ratio"])
                vol_div = bool(vol_rat <= vol_ratio)
        if ((ppo_div or rsi_div or mom_div)
                and int(ppo_div) + int(rsi_div) + int(mom_div) + int(vol_div and use_vol) >= min_votes):
            found = (j1, j2, ppo_div, rsi_div, mom_div, vol_div, vol_rat)
            break
    if found is None:
        if expired:
            out["state"], out["release"] = "released", "ttl"
        return out
    j1, j2, ppo_div, rsi_div, mom_div, vol_div, vol_rat = found
    if bool(cfg_obj.HIDDEN_DIV_REQUIRE_TREND):
        if len(highs) < 2 or not hi[highs[-1]] > hi[highs[-2]]:
            out["release"] = "no_trend"
            return out
    sign = 1.0 if is_buy else -1.0
    out.update({
        "j2_age": int(i15 - j2), "sep": int(j2 - j1), "ppo_div": int(ppo_div), "rsi_div": int(rsi_div),
        "mom_div": int(mom_div), "vol_div": int(vol_div), "vol_vote": int(vol_div and use_vol),
        "votes": int(ppo_div) + int(rsi_div) + int(mom_div) + int(vol_div and use_vol),
        "vol_ratio": round(vol_rat, 3) if vol_rat is not None else None,
        "level": round(sign * float(lo[j2]), 8),
    })
    after = cc[j2 + 1:i15 + 1]
    if len(after) and float(np.min(after)) < float(lo[j2]):
        out["state"], out["release"] = "released", "invalidated"
        return out
    out["break"] = int(bool(len(after) and float(np.max(after)) > float(np.max(hi[j1:j2 + 1]))))
    out["state"] = "active"
    return out

def _hidden_div_trigger_scan(o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray, ts: np.ndarray,
    atr: np.ndarray, ppohist: np.ndarray, rsi: np.ndarray, i15: int, is_buy: bool, cfg_obj: BotConfig,
    rev_fn: Optional[Callable[[int], Tuple[bool, bool]]] = None,
    want_fresh: bool = True, vol: Optional[np.ndarray] = None,
    mom: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """Stateless three-step read of a hidden (continuation) divergence
    Returns {"info", "watch", "fresh", "confirmed"}:
      info       the _hidden_divergence_state verdict for i15 (nothing below is filled unless state is "active")
      watch      the divergence is in force and its second swing is at most HIDDEN_DIV_WATCH_MAX_AGE_BARS old
                 (dict: j2_ts, age, sep, level = the level whose close beyond it voids the pattern, oscillators)
      fresh      i15 itself is a TRIGGER candle: it closes after the second swing, within
                 HIDDEN_DIV_TRIGGER_MAX_AGE_BARS of it, and is green (red for SELL) AND either closes beyond the
                 previous opposite-colour candle's high (low) or is a strong reversal candle (rev_fn)
      confirmed  a trigger candle t, 1..HIDDEN_DIV_CONFIRM_BARS candles before i15, whose level (its high for BUY,
                 low for SELL) the green (red) candle i15 breaks (by close or by high, HIDDEN_DIV_BREAK_BY) while no
                 close in between went beyond the trigger candle's far end. The caller applies the legacy common
                 gate and the wick-or-reversal test to candle i15.
    Everything is judged on closed candles <= i15, so a later run reaches the same verdict for the same candles."""
    out: Dict[str, Any] = {"info": {}, "watch": None, "fresh": None, "confirmed": None}
    info = _hidden_divergence_state(o, h, l, c, atr, ppohist, rsi, i15, is_buy, cfg_obj, vol, mom)
    out["info"] = info
    if info.get("status") != "ok" or info.get("state") != "active":
        return out
    age = int(info["j2_age"])
    j2 = i15 - age
    if j2 < 1 or i15 >= len(c):
        return out
    if is_buy:
        oo, hh, ll, cc = o, h, l, c
    else:
        oo, hh, ll, cc = -o, -l, -h, -c
    sign = 1.0 if is_buy else -1.0
    void = float(info["level"])
    max_age = int(cfg_obj.HIDDEN_DIV_TRIGGER_MAX_AGE_BARS)
    if age <= int(cfg_obj.HIDDEN_DIV_WATCH_MAX_AGE_BARS):
        out["watch"] = {
            "is_buy": bool(is_buy), "idx": int(i15), "ts": int(ts[i15]), "j2_ts": int(ts[j2]), "age": age,
            "sep": int(info.get("sep", 0)),
            "ppo_div": int(info.get("ppo_div", 0)), "rsi_div": int(info.get("rsi_div", 0)),
            "mom_div": int(info.get("mom_div", 0)), "vol_div": int(info.get("vol_div", 0)), "vol_vote": int(info.get("vol_vote", 0)),
            "vol_ratio": info.get("vol_ratio"), "level": void,
        }

    def _trigger_at(k: int) -> Optional[Dict[str, Any]]:
        if k <= j2 or k < 1 or k - j2 > max_age or k >= len(c):
            return None
        vals = (oo[k], cc[k], hh[k], ll[k], oo[k - 1], cc[k - 1], hh[k - 1])
        if not all(np.isfinite(v) for v in vals):
            return None
        if not cc[k] > oo[k]:
            return None
        kind = ""
        if cc[k - 1] < oo[k - 1] and cc[k] > hh[k - 1]:
            kind = "negates_prev"
        elif rev_fn is not None:
            rev_bull, rev_bear = rev_fn(k)
            if bool(rev_bull if is_buy else rev_bear):
                kind = "reversal_candle"
        if not kind:
            return None
        pb: Optional[Dict[str, Any]] = None
        if bool(cfg_obj.HIDDEN_DIV_REQUIRE_PULLBACK):
            # Pullback-first: the pullback into the second swing must be a real one (a deep retracement of the
            # preceding leg, same test as the pullback trigger) and the second swing must be its bottom.
            pb = _pullback_trigger_at(
                o, h, l, c, ts, atr, k, is_buy, cfg_obj, rev_fn,
                min_retrace=float(cfg_obj.HIDDEN_DIV_PB_MIN_RETRACE),
                min_depth_atr=float(cfg_obj.HIDDEN_DIV_PB_MIN_DEPTH_ATR),
                max_bars_from_low=int(cfg_obj.HIDDEN_DIV_PB_MAX_BARS_FROM_LOW))
            if pb is None or not np.isclose(float(pb["pullback_low"]), void, rtol=1e-9, atol=0.0):
                return None
        return {
            "is_buy": bool(is_buy), "idx": int(k), "ts": int(ts[k]), "j2_ts": int(ts[j2]), "kind": kind,
            "level": float(sign * hh[k]), "stop_level": void, "trigger_far": float(sign * ll[k]),
            "depth_atr": pb.get("depth_atr") if pb else None, "retrace": pb.get("retrace") if pb else None,
            "age": age, "sep": int(info.get("sep", 0)),
            "ppo_div": int(info.get("ppo_div", 0)), "rsi_div": int(info.get("rsi_div", 0)),
            "mom_div": int(info.get("mom_div", 0)), "vol_div": int(info.get("vol_div", 0)), "vol_vote": int(info.get("vol_vote", 0)),
            "vol_ratio": info.get("vol_ratio"),
        }
    if want_fresh:
        out["fresh"] = _trigger_at(i15)
    if not (np.isfinite(cc[i15]) and np.isfinite(oo[i15]) and np.isfinite(hh[i15])) or not cc[i15] > oo[i15]:
        return out
    by_high = str(cfg_obj.HIDDEN_DIV_BREAK_BY) == "high"
    for back in range(1, int(cfg_obj.HIDDEN_DIV_CONFIRM_BARS) + 1):
        t = i15 - back
        trig = _trigger_at(t)
        if trig is None:
            continue
        trig_hi, trig_lo = float(hh[t]), float(ll[t])
        between = cc[t + 1:i15]
        if len(between) and (not np.all(np.isfinite(between)) or float(np.min(between)) < trig_lo):
            continue                                   # a close beyond the trigger candle's far end voids it
        if cc[i15] < trig_lo:
            continue
        broke = (hh[i15] > trig_hi) if by_high else (cc[i15] > trig_hi)
        if broke:
            conf = dict(trig)
            conf["bars_after"] = int(back)
            out["confirmed"] = conf
            break
    return out

def _exhaustion_risk(o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray,
    atr: np.ndarray, ppohist: np.ndarray, rsi: np.ndarray, i15: int,
    is_buy: bool, cfg_obj: BotConfig) -> Tuple[int, Dict[str, Any]]:
    """Stateless late-trend exhaustion score for an entry on closed candle i15.

    Answers: is this signal firing at the END of a mature, stretched move?
    Three independent categories, two votes each (score 0-6):
      EXT   extension : run extreme far from the baseline EMA (ATR units); many
                        consecutive higher swing highs (lower lows for SELL)
      MOM   momentum  : price swing high >= previous one while PPO histogram /
                        RSI is lower (divergence at confirmed swings only)
      FAIL  failure   : little room (in stop distances) between entry and the run
                        extreme; run-extreme candle rejected (big wick) or broke the
                        previous swing and closed back inside it
    Uses closed candles <= i15 and swings confirmed by SWING_BARS candles, so it
    never repaints and never looks ahead. SELL mirrors the arrays. Missing or
    non-finite data returns status "unknown" with score 0 (no vote, never a veto).
    """
    unknown: Tuple[int, Dict[str, Any]] = (
        0, {"status": "unknown", "score": 0, "cats": 0, "veto": False, "reasons": []})
    lb = int(cfg_obj.EXHAUSTION_LOOKBACK_CANDLES)
    swing = int(cfg_obj.EXHAUSTION_SWING_BARS)
    if i15 < 30 or i15 >= len(c):
        return unknown
    start = max(0, i15 - lb)
    if i15 - start < 30:
        return unknown
    a = float(atr[i15])
    if not np.isfinite(a) or a <= 0:
        return unknown
    if is_buy:
        oo, hh, ll, cc, ph, rr = o, h, l, c, ppohist, rsi
    else:
        oo, hh, ll, cc, ph, rr = -o, -l, -h, -c, -ppohist, -rsi
    if not (np.all(np.isfinite(hh[start:i15 + 1])) and np.all(np.isfinite(cc[start:i15 + 1]))
            and np.all(np.isfinite(ll[start:i15 + 1])) and np.all(np.isfinite(oo[start:i15 + 1]))):
        return unknown

    # ── baseline EMA (trend anchor), seeded 3 periods back ──
    p = int(cfg_obj.EXHAUSTION_BASELINE_EMA)
    alpha = 2.0 / (p + 1.0)
    seg = cc[max(0, i15 - 3 * p):i15 + 1]
    ema = float(seg[0])
    for v in seg[1:]:
        ema += alpha * (float(v) - ema)

    # ── latest run extreme ──
    run_lo = max(start, i15 - int(cfg_obj.EXHAUSTION_RUN_BARS) + 1)
    seg_h = hh[run_lo:i15 + 1]
    ih = run_lo + int(len(seg_h) - 1 - np.argmax(seg_h[::-1]))
    run_hi = float(hh[ih])
    ext_atr = (run_hi - ema) / a

    # ── confirmed swing highs (strictly above the left bars, not below the right bars) ──
    sh: List[int] = []
    for j in range(start + swing, i15 - swing + 1):
        hj = hh[j]
        if hj > np.max(hh[j - swing:j]) and hj >= np.max(hh[j + 1:j + swing + 1]):
            sh.append(j)
    legs = 1 if sh else 0
    for k in range(len(sh) - 1, 0, -1):
        if hh[sh[k]] > hh[sh[k - 1]]:
            legs += 1
        else:
            break

    # ── divergence between the last two confirmed swing highs ──
    ppo_div = rsi_div = False
    if len(sh) >= 2:
        j1, j2 = sh[-2], sh[-1]
        if i15 - j2 <= int(cfg_obj.EXHAUSTION_DIV_MAX_AGE_BARS) and hh[j2] >= hh[j1]:
            if np.isfinite(ph[j1]) and np.isfinite(ph[j2]) and ph[j2] < ph[j1]:
                ppo_div = True
            if np.isfinite(rr[j1]) and np.isfinite(rr[j2]) and rr[j2] < rr[j1] - float(cfg_obj.EXHAUSTION_RSI_DIV_MIN):
                rsi_div = True

    # ── room to the run extreme, in stop distances (only for a pullback entry) ──
    risk_abs = float(cfg_obj.OUTCOME_MAE_LOSS_PCT) / 100.0 * abs(float(c[i15]))
    room_r: Optional[float] = None
    if ih < i15 and risk_abs > 0:
        room = run_hi - float(cc[i15])
        if room > 0:
            room_r = room / risk_abs

    # ── rejection at the run extreme (only while the extreme is fresh) ──
    rng = float(hh[ih] - ll[ih])
    top_wick = float(hh[ih] - max(oo[ih], cc[ih])) / rng if rng > 0 else 0.0
    prior = [j for j in sh if j < ih]
    top_age = int(i15 - ih)
    fresh_top = top_age <= int(cfg_obj.EXHAUSTION_TOP_MAX_AGE_BARS)
    rej_wick = bool(fresh_top and top_wick >= float(cfg_obj.EXHAUSTION_TOP_WICK_RATIO))
    rej_break = bool(fresh_top and prior and hh[ih] > hh[prior[-1]] and cc[ih] <= hh[prior[-1]])
    rejected = rej_wick or rej_break

    # ── provisional momentum fade: a fresh high cannot be a confirmed swing yet, so compare
    #    the histogram / RSI at that high with their own recent peak (closed candles only) ──
    mom_fade = False
    fb = int(cfg_obj.EXHAUSTION_MOM_FADE_BARS)
    if (i15 - ih) <= swing and ih - fb >= start:
        pk_ph, pk_rr = ph[ih - fb:ih], rr[ih - fb:ih]
        if (np.all(np.isfinite(pk_ph)) and np.all(np.isfinite(pk_rr))
                and np.isfinite(ph[ih]) and np.isfinite(rr[ih])):
            mom_fade = bool(ph[ih] < float(np.max(pk_ph))
                            and rr[ih] < float(np.max(pk_rr)) - float(cfg_obj.EXHAUSTION_RSI_DIV_MIN))

    ext_vote = ext_atr >= float(cfg_obj.EXHAUSTION_EXT_ATR)
    legs_vote = legs >= int(cfg_obj.EXHAUSTION_MIN_LEGS)
    room_vote = room_r is not None and room_r < float(cfg_obj.EXHAUSTION_MIN_ROOM_R)
    ext_pts = int(ext_vote) + int(legs_vote)
    fade_vote = bool(mom_fade and cfg_obj.EXHAUSTION_PROVISIONAL_MOMENTUM)
    mom_pts = min(2, int(ppo_div) + int(rsi_div) + int(fade_vote))
    fail_pts = int(room_vote) + int(rejected)
    score = ext_pts + mom_pts + fail_pts
    cats = int(ext_pts > 0) + int(mom_pts > 0) + int(fail_pts > 0)
    reasons: List[str] = []
    if ext_vote:
        reasons.append("EXT_ATR")
    if legs_vote:
        reasons.append("LEGS")
    if ppo_div:
        reasons.append("PPO_DIV")
    if rsi_div:
        reasons.append("RSI_DIV")
    if fade_vote:
        reasons.append("MOM_FADE")
    if room_vote:
        reasons.append("NO_ROOM")
    if rejected:
        reasons.append("TOP_REJECT")
    veto = bool(score >= int(cfg_obj.EXHAUSTION_VETO_SCORE) and cats >= int(cfg_obj.EXHAUSTION_MIN_CATEGORIES))
    return score, {
        "status": "ok", "score": int(score), "cats": int(cats), "veto": veto, "reasons": reasons,
        "ext_pts": ext_pts, "mom_pts": mom_pts, "fail_pts": fail_pts,
        "ext_atr": round(float(ext_atr), 2), "legs": int(legs),
        "ppo_div": int(ppo_div), "rsi_div": int(rsi_div),
        "room_r": None if room_r is None else round(float(room_r), 2),
        "top_wick": round(float(top_wick), 2), "top_age": top_age,
        "mom_fade": int(mom_fade), "rej_wick": int(rej_wick), "rej_break": int(rej_break),
        "v_ext": int(ext_vote), "v_legs": int(legs_vote), "v_room": int(room_vote),
    }

def _prior_leg_direction(closes: np.ndarray, highs: np.ndarray, lows: np.ndarray, end_idx: int, lookback: int) -> int:
    first = end_idx - lookback
    if end_idx < 0 or first < 0 or end_idx >= len(closes):
        return 0
    win_c = closes[first:end_idx + 1]
    win_h = highs[first:end_idx + 1]
    win_l = lows[first:end_idx + 1]
    if np.any(np.isnan(win_c)) or np.any(np.isnan(win_h)) or np.any(np.isnan(win_l)):
        return 0
    last_close = float(win_c[-1])
    if last_close <= 0:
        return 0
    avg_range = float(np.mean(win_h - win_l))
    if avg_range <= 1e-12:
        return 0
    if last_close > 0 and (avg_range / last_close) < 1e-5:  # Less than 0.001% average range
        return 0
    margin = Constants.REVERSAL_PRIOR_LEG_MIN_RANGE_MULT * avg_range
    hi = float(np.max(win_c))
    lo = float(np.min(win_c))
    drawdown = hi - last_close
    runup    = last_close - lo
    if drawdown >= margin and drawdown >= runup:
        return -1
    if runup >= margin and runup >= drawdown:
        return 1
    return 0

def _fib_reversal_swing_info(h: np.ndarray, l: np.ndarray, c: np.ndarray, i15: int, is_buy: bool, cfg_obj):
    lookback_start = max(0, i15 - cfg_obj.FIB_REVERSAL_SWING_LOOKBACK_CANDLES)
    if i15 - 1 < lookback_start:
        return False, None, None, None

    def _pivots_for(length):
        if i15 - 1 < length:
            return [], []
        return _get_minor_swings(h, l, length, start=lookback_start, end=i15 - 1)

    tops, btms = _pivots_for(cfg_obj.FIB_REVERSAL_SWING_LENGTH)
    pivots = btms if is_buy else tops
    if len(pivots) < 1:
        tops, btms = _pivots_for(cfg_obj.FIB_REVERSAL_MAJOR_SWING_LENGTH)
        pivots = btms if is_buy else tops
    if len(pivots) < 1:
        return False, None, None, None

    anchor_idx, anchor_price, anchor_k = pivots[-1]
    prior_pivot = pivots[-2] if len(pivots) >= 2 else None
    zone_lo_pct, zone_hi_pct = cfg_obj.FIB_REVERSAL_ZONE_LOW, cfg_obj.FIB_REVERSAL_ZONE_HIGH

    if is_buy:
        # Measure completed leg up to (but not including) the current candle
        window = h[anchor_k:i15]
        if window.size == 0 or np.all(np.isnan(window)):
            return False, None, None, prior_pivot
        leg_high = float(np.nanmax(window))
        leg_low = anchor_price
        if leg_high <= leg_low:
            return False, None, None, prior_pivot
        touch_price = l[i15]
        fib_hi = leg_high - zone_lo_pct * (leg_high - leg_low)
        fib_lo = leg_high - zone_hi_pct * (leg_high - leg_low)
    else:
        # Measure completed leg up to (but not including) the current candle
        window = l[anchor_k:i15]
        if window.size == 0 or np.all(np.isnan(window)):
            return False, None, None, prior_pivot
        leg_low = float(np.nanmin(window))
        leg_high = anchor_price
        if leg_high <= leg_low:
            return False, None, None, prior_pivot
        touch_price = h[i15]
        fib_lo = leg_low + zone_lo_pct * (leg_high - leg_low)
        fib_hi = leg_low + zone_hi_pct * (leg_high - leg_low)

    if not np.isfinite(touch_price) or not np.isfinite(c[i15]):
        return False, None, None, prior_pivot

    # 1. Wick must have reached the zone (at least the 50% level)
    if is_buy:
        reached_zone = bool(l[i15] <= fib_hi)
    else:
        reached_zone = bool(h[i15] >= fib_lo)
    if not reached_zone:
        return False, None, None, prior_pivot

    # 2. Close-rejection: close must snap back out of the zone
    if is_buy and c[i15] <= fib_lo:
        return False, None, None, prior_pivot
    if not is_buy and c[i15] >= fib_hi:
        return False, None, None, prior_pivot

    # 3. Deep-retracement invalidation (close beyond 88.6% kills the leg)
    deep_invalid = 0.886
    if is_buy:
        deep_level = leg_high - deep_invalid * (leg_high - leg_low)
        if c[i15] < deep_level:
            return False, None, None, prior_pivot
    else:
        deep_level = leg_low + deep_invalid * (leg_high - leg_low)
        if c[i15] > deep_level:
            return False, None, None, prior_pivot

    return True, anchor_k, anchor_price, prior_pivot

def _fib_reversal_divergence(prior_pivot: Optional[Tuple[int, float, int]], anchor_k: Optional[int], anchor_price: Optional[float], rsi_arr: Optional[np.ndarray], ppo_arr: Optional[np.ndarray], is_buy: bool, cfg_obj) -> bool:
    if prior_pivot is None or anchor_k is None or anchor_price is None:
        return False
    _, prior_price, prior_k = prior_pivot

    # Reject stale divergence: prior swing too far from anchor
    if (anchor_k - prior_k) > cfg_obj.FIB_REVERSAL_MAX_DIVERGENCE_AGE_BARS:
        return False

    price_ok = (anchor_price <= prior_price) if is_buy else (anchor_price >= prior_price)
    if not price_ok:
        return False

    for arr in (rsi_arr, ppo_arr):
        if arr is None or anchor_k >= len(arr) or prior_k >= len(arr) or anchor_k < 0 or prior_k < 0:
            continue
        osc_now, osc_prior = arr[anchor_k], arr[prior_k]
        if not (np.isfinite(osc_now) and np.isfinite(osc_prior)):
            continue
        if (osc_now > osc_prior) if is_buy else (osc_now < osc_prior):
            return True
    return False

def _fib_reversal_volume_exhaustion(volume: Optional[np.ndarray], volume_ema: Optional[np.ndarray], i15: int, cfg_obj) -> bool:
    if volume is None or volume_ema is None:
        return False
    n_lb = cfg_obj.FIB_REVERSAL_VOL_DRYUP_LOOKBACK
    if i15 < 2 * n_lb or i15 >= len(volume) or i15 >= len(volume_ema):
        return False

    recent = volume[i15 - n_lb:i15]
    baseline = volume[i15 - 2 * n_lb:i15 - n_lb]
    if recent.size == 0 or baseline.size == 0 or np.any(np.isnan(recent)) or np.any(np.isnan(baseline)):
        return False
    dryup_ok = bool(np.mean(recent) < np.mean(baseline))

    vol_now = volume[i15]
    ema_now = volume_ema[i15]
    if not (np.isfinite(vol_now) and np.isfinite(ema_now)) or ema_now <= 0:
        return False
    spike_ok = bool(vol_now > ema_now * cfg_obj.FIB_REVERSAL_VOL_SPIKE_MULT)

    return dryup_ok and spike_ok

def _fib_reversal_confluence_vote(h: np.ndarray, l: np.ndarray, c: np.ndarray, volume: Optional[np.ndarray], volume_ema: Optional[np.ndarray], rsi_arr: Optional[np.ndarray], ppo_arr: Optional[np.ndarray], i15: int, is_buy: bool, cfg_obj, wick_or_pattern_ok: bool) -> Tuple[bool, int, Dict[str, bool]]:
    fib_ok, anchor_k, anchor_price, prior_pivot = _fib_reversal_swing_info(h, l, c, i15, is_buy, cfg_obj)
    divergence_ok = (
        _fib_reversal_divergence(prior_pivot, anchor_k, anchor_price, rsi_arr, ppo_arr, is_buy, cfg_obj)
        if fib_ok else False
    )
    volume_ok = _fib_reversal_volume_exhaustion(volume, volume_ema, i15, cfg_obj)
    votes = {
        "wick_or_pattern": bool(wick_or_pattern_ok),
        "fib_zone": bool(fib_ok),
        "divergence": bool(divergence_ok),
        "volume_exhaustion": bool(volume_ok),
    }
    passed = sum(votes.values())
    vote_ok = bool(passed >= cfg_obj.FIB_REVERSAL_CONFLUENCE_REQUIRED)
    return vote_ok, passed, votes

# ═══════════════════════════════════════════════════════════════════════════
# Auto Trendline (port of the Pine "Auto Trendline [DojiEmoji]" indicator)
#   upper line = two most recent confirmed pivot HIGHS  (resistance)
#   lower line = two most recent confirmed pivot LOWS   (support)
# Events: break, bounce, retest. All maths uses CLOSED candles only.
# ═══════════════════════════════════════════════════════════════════════════
_TL_EVENT_KEYS = (
    "tl_break_buy", "tl_break_sell",
    "tl_bounce_buy", "tl_bounce_sell",
    "tl_retest_buy", "tl_retest_sell",
)

def calculate_auto_trendline_numpy(high: np.ndarray, low: np.ndarray, close: np.ndarray,
                                   fractal_period: int) -> Dict[str, np.ndarray]:
    """Pine-exact replica of "Auto Trendline [DojiEmoji]" (full history, no filters).

    fractals : ta.pivothigh(n, n)[1] / ta.pivotlow(n, n)[1]  (strict > / <)
    lines    : through the two newest fractals per side, evaluated on EVERY bar with
               y = m*bar_index + recent1 - m*i_recent1 (NaN until two fractals exist)
    crosses  : ta.cross(close, line) per bar, each bar using its own line;
               +1.0 = crossover, -1.0 = crossunder, 0.0 = none
    classes  : 1.0 = HH / HL, -1.0 = LH / LL, 2.0 = fractal with no comparison, 0.0 = none
    Every array has len(close). Strategy filters (ATR, slope, touches, age) live in
    _trendline_events and never modify these arrays.
    """
    n = len(close) if close is not None else 1
    try:
        if close is None or n == 0:
            raise ValueError("Empty input arrays")
        y_up, y_dn, cross_upper, cross_lower, up_class, dn_class = auto_trendline_loop(
            np.ascontiguousarray(high, dtype=np.float64),
            np.ascontiguousarray(low, dtype=np.float64),
            np.ascontiguousarray(close, dtype=np.float64),
            int(fractal_period),
        )
        return {
            "y_up": y_up, "y_dn": y_dn,
            "cross_upper": cross_upper, "cross_lower": cross_lower,
            "up_class": up_class, "dn_class": dn_class,
        }
    except Exception as e:
        logger.error(f"Auto Trendline calculation failed: {e}", exc_info=True)
        return {
            "y_up": np.full(n, np.nan, dtype=np.float64), "y_dn": np.full(n, np.nan, dtype=np.float64),
            "cross_upper": np.zeros(n, dtype=np.float64), "cross_lower": np.zeros(n, dtype=np.float64),
            "up_class": np.zeros(n, dtype=np.float64), "dn_class": np.zeros(n, dtype=np.float64),
        }

def _tl_pivots(arr: np.ndarray, n: int, k_lo: int, k_hi: int, is_high: bool) -> List[Tuple[int, float]]:
    """Strict fractal pivots k in [k_lo, k_hi]: arr[k] beats the n bars on each side."""
    if n < 1 or k_hi < k_lo or k_lo < n:
        return []
    seg = arr[k_lo - n:k_hi + n + 1]
    width = 2 * n + 1
    if seg.size < width:
        return []
    win = np.lib.stride_tricks.sliding_window_view(seg, width)
    ctr = win[:, n]
    left, right = win[:, :n], win[:, n + 1:]
    if is_high:
        ok = (ctr > left.max(axis=1)) & (ctr > right.max(axis=1))
    else:
        ok = (ctr < left.min(axis=1)) & (ctr < right.min(axis=1))
    ok &= np.isfinite(win).all(axis=1)
    return [(int(k), float(arr[k])) for k in (np.nonzero(ok)[0] + k_lo)]


def _tl_line_at(pivots: List[Tuple[int, float]], n: int, t: int, min_slope_pct: float, ref_price: float):
    """Line built from the two newest pivots KNOWN at bar t.

    Pine confirms a pivot n bars later and applies a further [1] shift, so a
    pivot at bar k is usable from bar k+n+1. Returns (k1, p1, k2, p2, slope) or None.
    """
    known = [p for p in pivots if p[0] <= t - n - 1]
    if len(known) < 2:
        return None
    (k1, p1), (k2, p2) = known[-2], known[-1]
    if k2 <= k1:
        return None
    slope = (p2 - p1) / (k2 - k1)
    if not np.isfinite(slope):
        return None
    if min_slope_pct > 0.0 and ref_price > 0 and abs(slope) / ref_price < min_slope_pct:
        return None
    return k1, p1, k2, p2, slope

def _tl_value(line, x):
    return line[3] + line[4] * (x - line[2])


def _tl_quality(line, is_res: bool, h, l, c, atr_arr, t: int, cfg_obj) -> Optional[int]:
    """Quality check for a line, judged on bars up to and including t.

    Returns the touch count (the 2 anchors + extra touches) or None if the line
    is rejected: too old, closed through between its anchors and t, or fewer
    touches than TRENDLINE_MIN_TOUCHES. A touch is a non-anchor bar whose wick
    came within TRENDLINE_TOUCH_ATR_MULT*ATR of the line without closing through
    it; touches closer than 3 bars to the previous counted one are one touch.
    """
    k1, k2 = line[0], line[2]
    if t - k2 > int(cfg_obj.TRENDLINE_MAX_AGE_BARS):
        return None
    idx = np.arange(k1 + 1, t + 1)
    idx = idx[(idx != k2)]
    if idx.size == 0:
        return 2 if int(cfg_obj.TRENDLINE_MIN_TOUCHES) <= 2 else None
    lv = _tl_value(line, idx)
    if is_res:
        through = c[idx] > lv
        near = h[idx] >= lv - float(cfg_obj.TRENDLINE_TOUCH_ATR_MULT) * atr_arr[idx]
    else:
        through = c[idx] < lv
        near = l[idx] <= lv + float(cfg_obj.TRENDLINE_TOUCH_ATR_MULT) * atr_arr[idx]
    if bool(cfg_obj.TRENDLINE_REJECT_VIOLATED) and bool(np.any(through)):
        return None
    touches, last = 2, -10
    for pos in np.nonzero(near & ~through & np.isfinite(atr_arr[idx]))[0]:
        if int(idx[pos]) - last >= 3:
            touches += 1
            last = int(idx[pos])
    return touches if touches >= int(cfg_obj.TRENDLINE_MIN_TOUCHES) else None

def _trendline_events(
    o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray, ts: np.ndarray,
    atr_arr: np.ndarray, i15: Optional[int], cfg_obj: Any,
) -> Tuple[Dict[str, bool], Dict[str, str]]:
    """Evaluate trendline break / bounce / retest on the closed candle i15.

    Returns (events, reasons): both dicts keyed by the six alert keys in
    _TL_EVENT_KEYS. Pure function of the candle history, so a restart or a
    re-run on the same candle always gives the same answer.
    """
    events = {k: False for k in _TL_EVENT_KEYS}
    reasons: Dict[str, str] = {}
    n = int(cfg_obj.TRENDLINE_FRACTAL_PERIOD)
    total = len(c)
    if i15 is None or i15 >= total or i15 < 2 * n + 3:
        return events, reasons

    lookback = max(int(cfg_obj.TRENDLINE_LOOKBACK_CANDLES), 6 * n)
    start = max(0, i15 - lookback)
    # Never draw a line across a missing-candle gap: restart the window after the last gap.
    gaps = np.nonzero(np.diff(ts[start:i15 + 1]) != 900)[0]
    if gaps.size:
        start = start + int(gaps[-1]) + 1
    if i15 - start < 2 * n + 3:
        return events, reasons

    a_now = atr_arr[i15]
    if not (np.isfinite(a_now) and a_now > 0 and np.isfinite(c[i15]) and np.isfinite(c[i15 - 1])
            and np.isfinite(h[i15]) and np.isfinite(l[i15])):
        return events, reasons

    k_lo, k_hi = start + n, i15 - n - 1
    highs = _tl_pivots(h, n, k_lo, k_hi, True)
    lows = _tl_pivots(l, n, k_lo, k_hi, False)
    min_slope = float(cfg_obj.TRENDLINE_MIN_SLOPE_PCT)
    ref = float(c[i15])
    touch = float(cfg_obj.TRENDLINE_BOUNCE_ATR_MULT) * a_now
    pierce = float(cfg_obj.TRENDLINE_BOUNCE_MAX_PIERCE_ATR) * a_now
    retest_touch = float(cfg_obj.TRENDLINE_RETEST_ATR_MULT) * a_now
    min_break = float(cfg_obj.TRENDLINE_BREAK_MIN_ATR) * a_now
    max_break = float(cfg_obj.TRENDLINE_BREAK_MAX_ATR) * a_now
    rng_now = float(h[i15] - l[i15])
    if rng_now > 1e-12 and np.isfinite(o[i15]):
        body_ratio_now = abs(float(c[i15] - o[i15])) / rng_now
        close_pos_up = float(c[i15] - l[i15]) / rng_now     # 1.0 = closed on the high
        close_pos_dn = float(h[i15] - c[i15]) / rng_now     # 1.0 = closed on the low
    else:
        body_ratio_now = close_pos_up = close_pos_dn = 0.0
    min_body = float(cfg_obj.TRENDLINE_BREAK_MIN_BODY_RATIO)
    min_pos = float(cfg_obj.TRENDLINE_REJECT_MIN_CLOSE_POS)
    max_bars = int(cfg_obj.TRENDLINE_RETEST_MAX_BARS)
    # Pine mode: the BREAK cross comes from the Pine-exact replica (closed candles only).
    pine_tl = None
    if str(getattr(cfg_obj, "TRENDLINE_BREAK_MODE", "legacy")) == "pine":
        pine_tl = calculate_auto_trendline_numpy(h[:i15 + 1], l[:i15 + 1], c[:i15 + 1], n)
    pair = PAIR_ID.get() or "?"

    def _get_line(piv, is_res, t):
        """Newest line known at bar t that also passes the quality check."""
        ln = _tl_line_at(piv, n, t, min_slope, ref)
        if ln is None:
            return None
        touches = _tl_quality(ln, is_res, h, l, c, atr_arr, t, cfg_obj)
        return None if touches is None else ln + (touches,)

    def _desc(line, kind):
        slope = line[4]
        return (f"{'rising' if slope > 0 else 'falling' if slope < 0 else 'flat'} {kind} "
                f"({line[5]} touches, newest anchor {i15 - line[2]} bars ago)")
    for is_buy in (True, False):
        side = "buy" if is_buy else "sell"
        # BUY events use: break -> resistance (highs); bounce/retest-of-break -> see below.
        res_pivots, sup_pivots = highs, lows
        kind_res, kind_sup = "resistance", "support"

        # ── BREAK: close crosses the line, previous close was on the other side ──
        piv = res_pivots if is_buy else sup_pivots
        crossed = False
        line = None
        lc = np.nan
        if pine_tl is not None and len(pine_tl["y_up"]) > i15:
            # Pine mode: BUY = close crosses OVER the upper line, SELL = close crosses UNDER the
            # lower line, exactly as ta.cross(close, line) does (each bar uses its own line).
            # The anchors come from the line known at i15; the quality check judges the bars
            # before the signal candle, so the break candle itself never counts as "violated".
            line = _tl_line_at(piv, n, i15, min_slope, ref)
            if line is not None:
                touches = _tl_quality(line, is_buy, h, l, c, atr_arr, i15 - 1, cfg_obj)
                line = None if touches is None else line + (touches,)
            lc = float(pine_tl["y_up" if is_buy else "y_dn"][i15])
            cross_flag = float(pine_tl["cross_upper" if is_buy else "cross_lower"][i15])
            if line is not None and np.isfinite(lc) and (cross_flag > 0.0 if is_buy else cross_flag < 0.0):
                dist = (c[i15] - lc) if is_buy else (lc - c[i15])
                crossed = bool(min_break <= dist <= max_break and body_ratio_now >= min_body)
        elif pine_tl is None:
            line = _get_line(piv, is_buy, i15 - 1)
            if line is not None:
                lp, lc = _tl_value(line, i15 - 1), _tl_value(line, i15)
                if is_buy:
                    crossed = (c[i15 - 1] <= lp and c[i15] > lc and min_break <= (c[i15] - lc) <= max_break
                               and body_ratio_now >= min_body)
                else:
                    crossed = (c[i15 - 1] >= lp and c[i15] < lc and min_break <= (lc - c[i15]) <= max_break
                               and body_ratio_now >= min_body)
        if crossed and line is not None:
            key = f"tl_break_{side}"
            events[key] = True
            reasons[key] = (f"Close {c[i15]:.6g} broke {'above' if is_buy else 'below'} "
                            f"{_desc(line, kind_res if is_buy else kind_sup)} at {lc:.6g}")

        # ── BOUNCE: wick reaches the line and the close rejects back to the trend side ──
        piv = sup_pivots if is_buy else res_pivots
        line = _get_line(piv, not is_buy, i15 - 1)
        if line is not None:
            lp, lc = _tl_value(line, i15 - 1), _tl_value(line, i15)
            if is_buy:
                held_before = c[i15 - 1] > lp
                touched = l[i15] <= lc + touch and l[i15] >= lc - pierce
                closed_ok = c[i15] > lc
            else:
                held_before = c[i15 - 1] < lp
                touched = h[i15] >= lc - touch and h[i15] <= lc + pierce
                closed_ok = c[i15] < lc
            pos_ok = (close_pos_up if is_buy else close_pos_dn) >= min_pos
            if held_before and touched and closed_ok and pos_ok:
                key = f"tl_bounce_{side}"
                events[key] = True
                reasons[key] = (f"Rejected {_desc(line, kind_sup if is_buy else kind_res)} "
                                f"at {lc:.6g}, close {c[i15]:.6g}")

        # ── RETEST: first return to a line broken within the last max_bars candles ──
        piv = res_pivots if is_buy else sup_pivots
        j_lo = max(start + 2 * n + 3, i15 - max_bars)
        for j in range(i15 - 1, j_lo - 1, -1):
            if pine_tl is not None:
                # Pine mode: a "break" is the Pine ta.cross on bar j (the same definition tl_break uses)
                flag_j = float(pine_tl["cross_upper" if is_buy else "cross_lower"][j])
                if not (flag_j > 0.0 if is_buy else flag_j < 0.0):
                    continue
                bl = _tl_line_at(piv, n, j, min_slope, ref)
                if bl is None:
                    continue
                q_j = _tl_quality(bl, is_buy, h, l, c, atr_arr, j - 1, cfg_obj)
                if q_j is None:
                    continue
                bl = bl + (q_j,)
            else:
                bl = _get_line(piv, is_buy, j - 1)
                if bl is None:
                    continue
                bp, bc = _tl_value(bl, j - 1), _tl_value(bl, j)
                if is_buy:
                    broke = c[j - 1] <= bp and c[j] > bc
                else:
                    broke = c[j - 1] >= bp and c[j] < bc
                if not broke:
                    continue

            # most recent break found: judge the retest against THIS fixed line, then stop
            mids = np.arange(j + 1, i15)
            lm = _tl_value(bl, mids) if mids.size else np.empty(0)
            atr_mid = atr_arr[j + 1:i15]
            lc = _tl_value(bl, i15)
            if mids.size:
                if is_buy:
                    held = bool(np.all(c[j + 1:i15] > lm))
                    untouched = bool(np.all(l[j + 1:i15] > lm + float(cfg_obj.TRENDLINE_RETEST_ATR_MULT) * atr_mid))
                else:
                    held = bool(np.all(c[j + 1:i15] < lm))
                    untouched = bool(np.all(h[j + 1:i15] < lm - float(cfg_obj.TRENDLINE_RETEST_ATR_MULT) * atr_mid))
                if not (held and untouched and np.all(np.isfinite(atr_mid))):
                    break
            if is_buy:
                ok = (l[i15] <= lc + retest_touch and l[i15] >= lc - pierce and c[i15] > lc
                      and close_pos_up >= min_pos)
            else:
                ok = (h[i15] >= lc - retest_touch and h[i15] <= lc + pierce and c[i15] < lc
                      and close_pos_dn >= min_pos)
            if ok:
                key = f"tl_retest_{side}"
                events[key] = True
                reasons[key] = (f"First retest {i15 - j} bars after the break of "
                                f"{_desc(bl, kind_res if is_buy else kind_sup)} at {lc:.6g}, "
                                f"close {c[i15]:.6g}")
            break

    if any(events.values()):
        logger.debug(f"[{pair}] Trendline events: " + "; ".join(f"{k}: {v}" for k, v in reasons.items()))
    return events, reasons