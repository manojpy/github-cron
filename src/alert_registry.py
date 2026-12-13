"""Single canonical registry of alert keys.

This module is the ONE place that knows which alerts exist, which family each
belongs to, how it is displayed, which direction it trades, and which config
flag switches it on. It has no imports from the rest of the bot (only the
standard library) so every other module can import it without creating a cycle.

What lives here
    * PIVOT_LEVELS_BUY / PIVOT_LEVELS_SELL
    * FAMILY_PREFIXES
    * TOKEN_NAMES / pretty_alert()
    * AlertSpec / REGISTRY
    * derived views: ALERT_KEYS, BUY_ALERT_KEYS, SELL_ALERT_KEYS,
      ALERT_CONFIG_MAP, ALERT_CONFIG_PREFIX_MAP
    * helpers: alert_family_of, resolve_alert_config_path, keys_for, ...

What does NOT live here
    The condition logic (check_fn / extra_fn) stays in alerts.py.
    validate_alert_definitions() asserts that both sides describe the same keys.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

__all__ = [
    "PIVOT_LEVELS_BUY", "PIVOT_LEVELS_SELL", "FAMILY_PREFIXES", "TOKEN_NAMES",
    "AlertSpec", "REGISTRY", "ALERT_KEYS", "BUY_ALERT_KEYS", "SELL_ALERT_KEYS",
    "ALERT_CONFIG_MAP", "ALERT_CONFIG_PREFIX_MAP",
    "pretty_alert", "alert_family_of", "resolve_alert_config_path",
    "get_spec", "keys_for", "redis_key_of", "direction_of", "registry_problems",
    "ELLIOTT_REGISTRY", "ELLIOTT_KEYS", "is_elliott_key",
    "SMC_REGISTRY", "SMC_KEYS", "is_smc_key",
]

BUY = "buy"
SELL = "sell"

# ── pivot levels (bot_config re-exports these) ───────────────────────────
PIVOT_LEVELS_BUY: List[str] = ["P", "S1", "S2", "S3", "R1", "R2"]
PIVOT_LEVELS_SELL: List[str] = ["P", "S1", "S2", "R1", "R2", "R3"]

# ── family taxonomy (first matching prefix wins) ─────────────────────────
FAMILY_PREFIXES: List[Tuple[str, str]] = [
    ("pivot_", "Pivot"),
    ("strong_reversal_", "Reversal"),
    ("choch_", "Reversal"),
    ("fib_reversal_", "Reversal"),
    ("tl_break_", "Trendline"),
    ("tl_bounce_", "Trendline"),
    ("tl_retest_", "Trendline"),
    ("ob_reversal_", "Order-block"),
    ("vwap_", "VWAP"),
    ("ppo_signal_", "Trend continuation"),
    ("ppo_zero_", "Trend continuation"),
    ("ppo_adaptive_", "Trend continuation"),
    ("ppohist_", "Trend continuation"),
    ("hist_rma_", "Trend continuation"),
    ("rsi_", "Trend continuation"),
    ("cloud_cross_", "Pattern"),
    ("tk_conversion_", "Pattern"),
    ("kijun_cross_", "Pattern"),
    ("equilibrium_cross_", "Pattern"),
    ("dynamic_flow_", "Confluence"),
    ("momentum_cross_", "Confluence"),
    ("gaussian_cross_", "Confluence"),
    ("cirrus_cross_", "Confluence"),
    ("pullback_confirm_", "Pullback Trigger"),
    ("hidden_div_", "Hidden Divergence"),
    ("elliott_", "Elliott Wave"),
    ("ema21_retest_", "21 EMA Retest"),
    ("vwap_retest_", "VWAP Retest"),
    ("flow_retest_", "Dynamic Flow Retest"),
    ("cirrus_retest_", "Cirrus Retest"),
    ("smc_ob_reversal_", "SMC OB Reversal"),
    ("smc_eq_cross_", "SMC EQ Cross"),
    ("smc_choch_internal_", "SMC CHoCH Internal"),
    ("smc_choch_swing_", "SMC CHoCH Swing"),
    ("smc_choch_fvg_reject_", "SMC CHoCH FVG Rejection"),
    ("smc_choch_immediate_reversal_", "SMC CHoCH Immediate"),
    ("smc_liq_sweep_", "SMC Liquidity Sweep"),
    ("smc_reversal_candle_", "SMC Reversal Candle"),
    ("smc_div_rsi_strong_", "SMC RSI Divergence Confirmed"),
    ("smc_div_rsi_", "SMC RSI Divergence Early"),
    ("smc_fvg_create_", "SMC FVG Created"),
    ("smc_fvg_reject_", "SMC FVG Rejection"),
    ("smc_bos_", "SMC BOS"),
    ("smc_breaker_retest_", "SMC Breaker Retest"),
    ("smc_mitigation_retest_", "SMC Mitigation Retest"),
    ("smc_poi_tap_", "SMC POI Tap"),
    ("smc_smt_div_", "SMC SMT Divergence"),
]

# ── display names ────────────────────────────────────────────────────────

TOKEN_NAMES: Dict[str, str] = {
    "choch": "CHoCH", "tl": "TL", "ppo": "PPO", "vwap": "VWAP", "rsi": "RSI", "tk": "TK",
    "rma": "RMA", "hist": "Hist", "ppohist": "PPO Hist", "adx": "ADX",
    "macd": "MACD", "fib": "Fib", "up": "UP", "down": "DOWN", "buy": "BUY",
    "sell": "SELL", "s1": "S1", "s2": "S2", "s3": "S3", "r1": "R1", "r2": "R2",
    "r3": "R3", "p": "P", "ob": "OB", "fvg": "FVG", "bos": "BOS", "atr": "ATR",
    "ema": "EMA", "sma": "SMA", "bb": "BB", "ema21": "21 EMA",
    "elliott": "Elliott", "wave3": "Wave 3", "wave5": "Wave 5", "abc": "ABC",
    "smc": "SMC", "eq": "EQ", "reject": "Rejection",
    "liq": "Liquidity", "sweep": "Sweep", "div": "Divergence", "poi": "POI", "tap": "Tap",
    "smt": "SMT", "bull": "BULL", "bear": "BEAR", "breaker": "Breaker", "retest": "Retest",
    "mitigation": "Mitigation", "create": "Created", "candle": "Candle", "hidden": "Hidden",
}

def pretty_alert(key: str) -> str:
    """strong_reversal_buy -> 'Strong Reversal BUY'."""
    raw = str(key)
    toks = [t for t in raw.split("_") if t and t.lower() != "cross"]
    return " ".join(TOKEN_NAMES.get(t.lower(), t.capitalize()) for t in toks) or raw

def alert_family_of(alert_key: str) -> str:
    """Map a registered alert key to its canonical learning family."""
    key = str(alert_key or "").lower()
    spec = _BY_KEY_LOWER.get(key)

    if spec is not None:
        return spec.family

    return "Other"

# ── the registry ─────────────────────────────────────────────────────────
@dataclass(frozen=True)
class AlertSpec:
    key: str
    family: str
    display_name: str
    direction: str            # "buy" | "sell"
    config_flag: Optional[str]
    kind: str = "standard"    # "standard" | "pivot"

    @property
    def redis_key(self) -> str:
        return f"ALERT:{self.key.upper()}"


# (key, direction, config flag) — keep order stable
_STANDARD_ROWS: List[Tuple[str, str, str, str]] = [
    ("ppo_signal_up", BUY, "Trend continuation", "ENABLE_PPO_ALERTS"),
    ("ppo_signal_down", SELL, "Trend continuation", "ENABLE_PPO_ALERTS"),

    ("rsi_ema5_up", BUY, "Trend continuation", "ENABLE_RSI_ALERTS"),
    ("rsi_ema5_down", SELL, "Trend continuation", "ENABLE_RSI_ALERTS"),

    ("vwap_up", BUY, "VWAP", "ENABLE_VWAP_CROSS_ALERT"),
    ("vwap_down", SELL, "VWAP", "ENABLE_VWAP_CROSS_ALERT"),

    ("cloud_cross_up", BUY, "Pattern", "ENABLE_CLOUD_CROSS_ALERT"),
    ("cloud_cross_down", SELL, "Pattern", "ENABLE_CLOUD_CROSS_ALERT"),

    ("ob_reversal_buy", BUY, "Order-block", "ENABLE_OB_GATE"),
    ("ob_reversal_sell", SELL, "Order-block", "ENABLE_OB_GATE"),

    ("ppo_zero_up", BUY, "Trend continuation", "ENABLE_PPO_ALERTS"),
    ("ppo_zero_down", SELL, "Trend continuation", "ENABLE_PPO_ALERTS"),

    ("ppo_adaptive_up", BUY, "Trend continuation", "ENABLE_PPO_ALERTS"),
    ("ppo_adaptive_down", SELL, "Trend continuation", "ENABLE_PPO_ALERTS"),

    ("rsi_cross_adaptive_up", BUY, "Trend continuation", "ENABLE_RSI_ALERTS"),
    ("rsi_cross_adaptive_down", SELL, "Trend continuation", "ENABLE_RSI_ALERTS"),

    ("hist_rma_buy", BUY, "Trend continuation", "ENABLE_HIST_RMA"),
    ("hist_rma_sell", SELL, "Trend continuation", "ENABLE_HIST_RMA"),

    ("ppohist_buy", BUY, "Trend continuation", "ENABLE_PPOHIST_ALERT"),
    ("ppohist_sell", SELL, "Trend continuation", "ENABLE_PPOHIST_ALERT"),

    ("tk_conversion_up", BUY, "Pattern", "ENABLE_TK_CONVERSION_CROSS"),
    ("tk_conversion_down", SELL, "Pattern", "ENABLE_TK_CONVERSION_CROSS"),

    ("kijun_cross_up", BUY, "Pattern", "ENABLE_KIJUN_CROSS"),
    ("kijun_cross_down", SELL, "Pattern", "ENABLE_KIJUN_CROSS"),

    ("strong_reversal_buy", BUY, "Reversal", "ENABLE_STRONG_REVERSAL_ALERT"),
    ("strong_reversal_sell", SELL, "Reversal", "ENABLE_STRONG_REVERSAL_ALERT"),

    ("choch_buy", BUY, "Reversal", "ENABLE_CHOCH_ALERT"),
    ("choch_sell", SELL, "Reversal", "ENABLE_CHOCH_ALERT"),

    ("fib_reversal_buy", BUY, "Reversal", "ENABLE_FIB_REVERSAL_ALERT"),
    ("fib_reversal_sell", SELL, "Reversal", "ENABLE_FIB_REVERSAL_ALERT"),

    ("tl_break_buy", BUY, "Trendline", "ENABLE_TL_BREAK_ALERT"),
    ("tl_break_sell", SELL, "Trendline", "ENABLE_TL_BREAK_ALERT"),

    ("tl_bounce_buy", BUY, "Trendline", "ENABLE_TL_BOUNCE_ALERT"),
    ("tl_bounce_sell", SELL, "Trendline", "ENABLE_TL_BOUNCE_ALERT"),

    ("tl_retest_buy", BUY, "Trendline", "ENABLE_TL_RETEST_ALERT"),
    ("tl_retest_sell", SELL, "Trendline", "ENABLE_TL_RETEST_ALERT"),

    ("dynamic_flow_cross_buy", BUY, "Confluence", "ENABLE_DYNAMIC_FLOW_CROSS_ALERT"),
    ("dynamic_flow_cross_sell", SELL, "Confluence", "ENABLE_DYNAMIC_FLOW_CROSS_ALERT"),

    ("momentum_cross_buy", BUY, "Confluence", "ENABLE_MOMENTUM_CROSS_ALERT"),
    ("momentum_cross_sell", SELL, "Confluence", "ENABLE_MOMENTUM_CROSS_ALERT"),

    ("gaussian_cross_buy", BUY, "Confluence", "ENABLE_GAUSSIAN_CROSS_ALERT"),
    ("gaussian_cross_sell", SELL, "Confluence", "ENABLE_GAUSSIAN_CROSS_ALERT"),

    ("cirrus_cross_buy", BUY, "Confluence", "ENABLE_CIRRUS_CROSS_ALERT"),
    ("cirrus_cross_sell", SELL, "Confluence", "ENABLE_CIRRUS_CROSS_ALERT"),

    ("pullback_confirm_buy", BUY, "Pullback Trigger", "ENABLE_PULLBACK_CONFIRM_ALERT"),
    ("pullback_confirm_sell", SELL, "Pullback Trigger", "ENABLE_PULLBACK_CONFIRM_ALERT"),

    ("hidden_div_buy", BUY, "Hidden Divergence", "ENABLE_HIDDEN_DIV_ALERT"),
    ("hidden_div_sell", SELL, "Hidden Divergence", "ENABLE_HIDDEN_DIV_ALERT"),

    ("equilibrium_cross_up", BUY, "Pattern", "ENABLE_EQUILIBRIUM_CROSS"),
    ("equilibrium_cross_down", SELL, "Pattern", "ENABLE_EQUILIBRIUM_CROSS"),
]

def _build() -> Dict[str, AlertSpec]:
    specs: Dict[str, AlertSpec] = {}

    def add(key: str, direction: str, family: str, flag: Optional[str], kind: str) -> None:
        if key in specs:
            raise ValueError(f"alert_registry: duplicate alert key {key!r}")

        specs[key] = AlertSpec(key=key, family=family, display_name=pretty_alert(key), direction=direction, config_flag=flag, kind=kind)

    for key, direction, family, flag in _STANDARD_ROWS:
        add(key, direction, family, flag, "standard")

    for level in PIVOT_LEVELS_BUY:
        add(f"pivot_up_{level}", BUY, "Pivot", "ENABLE_PIVOT", "pivot")

    for level in PIVOT_LEVELS_SELL:
        add(f"pivot_down_{level}", SELL, "Pivot", "ENABLE_PIVOT", "pivot")

    return specs

REGISTRY: Dict[str, AlertSpec] = _build()

# ── Elliott Wave keys ───────────────────────────────────────────────────
# Deliberately NOT part of REGISTRY / ALERT_KEYS / BUY_ALERT_KEYS / SELL_ALERT_KEYS /
# ALERT_DEFINITIONS: those drive the legacy per-pair evaluation, state reset and
# validation loops, and Elliott alerts are evaluated by their own module
# (elliott_alerts.py) after the legacy dispatch. They are visible only to the
# lookups below, so the Brain can still name their family and config flag.
# The flag is the DELIVERY switch: disabling it stops Telegram for that family
# while detection and shadow recording continue.
_ELLIOTT_ROWS: List[Tuple[str, str, str]] = [
    ("elliott_wave3_buy", BUY, "ELLIOTT_WAVE_DELIVER_WAVE3"),
    ("elliott_wave3_sell", SELL, "ELLIOTT_WAVE_DELIVER_WAVE3"),
    ("elliott_wave5_buy", BUY, "ELLIOTT_WAVE_DELIVER_WAVE5"),
    ("elliott_wave5_sell", SELL, "ELLIOTT_WAVE_DELIVER_WAVE5"),
    ("elliott_abc_buy", BUY, "ELLIOTT_WAVE_DELIVER_ABC"),
    ("elliott_abc_sell", SELL, "ELLIOTT_WAVE_DELIVER_ABC"),
]
ELLIOTT_REGISTRY: Dict[str, AlertSpec] = {
    k: AlertSpec(key=k, family="Elliott Wave", display_name=pretty_alert(k), direction=d,
                 config_flag=flag, kind="elliott")
    for k, d, flag in _ELLIOTT_ROWS
}
ELLIOTT_KEYS: Dict[str, str] = {k: sp.redis_key for k, sp in ELLIOTT_REGISTRY.items()}

# ── SMC engine keys ──────────────────────────────────────────────────────
# Same isolation as Elliott: NOT part of REGISTRY / ALERT_KEYS / BUY_ALERT_KEYS /
# SELL_ALERT_KEYS / ALERT_DEFINITIONS. smc_alerts.py evaluates them after the legacy
# dispatch, with its own dedup claims and caps, so no legacy gate, confluence score,
# veto or one-trade rule can see them. The flag is the DELIVERY switch (SMC_DELIVER_*,
# default off = shadow only): detection and shadow recording continue either way.
# smc_poi_tap_* and smc_smt_div_* are shadow-only by construction (never delivered); their flag
# is the ENABLE switch.  *_bull / *_bear keys carry direction buy / sell.
_SMC_ROWS: List[Tuple[str, str, str, str]] = [
    ("smc_ob_reversal_buy", BUY, "SMC OB Reversal", "SMC_DELIVER_OB"),
    ("smc_ob_reversal_sell", SELL, "SMC OB Reversal", "SMC_DELIVER_OB"),
    ("smc_eq_cross_buy", BUY, "SMC EQ Cross", "SMC_DELIVER_EQ"),
    ("smc_eq_cross_sell", SELL, "SMC EQ Cross", "SMC_DELIVER_EQ"),
    ("smc_choch_internal_buy", BUY, "SMC CHoCH Internal", "SMC_DELIVER_CHOCH_INTERNAL"),
    ("smc_choch_internal_sell", SELL, "SMC CHoCH Internal", "SMC_DELIVER_CHOCH_INTERNAL"),
    ("smc_choch_swing_buy", BUY, "SMC CHoCH Swing", "SMC_DELIVER_CHOCH_SWING"),
    ("smc_choch_swing_sell", SELL, "SMC CHoCH Swing", "SMC_DELIVER_CHOCH_SWING"),
    ("smc_choch_fvg_reject_buy", BUY, "SMC CHoCH FVG Rejection", "SMC_DELIVER_CHOCH_FVG"),
    ("smc_choch_fvg_reject_sell", SELL, "SMC CHoCH FVG Rejection", "SMC_DELIVER_CHOCH_FVG"),
    ("smc_choch_immediate_reversal_buy", BUY, "SMC CHoCH Immediate", "SMC_DELIVER_CHOCH_IMMEDIATE"),
    ("smc_choch_immediate_reversal_sell", SELL, "SMC CHoCH Immediate", "SMC_DELIVER_CHOCH_IMMEDIATE"),
    ("smc_liq_sweep_buy", BUY, "SMC Liquidity Sweep", "SMC_DELIVER_SWEEP"),
    ("smc_liq_sweep_sell", SELL, "SMC Liquidity Sweep", "SMC_DELIVER_SWEEP"),
    ("smc_reversal_candle_buy", BUY, "SMC Reversal Candle", "SMC_DELIVER_REVERSAL"),
    ("smc_reversal_candle_sell", SELL, "SMC Reversal Candle", "SMC_DELIVER_REVERSAL"),
    ("smc_div_rsi_bull", BUY, "SMC RSI Divergence Early", "SMC_DELIVER_DIV_RSI"),
    ("smc_div_rsi_bear", SELL, "SMC RSI Divergence Early", "SMC_DELIVER_DIV_RSI"),
    ("smc_div_rsi_strong_bull", BUY, "SMC RSI Divergence Confirmed", "SMC_DELIVER_DIV_RSI_STRONG"),
    ("smc_div_rsi_strong_bear", SELL, "SMC RSI Divergence Confirmed", "SMC_DELIVER_DIV_RSI_STRONG"),
    ("smc_fvg_create_bull", BUY, "SMC FVG Created", "SMC_DELIVER_FVG_CREATE"),
    ("smc_fvg_create_bear", SELL, "SMC FVG Created", "SMC_DELIVER_FVG_CREATE"),
    ("smc_fvg_reject_bull", BUY, "SMC FVG Rejection", "SMC_DELIVER_FVG_REJECT"),
    ("smc_fvg_reject_bear", SELL, "SMC FVG Rejection", "SMC_DELIVER_FVG_REJECT"),
    ("smc_bos_buy", BUY, "SMC BOS", "SMC_DELIVER_BOS"),
    ("smc_bos_sell", SELL, "SMC BOS", "SMC_DELIVER_BOS"),
    ("smc_breaker_retest_buy", BUY, "SMC Breaker Retest", "SMC_DELIVER_BREAKER"),
    ("smc_breaker_retest_sell", SELL, "SMC Breaker Retest", "SMC_DELIVER_BREAKER"),
    ("smc_mitigation_retest_buy", BUY, "SMC Mitigation Retest", "SMC_DELIVER_MITIGATION"),
    ("smc_mitigation_retest_sell", SELL, "SMC Mitigation Retest", "SMC_DELIVER_MITIGATION"),
    ("smc_poi_tap_buy", BUY, "SMC POI Tap", "SMC_ENABLE_POI_TAP"),
    ("smc_poi_tap_sell", SELL, "SMC POI Tap", "SMC_ENABLE_POI_TAP"),
    ("smc_smt_div_bull", BUY, "SMC SMT Divergence", "SMC_ENABLE_SMT"),
    ("smc_smt_div_bear", SELL, "SMC SMT Divergence", "SMC_ENABLE_SMT"),
]
# ── 21 EMA breakout-retest keys (ema21_alerts.py) ───────────────────────
# Registered as SMC-style research keys so every legacy reader (state.py slot scans and hi-conf
# stats, archive_reader.py, brain.py) already skips them, and smc_report.py groups them by
# `smc_family`. The flag is the per-direction ENABLE switch; delivery has its own switch
# (EMA21_RETEST_DELIVER, default off = shadow only).
_EMA21_ROWS: List[Tuple[str, str, str, str]] = [
    ("ema21_retest_buy", BUY, "21 EMA Retest", "EMA21_RETEST_BUY_ENABLED"),
    ("ema21_retest_sell", SELL, "21 EMA Retest", "EMA21_RETEST_SELL_ENABLED"),
    ("vwap_retest_buy", BUY, "VWAP Retest", "VWAP_RETEST_ENABLED"),
    ("vwap_retest_sell", SELL, "VWAP Retest", "VWAP_RETEST_ENABLED"),
    ("flow_retest_buy", BUY, "Dynamic Flow Retest", "DYNAMIC_FLOW_RETEST_ENABLED"),
    ("flow_retest_sell", SELL, "Dynamic Flow Retest", "DYNAMIC_FLOW_RETEST_ENABLED"),
    ("cirrus_retest_buy", BUY, "Cirrus Retest", "CIRRUS_RETEST_ENABLED"),
    ("cirrus_retest_sell", SELL, "Cirrus Retest", "CIRRUS_RETEST_ENABLED"),
]
SMC_REGISTRY: Dict[str, AlertSpec] = {
    k: AlertSpec(key=k, family=fam, display_name=pretty_alert(k), direction=d,
                 config_flag=flag, kind="smc")
    for k, d, fam, flag in _SMC_ROWS + _EMA21_ROWS
}
SMC_KEYS: Dict[str, str] = {k: sp.redis_key for k, sp in SMC_REGISTRY.items()}
_BY_KEY_LOWER: Dict[str, AlertSpec] = {k.lower(): s for k, s in REGISTRY.items()}
_BY_KEY_LOWER.update({k.lower(): s for k, s in ELLIOTT_REGISTRY.items()})
_BY_KEY_LOWER.update({k.lower(): s for k, s in SMC_REGISTRY.items()})

# ── derived views ────────────────────────────────────────────────────────
ALERT_KEYS: Dict[str, str] = {k: s.redis_key for k, s in REGISTRY.items()}
BUY_ALERT_KEYS: Set[str] = {k for k, s in REGISTRY.items() if s.direction == BUY}
SELL_ALERT_KEYS: Set[str] = {k for k, s in REGISTRY.items() if s.direction == SELL}

ALERT_CONFIG_MAP: Dict[str, str] = {
    k: s.config_flag
    for k, s in REGISTRY.items()
    if s.config_flag
}

ALERT_CONFIG_PREFIX_MAP: Dict[str, str] = {}

# ── helpers ──────────────────────────────────────────────────────────────
def is_elliott_key(key: str) -> bool:
    return str(key or "").lower() in ELLIOTT_REGISTRY

def is_smc_key(key: str) -> bool:
    return str(key or "").lower() in SMC_REGISTRY

def get_spec(key: str) -> Optional[AlertSpec]:
    return REGISTRY.get(key) or ELLIOTT_REGISTRY.get(key) or SMC_REGISTRY.get(key)

def redis_key_of(key: str) -> Optional[str]:
    spec = get_spec(key)
    return spec.redis_key if spec else None

def direction_of(key: str) -> Optional[str]:
    spec = get_spec(key)
    return spec.direction if spec else None

def keys_for(*, kind: Optional[str] = None, family: Optional[str] = None, direction: Optional[str] = None, config_flag: Optional[str] = None) -> List[str]:
    out: List[str] = []
    for k, s in REGISTRY.items():
        if kind is not None and s.kind != kind:
            continue
        if family is not None and s.family != family:
            continue
        if direction is not None and s.direction != direction:
            continue
        if config_flag is not None and s.config_flag != config_flag:
            continue
        out.append(k)

    return out

def resolve_alert_config_path(alert_key: str) -> Optional[str]:
    flag = ALERT_CONFIG_MAP.get(str(alert_key))
    if flag is None:
        sp = ELLIOTT_REGISTRY.get(str(alert_key)) or SMC_REGISTRY.get(str(alert_key))
        flag = sp.config_flag if sp else None
    return flag

def registry_problems() -> List[str]:
    problems: List[str] = []

    for k, s in list(REGISTRY.items()) + list(ELLIOTT_REGISTRY.items()) + list(SMC_REGISTRY.items()):
        if not s.family or s.family == "Other":
            problems.append(f"{k}: no canonical family assigned")
        if s.direction not in (BUY, SELL):
            problems.append(f"{k}: bad direction {s.direction!r}")

        if not s.config_flag:
            problems.append(f"{k}: no config flag")

    if BUY_ALERT_KEYS & SELL_ALERT_KEYS:
        problems.append(f"keys in both directions: {sorted(BUY_ALERT_KEYS & SELL_ALERT_KEYS)}")

    return problems