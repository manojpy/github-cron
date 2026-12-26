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
    "is_own_book_key", "is_retired_key", "RETIRED_KEY_PREFIXES",
    "RETEST_KEYS", "is_stage_research_row", "SR_CHANNEL_KEYS",
    "SR_CHANNEL_STATS_SINCE_TS", "is_superseded_row", "SR_DYNAMIC_KEYS",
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
    ("fib_reversal_", "Reversal"),
    ("tl_break_", "Trendline"),
    ("tl_bounce_", "Trendline"),
    ("tl_retest_", "Trendline"),
    ("ppo_signal_", "Trend continuation"),
    ("ppo_adaptive_", "Trend continuation"),
    ("ppohist_", "Trend continuation"),
    ("hist_rma_", "Trend continuation"),
    ("rsi_", "Trend continuation"),
    ("cloud_cross_", "Pattern"),
    ("tk_conversion_", "Pattern"),
    ("kijun_cross_", "Pattern"),
    ("momentum_cross_", "Confluence"),
    ("gaussian_cross_", "Confluence"),
    ("pullback_confirm_", "Pullback Trigger"),
    ("hidden_div_", "Hidden Divergence"),
    ("elliott_", "Elliott Wave"),
    ("sr_channel_", "SR Channel"),
    ("sr_dynamic_", "SR Dynamic"),
    ("ema21_retest_", "21 EMA Retest"),
    ("vwap_retest_", "VWAP Retest"),
    ("flow_retest_", "Dynamic Flow Retest"),
    ("cirrus_retest_", "Cirrus Retest"),
]
# ── display names ────────────────────────────────────────────────────────

TOKEN_NAMES: Dict[str, str] = {
    "tl": "TL", "ppo": "PPO", "vwap": "VWAP", "rsi": "RSI", "tk": "TK",
    "rma": "RMA", "hist": "Hist", "ppohist": "PPO Hist", "adx": "ADX",
    "macd": "MACD", "fib": "Fib", "up": "UP", "down": "DOWN", "buy": "BUY",
    "sell": "SELL", "s1": "S1", "s2": "S2", "s3": "S3", "r1": "R1", "r2": "R2",
    "r3": "R3", "p": "P", "atr": "ATR",
    "ema": "EMA", "sma": "SMA", "bb": "BB", "ema21": "21 EMA", "flow": "Dynamic Flow",
    "sr": "S/R",
    "elliott": "Elliott", "wave3": "Wave 3", "wave5": "Wave 5", "abc": "ABC",
    "eq": "EQ", "reject": "Rejection",
    "div": "Divergence", "retest": "Retest",
    "candle": "Candle", "hidden": "Hidden",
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

    ("ema21_retest_buy", BUY, "21 EMA Retest", "EMA21_RETEST_BUY_ENABLED"),
    ("ema21_retest_sell", SELL, "21 EMA Retest", "EMA21_RETEST_SELL_ENABLED"),
    ("vwap_retest_buy", BUY, "VWAP Retest", "VWAP_RETEST_ENABLED"),
    ("vwap_retest_sell", SELL, "VWAP Retest", "VWAP_RETEST_ENABLED"),
    ("flow_retest_buy", BUY, "Dynamic Flow Retest", "DYNAMIC_FLOW_RETEST_ENABLED"),
    ("flow_retest_sell", SELL, "Dynamic Flow Retest", "DYNAMIC_FLOW_RETEST_ENABLED"),
    ("cirrus_retest_buy", BUY, "Cirrus Retest", "CIRRUS_RETEST_ENABLED"),
    ("cirrus_retest_sell", SELL, "Cirrus Retest", "CIRRUS_RETEST_ENABLED"),

    ("cloud_cross_up", BUY, "Pattern", "ENABLE_CLOUD_CROSS_ALERT"),
    ("cloud_cross_down", SELL, "Pattern", "ENABLE_CLOUD_CROSS_ALERT"),


    ("ppo_up", BUY, "Trend continuation", "ENABLE_PPO_ALERTS"),
    ("ppo_down", SELL, "Trend continuation", "ENABLE_PPO_ALERTS"),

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


    ("fib_reversal_buy", BUY, "Reversal", "ENABLE_FIB_REVERSAL_ALERT"),
    ("fib_reversal_sell", SELL, "Reversal", "ENABLE_FIB_REVERSAL_ALERT"),

    ("tl_break_buy", BUY, "Trendline", "ENABLE_TL_BREAK_ALERT"),
    ("tl_break_sell", SELL, "Trendline", "ENABLE_TL_BREAK_ALERT"),

    ("tl_bounce_buy", BUY, "Trendline", "ENABLE_TL_BOUNCE_ALERT"),
    ("tl_bounce_sell", SELL, "Trendline", "ENABLE_TL_BOUNCE_ALERT"),

    ("tl_retest_buy", BUY, "Trendline", "ENABLE_TL_RETEST_ALERT"),
    ("tl_retest_sell", SELL, "Trendline", "ENABLE_TL_RETEST_ALERT"),

    ("momentum_cross_buy", BUY, "Confluence", "ENABLE_MOMENTUM_CROSS_ALERT"),
    ("momentum_cross_sell", SELL, "Confluence", "ENABLE_MOMENTUM_CROSS_ALERT"),

    ("gaussian_cross_buy", BUY, "Confluence", "ENABLE_GAUSSIAN_CROSS_ALERT"),
    ("gaussian_cross_sell", SELL, "Confluence", "ENABLE_GAUSSIAN_CROSS_ALERT"),

    ("pullback_confirm_buy", BUY, "Pullback Trigger", "ENABLE_PULLBACK_CONFIRM_ALERT"),
    ("pullback_confirm_sell", SELL, "Pullback Trigger", "ENABLE_PULLBACK_CONFIRM_ALERT"),

    ("hidden_div_buy", BUY, "Hidden Divergence", "ENABLE_HIDDEN_DIV_ALERT"),
    ("hidden_div_sell", SELL, "Hidden Divergence", "ENABLE_HIDDEN_DIV_ALERT"),

    ("sr_channel_bounce_buy", BUY, "SR Channel", "ENABLE_SR_CHANNEL_BOUNCE"),
    ("sr_channel_bounce_sell", SELL, "SR Channel", "ENABLE_SR_CHANNEL_BOUNCE"),
    ("sr_channel_retest_buy", BUY, "SR Channel", "ENABLE_SR_CHANNEL_RETEST"),
    ("sr_channel_retest_sell", SELL, "SR Channel", "ENABLE_SR_CHANNEL_RETEST"),
    ("sr_channel_crossover_buy", BUY, "SR Channel", "ENABLE_SR_CHANNEL_CROSSOVER"),
    ("sr_channel_crossunder_sell", SELL, "SR Channel", "ENABLE_SR_CHANNEL_CROSSUNDER"),
    ("sr_dynamic_bounce_buy", BUY, "SR Dynamic", "ENABLE_SR_DYNAMIC_BOUNCE"),
    ("sr_dynamic_bounce_sell", SELL, "SR Dynamic", "ENABLE_SR_DYNAMIC_BOUNCE"),
    ("sr_dynamic_retest_buy", BUY, "SR Dynamic", "ENABLE_SR_DYNAMIC_RETEST"),
    ("sr_dynamic_retest_sell", SELL, "SR Dynamic", "ENABLE_SR_DYNAMIC_RETEST"),
    ("sr_dynamic_breakout_buy", BUY, "SR Dynamic", "ENABLE_SR_DYNAMIC_BREAKOUT"),
    ("sr_dynamic_breakdown_sell", SELL, "SR Dynamic", "ENABLE_SR_DYNAMIC_BREAKOUT"),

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

# Alerts that have been removed from the bot. Rows they wrote earlier can still be in Redis or in
# the archives: they are kept out of learning, and HTF S/R outcomes are kept out of the totals.
RETIRED_KEY_PREFIXES = ("htf_sr_", "choch_", "ob_reversal_", "equilibrium_cross_")

# The four line-retest alerts (ema21_alerts.py detects them, alerts._eval_alerts evaluates them) are
# ordinary REGISTRY rows above. This set names them for the placeholder-row check below.
RETEST_KEYS = frozenset({
    "ema21_retest_buy", "ema21_retest_sell", "vwap_retest_buy", "vwap_retest_sell",
    "flow_retest_buy", "flow_retest_sell", "cirrus_retest_buy", "cirrus_retest_sell",
})
# Support Resistance Channels alerts (sr_channel.py detects, alerts._eval_alerts evaluates).
SR_CHANNEL_KEYS = frozenset({
    "sr_channel_bounce_buy", "sr_channel_bounce_sell", "sr_channel_retest_buy",
    "sr_channel_retest_sell", "sr_channel_crossover_buy", "sr_channel_crossunder_sell",
})
# 15m SR Dynamic alerts (sr_dynamic.py detects, alerts._eval_alerts evaluates).
SR_DYNAMIC_KEYS = frozenset({
    "sr_dynamic_bounce_buy", "sr_dynamic_bounce_sell", "sr_dynamic_retest_buy",
    "sr_dynamic_retest_sell", "sr_dynamic_breakout_buy", "sr_dynamic_breakdown_sell",
})
# When the 1H/4H zone engine went live (Unix seconds, UTC). SR Channel outcomes that were
# entered before this are left out of learning. SET THIS to your deploy time: `date +%s`.
SR_CHANNEL_STATS_SINCE_TS = 1798171200   # 2026-12-25 04:00:00 UTC (09:30 IST) — first candle the 1H/4H engine evaluated
_BY_KEY_LOWER: Dict[str, AlertSpec] = {k.lower(): s for k, s in REGISTRY.items()}
_BY_KEY_LOWER.update({k.lower(): s for k, s in ELLIOTT_REGISTRY.items()})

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

def is_retired_key(key: str) -> bool:
    return str(key or "").lower().startswith(RETIRED_KEY_PREFIXES)

def is_own_book_key(key: str) -> bool:
    """Rows kept out of legacy learning and the legacy shadow slot: Elliott (its score is not a
    confluence score) and rows left behind by removed alerts."""
    return is_elliott_key(key) or is_retired_key(key)

def is_superseded_row(key: str, entry_ts: object) -> bool:
    """True for an SR Channel outcome produced by the old 15m channel engine. Such rows share
    the keys of the 1H/4H engine but say nothing about it."""
    if str(key or "").lower() not in SR_CHANNEL_KEYS:
        return False
    try:
        return float(str(entry_ts)) < SR_CHANNEL_STATS_SINCE_TS
    except ValueError:
        return False

def is_stage_research_row(key: str, score: object, total: object) -> bool:
    """True for an outcome row written by the old separate retest stage: a retest key with the
    placeholder confluence_score 0.0 / confluence_total 3.0 it stored. Such a row is not a confluence
    score, so the Brain and the archive reader keep skipping it. Retest alerts evaluated as ordinary
    alerts store their real score and total and are not matched."""
    try:
        return str(key or "").lower() in RETEST_KEYS and float(score) == 0.0 and float(total) == 3.0  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False

def get_spec(key: str) -> Optional[AlertSpec]:
    return REGISTRY.get(key) or ELLIOTT_REGISTRY.get(key)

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
        sp = ELLIOTT_REGISTRY.get(str(alert_key))
        flag = sp.config_flag if sp else None
    return flag

def registry_problems() -> List[str]:
    problems: List[str] = []
    for k, s in [*REGISTRY.items(), *ELLIOTT_REGISTRY.items()]:
        if not s.family or s.family == "Other":
            problems.append(f"{k}: no canonical family assigned")

        if s.direction not in (BUY, SELL):
            problems.append(f"{k}: bad direction {s.direction!r}")

        if not s.config_flag:
            problems.append(f"{k}: no config flag")

    if BUY_ALERT_KEYS & SELL_ALERT_KEYS:
        problems.append(f"keys in both directions: {sorted(BUY_ALERT_KEYS & SELL_ALERT_KEYS)}")

    return problems