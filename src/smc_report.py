"""SMC shadow-outcome report (read-only; shares no code path with the Brain / learner).

Usage (inside the bot image, OUTCOME_DATA_DIR = clone of the outcome-data repo):
    python smc_report.py                       # last 30 days, families + HTF slices
    python smc_report.py --days 60 --min-n 20
    python smc_report.py --data-dir PATH --json
    python smc_report.py --funnel --min-n 1    # adds the 21 EMA stage counters (Redis) and shows thin slices

What it measures: for every SMC event the resolved SHADOW outcome (tracker-defined `win`,
direction-adjusted `pct_move`). The same event is shown under each HTF classification
(experiment labels A..F stored on the row at alert time), so the slices overlap by design:
they are analysis views of one event, never separate trades.

How to read it: slices are exploratory. With many labels some will look good by chance, so the
output carries a Wilson 95% interval and hides slices below --min-n. Treat a slice as a
candidate for promotion only if it holds on a later, untouched window.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

from archive_reader import load_archived_outcomes
from alert_registry import is_smc_key

EXP_LEVELS = ("B", "C", "D", "E", "F")
EMA21_FAMILY = "ema21_retest"
LINE_FAMILIES = ("ema21_retest", "vwap_retest", "flow_retest", "cirrus_retest")
EMA21_FUNNEL_KEY = "ema21_funnel"      # Redis hash written by ema21_alerts.py (same name)

def wilson(wins: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """Wilson score interval for a win rate (percent)."""
    if n <= 0:
        return 0.0, 0.0
    p = wins / n
    d = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, centre - half) * 100.0, min(1.0, centre + half) * 100.0


def _signed_move(r: Dict[str, Any]) -> Optional[float]:
    """pct_move is the raw price change (state.py: (future - anchor) / anchor * 100), so a
    sell gains when it is negative."""
    raw = r.get("pct_move")
    if raw is None or raw == "":
        return None
    try:
        m = float(raw)
    except (TypeError, ValueError):
        return None
    return m if str(r.get("direction", "")).lower() in ("buy", "long") else -m


def _summ(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    wins = sum(1 for r in rows if r.get("win") is True)
    moves = [m for m in (_signed_move(r) for r in rows) if m is not None]
    lo, hi = wilson(wins, n)
    return {
        "n": n,
        "wins": wins,
        "win_pct": round(100.0 * wins / n, 1) if n else 0.0,
        "ci95": [round(lo, 1), round(hi, 1)],
        "mean_move_pct": round(statistics.fmean(moves), 4) if moves else None,
        "median_move_pct": round(statistics.median(moves), 4) if moves else None,
    }


def _ctx(r: Dict[str, Any]) -> Dict[str, Any]:
    c = r.get("context")
    return c if isinstance(c, dict) else {}

def _path_summ(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """_summ plus the mean max favourable / adverse excursion (percent of the entry price,
    stored on the row as a fraction) and the expectancy (mean direction-adjusted move)."""
    out = _summ(rows)

    def _mean(field: str) -> Optional[float]:
        vals: List[float] = []
        for r in rows:
            try:
                v = r.get(field)
                if v is not None and v != "":
                    vals.append(float(v) * 100.0)
            except (TypeError, ValueError):
                continue
        return round(statistics.fmean(vals), 4) if vals else None

    out["expectancy_pct"] = out["mean_move_pct"]
    out["mean_mfe_pct"] = _mean("mfe")
    out["mean_mae_pct"] = _mean("mae")
    return out


def _ema21_block(frows: List[Dict[str, Any]], min_n: int) -> Dict[str, Any]:
    """21 EMA breakout-retest slices: BUY vs SELL, retest qualification type, breakout type,
    candles from crossover to retest, reversal-pattern name."""
    def _e(r: Dict[str, Any]) -> Dict[str, Any]:
        x = _ctx(r).get("ema21")
        return x if isinstance(x, dict) else {}

    def _slice(label_fn: Any) -> Dict[str, Any]:
        groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in frows:
            groups[str(label_fn(r))].append(r)
        kept: Dict[str, Dict[str, Any]] = {k: _path_summ(v) for k, v in groups.items() if len(v) >= min_n}
        hidden = sum(1 for v in groups.values() if len(v) < min_n)
        ordered = sorted(kept.items(), key=lambda item: int(item[1].get("n", 0)), reverse=True)
        return {"slices": dict(ordered), "hidden_below_min_n": hidden}

    return {
        "all": _path_summ(frows),
        "by_direction": _slice(lambda r: str(r.get("direction") or "?").lower()),
        "by_line": _slice(lambda r: _e(r).get("line") or "ema21"),
        "by_gate": _slice(lambda r: "legacy gate passed" if not _e(r).get("blocked")
                          else str(_e(r).get("blocked"))),
        "by_qualification": _slice(lambda r: _e(r).get("qual") or "unknown"),
        "by_direction_and_qualification": _slice(
            lambda r: f"{str(r.get('direction') or '?').lower()}/{_e(r).get('qual') or 'unknown'}"),
        "by_breakout": _slice(lambda r: _e(r).get("break_by") or "unknown"),
        "by_retest_candle": _slice(lambda r: f"candle {_e(r).get('candles_cross_to_retest', '?')} after crossover"),
        "by_pattern": _slice(lambda r: _e(r).get("pattern") or "(none: wick only)"),
        "by_delivery": _slice(lambda r: "delivered" if _ctx(r).get("smc_delivered") else "shadow only"),
    }


def load_funnel(redis_url: str) -> Dict[str, int]:
    """Cumulative 21 EMA stage counters (Redis hash written by the bot). Empty dict when Redis
    cannot be reached; the report then simply omits the funnel."""
    try:
        import redis  # type: ignore[import-untyped]  # local import: only the optional --funnel needs it
        cli = redis.Redis.from_url(redis_url, decode_responses=True, socket_timeout=5)
        raw = cli.hgetall(EMA21_FUNNEL_KEY)
        return {str(k): int(v) for k, v in raw.items()}
    except Exception as exc:
        print(f"(funnel unavailable: {exc!r})", file=sys.stderr)
        return {}

def render_funnel(f: Dict[str, int]) -> str:
    if not f:
        return "Line-retest funnel: no counters found."

    def _r(a: int, b: int) -> str:
        return f"{100.0 * a / b:.1f}%" if b else "n/a"

    L = ["Line-retest funnel (cumulative; each stage candle counted once):"]
    for line, label in (("ema21", "21 EMA"), ("vwap", "VWAP"), ("flow", "Dynamic Flow"), ("cirrus", "Cirrus")):
        for side in ("buy", "sell"):
            def g(k: str, _l: str = line, _s: str = side) -> int:
                return int(f.get(f"{_s}:{k}" if _l == "ema21" else f"{_l}:{_s}:{k}", 0))
            cross, retest, brk, sig = g("cross"), g("retest"), g("breakout"), g("signal")
            if not (cross or retest or brk or sig):
                continue
            L.append(f"  {label} {side.upper()}: crossovers={cross}  retests={retest}  breakouts={brk} "
                     f"[pattern={g('breakout:pattern')} wick={g('breakout:wick')} both={g('breakout:both')}]  "
                     f"signals={sig}")
            L.append(f"        filtered: legacy_gate={g('filtered_legacy_gate')}")
            L.append(f"        ended without breakout: expired={g('expired')} invalidated={g('invalidated')} "
                     f"no_retest={g('no_retest')}")
            L.append(f"        retest/crossover={_r(retest, cross)}  breakout/retest={_r(brk, retest)}  "
                     f"signal/breakout={_r(sig, brk)}")
    return "\n".join(L)

def load_smc_rows(data_dir: str, days: int) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    rows, stats = load_archived_outcomes(
        data_dir, window_days=days, shadow=True, return_stats=True, include_smc=True)
    # Recorded SMC / EMA21 rows (SMC_WRITE_RECORDED_TRADES) live in the real-outcome archive.
    real, real_stats = load_archived_outcomes(
        data_dir, window_days=days, shadow=False, return_stats=True, include_smc=True)
    rows = list(rows) + list(real)
    for k, v in (real_stats or {}).items():
        if isinstance(v, int):
            stats[k] = stats.get(k, 0) + v
    return [r for r in rows if is_smc_key(str(r.get("alert_key") or ""))], stats

def build_report(rows: List[Dict[str, Any]], min_n: int = 15) -> Dict[str, Any]:
    by_family: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_family[str(_ctx(r).get("smc_family") or "unknown")].append(r)

    out: Dict[str, Any] = {"total": len(rows), "min_n": min_n, "families": {}}
    for fam, frows in sorted(by_family.items()):
        entry: Dict[str, Any] = {"all": _summ(frows)}
        entry["delivered"] = _summ([r for r in frows if _ctx(r).get("smc_delivered")])
        entry["not_delivered"] = _summ([r for r in frows if not _ctx(r).get("smc_delivered")])
        entry["on_time"] = _summ([r for r in frows if not _ctx(r).get("smc_late")])
        entry["late"] = _summ([r for r in frows if _ctx(r).get("smc_late")])
        by_tier: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in frows:
            by_tier[str(_ctx(r).get("smc_tier") or "none")].append(r)
        entry["by_tier"] = {t: _summ(v) for t, v in sorted(by_tier.items()) if len(v) >= min_n}
        slices: Dict[str, Dict[str, Any]] = {}
        for lvl in EXP_LEVELS:
            groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
            for r in frows:
                exp = _ctx(r).get("smc_exp") or {}
                groups[str(exp.get(lvl) or "NO_CONTEXT")].append(r)
            kept = {lab: _summ(v) for lab, v in groups.items() if len(v) >= min_n}
            hidden = sum(1 for v in groups.values() if len(v) < min_n)
            ordered = sorted(kept.items(), key=lambda kv: int(kv[1]["n"]), reverse=True)
            slices[lvl] = {"slices": dict(ordered), "hidden_below_min_n": hidden}
        if fam in LINE_FAMILIES:
            # the 4H/1H experiment labels do not apply to this alert: show its own slices instead
            slices = {lvl: {"slices": {}, "hidden_below_min_n": 0} for lvl in EXP_LEVELS}
            entry["ema21"] = _ema21_block(frows, min_n)
        entry["experiments"] = slices
        out["families"][fam] = entry

    return out

def _fmt(s: Dict[str, Any]) -> str:
    mv = s["mean_move_pct"]
    return (f"n={s['n']:<5} win={s['win_pct']:>5.1f}% [{s['ci95'][0]:.0f}-{s['ci95'][1]:.0f}]"
            f"  mean_dir_move={'n/a' if mv is None else f'{mv:+.3f}%'}")


def render(rep: Dict[str, Any]) -> str:
    L: List[str] = [f"SMC shadow outcomes: {rep['total']} resolved rows (slices hidden below n={rep['min_n']})",
                    "Slices overlap by design: one event is counted once per classification level.", ""]
    for fam, e in rep["families"].items():
        L.append(f"== {fam}")
        for k in ("all", "delivered", "not_delivered", "on_time", "late"):
            if e[k]["n"]:
                L.append(f"  {k:<14} {_fmt(e[k])}")
        for t, s in e["by_tier"].items():
            L.append(f"  tier {t:<9} {_fmt(s)}")
        for lvl in EXP_LEVELS:
            blk = e["experiments"][lvl]
            if not blk["slices"]:
                continue
            L.append(f"  -- {lvl}" + (f"  ({blk['hidden_below_min_n']} thin slice(s) hidden)" if blk["hidden_below_min_n"] else ""))
            for lab, s in blk["slices"].items():
                L.append(f"     {lab[:70]:<70} {_fmt(s)}")
        em = e.get("ema21")
        if em:
            def _fmt2(sm: Dict[str, Any]) -> str:
                f = lambda v: "n/a" if v is None else f"{v:+.3f}%"   # noqa: E731
                return (f"{_fmt(sm)}  expectancy={f(sm['expectancy_pct'])}  "
                        f"MFE={f(sm['mean_mfe_pct'])}  MAE={f(sm['mean_mae_pct'])}")
            L.append("  -- 21 EMA retest slices (expectancy = mean direction-adjusted move; MFE/MAE = mean excursion)")
            if em["all"]["n"]:
                L.append(f"     {'all':<44} {_fmt2(em['all'])}")
            for sk in ("by_direction", "by_line", "by_gate", "by_qualification", "by_direction_and_qualification",
                       "by_breakout", "by_retest_candle", "by_pattern", "by_delivery"):
                blk = em[sk]
                if not blk["slices"]:
                    continue
                L.append(f"     {sk[3:].replace('_', ' ')}" + (f"  ({blk['hidden_below_min_n']} thin slice(s) hidden)" if blk["hidden_below_min_n"] else ""))
                for lab, sm in blk["slices"].items():
                    L.append(f"       {lab[:42]:<42} {_fmt2(sm)}")
        L.append("")
    return "\n".join(L)

def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="SMC shadow-outcome report")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--min-n", type=int, default=15)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--funnel", action="store_true",
                    help="also print the cumulative 21 EMA stage counters from Redis (REDIS_URL or --redis-url)")
    ap.add_argument("--redis-url", default=None)
    a = ap.parse_args(argv)
    data_dir = a.data_dir or os.environ.get("OUTCOME_DATA_DIR") or "outcome-data"
    if a.funnel:
        fun = load_funnel(a.redis_url or os.environ.get("REDIS_URL") or "redis://localhost:6379/0")
        print(json.dumps(fun, indent=2, sort_keys=True) if a.json else render_funnel(fun))
        print()
    rows, stats = load_smc_rows(data_dir, a.days)
    if not rows:
        print(f"No resolved SMC shadow rows under {data_dir}/shadow in the last {a.days} day(s) "
              f"(files_read={stats.get('files_read', 0)}, lines={stats.get('lines_total', 0)}).")
        return 0
    rep = build_report(rows, a.min_n)
    print(json.dumps(rep, indent=2) if a.json else render(rep))
    return 0


if __name__ == "__main__":
    sys.exit(main())
