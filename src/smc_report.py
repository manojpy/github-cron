"""SMC shadow-outcome report (read-only; shares no code path with the Brain / learner).

Usage (inside the bot image, OUTCOME_DATA_DIR = clone of the outcome-data repo):
    python smc_report.py                       # last 30 days, families + HTF slices
    python smc_report.py --days 60 --min-n 20
    python smc_report.py --data-dir PATH --json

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


def load_smc_rows(data_dir: str, days: int) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    rows, stats = load_archived_outcomes(
        data_dir, window_days=days, shadow=True, return_stats=True, include_smc=True)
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
        L.append("")
    return "\n".join(L)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="SMC shadow-outcome report")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--min-n", type=int, default=15)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    data_dir = a.data_dir or os.environ.get("OUTCOME_DATA_DIR") or "outcome-data"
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
