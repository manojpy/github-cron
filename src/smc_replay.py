#!/usr/bin/env python3
"""smc_replay.py — validation tooling for the SMC engine (not a test).

Point-in-time replay on historical 15m candles of one or more pairs. For every candle `end`
the engine sees ONLY candles 0..end (what a live run would have seen: it goes through the
same smc_alerts.scan_pair the bot calls). Every signal is recorded the first time it appears
(its identity is fixed from then on), then followed forward with a plain ATR bracket:

    target = entry +/- --target-atr x ATR, stop = entry -/+ --stop-atr x ATR,
    entry  = close of the signal candle, followed for --max-bars candles.

The engine has no stop or target of its own (an SMC event is not an entry), so this bracket
is a yardstick, not a strategy. A candle that touches both the stop and the target is
counted as stop first (pessimistic, like the bot's own outcome replay).

What is printed per (family, candle tier): number of events, share that reached the target
first / the stop first / neither, median MFE and MAE in ATR, median directional move at the
end of the horizon in percent. With --baseline the same bracket is also followed from random
candles of the same pair in the same direction, and the table shows the event's target-first
rate minus the random one ("edge"), with a Wilson 95% interval on the event rate.

Limits you should know before trusting a number:
  * No indicator gate and no HTF context is applied; this measures the SMC event alone.
  * Events cluster (one structure can produce several families on neighbouring candles), so
    n overstates the number of independent observations. Treat n < 30 as anecdote.
  * A thin edge on a few hundred events is within noise. Only a result that holds on a later,
    untouched window should move a family from shadow to delivery.
  * All families are replayed (delivery switches are ignored). poi_tap and smt are replayed
    only when --families includes them (smt also needs both SMC_SMT_PAIRS in the data).

Usage (run from the repo root so config_macd.json is read; nothing is sent, no Redis is used)
  python3 scripts/smc_replay.py --csv data/BTCUSD.csv data/ETHUSD.csv --baseline
  python3 scripts/smc_replay.py --fetch BTCUSD ETHUSD --days 30 --baseline --events-csv smc_events.csv
  python3 scripts/smc_replay.py --csv data/BTCUSD.csv --families sweep,ob,bos --step 2
  python3 scripts/smc_replay.py --csv data/BTCUSD.csv --lookahead-check 40

CSV columns (header required, any order, case-insensitive): time|timestamp|ts|t (seconds, or
milliseconds), open, high, low, close, volume. The pair name is the file name.
Live shadow outcomes (what the bot really recorded) are read by src/smc_report.py.
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import math
import os
import sys
import time
import urllib.parse
import urllib.request
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

# The replay imports the bot's SMC module, which reads the bot configuration. These dummies
# only satisfy that import; no Telegram or Redis connection is ever made here.
for _k, _v in (("TELEGRAM_BOT_TOKEN", "123456:REPLAY_NOT_USED"), ("TELEGRAM_CHAT_ID", "1"),
               ("REDIS_URL", "redis://localhost:6379/0"),
               ("DELTA_API_BASE", "https://api.india.delta.exchange")):
    os.environ.setdefault(_k, _v)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import smc_alerts as sa  # noqa: E402
from bot_config import cfg  # noqa: E402
from fetcher import PriceData  # noqa: E402
from indicators import calculate_atr_rma  # noqa: E402

INTERVAL = 900
ALL_FAMILIES = ("ob", "eq", "choch_internal", "choch_swing", "choch_fvg", "choch_immediate",
                "sweep", "reversal", "div_rsi", "div_rsi_strong", "fvg_create", "fvg_reject",
                "bos", "breaker", "mitigation", "poi_tap", "smt")
DEFAULT_FAMILIES = tuple(f for f in ALL_FAMILIES if f not in ("poi_tap", "smt"))


# ── data loading ─────────────────────────────────────────────────────────
def _norm_ts(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.int64)
    return a // 1000 if len(a) and a[0] > 10**11 else a


def load_csv(path: str) -> Tuple[np.ndarray, ...]:
    with open(path, newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        cols = {(k or "").strip().lower(): k for k in (rd.fieldnames or [])}
        tcol = next((cols[k] for k in ("time", "timestamp", "ts", "t") if k in cols), None)
        need = [cols.get(k) for k in ("open", "high", "low", "close", "volume")]
        if tcol is None or any(x is None for x in need):
            raise SystemExit(f"{path}: needs columns time|timestamp|ts|t, open, high, low, close, volume")
        rows = [[float(r[tcol])] + [float(r[c]) for c in need] for r in rd]
    arr = np.asarray(rows, dtype=np.float64)
    arr = arr[np.argsort(arr[:, 0], kind="stable")]
    ts = _norm_ts(arr[:, 0].astype(np.int64))
    return ts, arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4], arr[:, 5]


def fetch_pair(symbol: str, days: int, api_base: str, resolution: str = "15m") -> Tuple[np.ndarray, ...]:
    """Delta chart-history endpoint, same one the bot uses; paged in 1500-candle blocks."""
    end = int(time.time())
    t0 = end - days * 86400
    out: Dict[int, Tuple[float, ...]] = {}
    block = 1500 * INTERVAL
    while t0 < end:
        t1 = min(end, t0 + block)
        q = urllib.parse.urlencode({"resolution": resolution, "symbol": symbol, "from": t0, "to": t1})
        with urllib.request.urlopen(f"{api_base}/v2/chart/history?{q}", timeout=30) as r:
            res = json.loads(r.read().decode()).get("result", {}) or {}
        for t, o, h, l, c, v in zip(res.get("t", []), res.get("o", []), res.get("h", []),
                                    res.get("l", []), res.get("c", []), res.get("v", [])):
            out[int(t)] = (float(o), float(h), float(l), float(c), float(v))
        t0 = t1
        time.sleep(0.25)
    keys = sorted(out)
    a = np.asarray([out[k] for k in keys], dtype=np.float64).reshape(-1, 5)
    return (np.asarray(keys, dtype=np.int64), a[:, 0], a[:, 1], a[:, 2], a[:, 3], a[:, 4])


def _window(arr: Tuple[np.ndarray, ...], m: int) -> PriceData:
    """First m candles as the bot's PriceData (views, no copy)."""
    ts, o, h, l, c, v = arr
    return PriceData(ts=ts[:m], open=o[:m], high=h[:m], low=l[:m], close=c[:m], volume=v[:m])


# ── replay ───────────────────────────────────────────────────────────────
def make_params(families: Sequence[str]) -> Any:
    """The configured thresholds (config_macd.json / defaults), with exactly the requested
    families switched on. Delivery switches play no role here."""
    base = sa.params_from_cfg()
    flags: Dict[str, Any] = {f"enable_{f}": (f in families) for f in ALL_FAMILIES}
    return dataclasses.replace(base, **flags)

def _record(pair: str, s: Any, ts: np.ndarray, end: int) -> Dict[str, Any]:
    idx = int(np.searchsorted(ts, s.ts))
    return {"pair": pair, "key": s.key, "family": s.family, "direction": s.direction, "tier": s.tier,
            "signal_ts": int(s.ts), "idx": idx, "entry": float(s.price), "event_id": s.event_id,
            "late": bool(s.late), "seen_at": int(end)}


def replay_pair(pair: str, arr: Tuple[np.ndarray, ...], params: Any, start: int,
                step: int) -> List[Dict[str, Any]]:
    """First sighting of every event identity, as a live run would have produced it."""
    ts = arr[0]
    first: Dict[str, Dict[str, Any]] = {}
    for end in range(start, len(ts) - 1, step):
        pdw = _window(arr, end + 2)                       # candle end+1 only proves `end` closed
        ref = int(ts[end + 1]) + 60
        i, sigs, _ctx = sa.scan_pair(pair, pdw, ref, params)
        if i is None or int(i) != end:
            continue
        for s in sigs:
            first.setdefault(s.event_id, _record(pair, s, ts, end))
    return sorted(first.values(), key=lambda r: (r["idx"], r["key"]))


def replay_smt(names: Sequence[str], data: Dict[str, Tuple[np.ndarray, ...]], params: Any,
               start: int, step: int) -> List[Dict[str, Any]]:
    """SMT needs both pairs: replay on their common candles."""
    if len(names) != 2 or any(n not in data for n in names):
        return []
    a, b = data[names[0]], data[names[1]]
    common = np.intersect1d(a[0], b[0])
    ia, ib = np.searchsorted(a[0], common), np.searchsorted(b[0], common)
    al = tuple(x[ia] for x in a)
    bl = tuple(x[ib] for x in b)
    first: Dict[str, Dict[str, Any]] = {}
    for end in range(start, len(common) - 1, step):
        cache = {names[0]: (_window(al, end + 2), None, None), names[1]: (_window(bl, end + 2), None, None)}
        got, _why = sa.smt_scan(cache, list(names), int(common[end + 1]) + 60, params)
        for nm, (_i, sigs, _c) in got.items():
            full = data[nm]
            for s in sigs:
                first.setdefault(f"{nm}:{s.event_id}", _record(nm, s, full[0], end))
    return sorted(first.values(), key=lambda r: (r["pair"], r["idx"]))


def _bracket(buy: bool, entry: float, a: float, stop_atr: float, tgt_atr: float, idx: int,
             h: np.ndarray, l: np.ndarray, c: np.ndarray, max_bars: int) -> Optional[Dict[str, Any]]:
    """Follow candles idx+1 .. idx+max_bars. None when the future is too short to decide."""
    if not (math.isfinite(a) and a > 0 and entry > 0) or idx + max_bars >= len(h):
        return None
    outcome, bars = "expired", None
    mfe = mae = 0.0
    for k in range(1, max_bars + 1):
        hi, lo = float(h[idx + k]), float(l[idx + k])
        fav = (hi - entry) if buy else (entry - lo)
        adv = (entry - lo) if buy else (hi - entry)
        mfe, mae = max(mfe, fav), max(mae, adv)
        if outcome == "expired":
            if adv >= stop_atr * a:                      # both touched in one candle: stop first
                outcome, bars = "stop", k
            elif fav >= tgt_atr * a:
                outcome, bars = "target", k
    last = float(c[idx + max_bars])
    move = ((last - entry) if buy else (entry - last)) / entry * 100.0
    return {"outcome": outcome, "bars": bars, "mfe_atr": mfe / a, "mae_atr": mae / a, "move_pct": move}


def follow(rec: Dict[str, Any], arr: Tuple[np.ndarray, ...], atr: np.ndarray, stop_atr: float,
           tgt_atr: float, max_bars: int) -> Optional[Dict[str, Any]]:
    _ts, _o, h, l, c, _v = arr
    idx = int(rec["idx"])
    r = _bracket(rec["direction"] == "buy", float(rec["entry"]), float(atr[idx]), stop_atr, tgt_atr,
                 idx, h, l, c, max_bars)
    if r is None:
        return None
    return {**{k: rec[k] for k in ("pair", "key", "family", "direction", "tier", "signal_ts")}, **r}


def baseline_rows(rec: Dict[str, Any], arr: Tuple[np.ndarray, ...], atr: np.ndarray, stop_atr: float,
                  tgt_atr: float, max_bars: int, rng: np.random.Generator, n: int,
                  lo: int) -> List[Dict[str, Any]]:
    """Random entries on the same pair in the same direction with the same ATR bracket."""
    _ts, _o, h, l, c, _v = arr
    hi = len(c) - max_bars - 2
    if hi <= lo:
        return []
    out: List[Dict[str, Any]] = []
    for j in rng.integers(lo, hi, size=n):
        j = int(j)
        r = _bracket(rec["direction"] == "buy", float(c[j]), float(atr[j]), stop_atr, tgt_atr, j,
                     h, l, c, max_bars)
        if r is not None:
            out.append({"family": rec["family"], "tier": rec["tier"], "outcome": r["outcome"]})
    return out


def lookahead_check(pair: str, arr: Tuple[np.ndarray, ...], params: Any, start: int,
                    samples: int) -> Tuple[int, int]:
    """Signals at `end` computed from the real future must equal signals computed when every
    candle after end+1 is replaced by garbage: any difference means future data leaked in."""
    ts, o, h, l, c, v = arr
    rng = np.random.default_rng(7)
    ends = rng.integers(start, len(ts) - 1, size=min(samples, max(0, len(ts) - 1 - start)))
    bad = 0
    for e in ends:
        e = int(e)
        ref = int(ts[e + 1]) + 60
        _i, a, _ = sa.scan_pair(pair, _window(arr, len(ts)), ref, params)
        junk = tuple(np.copy(x) for x in arr)
        k = e + 2
        if k < len(ts):
            junk[1][k:] = junk[1][k:] * 3.7 + 11.0
            junk[2][k:] = junk[2][k:] * 3.7 + 12.0
            junk[3][k:] = junk[3][k:] * 0.3
            junk[4][k:] = junk[4][k:] * 3.7 + 11.5
        _j, b, _ = sa.scan_pair(pair, _window(junk, len(ts)), ref, params)
        ka = [(s.event_id, s.tier, s.bar, round(s.price, 8)) for s in a]
        kb = [(s.event_id, s.tier, s.bar, round(s.price, 8)) for s in b]
        bad += int(ka != kb)
    return len(ends), bad


# ── statistics ───────────────────────────────────────────────────────────
def wilson(wins: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    p = wins / n
    d = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, centre - half), min(1.0, centre + half)


def _med(xs: Iterable[Optional[float]]) -> Optional[float]:
    a = [float(x) for x in xs if x is not None]
    return float(np.median(a)) if a else None


def _f(x: Optional[float], nd: int = 2) -> str:
    return "-" if x is None else f"{x:.{nd}f}"


def summarize(rows: List[Dict[str, Any]], by_tier: bool,
              base: Optional[List[Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
    def key(r: Dict[str, Any]) -> Tuple[str, str]:
        return (r["family"], r["tier"] if by_tier else "all")

    groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[key(r)].append(r)
    bgroups: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for r in (base or []):
        bgroups[key(r)].append(r)
    out: List[Dict[str, Any]] = []
    for k in sorted(groups):
        g = groups[k]
        n = len(g)
        tw = sum(1 for r in g if r["outcome"] == "target")
        lo, hi = wilson(tw, n)
        row: Dict[str, Any] = {
            "key": k, "n": n, "target_first": tw / n, "ci95": [lo, hi],
            "stop_first": sum(1 for r in g if r["outcome"] == "stop") / n,
            "neither": sum(1 for r in g if r["outcome"] == "expired") / n,
            "mfe_atr": _med(r["mfe_atr"] for r in g), "mae_atr": _med(r["mae_atr"] for r in g),
            "move_pct": _med(r["move_pct"] for r in g),
            "bars": _med(r["bars"] for r in g if r["outcome"] == "target"),
        }
        bl = bgroups.get(k)
        if bl:
            br = sum(1 for r in bl if r["outcome"] == "target") / len(bl)
            row.update({"base_n": len(bl), "base_target_first": br, "edge": tw / n - br})
        out.append(row)
    return out


def render(title: str, rows: List[Dict[str, Any]], with_edge: bool) -> str:
    hdr = ["family", "tier", "n", "target first [95% CI]", "stop first", "neither", "bars→T",
           "MFE ATR", "MAE ATR", "move % @end"]
    if with_edge:
        hdr += ["random target first", "edge"]
    lines = [f"### {title}", "", "| " + " | ".join(hdr) + " |", "|" + "|".join("---" for _ in hdr) + "|"]
    for r in rows:
        f, t = r["key"]
        cells = [f, t, str(r["n"]), f"{r['target_first']:.0%} [{r['ci95'][0]:.0%}-{r['ci95'][1]:.0%}]",
                 f"{r['stop_first']:.0%}", f"{r['neither']:.0%}", _f(r["bars"], 0), _f(r["mfe_atr"]),
                 _f(r["mae_atr"]), _f(r["move_pct"], 3)]
        if with_edge:
            cells += [("-" if "edge" not in r else f"{r['base_target_first']:.0%} (n={r['base_n']})"),
                      ("-" if "edge" not in r else f"{r['edge']:+.0%}")]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


# ── main ─────────────────────────────────────────────────────────────────
def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", nargs="*", default=[], help="candle CSV files, one per pair")
    ap.add_argument("--fetch", nargs="*", default=[], help="symbols to download (needs network)")
    ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--api-base", default=os.environ.get("DELTA_API_BASE", "https://api.india.delta.exchange"))
    ap.add_argument("--start", type=int, default=400, help="first candle index replayed (warm-up before it)")
    ap.add_argument("--step", type=int, default=1,
                    help="evaluate every Nth candle (at most SMC_BACKFILL_CANDLES + 1, so no event is skipped)")
    ap.add_argument("--families", default=",".join(DEFAULT_FAMILIES),
                    help="comma list from: " + ",".join(ALL_FAMILIES))
    ap.add_argument("--stop-atr", type=float, default=1.0)
    ap.add_argument("--target-atr", type=float, default=1.5)
    ap.add_argument("--max-bars", type=int, default=48)
    ap.add_argument("--baseline", action="store_true", help="compare with random entries of equal bracket")
    ap.add_argument("--baseline-n", type=int, default=5)
    ap.add_argument("--lookahead-check", type=int, default=0, metavar="N", help="verify N random candles")
    ap.add_argument("--json", default=None, help="write the by-tier table as JSON")
    ap.add_argument("--events-csv", default=None, help="write every followed event as CSV")
    a = ap.parse_args(argv)

    fams = [f.strip() for f in a.families.split(",") if f.strip()]
    unknown = [f for f in fams if f not in ALL_FAMILIES]
    if unknown:
        raise SystemExit(f"unknown families: {unknown}")
    params = make_params(fams)
    if a.step < 1 or a.step > int(params.backfill) + 1:
        raise SystemExit(f"--step must be between 1 and SMC_BACKFILL_CANDLES + 1 = {int(params.backfill) + 1}")

    data: Dict[str, Tuple[np.ndarray, ...]] = {}
    for p in a.csv:
        data[os.path.splitext(os.path.basename(p))[0]] = load_csv(p)
    for sym in a.fetch:
        print(f"fetching {sym} ...", file=sys.stderr)
        data[sym] = fetch_pair(sym, a.days, a.api_base)
    if not data:
        raise SystemExit("give --csv files and/or --fetch symbols")

    results: List[Dict[str, Any]] = []
    base: List[Dict[str, Any]] = []
    rng = np.random.default_rng(11)
    atr_len = int(cfg.SMC_ATR_LEN)
    recs_by_pair: Dict[str, List[Dict[str, Any]]] = {}
    for pair, arr in data.items():
        t0 = time.time()
        recs = replay_pair(pair, arr, params, a.start, a.step)
        recs_by_pair[pair] = recs
        print(f"{pair}: {len(arr[0])} candles, {len(recs)} events ({time.time() - t0:.0f}s)", file=sys.stderr)
        if a.lookahead_check:
            k, bad = lookahead_check(pair, arr, params, a.start, a.lookahead_check)
            print(f"{pair}: look-ahead check {k} candles, mismatches {bad}", file=sys.stderr)
            if bad:
                print("LOOK-AHEAD DETECTED — results are invalid", file=sys.stderr)
                return 2
    if "smt" in fams:
        smt_names = [str(x).strip() for x in (cfg.SMC_SMT_PAIRS or [])]
        smt_recs = replay_smt(smt_names, data, params, a.start, a.step)
        print(f"SMT {smt_names}: {len(smt_recs)} events", file=sys.stderr)
        for r in smt_recs:
            recs_by_pair.setdefault(r["pair"], []).append(r)

    for pair, recs in recs_by_pair.items():
        arr = data[pair]
        atr = calculate_atr_rma(np.asarray(arr[2], dtype=np.float64), np.asarray(arr[3], dtype=np.float64),
                                np.asarray(arr[4], dtype=np.float64), atr_len)
        for rec in recs:
            res = follow(rec, arr, atr, a.stop_atr, a.target_atr, a.max_bars)
            if res is None:
                continue
            results.append(res)
            if a.baseline:
                base += baseline_rows(rec, arr, atr, a.stop_atr, a.target_atr, a.max_bars, rng,
                                      a.baseline_n, a.start)

    print(f"## SMC point-in-time replay · {len(data)} pair(s) · bracket {a.target_atr:g} ATR target / "
          f"{a.stop_atr:g} ATR stop · {a.max_bars} candles · event only (no gate, no HTF context)\n")
    if not results:
        print("No event with a decided future in this data.")
        return 0
    table = summarize(results, True, base if a.baseline else None)
    print(render("By family and candle tier", table, a.baseline))
    print("\n" + render("By family", summarize(results, False, base if a.baseline else None), a.baseline))
    print(f"\nevents followed: {len(results)} (events too close to the end of the data are not counted)")
    if a.json:
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump(table, fh, indent=1, default=str)
    if a.events_csv:
        cols = ["pair", "key", "family", "direction", "tier", "signal_ts", "outcome", "bars",
                "mfe_atr", "mae_atr", "move_pct"]
        with open(a.events_csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(results)
    return 0


if __name__ == "__main__":
    sys.exit(main())
