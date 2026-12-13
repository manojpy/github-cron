#!/usr/bin/env python3
"""hidden_div_replay.py — validation tooling for the hidden-divergence alert and its volume read (not a test).

Point-in-time replay on historical 15m candles. For every candle the SAME detector the bot uses
(alerts.divergence_contexts -> indicators._hidden_divergence_state, PPO(7,16,5) histogram + Smoothed
RSI(14,9,5), config from config_macd.json) sees only candles 0..i. Every hidden divergence is recorded
ONCE, the first candle it is active (the WATCH moment), and followed forward. It answers, on history
instead of waiting weeks for live rows:

  1. Do hidden divergences carry any edge at all over entering the same side at a random candle?
  2. Does the volume read (pullback leg weaker than impulse leg, relative volume) separate better
     from worse events, at which ratio, and with which baseline length?
  3. Is that still true inside one session (Asia / Europe / US, by UTC hour), i.e. not just a
     time-of-day effect?
  4. Do the vote variants (any oscillator / PPO+RSI / any two of PPO, RSI and the 15m Momentum Oscillator /
     with volume as a fourth vote) differ?

  5. Same events under the bot's own outcome bracket (stop OUTCOME_MAE_LOSS_PCT, target OUTCOME_RR_TARGET x stop,
     OUTCOME_LOOKAHEAD_CANDLES, fill OUTCOME_FILL_DELAY_CANDLES later; stop wins a same-candle tie) in R after cost.
  6. With-trend versus counter-trend (a 15m EMA(200) proxy, see below) for the same events.

Per group it prints n, mean net forward return after costs at +4 / +8 / +16 candles, share positive,
mean MFE / MAE in ATR over 16 candles and the edge versus random entries of the same pair and side.
Treat n < 30 as anecdote; events of different pairs overlap in time (crypto moves together), so the
real number of independent samples is smaller than n.

Limits you should know before trusting a number:
  * Entry is the close of the candle the divergence is first active; no limit-order or slippage model,
    only a flat round-trip cost (--cost, default 0.18 % = the Brain report's measured cost).
  * The bot's own gates (trend gate, divergence veto, calibration, one-trade rule) are NOT applied: this
    measures the pattern, not the delivered alert. The live Recorded / Shadowed rows measure the alert.
  * Trend cut: "with" = BUY with close above a rising EMA(200) of the 15m closes (SELL: below a falling one);
    "counter" = the opposite; "mixed" = everything else. This is a plain proxy, NOT the bot's trend gate.
    The detector's own swing-structure trend (HIDDEN_DIV_REQUIRE_TREND) is already in every event.
  * Bracket: no partial exits, no trailing, timeout closes at that candle's close; a same-candle stop and target
    counts as a stop. Break-even win rate is (1 + cost in R) / (1 + RR).
  * The Momentum Oscillator is the bot's own 15m AlgoAlpha vf (MOMENTUM_OSCILLATOR_LENGTH), the same one the gates use.
  * Vote variants are read from the latest qualifying swing pair found with HIDDEN_DIV_MIN_VOTES 1. The live
    detector with a stricter setting can fall back to an older pair; that rare case is not counted here.
  * Candles are used as given (the live fetcher may drop bad candles).

Usage
  python3 scripts/hidden_div_replay.py --csv data/BTCUSD.csv data/ETHUSD.csv
  python3 scripts/hidden_div_replay.py --fetch BTCUSD ETHUSD SOLUSD --days 60
  python3 scripts/hidden_div_replay.py --csv ... --baselines 48 96 192 --ratios 0.7 0.8 0.9 1.0
  python3 scripts/hidden_div_replay.py --csv ... --lookahead-check 40 --json out.json

CSV columns (header required, any order, case-insensitive): time|timestamp|ts|t (seconds or
milliseconds), open, high, low, close, volume. The pair name is the file name.
Needs numpy and numba (the bot's requirements); --fetch also needs network. A pair whose download fails is
reported and skipped; the run stops only when nothing could be fetched.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# The replay imports the bot's alert module, which reads the bot configuration. These dummies only satisfy
# that import; no Telegram or Redis connection is ever made here.
for _k, _v in (("TELEGRAM_BOT_TOKEN", "123456:REPLAY_NOT_USED"), ("TELEGRAM_CHAT_ID", "1"),
               ("REDIS_URL", "redis://localhost:6379/0"),
               ("DELTA_API_BASE", "https://api.india.delta.exchange")):
    os.environ.setdefault(_k, _v)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import alerts  # noqa: E402
import elliott_replay as er  # noqa: E402  (candle loaders)
from bot_config import cfg as BASE_CFG  # noqa: E402
from indicators import _leg_volume, calculate_atr_rma  # noqa: E402

INTERVAL = 900          # 15m candles
FETCH_BLOCK = 1000      # candles per history request
HORIZONS = (4, 8, 16)
MAXH = max(HORIZONS)
TREND_EMA = 200
TREND_SLOPE_BARS = 16
BR_STEP = 4             # random-entry baseline for the bracket: every 4th candle
SESSIONS = (("Asia 00-08", 0, 8), ("Europe 08-16", 8, 16), ("US 16-24", 16, 24))


def fetch_candles(symbol: str, days: int, api_base: str, resolution: str = "15") -> Tuple[np.ndarray, ...]:
    """Delta chart-history endpoint exactly as the bot's fetcher calls it (resolution "15", symbol such as BTCUSD),
    paged in FETCH_BLOCK-candle blocks. Only CLOSED candles are returned. Raises RuntimeError with the server's reply."""
    end = int(time.time())
    t0 = end - days * 86400
    rows: Dict[int, Tuple[float, ...]] = {}
    while t0 < end:
        t1 = min(end, t0 + FETCH_BLOCK * INTERVAL)
        q = urllib.parse.urlencode({"resolution": resolution, "symbol": symbol, "from": t0, "to": t1})
        url = f"{api_base.rstrip('/')}/v2/chart/history?{q}"
        req = urllib.request.Request(url, headers={"User-Agent": "hidden-div-replay/1.0", "Accept": "application/json"})
        body = ""
        for attempt in range(1, 4):
            try:
                with urllib.request.urlopen(req, timeout=30) as r:
                    body = r.read().decode("utf-8")
                break
            except urllib.error.HTTPError as e:
                reply = e.read()[:300].decode("utf-8", "replace")
                if e.code in (429, 500, 502, 503, 504) and attempt < 3:
                    time.sleep(2.0 * attempt)
                    continue
                raise RuntimeError(f"{symbol}: HTTP {e.code} for {url} -> {reply}") from None
            except urllib.error.URLError as e:
                if attempt < 3:
                    time.sleep(2.0 * attempt)
                    continue
                raise RuntimeError(f"{symbol}: cannot reach {url}: {e.reason}") from None
        res = (json.loads(body).get("result") or {}) if body else {}
        for ts, o, h, l, c, v in zip(res.get("t", []), res.get("o", []), res.get("h", []),
                                     res.get("l", []), res.get("c", []), res.get("v", [])):
            if int(ts) + INTERVAL <= end:
                rows[int(ts)] = (float(o), float(h), float(l), float(c), float(v))
        t0 = t1
        time.sleep(0.25)
    if not rows:
        raise RuntimeError(f"{symbol}: the API returned no candles (check the symbol name and --resolution)")
    keys = sorted(rows)
    a = np.asarray([rows[k] for k in keys], dtype=np.float64).reshape(-1, 5)
    return (np.asarray(keys, dtype=np.int64), a[:, 0], a[:, 1], a[:, 2], a[:, 3], a[:, 4])


def _session(ts: int) -> str:
    hour = (int(ts) // 3600) % 24
    return next(n for n, a, b in SESSIONS if a <= hour < b)


def _use_cfg() -> Any:
    """Detector config: the bot's own, with HIDDEN_DIV_MIN_VOTES 1 and volume not counted so every pattern is seen."""
    c = BASE_CFG.model_copy(update={"HIDDEN_DIV_MODE": "live", "HIDDEN_DIV_MIN_VOTES": 1, "HIDDEN_DIV_USE_VOLUME": False,
                                    "HIDDEN_DIV_USE_MOMENTUM": True, "DIV_USE_MOMENTUM": True})
    alerts.cfg = c
    return c


def _ema(x: np.ndarray, n: int) -> np.ndarray:
    out = np.full(len(x), np.nan)
    if len(x) < n:
        return out
    k = 2.0 / (n + 1.0)
    out[n - 1] = float(np.mean(x[:n]))
    for t in range(n, len(x)):
        out[t] = out[t - 1] + k * (x[t] - out[t - 1])
    return out


def _trend_tag(ema: np.ndarray, c: np.ndarray, i: int, sgn: float) -> str:
    if i < TREND_SLOPE_BARS or not np.isfinite(ema[i]) or not np.isfinite(ema[i - TREND_SLOPE_BARS]):
        return "mixed"
    slope = ema[i] - ema[i - TREND_SLOPE_BARS]
    up = c[i] > ema[i] and slope > 0
    down = c[i] < ema[i] and slope < 0
    if (sgn > 0 and up) or (sgn < 0 and down):
        return "with"
    if (sgn > 0 and down) or (sgn < 0 and up):
        return "counter"
    return "mixed"


def _bracket(o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray, i: int, sgn: float, cost: float) -> Optional[Tuple[float, str]]:
    """The bot's fixed outcome bracket in R after cost, or None when the data ends first."""
    stop = float(BASE_CFG.OUTCOME_MAE_LOSS_PCT) / 100.0
    tgt = stop * float(BASE_CFG.OUTCOME_RR_TARGET)
    delay = int(BASE_CFG.OUTCOME_FILL_DELAY_CANDLES)
    look = int(BASE_CFG.OUTCOME_LOOKAHEAD_CANDLES)
    f = i + delay
    if delay == 0:
        fill = float(c[i])
        first = i + 1
    else:
        fill = float(o[f])
        first = f
    last = first + look - 1
    if last >= len(c) or fill <= 0:
        return None
    sl = fill * (1.0 - sgn * stop)
    tp = fill * (1.0 + sgn * tgt)
    cost_r = cost / 100.0 / stop
    for k in range(first, last + 1):
        hit_sl = (l[k] <= sl) if sgn > 0 else (h[k] >= sl)
        hit_tp = (h[k] >= tp) if sgn > 0 else (l[k] <= tp)
        if hit_sl:
            return (-1.0 - cost_r, "loss")
        if hit_tp:
            return (float(BASE_CFG.OUTCOME_RR_TARGET) - cost_r, "win")
    return (sgn * (float(c[last]) / fill - 1.0) / stop - cost_r, "timeout")


def collect(pair: str, arr: Tuple[np.ndarray, ...], start: int, cooldown: int, cost: float,
            only: Optional[Sequence[int]] = None) -> Dict[str, Any]:
    ts, o, h, l, c, v = arr
    n = len(c)
    idxs = list(only) if only is not None else list(range(start, n))
    ctx = alerts.divergence_contexts(o, h, l, c, idxs, v)
    atr = calculate_atr_rma(h, l, c, int(BASE_CFG.ATR_SHORT))
    ema = _ema(c, TREND_EMA)
    br_base: Dict[str, float] = {}
    for side, sgn in (("buy", 1.0), ("sell", -1.0)):
        rs = [b[0] for b in (_bracket(o, h, l, c, i, sgn, cost) for i in range(start, n, BR_STEP)) if b is not None]
        if rs:
            br_base[side] = float(np.mean(rs))
    events: List[Dict[str, Any]] = []
    last: Dict[str, int] = {}
    seen = set()
    for i in idxs:
        for side, is_buy in (("buy", True), ("sell", False)):
            info = (ctx.get(i) or {}).get(f"hid_info_{side}") or {}
            if info.get("status") != "ok" or info.get("state") != "active":
                continue
            j2 = i - int(info["j2_age"])
            if (side, j2) in seen:
                continue
            seen.add((side, j2))
            if i - last.get(side, -10 ** 9) < cooldown:
                continue
            last[side] = i
            events.append({"pair": pair, "side": side, "i": i, "ts": int(ts[i]), "j1": j2 - int(info["sep"]), "j2": j2,
                           "ppo": int(info.get("ppo_div", 0)), "rsi": int(info.get("rsi_div", 0)),
                           "mom": int(info.get("mom_div", 0)),
                           "ratio_live": info.get("vol_ratio"), "state_info": info})
    # forward outcomes (direction adjusted, net of cost) + same-side random-entry baseline per horizon
    base: Dict[Tuple[str, int], float] = {}
    for side, sgn in (("buy", 1.0), ("sell", -1.0)):
        for hz in HORIZONS:
            if n - hz - start > 50:
                base[(side, hz)] = float(np.mean(sgn * (c[start + hz:] / c[start:n - hz] - 1.0) * 100.0)) - cost
    out_events = []
    for e in events:
        i, sgn = e["i"], (1.0 if e["side"] == "buy" else -1.0)
        if i + MAXH >= n or not np.isfinite(atr[i]) or atr[i] <= 0:
            continue
        r = {hz: sgn * (c[i + hz] / c[i] - 1.0) * 100.0 - cost for hz in HORIZONS}
        fav = (h[i + 1:i + MAXH + 1].max() - c[i]) if sgn > 0 else (c[i] - l[i + 1:i + MAXH + 1].min())
        adv = (c[i] - l[i + 1:i + MAXH + 1].min()) if sgn > 0 else (h[i + 1:i + MAXH + 1].max() - c[i])
        br = _bracket(o, h, l, c, i, sgn, cost)
        e.update({"br_r": None if br is None else br[0], "br_out": None if br is None else br[1],
                  "br_base": br_base.get(e["side"]), "cost": cost, "trend": _trend_tag(ema, c, i, sgn)})
        e.update({"ret": r, "edge": {hz: r[hz] - base.get((e["side"], hz), 0.0) for hz in HORIZONS},
                  "mfe": float(fav / atr[i]), "mae": float(adv / atr[i]), "session": _session(e["ts"])})
        out_events.append(e)
    return {"events": out_events, "n_candles": n, "n_raw": len(events)}


def attach_volume(events: List[Dict[str, Any]], arrs: Dict[str, Tuple[np.ndarray, ...]], baseline: int) -> int:
    """vol_ratio for one baseline length, with the bot's own helper; returns how many differ from the live value."""
    bad = 0
    for e in events:
        _, _, h, l, _, v = arrs[e["pair"]]
        lv = _leg_volume(h, l, v, e["j1"], e["j2"], e["side"] == "buy", baseline)
        e["vr"] = float(lv["ratio"]) if lv["ok"] else None
        if baseline == int(BASE_CFG.HIDDEN_DIV_VOL_BASELINE_BARS):
            a, b = e.get("ratio_live"), e["vr"]
            if (a is None) != (b is None) or (a is not None and b is not None and abs(a - b) > 1e-3):
                bad += 1
    return bad


def _stat(rows: List[Dict[str, Any]]) -> str:
    n = len(rows)
    if n == 0:
        return "n=0"
    cells = [f"n={n:<4d}"]
    for hz in HORIZONS:
        x = np.array([r["ret"][hz] for r in rows])
        se = x.std(ddof=1) / np.sqrt(n) if n > 1 else float("nan")
        cells.append(f"+{hz:<2d}: {x.mean():+6.3f}% (se {se:5.3f}, pos {100 * (x > 0).mean():3.0f}%)")
    ed = np.array([r["edge"][8] for r in rows])
    cells.append(f"edge8 {ed.mean():+6.3f}%")
    cells.append(f"MFE {np.mean([r['mfe'] for r in rows]):4.2f} MAE {np.mean([r['mae'] for r in rows]):4.2f} ATR")
    return "  ".join(cells) + ("   <- anecdote" if n < 30 else "")


def _stat_br(rows: List[Dict[str, Any]]) -> str:
    rows = [r for r in rows if r.get("br_r") is not None]
    n = len(rows)
    if n == 0:
        return "n=0"
    x = np.array([r["br_r"] for r in rows])
    se = x.std(ddof=1) / np.sqrt(n) if n > 1 else float("nan")
    out = [r["br_out"] for r in rows]
    base = np.mean([r["br_base"] for r in rows if r.get("br_base") is not None]) if any(r.get("br_base") is not None for r in rows) else float("nan")
    return (f"n={n:<4d} win {100 * out.count('win') / n:3.0f}%  loss {100 * out.count('loss') / n:3.0f}%  "
            f"timeout {100 * out.count('timeout') / n:3.0f}%  mean {x.mean():+6.3f}R (se {se:5.3f})  "
            f"random {base:+6.3f}R  edge {x.mean() - base:+6.3f}R" + ("   <- anecdote" if n < 30 else ""))


def _vol_flag(e: Dict[str, Any], ratio: float) -> Optional[bool]:
    return None if e.get("vr") is None else bool(e["vr"] <= ratio)


def report(events: List[Dict[str, Any]], arrs: Dict[str, Tuple[np.ndarray, ...]], ratios: Sequence[float],
           baselines: Sequence[int], ref_ratio: float) -> Dict[str, Any]:
    res: Dict[str, Any] = {}
    p = print
    p(f"\n=== hidden divergence replay: {len(events)} events, {len(arrs)} pairs ===")
    p("\n-- 1. all events vs random entries (edge8 = mean +8 return minus random same-side +8 return) --")
    for side in ("buy", "sell", None):
        rows = [e for e in events if side is None or e["side"] == side]
        p(f"  {side or 'both':5s} {_stat(rows)}")
    p(f"\n-- 2. vote variants (volume read at ratio {ref_ratio}, baseline {int(BASE_CFG.HIDDEN_DIV_VOL_BASELINE_BARS)}) --")
    for e in events:
        e["vf"] = _vol_flag(e, ref_ratio)
    variants = {
        "any oscillator (min 1)": lambda e: True,
        "PPO+RSI both (old 2-vote)": lambda e: e["ppo"] and e["rsi"],
        "2 of 3 oscillators (PPO/RSI/momentum)": lambda e: e["ppo"] + e["rsi"] + e["mom"] >= 2,
        "all 3 oscillators": lambda e: e["ppo"] + e["rsi"] + e["mom"] == 3,
        "2 of 4 (3 osc + volume)": lambda e: e["ppo"] + e["rsi"] + e["mom"] + int(bool(e["vf"])) >= 2,
        "3 of 4 (3 osc + volume)": lambda e: e["ppo"] + e["rsi"] + e["mom"] + int(bool(e["vf"])) >= 3,
        "momentum only (nothing else)": lambda e: e["mom"] and not e["ppo"] and not e["rsi"],
        "momentum agrees (with any other)": lambda e: e["mom"] and (e["ppo"] or e["rsi"]),
        "momentum absent, PPO/RSI present": lambda e: not e["mom"] and (e["ppo"] or e["rsi"]),
        "one oscillator only": lambda e: e["ppo"] + e["rsi"] + e["mom"] == 1,
        "volume read positive": lambda e: bool(e["vf"]),
        "volume read negative": lambda e: e["vf"] is False,
        "volume unusable": lambda e: e["vf"] is None,
    }
    for name, fn in variants.items():
        p(f"  {name:24s} {_stat([e for e in events if fn(e)])}")
    p("\n-- 3. relative-volume ratio buckets (pullback / impulse) --")
    edges = [(0.0, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 1.1), (1.1, 1e9)]
    for a, b in edges:
        rows = [e for e in events if e.get("vr") is not None and a <= e["vr"] < b]
        p(f"  [{a:3.1f}, {b if b < 1e8 else float('inf')}) {_stat(rows)}")
    p("\n-- 4. same question inside one session (is it only time of day?) --")
    for name, _, _ in SESSIONS:
        for lab, want in (("positive", True), ("negative", False)):
            rows = [e for e in events if e["session"] == name and e["vf"] is want]
            p(f"  {name:13s} volume {lab:8s} {_stat(rows)}")
    p("\n-- 5. sensitivity: positive-read events by ratio cutoff and baseline length (mean +8 net, n) --")
    for bl in baselines:
        bad = attach_volume(events, arrs, bl)
        cells = []
        for r in ratios:
            pos = [e for e in events if _vol_flag(e, r)]
            neg = [e for e in events if _vol_flag(e, r) is False]
            m = lambda rows: (np.mean([x["ret"][8] for x in rows]) if rows else float("nan"))
            cells.append(f"<={r}: +{len(pos)} {m(pos):+.3f}% / -{len(neg)} {m(neg):+.3f}%")
        p(f"  baseline {bl:3d}: " + " | ".join(cells) + (f"   [{bad} differ from live]" if bl == int(BASE_CFG.HIDDEN_DIV_VOL_BASELINE_BARS) and bad else ""))
    attach_volume(events, arrs, int(BASE_CFG.HIDDEN_DIV_VOL_BASELINE_BARS))
    stop = float(BASE_CFG.OUTCOME_MAE_LOSS_PCT)
    rr = float(BASE_CFG.OUTCOME_RR_TARGET)
    cost_pct = float(events[0].get("cost", 0.18)) if events else 0.18
    p(f"\n-- 6. the bot's outcome bracket: stop {stop}%, target {rr}R, {int(BASE_CFG.OUTCOME_LOOKAHEAD_CANDLES)} candles, "
      f"fill {int(BASE_CFG.OUTCOME_FILL_DELAY_CANDLES)} candle(s) later (R after cost; 'random' = every {BR_STEP}th candle, same side) --")
    p(f"  break-even win rate with no timeouts = {100 * (1 + cost_pct / stop) / (1 + rr):.0f}%")
    br_rows = {
        "all events": lambda e: True,
        "buy": lambda e: e["side"] == "buy",
        "sell": lambda e: e["side"] == "sell",
        "PPO+RSI both (old 2-vote)": lambda e: e["ppo"] and e["rsi"],
        "2 of 3 oscillators": lambda e: e["ppo"] + e["rsi"] + e["mom"] >= 2,
        "all 3 oscillators": lambda e: e["ppo"] + e["rsi"] + e["mom"] == 3,
        "volume read positive": lambda e: bool(e["vf"]),
        "volume read negative": lambda e: e["vf"] is False,
    }
    for name, fn in br_rows.items():
        p(f"  {name:26s} {_stat_br([e for e in events if fn(e)])}")
    p("\n-- 7. with-trend vs counter-trend (15m EMA(200) proxy; fixed-horizon return and bracket) --")
    for tag in ("with", "counter", "mixed"):
        for side in ("buy", "sell", None):
            rows = [e for e in events if e["trend"] == tag and (side is None or e["side"] == side)]
            p(f"  {tag:7s} {side or 'both':5s} {_stat(rows)}")
            p(f"  {'':13s} bracket {_stat_br(rows)}")
    p("  with-trend and 2 of 3 oscillators:")
    rows = [e for e in events if e["trend"] == "with" and e["ppo"] + e["rsi"] + e["mom"] >= 2]
    p(f"  {_stat(rows)}")
    p(f"  bracket {_stat_br(rows)}")
    return res


def lookahead_check(pair: str, arr: Tuple[np.ndarray, ...], n_check: int, start: int, seed: int = 7) -> int:
    """Recompute the verdict of random candles on arrays CUT at that candle; it must equal the full-array verdict."""
    ts, o, h, l, c, v = arr
    rnd = random.Random(seed)
    picks = sorted(rnd.sample(range(start, len(c)), min(n_check, len(c) - start)))
    full = alerts.divergence_contexts(o, h, l, c, picks, v)
    bad = 0
    for i in picks:
        cut = alerts.divergence_contexts(o[:i + 1], h[:i + 1], l[:i + 1], c[:i + 1], [i], v[:i + 1])
        for side in ("buy", "sell"):
            a = (full.get(i) or {}).get(f"hid_info_{side}") or {}
            b = (cut.get(i) or {}).get(f"hid_info_{side}") or {}
            ka = {k: a.get(k) for k in ("state", "votes", "j2_age", "ppo_div", "rsi_div", "mom_div", "vol_ratio")}
            kb = {k: b.get(k) for k in ("state", "votes", "j2_age", "ppo_div", "rsi_div", "mom_div", "vol_ratio")}
            if ka != kb:
                bad += 1
                print(f"  LOOKAHEAD MISMATCH {pair} i={i} {side}: full={ka} cut={kb}")
    print(f"lookahead check {pair}: {len(picks)} candles x 2 sides, {bad} mismatch(es)")
    return bad


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", nargs="*", default=[], help="candle CSV files, one per pair")
    ap.add_argument("--fetch", nargs="*", default=[], help="symbols to download (needs network)")
    ap.add_argument("--days", type=int, default=60)
    ap.add_argument("--resolution", default="15", help="chart-history resolution; the bot sends 15 for 15m")
    ap.add_argument("--api-base", default=os.environ.get("DELTA_API_BASE", "https://api.india.delta.exchange"))
    ap.add_argument("--start", type=int, default=400, help="first candle index replayed (warm-up before it)")
    ap.add_argument("--cost", type=float, default=0.18, help="round-trip cost in percent")
    ap.add_argument("--cooldown", type=int, default=8, help="min candles between recorded events of one pair and side")
    ap.add_argument("--ratios", nargs="*", type=float, default=[0.7, 0.8, 0.9, 1.0])
    ap.add_argument("--baselines", nargs="*", type=int, default=[48, 96, 192])
    ap.add_argument("--lookahead-check", type=int, default=0, metavar="N")
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    arrs: Dict[str, Tuple[np.ndarray, ...]] = {}
    for path in a.csv:
        arrs[os.path.splitext(os.path.basename(path))[0]] = er.load_csv(path)
    failed: List[str] = []
    for sym in a.fetch:
        try:
            arrs[sym.split(":")[-1]] = fetch_candles(sym, a.days, a.api_base, a.resolution)
        except (RuntimeError, ValueError) as e:
            failed.append(sym)
            print(f"FETCH FAILED {e}")
    if a.fetch and not arrs:
        raise SystemExit("no candles could be fetched, see the FETCH FAILED lines above")
    if not arrs:
        raise SystemExit("give --csv files and/or --fetch symbols")
    _use_cfg()
    events: List[Dict[str, Any]] = []
    for pair, arr in arrs.items():
        if len(arr[0]) < a.start + MAXH + 50:
            print(f"{pair}: only {len(arr[0])} candles, skipped")
            continue
        r = collect(pair, arr, a.start, a.cooldown, a.cost)
        zero = 100.0 * float(np.mean(arr[5] <= 0))
        print(f"{pair}: {r['n_candles']} candles ({zero:.1f}% zero-volume, median volume {float(np.median(arr[5])):.4g}), "
              f"{r['n_raw']} hidden divergences, {len(r['events'])} followed")
        events += r["events"]
        if a.lookahead_check:
            if lookahead_check(pair, arr, a.lookahead_check, a.start):
                return 2
    if not events:
        print("no events")
        return 0
    attach_volume(events, arrs, int(BASE_CFG.HIDDEN_DIV_VOL_BASELINE_BARS))
    ref = float(BASE_CFG.HIDDEN_DIV_VOL_RATIO)
    report(events, arrs, a.ratios, a.baselines, ref)
    if a.json:
        slim = [{k: v for k, v in e.items() if k != "state_info"} for e in events]
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(slim, f)
        print(f"\nwrote {len(slim)} events to {a.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
