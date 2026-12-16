"""Learned models: vote-weight optimisation, market-state model, calibration curves.

Split out of the original module without logic changes; the original
module remains as a facade re-exporting every name."""
from __future__ import annotations
import hashlib
import math
import time
import random
import statistics
import numpy as np
from collections import defaultdict
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple
from bot_config import cfg
from threshold_stats import (
    Row,
    _sigmoid,
    confidence_label,
    ev_and_kelly_for,
    ev_first_objective,
    row_net_pnl_pct,
    walk_forward_split,
    wilson_ci,
)
from threshold_validation import (
    detect_feature_drift,
)

def _build_vote_dataset(rows: List[Row], vote_names: List[str], use_pnl_weighting: bool = False) -> Tuple[List[List[float]], List[float], List[float]]: 
    raw_weights = _pnl_sample_weights(rows) if use_pnl_weighting else None

    X: List[List[float]] = []
    y: List[float] = []
    sw: List[float] = []
    for i, r in enumerate(rows):
        votes = r.get("votes")
        if not votes or not isinstance(votes, dict):
            continue
        vec = [1.0] + [1.0 if votes.get(vn) else 0.0 for vn in vote_names]
        X.append(vec)
        y.append(1.0 if r["win"] else 0.0)
        if raw_weights is not None:
            sw.append(raw_weights[i])
        else:
            sw.append(r.get("win_weight", 1.0) if r["win"] else 1.0)
    return X, y, sw


# Absolute price levels. Their magnitude is the pair's price scale (BTC ~1e4-1e5,
# DOGE ~1e-1), so pooled across pairs they carry no information and, unscaled,
# make the gradient-descent fit diverge. Excluded from auto-discovered features.
_PRICE_LEVEL_CTX = frozenset({
    "close_curr", "close_prev", "vwap_curr", "vwap_prev",
    "rma50_15_val", "rma200_5_val", "rma_cloud_fast_curr", "rma_cloud_slow_curr",
    "tk_conversion_curr", "tk_conversion_prev", "tk_base_curr", "tk_base_prev",
    "equilibrium_curr", "equilibrium_prev",
    "cloud_upper_curr", "cloud_upper_prev", "cloud_lower_curr", "cloud_lower_prev",
})

def _fit_scaler(X: List[List[float]], feature_names: List[str]) -> Dict[str, List[float]]:
    """Z-score parameters for the numeric context columns only (column 0 is the
    intercept; votes, session and direction are already 0/1). JSON-friendly."""
    n_cols = len(X[0]) if X else 0
    mean = [0.0] * n_cols
    std = [1.0] * n_cols
    for k, fname in enumerate(feature_names):
        if not fname.startswith("ctx:"):
            continue
        j = k + 1
        col = [row[j] for row in X]
        m = statistics.fmean(col)
        sd = statistics.pstdev(col)
        mean[j] = m
        std[j] = sd if sd > 1e-12 else 1.0
    return {"mean": mean, "std": std}

def _apply_scaler(X: List[List[float]], scaler: Optional[Dict[str, List[float]]]) -> List[List[float]]:
    if not scaler:
        return X
    mean, std = scaler.get("mean") or [], scaler.get("std") or []
    return [
        [(v - mean[j]) / std[j] if j < len(mean) and j < len(std) else v for j, v in enumerate(row)]
        for row in X
    ]

def derive_market_state_feature_names(rows: List[Row]) -> List[str]:
    """Sorted feature names (vote:* and numeric ctx:*) present in `rows`."""
    all_features: Set[str] = set()
    for r in rows:
        if r.get("votes"):
            all_features.update(f"vote:{k}" for k in r["votes"])
        if r.get("context"):
            for k, v in r["context"].items():
                if isinstance(v, (int, float)) and k not in _PRICE_LEVEL_CTX:
                    all_features.add(f"ctx:{k}")
    return sorted(all_features)

def build_market_state_features(rows: List[Row], feature_names: Optional[List[str]] = None) -> Tuple[List[List[float]], List[float], List[str]]:
    """Extract full market-state feature matrix from rows.

    Features: votes + numeric context + session encoding + direction.
    Returns (X, y, feature_names).
    """
    if feature_names is None:
        feature_names = derive_market_state_feature_names(rows)
    X: List[List[float]] = []
    y: List[float] = []

    for r in rows:
        vec = [1.0]  # intercept
        votes = r.get("votes") or {}
        ctx = r.get("context") or {}

        for fname in feature_names:
            if fname.startswith("vote:"):
                vname = fname[5:]
                vec.append(1.0 if votes.get(vname) else 0.0)
            elif fname.startswith("ctx:"):
                cname = fname[4:]
                val = ctx.get(cname)
                vec.append(
                    float(val)
                    if isinstance(val, (int, float)) and math.isfinite(float(val))
                    else 0.0
                )

        # Session encoding
        session = r.get("session", "unknown")
        for s in ["asian", "london", "ny", "dead"]:
            vec.append(1.0 if session == s else 0.0)

        # Direction
        vec.append(1.0 if r.get("direction") == "buy" else 0.0)

        X.append(vec)
        y.append(1.0 if r["win"] else 0.0)

    return X, y, feature_names

def _train_logistic(X: List[List[float]], y: List[float], sample_weights: List[float], max_iter: int = 2000, lr: float = 0.05, l2: float = 0.01) -> List[float]:
    """Gradient-descent logistic regression (numpy-vectorised, same maths as the
    earlier pure-Python loop: cosine-annealed step, L2 on every coefficient,
    intercept initialised to the base-rate log-odds). Returns beta vector."""
    n = len(X)
    if n == 0:
        return []
    Xa = np.asarray(X, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    wa = np.asarray(sample_weights, dtype=np.float64)
    win_rate = float(ya.sum()) / n
    beta = np.zeros(Xa.shape[1], dtype=np.float64)
    beta[0] = math.log(win_rate / (1 - win_rate)) if 0 < win_rate < 1 else 0.0
    total_sw = float(wa.sum()) or 1.0
    Xw = Xa * wa[:, None]

    for iteration in range(max_iter):
        z = np.clip(Xa @ beta, -500.0, 500.0)
        p = 1.0 / (1.0 + np.exp(-z))
        grad = (Xw.T @ (p - ya)) / total_sw + l2 * beta
        step = lr * (0.5 * (1 + math.cos(math.pi * iteration / max_iter)))
        beta -= step * grad
    return [float(b) for b in beta]

def _score_with_beta(rows: List[Row], beta: List[float], vote_names: List[str], threshold: float = 0.5, target_wr: float = 0.55) -> Tuple[float, int, float]:
    """Apply logistic beta to rows. Returns (net_ev, n_kept, wr) for
    predicted-positive rows. Net EV uses the same cost model as
    ev_first_objective so the WF veto is comparable to the optimizer's
    own objective."""
    kept: List[Row] = []
    for r in rows:
        votes = r.get("votes")
        if not votes or not isinstance(votes, dict):
            continue
        z = beta[0] + sum(
            beta[j + 1] for j, vn in enumerate(vote_names) if votes.get(vn)
        )
        if _sigmoid(z) >= threshold:
            kept.append(r)
    if not kept:
        return 0.0, 0, 0.0
    net_ev, _hk, wr = ev_and_kelly_for(kept)
    return net_ev, len(kept), wr

def _map_coefficients_to_weights(beta: List[float], vote_names: List[str], current_weights: Dict[str, float], max_delta: float = 2.0) -> Dict[str, float]:
    """Map logistic coefficients → confluence weights with delta limiting.
    
    KEY FIX: Instead of the old aggressive `3.0 * (coeff / avg)` formula,
    this uses a soft tanh-based mapping anchored to CURRENT weights, then
    clamps the per-cycle delta to ±max_delta. This prevents 1→5 / 3→0 jumps.
    """
    coeffs = beta[1:] if len(beta) > 1 else []
    if not coeffs:
        return dict(current_weights)

    # Soft mapping: tanh squashes extreme coefficients
    positive_coeffs = [max(0.0, c) for c in coeffs]
    total_pos = sum(positive_coeffs)
    if total_pos <= 0:
        return dict(current_weights)

    suggested: Dict[str, float] = {}
    for idx, vn in enumerate(vote_names):
        c = coeffs[idx]
        current = current_weights.get(vn, 1.0)

        if c < -0.05:
            # Negative coefficient → reduce weight, but don't zero it in one step
            raw = current * 0.5
        elif positive_coeffs[idx] > 0:
            # Proportional share, scaled to [0.5, 5.0] range via tanh
            share = positive_coeffs[idx] / total_pos
            raw = 0.5 + 4.5 * math.tanh(share * len(vote_names) * 0.5)
        else:
            raw = current * 0.75  # Near-zero coefficient → gentle decay

        # ── DELTA LIMIT: prevent extreme per-cycle jumps ──
        delta = raw - current
        delta = max(-max_delta, min(max_delta, delta))
        final = max(0.0, min(5.0, current + delta))
        suggested[vn] = round(final, 2)

    return suggested

def optimize_vote_weights(rows: List[Row], current_weights: Dict[str, float], min_sample: int = 100, max_iter: int = 2000, lr: float = 0.05, l2: float = 0.01, walk_forward: bool = True, max_weight_delta: float = 2.0, wf_train_frac: float = 0.67) -> Dict[str, Any]: 
    """Data-driven CONFLUENCE_WEIGHTS via logistic regression.
    
    v2 ENHANCEMENTS:
    • Walk-forward validation: trains on older 67%, validates on newer 33%.
      If holdout WR degrades, the result is flagged invalid.
    • Delta-limited weight mapping: max ±max_weight_delta per vote per cycle.
    • Confidence score: combines sample size, convergence, and WF margin.
    • Bootstrap stability: runs 5 bootstrap resamples, reports coefficient
      variance as a stability metric.
    """
    vote_names = sorted(current_weights.keys())
    use_pnl_weighting = getattr(cfg, "ENABLE_PNL_WEIGHTED_TRAINING", True)
    X, y, sample_weights = _build_vote_dataset(
        rows, vote_names, use_pnl_weighting=use_pnl_weighting,
    )
    n = len(X)

    if n < min_sample:
        return {"valid": False, "error": f"insufficient_data: {n} < {min_sample}"}

    wf_passed: Optional[bool] = None
    wf_holdout_wr: Optional[float] = None
    wf_baseline_wr: Optional[float] = None
    confidence_score: float = 0.0

    if walk_forward and n >= min_sample * 2:
        # ── Walk-forward split ──
        train_rows, holdout_rows = walk_forward_split(rows, wf_train_frac)
        X_train, y_train, sw_train = _build_vote_dataset(
            train_rows, vote_names, use_pnl_weighting=use_pnl_weighting,
        )
        if len(X_train) < min_sample // 2 or len(holdout_rows) < min_sample // 3:
            # Fall back to full-data training with low confidence
            beta = _train_logistic(X, y, sample_weights, max_iter, lr, l2)
            confidence_score = min(0.3, n / 1000.0)
        else:
            beta = _train_logistic(X_train, y_train, sw_train, max_iter, lr, l2)

            wf_ev, wf_n, wf_holdout_wr = _score_with_beta(holdout_rows, beta, vote_names)
            _, _, wf_baseline_wr = _score_with_beta(holdout_rows, [0.0]*len(beta), vote_names, threshold=0.0)
            # Simpler: baseline net EV is just the holdout's own net EV.
            baseline_ev, _, _ = ev_and_kelly_for(holdout_rows)

            if wf_n >= 10:
                wf_passed = (wf_ev >= baseline_ev) and (wf_holdout_wr >= wf_baseline_wr - 0.05)
                if not wf_passed:
                    return {
                        "valid": False,
                        "error": "walk_forward_degraded",
                        "n_samples": n,
                        "holdout_wr": round(wf_holdout_wr, 4),
                        "baseline_holdout_wr": round(wf_baseline_wr, 4),
                        "message": (
                            f"Optimized weights DEGRADE holdout WR: "
                            f"{wf_holdout_wr:.0%} vs baseline {wf_baseline_wr:.0%}. "
                            f"Keeping current weights."
                        ),
                    }
                confidence_score = min(1.0, (n / 500.0) * (1.0 + (wf_holdout_wr - wf_baseline_wr) * 5.0))
            else:
                wf_passed = None
                confidence_score = min(0.4, n / 1000.0)
    else:
        beta = _train_logistic(X, y, sample_weights, max_iter, lr, l2)
        confidence_score = min(0.3, n / 1000.0)  # No WF = low confidence

    # ── Bootstrap stability check (5 resamples) ──
    voted_rows = sorted(
        (r for r in rows if isinstance(r.get("votes"), dict)),
        key=lambda r: r.get("entry_ts", 0),
    )
    block_size = max(5, min(20, len(voted_rows) // 10 or 1))
    blocks = [
        voted_rows[i:i + block_size]
        for i in range(0, len(voted_rows), block_size)
    ]
    blocks = [b for b in blocks if b]

    bootstrap_betas: List[List[float]] = []
    rng = random.Random(42)
    if len(blocks) >= 5:
        for _ in range(5):
            sampled_blocks = rng.choices(blocks, k=len(blocks))
            boot_rows = [r for blk in sampled_blocks for r in blk]
            X_boot, y_boot, sw_boot = _build_vote_dataset(
                boot_rows, vote_names, use_pnl_weighting=use_pnl_weighting,
            )
            b = _train_logistic(X_boot, y_boot, sw_boot, max_iter // 2, lr, l2)
            if b:
                bootstrap_betas.append(b)

    coeff_stability: Dict[str, float] = {}
    if len(bootstrap_betas) >= 3:
        for j, vn in enumerate(vote_names):
            vals = [b[j + 1] for b in bootstrap_betas if len(b) > j + 1]
            if vals:
                coeff_stability[vn] = round(statistics.pstdev(vals), 4)
        avg_instability = statistics.mean(coeff_stability.values()) if coeff_stability else 1.0
        confidence_score *= max(0.3, 1.0 - avg_instability)

    # ── Map to weights with delta limiting ──
    suggested = _map_coefficients_to_weights(beta, vote_names, current_weights, max_weight_delta)

    # ── Identify negative votes ──
    coeffs = beta[1:] if len(beta) > 1 else []
    negative_votes = [
        (vn, round(coeffs[i], 4))
        for i, vn in enumerate(vote_names)
        if i < len(coeffs) and coeffs[i] < -0.05
    ]

    # ── Compute actual changed votes ──
    changed = []
    for k, new_v in suggested.items():
        old_v = current_weights.get(k, 0.0)
        if abs(new_v - old_v) > 0.1:
            changed.append((k, old_v, new_v))

    intercept = beta[0] if beta else 0.0

    return {
        "valid": True,
        "n_samples": n,
        "intercept": round(intercept, 4),
        "current_weights": dict(current_weights),
        "suggested_weights": suggested,
        "negative_votes": negative_votes,
        "changed_votes": changed,
        "walk_forward_passed": wf_passed,
        "holdout_wr": round(wf_holdout_wr, 4) if wf_holdout_wr is not None else None,
        "baseline_holdout_wr": round(wf_baseline_wr, 4) if wf_baseline_wr is not None else None,
        "confidence": round(confidence_score, 3),
        "confidence_label": confidence_label(
            n,
            max(0.0, 0.5 - confidence_score * 0.3),
            min(1.0, 0.5 + confidence_score * 0.3),
        ),
        "coeff_stability": coeff_stability,
    }

def permutation_vote_importance(rows: List[Row], min_sample: int = 30, n_permutations: int = 20, seed: int = 42, min_side: Optional[int] = None) -> List[Dict[str, Any]]:
    """Per-vote information test: how much of the WR gap between rows where
    the vote fired and rows where it did not survives shuffling the vote?

    importance = |observed WR gap| - mean(|WR gap| after shuffling the vote
    column). A vote with no information scores ~0; an informative one scores
    roughly its true gap. A vote needs at least ``min_side`` rows on BOTH
    sides to be scored; otherwise it is omitted (unmeasurable, not "noise").
    """
    if len(rows) < min_sample:
        return []
    side_floor = int(min_side) if min_side is not None else max(10, min_sample // 3)

    vote_names: Set[str] = set()
    for r in rows:
        if r.get("votes"):
            vote_names.update(r["votes"].keys())
    if not vote_names:
        return []

    wins = [1 if r["win"] else 0 for r in rows]
    rng = random.Random(seed)
    results: List[Dict[str, Any]] = []

    def _gap(mask: List[bool]) -> Optional[float]:
        n_on = sum(mask)
        n_off = len(mask) - n_on
        if n_on < side_floor or n_off < side_floor:
            return None
        w_on = sum(w for m, w in zip(mask, wins) if m)
        w_off = sum(wins) - w_on
        return w_on / n_on - w_off / n_off

    for vn in sorted(vote_names):
        mask = [bool((r.get("votes") or {}).get(vn)) for r in rows]
        observed = _gap(mask)
        if observed is None:
            continue
        null_gaps: List[float] = []
        shuffled = list(mask)
        for _ in range(max(1, n_permutations)):
            rng.shuffle(shuffled)
            g = _gap(shuffled)
            if g is not None:
                null_gaps.append(abs(g))
        if not null_gaps:
            continue
        excess = abs(observed) - statistics.fmean(null_gaps)
        p_value = (1 + sum(1 for g in null_gaps if g >= abs(observed))) / (1 + len(null_gaps))
        results.append({
            "vote": vn,
            "importance": round(excess, 4),
            "p_value": round(p_value, 3),
            "observed_gap": round(observed, 4),
            "std": round(statistics.pstdev(null_gaps), 4) if len(null_gaps) > 1 else 0.0,
            "direction": "positive" if observed > 0 else "negative",
        })

    results.sort(key=lambda x: -abs(x["importance"]))
    return results

def actionable_condition_ablation(rows: List[Row], min_sample: int = 40, n_permutations: int = 15, noise_threshold: float = 0.01, edge_threshold: float = 0.03) -> List[Dict[str, Any]]:
    """Turn permutation importance into concrete actions.

    Returns a list of dicts:
      {
        "vote": str,
        "importance": float,          # mean WR drop when shuffled
        "direction": "noise"|"edge"|"weak",
        "action": "reduce_weight"|"keep"|"investigate",
        "suggested_weight_factor": float,  # 0.5 = halve, 1.0 = leave
        "reason": str,
      }

    - importance ≈ 0  → condition adds almost no information (noise)
    - importance >> 0 → condition carries real edge
    Never auto-applies; caller feeds this into the plan / challenger path.
    """
    raw = permutation_vote_importance(
        rows, min_sample=min_sample, n_permutations=n_permutations,
    )
    out: List[Dict[str, Any]] = []
    for item in raw:
        imp = float(item.get("importance") or 0.0)
        vote = item["vote"]
        p_val = float(item.get("p_value", 0.0))
        if imp < noise_threshold:
            out.append({
                "vote": vote,
                "importance": imp,
                "direction": "noise",
                "action": "reduce_weight",
                "suggested_weight_factor": 0.5,
                "reason": (
                    f"Permutation importance {imp:+.3f} ≈ 0 — "
                    f"condition adds almost no information once others are present"
                ),
            })
        elif imp >= edge_threshold and p_val <= 0.10 / max(1, len(raw)) and item.get("direction") == "negative":
            # Informative but in the WRONG direction: WR is lower when this vote fires.
            out.append({
                "vote": vote,
                "importance": imp,
                "direction": "harmful",
                "action": "reduce_weight",
                "suggested_weight_factor": 0.5,
                "reason": (
                    f"Permutation importance {imp:+.3f} with a NEGATIVE gap — "
                    f"win rate is lower when this vote fires"
                ),
            })
        elif imp >= edge_threshold and p_val <= 0.10:
            out.append({
                "vote": vote,
                "importance": imp,
                "direction": "edge",
                "action": "keep",
                "suggested_weight_factor": 1.0,
                "reason": (
                    f"Permutation importance {imp:+.3f} — "
                    f"shuffling this vote materially hurts WR"
                ),
            })
        else:
            out.append({
                "vote": vote,
                "importance": imp,
                "direction": "weak",
                "action": "investigate",
                "suggested_weight_factor": 1.0,
                "reason": f"Permutation importance {imp:+.3f} — weak / unstable signal",
            })
    return out

def _pnl_sample_weights(rows: List[Row], fee_pct: Optional[float] = None, slippage_pct: Optional[float] = None, min_weight: float = 0.15) -> List[float]:
    """Per-row training weights from actual net P&L magnitude (item #13):
    a trade that made/lost 2% should pull the fit harder than one that
    made/lost 0.05%, instead of every row counting as one classification
    example regardless of size. Uses the same net_pnl_pct-with-fallback
    definition as ev_first_objective() so 'important' means the same
    thing during training as it does during OOS acceptance.

    Weights are normalized to mean 1.0 so the effective sample size (and
    therefore existing min_sample/l2 tuning) stays comparable to plain
    uniform weighting, and floored at min_weight so a near-zero-P&L row
    still contributes rather than vanishing from the fit entirely."""

    if fee_pct is None:
        fee_pct = float(getattr(cfg, "BRAIN_FEE_PCT", 0.0006))
    if slippage_pct is None:
        slippage_pct = float(getattr(cfg, "BRAIN_SLIPPAGE_PCT", 0.0003))
    total_cost = (fee_pct * 2 + slippage_pct * 2) * 100
    raw: List[float] = []

    for r in rows:
        net_pnl = row_net_pnl_pct(r, total_cost)
        raw.append(max(min_weight, abs(float(net_pnl))))

    mean_w = statistics.fmean(raw) if raw else 1.0
    if mean_w <= 0:
        return [1.0] * len(rows)
    return [w / mean_w for w in raw]

def oos_permutation_importance(rows: List[Row], min_sample: int = 30, n_permutations: int = 15, train_frac: float = 0.67, seed: int = 42) -> List[Dict[str, Any]]:
    """OOS permutation importance using EV deterioration.

    Trains a logistic model on the train split, then measures
    how much OOS EV drops when each feature is shuffled.
    """
    train_rows, holdout_rows = walk_forward_split(rows, train_frac)
    if len(train_rows) < min_sample or len(holdout_rows) < min_sample:
        return []

    # ── Build feature matrices on a SHARED feat_names so holdout columns
    #    line up with train columns; otherwise the feat_idx+1 shuffle index
    #    below would point at different features in the two splits. ──

    X_train, y_train, feat_names = build_market_state_features(train_rows)
    X_hold, y_hold, _ = build_market_state_features(holdout_rows, feat_names)
    if not feat_names:
        return []

    # ── Fit z-score params on TRAIN only, apply to both splits. Using
    #    train-only stats on the holdout prevents eval→fit leakage. ──
    scaler = _fit_scaler(X_train, feat_names)
    X_train = _apply_scaler(X_train, scaler)
    X_hold = _apply_scaler(X_hold, scaler)
    sw_train = (
        _pnl_sample_weights(train_rows)
        if getattr(cfg, "ENABLE_PNL_WEIGHTED_TRAINING", True)
        else [1.0] * len(X_train)
    )
    beta = _train_logistic(X_train, y_train, sw_train, max_iter=1500)
    if not beta:
        return []

    def _eval_ev(X: List[List[float]], y_rows: List[Row]) -> float:
        kept = []
        for i, row in enumerate(y_rows):
            z = sum(b * x for b, x in zip(beta, X[i]))
            if _sigmoid(z) >= 0.5:
                kept.append(row)
        if len(kept) < 5:
            return 0.0
        ev, _, _ = ev_and_kelly_for(kept)
        return ev

    baseline_ev = _eval_ev(X_hold, holdout_rows)
    rng = random.Random(seed)
    results: List[Dict[str, Any]] = []

    for feat_idx, fname in enumerate(feat_names):
        drops = []
        for _ in range(n_permutations):
            X_shuffled = [row[:] for row in X_hold]
            col_vals = [X_shuffled[i][feat_idx + 1] for i in range(len(X_shuffled))]
            rng.shuffle(col_vals)
            for i in range(len(X_shuffled)):
                X_shuffled[i][feat_idx + 1] = col_vals[i]

            shuffled_ev = _eval_ev(X_shuffled, holdout_rows)
            drops.append(baseline_ev - shuffled_ev)

        mean_drop = statistics.fmean(drops)
        results.append({
            "feature": fname,
            "importance_ev": round(mean_drop, 5),
            "std": round(statistics.pstdev(drops), 5) if len(drops) > 1 else 0.0,
            "direction": "positive" if mean_drop > 0 else "negative",
        })
    results.sort(key=lambda x: -abs(float(x["importance_ev"])))
    return results

def market_state_horizon_check(rows: List[Row], train_frac: float = 0.67, min_kept: int = 8, min_train: int = 30, min_test: int = 15, default_cost_pct: Optional[float] = None, z: float = 1.645) -> Dict[str, Any]:
    """Does the market-state model's edge hold at every label horizon?

    For each horizon in feature_store.LABEL_HORIZONS (4, 6, 8, 12 candles) a
    fresh model is fitted on the OLDER rows of the point-in-time dataset
    (feature_store.chronological_split, purged for that horizon) to predict
    whether the stop/target bracket replayed to that horizon ends net-positive.
    The trades it would take on the NEWER rows (P >= 0.5) are then scored by
    their mean net P&L at that horizon. A horizon counts as positive when that
    mean is above zero. Descriptive: it never touches the served model."""
    from feature_store import LABEL_HORIZONS, build_point_in_time_dataset, chronological_split

    if default_cost_pct is None:
        default_cost_pct = (
            float(getattr(cfg, "BRAIN_FEE_PCT", 0.0006)) * 2
            + float(getattr(cfg, "BRAIN_SLIPPAGE_PCT", 0.0003)) * 2
        ) * 100.0
    ds = build_point_in_time_dataset(rows, horizons=LABEL_HORIZONS, default_cost_pct=default_cost_pct)
    names = ds.get("feature_names") or []
    out: Dict[str, Any] = {"feature_hash": ds.get("feature_hash"), "horizons": {}, "n_positive": 0, "n_tested": 0}
    for h in LABEL_HORIZONS:
        usable = [r for r in ds["rows"] if (r["labels"].get(h) or {}).get("net") is not None]
        train, test = chronological_split(usable, test_frac=1.0 - train_frac, max_horizon=h)
        info: Dict[str, Any] = {"n_labelled": len(usable), "n_train": len(train), "n_test": len(test)}
        out["horizons"][h] = info
        if len(train) < min_train or len(test) < min_test:
            info["status"] = "insufficient"
            continue
        X_tr = [r["x"] for r in train]
        y_tr = [1.0 if r["labels"][h]["net"] > 0 else 0.0 for r in train]
        scaler = _fit_scaler(X_tr, names)
        X_tr = _apply_scaler(X_tr, scaler)
        X_te = _apply_scaler([r["x"] for r in test], scaler)
        beta = _train_logistic(X_tr, y_tr, [1.0] * len(X_tr), max_iter=800)
        if not beta:
            info["status"] = "training_failed"
            continue
        kept = [
            float(r["labels"][h]["net"]) for r, x in zip(test, X_te)
            if _sigmoid(sum(b * v for b, v in zip(beta, x))) >= 0.5
        ]
        info["n_kept"] = len(kept)
        if len(kept) < min_kept:
            info["status"] = "thin"
            continue
        mean = statistics.fmean(kept)
        se = (statistics.stdev(kept) / math.sqrt(len(kept))) if len(kept) > 1 else 0.0
        info["mean_net"] = round(mean, 4)
        info["lower_net"] = round(mean - z * se, 4)
        info["status"] = "positive" if mean > 0 else "negative"
        out["n_tested"] += 1
        if mean > 0:
            out["n_positive"] += 1
    return out

def train_market_state_model(rows: List[Row], min_sample: int = 150, train_frac: float = 0.67, min_oos_p_ev_positive: float = 0.70, min_horizons_positive: int = 0) -> Dict[str, Any]:
    """Train the market-state logistic model (votes + numeric context +
    session + direction — Recommended.txt items #4/#9) on a purge/embargo
    -safe split, then decide whether to accept it purely on OOS
    profitability of the holdout, not training-set classification
    accuracy (item #6). Returns a dict with valid=False and a reason if
    the fit doesn't clear the bar — callers should keep serving whatever
    model they already had rather than overwrite it with this one.

    Also builds an ML calibration curve on the full holdout (p_win, label)
    and returns its ECE so callers can compare against conf_pct ECE
    before wiring the future EV pipeline.
    """
    if len(rows) < min_sample:
        return {"valid": False, "error": "insufficient_data", "n": len(rows)}

    train_rows, holdout_rows = walk_forward_split(rows, train_frac)
    if len(train_rows) < min_sample * 0.5 or len(holdout_rows) < min_sample * 0.3:
        return {
            "valid": False, "error": "insufficient_split",
            "n_train": len(train_rows), "n_holdout": len(holdout_rows),
        }
    try:
        drift_check = detect_feature_drift(rows, recent_n=len(holdout_rows))
    except Exception:
        drift_check = {"valid": False, "error": "drift_check_failed"}

    X_train, y_train, feat_names = build_market_state_features(train_rows)
    X_hold, y_hold, _ = build_market_state_features(holdout_rows, feat_names)

    # ── Fit on TRAIN, apply to both. The scaler is returned below and
    #    re-applied by predict_market_state_proba at serve time — so the
    #    live feature distribution matches the one the coefficients saw. ──
    scaler = _fit_scaler(X_train, feat_names)
    X_train = _apply_scaler(X_train, scaler)
    X_hold = _apply_scaler(X_hold, scaler)

    sw_train = (
        _pnl_sample_weights(train_rows)
        if getattr(cfg, "ENABLE_PNL_WEIGHTED_TRAINING", True)
        else [1.0] * len(X_train)
    )
    beta = _train_logistic(X_train, y_train, sw_train, max_iter=1500)
    if not beta:
        return {"valid": False, "error": "training_failed", "drift_check": drift_check}

    # OOS acceptance gate: only the trades the model would actually have
    # taken (P(win) >= 0.5) on data it never trained on, evaluated on net
    # EV — mirrors ev_first_objective's acceptance bar, not just accuracy.
    kept = [
        row for i, row in enumerate(holdout_rows)
        if _sigmoid(sum(b * x for b, x in zip(beta, X_hold[i]))) >= 0.5
    ]
    min_kept = max(10, int(min_sample * 0.2))
    if len(kept) < min_kept:
        return {
            "valid": False, "error": "holdout_too_thin_at_decision_boundary",
            "n_kept": len(kept), "min_kept": min_kept, "drift_check": drift_check,
        }
    holdout_ev_obj = ev_first_objective(kept, min_sample=min_kept)
    if not holdout_ev_obj.get("valid") or holdout_ev_obj["p_ev_positive"] < min_oos_p_ev_positive:
        return {
            "valid": False, "error": "oos_ev_not_convincing",
            "holdout_ev": holdout_ev_obj, "drift_check": drift_check,
        }

    # ── ML calibration curve on full holdout (p_win vs realized label) ──
    # Same math as build_calibration_curves, different input column.
    # Used only for ECE comparison and (later) calibrated P lookup;
    # does not affect the OOS EV acceptance gate above.
    holdout_preds = [
        _sigmoid(sum(b * x for b, x in zip(beta, X_hold[i])))
        for i in range(len(holdout_rows))
    ]

    holdout_labels = [bool(r["win"]) for r in holdout_rows]

    # ── Baseline check: does the model beat "always predict the training win
    #    rate" on data it never saw? Brier skill > 0 means it does. ──
    base_rate = sum(y_train) / len(y_train)
    brier_model = sum((p - float(l)) ** 2 for p, l in zip(holdout_preds, holdout_labels)) / len(holdout_preds)
    brier_base = sum((base_rate - float(l)) ** 2 for l in holdout_labels) / len(holdout_labels)
    brier_skill = (1.0 - brier_model / brier_base) if brier_base > 1e-12 else None
    if getattr(cfg, "MARKET_STATE_REQUIRE_BASELINE_SKILL", False) and (brier_skill is None or brier_skill <= 0.0):
        return {
            "valid": False, "error": "no_skill_vs_base_rate",
            "holdout_brier": round(brier_model, 5),
            "holdout_brier_baseline": round(brier_base, 5),
            "brier_skill": None if brier_skill is None else round(brier_skill, 4),
            "drift_check": drift_check,
        }
    ml_calib = build_ml_calibration_curve(
        holdout_preds,
        holdout_labels,
        n_bins=10,
        min_sample=max(10, min_sample // 10),
    )
    try:
        horizon_check = market_state_horizon_check(rows, train_frac=train_frac)
    except Exception as e:
        horizon_check = {"status": "error", "error": repr(e), "n_positive": 0, "n_tested": 0}
    if min_horizons_positive > 0 and int(horizon_check.get("n_positive", 0)) < int(min_horizons_positive):
        return {
            "valid": False, "error": "horizon_check_failed",
            "horizon_check": horizon_check, "drift_check": drift_check,
        }

    return {
        "valid": True,
        "beta": beta,
        "feature_names": feat_names,
        "scaler": scaler,
        "n_train": len(train_rows),
        "n_holdout": len(holdout_rows),
        "n_kept_at_decision": len(kept),
        "holdout_ev": holdout_ev_obj,
        "ml_calibration": ml_calib,
        "ml_ece": ml_calib.get("ece"),
        "baseline_base_rate": round(base_rate, 4),
        "holdout_brier": round(brier_model, 5),
        "holdout_brier_baseline": round(brier_base, 5),
        "brier_skill": None if brier_skill is None else round(brier_skill, 4),
        "trained_at": int(time.time()),
        "drift_check": drift_check,
        "horizon_check": horizon_check,
    }

def predict_market_state_proba(model: Optional[Dict[str, Any]], votes: Optional[Dict[str, bool]], context: Optional[Dict[str, Any]], session: str = "unknown", direction: str = "buy") -> Optional[float]:
    """Score one live, prospective trade against a persisted
    train_market_state_model() fit — the piece that was missing for a
    true per-trade contextual prediction (item #12), as opposed to the
    per-alert-key aggregate EV bucket trade_quality_score() used before.
    Returns None (never raises) if there's no valid model yet or the
    feature vector can't be built."""
    if not model or not model.get("valid"):
        return None
    beta = model.get("beta")
    feat_names = model.get("feature_names")
    if not beta or not feat_names:
        return None
    row: Row = {
        "votes": votes or {}, "context": context or {},
        "session": session, "direction": direction, "win": False,
    }
    X, _, _ = build_market_state_features([row], feat_names)
    if not X:
        return None
    X = _apply_scaler(X, model.get("scaler"))
    z = sum(b * x for b, x in zip(beta, X[0]))
    return _sigmoid(z)

def _auc(scores: List[float], positive: List[bool]) -> Optional[float]:
    """Probability a random winner is scored above a random loser (ties count half)."""
    pos = [s for s, p in zip(scores, positive) if p]
    neg = [s for s, p in zip(scores, positive) if not p]
    if not pos or not neg:
        return None
    order = sorted(range(len(scores)), key=scores.__getitem__)
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2.0 + 1.0
        i = j + 1
    r_pos = sum(r for r, p in zip(ranks, positive) if p)
    return (r_pos - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg))

def online_update_beta(beta: List[float], x: List[float], y: float, lr: float = 0.05, l2: float = 0.01, max_step: float = 0.5) -> List[float]:
    """One stochastic-gradient step of the logistic model on a single resolved
    trade (x already standardised). Safeguards: small learning rate, L2 pull
    toward zero, and a hard cap on how far any coefficient may move in one step."""
    z = max(-30.0, min(30.0, sum(b * v for b, v in zip(beta, x))))
    p = 1.0 / (1.0 + math.exp(-z))
    out = []
    for b, v in zip(beta, x):
        step = lr * ((p - y) * v + l2 * b)
        out.append(b - max(-max_step, min(max_step, step)))
    return out

ONLINE_STATE_VERSION = 1
ONLINE_HISTORY_MAX = 8
ONLINE_PAIRS_MAX = 400

def _model_snapshot(m: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "trained_at": int(m.get("trained_at") or 0),
        "feature_names": list(m["feature_names"]),
        "scaler": m.get("scaler"),
        "beta": [float(b) for b in m["beta"]],
    }

def _snapshot_vec(row: Row, snap: Dict[str, Any]) -> List[float]:
    X, _y, _n = build_market_state_features([dict(row, win=bool(row.get("win")))], snap["feature_names"])
    return _apply_scaler(X, snap.get("scaler"))[0]

def online_challenger_step(state: Optional[Dict[str, Any]], champion: Optional[Dict[str, Any]], rows: List[Row], now: int, *, lag_sec: int = 14400, max_age_sec: int = 14 * 86400, min_eval: int = 60, max_drift: float = 1.0, z: float = 1.645) -> Dict[str, Any]:
    """Prequential (test-then-train) comparison of an online-updated copy of the
    market-state model against the batch champion that was being served.

    For each newly resolved trade, in time order: score it with (a) the batch
    champion that was current when the trade fired and (b) the online copy,
    record the paired Brier difference (batch minus online, positive = online
    better), THEN let the online copy learn from the trade with one capped
    gradient step. Neither model ever scores a trade it has already seen.
    Only trades at least `lag_sec` old are used, so they are resolved.
    The online copy restarts from the current champion after `max_age_sec`.
    Pure: returns {"state": new_state, "summary": {...}}; stores nothing.
    status: no_champion / insufficient / online_better / batch_better / indistinguishable."""
    from plan_replay import cluster_se

    if not champion or not champion.get("valid") or not champion.get("beta") or not champion.get("feature_names"):
        return {"state": state, "summary": {"status": "no_champion"}}
    snap = _model_snapshot(champion)
    st = state if isinstance(state, dict) and state.get("v") == ONLINE_STATE_VERSION else None
    if st is not None:
        base = st.get("base") or {}
        if (now - int(st.get("started_at") or 0) > max_age_sec
                or len(st.get("beta") or []) != len(base.get("beta") or [])
                or not st.get("history")):
            st = None
    if st is None:
        st = {
            "v": ONLINE_STATE_VERSION, "base": snap, "beta": list(snap["beta"]),
            "started_at": int(now), "last_ts": int(snap["trained_at"]), "n_updates": 0,
            "history": [snap], "pairs": [], "promoted": False, "promoted_at": None,
            "passes": 0, "last_pass_ts": 0,
        }
    hist = st["history"]
    if int(hist[-1].get("trained_at") or 0) != snap["trained_at"]:
        hist.append(snap)
        del hist[:-ONLINE_HISTORY_MAX]

    cutoff = int(now) - int(lag_sec)
    fresh = sorted(
        (r for r in rows if r.get("entry_ts") is not None and int(st["last_ts"]) < int(r["entry_ts"]) <= cutoff),
        key=lambda r: int(r["entry_ts"]),
    )
    base = st["base"]
    skipped = 0
    for r in fresh:
        ts = int(r["entry_ts"])
        served = next((h for h in reversed(hist) if int(h.get("trained_at") or 0) <= ts), hist[0])
        try:
            p_ch = _sigmoid(sum(b * v for b, v in zip(served["beta"], _snapshot_vec(r, served))))
            x_on = _snapshot_vec(r, base)
            p_on = _sigmoid(sum(b * v for b, v in zip(st["beta"], x_on)))
        except Exception:
            skipped += 1
            continue
        y = 1.0 if r.get("win") else 0.0
        st["pairs"].append([ts, round((p_ch - y) ** 2 - (p_on - y) ** 2, 6)])
        st["beta"] = online_update_beta(st["beta"], x_on, y)
        st["n_updates"] = int(st["n_updates"]) + 1
    del st["pairs"][:-ONLINE_PAIRS_MAX]
    if cutoff > int(st["last_ts"]):
        st["last_ts"] = cutoff

    vals = [float(p[1]) for p in st["pairs"]]
    stamps = [float(p[0]) for p in st["pairs"]]
    drift = max((abs(a - b) for a, b in zip(st["beta"], base["beta"])), default=0.0)
    summary: Dict[str, Any] = {
        "status": "insufficient", "n_eval": len(vals), "n_updates": int(st["n_updates"]),
        "n_new": len(fresh) - skipped, "n_skipped": skipped,
        "base_trained_at": int(base.get("trained_at") or 0),
        "served_trained_at": int(hist[-1].get("trained_at") or 0),
        "started_at": int(st["started_at"]), "max_coef_drift": round(drift, 4),
        "drift_ok": drift <= float(max_drift),
    }
    if len(vals) >= int(min_eval):
        mean = sum(vals) / len(vals)
        se, nb = cluster_se(vals, stamps)
        if se != float("inf"):
            lo, hi = mean - z * se, mean + z * se
            summary.update({
                "mean_brier_gain": round(mean, 5), "lo": round(lo, 5), "hi": round(hi, 5), "n_blocks": nb,
                "status": "online_better" if lo > 0 else "batch_better" if hi < 0 else "indistinguishable",
            })
    return {"state": st, "summary": summary}

def online_model_for_serving(state: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The online copy, shaped like a persisted market-state model, but only
    while it is flagged promoted. None otherwise."""
    if not isinstance(state, dict) or not state.get("promoted"):
        return None
    base = state.get("base") or {}
    if not state.get("beta") or not base.get("feature_names") or len(state["beta"]) != len(base.get("beta") or []):
        return None
    return {
        "valid": True, "beta": list(state["beta"]), "feature_names": list(base["feature_names"]),
        "scaler": base.get("scaler"), "trained_at": int(state.get("promoted_at") or 0),
        "provenance": "online", "base_trained_at": int(base.get("trained_at") or 0),
    }

def net_ev_baseline_audit(rows: List[Row], horizon: int = 12, min_train: int = 100, min_test: int = 40, test_frac: float = 0.3, z: float = 1.645, default_cost_pct: float = 0.0, ds: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Does the market-state model pick better trades than simple chronological
    rules, measured in NET percent after costs on newer, unseen trades?

    Oldest trades train the model (purged so no training label overlaps the
    test period); the newest are the test. On every test trade a policy earns
    its net P&L if it takes the trade and 0 if it skips, so policies are
    compared over the SAME trades. Baselines:
      take_all    take everything
      key_rule    take an alert key only if its TRAIN mean net P&L is positive
      trailing    take an alert key only if its mean net P&L over trades that
                  had already finished before this one is positive (>= 5)
    The model takes a trade when  p * avg_win + (1 - p) * avg_loss > 0  (train
    averages). 'validated' needs the model to beat the BEST baseline with a
    one-sided lower bound above zero (time-blocked standard error) AND to earn
    a positive net result itself. Descriptive evidence, not proof of cause."""
    from feature_store import build_point_in_time_dataset, chronological_split
    from plan_replay import cluster_se

    # Reuse a dataset the caller already built (same rows, same cost, horizon
    # present). Rebuild only when it is missing or does not match.
    if (ds is None or not ds.get("rows")
            or ds.get("stats", {}).get("n_input") != len(rows)
            or horizon not in (ds["rows"][0].get("labels") or {})):
        ds = build_point_in_time_dataset(rows, horizons=(horizon,), default_cost_pct=default_cost_pct)
    usable = [r for r in ds["rows"] if (r["labels"].get(horizon) or {}).get("net") is not None]
    train, test = chronological_split(usable, test_frac=test_frac, max_horizon=horizon)
    out: Dict[str, Any] = {"horizon": horizon, "n_train": len(train), "n_test": len(test), "feature_hash": ds.get("feature_hash"), "causal": False}
    if len(train) < min_train or len(test) < min_test:
        out["status"] = "insufficient"
        return out

    def net(r: Dict[str, Any]) -> float:
        return float(r["labels"][horizon]["net"])

    y = [1.0 if net(r) > 0 else 0.0 for r in train]
    if sum(y) in (0, len(y)):
        out["status"] = "insufficient"
        out["reason"] = "single_class"
        return out
    names = ds["feature_names"]
    scaler = _fit_scaler([r["x"] for r in train], names)
    Xtr = _apply_scaler([r["x"] for r in train], scaler)
    Xte = _apply_scaler([r["x"] for r in test], scaler)
    beta = _train_logistic(Xtr, y, [1.0] * len(Xtr))
    p_te = [_sigmoid(sum(b * v for b, v in zip(beta, x))) for x in Xte]
    wins = [net(r) for r in train if net(r) > 0]
    losses = [net(r) for r in train if net(r) <= 0]
    avg_win = sum(wins) / len(wins)
    avg_loss = sum(losses) / len(losses)
    ev_te = [p * avg_win + (1.0 - p) * avg_loss for p in p_te]

    by_key: Dict[Any, List[float]] = {}
    for r in train:
        by_key.setdefault(r["alert_key"], []).append(net(r))
    key_ok = {k: (sum(v) / len(v)) > 0 for k, v in by_key.items()}
    reach = (horizon + 2) * 900
    hist: Dict[Any, List[Tuple[int, float]]] = {}
    for r in sorted(train, key=lambda r: r["ts"]):
        hist.setdefault(r["alert_key"], []).append((r["ts"], net(r)))

    take: Dict[str, List[bool]] = {"model": [e > 0 for e in ev_te], "take_all": [True] * len(test), "key_rule": [], "trailing": []}
    for r in test:
        take["key_rule"].append(bool(key_ok.get(r["alert_key"], False)))
        past = [v for t, v in hist.get(r["alert_key"], []) if t + reach <= r["ts"]]
        take["trailing"].append(len(past) >= 5 and sum(past) / len(past) > 0)
        # This trade becomes history for LATER test trades only (the `reach` filter
        # above keeps it out of any trade that opens before its own window closes).
        hist.setdefault(r["alert_key"], []).append((r["ts"], net(r)))

    stamps = [float(r["ts"]) for r in test]
    pnl = {k: [net(r) if t else 0.0 for r, t in zip(test, flags)] for k, flags in take.items()}
    mean = {k: sum(v) / len(v) for k, v in pnl.items()}
    best = max(("take_all", "key_rule", "trailing"), key=lambda k: mean[k])
    delta = [a - b for a, b in zip(pnl["model"], pnl[best])]
    d_mean = sum(delta) / len(delta)
    se, n_blocks = cluster_se(delta, stamps)
    lo = d_mean - z * se if se != float("inf") else None
    n_taken = sum(take["model"])
    base_rate = sum(y) / len(y)
    brier = sum((p - (1.0 if net(r) > 0 else 0.0)) ** 2 for p, r in zip(p_te, test)) / len(test)
    brier_base = sum((base_rate - (1.0 if net(r) > 0 else 0.0)) ** 2 for r in test) / len(test)
    out.update({
        "n_taken": n_taken,
        "mean_net_per_test_trade": {k: round(v, 4) for k, v in mean.items()},
        "taken_mean_net": round(sum(net(r) for r, t in zip(test, take["model"]) if t) / n_taken, 4) if n_taken else None,
        "best_baseline": best,
        "delta_vs_best": round(d_mean, 4),
        "delta_lo": None if lo is None else round(lo, 4),
        "n_blocks": n_blocks,
        "auc": None if (a := _auc(ev_te, [net(r) > 0 for r in test])) is None else round(a, 3),
        "brier_skill": round(1.0 - brier / brier_base, 4) if brier_base > 0 else None,
    })
    # ── Does updating the model as outcomes resolve help? Replay the test
    # period trade by trade. A trade's label is only used for learning once its
    # own outcome window has closed (same purge rule as the split).
    #   static  the model as trained on the older trades, never updated
    #   online  the same model nudged by one gradient step per resolved trade
    #   refit   retrained from scratch every `refit_every` trades
    try:
        refit_every = max(50, len(test) // 8)
        beta_on = list(beta)
        beta_rf = list(beta)
        seen_x = list(Xtr)
        seen_y = list(y)
        k = 0
        flags_on: List[bool] = []
        flags_rf: List[bool] = []
        since_refit = 0
        for i, r in enumerate(test):
            while k < i and test[k]["ts"] + reach <= r["ts"]:
                yk = 1.0 if net(test[k]) > 0 else 0.0
                beta_on = online_update_beta(beta_on, Xte[k], yk)
                seen_x.append(Xte[k])
                seen_y.append(yk)
                since_refit += 1
                k += 1
            if since_refit >= refit_every and 0 < sum(seen_y) < len(seen_y):
                beta_rf = _train_logistic(seen_x, seen_y, [1.0] * len(seen_x), max_iter=800)
                since_refit = 0
            p_on = _sigmoid(sum(b * v for b, v in zip(beta_on, Xte[i])))
            p_rf = _sigmoid(sum(b * v for b, v in zip(beta_rf, Xte[i])))
            flags_on.append(p_on * avg_win + (1.0 - p_on) * avg_loss > 0)
            flags_rf.append(p_rf * avg_win + (1.0 - p_rf) * avg_loss > 0)
        pnl_on = [net(r) if t else 0.0 for r, t in zip(test, flags_on)]
        pnl_rf = [net(r) if t else 0.0 for r, t in zip(test, flags_rf)]

        def _vs(a: List[float], b: List[float]) -> Dict[str, Any]:
            d = [u - v for u, v in zip(a, b)]
            m = sum(d) / len(d)
            se_, _nb = cluster_se(d, stamps)
            lo_ = None if se_ == float("inf") else m - z * se_
            hi_ = None if se_ == float("inf") else m + z * se_
            return {"delta": round(m, 4), "lo": None if lo_ is None else round(lo_, 4),
                    "status": "insufficient" if lo_ is None else "better" if lo_ > 0 else "worse" if (hi_ is not None and hi_ < 0) else "not_distinguishable"}

        out["online"] = {
            "mean_net": {"static": round(mean["model"], 4), "online": round(sum(pnl_on) / len(pnl_on), 4), "refit": round(sum(pnl_rf) / len(pnl_rf), 4)},
            "n_taken": {"static": n_taken, "online": sum(flags_on), "refit": sum(flags_rf)},
            "online_vs_static": _vs(pnl_on, pnl["model"]),
            "refit_vs_static": _vs(pnl_rf, pnl["model"]),
            "online_vs_refit": _vs(pnl_on, pnl_rf),
            "refit_every": refit_every, "n_updates": k,
        }
    except Exception as exc:   # evidence only: never break the audit
        out["online"] = {"error": type(exc).__name__}
    if n_taken < 10:
        out["status"] = "insufficient"
        out["reason"] = "model_takes_too_few"
    elif lo is not None and lo > 0 and mean["model"] > 0:
        out["status"] = "validated"
    else:
        out["status"] = "not_better"
    return out

def market_state_novelty(model: Optional[Dict[str, Any]], votes: Optional[Dict[str, bool]], context: Optional[Dict[str, Any]], z_limit: float = 4.0, max_extreme: int = 2, max_missing_frac: float = 0.34) -> Optional[Dict[str, Any]]:
    """How unfamiliar is this live input compared with what the model was
    trained on? Epistemic (model-ignorance) signal, separate from market noise.

    Looks only at the numeric context columns the scaler knows: counts those
    further than z_limit training standard deviations from the training mean,
    and those missing at decision time. Boolean values are skipped (their
    training spread is tiny, so a z-score on them would flag ordinary values).
    Returns None (never raises) when there is no valid model or nothing to test."""
    if not model or not model.get("valid"):
        return None
    feat_names = model.get("feature_names") or []
    scaler = model.get("scaler") or {}
    mean, std = scaler.get("mean") or [], scaler.get("std") or []
    ctx = context or {}
    n_testable = 0
    n_missing = 0
    n_extreme = 0
    worst_name: Optional[str] = None
    worst_z = 0.0
    for k, fname in enumerate(feat_names):
        if not fname.startswith("ctx:"):
            continue
        j = k + 1
        if j >= len(mean) or j >= len(std):
            continue
        val = ctx.get(fname[4:])
        if isinstance(val, bool):
            continue
        n_testable += 1
        if not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            n_missing += 1
            continue
        z = abs((float(val) - mean[j]) / (std[j] if std[j] > 1e-12 else 1.0))
        if z > z_limit:
            n_extreme += 1
        if z > worst_z:
            worst_z, worst_name = z, fname[4:]
    if n_testable == 0:
        return None
    missing_frac = n_missing / n_testable
    return {
        "n_testable": n_testable,
        "n_missing": n_missing,
        "missing_frac": round(missing_frac, 3),
        "n_extreme": n_extreme,
        "max_abs_z": round(worst_z, 2),
        "worst_feature": worst_name,
        "novel": bool(n_extreme >= max_extreme or missing_frac > max_missing_frac),
    }

def _tie_safe_chunks(ordered: Sequence[Any], key: Callable[[Any], float], n_bins: int) -> List[List[Any]]:
    """Split an ASCENDING list into at most ``n_bins`` contiguous chunks without
    ever separating items that share the same ``key``.

    Each chunk starts at the equal-frequency cut point and is then extended
    forward over any run of identical keys, so a tied value always lands whole
    in one chunk. Ties can therefore make the chunks uneven (or fewer than
    ``n_bins``); an all-identical input yields exactly one chunk.
    """
    n = len(ordered)
    if n == 0:
        return []
    chunk_size = math.ceil(n / max(1, int(n_bins)))
    chunks: List[List[Any]] = []
    start = 0
    while start < n:
        end = min(start + chunk_size, n)
        while end < n and key(ordered[end]) == key(ordered[end - 1]):
            end += 1
        chunks.append(list(ordered[start:end]))
        start = end
    return chunks

def _tie_safe_boundaries(chunks: Sequence[Sequence[Any]], key: Callable[[Any], float], lo_edge: float, hi_edge: float, ndigits: int) -> List[float]:
    """Bucket edges for ``_tie_safe_chunks`` output: ``len(chunks) + 1`` values,
    first ``lo_edge``, last ``hi_edge``.

    Each inner edge sits between one chunk's max key and the next chunk's min
    key. Lookups use ``lo <= x < hi``, so an edge must satisfy
    ``prev_max < edge <= next_min``: the lower chunk's largest value stays in
    the lower bucket and the upper chunk's smallest in the upper one. The
    midpoint is rounded to ``ndigits`` for readability only when rounding keeps
    that property; otherwise the exact midpoint, then ``next_min`` itself, is
    used, so rounding can never push a stored edge across real data (which
    would make part of a bucket unreachable).
    """
    edges: List[float] = [float(lo_edge)]
    for i in range(len(chunks) - 1):
        prev_max = float(key(chunks[i][-1]))
        next_min = float(key(chunks[i + 1][0]))
        mid = (prev_max + next_min) / 2.0
        edge = round(mid, ndigits)
        if not (prev_max < edge <= next_min):
            edge = mid
            if not (prev_max < edge <= next_min):
                edge = next_min
        edges.append(edge)
    edges.append(float(hi_edge))
    return edges

CALIBRATION_SCHEMA_VERSION = 2
CAL_POP_LIVE = "live"
CAL_POP_SHADOW = "shadow"
CAL_POP_MIXED = "MIXED_RESEARCH_ONLY"

def build_calibration_curves(rows: List[Row], bucket_pct: float = 5.0, min_sample: int = 15, shadow_rows: Optional[List[Row]] = None, population: Optional[str] = None) -> Dict[str, Any]:
    """Per-alert-key calibration: bucketed confluence % → observed win rate.

    The result is stamped with a ``population`` label. ``shadow_rows`` is kept
    only for backward compatibility: passing it merges the two populations, so
    the result is labelled MIXED_RESEARCH_ONLY and the live gate refuses it
    (see ``extract_live_gate_curves``). Production code builds the separate
    populations with ``build_calibration_populations`` instead.
    A raw confluence score is a weighted vote total, not a probability.
    This maps what the score DISPLAYS (conf_pct, treated as the implied
    probability claim /100) to what actually HAPPENED, per alert key, so
    the live gate can filter on calibrated probability instead of face
    value. ECE = standard expected calibration error over buckets.

    Buckets are equal-FREQUENCY (quantile), not equal-width: alert
    dispatch already gates on a confluence floor, so conf_pct is
    right-truncated/skewed rather than uniform across 0-100%, and fixed
    bucket_pct-wide bins leave most of them sparse or empty right where
    the gate threshold lives. bucket_pct still sets the target bin count
    (100/bucket_pct, capped by how many min_sample-sized groups the data
    actually supports), so existing CALIBRATION_BUCKET_PCT config values
    keep behaving the same way in spirit.
    """
    by_ak: Dict[str, List[Row]] = defaultdict(list)
    for r in rows:
        by_ak[r["alert_key"]].append(r)

    # Legacy merge path (population becomes MIXED): never the live gate's input.
    if shadow_rows:
        for r in filter_shadow_rows_for_calibration(shadow_rows):
            by_ak[r["alert_key"]].append(r)
        population = population or CAL_POP_MIXED

    target_bins = max(1, round(100.0 / bucket_pct)) if bucket_pct > 0 else 20

    curves: Dict[str, Any] = {}
    for ak, ak_rows in by_ak.items():
        if len(ak_rows) < min_sample:
            continue
        ordered = sorted(ak_rows, key=lambda r: r["conf_pct"])
        n_bins = max(1, min(target_bins, len(ordered) // min_sample))

        # Never split rows that share the same conf_pct across two buckets:
        # conf_pct is a ratio of a few discrete weights, so ties are common
        # (esp. piled up at the confluence floor). A split leaves zero-width
        # buckets and makes live lookups see only part of the tied rows.
        chunks = _tie_safe_chunks(ordered, lambda r: r["conf_pct"], n_bins)

        # Contiguous 0-100 coverage: each boundary sits between one chunk's
        # max conf_pct and the next chunk's min, so a live conf_pct anywhere
        # in 0-100 lands in exactly one bucket (no gaps for
        # calibration_gate_decision's range lookup to fall through).
        boundaries = _tie_safe_boundaries(chunks, lambda r: r["conf_pct"], 0.0, 100.0, 2)

        out = []
        for idx, chunk in enumerate(chunks):
            n = len(chunk)
            wins = sum(r["win"] for r in chunk)
            wr = wins / n
            lo, hi, _ = wilson_ci(wins, n)
            pred = statistics.mean(r["conf_pct"] for r in chunk) / 100.0
            out.append({
                "lo": boundaries[idx], "hi": boundaries[idx + 1],
                "predicted": round(pred, 4), "observed": round(wr, 4),
                "n": n, "trusted": n >= min_sample,
                "wilson_lo": round(lo, 4), "wilson_hi": round(hi, 4),
            })
        total = len(ak_rows)
        ece = sum(
            (bk["n"] / total) * abs(bk["observed"] - bk["predicted"])
            for bk in out
        )
        curves[ak] = {
            "buckets": out,
            "ece": round(ece, 4),
            "n": total,
        }
    ece_values = [c["ece"] for c in curves.values()]

    return {
        "curves": curves,
        "ece_mean": round(statistics.fmean(ece_values), 4) if ece_values else None,
        "ece_mean_label": "mean_per_alert_ece",
        "built_at": int(time.time()),
        "population": population or "unlabelled",
    }

def filter_shadow_rows_for_calibration(rows: Optional[Sequence[Row]]) -> List[Row]:
    """Shadow rows eligible for any calibration curve. Rows the calibration gate
    itself rejected are dropped: they would grade the gate by its own choice."""
    out: List[Row] = []
    for r in rows or []:
        rejection = r.get("rejection_reason") or (r.get("context") or {}).get("rejection_reason", "")
        if rejection == "calibration_gate":
            continue
        out.append(r)
    return out

def build_calibration_populations(live_rows: List[Row], shadow_rows: Optional[List[Row]] = None, bucket_pct: float = 5.0, min_sample: int = 15, include_mixed: bool = True) -> Dict[str, Any]:
    """Calibration payload with the populations kept apart.

    Top level (``curves`` / ``ece_mean`` / ``population == "live"``) is built
    from recorded/delivered outcomes ONLY and is the only thing the live gate
    may read. ``shadow`` holds counterfactual outcomes with their own buckets,
    Wilson intervals, sample counts and ECE. ``mixed`` (optional) pools both for
    research comparison and is labelled MIXED_RESEARCH_ONLY.
    """
    shadow_clean = filter_shadow_rows_for_calibration(shadow_rows)
    live = build_calibration_curves(live_rows, bucket_pct=bucket_pct, min_sample=min_sample, population=CAL_POP_LIVE)
    shadow = build_calibration_curves(shadow_clean, bucket_pct=bucket_pct, min_sample=min_sample, population=CAL_POP_SHADOW)
    payload: Dict[str, Any] = {
        "schema_version": CALIBRATION_SCHEMA_VERSION,
        "population": CAL_POP_LIVE,
        "curves": live["curves"],
        "ece_mean": live["ece_mean"],
        "ece_mean_label": live["ece_mean_label"],
        "built_at": live["built_at"],
        "n_rows": {"live": len(live_rows), "shadow": len(shadow_clean)},
        "shadow": {
            "population": CAL_POP_SHADOW,
            "label": "SHADOW counterfactual outcomes: research only, never used by a gate",
            "curves": shadow["curves"], "ece_mean": shadow["ece_mean"],
            "ece_mean_label": shadow["ece_mean_label"], "built_at": shadow["built_at"],
        },
    }
    if include_mixed:
        mixed = build_calibration_curves(
            list(live_rows) + shadow_clean, bucket_pct=bucket_pct,
            min_sample=min_sample, population=CAL_POP_MIXED,
        )
        payload["mixed"] = {
            "population": CAL_POP_MIXED,
            "label": "MIXED live + shadow: research comparison only, never a production calibration",
            "curves": mixed["curves"], "ece_mean": mixed["ece_mean"],
            "ece_mean_label": mixed["ece_mean_label"], "built_at": mixed["built_at"],
        }
    return payload

def extract_live_gate_curves(payload: Optional[Dict[str, Any]]) -> Tuple[Dict[str, Any], str]:
    """(curves, status) the live calibration gate may use from a stored payload.

    The ONLY sanctioned way for a gate to obtain curves. Returns ``({}, why)``
    unless the payload is schema >= 2 AND explicitly labelled as the live
    population, so legacy (live+shadow merged), shadow-only, mixed and
    unlabelled payloads all fail open instead of acting as a production
    probability. An empty dict means "no curve": the gate then lets the alert
    through; a missing curve is never read as evidence.
    """
    if not payload or not isinstance(payload, dict):
        return {}, "no_payload"
    if int(payload.get("schema_version") or 1) < CALIBRATION_SCHEMA_VERSION:
        return {}, "legacy_payload_unlabelled"
    if payload.get("population") != CAL_POP_LIVE:
        return {}, f"population_not_live:{payload.get('population')}"
    curves = payload.get("curves")
    if not isinstance(curves, dict) or not curves:
        return {}, str(payload.get("status") or "no_curves")
    return curves, "ok"

def migrate_legacy_calibration_payload(old: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Schema-1 payload (curves built from live + shadow merged) → schema 2.

    The old curves cannot be split back into populations, so they are NOT kept
    as live curves. The migrated payload has empty live curves, an explicit
    MIGRATION_REBUILD_REQUIRED status, ``built_at = 0`` (so the age check
    forces a rebuild from the outcome rows, which are untouched), the old stream
    cursors (so no entry is skipped or re-read before that rebuild) and a
    summary of what was replaced for the audit trail.
    """
    old = old or {}
    old_curves = old.get("curves") or {}
    return {
        "schema_version": CALIBRATION_SCHEMA_VERSION,
        "population": CAL_POP_LIVE,
        "curves": {},
        "ece_mean": None,
        "ece_mean_label": "mean_per_alert_ece",
        "built_at": 0,
        "status": "MIGRATION_REBUILD_REQUIRED",
        "stream_cursors": dict(old.get("stream_cursors") or {}),
        "migrated_from": {
            "schema_version": int(old.get("schema_version") or 1),
            "population": "legacy_live_plus_shadow_merged",
            "n_alert_keys": len(old_curves),
            "ece_mean": old.get("ece_mean"),
            "built_at": old.get("built_at"),
        },
    }

def fold_outcomes_into_calibration(calib: Dict[str, Any], rows: List[Row], min_sample: int = 15) -> int:
    """Online update: fold newly resolved rows into EXISTING curve buckets.

    Mutates ``calib`` in place and returns how many rows were folded. Bucket
    boundaries are not moved (re-quantiling needs the full rebuild); only
    n / wins / observed / predicted / Wilson CI / ECE change, so all history
    already in the curve is kept. ``built_at`` is left untouched so the
    age-based full rebuild still fires on schedule.
    """
    curves = calib.get("curves") or {}
    folded = 0
    touched: Set[str] = set()
    for r in rows:
        curve = curves.get(r.get("alert_key"))
        if not curve:
            continue
        buckets = curve.get("buckets") or []
        if not buckets or r.get("conf_pct") is None:
            continue
        conf = float(r["conf_pct"])
        last_idx = len(buckets) - 1
        chosen = None
        for idx, bk in enumerate(buckets):
            if bk["lo"] <= conf < bk["hi"] or (idx == last_idx and conf == bk["hi"]):
                chosen = bk
                break
        if chosen is None:
            continue
        n = int(chosen["n"])
        wins = int(chosen["wins"]) if "wins" in chosen else int(round(chosen["observed"] * n))
        new_n = n + 1
        new_wins = wins + (1 if r.get("win") else 0)
        chosen["predicted"] = round((chosen["predicted"] * n + conf / 100.0) / new_n, 4)
        chosen["n"] = new_n
        chosen["wins"] = new_wins
        chosen["observed"] = round(new_wins / new_n, 4)
        lo, hi, _ = wilson_ci(new_wins, new_n)
        chosen["wilson_lo"] = round(lo, 4)
        chosen["wilson_hi"] = round(hi, 4)
        chosen["trusted"] = new_n >= min_sample
        curve["n"] = int(curve.get("n") or 0) + 1
        touched.add(r["alert_key"])
        folded += 1

    for ak in touched:
        curve = curves[ak]
        total = sum(bk["n"] for bk in curve["buckets"])
        if total > 0:
            curve["ece"] = round(
                sum((bk["n"] / total) * abs(bk["observed"] - bk["predicted"])
                    for bk in curve["buckets"]),
                4,
            )
    if touched:
        ece_values = [c["ece"] for c in curves.values() if c.get("ece") is not None]
        calib["ece_mean"] = round(statistics.fmean(ece_values), 4) if ece_values else None
    return folded

def fold_outcomes_into_calibration_populations(calib: Dict[str, Any], live_rows: Sequence[Row], shadow_rows: Sequence[Row], min_sample: int = 15) -> Dict[str, int]:
    """Population-aware online fold. Recorded outcomes go to the live curves (and
    the MIXED research copy); shadow outcomes go to the shadow curves (and the
    MIXED copy) and NEVER to the live curves. Returns rows folded per population."""
    shadow_ok = filter_shadow_rows_for_calibration(shadow_rows)
    counts = {"live": 0, "shadow": 0, "mixed": 0}
    if live_rows:
        counts["live"] = fold_outcomes_into_calibration(calib, list(live_rows), min_sample=min_sample)
    shadow_pop = calib.get("shadow")
    if shadow_ok and isinstance(shadow_pop, dict):
        counts["shadow"] = fold_outcomes_into_calibration(shadow_pop, shadow_ok, min_sample=min_sample)
    mixed_pop = calib.get("mixed")
    if isinstance(mixed_pop, dict):
        counts["mixed"] = fold_outcomes_into_calibration(mixed_pop, list(live_rows) + shadow_ok, min_sample=min_sample)
    return counts

# ── Stream retention, cursor-gap detection, duplicate-safe folding, ledger reconciliation ──
# The outcome archive/ledger is authoritative. The capped Redis streams are only an
# incremental transport: everything below exists so that a trimmed stream is reported
# loudly (and repaired from the ledger) instead of being folded as if it were complete.

GAP_NONE = "none"
GAP_CONFIRMED = "confirmed"          # Redis says entries after the cursor were trimmed
GAP_POSSIBLE = "possible"            # cursor entry trimmed; this server can't prove how many were lost
GAP_CURSOR_AHEAD = "cursor_ahead"    # cursor is newer than the stream's last entry (stream recreated/flushed)

def stream_id_tuple(stream_id: Any) -> Tuple[int, int]:
    """'1700000000000-3' -> (1700000000000, 3). Malformed IDs sort as (0, 0)."""
    try:
        ms, _, seq = str(stream_id).partition("-")
        return int(ms), int(seq or 0)
    except (TypeError, ValueError):
        return 0, 0

def _id_before(t: Tuple[int, int]) -> Tuple[int, int]:
    """Largest stream ID tuple strictly smaller than ``t``."""
    ms, seq = t
    if seq > 0:
        return (ms, seq - 1)
    return (ms - 1, 2 ** 64 - 1) if ms > 0 else (0, 0)

def classify_stream_gap(cursor: Optional[str], first_id: Optional[str], last_id: Optional[str],
                        max_deleted_id: Optional[str] = None, length: Optional[int] = None,
                        maxlen: Optional[int] = None) -> Dict[str, Any]:
    """Has the stream lost entries the fold never read?

    ``cursor`` is the ID of the last entry already folded ("0-0" = stream was
    empty when stamped). ``first_id`` / ``last_id`` are the oldest / newest
    retained entries (None when empty). ``max_deleted_id`` is the stream's
    ``max-deleted-entry-id`` from XINFO STREAM (None when the server doesn't
    report it, e.g. Redis < 7). ``length`` / ``maxlen`` (optional) are the current
    stream length and the configured approximate MAXLEN.

    The result carries ``status`` (``none`` / ``confirmed`` / ``possible`` /
    ``cursor_ahead``) and, whenever the status is not ``none``, a ``reason``.
    "possible" means UNCERTAIN, never "complete": the caller must treat it like a loss.

    * With ``max_deleted_id``: any deleted ID above the cursor is a confirmed loss
      (nothing here XDELs; deletion is MAXLEN trimming). If the cursor's own entry is
      absent although the server reports no deletion that reached it, the stream was
      recreated/flushed under us -> "possible" (the metadata describes the new stream).
    * Without it: a cursor entry that is gone (oldest retained is newer) -> "possible";
      a "0-0" cursor (stamped on an empty stream) cannot be proven complete unless the
      stream is known never to have been trimmed (length below MAXLEN) -> "possible"
      otherwise; a stream that is now empty although the cursor is past 0-0 -> "possible".
    * A cursor set to the ID just before the oldest retained entry (how a re-read of the
      retained entries is arranged) is not a gap.
    """
    cur = stream_id_tuple(cursor)
    out: Dict[str, Any] = {"status": GAP_NONE, "reason": None, "cursor": cursor, "oldest_retained_id": first_id,
                           "newest_id": last_id, "max_deleted_id": max_deleted_id, "lost_up_to_id": None}

    def _flag(status: str, reason: str) -> Dict[str, Any]:
        out["status"], out["reason"] = status, reason
        return out

    first_t = stream_id_tuple(first_id) if first_id is not None else None
    if last_id is not None and cur > stream_id_tuple(last_id):
        return _flag(GAP_CURSOR_AHEAD, "cursor_ahead_of_newest_entry_stream_flushed_or_recreated")
    if max_deleted_id is not None:
        md = stream_id_tuple(max_deleted_id)
        if md > cur:
            out["lost_up_to_id"] = max_deleted_id
            return _flag(GAP_CONFIRMED, "entries_trimmed_past_cursor")
        if first_t is not None and md < cur < _id_before(first_t):
            out["lost_up_to_id"] = first_id
            return _flag(GAP_POSSIBLE, "cursor_entry_absent_but_no_deletion_reached_it_stream_recreated")
        return out
    if first_t is None:
        if cur != (0, 0):
            return _flag(GAP_POSSIBLE, "stream_empty_after_cursor_no_deletion_metadata")
        return out
    if cur == (0, 0):
        if length is not None and maxlen is not None and int(length) < int(maxlen):
            return out                                  # never reached MAXLEN, so never trimmed
        out["lost_up_to_id"] = first_id
        return _flag(GAP_POSSIBLE, "empty_cursor_stream_may_have_been_trimmed_no_deletion_metadata")
    if cur < _id_before(first_t):
        out["lost_up_to_id"] = first_id
        return _flag(GAP_POSSIBLE, "cursor_entry_trimmed_no_deletion_metadata")
    return out

def calibration_event_key(row: Row, kind: str) -> Optional[str]:
    """Short stable identity of one resolved outcome (population + pair + alert
    key + entry time), or None when the row can't be identified. A later "final"
    row for the same trade shares the key, so it is never counted twice."""
    pair, ak, ets = row.get("pair"), row.get("alert_key"), row.get("entry_ts")
    if not pair or not ak or ets is None or ets in ("", 0):
        return None
    raw = f"{kind}|{pair}|{ak}|{int(float(ets))}".encode()
    return hashlib.blake2b(raw, digest_size=6).hexdigest()

def seed_fold_keys(rows: Sequence[Row], kind: str, window: int) -> List[str]:
    """Event keys of the ``window`` most recent rows of a (re)build. These are the
    rows that could be read again from a stream after the build, so the online
    fold must recognise and skip them."""
    keyed: List[Tuple[int, str]] = []
    for r in rows:
        k = calibration_event_key(r, kind)
        if k:
            keyed.append((int(float(r.get("entry_ts") or 0)), k))
    keyed.sort(key=lambda t: t[0])
    seen: Set[str] = set()
    out: List[str] = []
    for _, k in keyed[-max(0, int(window)) * 2:]:      # tolerate duplicate keys, then trim
        if k not in seen:
            seen.add(k)
            out.append(k)
    return out[-max(0, int(window)):]

def dedupe_rows_for_fold(rows: Sequence[Row], kind: str, seen_keys: Sequence[str], window: int) -> Tuple[List[Row], int, List[str]]:
    """(fresh_rows, n_skipped, updated_seen_keys) for one stream's batch. Rows whose
    event key is already in ``seen_keys`` (already in the build, or folded earlier)
    are skipped; unidentifiable rows are kept. The returned key list is trimmed to
    ``window`` newest entries."""
    seen: Set[str] = set(seen_keys)
    ordered = list(seen_keys)
    fresh: List[Row] = []
    skipped = 0
    for r in rows:
        k = calibration_event_key(r, kind)
        if k is not None:
            if k in seen:
                skipped += 1
                continue
            seen.add(k)
            ordered.append(k)
        fresh.append(r)
    return fresh, skipped, ordered[-max(0, int(window)):] if window else []

def reconcile_calibration_with_ledger(curves: Dict[str, Any], ledger_rows: Sequence[Row], min_sample: int = 15, tolerance_rows: int = 0) -> Dict[str, Any]:
    """Compare per-alert-key sample counts in stored (online-folded) curves with the
    authoritative ledger. ``curve_n - ledger_n`` < 0 means outcomes the ledger holds
    never reached the curve (loss, e.g. a trimmed stream); > 0 means more rows in the
    curve than the ledger has (a duplicate fold, or the ledger lagging the stream).
    Keys with fewer than ``min_sample`` ledger rows legitimately have no curve."""
    ledger_n: Dict[str, int] = defaultdict(int)
    for r in ledger_rows:
        ledger_n[r["alert_key"]] += 1
    mismatches: Dict[str, Dict[str, int]] = {}
    lost = excess = missing_curves = 0
    for ak in set(ledger_n) | set(curves):
        want = ledger_n.get(ak, 0)
        have = int((curves.get(ak) or {}).get("n") or 0)
        if ak not in curves and want < min_sample:
            continue
        if ak not in curves:
            missing_curves += 1
        diff = have - want
        if abs(diff) > tolerance_rows:
            mismatches[ak] = {"ledger": want, "curve": have, "diff": diff}
            if diff < 0:
                lost += -diff
            else:
                excess += diff
    if lost:
        status = "LOSS_SUSPECTED"
    elif excess:
        status = "EXCESS_SUSPECTED"
    else:
        status = "RECONCILED"
    worst = sorted(mismatches.items(), key=lambda kv: -abs(kv[1]["diff"]))[:20]
    return {"status": status, "ledger_rows": sum(ledger_n.values()),
            "curve_rows": sum(int(c.get("n") or 0) for c in curves.values()),
            "rows_missing_from_curves": lost, "rows_in_excess_of_ledger": excess,
            "keys_without_curve": missing_curves, "n_mismatched_keys": len(mismatches),
            "mismatches": dict(worst)}

def build_ml_calibration_curve(predictions: List[float], labels: List[bool], n_bins: int = 10, min_sample: int = 15) -> Dict[str, Any]:
    """Calibration curve on model output: bins on raw P(profit), not conf_pct.

    predictions: OOS holdout p_win values in [0, 1]
    labels: corresponding resolved win/loss (True/False)
    Returns same shape as one curve from build_calibration_curves so
    calibration_gate_decision / ECE math can be reused.
    """
    if len(predictions) != len(labels) or len(predictions) < min_sample:
        return {"buckets": [], "ece": None, "n": len(predictions)}

    # Non-finite predictions have no defined rank (NaN breaks sorting and tie
    # detection) and no bucket, so they are dropped before the sample-size test.
    pairs = []
    for p, y in zip(predictions, labels):
        try:
            pf = float(p)
        except (TypeError, ValueError):
            continue
        if math.isfinite(pf):
            pairs.append((pf, y))
    if len(pairs) < min_sample:
        return {"buckets": [], "ece": None, "n": len(pairs), "n_dropped_nonfinite": len(predictions) - len(pairs)}
    pairs.sort(key=lambda t: t[0])
    n = len(pairs)
    n_bins = max(1, min(n_bins, n // min_sample))

    # Identical predictions must stay in one bucket (same tie-expansion as
    # build_calibration_curves). Plain slicing split a tied value across two
    # chunks, leaving a zero-width bucket and a lookup that only saw part of it.
    chunks = _tie_safe_chunks(pairs, lambda t: t[0], n_bins)
    boundaries = _tie_safe_boundaries(chunks, lambda t: t[0], 0.0, 1.0, 4)
    out = []
    for idx, chunk in enumerate(chunks):
        n_c = len(chunk)
        wins = sum(1 for _, y in chunk if y)
        wr = wins / n_c
        lo, hi, _ = wilson_ci(wins, n_c)
        pred = statistics.mean(p for p, _ in chunk)
        out.append({
            "lo": boundaries[idx],
            "hi": boundaries[idx + 1],
            "predicted": round(pred, 4),
            "observed": round(wr, 4),
            "n": n_c,
            "trusted": n_c >= min_sample,
            "wilson_lo": round(lo, 4),
            "wilson_hi": round(hi, 4),
        })
    ece = sum((bk["n"] / n) * abs(bk["observed"] - bk["predicted"]) for bk in out)
    return {
        "buckets": out,
        "ece": round(ece, 4),
        "n": n,
        "built_at": int(time.time()),
    }

def calibration_gate_decision(curve: Dict[str, Any], conf_pct: float, target_wr: float, min_sample: int = 15, slack: float = 0.05) -> Tuple[bool, Optional[float], str]:
    """(pass, calibrated_wr, reason) for one alert at one conf_pct.

    Blocks only when the trusted bucket is CONFIDENTLY below target
    (observed < target−slack AND wilson_hi < target) — a calibration
    gate must never block on its own uncertainty, only on evidence of
    miscalibration. Fail-open on thin/missing buckets.
    """
    buckets = curve.get("buckets", [])
    if not buckets:
        return True, None, "no_curve"
    chosen = None
    _last_idx = len(buckets) - 1
    for idx, bk in enumerate(buckets):
        if bk["lo"] <= conf_pct < bk["hi"] or (idx == _last_idx and conf_pct == bk["hi"]):
            chosen = bk
            break
    if chosen is None:
        return True, None, "out_of_range_fail_open"
    if not chosen.get("trusted") or chosen["n"] < min_sample:
        return True, chosen["observed"], "thin_bucket_fail_open"

    cal_wr = chosen["observed"]
    if cal_wr < target_wr - slack and chosen["wilson_hi"] < target_wr:
        return False, cal_wr, (
            f"calibrated WR {cal_wr:.0%} "
            f"[{chosen['wilson_lo']:.0%}-{chosen['wilson_hi']:.0%}] below "
            f"{target_wr:.0%} target at conf {conf_pct:.0f}%"
        )
    return True, cal_wr, "ok"

def ml_calibration_lookup(curve: Dict[str, Any], p_win: float, min_sample: int = 15) -> Tuple[Optional[float], str]:
    """Return (calibrated_P, reason) for a raw model p_win.
    Returns (None, reason) for thin/untrusted buckets so the caller falls
    back to the RAW model prediction. A calibration layer must never
    replace a raw probability with a bucket's noisy empirical WR on a
    sample too small to trust — same fail-open discipline as
    calibration_gate_decision."""
    buckets = curve.get("buckets", [])
    if not buckets:
        return None, "no_curve"
    chosen = None
    _last_idx = len(buckets) - 1
    for idx, bk in enumerate(buckets):
        if bk["lo"] <= p_win < bk["hi"] or (idx == _last_idx and p_win == bk["hi"]):
            chosen = bk
            break
    if chosen is None:    
        return None, "out_of_range_fail_open"
    if not chosen.get("trusted") or chosen["n"] < min_sample:
        return None, "thin_bucket_fail_open"
    return chosen["observed"], "ok"


# ═══════════════════════════════════════════════════════════════════════
#  Probability recalibration: Platt vs isotonic, evaluated leakage-safe
# ═══════════════════════════════════════════════════════════════════════
# A raw confluence score (conf_pct) is a weighted vote share, NOT a probability.
# These functions learn a mapping score -> P(win) from resolved outcomes and judge
# it ONLY on later, unseen outcomes. Nothing here changes any gate: the result is
# a report, and `auto_enable_probability_gate` is always False.

def _sigmoid_np(z: Any) -> Any:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))

def fit_platt(scores: Sequence[float], labels: Sequence[Any], l2: float = 1e-3, max_iter: int = 60) -> Dict[str, Any]:
    """Platt scaling: P(win) = sigmoid(a * z + b), z = standardised score. Fit by
    damped Newton steps on cross-entropy with Platt's smoothed targets (never
    exactly 0/1) and a tiny ridge on the slope. Degenerate input (one class or a
    constant score) returns a constant at the smoothed base rate."""
    x = np.asarray(scores, dtype=float)
    y = (np.asarray(labels, dtype=float) > 0.5).astype(float)
    n, n_pos = len(x), float(y.sum())
    n_neg = n - n_pos
    if n < 2 or n_pos == 0 or n_neg == 0 or float(np.ptp(x)) < 1e-12:
        base = (n_pos + 1.0) / (n + 2.0)
        return {"kind": "platt", "a": 0.0, "b": float(np.log(base / (1.0 - base))), "mu": 0.0, "sd": 1.0, "degenerate": True, "n": n}
    t = np.where(y > 0.5, (n_pos + 1.0) / (n_pos + 2.0), 1.0 / (n_neg + 2.0))
    mu, sd = float(x.mean()), float(x.std()) or 1.0
    X = np.column_stack([(x - mu) / sd, np.ones(n)])
    ridge = np.diag([l2, 0.0])
    w = np.zeros(2)
    for _ in range(max_iter):
        p = _sigmoid_np(X @ w)
        grad = X.T @ (p - t) + ridge @ w
        hess = (X.T * (p * (1.0 - p) + 1e-9)) @ X + ridge + 1e-9 * np.eye(2)
        step = np.linalg.solve(hess, grad)
        w = w - step
        if float(np.abs(step).max()) < 1e-9:
            break
    return {"kind": "platt", "a": float(w[0]), "b": float(w[1]), "mu": mu, "sd": sd, "degenerate": False, "n": n}

def predict_platt(model: Dict[str, Any], scores: Sequence[float]) -> Any:
    z = (np.asarray(scores, dtype=float) - model["mu"]) / (model["sd"] or 1.0)
    return _sigmoid_np(model["a"] * z + model["b"])

def fit_isotonic(scores: Sequence[float], labels: Sequence[Any]) -> Dict[str, Any]:
    """Isotonic regression (pool-adjacent-violators) of win on score: the best
    non-decreasing step function. Equal scores are pooled first, so a tied score
    always gets one value. Predictions outside the fitted score range clamp to the
    nearest end value."""
    x = np.asarray(scores, dtype=float)
    y = (np.asarray(labels, dtype=float) > 0.5).astype(float)
    if len(x) == 0:
        return {"kind": "isotonic", "x": [], "y": [], "n": 0}
    order = np.argsort(x, kind="mergesort")
    x, y = x[order], y[order]
    ux, start = np.unique(x, return_index=True)
    ends = np.append(start[1:], len(x))
    w = (ends - start).astype(float)
    m = np.array([y[s:e].mean() for s, e in zip(start, ends)])
    # blocks of [sum of w*m, total weight, number of unique scores covered]
    blocks: List[List[float]] = []
    for mi, wi in zip(m, w):
        blocks.append([mi * wi, wi, 1])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
            s2, w2, c2 = blocks.pop()
            blocks[-1][0] += s2
            blocks[-1][1] += w2
            blocks[-1][2] += c2
    fitted: List[float] = []
    for s_, w_, c_ in blocks:
        fitted.extend([s_ / w_] * int(c_))
    return {"kind": "isotonic", "x": [float(v) for v in ux], "y": [float(v) for v in fitted], "n": int(len(x))}

def predict_isotonic(model: Dict[str, Any], scores: Sequence[float]) -> Any:
    if not model["x"]:
        return np.full(len(scores), 0.5)
    return np.interp(np.asarray(scores, dtype=float), model["x"], model["y"])

def fit_recalibrators(scores: Sequence[float], labels: Sequence[Any]) -> Dict[str, Any]:
    """Both recalibrators fitted on the same resolved outcomes (scores are raw
    probabilities-of-sorts in 0..1, i.e. conf_pct / 100)."""
    return {"platt": fit_platt(scores, labels), "isotonic": fit_isotonic(scores, labels),
            "base_rate": float(np.mean(np.asarray(labels, dtype=float) > 0.5)) if len(labels) else None}

def apply_recalibrators(models: Dict[str, Any], raw: float) -> Dict[str, Any]:
    """Calibrated probabilities with the RAW score retained beside them."""
    return {"raw_score": float(raw),
            "platt": round(float(predict_platt(models["platt"], [raw])[0]), 4),
            "isotonic": round(float(predict_isotonic(models["isotonic"], [raw])[0]), 4)}

def _brier_np(p: Any, y: Any) -> float:
    return float(np.mean((np.asarray(p, dtype=float) - np.asarray(y, dtype=float)) ** 2))

def _ece_np(p: Any, y: Any, n_bins: int = 10) -> Optional[float]:
    """Equal-frequency, tie-safe ECE of predicted probabilities p against 0/1 y."""
    pairs = sorted(zip(map(float, p), map(float, y)), key=lambda t: t[0])
    n = len(pairs)
    if n < 2:
        return None
    chunks = _tie_safe_chunks(pairs, lambda t: t[0], max(1, min(n_bins, n // 5 or 1)))
    return float(sum(len(c) / n * abs(sum(v for _, v in c) / len(c) - sum(q for q, _ in c) / len(c)) for c in chunks))

def _block_bootstrap_indices(n: int, block: int, rng: Any) -> Any:
    n_blocks = int(math.ceil(n / block))
    starts = rng.integers(0, max(1, n - block + 1), size=n_blocks)
    return np.concatenate([np.arange(s, s + block) for s in starts])[:n]

def _ci(values: Sequence[float]) -> List[float]:
    return [round(float(np.percentile(values, 2.5)), 5), round(float(np.percentile(values, 97.5)), 5)]

def _resolution_time(row: Row, entry_ts: float, horizon_sec: float) -> float:
    """When the outcome of ``row`` became knowable, for purging the training window.

    1. ``resolved_ts`` (an explicit resolution time) when present and after entry;
    2. else ``closed_candle_ts`` + one candle (the candle that touched target/stop, or the
       horizon end, closes 900 s after its open stamp), never later than the worst case;
    3. else the worst case ``entry_ts + horizon_sec``.
    Each step can only move the purge boundary earlier than the next one, never past
    the worst case, so a real timestamp keeps more training rows without admitting leakage."""
    worst = entry_ts + horizon_sec
    for key, add in (("resolved_ts", 0.0), ("closed_candle_ts", 900.0)):
        v = row.get(key)
        if v is None:
            continue
        try:
            raw = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(raw) and raw > entry_ts:         # a resolution at or before entry is nonsense: ignore it
            t = raw + add
            return min(t, worst) if key == "closed_candle_ts" else t
    return worst


def walk_forward_recalibration_eval(rows: Sequence[Row], n_folds: int = 4, min_train: int = 60, min_test: int = 15,
                                    horizon_sec: Optional[int] = None, embargo_sec: int = 900,
                                    n_boot: int = 200, seed: int = 7, ece_bins: int = 10,
                                    score_scale: float = 100.0, keep_oos: int = 50) -> Dict[str, Any]:
    """Platt vs isotonic vs raw score vs base rate, judged on unseen outcomes only.

    Expanding-window walk-forward on ``entry_ts``. For each test block the models are
    fitted ONLY on earlier rows whose outcome was already known before the block began:
    a training row is kept only if its resolution time (``resolved_ts`` when present,
    else entry_ts + horizon_sec, the worst-case outcome horizon) is earlier than the
    block start minus ``embargo_sec`` (purge: overlapping outcome horizons can't leak).
    Rows sharing an entry_ts (same candle, correlated) are never split across the
    train/test boundary, and the first ``embargo_sec`` of each test block is skipped.
    Test rows are scored by models that never saw them; the pooled out-of-sample
    predictions are compared by Brier score and ECE, with moving-block bootstrap 95%
    intervals (paired for differences). A recalibrator is "preferred" only if its
    Brier is significantly below the raw score's; otherwise the answer is "none".
    The raw score is kept beside every calibrated value.
    """
    if horizon_sec is None:
        horizon_sec = (max(0, int(getattr(cfg, "OUTCOME_FILL_DELAY_CANDLES", 1))) + int(cfg.OUTCOME_LOOKAHEAD_CANDLES) + 1) * 900
    base: Dict[str, Any] = {
        "population": CAL_POP_LIVE, "score_kind": "raw_confluence_score (conf_pct/100, NOT a probability)",
        "auto_enable_probability_gate": False, "horizon_sec": int(horizon_sec), "embargo_sec": int(embargo_sec),
        "methods_compared": ["raw_score", "base_rate", "platt", "isotonic"],
    }
    clean: List[Dict[str, Any]] = []
    for r in rows:
        try:
            _conf_raw = r.get("conf_pct")
            if _conf_raw is None:
                continue
            ts, conf = float(r.get("entry_ts") or 0), float(_conf_raw)
        except (TypeError, ValueError):
            continue
        if ts > 0 and math.isfinite(conf) and r.get("win") is not None:
            res = _resolution_time(r, ts, horizon_sec)
            clean.append({"ts": ts, "res": res, "x": min(1.0, max(0.0, conf / score_scale)), "y": 1.0 if r["win"] else 0.0})
    clean.sort(key=lambda d: d["ts"])
    n = len(clean)
    base["n_rows"] = n
    first_test = max(int(min_train), n // 2)
    if n < first_test + n_folds * min_test:
        return {**base, "status": "INSUFFICIENT_DATA", "n_oos": 0,
                "reason": f"need >= {first_test + n_folds * min_test} resolved rows for {n_folds} folds, have {n}"}
    # block edges by count, then pushed forward so equal timestamps stay together
    edges = [first_test + round(i * (n - first_test) / n_folds) for i in range(n_folds + 1)]
    for i in range(1, len(edges) - 1):
        while edges[i] < n and clean[edges[i]]["ts"] == clean[edges[i] - 1]["ts"]:
            edges[i] += 1
    edges[0] = first_test
    while edges[0] < n and clean[edges[0]]["ts"] == clean[edges[0] - 1]["ts"]:
        edges[0] += 1
    edges[-1] = n
    oos: Dict[str, List[float]] = {k: [] for k in ("x", "y", "platt", "isotonic", "base_rate", "ts", "fold")}
    folds_used, folds_skipped = [], []
    for f in range(n_folds):
        lo, hi = edges[f], edges[f + 1]
        if lo >= hi:
            continue
        t0 = clean[lo]["ts"]
        train = [d for d in clean[:lo] if d["res"] < t0 - embargo_sec]
        test = [d for d in clean[lo:hi] if d["ts"] >= t0 + embargo_sec]
        if len(train) < min_train or len(test) < min_test:
            folds_skipped.append({"fold": f, "train": len(train), "test": len(test)})
            continue
        xs, ys = [d["x"] for d in train], [d["y"] for d in train]
        mdl = fit_recalibrators(xs, ys)
        tx = np.array([d["x"] for d in test])
        oos["x"] += list(tx)
        oos["y"] += [d["y"] for d in test]
        oos["ts"] += [d["ts"] for d in test]
        oos["platt"] += list(predict_platt(mdl["platt"], tx))
        oos["isotonic"] += list(predict_isotonic(mdl["isotonic"], tx))
        oos["base_rate"] += [mdl["base_rate"]] * len(test)
        oos["fold"] += [f] * len(test)
        folds_used.append({"fold": f, "train": len(train), "test": len(test), "test_start_ts": int(t0)})
    m = len(oos["y"])
    base.update(n_folds_requested=n_folds, folds_used=folds_used, folds_skipped=folds_skipped, n_oos=m)
    if not folds_used or m < min_test:
        return {**base, "status": "INSUFFICIENT_DATA", "reason": "no fold had enough purged training rows and unseen test rows"}
    y = np.array(oos["y"])
    preds = {"raw_score": np.array(oos["x"]), "base_rate": np.array(oos["base_rate"]),
             "platt": np.array(oos["platt"]), "isotonic": np.array(oos["isotonic"])}
    rng = np.random.default_rng(seed)
    block = max(5, int(math.sqrt(m)))
    boots = [_block_bootstrap_indices(m, block, rng) for _ in range(int(n_boot))]
    methods: Dict[str, Any] = {}
    for name, p in preds.items():
        bs = [_brier_np(p[ix], y[ix]) for ix in boots]
        es = [e for e in (_ece_np(p[ix], y[ix], ece_bins) for ix in boots) if e is not None]
        _ece_full = _ece_np(p, y, ece_bins)
        methods[name] = {"brier": round(_brier_np(p, y), 5), "brier_ci95": _ci(bs),
                         "ece": None if _ece_full is None else round(_ece_full, 5),
                         "ece_ci95": _ci(es) if es else None}
    sq = {k: (v - y) ** 2 for k, v in preds.items()}

    def _paired(a: str, b: str) -> Dict[str, Any]:       # mean Brier(a) - Brier(b); < 0 means a is better
        d = sq[a] - sq[b]
        ci = _ci([float(d[ix].mean()) for ix in boots])
        return {"brier_diff": round(float(d.mean()), 5), "ci95": ci, "a_significantly_better": ci[1] < 0, "b_significantly_better": ci[0] > 0}

    paired = {f"{a}_vs_raw": _paired(a, "raw_score") for a in ("platt", "isotonic")}
    paired.update({f"{a}_vs_base_rate": _paired(a, "base_rate") for a in ("platt", "isotonic", "raw_score")})
    paired["isotonic_vs_platt"] = _paired("isotonic", "platt")
    fixes_level = [a for a in ("platt", "isotonic") if paired[f"{a}_vs_raw"]["a_significantly_better"]]
    informative = any(paired[f"{a}_vs_base_rate"]["a_significantly_better"] for a in ("platt", "isotonic", "raw_score"))
    # A recalibrator is only "preferred" if it adds information: beats the raw score AND the
    # constant base rate. Beating the raw score alone just means the raw score's level is wrong
    # (a vote share is not a probability); a constant would do as well.
    useful = [a for a in fixes_level if paired[f"{a}_vs_base_rate"]["a_significantly_better"]]
    preferred = min(useful, key=lambda a: methods[a]["brier"]) if useful else "none"
    if preferred != "none":
        recommendation = f"{preferred} recalibration beats both the raw score and the base rate out of sample"
    elif fixes_level:
        recommendation = ("recalibration fixes the raw score's LEVEL (it beats the raw score) but is not better than "
                          "the constant base rate out of sample: the score carries no demonstrated ranking information")
    else:
        recommendation = "no recalibrator is significantly better than the raw score out of sample"
    order = np.argsort(oos["ts"])[-int(keep_oos):] if keep_oos else []
    return {**base, "status": "OK", "methods": methods, "paired": paired, "preferred": preferred,
            "score_is_informative": bool(informative), "beats_raw_score": fixes_level,
            "recommendation": recommendation,
            "uncertainty": f"moving-block bootstrap ({int(n_boot)} resamples, block={block}), 95% interval, n_oos={m}",
            "oos_sample": [{"entry_ts": int(oos["ts"][i]), "raw_score": round(float(oos["x"][i]), 4),
                            "platt": round(float(oos["platt"][i]), 4), "isotonic": round(float(oos["isotonic"][i]), 4),
                            "win": bool(oos["y"][i])} for i in order]}

def build_ece_report(live_rows: Sequence[Row], curves: Dict[str, Any], min_sample: int = 15,
                     ml_curve: Optional[Dict[str, Any]] = None, walk_forward: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Calibration-quality report with each measurement named for what it is.

    * raw_score_discrepancy: how far the confluence score (conf_pct/100, read AS IF it
      were a probability) is from the observed win rate. In-sample, descriptive; the
      score is not a probability, so this is a discrepancy, not a calibration claim.
      Reported per alert key, equal-weight mean of the keys, n-weighted mean, and pooled
      over all live rows, plus the Brier score of the raw score.
    * recalibrated_oos: the walk-forward result (Platt/isotonic, unseen outcomes only).
    * ml_model: the ML classifier's own calibration, kept apart from the score's.
    """
    per_alert = {ak: {"ece": c.get("ece"), "n": int(c.get("n") or 0)} for ak, c in (curves or {}).items() if c.get("ece") is not None}
    eces = [v["ece"] for v in per_alert.values()]
    tot_n = sum(v["n"] for v in per_alert.values())
    pairs = [(min(1.0, max(0.0, float(r["conf_pct"]) / 100.0)), 1.0 if r["win"] else 0.0)
             for r in live_rows if r.get("conf_pct") is not None and r.get("win") is not None]
    pooled = brier = None
    if len(pairs) >= max(2, int(min_sample)):
        p, yv = np.array([a for a, _ in pairs]), np.array([b for _, b in pairs])
        pooled = _ece_np(p, yv, 10)
        brier = _brier_np(p, yv)
    return {
        "population": CAL_POP_LIVE,
        "raw_score_discrepancy": {
            "label": "RAW SCORE vs OBSERVED WIN RATE: in-sample discrepancy, the score is not a probability",
            "per_alert_key": per_alert,
            "equal_weight_mean_per_alert_ece": round(statistics.fmean(eces), 4) if eces else None,
            "n_weighted_mean_per_alert_ece": round(sum(v["ece"] * v["n"] for v in per_alert.values()) / tot_n, 4) if tot_n else None,
            "pooled_ece": None if pooled is None else round(pooled, 4),
            "brier_raw_score": None if brier is None else round(brier, 5),
            "n_rows": len(pairs), "n_alert_keys": len(per_alert),
        },
        "recalibrated_oos": walk_forward if walk_forward is not None else {"status": "NOT_RUN"},
        "ml_model": ({"label": "ML MODEL calibration (separate from the confluence score)", "ece": ml_curve.get("ece"), "n": ml_curve.get("n")}
                     if ml_curve else {"label": "ML MODEL calibration (separate from the confluence score)", "ece": None, "n": 0}),
    }
