#!/usr/bin/env python3
"""archive_reader.py — Read archived JSONL outcomes for Brain reports."""
from __future__ import annotations
import json
import gzip
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
from alert_registry import is_own_book_key, is_stage_research_row, is_superseded_row
from bot_config import cfg
from plan_replay import coerce_path_fields, recost_rows
from outcome_storage import (
    OUTCOME_SCHEMA_VERSION as CURRENT_SCHEMA_VERSION,
    MINIMUM_VIABLE_FIELDS,
)
_log = logging.getLogger("macd_bot")

def _coerce_bool(val, default=None):
    """Parse a possibly-tri-state field that may arrive as a native bool
    (JSONL file archive), a '1'/'0' string (Redis stream convention),
    or a 1/0 int.

    NOTE: str(True) == 'True' != '1', so the old str(x) == '1' checks
    silently read every native-bool archive field as False.
    """
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return val != 0
    s = str(val).strip().lower()
    if s in ("1", "true", "yes", "y"):
        return True
    if s in ("0", "false", "no", "n"):
        return False
    return default

def _outcome_rank(raw: dict) -> int:
    """How final an archived row is. When one trade has several rows (closed
    early, later finished), the highest rank is the one kept."""
    if _coerce_bool(raw.get("path_complete"), default=True):
        return 2
    return 1 if _coerce_bool(raw.get("final"), default=False) else 0

def _parse_jsonl_row(raw: dict, *, drop_stale_schema: bool = True, include_elliott: bool = False) -> Optional[dict]:
    """Convert archived JSONL row → Brain _parse_rows format.
    Filters out two classes of row that would silently corrupt
    downstream statistics:

      1. Signal-only rows — records written by alerts.py at alert-
         dispatch time that carry no `win` field. These describe that
         a signal fired, not how it resolved. If allowed through,
         `_coerce_bool(raw.get("win"), default=False)` reads them as
         losses and inflates every loss-based metric (WR, MAE rate,
         CUSUM s_neg, disable-alert verdicts).

      2. Stale-schema rows — records written before the current
         OUTCOME_SCHEMA_VERSION. On these, `mfe_win`, `mae_loss`,
         `tp_first`, `bonus_win`, `rr_achieved`, and `win_weight` are
         absent. The reader's .get(..., None) defaults turn that
         absence into a false negative for every metric that counts
         `is True`, so a mixed-vintage window reports MFE WR of 1%
         when the true rate is 40%+, and drives McNemar's discordant
         b-cell from missing-field rows rather than genuine
         close-vs-MFE disagreements.

    drop_stale_schema defaults True. Set False only for archaeology
    scripts reading a fully historical window — never for a live brain
    report.
    """
    try:
        # ── Class 1: reject signal-only rows ──
        # `win` can legitimately be False on a resolved row, so we test
        # for *presence*, not truthiness. Presence of `win` is the
        # canonical marker of "this row describes an outcome."
        if "win" not in raw:
            return None
        # Elliott Wave rows are archived for their own report, but their 0-100 score is
        # not a confluence score: keep them out of every legacy Brain / threshold analysis.
        if not include_elliott and is_own_book_key(str(raw.get("alert_key") or "")):
            return None
        # ── Class 2: migrate rows written under an older schema ──
        # Missing schema_version means pre-versioning (implicit v1).
        row_schema = int(raw.get("schema_version", 1))
        is_migrated = False
        if drop_stale_schema and row_schema != CURRENT_SCHEMA_VERSION:
            # ── Migration viability check ──
            # A stale row is migratable ONLY if it carries the minimum
            # viable fields. Without win + pct_move + score + total,
            # it cannot contribute to ANY Brain analysis.
            missing_viable = MINIMUM_VIABLE_FIELDS - set(raw.keys())
            if missing_viable:
                # Genuinely unusable — discard.
                return None
            # Migratable: proceed with None-fill for missing enrichment fields.
            is_migrated = True
        entry_ts = int(raw.get("entry_ts", 0))
        if entry_ts <= 0:
            return None
        if is_superseded_row(str(raw.get("alert_key") or ""), entry_ts):
            return None
        score = float(raw.get("score", 0))
        total = float(raw.get("total", 0))
        if total <= 0:
            return None
        # Rows of the old separate retest stage carry a placeholder score (0.0 of 3.0), not a confluence score.
        if is_stage_research_row(str(raw.get("alert_key") or ""), score, total):
            return None
        votes = raw.get("votes")
        if isinstance(votes, str):
            try:
                votes = json.loads(votes)
            except Exception:
                votes = None

        context = raw.get("context")
        if isinstance(context, str):
            try:
                context = json.loads(context)
            except Exception:
                context = None
        mae = raw.get("mae")
        mfe = raw.get("mfe")
        try:
            mae = float(mae) if mae is not None and mae != "" else None
        except Exception:
            mae = None
        try:
            mfe = float(mfe) if mfe is not None and mfe != "" else None
        except Exception:
            mfe = None 

        # ── Three-metric fields (robust to bool OR "1"/"0" strings) ──
        base_win = _coerce_bool(raw.get("win"), default=False)
        close_win_val = _coerce_bool(raw.get("close_win"), default=base_win)
        mfe_win_val = _coerce_bool(raw.get("mfe_win"), default=None)
        mae_loss_val = _coerce_bool(raw.get("mae_loss"), default=None)
        tp_first_val = _coerce_bool(raw.get("tp_first"), default=None)

        # ── R:R and Bonus fields (backward compatible with old archives) ──
        bonus_win_val = _coerce_bool(raw.get("bonus_win"), default=False)

        rr_achieved_raw = raw.get("rr_achieved")
        try:
            rr_achieved_val = (
                float(rr_achieved_raw)
                if rr_achieved_raw is not None and rr_achieved_raw != ""
                else 0.0
            )
        except (TypeError, ValueError):
            rr_achieved_val = 0.0

        win_weight_raw = raw.get("win_weight")
        try:
            win_weight_val = (
                float(win_weight_raw)
                if win_weight_raw is not None and win_weight_raw != ""
                else (1.0 if base_win else 0.0)
            )
        except (TypeError, ValueError):
            win_weight_val = 1.0 if base_win else 0.0

        # ── Extract effective gate state to locals for mypy type narrowing ──
        _eff_score = raw.get("effective_score")
        _eff_req = raw.get("effective_required")
        _macro_mult = raw.get("macro_multiplier")
        _cluster_pen = raw.get("cluster_penalty")
        _adx_val = raw.get("adx_val")
        _rejection_reason = raw.get("rejection_reason")

        return {
            "pair": raw.get("pair", "?"),
            "alert_key": raw.get("alert_key", "?"),
            "direction": raw.get("direction", "?"),
            "score": score,
            "total": total,
            "conf_pct": score / total * 100.0,
            "win": base_win,
            "pct_move": float(raw.get("pct_move", 0.0)),
            "entry_ts": entry_ts,
            # Candle at which target/stop was touched (early closes) or the horizon end: the
            # earliest moment the outcome was knowable. Absent on older rows. Used by the
            # walk-forward calibration evaluator to purge by real, not worst-case, resolution time.
            "closed_candle_ts": _opt_ts(raw.get("closed_candle_ts")),
            "session": raw.get("session", "unknown"),
            "mae": mae,
            "mfe": mfe,
            "votes": votes,
            "context": context,
            # ── Three-metric fields ──
            "close_win": close_win_val,
            "mfe_win": mfe_win_val,
            "mae_loss": mae_loss_val,
            "tp_first": tp_first_val,
            # ── R:R and Bonus fields ──
            "bonus_win": bonus_win_val,
            "rr_achieved": rr_achieved_val,
            "win_weight": win_weight_val,
            # ── Backward-compat fields ──
            "outcome_reason": raw.get("outcome_reason") or "legacy",
            # ── Provenance — lets downstream consumers audit vintage ──               
            "net_pnl_pct": (
                float(raw.get("net_pnl_pct", 0.0))
                if raw.get("net_pnl_pct") is not None else None
            ),
            "realized_cost_pct": (
                float(raw.get("realized_cost_pct", 0.0))
                if raw.get("realized_cost_pct") is not None else None
            ),
         
            # ── NEW: effective gate state ──
            "fill_price": _opt_fill_price(raw.get("fill_price")),
            "effective_score": float(_eff_score) if _eff_score is not None else None,
            "effective_required": float(_eff_req) if _eff_req is not None else None,
            "macro_multiplier": float(_macro_mult) if _macro_mult is not None else None,
            "cluster_penalty": float(_cluster_pen) if _cluster_pen is not None else None,
            "gate_passed": _coerce_bool(raw.get("gate_passed"), default=None),
            **coerce_path_fields(raw),
            "adx_val": float(_adx_val) if _adx_val is not None and _adx_val != "" else None,
            "rejection_reason": _rejection_reason,
            # ── Provenance — lets downstream consumers audit vintage ──

            "schema_version": row_schema,
            "migrated": is_migrated,
            # False = closed early at target/stop; the full-path row replaces it later
            "path_complete": _coerce_bool(raw.get("path_complete"), default=True),
            # 2 = full 12-candle row, 1 = finished early (stop / target+bonus), 0 = closed early, still open
            "outcome_rank": _outcome_rank(raw),
        }
    except Exception:
        return None

def _opt_fill_price(v: Any) -> Optional[float]:
    try:
        return float(v) if v not in (None, "") else None
    except (TypeError, ValueError):
        return None

def _opt_ts(v: Any) -> Optional[int]:
    """Positive integer timestamp, or None when missing/unparseable (never raises)."""
    try:
        n = int(float(v))
    except (TypeError, ValueError):
        return None
    return n if n > 0 else None

def load_archived_outcomes(data_dir: str, window_days: int = 30, shadow: bool = False, *, drop_stale_schema: bool = True, return_stats: bool = False, include_elliott: bool = False):
    """Load outcomes from archived JSONL files (newest first).
    Rows are filtered on three axes:
      a) entry_ts within the window,
      b) presence of the `win` field (drops pre-resolution signal rows),
      c) schema_version == CURRENT_SCHEMA_VERSION (drops mixed-vintage
         rows whose three-metric / R:R fields are absent).

    Filters (b) and (c) are essential. Without them, a mixed-vintage
    archive reports MFE WR and clean-win-rate that bear no relation to
    the underlying trade outcomes — the fields are simply missing on
    old rows, and `is True` checks count that missingness as a loss.

    return_stats: when True, returns (rows, stats) where stats carries
    per-cause drop counters. Default False preserves the legacy return
    type so existing callers keep working unchanged.
    """
    label = "shadow" if shadow else "outcomes"
    root = Path(data_dir) / label

    stats: Dict[str, int] = {
        "files_read": 0,
        "lines_total": 0,
        "lines_malformed": 0,
        "dropped_missing_win": 0,
        "dropped_stale_schema": 0,   # retained for log/audit compatibility; no code path drops on age alone
        "dropped_unmigratable": 0,
        "dropped_unparseable": 0,
        "migrated_forward": 0,
        "dropped_before_window": 0,
        "dropped_duplicate_sid": 0,
        "upgraded_early": 0,
        "dropped_elliott": 0,        # Elliott outcome rows: kept for their own report, not a legacy row
        "dropped_stage_rows": 0,     # placeholder-score rows of the old separate retest stage, never a legacy row
        "dropped_superseded": 0,     # SR Channel rows of the old 15m engine
        "kept": 0,
    }
    if not root.exists():
        return ([], stats) if return_stats else []

    cutoff = time.time() - (window_days * 86400)
    rows: List[Dict[str, Any]] = []
    seen_ids: Dict[str, Optional[int]] = {}   # _stream_id -> index in rows (None = not kept)
    # Filenames are YYYY-MM-DD.jsonl (per outcome_storage._today_file).
    # Reverse lexicographic = newest date first, which lets the mtime
    all_files = list(root.glob("*.jsonl")) + list(root.glob("*.jsonl.gz"))
    files = sorted(all_files, key=lambda p: p.name.split(".jsonl")[0], reverse=True)

    # A file is named for the UTC day it was WRITTEN and a row is never written before
    # its entry day, so a file dated before the cutoff's day cannot hold an in-window row.
    # (mtime is useless here: a git checkout stamps every file with the checkout time.)
    cutoff_day = time.strftime("%Y-%m-%d", time.gmtime(cutoff))
    for path in files:
        _day = path.name.split(".jsonl")[0]
        if len(_day) == 10 and _day < cutoff_day:
            break      # newest-first: every remaining file is older still
        stats["files_read"] += 1
        try:
            if path.suffix == ".gz":
                f = gzip.open(path, "rt", encoding="utf-8")
            else:
                f = open(path, "rt", encoding="utf-8")
            with f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    stats["lines_total"] += 1
                    try:
                        raw = json.loads(line)
                    
                    except json.JSONDecodeError:
                        stats["lines_malformed"] += 1
                        continue
                    if not isinstance(raw, dict):      # a valid JSON line that is not a row (e.g. 123, [1])
                        stats["lines_malformed"] += 1
                        continue

                    # Deduplicate by stream ID if present (Redis-exported rows)
                    sid = raw.get("_stream_id")
                    replace_idx: Optional[int] = None
                    if sid:
                        if sid in seen_ids and seen_ids[sid] is not None:
                            # Same trade seen twice. Keep one row: the full-path row
                            # (highest outcome_rank) wins over an earlier, less final row.
                            prev_idx = seen_ids[sid]
                            if (
                                prev_idx is not None
                                and _outcome_rank(raw) > rows[prev_idx].get("outcome_rank", 2)
                            ):
                                replace_idx = prev_idx
                            else:
                                stats["dropped_duplicate_sid"] += 1
                                continue
                        else:
                            seen_ids[sid] = None
                
                    # Time filter
                    try:
                        ts = int(raw.get("entry_ts") or 0)
                    except (TypeError, ValueError):    # null / non-numeric entry_ts: skip the row, not the archive
                        stats["dropped_unparseable"] += 1
                        continue
                    if ts < cutoff:
                        stats["dropped_before_window"] += 1
                        continue
                    if "win" not in raw:
                        stats["dropped_missing_win"] += 1
                        continue
                    migrated = False
         
                    if drop_stale_schema:
                        try:
                            row_schema = int(raw.get("schema_version") or 1)
                        except (TypeError, ValueError):
                            stats["dropped_unparseable"] += 1
                            continue
                        if row_schema != CURRENT_SCHEMA_VERSION:
                            # Check if migratable before counting as dropped
                            missing_viable = MINIMUM_VIABLE_FIELDS - set(raw.keys())
                            if missing_viable:
                                stats["dropped_unmigratable"] += 1
                                continue
                            # Migratable — let _parse_jsonl_row handle it
                            migrated = True

                    parsed = _parse_jsonl_row(raw, drop_stale_schema=drop_stale_schema, include_elliott=include_elliott)
                    if parsed and replace_idx is not None:
                        rows[replace_idx] = parsed          # early row upgraded to full row
                        stats["upgraded_early"] += 1

                    elif parsed:
                        rows.append(parsed)
                        if sid:
                            seen_ids[sid] = len(rows) - 1
                        stats["kept"] += 1
                        if migrated:
                            stats["migrated_forward"] += 1
                    elif not include_elliott and is_own_book_key(str(raw.get("alert_key") or "")):
                        stats["dropped_elliott"] += 1
                    elif is_stage_research_row(str(raw.get("alert_key") or ""), raw.get("score", 0), raw.get("total", 0)):
                        stats["dropped_stage_rows"] += 1
                    elif is_superseded_row(str(raw.get("alert_key") or ""), raw.get("entry_ts", 0)):
                        stats["dropped_superseded"] += 1
                    else:
                        # Passed every filter above but still rejected by the row
                        # parser (bad entry_ts, total<=0, ...). Previously uncounted,
                        # so lines_total did not reconcile with kept + dropped_*.
                        stats["dropped_unparseable"] += 1
        except OSError:
            continue

    dropped_total = (
        stats["dropped_missing_win"]
        + stats["dropped_stale_schema"]
        + stats["dropped_unmigratable"]
        + stats["dropped_unparseable"]
        + stats["dropped_superseded"]
        + stats["dropped_before_window"]
        + stats["dropped_duplicate_sid"]
        + stats["dropped_elliott"]
        + stats["dropped_stage_rows"]
        + stats["lines_malformed"]
    )
    if dropped_total > 0 or stats["migrated_forward"] > 0:
        _log.info(
            f"📚 archive_reader ({label}): kept {stats['kept']} rows | "
            f"migrated_forward={stats['migrated_forward']}, "
            f"dropped signal-only={stats['dropped_missing_win']}, "
            f"unmigratable={stats['dropped_unmigratable']}, "
            f"unparseable={stats['dropped_unparseable']}, "
            f"out-of-window={stats['dropped_before_window']}, "
            f"dup-sid={stats['dropped_duplicate_sid']}, "
            f"malformed={stats['lines_malformed']}"
        )
    if str(getattr(cfg, "OUTCOME_COST_MODEL", "flat")) == "flat":
        recost_rows(rows, (float(cfg.BRAIN_FEE_PCT) + float(cfg.BRAIN_SLIPPAGE_PCT)) * 2 * 100.0)
    if str(getattr(cfg, "OUTCOME_PRIMARY_METRIC", "mfe")) == "net_pnl_pct":
        from threshold_stats import relabel_rows_by_net_pnl
        relabel_rows_by_net_pnl(rows, (float(cfg.BRAIN_FEE_PCT) + float(cfg.BRAIN_SLIPPAGE_PCT)) * 2 * 100.0)
    return (rows, stats) if return_stats else rows