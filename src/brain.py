"""brain.py — Brain core engine (persistence, calibration, trade-quality verdict, kill switch, baseline analytics).

See brain_engine.py for the single public entry point.

Split out of the original module without logic changes; the original
module remains as a facade re-exporting every name."""
from __future__ import annotations
import asyncio
import json
import logging
import math
import time

from collections import defaultdict, Counter
from typing import Any, Dict, List, Optional, Tuple, Sequence
from alerts import escape_markdown_v2
from alert_registry import is_own_book_key, is_stage_research_row
from bot_config import cfg, json_dumps, json_loads, format_ist_time, CONFLUENCE_WEIGHTS
from state import RedisKeyPrefix, RedisStateStore, _rc
from plan_replay import coerce_path_fields, recost_rows
from playbook import KEY_CURRENT as PLAYBOOK_KEY, playbook_lookup
import threshold_engine as engine

# Sentinel: the GET succeeded and the key is genuinely absent (vs. timeout/error -> None).
_BLOB_ABSENT = "__blob_absent__"


def _p_wr_beats_breakeven(wr: float, n_eff: float, breakeven: float) -> float:
    """Chance that a true win rate estimated as `wr` from `n_eff` effective trades is above the
    bracket's break-even win rate (normal approximation). Same meaning as p_ev_positive."""
    wr = min(0.999, max(0.001, wr))
    se = math.sqrt(wr * (1.0 - wr) / max(n_eff, 1.0))
    return 0.5 * math.erfc(-((wr - breakeven) / se) / math.sqrt(2.0))


from threshold_engine import CUSUMDetector, StabilityGate
from brain_audit import get_audit, HealthStatus
import brain_recommend_baseline as _baseline
from brain_helpers import (
    baseline_proof_ok,
    CALIBRATION_CURVES_KEY,
    KILL_SWITCH_KEY,
    pick_family_leaf,
    MARKET_STATE_MODEL_KEY,
    ONLINE_MODEL_STATE_KEY,
    FEATURE_DATASET_KEY,
    ML_CALIBRATION_KEY,
    QUALITY_INPUTS_KEY,
    EVIDENCE_CARDS_KEY,
    evidence_card_lookup,
    _OVERRIDE_COOLDOWN_PREFIX,
    _hget_int,
    _resolve_config_path,
    _to_opt_float,
)
class BrainCore:
    """Brain core — the persistence + verdict half of the engine.

    Responsibilities (all stay here, none are duplicated elsewhere):
      * calibration / market-state / quality-input persistence and loading
      * get_trade_quality()  — the live verdict path
      * kill switch, outcome-stream reading, row parsing, CUSUM drift
      * baseline recommendations (delegates to brain_recommend_baseline)
      * the legacy report path (_generate_and_send)

    Orchestration (prescriptive plans, apply/rollback, the Brain report) lives
    in brain_enhanced.BrainEngineV2, which extends this class. Callers should
    not pick between the two: use brain_engine.BrainEngine. The names
    BrainEngine / BaseBrainEngine below are kept only as backward-compatible
    aliases of this class.
    """

    def __init__(self, sdb: RedisStateStore):
        self.sdb = sdb
        self.stability_gate = StabilityGate(
            min_history=getattr(cfg, "BRAIN_STABILITY_MIN_HISTORY", 3),
            max_jump=getattr(cfg, "BRAIN_STABILITY_MAX_JUMP", 2.0),
        )
        self._cusum_detectors: Dict[str, CUSUMDetector] = {}
        self._calib_cache: Optional[Dict[str, Any]] = None
        self._calib_cache_ts = 0.0
        self._quality_cache: Optional[Dict[str, Any]] = None
        self._quality_cache_ts = 0.0
        self._market_model_cache: Optional[Dict[str, Any]] = None
        self._market_model_cache_ts = 0.0
        self._online_state_cache: Optional[Dict[str, Any]] = None
        self._online_state_cache_ts = 0.0
        self._cached_real_raw: Optional[List[Dict[str, str]]] = None
        self._ml_calib_cache: Optional[Dict[str, Any]] = None
        self._ml_calib_cache_ts = 0.0
        self._playbook_cache: Optional[Dict[str, Any]] = None
        self._playbook_cache_ts = 0.0

    async def check_rewardable_override(self, alert_key: str, confluence_score: Optional[float], confluence_total: Optional[float]) -> Optional[str]:
        """Returns a short reason string if a win-rate-rejected alert should be
        let through anyway, else None. Conservative by design: requires both a
        high confluence score on THIS alert and a proven shadow win rate for
        that bucket across all pairs. Rate-limited per alert_key so a volatile
        market can't produce a flood of overrides for the same alert type."""
        if confluence_score is None or confluence_total is None or confluence_total <= 0:
            return None
        conf_pct = (confluence_score / confluence_total) * 100.0
        if conf_pct < cfg.BRAIN_REWARDABLE_MIN_CONFLUENCE_PCT:
            return None
        if self.sdb.degraded or not self.sdb._redis:
            return None

        if self.__dict__.get("_hiconf_failures", 0) >= self._BLOB_MAX_FAILURES:
            return None   # two failed reads this run: stop paying the timeout per alert, fail open
        hiconf_key = f"{RedisKeyPrefix.SHADOW_HICONF_STATS}{alert_key}"
        try:
            data = await self.sdb._safe_redis_op(
                lambda: _rc(self.sdb._redis).hgetall(hiconf_key), 2.0, f"brain_hiconf:{alert_key}",
            )
        except Exception:
            return None
        if data is None:   # timeout / Redis error (a missing hash answers {})
            self._hiconf_failures = self.__dict__.get("_hiconf_failures", 0) + 1
            return None
        if not data:
            return None
        wins = _hget_int(data, "wins")
        losses = _hget_int(data, "losses")
        total = wins + losses
        if total < cfg.BRAIN_REWARDABLE_MIN_SHADOW_SAMPLE:
            return None
        wr = wins / total
        if wr < cfg.BRAIN_REWARDABLE_MIN_SHADOW_WR:
            return None
        lo95, _hi95, _p = engine.wilson_ci(wins, total)
        if getattr(cfg, "BRAIN_REWARDABLE_REQUIRE_PROVEN_EDGE", True) and lo95 < cfg.breakeven_wr():
            return None   # a point estimate on a few samples is not proof of a profitable edge

        cooldown_seconds = getattr(cfg, "BRAIN_OVERRIDE_COOLDOWN_SECONDS", 4 * 3600)
        cooldown_key = f"{_OVERRIDE_COOLDOWN_PREFIX}{alert_key}"
        try:
            acquired = await self.sdb._safe_redis_op(
                lambda: _rc(self.sdb._redis).set(cooldown_key, "1", nx=True, ex=cooldown_seconds),
                2.0, f"brain_override_cooldown:{alert_key}",
            )
        except Exception:
            acquired = None
        if not acquired:
            return None

        return (
            f"{conf_pct:.0f}% confluence, shadow WR {wr:.0%} over {total} tracked rejections "
            f"(95% lower bound {lo95:.0%})"
        )

    # ── Calibration live gate ────────────────────────────────────────────

    async def _persist_calibration_curves(self, calib: Dict[str, Any]) -> bool:
        """Returns True only if the write to Redis actually succeeded, so the
        caller can report calibration_persistence accurately instead of
        assuming success just because the curves were computed."""
        if self.sdb.degraded or not self.sdb._redis:
            logging.getLogger("macd_bot").warning(
                "Calibration curve persistence skipped: Redis unavailable or state degraded."
            )
            return False

        try:
            result = await self.sdb._safe_redis_op(
                lambda: _rc(self.sdb._redis).set(
                    CALIBRATION_CURVES_KEY,
                    json_dumps(calib),
                    ex=int(
                        getattr(
                            cfg,
                            "BRAIN_ANALYSIS_WINDOW_DAYS",
                            30,
                        ) * 86400
                    ),
                ),
                2.0,
                "calibration_persist",
            )

            if result is None:
                logging.getLogger("macd_bot").warning(
                    "Calibration curve persistence returned None — "
                    "Redis write may not have completed."
                )
                return False
            # The key now exists: forget any "absent" verdict and the stale cached copy so
            # the very next read sees the curves we just wrote.
            self.__dict__.get("_blob_miss_ts", {}).pop(CALIBRATION_CURVES_KEY, None)
            # The dispatch cache is the live gate's input: only a payload explicitly
            # labelled as the live population may fill it (else {} = fail open).
            self._calib_cache = engine.extract_live_gate_curves(calib)[0]
            self._calib_cache_ts = time.time()
            return True

        except Exception as e:
            logging.getLogger("macd_bot").error(
                f"Calibration curve persistence FAILED: {e}"
            )
            return False

    @staticmethod
    def _next_stream_id(stream_id: str) -> str:
        """Smallest stream ID strictly greater than ``stream_id``."""
        ms, seq = engine.stream_id_tuple(stream_id)
        if seq >= 18446744073709551615:        # max sequence: Redis has no ID above it within this ms
            return f"{ms + 1}-0"
        return f"{ms}-{seq + 1}"

    async def _stream_tips(self) -> Dict[str, str]:
        """Newest entry ID of the real and shadow outcome streams ("0-0" when
        empty). Returns {} if Redis can't be read, so callers skip stamping."""
        tips: Dict[str, str] = {}
        for kind, key in (
            ("real", RedisKeyPrefix.OUTCOME_LOG_STREAM),
            ("shadow", RedisKeyPrefix.SHADOW_LOG_STREAM),
        ):
            try:
                entries = await self.sdb._safe_redis_op(
                    lambda: _rc(self.sdb._redis).xrevrange(key, count=1),
                    3.0, f"calibration_stream_tip:{kind}",
                )
            except Exception:
                return {}
            if entries is None:
                return {}
            tips[kind] = str(entries[0][0]) if entries else "0-0"
        return tips

    @staticmethod
    def _prev_stream_id(stream_id: str) -> str:
        """Largest stream ID strictly smaller than ``stream_id`` (so an XRANGE that
        starts after it begins exactly at ``stream_id``)."""
        ms, seq = engine.stream_id_tuple(stream_id)
        if seq > 0:
            return f"{ms}-{seq - 1}"
        return f"{max(ms - 1, 0)}-18446744073709551615" if ms > 0 else "0-0"

    @staticmethod
    def _ledger_available() -> bool:
        """True when this run's rows come from the file archive (the authoritative
        ledger). Alert-only runs set BRAIN_ARCHIVE_SHALLOW: they see a few days of
        the archive at most and read the capped Redis streams instead."""
        return not getattr(cfg, "BRAIN_ARCHIVE_SHALLOW", False)

    async def _stream_health(self, kind: str, key: str) -> Dict[str, Any]:
        """Retention snapshot of one outcome stream: oldest retained / newest /
        max-deleted IDs and length, via XINFO STREAM (falls back to XRANGE/XREVRANGE
        when the server lacks it). ``known`` is False if nothing could be read."""
        out: Dict[str, Any] = {"kind": kind, "known": False, "xinfo": False, "length": None,
                               "first_id": None, "last_id": None, "max_deleted_id": None,
                               "oldest_age_hr": None}

        def _s(v: Any) -> Any:
            return v.decode() if isinstance(v, (bytes, bytearray)) else v

        try:
            info = await self.sdb._safe_redis_op(
                lambda: _rc(self.sdb._redis).xinfo_stream(key), 3.0, f"calibration_stream_info:{kind}",
            )
        except Exception:
            info = None
        if isinstance(info, dict):
            info = {_s(k): v for k, v in info.items()}
            first, last = info.get("first-entry"), info.get("last-entry")
            out.update(
                xinfo=True, known=True, length=info.get("length"),
                first_id=_s(first[0]) if first else None,
                last_id=_s(last[0]) if last else None,
                max_deleted_id=_s(info.get("max-deleted-entry-id")),
            )
        else:
            try:
                first = await self.sdb._safe_redis_op(
                    lambda: _rc(self.sdb._redis).xrange(key, min="-", max="+", count=1), 3.0, f"calibration_stream_first:{kind}")
                last = await self.sdb._safe_redis_op(
                    lambda: _rc(self.sdb._redis).xrevrange(key, count=1), 3.0, f"calibration_stream_last:{kind}")
            except Exception:
                return out
            if first is None or last is None:
                return out
            out.update(known=True, first_id=_s(first[0][0]) if first else None,
                       last_id=_s(last[0][0]) if last else None)
        if out["first_id"]:
            out["oldest_age_hr"] = round(max(0.0, time.time() - engine.stream_id_tuple(out["first_id"])[0] / 1000.0) / 3600.0, 2)
        return out

    @staticmethod
    def _health_summary(h: Dict[str, Any]) -> Dict[str, Any]:
        return {k: h.get(k) for k in ("known", "length", "first_id", "last_id", "max_deleted_id", "oldest_age_hr")}

    async def _stamp_calibration_provenance(self, calib: Dict[str, Any], real_rows: List[Dict[str, Any]], shadow_rows: List[Dict[str, Any]],
                                            stream_tips: Dict[str, str], recovered_from_gap: bool = False, stream_only_rows: int = 0,
                                            reread_retained: bool = False) -> None:
        """Record where a freshly built payload came from and what the online fold
        needs to stay duplicate-free: the stream cursors, the event keys of the most
        recent rows (so a row seen both in the build and later in a stream is folded
        once) and an explicit completeness status.

        Cursors are the stream tips read BEFORE the rows (``stream_tips``). When the
        caller could not read tips before its rows (``reread_retained``: the Brain
        report), they are set just before each stream's oldest retained entry
        instead: the fold re-reads the retained entries and the event-key dedupe
        skips those already in the build, so no row is missed and none counts twice.
        """
        window = max(int(getattr(cfg, "CALIBRATION_FOLD_KEY_WINDOW", 2000)),
                     2 * int(getattr(cfg, "OUTCOME_STREAM_MAXLEN", 1000)))
        ledger = self._ledger_available()
        calib["fold_keys"] = {
            "real": engine.seed_fold_keys(real_rows, "real", window),
            "shadow": engine.seed_fold_keys(shadow_rows, "shadow", window),
        }
        # The seed above keeps the newest rows by ENTRY time, but a stream is read in
        # RESOLVE order: a trade that resolved late has an old entry time, so its key can
        # fall outside the seed and the fold would count it a second time. Also remember
        # the keys of every row the streams still retain.
        for _kind, _skey in (("real", RedisKeyPrefix.OUTCOME_LOG_STREAM),
                             ("shadow", RedisKeyPrefix.SHADOW_LOG_STREAM)):
            try:
                _kept = self._parse_rows(await self._read_stream(_skey, window))
            except Exception as _e:
                logging.getLogger("macd_bot").warning(f"fold-key seed from {_kind} stream failed: {_e}")
                _kept = []
            _extra = [k for k in (engine.calibration_event_key(r, _kind) for r in _kept) if k]
            calib["fold_keys"][_kind] = list(dict.fromkeys(calib["fold_keys"][_kind] + _extra))[-window:]

        healths = await asyncio.gather(
            self._stream_health("real", RedisKeyPrefix.OUTCOME_LOG_STREAM),
            self._stream_health("shadow", RedisKeyPrefix.SHADOW_LOG_STREAM),
        )
        if reread_retained:
            cursors = {h["kind"]: (self._prev_stream_id(h["first_id"]) if h["first_id"] else "0-0")
                       for h in healths if h["known"]}
            if len(cursors) == 2:
                calib["stream_cursors"] = cursors
        elif stream_tips:
            calib["stream_cursors"] = stream_tips
        elif healths and all(h["known"] and not h["first_id"] for h in healths):
            calib["stream_cursors"] = {h["kind"]: "0-0" for h in healths}     # both streams empty: nothing to fold yet
        calib["completeness"] = {
            # ledger  : built from the file archive (authoritative, full history).
            # stream  : built from the capped Redis streams only; history older than
            #           each stream's oldest retained entry is NOT in these curves.
            "status": "COMPLETE" if ledger else "PARTIAL_STREAM_RETENTION",
            "source": "ledger" if ledger else "stream_capped",
            "rows": {"real": len(real_rows), "shadow": len(shadow_rows)},
            "stream_only_rows": int(stream_only_rows),
            "recovered_from_gap": bool(recovered_from_gap),
            "streams": {h["kind"]: self._health_summary(h) for h in healths},
            "stamped_at": int(time.time()),
        }

    async def _union_retained_stream_rows(self, ledger_real: List[Dict[str, Any]], ledger_shadow: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], int]:
        """Ledger rows plus any retained stream rows the ledger lacks (matched by event
        key; the ledger wins on conflict). Returns (real, shadow, n_stream_only)."""
        window_days = getattr(cfg, "BRAIN_ANALYSIS_WINDOW_DAYS", 30)
        fetch = int(getattr(cfg, "BRAIN_REPORT_STREAM_SAMPLE", 5000))
        extra_total = 0
        out: List[List[Dict[str, Any]]] = []
        for kind, key, ledger in (("real", RedisKeyPrefix.OUTCOME_LOG_STREAM, ledger_real),
                                  ("shadow", RedisKeyPrefix.SHADOW_LOG_STREAM, ledger_shadow)):
            try:
                raw = await self._read_stream(key, fetch)
                stream_rows = self._parse_rows(raw, window_days=window_days)
            except Exception:
                out.append(list(ledger))
                continue
            have = {engine.calibration_event_key(r, kind) for r in ledger}
            extra = [r for r in stream_rows if (engine.calibration_event_key(r, kind) or "") not in have
                     and engine.calibration_event_key(r, kind) is not None]
            extra_total += len(extra)
            out.append(list(ledger) + extra)
        return out[0], out[1], extra_total

    async def _reconcile_stored_calibration(self, ledger_real_rows: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """Ledger-versus-fold check: compare the stored (online-folded) live curves
        with the authoritative ledger rows. None when there is nothing to compare."""
        if not self._ledger_available():
            return None
        try:
            raw = await self.sdb._safe_redis_op(
                lambda: _rc(self.sdb._redis).get(CALIBRATION_CURVES_KEY), 2.0, "calibration_reconcile_read",
            )
            stored = json_loads(raw) if raw else None
        except Exception:
            return None
        if not stored or int(stored.get("schema_version") or 1) < engine.CALIBRATION_SCHEMA_VERSION or not stored.get("curves"):
            return None
        return engine.reconcile_calibration_with_ledger(
            stored["curves"], ledger_real_rows,
            min_sample=int(getattr(cfg, "CALIBRATION_MIN_SAMPLE", 15)),
            tolerance_rows=int(getattr(cfg, "CALIBRATION_RECONCILE_TOLERANCE_ROWS", 5)),
        )

    async def _recover_missing_cursors(self, calib: Dict[str, Any], logger_run: logging.Logger) -> Optional[str]:
        """A schema-v2 payload without stream cursors has an UNKNOWN processing history:
        events may have reached the streams after it was built and before now. Starting
        at the current stream tips would skip them silently, so:

        * ledger available            -> rebuild from the authoritative ledger ("rebuild");
        * shallow run, payload has the build's event keys -> re-read what the streams
          still retain (cursor just before the oldest entry; the key dedupe skips rows
          already in the build). If the oldest retained entry is newer than the payload's
          ``built_at`` the window in between is unrecoverable and is flagged, not hidden;
        * otherwise (no keys to dedupe with) -> rebuild from the capped streams.

        A payload built by this code always carries cursors (``_stamp_calibration_provenance``
        writes them, "0-0" for an empty stream), so this only runs for payloads written
        by older code or when Redis could not be read at stamp time.
        """
        comp = calib.setdefault("completeness", {})
        if self._ledger_available():
            comp["status"] = "GAP_RECOVERY_PENDING"
            comp["note"] = "stream cursors missing (processing history unknown); rebuilding from the outcome ledger"
            logger_run.warning("🚨 Calibration payload has no stream cursors (unknown processing history): rebuilding from the outcome ledger")
            return "rebuild"
        if not calib.get("fold_keys"):
            logger_run.warning("Calibration payload has no stream cursors and no event keys: rebuilding from the retained streams")
            return "rebuild"
        healths = {h["kind"]: h for h in await asyncio.gather(
            self._stream_health("real", RedisKeyPrefix.OUTCOME_LOG_STREAM),
            self._stream_health("shadow", RedisKeyPrefix.SHADOW_LOG_STREAM),
        )}
        if not all(h["known"] for h in healths.values()):
            return None                                  # Redis unreadable: change nothing, retry next run
        built_at = float(calib.get("built_at") or 0)
        cursors: Dict[str, str] = {}
        window_lost: List[str] = []
        for kind, h in healths.items():
            cursors[kind] = self._prev_stream_id(h["first_id"]) if h["first_id"] else "0-0"
            if h["first_id"] and engine.stream_id_tuple(h["first_id"])[0] / 1000.0 > built_at:
                window_lost.append(kind)                # nothing retained reaches back to the build
        calib["stream_cursors"] = cursors
        if window_lost:
            events = list(comp.get("gap_events") or [])
            events.append({"at": int(time.time()), "gaps": {k: {"status": engine.GAP_POSSIBLE,
                                                                   "reason": "cursors_missing_oldest_retained_newer_than_build",
                                                                   "cursor": cursors[k], "oldest_retained_id": healths[k]["first_id"],
                                                                   "lost_up_to_id": healths[k]["first_id"]} for k in window_lost}})
            comp["gap_events"] = events[-20:]
            comp["status"] = "INCOMPLETE_GAP_UNRECOVERED"
            comp["note"] = ("stream cursors were missing and the streams no longer reach back to the build; events in "
                            "between cannot be recovered in a shallow run and stay flagged until a full-archive rebuild")
            logger_run.error(f"🚨 Calibration cursors recovered from retained streams, but {window_lost} streams no longer reach the build: flagged {comp['status']}")
        else:
            logger_run.warning("Calibration payload had no stream cursors: re-reading retained stream entries (duplicates skipped by event key)")
        await self._persist_calibration_curves(calib)
        return None

    async def _fold_new_outcomes_into_calibration(self, calib: Dict[str, Any], logger_run: logging.Logger) -> Optional[str]:
        """Fold outcomes appended to the streams since the last fold/rebuild
        into the existing buckets, then re-persist.

        Per-stream ID cursors live INSIDE the curve payload, so cursor and
        counts are written by one SET. If the persist fails the same rows
        are simply folded again next run (no double counting).
        """
        if int(calib.get("schema_version") or 1) < engine.CALIBRATION_SCHEMA_VERSION:
            # Legacy payload (live + shadow merged): never fold into it. The caller
            # rebuilds it as separate populations.
            return None
        cursors = dict(calib.get("stream_cursors") or {})
        if "real" not in cursors or "shadow" not in cursors:
            return await self._recover_missing_cursors(calib, logger_run)

        cap = int(getattr(cfg, "CALIBRATION_INCREMENTAL_MAX_ROWS", 80))
        min_sample = int(getattr(cfg, "CALIBRATION_MIN_SAMPLE", 15))
        advanced = False
        _streams = (
            ("real", RedisKeyPrefix.OUTCOME_LOG_STREAM),
            ("shadow", RedisKeyPrefix.SHADOW_LOG_STREAM),
        )

        # ── Retention check BEFORE reading: has MAXLEN trimming passed a cursor? ──
        # (The per-run cap only delays folding; trimming is what loses data.)
        healths = {h["kind"]: h for h in await asyncio.gather(*(self._stream_health(k, key) for k, key in _streams))}
        gaps: Dict[str, Dict[str, Any]] = {}
        for kind, h in healths.items():
            if not h["known"]:
                continue
            g = engine.classify_stream_gap(
                cursors[kind], h["first_id"], h["last_id"], h["max_deleted_id"],
                length=h["length"], maxlen=int(getattr(cfg, "OUTCOME_STREAM_MAXLEN", 1000)),
            )
            if g["status"] != engine.GAP_NONE:
                gaps[kind] = g
            elif h["first_id"] and h["oldest_age_hr"]:
                # Early warning: a cursor that has aged past 80% of the retention
                # window is about to be trimmed away if the fold keeps lagging.
                cur_ms = engine.stream_id_tuple(cursors[kind])[0]
                cur_age = max(0.0, time.time() - cur_ms / 1000.0) / 3600.0
                if cur_ms > 0 and cur_age > 0.8 * float(h["oldest_age_hr"]):
                    logger_run.warning(
                        f"⚠️ Calibration {kind} stream retention headroom low: cursor {cur_age:.1f}h old, "
                        f"oldest retained entry {h['oldest_age_hr']:.1f}h old (length={h['length']})"
                    )
        comp = calib.setdefault("completeness", {})
        if gaps:
            events = list(comp.get("gap_events") or [])
            events.append({"at": int(time.time()), "gaps": {k: {"status": g["status"], "reason": g.get("reason"),
                                                                   "cursor": g["cursor"],
                                                                   "oldest_retained_id": g["oldest_retained_id"],
                                                                   "lost_up_to_id": g["lost_up_to_id"]} for k, g in gaps.items()}})
            comp["gap_events"] = events[-20:]
            if self._ledger_available():
                # Recover from the authoritative ledger: the caller rebuilds the curves
                # from the archive and re-stamps cursors + dedupe keys. Nothing is folded
                # and no cursor moves until then.
                comp["status"] = "GAP_RECOVERY_PENDING"
                logger_run.warning(
                    f"🚨 Calibration stream gap {{{', '.join(f'{k}:{g['status']} ({g.get('reason')})' for k, g in gaps.items())}}}: "
                    f"entries may have been trimmed before they were folded; rebuilding from the outcome ledger"
                )
                return "rebuild"
            # No ledger in this run (shallow archive): acknowledge the loss explicitly,
            # resume at the oldest retained entry and keep the payload flagged until a
            # ledger rebuild repairs it. Never a silent cursor jump.
            for kind, g in gaps.items():
                cursors[kind] = self._prev_stream_id(healths[kind]["first_id"]) if healths[kind]["first_id"] else cursors[kind]
            comp["status"] = "INCOMPLETE_GAP_UNRECOVERED"
            comp["note"] = ("outcomes were trimmed from a Redis stream before being folded; the file ledger is "
                            "unavailable in this run, so the curves stay flagged until a full-archive rebuild")
            calib["stream_cursors"] = cursors
            advanced = True
            logger_run.error(
                f"🚨 Calibration stream gap {{{', '.join(f'{k}:{g['status']}' for k, g in gaps.items())}}} and no ledger "
                f"in this run: cursors moved to the oldest retained entry and the payload is flagged "
                f"{comp['status']} (repaired by the next full-archive rebuild)"
            )
        elif healths and all(h["known"] for h in healths.values()):
            if comp.get("status") not in ("INCOMPLETE_GAP_UNRECOVERED", "PARTIAL_STREAM_RETENTION"):
                comp["status"] = "COMPLETE"
        elif comp.get("status") in (None, "COMPLETE"):
            comp["status"] = "UNVERIFIED"
        comp["streams"] = {k: self._health_summary(h) for k, h in healths.items()}

        async def _read_stream(kind: str, key: str) -> Any:
            start = self._next_stream_id(cursors[kind])
            return await self.sdb._safe_redis_op(
                lambda: _rc(self.sdb._redis).xrange(
                    key, min=start, max="+", count=cap,
                ),
                5.0, f"calibration_fold_read:{kind}",
            )

        # Both stream reads are independent: one round trip instead of two.
        _read_results = await asyncio.gather(*(_read_stream(k, key) for k, key in _streams))
        _parsed: Dict[str, List[Dict[str, Any]]] = {"real": [], "shadow": []}
        _backlog: List[str] = []
        key_window = max(int(getattr(cfg, "CALIBRATION_FOLD_KEY_WINDOW", 2000)),
                         2 * int(getattr(cfg, "OUTCOME_STREAM_MAXLEN", 1000)))
        fold_keys = dict(calib.get("fold_keys") or {})
        skipped_dups = 0
        for (kind, key), entries in zip(_streams, _read_results):
            if not entries:
                continue
            if len(entries) >= cap:
                _backlog.append(kind)            # lag only: the rest is read next run, nothing is lost
            rows = self._parse_rows([fields for _id, fields in entries])
            # Skip outcomes already in the build or folded earlier (build/stream overlap,
            # a later "final" row for the same trade): one trade counts once.
            _parsed[kind], n_skip, fold_keys[kind] = engine.dedupe_rows_for_fold(
                rows, kind, fold_keys.get(kind) or [], key_window,
            )
            skipped_dups += n_skip
            cursors[kind] = str(entries[-1][0])
            advanced = True

        if not advanced:
            return None
        # Recorded outcomes -> live curves; shadow outcomes -> shadow curves only
        # (calibration_gate rejections are dropped inside the fold, as in the build).
        counts = engine.fold_outcomes_into_calibration_populations(
            calib, _parsed["real"], _parsed["shadow"], min_sample=min_sample,
        )
        folded_total = counts["live"] + counts["shadow"]
        calib["stream_cursors"] = cursors
        calib["fold_keys"] = fold_keys
        calib["fold_dedup_skipped"] = int(calib.get("fold_dedup_skipped") or 0) + skipped_dups
        comp["fold_backlog"] = _backlog
        calib["online_updates"] = int(calib.get("online_updates") or 0) + folded_total
        calib["online_folded_at"] = int(time.time())
        ok = await self._persist_calibration_curves(calib)
        _e = calib.get("ece_mean")
        logger_run.info(
            f"🎯 Online calibration: folded {folded_total} new outcome(s) "
            f"(live={counts['live']}, shadow={counts['shadow']}, dup-skipped={skipped_dups}; "
            f"persisted={ok}, live ECE={f'{_e:.4f}' if isinstance(_e, (int, float)) else 'n/a'}, "
            f"total online updates={calib['online_updates']}, completeness={comp.get('status')}"
            f"{', backlog=' + ','.join(_backlog) if _backlog else ''})"
        )
        return None

    async def maybe_refresh_calibration(self, logger_run: logging.Logger) -> Optional[str]:
        """Keep the live calibration curve fresh, independent of the Brain report.

        1. Curve exists and is younger than CALIBRATION_REFRESH_MAX_AGE_HOURS:
           fold only the outcomes appended since the last run into the
           existing buckets (no stream scan, history kept).
        2. Curve missing or older than that: full rebuild from the Redis
           outcome streams and stamp fresh stream cursors.
        """
        if not getattr(cfg, "ENABLE_CALIBRATION_GATE", False):
            return None
        if not getattr(cfg, "ENABLE_BRAIN", True):
            return None
        if getattr(cfg, "DRY_RUN_MODE", False):
            return None
        if self.sdb.degraded or not self.sdb._redis:
            logger_run.debug("Calibration refresh skipped: Redis unavailable or degraded")
            return None
        max_age_hr = float(getattr(cfg, "CALIBRATION_REFRESH_MAX_AGE_HOURS", 2.0))
        legacy_prev: Optional[Dict[str, Any]] = None
        prev_payload: Optional[Dict[str, Any]] = None
        recovery_from_gap = False

        # ── Fresh curve: online fold only ──
        try:
            raw = await self.sdb._safe_redis_op(
                lambda: _rc(self.sdb._redis).get(CALIBRATION_CURVES_KEY),
                2.0, "calibration_age_check",
            )
            if raw:
                existing = json_loads(raw)
                prev_payload = existing
                if int(existing.get("schema_version") or 1) < engine.CALIBRATION_SCHEMA_VERSION:
                    # Schema-1 payload: its curves pooled live + shadow and cannot be
                    # split. The gate already fails open on it (extract_live_gate_curves);
                    # skip the fold and rebuild the populations from the outcome rows.
                    legacy_prev = engine.migrate_legacy_calibration_payload(existing)
                    logger_run.warning(
                        "🎯 Calibration payload is schema 1 (live+shadow merged): live gate fails "
                        "open on it; rebuilding live/shadow/mixed populations from outcome rows"
                    )
                built_at = existing.get("built_at")
                if legacy_prev is None and built_at is not None and (
                    existing.get("curves")
                    or existing.get("status") == "INSUFFICIENT_SAMPLES"
                ):
                    age_hr = (time.time() - float(built_at)) / 3600.0
                    eff_max_age = max_age_hr
                    _prev_comp = existing.get("completeness") or {}
                    if not self._ledger_available() and _prev_comp.get("source") == "ledger" \
                            and _prev_comp.get("status") == "COMPLETE":
                        # A rebuild in this (shallow-archive) run would read only the capped
                        # streams and REPLACE a full-ledger payload with a truncated one.
                        # Keep the ledger-built payload and fold into it instead.
                        eff_max_age = max(max_age_hr, float(getattr(cfg, "CALIBRATION_LEDGER_MAX_AGE_HOURS", 48.0)))
                    if age_hr < eff_max_age:
                        if getattr(cfg, "ENABLE_ONLINE_CALIBRATION", True):
                            try:
                                _fold_result = await self._fold_new_outcomes_into_calibration(
                                    existing, logger_run,
                                )
                                if _fold_result != "rebuild":
                                    # Fold persisted `existing`; hand the caller exactly
                                    # what is now in Redis so it does not re-GET it.
                                    return json_dumps(existing)
                                recovery_from_gap = True      # fall through to the ledger rebuild
                            except Exception as fold_exc:
                                logger_run.warning(
                                    f"Online calibration fold failed "
                                    f"(curve unchanged this run): {fold_exc}"
                                )
                                return raw
                        else:
                            logger_run.debug(
                                f"Calibration curves fresh ({age_hr:.1f}h) — skip refresh"
                            )
                        if not recovery_from_gap:
                            return raw
        except Exception as e:
            logger_run.warning(
                f"Calibration age check failed (will attempt rebuild): {e}"
            )

        # ── Missing / stale: full rebuild ──
        try:
            logger_run.info(
                f"🎯 Calibration refresh: curves missing or older than "
                f"{max_age_hr}h — rebuilding..."
            )

            # Tips are read BEFORE the rows, so a row appended in between is in the
            # rebuild AND readable from the stream next run; the fold's event-key
            # dedupe (seeded by _stamp_calibration_provenance) then skips it, so
            # it counts once. Reading tips afterwards could silently skip rows.
            stream_tips = await self._stream_tips()
            self._stream_read_failed = False
            stream_only_rows = 0
            if not self._ledger_available():
                # Alert-only runs check out just a few days of the file archive, so
                # self._get_rows() (archive first) would build the live calibration
                # curve from a truncated sample (e.g. 166 of 461 real rows). The
                # fallback is the Redis streams, but they are capped at
                # OUTCOME_STREAM_MAXLEN entries each: this is NOT the full history,
                # and the payload is labelled PARTIAL_STREAM_RETENTION accordingly.
                real_rows, shadow_rows = await BrainCore._get_rows(self)
            else:
                real_rows, shadow_rows = await self._get_rows()
                # The ledger is authoritative, but the file push can lag the stream by a
                # run: add retained stream rows the ledger doesn't have yet (by event key).
                real_rows, shadow_rows, stream_only_rows = await self._union_retained_stream_rows(real_rows, shadow_rows)
            if getattr(self, "_stream_read_failed", False):
                logger_run.warning(
                    "Calibration refresh skipped: an outcome stream could not be read, "
                    "so the stored curve is kept instead of being rebuilt from partial rows"
                )
                return None
            n_real, n_shadow = len(real_rows), len(shadow_rows)
            logger_run.info(
                f"🎯 Calibration refresh input: {n_real} real, {n_shadow} shadow rows"
            )
            # Live (recorded) curves are the payload's top level and the only thing
            # the gate reads; shadow and MIXED are stored beside them for research.
            calib = engine.build_calibration_populations(
                real_rows, shadow_rows,
                bucket_pct=getattr(cfg, "CALIBRATION_BUCKET_PCT", 5.0),
                min_sample=getattr(cfg, "CALIBRATION_MIN_SAMPLE", 15),
                include_mixed=bool(getattr(cfg, "CALIBRATION_INCLUDE_MIXED", True)),
            )
            if legacy_prev is not None:
                calib["migrated_from"] = legacy_prev["migrated_from"]
            # Cursors, dedupe keys and the completeness status are stamped on every
            # rebuilt payload (including the "insufficient samples" one below).
            await self._stamp_calibration_provenance(
                calib, real_rows, shadow_rows, stream_tips,
                recovered_from_gap=recovery_from_gap, stream_only_rows=stream_only_rows,
            )
            if not calib.get("curves"):
                ak_counts = Counter(r.get("alert_key") for r in real_rows)
                min_s = getattr(cfg, "CALIBRATION_MIN_SAMPLE", 15)

                logger_run.warning(
                    f"Calibration refresh: no curves built "
                    f"(need ≥{min_s} samples/alert_key). "
                    f"real={n_real} shadow={n_shadow} | "
                    f"top alert_keys: {ak_counts.most_common(5)}"
                )

                # A rebuild that read far fewer rows than the stored curve was built
                # from (a truncated archive checkout, a short stream) must not wipe a
                # good curve: keep it. A genuinely empty book still gets the explicit
                # empty payload below once the stored curve is no longer supported.
                _prev_real = int(
                    (((prev_payload or {}).get("completeness") or {}).get("rows") or {}).get("real") or 0
                )
                if (prev_payload or {}).get("curves") and _prev_real >= 2 * max(n_real, 1):
                    logger_run.warning(
                        f"Calibration refresh: rebuild read only {n_real} real rows but the "
                        f"stored curve was built from {_prev_real}; keeping the stored curve "
                        f"instead of replacing it with an empty payload"
                    )
                    return None

                calib["status"] = "INSUFFICIENT_SAMPLES"
                calib["reason"] = (
                    f"No alert_key has at least {min_s} samples"
                )

                ok = await self._persist_calibration_curves(calib)
                if ok:
                    logger_run.info(
                        f"🎯 Calibration gate disabled for this run: "
                        f"insufficient samples for any alert_key "
                        f"(minimum={min_s}, real={n_real}, shadow={n_shadow}). "
                        f"Existing stale calibration was replaced with "
                        f"an explicit empty calibration payload."
                    )
                    return json_dumps(calib)
                else:
                    logger_run.error(
                        "❌ Could not persist empty calibration payload; "
                        "previous calibration may remain live."
                    )

                return None

            ok = await self._persist_calibration_curves(calib)
            n_keys = len(calib["curves"])
            _e = calib.get("ece_mean")
            ece = f"{_e:.4f}" if isinstance(_e, (int, float)) else "n/a"
            if ok:
                logger_run.info(
                    f"✅ Calibration curves rebuilt & persisted "
                    f"({n_keys} alert_key(s), mean-per-alert ECE={ece}, "
                    f"completeness={calib['completeness']['status']}, source={calib['completeness']['source']}"
                    f"{', recovered from stream gap' if recovery_from_gap else ''})"
                )
                return json_dumps(calib)
            else:
                logger_run.error(
                    f"❌ Calibration curves built but NOT persisted "
                    f"({n_keys} alert_key(s), ECE={ece}) — "
                    f"previous curve (if any) remains live"
                )
                return None
        except Exception as e:
            logger_run.warning(
                f"Calibration refresh failed "
                f"(gate continues on previous curve if present): {e}"
            )
            return None

    # ── Shared 5-minute JSON-blob cache (calibration / market model / ML
    # calibration / quality inputs) ───────────────────────────────────────
    # Before: only HITS were cached and concurrent callers each issued their
    # own GET, so a missing key (or a Redis timeout) cost one 2s-capped round
    # trip PER ALERT per loader. Now: single-flight per key + a short negative
    # cache for empty/failed reads. Attribute names are unchanged (tests and
    # other modules set `_calib_cache` etc. directly) and the extra state is
    # created lazily so engines built via cls.__new__ keep working.
    _BLOB_MISS_TTL_SEC = 30.0   # applies only to a CONFIRMED-absent key (see _load_json_cached)
    _BLOB_MAX_FAILURES = 2      # failed reads of one Brain blob per run before it is skipped (fail open)
    _BLOB_READ_TIMEOUT_SEC = 4.0   # a new Valkey connection alone can take ~1.5 s; these reads overlap the candle fetch

    async def _prefetch_blobs(self, keys: List[str]) -> None:
        """One MGET for every Brain blob the alert path needs: one connection and one round trip
        instead of one new connection per blob. The result is handed to the individual loaders
        (they still own parsing, caching and failure bookkeeping) and used once. If the MGET fails,
        nothing is prefetched and each loader reads for itself. Never raises."""
        try:
            ks = list(dict.fromkeys(keys))
            if not ks or self.sdb.degraded or not self.sdb._redis:
                return
            t0 = time.monotonic()
            res = await self.sdb._safe_redis_op(
                lambda: _rc(self.sdb._redis).mget(ks), self._BLOB_READ_TIMEOUT_SEC, "brain_blob_prefetch")
            took = time.monotonic() - t0
            if not isinstance(res, (list, tuple)) or len(res) != len(ks):
                return
            store = self.__dict__.setdefault("_blob_prefetch", {})
            total = 0
            for k, v in zip(ks, res):
                store[k] = v if v else _BLOB_ABSENT
                total += len(v) if v else 0
            if took > 1.0:
                logging.getLogger("macd_bot").warning(
                    f"Redis Brain blob prefetch was slow: {took:.1f}s for {len(ks)} keys, {total / 1024:.0f} KB")
        except Exception as e:
            logging.getLogger("macd_bot").debug(f"brain blob prefetch failed (non-fatal): {e!r}")

    def _spawn_blob_size_probe(self, key: str, label: str) -> None:
        """After a blob read fails, ask Redis for its size (STRLEN, 1 s) in the background and log it,
        so the log shows whether the blob is simply large. Never raises, never delays the caller."""
        async def _probe() -> None:
            n: Optional[int] = None
            try:
                n = int(await asyncio.wait_for(_rc(self.sdb._redis).strlen(key), timeout=1.0))
            except Exception:
                n = None
            msg = (f"Brain blob {label} read failed; stored size is {n} bytes ({n / 1024:.0f} KB)"
                   if n is not None else f"Brain blob {label} read failed; size unavailable (Redis did not answer in 1 s)")
            logging.getLogger("macd_bot").warning(msg)
        try:
            tasks = self.__dict__.setdefault("_probe_tasks", set())
            t = asyncio.ensure_future(_probe())
            tasks.add(t)
            t.add_done_callback(tasks.discard)
        except Exception:
            pass

    async def _load_json_cached(self, attr: str, ts_attr: str, key: str, label: str, post=None):
        now = time.time()
        cached = getattr(self, attr, None)
        if cached is not None and now - getattr(self, ts_attr, 0.0) <= 300:
            return cached
        misses = self.__dict__.setdefault("_blob_miss_ts", {})
        failures = self.__dict__.setdefault("_blob_failures", {})
        if now - misses.get(key, 0.0) < self._BLOB_MISS_TTL_SEC:
            return None
        if failures.get(key, 0) >= self._BLOB_MAX_FAILURES:
            return None   # this blob already failed twice this run: stop paying the timeout, fail open
        if self.sdb.degraded or not self.sdb._redis:
            return None
        lock = self.__dict__.setdefault("_blob_locks", {}).setdefault(key, asyncio.Lock())
        async with lock:
            # Another task may have filled the cache while we waited.
            now = time.time()
            cached = getattr(self, attr, None)
            if cached is not None and now - getattr(self, ts_attr, 0.0) <= 300:
                return cached
            if now - misses.get(key, 0.0) < self._BLOB_MISS_TTL_SEC:
                return None
            if failures.get(key, 0) >= self._BLOB_MAX_FAILURES:
                return None   # a task ahead of us in the lock just failed it for the second time
            async def _get_or_absent():
                v = await _rc(self.sdb._redis).get(key)
                return v if v else _BLOB_ABSENT
            t0 = time.monotonic()
            prefetched = self.__dict__.get("_blob_prefetch", {})
            if key in prefetched:
                raw = prefetched.pop(key)   # from the one MGET in warm_dispatch_caches; used once
            else:
                raw = await self.sdb._safe_redis_op(_get_or_absent, self._BLOB_READ_TIMEOUT_SEC, label)
            took = time.monotonic() - t0
            if raw is None:
                # timeout / Redis error: _safe_redis_op cannot tell us the key is missing, so do NOT
                # negative-cache. Count the failure instead: after _BLOB_MAX_FAILURES this blob is
                # skipped for the rest of the run (fail open) so a slow Valkey cannot stall every alert.
                failures[key] = failures.get(key, 0) + 1
                if failures[key] == 1:
                    self._spawn_blob_size_probe(key, label)
                return None
            if raw != _BLOB_ABSENT and took > 1.0:
                logging.getLogger("macd_bot").warning(
                    f"Redis {label} read was slow: {took:.1f}s for {len(raw) / 1024:.0f} KB")
            if raw == _BLOB_ABSENT:
                misses[key] = time.time()
                return None
            try:
                parsed = json.loads(raw)
                value = post(parsed) if post else parsed
            except Exception:
                misses[key] = time.time()   # present but unparsable: stable, safe to cache
                return None
            setattr(self, attr, value)
            setattr(self, ts_attr, time.time())
            misses.pop(key, None)
            return value

    async def warm_dispatch_caches(self, skip: Sequence[str] = ()) -> None:
        """Load every per-alert Brain blob concurrently (one RTT, not five in
        series). Called while candles are still being fetched so the alert
        path finds warm caches. Never raises. `skip` lists keys the run-level
        preloads already fetch; those caches are seeded by the caller instead."""
        try:
            _skip = set(skip)
            _keys = [
                CALIBRATION_CURVES_KEY, MARKET_STATE_MODEL_KEY, ML_CALIBRATION_KEY,
                QUALITY_INPUTS_KEY, EVIDENCE_CARDS_KEY,
                *([f"{self.sdb.meta_prefix}{PLAYBOOK_KEY}"] if getattr(cfg, "PLAYBOOK_MODE", "off") != "off" else []),
            ]
            await self._prefetch_blobs([k for k in _keys if k not in _skip])
            _loaders = []
            if CALIBRATION_CURVES_KEY not in _skip:
                _loaders.append(self._load_calibration_curve("__warm__"))
            if MARKET_STATE_MODEL_KEY not in _skip:
                _loaders.append(self._load_batch_market_state_model())
            if ML_CALIBRATION_KEY not in _skip:
                _loaders.append(self._load_ml_calibration_curve())
            _loaders.append(self._load_quality_inputs())
            _loaders.append(self._load_evidence_cards())
            if getattr(cfg, "PLAYBOOK_MODE", "off") != "off":
                _loaders.append(self._load_playbook_blob())
            await asyncio.gather(*_loaders, return_exceptions=True)
        except Exception as e:
            logging.getLogger("macd_bot").debug(f"brain cache warm-up failed (non-fatal): {e!r}")

    async def _load_calibration_curve(self, alert_key: str) -> Optional[Dict[str, Any]]:
        curves = await self._load_json_cached(
            "_calib_cache", "_calib_cache_ts", CALIBRATION_CURVES_KEY,
            "calibration_load", post=lambda d: engine.extract_live_gate_curves(d)[0],
        )
        return curves.get(alert_key) if curves else None

    # ── Market-state model (report-only trained fit, item #12) ────────
    async def _persist_market_state_model(self, model: Dict[str, Any]) -> None:
        if self.sdb.degraded or not self.sdb._redis:
            logging.getLogger("macd_bot").warning(
                "Market-state model persistence skipped: Redis unavailable or state degraded."
            )
            return
        try:
            result = await self.sdb._safe_redis_op(
                lambda: _rc(self.sdb._redis).set(
                    MARKET_STATE_MODEL_KEY,
                    json_dumps(model),
                    ex=int(getattr(cfg, "BRAIN_ANALYSIS_WINDOW_DAYS", 30) * 86400),
                ),
                2.0,
                "market_state_model_persist",
            )
            if result is None:
                logging.getLogger("macd_bot").warning(
                    "Market-state model persistence returned None — "
                    "Redis write may not have completed; previous model (if any) stays live."
                )
        except Exception as e:
            logging.getLogger("macd_bot").error(
                f"Market-state model persistence FAILED: {e} — previous model stays live."
            )

    async def _load_market_state_model(self) -> Optional[Dict[str, Any]]:
        """The model dispatch scores with: the persisted batch model, unless
        ONLINE_MODEL_MODE=live and the online copy has been promoted."""
        batch = await self._load_batch_market_state_model()
        if batch is not None and str(getattr(cfg, "ONLINE_MODEL_MODE", "shadow")) == "live":
            served = await self._online_serving_model()
            if served is not None:
                return served
        return batch

    async def _load_online_model_state(self, fresh: bool = False) -> Optional[Dict[str, Any]]:
        now = time.time()
        if not fresh and self._online_state_cache is not None and now - self._online_state_cache_ts <= 300:
            return self._online_state_cache
        if self.sdb.degraded or not self.sdb._redis:
            return None
        raw = await self.sdb.get_metadata(ONLINE_MODEL_STATE_KEY, timeout=5.0)
        if not raw:
            return None
        try:
            state = json_loads(raw)
        except Exception:
            return None
        if not isinstance(state, dict):
            return None
        self._online_state_cache, self._online_state_cache_ts = state, now
        return state

    async def _online_serving_model(self) -> Optional[Dict[str, Any]]:
        from threshold_models import online_model_for_serving
        try:
            return online_model_for_serving(await self._load_online_model_state())
        except Exception:
            return None

    async def online_model_cycle(self, rows: List[Dict[str, Any]], champion: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """Once per Brain report (never on the 15-minute alert path): learn from
        newly resolved trades, compare the online copy with the batch model that
        was being served, and apply the promotion gates. ONLINE_MODEL_MODE:
        off = nothing; shadow = compare and record what WOULD be promoted;
        live = a copy that passes the gates is served in place of the batch model.
        Gates: enough paired trades, the lower bound of the Brier gain above zero,
        bounded coefficient drift, and the same consecutive-pass streak rule as
        weight challengers. Demotion is immediate when the batch model is
        clearly better or the drift limit is broken."""
        mode = str(getattr(cfg, "ONLINE_MODEL_MODE", "shadow"))
        if mode == "off":
            return {}
        from threshold_models import online_challenger_step
        now = int(time.time())

        # A trade resolves (lookahead + fill delay) candles after its signal; the
        # extra hour is slack for a late or skipped bot run.
        lag = (
            int(getattr(cfg, "OUTCOME_LOOKAHEAD_CANDLES", 12))
            + max(0, int(getattr(cfg, "OUTCOME_FILL_DELAY_CANDLES", 1)))
        ) * 900 + 3600
        _prev_ok, _prev_raw = await self.sdb.read_metadata_checked(ONLINE_MODEL_STATE_KEY, timeout=5.0)
        if not _prev_ok:
            raise RuntimeError("online model state read failed; step skipped so the stored state is not overwritten")
        prev: Optional[Dict[str, Any]] = None
        if _prev_raw:
            try:
                _prev_obj = json_loads(_prev_raw)
                prev = _prev_obj if isinstance(_prev_obj, dict) else None
            except Exception:
                prev = None
        res = online_challenger_step(
            prev, champion, rows, now, lag_sec=lag,
            max_age_sec=int(getattr(cfg, "ONLINE_MODEL_MAX_AGE_DAYS", 14)) * 86400,
            min_eval=int(getattr(cfg, "ONLINE_MODEL_MIN_EVAL", 60)),
            max_drift=float(getattr(cfg, "ONLINE_MODEL_MAX_DRIFT", 1.0)),
        )
        st, summary = res["state"], res["summary"]
        summary["mode"] = mode
        summary["min_passes"] = int(getattr(cfg, "CHALLENGER_MIN_CONSECUTIVE_PASSES", 3))
        if st is None or summary.get("status") == "no_champion":
            return summary
        # A restart from a new base builds a fresh state dict; carry the
        # promotion/demotion history over so "last promoted" survives it.
        if prev:
            for _k in ("last_promoted_at", "last_demoted_at"):
                if prev.get(_k) and not st.get(_k):
                    st[_k] = prev[_k]

        # st is the stored state updated in place, or a fresh one (promoted=False)
        # after a restart from a new base, which therefore always demotes.
        was_promoted = bool(prev and prev.get("promoted"))
        status = summary.get("status")
        drift_ok = bool(summary.get("drift_ok", True))
        ok = status == "online_better" and drift_ok
        min_passes = int(getattr(cfg, "CHALLENGER_MIN_CONSECUTIVE_PASSES", 3))
        min_gap = int(getattr(cfg, "CHALLENGER_STREAK_MIN_GAP_SEC", 3600))
        if ok:
            if now - int(st.get("last_pass_ts") or 0) >= min_gap:
                st["passes"] = int(st.get("passes") or 0) + 1
                st["last_pass_ts"] = now
        elif status != "insufficient" or not drift_ok:
            st["passes"] = 0
        summary["passes"] = int(st.get("passes") or 0)
        summary["would_promote"] = bool(ok and int(st.get("passes") or 0) >= min_passes)
        if st.get("promoted") and (status == "batch_better" or not drift_ok):
            st["promoted"], st["promoted_at"] = False, None

        if was_promoted and not st.get("promoted"):
            summary["demoted"] = True
            st["last_demoted_at"] = now
        if mode == "live" and not st.get("promoted") and summary["would_promote"]:
            st["promoted"], st["promoted_at"] = True, now
            st["last_promoted_at"] = now
            summary["promoted_now"] = True
        summary["promoted"] = bool(st.get("promoted"))
        summary["last_promoted_at"] = st.get("last_promoted_at")
        summary["last_demoted_at"] = st.get("last_demoted_at")
        try:
            await self.sdb.set_metadata(ONLINE_MODEL_STATE_KEY, json_dumps(st), timeout=5.0, ttl=30 * 86400)
            self._online_state_cache, self._online_state_cache_ts = st, time.time()
        except Exception as e:
            logging.getLogger("macd_bot").warning(f"Online model state save failed (non-fatal): {e}")
        return summary

    async def _cached_point_in_time_dataset(self, rows: List[Dict[str, Any]], cost_pct: float) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Point-in-time dataset with the Redis row cache (see
        feature_store.build_point_in_time_dataset_cached). Falls back to a plain
        build whenever the cache is off, Redis is unavailable, or anything fails."""
        from feature_store import (
            LABEL_HORIZONS, build_point_in_time_dataset, build_point_in_time_dataset_cached,
            pack_dataset, unpack_dataset,
        )
        if not getattr(cfg, "ENABLE_FEATURE_DATASET_CACHE", True) or self.sdb.degraded or not self.sdb._redis:
            return build_point_in_time_dataset(rows, default_cost_pct=cost_pct), {"enabled": False}
        try:
            raw = await self.sdb.get_metadata(FEATURE_DATASET_KEY, timeout=5.0)
            if isinstance(raw, (bytes, bytearray)):
                raw = raw.decode("ascii", "ignore")
            cached = unpack_dataset(raw) if raw else None
            ds, info = build_point_in_time_dataset_cached(rows, cached, LABEL_HORIZONS, cost_pct)
        except Exception as e:
            logging.getLogger("macd_bot").warning(f"Feature dataset cache failed, building without it: {e!r}")
            return build_point_in_time_dataset(rows, default_cost_pct=cost_pct), {"enabled": True, "reason": "cache_error"}
        info["enabled"] = True
        info["persisted"] = False
        if info.get("verified") is False:
            logging.getLogger("macd_bot").warning(
                f"Feature dataset cache spot-check failed, rebuilt from archive | first difference: {info.get('mismatch')}"
            )
        if info.get("built"):
            try:
                blob = pack_dataset(ds, LABEL_HORIZONS, cost_pct)
                if len(blob) <= int(getattr(cfg, "FEATURE_DATASET_MAX_BYTES", 3000000)):
                    # set_metadata returns False (never raises) on timeout/error: do not
                    # claim the cache was stored when Redis did not confirm the write.
                    info["persisted"] = bool(
                        await self.sdb.set_metadata(FEATURE_DATASET_KEY, blob, timeout=8.0, ttl=30 * 86400)
                    )
                    if not info["persisted"]:
                        logging.getLogger("macd_bot").warning(
                            f"Feature dataset cache not stored: Redis did not confirm the write ({len(blob)} bytes)"
                        )
                else:
                    info["skipped"] = "too_large"
                info["bytes"] = len(blob)
            except Exception as e:
                logging.getLogger("macd_bot").warning(f"Feature dataset cache save failed (non-fatal): {e!r}")
        return ds, info

    async def _load_batch_market_state_model(self) -> Optional[Dict[str, Any]]:
        return await self._load_json_cached(
            "_market_model_cache", "_market_model_cache_ts", MARKET_STATE_MODEL_KEY,
            "market_state_model_load",
        )

    # ── ML calibration curve (bins on model p_win, not conf_pct) ─────
    async def _persist_ml_calibration_curve(self, curve: Dict[str, Any]) -> None:
        if self.sdb.degraded or not self.sdb._redis:
            logging.getLogger("macd_bot").warning(
                "ML calibration curve persistence skipped: Redis unavailable or state degraded."
            )
            return
        try:
            result = await self.sdb._safe_redis_op(
                lambda: _rc(self.sdb._redis).set(
                    ML_CALIBRATION_KEY,
                    json_dumps(curve),
                    ex=int(getattr(cfg, "BRAIN_ANALYSIS_WINDOW_DAYS", 30) * 86400),
                ),
                2.0,
                "ml_calibration_persist",
            )
            if result is None:
                logging.getLogger("macd_bot").warning(
                    "ML calibration curve persistence returned None — "
                    "Redis write may not have completed; previous curve (if any) stays live."
                )
        except Exception as e:
            logging.getLogger("macd_bot").error(
                f"ML calibration curve persistence FAILED: {e} — previous curve stays live."
            )

    async def _load_ml_calibration_curve(self) -> Optional[Dict[str, Any]]:
        return await self._load_json_cached(
            "_ml_calib_cache", "_ml_calib_cache_ts", ML_CALIBRATION_KEY,
            "ml_calibration_load",
        )

    # ── Trade quality score (report-only) ───────────────────────────────
    async def _persist_quality_inputs(self, quality_inputs: Dict[str, Any]) -> None:
        if self.sdb.degraded or not self.sdb._redis:
            logging.getLogger("macd_bot").warning(
                "Quality-inputs persistence skipped: Redis unavailable or state degraded."
            )
            return
        try:
            result = await self.sdb._safe_redis_op(
                lambda: _rc(self.sdb._redis).set(
                    QUALITY_INPUTS_KEY,
                    json_dumps(quality_inputs),
                    ex=int(getattr(cfg, "BRAIN_ANALYSIS_WINDOW_DAYS", 30) * 86400),
                ),
                2.0,
                "quality_inputs_persist",
            )
            if result is None:
                logging.getLogger("macd_bot").warning(
                    "Quality-inputs persistence returned None — "
                    "Redis write may not have completed; previous bundle stays live."
                )
        except Exception as e:
            logging.getLogger("macd_bot").error(
                f"Quality-inputs persistence FAILED: {e} — previous bundle stays live."
            )

    async def _load_quality_inputs(self) -> Optional[Dict[str, Any]]:
        return await self._load_json_cached(
            "_quality_cache", "_quality_cache_ts", QUALITY_INPUTS_KEY,
            "quality_inputs_load",
        )

    # ── Alert evidence cards (informational only; no gate reads these) ──
    async def _persist_evidence_cards(self, blob: Dict[str, Any]) -> None:
        if self.sdb.degraded or not self.sdb._redis:
            return
        try:
            await self.sdb._safe_redis_op(
                lambda: _rc(self.sdb._redis).set(
                    EVIDENCE_CARDS_KEY, json_dumps(blob),
                    ex=int(getattr(cfg, "BRAIN_ANALYSIS_WINDOW_DAYS", 30) * 86400),
                ),
                2.0, "evidence_cards_persist",
            )
        except Exception as e:
            logging.getLogger("macd_bot").warning(f"Evidence-cards persistence failed: {e}")

    async def _load_evidence_cards(self) -> Optional[Dict[str, Any]]:
        return await self._load_json_cached(
            "_evidence_cache", "_evidence_cache_ts", EVIDENCE_CARDS_KEY,
            "evidence_cards_load",
        )

    async def get_evidence_card(self, alert_key: str, direction: str) -> Optional[Dict[str, Any]]:
        """Evidence card for an alert's family+direction, or None (missing, stale, Redis down).
        Never raises and never blocks dispatch."""
        try:
            blob = await self._load_evidence_cards()
            return evidence_card_lookup(
                blob, alert_key, direction,
                float(getattr(cfg, "ALERT_EVIDENCE_MAX_AGE_HOURS", 36.0)) * 3600.0,
            )
        except Exception as e:
            logging.getLogger("macd_bot").debug(f"evidence card lookup failed: {e}")
            return None

    async def _load_playbook_blob(self) -> Optional[Dict[str, Any]]:
        """The learner playbook blob, cached for 5 minutes. Single-flight: pairs are
        evaluated concurrently, so without the lock each of them issued its own GET
        the first time the cache was cold. None = Redis unavailable; {} = no playbook
        (missing or unreadable), which is cached too so it is not re-read per alert."""
        now = time.time()
        if self._playbook_cache is not None and now - self._playbook_cache_ts <= 300:
            return self._playbook_cache
        if self.sdb.degraded or not self.sdb._redis:
            return None
        if self.__dict__.get("_playbook_failures", 0) >= 2:
            return None   # two failed reads this run: stop retrying, fail open
        async with self.__dict__.setdefault("_playbook_lock", asyncio.Lock()):
            now = time.time()
            if self._playbook_cache is not None and now - self._playbook_cache_ts <= 300:
                return self._playbook_cache
            if self.__dict__.get("_playbook_failures", 0) >= 2:
                return None
            pb_key = f"{self.sdb.meta_prefix}{PLAYBOOK_KEY}"
            async def _get_or_absent():
                v = await _rc(self.sdb._redis).get(pb_key)
                return v if v else _BLOB_ABSENT
            t0 = time.time()
            prefetched = self.__dict__.get("_blob_prefetch", {})
            if pb_key in prefetched:
                raw = prefetched.pop(pb_key)   # from the one MGET in warm_dispatch_caches; used once
            else:
                raw = await self.sdb._safe_redis_op(_get_or_absent, 5.0, f"get_metadata {PLAYBOOK_KEY}")
            if raw is None:
                # Timeout or Redis error, NOT "no playbook". Do not cache an empty playbook
                # for it; the next caller retries once, then this run fails open.
                self._playbook_failures = self.__dict__.get("_playbook_failures", 0) + 1
                return None
            self._playbook_failures = 0
            if time.time() - t0 > 1.0 and raw != _BLOB_ABSENT:
                logging.getLogger("macd_bot").warning(
                    f"Playbook read was slow: {time.time() - t0:.1f}s for {len(raw) / 1024:.0f} KB")
            try:
                blob = {} if raw == _BLOB_ABSENT else json.loads(raw)
            except (TypeError, ValueError):
                blob = {}
            self._playbook_cache_ts = time.time()
            self._playbook_cache = blob if isinstance(blob, dict) else {}
            return self._playbook_cache

    async def get_playbook_entry(self, alert_key: str, direction: str) -> Optional[Dict[str, Any]]:
        """Learner playbook entry for an alert (None = none / stale / Redis down).
        Never raises; the playbook is cached for 5 minutes."""
        if getattr(cfg, "PLAYBOOK_MODE", "off") == "off":
            return None
        try:
            now = time.time()
            if await self._load_playbook_blob() is None:
                return None
            from alert_registry import alert_family_of
            return playbook_lookup(
                self._playbook_cache, alert_key, direction, family_fn=alert_family_of,
                now_ts=now, max_age_sec=float(getattr(cfg, "PLAYBOOK_MAX_AGE_HOURS", 36)) * 3600.0,
            )
        except Exception as e:
            logging.getLogger("macd_bot").debug(f"playbook lookup failed: {e}")
            return None

    def playbook_extra(self, name: str) -> Any:
        """Top-level playbook field published by the learner ('hyp_rules', 'firewall'), or None.
        Reads the 5-minute cache that get_playbook_entry() fills (call that first); same staleness
        rule as the entries: a playbook older than PLAYBOOK_MAX_AGE_HOURS yields None (fail open).
        Never raises and does no I/O."""
        try:
            blob = self._playbook_cache
            if not blob or getattr(cfg, "PLAYBOOK_MODE", "off") == "off":
                return None
            age = time.time() - float(blob.get("generated_ts", 0))
            if age > float(getattr(cfg, "PLAYBOOK_MAX_AGE_HOURS", 36)) * 3600.0:
                return None
            return blob.get(name)
        except Exception:
            return None

    def playbook_age_hours(self) -> Optional[float]:
        """Age of the learner playbook already in this run's cache, in hours.
        None = not checked (playbook off, not loaded this run, or Redis trouble: no I/O here).
        float('inf') = the read worked but there is no playbook. Never raises."""
        try:
            blob = self._playbook_cache
            if blob is None or getattr(cfg, "PLAYBOOK_MODE", "off") == "off":
                return None
            ts = float(blob.get("generated_ts", 0)) if blob else 0.0
            if ts <= 0:
                return float("inf")

            return max(0.0, (time.time() - ts) / 3600.0)
        except Exception:
            return None

    async def ensure_playbook_loaded(self) -> None:
        """Fill the playbook cache when no alert has needed it yet this run. The veto path only
        loads it once an alert reaches the veto, so a quiet run would otherwise never learn the
        playbook's age. At most one cached GET; never raises."""
        try:
            if getattr(cfg, "PLAYBOOK_MODE", "off") != "off":
                await self._load_playbook_blob()
        except Exception:
            pass

    async def get_trade_quality(self, pair: str, alert_key: str, direction: str, conf_pct: float, adx_val: Optional[float] = None, live_context: Optional[Dict[str, Any]] = None, votes: Optional[Dict[str, bool]] = None, session: str = "unknown") -> Optional[Dict[str, Any]]:
        """Dispatch hook: report-only trade-quality verdict for one
        prospective alert, from the per-alert EV/regime evidence the last
        brain report persisted, optionally blended with a live per-trade
        market-state prediction (item #12) once
        ENABLE_MARKET_STATE_LIVE_SCORE is on. Returns None (never blocks
        dispatch) on any missing/thin data."""
        bundle = await self._load_quality_inputs()
        if not bundle:
            return None
        context = dict(live_context or {})
        context.setdefault("adx_val", adx_val)

        # ── Bayesian-shrunk pair/regime edge (roadmap item: hierarchical
        leaves = bundle.get("hierarchical_leaves") or {}
        median_adx = bundle.get("hierarchical_median_adx")
        leaf_adx = context.get("adx_val")
        if median_adx is not None and leaf_adx is not None:
            regime = "trending" if leaf_adx >= median_adx else "ranging"
        else:
            regime = "unknown"

        ev_model_result = bundle.get("ev_by_alert", {}).get(alert_key)
        family_pooled = False
        if not ev_model_result:
            # No EV model for this alert key (too few trades of its own):
            # borrow its family's pooled evidence instead of returning no
            # verdict. p_ev_positive stays a neutral 0.5 and nothing is
            # marked OOS-validated, so the verdict stays conservative.
            fam_leaf, fam_key = pick_family_leaf(
                bundle.get("family_leaves"), alert_key, direction, regime,
                int(getattr(cfg, "FAMILY_POOLING_MIN_SAMPLE", 25)),
            )
            if not fam_leaf:
                return None
            family_pooled = True
            ev_model_result = {
                "n": fam_leaf["n"],
                "net_ev": fam_leaf["shrunk_net_ev"],
                "ev_p5": fam_leaf["shrunk_net_ev"],
                "p_ev_positive": 0.5,
                "oos_validated": False,
                "hierarchical_wr": fam_leaf["shrunk_wr"],
                "net_ev_source": "family_pooled",
                "net_ev_leaf_key": fam_key,
                "net_ev_leaf_n": fam_leaf["n"],
            }
        calibration_curve = await self._load_calibration_curve(alert_key)

        ev_model_result = dict(ev_model_result)
        leaf_key = f"{pair}|{alert_key}|{direction}|{regime}"
        leaf = leaves.get(leaf_key)

        # Hierarchical fallback chain when exact leaf is thin/missing:
        # pair+alert+dir+regime → any same pair+alert+dir → alert baseline
        if not leaf:
            # same pair + alert + direction, any regime
            prefix = f"{pair}|{alert_key}|{direction}|"
            candidates = [
                v for k, v in leaves.items()
                if k.startswith(prefix) and v.get("n", 0) > 0
            ]
            if candidates:
                # prefer largest n
                leaf = max(candidates, key=lambda x: x.get("n", 0))
                leaf_key = f"{pair}|{alert_key}|{direction}|*"

        if leaf:
            ev_model_result["net_ev"] = leaf["shrunk_net_ev"]
            # Also pull p_ev_positive toward what this pair/regime leaf says. p_ev_positive is
            # the chance the edge is real (P(EV > 0)), so the leaf side must be the same kind
            # of number: the chance its shrunk win rate beats the bracket's break-even rate.
            # Blending the raw win rate in instead (0.45 vs a 0.95 model p) dragged every
            # verdict below the 0.65 MEDIUM line whenever a leaf had 10+ trades.
            if "shrunk_wr" in leaf and leaf.get("n", 0) >= 10:
                p_model = float(ev_model_result.get("p_ev_positive", 0.5) or 0.5)
                n = float(leaf["n"])
                k = float(getattr(cfg, "HIERARCHICAL_SHRINKAGE_K", 20.0))
                p_hier = _p_wr_beats_breakeven(float(leaf["shrunk_wr"]), n + k, cfg.breakeven_wr())
                w = n / (n + k)
                ev_model_result["p_ev_positive"] = (1.0 - w) * p_model + w * p_hier
            if "shrunk_wr" in leaf:
                ev_model_result["hierarchical_wr"] = float(leaf["shrunk_wr"])
            ev_model_result["net_ev_source"] = "hierarchical_shrunk"

            ev_model_result["net_ev_leaf_n"] = leaf["n"]
            ev_model_result["net_ev_leaf_key"] = leaf_key
        elif not family_pooled:
            ev_model_result["net_ev_source"] = "alert_baseline"
        row = {
            "pair": pair,
            "alert_key": alert_key,
            "direction": direction,
            "conf_pct": conf_pct,
            "context": context,
        }
        market_state_p_win = None
        ml_calibration_curve = None
        epistemic = None
        _ms_proof_ok = True
        _epi_mode = str(getattr(cfg, "EPISTEMIC_GATE_MODE", "shadow"))
        if getattr(cfg, "ENABLE_MARKET_STATE_MODEL", True):
            model = await self._load_market_state_model()
            _ms_proof_ok = baseline_proof_ok(model)

            market_state_p_win = engine.predict_market_state_proba(
                model, votes=votes, context=context, session=session, direction=direction,
            )
            if market_state_p_win is not None:
                ml_calibration_curve = await self._load_ml_calibration_curve()
                if _epi_mode != "off":
                    epistemic = engine.market_state_novelty(
                        model, votes=votes, context=context,
                        z_limit=float(getattr(cfg, "EPISTEMIC_Z_LIMIT", 4.0)),
                        max_extreme=int(getattr(cfg, "EPISTEMIC_MAX_EXTREME", 2)),
                        max_missing_frac=float(getattr(cfg, "EPISTEMIC_MAX_MISSING_FRAC", 0.34)),
                    )
        _rg_mode = str(getattr(cfg, "REGIME_GATE_MODE", "live"))
        _rg_seg = (
            engine.regime_gate_lookup(
                bundle.get("regime_gate"), alert_key, direction, context.get("adx_val"),
            ) if _rg_mode != "off" else None
        )
        try:
            result = engine.trade_quality_score(
                row, ev_model_result, calibration_curve, bundle.get("regime_info"),
                regime_gate=_rg_seg, regime_gate_mode=_rg_mode,
                target_wr=cfg.gate_target_wr(),
                calibration_min_sample=getattr(cfg, "CALIBRATION_MIN_SAMPLE", 15),
                calibration_slack=getattr(cfg, "CALIBRATION_SLACK", 0.05),
                market_state_p_win=market_state_p_win,

                use_market_state_live=getattr(cfg, "ENABLE_MARKET_STATE_LIVE_SCORE", False) and _ms_proof_ok,
                ml_calibration_curve=ml_calibration_curve,
                epistemic=epistemic, epistemic_mode=_epi_mode,
                uncertainty_mode=str(getattr(cfg, "UNCERTAINTY_GATE_MODE", "shadow")),
                uncertainty_min_n=int(getattr(cfg, "UNCERTAINTY_GATE_MIN_N", 100)),
            )
        except Exception as e:
            # Must not be silent: None means "no brain data", which the advisor
            # treats as an unproven setup (and may still TAKE at high technicals).
            logging.getLogger("macd_bot").error(
                f"[{pair}] trade_quality_score failed for {alert_key}/{direction} — "
                f"treated as 'no brain data': {e!r}"
            )
            return None

        if getattr(cfg, "ENABLE_MAE_MFE_TRADE_PLAN", True) and result.get("verdict") != "BLOCKED":
            plan = engine.lookup_mae_mfe_plan(
                bundle.get("mae_mfe_profiles") or {}, pair, alert_key, direction,
            )
            if plan:
                result["trade_plan"] = plan
        _zone_mode = str(getattr(cfg, "ZONE_MODE", "live"))
        if _zone_mode == "live" and result.get("verdict") != "BLOCKED":
            _zone = engine.zone_lookup(
                bundle.get("zone_profiles"), pair, alert_key, direction, context.get("adx_val"),
            )
            if _zone:
                result["trade_zone"] = _zone
        return result

    # ── Kill switch ──────────────�������───────────────────────────────────────
    async def clear_kill_switch(self) -> bool:
        """Manual reset after human review."""
        if self.sdb.degraded or not self.sdb._redis:
            return False
        try:
            deleted = await self.sdb._safe_redis_op(
                lambda: _rc(self.sdb._redis).delete(KILL_SWITCH_KEY),
                2.0, "kill_switch_clear",
            )
            # _safe_redis_op swallows Redis errors and answers None. DEL itself
            # answers 0 (key already gone) or 1, so None means the delete did not
            # complete and the kill switch is still on.
            return deleted is not None
        except Exception:
            return False

    # ── Stream reading helpers ─────────────────────────────────────────

    async def _read_stream(self, stream_key: str, count: int) -> List[Dict[str, str]]:
        """Read the most recent `count` entries from an outcome stream."""
        if self.sdb.degraded or not self.sdb._redis:
            return []
        try:
            entries = await self.sdb._safe_redis_op(
                lambda: _rc(self.sdb._redis).xrevrange(stream_key, count=count),
                5.0, f"brain_read:{stream_key}",
            )
        except Exception as e:
            logging.getLogger("macd_bot").warning(f"Brain failed reading {stream_key}: {e}")
            self._stream_read_failed = True
            return []
        if entries is None:
            self._stream_read_failed = True
            return []
        if not entries:
            return []
        return [fields for _entry_id, fields in entries]

    @staticmethod
    def _parse_rows(rows: List[Dict[str, str]], window_days: Optional[int] = None) -> List[Dict[str, Any]]:
        parsed = []
        seen_keys = set()
        cutoff = int(time.time()) - window_days * 86400 if window_days else None
        for f in rows:
            try:
                # Elliott Wave outcomes live in the same streams but carry a 0-100 wave
                # score, not a confluence score: never feed them to legacy analysis.
                if is_own_book_key(str(f.get("alert_key") or "")):
                    continue
                score = float(f["score"])
                total = float(f["total"])
                if is_stage_research_row(str(f.get("alert_key") or ""), score, total):
                    continue            # placeholder score of the old separate retest stage, not a confluence score
                if total <= 0:
                    continue
                entry_ts = int(f.get("entry_ts", 0))
                # FIX #1: entries without timestamps (0) must also be filtered out
                if cutoff is not None and (not entry_ts or entry_ts < cutoff):
                    continue
                pair = f.get("pair", "?")
                alert_key = f.get("alert_key", "?")
                dedup_key = (pair, alert_key, entry_ts)
                if entry_ts and dedup_key in seen_keys:
                    continue
                if entry_ts:
                    seen_keys.add(dedup_key)

                votes_raw = f.get("votes")
                try:
                    votes = json.loads(votes_raw) if votes_raw else None
                except (TypeError, ValueError):
                    votes = None

                context_raw = f.get("context")
                try:
                    row_context = json.loads(context_raw) if context_raw else None
                except (TypeError, ValueError):
                    row_context = None

                mae = _to_opt_float(f, "mae")
                mfe = _to_opt_float(f, "mfe")

                # ── Three-metric fields (backward compatible with old rows) ──
                close_win_raw = f.get("close_win")
                mfe_win_raw = f.get("mfe_win")
                mae_loss_raw = f.get("mae_loss")
                tp_first_raw = f.get("tp_first")

                base_win = f.get("win") == "1"
                close_win_val = (close_win_raw == "1") if close_win_raw else base_win
                mfe_win_val = (mfe_win_raw == "1") if mfe_win_raw else None
                mae_loss_val = (mae_loss_raw == "1") if mae_loss_raw else None
                tp_first_val = (
                    True if tp_first_raw == "1"
                    else False if tp_first_raw == "0"
                    else None
                )

                # ── R:R and Bonus fields (backward compatible) ──
                bonus_win_raw = f.get("bonus_win")
                bonus_win_val = (bonus_win_raw == "1") if bonus_win_raw else False
                rr_achieved_val = _to_opt_float(f, "rr_achieved") or 0.0

                win_weight_parsed = _to_opt_float(f, "win_weight")
                win_weight_val = win_weight_parsed if win_weight_parsed is not None else (1.0 if base_win else 0.0)

                parsed.append({
                    "pair": pair,
                    "alert_key": alert_key,
                    "direction": f.get("direction", "?"),
                    "score": score,
                    "total": total,
                    "conf_pct": score / total * 100.0,
                    "win": base_win,
                    "pct_move": float(f.get("pct_move", 0.0)),
                    "entry_ts": entry_ts,
                    "session": f.get("session", "unknown"),
                    "mae": mae,
                    "mfe": mfe,
                    "votes": votes,
                    "context": row_context,
                    # ── Three-metric fields ──
                    "close_win": close_win_val,
                    "mfe_win": mfe_win_val,
                    "mae_loss": mae_loss_val,
                    "tp_first": tp_first_val,
                    "outcome_reason": f.get("outcome_reason", "unknown"),
                    # ── R:R and Bonus fields ──
                    "bonus_win": bonus_win_val,
                    "rr_achieved": rr_achieved_val,
                    "win_weight": win_weight_val,
                    "signal_price": _to_opt_float(f, "signal_price"),
                    "fill_price": _to_opt_float(f, "fill_price"),
                    "fees_paid_pct": _to_opt_float(f, "fees_paid_pct"),
                    "net_pnl_pct": _to_opt_float(f, "net_pnl_pct"),
                    "realized_cost_pct": _to_opt_float(f, "realized_cost_pct"),
                    **coerce_path_fields(f),
                    "adx_val": _to_opt_float(f, "adx_val"), 
                    "effective_score": _to_opt_float(f, "effective_score"),
                    "effective_required": _to_opt_float(f, "effective_required"),
                    "macro_multiplier": _to_opt_float(f, "macro_multiplier"),
                    "cluster_penalty": _to_opt_float(f, "cluster_penalty"),
                    # Shadow stream entries carry it as a top-level field (the file
                    # archive does too); only some rows also embed it in `context`.
                    "rejection_reason": (row_context or {}).get("rejection_reason") or f.get("rejection_reason") or None,
                    "cooldown_active": str(f.get("cooldown_active", "")).lower() in ("1", "true"),
                    "recorded_active": str(f.get("recorded_active", "")).lower() in ("1", "true"),
                    # earliest moment the outcome was knowable (hit candle / horizon end); None on older rows
                    "closed_candle_ts": _to_opt_float(f, "closed_candle_ts"),
                })
            except (KeyError, ValueError) as e:
                logging.getLogger("macd_bot").debug(f"Brain: dropping malformed outcome row: {e}")
                continue
        if str(getattr(cfg, "OUTCOME_COST_MODEL", "flat")) == "flat":
            recost_rows(parsed, (float(cfg.BRAIN_FEE_PCT) + float(cfg.BRAIN_SLIPPAGE_PCT)) * 2 * 100.0)
        if str(getattr(cfg, "OUTCOME_PRIMARY_METRIC", "mfe")) == "net_pnl_pct":
            from threshold_stats import relabel_rows_by_net_pnl
            relabel_rows_by_net_pnl(parsed, (float(cfg.BRAIN_FEE_PCT) + float(cfg.BRAIN_SLIPPAGE_PCT)) * 2 * 100.0)
        return parsed

    async def _get_rows(self) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Load real and shadow outcome rows. Default: Redis streams.
        Override in subclasses to read from file archives instead."""
        sample_size = getattr(cfg, "BRAIN_REPORT_STREAM_SAMPLE", 5000)
        window_days = getattr(cfg, "BRAIN_ANALYSIS_WINDOW_DAYS", 30)

        long_sample = getattr(cfg, "BRAIN_LONG_WINDOW_STREAM_SAMPLE", 15000)
        fetch_size = max(sample_size, long_sample)

        real_raw, shadow_raw = await asyncio.gather(
            self._read_stream(RedisKeyPrefix.OUTCOME_LOG_STREAM, fetch_size),
            self._read_stream(RedisKeyPrefix.SHADOW_LOG_STREAM, sample_size),
        )

        self._cached_real_raw = real_raw  # consumed by _get_layered_window_rows

        real_rows = self._parse_rows(real_raw, window_days=window_days)
        shadow_rows = self._parse_rows(shadow_raw, window_days=window_days)

        return real_rows, shadow_rows

    async def _load_elliott_rows(self) -> List[Dict[str, Any]]:
        """Delivered Elliott outcome rows. The Redis-stream path keeps none (legacy analysis
        skips them); BrainEnhanced reads them from the file archive."""
        return []

    async def _get_layered_window_rows(self) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Real-outcome rows for the recent/medium/long-history comparison
        (layered_window_analysis). Medium and long are chronological
        supersets of recent, not separate populations, so this re-filters
        the raw rows already fetched by _get_rows() at
        max(sample_size, long_sample) three ways in Python, instead of
        hitting Redis again."""
        recent_days = getattr(cfg, "BRAIN_ANALYSIS_WINDOW_DAYS", 30)
        medium_days = getattr(cfg, "BRAIN_MEDIUM_WINDOW_DAYS", 90)
        long_days = getattr(cfg, "BRAIN_LONG_WINDOW_DAYS", 180)

        raw = self._cached_real_raw     
        if raw is None:

            # Fallback: _get_rows() wasn't called first this cycle.
            long_sample = getattr(cfg, "BRAIN_LONG_WINDOW_STREAM_SAMPLE", 15000)
            raw = await self._read_stream(
                RedisKeyPrefix.OUTCOME_LOG_STREAM,
                long_sample,
            )

        recent_rows = self._parse_rows(raw, window_days=recent_days)
        medium_rows = self._parse_rows(raw, window_days=medium_days)
        long_rows = self._parse_rows(raw, window_days=long_days)

        return recent_rows, medium_rows, long_rows

    async def _check_cusum_drift(self, real_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Run CUSUM over rows per alert_key, but only the ones not already
        fed in a previous report cycle — real_rows is a rolling window read
        fresh every run, so without a watermark the same trades would be
        replayed into the persisted detector state every cycle."""
        drift_alerts: List[Dict[str, Any]] = []
        by_alert: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in real_rows:
            by_alert[r["alert_key"]].append(r)

        if not by_alert:
            return drift_alerts

        audit = get_audit()
        # ONE pipelined read for every key's watermark + persisted state
        # (was 2-4 sequential round-trips per key). None = read failed:
        # skip the update rather than replay history from a fake 0 watermark.
        bulk = await self.sdb.load_cusum_bulk(list(by_alert))
        if bulk is None:
            audit.record_analysis(
                "cusum", HealthStatus.UNAVAILABLE,
                detail="Redis read failed — CUSUM update skipped this cycle",
            )
            return drift_alerts

        def _rid(r: Dict[str, Any]) -> str:
            # Outcome identity. Different pairs share an entry_ts and can
            # resolve in different runs, so a timestamp-only watermark would
            # silently drop the late ones.
            return f"{r.get('pair', '')}|{int(r.get('entry_ts', 0) or 0)}"

        to_save: List[Tuple[str, Dict[str, Any], int]] = []
        _cusum_ref = float(getattr(cfg, "BRAIN_CUSUM_TARGET_WR", 0.40))
        _cusum_delta = float(getattr(cfg, "BRAIN_CUSUM_DRIFT_DELTA", 0.15))
        _cusum_h = float(getattr(cfg, "BRAIN_CUSUM_THRESHOLD", 8.0))
        for alert_key, rows in by_alert.items():
            watermark, saved = bulk[alert_key]
            if alert_key not in self._cusum_detectors:
                _det = (
                    CUSUMDetector.from_dict(saved) if saved else CUSUMDetector(
                        target_wr=_cusum_ref, drift_delta=_cusum_delta, threshold=_cusum_h,
                    )
                )
                if (abs(_det.mu - _cusum_ref) > 1e-9 or abs(_det.delta - _cusum_delta) > 1e-9
                        or abs(_det.h - _cusum_h) > 1e-9):
                    # Persisted state was built with the old settings (55% reference,
                    # h=2): re-base once and clear the accumulated alarm.
                    _det.mu, _det.delta, _det.h = _cusum_ref, _cusum_delta, _cusum_h
                    _det.s_pos = 0.0
                    _det.s_neg = 0.0
                self._cusum_detectors[alert_key] = _det
            det = self._cusum_detectors[alert_key]
            in_window = {_rid(r) for r in rows if r.get("entry_ts", 0)}
            seen_saved = (saved or {}).get("seen")
            if isinstance(seen_saved, list):
                seen = set(seen_saved)
                new_rows = [
                    r for r in rows
                    if r.get("entry_ts", 0) and _rid(r) not in seen
                ]
            else:
                # Legacy state without a seen-list: apply the old watermark
                # rule once and treat everything at or below it as consumed.
                seen = {
                    _rid(r) for r in rows
                    if 0 < r.get("entry_ts", 0) <= watermark
                }
                new_rows = [r for r in rows if r.get("entry_ts", 0) > watermark]
            rows_sorted = sorted(new_rows, key=lambda r: r.get("entry_ts", 0))

            # ── AUDIT: watermark sanity vs the data actually loaded ──
            wm_warning = audit.validate_cusum_watermark(
                alert_key=alert_key,
                watermark=watermark,
                newest_row_ts=max(r.get("entry_ts", 0) for r in rows),
                rows_consumed=len(rows_sorted),
                state_n=det.n,
            )
            if wm_warning:
                drift_alerts.append({
                    "type": "cusum_watermark_anomaly",
                    "severity": "medium",
                    "alert": alert_key,
                    "message": f"⚠️ {wm_warning}",
                })
            if not rows_sorted:
                continue

            last_consumed = watermark
            consumed: List[str] = []
            was_alarm = det.s_neg > det.h
            crossed_n: Optional[int] = None
            crossed_s: float = 0.0
            for r in rows_sorted:
                last_consumed = max(last_consumed, r.get("entry_ts", 0))
                consumed.append(_rid(r))
                # Deliberately binary: CUSUM detects edge DECAY. s_neg only
                # accumulates on losses (x < mu), so bonus-weighting wins
                # cannot change decay detection — keep raw win/loss here.
                # Every new outcome is consumed, even after the alarm fires:
                # stopping at the first drifted row fed the detector one
                # outcome per report cycle, so the alarm (and the patch freeze
                # that follows it) outlived a real recovery by weeks.
                if det.update(r["win"]) and crossed_n is None and not was_alarm:
                    crossed_n, crossed_s = det.n, det.s_neg
            if det.s_neg > det.h:
                # Alarm active at the end of this cycle (new or continuing).
                _n_at = crossed_n if crossed_n is not None else det.n
                _s_at = crossed_s if crossed_n is not None else det.s_neg
                drift_alerts.append({
                    "type": "cusum_drift",
                    "severity": "high",
                    "alert": alert_key,
                    "n": _n_at,
                    "s_neg": _s_at,
                    "h": det.h,
                    "message": (
                        f"🚨 CUSUM EDGE DECAY on {alert_key}: "
                        f"drift detected after {_n_at} outcomes "
                        f"(s_neg={_s_at:.2f} > h={det.h:.1f}). "
                        "All config patches FROZEN for this alert while the alarm lasts. "
                        "Manual review required."
                    ),
                })
            elif crossed_n is not None or was_alarm:
                # Not a "cusum_drift" item on purpose: that type freezes patches.
                drift_alerts.append({
                    "type": "cusum_recovered",
                    "severity": "medium",
                    "alert": alert_key,
                    "n": det.n,
                    "s_neg": det.s_neg,
                    "h": det.h,
                    "message": (
                        f"✅ CUSUM alarm on {alert_key} is clear after {det.n} outcomes "
                        f"(s_neg={det.s_neg:.2f} ≤ h={det.h:.1f}); patch freeze lifted."
                        + (f" It crossed the limit at outcome {crossed_n} within this cycle."
                           if crossed_n is not None else "")
                    ),
                })
            _st = det.to_dict()
            # Keep only ids still inside the analysis window, plus what was
            # consumed just now, so the list stays bounded.
            _st["seen"] = sorted((seen & in_window) | set(consumed))
            to_save.append((alert_key, _st, last_consumed))
        await self.sdb.save_cusum_bulk(to_save)
        return drift_alerts

    @staticmethod
    def _reenable_evidence(alert_key: str, shadow_rows: List[Dict[str, Any]], disabled_at: Optional[float], now_ts: float) -> Tuple[bool, Dict[str, Any]]:
        """Decide whether a brain-disabled alert key has earned re-enabling.

        Evidence must be FRESH: shadow outcomes tagged "brain_disabled",
        recorded after the disable. A disabled key produces no real outcomes,
        and its pre-disable rows only lose weight under recency decay (which
        widens the confidence interval and would otherwise let it drift back
        to "viable" with no new information).

        Rules (all must hold): cool-down elapsed; at least
        BRAIN_REENABLE_MIN_NEW_SAMPLES de-clustered outcomes; Wilson lower
        bound of the win rate >= BRAIN_REENABLE_MIN_WR_LO; and net EV > 0.
        Returns (ok, detail); detail always carries the reason and counts."""
        cooldown_h = float(getattr(cfg, "BRAIN_REENABLE_COOLDOWN_HOURS", 72))
        min_new = int(getattr(cfg, "BRAIN_REENABLE_MIN_NEW_SAMPLES", 30))
        min_lo = float(getattr(cfg, "BRAIN_REENABLE_MIN_WR_LO", 0.40))
        detail: Dict[str, Any] = {"n": 0, "needed": min_new}
        if disabled_at is not None and (now_ts - disabled_at) < cooldown_h * 3600.0:
            detail["reason"] = f"cool-down: {(now_ts - disabled_at) / 3600.0:.0f}h of {cooldown_h:.0f}h"
            return False, detail
        rows = [
            r for r in shadow_rows
            if r.get("alert_key") == alert_key
            and r.get("rejection_reason") == "brain_disabled"
            and (disabled_at is None or r["entry_ts"] > disabled_at)
        ]
        # De-cluster: outcomes overlapping within one horizon are not independent
        # evidence, so keep at most one per pair per OUTCOME_LOOKAHEAD_CANDLES.
        gap = int(getattr(cfg, "OUTCOME_LOOKAHEAD_CANDLES", 12)) * 900
        kept: List[Dict[str, Any]] = []
        last_kept: Dict[str, float] = {}
        for r in sorted(rows, key=lambda x: x["entry_ts"]):
            if r["entry_ts"] - last_kept.get(r["pair"], float("-inf")) >= gap:
                kept.append(r)
                last_kept[r["pair"]] = r["entry_ts"]
        n = len(kept)
        detail["n"] = n
        if n < min_new:
            detail["reason"] = f"waiting for evidence: {n}/{min_new} independent outcomes"
            return False, detail
        wins = sum(1 for r in kept if r["win"])
        lo, hi, _ = engine.wilson_ci(wins, n)
        ev = engine.ev_and_kelly_for(kept)[0]
        detail.update(wr=wins / n, lo=lo, hi=hi, ev=ev)
        if lo < min_lo:
            detail["reason"] = f"win-rate lower bound {lo:.0%} below {min_lo:.0%}"
            return False, detail
        if ev <= 0:
            detail["reason"] = f"net EV {ev:+.3f}%/trade is not positive"
            return False, detail
        detail["reason"] = "evidence sufficient"
        return True, detail

    def _is_alert_frozen(self, alert_key: str, drift_alerts: List[Dict]) -> bool:
        return any(
            d.get("alert") == alert_key and d["type"] == "cusum_drift"
            for d in drift_alerts
        )

    # ── Recommendations ───────────────────────���─────────────────────────────
    async def generate_recommendations(self) -> Dict[str, Any]:
        """Build the full recommendation set: per-alert verdicts, a confluence
        threshold suggestion, shadow-mode insight, and a machine-readable
        config patch."""
        return await _baseline.build_baseline_recommendations(self)
    # ── Report generation / delivery ───────────────────────────────────────
    async def _next_run_count(self) -> Optional[int]:
        """Persisted run counter (Redis INCR) — safe across cron restarts."""
        if self.sdb.degraded or not self.sdb._redis:
            logging.getLogger("macd_bot").warning(
                "Brain run counter skipped: Redis is degraded or unavailable "
                "— brain report will not fire this run."
            )
            return None
        try:
            result = await self.sdb._safe_redis_op(             
                lambda: _rc(self.sdb._redis).incr(RedisKeyPrefix.BRAIN_RUN_COUNTER),
                2.0, "brain_run_counter",
            )

            if result is None:
                logging.getLogger("macd_bot").warning(
                    "Brain run counter INCR returned None (Redis op likely timed out) "
                    "— brain report will not fire this run."
                )
            return result

        except Exception as e:
            logging.getLogger("macd_bot").warning(f"Brain run counter INCR failed: {e} — brain report will not fire this run.")
            return None

    async def _rollback_run_count(self) -> None:
        """Undo the INCR from _next_run_count when report generation fails,
        so the next run retries this slot instead of waiting a full
        BRAIN_REPORT_INTERVAL_RUNS."""
        if self.sdb.degraded or not self.sdb._redis:
            return
        try:
            await self.sdb._safe_redis_op(
                lambda: _rc(self.sdb._redis).decrby(RedisKeyPrefix.BRAIN_RUN_COUNTER, 1),
                2.0, "brain_run_counter_rollback",
            )
        except Exception as e:
            logging.getLogger("macd_bot").warning(
                f"Brain run-counter rollback failed after a report error: {e} — "
                "the counter may now be off by one, which can skew when the "
                "next report is due"
            )

    @staticmethod
    def _truncate_telegram(lines: List[str], limit: int = 4000) -> str:
        """Telegram hard-caps messages at 4096 chars. Stay well under that
        and note how much was cut rather than letting the send fail outright."""
        msg = "\n".join(lines)
        if len(msg) <= limit:
            return msg
        truncated = msg[:limit]
        last_newline = truncated.rfind("\n")
        if last_newline > 0:
            truncated = truncated[:last_newline]
        # FIX #2: don't leave an unclosed markdown code block
        if truncated.count("```") % 2 == 1:
            truncated += "\n```"
        cut_chars = len(msg) - len(truncated)
        return truncated + escape_markdown_v2(
            f"\n… (truncated, {cut_chars} more characters)"
        )
        
    async def maybe_generate_report(self, pairs: List[str], telegram_queue: Any, logger_run: logging.Logger) -> None:
        """Increment the persisted run counter; if the report interval has
        elapsed, generate and send the analysis report."""
        # FIX #4: guard against zero/negative interval
        interval = getattr(cfg, "BRAIN_REPORT_INTERVAL_RUNS", 48)
        if interval <= 0:
            logger_run.warning("BRAIN_REPORT_INTERVAL_RUNS is <= 0, disabling brain reports.")
            return

        # FIX #7: self-guard
        if not getattr(cfg, "ENABLE_BRAIN", True):
            return

        if not cfg.ENABLE_WIN_RATE_FILTER:
            logger_run.warning(
                "ENABLE_BRAIN is on but ENABLE_WIN_RATE_FILTER is off — brain has no data source, skipping report."
            )
            return
        
        if getattr(cfg, "DRY_RUN_MODE", False):
            logger_run.info("DRY_RUN_MODE is on — skipping brain report (outcome data would be synthetic).")
            return

        # Alert-only run: only a few days of archive were checked out, so
        # analysing it would produce a misleading report. Return BEFORE
        # _next_run_count() so the counter is not consumed either.
        if getattr(cfg, "BRAIN_ARCHIVE_SHALLOW", False):
            logger_run.debug("Brain: shallow archive this run — report deferred to the full-archive run.")
            return

        run_count = await self._next_run_count()

        if run_count is None or run_count % interval != 0:
            return

        try:
            await self._deliver_report(pairs, telegram_queue, logger_run)
        except (Exception, asyncio.CancelledError):
            # CancelledError is what the Brain-report time budget (asyncio.wait_for in
            # run_once) raises inside this coroutine. It is not an Exception, so the
            # slot used to stay consumed and the next report waited a full interval.
            await self._rollback_run_count()
            raise

    async def send_report_now(self, pairs: List[str], telegram_queue: Any, logger_run: logging.Logger) -> bool:
        if not getattr(cfg, "ENABLE_BRAIN", True):
            logger_run.warning("ENABLE_BRAIN is off — skipping on-demand brain report.")
            return True

        if not cfg.ENABLE_WIN_RATE_FILTER:
            logger_run.warning(
                "ENABLE_BRAIN is on but ENABLE_WIN_RATE_FILTER is off — "
                "brain has no data source, skipping report."
            )
            return True

        if getattr(cfg, "DRY_RUN_MODE", False):
            logger_run.info("DRY_RUN_MODE is on — skipping brain report (outcome data would be synthetic).")
            return True

        if getattr(cfg, "BRAIN_ARCHIVE_SHALLOW", False):
            logger_run.warning("Brain report requested but this run has a shallow archive checkout — skipping.")
            return True

        return await self._deliver_report(pairs, telegram_queue, logger_run)

    async def _deliver_report(self, pairs: List[str], telegram_queue: Any, logger_run: logging.Logger) -> bool:
        """Hook: which report path to invoke once the self-guards in
        maybe_generate_report()/send_report_now() have passed. Subclasses
        override this instead of re-implementing those guards."""
        return await self._generate_and_send(pairs, telegram_queue, logger_run)

    def _build_full_markdown_report(self, recs: Dict[str, Any]) -> str:
        """Full, untruncated report — no Telegram char budget, no top-N slicing.
        This is what the Telegram message's 'full detail' pointer refers to."""
        cc = recs.get("current_config", {})
        ai = recs.get("ai_metrics", {})
        out = [
            f"# Brain Report — {format_ist_time()}",
            "",
            f"Samples: {recs['real_sample_size']} real, {recs['shadow_sample_size']} shadow "
            f"| Gate: Score>={cc.get('CONFLUENCE_MIN_ABS_SCORE')} Pct>={cc.get('CONFLUENCE_MIN_PCT')}%",
        ]
        if ai.get("brier_score") is not None:
            out.append(f"Brier score: {ai['brier_score']:.3f} ({ai.get('brier_status', 'n/a')})")
        if ai.get("net_ev") is not None:
            out.append(f"Net EV: {ai['net_ev']:+.3f}%/trade | Half-Kelly: {ai.get('half_kelly', 0):.1%}")
        out.append("")

        patch = recs.get("config_patch") or []
        if patch:
            out.append("## Suggested Config Changes")
            for p in patch:
                suggested = p.get("suggested")
                if isinstance(suggested, dict):
                    cur = p.get("current") or {}
                    for k, v in suggested.items():
                        out.append(f"- `{p['path']}.{k}`: {cur.get(k, 'n/a')} -> {v}")
                else:
                    out.append(f"- `{p['path']}`: {p.get('current')} -> {suggested}")
            out.append("")

        by_type: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in recs.get("recommendations", []):
            by_type[r["type"]].append(r)

        out.append("## All Findings")
        for rtype, items in sorted(by_type.items(), key=lambda kv: -len(kv[1])):
            out.append(f"### {rtype} ({len(items)})")
            for r in items:
                out.append(f"- **[{r.get('severity', 'n/a')}]** {r['message']}")
            out.append("")

        return "\n".join(out)

    async def _generate_and_send(self, pairs: List[str], telegram_queue: Any, logger_run: logging.Logger) -> bool:
        logger_run.info("Brain generating analysis report...")
        recs = await self.generate_recommendations()
        cc = recs.get("current_config", {})
        ai = recs.get("ai_metrics", {})
        overall_wr = recs.get("overall_win_rate")
        target_wr = cfg.MIN_WIN_RATE

        lines: List[str] = []

        # ── HEADER ──
        lines.append("🧠 *BRAIN REPORT*")
        lines.append(escape_markdown_v2(format_ist_time()))
        lines.append(escape_markdown_v2(
            f"{recs['real_sample_size']} real | {recs['shadow_sample_size']} shadow"
        ))
        lines.append("")

        # ── 📊 HEALTH (compact) ──
        wr_icon = "✅" if (overall_wr or 0) >= target_wr else "⚠️"
        wr_txt = f"{overall_wr:.0%}" if overall_wr is not None else "n/a"
        lines.append(escape_markdown_v2(
            f"📊 WR: {wr_txt} vs {target_wr:.0%} target {wr_icon} | "
            f"Gate: ≥{cc.get('CONFLUENCE_MIN_ABS_SCORE')} / ≥{cc.get('CONFLUENCE_MIN_PCT')}%"
        ))

        health_bits = []
        if ai.get("net_ev") is not None:
            health_bits.append(f"EV {ai['net_ev']:+.3f}%")
        if ai.get("half_kelly") is not None:
            health_bits.append(f"Kelly {ai['half_kelly']:.1%}")
        if ai.get("brier_score") is not None:
            health_bits.append(f"Brier {ai['brier_score']:.3f}")
        if health_bits:
            lines.append(escape_markdown_v2("   " + " | ".join(health_bits)))

        mm = next((r for r in recs["recommendations"] if r["type"] == "three_metric_evaluation"), None)
        if mm:
            lines.append(escape_markdown_v2(
                f"   Close {mm['close_wr']:.0%} | MFE {mm['mfe_wr']:.0%} | "
                f"SL {mm['mae_loss_rate']:.0%} | Clean {mm['clean_win_rate']:.0%}"
            ))
            if mm.get("bonus_rate") is not None:
                lines.append(escape_markdown_v2(
                    f"   Bonus {mm['bonus_rate']:.0%} | RR {mm['avg_rr_achieved']:.2f}R | "
                    f"Wtd WR {mm.get('weighted_wr', 0):.1%}"
                ))
        lines.append("")

        # ── 🔧 REPAIR SHOP ──
        repairs = [r for r in recs["recommendations"] if r["type"] == "repair_shop"]
        if repairs:
            lines.append(f"*🔧 REPAIR SHOP* {escape_markdown_v2(f'({len(repairs)} issues)')}")
            for i, r in enumerate(repairs[:5], 1):
                sev_icon = {"critical": "🚨", "high": "🔴", "medium": "⚠️", "low": "ℹ️"}.get(r["severity"], "•")
                # Compact: first 2 lines only
                msg_lines = r["message"].split("\n")
                compact = msg_lines[0][:120]
                if len(msg_lines) > 1:
                    compact += "\n   " + msg_lines[1].strip()[:100]
                lines.append(f"{escape_markdown_v2(f'{sev_icon} #{i} {compact}')}")
            if len(repairs) > 5:
                lines.append(escape_markdown_v2(f"   +{len(repairs)-5} more"))
            lines.append("")

        # ── 🎯 DO THIS NOW (validated changes only) ──
        patch = recs.get("config_patch") or []
        action_lines = []

        for p in patch:
            note = (p.get("note") or "").lower()
            if "informational" in note:
                continue
            path = p["path"]
            suggested = p.get("suggested")
            if isinstance(suggested, dict):
                cur = p.get("current") or {}
                changed = [(k, cur.get(k, 0), v) for k, v in suggested.items()
                           if abs(v - cur.get(k, 0)) > 0.01]
                if not changed:
                    continue
                changed.sort(key=lambda t: abs(t[2] - t[1]), reverse=True)
                top = ", ".join(f"{k} {c:g}→{s:g}" for k, c, s in changed[:4])
                extra = f" +{len(changed)-4}" if len(changed) > 4 else ""
                action_lines.append(f"• {path}: {top}{extra}")
            else:
                action_lines.append(f"• {path}: {p.get('current')} → {suggested}")

        # Counterfactual best
        counterfactuals = [r for r in recs["recommendations"] if r["type"] == "counterfactual"]
        for r in counterfactuals[:1]:
            action_lines.append(f"• {r['message'][:150]}")

        # Weight optimizer blocked?
        wf_blocked = [r for r in recs["recommendations"] if r["type"] == "weight_optimizer_blocked"]
        for r in wf_blocked[:1]:
            action_lines.append(f"• {r['message'][:150]}")

        if action_lines:
            lines.append("*🎯 DO THIS NOW*")
            for al in action_lines[:6]:
                lines.append(escape_markdown_v2(al))
            lines.append("")

        # ── 🏆 TOP ALERTS ──
        perf = next((r for r in recs["recommendations"] if r["type"] == "per_alert_breakdown"), None)
        alert_data = perf.get("data") if perf else None
        if alert_data:

            from alert_registry import BUY_ALERT_KEYS, SELL_ALERT_KEYS         

            buy_ranked = sorted((t for t in alert_data if t[0] in BUY_ALERT_KEYS), key=lambda t: -t[1])
            sell_ranked = sorted((t for t in alert_data if t[0] in SELL_ALERT_KEYS), key=lambda t: -t[1])
            if buy_ranked or sell_ranked:
                lines.append(escape_markdown_v2(f"🏆 TOP ALERTS (min {getattr(cfg, 'MIN_WIN_RATE_SAMPLE', 20)} trades)"))
                if buy_ranked:
                    lines.append(escape_markdown_v2(
                        "Buy: " + " | ".join(f"{ak} {wr:.0%}({n})" for ak, wr, n, _ in buy_ranked[:2])
                    ))
                if sell_ranked:
                    lines.append(escape_markdown_v2(
                        "Sell: " + " | ".join(f"{ak} {wr:.0%}({n})" for ak, wr, n, _ in sell_ranked[:2])
                    ))
                lines.append("")

        # ── 🤖 AI INSIGHTS ─
        ai_lines = []

        # Synergy / Poison
        synergies = [r for r in recs["recommendations"]
                     if r["type"] == "vote_interaction" and r.get("kind") == "synergy"]
        poisons = [r for r in recs["recommendations"]
                   if r["type"] == "vote_interaction" and r.get("kind") == "poison"]
        for s in synergies[:1]:
            ai_lines.append(f"🔗 {s['message'][:120]}")
        for p in poisons[:1]:
            ai_lines.append(f"☠️ {p['message'][:120]}")

        # Permutation importance
        perm = next((r for r in recs["recommendations"] if r["type"] == "permutation_importance"), None)
        if perm:
            ai_lines.append(f"🤖 {perm['message'][:130]}")

        # Regime
        regime = next((r for r in recs["recommendations"] if r["type"] == "regime_breakdown"), None)
        if regime:
            first_line = regime["message"].split("\n")[0][:130]
            ai_lines.append(f"📊 {first_line}")

        # Weight optimizer confidence
        wopt_rec = next((r for r in recs["recommendations"] if r["type"] == "weight_optimizer"), None)
        if wopt_rec:
            ai_lines.append(f"🧮 {wopt_rec['message'].split(chr(10))[0][:130]}")

        if ai_lines:
            lines.append("*🤖 AI INSIGHTS*")
            for al in ai_lines[:5]:
                lines.append(escape_markdown_v2(al))
            lines.append("")

        # ── ⚠️ CUSUM / FROZEN ──
        cusum_items = [r for r in recs["recommendations"] if r["type"] == "cusum_drift"]
        if cusum_items:
            names = ", ".join(r.get("alert", "?") for r in cusum_items[:7])
            lines.append(escape_markdown_v2(
                f"⚠️ FROZEN (CUSUM drift): {names}. Auto-tuning paused."
            ))
            lines.append("")

        # ── 📉 WEAK / AVOID ─
        disable_alerts = [r for r in recs["recommendations"] if r["type"] == "disable_alert"]
        if disable_alerts:
            lines.append("*📉 UNDERPERFORMING (candidate for disable)*")
            for r in disable_alerts[:3]:
                lines.append(escape_markdown_v2(f"• {r['message'][:130]}"))
            lines.append("")

        # ── AUTO-BLOCK ──
        auto_disabled = [r for r in recs["recommendations"] if r["type"] == "auto_disabled"]
        auto_reenabled = [r for r in recs["recommendations"] if r["type"] == "auto_reenabled"]
        if auto_disabled or auto_reenabled:
            lines.append("*🔒 AUTO-BLOCK*")
            for r in (auto_disabled + auto_reenabled)[:3]:
                icon = "🔴" if r["type"] == "auto_disabled" else "🟢"
                lines.append(f"{icon} {escape_markdown_v2(r['message'][:120])}")
            lines.append("")

        # ── REMAINING FYI (compact, one line each) ──
        shown_types = {
            "repair_shop", "weight_optimizer", "weight_optimizer_blocked",
            "per_alert_breakdown", "vote_interaction", "counterfactual",
            "cusum_drift", "disable_alert", "auto_disabled", "auto_reenabled",
            "three_metric_evaluation", "permutation_importance",
            "dynamic_weights_applied", "parameter_autopsy",
            "config_regression", "config_improvement",
        }
        others = [
            r for r in recs["recommendations"]
            if r["severity"] in ("high", "medium") and r["type"] not in shown_types
        ]
        if others:
            lines.append("*ℹ️ FYI*")
            for r in others[:6]:
                first_line = r["message"].split("\n")[0][:130]
                lines.append(f"• {escape_markdown_v2(first_line)}")
            lines.append("")

        total_recs = recs["recommendation_count"]
        if total_recs == 0:
            lines.append(escape_markdown_v2("No actionable signal yet — accumulating samples."))

        msg = self._truncate_telegram(lines)

        # Persist BEFORE attempting send
        report_key = f"brain_report:{int(time.time())}"
        if self.sdb._redis and not self.sdb.degraded:
            await self.sdb._safe_redis_op(
                lambda: _rc(self.sdb._redis).set(report_key, json_dumps(recs), ex=3 * 86400),
                2.0, f"brain_report_persist:{report_key}",
            )

        try:
            from outcome_storage import save_report
            report_path = save_report(self._build_full_markdown_report(recs))
            logger_run.info(f"🧠 Full brain report written to {report_path}")
        except Exception as e:
            logger_run.warning(f"Failed to write full markdown brain report: {e}")

        send_ok = False
        if telegram_queue:
            try:
                result = await telegram_queue.send(msg)
                if result:
                    send_ok = True
                else:
                    logger_run.warning(f"Brain report Telegram send returned False — persisted at {report_key}.")
            except Exception as e:
                logger_run.warning(f"Brain report Telegram send failed ({e}) — persisted at {report_key}.")

        logger_run.info(
            f"🧠 Brain report {'sent' if send_ok else 'persisted (send failed)'} | "
            f"{len(patch)} patch item(s), {total_recs} total recommendations"
        )
        return send_ok

# Backward-compatible aliases (see BrainCore docstring).
BrainEngine = BaseBrainEngine = BrainCore

# Names moved to other modules, re-exported for backward compatibility.
from brain_helpers import (
    _extract_p_value_for_fdr,
)

__all__ = [
    "escape_markdown_v2",
    "cfg",
    "json_dumps",
    "json_loads",
    "format_ist_time",
    "CONFLUENCE_WEIGHTS",
    "RedisKeyPrefix",
    "RedisStateStore",
    "_rc",
    "engine",
    "CUSUMDetector",
    "StabilityGate",
    "get_audit",
    "HealthStatus",
    "_OVERRIDE_COOLDOWN_PREFIX",
    "CALIBRATION_CURVES_KEY",
    "QUALITY_INPUTS_KEY",
    "KILL_SWITCH_KEY",
    "MARKET_STATE_MODEL_KEY",
    "ML_CALIBRATION_KEY",
    "_resolve_config_path",
    "_hget_int",
    "_to_opt_float",
    "_extract_p_value_for_fdr",
    "BrainCore",
    "BrainEngine",
    "BaseBrainEngine",
]
