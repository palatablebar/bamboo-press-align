"""End-to-end orchestration pipeline for multi-daylight bamboo hot-press alignment.

The pipeline is the single serving entry used by both the HTTP API and the CLI.
It adds:

* per-carbonization-grade (light/deep) isolated normalization and training;
* empty-slot / stale-sample masking at the unchanged platen submission entry;
* a process-wide operation lock so concurrent out-of-order batches serialize
  without lost commits;
* durable raw batch frames plus :meth:`reconcile_resume`, which replays the
  committed set into the canonical whole-batch result (bit/weight parity with a
  single whole-batch ingestion, including after a service restart);
* policy-driven cross-layer merge planning with numeric rationale and optional
  execution back through :meth:`ingest_batch`.
"""

from __future__ import annotations

import json
import threading
from dataclasses import replace
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from bamboo_press_align.canonical_reconcile import CanonicalReconcileService
from bamboo_press_align.char_grad_scheduler import DEFAULT_INITIAL_WEIGHTS, SchedulerConfig
from bamboo_press_align.char_grad_scheduler.contracts import WeightState
from bamboo_press_align.char_stratum import CharStratumRegistry
from bamboo_press_align.cross_layer_merge import (
    CrossLayerMergePlanner,
    MergePolicy,
    build_batch_profile,
)
from bamboo_press_align.glue_bond_norm import GlueBondNormService, NormConfig
from bamboo_press_align.lamination_wal_db import LaminationWalDbService, LedgerConfig, RevisionRecord
from bamboo_press_align.platen_batch_intake import (
    CHAR_GRADE_LIGHT,
    IntakePolicy,
    PlatenBatchIntakeService,
    PlatenReading,
    coerce_platen_reading,
)
from bamboo_press_align.press_shard_combine import PressShardCombineService, ShardCombineConfig
from bamboo_press_align.void_outlier_fence import VoidFenceConfig, VoidOutlierFenceService


def load_default_config(config_path: Path | None = None) -> dict[str, object]:
    """Load default JSON configuration from config/defaults.json if present."""
    candidate = config_path or (Path(__file__).resolve().parents[2] / "config" / "defaults.json")
    return dict(json.loads(candidate.read_text(encoding="utf-8"))) if candidate.is_file() else {}


class BambooPressPipeline:
    """Coordinates intake, shifted normalization, fixed-point reduction, scheduling, fencing, and WAL."""

    def __init__(self, db_path: str = ":memory:", config: Mapping[str, object] | None = None) -> None:
        cfg = dict(config) if config is not None else load_default_config()
        ic = dict(cfg.get("intake", {}))  # type: ignore[arg-type]
        nc = dict(cfg.get("normalization", {}))  # type: ignore[arg-type]
        cc = dict(cfg.get("shard_combine", {}))  # type: ignore[arg-type]
        sc = dict(cfg.get("scheduler", {}))  # type: ignore[arg-type]
        fc = dict(cfg.get("void_fence", {}))  # type: ignore[arg-type]
        lc = dict(cfg.get("ledger", {}))  # type: ignore[arg-type]
        mc = dict(cfg.get("merge_planner", {}))  # type: ignore[arg-type]

        norm_config = NormConfig(int(nc.get("decimal_precision", 34)), float(nc.get("variance_floor", 1e-12)))
        scheduler_config = SchedulerConfig(
            base_lr=float(sc.get("base_lr", 0.05)),
            momentum=float(sc.get("momentum", 0.7)),
            curing_decay=float(sc.get("curing_decay", 0.08)),
            max_grad_norm=float(sc.get("max_grad_norm", 4.0)),
            l2_regularization=float(sc.get("l2_regularization", 0.001)),
        )
        combine_config = ShardCombineConfig(int(cc.get("fixed_scale_exp", 11)))

        self._intake = PlatenBatchIntakeService(
            IntakePolicy(
                shard_count=int(ic.get("shard_count", 4)),
                allow_duplicate_billets=bool(ic.get("allow_duplicate_billets", False)),
                stale_max_age_ms=(None if ic.get("stale_max_age_ms") is None else int(ic["stale_max_age_ms"])),
                min_resin_formula_rev=(
                    None
                    if ic.get("min_resin_formula_rev") is None
                    else int(ic["min_resin_formula_rev"])
                ),
            )
        )
        self._norm_config = norm_config
        self._scheduler_config = scheduler_config
        self._combine_config = combine_config
        self._combiner = PressShardCombineService(combine_config)
        self._strata = CharStratumRegistry(
            norm_config=norm_config,
            scheduler_config=scheduler_config,
            combiner=self._combiner,
            default_grade=CHAR_GRADE_LIGHT,
        )
        # The top-level legacy model surfaces the light-carbonized stratum.
        self._norm = self._strata.require(CHAR_GRADE_LIGHT).norm
        self._scheduler = self._strata.require(CHAR_GRADE_LIGHT).scheduler
        self._fence = VoidOutlierFenceService(
            VoidFenceConfig(
                quarantine_z_threshold=float(fc.get("quarantine_z_threshold", 3.5)),
                drift_warning_threshold=float(fc.get("drift_warning_threshold", 2.2)),
                min_baseline_samples=int(fc.get("min_baseline_samples", 4)),
                temperature_scale=float(fc.get("temperature_scale", 1.0)),
            )
        )
        self._merge_policy = MergePolicy.from_mapping(mc)
        resolved_db = db_path or str(lc.get("db_path", ":memory:"))
        self._db = LaminationWalDbService(LedgerConfig(resolved_db, int(lc.get("busy_timeout_ms", 5000))))
        # Serializes the read-compute-commit critical section for in-process
        # concurrent submissions (ThreadingHTTPServer and worker pools).
        self._op_lock = threading.RLock()

        empty_agg = self._combiner.empty_aggregate("genesis")
        head = self._db.initialize_genesis(
            self._scheduler.state,
            self._norm.baseline_snapshot,
            self._fence.snapshot_state(),
            empty_agg,
            self._combiner.summarize(empty_agg).parity_digest,
            strata_json=self._strata.serialize(),
        )
        self._sync_modules_from_record(head)

    @property
    def merge_policy(self) -> MergePolicy:
        return self._merge_policy

    def _sync_modules_from_record(self, record: RevisionRecord) -> None:
        """Restore light top-level modules and every char stratum from a checkpoint."""
        self._norm.reset_for_revision(record.revision_id, record.norm_snapshot)
        self._scheduler.rollback_to_state(record.weight_state)
        self._fence.restore_state(record.fence_state)
        strata_json = self._db.get_char_strata(record.revision_id)
        if strata_json is not None:
            self._strata.restore(strata_json)
        else:
            # Database written by the pre-stratification snapshot: treat the
            # legacy top-level checkpoint as the light-carbonized stratum.
            self._strata.restore_light_from_record(
                record.weight_state,
                record.norm_snapshot,
                record.cumulative_aggregate,
                record.revision_id,
            )

    def close(self) -> None:
        self._db.close()

    # ------------------------------------------------------------------ intake

    def ingest_batch(
        self,
        batch_key: str,
        readings: Iterable[PlatenReading | Mapping[str, object]],
        expected_revision: int | None = None,
        causal_cutoff_ts_ms: int | None = None,
        freshness_watermark_ts_ms: int | None = None,
        min_resin_formula_rev: int | None = None,
    ) -> dict[str, object]:
        """Run full aligned ingestion, stratified updates, drift gating, and WAL commit.

        The platen submission entry is the only write path: spacer pads, empty
        slots, non-finite frames, future cycles, stale samples, and duplicate
        identities are masked by ``PlatenBatchIntakeService`` before training.
        When ``expected_revision`` is omitted the call follows the current head
        under the pipeline lock, so concurrent batches never lose commits.
        """
        with self._op_lock:
            return self._ingest_batch_locked(
                batch_key,
                readings,
                expected_revision=expected_revision,
                causal_cutoff_ts_ms=causal_cutoff_ts_ms,
                freshness_watermark_ts_ms=freshness_watermark_ts_ms,
                min_resin_formula_rev=min_resin_formula_rev,
            )

    def _ingest_batch_locked(
        self,
        batch_key: str,
        readings: Iterable[PlatenReading | Mapping[str, object]],
        *,
        expected_revision: int | None,
        causal_cutoff_ts_ms: int | None,
        freshness_watermark_ts_ms: int | None,
        min_resin_formula_rev: int | None,
    ) -> dict[str, object]:
        typed = [coerce_platen_reading(r) for r in readings]
        intake_res = self._intake.ingest(
            typed,
            causal_cutoff_ts_ms=causal_cutoff_ts_ms,
            freshness_watermark_ts_ms=freshness_watermark_ts_ms,
            min_resin_formula_rev=min_resin_formula_rev,
        )
        if not intake_res.valid_readings:
            raise ValueError("No valid finite non-spacer/non-empty platen readings remained after intake filtering")

        head_rev = self._db.current_revision()
        exp_rev = head_rev if expected_revision is None else int(expected_revision)
        head_rec = self._db.get_revision(head_rev)
        next_rev = head_rev + 1

        grade_aggs: list[object] = []
        grade_reports: dict[str, dict[str, object]] = {}
        light_step = None
        try:
            for grade in sorted(intake_res.char_counts):
                grade_rows = tuple(r for r in intake_res.valid_readings if r.char_grade == grade)
                runtime = self._strata.require(grade, revision=head_rev)
                batch_norm = runtime.norm.fit_snapshot(grade_rows, resin_revision=next_rev)
                merged_norm = runtime.norm.merge_snapshots(
                    runtime.norm.baseline_snapshot, batch_norm, next_rev
                )
                probe_weights = runtime.scheduler.lookahead_weights()
                transformed = runtime.norm.transform_readings(grade_rows, snapshot=merged_norm)
                grade_agg = self._combiner.reduce_rows(transformed, probe_weights, f"{batch_key}:{grade}")
                grade_summary = self._combiner.summarize(grade_agg)
                step_res = runtime.scheduler.apply_combined_summary(
                    grade_summary, expected_revision=head_rev, new_revision=next_rev
                )
                runtime.norm.update_baseline(batch_norm)
                runtime.revision = next_rev
                cum_grade = self._combiner.combine_shards(
                    [runtime.cumulative, grade_agg], label=f"rev-{next_rev}:{grade}"
                )
                runtime.cumulative = cum_grade.aggregate
                grade_aggs.append(grade_agg)
                grade_reports[grade] = {
                    "sample_count": len(grade_rows),
                    "weights": list(runtime.scheduler.state.weights),
                    "weight_digest": step_res.weight_digest,
                    "step_index": step_res.step_index,
                    "clipped": step_res.was_clipped,
                    "effective_lr": step_res.effective_lr,
                }
                if grade == CHAR_GRADE_LIGHT:
                    light_step = step_res

            batch_sum = self._combiner.combine_shards(grade_aggs, label=batch_key)
            cum_sum = self._combiner.combine_shards(
                [head_rec.cumulative_aggregate, batch_sum.aggregate], f"rev-{next_rev}"
            )

            fence_dec = self._fence.evaluate_batch(
                batch_sum, head_rev, next_rev, self._combiner.scale
            )
            self._strata.mark_revision(next_rev)
            strata_json = self._strata.serialize()
            payload_json = json.dumps(
                [r.to_dict() for r in typed], sort_keys=True, separators=(",", ":")
            )
            intake_options_json = json.dumps(
                {
                    "causal_cutoff_ts_ms": causal_cutoff_ts_ms,
                    "freshness_watermark_ts_ms": freshness_watermark_ts_ms,
                    "min_resin_formula_rev": min_resin_formula_rev,
                },
                sort_keys=True,
            )
            receipt = self._db.commit_batch(
                batch_key,
                exp_rev,
                intake_res.canonical_digest,
                batch_sum.aggregate,
                cum_sum.aggregate,
                cum_sum.parity_digest,
                self._scheduler.state,
                self._norm.baseline_snapshot,
                self._fence.snapshot_state(),
                payload_json=payload_json,
                intake_options_json=intake_options_json,
                strata_json=strata_json,
            )
            sync_rev = self._db.current_revision() if receipt.replayed else receipt.revision_id
            self._sync_modules_from_record(self._db.get_revision(sync_rev))
        except Exception:
            self._sync_modules_from_record(head_rec)
            raise

        return {
            "batch_key": receipt.batch_key,
            "revision_id": receipt.revision_id,
            "replayed": receipt.replayed,
            "valid_samples": len(intake_res.valid_readings),
            "rejected_samples": len(intake_res.rejected),
            "empty_slot_samples": intake_res.empty_slot_count,
            "spacer_samples": intake_res.spacer_pad_count,
            "stale_samples": intake_res.stale_count + intake_res.stale_resin_rev_count,
            "stale_resin_rev_samples": intake_res.stale_resin_rev_count,
            "non_finite_samples": intake_res.non_finite_count,
            "duplicate_samples": intake_res.duplicate_count,
            "char_counts": dict(intake_res.char_counts),
            "char_grades": grade_reports,
            "stratified": True,
            "batch_parity_digest": batch_sum.parity_digest,
            "cumulative_parity_digest": cum_sum.parity_digest,
            "weight_digest": light_step.weight_digest if light_step is not None else "",
            "updated_weights": list(self._scheduler.state.weights),
            "drift_status": fence_dec.status,
            "quarantined_bays": [q.press_bay for q in self._fence.snapshot_state().quarantined_bays],
        }

    # ------------------------------------------------------- resume / reconcile

    def reconcile_resume(
        self,
        *,
        expected_revision: int | None = None,
        causal_cutoff_ts_ms: int | None = None,
        freshness_watermark_ts_ms: int | None = None,
        verify_shuffle: bool = True,
        write: bool = True,
        reason: str = "canonical_whole_batch_reconcile",
    ) -> dict[str, object]:
        """Replay durable committed frames into the canonical whole-batch model.

        This is the service-interruption continuation entry: after restarting
        against the same SQLite ledger (or after concurrent out-of-order
        arrivals), call this to install the unique result that a single
        whole-batch ingestion would have produced.  When the head already matches
        the canonical result no extra revision is written.
        """
        with self._op_lock:
            frames = self._db.list_committed_payloads()
            head_rev = self._db.current_revision()
            head_rec = self._db.get_revision(head_rev)
            if not frames:
                return {
                    "performed": False,
                    "revision_id": None,
                    "reason": "no_committed_batch_payloads",
                    "matches_previous_head": True,
                    "weight_max_abs_diff": 0.0,
                    "before_parity_digest": head_rec.parity_digest,
                    "canonical": None,
                }

            reconciler = CanonicalReconcileService(
                intake_policy=self._intake.policy,
                norm_config=self._norm_config,
                scheduler_config=self._scheduler_config,
                shard_combine_config=self._combine_config,
            )
            computation = reconciler.compute(
                frames,
                causal_cutoff_ts_ms=causal_cutoff_ts_ms,
                freshness_watermark_ts_ms=freshness_watermark_ts_ms,
                verify_shuffle=verify_shuffle,
            )
            report = computation.report
            canonical_light = computation.grades.get(CHAR_GRADE_LIGHT) or next(
                iter(computation.grades.values())
            )
            old_weights = tuple(self._scheduler.state.weights)
            new_weights = canonical_light.weights
            weight_diff = max(abs(a - b) for a, b in zip(old_weights, new_weights))
            matches = (
                report.overall_parity_digest == head_rec.parity_digest and weight_diff <= 1e-12
            )

            if not write or matches:
                return {
                    "performed": False,
                    "revision_id": head_rev,
                    "reason": "already_canonical" if matches else "write_disabled",
                    "matches_previous_head": matches,
                    "weight_max_abs_diff": weight_diff,
                    "before_parity_digest": head_rec.parity_digest,
                    "canonical": report.to_dict(),
                }

            new_rev = head_rev + 1
            strata_payload: dict[str, object] = {"version": 1, "default_grade": CHAR_GRADE_LIGHT, "grades": {}}
            grade_payloads: dict[str, object] = {}
            for grade, gc in computation.grades.items():
                ws = replace(gc.weight_state, active_revision=new_rev)
                snap = replace(gc.norm_snapshot, resin_revision=new_rev)  # type: ignore[arg-type]
                grade_payloads[grade] = {
                    "revision": new_rev,
                    "weight_state": ws.to_dict(),
                    "norm_snapshot": snap.to_dict(),
                    "cumulative_aggregate": gc.aggregate.to_dict(),
                }
            strata_payload["grades"] = grade_payloads
            strata_json = json.dumps(strata_payload, sort_keys=True, separators=(",", ":"))

            light_ws = replace(canonical_light.weight_state, active_revision=new_rev)
            light_snap = replace(canonical_light.norm_snapshot, resin_revision=new_rev)  # type: ignore[arg-type]
            exp_rev = head_rev if expected_revision is None else int(expected_revision)
            record = self._db.commit_reconciliation(
                expected_revision=exp_rev,
                cumulative_aggregate=computation.overall_aggregate,
                parity_digest=report.overall_parity_digest,
                weight_state=light_ws,
                norm_snapshot=light_snap,
                fence_state=self._fence.snapshot_state(),
                strata_json=strata_json,
                reason=reason,
            )
            self._sync_modules_from_record(record)
            return {
                "performed": True,
                "revision_id": record.revision_id,
                "reason": reason,
                "matches_previous_head": False,
                "weight_max_abs_diff": weight_diff,
                "before_parity_digest": head_rec.parity_digest,
                "canonical": report.to_dict(),
                "current_revision": record.revision_id,
                "updated_weights": list(self._scheduler.state.weights),
                "cumulative_parity_digest": record.parity_digest,
            }

    # Aliases matching the operational vocabulary in the task brief.
    def resume(self, **kwargs: object) -> dict[str, object]:
        return self.reconcile_resume(**kwargs)  # type: ignore[arg-type]

    def reconcile(self, **kwargs: object) -> dict[str, object]:
        return self.reconcile_resume(**kwargs)  # type: ignore[arg-type]

    def align_to_whole_batch(self, **kwargs: object) -> dict[str, object]:
        return self.reconcile_resume(**kwargs)  # type: ignore[arg-type]

    # ------------------------------------------------------------- revocation

    def revoke_batch(
        self, batch_key: str, reason: str = "late_billet_revocation", expected_revision: int | None = None
    ) -> dict[str, object]:
        """Retract a committed batch and re-align the remaining set canonically."""
        with self._op_lock:
            head_rev = self._db.current_revision()
            exp_rev = head_rev if expected_revision is None else int(expected_revision)
            head_rec = self._db.get_revision(head_rev)
            batch_agg, status, _ = self._db.get_commit_aggregate(batch_key)
            if status != "committed":
                from bamboo_press_align.lamination_wal_db import LedgerConflictError

                raise LedgerConflictError(f"Batch key {batch_key!r} is not currently committed")

            remaining_frames = [
                frame for frame in self._db.list_committed_payloads() if frame["batch_key"] != batch_key
            ]
            new_rev = head_rev + 1
            if remaining_frames:
                computation = CanonicalReconcileService(
                    intake_policy=self._intake.policy,
                    norm_config=self._norm_config,
                    scheduler_config=self._scheduler_config,
                    shard_combine_config=self._combine_config,
                ).compute(remaining_frames, verify_shuffle=False)
                updated_sum_agg = computation.overall_aggregate
                updated_digest = computation.overall_parity_digest
                canonical_light = computation.grades.get(CHAR_GRADE_LIGHT) or next(
                    iter(computation.grades.values())
                )
                light_ws = replace(canonical_light.weight_state, active_revision=new_rev)
                light_snap = replace(canonical_light.norm_snapshot, resin_revision=new_rev)  # type: ignore[arg-type]
                grade_payloads: dict[str, object] = {}
                for grade, gc in computation.grades.items():
                    ws = replace(gc.weight_state, active_revision=new_rev)
                    snap = replace(gc.norm_snapshot, resin_revision=new_rev)  # type: ignore[arg-type]
                    grade_payloads[grade] = {
                        "revision": new_rev,
                        "weight_state": ws.to_dict(),
                        "norm_snapshot": snap.to_dict(),
                        "cumulative_aggregate": gc.aggregate.to_dict(),
                    }
                strata_json = json.dumps(
                    {"version": 1, "default_grade": CHAR_GRADE_LIGHT, "grades": grade_payloads},
                    sort_keys=True,
                    separators=(",", ":"),
                )
            else:
                empty_agg = self._combiner.empty_aggregate(f"after-revoke-{batch_key}")
                updated_sum_agg = empty_agg
                updated_digest = self._combiner.summarize(empty_agg).parity_digest
                genesis_ws = WeightState(
                    DEFAULT_INITIAL_WEIGHTS,
                    (0.0, 0.0, 0.0, 0.0, 0.0),
                    0,
                    new_rev,
                )
                empty_norm = GlueBondNormService(self._norm_config).baseline_snapshot
                light_ws = genesis_ws
                light_snap = replace(empty_norm, resin_revision=new_rev)
                strata_json = json.dumps(
                    {
                        "version": 1,
                        "default_grade": CHAR_GRADE_LIGHT,
                        "grades": {
                            CHAR_GRADE_LIGHT: {
                                "revision": new_rev,
                                "weight_state": light_ws.to_dict(),
                                "norm_snapshot": light_snap.to_dict(),
                                "cumulative_aggregate": empty_agg.to_dict(),
                            }
                        },
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                )

            receipt = self._db.record_revocation(
                batch_key,
                exp_rev,
                reason,
                updated_sum_agg,
                updated_digest,
                light_ws,
                light_snap,
                replace(self._fence.snapshot_state(), active_revision=new_rev),
                strata_json=strata_json,
            )
            self._sync_modules_from_record(self._db.get_revision(receipt.revoked_at_revision))
            return {
                "batch_key": receipt.batch_key,
                "revoked_at_revision": receipt.revoked_at_revision,
                "retracted_samples": receipt.retracted_samples,
                "updated_parity_digest": receipt.updated_parity_digest,
                "reason": receipt.reason,
                "canonical_realignment": bool(remaining_frames),
            }

    def rollback_revision(self, target_revision: int, reason: str = "operator_rollback") -> dict[str, object]:
        """Roll back SQLite WAL head and atomically fence/reset norm, scheduler, and void fence."""
        with self._op_lock:
            receipt = self._db.rollback_to_revision(target_revision=target_revision, reason=reason)
            self._sync_modules_from_record(receipt.restored_record)
            return {
                "previous_revision": receipt.previous_revision,
                "restored_revision": receipt.restored_revision,
                "rolled_back_commit_count": receipt.rolled_back_commit_count,
                "reason": receipt.reason,
                "restored_weights": list(self._scheduler.state.weights),
                "active_quarantined_bays": [q.press_bay for q in self._fence.snapshot_state().quarantined_bays],
                "parity_digest": receipt.restored_record.parity_digest,
            }

    # ----------------------------------------------------------- merge planning

    def _grade_models(self) -> dict[str, tuple[Sequence[float], object]]:
        return {
            rt.char_grade: (rt.scheduler.state.weights, rt.norm.baseline_snapshot)
            for rt in self._strata.all_runtimes()
        }

    def plan_cross_layer_merges(
        self,
        batches: Sequence[Mapping[str, object]] | None = None,
        *,
        from_ledger: bool = False,
        policy: Mapping[str, object] | MergePolicy | None = None,
        execute: bool = False,
    ) -> dict[str, object]:
        """Decide cross-layer merge groups and explain the decision with evidence.

        ``batches`` is the same frame shape accepted by the submission endpoint:
        ``[{"batch_key": ..., "readings": [...], "causal_cutoff_ts_ms": ...}, ...]``.
        When ``execute=True`` every accepted merge group is submitted through
        :meth:`ingest_batch` (the unchanged platen entry); planning alone is a
        dry run.
        """
        planner = CrossLayerMergePlanner(policy)
        frames: list[dict[str, object]] = []
        if from_ledger:
            if execute:
                raise ValueError("Cannot execute merges for already-committed ledger batches (would double count)")
            frames = list(self._db.list_committed_payloads())
        else:
            if not batches:
                raise ValueError("batches must be provided unless from_ledger=True")
            for item in batches:
                if not isinstance(item, Mapping):
                    raise ValueError("Each merge candidate must be a mapping with batch_key and readings")
                frames.append(
                    {
                        "batch_key": str(item.get("batch_key", "")).strip(),
                        "readings": item.get("readings", []),
                        "intake_options": {
                            "causal_cutoff_ts_ms": item.get("causal_cutoff_ts_ms"),
                            "freshness_watermark_ts_ms": (
                                item.get("freshness_watermark_ts_ms")
                                or item.get("as_of_ts_ms")
                                or item.get("now_ts_ms")
                            ),
                            "min_resin_formula_rev": item.get("min_resin_formula_rev"),
                        },
                    }
                )
            if any(not f["batch_key"] for f in frames):
                raise ValueError("Every merge candidate requires a non-empty batch_key")

        profiles = []
        valid_readings_by_key: dict[str, tuple[PlatenReading, ...]] = {}
        for frame in frames:
            options = dict(frame.get("intake_options") or {})
            typed = [coerce_platen_reading(r) for r in frame.get("readings", [])]  # type: ignore[arg-type]
            intake_res = self._intake.ingest(
                typed,
                causal_cutoff_ts_ms=options.get("causal_cutoff_ts_ms")
                if options.get("causal_cutoff_ts_ms") is not None
                else None,
                freshness_watermark_ts_ms=options.get("freshness_watermark_ts_ms")
                if options.get("freshness_watermark_ts_ms") is not None
                else None,
                min_resin_formula_rev=options.get("min_resin_formula_rev")
                if options.get("min_resin_formula_rev") is not None
                else None,
            )
            if intake_res.valid_readings:
                profiles.append(build_batch_profile(frame["batch_key"], intake_res.valid_readings))
                valid_readings_by_key[frame["batch_key"]] = intake_res.valid_readings

        plan = planner.plan(profiles, grade_models=self._grade_models())
        result: dict[str, object] = {"plan": plan.to_dict()}
        if execute:
            executions: list[dict[str, object]] = []
            with self._op_lock:
                for group in plan.groups:
                    if group.decision != "merge":
                        continue
                    merged_rows: list[PlatenReading] = []
                    for key in group.batch_keys:
                        merged_rows.extend(valid_readings_by_key.get(key, ()))
                    receipt = self.ingest_batch(group.merged_batch_key, merged_rows)
                    executions.append(
                        {
                            "group_id": group.group_id,
                            "merged_batch_key": group.merged_batch_key,
                            "member_batch_keys": list(group.batch_keys),
                            "receipt": receipt,
                        }
                    )
            result["executions"] = executions
        return result

    def plan_merges(self, *args: object, **kwargs: object) -> dict[str, object]:
        return self.plan_cross_layer_merges(*args, **kwargs)  # type: ignore[arg-type]

    def get_state(self) -> dict[str, object]:
        """Return current durable ledger head, model parameters, drift fence, and commit history."""
        head_rev = self._db.current_revision()
        rec = self._db.get_revision(head_rev)
        commits = self._db.list_commits()
        return {
            "current_revision": head_rev,
            "journal_mode": self._db.journal_mode(),
            "weight_state": self._scheduler.state.to_dict(),
            "staged_buffer": {
                "staged_batches": self._scheduler.staged_buffer().staged_batches,
                "sample_count": self._scheduler.staged_buffer().sample_count,
            },
            "normalization": self._norm.baseline_snapshot.to_dict(),
            "char_strata": self._strata.to_state_dict(),
            "void_fence": self._fence.snapshot_state().to_dict(),
            "cumulative_sample_count": rec.cumulative_aggregate.sample_count,
            "parity_digest": rec.parity_digest,
            "commit_count": len(commits),
            "commits": commits,
        }
