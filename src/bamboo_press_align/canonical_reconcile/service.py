"""Canonical whole-batch reconciliation: chunk/order/restart-independent training."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Mapping, Sequence

from bamboo_press_align.char_grad_scheduler import CharGradSchedulerService, SchedulerConfig
from bamboo_press_align.glue_bond_norm import GlueBondNormService, NormConfig
from bamboo_press_align.platen_batch_intake import (
    IntakePolicy,
    PlatenBatchIntakeService,
    PlatenReading,
    coerce_platen_reading,
)
from bamboo_press_align.press_shard_combine import PressShardCombineService, ShardCombineConfig
from bamboo_press_align.press_shard_combine.contracts import PlatenShardAggregate
from bamboo_press_align.canonical_reconcile.contracts import CanonicalGradeResult, CanonicalReconciliation


@dataclass(frozen=True)
class GradeCanonical:
    """Runtime objects behind one canonical grade result."""

    grade: str
    readings: tuple[PlatenReading, ...]
    norm_snapshot: object
    weight_state: object
    aggregate: PlatenShardAggregate
    parity_digest: str
    weights: tuple[float, float, float, float, float]
    velocity: tuple[float, float, float, float, float]
    step_index: int
    effective_lr: float
    mean_target_shear_mpa: float
    mean_sq_error: float
    weight_digest: str


@dataclass
class CanonicalComputation:
    """Full canonical computation with both serializable report and durable objects."""

    report: CanonicalReconciliation
    overall_aggregate: PlatenShardAggregate
    overall_parity_digest: str
    grades: dict[str, GradeCanonical] = field(default_factory=dict)
    intake_result: object = None


def _coerce_frame_readings(raw: Sequence[object]) -> list[PlatenReading]:
    return [coerce_platen_reading(item) for item in raw]  # type: ignore[arg-type]


class CanonicalReconcileService:
    """Recompute the single whole-batch aligned result from durable batch frames.

    The computation mirrors the proven six-mode parity path: one shifted moment
    fit per carbonization stratum over the union, one fixed-point reduction with
    the genesis lookahead probe, and one momentum step.  Because integer
    accumulation is associative and the canonical order is fixed, concurrent,
    shuffled, chunked, padded, or resumed inputs all collapse to one digest and
    one weight vector.
    """

    def __init__(
        self,
        intake_policy: IntakePolicy | None = None,
        norm_config: NormConfig | None = None,
        scheduler_config: SchedulerConfig | None = None,
        shard_combine_config: ShardCombineConfig | None = None,
        shuffle_seed: int = 20261211,
    ) -> None:
        self._intake_policy = intake_policy or IntakePolicy()
        self._norm_config = norm_config or NormConfig()
        self._scheduler_config = scheduler_config or SchedulerConfig()
        self._combiner = PressShardCombineService(shard_combine_config or ShardCombineConfig())
        self._shuffle_seed = shuffle_seed

    @property
    def combiner(self) -> PressShardCombineService:
        return self._combiner

    def _compute_grade(
        self, grade: str, readings: Sequence[PlatenReading]
    ) -> GradeCanonical:
        norm = GlueBondNormService(self._norm_config)
        scheduler = CharGradSchedulerService(self._scheduler_config)
        snapshot = norm.fit_snapshot(readings, resin_revision=1)
        transformed = norm.transform_readings(readings, snapshot=snapshot)
        probe = scheduler.lookahead_weights()
        aggregate = self._combiner.reduce_rows(transformed, probe, f"canonical-{grade}")
        summary = self._combiner.summarize(aggregate)
        step = scheduler.apply_combined_summary(summary, expected_revision=0, new_revision=1)
        return GradeCanonical(
            grade=grade,
            readings=tuple(readings),
            norm_snapshot=snapshot,
            weight_state=scheduler.state,
            aggregate=aggregate,
            parity_digest=summary.parity_digest,
            weights=step.updated_weights,
            velocity=scheduler.state.velocity,
            step_index=step.step_index,
            effective_lr=step.effective_lr,
            mean_target_shear_mpa=summary.mean_target_shear_mpa,
            mean_sq_error=summary.mean_sq_error,
            weight_digest=step.weight_digest,
        )

    def _run_union(
        self,
        frames: Sequence[Mapping[str, object]],
        causal_cutoff_ts_ms: int | None,
        freshness_watermark_ts_ms: int | None,
    ) -> tuple[object, dict[str, tuple[PlatenReading, ...]], str]:
        all_readings: list[PlatenReading] = []
        batch_keys: list[str] = []
        for frame in frames:
            key = str(frame.get("batch_key", f"frame-{len(batch_keys)}"))
            batch_keys.append(key)
            raw = frame.get("readings", [])
            if isinstance(raw, (list, tuple)):
                all_readings.extend(_coerce_frame_readings(raw))
            else:
                all_readings.extend(_coerce_frame_readings([raw]))  # type: ignore[list-item]

        intake = PlatenBatchIntakeService(self._intake_policy)
        result = intake.ingest(
            all_readings,
            causal_cutoff_ts_ms=causal_cutoff_ts_ms,
            freshness_watermark_ts_ms=freshness_watermark_ts_ms,
        )
        by_grade: dict[str, list[PlatenReading]] = {}
        for row in result.valid_readings:
            by_grade.setdefault(row.char_grade, []).append(row)
        return result, {g: tuple(rows) for g, rows in sorted(by_grade.items())}, ",".join(batch_keys)

    def compute(
        self,
        frames: Sequence[Mapping[str, object]],
        causal_cutoff_ts_ms: int | None = None,
        freshness_watermark_ts_ms: int | None = None,
        verify_shuffle: bool = True,
    ) -> CanonicalComputation:
        """Compute the canonical whole-batch result for durable frames."""
        if not frames:
            raise ValueError("Cannot reconcile an empty batch set")

        intake_result, by_grade, _ = self._run_union(
            frames, causal_cutoff_ts_ms, freshness_watermark_ts_ms
        )
        if not intake_result.valid_readings:
            raise ValueError("No valid readings remain for canonical reconciliation")

        grade_results: dict[str, GradeCanonical] = {}
        report_grades: list[CanonicalGradeResult] = []
        for grade, rows in by_grade.items():
            gc = self._compute_grade(grade, rows)
            grade_results[grade] = gc
            report_grades.append(
                CanonicalGradeResult(
                    char_grade=grade,
                    sample_count=len(rows),
                    parity_digest=gc.parity_digest,
                    weight_digest=gc.weight_digest,
                    weights=gc.weights,
                    velocity=gc.velocity,
                    step_index=gc.step_index,
                    effective_lr=gc.effective_lr,
                    mean_target_shear_mpa=gc.mean_target_shear_mpa,
                    mean_sq_error=gc.mean_sq_error,
                    norm_snapshot=gc.norm_snapshot.to_dict(),
                )
            )

        grade_aggs = [gc.aggregate for gc in grade_results.values()]
        overall = self._combiner.combine_shards(grade_aggs, label="canonical-whole-batch")
        overall_aggregate = overall.aggregate

        shuffled_digest = overall.parity_digest
        order_independent = True
        if verify_shuffle:
            shuffled_rows = list(intake_result.valid_readings)
            random.Random(self._shuffle_seed).shuffle(shuffled_rows)
            shuffled_by_grade: dict[str, list[PlatenReading]] = {}
            for row in shuffled_rows:
                shuffled_by_grade.setdefault(row.char_grade, []).append(row)
            shuffled_aggs: list[PlatenShardAggregate] = []
            for grade, rows in shuffled_by_grade.items():
                shuffled_aggs.append(self._compute_grade(grade, rows).aggregate)
            shuffled_summary = self._combiner.combine_shards(shuffled_aggs, label="canonical-shuffled")
            shuffled_digest = shuffled_summary.parity_digest
            order_independent = shuffled_digest == overall.parity_digest

        batch_keys = tuple(str(f.get("batch_key", "")) for f in frames)
        report = CanonicalReconciliation(
            batch_keys=batch_keys,
            total_samples=intake_result.sample_count if hasattr(intake_result, "sample_count") else len(intake_result.valid_readings),
            grades=tuple(report_grades),
            overall_parity_digest=overall.parity_digest,
            shuffled_parity_digest=shuffled_digest,
            order_independent=order_independent,
            rejected_count=len(intake_result.rejected),
            empty_slot_count=intake_result.empty_slot_count,
            stale_count=intake_result.stale_count + intake_result.stale_resin_rev_count,
            frame_count=len(frames),
        )
        return CanonicalComputation(
            report=report,
            overall_aggregate=overall_aggregate,
            overall_parity_digest=overall.parity_digest,
            grades=grade_results,
            intake_result=intake_result,
        )
