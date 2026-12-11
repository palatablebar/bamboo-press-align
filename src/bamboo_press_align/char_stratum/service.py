"""Per-carbonization-grade registries: isolated normalization, scheduler, and integer aggregates.

Deep-carbonized (``deep``) and light-carbonized (``light``) slabs run different
thermal regimes.  Keeping an independent norm baseline, momentum scheduler, and
exact fixed-point cumulative aggregate per grade prevents deep slabs from
shifting the light-board glue-strength estimate.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Mapping

from bamboo_press_align.char_grad_scheduler import CharGradSchedulerService, SchedulerConfig
from bamboo_press_align.glue_bond_norm import GlueBondNormService, NormConfig
from bamboo_press_align.platen_batch_intake.contracts import CHAR_GRADE_LIGHT
from bamboo_press_align.press_shard_combine import PressShardCombineService
from bamboo_press_align.press_shard_combine.contracts import PlatenShardAggregate

STRATA_SERIALIZATION_VERSION = 1


@dataclass
class CharStratumRuntime:
    """Mutable runtime state for one carbonization grade."""

    char_grade: str
    norm: GlueBondNormService
    scheduler: CharGradSchedulerService
    cumulative: PlatenShardAggregate
    revision: int = 0

    def summary(self, combiner: PressShardCombineService) -> dict[str, object]:
        digest = combiner.summarize(self.cumulative).parity_digest if self.cumulative.sample_count else ""
        return {
            "char_grade": self.char_grade,
            "sample_count": self.cumulative.sample_count,
            "revision": self.revision,
            "step_index": self.scheduler.state.step_index,
            "weights": list(self.scheduler.state.weights),
            "velocity": list(self.scheduler.state.velocity),
            "parity_digest": digest,
            "normalization_sample_count": self.norm.baseline_snapshot.sample_count,
        }


class CharStratumRegistry:
    """Owns one isolated :class:`CharStratumRuntime` per canonical char grade."""

    def __init__(
        self,
        norm_config: NormConfig | None = None,
        scheduler_config: SchedulerConfig | None = None,
        combiner: PressShardCombineService | None = None,
        default_grade: str = CHAR_GRADE_LIGHT,
    ) -> None:
        self._norm_config = norm_config or NormConfig()
        self._scheduler_config = scheduler_config or SchedulerConfig()
        self._combiner = combiner or PressShardCombineService()
        self._default_grade = default_grade
        self._runtimes: dict[str, CharStratumRuntime] = {}
        self.require(self._default_grade)

    @property
    def default_grade(self) -> str:
        return self._default_grade

    @property
    def combiner(self) -> PressShardCombineService:
        return self._combiner

    def grades(self) -> tuple[str, ...]:
        return tuple(sorted(self._runtimes.keys(), key=lambda g: (g != self._default_grade, g)))

    def get(self, char_grade: str) -> CharStratumRuntime | None:
        return self._runtimes.get(char_grade)

    def require(self, char_grade: str, revision: int = 0) -> CharStratumRuntime:
        grade = char_grade or self._default_grade
        runtime = self._runtimes.get(grade)
        if runtime is None:
            runtime = CharStratumRuntime(
                char_grade=grade,
                norm=GlueBondNormService(self._norm_config),
                scheduler=CharGradSchedulerService(self._scheduler_config, initial_revision=revision),
                cumulative=self._combiner.empty_aggregate(f"stratum-{grade}"),
                revision=revision,
            )
            self._runtimes[grade] = runtime
        return runtime

    def all_runtimes(self) -> tuple[CharStratumRuntime, ...]:
        return tuple(self._runtimes[g] for g in self.grades())

    def mark_revision(self, revision: int) -> None:
        """Label every stratum checkpoint with the global ledger revision.

        A grade that received no samples in a revision keeps its weights but its
        fence revision must still advance with the ledger so a later batch for
        that grade is not rejected as stale after a checkpoint restore.
        """
        from dataclasses import replace

        for runtime in self._runtimes.values():
            runtime.revision = revision
            state = runtime.scheduler.state
            if state.active_revision != revision:
                runtime.scheduler.rollback_to_state(replace(state, active_revision=revision))

    def serialize(self) -> str:
        payload = {
            "version": STRATA_SERIALIZATION_VERSION,
            "default_grade": self._default_grade,
            "grades": {
                grade: {
                    "revision": rt.revision,
                    "weight_state": rt.scheduler.state.to_dict(),
                    "norm_snapshot": rt.norm.baseline_snapshot.to_dict(),
                    "cumulative_aggregate": rt.cumulative.to_dict(),
                }
                for grade, rt in sorted(self._runtimes.items())
            },
        }
        return json.dumps(payload, sort_keys=True, separators=(",", ":"))

    def to_state_dict(self) -> dict[str, object]:
        return {
            "default_grade": self._default_grade,
            "grades": {rt.char_grade: rt.summary(self._combiner) for rt in self.all_runtimes()},
        }

    def restore(self, payload: Mapping[str, object] | str | None) -> None:
        """Restore all stratum runtimes from a serialized checkpoint payload."""
        if payload is None:
            return
        data = json.loads(payload) if isinstance(payload, str) else dict(payload)
        raw_grades = data.get("grades", {})
        if not isinstance(raw_grades, Mapping):
            return
        # Drop runtimes for strata absent from this checkpoint (e.g. after a
        # rollback or a full revocation) while keeping the stable default
        # runtime objects that the pipeline aliases.
        restored_grades = set(str(g) for g in raw_grades.keys())
        for stale_grade in [g for g in list(self._runtimes) if g not in restored_grades and g != self._default_grade]:
            del self._runtimes[stale_grade]
        for grade, item in raw_grades.items():
            if not isinstance(item, Mapping):
                continue
            runtime = self.require(str(grade))
            revision = int(item.get("revision", 0))
            weight_state = None
            if "weight_state" in item:
                from bamboo_press_align.char_grad_scheduler.contracts import WeightState

                weight_state = WeightState.from_dict(item["weight_state"])  # type: ignore[arg-type]
            if weight_state is not None:
                runtime.scheduler.rollback_to_state(weight_state)
            if "norm_snapshot" in item:
                from bamboo_press_align.glue_bond_norm.contracts import NormalizationSnapshot

                snap = NormalizationSnapshot.from_dict(item["norm_snapshot"])  # type: ignore[arg-type]
                runtime.norm.reset_for_revision(revision, snap)
            if "cumulative_aggregate" in item:
                runtime.cumulative = PlatenShardAggregate.from_dict(item["cumulative_aggregate"])  # type: ignore[arg-type]
            runtime.revision = revision

    def restore_light_from_record(
        self,
        weight_state: object,
        norm_snapshot: object,
        cumulative_aggregate: PlatenShardAggregate,
        revision: int,
    ) -> CharStratumRuntime:
        """Bootstrap the default (light) stratum from a legacy top-level revision record."""
        runtime = self.require(self._default_grade)
        runtime.scheduler.rollback_to_state(weight_state)  # type: ignore[arg-type]
        runtime.norm.reset_for_revision(revision, norm_snapshot)  # type: ignore[arg-type]
        runtime.cumulative = cumulative_aggregate
        runtime.revision = revision
        return runtime
