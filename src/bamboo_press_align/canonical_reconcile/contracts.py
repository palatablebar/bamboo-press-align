"""Contracts for canonical whole-batch reconciliation after interruption/reordering."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping


@dataclass(frozen=True)
class CanonicalGradeResult:
    """Canonical whole-grade result: one norm fit, one reduction, one optimizer step."""

    char_grade: str
    sample_count: int
    parity_digest: str
    weight_digest: str
    weights: tuple[float, float, float, float, float]
    velocity: tuple[float, float, float, float, float]
    step_index: int
    effective_lr: float
    mean_target_shear_mpa: float
    mean_sq_error: float
    norm_snapshot: Mapping[str, object]

    def to_dict(self) -> dict[str, object]:
        return {
            "char_grade": self.char_grade,
            "sample_count": self.sample_count,
            "parity_digest": self.parity_digest,
            "weight_digest": self.weight_digest,
            "weights": list(self.weights),
            "velocity": list(self.velocity),
            "step_index": self.step_index,
            "effective_lr": self.effective_lr,
            "mean_target_shear_mpa": self.mean_target_shear_mpa,
            "mean_sq_error": self.mean_sq_error,
            "norm_snapshot": dict(self.norm_snapshot),
        }


@dataclass(frozen=True)
class CanonicalReconciliation:
    """Deterministic whole-batch outcome independent of chunking, order, or restart."""

    batch_keys: tuple[str, ...]
    total_samples: int
    grades: tuple[CanonicalGradeResult, ...]
    overall_parity_digest: str
    shuffled_parity_digest: str
    order_independent: bool
    rejected_count: int
    empty_slot_count: int
    stale_count: int
    frame_count: int

    def to_dict(self) -> dict[str, object]:
        return {
            "batch_keys": list(self.batch_keys),
            "frame_count": self.frame_count,
            "total_samples": self.total_samples,
            "rejected_count": self.rejected_count,
            "empty_slot_count": self.empty_slot_count,
            "stale_count": self.stale_count,
            "overall_parity_digest": self.overall_parity_digest,
            "shuffled_parity_digest": self.shuffled_parity_digest,
            "order_independent": self.order_independent,
            "grades": [g.to_dict() for g in self.grades],
        }


@dataclass(frozen=True)
class ReconcileOutcome:
    """Pipeline-level reconciliation receipt including drift vs the previous head."""

    performed: bool
    revision_id: int | None
    reason: str
    matches_previous_head: bool
    weight_max_abs_diff: float
    before_parity_digest: str | None
    canonical: CanonicalReconciliation | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "performed": self.performed,
            "revision_id": self.revision_id,
            "reason": self.reason,
            "matches_previous_head": self.matches_previous_head,
            "weight_max_abs_diff": round(self.weight_max_abs_diff, 12),
            "before_parity_digest": self.before_parity_digest,
            "canonical": self.canonical.to_dict() if self.canonical is not None else None,
        }
