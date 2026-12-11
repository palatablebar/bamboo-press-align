"""Contracts for policy-driven cross-layer batch merge planning with rationale."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping


@dataclass(frozen=True)
class GradeProfile:
    """Streaming statistics for one char grade inside one candidate micro-batch."""

    char_grade: str
    sample_count: int
    feature_means: tuple[float, float, float, float]
    feature_std: tuple[float, float, float, float]
    tier_set: tuple[int, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "char_grade": self.char_grade,
            "sample_count": self.sample_count,
            "feature_means": list(self.feature_means),
            "feature_std": list(self.feature_std),
            "tier_set": list(self.tier_set),
        }


@dataclass(frozen=True)
class BatchMergeProfile:
    """Compact O(channels) profile used to decide whether batches may be merged."""

    batch_key: str
    sample_count: int
    grades: tuple[GradeProfile, ...]
    tier_set: tuple[int, ...]
    bay_set: tuple[str, ...]
    ts_min_ms: int
    ts_max_ms: int

    @property
    def primary_grade(self) -> str:
        return max(self.grades, key=lambda g: g.sample_count).char_grade if self.grades else "light"

    def grade(self, char_grade: str) -> GradeProfile | None:
        for gp in self.grades:
            if gp.char_grade == char_grade:
                return gp
        return None

    def to_dict(self) -> dict[str, object]:
        return {
            "batch_key": self.batch_key,
            "sample_count": self.sample_count,
            "primary_char_grade": self.primary_grade,
            "grades": [g.to_dict() for g in self.grades],
            "daylight_tiers": list(self.tier_set),
            "press_bays": list(self.bay_set),
            "ts_min_ms": self.ts_min_ms,
            "ts_max_ms": self.ts_max_ms,
        }


@dataclass(frozen=True)
class MergePolicy:
    """Decision bounds for cross-layer merging."""

    max_time_span_ms: int = 3_600_000
    max_group_batches: int = 6
    max_group_samples: int = 4_000
    # Maximum allowed shift of the light-char shear estimate (MPa) caused by a
    # merge relative to keeping the profile's own normalization.
    max_estimate_drift_mpa: float = 0.25
    allow_cross_char: bool = False
    per_batch_fixed_ms: float = 12.0
    drift_scale_floor: float = 1e-6

    @classmethod
    def from_mapping(cls, payload: Mapping[str, object] | None) -> "MergePolicy":
        if not payload:
            return cls()
        int_keys = {"max_time_span_ms", "max_group_batches", "max_group_samples"}
        bool_keys = {"allow_cross_char"}
        float_keys = {"max_estimate_drift_mpa", "per_batch_fixed_ms", "drift_scale_floor"}
        kwargs: dict[str, object] = {}
        for key, value in payload.items():
            if value is None:
                continue
            if key in int_keys:
                kwargs[key] = int(value)
            elif key in bool_keys:
                kwargs[key] = bool(value)
            elif key in float_keys:
                kwargs[key] = float(value)
        return cls(**kwargs)  # type: ignore[arg-type]

    def to_dict(self) -> dict[str, object]:
        return {
            "max_time_span_ms": self.max_time_span_ms,
            "max_group_batches": self.max_group_batches,
            "max_group_samples": self.max_group_samples,
            "max_estimate_drift_mpa": self.max_estimate_drift_mpa,
            "allow_cross_char": self.allow_cross_char,
            "per_batch_fixed_ms": self.per_batch_fixed_ms,
            "drift_scale_floor": self.drift_scale_floor,
        }


@dataclass(frozen=True)
class MergeGroupDecision:
    """One planned merge group (or an explicitly justified keep-separate singleton)."""

    group_id: str
    decision: str  # merge | keep_separate
    batch_keys: tuple[str, ...]
    merged_batch_key: str
    char_grade: str
    daylight_tiers: tuple[int, ...]
    cross_layer: bool
    sample_count: int
    time_span_ms: int
    estimated_drift_mpa: float
    drift_tolerance_mpa: float
    compatibility_score: float
    estimated_time_saved_ms: float
    reason_codes: tuple[str, ...]
    rationale: tuple[str, ...]
    blocking_reasons: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, object]:
        return {
            "group_id": self.group_id,
            "decision": self.decision,
            "batch_keys": list(self.batch_keys),
            "merged_batch_key": self.merged_batch_key,
            "char_grade": self.char_grade,
            "daylight_tiers": list(self.daylight_tiers),
            "cross_layer": self.cross_layer,
            "sample_count": self.sample_count,
            "time_span_ms": self.time_span_ms,
            "estimated_drift_mpa": round(self.estimated_drift_mpa, 6),
            "drift_tolerance_mpa": self.drift_tolerance_mpa,
            "compatibility_score": round(self.compatibility_score, 6),
            "estimated_time_saved_ms": round(self.estimated_time_saved_ms, 3),
            "reason_codes": list(self.reason_codes),
            "rationale": list(self.rationale),
            "blocking_reasons": list(self.blocking_reasons),
        }


@dataclass(frozen=True)
class MergePlan:
    """Complete deterministic cross-layer merge recommendation with evidence."""

    policy: MergePolicy
    groups: tuple[MergeGroupDecision, ...]
    input_batch_count: int
    input_sample_count: int
    merge_group_count: int
    merged_batch_count: int
    total_time_saved_ms: float
    max_light_drift_mpa: float
    char_isolation: Mapping[str, Mapping[str, int]]
    summary: str

    def to_dict(self) -> dict[str, object]:
        return {
            "command": "merge-plan",
            "policy": self.policy.to_dict(),
            "input_batch_count": self.input_batch_count,
            "input_sample_count": self.input_sample_count,
            "merge_group_count": self.merge_group_count,
            "merged_batch_count": self.merged_batch_count,
            "total_time_saved_ms": round(self.total_time_saved_ms, 3),
            "max_light_drift_mpa": round(self.max_light_drift_mpa, 6),
            "char_isolation": {grade: dict(stats) for grade, stats in self.char_isolation.items()},
            "summary": self.summary,
            "groups": [g.to_dict() for g in self.groups],
        }
