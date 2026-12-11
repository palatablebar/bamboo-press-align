"""Contracts for per-carbonization-grade (light/deep) model stratification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class CharStratumSummary:
    """Read-only view of one carbonization stratum's trained state."""

    char_grade: str
    sample_count: int
    revision: int
    step_index: int
    weights: tuple[float, float, float, float, float]
    velocity: tuple[float, float, float, float, float]
    parity_digest: str
    normalization_sample_count: int

    def to_dict(self) -> dict[str, object]:
        return {
            "char_grade": self.char_grade,
            "sample_count": self.sample_count,
            "revision": self.revision,
            "step_index": self.step_index,
            "weights": list(self.weights),
            "velocity": list(self.velocity),
            "parity_digest": self.parity_digest,
            "normalization_sample_count": self.normalization_sample_count,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "CharStratumSummary":
        w = payload["weights"]
        v = payload["velocity"]
        return cls(
            char_grade=str(payload["char_grade"]),
            sample_count=int(payload["sample_count"]),
            revision=int(payload["revision"]),
            step_index=int(payload["step_index"]),
            weights=(float(w[0]), float(w[1]), float(w[2]), float(w[3]), float(w[4])),  # type: ignore[index]
            velocity=(float(v[0]), float(v[1]), float(v[2]), float(v[3]), float(v[4])),  # type: ignore[index]
            parity_digest=str(payload["parity_digest"]),
            normalization_sample_count=int(payload.get("normalization_sample_count", payload["sample_count"])),
        )
