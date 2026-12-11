"""Platen batch intake contracts for multi-daylight bamboo hot-press telemetry."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Mapping


FEATURE_NAMES: tuple[str, ...] = (
    "platen_temp_c",
    "hydraulic_mpa",
    "resin_solids_pct",
    "strip_moisture_pct",
)

# Carbonization-depth strata.  Deep-carbonized slabs run a different thermal
# regime and must never move the light-carbonized board estimate.
CHAR_GRADE_LIGHT = "light"
CHAR_GRADE_DEEP = "deep"
CHAR_GRADE_MEDIUM = "medium"
CHAR_GRADES: tuple[str, ...] = (CHAR_GRADE_LIGHT, CHAR_GRADE_MEDIUM, CHAR_GRADE_DEEP)

_CHAR_GRADE_ALIASES: dict[str, str] = {
    "light": CHAR_GRADE_LIGHT,
    "light_char": CHAR_GRADE_LIGHT,
    "lightchar": CHAR_GRADE_LIGHT,
    "light-carbonized": CHAR_GRADE_LIGHT,
    "light_carbonized": CHAR_GRADE_LIGHT,
    "lightcarbonized": CHAR_GRADE_LIGHT,
    "shallow": CHAR_GRADE_LIGHT,
    "shallow_char": CHAR_GRADE_LIGHT,
    "light_carbon": CHAR_GRADE_LIGHT,
    "qian_tan": CHAR_GRADE_LIGHT,
    "qiantan": CHAR_GRADE_LIGHT,
    "浅": CHAR_GRADE_LIGHT,
    "浅炭": CHAR_GRADE_LIGHT,
    "浅炭化": CHAR_GRADE_LIGHT,
    "浅炭化板": CHAR_GRADE_LIGHT,
    "medium": CHAR_GRADE_MEDIUM,
    "mid": CHAR_GRADE_MEDIUM,
    "middle": CHAR_GRADE_MEDIUM,
    "medium_char": CHAR_GRADE_MEDIUM,
    "中炭": CHAR_GRADE_MEDIUM,
    "中炭化": CHAR_GRADE_MEDIUM,
    "deep": CHAR_GRADE_DEEP,
    "deep_char": CHAR_GRADE_DEEP,
    "deepchar": CHAR_GRADE_DEEP,
    "deep-carbonized": CHAR_GRADE_DEEP,
    "deep_carbonized": CHAR_GRADE_DEEP,
    "deepcarbonized": CHAR_GRADE_DEEP,
    "dark": CHAR_GRADE_DEEP,
    "dark_char": CHAR_GRADE_DEEP,
    "shen_tan": CHAR_GRADE_DEEP,
    "shentan": CHAR_GRADE_DEEP,
    "深": CHAR_GRADE_DEEP,
    "深炭": CHAR_GRADE_DEEP,
    "深炭化": CHAR_GRADE_DEEP,
    "深炭化板坯": CHAR_GRADE_DEEP,
    "深炭板": CHAR_GRADE_DEEP,
}

# Numeric carbonization depth encodings: 0/1 are the two historical classes.
_NUMERIC_CHAR_GRADE: dict[int, str] = {
    0: CHAR_GRADE_LIGHT,
    1: CHAR_GRADE_DEEP,
    2: CHAR_GRADE_MEDIUM,
}

CHAR_GRADE_KEY_ALIASES: tuple[str, ...] = (
    "char_grade",
    "carbonization_grade",
    "char_tier",
    "carbonization_tier",
    "char_class",
    "char_type",
    "carbonization",
    "char",
    "char_depth_grade",
)

CHAR_DEPTH_KEY_ALIASES: tuple[str, ...] = (
    "char_depth_level",
    "carbonization_depth",
    "char_depth",
    "carbonization_depth_level",
)

EMPTY_SLOT_KEY_ALIASES: tuple[str, ...] = (
    "is_empty_slot",
    "empty_slot",
    "slot_empty",
    "is_blank_slot",
    "is_blank",
    "is_empty",
    "empty",
)

EMPTY_SLOT_STATUS_VALUES: frozenset[str] = frozenset(
    {"empty", "vacant", "open", "blank", "unoccupied", "0"}
)


def normalize_char_grade(value: object, *, depth: object | None = None) -> str:
    """Canonicalize a free-form carbonization grade label (EN/中文/number).

    Unknown non-empty labels are preserved as stable lowercase keys so future
    strata keep working without code changes; missing values default to light.
    """
    if value is None or value == "":
        if depth is not None and depth != "":
            try:
                return _NUMERIC_CHAR_GRADE.get(int(depth), str(depth).strip().lower())
            except (TypeError, ValueError):
                return str(depth).strip().lower().replace(" ", "_").replace("-", "_")
        return CHAR_GRADE_LIGHT
    if isinstance(value, bool):
        return CHAR_GRADE_DEEP if value else CHAR_GRADE_LIGHT
    if isinstance(value, int):
        return _NUMERIC_CHAR_GRADE.get(value, f"grade_{value}")
    if isinstance(value, float) and math.isfinite(value):
        return _NUMERIC_CHAR_GRADE.get(int(value), f"grade_{int(value)}")
    text = str(value).strip().lower()
    if text in _CHAR_GRADE_ALIASES:
        return _CHAR_GRADE_ALIASES[text]
    compact = text.replace(" ", "_").replace("-", "_")
    return _CHAR_GRADE_ALIASES.get(compact, compact)


def payload_char_grade(payload: Mapping[str, object]) -> str:
    """Extract and canonicalize the char-grade field from a raw JSON payload."""
    for key in CHAR_GRADE_KEY_ALIASES:
        if key in payload and payload[key] is not None:
            depth = None
            for dkey in CHAR_DEPTH_KEY_ALIASES:
                if dkey in payload and payload[dkey] is not None:
                    depth = payload[dkey]
                    break
            return normalize_char_grade(payload[key], depth=depth)
    for dkey in CHAR_DEPTH_KEY_ALIASES:
        if dkey in payload and payload[dkey] is not None:
            return normalize_char_grade(None, depth=payload[dkey])
    return CHAR_GRADE_LIGHT


def payload_is_empty_slot(payload: Mapping[str, object]) -> bool:
    """Detect explicit empty-slot markers or an empty frame slot status."""
    for key in EMPTY_SLOT_KEY_ALIASES:
        if key in payload:
            value = payload[key]
            if isinstance(value, bool):
                if value:
                    return True
            elif value is not None and str(value).strip().lower() in {"true", "1", "yes", "y"}:
                return True
    status = payload.get("slot_status") or payload.get("occupancy") or payload.get("slot_state")
    if status is not None and str(status).strip().lower() in EMPTY_SLOT_STATUS_VALUES:
        return True
    return False


@dataclass(frozen=True)
class CanonicalShardKey:
    """Deterministic shard routing identity for a bamboo billet platen slot."""

    press_bay: str
    daylight_tier: int
    billet_id: str
    shard_id: int

    def sort_tuple(self) -> tuple[str, int, str]:
        return (self.press_bay, self.daylight_tier, self.billet_id)


@dataclass(frozen=True)
class PlatenReading:
    """Single hot-press daylight billet telemetry and measured shear strength."""

    press_bay: str
    daylight_tier: int
    billet_id: str
    cycle_ts_ms: int
    resin_formula_rev: int
    platen_temp_c: float
    hydraulic_mpa: float
    resin_solids_pct: float
    strip_moisture_pct: float
    target_shear_mpa: float
    is_spacer_pad: bool = False
    # Carbonization depth stratum (``light`` 浅炭化 / ``deep`` 深炭化 / ...).
    char_grade: str = CHAR_GRADE_LIGHT
    # Explicit empty platen slot (no billet, no measurement) in a fixed frame.
    is_empty_slot: bool = False
    # Optional alternate spelling accepted by typed callers; canonicalized into
    # ``char_grade`` in ``__post_init__``.
    carbonization_grade: str | None = None

    def __post_init__(self) -> None:
        if self.carbonization_grade is not None and (
            self.char_grade == CHAR_GRADE_LIGHT or self.char_grade == ""
        ):
            object.__setattr__(
                self, "char_grade", normalize_char_grade(self.carbonization_grade)
            )

    def feature_vector(self) -> tuple[float, float, float, float]:
        return (
            self.platen_temp_c,
            self.hydraulic_mpa,
            self.resin_solids_pct,
            self.strip_moisture_pct,
        )

    def canonical_identity(self) -> tuple[str, int, str]:
        return (self.press_bay, self.daylight_tier, self.billet_id)

    def to_dict(self) -> dict[str, object]:
        return {
            "press_bay": self.press_bay,
            "daylight_tier": self.daylight_tier,
            "billet_id": self.billet_id,
            "cycle_ts_ms": self.cycle_ts_ms,
            "resin_formula_rev": self.resin_formula_rev,
            "platen_temp_c": self.platen_temp_c,
            "hydraulic_mpa": self.hydraulic_mpa,
            "resin_solids_pct": self.resin_solids_pct,
            "strip_moisture_pct": self.strip_moisture_pct,
            "target_shear_mpa": self.target_shear_mpa,
            "is_spacer_pad": self.is_spacer_pad,
            "char_grade": self.char_grade,
            "is_empty_slot": self.is_empty_slot,
        }


@dataclass(frozen=True)
class IntakePolicy:
    """Filtering and sharding rules applied during platen batch intake."""

    shard_count: int = 4
    causal_cutoff_ts_ms: int | None = None
    allow_duplicate_billets: bool = False
    min_daylight_tier: int = 1
    max_daylight_tier: int = 32
    # Reject samples older than this many milliseconds relative to the batch
    # freshness watermark (explicit ``freshness_watermark_ts_ms`` or the newest
    # cycle timestamp in the frame).  ``None`` disables age staleness filtering.
    stale_max_age_ms: int | None = None
    # Reject readings carrying a resin formulation revision older than this floor.
    min_resin_formula_rev: int | None = None


@dataclass(frozen=True)
class RejectedPlatenRecord:
    """Diagnostic record describing why an incoming reading was excluded."""

    billet_id: str
    press_bay: str
    daylight_tier: int
    reason: str


@dataclass(frozen=True)
class IntakeBatchResult:
    """Canonicalized, validated, and sharded platen readings for downstream reduction."""

    valid_readings: tuple[PlatenReading, ...]
    shard_map: Mapping[int, tuple[PlatenReading, ...]]
    rejected: tuple[RejectedPlatenRecord, ...] = field(default_factory=tuple)
    spacer_pad_count: int = 0
    non_finite_count: int = 0
    future_cutoff_count: int = 0
    duplicate_count: int = 0
    canonical_digest: str = ""
    empty_slot_count: int = 0
    stale_count: int = 0
    stale_resin_rev_count: int = 0
    char_counts: Mapping[str, int] = field(default_factory=dict)
