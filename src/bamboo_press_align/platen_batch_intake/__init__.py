"""Public interface for multi-daylight platen batch intake."""

from bamboo_press_align.platen_batch_intake.contracts import (
    CHAR_GRADE_DEEP,
    CHAR_GRADE_LIGHT,
    CHAR_GRADE_MEDIUM,
    CHAR_GRADES,
    FEATURE_NAMES,
    CanonicalShardKey,
    IntakeBatchResult,
    IntakePolicy,
    PlatenReading,
    RejectedPlatenRecord,
    normalize_char_grade,
    payload_char_grade,
    payload_is_empty_slot,
)
from bamboo_press_align.platen_batch_intake.service import (
    PlatenBatchIntakeService,
    coerce_platen_reading,
    compute_canonical_digest,
    compute_shard_key,
    is_reading_finite,
    parse_platen_reading,
    parse_platen_reading_lenient,
)

__all__ = [
    "CHAR_GRADE_DEEP",
    "CHAR_GRADE_LIGHT",
    "CHAR_GRADE_MEDIUM",
    "CHAR_GRADES",
    "FEATURE_NAMES",
    "CanonicalShardKey",
    "IntakeBatchResult",
    "IntakePolicy",
    "PlatenBatchIntakeService",
    "PlatenReading",
    "RejectedPlatenRecord",
    "coerce_platen_reading",
    "compute_canonical_digest",
    "compute_shard_key",
    "is_reading_finite",
    "normalize_char_grade",
    "parse_platen_reading",
    "parse_platen_reading_lenient",
    "payload_char_grade",
    "payload_is_empty_slot",
]
