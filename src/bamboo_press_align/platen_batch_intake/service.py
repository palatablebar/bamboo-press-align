"""Platen batch intake service: causal cutoff, sentinel masking, and deterministic sharding."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Iterable, Mapping

from bamboo_press_align.platen_batch_intake.contracts import (
    CHAR_GRADE_LIGHT,
    CanonicalShardKey,
    IntakeBatchResult,
    IntakePolicy,
    PlatenReading,
    RejectedPlatenRecord,
    payload_char_grade,
    payload_is_empty_slot,
)


def _as_int(value: object, default: int = 0) -> int:
    if value is None or isinstance(value, bool):
        return default
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        try:
            return int(float(value))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return default


def _as_float(value: object) -> float:
    """Coerce a sensor value; missing/unparseable channels become NaN so the
    existing finite-sentinel guard routes the record to rejection."""
    if value is None or isinstance(value, bool):
        return float("nan") if value is None else float(value)
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return float("nan")


def _clean_str(value: object) -> str:
    return str(value).strip() if value is not None else ""


def parse_platen_reading(payload: Mapping[str, object]) -> PlatenReading:
    """Parse a JSON-compatible dictionary into a typed PlatenReading.

    Required measurement keys are still enforced (KeyError/ValueError) for the
    strict unit-test contract; the serving pipeline uses
    :func:`parse_platen_reading_lenient` so one empty slot or null channel can
    never abort an entire fixed-width frame.
    """
    return PlatenReading(
        press_bay=str(payload["press_bay"]).strip(),
        daylight_tier=int(payload["daylight_tier"]),
        billet_id=str(payload["billet_id"]).strip(),
        cycle_ts_ms=int(payload["cycle_ts_ms"]),
        resin_formula_rev=int(payload.get("resin_formula_rev", 1) or 1),
        platen_temp_c=float(payload["platen_temp_c"]),
        hydraulic_mpa=float(payload["hydraulic_mpa"]),
        resin_solids_pct=float(payload["resin_solids_pct"]),
        strip_moisture_pct=float(payload["strip_moisture_pct"]),
        target_shear_mpa=float(payload["target_shear_mpa"]),
        is_spacer_pad=bool(payload.get("is_spacer_pad", False)),
        char_grade=payload_char_grade(payload),
        is_empty_slot=bool(payload.get("is_empty_slot", payload.get("empty_slot", False))),
    )


def parse_platen_reading_lenient(payload: Mapping[str, object]) -> PlatenReading:
    """Parse a frame row without raising on null/empty slot cells.

    Empty slots are flagged (explicit marker or blank identity with all
    measurements absent/non-finite); unparseable sensor cells become NaN and
    are masked by the finite-sentinel rule during ingestion.
    """
    if not isinstance(payload, Mapping):
        return PlatenReading(
            press_bay="", daylight_tier=0, billet_id="", cycle_ts_ms=0,
            resin_formula_rev=1, platen_temp_c=math.nan, hydraulic_mpa=math.nan,
            resin_solids_pct=math.nan, strip_moisture_pct=math.nan,
            target_shear_mpa=math.nan, is_empty_slot=True,
        )

    press_bay = _clean_str(payload.get("press_bay"))
    billet_id = _clean_str(payload.get("billet_id"))
    features = (
        _as_float(payload.get("platen_temp_c")),
        _as_float(payload.get("hydraulic_mpa")),
        _as_float(payload.get("resin_solids_pct")),
        _as_float(payload.get("strip_moisture_pct")),
    )
    target = _as_float(payload.get("target_shear_mpa"))
    explicit_empty = payload_is_empty_slot(payload)
    blank_measurements = all(not math.isfinite(v) for v in (*features, target))
    is_empty_slot = bool(explicit_empty or (not billet_id and blank_measurements))

    spacer = payload.get("is_spacer_pad", payload.get("spacer_pad", False))
    is_spacer = bool(spacer) if not isinstance(spacer, str) else spacer.strip().lower() in {"true", "1", "yes"}

    return PlatenReading(
        press_bay=press_bay,
        daylight_tier=_as_int(payload.get("daylight_tier"), 0),
        billet_id=billet_id,
        cycle_ts_ms=_as_int(payload.get("cycle_ts_ms"), 0),
        resin_formula_rev=_as_int(payload.get("resin_formula_rev"), 1) or 1,
        platen_temp_c=features[0],
        hydraulic_mpa=features[1],
        resin_solids_pct=features[2],
        strip_moisture_pct=features[3],
        target_shear_mpa=target,
        is_spacer_pad=is_spacer,
        char_grade=payload_char_grade(payload),
        is_empty_slot=is_empty_slot,
    )


def coerce_platen_reading(item: PlatenReading | Mapping[str, object]) -> PlatenReading:
    """Accept either a typed reading or a raw JSON mapping (lenient parsing)."""
    if isinstance(item, PlatenReading):
        return item
    return parse_platen_reading_lenient(item)


def compute_shard_key(press_bay: str, daylight_tier: int, billet_id: str, shard_count: int) -> CanonicalShardKey:
    """Compute a stable SHA-256 shard assignment independent of Python hash seeds."""
    if shard_count <= 0:
        raise ValueError("shard_count must be positive")
    digest = hashlib.sha256(f"{press_bay}|{daylight_tier}|{billet_id}".encode("utf-8")).digest()
    return CanonicalShardKey(press_bay, daylight_tier, billet_id, int.from_bytes(digest[:8], "big") % shard_count)


def is_reading_finite(reading: PlatenReading) -> bool:
    """Verify all numeric feature readings and shear target are finite numbers."""
    vals = (*reading.feature_vector(), reading.target_shear_mpa)
    return all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in vals)


def _canonical_sort_key(r: PlatenReading) -> tuple[object, ...]:
    return (r.press_bay, r.daylight_tier, r.billet_id, r.cycle_ts_ms, r.resin_formula_rev, r.char_grade)


def compute_canonical_digest(readings: Iterable[PlatenReading]) -> str:
    """Hash canonicalized readings so any equivalent input permutation yields the same digest."""
    ordered = sorted(readings, key=_canonical_sort_key)
    rows = [
        [
            r.press_bay, r.daylight_tier, r.billet_id, r.cycle_ts_ms, r.resin_formula_rev,
            f"{r.platen_temp_c:.12g}", f"{r.hydraulic_mpa:.12g}",
            f"{r.resin_solids_pct:.12g}", f"{r.strip_moisture_pct:.12g}", f"{r.target_shear_mpa:.12g}",
            r.char_grade,
        ]
        for r in ordered
    ]
    return hashlib.sha256(json.dumps(rows, separators=(",", ":"), ensure_ascii=True).encode("utf-8")).hexdigest()


class PlatenBatchIntakeService:
    """Validates, masks, causally bounds, and deterministically shards hot-press readings."""

    def __init__(self, policy: IntakePolicy | None = None) -> None:
        self._policy = policy or IntakePolicy()
        if self._policy.shard_count <= 0:
            raise ValueError("IntakePolicy.shard_count must be >= 1")
        if self._policy.stale_max_age_ms is not None and self._policy.stale_max_age_ms < 0:
            raise ValueError("stale_max_age_ms must be non-negative")

    @property
    def policy(self) -> IntakePolicy:
        return self._policy

    def ingest(
        self,
        readings: Iterable[PlatenReading],
        causal_cutoff_ts_ms: int | None = None,
        freshness_watermark_ts_ms: int | None = None,
        min_resin_formula_rev: int | None = None,
        stale_max_age_ms: int | None = None,
    ) -> IntakeBatchResult:
        """Filter invalid/spacer/empty/future/stale readings and emit canonical shards.

        Staleness uses ``watermark - cycle_ts_ms > max_age``.  When no explicit
        watermark is supplied the newest cycle timestamp in the frame is used,
        making the rule deterministic and independent of wall-clock time.
        """
        cutoff = causal_cutoff_ts_ms if causal_cutoff_ts_ms is not None else self._policy.causal_cutoff_ts_ms
        max_age = stale_max_age_ms if stale_max_age_ms is not None else self._policy.stale_max_age_ms
        resin_floor = (
            min_resin_formula_rev
            if min_resin_formula_rev is not None
            else self._policy.min_resin_formula_rev
        )

        # Only materialize/generalize when an automatic staleness watermark is
        # actually needed; the default hot path streams the iterable once.
        materialized: list[PlatenReading] | None = None
        if max_age is not None and freshness_watermark_ts_ms is None:
            materialized = list(readings)
            watermark = max((r.cycle_ts_ms for r in materialized), default=None)
        else:
            watermark = freshness_watermark_ts_ms

        source: Iterable[PlatenReading] = materialized if materialized is not None else readings
        spacer_count = non_finite_count = future_count = duplicate_count = 0
        empty_slot_count = stale_count = stale_resin_rev_count = 0
        rejected: list[RejectedPlatenRecord] = []
        candidates: list[PlatenReading] = []

        for r in source:
            if r.is_spacer_pad:
                spacer_count += 1
                rejected.append(RejectedPlatenRecord(r.billet_id, r.press_bay, r.daylight_tier, "spacer_pad_masked"))
            elif r.is_empty_slot:
                empty_slot_count += 1
                rejected.append(RejectedPlatenRecord(r.billet_id, r.press_bay, r.daylight_tier, "empty_slot_masked"))
            elif not r.press_bay or not r.billet_id:
                rejected.append(RejectedPlatenRecord(r.billet_id, r.press_bay, r.daylight_tier, "missing_identity"))
            elif not (self._policy.min_daylight_tier <= r.daylight_tier <= self._policy.max_daylight_tier):
                rejected.append(RejectedPlatenRecord(r.billet_id, r.press_bay, r.daylight_tier, "tier_out_of_range"))
            elif not is_reading_finite(r):
                non_finite_count += 1
                rejected.append(RejectedPlatenRecord(r.billet_id, r.press_bay, r.daylight_tier, "non_finite_sensor_value"))
            elif cutoff is not None and r.cycle_ts_ms > cutoff:
                future_count += 1
                rejected.append(RejectedPlatenRecord(r.billet_id, r.press_bay, r.daylight_tier, "causal_cutoff_exceeded"))
            elif max_age is not None and watermark is not None and watermark - r.cycle_ts_ms > max_age:
                stale_count += 1
                rejected.append(RejectedPlatenRecord(r.billet_id, r.press_bay, r.daylight_tier, "stale_sample_outside_freshness_window"))
            elif resin_floor is not None and r.resin_formula_rev < resin_floor:
                stale_resin_rev_count += 1
                rejected.append(RejectedPlatenRecord(r.billet_id, r.press_bay, r.daylight_tier, "stale_resin_formula_revision"))
            else:
                candidates.append(r)

        candidates.sort(key=_canonical_sort_key)
        valid: list[PlatenReading] = []
        seen: set[tuple[str, int, str]] = set()
        for item in candidates:
            ident = item.canonical_identity()
            if not self._policy.allow_duplicate_billets and ident in seen:
                duplicate_count += 1
                rejected.append(RejectedPlatenRecord(item.billet_id, item.press_bay, item.daylight_tier, "duplicate_billet_identity"))
                continue
            seen.add(ident)
            valid.append(item)

        buckets: dict[int, list[PlatenReading]] = {i: [] for i in range(self._policy.shard_count)}
        char_counts: dict[str, int] = {}
        for item in valid:
            char_counts[item.char_grade] = char_counts.get(item.char_grade, 0) + 1
            skey = compute_shard_key(item.press_bay, item.daylight_tier, item.billet_id, self._policy.shard_count)
            buckets[skey.shard_id].append(item)

        return IntakeBatchResult(
            valid_readings=tuple(valid),
            shard_map={sid: tuple(items) for sid, items in buckets.items()},
            rejected=tuple(rejected),
            spacer_pad_count=spacer_count,
            non_finite_count=non_finite_count,
            future_cutoff_count=future_count,
            duplicate_count=duplicate_count,
            canonical_digest=compute_canonical_digest(valid),
            empty_slot_count=empty_slot_count,
            stale_count=stale_count,
            stale_resin_rev_count=stale_resin_rev_count,
            char_counts=dict(sorted(char_counts.items())),
        )

    def partition_micro_batches(
        self, readings: Iterable[PlatenReading], batch_size: int
    ) -> list[tuple[PlatenReading, ...]]:
        """Split a sequence of readings into deterministic micro-batches."""
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        items = list(readings)
        return [tuple(items[i : i + batch_size]) for i in range(0, len(items), batch_size)]
