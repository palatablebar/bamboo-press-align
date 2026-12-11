# Technical Specification

## Data Contracts

### PlatenReading
| Field | Type | Description |
|---|---|---|
| `press_bay` | `str` | Hot-press bay identifier (e.g., `BAY-A`) |
| `daylight_tier` | `int` | Multi-daylight platen tier (`1..32`) |
| `billet_id` | `str` | Unique bamboo billet identifier |
| `cycle_ts_ms` | `int` | Press cycle timestamp in Unix milliseconds |
| `resin_formula_rev` | `int` | Phenolic resin formulation revision |
| `platen_temp_c` | `float` | Platen temperature in °C |
| `hydraulic_mpa` | `float` | Hydraulic pressure in MPa |
| `resin_solids_pct` | `float` | Phenolic resin solids content (%) |
| `strip_moisture_pct` | `float` | Bamboo strip moisture content (%) |
| `target_shear_mpa` | `float` | Reference shear bond strength in MPa |
| `is_spacer_pad` | `bool` | Mask flag for dummy spacer plates (default `false`) |
| `char_grade` | `str` | Carbonization stratum: `light` (浅炭化, default), `medium`, `deep` (深炭化); accepts aliases `carbonization_grade`/`char_tier`/中文 labels/`0`/`1` |
| `is_empty_slot` | `bool` | Mask flag for an empty platen slot with no billet/measurement (default `false`); also inferred from null cells + blank identity or `slot_status="empty"` |

Ingestion rejection reasons: `spacer_pad_masked`, `empty_slot_masked`, `missing_identity`, `tier_out_of_range`, `non_finite_sensor_value`, `causal_cutoff_exceeded`, `stale_sample_outside_freshness_window` (when `watermark - cycle_ts_ms > stale_max_age_ms`), `stale_resin_formula_revision` (below `min_resin_formula_rev`), `duplicate_billet_identity`. Counts are returned in `IntakeBatchResult` (`empty_slot_count`, `stale_count`, `stale_resin_rev_count`, `char_counts`).

### Fixed-Point Scale
- Scale factor: `10^11` (`FIXED_SCALE = 100_000_000_000`)
- Quantization rounding mode: `ROUND_HALF_EVEN` via 34-digit `Decimal` context.
- Parity digest: SHA-256 over canonical JSON of integer micro-unit accumulators and sorted per-bay residual accumulators.

## SQLite WAL Schema

- `ledger_head`: Single-row head pointer tracking `current_revision` and strictly monotonic `max_revision_id`.
- `lamination_revisions`: Immutable revision checkpoints containing serialized `weight_state_json`, `norm_snapshot_json`, `fence_state_json`, `aggregate_json`, `parity_digest`, `event_type`, and `is_active`.
- `platen_commits`: Idempotency registry keyed by `batch_key` storing `revision_id`, `payload_digest`, `parity_digest`, `sample_count`, `aggregate_json`, and `status` (`committed`, `revoked`, `rolled_back`).
- `revoked_presses`: Audit table recording revoked batches, `revoked_at_revision`, `reason`, and retracted integer micro-unit aggregates.
- `batch_payloads`: Durable raw frame JSON per `batch_key` plus `intake_options_json`, enabling process-restart replay and canonical reconciliation.
- `char_stratum_states`: Per-revision JSON checkpoint of every carbonization stratum (`weight_state`, `norm_snapshot`, `cumulative_aggregate`).

## HTTP API Specification

| Method | Path | Request Body | Success Status | Error Statuses |
|---|---|---|---|---|
| `GET` | `/healthz` | None | `200 OK` | — |
| `GET` | `/routes` | None | `200 OK` | — |
| `GET` | `/api/v1/platen/state` | None | `200 OK` | — |
| `POST` | `/api/v1/platen/batches` | `{batch_key, readings, expected_revision?, causal_cutoff_ts_ms?, freshness_watermark_ts_ms? (aliases as_of/now/reference/batch_ts), min_resin_formula_rev?}` | `200 OK` | `400`, `409` |
| `POST` | `/api/v1/platen/rollback` | `{target_revision, reason?}` | `200 OK` | `400`, `409` |
| `POST` | `/api/v1/platen/reconcile` | `{expected_revision?, causal_cutoff_ts_ms?, freshness_watermark_ts_ms?, verify_shuffle?, write?, reason?}` | `200 OK` | `400`, `409` |
| `POST` | `/api/v1/platen/resume` | Same as `/reconcile` (alias) | `200 OK` | `400`, `409` |
| `POST` | `/api/v1/platen/merge-plan` | `{batches?: [{batch_key, readings, causal_cutoff_ts_ms?}], from_ledger?, policy?, execute?}` | `200 OK` | `400` |
| `POST` | `/api/v1/platen/plan-merges` | Same as `/merge-plan` (alias) | `200 OK` | `400` |
| `POST` | `/api/v1/platen/audit` | `{count?, seed?}` | `200 OK` | `400` |

`POST /reconcile` response includes `performed`, `revision_id`, `matches_previous_head`, `weight_max_abs_diff`, `before_parity_digest`, and `canonical` (`CanonicalReconciliation`: per-grade digests/weights, `overall_parity_digest`, `shuffled_parity_digest`, `order_independent`, rejection/masking counts). `POST /merge-plan` response is `{plan: MergePlan, executions?}` where `MergePlan.groups[]` contains `group_id`, `decision` (`merge`/`keep_separate`), `batch_keys`, `merged_batch_key`, `char_grade`, `daylight_tiers`, `cross_layer`, `estimated_drift_mpa`, `drift_tolerance_mpa`, `estimated_time_saved_ms`, `reason_codes`, `rationale`, and `blocking_reasons`.

Conflict responses (`409 Conflict`) return `{"error": "...", "error_type": "OptimisticLockError" | "LedgerConflictError" | "RevisionFenceError" | "FenceRevisionError"}`.

## CLI Specification

- `python3 -m bamboo_press_align demo [--db PATH]`: Ingests two synthetic hot-press batches and emits JSON state summary (including `char_strata`).
- `python3 -m bamboo_press_align bench [--items N] [--batches B] [--shards S]`: Runs `tracemalloc` benchmark reporting throughput, P95 batch latency in ms, and peak memory in KiB.
- `python3 -m bamboo_press_align fault-replay [--shards S]`: Executes six-mode parity, late revocation, rollback fencing, idempotency, and optimistic lock checks; exits `0` on full pass, `1` otherwise.
- `python3 -m bamboo_press_align resume [--db PATH] [--causal-cutoff-ts-ms TS] [--no-shuffle-verify]` (alias `reconcile`): Replays durable frames and installs canonical whole-batch parity after interruption.
- `python3 -m bamboo_press_align merge-plan [--light-batches N] [--deep-batches N] [--per-batch K] [--seed S] [--policy JSON] [--execute] [--db PATH]` (alias `plan-merges`): Emits the deterministic cross-layer merge plan with rationale; `--execute` submits accepted groups through the `/batches` entry.
- `python3 -m bamboo_press_align resume-audit [--batches N] [--per-batch K] [--seed S] [--same-lifetime]`: Concurrent out-of-order + restart whole-batch parity drill; exits `0` on pass.
- `python3 -m bamboo_press_align serve [--host H] [--port P] [--db PATH] [--shards S]`: Launches standard-library `ThreadingHTTPServer`.

## Configuration Additions (`config/defaults.json`)

- `intake.stale_max_age_ms` (default `null` = disabled), `intake.min_resin_formula_rev` (default `null`).
- `char_strata.enabled` / `default_grade` / `isolate_deep`.
- `merge_planner`: `max_time_span_ms` (3,600,000), `max_group_batches` (6), `max_group_samples` (4000), `max_estimate_drift_mpa` (0.25), `allow_cross_char` (`false`), `per_batch_fixed_ms` (12.0), `drift_scale_floor` (1e-6).

## Phase-2 Extension Targets

- Binary snapshot compaction for long-running WAL databases exceeding 100k revisions.
- Multi-target outputs adding thickness-swell percentage alongside shear bond strength.
- Authenticated webhook notifications on `quarantine_triggered` drift decisions.
