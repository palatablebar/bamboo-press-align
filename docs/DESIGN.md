# Architecture & Design

## System Overview

`bamboo_press_align` aligns hot-press telemetry and shear bond-strength estimation across multi-daylight bamboo scrimber presses. Hot-press batches arrive in arbitrary chunks—single billets from manual QA pull-tests, micro-batches from PLC scan cycles, full shift dumps, out-of-order network replays, multi-bay sharded streams, or fixed-width frames containing dummy spacer plates. Naive floating-point aggregation produces order-dependent rounding drift, cancellation on high-offset temperature channels, exponential overflow on reliability weights, and stale in-memory buffers after revision rollback.

## Module Dependency Graph

The package enforces a strict acyclic import graph where each subpackage exposes only `contracts.py`, `service.py`, and `__init__.py`:

```text
platen_batch_intake
        │
        ▼
  glue_bond_norm
        │
        ▼
press_shard_combine
     │       │
     ▼       ▼
char_grad_scheduler   void_outlier_fence
     │       │
     └───┬───┘
         ▼
   char_stratum  (per char-grade norm/scheduler/aggregate)
         │
         ▼
  lamination_wal_db  (+ batch_payloads, char_stratum_states)
         │
         ├──────────────► canonical_reconcile (whole-batch resume parity)
         └──────────────► cross_layer_merge (merge planning + rationale)
         ▼
 press_replay_audit   (and top-level pipeline.py -> http_api.py -> cli.py)
```

No circular imports or shared grab-bag helper files exist. `canonical_reconcile` and `cross_layer_merge` depend only on the lower domain packages; `pipeline` wires them together, and `press_replay_audit` drives the pipeline lazily inside its concurrency drill to keep the package graph acyclic at import time.

## Numerical & Persistence Design

### 1. Canonical Sharding, Masking, and Causal Cutoff
`platen_batch_intake` drops spacer plates (`is_spacer_pad=True`), rejects any non-finite sensor reading (`NaN`, `+Inf`, `-Inf`), enforces `cycle_ts_ms <= causal_cutoff_ts_ms` so future press cycles never leak into current statistics, sorts valid records canonically by `(press_bay, daylight_tier, billet_id, cycle_ts_ms, resin_formula_rev)` prior to deduplication, and assigns deterministic SHA-256 shards.

### 2. High-Offset Shift-Anchored Central Moments
`glue_bond_norm` anchors each feature channel at the first valid platen reading in canonical order using 34-digit `Decimal` arithmetic before forming centered sums of squares. Subtracting the first-valid-platen anchor removes large baseline offsets (such as `1e9 + delta`) prior to squaring, eliminating cancellation loss. Associative cross-tier merging preserves identical mean and variance across arbitrary partition boundaries. Constant channels and empty daylight tiers trigger explicit zero-variance and empty-tier guards instead of dividing by zero.

### 3. Fixed-Point Integer (`10^11`) Associative Reduction & Retraction
`press_shard_combine` quantizes each billet's normalized features, residual, squared error, and 5-element shear gradient into exact `10^11` scaled integers (`ROUND_HALF_EVEN`). Because arbitrary-precision Python integer addition is strictly associative and commutative, single-item, micro-batch, full-batch, shuffled, sharded, and padded reductions produce bit-for-bit identical integer accumulators, float means, weight updates, and SHA-256 parity digests. Late-billet revocation subtracts the exact persisted integer micro-unit aggregate of the revoked batch so the remaining state matches a run that never ingested the revoked batch.

### 4. Lookahead Gradient Scheduling & Rollback Buffer Reset
`char_grad_scheduler` evaluates gradients at lookahead probe weights `w - momentum * v`, applies curing-stage inverse-time learning-rate decay and L2 gradient norm clipping, and enforces active revision checks (`RevisionFenceError`). On rollback, any staged uncommitted micro-batch buffer is atomically cleared while weights and momentum velocity are restored to the target checkpoint.

### 5. Delamination Void Drift Gating & Outlier Quarantine
`void_outlier_fence` normalizes per-bay reliability scores by shifting exponents by the maximum score before exponentiation, avoiding overflow on huge positive scores and all-zero underflow on huge negative scores. Press bays whose robust RMS residual Z-score exceeds the quarantine threshold are registered in a revision-fenced quarantine map. Rolling back to an earlier revision restores the prior drift baseline and clears quarantined bays introduced by superseded revisions.

### 6. SQLite WAL Persistence & Optimistic Locking
`lamination_wal_db` enables `PRAGMA journal_mode=WAL`, `PRAGMA synchronous=NORMAL`, and `PRAGMA foreign_keys=ON`, wrapping all state transitions in `BEGIN IMMEDIATE` transactions. Every commit verifies `batch_key` idempotency (identical payload digest replays cleanly without double-stepping; mismatched payload digest raises `LedgerConflictError`) and checks `expected_revision` against `ledger_head.current_revision` (`OptimisticLockError`).

### 7. Carbonization-Stratum Isolation (深炭化 / 浅炭化)
`PlatenReading.char_grade` canonicalizes English labels (`light`/`deep`), Chinese labels (`浅炭化`/`深炭化`), and numeric depth encodings (`0`/`1`). `CharStratumRegistry` owns one `GlueBondNormService`, one `CharGradSchedulerService`, and one exact integer cumulative aggregate per grade. A batch is split by grade before moment fitting and reduction; each grade is normalized with its own cumulative moments and stepped with its own momentum state. The top-level legacy `weight_state`/`norm_snapshot` remain the `light` stratum (the board estimate called out by the task), while `char_stratum_states` persists every grade inside each revision JSON. On commit all strata are `mark_revision(new_rev)` so a grade idle for a revision never regresses the revision fence after restore. Consequence: mixing deep slabs into a batch leaves the light digest and weights exactly equal to a light-only run.

### 8. Empty-Slot and Stale-Sample Masking at the Entry
The unchanged `POST /api/v1/platen/batches` entry (and `BambooPressPipeline.ingest_batch`) now coerces raw rows through the lenient parser: null/missing sensor cells become NaN and hit the finite guard; explicit markers (`is_empty_slot`, `empty_slot`, `slot_empty`, `is_blank`, …) and blank-identity/all-null frames are classified `empty_slot_masked`; spacer flags keep `spacer_pad_masked`. Staleness is deterministic and wall-clock-free: with `stale_max_age_ms` configured, a row is stale when `watermark - cycle_ts_ms > max_age`, where the watermark is the request's `freshness_watermark_ts_ms` (or `as_of_ts_ms`/`now_ts_ms`/…) or, absent that, the newest cycle timestamp in the frame. A `min_resin_formula_rev` floor rejects outdated resin revisions. All excluded rows are counted and returned; none enter normalization, fixed-point sums, gradients, or training.

### 9. Concurrency Serialization and Canonical Resume Reconciliation
`BambooPressPipeline` holds a re-entrant operation lock around the read-compute-commit critical section. With no explicit `expected_revision` the call follows the current head inside the lock, so concurrent threads/HTTP workers all commit (the earlier race that produced `FenceRevisionError`/`OptimisticLockError` and lost batches is closed); explicit `expected_revision` preserves the existing 409 optimistic-lock contract. Each committed batch also stores its raw frame in `batch_payloads` in the same transaction.

Incremental per-batch momentum steps are a legitimate online trajectory but are chunk-order dependent, so the system provides the canonical alignment operation `reconcile_resume` (CLI `resume`/`reconcile`, HTTP `/reconcile`/`/resume`): it loads all `status='committed'` frames, runs one union intake, fits one shifted moment snapshot per grade over the whole set, reduces every row with the genesis lookahead probe and exact integers, applies one scheduler step per grade, and verifies order-independence by re-running on a deterministic shuffle. If the installed head differs, it atomically writes a `reconcile` revision carrying the canonical per-stratum checkpoints; if the head already equals canonical (e.g. a single whole-batch submission or merged groups), no revision is added. The `resume-audit` drill proves that 8 concurrent chunks spread over two process lifetimes reconcile to the exact digest and weights of one whole-batch reference (`max abs weight diff = 0`).

### 10. Policy-Driven Cross-Layer Merge Planning
`CrossLayerMergePlanner` consumes compact `BatchMergeProfile` streams (per-grade Welford channel means/stds, tier/bay sets, timestamp span) and produces a deterministic greedy best-fit plan: candidates sort by `(ts_min, batch_key)`; each joins the feasible existing group with the smallest post-merge drift, opening a new group otherwise. Hard bounds are same-char isolation by default (`allow_cross_char=false` — deep batches can never join a light group), `max_time_span_ms`, `max_group_batches`, `max_group_samples`, and `max_estimate_drift_mpa`. The drift estimate converts member-vs-centroid raw channel shifts into shear-MPa impact using the live per-stratum feature weights and normalization stds (or stable pooled scales/initial weights when no model exists); a would-be group exceeding the tolerance is rejected and the candidate becomes a justified singleton with `blocking_reasons` naming the nearest peer and the failed bound. Every decision emits `reason_codes` and numeric `rationale` (tier span, window, drift vs tolerance, eliminated commit passes × `per_batch_fixed_ms`), and `total_time_saved_ms` quantifies the saving. `plan_cross_layer_merges(execute=True)` submits only accepted groups back through `ingest_batch` — the same platen entry — so planning never bypasses masking, stratification, locking, or the WAL.

## Phase-2 Evolution Hooks

1. **Multi-Plant WAL Replication**: `lamination_revisions` stores self-contained JSON checkpoints and deterministic `parity_digest` hashes per revision, enabling future primary-replica log shipping without changing core reduction contracts.
2. **Per-Species Resin Stratification**: `PlatenReading` and `NormConfig` already carry the carbonization-grade partition key (`char_grade`) with isolated `char_stratum` checkpoints; the same registry pattern can add a `bamboo_species` partition key (Moso vs. Dendrocalamus) with separate normalization baselines and curing-decay schedules under one WAL ledger.
3. **Edge PLC Frame Streaming**: `PlatenBatchIntakeService.ingest` accepts any iterable of readings and the lenient parser tolerates null frame cells, allowing future binary PLC frame decoders to stream micro-batches with bounded memory; the merge planner already consumes `O(channels)` profiles.
