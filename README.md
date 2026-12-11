> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# bamboo_press_align

Multi-daylight bamboo scrimber flooring hot-press carbonization and phenolic-resin shear bond-strength micro-batch alignment engine built solely on the Python 3.11 standard library.

The engine ingests platen telemetry (platen temperature in °C, hydraulic pressing pressure in MPa, phenolic resin solids percentage, bamboo strip moisture percentage, and measured dry-wet shear bond strength in MPa), enforces deterministic canonical sharding and causal press-cycle cutoffs, standardizes high-offset sensor readings without catastrophic cancellation, accumulates exact fixed-point integer (`10^11` micro-unit) shard summaries, applies lookahead momentum updates, quarantines anomalous press bays, and persists revision checkpoints in SQLite WAL storage.

Since v0.2 the engine also (1) separates **light-carbonized (`light` / 浅炭化) and deep-carbonized (`deep` / 深炭化) slabs into isolated normalization/scheduler/aggregate strata** so mixed deep slabs cannot shift the light-board estimate, (2) masks **empty slots and stale samples** at the unchanged platen submission entry, (3) serializes concurrent batch commits and provides a durable-frame **`resume`/`reconcile`** replay that restores bit-exact whole-batch parity after service interruption or out-of-order arrival, and (4) ships a policy-driven **cross-layer merge planner** (`merge-plan`) that decides how micro-batches may be combined across daylight tiers under a char-safety drift bound and returns machine-readable reason codes plus numeric evidence for every decision.

## Local Python Quickstart & Verification

Run the complete pure-Python test suite and CLI workflows directly with Python 3.11 (zero third-party packages required):

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

If `pytest` is installed in your local environment:

```bash
PYTHONPATH=src pytest -q
```

Run the built-in CLI commands:

```bash
# Run multi-batch hot-press alignment demo
PYTHONPATH=src python3 -m bamboo_press_align demo

# Measure micro-batch throughput, P95 latency, and tracemalloc peak memory
PYTHONPATH=src python3 -m bamboo_press_align bench --items 800 --batches 16

# Verify six-mode bit-level parity, late revocation, rollback fencing, and lock conflicts
PYTHONPATH=src python3 -m bamboo_press_align fault-replay

# Drill concurrent out-of-order batches across simulated restarts and verify whole-batch parity
PYTHONPATH=src python3 -m bamboo_press_align resume-audit --batches 8 --per-batch 12

# Resume an interrupted file-backed ledger: replay durable frames and reconcile to the whole batch
PYTHONPATH=src python3 -m bamboo_press_align resume --db /path/to/lamination.sqlite3

# Plan cross-layer merges for a deterministic mixed light/deep frame set (add --execute to commit via the entry)
PYTHONPATH=src python3 -m bamboo_press_align merge-plan --light-batches 8 --deep-batches 3 --per-batch 10

# Start local HTTP API server
PYTHONPATH=src python3 -m bamboo_press_align serve --host 127.0.0.1 --port 8000
```

## Architecture & Module Boundaries

All domain capabilities are separated into isolated subpackages under `src/bamboo_press_align/` arranged in a strict directed acyclic graph:

- `platen_batch_intake`: Multi-daylight telemetry validation, dummy-spacer/padding and **empty-slot masking** (`is_spacer_pad`, `is_empty_slot`, null cells, `slot_status`), non-finite sentinel filtering, **stale-sample filtering** (freshness watermark + `stale_max_age_ms`, stale resin revision floor), causal press-cycle timestamp cutoff, canonical `(press_bay, daylight_tier, billet_id, cycle_ts_ms, resin_formula_rev, char_grade)` SHA-256 sharding, and carbonization-grade alias normalization (`char_grade`/`carbonization_grade`/中文 `浅炭化`/`深炭化`/numeric depth).
- `glue_bond_norm`: First-valid-platen shifted two-pass central-moment scaling in high-precision `Decimal`, associative cross-tier moment merging, plus zero-variance and empty-tier guards.
- `press_shard_combine`: Exact fixed-point integer (`10^11` scaled micro-units) associative shard summation providing bit-identical outputs across single-item, micro-batch, full-batch, shuffled, sharded, padded, and concurrent execution, plus exact late-billet retraction deltas.
- `char_grad_scheduler`: Lookahead momentum micro-batch gradient accumulator for shear bond-strength weights, L2 gradient clipping, curing-stage learning-rate decay, revision fencing, and staged-buffer reset on rollback.
- `char_stratum`: One isolated normalization/scheduler/exact-aggregate runtime per carbonization grade (`light`/`deep`/...), serialized into WAL checkpoints so deep slabs never contaminate the light estimate and restart restores every stratum.
- `void_outlier_fence`: Cross-batch delamination void residual drift detection, overflow/underflow-safe normalized reliability weighting, outlier press-bay quarantine, and resin-revision fencing.
- `lamination_wal_db`: SQLite WAL persistence (`lamination_revisions`, `platen_commits`, `revoked_presses`, `batch_payloads`, `char_stratum_states`) with `BEGIN IMMEDIATE` optimistic revision locks, idempotent `batch_key` replay/conflict detection, durable raw frame storage for resume replay, late revocation, and atomic version rollback.
- `canonical_reconcile`: Replays durable committed frames through one canonical whole-batch per-stratum fit/reduce/step (with a deterministic shuffled-order proof) and installs the unique result that a single whole-batch ingestion would produce.
- `cross_layer_merge`: Streaming `O(n)` cross-layer merge planner with greedy best-fit grouping, same-char isolation by default, time-window/group-size bounds, and a profile-drift estimate (MPa) against the live light model; every group returns `reason_codes` and human-readable `rationale` with numeric evidence and time savings.
- `press_replay_audit`: Six-mode parity verifier, rollback and revocation fault-replay suite, concurrent out-of-order/restart whole-batch drill (`resume-audit`), and linear-memory `tracemalloc` benchmark runner.

Top-level modules `pipeline.py`, `http_api.py`, and `cli.py` orchestrate end-to-end execution, HTTP request routing, and command-line observability. See [docs/DESIGN.md](docs/DESIGN.md) and [docs/SPEC.md](docs/SPEC.md) for full details.

## HTTP API & Configuration

Default runtime parameters live in `config/defaults.json` (shard count, `Decimal` precision, fixed-point scale exponent, scheduler learning rate and clipping norm, quarantine Z-threshold, and SQLite busy timeout).

Exposed HTTP endpoints:

- `GET /healthz`: Service liveness, active revision, SQLite journal mode, and active char grades.
- `GET /routes`: Machine-readable catalog of supported HTTP routes.
- `POST /api/v1/platen/batches`: Ingest, align (char-stratified), drift-gate, update weights, and commit a micro-batch with `batch_key` idempotency and optional `expected_revision` / `causal_cutoff_ts_ms` / `freshness_watermark_ts_ms` (aliases `as_of_ts_ms`, `now_ts_ms`, `reference_ts_ms`) / `min_resin_formula_rev` / `char_grade` per reading. When `expected_revision` is omitted the pipeline lock follows the current head, so concurrent batches all commit in a deterministic serialized order.
- `GET /api/v1/platen/state`: Inspect current WAL revision, light-model weights, **per-char-stratum weights/digests**, staged buffer status, normalization baseline, quarantine registry, and commit log.
- `POST /api/v1/platen/rollback`: Roll back head revision and atomically reset normalization, scheduler, char strata, and void-fence state.
- `POST /api/v1/platen/reconcile` (alias `POST /api/v1/platen/resume`): Replay every durable committed frame and install the canonical whole-batch per-stratum result when the head has drifted (e.g. after restart or out-of-order chunking); returns before/after weight diffs, the canonical per-grade digests/weights, and a shuffled-order parity proof.
- `POST /api/v1/platen/merge-plan` (alias `POST /api/v1/platen/plan-merges`): Plan cross-layer merges from `{"batches":[{"batch_key","readings"}]}` or `{"from_ledger":true}`; returns groups, decisions, reason codes, numeric drift/savings evidence, and char isolation. Set `"execute":true` to submit accepted groups through the same `/batches` entry.
- `POST /api/v1/platen/audit`: Execute the six-mode parity audit on demand.

## Consistency & Performance Guarantees

- **Whole-batch parity after concurrency/resume**: the built-in `resume-audit` drill submits 8 chunks from threads across two service lifetimes and asserts the reconciled digest and five light-model weights equal a single whole-batch reference exactly (`weights_max_abs_diff = 0.0`, `order_independent = true`).
- **Char isolation**: a deep-carbonized slab carries `char_grade="deep"` (or `深炭化`/numeric `1`); its moments, gradients, weights, and cumulative integers live in `char_stratum_states`. Mixing deep slabs into a batch leaves the `light` stratum digest and weights identical to a light-only run.
- **Masking**: spacer pads, explicit/implicit empty slots (blank identity with null measurements or `slot_status:"empty"`), non-finite cells, future cycles, stale samples beyond `stale_max_age_ms`, stale resin revisions, and duplicate billet identities are counted in the response (`empty_slot_samples`, `stale_samples`, …) and never enter training.
- **Budget**: `bench --items 1000 --batches 16` stays at the existing baseline order of magnitude (~80–90 ms wall time, ~0.13 MiB tracemalloc peak, ~12k items/s) with no per-item retained growth; the benchmark streams and keeps only 16 partial aggregates.
- **Merge decisions are explainable**: each planned group carries `reason_codes` (e.g. `same_char_grade:light`, `cross_layer_daylight_tiers:N`, `estimated_light_drift_mpa:x<=tol`, `commit_overhead_saved_ms:y`) and English/Chinese-ready rationale; groups that would exceed the drift tolerance or mix char strata are split or kept separate with the blocking basis recorded.

## Phase-2 Roadmap

Planned extensions documented in `docs/DESIGN.md` and `docs/SPEC.md`:

- Asynchronous multi-press replication across plant floor gateways with signed WAL log shipping.
- Adaptive per-species bamboo density strata (e.g., Moso vs. Dendrocalamus) with separate curing-stage schedules.
- Streaming OPC-UA / MQTT edge adapters writing directly into `platen_batch_intake`.

## Optional Container Deployment

An optional container image definition is provided for isolated service runs (host port `18576` mapped to container port `8000`):

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18576/healthz
```
