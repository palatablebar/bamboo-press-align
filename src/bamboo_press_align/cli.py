"""Command-line interface for demo, benchmark, fault-replay, resume, merge-plan, and serving."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from bamboo_press_align.cross_layer_merge import generate_merge_demo_batches
from bamboo_press_align.pipeline import BambooPressPipeline
from bamboo_press_align.http_api import create_http_server
from bamboo_press_align.press_replay_audit import (
    PressReplayAuditService,
    generate_press_readings,
)


def _cmd_demo(args: argparse.Namespace) -> int:
    pipeline = BambooPressPipeline(db_path=args.db)
    try:
        batch_1 = generate_press_readings(count=12, seed=1507, resin_rev=1)
        batch_2 = generate_press_readings(count=12, seed=1508, resin_rev=2)
        res_1 = pipeline.ingest_batch("press-cycle-001", batch_1, expected_revision=0)
        res_2 = pipeline.ingest_batch("press-cycle-002", batch_2, expected_revision=1)
        state = pipeline.get_state()
        output = {
            "command": "demo",
            "batch_1": {
                "revision_id": res_1["revision_id"],
                "valid_samples": res_1["valid_samples"],
                "batch_parity_digest": res_1["batch_parity_digest"],
                "drift_status": res_1["drift_status"],
            },
            "batch_2": {
                "revision_id": res_2["revision_id"],
                "valid_samples": res_2["valid_samples"],
                "batch_parity_digest": res_2["batch_parity_digest"],
                "drift_status": res_2["drift_status"],
            },
            "current_revision": state["current_revision"],
            "cumulative_sample_count": state["cumulative_sample_count"],
            "weights": state["weight_state"]["weights"],  # type: ignore[index]
            "char_strata": state["char_strata"],
            "parity_digest": state["parity_digest"],
        }
        print(json.dumps(output, indent=2, sort_keys=True))
        return 0
    finally:
        pipeline.close()


def _cmd_bench(args: argparse.Namespace) -> int:
    auditor = PressReplayAuditService(shard_count=args.shards)
    report = auditor.run_benchmark(items=args.items, batches=args.batches)
    payload = {"command": "bench", **report.to_dict()}
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


def _cmd_fault_replay(args: argparse.Namespace) -> int:
    auditor = PressReplayAuditService(shard_count=args.shards)
    report = auditor.run_fault_replay()
    payload = {"command": "fault-replay", **report.to_dict()}
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if report.passed else 1


def _cmd_resume(args: argparse.Namespace) -> int:
    """Continue after interruption: replay durable frames and reconcile to whole-batch parity."""
    pipeline = BambooPressPipeline(db_path=args.db)
    try:
        result = pipeline.reconcile_resume(
            causal_cutoff_ts_ms=args.causal_cutoff_ts_ms,
            verify_shuffle=not args.no_shuffle_verify,
        )
        payload = {"command": "resume", "db": args.db, **result}
        print(json.dumps(payload, indent=2, sort_keys=True, default=str))
        return 0
    finally:
        pipeline.close()


def _cmd_merge_plan(args: argparse.Namespace) -> int:
    """Plan (and optionally execute through the submission entry) cross-layer merges."""
    policy = json.loads(args.policy) if args.policy else None
    frames = generate_merge_demo_batches(
        seed=args.seed,
        light_batches=args.light_batches,
        deep_batches=args.deep_batches,
        per_batch=args.per_batch,
    )
    pipeline = BambooPressPipeline(db_path=args.db)
    try:
        result = pipeline.plan_cross_layer_merges(
            frames,
            policy=policy,
            execute=args.execute,
        )
        payload = {"command": "merge-plan", "demo_frames": len(frames), **result}
        print(json.dumps(payload, indent=2, sort_keys=True, default=str))
        return 0
    finally:
        pipeline.close()


def _cmd_resume_audit(args: argparse.Namespace) -> int:
    """Run the concurrent out-of-order + restart whole-batch parity drill."""
    auditor = PressReplayAuditService(shard_count=args.shards)
    report = auditor.run_concurrency_resume_audit(
        batches=args.batches,
        per_batch=args.per_batch,
        seed=args.seed,
        restart_between_phases=not args.same_lifetime,
    )
    payload = {"command": "resume-audit", **report.to_dict()}
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if report.passed else 1


def _cmd_fuzz(args: argparse.Namespace) -> int:
    """Randomized adversarial drill: six-mode parity across seeds plus resume concurrency."""
    import random

    auditor = PressReplayAuditService(shard_count=args.shards)
    rng = random.Random(args.seed)
    parity_runs = []
    all_ok = True
    for _ in range(args.iterations):
        count = rng.choice([12, 20, 24, 32])
        seed = rng.randint(1, 10_000_000)
        audit = auditor.run_six_mode_parity_audit(count=count, seed=seed)
        parity_runs.append(
            {"seed": seed, "count": count, "exact": audit.all_modes_exact_match,
             "digest": audit.reference_parity_digest}
        )
        all_ok = all_ok and audit.all_modes_exact_match
    resume_report = auditor.run_concurrency_resume_audit(
        batches=max(4, args.batches), per_batch=args.per_batch, seed=args.seed + 1
    )
    all_ok = all_ok and resume_report.passed
    payload = {
        "command": "fuzz",
        "iterations": args.iterations,
        "parity_runs": parity_runs,
        "resume_audit": resume_report.to_dict(),
        "passed": all_ok,
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if all_ok else 1


def _cmd_serve(args: argparse.Namespace) -> int:
    pipeline = BambooPressPipeline(db_path=args.db)
    auditor = PressReplayAuditService(shard_count=args.shards)
    server = create_http_server(
        host=args.host,
        port=args.port,
        pipeline=pipeline,
        auditor=auditor,
    )
    actual_host, actual_port = server.server_address[:2]
    print(
        json.dumps(
            {
                "command": "serve",
                "listening": f"http://{actual_host}:{actual_port}",
                "db": args.db,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        pipeline.close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for bamboo_press_align subcommands."""
    parser = argparse.ArgumentParser(
        prog="bamboo-press-align",
        description="Multi-daylight bamboo scrimber hot-press micro-batch alignment CLI.",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_demo = sub.add_parser("demo", aliases=["run"], help="Run a multi-batch bamboo hot-press alignment walkthrough.")
    p_demo.add_argument("--db", default=":memory:", help="SQLite database path (default :memory:).")
    p_demo.set_defaults(func=_cmd_demo)

    p_bench = sub.add_parser("bench", help="Benchmark throughput, P95 latency, and tracemalloc memory.")
    p_bench.add_argument("--items", type=int, default=800, help="Total platen readings to process.")
    p_bench.add_argument("--batches", type=int, default=16, help="Number of micro-batches.")
    p_bench.add_argument("--shards", type=int, default=4, help="Canonical shard count.")
    p_bench.set_defaults(func=_cmd_bench)

    p_fault = sub.add_parser(
        "fault-replay",
        help="Verify six-mode parity, late revocation, rollback fencing, and lock conflicts.",
    )
    p_fault.add_argument("--shards", type=int, default=4, help="Canonical shard count.")
    p_fault.set_defaults(func=_cmd_fault_replay)

    p_resume = sub.add_parser(
        "resume",
        aliases=["reconcile"],
        help="Resume after interruption: replay committed frames and reconcile to whole-batch parity.",
    )
    p_resume.add_argument("--db", default=":memory:", help="SQLite WAL database path from the interrupted run.")
    p_resume.add_argument("--causal-cutoff-ts-ms", type=int, default=None, help="Optional causal cutoff override.")
    p_resume.add_argument("--no-shuffle-verify", action="store_true", help="Skip the shuffled-order parity proof.")
    p_resume.set_defaults(func=_cmd_resume)

    p_merge = sub.add_parser(
        "merge-plan",
        aliases=["plan-merges"],
        help="Decide cross-layer batch merges with char-safe drift bounds and print rationale.",
    )
    p_merge.add_argument("--db", default=":memory:", help="SQLite database path used when --execute commits.")
    p_merge.add_argument("--light-batches", type=int, default=8, help="Synthetic light-char micro-batches.")
    p_merge.add_argument("--deep-batches", type=int, default=3, help="Synthetic deep-char micro-batches.")
    p_merge.add_argument("--per-batch", type=int, default=10, help="Billets per synthetic micro-batch.")
    p_merge.add_argument("--seed", type=int, default=20261211, help="Deterministic generator seed.")
    p_merge.add_argument("--policy", default=None, help="Optional JSON policy override.")
    p_merge.add_argument("--execute", action="store_true", help="Submit accepted merge groups via the platen entry.")
    p_merge.set_defaults(func=_cmd_merge_plan)

    p_resume_audit = sub.add_parser(
        "resume-audit",
        help="Drill concurrent out-of-order batches across restarts and verify whole-batch parity.",
    )
    p_resume_audit.add_argument("--batches", type=int, default=8, help="Number of concurrent micro-batches.")
    p_resume_audit.add_argument("--per-batch", type=int, default=12, help="Readings per micro-batch.")
    p_resume_audit.add_argument("--seed", type=int, default=20261211, help="Deterministic seed.")
    p_resume_audit.add_argument("--shards", type=int, default=4, help="Canonical shard count.")
    p_resume_audit.add_argument("--same-lifetime", action="store_true", help="Keep both phases in one process lifetime.")
    p_resume_audit.set_defaults(func=_cmd_resume_audit)

    p_fuzz = sub.add_parser(
        "fuzz",
        help="Randomized six-mode parity and concurrent resume adversarial drill.",
    )
    p_fuzz.add_argument("--iterations", type=int, default=5, help="Randomized parity runs.")
    p_fuzz.add_argument("--batches", type=int, default=6, help="Concurrent batches in the resume drill.")
    p_fuzz.add_argument("--per-batch", type=int, default=8, help="Readings per resume-drill batch.")
    p_fuzz.add_argument("--seed", type=int, default=20261211, help="Random seed.")
    p_fuzz.add_argument("--shards", type=int, default=4, help="Canonical shard count.")
    p_fuzz.set_defaults(func=_cmd_fuzz)

    p_serve = sub.add_parser("serve", help="Start the standard-library HTTP API server.")
    p_serve.add_argument("--host", default="0.0.0.0", help="Bind host address.")
    p_serve.add_argument("--port", type=int, default=8000, help="Bind TCP port.")
    p_serve.add_argument("--db", default=":memory:", help="SQLite WAL database path.")
    p_serve.add_argument("--shards", type=int, default=4, help="Canonical shard count.")
    p_serve.set_defaults(func=_cmd_serve)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning process exit status."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
