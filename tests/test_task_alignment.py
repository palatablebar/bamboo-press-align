"""Requirement-level tests for the multi-layer batch alignment task.

Covers:
* char-carbonization stratification (deep slabs must not move light estimates);
* empty-slot / stale-sample masking at the unchanged platen submission entry;
* concurrent out-of-order batches and restart resume reconciling to the whole;
* policy-driven cross-layer merge planning with numeric rationale;
* HTTP/CLI exposure of reconcile and merge-plan;
* the 1000-billet time/memory budget.
"""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import threading
import unittest
from pathlib import Path

from bamboo_press_align.cli import main as cli_main
from bamboo_press_align.cross_layer_merge import (
    CrossLayerMergePlanner,
    MergePolicy,
    build_batch_profile,
    generate_merge_demo_batches,
)
from bamboo_press_align.http_api import PressApiDispatcher
from bamboo_press_align.pipeline import BambooPressPipeline
from bamboo_press_align.platen_batch_intake import (
    CHAR_GRADE_DEEP,
    CHAR_GRADE_LIGHT,
    IntakePolicy,
    PlatenBatchIntakeService,
    PlatenReading,
    normalize_char_grade,
    parse_platen_reading_lenient,
)
from bamboo_press_align.press_replay_audit import PressReplayAuditService, generate_press_readings


BASE_TS = 1_710_000_000_000


def make_reading(
    billet: str,
    *,
    bay: str = "BAY-A",
    tier: int = 1,
    ts: int = BASE_TS,
    temp: float = 158.0,
    shear: float = 12.4,
    grade: str = CHAR_GRADE_LIGHT,
    spacer: bool = False,
    empty: bool = False,
    resin_rev: int = 1,
) -> PlatenReading:
    return PlatenReading(
        press_bay=bay,
        daylight_tier=tier,
        billet_id=billet,
        cycle_ts_ms=ts,
        resin_formula_rev=resin_rev,
        platen_temp_c=temp,
        hydraulic_mpa=3.8,
        resin_solids_pct=49.0,
        strip_moisture_pct=9.2,
        target_shear_mpa=shear,
        is_spacer_pad=spacer,
        char_grade=grade,
        is_empty_slot=empty,
    )


def _with_grade(reading: PlatenReading, grade: str) -> PlatenReading:
    import dataclasses

    return dataclasses.replace(reading, char_grade=grade)


class TestCharGradeStratification(unittest.TestCase):
    def test_char_grade_aliases_canonicalize_english_chinese_and_numbers(self) -> None:
        self.assertEqual(normalize_char_grade("light"), CHAR_GRADE_LIGHT)
        self.assertEqual(normalize_char_grade("深炭化"), CHAR_GRADE_DEEP)
        self.assertEqual(normalize_char_grade("浅炭化板"), CHAR_GRADE_LIGHT)
        self.assertEqual(normalize_char_grade("deep-carbonized"), CHAR_GRADE_DEEP)
        self.assertEqual(normalize_char_grade(1), CHAR_GRADE_DEEP)
        self.assertEqual(normalize_char_grade(0), CHAR_GRADE_LIGHT)
        self.assertEqual(normalize_char_grade(None), CHAR_GRADE_LIGHT)
        parsed = parse_platen_reading_lenient(
            {"press_bay": "A", "daylight_tier": 1, "billet_id": "X", "cycle_ts_ms": 1,
             "platen_temp_c": 1, "hydraulic_mpa": 1, "resin_solids_pct": 1,
             "strip_moisture_pct": 1, "target_shear_mpa": 1, "carbonization_grade": "深炭化"}
        )
        self.assertEqual(parsed.char_grade, CHAR_GRADE_DEEP)

    def test_dataclass_carbonization_grade_alias_syncs_char_grade(self) -> None:
        reading = PlatenReading(
            press_bay="A", daylight_tier=1, billet_id="Z", cycle_ts_ms=1,
            resin_formula_rev=1, platen_temp_c=160.0, hydraulic_mpa=3.8,
            resin_solids_pct=49.0, strip_moisture_pct=9.0, target_shear_mpa=12.0,
            carbonization_grade="deep",
        )
        self.assertEqual(reading.char_grade, CHAR_GRADE_DEEP)

    def test_deep_slabs_do_not_shift_light_estimate(self) -> None:
        light = generate_press_readings(count=24, seed=4242)
        deep = [
            _with_grade(r, CHAR_GRADE_DEEP)
            for r in generate_press_readings(count=24, seed=777, temp_offset=38.0)
        ]

        light_only = BambooPressPipeline(db_path=":memory:")
        try:
            light_only.ingest_batch("light-only", light, expected_revision=0)
            ref_state = light_only.get_state()
            ref_digest = ref_state["parity_digest"]
            ref_weights = list(ref_state["weight_state"]["weights"])  # type: ignore[index]
        finally:
            light_only.close()

        mixed = BambooPressPipeline(db_path=":memory:")
        try:
            result = mixed.ingest_batch("mixed-batch", light + deep, expected_revision=0)
            state = mixed.get_state()
            strata = state["char_strata"]["grades"]  # type: ignore[index]
            self.assertEqual(set(strata.keys()), {CHAR_GRADE_LIGHT, CHAR_GRADE_DEEP})
            # The headline light model is byte/value identical to the light-only run.
            self.assertEqual(strata[CHAR_GRADE_LIGHT]["parity_digest"], ref_digest)
            self.assertEqual(list(strata[CHAR_GRADE_LIGHT]["weights"]), ref_weights)
            self.assertEqual(list(state["weight_state"]["weights"]), ref_weights)
            # Deep stratum actually trained separately and differs.
            self.assertNotEqual(
                list(strata[CHAR_GRADE_DEEP]["weights"]), ref_weights
            )
            self.assertEqual(result["char_counts"], {CHAR_GRADE_DEEP: 24, CHAR_GRADE_LIGHT: 24})
            self.assertEqual(result["char_grades"][CHAR_GRADE_DEEP]["sample_count"], 24)
        finally:
            mixed.close()

    def test_reconcile_chunked_mixed_stream_matches_single_mixed_whole(self) -> None:
        chunks = []
        for i in range(4):
            rows = generate_press_readings(count=10, seed=900 + i)
            if i % 2 == 1:
                rows = [_with_grade(r, CHAR_GRADE_DEEP) for r in rows]
            chunks.append(rows)
        whole = [r for chunk in chunks for r in chunk]

        whole_pipe = BambooPressPipeline(db_path=":memory:")
        try:
            whole_pipe.ingest_batch("whole-mixed", whole, expected_revision=0)
            ref = whole_pipe.get_state()
            ref_digest = ref["parity_digest"]
            ref_light_w = list(ref["char_strata"]["grades"][CHAR_GRADE_LIGHT]["weights"])  # type: ignore[index]
            ref_deep_w = list(ref["char_strata"]["grades"][CHAR_GRADE_DEEP]["weights"])  # type: ignore[index]
        finally:
            whole_pipe.close()

        with tempfile.TemporaryDirectory() as tmp:
            db = str(Path(tmp) / "mixed.sqlite3")
            pipe = BambooPressPipeline(db_path=db)
            for i, chunk in enumerate(chunks):
                pipe.ingest_batch(f"mixed-chunk-{i}", chunk)
            resume = pipe.reconcile_resume()
            self.assertTrue(resume["performed"])
            state = pipe.get_state()
            self.assertEqual(state["parity_digest"], ref_digest)
            grades = state["char_strata"]["grades"]  # type: ignore[index]
            self.assertEqual(list(grades[CHAR_GRADE_LIGHT]["weights"]), ref_light_w)
            self.assertEqual(list(grades[CHAR_GRADE_DEEP]["weights"]), ref_deep_w)
            self.assertTrue(resume["canonical"]["order_independent"])
            pipe.close()


class TestEmptySlotAndStaleMasking(unittest.TestCase):
    def test_empty_slot_and_null_cells_masked_not_trained(self) -> None:
        svc = PlatenBatchIntakeService(IntakePolicy(shard_count=4))
        payloads = [
            make_reading("OK-1").to_dict(),
            {"press_bay": "BAY-A", "daylight_tier": 2, "billet_id": "", "cycle_ts_ms": BASE_TS,
             "platen_temp_c": None, "hydraulic_mpa": None, "resin_solids_pct": None,
             "strip_moisture_pct": None, "target_shear_mpa": None},
            make_reading("EMPTY-FLAG", tier=3, empty=True).to_dict(),
            make_reading("PAD-1", tier=4, spacer=True).to_dict(),
            make_reading("NAN-1", temp=float("nan")).to_dict(),
        ]
        # Lenient parsing must not raise on the null empty frame.
        parsed = [parse_platen_reading_lenient(p) for p in payloads]
        result = svc.ingest(parsed)
        self.assertEqual([r.billet_id for r in result.valid_readings], ["OK-1"])
        self.assertEqual(result.empty_slot_count, 2)
        self.assertEqual(result.spacer_pad_count, 1)
        self.assertEqual(result.non_finite_count, 1)
        reasons = {r.reason for r in result.rejected}
        self.assertIn("empty_slot_masked", reasons)
        self.assertIn("spacer_pad_masked", reasons)

    def test_stale_samples_excluded_by_freshness_window(self) -> None:
        svc = PlatenBatchIntakeService(IntakePolicy(shard_count=4, stale_max_age_ms=60_000))
        rows = [
            make_reading("FRESH-1", ts=BASE_TS + 5_000),
            make_reading("FRESH-2", ts=BASE_TS + 10_000),
            make_reading("OLD-1", ts=BASE_TS - 120_000),
        ]
        result = svc.ingest(rows, freshness_watermark_ts_ms=BASE_TS + 10_000)
        # Canonical order sorts by identity before timestamp.
        self.assertEqual([r.billet_id for r in result.valid_readings], ["FRESH-1", "FRESH-2"])
        self.assertEqual(result.stale_count, 1)
        self.assertTrue(any(r.reason == "stale_sample_outside_freshness_window" for r in result.rejected))

        # Automatic watermark = newest cycle in frame also works.
        auto = svc.ingest(rows)
        self.assertEqual(auto.stale_count, 1)
        self.assertEqual(len(auto.valid_readings), 2)

    def test_stale_resin_revision_excluded(self) -> None:
        svc = PlatenBatchIntakeService(IntakePolicy(shard_count=4))
        rows = [
            make_reading("NEW-REV", resin_rev=3),
            make_reading("OLD-REV", resin_rev=1),
        ]
        result = svc.ingest(rows, min_resin_formula_rev=2)
        self.assertEqual([r.billet_id for r in result.valid_readings], ["NEW-REV"])
        self.assertEqual(result.stale_resin_rev_count, 1)

    def test_pipeline_junk_frame_matches_clean_whole_batch(self) -> None:
        clean = generate_press_readings(count=16, seed=31337)
        noisy = list(clean) + [
            make_reading("STALE-X", ts=BASE_TS - 900_000),
            make_reading("EMPTY-X", empty=True, tier=30),
            make_reading("PAD-X", spacer=True, tier=31),
            make_reading("NAN-X", temp=float("inf")),
        ]
        config = {"intake": {"stale_max_age_ms": 60_000}}
        clean_pipe = BambooPressPipeline(db_path=":memory:")
        try:
            clean_pipe.ingest_batch("clean", clean, expected_revision=0)
            ref_digest = clean_pipe.get_state()["char_strata"]["grades"][CHAR_GRADE_LIGHT]["parity_digest"]  # type: ignore[index]
            ref_weights = list(clean_pipe.get_state()["weight_state"]["weights"])  # type: ignore[index]
        finally:
            clean_pipe.close()

        noisy_pipe = BambooPressPipeline(db_path=":memory:", config=config)
        try:
            res = noisy_pipe.ingest_batch(
                "noisy",
                [r.to_dict() for r in noisy],
                expected_revision=0,
                freshness_watermark_ts_ms=max(r.cycle_ts_ms for r in clean),
            )
            self.assertEqual(res["valid_samples"], 16)
            self.assertGreaterEqual(res["empty_slot_samples"] + res["spacer_samples"] + res["non_finite_samples"], 3)
            self.assertEqual(res["stale_samples"], 1)
            state = noisy_pipe.get_state()
            self.assertEqual(state["char_strata"]["grades"][CHAR_GRADE_LIGHT]["parity_digest"], ref_digest)  # type: ignore[index]
            self.assertEqual(list(state["weight_state"]["weights"]), ref_weights)  # type: ignore[index]
        finally:
            noisy_pipe.close()


class TestConcurrentResumeWholeBatchParity(unittest.TestCase):
    def _reference(self, chunks: list[list[PlatenReading]], db: str) -> tuple[str, list[float]]:
        pipe = BambooPressPipeline(db_path=db)
        try:
            all_rows = [r for chunk in chunks for r in chunk]
            pipe.ingest_batch("whole-batch-reference", all_rows, expected_revision=0)
            state = pipe.get_state()
            return str(state["parity_digest"]), [float(w) for w in state["weight_state"]["weights"]]  # type: ignore[index]
        finally:
            pipe.close()

    def test_concurrent_threads_and_restart_reconcile_to_whole(self) -> None:
        batches, per_batch = 8, 12
        chunks = [generate_press_readings(count=per_batch, seed=1000 + i) for i in range(batches)]
        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            ref_digest, ref_weights = self._reference(chunks, str(tmpdir / "ref.sqlite3"))
            db = str(tmpdir / "scenario.sqlite3")

            errors: list[str] = []
            pipe = BambooPressPipeline(db_path=db)

            def submit(indices: range, target: BambooPressPipeline) -> None:
                def worker(i: int) -> None:
                    try:
                        target.ingest_batch(f"conc-{i:03d}", chunks[i])
                    except Exception as exc:  # noqa: BLE001
                        errors.append(f"{i}:{type(exc).__name__}:{exc}")

                threads = [threading.Thread(target=worker, args=(i,)) for i in indices]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(timeout=30)

            submit(range(4), pipe)
            pipe.close()

            # Simulate service interruption and continuation in a new process lifetime.
            pipe2 = BambooPressPipeline(db_path=db)
            submit(range(4, 8), pipe2)
            pipe2.close()

            pipe3 = BambooPressPipeline(db_path=db)
            try:
                commits = pipe3._db.list_commits()  # noqa: SLF001 - white-box registry check
                self.assertEqual(len([c for c in commits if c["status"] == "committed"]), batches)
                resume = pipe3.reconcile_resume()
                self.assertTrue(resume["performed"])
                self.assertTrue(resume["canonical"]["order_independent"])  # type: ignore[index]
                state = pipe3.get_state()
                self.assertEqual(state["parity_digest"], ref_digest)
                got_weights = [float(w) for w in state["weight_state"]["weights"]]  # type: ignore[index]
                self.assertLess(max(abs(a - b) for a, b in zip(got_weights, ref_weights)), 1e-12)
            finally:
                pipe3.close()
            self.assertEqual(errors, [])

    def test_concurrent_http_dispatcher_batches_then_reconcile(self) -> None:
        batches = 6
        chunks = [[r.to_dict() for r in generate_press_readings(count=10, seed=3000 + i)] for i in range(batches)]
        all_payloads = [row for chunk in chunks for row in chunk]

        ref_pipe = BambooPressPipeline(db_path=":memory:")
        try:
            ref_pipe.ingest_batch("http-whole", all_payloads, expected_revision=0)
            ref_state = ref_pipe.get_state()
            ref_digest = ref_state["parity_digest"]
            ref_weights = list(ref_state["weight_state"]["weights"])  # type: ignore[index]
        finally:
            ref_pipe.close()

        pipe = BambooPressPipeline(db_path=":memory:")
        disp = PressApiDispatcher(pipe)
        responses: list[tuple[int, object]] = []
        lock = threading.Lock()

        def post(i: int) -> None:
            code, body = disp.dispatch(
                "POST", "/api/v1/platen/batches",
                {"batch_key": f"http-conc-{i}", "readings": chunks[i]},
            )
            with lock:
                responses.append((code, body))

        threads = [threading.Thread(target=post, args=(i,)) for i in range(batches)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)
        self.assertEqual({code for code, _ in responses}, {200}, responses)

        code, resume = disp.dispatch("POST", "/api/v1/platen/reconcile", {"verify_shuffle": True})
        self.assertEqual(code, 200, resume)
        self.assertTrue(resume["performed"])  # type: ignore[index]
        code, state = disp.dispatch("GET", "/api/v1/platen/state")
        self.assertEqual(code, 200)
        self.assertEqual(state["parity_digest"], ref_digest)
        self.assertEqual(list(state["weight_state"]["weights"]), ref_weights)  # type: ignore[index]
        pipe.close()

    def test_same_batch_key_concurrent_submissions_are_idempotent(self) -> None:
        pipe = BambooPressPipeline(db_path=":memory:")
        payload = [r.to_dict() for r in generate_press_readings(count=8, seed=4242)]
        results: list[dict[str, object]] = []
        barrier = threading.Barrier(2)

        def submit() -> None:
            barrier.wait()
            _code, body = PressApiDispatcher(pipe).dispatch(
                "POST", "/api/v1/platen/batches", {"batch_key": "same-key", "readings": payload}
            )
            results.append(body)  # type: ignore[arg-type]

        threads = [threading.Thread(target=submit) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)
        self.assertEqual(len(results), 2)
        self.assertEqual(sum(1 for r in results if r.get("replayed")), 1)
        self.assertEqual({r["revision_id"] for r in results}, {1})
        self.assertEqual(pipe.get_state()["commit_count"], 1)
        pipe.close()


class TestCrossLayerMergePlanner(unittest.TestCase):
    def _profile(self, key: str, grade: str, *, tier: int, ts: int, temp: float, n: int = 8) -> object:
        rows = [make_reading(f"{key}-{j}", tier=tier + (j % 2), ts=ts + j * 1000, temp=temp, grade=grade) for j in range(n)]
        return build_batch_profile(key, rows)

    def test_similar_light_batches_across_tiers_merge_with_rationale(self) -> None:
        profiles = [
            self._profile("L1", CHAR_GRADE_LIGHT, tier=1, ts=BASE_TS, temp=158.0),
            self._profile("L2", CHAR_GRADE_LIGHT, tier=9, ts=BASE_TS + 60_000, temp=158.4),
            self._profile("L3", CHAR_GRADE_LIGHT, tier=17, ts=BASE_TS + 120_000, temp=157.8),
        ]
        plan = CrossLayerMergePlanner(MergePolicy(max_estimate_drift_mpa=0.6)).plan(profiles)
        merges = [g for g in plan.groups if g.decision == "merge"]
        self.assertEqual(len(merges), 1)
        group = merges[0]
        self.assertEqual(group.char_grade, CHAR_GRADE_LIGHT)
        self.assertTrue(group.cross_layer)
        self.assertGreaterEqual(len(group.daylight_tiers), 2)
        self.assertEqual(set(group.batch_keys), {"L1", "L2", "L3"})
        self.assertGreater(group.estimated_time_saved_ms, 0.0)
        self.assertTrue(group.rationale)
        codes = " ".join(group.reason_codes)
        self.assertIn("same_char_grade:light", codes)
        self.assertIn("cross_layer_daylight_tiers", codes)
        self.assertTrue(any("drift" in line for line in group.rationale))
        self.assertLessEqual(group.estimated_drift_mpa, group.drift_tolerance_mpa + 1e-9)

    def test_deep_batches_are_never_grouped_with_light(self) -> None:
        profiles = [
            self._profile("L1", CHAR_GRADE_LIGHT, tier=1, ts=BASE_TS, temp=158.0),
            self._profile("L2", CHAR_GRADE_LIGHT, tier=5, ts=BASE_TS + 60_000, temp=158.2),
            self._profile("D1", CHAR_GRADE_DEEP, tier=25, ts=BASE_TS + 30_000, temp=196.0),
            self._profile("D2", CHAR_GRADE_DEEP, tier=29, ts=BASE_TS + 90_000, temp=196.3),
        ]
        plan = CrossLayerMergePlanner().plan(profiles)
        for group in plan.groups:
            grades = {p.primary_grade for p in profiles if p.batch_key in group.batch_keys}
            self.assertLessEqual(len(grades), 1)
        light_merge = [g for g in plan.groups if g.decision == "merge" and g.char_grade == CHAR_GRADE_LIGHT]
        deep_merge = [g for g in plan.groups if g.decision == "merge" and g.char_grade == CHAR_GRADE_DEEP]
        self.assertEqual({k for g in light_merge for k in g.batch_keys}, {"L1", "L2"})
        self.assertEqual({k for g in deep_merge for k in g.batch_keys}, {"D1", "D2"})
        self.assertIn(CHAR_GRADE_DEEP, plan.char_isolation)

    def test_profile_drift_beyond_tolerance_keeps_batch_separate_with_basis(self) -> None:
        profiles = [
            self._profile("NORMAL", CHAR_GRADE_LIGHT, tier=1, ts=BASE_TS, temp=158.0),
            self._profile("HOT-OUTLIER", CHAR_GRADE_LIGHT, tier=2, ts=BASE_TS + 10_000, temp=172.0),
        ]
        plan = CrossLayerMergePlanner(MergePolicy(max_estimate_drift_mpa=0.2)).plan(profiles)
        decisions = {g.batch_keys[0]: g for g in plan.groups}
        hot = decisions["HOT-OUTLIER"]
        self.assertEqual(hot.decision, "keep_separate")
        self.assertTrue(hot.blocking_reasons)
        self.assertTrue(any("drift" in reason for reason in hot.blocking_reasons))
        self.assertTrue(any("Basis for separation" in line or "nearest" in line for line in hot.rationale))

    def test_pipeline_plan_and_execute_through_submission_entry(self) -> None:
        frames = generate_merge_demo_batches(seed=77)
        pipe = BambooPressPipeline(db_path=":memory:")
        try:
            planned = pipe.plan_cross_layer_merges(frames)
            plan = planned["plan"]
            self.assertGreater(plan["total_time_saved_ms"], 0.0)
            self.assertTrue(plan["groups"])
            # Every merge decision carries an evidence basis.
            for group in plan["groups"]:
                self.assertTrue(group["rationale"])
                self.assertTrue(group["reason_codes"])
            # No merged group mixes carbonization strata.
            for group in plan["groups"]:
                if group["decision"] != "merge":
                    continue
                grades = set()
                for frame in frames:
                    if frame["batch_key"] in group["batch_keys"]:
                        grades.update(
                            {r.get("char_grade", CHAR_GRADE_LIGHT) for r in frame["readings"]}
                        )
                self.assertEqual(grades, {group["char_grade"]})

            executed = pipe.plan_cross_layer_merges(frames, execute=True)
            self.assertGreaterEqual(len(executed["executions"]), 1)
            for item in executed["executions"]:
                self.assertEqual(item["receipt"]["revision_id"] >= 1, True)
                self.assertGreater(item["receipt"]["valid_samples"], 0)
        finally:
            pipe.close()

    def test_merge_plan_http_route(self) -> None:
        pipe = BambooPressPipeline(db_path=":memory:")
        disp = PressApiDispatcher(pipe)
        try:
            code, body = disp.dispatch(
                "POST", "/api/v1/platen/merge-plan",
                {"batches": generate_merge_demo_batches(light_batches=4, deep_batches=1, per_batch=6)},
            )
            self.assertEqual(code, 200, body)
            self.assertIn("groups", body["plan"])  # type: ignore[index]
            code_alias, body_alias = disp.dispatch("POST", "/api/v1/platen/plan-merges", {"from_ledger": True})
            self.assertEqual(code_alias, 200, body_alias)
        finally:
            pipe.close()


class TestCliAndAuditEntryPoints(unittest.TestCase):
    def test_resume_cli_on_file_db(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = str(Path(tmp) / "cli.sqlite3")
            pipe = BambooPressPipeline(db_path=db)
            for i in range(3):
                pipe.ingest_batch(f"cli-{i}", generate_press_readings(count=10, seed=600 + i))
            pipe.close()

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                code = cli_main(["resume", "--db", db])
            self.assertEqual(code, 0)
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload["command"], "resume")
            self.assertTrue(payload["performed"])
            self.assertEqual(payload["canonical"]["total_samples"], 30)

    def test_merge_plan_cli(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli_main(["merge-plan", "--light-batches", "4", "--deep-batches", "1", "--per-batch", "6"])
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["command"], "merge-plan")
        self.assertGreater(payload["plan"]["input_batch_count"], 0)

    def test_resume_audit_cli_passes(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli_main(["resume-audit", "--batches", "4", "--per-batch", "8"])
        self.assertEqual(code, 0, buf.getvalue())
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["passed"])
        self.assertEqual(payload["concurrent_error_count"], 0)

    def test_builtin_concurrency_resume_audit_small(self) -> None:
        report = PressReplayAuditService(shard_count=4).run_concurrency_resume_audit(
            batches=4, per_batch=8, seed=55
        )
        self.assertTrue(report.passed, report.concurrent_errors)
        self.assertEqual(report.concurrent_error_count, 0)
        self.assertTrue(report.order_independent)
        self.assertLess(report.weights_max_abs_diff, 1e-12)


class TestCanonicalRevocation(unittest.TestCase):
    def test_revoke_realigns_and_allows_following_ingest(self) -> None:
        pipe = BambooPressPipeline(db_path=":memory:")
        try:
            a = generate_press_readings(count=12, seed=101)
            b = generate_press_readings(count=12, seed=202)
            pipe.ingest_batch("rev-a", a, expected_revision=0)
            pipe.ingest_batch("rev-b", b, expected_revision=1)
            rev = pipe.revoke_batch("rev-b", reason="late_moisture_fault")
            self.assertEqual(rev["retracted_samples"], 12)
            self.assertTrue(rev["canonical_realignment"])
            state = pipe.get_state()
            self.assertEqual(state["cumulative_sample_count"], 12)
            self.assertEqual(state["void_fence"]["active_revision"], rev["revoked_at_revision"])

            # A subsequent submission must pass the revision fences.
            replacement = generate_press_readings(count=12, seed=303)
            result = pipe.ingest_batch("rev-c", replacement)
            self.assertEqual(result["revision_id"], rev["revoked_at_revision"] + 1)
            self.assertEqual(result["valid_samples"], 12)
            statuses = {c["batch_key"]: c["status"] for c in pipe.get_state()["commits"]}
            self.assertEqual(statuses["rev-b"], "revoked")
            self.assertEqual(statuses["rev-c"], "committed")
        finally:
            pipe.close()


class TestThousandBilletBudget(unittest.TestCase):
    def test_1000_billet_time_and_memory_budget(self) -> None:
        report = PressReplayAuditService(shard_count=4).run_benchmark(items=1000, batches=16)
        self.assertEqual(report.total_items, 1000)
        # Generous guard rails well beyond the observed ~90 ms / ~140 KiB baseline.
        self.assertLess(report.elapsed_ms, 2_000.0)
        self.assertGreater(report.throughput_items_per_sec, 1_000.0)
        self.assertLess(report.peak_memory_kib, 50_000.0)
        self.assertTrue(report.final_parity_digest)


if __name__ == "__main__":
    unittest.main()
