"""Collection, recovery, and reports agree on partial and failed attempts."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.benchmarks.analyze import report
from experiments.benchmarks.bundle import BundleWriter, read_bundle, trial_outcomes
from experiments.benchmarks.run import collect, parser
from experiments.benchmarks.suites import resolve
from experiments.benchmarks.transfer import pack, unpack
from test_benchmark_bundles import FakeAttributeWatermark, FakeRuntime


def failure_plan(*extra):
    plan = resolve(parser().parse_args([
        "run", "--suite", "generic", "--scheme", "synthid",
        "--generation-batch-size", "2", "--baseline-batch-size", "2",
        "--detection-batch-size", "1", "--key-group-size", "4",
        "--no-record-agreement", *extra,
    ]))
    plan["points"] = plan["points"][:1]
    plan["points"][0]["cases"] = [
        {"id": str(i), "prompt": f"case-{i}", "targets": []} for i in range(5)
    ]
    return plan


class BenchmarkFailureTests(unittest.TestCase):
    def assert_counts(self, tables, completed, failed, interrupted, not_started):
        row = tables["completeness"][0]
        self.assertEqual(
            (row["completed"], row["failed"], row["interrupted"], row["not_started"]),
            (completed, failed, interrupted, not_started),
        )
        self.assertEqual(row["planned"], completed + failed + interrupted + not_started)
        self.assertEqual(row["attempted"], completed + failed + interrupted)
        statuses = [trial["status"] for trial in tables["trials"]]
        self.assertEqual([statuses.count(status) for status in ("complete", "failed", "interrupted", "not_started")],
                         [completed, failed, interrupted, not_started])

    def test_setup_failure_has_no_failed_or_started_trials(self):
        plan = failure_plan()
        failure = ValueError("model setup failed")
        def fail_setup(*_):
            raise failure

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with self.assertRaises(ValueError) as raised:
                collect(plan, root / "raw", runtime_factory=fail_setup)
            self.assertIs(raised.exception, failure)
            tables = report([root / "raw"], root / "report")
        self.assert_counts(tables, 0, 0, 0, 5)
        self.assertTrue(all(row["scheme"] == "synthid" and row["case_id"] is not None for row in tables["trials"]))
        self.assertEqual(tables["completeness"][0]["status"], "failed")
        self.assertEqual(tables["completeness"][0]["run_failures"], 1)
        self.assertEqual(len(tables["failures"]), 1)
        self.assertEqual((tables["failures"][0]["stage"], tables["failures"][0]["error_message"]),
                         ("setup", "model setup failed"))

    def test_scalar_and_batch_failures_only_attribute_the_failed_operation(self):
        original = FakeAttributeWatermark.detect
        failure = ValueError("bad second case")

        def detect(scheme, key, text):
            if text.endswith("case-1"):
                raise failure
            return original(scheme, key, text)

        for batch_size, affected in ((1, 1), (2, 2)):
            with self.subTest(batch_size=batch_size), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                plan = failure_plan("--detection-batch-size", str(batch_size))
                with patch.object(FakeAttributeWatermark, "detect", detect):
                    with self.assertRaises(ValueError) as raised:
                        collect(plan, root / "raw", runtime_factory=FakeRuntime)
                self.assertIs(raised.exception, failure)
                tables = report([root / "raw"], root / "report")
                self.assert_counts(tables, 0, affected, 4 - affected, 1)
                self.assertEqual(len(tables["failures"]), 1)
                self.assertEqual(len(tables["failures"][0]["trial_ids"]), affected)
                self.assertEqual(tables["failures"][0]["stage"], "detect" if batch_size == 1 else "detect_batch")
                self.assertEqual(tables["completeness"][0]["run_failures"], 1)
                _, events, _ = read_bundle(root / "raw")
                self.assertFalse(any(event["kind"] == "trial_complete" for event in events))
                self.assertNotIn("completed_trials", events[-1])
                self.assertNotIn("trial_errors", events[-1])

    def test_interruptions_are_not_reported_as_trial_failures(self):
        for failure in (KeyboardInterrupt("stop"), SystemExit(2)):
            with self.subTest(failure=type(failure).__name__), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                with patch.object(FakeAttributeWatermark, "generate_batch", side_effect=failure):
                    with self.assertRaises(type(failure)):
                        collect(failure_plan(), root / "raw", runtime_factory=FakeRuntime)
                tables = report([root / "raw"], root / "report")
                self.assert_counts(tables, 0, 0, 4, 1)
                self.assertEqual(tables["completeness"][0]["status"], "interrupted")
                self.assertEqual(tables["completeness"][0]["run_failures"], 0)
                self.assertEqual(tables["failures"][0]["status"], "interrupted")

    def test_warmup_failures_remain_separate_from_planned_trials(self):
        plan = failure_plan("--warmup", "1")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with patch.object(FakeAttributeWatermark, "generate_batch", side_effect=ValueError("warmup failed")):
                with self.assertRaisesRegex(ValueError, "warmup failed"):
                    collect(plan, root / "raw", runtime_factory=FakeRuntime)
            tables = report([root / "raw"], root / "report")
            self.assert_counts(tables, 0, 0, 0, 5)
            self.assertTrue(tables["failures"][0]["warmup"])
            self.assertEqual(tables["completeness"][0]["run_failures"], 1)
            collect(plan, root / "retry", runtime_factory=FakeRuntime, retry_from=root / "raw")
            recovered = report([root / "retry"], root / "recovered-report")
            self.assert_counts(recovered, 5, 0, 0, 0)

    def test_recovery_skips_only_successful_trials_and_replaces_failed_work(self):
        plan = failure_plan("--key-group-size", "2")
        original = FakeAttributeWatermark.detect

        def detect(scheme, key, text):
            if text.endswith("case-3"):
                raise ValueError("fourth case failed")
            return original(scheme, key, text)

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with patch.object(FakeAttributeWatermark, "detect", detect):
                with self.assertRaises(ValueError):
                    collect(plan, root / "raw", runtime_factory=FakeRuntime)
            first = report([root / "raw"], root / "first-report")
            self.assert_counts(first, 2, 1, 1, 1)
            completed = {row["trial_id"] for row in first["trials"] if row["status"] == "complete"}
            collect(plan, root / "retry", runtime_factory=FakeRuntime, retry_from=root / "raw")
            child, events, _ = read_bundle(root / "retry")
            self.assertEqual(set(child["inherited_completed"]), completed)
            self.assertFalse(completed & {event["trial_id"] for event in events if event["kind"] == "trial"})
            final = report([root / "retry"], root / "final-report")
            self.assert_counts(final, 5, 0, 0, 0)
            self.assertEqual(final["completeness"][0]["inherited"], 2)
            self.assertEqual(final["completeness"][0]["run_failures"], 0)
            self.assertEqual(len(final["detections"]), 10)

    def test_checkpoint_without_terminal_event_preserves_unknown_outcomes(self):
        plan = failure_plan("--key-group-size", "2")
        original = FakeAttributeWatermark.detect

        def interrupt(scheme, key, text):
            if text.endswith("case-3"):
                pack(scheme.runtime.writer.directory, root / "checkpoint.tar.gz")
                raise KeyboardInterrupt
            return original(scheme, key, text)

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with patch.object(FakeAttributeWatermark, "detect", interrupt):
                with self.assertRaises(KeyboardInterrupt):
                    collect(plan, root / "raw", runtime_factory=FakeRuntime)
            unpack(root / "checkpoint.tar.gz", root / "checkpoint")
            with (root / "checkpoint/events.jsonl").open("ab") as stream:
                stream.write(b'{"id":')
            tables = report([root / "checkpoint"], root / "report")
            self.assert_counts(tables, 2, 0, 2, 1)
            self.assertEqual(tables["completeness"][0]["status"], "interrupted")
            self.assertTrue(tables["completeness"][0]["truncated"])
            self.assertEqual(tables["failures"], [])

    def test_sink_failure_stops_writes_and_never_retries_computation(self):
        plan = failure_plan("--detection-batch-size", "2")
        original_write = BundleWriter._write_event
        original_detect = FakeAttributeWatermark.detect_batch
        writes, detections = [], 0

        def broken_write(writer, event):
            nonlocal detections
            writes.append(event["kind"])
            if event["kind"] == "detection":
                detections += 1
                if detections == 2:
                    writer.stream.write('{"id":')
                    writer.stream.flush()
                    raise OSError("disk full")
            original_write(writer, event)

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with patch.object(BundleWriter, "_write_event", broken_write):
                with patch.object(FakeAttributeWatermark, "detect_batch", autospec=True, side_effect=original_detect) as detect:
                    with self.assertRaisesRegex(OSError, "disk full"):
                        collect(plan, root / "raw", runtime_factory=FakeRuntime)
                    self.assertEqual(detect.call_count, 1)
            self.assertEqual(writes[-1], "detection")
            tables = report([root / "raw"], root / "report")
            self.assert_counts(tables, 0, 0, 4, 1)
            self.assertTrue(tables["completeness"][0]["truncated"])
            self.assertEqual(tables["completeness"][0]["status"], "interrupted")

    def test_completion_write_failure_leaves_readable_recoverable_prefix(self):
        plan = failure_plan()
        original_write = BundleWriter._write_event
        completions = 0

        def broken_write(writer, event):
            nonlocal completions
            if event["kind"] == "trial_complete":
                completions += 1
                if completions == 2:
                    raise OSError("completion write failed")
            original_write(writer, event)

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with patch.object(BundleWriter, "_write_event", broken_write):
                with self.assertRaisesRegex(OSError, "completion write failed"):
                    collect(plan, root / "raw", runtime_factory=FakeRuntime)
            first = report([root / "raw"], root / "first-report")
            self.assert_counts(first, 1, 0, 3, 1)
            collect(plan, root / "retry", runtime_factory=FakeRuntime, retry_from=root / "raw")
            final = report([root / "retry"], root / "final-report")
            self.assert_counts(final, 5, 0, 0, 0)
            self.assertEqual(final["completeness"][0]["inherited"], 0)
            self.assertEqual(len(final["detections"]), 10)

    def test_terminal_write_failure_does_not_erase_completed_trials(self):
        original_write = BundleWriter._write_event

        def broken_write(writer, event):
            if event["kind"] == "run_end":
                raise OSError("terminal write failed")
            original_write(writer, event)

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with patch.object(BundleWriter, "_write_event", broken_write):
                with self.assertRaisesRegex(OSError, "terminal write failed"):
                    collect(failure_plan(), root / "raw", runtime_factory=FakeRuntime)
            tables = report([root / "raw"], root / "report")
            self.assert_counts(tables, 5, 0, 0, 0)
            self.assertEqual(tables["completeness"][0]["status"], "interrupted")
            with self.assertRaisesRegex(ValueError, "no unfinished trials"):
                collect(failure_plan(), root / "retry", runtime_factory=FakeRuntime, retry_from=root / "raw")

    def test_cleanup_logging_failure_preserves_the_computation_exception(self):
        plan = failure_plan()
        original_write = BundleWriter._write_event
        failure = ValueError("original computation failure")

        def broken_write(writer, event):
            if event["kind"] == "timing" and event["status"] == "failed":
                raise OSError("failure logging failed")
            original_write(writer, event)

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with patch.object(BundleWriter, "_write_event", broken_write):
                with patch.object(FakeAttributeWatermark, "detect", side_effect=failure):
                    with self.assertRaises(ValueError) as raised:
                        collect(plan, root / "raw", runtime_factory=FakeRuntime)
            self.assertIs(raised.exception, failure)
            tables = report([root / "raw"], root / "report")
            self.assert_counts(tables, 0, 0, 4, 1)

    def test_paper_metrics_use_the_same_trial_outcomes(self):
        plan = resolve(parser().parse_args([
            "run", "--suite", "paper", "--scheme", "synthid", "--experiment", "matrix",
            "--cases", "2", "--repeats", "1", "--warmup", "0",
        ]))
        original = FakeAttributeWatermark.detect

        def detect(scheme, key, text):
            if "minimum wage" in text:
                raise ValueError("second paper case failed")
            return original(scheme, key, text)

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with patch.object(FakeAttributeWatermark, "detect", detect):
                with self.assertRaises(ValueError):
                    collect(plan, root / "raw", runtime_factory=FakeRuntime)
            tables = report([root / "raw"], root / "report")
        # Paper keys are grouped one trial at a time, so the first trial completes.
        self.assert_counts(tables, 1, 1, 0, 0)
        metrics = {row["metric"]: row for row in tables["paper_metrics"]}
        self.assertEqual((metrics["trial_complete"]["positives"], metrics["trial_failed"]["positives"]), (1, 1))
        self.assertEqual(metrics["trial_interrupted"]["positives"], 0)
        self.assertEqual(metrics["trial_failed"]["unit"], "trial")
        self.assertNotIn("trial_with_errors", metrics)

    def test_successful_terminal_requires_actual_completion_markers(self):
        with tempfile.TemporaryDirectory() as temp:
            raw = Path(temp) / "raw"
            with BundleWriter(raw, {"planned_ids": ["missing"]}):
                pass
            with self.assertRaisesRegex(ValueError, "unfinished trials"):
                read_bundle(raw)
        self.assertEqual(trial_outcomes(["missing"], []), {"missing": "not_started"})
