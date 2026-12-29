"""Conditional rates expose coverage and exclude unrequested observations."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.benchmarks.analyze import report
from experiments.benchmarks.paper_metrics import summarize_rate
from experiments.benchmarks.run import collect, parser
from experiments.benchmarks.suites import resolve
from test_benchmark_bundles import FakeAttributeWatermark, FakeRuntime
from test_benchmark_failures import failure_plan


def paper_plan(*extra):
    return resolve(parser().parse_args([
        "run", "--suite", "paper", "--scheme", "synthid", "--experiment", "matrix",
        "--cases", "1", "--repeats", "1", "--warmup", "0", *extra,
    ]))


class BenchmarkRateTests(unittest.TestCase):
    def test_shared_summary_distinguishes_partial_missing_and_ineligible_data(self):
        for values, eligible, positives, scored, rate, coverage in (
            ([True] + [None] * 99, 100, 1, 1, 1.0, 0.01),
            ([False] + [None] * 99, 100, 0, 1, 0.0, 0.01),
            ([True, False, None], 3, 1, 2, 0.5, 2 / 3),
            ([], 4, 0, 0, None, 0.0),
            ([], 0, 0, 0, None, None),
        ):
            with self.subTest(eligible=eligible, scored=scored, positives=positives):
                self.assertEqual(summarize_rate(values, eligible=eligible), {
                    "eligible": eligible, "scored": scored, "unavailable": eligible - scored,
                    "positives": positives, "conditional_rate": rate, "scoring_coverage": coverage,
                })

    def test_partial_reports_keep_scoring_coverage_separate_from_trial_completion(self):
        original = FakeAttributeWatermark.detect

        def detect(scheme, key, text):
            if text.endswith("case-1"):
                raise ValueError("second case cannot be scored")
            return original(scheme, key, text)

        for agreement in (False, True):
            with self.subTest(agreement=agreement), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                plan = failure_plan("--record-agreement" if agreement else "--no-record-agreement")
                with patch.object(FakeAttributeWatermark, "detect", detect):
                    with self.assertRaises(ValueError):
                        collect(plan, root / "raw", runtime_factory=FakeRuntime)
                tables = report([root / "raw"], root / "report")
                rates = {row["baseline_source"]: row for row in tables["detection_rates"]}
                marked = rates["watermarked"]
                self.assertEqual((marked["eligible"], marked["scored"], marked["unavailable"]), (4, 1, 3))
                self.assertEqual((marked["conditional_rate"], marked["scoring_coverage"]), (1.0, 0.25))
                baseline = rates["generation_baseline"]
                self.assertEqual((baseline["conditional_rate"], baseline["scoring_coverage"]), (None, 0.0))
                self.assertEqual(baseline["unavailable"], 4)
                complete = tables["completeness"][0]
                self.assertEqual((complete["planned"], complete["completed"], complete["not_started"]), (5, 0, 1))
                if agreement:
                    comparison = tables["classifier_agreement"][0]
                    self.assertEqual((comparison["eligible"], comparison["scored"]), (4, 0))
                    self.assertEqual((comparison["conditional_rate"], comparison["scoring_coverage"]), (None, 0.0))
                else:
                    self.assertEqual(tables["classifier_agreement"], [])
                for row in tables["detection_rates"] + tables["classifier_agreement"]:
                    self.assertNotIn("rate", row)
                    self.assertNotIn("acceptance_rate", row)

    def test_open_only_paper_run_has_no_eligible_topic_decisions(self):
        plan = paper_plan("--policy-source", "open")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            collect(plan, root / "raw", runtime_factory=FakeRuntime)
            tables = report([root / "raw"], root / "report")
        metrics = {row["metric"]: row for row in tables["paper_metrics"]}
        for name in ("all_intended_policies_accept", "any_non_target_policy_accepts",
                     "observed_label_tpr", "baseline_false_positive_independent"):
            row = metrics[name]
            self.assertEqual((row["eligible"], row["unavailable"]), (0, 0))
            self.assertEqual((row["conditional_rate"], row["scoring_coverage"]), (None, None))
        marked = metrics["watermarked_open_acceptance"]
        self.assertEqual((marked["eligible"], marked["conditional_rate"], marked["scoring_coverage"]), (1, 1.0, 1.0))
        self.assertTrue(all(row["eligible"] == 0 and row["unavailable"] == 0 for row in tables["paper_matrices"]))
        self.assertTrue(all(row["scoring_coverage"] == 1.0 for row in tables["detection_rates"]))

    def test_assigned_topic_distinguishes_missing_from_unrequested_decisions(self):
        original = FakeAttributeWatermark.detect
        for failing in (False, True):
            with self.subTest(failing=failing), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                plan = paper_plan("--policy-source", "assigned_topic")

                def detect(scheme, key, text):
                    if failing:
                        raise ValueError("requested topic could not be scored")
                    return original(scheme, key, text)

                with patch.object(FakeAttributeWatermark, "detect", detect):
                    if failing:
                        with self.assertRaises(ValueError):
                            collect(plan, root / "raw", runtime_factory=FakeRuntime)
                    else:
                        collect(plan, root / "raw", runtime_factory=FakeRuntime)
                tables = report([root / "raw"], root / "report")
                metrics = {row["metric"]: row for row in tables["paper_metrics"]}
                intended = metrics["intended_topic_detection"]
                self.assertEqual((intended["eligible"], intended["unavailable"]), (1, int(failing)))
                self.assertEqual(intended["scoring_coverage"], 0.0 if failing else 1.0)
                self.assertEqual(intended["conditional_rate"], None if failing else 1.0)
                baseline = metrics["baseline_false_positive_independent"]
                self.assertEqual(baseline["eligible"], 1)
                self.assertEqual(baseline["conditional_rate"], None if failing else 0.0)
                self.assertEqual(baseline["scoring_coverage"], 0.0 if failing else 1.0)
                self.assertEqual(metrics["watermarked_open_acceptance"]["eligible"], 0)
                self.assertEqual(metrics["any_non_target_policy_accepts"]["eligible"], 0)
                for row in tables["paper_matrices"]:
                    if row["subset"] == "all_trials":
                        self.assertEqual(row["eligible"], int(row["policy"] == "medicine"))
                        self.assertEqual(row["unavailable"], int(failing and row["policy"] == "medicine"))
