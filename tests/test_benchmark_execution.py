"""Benchmark execution choices are independent, explicit, and honored."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from attribute_based_watermarking import GenerationOptions, MetadataRecorder
from attribute_based_watermarking.prc import BalancedPartitionChannel
from experiments.benchmarks.adapters import RecordedKeywordClassifier, RecordedPRCChannel
from experiments.benchmarks.analyze import report
from experiments.benchmarks.bundle import read_bundle
from experiments.benchmarks.run import collect, parser
from experiments.benchmarks.runtime import BenchmarkRuntime, options_for
from experiments.benchmarks.suites import EXECUTION_FIELDS, SUITES, experiment_plan, resolve, synthid_plan
from test_benchmark_bundles import FakeAttributeWatermark, FakeRuntime


class BenchmarkExecutionTests(unittest.TestCase):
    def test_method_selection_does_not_change_protocols(self):
        for suite in SUITES:
            common = ["plan", "--suite", suite, "--cases", "2", "--repeats", "1", "--warmup", "0"]
            together = resolve(parser().parse_args([*common, "--scheme", "all"]))
            families = ["synthid"] if suite.startswith("synthid-") else ["prc", "synthid"]
            for family in families:
                with self.subTest(suite=suite, family=family):
                    alone = resolve(parser().parse_args([*common, "--scheme", family]))
                    expected = [point for point in together["points"] if point["family"] == family]
                    self.assertEqual(alone["points"], expected)
                    self.assertTrue(all(set(EXECUTION_FIELDS) <= point.keys() for point in expected))

    def test_publication_and_minimum_lengths_are_independent(self):
        common = ["plan", "--suite", "generic", "--scheme", "synthid",
                  "--min-new-tokens", "3", "--raw-margin", "20", "--raw-min-new-tokens", "7"]
        for publish in (False, True):
            with self.subTest(publish=publish):
                flag = "--publish-exact" if publish else "--no-publish-exact"
                point = resolve(parser().parse_args([*common, flag]))["points"][0]
                options = options_for(point)
                self.assertEqual((options.max_new_tokens, options.min_new_tokens), (110, 3))
                raw = BenchmarkRuntime.raw_options(options, point)
                self.assertEqual((raw.max_new_tokens, raw.min_new_tokens), (130, 7))
                runtime = SimpleNamespace(
                    model=SimpleNamespace(generate_batch=Mock(return_value=["raw"])),
                    raw_options=BenchmarkRuntime.raw_options,
                    publish=Mock(return_value=["published"]),
                )
                result = BenchmarkRuntime.controls(runtime, ["prompt"], options, point)
                self.assertEqual(result, ["published"] if publish else ["raw"])
                actual = runtime.model.generate_batch.call_args.args[1]
                self.assertEqual(actual, raw if publish else options)
                self.assertEqual(runtime.publish.call_count, int(publish))
        # A PRC control does not silently enable publication based on the family.
        point["family"] = "prc"
        point["publish_exact"] = False
        runtime.publish.reset_mock()
        BenchmarkRuntime.controls(runtime, ["prompt"], options, point)
        runtime.publish.assert_not_called()

    def test_stage_batches_and_key_groups_are_independent(self):
        for family in ("prc", "synthid"):
            with self.subTest(family=family), tempfile.TemporaryDirectory() as temp:
                generation_sizes, baseline_sizes = [], []

                class TrackingScheme(FakeAttributeWatermark):
                    def generate_batch(self, key, prompts, *, options):
                        generation_sizes.append(len(prompts))
                        return super().generate_batch(key, prompts, options=options)

                class TrackingRuntime(FakeRuntime):
                    def scheme(self, point, options):
                        return TrackingScheme(self)

                    def controls(self, prompts, options, point):
                        baseline_sizes.append(len(prompts))
                        return super().controls(prompts, options, point)

                plan = resolve(parser().parse_args([
                    "run", "--suite", "generic", "--scheme", family,
                    "--baseline-sources", "independent", "--generation-batch-size", "2",
                    "--baseline-batch-size", "1", "--detection-batch-size", "3",
                    "--key-group-size", "all", "--no-record-agreement",
                ]))
                point = plan["points"][0]
                plan["points"] = [point]
                point["cases"] = [{"id": str(i), "prompt": str(i), "targets": []} for i in range(4)]
                root = Path(temp)
                collect(plan, root / "raw", runtime_factory=TrackingRuntime)
                _, events, _ = read_bundle(root / "raw")
                self.assertEqual(generation_sizes, [2, 2])
                self.assertEqual(baseline_sizes, [1, 1, 1, 1])
                detection_batches = [event["batch_size"] for event in events
                                     if event["kind"] == "timing" and event["stage"] == "detect_batch"]
                self.assertEqual(detection_batches, [3, 3])
                self.assertEqual(len({event["key_group_id"] for event in events if event["kind"] == "trial"}), 1)
                config = next(event for event in events if event["kind"] == "configuration")
                self.assertEqual(config["execution"], {field: point[field] for field in EXECUTION_FIELDS})
                tables = report([root / "raw"], root / "report")
                self.assertEqual(tables["conditions"][0]["execution"], config["execution"])

    def test_baseline_reuse_is_separate_from_baseline_source(self):
        for reuse in (False, True):
            with self.subTest(reuse=reuse), tempfile.TemporaryDirectory() as temp:
                sizes = []

                class TrackingRuntime(FakeRuntime):
                    def controls(self, prompts, options, point):
                        sizes.append(len(prompts))
                        return super().controls(prompts, options, point)

                plan = resolve(parser().parse_args([
                    "run", "--suite", "synthid-study", "--cases", "2", "--repeats", "1",
                    "--baseline-sources", "independent",
                    "--reuse-baselines" if reuse else "--no-reuse-baselines",
                ]))
                root = Path(temp)
                collect(plan, root / "raw", runtime_factory=TrackingRuntime)
                _, events, _ = read_bundle(root / "raw")
                self.assertEqual(len(sizes), 1 if reuse else 2)
                controls = [event for event in events if event["kind"] == "response" and event["baseline_source"] == "independent"]
                self.assertEqual({event["baseline_source"] for event in controls}, {"independent"})
                self.assertEqual(sum(event["source_response_id"] is not None for event in controls), 2 if reuse else 0)

    def test_recovery_cache_is_explicit_and_bounded(self):
        for cache_size in (0, 1, 2):
            with self.subTest(cache_size=cache_size):
                recorder = MetadataRecorder()
                runtime = SimpleNamespace(model=Mock(), metadata=recorder, stage=recorder.timing)
                channel = RecordedPRCChannel(runtime, GenerationOptions(), point={"prc_recovery_cache_size": cache_size})
                with patch.object(BalancedPartitionChannel, "recover_batch", return_value=[(0, 1)]) as recover:
                    with recorder.capture() as events:
                        for text in ("first", "second", "first"):
                            self.assertEqual(channel.recover(text, burn_in_tokens=0, bit_count=2,
                                                             options=GenerationOptions()), (0, 1))
                self.assertEqual(recover.call_count, 2 if cache_size == 2 else 3)
                reused = [event["payload"]["reused"] for event in events if event.get("name") == "recovery"]
                self.assertEqual(reused, [False, False, cache_size == 2])

    def test_classifier_cache_scope_is_explicit(self):
        point = resolve(parser().parse_args(["plan", "--suite", "generic", "--scheme", "synthid"]))["points"][0]
        for scope in ("condition", "run"):
            with self.subTest(scope=scope):
                classifier = RecordedKeywordClassifier(cache_size=2)
                classifier.score("medicine", ("medicine",))
                runtime = SimpleNamespace(classifier=classifier, attributes=object(), model=Mock())
                point.update(classifier_cache_size=2, classifier_cache_scope=scope)
                BenchmarkRuntime.scheme(runtime, point, options_for(point))
                self.assertEqual(len(classifier.cache), 0 if scope == "condition" else 1)
        classifier = RecordedKeywordClassifier(cache_size=0)
        with MetadataRecorder().capture() as events:
            classifier.score("medicine", ("medicine",))
            classifier.score("medicine", ("medicine",))
        self.assertEqual([event["payload"]["reused"] for event in events if event.get("name") == "scores"], [False, False])

    def test_diagnostic_order_and_sample_sharing_can_be_selected(self):
        for before in (False, True):
            with self.subTest(before=before), tempfile.TemporaryDirectory() as temp:
                plan = resolve(parser().parse_args([
                    "run", "--suite", "generic", "--scheme", "synthid", "--cases", "1",
                    "--diagnostics-before-detection" if before else "--no-diagnostics-before-detection",
                ]))
                root = Path(temp)
                collect(plan, root / "raw", runtime_factory=FakeRuntime)
                _, events, _ = read_bundle(root / "raw")
                agreement = next(event["id"] for event in events if event["kind"] == "agreement")
                detection = next(event["id"] for event in events if event["kind"] == "detection")
                self.assertEqual(agreement < detection, before)
        for share, count in ((False, 13), (True, 8)):
            plan = resolve(parser().parse_args([
                "plan", "--suite", "paper", "--scheme", "synthid",
                "--share-synthid-paper-samples" if share else "--no-share-synthid-paper-samples",
            ]))
            self.assertEqual(len(plan["points"]), count)
            self.assertTrue(all(point["share_samples_across_views"] == share for point in plan["points"]))

    def test_paper_metrics_keep_both_controls_without_duplicating_watermarked_trials(self):
        class PositiveControlRuntime(FakeRuntime):
            def controls(self, prompts, options, point):
                return ["watermarked control " + prompt for prompt in prompts]

        plan = resolve(parser().parse_args([
            "run", "--suite", "paper", "--scheme", "synthid", "--experiment", "matrix",
            "--cases", "1", "--repeats", "1", "--warmup", "0",
            "--baseline-sources", "independent", "generation_baseline",
        ]))
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            collect(plan, root / "raw", runtime_factory=PositiveControlRuntime)
            tables = report([root / "raw"], root / "report")
        metrics = {row["metric"]: row for row in tables["paper_metrics"]}
        independent = metrics["baseline_false_positive_independent"]
        baseline = metrics["baseline_false_positive_generation_baseline"]
        self.assertEqual((independent["scored"], independent["conditional_rate"]), (5, 1.0))
        self.assertEqual((baseline["scored"], baseline["conditional_rate"]), (5, 0.0))
        self.assertEqual(metrics["watermarked_open_acceptance"]["scored"], 1)

    def test_warmup_uses_explicit_case_count_and_key_groups(self):
        plan = resolve(parser().parse_args([
            "run", "--suite", "generic", "--scheme", "synthid", "--warmup", "1",
            "--warmup-cases", "4", "--key-group-size", "2",
            "--generation-batch-size", "3", "--no-record-agreement",
        ]))
        plan["points"] = plan["points"][:1]
        with tempfile.TemporaryDirectory() as temp:
            raw = Path(temp) / "raw"
            collect(plan, raw, runtime_factory=FakeRuntime)
            _, events, _ = read_bundle(raw)
        warmup = [event for event in events if event["kind"] == "trial" and event.get("warmup")]
        self.assertEqual(len(warmup), 4)
        self.assertEqual(len({event["trial_id"] for event in warmup}), 4)
        self.assertEqual(len({event["key_group_id"] for event in warmup}), 2)
        batches = [event["batch_size"] for event in events
                   if event["kind"] == "timing" and event["stage"] == "generate_batch" and event.get("warmup")]
        self.assertEqual(batches, [2, 2])

    def test_shared_views_cannot_override_independent_settings(self):
        point = experiment_plan("matrix")[0]
        with self.assertRaisesRegex(ValueError, "identical execution"):
            synthid_plan([{**point, "detection_batch_size": 1}, {**point, "detection_batch_size": 2}])

    def test_invalid_execution_settings_fail_during_planning(self):
        for extra in (["--generation-batch-size", "0"], ["--classifier-cache-size", "-1"],
                      ["--cutoff", "nan"], ["--baseline-sources", "independent", "independent"],
                      ["--share-synthid-paper-samples"],
                      ["--key-group-size", "0"], ["--warmup-cases", "0"],
                      ["--publish-exact", "--raw-min-new-tokens", "1000"]):
            with self.subTest(extra=extra):
                with self.assertRaises(ValueError):
                    resolve(parser().parse_args(["plan", "--suite", "generic", "--scheme", "synthid", *extra]))
