"""Standardized independent-key comparison planning and collection."""

from pathlib import Path
from importlib.util import find_spec
import tempfile
import unittest

from attribute_based_watermarking import AttributeBasedWatermark, MetadataRecorder
from attribute_based_watermarking.attributes import AttributeExtractor, KeywordClassifier
from attribute_based_watermarking.constraints import InnerProductCPRF
from attribute_based_watermarking.synthid import SynthIDWatermark
from experiments.benchmarks.bundle import read_experiment
from experiments.benchmarks.comparison import calibration, fit_threshold, summarize
from experiments.benchmarks.publication import LiteralPrefixPublication
from experiments.benchmarks.run import collect, parser
from experiments.benchmarks.suites import planned_ids, resolve
from helpers import FakeSynthIDBackend
from test_benchmark_bundles import FakeRuntime


class BenchmarkComparisonTests(unittest.TestCase):
    def test_comparison_matches_historical_protocol_and_all_families(self):
        plan = resolve(parser().parse_args(["plan", "--suite", "comparison"]))
        self.assertEqual(len(planned_ids(plan)), 768)
        self.assertEqual([p["family"] for p in plan["points"]], ["synthid", "prc"])
        for point in plan["points"]:
            self.assertEqual((point["repeats"], point["calibration_repeats"]), (128, 32))
            self.assertEqual((point["token_budget"], point["raw_min_new_tokens"]), (400, 464))
            self.assertEqual(point["baseline_sources"], ["generation_baseline"])
            self.assertTrue(point["independent_keys"])
            self.assertEqual(point["key_group_size"], 1)
            alone = resolve(parser().parse_args(["plan", "--suite", "comparison", "--scheme", point["family"]]))
            self.assertEqual(alone["points"], [point])
        self.assertEqual(plan["model_revision"], "a09a35458c702b33eeacc393d103063234e8bc28")

    def test_independent_batches_freeze_before_evaluation_and_keep_row_keys(self):
        batches = []

        class Backend(FakeSynthIDBackend):
            def generate(self, prompt, keys, options):
                text = super().generate(prompt, keys, options)
                if keys is None:
                    runtime.capture_baselines([text])
                return text

            def generate_batch(self, prompts, keys, options):
                if keys and keys[0] is not None:
                    batches.append(list(keys))
                outputs = []
                for index, (prompt, key) in enumerate(zip(prompts, keys, strict=True)):
                    with runtime.writer.scope(batch_index=index):
                        outputs.append(self.generate(prompt, key, options))
                return outputs

            def score(self, text, keys):
                score = super().score(text, keys)
                runtime.writer.emit("synthid", "detector_scores", {"weighted_mean_score": score})
                return score

            def score_batch(self, texts, keys):
                scores = []
                for index, (text, key) in enumerate(zip(texts, keys, strict=True)):
                    with runtime.writer.scope(batch_index=index):
                        scores.append(self.score(text, key))
                return scores

        class Runtime(FakeRuntime):
            def __init__(self, plan, writer):
                super().__init__(plan, writer)
                writer.record("environment", gpu="unit-test", packages={})

            def scheme(self, point, options):
                nonlocal runtime
                runtime = self
                return AttributeBasedWatermark(
                    attributes=AttributeExtractor(
                        ("medicine", "economics", "art", "software", "sports"),
                        KeywordClassifier(), InnerProductCPRF(),
                    ),
                    watermark=SynthIDWatermark(backend=Backend()),
                )

        runtime = None
        plan = resolve(parser().parse_args([
            "run", "--suite", "comparison", "--scheme", "synthid", "--repeats", "3",
            "--calibration-repeats", "1", "--generation-batch-size", "2", "--detection-batch-size", "2",
        ]))
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            collect(plan, root / "raw", runtime_factory=Runtime)
            manifest, events, _ = read_experiment(root / "raw")
            trials = [e for e in events if e["kind"] == "trial"]
            self.assertEqual(len(trials), 9)
            self.assertEqual(len({e["key_group_id"] for e in trials}), 9)
            self.assertEqual(sum(e["kind"] == "detection" for e in events), 108)
            frozen = next(e for e in events if e["kind"] == "calibration")
            self.assertEqual(frozen["thresholds"], calibration(manifest, events, "synthid", "comparison-400"))
            self.assertTrue(all(e["id"] > frozen["id"] for e in trials if e["split"] == "evaluation"))
            self.assertTrue(all(len(set(map(tuple, batch))) == len(batch) for batch in batches))
            summary = summarize([root / "raw"], root / "comparison")
            heldout = [r for r in summary if r["cohort"] == "calibrated_heldout" and r["metric"] == "intended"]
            self.assertEqual(len(heldout), 2)
            self.assertTrue(all(r["pairs"] == 6 and r["rate"] == 1 for r in heldout))
            changed = [dict(e) for e in events]
            for event in changed:
                if event["kind"] == "detection" and next(t for t in trials if t["trial_id"] == event["trial_id"])["split"] == "evaluation":
                    event.update(score=-100, weighted_mean_score=-100)
            self.assertEqual(calibration(manifest, changed, "synthid", "comparison-400"), frozen["thresholds"])

    def test_literal_prefix_fallback_uses_existing_text(self):
        class Codec:
            def decode(self, ids):
                return {0: "", 1: "a", 2: "abc", 3: "ab", 4: "abcd"}[len(ids)]

            def encode(self, text, **kwargs):
                return list(range({"": 0, "a": 1, "ab": 3, "abc": 2, "abcd": 4}[text]))

        with MetadataRecorder().capture() as events:
            result = LiteralPrefixPublication().stabilize_prefix(Codec(), [0, 1, 2, 3], 2)
        self.assertEqual((result.text, result.token_ids), ("abc", (0, 1)))
        self.assertEqual(events[-1]["name"], "exact_prefix_fallback")

    def test_calibration_threshold_separates_signal_from_controls(self):
        cutoff = fit_threshold([0.8, 0.9], [0.4, 0.5], [0.3, 0.4])
        self.assertTrue(0.5 < cutoff <= 0.8)

    @unittest.skipUnless(all(find_spec(name) for name in ("torch", "transformers")),
                         "optional model dependencies not installed")
    def test_prc_last_token_distribution_matches_full_prefix_projection(self):
        from inspect import signature
        from unittest.mock import patch
        import torch
        from attribute_based_watermarking import GenerationOptions
        from test_batching import HuggingFaceBatchTests

        fixture = HuggingFaceBatchTests()
        fixture.setUp()
        model = fixture.lm.model
        ids = [3, 4, 5, 6, 7]
        options = GenerationOptions(top_k=0, top_p=1)
        with torch.no_grad():
            expected = fixture.lm._next_token_distribution(
                model(input_ids=torch.tensor([ids]), use_cache=False).logits[0, -1].float(), options,
            )
        original = model.forward
        calls = []

        def forward(*args, **kwargs):
            calls.append(kwargs)
            return original(*args, **kwargs)

        forward.__signature__ = signature(original)
        with patch.object(model, "forward", forward):
            actual = fixture.lm.next_token_probabilities(ids, options)
        torch.testing.assert_close(actual, expected)
        self.assertFalse(calls[0]["use_cache"])
        if "logits_to_keep" in signature(original).parameters:
            self.assertEqual(calls[0]["logits_to_keep"], 1)
