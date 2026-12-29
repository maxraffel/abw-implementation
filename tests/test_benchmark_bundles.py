"""The benchmark contract can be exercised without models or accelerators."""

from attribute_based_watermarking.attribute_watermark import AttributeBasedWatermark
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from attribute_based_watermarking import (
    AttributeWatermarkBase,
    DetectionResult,
    GeneratedText,
)
from experiments.benchmarks.analyze import paper_trials, report
from experiments.benchmarks.bundle import BundleWriter, read_bundle
from experiments.benchmarks.paper_metrics import aggregate
from experiments.benchmarks.prompts import load_prompt_library
from experiments.benchmarks.run import collect, parser
from experiments.benchmarks.runtime import format_prompt
from experiments.benchmarks.suites import (
    experiment_plan,
    planned_ids,
    resolve,
    synthid_plan,
)
from experiments.benchmarks.transfer import digest, pack, unpack


class FakeAttributeWatermark(AttributeWatermarkBase):
    fingerprint = "fake"

    def __init__(self, runtime):
        self.specification = {"classifier": "fake"}
        self.runtime = runtime
        self.emit = runtime.writer.observer("fake-scheme")

    def keygen(self):
        return "opaque"

    def issue(self, master_key, policy):
        return policy

    def generate(self, master_key, prompt, *, options):
        return self.generate_batch(master_key, [prompt], options=options)[0]

    def generate_batch(self, master_key, prompts, *, options):
        self.emit("generate_batch", {"prompts": len(prompts)}, version=2)
        self.runtime.capture_baselines(["baseline " + prompt for prompt in prompts])
        outputs = []
        for index, prompt in enumerate(prompts):
            with self.runtime.writer.scope(batch_index=index, attribute_role="generation"):
                self.runtime.writer.emit("attributes", "encoded", {"attributes": [0], "labels": ["medicine"]})
            outputs.append(GeneratedText("watermarked " + prompt))
        return outputs

    def detect(self, detection_key, text):
        if "unavailable" in text:
            raise ValueError("Unscorable text")
        with self.runtime.writer.scope(attribute_role="detection"):
            self.runtime.writer.emit("attributes", "encoded", {"attributes": [0], "labels": ["medicine"]})
        return DetectionResult(text.startswith("watermarked"), score=0.8)


class FakeRuntime:
    sync = None

    def __init__(self, plan, writer):
        self.writer = writer
        self.baselines = {}
        self.shared_controls = {}

    def scheme(self, point, options):
        return FakeAttributeWatermark(self)

    def prompt(self, text):
        return text, [1, 2]

    def set_seed(self, seed):
        pass

    def token_ids(self, text):
        return list(range(len(text.split())))

    def capture_baselines(self, texts):
        trials = self.writer.context["trial_ids"]
        if "batch_index" in self.writer.context:
            trials = [trials[self.writer.context["batch_index"]]]
        for trial, text in zip(trials, texts, strict=True):
            event = self.writer.record(
                "response",
                trial_id=trial,
                text=text,
                role="baseline",
                baseline_source="generation_baseline",
                token_ids=self.token_ids(text),
            )
            self.baselines[trial] = (text, event)

    def controls(self, prompts, options, point):
        return ["baseline " + prompt for prompt in prompts]

    def labels(self, attributes):
        return ["medicine"] if attributes == (0,) else []

    def classify(self, text):
        if "unavailable" in text:
            raise ValueError("Unscorable text")
        vector = (
            int(
                "empty" in text or ("mismatch" in text and text.startswith("baseline"))
            ),
        )
        return {
            "attributes": list(vector),
            "labels": self.labels(vector),
            "scores": {"medicine": float(not vector[0])},
            "reused": False,
        }


class BenchmarkBundleTests(unittest.TestCase):
    def test_scalar_baseline_callbacks_follow_the_current_batch_member(self):
        from types import SimpleNamespace
        from attribute_based_watermarking import GenerationOptions
        from experiments.benchmarks.runtime import BenchmarkRuntime

        with tempfile.TemporaryDirectory() as temp:
            with BundleWriter(Path(temp) / "raw", {}) as writer:
                runtime = SimpleNamespace(
                    metadata=writer, baselines={}, token_ids=lambda text: list(text.encode())
                )
                with writer.scope(trial_ids=["first", "second"]):
                    for index, text in enumerate(("medicine", "sports")):
                        with writer.scope(batch_index=index):
                            BenchmarkRuntime.capture_baselines(runtime, [text], GenerationOptions())
                self.assertEqual(runtime.baselines["first"][0], "medicine")
                self.assertEqual(runtime.baselines["second"][0], "sports")
                self.assertNotEqual(runtime.baselines["first"][1], runtime.baselines["second"][1])

    def test_compact_synthid_scores_survive_export_and_cutoff_changes(self):
        from attribute_based_watermarking.attributes import AttributeExtractor, KeywordClassifier
        from attribute_based_watermarking.constraints import InnerProductCPRF
        from attribute_based_watermarking.synthid import SynthIDWatermark, SynthIDWatermarkConfig
        from experiments.benchmarks.replay import comparison_rows, main as compare_scores
        from experiments.benchmarks.runtime import BenchmarkRuntime
        from experiments.benchmarks.adapters import RecordedSynthIDBackend

        class NumericModel:
            model_id = "local-fixture"
            revision = "fixed"
            eos_token_id = None

            def encode(self, text, **kwargs):
                return [ord(char) for char in text]

            def generate(self, prompt, options, **kwargs):
                return prompt + " 123456789"

            def generate_batch(self, prompts, options, **kwargs):
                return [self.generate(prompt, options) for prompt in prompts]

        class FixtureConfig:
            def __init__(self, **settings):
                self.__dict__.update(settings)

            def to_dict(self):
                return dict(self.__dict__)

        class ReplayRuntime(FakeRuntime):
            capture_baselines = BenchmarkRuntime.capture_baselines
            classify = BenchmarkRuntime.classify

            def __init__(self, plan, writer):
                super().__init__(plan, writer)
                self.metadata = writer
                self.model = NumericModel()
                self.attributes = AttributeExtractor(
                    ["medicine", "sports"], KeywordClassifier(), InnerProductCPRF()
                )

            def stage(self, name):
                return self.writer.timing(name)

            def scheme(self, point, options):
                return AttributeBasedWatermark(
                    attributes=self.attributes,
                    watermark=SynthIDWatermark(
                        backend=RecordedSynthIDBackend(self, point),
                        config=SynthIDWatermarkConfig(depth=point["depth"]),
                    ),
                )

            def token_ids(self, text):
                return self.model.encode(text)

        plan = resolve(parser().parse_args([
            "run", "--suite", "generic", "--scheme", "synthid", "--cases", "2",
        ]))
        plan["points"] = plan["points"][:1]
        plan.update(vocabulary=["medicine", "sports"], policy_source="all_labels")
        plan["points"][0].update(
            cases=[{"id": label, "prompt": label, "targets": []}
                   for label in ["medicine", "sports", "medicine surgery"]],
            generation_batch_size=2,
            baseline_sources=["generation_baseline", "independent"],
        )
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            raw, restored = root / "raw", root / "restored"
            expected_scores = []
            original_scores = RecordedSynthIDBackend._scores

            def recorded_scores(backend, text, keys):
                scores = original_scores(backend, text, keys)
                expected_scores.append(scores)
                return scores

            with (
                patch.object(RecordedSynthIDBackend, "_configuration", return_value=FixtureConfig()),
                patch.object(RecordedSynthIDBackend, "_scores", autospec=True, side_effect=recorded_scores),
            ):
                self.assertEqual(collect(plan, raw, runtime_factory=ReplayRuntime), 0)
            archive = root / "raw.tar.gz"
            pack(raw, archive)
            unpack(archive, restored)
            manifest, events, _ = read_bundle(restored)
            detections = [r for r in events if r["kind"] == "detection"]
            self.assertEqual(len(detections), 27)
            self.assertEqual([(r["score"], r["weighted_mean_score"]) for r in detections], expected_scores)
            with patch.object(NumericModel, "generate", side_effect=AssertionError("generation requested")):
                compared = list(comparison_rows(restored))
                output = root / "scores.csv"
                with patch("sys.argv", ["replay", str(restored), "--output", str(output),
                                        "--mean-cutoff", "0.52", "--weighted-cutoff", "0.55"]):
                    compare_scores()
            self.assertEqual(len(compared), 27)
            self.assertEqual({r["baseline_source"] for r in compared},
                             {"watermarked", "generation_baseline", "independent"})
            for event, row in zip(detections, compared, strict=True):
                self.assertEqual(row["mean_score"], event["score"])
                self.assertEqual(row["weighted_mean_score"], event["weighted_mean_score"])
                self.assertEqual(row["response_id"], event["response_id"])
                self.assertEqual(row["policy"], event["policy"])
            import csv

            with output.open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertTrue(all((r["mean_detected"] == "True") == (float(r["mean_score"]) >= 0.52) for r in rows))
            self.assertTrue(all((r["weighted_detected"] == "True") == (float(r["weighted_mean_score"]) >= 0.55) for r in rows))
            logged = (restored / "events.jsonl").read_text()
            for field in ("master_key", "keys", "g_values", "mask", "layer_sums", "token_positions"):
                self.assertNotIn(f'"{field}":', logged)
            self.assertEqual({p.name for p in restored.iterdir()}, {"manifest.json", "events.jsonl"})

    def test_exports_omit_snapshots_and_private_data(self):
        from experiments.benchmarks.transfer import allowed_file

        for name in ("../escape", "/private/escape", "private/../../escape", "private//file"):
            self.assertFalse(allowed_file(name))
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            raw = root / "raw"
            with BundleWriter(raw, {"planned_ids": []}):
                pass
            (raw / "private").mkdir()
            (raw / "private/old-keys.json").write_text("{}")
            (raw / "source.tar.gz").write_bytes(b"old snapshot")
            pack(raw, root / "valid.tar.gz")
            unpack(root / "valid.tar.gz", root / "restored")
            self.assertEqual({p.name for p in (root / "restored").iterdir()},
                             {"manifest.json", "events.jsonl"})
            (raw / "parents").mkdir()
            (raw / "parents/link").symlink_to(root / "restored", target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "symlinks"):
                pack(raw, root / "invalid.tar.gz")

    def test_vocabulary_essays_cover_extended_vocabulary(self):
        plan = resolve(parser().parse_args([
            "plan", "--suite", "construction-dolly", "--scheme", "all",
            "--prompt-library", "vocabulary-essays",
        ]))
        for point in plan["points"]:
            self.assertEqual(
                [case["targets"] for case in point["cases"]],
                [[attribute] for attribute in plan["vocabulary"]],
            )
            self.assertEqual(len({case["id"] for case in point["cases"]}), 20)
            self.assertTrue(all("about 263 words" in c["prompt"] for c in point["cases"]))

    def test_vocabulary_essay_lengths_follow_paper_conditions(self):
        plan = resolve(parser().parse_args([
            "plan", "--suite", "paper", "--scheme", "all", "--experiment", "tpr",
            "--prompt-library", "vocabulary-essays",
        ]))
        for point in plan["points"]:
            words = (3 * point["token_budget"] + 3) // 4
            self.assertTrue(all(
                f"about {words} words" in case["prompt"] for case in point["cases"]
            ))
        self.assertEqual(len(set(planned_ids(plan))), len(planned_ids(plan)))

    def test_vocabulary_essays_handle_natural_lengths_and_case_cap(self):
        plan = resolve(parser().parse_args([
            "plan", "--suite", "synthid-minimum", "--scheme", "synthid",
            "--prompt-library", "vocabulary-essays", "--cases", "2",
        ]))
        self.assertEqual([len(p["cases"]) for p in plan["points"]], [2, 2])
        self.assertEqual(plan["points"][0]["cases"], plan["points"][1]["cases"])
        self.assertIn("about 300 words", plan["points"][1]["cases"][0]["prompt"])
        self.assertTrue(all(p["token_budget"] is None for p in plan["points"]))

    def test_custom_prompt_library_is_reused_and_recorded(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            library = root / "custom.json"
            library.write_text(
                json.dumps(
                    {
                        "source": {"dataset": "example"},
                        "cases": [
                            {"id": "b", "prompt": "Describe a library."},
                            {
                                "id": "a",
                                "prompt": "Explain a medical concept.",
                                "targets": ["medicine"],
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )
            common = [
                "--prompt-library",
                str(library),
                "--cases",
                "1",
                "--repeats",
                "1",
                "--warmup",
                "0",
                "--scheme",
                "synthid",
            ]
            for suite in ("generic", "paper"):
                args = ["run", "--suite", suite, "--experiment", "matrix", *common]
                plan = resolve(parser().parse_args(args))
                self.assertEqual(plan["prompt_library"]["sha256"], digest(library))
                self.assertEqual(
                    plan["prompt_library"]["source"], {"dataset": "example"}
                )
                self.assertTrue(
                    all([c["id"] for c in p["cases"]] == ["b"] for p in plan["points"])
                )
                raw = root / suite
                self.assertEqual(collect(plan, raw, runtime_factory=FakeRuntime), 0)
                manifest, events, _ = read_bundle(raw)
                self.assertEqual(manifest["plan"]["prompt_library"]["name"], "custom")
                self.assertEqual(
                    {e["prompt"] for e in events if e["kind"] == "trial"},
                    {"Describe a library."},
                )
                tables = report([raw], root / f"{suite}-report")
                self.assertEqual(
                    tables["conditions"][0]["prompt_library_sha256"], digest(library)
                )
                if suite == "paper":
                    metrics = {
                        row["metric"]: row["conditional_rate"] for row in tables["paper_metrics"]
                    }
                    self.assertIsNone(metrics["all_intended_policies_accept"])
                    self.assertNotIn("non_target_policy_acceptance", metrics)

    def test_library_validation_and_suite_policy_requirements(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "duplicate.json"
            case = {"id": "x", "prompt": "Write anything."}
            path.write_text(json.dumps({"cases": [case, case]}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate prompt case ID"):
                load_prompt_library(path)
        args = parser().parse_args(
            ["plan", "--suite", "construction-topics", "--prompt-library", "generic"]
        )
        with self.assertRaisesRegex(ValueError, "requires one target"):
            resolve(args)

    def test_paper_plan_preserves_shared_views(self):
        paper = experiment_plan()
        synthid = synthid_plan(paper)
        self.assertEqual(len(paper), 13)
        self.assertEqual(len(synthid), 8)
        self.assertEqual(sum(p["repeats"] * len(p["cases"]) for p in synthid), 1950)
        for point in paper:
            name = (
                f"{point['experiment']}-n{point['code_length']}-r{point['redundancy']}"
            )
            (view,) = [
                view for p in synthid for view in p["views"] if view["point_id"] == name
            ]
            self.assertEqual(
                view["repeats"] * len(view["case_ids"]),
                point["repeats"] * len(point["cases"]),
            )

    def test_chat_template_strips_duplicate_bos(self):
        class Tokenizer:
            chat_template = "template"
            bos_token = "<bos>"

            def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
                return {"input_ids": [1, 2, 3]} if tokenize else "<bos>user assistant"

            def encode(self, text, *, add_special_tokens):
                return [1, 1, 2, 3] if text.startswith("<bos>") else [1, 2, 3]

        self.assertEqual(
            format_prompt(Tokenizer(), "hello"), ("user assistant", [1, 2, 3])
        )

    def test_invalid_extension_data_does_not_corrupt_the_bundle(self):
        with tempfile.TemporaryDirectory() as temp:
            raw = Path(temp) / "raw"
            with BundleWriter(raw, {"planned_ids": []}) as writer:
                emit = writer.observer("fake-scheme")
                with self.assertRaises(ValueError):
                    emit("valid_name", {"nan": float("nan")})
                with self.assertRaisesRegex(ValueError, "Invalid response ID"):
                    emit("valid_name", {}, response_id=99)
                emit("valid_name", {"count": 3})
            _, events, _ = read_bundle(raw)
            self.assertEqual(
                [event["kind"] for event in events],
                ["logging_error", "logging_error", "scheme", "run_end"],
            )

    def test_detection_batch_failure_stops_without_scalar_retry(self):
        args = ["run", "--suite", "generic", "--scheme", "synthid", "--cases", "2"]
        plan = resolve(parser().parse_args(args))
        with tempfile.TemporaryDirectory() as temp:
            raw = Path(temp) / "raw"
            with (
                patch.object(FakeAttributeWatermark, "detect_batch", side_effect=ValueError("batch failed")),
                patch.object(FakeAttributeWatermark, "detect") as scalar,
                self.assertRaisesRegex(ValueError, "batch failed"),
            ):
                collect(plan, raw, runtime_factory=FakeRuntime)
            scalar.assert_not_called()
            _, events, _ = read_bundle(raw)
        self.assertTrue(any(event["kind"] == "response" for event in events))
        self.assertFalse(any(event["kind"] == "trial_complete" for event in events))
        self.assertEqual(events[-1]["status"], "failed")

    def test_reporting_failure_does_not_retry_a_successful_detection_batch(self):
        args = ["run", "--suite", "generic", "--scheme", "synthid", "--cases", "2"]
        plan = resolve(parser().parse_args(args))
        plan["points"] = plan["points"][:1]
        record = BundleWriter.record
        detections = []

        def fail_second_detection(writer, kind, **fields):
            if kind == "detection":
                detections.append(writer.context["trial_id"])
                if len(detections) == 2:
                    raise OSError("Cannot write second detection")
            return record(writer, kind, **fields)

        with tempfile.TemporaryDirectory() as temp:
            raw = Path(temp) / "raw"
            with (
                patch.object(BundleWriter, "record", fail_second_detection),
                self.assertRaisesRegex(OSError, "Cannot write second detection"),
            ):
                collect(plan, raw, runtime_factory=FakeRuntime)
            _, events, _ = read_bundle(raw)
        self.assertEqual(len(detections), 2)
        self.assertEqual(sum(event["kind"] == "detection" for event in events), 1)
        self.assertEqual(events[-1]["status"], "failed")

    def test_raw_roundtrip_reports_and_references(self):
        plan = resolve(
            parser().parse_args(["run", "--suite", "generic", "--scheme", "synthid"])
        )
        plan["points"] = plan["points"][:1]
        plan["points"][0].update(
            cases=[
                {"id": name, "prompt": name, "targets": []}
                for name in ("match", "mismatch", "empty")
            ],
            baseline_sources=["generation_baseline", "independent"],
        )
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            original, copied = root / "raw", root / "copied"
            self.assertEqual(collect(plan, original, runtime_factory=FakeRuntime), 0)
            archive = root / "raw.tar.gz"
            pack(original, archive)
            unpack(archive, copied)
            manifest, events, truncated = read_bundle(copied)
            self.assertEqual(manifest["planned_ids"], planned_ids(plan))
            self.assertFalse(truncated)
            custom = [event for event in events if event["kind"] == "scheme"]
            self.assertEqual(custom[0]["payload"], {"prompts": 3})
            self.assertEqual(custom[0]["version"], 2)
            pairs = [event for event in events if event["kind"] == "agreement"]
            self.assertEqual(
                [pair["attributes_match"] for pair in pairs],
                [True, True, False, False, True, True],
            )
            self.assertEqual(sum(pair["both_empty"] is True for pair in pairs), 2)
            first_detection = next(
                event for event in events if event["kind"] == "detection"
            )
            self.assertGreater(pairs[0]["id"], first_detection["id"])
            before = digest(copied / "events.jsonl")
            output = root / "report"
            tables = report([copied], output)
            self.assertTrue((output / "completeness.csv").is_file())
            self.assertTrue((output / "analysis.json").is_file())
            self.assertFalse(list(output.glob("*.md")))
            self.assertEqual(tables["classifier_agreement"][0]["unavailable"], 0)
            self.assertEqual(tables["classifier_agreement"][0]["positives"], 2)
            self.assertEqual(
                tables["completeness"][0]["status"], "complete"
            )
            self.assertEqual(before, digest(copied / "events.jsonl"))

    def test_real_schemes_write_attribute_metadata_without_result_fields(self):
        from attribute_based_watermarking.attributes import AttributeExtractor, KeywordClassifier
        from attribute_based_watermarking.constraints import InnerProductCPRF
        from attribute_based_watermarking.prc import PRCWatermark, PRCWatermarkConfig
        from attribute_based_watermarking.synthid import SynthIDWatermark
        from experiments.benchmarks.runtime import BenchmarkRuntime
        from helpers import FakeChannel, FakePRC, FakeSynthIDBackend

        class BaselineChannel(FakeChannel):
            def generate_baseline(self, prompt, options):
                self.runtime.capture_baselines([prompt])
                return prompt

            def recover(self, text, *, burn_in_tokens, bit_count, options):
                if "|bits=" not in text:
                    return (0,) * bit_count
                return super().recover(text, burn_in_tokens=burn_in_tokens, bit_count=bit_count, options=options)

        class BaselineBackend(FakeSynthIDBackend):
            def generate(self, prompt, keys, options):
                if keys is None:
                    self.runtime.capture_baselines([prompt])
                return super().generate(prompt, keys, options)

            def generate_batch(self, prompts, keys, options):
                texts = [FakeSynthIDBackend.generate(self, p, k, options) for p, k in zip(prompts, keys)]
                if all(key is None for key in keys):
                    self.runtime.capture_baselines(texts)
                return texts

        class FunctionalRuntime(FakeRuntime):
            classify = BenchmarkRuntime.classify

            def scheme(self, point, options):
                self.metadata = self.writer
                self.attributes = AttributeExtractor(
                    ("medicine", "sports"), KeywordClassifier(), InnerProductCPRF()
                )
                if point["family"] == "prc":
                    channel = BaselineChannel()
                    channel.runtime = self
                    return AttributeBasedWatermark(
                        attributes=self.attributes,
                        watermark=PRCWatermark(
                            code=FakePRC(),
                            channel=channel,
                            config=PRCWatermarkConfig(burn_in_tokens=0),
                        ),
                    )
                backend = BaselineBackend()
                backend.runtime = self
                return AttributeBasedWatermark(
                    attributes=self.attributes,
                    watermark=SynthIDWatermark(
                        backend=backend,
                    ),
                )

        for family in ("prc", "synthid"):
            with self.subTest(family=family), tempfile.TemporaryDirectory() as temp:
                plan = resolve(parser().parse_args([
                    "run", "--suite", "generic", "--scheme", family,
                    "--cases", "2", "--repeats", "1", "--warmup", "0",
                ]))
                plan["points"] = plan["points"][:1]
                plan["policy_source"] = "open"
                plan["points"][0]["cases"] = [
                    {"id": label, "prompt": label, "targets": []} for label in ("medicine", "sports")
                ]
                path = Path(temp) / "raw"
                self.assertEqual(collect(plan, path, runtime_factory=FunctionalRuntime), 0)
                _, events, truncated = read_bundle(path)
                self.assertFalse(truncated)
                responses = [e for e in events if e["kind"] == "response" and e["role"] == "watermarked"]
                self.assertEqual([e["labels"] for e in responses], [["medicine"], ["sports"]])
                self.assertTrue(all(e["attributes"] for e in responses))
                self.assertTrue(all(e["attributes"] for e in events if e["kind"] == "detection"))

    def test_checkpoint_and_retry(self):
        plan = resolve(
            parser().parse_args(
                [
                    "run",
                    "--suite",
                    "generic",
                    "--scheme",
                    "synthid",
                    "--generation-batch-size",
                    "1",
                    "--baseline-batch-size",
                    "1",
                    "--detection-batch-size",
                    "1",
                    "--cases",
                    "1",
                ]
            )
        )
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            checkpoint = root / "checkpoint.tar.gz"

            def interrupt(writer):
                pack(writer.directory, checkpoint)
                raise KeyboardInterrupt

            with self.assertRaises(KeyboardInterrupt):
                collect(
                    plan,
                    root / "raw",
                    runtime_factory=FakeRuntime,
                    checkpoint=interrupt,
                )
            unpack(checkpoint, root / "partial")
            path = root / "partial" / "events.jsonl"
            with path.open("ab") as stream:
                stream.write(b'{"id":')
            manifest, events, truncated = read_bundle(root / "partial")
            self.assertTrue(truncated)
            self.assertFalse(any(event["kind"] == "run_end" for event in events))
            self.assertEqual(
                collect(
                    plan,
                    root / "retry",
                    runtime_factory=FakeRuntime,
                    retry_from=root / "partial",
                ),
                0,
            )
            child, retry_events, _ = read_bundle(root / "retry")
            self.assertEqual(child["parent_run_id"], manifest["run_id"])
            self.assertEqual(len(child["inherited_completed"]), 1)
            self.assertEqual(sum(event["kind"] == "trial_complete" for event in retry_events), 1)
            parent_copy = root / "retry/parents" / manifest["run_id"]
            self.assertEqual(digest(parent_copy / "events.jsonl"),
                             digest(root / "partial/events.jsonl"))
            pack(root / "retry", root / "retry.tar.gz")
            unpack(root / "retry.tar.gz", root / "retry-copy")
            self.assertTrue((root / "retry-copy/parents" / manifest["run_id"] / "events.jsonl").is_file())
            tables = report([root / "retry-copy"], root / "report")
            completeness = tables["completeness"][0]
            self.assertEqual(
                (completeness["planned"], completeness["completed"],
                 completeness["inherited"], completeness["failed"] + completeness["interrupted"] + completeness["not_started"]),
                (2, 2, 1, 0),
            )
            self.assertEqual(
                {row["condition"] for row in tables["detection_rates"]},
                {point["point_id"] for point in plan["points"]},
            )
            self.assertEqual(len(tables["detections"]), 4)
            self.assertTrue(all(row["scored"] == 1 for row in tables["detection_rates"]))
            self.assertEqual(
                {row["source_run_id"] for row in tables["conditions"]},
                {manifest["run_id"], child["run_id"]},
            )
            responses = tables["responses"]
            self.assertEqual(len({(row["source_run_id"], row["id"]) for row in responses}), len(responses))
            self.assertTrue(all(isinstance(row["text"], str) for row in responses))
            provenance = json.loads((root / "report/analysis.json").read_text())
            self.assertEqual(set(provenance["source_run_ids"]), {manifest["run_id"], child["run_id"]})
            with path.open("ab") as stream:
                stream.write(b"\n")
            with self.assertRaisesRegex(ValueError, "events.jsonl line"):
                read_bundle(root / "partial")

    def test_retry_report_replaces_partial_key_group_across_retries(self):
        from experiments.benchmarks.replay import comparison_rows

        plan = resolve(parser().parse_args([
            "run", "--suite", "paper", "--scheme", "synthid", "--experiment", "matrix",
            "--cases", "2", "--repeats", "2", "--warmup", "0", "--generation-batch-size", "1", "--baseline-batch-size", "1", "--detection-batch-size", "1",
        ]))
        plan["points"][0]["key_group_size"] = 2

        def interrupt(writer):
            raise KeyboardInterrupt

        original_record = BundleWriter.record
        ended = 0

        def interrupt_second_trial(writer, kind, **fields):
            nonlocal ended
            if kind == "trial_complete":
                ended += 1
                if ended == 2:
                    raise KeyboardInterrupt
            return original_record(writer, kind, **fields)

        original_detect = FakeAttributeWatermark.detect

        def reject(scheme, key, text):
            original_detect(scheme, key, text)
            return DetectionResult(False, score=0.1)

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with self.assertRaises(KeyboardInterrupt):
                collect(plan, root / "first", runtime_factory=FakeRuntime, checkpoint=interrupt)
            with patch.object(BundleWriter, "record", interrupt_second_trial):
                with self.assertRaises(KeyboardInterrupt):
                    collect(plan, root / "second", runtime_factory=FakeRuntime, retry_from=root / "first")
            second, _, _ = read_bundle(root / "second")
            with patch.object(FakeAttributeWatermark, "detect", reject):
                collect(plan, root / "third", runtime_factory=FakeRuntime, retry_from=root / "second")
            first, _, _ = read_bundle(root / "first")
            third, _, _ = read_bundle(root / "third")
            self.assertEqual(len(third["inherited_completed"]), 3)
            tables = report([root / "third"], root / "report")
            completeness = tables["completeness"][0]
            self.assertEqual(
                (completeness["planned"], completeness["completed"],
                 completeness["inherited"], completeness["failed"] + completeness["interrupted"] + completeness["not_started"]),
                (4, 4, 2, 0),
            )
            decisions = tables["detections"]
            def identity(row):
                return row["trial_id"], row["baseline_source"], row["policy"]

            self.assertEqual(len(decisions), 48)
            self.assertEqual(len({identity(row) for row in decisions}), 48)
            self.assertEqual(
                {row["source_run_id"] for row in decisions}, {first["run_id"], third["run_id"]}
            )
            self.assertNotIn(second["run_id"], {row["source_run_id"] for row in decisions})
            self.assertTrue(all(
                row["detected"] == (row["source_run_id"] == first["run_id"])
                for row in decisions if row["baseline_source"] == "watermarked"
            ))
            metric = next(row for row in tables["paper_metrics"]
                          if row["metric"] == "watermarked_open_acceptance")
            self.assertEqual((metric["scored"], metric["positives"], metric["conditional_rate"]), (4, 2, 0.5))
            replay = list(comparison_rows(root / "third"))
            self.assertEqual(len(replay), 48)
            self.assertEqual(len({identity(row) for row in replay}), 48)
            self.assertEqual(
                {row["run_id"] for row in replay}, {first["run_id"], third["run_id"]}
            )
            for row in replay:
                self.assertEqual(row["mean_score"], 0.8 if row["run_id"] == first["run_id"] else 0.1)

    def test_paper_metrics_on_new_bundle(self):
        plan = resolve(
            parser().parse_args(
                [
                    "run",
                    "--suite",
                    "paper",
                    "--scheme",
                    "synthid",
                    "--experiment",
                    "matrix",
                    "--warmup",
                    "0",
                    "--cases",
                    "1",
                    "--repeats",
                    "1",
                ]
            )
        )
        with tempfile.TemporaryDirectory() as temp:
            raw = Path(temp) / "paper"
            self.assertEqual(collect(plan, raw, runtime_factory=FakeRuntime), 0)
            _, events, _ = read_bundle(raw)
            metrics, matrices, timings = aggregate(
                paper_trials(events, plan["points"]), plan["vocabulary"]
            )
            self.assertEqual(len(matrices), 10)
            control = next(
                row
                for row in metrics
                if row["metric"] == "baseline_false_positive_independent"
            )
            self.assertEqual(
                (control["eligible"], control["scored"], control["conditional_rate"]), (5, 5, 0)
            )
            self.assertTrue(timings)

    def test_paper_report_keeps_batch_timing_at_batch_scope(self):
        args = [
            "run", "--suite", "paper", "--scheme", "synthid", "--experiment", "matrix",
            "--warmup", "0", "--cases", "2", "--repeats", "1", "--generation-batch-size", "2", "--baseline-batch-size", "2", "--detection-batch-size", "2",
        ]
        plan = resolve(parser().parse_args(args))
        plan["points"][0]["key_group_size"] = 2
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            raw = root / "raw"
            self.assertEqual(collect(plan, raw, runtime_factory=FakeRuntime), 0)
            tables = report([raw], root / "report")
        self.assertTrue(tables["paper_metrics"])
        self.assertTrue(any(row["stage"] == "detect_batch" for row in tables["timings"]))
        self.assertFalse(any(row["stage"] == "detect" for row in tables["timings"]))


if __name__ == "__main__":
    unittest.main()
