"""Diagnostics remain separate from computation and retain operation context."""

import asyncio
import unittest
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import Mock, patch

from attribute_based_watermarking import AttributePolicy, GenerationOptions, MetadataRecorder, get_metadata
from attribute_based_watermarking.attributes import KeywordClassifier
from attribute_based_watermarking.synthid import TransformersSynthIDBackend
from experiments.benchmarks.run import attribute_metadata
from experiments.benchmarks.adapters import RecordedSynthIDBackend
from helpers import make_attribute_watermark


class MetadataTests(unittest.TestCase):
    def test_results_have_only_functional_fields_and_sink_cannot_change_computation(self):
        def mutate(event):
            event.clear()

        recorder = MetadataRecorder(mutate)
        for family in ("prc", "synthid"):
            with self.subTest(family=family):
                scheme = make_attribute_watermark(family)
                master = scheme.keygen()
                key = scheme.issue(master, AttributePolicy.require("medicine"))
                expected = scheme.generate(master, "medicine")
                detection = scheme.detect(key, expected.text)
                with recorder.capture() as events:
                    output = scheme.generate(master, "medicine")
                    result = scheme.detect(key, output.text)
                self.assertEqual(output, expected)
                self.assertEqual(result, detection)
                self.assertEqual(set(asdict(output)), {"text"})
                self.assertEqual(set(asdict(result)), {"detected", "score"})
                self.assertEqual(attribute_metadata(events, "generation")["labels"], ["medicine"])
                self.assertEqual(attribute_metadata(events, "detection")["labels"], ["medicine"])
                with recorder.capture() as extraction_events:
                    value = scheme.attributes.extract(master.material, "medicine")
                self.assertIsInstance(value, bytes)
                self.assertTrue(extraction_events)
                for event in events:
                    self.assertNotIn("material", event.get("payload", {}))
                    self.assertNotIn("output", event.get("payload", {}))

    def test_batch_metadata_tracks_each_result_and_role(self):
        prompts = ["medicine", "sports", "medicine and sports"]
        for family in ("prc", "synthid"):
            with self.subTest(family=family):
                scheme = make_attribute_watermark(family)
                master = scheme.keygen()
                key = scheme.issue(master, AttributePolicy.require())
                recorder = MetadataRecorder()
                with recorder.scope(trial_ids=["a", "b", "c"]), recorder.capture() as events:
                    outputs = scheme.generate_batch(master, prompts)
                    results = scheme.detect_batch(key, [output.text for output in outputs])
                self.assertTrue(all(result.detected for result in results))
                for role in ("generation", "detection"):
                    labels = [attribute_metadata(events, role, index)["labels"] for index in range(3)]
                    self.assertEqual(labels, [["medicine"], ["sports"], ["medicine", "sports"]])
                self.assertTrue(all(event["trial_ids"] == ["a", "b", "c"] for event in events))

    def test_nested_recorders_restore_context_after_failures(self):
        previous = get_metadata()
        outer, inner = MetadataRecorder(), MetadataRecorder()
        with outer.scope(trial_id="outer"), outer.capture() as events:
            with self.assertRaisesRegex(ValueError, "failed"):
                with inner.scope(trial_id="inner"), inner.timing("work"):
                    self.assertIs(get_metadata(), inner)
                    raise ValueError("failed")
            self.assertIs(get_metadata(), outer)
            self.assertEqual(outer.context, {"trial_id": "outer"})
            outer.emit("test", "restored", {})
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["trial_id"], "outer")
        self.assertIsNone(inner.current_stage)
        self.assertIs(get_metadata(), previous)
        broken = MetadataRecorder(Mock(side_effect=OSError("disk")))
        with self.assertRaises(OSError), broken.timing("start"):
            pass
        self.assertIs(get_metadata(), previous)

    def test_scopes_and_captures_do_not_leak_between_async_tasks(self):
        recorder = MetadataRecorder()

        async def record(label):
            with recorder.scope(trial_id=label), recorder.capture() as events:
                await asyncio.sleep(0)
                KeywordClassifier().score(label, (label,))
            return events

        async def run():
            return await asyncio.gather(record("medicine"), record("sports"))

        for label, events in zip(("medicine", "sports"), asyncio.run(run()), strict=True):
            self.assertEqual(len(events), 1)
            self.assertEqual(events[0]["trial_id"], label)
            self.assertEqual(events[0]["payload"]["vocabulary"], [label])
        self.assertEqual(recorder.context, {})

    def test_event_payloads_are_detached_from_inputs_and_nested_captures(self):
        received = []
        recorder = MetadataRecorder(received.append)
        payload = {"scores": {"medicine": 1.0}}
        with recorder.capture() as outer:
            with recorder.capture() as inner:
                recorder.emit("classifier", "scores", payload)
            inner[0]["payload"]["scores"].clear()
        payload["scores"].clear()
        self.assertEqual(outer[0]["payload"]["scores"], {"medicine": 1.0})
        self.assertEqual(received[0]["payload"]["scores"], {"medicine": 1.0})

    def test_original_key_diagnostic_uses_backend_inputs(self):
        recorder = MetadataRecorder()
        runtime = SimpleNamespace(metadata=recorder, model=Mock(), stage=recorder.timing)
        backend = RecordedSynthIDBackend(runtime, {"original_key_diagnostic": True, "threshold": 0.52, "publish_exact": False})
        keys = [[11], [22]]
        with (
            patch.object(TransformersSynthIDBackend, "generate_batch", return_value=["a", "b"]),
            patch.object(RecordedSynthIDBackend, "_scores", side_effect=[(0.6, 0.7), (0.4, 0.3)]) as score,
            recorder.capture() as events,
        ):
            outputs = backend.generate_batch(["p", "q"], keys, GenerationOptions())
        self.assertEqual(outputs, ["a", "b"])
        self.assertEqual([call.args for call in score.call_args_list], [
            ("a", [11]), ("b", [22]),
        ])
        diagnostics = [event for event in events if event.get("name") == "original_key_score"]
        self.assertEqual([event["batch_index"] for event in diagnostics], [0, 1])
        self.assertEqual([event["payload"]["detected"] for event in diagnostics], [True, False])
        self.assertEqual([event["payload"]["weighted_mean_score"] for event in diagnostics], [0.7, 0.3])
