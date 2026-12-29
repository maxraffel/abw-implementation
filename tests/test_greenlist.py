"""KGW integration, upstream compatibility, and attribute-constrained detection."""

from contextlib import nullcontext
from importlib.util import find_spec
import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from attribute_based_watermarking import (
    AttributeBasedWatermark, AttributePolicy, GenerationOptions, MetadataRecorder,
)
from attribute_based_watermarking.attributes import AttributeExtractor, KeywordClassifier
from attribute_based_watermarking.constraints import InnerProductCPRF
from attribute_based_watermarking.greenlist import GreenlistWatermark, GreenlistWatermarkConfig
from attribute_based_watermarking.models import HuggingFaceLanguageModel


class GreenlistConfigTests(unittest.TestCase):
    def test_invalid_settings(self):
        for settings in (
            {"gamma": 0}, {"gamma": 1}, {"gamma": float("nan")},
            {"delta": 0}, {"delta": float("inf")},
            {"seeding_scheme": "unknown"}, {"z_threshold": float("nan")},
        ):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                GreenlistWatermarkConfig(**settings)

    def test_specification_is_lazy_and_covers_settings(self):
        model = HuggingFaceLanguageModel("test-model", revision="pinned")
        first = GreenlistWatermark(model)
        other = GreenlistWatermark(model, config=GreenlistWatermarkConfig(delta=1))
        self.assertNotEqual(first.specification, other.specification)
        self.assertEqual(first.specification["family"], "greenlist")
        json.dumps(first.specification, allow_nan=False)
        self.assertIsNone(model._model)
        self.assertIsNone(model._tokenizer)

    def test_model_adapter_forwards_logits_processor(self):
        model = HuggingFaceLanguageModel("test-model")
        model._model = Mock()
        model._model.config.get_text_config.return_value = SimpleNamespace(vocab_size=97)
        model._tokenizer = SimpleNamespace(pad_token_id=0)
        processor = Mock()
        with patch.dict("sys.modules", {"torch": SimpleNamespace(no_grad=nullcontext)}):
            model._generate_ids({}, GenerationOptions(), None, [processor])
        self.assertEqual(model._model.generate.call_args.kwargs["logits_processor"], [processor])
        self.assertNotIn("watermarking_config", model._model.generate.call_args.kwargs)


class ToyLanguageModel:
    """Uniform token sampler and lossless codec; no downloaded weights."""

    vocab_size = 97
    requested_device = "cpu"
    tokenizer = SimpleNamespace(bos_token_id=None)
    configuration = {"model_id": "uniform-test-model", "device": "cpu"}

    def encode(self, text, *, add_special_tokens):
        return [2 if token == "medicine" else 3 if token == "sports" else int(token)
                for token in text.split()]

    def generate(self, prompt, options, *, logits_processor=None):
        if logits_processor is None:
            return prompt
        import torch

        context = torch.tensor([[2, 4, 6, 8]])
        generator = torch.Generator().manual_seed(123)
        output = []
        for _ in range(options.max_new_tokens):
            scores = torch.zeros((1, self.vocab_size))
            scores[:, :4] = -torch.inf
            for processor in logits_processor:
                scores = processor(context, scores)
            token = torch.multinomial(scores.softmax(-1), 1, generator=generator)
            output.append(str(token.item()))
            context = torch.cat([context, token], dim=1)
        return prompt + " " + " ".join(output)


@unittest.skipUnless(
    all(find_spec(name) is not None for name in ("torch", "transformers", "scipy")),
    "optional greenlist dependencies not installed",
)
class GreenlistIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.watermark = GreenlistWatermark(
            ToyLanguageModel(),
            config=GreenlistWatermarkConfig(seeding_scheme="lefthash", delta=4),
        )
        self.options = GenerationOptions(max_new_tokens=96)

    def test_regular_and_attribute_detection_and_ordered_batches(self):
        attributes = AttributeExtractor(
            ("medicine", "sports"), KeywordClassifier(), InnerProductCPRF(),
        )
        scheme = AttributeBasedWatermark(attributes=attributes, watermark=self.watermark)
        master = scheme.keygen()
        allowed = scheme.issue(master, AttributePolicy.require("medicine"))
        denied = scheme.issue(master, AttributePolicy.require("sports"))
        generated = scheme.generate(master, "medicine", options=self.options)
        self.assertTrue(scheme.detect(allowed, generated.text).detected)
        self.assertFalse(scheme.detect(denied, generated.text).detected)
        key = attributes.extract(master.material, "medicine")
        self.assertEqual(self.watermark.detect(key, generated.text), scheme.detect(allowed, generated.text))
        keys = [b"first-key", b"second-key"]
        outputs = self.watermark.generate_batch(keys, ["medicine", "sports"], options=self.options)
        texts = [output.text for output in outputs]
        self.assertTrue(all(result.detected for result in self.watermark.detect_batch(keys, texts)))
        self.assertFalse(any(result.detected for result in self.watermark.detect_batch(keys[::-1], texts)))
        with self.assertRaises(ValueError):
            self.watermark.generate_batch(keys, ["medicine"])
        self.assertEqual(self.watermark.detect_batch([], []), [])

    def test_selfhash_processor_and_detector_match_upstream(self):
        import torch

        watermark = GreenlistWatermark(ToyLanguageModel())
        upstream = watermark._upstream()
        settings = watermark._settings(b"selfhash-key")
        expected_processor = upstream.WatermarkLogitsProcessor(**settings)
        model = watermark.language_model
        expected_text = model.generate("medicine", self.options, logits_processor=[expected_processor])
        self.assertEqual(watermark.generate(b"selfhash-key", "medicine", options=self.options).text, expected_text)
        detector = upstream.WatermarkDetector(
            **settings, device=torch.device("cpu"), tokenizer=model.tokenizer,
            normalizers=[], ignore_repeated_ngrams=True,
        )
        try:
            expected = detector.detect(
                tokenized_text=torch.tensor(model.encode(expected_text, add_special_tokens=False)),
                return_prediction=False, return_z_at_T=False,
            )
        finally:
            detector._get_ngram_score_cached.cache_clear()
        self.assertEqual(watermark.detect(b"selfhash-key", expected_text).score, expected["z_score"])
        self.assertNotEqual(settings["seeding_scheme"], watermark._settings(b"other-key")["seeding_scheme"])

    def test_repeated_ngrams_count_once_and_metadata_excludes_keys(self):
        recorder = MetadataRecorder()
        with recorder.capture() as events:
            self.watermark.detect(b"private-key", "4 5 6 7 " * 32)
        metrics = events[-1]["payload"]
        self.assertEqual(metrics["num_tokens_scored"], 4)
        self.assertNotIn("private-key", json.dumps(events))

    def test_empty_and_short_text_rejected(self):
        for text in ("", "medicine"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                self.watermark.detect(b"key", text)
