"""Vocabulary ownership, classification, and shared CPRF evaluation."""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

from attribute_based_watermarking import AttributePolicy, ConfigurationMismatchError, MetadataRecorder
from attribute_based_watermarking.attributes import (
    BGERerankerClassifier,
    AttributeExtractor,
    KeywordClassifier,
)
from attribute_based_watermarking.configuration import component_spec, configuration_fingerprint
from attribute_based_watermarking.constraints import InnerProductCPRF
from experiments.benchmarks.adapters import RecordedKeywordClassifier
from helpers import make_attribute_watermark


class AttributeExtractionTests(unittest.TestCase):
    def test_extraction_preserves_cprf_output_and_classifies_once(self):
        cprf = InnerProductCPRF()
        classifier = KeywordClassifier()
        extractor = AttributeExtractor(("medicine", "sports"), classifier, cprf)
        master = extractor.keygen()
        vector = extractor.encode("medicine")
        expected = cprf.evaluate(master, vector)
        with patch.object(classifier, "score", wraps=classifier.score) as score:
            result = extractor.extract(master, "medicine")
        score.assert_called_once_with("medicine", extractor.vocabulary)
        self.assertIsInstance(result, bytes)
        self.assertEqual(result, expected)

        detector = extractor.issue(master, AttributePolicy.require("medicine"))
        with patch.object(classifier, "score", wraps=classifier.score) as score:
            detected = extractor.constrained_extract(detector, "medicine")
        score.assert_called_once_with("medicine", extractor.vocabulary)
        self.assertEqual(detected, result)
        self.assertNotEqual(
            extractor.extract(master, "sports"),
            extractor.constrained_extract(detector, "sports"),
        )

    def test_shared_classifier_uses_each_extractors_vocabulary_and_order(self):
        classifier = KeywordClassifier()
        vocabulary = ["medicine", "sports"]
        first = AttributeExtractor(vocabulary, classifier, InnerProductCPRF())
        second = AttributeExtractor(
            ("sports", "medicine", "art"), classifier, InnerProductCPRF()
        )
        vocabulary.reverse()
        self.assertEqual(first.vocabulary, ("medicine", "sports"))
        self.assertEqual(first.encode("medicine")[:2], (0, 1))
        self.assertEqual(second.encode("medicine")[:3], (1, 0, 1))
        self.assertEqual(
            second.active_labels(second.encode("medicine"), second.constrained_prf.modulus),
            ("medicine",),
        )
        master = second.keygen()
        detector = second.issue(master, AttributePolicy.require(" MEDICINE "))
        self.assertEqual(
            second.extract(master, "medicine"),
            second.constrained_extract(detector, "medicine"),
        )

    def test_rejects_ambiguous_vocabularies_and_incomplete_classifier_scores(self):
        for vocabulary in [(), ("",), ("  ",), ("medicine", " MEDICINE ")]:
            with self.subTest(vocabulary=vocabulary), self.assertRaises(ValueError):
                AttributeExtractor(vocabulary, KeywordClassifier(), InnerProductCPRF())
        classifier = KeywordClassifier()
        extractor = AttributeExtractor(("medicine", "sports"), classifier, InnerProductCPRF())
        for scores in [{"medicine": 1.0}, {"medicine": float("nan"), "sports": 0.0}]:
            with patch.object(classifier, "score", return_value=scores), self.assertRaises(ValueError):
                extractor.encode("medicine")

    def test_scheme_configuration_binds_vocabulary_classifier_and_cprf(self):
        for family in ("prc", "synthid"):
            with self.subTest(family=family):
                scheme = make_attribute_watermark(family)
                attributes = scheme.attributes
                settings = scheme.specification["attributes"]["settings"]
                self.assertEqual(settings["vocabulary"], list(attributes.vocabulary))
                self.assertEqual(settings["classifier"], component_spec(attributes.classifier))
                self.assertNotIn("vocabulary", settings["classifier"]["settings"])
                self.assertEqual(settings["constrained_prf"], component_spec(attributes.constrained_prf))
                self.assertNotIn("constrained_prf", scheme.specification)
                before = configuration_fingerprint(component_spec(attributes))
                master = scheme.keygen()
                attributes.constrained_prf = InnerProductCPRF(modulus=127)
                self.assertNotEqual(before, configuration_fingerprint(component_spec(attributes)))
                with self.assertRaises(ConfigurationMismatchError):
                    scheme.generate(master, "medicine")

    def test_bge_scores_the_supplied_vocabulary_without_model_downloads(self):
        classifier = BGERerankerClassifier()
        logits = Mock()
        logits.view.return_value.float.return_value = logits
        classifier._model = Mock(return_value=SimpleNamespace(logits=logits))
        classifier._tokenizer = Mock(return_value={})
        classifier._device = "cpu"
        fake_torch = SimpleNamespace(
            no_grad=nullcontext,
            isfinite=lambda value: SimpleNamespace(all=lambda: True),
            sigmoid=lambda value: SimpleNamespace(tolist=lambda: [0.9, 0.1]),
        )
        with patch.dict("sys.modules", {"torch": fake_torch}):
            for vocabulary in [("medicine", "sports"), ("art", "economics")]:
                scores = classifier.score("A document", vocabulary)
                self.assertEqual(scores, dict(zip(vocabulary, [0.9, 0.1])))
                self.assertEqual(
                    classifier._tokenizer.call_args.args[0],
                    [[f"About the topic of {label}", "A document"] for label in vocabulary],
                )

    def test_benchmark_score_cache_distinguishes_vocabularies(self):
        classifier = RecordedKeywordClassifier(cache_size=2)
        classifier.detail_sync = None
        with MetadataRecorder().capture() as events:
            self.assertEqual(classifier.score("medicine", ("medicine",)), {"medicine": 1.0})
            self.assertEqual(classifier.score("medicine", ("sports",)), {"sports": 0.0})
            self.assertEqual(classifier.score("medicine", ("medicine",)), {"medicine": 1.0})
        self.assertEqual(
            [event["payload"]["reused"] for event in events if event.get("name") == "scores"],
            [False, False, True],
        )
