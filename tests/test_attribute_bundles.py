"""Current and legacy extractor settings survive offline bundle loading."""

from attribute_based_watermarking.attribute_watermark import AttributeBasedWatermark
import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from attribute_based_watermarking import AttributePolicy, ConfigurationMismatchError
from attribute_based_watermarking.attributes import AttributeExtractor, KeywordClassifier
from attribute_based_watermarking.configuration import configuration_fingerprint
from attribute_based_watermarking.constraints import InnerProductCPRF
from attribute_based_watermarking.models import HuggingFaceLanguageModel
from attribute_based_watermarking.synthid import (
    SynthIDWatermark,
    TransformersSynthIDBackend,
    load_detection_bundle,
    save_detection_bundle,
)


class FixtureTokenizer:
    eos_token_id = None

    def __call__(self, text, *, add_special_tokens):
        return {"input_ids": list(text.encode())}

    def save_pretrained(self, path):
        path = Path(path)
        path.mkdir()
        (path / "tokenizer.json").write_text('{"fixture": "utf8"}')


class AttributeBundleTests(unittest.TestCase):
    def test_current_and_legacy_bundles_preserve_detection_and_validate_keys(self):
        model = HuggingFaceLanguageModel("fixture", revision="snapshot")
        model._tokenizer = FixtureTokenizer()
        scheme = AttributeBasedWatermark(
            attributes=AttributeExtractor(
                ("medicine", "sports"), KeywordClassifier(), InnerProductCPRF()
            ),
            watermark=SynthIDWatermark(
                backend=TransformersSynthIDBackend(model),
            ),
        )
        key = scheme.issue(scheme.keygen(), AttributePolicy.require("medicine"))
        text = "medicine has many applications"
        expected = scheme.detect(key, text)
        loader = Mock(return_value=FixtureTokenizer())
        fake_transformers = SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=loader))
        with tempfile.TemporaryDirectory() as parent:
            path = Path(parent) / "detector"
            save_detection_bundle(scheme, key, path)
            manifest_file = path / "manifest.json"
            current = json.loads(manifest_file.read_text())
            for layout in ("current", "classified", "closed_vocabulary"):
                with self.subTest(layout=layout):
                    manifest = deepcopy(current)
                    spec = manifest["specification"]
                    if layout == "classified":
                        spec["attributes"]["implementation"] = (
                            "attribute_based_watermarking.attributes.extractor."
                            "ClassifiedAttributeExtractor"
                        )
                    elif layout == "closed_vocabulary":
                        attributes = spec["attributes"]
                        settings = attributes["settings"]
                        legacy_module = "attribute_based_watermarking.attributes.closed_vocabulary"
                        attributes["implementation"] = f"{legacy_module}.ClosedVocabularyAttributes"
                        settings["classifier"]["implementation"] = f"{legacy_module}.KeywordClassifier"
                        settings["classifier"]["settings"]["vocabulary"] = settings.pop("vocabulary")
                        spec["constrained_prf"] = settings.pop("constrained_prf")
                    manifest["detection_key"]["fingerprint"] = configuration_fingerprint(spec)
                    for invalid_key in (False, True):
                        if invalid_key:
                            manifest["detection_key"]["fingerprint"] = "invalid"
                        manifest.pop("integrity_sha256", None)
                        manifest["integrity_sha256"] = configuration_fingerprint(manifest)
                        manifest_file.write_text(json.dumps(manifest))
                        with (
                            patch.dict("sys.modules", {"transformers": fake_transformers}),
                            patch.object(HuggingFaceLanguageModel, "_load", side_effect=AssertionError("model load")),
                        ):
                            if invalid_key:
                                with self.assertRaises(ConfigurationMismatchError):
                                    load_detection_bundle(path)
                            else:
                                restored, restored_key = load_detection_bundle(path)
                                self.assertEqual(restored.attributes.vocabulary, ("medicine", "sports"))
                                self.assertEqual(restored.fingerprint, scheme.fingerprint)
                                self.assertEqual(expected, restored.detect(restored_key, text))
                                self.assertIsNone(restored.watermark.backend.language_model._model)
