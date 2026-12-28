"""Regular watermark behavior and the shared attribute connector."""

import unittest
from unittest.mock import patch

from attribute_based_watermarking import AttributePolicy, Watermark
from attribute_based_watermarking.prc import PRCWatermark
from attribute_based_watermarking.synthid import SynthIDWatermark
from helpers import make_attribute_watermark


class WatermarkTests(unittest.TestCase):
    def test_regular_watermarks_use_one_key_without_attribute_extraction(self):
        for family, implementation in (("prc", PRCWatermark), ("synthid", SynthIDWatermark)):
            with self.subTest(family=family):
                scheme = make_attribute_watermark(family)
                watermark = scheme.watermark
                self.assertIsInstance(watermark, Watermark)
                self.assertIsInstance(watermark, implementation)
                key = watermark.keygen()
                self.assertIsInstance(key, bytes)
                self.assertEqual(len(key), 32)
                with patch.object(scheme.attributes, "extract", side_effect=AssertionError("classified")):
                    with patch.object(watermark, "generate_reference", side_effect=AssertionError("reference")):
                        output = watermark.generate(key, "medicine")
                        self.assertTrue(watermark.detect(key, output.text).detected)
                        self.assertFalse(watermark.detect(watermark.keygen(), output.text).detected)

    def test_connector_supplies_the_same_extracted_key_to_both_regular_operations(self):
        for family in ("prc", "synthid"):
            with self.subTest(family=family):
                scheme = make_attribute_watermark(family)
                master = scheme.keygen()
                detection_key = scheme.issue(master, AttributePolicy.require("medicine"))
                with (
                    patch.object(scheme.attributes, "extract", wraps=scheme.attributes.extract) as extract,
                    patch.object(scheme.attributes, "constrained_extract", wraps=scheme.attributes.constrained_extract) as constrained,
                    patch.object(scheme.watermark, "generate", wraps=scheme.watermark.generate) as generate,
                    patch.object(scheme.watermark, "detect", wraps=scheme.watermark.detect) as detect,
                ):
                    generated = scheme.generate(master, "medicine")
                    self.assertTrue(scheme.detect(detection_key, generated.text).detected)
                extract.assert_called_once_with(master.material, "medicine")
                constrained.assert_called_once_with(detection_key.material, generated.text)
                key = scheme.attributes.extract(master.material, "medicine")
                self.assertEqual(generate.call_args.args[0], key)
                self.assertEqual(detect.call_args.args[0], key)

    def test_regular_batches_preserve_keys_order_and_validate_lengths(self):
        for family in ("prc", "synthid"):
            with self.subTest(family=family):
                watermark = make_attribute_watermark(family).watermark
                prompts = ["medicine", "sports"]
                keys = [watermark.keygen(), watermark.keygen()]
                outputs = watermark.generate_batch(keys, prompts)
                self.assertEqual(outputs, [watermark.generate(k, p) for k, p in zip(keys, prompts)])
                texts = [output.text for output in outputs]
                self.assertTrue(all(r.detected for r in watermark.detect_batch(keys, texts)))
                self.assertFalse(any(r.detected for r in watermark.detect_batch(keys[::-1], texts)))
                self.assertEqual(watermark.generate_batch([], []), [])
                self.assertEqual(watermark.detect_batch([], []), [])
                with self.assertRaises(ValueError):
                    watermark.generate_batch(keys[:1], prompts)
                with self.assertRaises(ValueError):
                    watermark.detect_batch(keys[:1], texts)
