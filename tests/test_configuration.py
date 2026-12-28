"""Configuration binding at public scheme boundaries."""

import json
import unittest
from dataclasses import asdict, replace
from unittest.mock import patch

from helpers import make_attribute_watermark

from attribute_based_watermarking import (
    AttributePolicy,
    ConfigurationMismatchError,
    GenerationOptions,
)
from attribute_based_watermarking.configuration import configuration_fingerprint
from attribute_based_watermarking.prc import (
    PRCWatermarkConfig,
)


class ConfigurationTests(unittest.TestCase):
    def test_canonical_fingerprint_preserves_sequence_order(self):
        self.assertEqual(
            configuration_fingerprint({"a": 1, "b": 2}),
            configuration_fingerprint({"b": 2, "a": 1}),
        )
        self.assertNotEqual(
            configuration_fingerprint({"labels": ["a", "b"]}),
            configuration_fingerprint({"labels": ["b", "a"]}),
        )

    def test_equivalent_instances_can_share_keys(self):
        for family in ("prc", "synthid"):
            with self.subTest(family=family):
                original, reconstructed = make_attribute_watermark(family), make_attribute_watermark(family)
                master = original.keygen()
                issued = reconstructed.issue(
                    master, AttributePolicy.require("medicine")
                )
                output = original.generate(master, "medicine")
                self.assertTrue(reconstructed.detect(issued, output.text).detected)
                self.assertEqual(master.fingerprint, issued.fingerprint)
                # Fingerprints and envelope fields survive JSON-compatible persistence.
                restored = json.loads(json.dumps(asdict(master)))
                self.assertEqual(restored["fingerprint"], original.fingerprint)

    def test_changed_settings_reject_keys_before_backend_work(self):
        for family in ("prc", "synthid"):
            original = make_attribute_watermark(family)
            master = original.keygen()
            issued = original.issue(master, AttributePolicy.require("medicine"))
            for changed in (
                make_attribute_watermark(family, ("sports", "medicine")),
                make_attribute_watermark(family, cutoff=0.8),
            ):
                with self.subTest(family=family, specification=changed.specification):
                    with patch.object(
                        changed.attributes,
                        "extract",
                        side_effect=AssertionError("backend called"),
                    ):
                        with self.assertRaises(ConfigurationMismatchError):
                            changed.issue(master, AttributePolicy.require("medicine"))
                        with self.assertRaises(ConfigurationMismatchError):
                            changed.generate(master, "medicine")
                        with self.assertRaises(ConfigurationMismatchError):
                            changed.detect(issued, "medicine")

    def test_config_mutation_invalidates_existing_keys(self):
        for family in ("prc", "synthid"):
            scheme = make_attribute_watermark(family)
            master = scheme.keygen()
            scheme.attributes.cutoff = 0.8
            with self.assertRaises(ConfigurationMismatchError):
                scheme.generate(master, "medicine")

    def test_scheme_config_and_family_are_bound(self):
        prc = make_attribute_watermark("prc")
        master = prc.keygen()
        prc.watermark.config = PRCWatermarkConfig(redundancy=2)
        with self.assertRaises(ConfigurationMismatchError):
            prc.generate(master, "medicine")
        with self.assertRaises(ConfigurationMismatchError):
            make_attribute_watermark("synthid").generate(master, "medicine")

    def test_wrong_key_role_and_unwrapped_keys_are_rejected(self):
        for family in ("prc", "synthid"):
            scheme = make_attribute_watermark(family)
            master = scheme.keygen()
            detection = scheme.issue(master, AttributePolicy.require())
            with self.assertRaisesRegex(ValueError, "expected a master key"):
                scheme.generate(detection, "medicine")
            with self.assertRaisesRegex(ValueError, "expected a detection key"):
                scheme.detect(master, "medicine")
            with self.assertRaises(TypeError):
                scheme.generate(master.material, "medicine")
            with self.assertRaises(ConfigurationMismatchError):
                scheme.generate(replace(master, fingerprint="invalid"), "medicine")

    def test_prc_exposes_and_uses_required_output_length(self):
        scheme = make_attribute_watermark("prc")
        scheme.watermark.config = PRCWatermarkConfig(burn_in_tokens=10, redundancy=3)
        self.assertEqual(scheme.watermark.required_output_tokens, 10 + 32 * 3)
        options = GenerationOptions(max_new_tokens=1, temperature=0.7, top_k=0)
        with patch.object(
            scheme.watermark.channel, "generate_reference", return_value="medicine"
        ) as baseline:
            scheme.generate(scheme.keygen(), "medicine", options=options)
        effective = baseline.call_args.args[1]
        self.assertEqual(effective.max_new_tokens, scheme.watermark.required_output_tokens)
        self.assertEqual(effective.temperature, options.temperature)
        self.assertEqual(effective.top_k, 0)
        self.assertEqual(options.max_new_tokens, 1)
