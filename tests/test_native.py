"""Native integration tests, enabled when the optional extension is installed."""

import importlib.util
import unittest

from attribute_based_watermarking.prc import NativeLdpcPRC


@unittest.skipUnless(
    importlib.util.find_spec("prc_native"), "optional native extension not installed"
)
class NativeIntegrationTests(unittest.TestCase):
    def test_code_instances_are_independent_and_validate_keys(self):
        small, large = NativeLdpcPRC(32), NativeLdpcPRC(64)
        small_key = small.keygen(bytes([7]) * 32)
        large_key = large.keygen(bytes([7]) * 32)
        self.assertEqual(len(small.encode(small_key)), 32)
        self.assertEqual(len(large.encode(large_key)), 64)
        self.assertEqual(len(small.encode(small_key)), 32)
        with self.assertRaisesRegex(ValueError, "key parameters"):
            large.encode(small_key)
        with self.assertRaisesRegex(ValueError, "key parameters"):
            large.detect(small_key, [0] * 64)
        with self.assertRaisesRegex(ValueError, "expected 32 bits"):
            small.detect(small_key, [0] * 31)

    def test_deterministic_key_reconstruction_supports_detection(self):
        code = NativeLdpcPRC(300)
        first = code.keygen(bytes([9]) * 32)
        reconstructed = code.keygen(bytes([9]) * 32)
        words = [code.encode(first) for _ in range(5)]
        self.assertEqual(
            [code.detect(first, word) for word in words],
            [code.detect(reconstructed, word) for word in words],
        )
        self.assertTrue(all(code.detect(reconstructed, word) for word in words))

    def test_native_parameter_validation_and_instance_pem_roundtrip(self):
        import prc_native

        code = prc_native.LdpcCode(32)
        other_parameters = prc_native.LdpcCode(32, eta=0.1)
        key = code.key_gen_from_seed(bytes([7]) * 32)
        word = code.encode(key)
        restored = code.key_from_pem(code.key_to_pem(key))
        self.assertEqual(code.detect(key, word), code.detect(restored, word))
        with self.assertRaisesRegex(ValueError, "key parameters"):
            other_parameters.encode(key)
        with self.assertRaisesRegex(ValueError, "word length"):
            code.detect(key, [False] * 31)
        with self.assertRaises(ValueError):
            prc_native.LdpcCode(1)
