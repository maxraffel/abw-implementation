"""Portable detection, offline bundles, and hardware parity."""

from attribute_based_watermarking.attribute_watermark import AttributeBasedWatermark
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from attribute_based_watermarking import AttributePolicy
from attribute_based_watermarking.attributes import (
    AttributeExtractor,
    DEFAULT_VOCABULARY,
    KeywordClassifier,
)
from attribute_based_watermarking.configuration import (
    configuration_fingerprint,
)
from attribute_based_watermarking.constraints import InnerProductCPRF
from attribute_based_watermarking.models import HuggingFaceLanguageModel
from attribute_based_watermarking.synthid import (
    SynthIDWatermark,
    TransformersSynthIDBackend,
    load_detection_bundle,
    save_detection_bundle,
)
from attribute_based_watermarking.synthid.scoring import (
    hash_values,
    mean_score,
    sampling_table,
)


class ScoringTests(unittest.TestCase):
    def test_transient_layer_totals_preserve_repetition_and_eos_masking(self):
        from attribute_based_watermarking.synthid.scoring import weighted_mean_score

        ids = [1, 2, 3, 4, 5] * 4 + [99, 8, 9]
        keys = [11, 12, 13]
        settings = dict(ngram_length=5, context_history_size=1024, eos_token_id=99)
        expected = mean_score(ids, keys, sampling_table(0, 1001), **settings)
        summary = {}
        self.assertEqual(
            expected, mean_score(ids, keys, sampling_table(0, 1001), **settings, summary=summary)
        )
        self.assertEqual(summary, {"layer_sums": [4, 1, 2], "usable_contexts": 5})
        self.assertEqual(weighted_mean_score(**summary), 19 / 33)
        self.assertEqual(weighted_mean_score([4], 5), 0.8)
        with self.assertRaisesRegex(ValueError, "usable scoring contexts"):
            weighted_mean_score([1], 0)

    def test_frozen_vectors_and_non_power_of_two_table(self):
        self.assertEqual(hash_values([1, 2, 3, 4, 5, 11]), 15546852231242599305)
        self.assertEqual(
            hashlib.sha256(sampling_table(0, 65536)).hexdigest(),
            "76744414846df35f37d50f96a1694a33ce6f768e87115fa273add5fe8727264b",
        )
        self.assertNotEqual(sampling_table(0, 1001), sampling_table(1, 1001))
        self.assertTrue(set(sampling_table(0, 1001)) <= {0, 1})
        for seed, size in [(-1, 10), (0, 0)]:
            with self.assertRaises(ValueError):
                sampling_table(seed, size)

    def test_scoring_never_requests_model_weights_or_torch(self):
        lm = HuggingFaceLanguageModel("unused", device="cuda", dtype="bf16")
        lm.encode = lambda *args, **kwargs: [1, 2, 3, 4, 5, 6]
        lm._tokenizer = type("Codec", (), {"eos_token_id": None})()
        backend = TransformersSynthIDBackend(lm)
        with patch.object(lm, "_load", side_effect=AssertionError("model load")):
            a = backend.score("text", [1, 2, 3, 4])
            lm.requested_device, lm.dtype = "cpu", "fp32"
            self.assertEqual(a, backend.score("text", [1, 2, 3, 4]))
        self.assertIsNone(lm._model)


HAS_HF = (
    importlib.util.find_spec("torch") is not None
    and importlib.util.find_spec("transformers") is not None
)


@unittest.skipUnless(HAS_HF, "optional HF dependencies not installed")
class PortableDetectionTests(unittest.TestCase):
    def test_integer_scorer_matches_hf_masks_and_tables(self):
        import torch
        from test_batching import HuggingFaceBatchTests

        fixture = HuggingFaceBatchTests()
        fixture.setUp()
        backend = fixture.backend
        for size in [1024, 1001]:
            backend.sampling_table_size = size
            for ids, eos in [
                ([1, 2, 3, 4, 5] * 12, None),
                ([1, 3, 4, 5, 6, 2, 3, 4, 5], 2),
            ]:
                processor = backend._configuration([11, 12, 13]).construct_processor(
                    32, torch.device("cpu")
                )
                x = torch.tensor([ids])
                values = processor.compute_g_values(x)
                mask = processor.compute_context_repetition_mask(x)
                if eos is not None:
                    mask &= processor.compute_eos_token_mask(x, eos)[:, 4:]
                expected = int((values * mask.unsqueeze(-1)).sum()) / (
                    int(mask.sum()) * 3
                )
                actual = mean_score(
                    ids,
                    [11, 12, 13],
                    backend._table(),
                    ngram_length=5,
                    context_history_size=1024,
                    eos_token_id=eos,
                )
                self.assertEqual(actual, expected)

    def test_cpu_cuda_table_hash_and_generation_score_agree(self):
        import torch
        from test_batching import HuggingFaceBatchTests

        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        fixture = HuggingFaceBatchTests()
        fixture.setUp()
        lm = fixture.lm
        lm._model.to("cuda")
        lm._device = torch.device("cuda")
        backend = fixture.backend
        keys = [[11, 12, 13, 14], [21, 22, 23, 24]]
        texts = backend.generate_batch(["3 4", "5 6 7"], keys, fixture.options)
        table_gpu = (
            backend._configuration(keys[0])
            .construct_processor(32, torch.device("cuda"))
            .sampling_table.cpu()
        )
        table_cpu = (
            backend._configuration(keys[0])
            .construct_processor(32, torch.device("cpu"))
            .sampling_table
        )
        self.assertTrue(torch.equal(table_gpu, table_cpu))
        scores = [backend.score(t, k) for t, k in zip(texts, keys)]
        before = backend.configuration
        lm.requested_device = "cpu"
        lm.dtype = "fp32"
        lm._device = torch.device("cpu")
        self.assertEqual(before, backend.configuration)
        self.assertEqual(scores, [backend.score(t, k) for t, k in zip(texts, keys)])

    def test_bundle_roundtrip_in_fresh_offline_process_and_corruption_rejection(self):
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import PreTrainedTokenizerFast
        import transformers

        tokenizer = Tokenizer(
            models.WordLevel({str(i): i for i in range(32)}, unk_token="0")
        )
        tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
        lm = HuggingFaceLanguageModel(
            "no-remote-model-needed", revision="snapshot", device="cuda", dtype="bf16"
        )
        lm._tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=tokenizer, unk_token="0", pad_token="0"
        )
        scheme = AttributeBasedWatermark(
            attributes=AttributeExtractor(DEFAULT_VOCABULARY, KeywordClassifier(), InnerProductCPRF()),
            watermark=SynthIDWatermark(
                backend=TransformersSynthIDBackend(lm),
            ),
        )
        key = scheme.issue(scheme.keygen(), AttributePolicy.require())
        text = "1 2 3 4 5 6 7 8 9 10"
        expected = scheme.detect(key, text)
        with tempfile.TemporaryDirectory() as parent:
            path = Path(parent) / "detector"
            save_detection_bundle(scheme, key, path)
            self.assertEqual((path / "manifest.json").stat().st_mode & 0o777, 0o600)
            with patch.object(
                transformers.AutoModelForCausalLM,
                "from_pretrained",
                side_effect=AssertionError("weights requested"),
            ):
                restored, restored_key = load_detection_bundle(path)
                self.assertEqual(expected, restored.detect(restored_key, text))
                self.assertIsNone(restored.watermark.backend.language_model._model)
            code = """import json,sys
from attribute_based_watermarking.synthid import load_detection_bundle
scheme,key=load_detection_bundle(sys.argv[1])
result=scheme.detect(key,sys.argv[2])
assert scheme.watermark.backend.language_model._model is None
print(json.dumps([result.score,result.detected]))"""
            env = {
                **os.environ,
                "HF_HUB_OFFLINE": "1",
                "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src"),
            }
            result = subprocess.run(
                [sys.executable, "-c", code, str(path), text],
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(
                json.loads(result.stdout), [expected.score, expected.detected]
            )
            manifest_file = path / "manifest.json"
            manifest = json.loads(manifest_file.read_text())
            manifest["specification"]["backend"]["settings"]["tokenizer"]["libraries"][
                "tokenizers"
            ] = "different"
            manifest.pop("integrity_sha256")
            manifest["integrity_sha256"] = configuration_fingerprint(manifest)
            manifest_file.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "saved tokenizer library versions"):
                load_detection_bundle(path)
            manifest["specification"]["backend"]["settings"]["tokenizer"][
                "libraries"
            ] = TransformersSynthIDBackend._tokenizer_libraries()
            manifest.pop("integrity_sha256")
            manifest["integrity_sha256"] = configuration_fingerprint(manifest)
            manifest_file.write_text(json.dumps(manifest))
            (path / "tokenizer/tokenizer.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "digests"):
                load_detection_bundle(path)


if __name__ == "__main__":
    unittest.main()
