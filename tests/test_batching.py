"""Batch contracts and real HF checks of padding, ordering, and key isolation."""

from attribute_based_watermarking.attribute_watermark import AttributeBasedWatermark
import importlib.util
import unittest
from unittest.mock import Mock, patch

from attribute_based_watermarking import AttributePolicy, GenerationOptions
from attribute_based_watermarking.attributes import (
    AttributeExtractor,
    KeywordClassifier,
)
from attribute_based_watermarking.configuration import ConfigurationMismatchError
from attribute_based_watermarking.constraints import InnerProductCPRF
from attribute_based_watermarking.models import HuggingFaceLanguageModel
from attribute_based_watermarking.prc import (
    PRCWatermark,
    PRCWatermarkConfig,
)
from attribute_based_watermarking.synthid import (
    SynthIDWatermark,
    TransformersSynthIDBackend,
)
from helpers import FakeChannel, FakePRC, FakeSynthIDBackend
from helpers import PlainGenerator


class BatchContractTests(unittest.TestCase):
    def test_fallbacks_and_synthid_two_stage_orchestration(self):
        attributes = AttributeExtractor(
            ("medicine", "sports"), KeywordClassifier(), InnerProductCPRF()
        )
        backend = FakeSynthIDBackend()
        schemes = [
            AttributeBasedWatermark(
                attributes=attributes,
                watermark=PRCWatermark(
                    code=FakePRC(),
                    channel=FakeChannel(),
                    config=PRCWatermarkConfig(burn_in_tokens=0),
                ),
            ),
            AttributeBasedWatermark(
                attributes=attributes,
                watermark=SynthIDWatermark(
                    backend=backend,
                ),
            ),
        ]
        prompts = ["medicine", "sports", "medicine and sports"]
        for scheme in schemes:
            master = scheme.keygen()
            detector = scheme.issue(master, AttributePolicy.require())
            with patch.object(
                backend, "generate_batch", wraps=backend.generate_batch
            ) as generate:
                outputs = scheme.generate_batch(master, prompts)
                if isinstance(scheme.watermark, SynthIDWatermark):
                    self.assertEqual(generate.call_count, 2)
                    self.assertEqual(generate.call_args_list[0].args[1], [None] * 3)
                    self.assertEqual(len(set(generate.call_args_list[1].args[1])), 3)
            self.assertEqual(outputs, [scheme.generate(master, p) for p in prompts])
            self.assertTrue(
                all(
                    r.detected
                    for r in scheme.detect_batch(detector, [g.text for g in outputs])
                )
            )
            restricted = scheme.issue(master, AttributePolicy.require("medicine"))
            self.assertEqual(
                [
                    r.detected
                    for r in scheme.detect_batch(restricted, [g.text for g in outputs])
                ],
                [True, False, True],
            )
            self.assertEqual(scheme.generate_batch(master, []), [])
            self.assertEqual(scheme.detect_batch(detector, []), [])
        self.assertEqual(
            PlainGenerator().generate_batch(prompts, GenerationOptions()), prompts
        )
        attributes.cutoff = 0.8
        with patch.object(backend, "generate_batch") as generate:
            with self.assertRaises(ConfigurationMismatchError):
                schemes[1].generate_batch(master, prompts)
            generate.assert_not_called()
        with self.assertRaises(ConfigurationMismatchError):
            schemes[1].detect_batch(detector, prompts)

    def test_misaligned_backend_keys_and_scalar_errors(self):
        backend = FakeSynthIDBackend()
        with self.assertRaises(ValueError):
            backend.generate_batch(["prompt"], [], GenerationOptions())
        with self.assertRaises(ValueError):
            backend.score_batch(["text"], [])
        with patch.object(backend, "score", side_effect=ValueError("unscorable")):
            with self.assertRaisesRegex(ValueError, "unscorable"):
                backend.score_batch(["text"], [[1]])
        concrete = TransformersSynthIDBackend(Mock())
        self.assertEqual(concrete.generate_batch([], [], GenerationOptions()), [])
        with self.assertRaises(ValueError):
            concrete.generate_batch(["prompt"], [], GenerationOptions())

    def test_scheme_rejects_incomplete_backend_batches(self):
        backend = FakeSynthIDBackend()
        scheme = AttributeBasedWatermark(
            attributes=AttributeExtractor(("medicine", "sports"), KeywordClassifier(), InnerProductCPRF()),
            watermark=SynthIDWatermark(
                backend=backend,
            ),
        )
        master = scheme.keygen()
        prompts = ["medicine", "sports"]
        with (
            patch.object(backend, "generate_batch", return_value=["medicine"]),
            self.assertRaisesRegex(ValueError, "one reference per prompt"),
        ):
            scheme.generate_batch(master, prompts)
        with (
            patch.object(backend, "generate_batch", side_effect=[prompts, ["medicine"]]),
            self.assertRaisesRegex(ValueError, "one watermarked text per prompt"),
        ):
            scheme.generate_batch(master, prompts)
        detector = scheme.issue(master, AttributePolicy.require())
        with (
            patch.object(backend, "score_batch", return_value=[0.8]),
            self.assertRaisesRegex(ValueError, "one score per text"),
        ):
            scheme.detect_batch(detector, prompts)


HAS_HF = (
    importlib.util.find_spec("torch") is not None
    and importlib.util.find_spec("transformers") is not None
)


@unittest.skipUnless(
    HAS_HF, "optional torch/transformers integration dependencies not installed"
)
class HuggingFaceBatchTests(unittest.TestCase):
    def setUp(self):
        import torch
        from transformers import GPT2Config, GPT2LMHeadModel

        class Batch(dict):
            def to(self, device):
                return Batch({k: v.to(device) for k, v in self.items()})

        class Tokenizer:
            padding_side = "right"
            pad_token_id, bos_token_id, eos_token_id = 0, 1, None

            def __len__(self):
                return 32

            def __call__(self, texts, return_tensors=None, padding=False, **kwargs):
                scalar = isinstance(texts, str)
                rows = [
                    [int(x) for x in text.split()]
                    for text in ([texts] if scalar else texts)
                ]
                if return_tensors is None:
                    return {"input_ids": rows[0] if scalar else rows}
                width = max(map(len, rows))
                ids, mask = [], []
                for row in rows:
                    padding = [0] * (width - len(row))
                    if self.padding_side == "left":
                        ids.append(padding + row)
                        mask.append(padding + [1] * len(row))
                    else:
                        ids.append(row + padding)
                        mask.append([1] * len(row) + padding)
                return Batch(
                    input_ids=torch.tensor(ids), attention_mask=torch.tensor(mask)
                )

            def decode(self, ids, **kwargs):
                return " ".join(map(str, ids))

        torch.manual_seed(7)
        model = GPT2LMHeadModel(
            GPT2Config(
                vocab_size=32,
                n_positions=128,
                n_embd=16,
                n_layer=1,
                n_head=2,
                bos_token_id=1,
                eos_token_id=None,
                pad_token_id=0,
            )
        ).eval()
        self.lm = HuggingFaceLanguageModel("tiny-local-test")
        self.lm._model, self.lm._tokenizer, self.lm._device = (
            model,
            Tokenizer(),
            torch.device("cpu"),
        )
        self.backend = TransformersSynthIDBackend(self.lm, sampling_table_size=1024)
        self.options = GenerationOptions(
            max_new_tokens=12, min_new_tokens=12, top_k=7, top_p=0.9, temperature=0.8
        )

    def test_singleton_parity_padded_masks_and_single_model_call(self):
        from transformers import set_seed

        set_seed(9)
        scalar = self.backend.generate("3 4", [11, 12, 13, 14], self.options)
        set_seed(9)
        self.assertEqual(
            self.backend.generate_batch(["3 4"], [[11, 12, 13, 14]], self.options),
            [scalar],
        )
        with patch.object(
            self.lm.model, "generate", wraps=self.lm.model.generate
        ) as generate:
            outputs = self.backend.generate_batch(
                ["3 4", "5 6 7 8"], [[11, 12], [21, 22]], self.options
            )
            self.assertEqual(generate.call_count, 1)
            self.assertEqual(
                generate.call_args.kwargs["attention_mask"].tolist(),
                [[0, 0, 1, 1], [1, 1, 1, 1]],
            )
            self.assertEqual(generate.call_args.kwargs["top_k"], 7)
            self.assertEqual(generate.call_args.kwargs["min_new_tokens"], 12)
        self.assertEqual(len(outputs), 2)
        self.assertTrue(all(len(text.split()) == 12 for text in outputs))
        self.assertEqual(self.lm.tokenizer.padding_side, "right")
        self.assertEqual(self.lm.generate_batch([], self.options), [])

    def test_distinct_keys_and_unwatermarked_rows_match_stock_processors(self):
        import torch

        keys = [[11, 12], [21, 22], None]
        with patch.object(
            self.lm, "generate_batch", return_value=["a", "b", "c"]
        ) as generate:
            self.backend.generate_batch(["3", "4 5", "6"], keys, self.options)
        processor = generate.call_args.kwargs[
            "watermarking_config"
        ].construct_processor(32, torch.device("cpu"))
        stock = [
            self.backend._configuration(k).construct_processor(32, torch.device("cpu"))
            for k in keys[:2]
        ]
        for step in range(4):
            ids = torch.tensor([[3, 4, 5 + step], [6, 7, 8 + step], [9, 10, 11 + step]])
            scores = torch.randn(3, 32)
            scores[:, -4:] = -torch.inf
            actual = processor(ids, scores)
            for row, reference in enumerate(stock):
                torch.testing.assert_close(
                    actual[row : row + 1],
                    reference(ids[row : row + 1], scores[row : row + 1]),
                )
            torch.testing.assert_close(actual[2], scores[2])
        self.assertIsNot(processor.processors[0].state, processor.processors[1].state)

    def test_watermark_runs_after_top_k_and_top_p(self):
        import torch
        from attribute_based_watermarking.synthid.transformers_backend import (
            _PerRowSynthIDProcessor,
        )

        calls = []
        original = _PerRowSynthIDProcessor.__call__

        def capture(processor, ids, scores):
            calls.append(torch.isfinite(scores).sum(dim=1).tolist())
            return original(processor, ids, scores)

        with patch.object(_PerRowSynthIDProcessor, "__call__", capture):
            self.backend.generate_batch(
                ["3 4", "5 6 7"], [[11, 12], [21, 22]], self.options
            )
        self.assertTrue(calls)
        self.assertTrue(
            all(count <= self.options.top_k for call in calls for count in call)
        )


if __name__ == "__main__":
    unittest.main()
