"""Model capability boundaries and explicit generation sampling settings."""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

from attribute_based_watermarking import GenerationOptions
from attribute_based_watermarking.configuration import (
    component_spec,
    configuration_fingerprint,
)
from attribute_based_watermarking.models import HuggingFaceLanguageModel
from attribute_based_watermarking.prc import (
    BalancedPartitionChannel,
)
from attribute_based_watermarking.synthid import TransformersSynthIDBackend


from helpers import PlainGenerator


class ModelTests(unittest.TestCase):
    def test_missing_bos_does_not_use_eos(self):
        model = HuggingFaceLanguageModel("test-model")
        model._tokenizer = SimpleNamespace(bos_token_id=None, eos_token_id=2, pad_token_id=0)
        with self.assertRaisesRegex(ValueError, "no BOS token"):
            _ = model.bos_token_id

    def test_plain_generator_needs_no_token_or_device_methods(self):
        self.assertEqual(
            PlainGenerator().generate("hello", GenerationOptions()), "hello"
        )

    def test_top_k_zero_explicitly_disables_model_default(self):
        class Batch(dict):
            def to(self, device):
                return self

        class Tokenizer:
            pad_token_id = 0

            def __call__(self, prompt, **kwargs):
                return Batch(input_ids=SimpleNamespace(shape=(1, 2)))

            def decode(self, ids, **kwargs):
                return "generated"

        class Output:
            def __getitem__(self, key):
                return SimpleNamespace(tolist=lambda: [3])

        calls = []

        class Model:
            config = SimpleNamespace(get_text_config=lambda: SimpleNamespace(vocab_size=10))

            def generate(self, **kwargs):
                calls.append(kwargs)
                return Output()

        model = HuggingFaceLanguageModel("test-model")
        model._tokenizer = Tokenizer()
        model._model = Model()
        model._device = "cpu"
        with patch.dict("sys.modules", {"torch": SimpleNamespace(no_grad=nullcontext)}):
            for top_k in (0, 7):
                self.assertEqual(
                    model.generate("prompt", GenerationOptions(top_k=top_k, min_new_tokens=12)),
                    "generated",
                )
                self.assertEqual(calls[-1]["top_k"], top_k)
                self.assertEqual(calls[-1]["min_new_tokens"], 12)

    def test_generation_length_bounds(self):
        for minimum in (-1, 13):
            with self.assertRaisesRegex(ValueError, "min_new_tokens"):
                GenerationOptions(max_new_tokens=12, min_new_tokens=minimum)

    def test_generation_without_a_token_budget_uses_model_context(self):
        model = HuggingFaceLanguageModel("test-model")
        text_config = SimpleNamespace(max_position_embeddings=32768)
        model._model = SimpleNamespace(
            config=SimpleNamespace(get_text_config=lambda: text_config)
        )
        self.assertEqual(
            model._generation_length(
                GenerationOptions(max_new_tokens=None, min_new_tokens=400)
            ),
            {"max_new_tokens": None, "max_length": 32768, "min_new_tokens": 400},
        )
        with self.assertRaisesRegex(ValueError, "min_new_tokens"):
            GenerationOptions(max_new_tokens=None, min_new_tokens=-1)

    def test_component_fingerprints_are_lazy_and_cover_nested_settings(self):
        model = HuggingFaceLanguageModel("test-model", revision="commit-123")
        channel = BalancedPartitionChannel(model)
        backend = TransformersSynthIDBackend(model)

        def fingerprint(component):
            return configuration_fingerprint(component_spec(component))

        original = fingerprint(channel)
        # max_new_tokens does not affect the per-step partition distribution.
        channel.partition_options = GenerationOptions(max_new_tokens=99)
        self.assertEqual(original, fingerprint(channel))
        channel.partition_options = GenerationOptions(top_k=7)
        self.assertNotEqual(original, fingerprint(channel))
        original = fingerprint(backend)
        backend.sampling_table_seed += 1
        self.assertNotEqual(original, fingerprint(backend))
        original = fingerprint(backend)
        model.revision = "commit-456"
        self.assertNotEqual(original, fingerprint(backend))
        self.assertIsNone(model._model)

    def test_synthid_rejects_inputs_shorter_than_one_ngram(self):
        model = Mock()
        backend = TransformersSynthIDBackend(model)
        for count in (0, 1, 4):
            with self.subTest(tokens=count):
                model.encode.return_value = list(range(count))
                with self.assertRaisesRegex(ValueError, "need at least 5"):
                    backend.score("short text", [1, 2])

    def test_synthid_rejects_text_with_no_unmasked_contexts(self):
        model = Mock(eos_token_id=2)
        model.encode.return_value = [2, 3, 4, 5, 6]
        backend = TransformersSynthIDBackend(model)
        with self.assertRaisesRegex(ValueError, "no usable contexts"):
            backend.score("EOS in prefix", [1, 2])


class BalancedPartitionEquivalenceTests(unittest.TestCase):
    def test_masked_sampling_rejects_empty_support(self):
        try:
            import torch
        except ImportError:
            self.skipTest("optional torch dependency not installed")
        model = HuggingFaceLanguageModel("test-model")
        with self.assertRaisesRegex(ValueError, "allowed support"):
            model.sample_token(torch.tensor([1.0, 0.0]), torch.tensor([False, True]))

    def test_bulk_probability_transfer_preserves_greedy_partition(self):
        try:
            import torch
        except ImportError:
            self.skipTest('optional torch dependency not installed')
        from attribute_based_watermarking.prc.balanced import balanced_partition, _orientation_flip

        def scalar_reference(values, step):
            probabilities = values.detach().float()
            probabilities = probabilities / probabilities.sum()
            mask = torch.arange(probabilities.numel(), device=probabilities.device) % 2 == 0
            positive = torch.nonzero(probabilities > 0, as_tuple=False).squeeze(1)
            order = torch.argsort(-probabilities[positive], stable=True)
            masses = [0.0, 0.0]
            for index in positive[order].tolist():
                side = 0 if masses[0] <= masses[1] else 1
                mask[index] = side == 0
                masses[side] += float(probabilities[index].item())
            return ~mask if _orientation_flip(step) else mask

        generator = torch.Generator().manual_seed(17)
        cases = [torch.tensor([0., .5, .25, .25, 0.]), torch.ones(101),
                 torch.rand(1003, generator=generator), torch.tensor([1., 0., 0.])]
        devices = ['cpu', 'cuda'] if torch.cuda.is_available() else ['cpu']
        for device in devices:
            for values in cases:
                for step in range(6):
                    with self.subTest(device=device, count=len(values), step=step):
                        values = values.to(device)
                        self.assertTrue(torch.equal(balanced_partition(values, step), scalar_reference(values, step)))

    def test_balanced_sampling_does_not_widen_the_requested_support(self):
        try:
            import torch
        except ImportError:
            self.skipTest("optional torch dependency not installed")
        probs = torch.tensor([0.45, 0.35, 0.20])
        mask = torch.tensor([True, True, False])
        model = Mock()
        model.sample_token.return_value = 0
        channel = BalancedPartitionChannel(model)
        channel._rng = SimpleNamespace(random=lambda: 0.0)
        self.assertEqual(channel._embed_token(0, probs, mask), 0)
        model.sample_token.assert_called_once()
        self.assertTrue(torch.equal(model.sample_token.call_args.args[0], probs))
        self.assertTrue(torch.equal(model.sample_token.call_args.args[1], mask))
        model.next_token_probabilities.assert_not_called()
