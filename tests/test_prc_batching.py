"""PRC uses batched, cached model forwards during embedding and replay."""

import importlib.util
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from attribute_based_watermarking import GenerationOptions, MetadataRecorder
from attribute_based_watermarking.prc import BalancedPartitionChannel, PRCWatermark, PRCWatermarkConfig
from helpers import FakePRC


HAS_HF = all(importlib.util.find_spec(name) is not None for name in ("torch", "transformers"))


@unittest.skipUnless(HAS_HF, "optional torch/transformers dependencies not installed")
class PRCBatchingTests(unittest.TestCase):
    def setUp(self):
        from test_batching import HuggingFaceBatchTests

        fixture = HuggingFaceBatchTests()
        fixture.setUp()
        self.lm = fixture.lm
        self.options = fixture.options

    def test_cached_ragged_predictions_append_rewind_and_replay_match_uncached(self):
        import torch

        session = self.lm.token_batch()
        calls = []

        def capture(model, args, kwargs):
            calls.append({"shape": tuple(kwargs["input_ids"].shape),
                          "mask": kwargs["attention_mask"].tolist(),
                          "positions": kwargs["position_ids"].tolist(),
                          "cached": kwargs.get("past_key_values") is not None})

        contexts = [
            [[3, 4], [5, 6, 7, 8]],
            [[3, 4, 9], [5, 6, 7, 8, 10]],
            [[3], [5, 6, 11]],  # rewind and replace prefixes independently
            [[3, 12], [5, 6, 11, 13]],
        ]
        for rows in contexts:
            hook = self.lm.model.register_forward_pre_hook(capture, with_kwargs=True)
            try:
                actual = session.probabilities(rows, self.options)
            finally:
                hook.remove()
            expected = torch.stack([self.lm.next_token_probabilities(row, self.options) for row in rows])
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        self.assertEqual([c["shape"] for c in calls], [(2, 4), (2, 1), (2, 3), (2, 1)])
        self.assertEqual([c["cached"] for c in calls], [False, True, False, True])
        self.assertEqual(calls[0]["mask"], [[0, 0, 1, 1], [1, 1, 1, 1]])
        self.assertEqual(calls[1]["positions"], [[2], [4]])
        self.assertEqual(calls[3]["positions"], [[1], [3]])
        with patch.object(self.lm.model, "forward", side_effect=AssertionError("recomputed identical context")):
            other_options = GenerationOptions(top_k=0, top_p=1, temperature=0.7)
            actual = session.probabilities(contexts[-1], other_options)
        expected = torch.stack([self.lm.next_token_probabilities(row, other_options) for row in contexts[-1]])
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        # A changed row count also invalidates the cache rather than reusing another row's state.
        actual = session.probabilities([[8, 9]], self.options)
        torch.testing.assert_close(actual[0], self.lm.next_token_probabilities([8, 9], self.options))
        self.assertEqual(session.probabilities([], self.options), [])
        with self.assertRaisesRegex(ValueError, "nonempty"):
            session.probabilities([[3], []], self.options)

    def test_two_model_streams_keep_separate_caches(self):
        import torch

        sampling, partitions = self.lm.token_batch(), self.lm.token_batch()
        sampling.probabilities([[3, 4], [6, 7]], self.options)
        partitions.probabilities([[1], [1]], self.options)
        self.assertIsNot(sampling.past, partitions.past)
        actual = sampling.probabilities([[3, 4, 5], [6, 7, 8]], self.options)
        expected = torch.stack([self.lm.next_token_probabilities(ids, self.options) for ids in [[3, 4, 5], [6, 7, 8]]])
        torch.testing.assert_close(actual, expected)

    def test_qwen_rotary_cache_preserves_padded_and_replayed_distributions(self):
        import torch
        from transformers import Qwen2Config, Qwen2ForCausalLM

        torch.manual_seed(19)
        self.lm._model = Qwen2ForCausalLM(Qwen2Config(
            vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
            num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=128,
            pad_token_id=0, bos_token_id=1, eos_token_id=None)).eval()
        for size in (1, 2, 8):
            session = self.lm.token_batch()
            for pair in [[[3, 4], [5, 6, 7]], [[3, 4, 8], [5, 6, 7, 9]],
                         [[3], [5, 10]], [[3, 11], [5, 10, 12]]]:
                rows = [pair[index % 2] for index in range(size)]
                actual = session.probabilities(rows, self.options)
                expected = torch.stack([self.lm.next_token_probabilities(row, self.options) for row in rows])
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)

    def test_paused_rows_keep_predictions_and_mask_cache_slots(self):
        import torch
        from transformers import Qwen2Config, Qwen2ForCausalLM

        models = [self.lm.model, Qwen2ForCausalLM(Qwen2Config(
            vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
            num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=128,
            pad_token_id=0, bos_token_id=1, eos_token_id=None)).eval()]
        contexts = [[[3], [4, 5]], [[3, 6], [4, 5]], [[3, 6], [4, 5, 7]],
                    [[3, 6, 8], [4, 5, 7, 9]], [[3], [4, 5, 7, 9]],
                    [[3, 10], [4, 5, 7, 9]]]
        for model in models:
            self.lm._model = model
            session = self.lm.token_batch()
            calls = []
            def capture(model, args, kwargs):
                calls.append((tuple(kwargs['input_ids'].shape), kwargs['attention_mask'][:, -1].tolist()))
            for rows in contexts:
                handle = model.register_forward_pre_hook(capture, with_kwargs=True)
                try:
                    actual = session.probabilities(rows, self.options)
                finally:
                    handle.remove()
                expected = torch.stack([self.lm.next_token_probabilities(row, self.options) for row in rows])
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
            self.assertEqual([shape[1] for shape, _ in calls], [2, 1, 1, 1, 4, 1])
            self.assertEqual([mask for _, mask in calls[1:4]], [[1, 0], [0, 1], [1, 1]])

    def test_payload_backtracking_keeps_bit_alignment_support_and_finished_rows(self):
        import torch
        from attribute_based_watermarking.metadata import get_metadata
        from attribute_based_watermarking.prc import NoStablePayloadTokenError

        channel, options = self._uniform_channel()
        original_select = channel.retokenization.select_payload_token
        original_distribution = self.lm._next_token_distribution
        rejected = set()
        def limited(logits, options):
            probs = original_distribution(logits, options)
            probs[..., 8:] = 0
            return probs / probs.sum(dim=-1, keepdim=True)
        def select(lm, probs, allowed, text, ids):
            row = get_metadata().context['batch_index']
            if row == 0 and len(ids) == 3:
                if len(rejected) < 2:
                    rejected.add(ids[-1])
                if ids[-1] in rejected:
                    raise NoStablePayloadTokenError('forced unstable boundary')
            return original_select(lm, probs, allowed, text, ids)
        def greedy(probs, allowed=None):
            return int((probs if allowed is None else torch.where(allowed, probs, 0)).argmax().item())
        calls = []
        handle = self.lm.model.register_forward_pre_hook(
            lambda m, a, k: calls.append((tuple(k['input_ids'].shape), k['attention_mask'][:, -1].tolist())),
            with_kwargs=True)
        recorder = MetadataRecorder()
        words = [(0, 1, 0, 1), (1, 0, 1, 0)]
        try:
            with recorder.capture() as events, patch.object(self.lm, '_next_token_distribution', side_effect=limited), \
                 patch.object(self.lm, 'sample_token', side_effect=greedy), \
                 patch.object(channel.retokenization, 'select_payload_token', side_effect=select), \
                 patch.object(self.lm, 'next_token_probabilities', side_effect=AssertionError('scalar model path')):
                texts = channel.embed_batch(['CD', 'EFGH'], words, burn_in_tokens=2, options=options)
                recovered = channel.recover_batch(texts, burn_in_tokens=2, bit_count=4, options=options)
        finally:
            handle.remove()
        self.assertEqual(recovered, words)
        self.assertEqual(list(map(len, texts)), [6, 6])
        self.assertTrue(all(ord(c) - 65 < 8 for text in texts for c in text))
        backtracks = [e for e in events if e.get('name') == 'backtrack']
        self.assertEqual([e['batch_index'] for e in backtracks], [0, 0])
        self.assertTrue(all(e['payload']['to_position'] == 2 for e in backtracks))
        self.assertTrue(all(shape[0] == 2 for shape, _ in calls))
        self.assertTrue(any(0 in mask for _, mask in calls))
        self.assertNotIn(ord(texts[0][2]) - 65, rejected)

    def test_unstable_burn_in_backtracks_without_changing_the_other_row(self):
        import torch
        from attribute_based_watermarking.metadata import get_metadata

        channel, options = self._uniform_channel()
        original_stabilize = channel.retokenization.stabilize_prefix
        def stabilize(lm, tokens, target):
            if get_metadata().context['batch_index'] == 0 and tokens[-1] == 0:
                raise ValueError('forced unstable burn-in')
            return original_stabilize(lm, tokens, target)
        def greedy(probs, allowed=None):
            return int((probs if allowed is None else torch.where(allowed, probs, 0)).argmax().item())
        recorder = MetadataRecorder()
        words = [(0, 1), (1, 0)]
        with recorder.capture() as events, patch.object(self.lm, 'sample_token', side_effect=greedy), \
             patch.object(channel.retokenization, 'stabilize_prefix', side_effect=stabilize):
            texts = channel.embed_batch(['CD', 'EFGH'], words, burn_in_tokens=2, options=options)
        self.assertEqual(channel.recover_batch(texts, burn_in_tokens=2, bit_count=2, options=options), words)
        self.assertEqual(texts[0][:2], 'AB')
        self.assertEqual(texts[1][:2], 'AA')
        backtracks = [e for e in events if e.get('name') == 'backtrack']
        self.assertEqual(len(backtracks), 1)
        self.assertEqual(backtracks[0]['payload']['reason'], 'unstable_burn_in')
        self.assertEqual(backtracks[0]['batch_index'], 0)

    def test_first_payload_failure_rewinds_into_burn_in(self):
        import torch
        from attribute_based_watermarking.metadata import get_metadata
        from attribute_based_watermarking.prc import NoStablePayloadTokenError

        channel, options = self._uniform_channel()
        original = channel.retokenization.select_payload_token
        def select(lm, probs, allowed, text, ids):
            if get_metadata().context['batch_index'] == 0 and len(ids) == 2 and ids[-1] == 0:
                raise NoStablePayloadTokenError('forced boundary at first payload')
            return original(lm, probs, allowed, text, ids)
        def greedy(probs, allowed=None):
            return int((probs if allowed is None else torch.where(allowed, probs, 0)).argmax().item())
        words = [(0, 1, 0), (1, 0, 1)]
        with patch.object(self.lm, 'sample_token', side_effect=greedy), \
             patch.object(channel.retokenization, 'select_payload_token', side_effect=select):
            texts = channel.embed_batch(['CD', 'EFGH'], words, burn_in_tokens=2, options=options)
        self.assertEqual(texts[0][:2], 'AB')
        self.assertEqual(texts[1][:2], 'AA')
        self.assertEqual(channel.recover_batch(texts, burn_in_tokens=2, bit_count=3, options=options), words)

    def test_backtracking_budget_and_impossible_root_terminate(self):
        from attribute_based_watermarking.prc import NoStablePayloadTokenError

        channel, options = self._uniform_channel()
        channel.max_backtracks = 1
        def fail(*args):
            raise NoStablePayloadTokenError('no stable choice')
        with patch.object(channel.retokenization, 'select_payload_token', side_effect=fail):
            with self.assertRaisesRegex(NoStablePayloadTokenError, 'after 1 rewinds'):
                channel.embed_batch(['CD', 'EF'], [(0,), (1,)], burn_in_tokens=2, options=options)
            with self.assertRaisesRegex(NoStablePayloadTokenError, 'at token 0'):
                channel.embed_batch(['CD', 'EF'], [(0,), (1,)], burn_in_tokens=0, options=options)
        with self.assertRaises(ValueError):
            BalancedPartitionChannel(self.lm, max_backtracks=-1)

    def _uniform_channel(self):
        import torch

        class Batch(dict):
            def to(self, device):
                return Batch({k: v.to(device) for k, v in self.items()})

        class Codec:
            pad_token_id, bos_token_id, eos_token_id = 0, 1, None
            padding_side = "right"

            def __len__(self):
                return 32

            def __call__(self, texts, return_tensors=None, padding=False, **kwargs):
                scalar = isinstance(texts, str)
                rows = [[ord(c) - 65 for c in text] for text in ([texts] if scalar else texts)]
                if return_tensors is None:
                    return {"input_ids": rows[0] if scalar else rows}
                width = max(map(len, rows))
                return Batch(input_ids=torch.tensor([[0] * (width - len(row)) + row for row in rows]),
                             attention_mask=torch.tensor([[0] * (width - len(row)) + [1] * len(row) for row in rows]))

            def decode(self, ids, **kwargs):
                return "".join(chr(65 + int(i)) for i in ids)

        self.lm._tokenizer = Codec()
        with torch.no_grad():
            for parameter in self.lm.model.parameters():
                parameter.zero_()
        return BalancedPartitionChannel(self.lm), GenerationOptions(max_new_tokens=12, min_new_tokens=12, top_k=0, top_p=1)

    def test_embedding_and_detection_replay_use_true_batches_and_incremental_forwards(self):
        channel, options = self._uniform_channel()
        words = [(0, 1, 0, 1), (1, 0, 1, 0)]
        calls = []

        def capture(model, args, kwargs):
            calls.append((tuple(kwargs["input_ids"].shape), kwargs.get("past_key_values") is not None))

        with patch.object(self.lm.model, "generate", wraps=self.lm.model.generate) as generate:
            baselines = channel.generate_baseline_batch(["CD", "EFGH"], options)
            self.assertEqual(generate.call_count, 1)
            self.assertEqual(generate.call_args.kwargs["input_ids"].shape[0], 2)
            self.assertEqual(list(map(len, baselines)), [12, 12])
        hook = self.lm.model.register_forward_pre_hook(capture, with_kwargs=True)
        try:
            with patch.object(self.lm, "next_token_probabilities", side_effect=AssertionError("scalar LLM call")):
                texts = channel.embed_batch(["CD", "EFGH"], words, burn_in_tokens=3, options=options)
                recovered = channel.recover_batch(texts, burn_in_tokens=3, bit_count=4, options=options)
        finally:
            hook.remove()
        self.assertEqual(recovered, words)
        self.assertEqual(list(map(len, texts)), [7, 7])
        self.assertEqual(len(calls), 3 + 4 * 2 + 4)
        self.assertTrue(all(shape[0] == 2 for shape, _ in calls))
        self.assertEqual(sum(not cached for _, cached in calls), 3)
        self.assertTrue(all(shape[1] == 1 for shape, cached in calls if cached))
        self.assertEqual([channel.recover(t, burn_in_tokens=3, bit_count=4, options=options) for t in texts], words)
        for args in [(["CD"], []), (["CD", "EF"], [(0,), (1, 0)])]:
            with self.assertRaises(ValueError):
                channel.embed_batch(*args, burn_in_tokens=0, options=options)
        with self.assertRaises(ValueError):
            channel.recover_batch([texts[0], "A"], burn_in_tokens=3, bit_count=4, options=options)

    def test_recorded_batches_preserve_keys_row_diagnostics_and_recovery_cache(self):
        from experiments.benchmarks.adapters import RecordedPRCChannel, RecordedPRCWatermark

        _, options = self._uniform_channel()

        class Code(FakePRC):
            code_length = 8

            def encode(self, key):
                return super().encode(key)[:8]

        recorder = MetadataRecorder()
        baselines = []
        runtime = SimpleNamespace(model=self.lm, metadata=recorder,
                                  stage=lambda name, **fields: recorder.timing(name, **fields),
                                  capture_baselines=lambda texts, options: baselines.extend(texts))
        point = {"prc_recovery_cache_size": 10, "publish_exact": False, "original_key_diagnostic": True}
        channel = RecordedPRCChannel(runtime, options, point=point)
        watermark = RecordedPRCWatermark(runtime, point, code=Code(), channel=channel,
                                         config=PRCWatermarkConfig(burn_in_tokens=3, redundancy=3))
        keys = [b"first", b"second"]
        self.assertNotEqual(watermark._channel_bits(keys[0]), watermark._channel_bits(keys[1]))
        with recorder.capture() as events:
            watermark.generate_baseline_batch(["CD", "EFGH"], options=options)
            outputs = watermark.generate_batch(keys, ["CD", "EFGH"], options=options)
            texts = [output.text for output in outputs]
            with patch.object(channel.language_model, "token_batch", side_effect=AssertionError("cached replay was rerun")):
                self.assertTrue(all(r.detected for r in watermark.detect_batch(keys, texts)))
                self.assertFalse(any(r.detected for r in watermark.detect_batch(keys[::-1], texts)))
        self.assertEqual(len(baselines), 2)
        original = [e for e in events if e.get("name") == "original_key_score"]
        self.assertEqual([e["batch_index"] for e in original], [0, 1])
        self.assertTrue(all(e["payload"]["detected"] for e in original))
        self.assertEqual(sum(e.get("stage") == "prc.recovery" and e.get("kind") == "timing" and not e.get("reused") for e in events), 1)
        # A mixed hit/miss replays only the missing row, and restores input ordering.
        channel.recovery_cache.clear()
        expected = channel.recover_batch(texts, burn_in_tokens=3, bit_count=24, options=options)
        channel.recovery_cache.pop(next(iter(channel.recovery_cache)))
        with patch.object(self.lm.model, "forward", wraps=self.lm.model.forward) as forward:
            actual = channel.recover_batch(texts, burn_in_tokens=3, bit_count=24, options=options)
        self.assertEqual(actual, expected)
        self.assertTrue(all(call.kwargs["input_ids"].shape[0] == 1 for call in forward.call_args_list))


if __name__ == "__main__":
    unittest.main()
