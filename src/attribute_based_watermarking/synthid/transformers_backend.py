"""Hugging Face SynthID generation with the key-agnostic mean detector."""

from __future__ import annotations

from collections.abc import Sequence

from attribute_based_watermarking.api import GenerationOptions
from attribute_based_watermarking.models.base import LanguageModel
from attribute_based_watermarking.synthid.base import SynthIDBackend


class TransformersSynthIDBackend(SynthIDBackend):
    def __init__(
        self,
        language_model: LanguageModel,
        *,
        ngram_length: int = 5,
        context_history_size: int = 1024,
        sampling_table_seed: int = 0,
        sampling_table_size: int = 1 << 16,
    ) -> None:
        if ngram_length < 2:
            raise ValueError("ngram_length must be at least two")
        self.language_model = language_model
        self.ngram_length = int(ngram_length)
        self.context_history_size = int(context_history_size)
        self.sampling_table_seed = int(sampling_table_seed)
        self.sampling_table_size = int(sampling_table_size)

    def _configuration(self, keys: Sequence[int]):
        try:
            from transformers import SynthIDTextWatermarkingConfig
        except ImportError as exc:
            raise RuntimeError(
                "TransformersSynthIDBackend requires transformers>=4.46"
            ) from exc
        return SynthIDTextWatermarkingConfig(
            ngram_len=self.ngram_length,
            keys=list(keys),
            context_history_size=self.context_history_size,
            sampling_table_seed=self.sampling_table_seed,
            sampling_table_size=self.sampling_table_size,
        )

    def generate(
        self,
        prompt: str,
        keys: Sequence[int] | None,
        options: GenerationOptions,
    ) -> str:
        config = None if keys is None else self._configuration(keys)
        return self.language_model.generate(
            prompt, options, watermarking_config=config
        )

    def score(self, text: str, keys: Sequence[int]) -> float:
        import torch

        token_ids = self.language_model.encode(text, add_special_tokens=False)
        if len(token_ids) < self.ngram_length:
            return 0.5
        config = self._configuration(keys)
        processor = config.construct_processor(
            self.language_model.vocab_size, self.language_model.device
        )
        inputs = torch.tensor(
            [token_ids], dtype=torch.long, device=self.language_model.device
        )
        g_values = processor.compute_g_values(inputs).float()
        mask = processor.compute_context_repetition_mask(inputs).bool()
        eos_token_id = self.language_model.eos_token_id
        if eos_token_id is not None:
            eos_mask = processor.compute_eos_token_mask(inputs, eos_token_id)[
                :, self.ngram_length - 1 :
            ].bool()
            mask = mask & eos_mask
        denominator = int(mask.sum().item()) * int(g_values.shape[-1])
        if denominator == 0:
            return 0.5
        numerator = (g_values * mask.unsqueeze(-1)).sum()
        return float((numerator / denominator).item())

