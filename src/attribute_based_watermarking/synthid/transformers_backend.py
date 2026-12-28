"""SynthID generation with a portable integer mean detector."""

from __future__ import annotations

from collections.abc import Sequence
import hashlib
from importlib.metadata import PackageNotFoundError, version

from attribute_based_watermarking.types import GenerationOptions
from attribute_based_watermarking.models.huggingface import HuggingFaceLanguageModel
from attribute_based_watermarking.synthid.base import SynthIDBackend
from attribute_based_watermarking.synthid.scoring import hash_values, mean_score, sampling_table


class _PerRowSynthIDProcessor:
    """Dispatch watermark work per row while the LM forward pass stays batched."""

    def __init__(self, processors):
        self.processors = processors

    def __call__(self, input_ids, scores):
        import torch

        if scores.shape[0] != len(self.processors):
            raise ValueError("watermark processor count must match generation batch size")
        return torch.cat([
            scores[index:index + 1] if processor is None else processor(
                input_ids[index:index + 1], scores[index:index + 1]
            )
            for index, processor in enumerate(self.processors)
        ], dim=0)


class TransformersSynthIDBackend(SynthIDBackend):
    @property
    def configuration(self) -> dict[str, object]:
        return {
            "tokenizer": {
                "model_id": self.language_model.model_id,
                "revision": self.language_model.revision,
                "libraries": self._tokenizer_libraries(),
            },
            "table_sha256": hashlib.sha256(self._table()).hexdigest(),
            "ngram_length": self.ngram_length,
            "context_history_size": self.context_history_size,
            "sampling_table_seed": self.sampling_table_seed,
            "sampling_table_size": self.sampling_table_size,
        }

    def __init__(
        self,
        language_model: HuggingFaceLanguageModel,
        *,
        ngram_length: int = 5,
        context_history_size: int = 1024,
        sampling_table_seed: int = 0,
        sampling_table_size: int = 1 << 16,
    ) -> None:
        if ngram_length < 2:
            raise ValueError("ngram_length must be at least two")
        if context_history_size < 0:
            raise ValueError("context_history_size must be non-negative")
        self.language_model = language_model
        self.ngram_length = int(ngram_length)
        self.context_history_size = int(context_history_size)
        self.sampling_table_seed = int(sampling_table_seed)
        self.sampling_table_size = int(sampling_table_size)

    @staticmethod
    def _tokenizer_libraries():
        libraries = {}
        for name in ("transformers", "tokenizers"):
            try:
                libraries[name] = version(name)
            except PackageNotFoundError:
                libraries[name] = None
        return libraries

    def _table(self) -> bytes:
        return sampling_table(self.sampling_table_seed, self.sampling_table_size)

    def _configuration(self, keys: Sequence[int]):
        try:
            from transformers import SynthIDTextWatermarkingConfig
        except ImportError as exc:
            raise RuntimeError(
                "TransformersSynthIDBackend requires transformers>=4.46"
            ) from exc
        table = self._table()

        class StableConfiguration(SynthIDTextWatermarkingConfig):
            def construct_processor(self, vocab_size, device):
                import torch

                processor = super().construct_processor(vocab_size, device)
                processor.sampling_table = torch.tensor(list(table), dtype=torch.long, device=device)
                context = torch.tensor([[1] * (self.ngram_len - 1)], device=device)
                indices = torch.tensor([[2]], device=device)
                actual, _ = processor._compute_keys(context, indices)
                expected = [hash_values([1] * (self.ngram_len - 1) + [2, key]) for key in self.keys]
                expected = [value if value < 1 << 63 else value - (1 << 64) for value in expected]
                if actual.tolist() != [[expected]]:
                    raise RuntimeError("HF SynthID generation hash differs from the detector hash")
                return processor

        return StableConfiguration(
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
        return self.language_model.generate(prompt, options, watermarking_config=config)

    def score(self, text: str, keys: Sequence[int]) -> float:
        token_ids = self.language_model.encode(text, add_special_tokens=False)
        return mean_score(
            token_ids, keys, self._table(), ngram_length=self.ngram_length,
            context_history_size=self.context_history_size,
            eos_token_id=self.language_model.eos_token_id,
        )

    def generate_batch(
        self,
        prompts: Sequence[str],
        keys: Sequence[Sequence[int] | None],
        options: GenerationOptions,
    ) -> list[str]:
        if len(prompts) != len(keys):
            raise ValueError("each prompt must have a corresponding key list")
        if not prompts:
            return []
        if all(row_keys is None for row_keys in keys):
            return self.language_model.generate_batch(prompts, options)

        first_keys = next(row_keys for row_keys in keys if row_keys is not None)
        base_config = self._configuration(first_keys)
        stable_config_type = type(base_config)

        class PerRowConfiguration(stable_config_type):
            def construct_processor(self, vocab_size, device):
                settings = self.to_dict()
                row_keys = settings.pop("row_keys")
                processors = [
                    None if key is None else stable_config_type(
                        **{**settings, "keys": key}
                    ).construct_processor(vocab_size, device)
                    for key in row_keys
                ]
                return _PerRowSynthIDProcessor(processors)

        # Transformers applies watermarking_config after temperature, top-k, and top-p.
        config = PerRowConfiguration(**base_config.to_dict())
        config.row_keys = [None if key is None else list(key) for key in keys]
        return self.language_model.generate_batch(prompts, options, watermarking_config=config)
