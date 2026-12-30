"""Replaceable components of a PRC watermark."""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Sequence
from typing import Any

from attribute_based_watermarking.types import GenerationOptions
from attribute_based_watermarking.configuration import Configurable


class PseudorandomCode(Configurable):
    @property
    @abstractmethod
    def code_length(self) -> int:
        pass

    @abstractmethod
    def keygen(self, seed: bytes) -> Any:
        pass

    @abstractmethod
    def encode(self, key: Any) -> tuple[int, ...]:
        pass

    @abstractmethod
    def detect(self, key: Any, word: Sequence[int]) -> bool:
        pass


class BitChannel(Configurable):
    """Embed and recover an ordered noisy bit stream in generated text."""

    @abstractmethod
    def generate_baseline(
        self, prompt: str, options: GenerationOptions
    ) -> str:
        pass

    @abstractmethod
    def embed(
        self,
        prompt: str,
        bits: Sequence[int],
        *,
        burn_in_tokens: int,
        options: GenerationOptions,
    ) -> str:
        pass

    @abstractmethod
    def recover(
        self,
        text: str,
        *,
        burn_in_tokens: int,
        bit_count: int,
        options: GenerationOptions,
    ) -> tuple[int, ...]:
        pass


    def generate_baseline_batch(self, prompts, options):
        from attribute_based_watermarking.metadata import get_metadata
        texts = []
        for index, prompt in enumerate(prompts):
            with get_metadata().scope(batch_index=index):
                texts.append(self.generate_baseline(prompt, options))
        return texts

    def embed_batch(self, prompts, bits, *, burn_in_tokens, options):
        from attribute_based_watermarking.metadata import get_metadata
        texts = []
        for index, (prompt, word) in enumerate(zip(prompts, bits, strict=True)):
            with get_metadata().scope(batch_index=index):
                texts.append(self.embed(prompt, word, burn_in_tokens=burn_in_tokens, options=options))
        return texts

    def recover_batch(self, texts, *, burn_in_tokens, bit_count, options):
        from attribute_based_watermarking.metadata import get_metadata
        words = []
        for index, text in enumerate(texts):
            with get_metadata().scope(batch_index=index):
                words.append(self.recover(text, burn_in_tokens=burn_in_tokens, bit_count=bit_count, options=options))
        return words
