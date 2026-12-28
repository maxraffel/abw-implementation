"""Replaceable SynthID generation/scoring backend."""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Sequence

from attribute_based_watermarking.types import GenerationOptions
from attribute_based_watermarking.configuration import Configurable


class SynthIDBackend(Configurable):
    @abstractmethod
    def generate(
        self,
        prompt: str,
        keys: Sequence[int] | None,
        options: GenerationOptions,
    ) -> str:
        """Generate normally when keys is None, otherwise with SynthID."""

    @abstractmethod
    def score(self, text: str, keys: Sequence[int]) -> float:
        """Return the mean valid g-value; raise ValueError if no contexts can be scored."""

    def generate_batch(
        self,
        prompts: Sequence[str],
        keys: Sequence[Sequence[int] | None],
        options: GenerationOptions,
    ) -> list[str]:
        """Each prompt has its own keys (or None); preserve input order."""
        if len(prompts) != len(keys):
            raise ValueError("each prompt must have a corresponding key list")
        return [
            self.generate(prompt, row_keys, options)
            for prompt, row_keys in zip(prompts, keys)
        ]

    def score_batch(
        self, texts: Sequence[str], keys: Sequence[Sequence[int]]
    ) -> list[float]:
        """Score in input order; raises if any text cannot be scored."""
        if len(texts) != len(keys):
            raise ValueError("each text must have a corresponding key list")
        return [self.score(text, row_keys) for text, row_keys in zip(texts, keys)]
