"""Replaceable SynthID generation/scoring backend."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from attribute_based_watermarking.api import GenerationOptions


class SynthIDBackend(ABC):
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
        """Return the mean valid g-value for ``text`` under ``keys``."""

