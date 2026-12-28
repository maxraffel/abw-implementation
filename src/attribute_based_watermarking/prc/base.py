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
    def generate_reference(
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

