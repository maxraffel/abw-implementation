"""Minimal language-model surface required by the included backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

from attribute_based_watermarking.api import GenerationOptions


class LanguageModel(ABC):
    @property
    @abstractmethod
    def device(self) -> Any:
        pass

    @property
    @abstractmethod
    def tokenizer(self) -> Any:
        pass

    @property
    @abstractmethod
    def vocab_size(self) -> int:
        pass

    @property
    @abstractmethod
    def bos_token_id(self) -> int:
        pass

    @property
    @abstractmethod
    def eos_token_id(self) -> int | None:
        pass

    @abstractmethod
    def generate(
        self,
        prompt: str,
        options: GenerationOptions,
        *,
        watermarking_config: Any | None = None,
    ) -> str:
        pass

    @abstractmethod
    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        pass

    @abstractmethod
    def decode(self, token_ids: Sequence[int]) -> str:
        pass

    @abstractmethod
    def next_token_probabilities(
        self, input_ids: Sequence[int], options: GenerationOptions
    ) -> Any:
        pass

    @abstractmethod
    def sample_token(self, probabilities: Any, allowed: Any | None = None) -> int:
        pass

