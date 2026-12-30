"""Model capabilities used by backend-independent watermark components."""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Sequence
from typing import TYPE_CHECKING

from attribute_based_watermarking.types import GenerationOptions
from attribute_based_watermarking.configuration import Configurable

if TYPE_CHECKING:
    from torch import Tensor


class TokenCodec(Configurable):
    """Encode published text and decode token sequences."""

    @abstractmethod
    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        pass

    @abstractmethod
    def decode(self, token_ids: Sequence[int]) -> str:
        pass


class TextGenerator(Configurable):
    """Generate plain text without exposing a framework-specific model."""

    @abstractmethod
    def generate(self, prompt: str, options: GenerationOptions) -> str:
        pass

    def generate_batch(
        self, prompts: Sequence[str], options: GenerationOptions
    ) -> list[str]:
        """Generate in input order using the adapter's scalar method."""
        return [self.generate(prompt, options) for prompt in prompts]


class TokenLanguageModel(TokenCodec, TextGenerator):
    """Token-level generation required by the balanced channel.

    Distributions are one-dimensional Torch tensors indexed by token ID.
    Sampling and masks use the same device and vocabulary as the distribution.
    Token batches keep prediction state separate for each concurrent stream.
    No tokenizer object, model device, or Transformers configuration is exposed.
    """

    @property
    @abstractmethod
    def bos_token_id(self) -> int:
        pass

    @property
    def special_token_ids(self) -> tuple[int, ...]:
        """Non-text tokens to suppress during fixed-length text generation."""
        return ()

    @abstractmethod
    def next_token_probabilities(
        self, input_ids: Sequence[int], options: GenerationOptions, *, suppress_tokens: Sequence[int] = ()
    ) -> Tensor:
        pass

    @abstractmethod
    def sample_token(self, probabilities: Tensor, allowed: Tensor | None = None) -> int:
        pass

    def token_batch(self):
        """Create independent per-batch prediction state, without sharing key state."""
        return TokenBatch(self)


class TokenBatch:
    """Prediction session for adapters without an incremental batch implementation."""

    def __init__(self, language_model):
        self.language_model = language_model

    def probabilities(self, contexts: Sequence[Sequence[int]], options: GenerationOptions, *, suppress_tokens=()):
        kwargs = {"suppress_tokens": suppress_tokens} if suppress_tokens else {}
        return [self.language_model.next_token_probabilities(row, options, **kwargs) for row in contexts]
