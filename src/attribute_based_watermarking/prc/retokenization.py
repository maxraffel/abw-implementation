"""Replaceable defenses against tokenizer decode/encode drift."""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from attribute_based_watermarking.configuration import Configurable
from attribute_based_watermarking.models.base import TokenCodec, TokenLanguageModel

if TYPE_CHECKING:
    from torch import Tensor


@dataclass(frozen=True)
class StabilizedPrefix:
    """Published text and the exact token sequence recovery will observe."""

    text: str
    token_ids: tuple[int, ...]


class NoStablePayloadTokenError(RuntimeError):
    """The current sampling support has no tokenization-stable candidate."""


def stable_payload_piece(
    language_model: TokenCodec,
    token_id: int,
    published_text: str,
    published_ids: tuple[int, ...],
) -> str | None:
    piece = language_model.decode([token_id])
    if piece and tuple(
        language_model.encode(published_text + piece, add_special_tokens=False)
    ) == published_ids + (token_id,):
        return piece
    return None


class RetokenizationDefense(Configurable):
    """Prepare channel text so tokenizer drift does not shift every bit."""

    @abstractmethod
    def stabilize_prefix(
        self,
        language_model: TokenCodec,
        raw_token_ids: Sequence[int],
        target_token_count: int,
    ) -> StabilizedPrefix:
        """Publish a prefix that retokenizes to exactly the target length."""

    @abstractmethod
    def select_payload_token(
        self,
        language_model: TokenLanguageModel,
        probabilities: Tensor,
        allowed: Tensor,
        published_text: str,
        published_token_ids: Sequence[int],
    ) -> tuple[int, str]:
        """Select a permitted token that preserves the published token stream."""


class ExactPrefixRetokenizationDefense(RetokenizationDefense):
    """Exact-prefix stabilization plus token-stable payload sampling.

    The burn-in must yield exactly ``target_token_count`` stable tokens.
    Payload candidates must preserve the token sequence recovery will observe.
    """

    @property
    def configuration(self) -> dict[str, object]:
        return {
            "payload_candidate_attempts": self.payload_candidate_attempts,
        }

    def __init__(
        self,
        *,
        payload_candidate_attempts: int = 256,
    ) -> None:
        if payload_candidate_attempts < 1:
            raise ValueError("payload_candidate_attempts must be positive")
        self.payload_candidate_attempts = int(payload_candidate_attempts)

    @staticmethod
    def _encode(language_model: TokenCodec, text: str) -> list[int]:
        return language_model.encode(text, add_special_tokens=False)

    def stabilize_prefix(
        self,
        language_model: TokenCodec,
        raw_token_ids: Sequence[int],
        target_token_count: int,
    ) -> StabilizedPrefix:
        if target_token_count < 0:
            raise ValueError("target_token_count must be non-negative")
        if target_token_count == 0:
            return StabilizedPrefix("", ())

        source_text = language_model.decode(raw_token_ids)
        full_ids = self._encode(language_model, source_text)
        if len(full_ids) < target_token_count:
            raise ValueError(
                f"prefix retokenizes to {len(full_ids)} tokens; "
                f"need {target_token_count}"
            )

        low = 0
        high = len(source_text)
        best_length = 0
        while low <= high:
            midpoint = (low + high) // 2
            size = len(self._encode(language_model, source_text[:midpoint]))
            if size <= target_token_count:
                best_length = midpoint
                low = midpoint + 1
            else:
                high = midpoint - 1

        prefix = source_text[:best_length]
        token_ids = self._encode(language_model, prefix)
        if len(token_ids) != target_token_count:
            raise ValueError(f"no exact published prefix found for {target_token_count} tokens")

        decoded_prefix = language_model.decode(token_ids)
        if self._encode(language_model, decoded_prefix) != token_ids:
            raise ValueError("prefix round trip changed the published token IDs")
        if decoded_prefix != prefix:
            raise ValueError("prefix round trip changed the published text")
        return StabilizedPrefix(prefix, tuple(token_ids))

    def select_payload_token(
        self,
        language_model: TokenLanguageModel,
        probabilities: Tensor,
        allowed: Tensor,
        published_text: str,
        published_token_ids: Sequence[int],
    ) -> tuple[int, str]:
        import torch

        candidates = torch.where(
            allowed, probabilities, torch.zeros_like(probabilities)
        )
        if not (torch.isfinite(candidates) & (candidates >= 0)).all():
            raise ValueError("invalid probability mass in the selected watermark partition")
        expected_prefix = tuple(int(token_id) for token_id in published_token_ids)
        checked = 0
        while checked < self.payload_candidate_attempts:
            total = candidates.sum()
            if total == 0:
                break
            token_id = language_model.sample_token(candidates)
            candidates[token_id] = 0
            checked += 1

            piece = stable_payload_piece(language_model, token_id, published_text, expected_prefix)
            if piece is not None:
                return token_id, piece

        raise NoStablePayloadTokenError(
            "no tokenizer-stable token was available in the selected watermark "
            f"partition after checking {checked} candidates; increase top_k/top_p "
            "or use a different retokenization defense"
        )
