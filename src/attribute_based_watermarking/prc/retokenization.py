"""Publish exact token-length prefixes after decode/encode drift."""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass

from attribute_based_watermarking.configuration import Configurable
from attribute_based_watermarking.models.base import TokenCodec


@dataclass(frozen=True)
class StabilizedPrefix:
    """Published text and the exact token sequence recovery will observe."""

    text: str
    token_ids: tuple[int, ...]


class RetokenizationDefense(Configurable):
    """Prepare fixed-length published text."""

    @abstractmethod
    def stabilize_prefix(
        self,
        language_model: TokenCodec,
        raw_token_ids: Sequence[int],
        target_token_count: int,
    ) -> StabilizedPrefix:
        """Publish a prefix that retokenizes to exactly the target length."""



class ExactPrefixRetokenizationDefense(RetokenizationDefense):
    """Select a fixed-length published prefix without generating new text."""

    @property
    def configuration(self) -> dict[str, object]:
        return {"mode": "exact_prefix"}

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
