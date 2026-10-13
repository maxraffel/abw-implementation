"""Replaceable defenses against tokenizer decode/encode drift."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass

from attribute_based_watermarking.models.base import LanguageModel


@dataclass(frozen=True)
class StabilizedPrefix:
    """Published text and the exact token sequence recovery will observe."""

    text: str
    token_ids: tuple[int, ...]


class NoStablePayloadTokenError(RuntimeError):
    """The current sampling support has no tokenization-stable candidate."""


class RetokenizationDefense(ABC):
    """Prepare channel text so tokenizer drift does not shift every bit."""

    @abstractmethod
    def stabilize_prefix(
        self,
        language_model: LanguageModel,
        raw_token_ids: Sequence[int],
        target_token_count: int,
    ) -> StabilizedPrefix:
        """Publish a prefix that retokenizes to exactly the target length."""

    @abstractmethod
    def select_payload_token(
        self,
        language_model: LanguageModel,
        probabilities: object,
        allowed: object,
        published_text: str,
        published_token_ids: Sequence[int],
    ) -> tuple[int, str]:
        """Select a permitted token that preserves the published token stream."""


class ExactPrefixRetokenizationDefense(RetokenizationDefense):
    """Exact-prefix stabilization plus token-stable payload sampling.

    The burn-in is cut and iterated to a decode/encode fixed point with exactly
    ``target_token_count`` tokens. Payload candidates are accepted only when
    appending their decoded text preserves the exact token sequence recovery
    will observe.
    """

    def __init__(
        self,
        *,
        stabilization_attempts: int = 16,
        payload_candidate_attempts: int = 256,
    ) -> None:
        if stabilization_attempts < 1:
            raise ValueError("stabilization_attempts must be positive")
        if payload_candidate_attempts < 1:
            raise ValueError("payload_candidate_attempts must be positive")
        self.stabilization_attempts = int(stabilization_attempts)
        self.payload_candidate_attempts = int(payload_candidate_attempts)

    @staticmethod
    def _encode(language_model: LanguageModel, text: str) -> list[int]:
        return language_model.encode(text, add_special_tokens=False)

    def stabilize_prefix(
        self,
        language_model: LanguageModel,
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

        # Find the longest character prefix at or below the requested length.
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
        while (
            len(prefix) < len(source_text)
            and len(self._encode(language_model, prefix)) < target_token_count
        ):
            prefix = source_text[: len(prefix) + 1]

        token_ids = self._encode(language_model, prefix)
        if len(token_ids) != target_token_count:
            prefix = language_model.decode(full_ids[:target_token_count])
            token_ids = self._encode(language_model, prefix)

        # Decode/encode can itself drift. Iterate toward an exact fixed point.
        for _ in range(self.stabilization_attempts):
            if len(token_ids) == target_token_count:
                roundtrip = language_model.decode(token_ids)
                roundtrip_ids = self._encode(language_model, roundtrip)
                if roundtrip_ids == token_ids:
                    return StabilizedPrefix(roundtrip, tuple(token_ids))
                if len(roundtrip_ids) == target_token_count:
                    prefix = roundtrip
                    token_ids = roundtrip_ids
                    continue

            if len(token_ids) > target_token_count:
                token_ids = token_ids[:target_token_count]
            else:
                needed = target_token_count - len(token_ids)
                token_ids = token_ids + full_ids[
                    len(token_ids) : len(token_ids) + needed
                ]
                if len(token_ids) < target_token_count:
                    raise ValueError(
                        f"cannot stabilize prefix to {target_token_count} tokens"
                    )
            prefix = language_model.decode(token_ids)
            token_ids = self._encode(language_model, prefix)

        final_ids = self._encode(language_model, prefix)
        if len(final_ids) != target_token_count:
            raise ValueError(
                "prefix stabilization failed: "
                f"retokenized length {len(final_ids)} != {target_token_count}"
            )
        return StabilizedPrefix(prefix, tuple(final_ids))

    def select_payload_token(
        self,
        language_model: LanguageModel,
        probabilities: object,
        allowed: object,
        published_text: str,
        published_token_ids: Sequence[int],
    ) -> tuple[int, str]:
        """Rejection-sample a token whose text preserves exact tokenization.

        Selection remains inside the watermark-selected partition. Candidates
        whose decoded text disappears, merges with the prefix, or expands into
        different token IDs are removed and resampled. This converts tokenizer
        drift into a local sampling restriction instead of a channel deletion.
        """

        import torch

        candidates = torch.where(
            allowed, probabilities, torch.zeros_like(probabilities)
        )
        expected_prefix = tuple(int(token_id) for token_id in published_token_ids)
        checked = 0
        while checked < self.payload_candidate_attempts:
            total = candidates.sum()
            if not torch.isfinite(total) or float(total.item()) <= 0:
                break
            token_id = language_model.sample_token(candidates)
            candidates[token_id] = 0
            checked += 1

            piece = language_model.decode([token_id])
            if not piece:
                continue
            resulting_ids = tuple(
                language_model.encode(
                    published_text + piece, add_special_tokens=False
                )
            )
            if resulting_ids == expected_prefix + (token_id,):
                return token_id, piece

        raise NoStablePayloadTokenError(
            "no tokenizer-stable token was available in the selected watermark "
            f"partition after checking {checked} candidates; increase top_k/top_p "
            "or use a different retokenization defense"
        )
