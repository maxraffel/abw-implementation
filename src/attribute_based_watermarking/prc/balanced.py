"""Compact prompt-free balanced-partition LM bit channel."""

from __future__ import annotations

import hashlib
import random
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from attribute_based_watermarking.api import GenerationOptions
from attribute_based_watermarking.models.base import LanguageModel
from attribute_based_watermarking.prc.base import BitChannel
from attribute_based_watermarking.prc.retokenization import (
    ExactPrefixRetokenizationDefense,
    NoStablePayloadTokenError,
    RetokenizationDefense,
)


def _orientation_flip(step: int) -> bool:
    digest = hashlib.sha256(f"balanced-partition:{step}".encode()).digest()
    return bool(digest[0] & 1)


def balanced_partition(probabilities: Any, step: int) -> Any:
    """Greedily split positive-probability tokens into near-equal masses."""

    import torch

    probs = probabilities.detach().float()
    probs = probs / probs.sum()
    mask = torch.arange(probs.numel(), device=probs.device) % 2 == 0
    positive = torch.nonzero(probs > 0, as_tuple=False).squeeze(1)
    order = torch.argsort(-probs[positive], stable=True)
    mass_a = 0.0
    mass_b = 0.0
    for token_id in positive[order].tolist():
        probability = float(probs[token_id].item())
        if mass_a <= mass_b:
            mask[token_id] = True
            mass_a += probability
        else:
            mask[token_id] = False
            mass_b += probability
    return ~mask if _orientation_flip(step) else mask


class BalancedPartitionChannel(BitChannel):
    """Original channel idea with a small, intentionally unoptimized implementation."""

    def __init__(
        self,
        language_model: LanguageModel,
        *,
        partition_options: GenerationOptions = GenerationOptions(max_new_tokens=1),
        retokenization: RetokenizationDefense | None = None,
    ) -> None:
        self.language_model = language_model
        # Recovery does not receive generation-time sampling options through the
        # top-level scheme API. Keep the prompt-free partition distribution as a
        # scheme parameter while allowing the prompt-conditioned sampler to use
        # each request's options.
        self.partition_options = partition_options
        self.retokenization = (
            ExactPrefixRetokenizationDefense()
            if retokenization is None
            else retokenization
        )
        self._rng = random.SystemRandom()

    def generate_baseline(
        self, prompt: str, options: GenerationOptions
    ) -> str:
        return self.language_model.generate(prompt, options)

    def embed(
        self,
        prompt: str,
        bits: Sequence[int],
        *,
        burn_in_tokens: int,
        options: GenerationOptions,
    ) -> str:
        if burn_in_tokens < 0:
            raise ValueError("burn_in_tokens must be non-negative")
        prompt_ids = self.language_model.encode(prompt, add_special_tokens=True)
        sampling_ids: list[int] = []

        # Generate free tokens until their published text contains enough
        # retokenized tokens to build an exact recovery prefix. Tokenizers can
        # contract decoded token sequences, so a fixed raw-token count is not
        # sufficient here.
        max_raw_burn_in = max(burn_in_tokens * 4, burn_in_tokens + 64)
        while True:
            raw_text = self.language_model.decode(sampling_ids)
            retokenized = self.language_model.encode(
                raw_text, add_special_tokens=False
            )
            if len(retokenized) >= burn_in_tokens:
                break
            if len(sampling_ids) >= max_raw_burn_in:
                raise RuntimeError(
                    "burn-in retokenization stayed at "
                    f"{len(retokenized)} tokens after {len(sampling_ids)} raw "
                    f"tokens; need {burn_in_tokens}"
                )
            probs = self.language_model.next_token_probabilities(
                prompt_ids + sampling_ids, options
            )
            sampling_ids.append(self.language_model.sample_token(probs))

        stabilized = self.retokenization.stabilize_prefix(
            self.language_model, sampling_ids, burn_in_tokens
        )
        partition_ids = list(stabilized.token_ids)
        published_ids = list(stabilized.token_ids)
        published_text = stabilized.text

        for step, bit in enumerate(bits):
            sample_probs = self.language_model.next_token_probabilities(
                prompt_ids + sampling_ids, options
            )
            partition_context = [self.language_model.bos_token_id] + partition_ids
            partition_probs = self.language_model.next_token_probabilities(
                partition_context, self.partition_options
            )
            mask_a = balanced_partition(partition_probs, step)
            mass_a = float(sample_probs[mask_a].sum().item())
            mass_b = 1.0 - mass_a
            q = min(mass_a, mass_b)
            if self._rng.random() < 2 * q:
                choose_a = int(bit) == 0
            else:
                choose_a = mass_a > 0.5
            allowed = mask_a if choose_a else ~mask_a
            try:
                token_id, token_text = self.retokenization.select_payload_token(
                    self.language_model,
                    sample_probs,
                    allowed,
                    published_text,
                    published_ids,
                )
            except NoStablePayloadTokenError:
                # A narrow top-k/top-p support can leave the chosen partition
                # with only unstable tokenizer pieces. Preserve the watermark
                # partition, but broaden LM support for this token only.
                fallback_options = replace(options, top_k=0, top_p=1.0)
                fallback_probs = self.language_model.next_token_probabilities(
                    prompt_ids + sampling_ids, fallback_options
                )
                token_id, token_text = self.retokenization.select_payload_token(
                    self.language_model,
                    fallback_probs,
                    allowed,
                    published_text,
                    published_ids,
                )
            sampling_ids.append(token_id)
            partition_ids.append(token_id)
            published_ids.append(token_id)
            published_text += token_text

        return published_text

    def recover(
        self,
        text: str,
        *,
        burn_in_tokens: int,
        bit_count: int,
        options: GenerationOptions,
    ) -> tuple[int, ...]:
        del options
        ids = self.language_model.encode(text, add_special_tokens=False)
        if len(ids) < burn_in_tokens + bit_count:
            raise ValueError(
                f"text has {len(ids)} tokens; need {burn_in_tokens + bit_count}"
            )
        recovered: list[int] = []
        for step in range(bit_count):
            position = burn_in_tokens + step
            context = [self.language_model.bos_token_id] + ids[:position]
            probs = self.language_model.next_token_probabilities(
                context, self.partition_options
            )
            mask_a = balanced_partition(probs, step)
            token_id = ids[position]
            recovered.append(0 if bool(mask_a[token_id].item()) else 1)
        return tuple(recovered)

