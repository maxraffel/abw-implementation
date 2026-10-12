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
    ) -> None:
        self.language_model = language_model
        # Recovery does not receive generation-time sampling options through the
        # top-level scheme API. Keep the prompt-free partition distribution as a
        # scheme parameter while allowing the prompt-conditioned sampler to use
        # each request's options.
        self.partition_options = partition_options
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
        generated: list[int] = []

        for _ in range(burn_in_tokens):
            probs = self.language_model.next_token_probabilities(
                prompt_ids + generated, options
            )
            generated.append(self.language_model.sample_token(probs))

        for step, bit in enumerate(bits):
            sample_probs = self.language_model.next_token_probabilities(
                prompt_ids + generated, options
            )
            partition_context = [self.language_model.bos_token_id] + generated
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
            generated.append(self.language_model.sample_token(sample_probs, allowed))

        text = self.language_model.decode(generated)
        roundtrip = self.language_model.encode(text, add_special_tokens=False)
        if roundtrip != generated:
            raise RuntimeError(
                "tokenizer decode/encode changed generated token ids; use a tokenizer "
                "with stable round-tripping or add a retokenization adapter"
            )
        return text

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

