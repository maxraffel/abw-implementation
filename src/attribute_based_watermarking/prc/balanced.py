"""Compact prompt-free balanced-partition LM bit channel."""

from __future__ import annotations

import hashlib
import random
from collections.abc import Sequence
from typing import TYPE_CHECKING

from attribute_based_watermarking.types import GenerationOptions
from attribute_based_watermarking.configuration import component_spec
from attribute_based_watermarking.models.base import TokenLanguageModel
from attribute_based_watermarking.prc.base import BitChannel
from attribute_based_watermarking.prc.retokenization import (
    ExactPrefixRetokenizationDefense,
    RetokenizationDefense,
)

if TYPE_CHECKING:
    from torch import Tensor


def _orientation_flip(step: int) -> bool:
    digest = hashlib.sha256(f"balanced-partition:{step}".encode()).digest()
    return bool(digest[0] & 1)


def _probability_mass(probabilities: Tensor) -> Tensor:
    import torch

    total = probabilities.sum()
    if not (torch.isfinite(total) & (total > 0) & (probabilities >= 0).all()):
        raise ValueError("probabilities must be non-negative with finite positive mass")
    return total


def balanced_partition(probabilities: Tensor, step: int) -> Tensor:
    """Greedily split positive-probability tokens into near-equal masses."""

    import torch

    probs = probabilities.detach().float()
    probs = probs / _probability_mass(probs)
    mask = [index % 2 == 0 for index in range(probs.numel())]
    positive = torch.nonzero(probs > 0, as_tuple=False).squeeze(1)
    order = torch.argsort(-probs[positive], stable=True)
    mass_a = 0.0
    mass_b = 0.0
    # Bulk copies avoid synchronizing the GPU for each token.
    host_probabilities = probs.tolist()
    for token_id in positive[order].tolist():
        probability = host_probabilities[token_id]
        if mass_a <= mass_b:
            mask[token_id] = True
            mass_a += probability
        else:
            mask[token_id] = False
            mass_b += probability
    result = torch.tensor(mask, dtype=torch.bool, device=probs.device)
    return ~result if _orientation_flip(step) else result


class BalancedPartitionChannel(BitChannel):
    """Embed bits in balanced token partitions that can be recovered without the prompt."""

    @property
    def configuration(self) -> dict[str, object]:
        return {
            "language_model": component_spec(self.language_model),
            "partition_options": {
                "temperature": self.partition_options.temperature,
                "top_k": self.partition_options.top_k,
                "top_p": self.partition_options.top_p,
            },
            "retokenization": component_spec(self.retokenization),
            **({"start_token_id": self.start_token_id} if self.start_token_id is not None else {}),
        }

    def __init__(
        self,
        language_model: TokenLanguageModel,
        *,
        partition_options: GenerationOptions = GenerationOptions(max_new_tokens=1),
        retokenization: RetokenizationDefense | None = None,
        start_token_id: int | None = None,
    ) -> None:
        if start_token_id is not None and start_token_id < 0:
            raise ValueError("start_token_id must be non-negative")
        self.language_model = language_model
        self.start_token_id = start_token_id
        # Recovery reconstructs the partition using these fixed sampling settings.
        self.partition_options = partition_options
        self.retokenization = (
            ExactPrefixRetokenizationDefense()
            if retokenization is None
            else retokenization
        )
        self._rng = random.SystemRandom()

    def _partition_start_token_id(self) -> int:
        if self.start_token_id is not None:
            return self.start_token_id
        return self.language_model.bos_token_id

    def generate_reference(self, prompt: str, options: GenerationOptions) -> str:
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
        start_token_id = self._partition_start_token_id()
        sampling_ids: list[int] = []

        for _ in range(burn_in_tokens):
            probs = self.language_model.next_token_probabilities(
                prompt_ids + sampling_ids, options
            )
            sampling_ids.append(self.language_model.sample_token(probs))

        stabilized = self.retokenization.stabilize_prefix(
            self.language_model, sampling_ids, burn_in_tokens
        )
        published_ids = list(stabilized.token_ids)
        published_text = stabilized.text

        for step, bit in enumerate(bits):
            sampling_context = prompt_ids + sampling_ids
            sample_probs = self.language_model.next_token_probabilities(
                sampling_context, options
            )
            _probability_mass(sample_probs)
            partition_context = [start_token_id] + published_ids
            partition_probs = self.language_model.next_token_probabilities(
                partition_context, self.partition_options
            )
            mask_a = balanced_partition(partition_probs, step)
            token_id, token_text = self._embed_token(
                bit, sample_probs, mask_a, published_text, published_ids,
            )
            sampling_ids.append(token_id)
            published_ids.append(token_id)
            published_text += token_text

        return published_text

    def _embed_token(
        self,
        bit: int,
        sample_probs: Tensor,
        mask_a: Tensor,
        published_text: str,
        published_ids: Sequence[int],
    ) -> tuple[int, str]:
        mass_a = float(sample_probs[mask_a].sum().item())
        q = min(mass_a, 1.0 - mass_a)
        if self._rng.random() < 2 * q:
            choose_a = int(bit) == 0
        else:
            choose_a = mass_a > 0.5
        allowed = mask_a if choose_a else ~mask_a
        return self.retokenization.select_payload_token(
            self.language_model, sample_probs, allowed, published_text, published_ids
        )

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
        start_token_id = self._partition_start_token_id()
        for step in range(bit_count):
            position = burn_in_tokens + step
            context = [start_token_id] + ids[:position]
            probs = self.language_model.next_token_probabilities(
                context, self.partition_options
            )
            mask_a = balanced_partition(probs, step)
            token_id = ids[position]
            recovered.append(0 if bool(mask_a[token_id].item()) else 1)
        return tuple(recovered)
