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
    mask = torch.arange(probs.numel(), device=probs.device) % 2 == 0
    positive = torch.nonzero(probs > 0, as_tuple=False).squeeze(1)
    order = torch.argsort(-probs[positive], stable=True)
    mass_a = 0.0
    mass_b = 0.0
    # Bulk copies avoid synchronizing the GPU for each token.
    ordered = positive[order]
    assignments = []
    for probability in probs[ordered].tolist():
        if mass_a <= mass_b:
            assignments.append(True)
            mass_a += probability
        else:
            assignments.append(False)
            mass_b += probability
    mask[ordered] = torch.tensor(assignments, dtype=torch.bool, device=probs.device)
    return ~mask if _orientation_flip(step) else mask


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

    def generate_baseline(self, prompt: str, options: GenerationOptions) -> str:
        return self.language_model.generate(prompt, options)

    def generate_baseline_batch(self, prompts, options):
        return self.language_model.generate_batch(prompts, options)

    def embed(self, prompt, bits, *, burn_in_tokens, options):
        return self.embed_batch([prompt], [bits], burn_in_tokens=burn_in_tokens, options=options)[0]

    def embed_batch(self, prompts, bits, *, burn_in_tokens, options):
        if len(prompts) != len(bits):
            raise ValueError("each prompt must have a corresponding bit stream")
        if burn_in_tokens < 0:
            raise ValueError("burn_in_tokens must be non-negative")
        if not prompts:
            return []
        if len({len(word) for word in bits}) != 1:
            raise ValueError("batched bit streams must have equal lengths")
        lm = self.language_model
        prompt_ids = [lm.encode(prompt, add_special_tokens=True) for prompt in prompts]
        sampling_ids = [[] for _ in prompts]
        sampling = lm.token_batch()
        for _ in range(burn_in_tokens):
            probabilities = sampling.probabilities(
                [prefix + tokens for prefix, tokens in zip(prompt_ids, sampling_ids, strict=True)], options)
            for tokens, probs in zip(sampling_ids, probabilities, strict=True):
                tokens.append(lm.sample_token(probs))
        prefixes = [self.retokenization.stabilize_prefix(lm, tokens, burn_in_tokens) for tokens in sampling_ids]
        published_ids = [list(prefix.token_ids) for prefix in prefixes]
        published_texts = [prefix.text for prefix in prefixes]
        partitions = lm.token_batch()
        start_token_id = self._partition_start_token_id()
        for step in range(len(bits[0])):
            sample_probabilities = sampling.probabilities(
                [prefix + tokens for prefix, tokens in zip(prompt_ids, sampling_ids, strict=True)], options)
            partition_probabilities = partitions.probabilities(
                [[start_token_id] + tokens for tokens in published_ids], self.partition_options)
            for index, (sample_probs, partition_probs) in enumerate(
                zip(sample_probabilities, partition_probabilities, strict=True)
            ):
                _probability_mass(sample_probs)
                mask_a = balanced_partition(partition_probs, step)
                token_id, piece = self._embed_token(
                    bits[index][step], sample_probs, mask_a, published_texts[index], published_ids[index])
                sampling_ids[index].append(token_id)
                published_ids[index].append(token_id)
                published_texts[index] += piece
        return published_texts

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

    def recover(self, text, *, burn_in_tokens, bit_count, options):
        return self.recover_batch([text], burn_in_tokens=burn_in_tokens, bit_count=bit_count, options=options)[0]

    def recover_batch(self, texts, *, burn_in_tokens, bit_count, options):
        del options
        if burn_in_tokens < 0 or bit_count < 0:
            raise ValueError("burn-in and bit count must be non-negative")
        if not texts:
            return []
        lm = self.language_model
        rows = [lm.encode(text, add_special_tokens=False) for text in texts]
        for ids in rows:
            if len(ids) < burn_in_tokens + bit_count:
                raise ValueError(f"text has {len(ids)} tokens; need {burn_in_tokens + bit_count}")
        recovered = [[] for _ in rows]
        replay = lm.token_batch()
        start_token_id = self._partition_start_token_id()
        for step in range(bit_count):
            position = burn_in_tokens + step
            probabilities = replay.probabilities(
                [[start_token_id] + ids[:position] for ids in rows], self.partition_options)
            for ids, word, probs in zip(rows, recovered, probabilities, strict=True):
                mask_a = balanced_partition(probs, step)
                word.append(0 if bool(mask_a[ids[position]].item()) else 1)
        return [tuple(word) for word in recovered]
