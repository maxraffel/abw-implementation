"""Compact prompt-free balanced-partition LM bit channel."""

from __future__ import annotations

import hashlib
import random
from collections.abc import Sequence
from typing import TYPE_CHECKING

from attribute_based_watermarking.types import GenerationOptions
from attribute_based_watermarking.configuration import component_spec
from attribute_based_watermarking.metadata import get_metadata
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

    RAW_MARGIN = 64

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
            "alignment": "retokenized_offset",
            "raw_token_margin": self.RAW_MARGIN,
            "suppress_non_text_tokens": True,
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
        raw_ids = [[] for _ in prompts]
        published_ids = [[] for _ in prompts]
        texts = ["" for _ in prompts]
        target = burn_in_tokens + len(bits[0])
        sampling, partitions = lm.token_batch(), lm.token_batch()
        start_token_id = self._partition_start_token_id()
        suppress = {"suppress_tokens": lm.special_token_ids} if lm.special_token_ids else {}
        for _ in range(target + self.RAW_MARGIN):
            active = [len(ids) < target for ids in published_ids]
            if not any(active):
                break
            sample_probabilities = sampling.probabilities(
                [prefix + tokens for prefix, tokens in zip(prompt_ids, raw_ids, strict=True)],
                options, **suppress)
            partition_probabilities = (partitions.probabilities(
                [[start_token_id] + ids for ids in published_ids], self.partition_options)
                if any(on and len(ids) >= burn_in_tokens for on, ids in zip(active, published_ids, strict=True))
                else None)
            for index, on in enumerate(active):
                if not on:
                    continue
                previous = published_ids[index]
                position = len(previous)
                probs = sample_probabilities[index]
                with get_metadata().scope(batch_index=index):
                    if position < burn_in_tokens:
                        token = lm.sample_token(probs)
                    else:
                        step = position - burn_in_tokens
                        mask = balanced_partition(partition_probabilities[index], step)
                        token = self._embed_token(bits[index][step], probs, mask)
                raw_ids[index].append(token)
                # Decode the complete raw sequence so split Unicode tokens can join.
                texts[index] = lm.decode(raw_ids[index])
                current = lm.encode(texts[index], add_special_tokens=False)
                if current != previous + [token]:
                    with get_metadata().scope(batch_index=index):
                        get_metadata().emit("prc", "realignment", {
                            "published_tokens_before": position,
                            "published_tokens_after": len(current),
                            "offset": len(current) - (position + 1),
                            "next_bit_index": min(len(bits[index]), max(0, len(current) - burn_in_tokens)),
                            "raw_tokens": len(raw_ids[index])})
                published_ids[index] = current
        if any(len(ids) < target for ids in published_ids):
            raise ValueError("PRC text did not reach its published token budget within the raw token margin")
        return [text if len(ids) == target else self.retokenization.stabilize_prefix(lm, raw, target).text
                for text, ids, raw in zip(texts, published_ids, raw_ids, strict=True)]

    def _embed_token(self, bit: int, sample_probs: Tensor, mask_a: Tensor) -> int:
        _probability_mass(sample_probs)
        mass_a = float(sample_probs[mask_a].sum().item())
        q = min(mass_a, 1.0 - mass_a)
        if self._rng.random() < 2 * q:
            choose_a = int(bit) == 0
        else:
            choose_a = mass_a > 0.5
        return self.language_model.sample_token(sample_probs, mask_a if choose_a else ~mask_a)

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
