"""Compact prompt-free balanced-partition LM bit channel."""

from __future__ import annotations

import hashlib
import random
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from attribute_based_watermarking.types import GenerationOptions
from attribute_based_watermarking.configuration import component_spec
from attribute_based_watermarking.metadata import get_metadata
from attribute_based_watermarking.models.base import TokenLanguageModel
from attribute_based_watermarking.prc.base import BitChannel
from attribute_based_watermarking.prc.retokenization import (
    ExactPrefixRetokenizationDefense,
    NoStablePayloadTokenError,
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


@dataclass
class _EmbeddingRow:
    tokens: list[int] = field(default_factory=list)
    published_ids: list[int] = field(default_factory=list)
    prefix_text: str | None = None
    pieces: list[str] = field(default_factory=list)
    rejected: dict[int, set[int]] = field(default_factory=dict)
    backtracks: int = 0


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
            "max_backtracks": self.max_backtracks,
            **({"start_token_id": self.start_token_id} if self.start_token_id is not None else {}),
        }

    def __init__(
        self,
        language_model: TokenLanguageModel,
        *,
        partition_options: GenerationOptions = GenerationOptions(max_new_tokens=1),
        retokenization: RetokenizationDefense | None = None,
        start_token_id: int | None = None,
        max_backtracks: int = 256,
    ) -> None:
        if start_token_id is not None and start_token_id < 0:
            raise ValueError("start_token_id must be non-negative")
        if max_backtracks < 0:
            raise ValueError("max_backtracks must be non-negative")
        self.max_backtracks = max_backtracks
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
        rows = [_EmbeddingRow() for _ in prompts]
        target = burn_in_tokens + len(bits[0])
        sampling, partitions = lm.token_batch(), lm.token_batch()
        start_token_id = self._partition_start_token_id()

        def rewind(index, reason):
            row = rows[index]
            previous = len(row.tokens)
            if not row.tokens or row.backtracks >= self.max_backtracks:
                raise NoStablePayloadTokenError(
                    f"row {index} exhausted backtracking at token {previous} "
                    f"after {row.backtracks} rewinds ({reason})")
            removed = row.tokens.pop()
            position = len(row.tokens)
            row.rejected = {p: tokens for p, tokens in row.rejected.items() if p <= position}
            row.rejected.setdefault(position, set()).add(removed)
            if position < burn_in_tokens:
                row.prefix_text = None
                row.published_ids.clear()
                row.pieces.clear()
            else:
                del row.published_ids[position:]
                del row.pieces[position - burn_in_tokens:]
            row.backtracks += 1
            with get_metadata().scope(batch_index=index):
                get_metadata().emit("prc", "backtrack", {
                    "from_position": previous, "to_position": position,
                    "backtracks": row.backtracks, "reason": reason})

        while any(len(row.tokens) < target or row.prefix_text is None for row in rows):
            for index, row in enumerate(rows):
                if len(row.tokens) == burn_in_tokens and row.prefix_text is None:
                    try:
                        with get_metadata().scope(batch_index=index):
                            prefix = self.retokenization.stabilize_prefix(lm, row.tokens, burn_in_tokens)
                    except ValueError:
                        rewind(index, "unstable_burn_in")
                    else:
                        row.published_ids = list(prefix.token_ids)
                        row.prefix_text = prefix.text
            if all(len(row.tokens) == target and row.prefix_text is not None for row in rows):
                break
            sample_probabilities = sampling.probabilities(
                [prefix + row.tokens for prefix, row in zip(prompt_ids, rows, strict=True)], options)
            has_payload = any(burn_in_tokens <= len(row.tokens) < target and row.prefix_text is not None
                              for row in rows)
            partition_probabilities = (partitions.probabilities(
                [[start_token_id] + row.published_ids for row in rows], self.partition_options)
                if has_payload else None)
            for index, row in enumerate(rows):
                position = len(row.tokens)
                if position == target:
                    continue
                probs = sample_probabilities[index]
                rejected = row.rejected.get(position, set())
                if position < burn_in_tokens:
                    allowed = probs > 0
                    if rejected:
                        allowed[list(rejected)] = False
                    if not bool(allowed.any().item()):
                        rewind(index, "burn_in_support_exhausted")
                        continue
                    row.tokens.append(lm.sample_token(probs, allowed))
                    continue
                step = position - burn_in_tokens
                mask_a = balanced_partition(partition_probabilities[index], step)
                try:
                    with get_metadata().scope(batch_index=index):
                        token_id, piece = self._embed_token(
                            bits[index][step], probs, mask_a,
                            row.prefix_text + "".join(row.pieces), row.published_ids,
                            rejected=rejected)
                except NoStablePayloadTokenError:
                    rewind(index, "payload_support_exhausted")
                    continue
                row.tokens.append(token_id)
                row.published_ids.append(token_id)
                row.pieces.append(piece)
        return [row.prefix_text + "".join(row.pieces) for row in rows]

    def _embed_token(
        self,
        bit: int,
        sample_probs: Tensor,
        mask_a: Tensor,
        published_text: str,
        published_ids: Sequence[int],
        *,
        rejected: Collection[int] = (),
    ) -> tuple[int, str]:
        _probability_mass(sample_probs)
        mass_a = float(sample_probs[mask_a].sum().item())
        q = min(mass_a, 1.0 - mass_a)
        if self._rng.random() < 2 * q:
            choose_a = int(bit) == 0
        else:
            choose_a = mass_a > 0.5
        allowed = mask_a if choose_a else ~mask_a
        if rejected:
            allowed = allowed.clone()
            allowed[list(rejected)] = False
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
