"""Device-independent SynthID sampling table and integer mean detector."""

from __future__ import annotations

import hashlib
from functools import lru_cache
from collections import Counter, deque
from collections.abc import Sequence

_MULTIPLIER = 6364136223846793005
_MASK = (1 << 64) - 1
_DOMAIN = b"attribute-based-watermarking/synthid/table/shake256\x00"


@lru_cache(maxsize=8)
def sampling_table(seed: int, size: int) -> bytes:
    if not 0 <= seed < 1 << 64:
        raise ValueError("sampling_table_seed must be an unsigned 64-bit integer")
    if not 1 <= size <= 1 << 24:
        raise ValueError("sampling_table_size must be between 1 and 2**24")
    encoded = _DOMAIN + seed.to_bytes(8, "big") + size.to_bytes(8, "big")
    return bytes(value & 1 for value in hashlib.shake_256(encoded).digest(size))


def hash_values(values: Sequence[int], initial: int = 1) -> int:
    value = initial
    for item in values:
        value = ((value + int(item)) * _MULTIPLIER + 1) & _MASK
    return value


def table_index(value: int, size: int) -> int:
    # HF uses signed int64 remainder, including for non-power-of-two tables.
    signed = value if value < 1 << 63 else value - (1 << 64)
    return signed % size


def mean_score(
    token_ids: Sequence[int],
    keys: Sequence[int],
    table: bytes,
    *,
    ngram_length: int,
    context_history_size: int,
    eos_token_id: int | None,
    summary: dict | None = None,
) -> float:
    if len(token_ids) < ngram_length:
        raise ValueError(
            f"text has {len(token_ids)} tokens; need at least {ngram_length} for SynthID detection"
        )
    if not keys:
        raise ValueError("SynthID requires at least one key")
    history = deque([0] * context_history_size)
    counts = Counter(history)
    ones = trials = 0
    layer_sums = [0] * len(keys) if summary is not None else None
    # Exclude EOS and everything after it, even if EOS is in the initial prefix.
    end = (
        token_ids.index(eos_token_id)
        if eos_token_id is not None and eos_token_id in token_ids
        else len(token_ids)
    )
    for position in range(ngram_length - 1, end):
        context = token_ids[position - ngram_length + 1 : position]
        context_hash = hash_values(context)
        usable = not counts[context_hash]
        if usable:
            token_hash = hash_values([token_ids[position]], context_hash)
            for index, key in enumerate(keys):
                keyed_hash = hash_values([key], token_hash)
                value = table[table_index(keyed_hash, len(table))]
                ones += value
                trials += 1
                if layer_sums is not None:
                    layer_sums[index] += value
        if context_history_size:
            previous = history.pop()
            counts[previous] -= 1
            if not counts[previous]:
                del counts[previous]
            history.appendleft(context_hash)
            counts[context_hash] += 1
    if not trials:
        raise ValueError("text has no usable contexts for SynthID detection")
    if summary is not None:
        summary.update(layer_sums=layer_sums, usable_contexts=trials // len(keys))
    return ones / trials


def weighted_mean_score(layer_sums: Sequence[int], usable_contexts: int) -> float:
    """Reference linear 10-to-1 weights, computed from transient layer totals."""
    depth = len(layer_sums)
    if not depth or usable_contexts < 1:
        raise ValueError("SynthID requires usable scoring contexts and at least one layer")
    weights = [10 - 9 * index / (depth - 1) for index in range(depth)] if depth > 1 else [1]
    return sum(weight * total for weight, total in zip(weights, layer_sums)) / (
        usable_contexts * sum(weights)
    )
