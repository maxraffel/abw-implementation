"""Small domain-separated expansion helpers."""

from __future__ import annotations

import hashlib
import hmac


def derive_bytes(seed: bytes, domain: bytes, length: int) -> bytes:
    """HMAC-SHA256 counter-mode expansion for internal deterministic keys."""

    if length < 0:
        raise ValueError("length must be non-negative")
    output = bytearray()
    counter = 1
    previous = b""
    while len(output) < length:
        previous = hmac.new(
            seed,
            previous + domain + counter.to_bytes(4, "big"),
            hashlib.sha256,
        ).digest()
        output.extend(previous)
        counter += 1
    return bytes(output[:length])


def derive_distinct_ints(
    seed: bytes,
    domain: bytes,
    count: int,
    *,
    upper_bound: int = (1 << 31) - 1,
) -> tuple[int, ...]:
    """Derive deterministic, positive, distinct integers for SynthID depths."""

    if count < 1:
        raise ValueError("count must be positive")
    if upper_bound <= count:
        raise ValueError("upper_bound must exceed count")
    values: list[int] = []
    seen: set[int] = set()
    counter = 0
    while len(values) < count:
        block = hmac.new(
            seed,
            domain + counter.to_bytes(8, "big"),
            hashlib.sha256,
        ).digest()
        value = int.from_bytes(block[:8], "big") % upper_bound + 1
        if value not in seen:
            seen.add(value)
            values.append(value)
        counter += 1
    return tuple(values)

