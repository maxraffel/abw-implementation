"""Random-oracle CPRF for inner-product-zero predicates."""

from __future__ import annotations

import hashlib
import secrets
from collections.abc import Sequence
from dataclasses import dataclass

from attribute_based_watermarking.constraints.base import ConstrainedPRF

DEFAULT_FIELD_MODULUS = (1 << 127) - 1
_HASH_DOMAIN = b"attribute-based-watermarking/ip-cprf\x00"


@dataclass(frozen=True)
class InnerProductMasterKey:
    modulus: int
    vector: tuple[int, ...]


@dataclass(frozen=True)
class InnerProductConstrainedKey:
    modulus: int
    vector: tuple[int, ...]


class InnerProductCPRF(
    ConstrainedPRF[InnerProductMasterKey, InnerProductConstrainedKey]
):
    """A direct, canonical-encoding implementation of the original CPRF.

    The construction is intended for research and inherits the source
    construction's single-constrained-key security model.
    """

    @property
    def configuration(self) -> dict[str, object]:
        return {"modulus": self.modulus}

    def __init__(self, modulus: int = DEFAULT_FIELD_MODULUS) -> None:
        if modulus <= 2 or modulus % 2 == 0:
            raise ValueError("modulus must be an odd field modulus greater than two")
        self._modulus = int(modulus)

    @property
    def modulus(self) -> int:
        return self._modulus

    def keygen(self, dimension: int) -> InnerProductMasterKey:
        if dimension < 1:
            raise ValueError("dimension must be positive")
        return InnerProductMasterKey(
            self.modulus,
            tuple(secrets.randbelow(self.modulus) for _ in range(dimension)),
        )

    def constrain(
        self,
        master_key: InnerProductMasterKey,
        constraint: Sequence[int],
    ) -> InnerProductConstrainedKey:
        self._check(master_key.modulus, master_key.vector, constraint)
        delta = secrets.randbelow(self.modulus - 1) + 1
        vector = tuple(
            (secret - delta * (int(value) % self.modulus)) % self.modulus
            for secret, value in zip(master_key.vector, constraint)
        )
        return InnerProductConstrainedKey(self.modulus, vector)

    def evaluate(
        self, master_key: InnerProductMasterKey, attributes: Sequence[int]
    ) -> bytes:
        return self._evaluate(master_key.modulus, master_key.vector, attributes)

    def constrained_evaluate(
        self,
        constrained_key: InnerProductConstrainedKey,
        attributes: Sequence[int],
    ) -> bytes:
        return self._evaluate(
            constrained_key.modulus, constrained_key.vector, attributes
        )

    def _check(
        self, key_modulus: int, key_vector: Sequence[int], values: Sequence[int]
    ) -> None:
        if key_modulus != self.modulus:
            raise ValueError("key modulus does not match this CPRF")
        if len(key_vector) != len(values):
            raise ValueError(
                f"dimension mismatch: key has {len(key_vector)}, input has {len(values)}"
            )

    def _evaluate(
        self, modulus: int, key_vector: Sequence[int], attributes: Sequence[int]
    ) -> bytes:
        self._check(modulus, key_vector, attributes)
        normalized = tuple(int(value) % modulus for value in attributes)
        inner_product = sum(
            key * value for key, value in zip(key_vector, normalized)
        ) % modulus
        width = (modulus.bit_length() + 7) // 8
        encoded = bytearray(_HASH_DOMAIN)
        encoded.extend(modulus.to_bytes(width, "big"))
        encoded.extend(len(normalized).to_bytes(4, "big"))
        encoded.extend(inner_product.to_bytes(width, "big"))
        for value in normalized:
            encoded.extend(value.to_bytes(width, "big"))
        return hashlib.sha256(encoded).digest()

