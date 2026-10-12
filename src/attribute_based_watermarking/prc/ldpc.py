"""Adapter for the ported native Christ-Gunn LDPC PRC."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from attribute_based_watermarking.prc.base import PseudorandomCode


class NativeLdpcPRC(PseudorandomCode):
    def __init__(self, code_length: int = 300) -> None:
        if code_length < 1:
            raise ValueError("code_length must be positive")
        self._code_length = int(code_length)

    @property
    def code_length(self) -> int:
        return self._code_length

    def _native(self):
        try:
            import prc_native
        except ImportError as exc:
            raise RuntimeError(
                "NativeLdpcPRC requires the 'prc' optional dependency and a Rust build"
            ) from exc
        prc_native.set_code_length(self.code_length)
        return prc_native

    def keygen(self, seed: bytes) -> Any:
        if len(seed) != 32:
            raise ValueError("native LDPC seed must be exactly 32 bytes")
        return self._native().key_gen_from_seed(seed)

    def encode(self, key: Any) -> tuple[int, ...]:
        return tuple(int(bit) for bit in self._native().encode(key))

    def detect(self, key: Any, word: Sequence[int]) -> bool:
        if len(word) != self.code_length:
            raise ValueError(
                f"expected {self.code_length} bits, received {len(word)}"
            )
        return bool(self._native().detect(key, [bool(bit) for bit in word]))

