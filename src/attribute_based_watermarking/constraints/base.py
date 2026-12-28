"""Constrained PRF component contract."""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Sequence
from typing import Generic, TypeVar

from attribute_based_watermarking.configuration import Configurable

MasterKeyT = TypeVar("MasterKeyT")
ConstrainedKeyT = TypeVar("ConstrainedKeyT")


class ConstrainedPRF(Configurable, Generic[MasterKeyT, ConstrainedKeyT]):
    @property
    @abstractmethod
    def modulus(self) -> int:
        pass

    @abstractmethod
    def keygen(self, dimension: int) -> MasterKeyT:
        pass

    @abstractmethod
    def constrain(
        self, master_key: MasterKeyT, constraint: Sequence[int]
    ) -> ConstrainedKeyT:
        pass

    @abstractmethod
    def evaluate(self, master_key: MasterKeyT, attributes: Sequence[int]) -> bytes:
        pass

    @abstractmethod
    def constrained_evaluate(
        self, constrained_key: ConstrainedKeyT, attributes: Sequence[int]
    ) -> bytes:
        pass
