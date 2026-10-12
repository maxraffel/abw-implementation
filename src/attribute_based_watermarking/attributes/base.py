"""Replaceable attribute components."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence

from attribute_based_watermarking.api import AttributePolicy


class Classifier(ABC):
    """Score text against an ordered closed vocabulary."""

    @property
    @abstractmethod
    def vocabulary(self) -> Sequence[str]:
        pass

    @abstractmethod
    def score(self, text: str) -> Mapping[str, float]:
        pass


class AttributeExtractor(ABC):
    """Encode text and policies in a CPRF input space."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        pass

    @abstractmethod
    def extract(self, text: str, modulus: int) -> tuple[int, ...]:
        pass

    @abstractmethod
    def constraint(
        self, policy: AttributePolicy, modulus: int
    ) -> tuple[int, ...]:
        pass

    @abstractmethod
    def active_labels(
        self, attributes: Sequence[int], modulus: int
    ) -> tuple[str, ...]:
        pass

