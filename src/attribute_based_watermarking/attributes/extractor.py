"""Vocabulary-driven attribute extraction with an injected classifier and CPRF."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from typing import Generic, TypeVar

from attribute_based_watermarking.types import AttributePolicy
from attribute_based_watermarking.attributes.base import Classifier
from attribute_based_watermarking.configuration import Configurable, component_spec
from attribute_based_watermarking.constraints.base import ConstrainedPRF
from attribute_based_watermarking.metadata import get_metadata

MasterKeyT = TypeVar("MasterKeyT")
DetectionKeyT = TypeVar("DetectionKeyT")

DEFAULT_VOCABULARY = ("medicine", "economics", "art", "software", "sports")
DEFAULT_SCORE_CUTOFF = 0.001
_TAIL_DOMAIN = b"attribute-based-watermarking/fixed-tail\x00"


class AttributeExtractor(Configurable, Generic[MasterKeyT, DetectionKeyT]):
    """Classify against an explicit vocabulary and evaluate the attribute CPRF.

    Encodes a binary label prefix plus a deterministic nonzero tail.

    Active labels are encoded as zero so a constraint with ones at required
    label positions evaluates to zero exactly when all required labels are active.
    """

    @property
    def configuration(self) -> dict[str, object]:
        return {
            "vocabulary": list(self.vocabulary),
            "classifier": component_spec(self.classifier),
            "constrained_prf": component_spec(self.constrained_prf),
            "cutoff": self.cutoff,
            "tail_size": self.tail_size,
        }

    def __init__(
        self,
        vocabulary: Sequence[str],
        classifier: Classifier,
        constrained_prf: ConstrainedPRF[MasterKeyT, DetectionKeyT],
        *,
        cutoff: float = DEFAULT_SCORE_CUTOFF,
        tail_size: int = 32,
    ) -> None:
        self._vocabulary = tuple(vocabulary)
        normalized = tuple(label.strip().casefold() for label in self._vocabulary)
        if not normalized or any(not label for label in normalized):
            raise ValueError("vocabulary must contain nonempty attribute labels")
        if len(set(normalized)) != len(normalized):
            raise ValueError("vocabulary labels must be distinct ignoring case and whitespace")
        self.classifier = classifier
        self.constrained_prf = constrained_prf
        if tail_size < 1:
            raise ValueError("tail_size must be positive")
        if not math.isfinite(cutoff):
            raise ValueError("classifier cutoff must be finite")
        self.cutoff = float(cutoff)
        self.tail_size = int(tail_size)

    @property
    def vocabulary(self) -> tuple[str, ...]:
        """Ordered attribute labels defining this extractor's encoding."""
        return self._vocabulary

    def keygen(self) -> MasterKeyT:
        return self.constrained_prf.keygen(self.dimension)

    def issue(self, master_key: MasterKeyT, policy: AttributePolicy) -> DetectionKeyT:
        constraint = self.constraint(policy, self.constrained_prf.modulus)
        return self.constrained_prf.constrain(master_key, constraint)

    def extract(self, master_key: MasterKeyT, text: str) -> bytes:
        with get_metadata().scope(attribute_role="generation"):
            attributes = self.encode(text)
            return self.constrained_prf.evaluate(master_key, attributes)

    def constrained_extract(
        self, detection_key: DetectionKeyT, text: str
    ) -> bytes:
        with get_metadata().scope(attribute_role="detection"):
            attributes = self.encode(text)
            return self.constrained_prf.constrained_evaluate(detection_key, attributes)

    @property
    def dimension(self) -> int:
        return len(self.vocabulary) + self.tail_size

    def _tail(self, modulus: int) -> tuple[int, ...]:
        width = max(1, (modulus.bit_length() + 7) // 8)
        raw = hashlib.shake_256(_TAIL_DOMAIN).digest(width * self.tail_size)
        values = []
        for index in range(self.tail_size):
            chunk = raw[index * width : (index + 1) * width]
            values.append(int.from_bytes(chunk, "big") % modulus)
        if not any(values):
            raise ValueError("attribute tail must contain a nonzero field element")
        return tuple(values)

    def encode(self, text: str) -> tuple[int, ...]:
        scores = self.classifier.score(text, self.vocabulary)
        prefix = []
        for label in self.vocabulary:
            if label not in scores:
                raise ValueError(f"classifier did not score {label!r}")
            score = float(scores[label])
            if not math.isfinite(score):
                raise ValueError(f"classifier returned a non-finite score for {label!r}")
            prefix.append(0 if score >= self.cutoff else 1)
        attributes = tuple(prefix) + self._tail(self.constrained_prf.modulus)
        get_metadata().emit("attributes", "encoded", {
            "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "vocabulary": list(self.vocabulary),
            "scores": {label: float(scores[label]) for label in self.vocabulary},
            "attributes": attributes,
            "labels": self.active_labels(attributes, self.constrained_prf.modulus),
            "modulus": self.constrained_prf.modulus,
        })
        return attributes

    def constraint(self, policy: AttributePolicy, modulus: int) -> tuple[int, ...]:
        del modulus
        indices = {
            label.strip().casefold(): index
            for index, label in enumerate(self.vocabulary)
        }
        vector = [0] * self.dimension
        for required in policy.required:
            normalized = required.strip().casefold()
            if normalized not in indices:
                raise ValueError(f"unknown required attribute: {required!r}")
            vector[indices[normalized]] = 1
        return tuple(vector)

    def active_labels(self, attributes: Sequence[int], modulus: int) -> tuple[str, ...]:
        if len(attributes) != self.dimension:
            raise ValueError(f"expected {self.dimension} attributes, got {len(attributes)}")
        return tuple(
            label
            for index, label in enumerate(self.vocabulary)
            if int(attributes[index]) % modulus == 0
        )
