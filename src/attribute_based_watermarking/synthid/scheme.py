"""Option A: derive SynthID keys through an attribute-constrained PRF."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, TypeVar

from attribute_based_watermarking.api import (
    AttributeBasedWatermarkScheme,
    AttributePolicy,
    DetectionResult,
    GeneratedText,
    GenerationOptions,
)
from attribute_based_watermarking.attributes.base import AttributeExtractor
from attribute_based_watermarking.constraints.base import ConstrainedPRF
from attribute_based_watermarking.kdf import derive_distinct_ints
from attribute_based_watermarking.synthid.base import SynthIDBackend


MasterKeyT = TypeVar("MasterKeyT")
DetectionKeyT = TypeVar("DetectionKeyT")


@dataclass(frozen=True)
class SynthIDWatermarkConfig:
    depth: int = 30
    detection_threshold: float = 0.55

    def __post_init__(self) -> None:
        if self.depth < 1:
            raise ValueError("depth must be positive")
        if not 0 <= self.detection_threshold <= 1:
            raise ValueError("detection_threshold must be in [0, 1]")


class SynthIDAttributeWatermarkScheme(
    AttributeBasedWatermarkScheme[MasterKeyT, DetectionKeyT],
    Generic[MasterKeyT, DetectionKeyT],
):
    def __init__(
        self,
        *,
        attributes: AttributeExtractor,
        constrained_prf: ConstrainedPRF[MasterKeyT, DetectionKeyT],
        backend: SynthIDBackend,
        config: SynthIDWatermarkConfig = SynthIDWatermarkConfig(),
    ) -> None:
        self.attributes = attributes
        self.constrained_prf = constrained_prf
        self.backend = backend
        self.config = config

    def keygen(self) -> MasterKeyT:
        return self.constrained_prf.keygen(self.attributes.dimension)

    def issue(
        self, master_key: MasterKeyT, policy: AttributePolicy
    ) -> DetectionKeyT:
        constraint = self.attributes.constraint(policy, self.constrained_prf.modulus)
        return self.constrained_prf.constrain(master_key, constraint)

    def _keys(self, cprf_output: bytes) -> tuple[int, ...]:
        return derive_distinct_ints(
            cprf_output,
            b"synthid/depth-keys/v1",
            self.config.depth,
        )

    def generate(
        self,
        master_key: MasterKeyT,
        prompt: str,
        *,
        options: GenerationOptions = GenerationOptions(),
    ) -> GeneratedText:
        baseline = self.backend.generate(prompt, None, options)
        attribute_vector = self.attributes.extract(
            baseline, self.constrained_prf.modulus
        )
        cprf_output = self.constrained_prf.evaluate(master_key, attribute_vector)
        text = self.backend.generate(prompt, self._keys(cprf_output), options)
        return GeneratedText(text=text, attributes=attribute_vector)

    def detect(self, detection_key: DetectionKeyT, text: str) -> DetectionResult:
        attribute_vector = self.attributes.extract(
            text, self.constrained_prf.modulus
        )
        cprf_output = self.constrained_prf.constrained_evaluate(
            detection_key, attribute_vector
        )
        score = self.backend.score(text, self._keys(cprf_output))
        return DetectionResult(
            detected=score >= self.config.detection_threshold,
            attributes=attribute_vector,
            score=score,
        )

