"""Abstract PRC orchestration and its component-based concrete composition."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any, Generic, TypeVar

from attribute_based_watermarking.api import (
    AttributeBasedWatermarkScheme,
    AttributePolicy,
    DetectionResult,
    GeneratedText,
    GenerationOptions,
)
from attribute_based_watermarking.attributes.base import AttributeExtractor
from attribute_based_watermarking.constraints.base import ConstrainedPRF
from attribute_based_watermarking.kdf import derive_bytes
from attribute_based_watermarking.prc.base import BitChannel, PseudorandomCode


MasterKeyT = TypeVar("MasterKeyT")
DetectionKeyT = TypeVar("DetectionKeyT")


@dataclass(frozen=True)
class PRCWatermarkConfig:
    burn_in_tokens: int = 100
    redundancy: int = 1

    def __post_init__(self) -> None:
        if self.burn_in_tokens < 0:
            raise ValueError("burn_in_tokens must be non-negative")
        if self.redundancy < 1:
            raise ValueError("redundancy must be positive")


class PRCWatermarkScheme(
    AttributeBasedWatermarkScheme[MasterKeyT, DetectionKeyT],
    ABC,
    Generic[MasterKeyT, DetectionKeyT],
):
    """The original PRC protocol expressed over replaceable components."""

    @property
    @abstractmethod
    def attributes(self) -> AttributeExtractor:
        pass

    @property
    @abstractmethod
    def constrained_prf(self) -> ConstrainedPRF[MasterKeyT, DetectionKeyT]:
        pass

    @property
    @abstractmethod
    def code(self) -> PseudorandomCode:
        pass

    @property
    @abstractmethod
    def channel(self) -> BitChannel:
        pass

    @property
    @abstractmethod
    def config(self) -> PRCWatermarkConfig:
        pass

    def keygen(self) -> MasterKeyT:
        return self.constrained_prf.keygen(self.attributes.dimension)

    def issue(
        self, master_key: MasterKeyT, policy: AttributePolicy
    ) -> DetectionKeyT:
        constraint = self.attributes.constraint(policy, self.constrained_prf.modulus)
        return self.constrained_prf.constrain(master_key, constraint)

    def generate(
        self,
        master_key: MasterKeyT,
        prompt: str,
        *,
        options: GenerationOptions = GenerationOptions(),
    ) -> GeneratedText:
        channel_bit_count = self.code.code_length * self.config.redundancy
        exact_options = replace(
            options,
            max_new_tokens=self.config.burn_in_tokens + channel_bit_count,
        )
        baseline = self.channel.generate_baseline(prompt, exact_options)
        attribute_vector = self.attributes.extract(
            baseline, self.constrained_prf.modulus
        )
        cprf_output = self.constrained_prf.evaluate(master_key, attribute_vector)
        code_seed = derive_bytes(cprf_output, b"prc/key/v1", 32)
        code_key = self.code.keygen(code_seed)
        codeword = self.code.encode(code_key)
        channel_bits = tuple(
            bit for _ in range(self.config.redundancy) for bit in codeword
        )
        text = self.channel.embed(
            prompt,
            channel_bits,
            burn_in_tokens=self.config.burn_in_tokens,
            options=exact_options,
        )
        return GeneratedText(text=text, attributes=attribute_vector)

    def detect(self, detection_key: DetectionKeyT, text: str) -> DetectionResult:
        attribute_vector = self.attributes.extract(
            text, self.constrained_prf.modulus
        )
        cprf_output = self.constrained_prf.constrained_evaluate(
            detection_key, attribute_vector
        )
        code_seed = derive_bytes(cprf_output, b"prc/key/v1", 32)
        code_key = self.code.keygen(code_seed)
        channel_bit_count = self.code.code_length * self.config.redundancy
        options = GenerationOptions(
            max_new_tokens=self.config.burn_in_tokens + channel_bit_count
        )
        raw = self.channel.recover(
            text,
            burn_in_tokens=self.config.burn_in_tokens,
            bit_count=channel_bit_count,
            options=options,
        )
        received = self._majority_deinterleave(raw)
        detected = self.code.detect(code_key, received)
        return DetectionResult(
            detected=detected,
            attributes=attribute_vector,
            details={"received_bits": received},
        )

    def _majority_deinterleave(self, raw: Sequence[int]) -> tuple[int, ...]:
        n = self.code.code_length
        redundancy = self.config.redundancy
        if len(raw) != n * redundancy:
            raise ValueError(f"expected {n * redundancy} channel bits, got {len(raw)}")
        return tuple(
            1
            if 2 * sum(int(raw[index + replica * n]) for replica in range(redundancy))
            > redundancy
            else 0
            for index in range(n)
        )


class ComposedPRCWatermarkScheme(
    PRCWatermarkScheme[MasterKeyT, DetectionKeyT]
):
    """Concrete PRC scheme assembled from injected implementations."""

    def __init__(
        self,
        *,
        attributes: AttributeExtractor,
        constrained_prf: ConstrainedPRF[MasterKeyT, DetectionKeyT],
        code: PseudorandomCode,
        channel: BitChannel,
        config: PRCWatermarkConfig = PRCWatermarkConfig(),
    ) -> None:
        self._attributes = attributes
        self._constrained_prf = constrained_prf
        self._code = code
        self._channel = channel
        self._config = config

    @property
    def attributes(self) -> AttributeExtractor:
        return self._attributes

    @property
    def constrained_prf(self) -> ConstrainedPRF[MasterKeyT, DetectionKeyT]:
        return self._constrained_prf

    @property
    def code(self) -> PseudorandomCode:
        return self._code

    @property
    def channel(self) -> BitChannel:
        return self._channel

    @property
    def config(self) -> PRCWatermarkConfig:
        return self._config

