"""Public contract shared by every attribute-based watermarking scheme."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Generic, Mapping, TypeVar


MasterKeyT = TypeVar("MasterKeyT")
DetectionKeyT = TypeVar("DetectionKeyT")


@dataclass(frozen=True)
class AttributePolicy:
    """Conjunction of required closed-vocabulary attributes."""

    required: tuple[str, ...] = ()

    @classmethod
    def require(cls, *labels: str) -> "AttributePolicy":
        return cls(tuple(labels))


@dataclass(frozen=True)
class GenerationOptions:
    """Sampling parameters understood by all included scheme implementations."""

    max_new_tokens: int = 256
    temperature: float = 1.0
    top_p: float = 0.95
    top_k: int = 0

    def __post_init__(self) -> None:
        if self.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        if self.temperature <= 0:
            raise ValueError("temperature must be positive")
        if not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")
        if self.top_k < 0:
            raise ValueError("top_k must be non-negative")


@dataclass(frozen=True)
class GeneratedText:
    """Text returned by a scheme, plus the attributes used to key it."""

    text: str
    attributes: tuple[int, ...]


@dataclass(frozen=True)
class DetectionResult:
    """Common detection result used by scripts and future benchmarks."""

    detected: bool
    attributes: tuple[int, ...]
    score: float | None = None
    details: Mapping[str, object] = field(default_factory=dict)


class AttributeBasedWatermarkScheme(ABC, Generic[MasterKeyT, DetectionKeyT]):
    """The only scheme interface general benchmarks should consume."""

    @abstractmethod
    def keygen(self) -> MasterKeyT:
        """Create a new watermark master key."""

    @abstractmethod
    def issue(
        self, master_key: MasterKeyT, policy: AttributePolicy
    ) -> DetectionKeyT:
        """Issue a detection key constrained to ``policy``."""

    @abstractmethod
    def generate(
        self,
        master_key: MasterKeyT,
        prompt: str,
        *,
        options: GenerationOptions = GenerationOptions(),
    ) -> GeneratedText:
        """Generate attribute-keyed watermarked text."""

    @abstractmethod
    def detect(self, detection_key: DetectionKeyT, text: str) -> DetectionResult:
        """Test text using a constrained detection key."""

