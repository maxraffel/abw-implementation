"""Shared policies, generation options, and watermark results."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class AttributePolicy:
    """Conjunction of required closed-vocabulary attributes."""

    required: tuple[str, ...] = ()

    @classmethod
    def require(cls, *labels: str) -> "AttributePolicy":
        return cls(tuple(labels))


@dataclass(frozen=True)
class GenerationOptions:
    """Sampling parameters shared by regular and attribute-based watermarks.

    ``top_k=0`` disables top-k truncation. ``max_new_tokens`` is the response
    budget for ordinary/SynthID generation. ``None`` uses the model's context
    limit. Fixed-codeword PRC watermarks use their ``required_output_tokens`` instead.
    Set ``min_new_tokens`` equal to the maximum to prevent early EOS stopping.
    """

    max_new_tokens: int | None = 256
    temperature: float = 1.0
    top_p: float = 0.95
    top_k: int = 0
    min_new_tokens: int = 0

    def __post_init__(self) -> None:
        if self.max_new_tokens is not None and self.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        if self.min_new_tokens < 0 or (
            self.max_new_tokens is not None
            and self.min_new_tokens > self.max_new_tokens
        ):
            raise ValueError(
                "min_new_tokens must be non-negative and at most max_new_tokens"
            )
        if not isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("temperature must be finite and positive")
        if not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")
        if self.top_k < 0:
            raise ValueError("top_k must be non-negative")


@dataclass(frozen=True)
class GeneratedText:
    """Generated text; diagnostics are emitted through the metadata recorder."""

    text: str


@dataclass(frozen=True)
class DetectionResult:
    """Watermark decision and optional detector score."""

    detected: bool
    score: float | None = None
