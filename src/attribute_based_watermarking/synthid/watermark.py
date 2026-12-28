"""Regular SynthID watermark, independent of attribute extraction."""

from dataclasses import asdict, dataclass
from math import isfinite

from attribute_based_watermarking.types import DetectionResult, GeneratedText, GenerationOptions
from attribute_based_watermarking.configuration import component_spec
from attribute_based_watermarking.kdf import derive_distinct_ints
from attribute_based_watermarking.watermark import Watermark
from attribute_based_watermarking.synthid.base import SynthIDBackend


@dataclass(frozen=True)
class SynthIDWatermarkConfig:
    depth: int = 28
    detection_threshold: float = 0.52

    def __post_init__(self) -> None:
        if self.depth < 1:
            raise ValueError("depth must be positive")
        if not 0 <= self.detection_threshold <= 1:
            raise ValueError("detection_threshold must be in [0, 1]")


class SynthIDWatermark(Watermark):
    def __init__(self, *, backend: SynthIDBackend, config=SynthIDWatermarkConfig()):
        self.backend = backend
        self.config = config

    @property
    def specification(self) -> dict[str, object]:
        return {
            "family": "synthid",
            "config": asdict(self.config),
            "backend": component_spec(self.backend),
        }

    def _keys(self, key: bytes) -> tuple[int, ...]:
        return derive_distinct_ints(key, b"synthid/depth-keys", self.config.depth)

    def _result(self, score: float) -> DetectionResult:
        if not isfinite(score):
            raise ValueError("SynthID backend returned a non-finite score")
        return DetectionResult(detected=score >= self.config.detection_threshold, score=score)

    def generate_reference(self, prompt: str, *, options=GenerationOptions()) -> str:
        return self.backend.generate(prompt, None, options)

    def generate(self, key: bytes, prompt: str, *, options=GenerationOptions()) -> GeneratedText:
        return GeneratedText(text=self.backend.generate(prompt, self._keys(key), options))

    def detect(self, key: bytes, text: str) -> DetectionResult:
        return self._result(self.backend.score(text, self._keys(key)))

    def generate_reference_batch(self, prompts, *, options=GenerationOptions()):
        if not prompts:
            return []
        texts = self.backend.generate_batch(prompts, [None] * len(prompts), options)
        if len(texts) != len(prompts):
            raise ValueError("SynthID backend must return one reference per prompt")
        return texts

    def generate_batch(self, keys, prompts, *, options=GenerationOptions()):
        if len(keys) != len(prompts):
            raise ValueError("each prompt must have a corresponding key")
        if not prompts:
            return []
        texts = self.backend.generate_batch(prompts, [self._keys(key) for key in keys], options)
        if len(texts) != len(prompts):
            raise ValueError("SynthID backend must return one watermarked text per prompt")
        return [GeneratedText(text=text) for text in texts]

    def detect_batch(self, keys, texts):
        if len(keys) != len(texts):
            raise ValueError("each text must have a corresponding key")
        if not texts:
            return []
        scores = self.backend.score_batch(texts, [self._keys(key) for key in keys])
        if len(scores) != len(texts):
            raise ValueError("SynthID backend must return one score per text")
        return [self._result(score) for score in scores]
