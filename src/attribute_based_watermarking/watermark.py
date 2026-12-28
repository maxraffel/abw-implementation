"""Common interface for regular, explicitly keyed text watermarks."""

from abc import ABC, abstractmethod
from collections.abc import Sequence
import secrets

from attribute_based_watermarking.types import DetectionResult, GeneratedText, GenerationOptions
from attribute_based_watermarking.metadata import get_metadata


class Watermark(ABC):
    """A symmetric watermark whose byte key can also come from an attribute extractor."""

    def keygen(self) -> bytes:
        return secrets.token_bytes(32)

    @property
    @abstractmethod
    def specification(self) -> dict[str, object]:
        pass

    @abstractmethod
    def generate_reference(self, prompt: str, *, options=GenerationOptions()) -> str:
        pass

    @abstractmethod
    def generate(self, key: bytes, prompt: str, *, options=GenerationOptions()) -> GeneratedText:
        pass

    @abstractmethod
    def detect(self, key: bytes, text: str) -> DetectionResult:
        pass

    def generate_reference_batch(self, prompts: Sequence[str], *, options=GenerationOptions()) -> list[str]:
        texts = []
        for index, prompt in enumerate(prompts):
            with get_metadata().scope(batch_index=index):
                texts.append(self.generate_reference(prompt, options=options))
        return texts

    def generate_batch(self, keys: Sequence[bytes], prompts: Sequence[str], *, options=GenerationOptions()) -> list[GeneratedText]:
        if len(keys) != len(prompts):
            raise ValueError("each prompt must have a corresponding key")
        texts = []
        for index, (key, prompt) in enumerate(zip(keys, prompts)):
            with get_metadata().scope(batch_index=index):
                texts.append(self.generate(key, prompt, options=options))
        return texts

    def detect_batch(self, keys: Sequence[bytes], texts: Sequence[str]) -> list[DetectionResult]:
        if len(keys) != len(texts):
            raise ValueError("each text must have a corresponding key")
        results = []
        for index, (key, text) in enumerate(zip(keys, texts)):
            with get_metadata().scope(batch_index=index):
                results.append(self.detect(key, text))
        return results
