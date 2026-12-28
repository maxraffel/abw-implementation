"""Attribute-based integration shared by all regular watermarks."""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Generic, TypeVar

from attribute_based_watermarking.types import (
    AttributePolicy, DetectionResult, GeneratedText, GenerationOptions,
)
from attribute_based_watermarking.attributes.extractor import AttributeExtractor
from attribute_based_watermarking.configuration import (
    WatermarkKey, component_spec, configuration_fingerprint, unwrap_key,
)
from attribute_based_watermarking.metadata import get_metadata
from attribute_based_watermarking.watermark import Watermark

MasterKeyT = TypeVar("MasterKeyT")
DetectionKeyT = TypeVar("DetectionKeyT")


class AttributeWatermarkBase(ABC, Generic[MasterKeyT, DetectionKeyT]):
    """Contract for attribute-constrained generation and detection."""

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

    def generate_batch(
        self,
        master_key: MasterKeyT,
        prompts: Sequence[str],
        *,
        options: GenerationOptions = GenerationOptions(),
    ) -> list[GeneratedText]:
        """Generate in input order using scalar calls unless overridden by the scheme.

        One key and sampling configuration apply to the batch. Random draws need
        not match scalar calls, even with the same initial random seed.
        """
        outputs = []
        for index, prompt in enumerate(prompts):
            with get_metadata().scope(batch_index=index):
                outputs.append(self.generate(master_key, prompt, options=options))
        return outputs

    def detect_batch(
        self, detection_key: DetectionKeyT, texts: Sequence[str]
    ) -> list[DetectionResult]:
        """Detect in input order; raises if any scalar detection cannot be scored."""
        results = []
        for index, text in enumerate(texts):
            with get_metadata().scope(batch_index=index):
                results.append(self.detect(detection_key, text))
        return results



class AttributeBasedWatermark(
    AttributeWatermarkBase[WatermarkKey[MasterKeyT], WatermarkKey[DetectionKeyT]],
    Generic[MasterKeyT, DetectionKeyT],
):
    def __init__(
        self,
        *,
        attributes: AttributeExtractor[MasterKeyT, DetectionKeyT],
        watermark: Watermark,
    ) -> None:
        self.attributes = attributes
        self.watermark = watermark

    @property
    def specification(self) -> dict[str, object]:
        return {**self.watermark.specification, "attributes": component_spec(self.attributes)}

    @property
    def fingerprint(self) -> str:
        return configuration_fingerprint(self.specification)

    def keygen(self) -> WatermarkKey[MasterKeyT]:
        fingerprint = self.fingerprint
        key_material = self.attributes.keygen()
        return WatermarkKey(key_material, fingerprint, "master")

    def issue(
        self, master_key: WatermarkKey[MasterKeyT], policy: AttributePolicy
    ) -> WatermarkKey[DetectionKeyT]:
        fingerprint = self.fingerprint
        key_material = unwrap_key(master_key, fingerprint, "master")
        return WatermarkKey(
            self.attributes.issue(key_material, policy),
            fingerprint,
            "detection",
        )

    def generate(
        self,
        master_key: WatermarkKey[MasterKeyT],
        prompt: str,
        *,
        options: GenerationOptions = GenerationOptions(),
    ) -> GeneratedText:
        key_material = unwrap_key(master_key, self.fingerprint, "master")
        reference_text = self.watermark.generate_reference(prompt, options=options)
        watermark_key = self.attributes.extract(key_material, reference_text)
        return self.watermark.generate(watermark_key, prompt, options=options)

    def detect(
        self, detection_key: WatermarkKey[DetectionKeyT], text: str
    ) -> DetectionResult:
        key_material = unwrap_key(detection_key, self.fingerprint, "detection")
        watermark_key = self.attributes.constrained_extract(key_material, text)
        return self.watermark.detect(watermark_key, text)

    def generate_batch(
        self,
        master_key: WatermarkKey[MasterKeyT],
        prompts: Sequence[str],
        *,
        options: GenerationOptions = GenerationOptions(),
    ) -> list[GeneratedText]:
        key_material = unwrap_key(master_key, self.fingerprint, "master")
        if not prompts:
            return []
        reference_texts = self.watermark.generate_reference_batch(prompts, options=options)
        if len(reference_texts) != len(prompts):
            raise ValueError("watermark must return one reference per prompt")
        watermark_keys = []
        for index, text in enumerate(reference_texts):
            with get_metadata().scope(batch_index=index):
                watermark_keys.append(self.attributes.extract(key_material, text))
        return self.watermark.generate_batch(watermark_keys, prompts, options=options)

    def detect_batch(
        self, detection_key: WatermarkKey[DetectionKeyT], texts: Sequence[str]
    ) -> list[DetectionResult]:
        key_material = unwrap_key(detection_key, self.fingerprint, "detection")
        watermark_keys = []
        for index, text in enumerate(texts):
            with get_metadata().scope(batch_index=index):
                watermark_keys.append(self.attributes.constrained_extract(key_material, text))
        return self.watermark.detect_batch(watermark_keys, texts)
