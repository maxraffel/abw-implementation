"""Regular text watermarks and shared attribute-based integration."""

from attribute_based_watermarking.types import (
    AttributePolicy,
    DetectionResult,
    GeneratedText,
    GenerationOptions,
)
from attribute_based_watermarking.configuration import (
    ConfigurationMismatchError,
    WatermarkKey,
)
from attribute_based_watermarking.metadata import MetadataRecorder, get_metadata
from attribute_based_watermarking.watermark import Watermark
from attribute_based_watermarking.attribute_watermark import (
    AttributeBasedWatermark,
    AttributeWatermarkBase,
)

__all__ = [
    "Watermark",
    "AttributeWatermarkBase",
    "AttributeBasedWatermark",
    "AttributePolicy",
    "WatermarkKey",
    "ConfigurationMismatchError",
    "GeneratedText",
    "DetectionResult",
    "GenerationOptions",
    "MetadataRecorder",
    "get_metadata",
]
