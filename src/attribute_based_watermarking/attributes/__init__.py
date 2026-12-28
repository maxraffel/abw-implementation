"""Vocabulary-driven attribute classification and CPRF evaluation."""

from attribute_based_watermarking.attributes.base import (
    Classifier,
)
from attribute_based_watermarking.attributes.classifiers import (
    BGERerankerClassifier,
    KeywordClassifier,
)
from attribute_based_watermarking.attributes.extractor import (
    DEFAULT_VOCABULARY,
    AttributeExtractor,
)

__all__ = [
    "AttributeExtractor",
    "Classifier",
    "BGERerankerClassifier",
    "KeywordClassifier",
    "DEFAULT_VOCABULARY",
]
