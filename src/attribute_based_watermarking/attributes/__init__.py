"""Attribute classification and vector encoding."""

from attribute_based_watermarking.attributes.base import AttributeExtractor, Classifier
from attribute_based_watermarking.attributes.closed_vocabulary import (
    BGERerankerClassifier,
    ClosedVocabularyAttributes,
    KeywordClassifier,
)

__all__ = [
    "AttributeExtractor",
    "Classifier",
    "BGERerankerClassifier",
    "ClosedVocabularyAttributes",
    "KeywordClassifier",
]

