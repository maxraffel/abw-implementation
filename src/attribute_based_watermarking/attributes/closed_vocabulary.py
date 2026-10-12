"""Closed-vocabulary attributes used by the original implementation."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence

from attribute_based_watermarking.api import AttributePolicy
from attribute_based_watermarking.attributes.base import AttributeExtractor, Classifier


DEFAULT_VOCABULARY = ("medicine", "economics", "art", "software", "sports")
DEFAULT_SCORE_CUTOFF = 0.001
_TAIL_DOMAIN = b"attribute-based-watermarking/fixed-tail/v1\x00"


class KeywordClassifier(Classifier):
    """Dependency-free classifier useful for smoke tests and examples."""

    def __init__(self, vocabulary: Sequence[str] = DEFAULT_VOCABULARY) -> None:
        self._vocabulary = tuple(vocabulary)

    @property
    def vocabulary(self) -> Sequence[str]:
        return self._vocabulary

    def score(self, text: str) -> Mapping[str, float]:
        folded = text.casefold()
        return {
            label: 1.0 if label.casefold() in folded else 0.0
            for label in self._vocabulary
        }


class BGERerankerClassifier(Classifier):
    """The original BGE cross-encoder classifier, loaded lazily."""

    MODEL_ID = "BAAI/bge-reranker-v2-m3"

    def __init__(
        self,
        vocabulary: Sequence[str] = DEFAULT_VOCABULARY,
        *,
        device: str | None = None,
        max_length: int = 512,
    ) -> None:
        self._vocabulary = tuple(vocabulary)
        self._requested_device = device
        self._max_length = int(max_length)
        self._model = None
        self._tokenizer = None
        self._device = None

    @property
    def vocabulary(self) -> Sequence[str]:
        return self._vocabulary

    def _load(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "BGERerankerClassifier requires the 'models' optional dependencies"
            ) from exc
        device = self._requested_device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._tokenizer = AutoTokenizer.from_pretrained(self.MODEL_ID)
        self._model = AutoModelForSequenceClassification.from_pretrained(
            self.MODEL_ID
        ).eval().to(device)
        self._device = device

    def score(self, text: str) -> Mapping[str, float]:
        self._load()
        assert self._model is not None
        assert self._tokenizer is not None
        assert self._device is not None
        import torch

        document = (text or " ").strip() or " "
        pairs = [[f"About the topic of {label}", document] for label in self._vocabulary]
        inputs = self._tokenizer(
            pairs,
            padding=True,
            truncation=True,
            return_tensors="pt",
            max_length=self._max_length,
        )
        inputs = {name: value.to(self._device) for name, value in inputs.items()}
        with torch.no_grad():
            logits = self._model(**inputs, return_dict=True).logits.view(-1).float()
        return dict(zip(self._vocabulary, torch.sigmoid(logits).tolist()))


class ClosedVocabularyAttributes(AttributeExtractor):
    """Binary label prefix plus a deterministic nonzero tail.

    Active labels are encoded as zero so a constraint with ones at required
    label positions evaluates to zero exactly when all required labels are active.
    """

    def __init__(
        self,
        classifier: Classifier,
        *,
        cutoff: float = DEFAULT_SCORE_CUTOFF,
        tail_size: int = 32,
    ) -> None:
        if tail_size < 1:
            raise ValueError("tail_size must be positive")
        self.classifier = classifier
        self.cutoff = float(cutoff)
        self.tail_size = int(tail_size)

    @property
    def dimension(self) -> int:
        return len(self.classifier.vocabulary) + self.tail_size

    def _tail(self, modulus: int) -> tuple[int, ...]:
        width = max(1, (modulus.bit_length() + 7) // 8)
        raw = hashlib.shake_256(_TAIL_DOMAIN).digest(width * self.tail_size)
        values = []
        for index in range(self.tail_size):
            chunk = raw[index * width : (index + 1) * width]
            values.append(int.from_bytes(chunk, "big") % modulus)
        if not any(values):
            values[0] = 1
        return tuple(values)

    def extract(self, text: str, modulus: int) -> tuple[int, ...]:
        scores = self.classifier.score(text)
        prefix = tuple(
            0 if float(scores.get(label, 0.0)) >= self.cutoff else 1
            for label in self.classifier.vocabulary
        )
        return prefix + self._tail(modulus)

    def constraint(
        self, policy: AttributePolicy, modulus: int
    ) -> tuple[int, ...]:
        del modulus
        indices = {
            label.casefold(): index
            for index, label in enumerate(self.classifier.vocabulary)
        }
        vector = [0] * self.dimension
        for required in policy.required:
            normalized = required.strip().casefold()
            if normalized not in indices:
                raise ValueError(f"unknown required attribute: {required!r}")
            vector[indices[normalized]] = 1
        return tuple(vector)

    def active_labels(
        self, attributes: Sequence[int], modulus: int
    ) -> tuple[str, ...]:
        return tuple(
            label
            for index, label in enumerate(self.classifier.vocabulary)
            if index < len(attributes) and int(attributes[index]) % modulus == 0
        )

