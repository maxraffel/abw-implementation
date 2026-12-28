"""Classifiers that score text against caller-supplied attribute vocabularies."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from attribute_based_watermarking.attributes.base import Classifier


class KeywordClassifier(Classifier):
    """Dependency-free classifier useful for smoke tests and examples."""

    @property
    def configuration(self) -> dict[str, object]:
        return {}

    def score(self, text: str, vocabulary: Sequence[str]) -> Mapping[str, float]:
        folded = text.casefold()
        scores = {
            label: 1.0 if label.casefold() in folded else 0.0
            for label in vocabulary
        }
        self._record_scores(text, vocabulary, scores)
        return scores


class BGERerankerClassifier(Classifier):
    """BGE cross-encoder topic classifier, loaded lazily."""

    MODEL_ID = "BAAI/bge-reranker-v2-m3"

    @property
    def configuration(self) -> dict[str, object]:
        return {
            "model_id": self.MODEL_ID,
            "revision": self.revision,
            "max_length": self._max_length,
            "device": self._requested_device,
        }

    def __init__(
        self,
        *,
        device: str | None = None,
        max_length: int = 512,
        revision: str | None = None,
    ) -> None:
        self._requested_device = device
        self._max_length = int(max_length)
        self.revision = revision
        self._model = None
        self._tokenizer = None
        self._device = None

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
        device = self._requested_device
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.MODEL_ID, revision=self.revision
        )
        self._model = (
            AutoModelForSequenceClassification.from_pretrained(
                self.MODEL_ID, revision=self.revision
            )
            .eval()
            .to(device)
        )
        self._device = device

    def score(self, text: str, vocabulary: Sequence[str]) -> Mapping[str, float]:
        document = text.strip()
        if not document:
            raise ValueError("BGE classification requires nonempty text")
        self._load()
        assert self._model is not None
        assert self._tokenizer is not None
        assert self._device is not None
        import torch

        pairs = [
            [f"About the topic of {label}", document] for label in vocabulary
        ]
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
        if not torch.isfinite(logits).all():
            raise ValueError("BGE returned non-finite logits")
        scores = dict(zip(vocabulary, torch.sigmoid(logits).tolist(), strict=True))
        self._record_scores(text, vocabulary, scores)
        return scores
