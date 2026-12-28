"""Replaceable attribute components."""

from __future__ import annotations

import hashlib
from abc import abstractmethod
from collections.abc import Mapping, Sequence

from attribute_based_watermarking.configuration import Configurable
from attribute_based_watermarking.metadata import get_metadata


class Classifier(Configurable):
    """Score text against the vocabulary supplied by an attribute extractor."""

    @abstractmethod
    def score(self, text: str, vocabulary: Sequence[str]) -> Mapping[str, float]:
        pass

    def _record_scores(self, text, vocabulary, scores, *, reused=False):
        get_metadata().emit("classifier", "scores", {
            "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "vocabulary": list(vocabulary),
            "scores": dict(scores),
            "reused": reused,
        })
