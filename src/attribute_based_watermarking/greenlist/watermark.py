"""Regular keyed KGW watermark, composable with the attribute connector."""

from dataclasses import asdict, dataclass
from importlib.metadata import PackageNotFoundError, version
from math import isfinite

from attribute_based_watermarking.configuration import component_spec
from attribute_based_watermarking.greenlist._kgw import UPSTREAM_COMMIT
from attribute_based_watermarking.kdf import derive_distinct_ints
from attribute_based_watermarking.metadata import get_metadata
from attribute_based_watermarking.models import HuggingFaceLanguageModel
from attribute_based_watermarking.types import DetectionResult, GeneratedText, GenerationOptions
from attribute_based_watermarking.watermark import Watermark


@dataclass(frozen=True)
class GreenlistWatermarkConfig:
    gamma: float = 0.25
    delta: float = 2.0
    seeding_scheme: str = "selfhash"
    z_threshold: float = 4.0
    ignore_repeated_ngrams: bool = True

    def __post_init__(self) -> None:
        if not 0 < self.gamma < 1:
            raise ValueError("gamma must be in (0, 1)")
        if not isfinite(self.delta) or self.delta <= 0:
            raise ValueError("delta must be finite and positive")
        if self.seeding_scheme not in ("selfhash", "lefthash"):
            raise ValueError("seeding_scheme must be selfhash or lefthash")
        if not isfinite(self.z_threshold):
            raise ValueError("z_threshold must be finite")


class GreenlistWatermark(Watermark):
    def __init__(
        self,
        language_model: HuggingFaceLanguageModel,
        *,
        config=GreenlistWatermarkConfig(),
    ) -> None:
        self.language_model = language_model
        self.config = config

    @property
    def specification(self) -> dict[str, object]:
        libraries = {}
        for name in ("torch", "transformers", "tokenizers", "scipy"):
            try:
                libraries[name] = version(name)
            except PackageNotFoundError:
                libraries[name] = None
        return {
            "family": "greenlist",
            "config": asdict(self.config),
            "language_model": component_spec(self.language_model),
            "kgw_commit": UPSTREAM_COMMIT,
            "libraries": libraries,
            "sampling_order": "watermark-temperature-top_k-top_p",
        }

    @staticmethod
    def _upstream():
        try:
            from attribute_based_watermarking.greenlist._kgw import extended_watermark_processor
        except ImportError as exc:
            raise RuntimeError(
                "GreenlistWatermark requires the 'greenlist' optional dependencies"
            ) from exc
        return extended_watermark_processor

    def _settings(self, key: bytes) -> dict[str, object]:
        hash_key, = derive_distinct_ints(
            key, b"greenlist/hash-key", 1, upper_bound=(1 << 63) - 2,
        )
        if self.config.seeding_scheme == "selfhash":
            seeding_scheme = f"ff-anchored_minhash_prf-4-True-{hash_key}"
        else:
            seeding_scheme = f"ff-additive_prf-1-False-{hash_key}"
        vocab_size = self.language_model.vocab_size
        if not 0 < int(vocab_size * self.config.gamma) < vocab_size:
            raise ValueError("gamma must select a nonempty, proper subset of the vocabulary")
        return {
            "vocab": list(range(vocab_size)),
            "gamma": self.config.gamma,
            "delta": self.config.delta,
            "seeding_scheme": seeding_scheme,
        }

    def generate_baseline(self, prompt: str, *, options=GenerationOptions()) -> str:
        return self.language_model.generate(prompt, options)

    def generate(self, key: bytes, prompt: str, *, options=GenerationOptions()) -> GeneratedText:
        processor = self._upstream().WatermarkLogitsProcessor(**self._settings(key))
        return GeneratedText(text=self.language_model.generate(
            prompt, options, logits_processor=[processor],
        ))

    def detect(self, key: bytes, text: str) -> DetectionResult:
        upstream = self._upstream()
        import torch

        # Match the model adapter's device selection without loading model weights.
        device = torch.device(self.language_model.requested_device or (
            "cuda" if torch.cuda.is_available() else "cpu"
        ))
        token_ids = self.language_model.encode(text, add_special_tokens=False)
        if not token_ids:
            raise ValueError("Greenlist detection requires nonempty text")
        detector = upstream.WatermarkDetector(
            **self._settings(key),
            device=device,
            tokenizer=self.language_model.tokenizer,
            z_threshold=self.config.z_threshold,
            normalizers=[],
            ignore_repeated_ngrams=self.config.ignore_repeated_ngrams,
        )
        scored_length = len(token_ids) - int(
            token_ids[0] == self.language_model.tokenizer.bos_token_id
        )
        if scored_length <= detector.context_width:
            raise ValueError(
                f"Greenlist detection needs at least {detector.context_width + 1} tokens"
            )
        try:
            scores = detector.detect(
                tokenized_text=torch.tensor(token_ids, dtype=torch.long, device=device),
                return_prediction=False,
                return_z_at_T=False,
            )
        finally:
            # Upstream's class-level cache otherwise retains every detector and key.
            detector._get_ngram_score_cached.cache_clear()
        score = float(scores["z_score"])
        if not isfinite(score):
            raise ValueError("KGW detector returned a non-finite score")
        get_metadata().emit("greenlist", "detection", {
            name: scores[name] for name in (
                "num_tokens_scored", "num_green_tokens", "green_fraction", "z_score", "p_value",
            )
        })
        return DetectionResult(detected=score > self.config.z_threshold, score=score)
