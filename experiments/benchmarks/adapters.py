"""Recorded classifier, PRC channel, and SynthID adapters for benchmarks."""

import math
from collections import OrderedDict

from attribute_based_watermarking import get_metadata
from attribute_based_watermarking.attributes import BGERerankerClassifier, KeywordClassifier
from attribute_based_watermarking.prc import BalancedPartitionChannel
from attribute_based_watermarking.prc import PRCWatermark
from attribute_based_watermarking.greenlist import GreenlistWatermark
from attribute_based_watermarking.types import GeneratedText
from attribute_based_watermarking.synthid import TransformersSynthIDBackend
from attribute_based_watermarking.synthid.scoring import mean_score, weighted_mean_score


class RecordedClassifierMixin:
    def __init__(self, *args, cache_size=0, **kwargs):
        super().__init__(*args, **kwargs)
        self.cache_size = cache_size
        self.cache = OrderedDict()
        self.detail_sync = None

    def score(self, text, vocabulary):
        vocabulary = tuple(vocabulary)
        cache_key = (text, vocabulary)
        reused = self.cache_size > 0 and cache_key in self.cache
        with get_metadata().timing(
            "classifier.score", synchronize=self.detail_sync, reused=reused
        ):
            if reused:
                scores = self.cache.pop(cache_key)
            else:
                scores = dict(super().score(text, vocabulary))
            if self.cache_size > 0:
                self.cache[cache_key] = scores
                if len(self.cache) > self.cache_size:
                    self.cache.popitem(last=False)
        if reused:
            self._record_scores(text, vocabulary, scores, reused=True)
        return scores


class RecordedBGEClassifier(RecordedClassifierMixin, BGERerankerClassifier):
    pass


class RecordedKeywordClassifier(RecordedClassifierMixin, KeywordClassifier):
    pass


class RecordedPRCChannel(BalancedPartitionChannel):
    def __init__(self, runtime, options, *, point, start_token_id=None):
        super().__init__(runtime.model, partition_options=options, start_token_id=start_token_id)
        self.runtime = runtime
        self.point = point
        self.cache_size = point["prc_recovery_cache_size"]
        self.recovery_cache = OrderedDict()

    @property
    def configuration(self):
        return {
            **super().configuration,
            "benchmark_recovery_cache_size": self.cache_size,
        }

    def generate_baseline(self, prompt, options):
        with self.runtime.stage("prc.baseline_generate"):
            raw_options = (
                self.runtime.raw_options(options, self.point)
                if self.point["publish_exact"] else options
            )
            text = super().generate_baseline(prompt, raw_options)
            if self.point["publish_exact"]:
                text = self.runtime.publish([text], options, "baseline", raw_options)[0]
        self.runtime.capture_baselines([text], options)
        return text

    def embed(self, prompt, bits, **kwargs):
        with self.runtime.stage("prc.watermarked_generate"):
            return super().embed(prompt, bits, **kwargs)

    def recover(self, text, *, burn_in_tokens, bit_count, options):
        cache_key = (text, burn_in_tokens, bit_count, options)
        reused = self.cache_size > 0 and cache_key in self.recovery_cache
        with self.runtime.stage("prc.recovery", reused=reused):
            if reused:
                recovered, stage_id = self.recovery_cache.pop(cache_key)
            else:
                stage_id = self.runtime.metadata.current_stage
                recovered = super().recover(
                    text,
                    burn_in_tokens=burn_in_tokens,
                    bit_count=bit_count,
                    options=options,
                )
            if self.cache_size > 0:
                self.recovery_cache[cache_key] = (recovered, stage_id)
                if len(self.recovery_cache) > self.cache_size:
                    self.recovery_cache.popitem(last=False)
        self.runtime.metadata.emit(
            "prc", "recovery", {"reused": reused, "source_stage_id": stage_id}
        )
        return recovered


def record_original_key(runtime, point, watermark, key, text):
    if point["original_key_diagnostic"]:
        with runtime.stage(f"{point['family']}.original_key_scoring"):
            result = watermark.detect(key, text)
        runtime.metadata.emit(point["family"], "original_key_score", {
            "status": "complete", "detected": result.detected, "score": result.score,
        })


class RecordedPRCWatermark(PRCWatermark):
    def __init__(self, runtime, point, **kwargs):
        super().__init__(**kwargs)
        self.runtime, self.point = runtime, point

    def generate(self, key, prompt, *, options):
        result = super().generate(key, prompt, options=options)
        record_original_key(self.runtime, self.point, self, key, result.text)
        return result


class _PerRowGreenlistProcessor:
    def __init__(self, processors):
        self.processors = processors

    def __call__(self, input_ids, scores):
        import torch
        if len(scores) != len(self.processors):
            raise ValueError("Expected one KGW processor per batch row")
        return torch.cat([
            processor(input_ids[i:i + 1], scores[i:i + 1])
            for i, processor in enumerate(self.processors)
        ])


class RecordedGreenlistWatermark(GreenlistWatermark):
    def __init__(self, runtime, point, **kwargs):
        super().__init__(runtime.model, **kwargs)
        self.runtime, self.point = runtime, point

    def _texts(self, prompts, options, keys=None):
        raw = self.runtime.raw_options(options, self.point) if self.point["publish_exact"] else options
        processors = None if keys is None else [_PerRowGreenlistProcessor([
            self._upstream().WatermarkLogitsProcessor(**self._settings(key)) for key in keys
        ])]
        role = "baseline" if keys is None else "watermarked"
        with self.runtime.stage(f"greenlist.{role}_generate"):
            texts = self.language_model.generate_batch(prompts, raw, logits_processor=processors)
        if self.point["publish_exact"]:
            texts = self.runtime.publish(texts, options, role, raw)
        if keys is None:
            self.runtime.capture_baselines(texts, options)
        else:
            for index, (key, text) in enumerate(zip(keys, texts, strict=True)):
                with self.runtime.metadata.scope(batch_index=index):
                    record_original_key(self.runtime, self.point, self, key, text)
        return texts

    def generate_baseline(self, prompt, *, options):
        return self._texts([prompt], options)[0]

    def generate_baseline_batch(self, prompts, *, options):
        return self._texts(prompts, options) if prompts else []

    def generate(self, key, prompt, *, options):
        return self.generate_batch([key], [prompt], options=options)[0]

    def generate_batch(self, keys, prompts, *, options):
        if len(keys) != len(prompts):
            raise ValueError("Expected one KGW key per prompt")
        return [GeneratedText(text) for text in self._texts(prompts, options, keys)] if prompts else []


class RecordedSynthIDBackend(TransformersSynthIDBackend):
    def __init__(self, runtime, point):
        super().__init__(runtime.model)
        self.runtime = runtime
        self.point = point

    def _generate_texts(self, generate, options, *, role):
        exact = self.point["publish_exact"]
        raw_options = (
            self.runtime.raw_options(options, self.point) if exact else options
        )
        with self.runtime.stage(f"synthid.{role}_generate"):
            texts = generate(raw_options)
        if exact:
            texts = self.runtime.publish(texts, options, role, raw_options)
        if role == "baseline":
            self.runtime.capture_baselines(texts, options)
        return texts

    def _record_original_key_scores(self, texts, keys):
        if not self.point["original_key_diagnostic"]:
            return
        for index, (text, row_keys) in enumerate(zip(texts, keys, strict=True)):
            if row_keys is None:
                continue
            with self.runtime.metadata.scope(batch_index=index):
                with self.runtime.stage("synthid.original_key_scoring"):
                    score, weighted = self._scores(text, row_keys)
                if not math.isfinite(score):
                    raise ValueError("original-key detector returned a non-finite score")
                self.runtime.metadata.emit("synthid", "original_key_score", {
                    "status": "complete",
                    "score": score,
                    "weighted_mean_score": weighted,
                    "detected": score >= self.point["threshold"],
                })

    def generate(self, prompt, keys, options):
        parent = super().generate
        texts = self._generate_texts(
            lambda opts: [parent(prompt, keys, opts)],
            options,
            role="baseline" if keys is None else "watermarked",
        )
        self._record_original_key_scores(texts, [keys])
        return texts[0]

    def generate_batch(self, prompts, keys, options):
        parent = super().generate_batch
        texts = self._generate_texts(
            lambda opts: parent(prompts, keys, opts),
            options,
            role="baseline" if all(key is None for key in keys) else "watermarked",
        )
        self._record_original_key_scores(texts, keys)
        return texts

    def score(self, text, keys):
        with self.runtime.stage("synthid.detector_scoring"):
            score, weighted = self._scores(text, keys)
        self.runtime.metadata.emit("synthid", "detector_scores", {"weighted_mean_score": weighted})
        return score

    def _scores(self, text, keys):
        summary = {}
        token_ids = self.language_model.encode(text, add_special_tokens=False)
        settings = {
            "ngram_length": self.ngram_length,
            "context_history_size": self.context_history_size,
            "eos_token_id": self.language_model.eos_token_id,
        }
        score = mean_score(token_ids, keys, self._table(), **settings, summary=summary)
        return score, weighted_mean_score(**summary)

    def score_batch(self, texts, keys):
        scores = []
        for index, (text, row_keys) in enumerate(zip(texts, keys, strict=True)):
            with self.runtime.metadata.scope(batch_index=index):
                scores.append(self.score(text, row_keys))
        return scores
