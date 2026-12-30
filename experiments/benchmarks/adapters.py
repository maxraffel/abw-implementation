"""Recorded classifier, PRC channel, and SynthID adapters for benchmarks."""

import math
from collections import OrderedDict

from attribute_based_watermarking import get_metadata
from attribute_based_watermarking.attributes import BGERerankerClassifier, KeywordClassifier
from attribute_based_watermarking.prc import BalancedPartitionChannel
from attribute_based_watermarking.prc import PRCWatermark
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
        return self.generate_baseline_batch([prompt], options)[0]

    def generate_baseline_batch(self, prompts, options):
        if not prompts:
            return []
        with self.runtime.stage("prc.baseline_generate"):
            raw_options = self.runtime.raw_options(options, self.point) if self.point["publish_exact"] else options
            texts = super().generate_baseline_batch(prompts, raw_options)
            if self.point["publish_exact"]:
                texts = self.runtime.publish(texts, options, "baseline", raw_options)
        self.runtime.capture_baselines(texts, options)
        return texts

    def embed_batch(self, prompts, bits, **kwargs):
        with self.runtime.stage("prc.watermarked_generate"):
            return super().embed_batch(prompts, bits, **kwargs)

    def recover_batch(self, texts, *, burn_in_tokens, bit_count, options):
        if not texts:
            return []
        keys = [(text, burn_in_tokens, bit_count, options) for text in texts]
        results = [None] * len(texts)
        missing = []
        reused = []
        for index, key in enumerate(keys):
            hit = self.cache_size > 0 and key in self.recovery_cache
            reused.append(hit)
            if hit:
                results[index] = self.recovery_cache.pop(key)
                self.recovery_cache[key] = results[index]
            else:
                missing.append(index)
        with self.runtime.stage("prc.recovery", reused=not missing):
            stage_id = self.runtime.metadata.current_stage
            if missing:
                words = super().recover_batch(
                    [texts[index] for index in missing], burn_in_tokens=burn_in_tokens,
                    bit_count=bit_count, options=options)
                for index, word in zip(missing, words, strict=True):
                    results[index] = word, stage_id
                    if self.cache_size > 0:
                        self.recovery_cache[keys[index]] = results[index]
                        while len(self.recovery_cache) > self.cache_size:
                            self.recovery_cache.popitem(last=False)
        for index, (_, source_stage) in enumerate(results):
            with self.runtime.metadata.scope(batch_index=index):
                self.runtime.metadata.emit("prc", "recovery", {
                    "reused": reused[index], "source_stage_id": source_stage})
        return [word for word, _ in results]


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

    def generate_batch(self, keys, prompts, *, options):
        results = super().generate_batch(keys, prompts, options=options)
        if self.point["original_key_diagnostic"] and results:
            with self.runtime.stage("prc.original_key_scoring"):
                detections = self.detect_batch(keys, [result.text for result in results])
            for index, result in enumerate(detections):
                with self.runtime.metadata.scope(batch_index=index):
                    self.runtime.metadata.emit("prc", "original_key_score", {
                        "status": "complete", "detected": result.detected, "score": result.score})
        return results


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
