"""Model loading and orchestration for attribute watermark benchmarks."""

from attribute_based_watermarking.attribute_watermark import AttributeBasedWatermark
import platform
import unicodedata
from collections.abc import Mapping
from dataclasses import asdict, replace
from importlib.metadata import PackageNotFoundError, version

from attribute_based_watermarking import GenerationOptions
from attribute_based_watermarking.attributes import (
    BGERerankerClassifier,
    AttributeExtractor,
)
from attribute_based_watermarking.models import HuggingFaceLanguageModel
from .publication import LiteralPrefixPublication

from .adapters import (
    RecordedBGEClassifier,
    RecordedKeywordClassifier,
    RecordedPRCChannel,
    RecordedSynthIDBackend,
    RecordedGreenlistWatermark,
    RecordedPRCWatermark,
)


def format_prompt(tokenizer, prompt):
    if not tokenizer.chat_template:
        return prompt, tokenizer.encode(prompt, add_special_tokens=True)
    messages = [{"role": "user", "content": prompt}]
    rendered = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    expected = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True
    )
    if isinstance(expected, Mapping):
        expected = expected["input_ids"]
    actual = tokenizer.encode(rendered, add_special_tokens=True)
    if actual != expected:
        # Encoding for generation can add a second BOS to a rendered template.
        bos = tokenizer.bos_token
        if bos and rendered.startswith(bos):
            rendered = rendered[len(bos) :]
            actual = tokenizer.encode(rendered, add_special_tokens=True)
    if actual != expected:
        raise ValueError("Rendered prompt does not preserve chat-template token IDs")
    return rendered, actual


class BenchmarkRuntime:
    def __init__(self, plan, writer):
        import torch
        from huggingface_hub import model_info
        from transformers import set_seed

        self.metadata = writer
        self.plan = plan
        self.set_seed = set_seed
        self.device = torch.device(plan["device"])
        self.sync = (
            (lambda: torch.cuda.synchronize(self.device))
            if self.device.type == "cuda"
            else None
        )
        self.detail_sync = self.sync if plan["detailed_timing"] else None
        model_revision = model_info(plan["model"], revision=plan["model_revision"]).sha
        if not model_revision:
            raise ValueError(f"Could not resolve an immutable revision for {plan['model']!r}")
        self.model = HuggingFaceLanguageModel(
            plan["model"],
            revision=model_revision,
            dtype=plan["dtype"],
            device=plan["device"],
            device_map={"": plan["device"]} if plan["stream_weights"] else None,
        )
        if plan["classifier"] == "bge":
            revision = model_info(
                BGERerankerClassifier.MODEL_ID, revision=plan["classifier_revision"]
            ).sha
            if not revision:
                raise ValueError("Could not resolve an immutable revision for the BGE classifier")
            self.classifier = RecordedBGEClassifier(
                revision=revision, device=plan["classifier_device"] or plan["device"]
            )
        else:
            self.classifier = RecordedKeywordClassifier()
        self.classifier.detail_sync = self.detail_sync
        from attribute_based_watermarking.constraints import InnerProductCPRF

        self.attributes = AttributeExtractor(
            plan["vocabulary"], self.classifier, InnerProductCPRF(),
            cutoff=plan["cutoff"],
        )
        self.formatted_prompts = {}
        self.baselines = {}
        self.shared_controls = {}
        self.set_seed(plan["seed"])
        with self.stage("model.load"):
            _ = self.model.model
        with self.stage("classifier.load"):
            self.classifier.score(
                plan["points"][0]["cases"][0]["prompt"], self.attributes.vocabulary
            )
        packages = {}
        for package in (
            "torch",
            "transformers",
            "tokenizers",
            "huggingface_hub",
            "prc_native",
        ):
            try:
                packages[package] = version(package)
            except PackageNotFoundError:
                if package != "prc_native" or any(
                    point["family"] == "prc" for point in plan["points"]
                ):
                    raise
                packages[package] = None
        writer.record(
            "environment",
            python=platform.python_version(),
            platform=platform.platform(),
            packages=packages,
            tokenizer={
                "model_id": self.model.model_id, "revision": self.model.revision,
                "implementation": type(self.model.tokenizer).__name__,
                "eos_token_id": self.model.eos_token_id,
            },
            unicode_version=unicodedata.unidata_version,
            model=self.model.configuration,
            classifier=self.attributes.configuration,
            device=str(self.device),
            gpu=torch.cuda.get_device_name(self.device) if self.sync else None,
            gpu_memory_bytes=torch.cuda.get_device_properties(self.device).total_memory
            if self.sync
            else None,
            cuda_version=torch.version.cuda if self.sync else None,
        )

    def stage(self, name, **fields):
        return self.metadata.timing(name, synchronize=self.detail_sync, **fields)

    def prompt(self, text):
        if text not in self.formatted_prompts:
            self.formatted_prompts[text] = format_prompt(self.model.tokenizer, text)
        return self.formatted_prompts[text]

    def scheme(self, point, options):
        self.classifier.cache_size = point["classifier_cache_size"]
        if point["classifier_cache_scope"] == "condition":
            self.classifier.cache.clear()
        while len(self.classifier.cache) > self.classifier.cache_size:
            self.classifier.cache.popitem(last=False)
        if point["family"] == "prc":
            from attribute_based_watermarking.prc import (
                NativeLdpcPRC,
                PRCWatermarkConfig,
            )

            return AttributeBasedWatermark(
                attributes=self.attributes,
                watermark=RecordedPRCWatermark(
                    self, point,
                    code=NativeLdpcPRC(point["code_length"]),
                    channel=RecordedPRCChannel(
                        self, options, point=point,
                        start_token_id=point.get("prc_start_token_id"),
                    ),
                    config=PRCWatermarkConfig(
                        burn_in_tokens=point["burn_in"], redundancy=point["redundancy"]
                    ),
                ),
            )
        if point["family"] == "greenlist":
            from attribute_based_watermarking.greenlist import GreenlistWatermarkConfig
            return AttributeBasedWatermark(
                attributes=self.attributes,
                watermark=RecordedGreenlistWatermark(
                    self, point, config=GreenlistWatermarkConfig(
                        gamma=point["greenlist_gamma"], delta=point["greenlist_delta"],
                        seeding_scheme=point["greenlist_seeding"], z_threshold=point["greenlist_threshold"],
                    ),
                ),
            )
        if point["family"] != "synthid":
            raise ValueError(f"Unknown benchmark scheme: {point['family']!r}")
        from attribute_based_watermarking.synthid import (
            SynthIDWatermark,
            SynthIDWatermarkConfig,
        )

        return AttributeBasedWatermark(
            attributes=self.attributes,
            watermark=SynthIDWatermark(
                backend=RecordedSynthIDBackend(self, point),
                config=SynthIDWatermarkConfig(
                    depth=point["depth"], detection_threshold=point["threshold"]
                ),
            ),
        )

    def classify(self, text):
        with self.metadata.capture() as events:
            self.attributes.encode(text)
        encoded = next(
            event["payload"] for event in events
            if event.get("namespace") == "attributes" and event.get("name") == "encoded"
        )
        scores = next(
            event["payload"] for event in events
            if event.get("namespace") == "classifier" and event.get("name") == "scores"
        )
        return {
            **{key: encoded[key] for key in ("attributes", "labels", "scores", "modulus")},
            "reused": scores["reused"],
        }

    def pick_policy(self, prompt):
        scores = self.classifier.score(prompt, self.attributes.vocabulary)
        return max(scores, key=scores.get)

    def token_nll(self, prompt_ids, text):
        import torch

        text_ids = self.token_ids(text)
        if not text_ids:
            raise ValueError("token NLL requires a response with at least one token")
        if not prompt_ids:
            raise ValueError("token NLL requires at least one prompt token")
        with torch.inference_mode():
            input_ids = torch.tensor([prompt_ids + text_ids], device=self.model.device)
            logits = self.model.model(input_ids=input_ids, use_cache=False).logits
            return (
                torch.nn.functional.cross_entropy(
                    logits[0, len(prompt_ids) - 1 : -1].float(),
                    input_ids[0, len(prompt_ids) :],
                    reduction="none",
                )
                .cpu()
                .tolist()
            )

    def token_ids(self, text):
        return self.model.encode(text, add_special_tokens=False)

    def capture_baselines(self, texts, options):
        trials = self.metadata.context["trial_ids"]
        if "batch_index" in self.metadata.context:
            trials = [trials[self.metadata.context["batch_index"]]]
        for trial, text in zip(trials, texts, strict=True):
            with self.metadata.scope(trial_id=trial):
                response_id = self.metadata.record_response(
                    text,
                    role="baseline",
                    baseline_source="generation_baseline",
                    requested_tokens=options.max_new_tokens,
                    tokenize=self.token_ids,
                    tokenization_stage="baseline_tokenization",
                )
            self.baselines[trial] = text, response_id

    @staticmethod
    def raw_options(options, point):
        budget = options.max_new_tokens + point["raw_margin"]
        return replace(options, max_new_tokens=budget, min_new_tokens=point["raw_min_new_tokens"])

    def publish(self, raw_texts, options, role, raw_options):
        # Log every raw draw before stabilization can fail on an individual response.
        raw_settings = asdict(raw_options)
        for index, raw in enumerate(raw_texts):
            self.metadata.emit(
                "publication", "raw_response",
                {
                    "role": role,
                    "position": index,
                    "text": raw,
                    "options": raw_settings,
                },
            )
        texts = []
        for index, raw in enumerate(raw_texts):
            with self.stage("publication"):
                result = LiteralPrefixPublication().stabilize_prefix(
                    self.model,
                    self.token_ids(raw),
                    options.max_new_tokens,
                )
            self.metadata.emit(
                "publication", "published_response",
                {
                    "role": role,
                    "position": index,
                    "text": result.text,
                    "token_ids": list(result.token_ids),
                },
            )
            texts.append(result.text)
        return texts

    def controls(self, prompts, options, point):
        exact = point["publish_exact"]
        raw_options = self.raw_options(options, point) if exact else options
        texts = self.model.generate_batch(prompts, raw_options)
        return self.publish(texts, options, "control", raw_options) if exact else texts


def options_for(point):
    budget = point["token_budget"]
    return GenerationOptions(
        max_new_tokens=budget,
        min_new_tokens=point["min_new_tokens"],
        temperature=point["temperature"],
        top_k=point["top_k"],
        top_p=point["top_p"],
    )
