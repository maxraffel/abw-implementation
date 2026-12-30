"""Lazy Hugging Face causal-LM adapter."""

from __future__ import annotations

from collections.abc import Sequence
from inspect import signature
from typing import TYPE_CHECKING, Any

from attribute_based_watermarking.types import GenerationOptions
from attribute_based_watermarking.models.base import TokenLanguageModel

if TYPE_CHECKING:
    from torch import Tensor


class HuggingFaceLanguageModel(TokenLanguageModel):
    def __init__(
        self,
        model_id: str,
        *,
        device: str | None = None,
        dtype: str | None = None,
        revision: str | None = None,
        device_map: Any | None = None,
    ) -> None:
        self.model_id = model_id
        self.requested_device = device
        self.dtype = dtype
        self.revision = revision
        self.device_map = device_map
        self._model = None
        self._tokenizer = None
        self._device = None

    @property
    def configuration(self) -> dict[str, object]:
        return {
            "model_id": self.model_id,
            "revision": self.revision,
            "device": self.requested_device,
            "dtype": self.dtype,
            **({"device_map": self.device_map} if self.device_map is not None else {}),
        }

    def _load(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoModelForCausalLM
        except ImportError as exc:
            raise RuntimeError(
                "HuggingFaceLanguageModel requires the 'models' optional dependencies"
            ) from exc
        device = self.requested_device
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        torch_dtype = None
        if self.dtype is not None:
            torch_dtype = {
                "fp16": torch.float16,
                "float16": torch.float16,
                "bf16": torch.bfloat16,
                "bfloat16": torch.bfloat16,
                "fp32": torch.float32,
                "float32": torch.float32,
            }.get(self.dtype.casefold())
            if torch_dtype is None:
                raise ValueError(f"unsupported dtype: {self.dtype}")
        self._load_tokenizer()
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_id, torch_dtype=torch_dtype, revision=self.revision,
            **({"device_map": self.device_map} if self.device_map is not None else {}),
        ).eval()
        if self.device_map is None:
            self._model = self._model.to(device)
        self._device = torch.device(device)

    @property
    def model(self) -> Any:
        self._load()
        return self._model

    @property
    def device(self) -> Any:
        self._load()
        return self._device

    def _load_tokenizer(self) -> None:
        if self._tokenizer is not None:
            return
        try:
            from transformers import AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("tokenization requires the 'models' optional dependencies") from exc
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_id, revision=self.revision
        )
        if self._tokenizer.pad_token_id is None:
            # EOS can fill masked padding positions without changing the vocabulary.
            self._tokenizer.pad_token_id = self._tokenizer.eos_token_id

    @property
    def tokenizer(self) -> Any:
        self._load_tokenizer()
        return self._tokenizer

    @property
    def vocab_size(self) -> int:
        return len(self.tokenizer)

    @property
    def bos_token_id(self) -> int:
        token_id = self.tokenizer.bos_token_id
        if token_id is None:
            raise ValueError("tokenizer has no BOS token; configure a PRC start token explicitly")
        return int(token_id)

    @property
    def eos_token_id(self) -> int | None:
        value = self.tokenizer.eos_token_id
        return None if value is None else int(value)

    def _generation_length(self, options: GenerationOptions) -> dict[str, int | None]:
        if options.max_new_tokens is None:
            return {
                "max_new_tokens": None,
                "max_length": self.model.config.get_text_config().max_position_embeddings,
                "min_new_tokens": options.min_new_tokens,
            }
        return {
            "max_new_tokens": options.max_new_tokens,
            "min_new_tokens": options.min_new_tokens,
        }

    def generate(
        self,
        prompt: str,
        options: GenerationOptions,
        *,
        watermarking_config: Any | None = None,
        logits_processor: Any | None = None,
    ) -> str:
        encoded = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        prompt_length = int(encoded["input_ids"].shape[1])
        output = self._generate_ids(encoded, options, watermarking_config, logits_processor)
        return self.decode(output[0, prompt_length:].tolist())

    def _generate_ids(
        self,
        encoded: Any,
        options: GenerationOptions,
        watermarking_config: Any | None,
        logits_processor: Any | None = None,
    ) -> Tensor:
        import torch

        if options.top_k > self.model.config.get_text_config().vocab_size:
            raise ValueError("top_k exceeds the model vocabulary size")
        kwargs: dict[str, Any] = {
            "do_sample": True,
            "num_beams": 1,
            "num_return_sequences": 1,
            **self._generation_length(options),
            "temperature": options.temperature,
            "top_p": options.top_p,
            "top_k": options.top_k,
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        if watermarking_config is not None:
            kwargs["watermarking_config"] = watermarking_config
        if logits_processor is not None:
            kwargs["logits_processor"] = logits_processor
        with torch.no_grad():
            return self.model.generate(**encoded, **kwargs)

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        encoded = self.tokenizer(text, add_special_tokens=add_special_tokens)
        return [int(value) for value in encoded["input_ids"]]

    def generate_batch(
        self,
        prompts: Sequence[str],
        options: GenerationOptions,
        *,
        watermarking_config: Any | None = None,
        logits_processor: Any | None = None,
    ) -> list[str]:
        if not prompts:
            return []
        if len(prompts) == 1:
            return [self.generate(
                prompts[0], options, watermarking_config=watermarking_config,
                logits_processor=logits_processor,
            )]
        tokenizer = self.tokenizer
        if tokenizer.pad_token_id is None:
            raise ValueError("batch generation requires a tokenizer with a PAD or EOS token")
        padding_side = tokenizer.padding_side
        try:
            tokenizer.padding_side = "left"
            encoded = tokenizer(
                list(prompts), padding=True, return_tensors="pt"
            ).to(self.device)
        finally:
            tokenizer.padding_side = padding_side
        prompt_width = int(encoded["input_ids"].shape[1])
        output = self._generate_ids(encoded, options, watermarking_config, logits_processor)
        return [self.decode(row[prompt_width:].tolist()) for row in output]

    def decode(self, token_ids: Sequence[int]) -> str:
        return self.tokenizer.decode(
            list(token_ids),
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )

    def next_token_probabilities(
        self, input_ids: Sequence[int], options: GenerationOptions
    ) -> Tensor:
        import torch

        ids = torch.tensor([list(input_ids)], dtype=torch.long, device=self.device)
        model = self.model
        forward_options = {"use_cache": False}
        if "logits_to_keep" in signature(model.forward).parameters:
            forward_options["logits_to_keep"] = 1
        with torch.no_grad():
            logits = model(input_ids=ids, **forward_options).logits[0, -1, :].float()
        return self._next_token_distribution(logits, options)

    @staticmethod
    def _next_token_distribution(logits: Tensor, options: GenerationOptions) -> Tensor:
        import torch

        logits = logits / options.temperature
        if options.top_k > 0:
            if options.top_k > logits.numel():
                raise ValueError("top_k exceeds the model vocabulary size")
            cutoff = torch.topk(logits, options.top_k).values[-1]
            logits = torch.where(
                logits < cutoff, torch.full_like(logits, -torch.inf), logits
            )
        if options.top_p < 1:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True)
            cumulative = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
            remove = cumulative > options.top_p
            remove[1:] = remove[:-1].clone()
            remove[0] = False
            logits[sorted_indices[remove]] = -torch.inf
        return torch.softmax(logits, dim=-1)

    def sample_token(self, probabilities: Tensor, allowed: Tensor | None = None) -> int:
        import torch

        probs = probabilities
        if allowed is not None:
            if allowed.shape != probs.shape:
                raise ValueError("sampling mask must match the probability vector")
            probs = torch.where(allowed, probs, torch.zeros_like(probs))
        total = probs.sum()
        if not torch.isfinite(total) or float(total.item()) <= 0:
            raise ValueError("token sampling requires finite, positive probability mass on the allowed support")
        probs = probs / total
        return int(torch.multinomial(probs, num_samples=1).item())
