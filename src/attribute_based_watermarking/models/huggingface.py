"""Lazy Hugging Face causal-LM adapter."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from attribute_based_watermarking.api import GenerationOptions
from attribute_based_watermarking.models.base import LanguageModel


class HuggingFaceLanguageModel(LanguageModel):
    def __init__(
        self,
        model_id: str,
        *,
        device: str | None = None,
        dtype: str | None = None,
    ) -> None:
        self.model_id = model_id
        self.requested_device = device
        self.dtype = dtype
        self._model = None
        self._tokenizer = None
        self._device = None

    def _load(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "HuggingFaceLanguageModel requires the 'models' optional dependencies"
            ) from exc
        device = self.requested_device or ("cuda" if torch.cuda.is_available() else "cpu")
        torch_dtype = None
        if self.dtype:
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
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        if self._tokenizer.pad_token_id is None:
            self._tokenizer.pad_token_id = self._tokenizer.eos_token_id
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_id, torch_dtype=torch_dtype
        ).eval().to(device)
        self._device = torch.device(device)

    @property
    def model(self) -> Any:
        self._load()
        return self._model

    @property
    def device(self) -> Any:
        self._load()
        return self._device

    @property
    def tokenizer(self) -> Any:
        self._load()
        return self._tokenizer

    @property
    def vocab_size(self) -> int:
        return int(len(self.tokenizer))

    @property
    def bos_token_id(self) -> int:
        token_id = self.tokenizer.bos_token_id
        if token_id is None:
            token_id = self.tokenizer.eos_token_id
        if token_id is None:
            token_id = self.tokenizer.pad_token_id
        if token_id is None:
            raise RuntimeError("tokenizer has no BOS, EOS, or PAD token")
        return int(token_id)

    @property
    def eos_token_id(self) -> int | None:
        value = self.tokenizer.eos_token_id
        return None if value is None else int(value)

    def generate(
        self,
        prompt: str,
        options: GenerationOptions,
        *,
        watermarking_config: Any | None = None,
    ) -> str:
        import torch

        encoded = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        prompt_length = int(encoded["input_ids"].shape[1])
        kwargs: dict[str, Any] = {
            "do_sample": True,
            "max_new_tokens": options.max_new_tokens,
            "temperature": options.temperature,
            "top_p": options.top_p,
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        if options.top_k > 0:
            kwargs["top_k"] = options.top_k
        if watermarking_config is not None:
            kwargs["watermarking_config"] = watermarking_config
        with torch.no_grad():
            output = self.model.generate(**encoded, **kwargs)
        generated_ids = output[0, prompt_length:].tolist()
        return self.decode(generated_ids)

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        encoded = self.tokenizer(text, add_special_tokens=add_special_tokens)
        return [int(value) for value in encoded["input_ids"]]

    def decode(self, token_ids: Sequence[int]) -> str:
        return self.tokenizer.decode(
            list(token_ids),
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )

    def next_token_probabilities(
        self, input_ids: Sequence[int], options: GenerationOptions
    ) -> Any:
        import torch

        ids = torch.tensor([list(input_ids)], dtype=torch.long, device=self.device)
        with torch.no_grad():
            logits = self.model(input_ids=ids).logits[0, -1, :].float()
        logits = logits / options.temperature
        if options.top_k > 0:
            cutoff = torch.topk(logits, min(options.top_k, logits.numel())).values[-1]
            logits = torch.where(logits < cutoff, torch.full_like(logits, -torch.inf), logits)
        if options.top_p < 1:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True)
            cumulative = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
            remove = cumulative > options.top_p
            remove[1:] = remove[:-1].clone()
            remove[0] = False
            logits[sorted_indices[remove]] = -torch.inf
        return torch.softmax(logits, dim=-1)

    def sample_token(self, probabilities: Any, allowed: Any | None = None) -> int:
        import torch

        probs = probabilities
        if allowed is not None:
            probs = torch.where(allowed, probs, torch.zeros_like(probs))
        total = probs.sum()
        if not torch.isfinite(total) or float(total.item()) <= 0:
            probs = probabilities
            total = probs.sum()
        probs = probs / total
        return int(torch.multinomial(probs, num_samples=1).item())

