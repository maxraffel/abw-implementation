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

    @property
    def special_token_ids(self) -> tuple[int, ...]:
        return tuple(getattr(self.tokenizer, "all_special_ids", ()))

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
        self, input_ids: Sequence[int], options: GenerationOptions, *, suppress_tokens: Sequence[int] = ()
    ) -> Tensor:
        import torch

        ids = torch.tensor([list(input_ids)], dtype=torch.long, device=self.device)
        model = self.model
        forward_options = {"use_cache": False}
        if "logits_to_keep" in signature(model.forward).parameters:
            forward_options["logits_to_keep"] = 1
        with torch.no_grad():
            logits = model(input_ids=ids, **forward_options).logits[0, -1, :].float()
        return self._next_token_distribution(logits, options, suppress_tokens=suppress_tokens)

    def token_batch(self):
        return _CachedTokenBatch(self)

    @staticmethod
    def _next_token_distribution(logits: Tensor, options: GenerationOptions, *, suppress_tokens=()) -> Tensor:
        import torch

        logits = logits / options.temperature
        if suppress_tokens:
            logits[..., list(suppress_tokens)] = -torch.inf
        if options.top_k > 0:
            if options.top_k > logits.shape[-1]:
                raise ValueError("top_k exceeds the model vocabulary size")
            cutoff = torch.topk(logits, options.top_k, dim=-1).values[..., -1:]
            logits = torch.where(
                logits < cutoff, torch.full_like(logits, -torch.inf), logits
            )
        if options.top_p < 1:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
            cumulative = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
            remove = cumulative > options.top_p
            remove[..., 1:] = remove[..., :-1].clone()
            remove[..., 0] = False
            logits = logits.masked_fill(torch.zeros_like(remove).scatter(-1, sorted_indices, remove), -torch.inf)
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


class _CachedTokenBatch:
    """Left-padded causal prediction with separate, append-only KV state per batch.

    Paused rows append masked cache slots and retain their last predictions.
    A rewind, replacement, or change in row count discards the cache and prefills
    the supplied contexts together. Padding never advances logical token positions.
    """

    def __init__(self, language_model):
        self.language_model = language_model
        self.rows = None
        self.past = None
        self.mask = None
        self.logits = None
        self.keep_last = "logits_to_keep" in signature(language_model.model.forward).parameters

    def probabilities(self, contexts, options, *, suppress_tokens=()):
        import torch

        rows = tuple(tuple(row) for row in contexts)
        if not rows:
            return []
        if any(not row for row in rows):
            raise ValueError("token prediction requires nonempty contexts")
        lm = self.language_model
        if rows != self.rows:
            append = (self.past is not None and self.rows is not None
                      and len(rows) == len(self.rows)
                      and all(row == old or (len(row) == len(old) + 1 and row[:-1] == old)
                              for row, old in zip(rows, self.rows, strict=True)))
            if append:
                advanced = torch.tensor([[row != old] for row, old in zip(rows, self.rows, strict=True)],
                                        dtype=torch.bool, device=lm.device)
                ids = torch.tensor([[row[-1] if row != old else (lm.tokenizer.pad_token_id or 0)]
                                    for row, old in zip(rows, self.rows, strict=True)],
                                   dtype=torch.long, device=lm.device)
                mask = torch.cat([self.mask, advanced.long()], dim=1)
                positions = mask.long().cumsum(-1)[:, -1:] - 1
            else:
                width = max(map(len, rows))
                pad = lm.tokenizer.pad_token_id
                if pad is None and any(len(row) != width for row in rows):
                    raise ValueError("batch prediction requires a PAD or EOS token")
                ids = torch.tensor([([pad or 0] * (width - len(row)) + list(row)) for row in rows],
                                   dtype=torch.long, device=lm.device)
                mask = torch.tensor([[0] * (width - len(row)) + [1] * len(row) for row in rows],
                                    dtype=torch.long, device=lm.device)
                positions = (mask.cumsum(-1) - 1).clamp_min(0)
                self.past = None
            kwargs = {"attention_mask": mask, "position_ids": positions, "use_cache": True}
            if self.past is not None:
                kwargs["past_key_values"] = self.past
            if self.keep_last:
                kwargs["logits_to_keep"] = 1
            with torch.no_grad():
                output = lm.model(input_ids=ids, **kwargs)
            self.past = output.past_key_values
            self.mask = mask
            self.rows = rows
            logits = output.logits[:, -1, :].float()
            self.logits = torch.where(advanced, logits, self.logits) if append else logits
        return lm._next_token_distribution(self.logits, options, suppress_tokens=suppress_tokens)
