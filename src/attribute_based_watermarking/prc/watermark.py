"""Regular PRC watermark, independent of attribute extraction."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace

from attribute_based_watermarking.types import DetectionResult, GeneratedText, GenerationOptions
from attribute_based_watermarking.configuration import component_spec
from attribute_based_watermarking.kdf import derive_bytes
from attribute_based_watermarking.metadata import get_metadata
from attribute_based_watermarking.watermark import Watermark
from attribute_based_watermarking.prc.base import BitChannel, PseudorandomCode


@dataclass(frozen=True)
class PRCWatermarkConfig:
    burn_in_tokens: int = 100
    redundancy: int = 1

    def __post_init__(self) -> None:
        if self.burn_in_tokens < 0:
            raise ValueError("burn_in_tokens must be non-negative")
        if self.redundancy < 1:
            raise ValueError("redundancy must be positive")


class PRCWatermark(Watermark):
    def __init__(
        self, *, code: PseudorandomCode, channel: BitChannel,
        config: PRCWatermarkConfig = PRCWatermarkConfig(),
    ) -> None:
        self.code = code
        self.channel = channel
        self.config = config

    @property
    def specification(self) -> dict[str, object]:
        return {
            "family": "prc",
            "config": asdict(self.config),
            "code": component_spec(self.code),
            "channel": component_spec(self.channel),
        }

    @property
    def required_output_tokens(self) -> int:
        return self.config.burn_in_tokens + self.code.code_length * self.config.redundancy

    def generate_baseline(self, prompt: str, *, options=GenerationOptions()) -> str:
        return self.channel.generate_baseline(
            prompt, replace(options, max_new_tokens=self.required_output_tokens)
        )

    def generate(
        self,
        key: bytes,
        prompt: str,
        *,
        options: GenerationOptions = GenerationOptions(),
    ) -> GeneratedText:
        exact_options = replace(
            options,
            max_new_tokens=self.required_output_tokens,
        )
        channel_bits = self._channel_bits(key)
        text = self.channel.embed(
            prompt,
            channel_bits,
            burn_in_tokens=self.config.burn_in_tokens,
            options=exact_options,
        )
        return GeneratedText(text=text)

    def detect(
        self, key: bytes, text: str
    ) -> DetectionResult:
        channel_bit_count = self.code.code_length * self.config.redundancy
        recovery_options = {
            "burn_in_tokens": self.config.burn_in_tokens,
            "bit_count": channel_bit_count,
            "options": GenerationOptions(max_new_tokens=self.required_output_tokens),
        }
        raw = self.channel.recover(text, **recovery_options)
        return self._detect_word(key, raw)

    def generate_baseline_batch(self, prompts, *, options=GenerationOptions()):
        return self.channel.generate_baseline_batch(
            prompts, replace(options, max_new_tokens=self.required_output_tokens))

    def _channel_bits(self, key):
        code_key = self.code.keygen(derive_bytes(key, b"prc/key", 32))
        codeword = self.code.encode(code_key)
        return tuple(bit for _ in range(self.config.redundancy) for bit in codeword)

    def generate_batch(self, keys, prompts, *, options=GenerationOptions()):
        if len(keys) != len(prompts):
            raise ValueError("each prompt must have a corresponding key")
        words = []
        for index, key in enumerate(keys):
            with get_metadata().scope(batch_index=index):
                words.append(self._channel_bits(key))
        texts = self.channel.embed_batch(prompts, words, burn_in_tokens=self.config.burn_in_tokens,
                                        options=replace(options, max_new_tokens=self.required_output_tokens))
        if len(texts) != len(prompts):
            raise ValueError("expected one watermarked text per prompt")
        return [GeneratedText(text=text) for text in texts]

    def detect_batch(self, keys, texts):
        if len(keys) != len(texts):
            raise ValueError("each text must have a corresponding key")
        words = self.channel.recover_batch(
            texts, burn_in_tokens=self.config.burn_in_tokens,
            bit_count=self.code.code_length * self.config.redundancy,
            options=GenerationOptions(max_new_tokens=self.required_output_tokens))
        if len(words) != len(texts):
            raise ValueError("expected one recovered word per text")
        results = []
        for index, (key, word) in enumerate(zip(keys, words, strict=True)):
            with get_metadata().scope(batch_index=index):
                results.append(self._detect_word(key, word))
        return results

    def _detect_word(self, key, raw):
        code_key = self.code.keygen(derive_bytes(key, b"prc/key", 32))
        received = self._majority_deinterleave(raw)
        detected = self.code.detect(code_key, received)
        get_metadata().emit("prc", "recovery_summary", {
            "received_bits": received,
            "received_bit_count": len(received),
            "redundancy": self.config.redundancy,
        })
        return DetectionResult(detected=detected)

    def _majority_deinterleave(self, raw: Sequence[int]) -> tuple[int, ...]:
        n = self.code.code_length
        redundancy = self.config.redundancy
        if len(raw) != n * redundancy:
            raise ValueError(f"expected {n * redundancy} channel bits, got {len(raw)}")
        return tuple(
            1
            if 2 * sum(int(raw[index + replica * n]) for replica in range(redundancy))
            > redundancy
            else 0
            for index in range(n)
        )

