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

    def generate_reference(self, prompt: str, *, options=GenerationOptions()) -> str:
        return self.channel.generate_reference(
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
        code_seed = derive_bytes(key, b"prc/key", 32)
        code_key = self.code.keygen(code_seed)
        codeword = self.code.encode(code_key)
        channel_bits = tuple(
            bit for _ in range(self.config.redundancy) for bit in codeword
        )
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
        code_seed = derive_bytes(key, b"prc/key", 32)
        code_key = self.code.keygen(code_seed)
        channel_bit_count = self.code.code_length * self.config.redundancy
        recovery_options = {
            "burn_in_tokens": self.config.burn_in_tokens,
            "bit_count": channel_bit_count,
            "options": GenerationOptions(max_new_tokens=self.required_output_tokens),
        }
        raw = self.channel.recover(text, **recovery_options)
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

