"""Dependency-free watermark components shared by regression tests."""

import hashlib
from collections.abc import Sequence

from attribute_based_watermarking import AttributeBasedWatermark, GenerationOptions
from attribute_based_watermarking.attributes import AttributeExtractor, KeywordClassifier
from attribute_based_watermarking.constraints import InnerProductCPRF
from attribute_based_watermarking.models import TextGenerator
from attribute_based_watermarking.prc import PRCWatermark
from attribute_based_watermarking.prc.base import BitChannel, PseudorandomCode
from attribute_based_watermarking.synthid import SynthIDWatermark
from attribute_based_watermarking.synthid.base import SynthIDBackend


class FakePRC(PseudorandomCode):
    @property
    def configuration(self):
        return {}

    @property
    def code_length(self) -> int:
        return 32

    def keygen(self, seed: bytes) -> bytes:
        return seed

    def encode(self, key: bytes) -> tuple[int, ...]:
        digest = hashlib.sha256(key).digest()
        return tuple((digest[index // 8] >> (index % 8)) & 1 for index in range(32))

    def detect(self, key: bytes, word: Sequence[int]) -> bool:
        return tuple(word) == self.encode(key)


class FakeChannel(BitChannel):
    @property
    def configuration(self):
        return {}

    def generate_reference(self, prompt: str, options: GenerationOptions) -> str:
        del options
        return prompt

    def embed(
        self,
        prompt: str,
        bits: Sequence[int],
        *,
        burn_in_tokens: int,
        options: GenerationOptions,
    ) -> str:
        del burn_in_tokens, options
        return f"{prompt}|bits={''.join(str(int(bit)) for bit in bits)}"

    def recover(
        self,
        text: str,
        *,
        burn_in_tokens: int,
        bit_count: int,
        options: GenerationOptions,
    ) -> tuple[int, ...]:
        del burn_in_tokens, options
        payload = text.rsplit("|bits=", 1)[1]
        return tuple(int(bit) for bit in payload[:bit_count])


class FakeSynthIDBackend(SynthIDBackend):
    @property
    def configuration(self):
        return {}

    def generate(
        self,
        prompt: str,
        keys: Sequence[int] | None,
        options: GenerationOptions,
    ) -> str:
        del options
        if keys is None:
            return prompt
        return f"{prompt}|synthid={keys[0]}"

    def score(self, text: str, keys: Sequence[int]) -> float:
        return 0.9 if text.endswith(f"|synthid={keys[0]}") else 0.5


def make_attribute_watermark(family, vocabulary=("medicine", "sports"), cutoff=0.5):
    components = dict(
        attributes=AttributeExtractor(
            vocabulary, KeywordClassifier(), InnerProductCPRF(), cutoff=cutoff
        ),
    )
    if family == "prc":
        return AttributeBasedWatermark(
            **components,
            watermark=PRCWatermark(
                code=FakePRC(),
                channel=FakeChannel(),
            ),
        )
    return AttributeBasedWatermark(
        **components,
        watermark=SynthIDWatermark(
            backend=FakeSynthIDBackend(),
        ),
    )



class PlainGenerator(TextGenerator):
    @property
    def configuration(self):
        return {}

    def generate(self, prompt, options):
        return prompt


