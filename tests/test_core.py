from __future__ import annotations

import hashlib
import unittest
from collections.abc import Sequence

from attribute_based_watermarking import AttributePolicy, GenerationOptions
from attribute_based_watermarking.attributes import (
    ClosedVocabularyAttributes,
    KeywordClassifier,
)
from attribute_based_watermarking.constraints import InnerProductCPRF
from attribute_based_watermarking.prc.base import BitChannel, PseudorandomCode
from attribute_based_watermarking.prc.scheme import (
    ComposedPRCWatermarkScheme,
    PRCWatermarkConfig,
)
from attribute_based_watermarking.prc.retokenization import (
    ExactPrefixRetokenizationDefense,
)
from attribute_based_watermarking.synthid.base import SynthIDBackend
from attribute_based_watermarking.synthid.scheme import (
    SynthIDAttributeWatermarkScheme,
    SynthIDWatermarkConfig,
)


class FakePRC(PseudorandomCode):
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
    def generate_baseline(self, prompt: str, options: GenerationOptions) -> str:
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


class DriftingCodec:
    """Greedy codec where decoding [1, 2] retokenizes as the single id 3."""

    _pieces = {1: "a", 2: "b", 3: "ab"}

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        del add_special_tokens
        output = []
        position = 0
        while position < len(text):
            if text.startswith("ab", position):
                output.append(3)
                position += 2
            elif text[position] == "a":
                output.append(1)
                position += 1
            elif text[position] == "b":
                output.append(2)
                position += 1
            else:
                raise ValueError(f"unexpected character: {text[position]!r}")
        return output

    def decode(self, token_ids: Sequence[int]) -> str:
        return "".join(self._pieces[int(token_id)] for token_id in token_ids)


class SchemeContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.attributes = ClosedVocabularyAttributes(
            KeywordClassifier(("medicine", "sports")), cutoff=0.5, tail_size=4
        )
        self.cprf = InnerProductCPRF()
        self.prompt = "A short explanation of medicine"

    def schemes(self):
        yield ComposedPRCWatermarkScheme(
            attributes=self.attributes,
            constrained_prf=self.cprf,
            code=FakePRC(),
            channel=FakeChannel(),
            config=PRCWatermarkConfig(burn_in_tokens=0, redundancy=1),
        )
        yield SynthIDAttributeWatermarkScheme(
            attributes=self.attributes,
            constrained_prf=self.cprf,
            backend=FakeSynthIDBackend(),
            config=SynthIDWatermarkConfig(depth=4, detection_threshold=0.7),
        )

    def test_shared_contract_authorizes_matching_attribute(self) -> None:
        for scheme in self.schemes():
            with self.subTest(type=type(scheme).__name__):
                master = scheme.keygen()
                detection_key = scheme.issue(
                    master, AttributePolicy.require("medicine")
                )
                generated = scheme.generate(master, self.prompt)
                result = scheme.detect(detection_key, generated.text)
                self.assertTrue(result.detected)

    def test_shared_contract_rejects_wrong_attribute_policy(self) -> None:
        for scheme in self.schemes():
            with self.subTest(type=type(scheme).__name__):
                master = scheme.keygen()
                detection_key = scheme.issue(master, AttributePolicy.require("sports"))
                generated = scheme.generate(master, self.prompt)
                result = scheme.detect(detection_key, generated.text)
                self.assertFalse(result.detected)

    def test_unknown_attribute_is_rejected_at_issue_time(self) -> None:
        scheme = next(self.schemes())
        master = scheme.keygen()
        with self.assertRaisesRegex(ValueError, "unknown required attribute"):
            scheme.issue(master, AttributePolicy.require("not-in-vocabulary"))

    def test_cprf_agrees_exactly_on_authorized_input(self) -> None:
        master = self.cprf.keygen(3)
        constrained = self.cprf.constrain(master, (1, 0, 0))
        authorized = (0, 7, 9)
        unauthorized = (1, 7, 9)
        self.assertEqual(
            self.cprf.evaluate(master, authorized),
            self.cprf.constrained_evaluate(constrained, authorized),
        )
        self.assertNotEqual(
            self.cprf.evaluate(master, unauthorized),
            self.cprf.constrained_evaluate(constrained, unauthorized),
        )

    def test_retokenization_defense_stabilizes_prefix_and_isolates_payload(self) -> None:
        codec = DriftingCodec()
        defense = ExactPrefixRetokenizationDefense()
        stabilized = defense.stabilize_prefix(codec, [1, 2] * 5, 3)
        self.assertEqual(len(stabilized.token_ids), 3)
        self.assertEqual(
            codec.encode(stabilized.text, add_special_tokens=False),
            list(stabilized.token_ids),
        )

        payload = "".join(codec.decode([token_id]) for token_id in [1, 2])
        self.assertEqual(payload, "ab")
        self.assertNotEqual(
            codec.encode(payload, add_special_tokens=False),
            [1, 2],
        )


if __name__ == "__main__":
    unittest.main()

