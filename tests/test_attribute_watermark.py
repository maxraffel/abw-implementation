from __future__ import annotations

from attribute_based_watermarking.attribute_watermark import AttributeBasedWatermark
import unittest
from collections.abc import Sequence
from unittest.mock import Mock

from attribute_based_watermarking import AttributePolicy, MetadataRecorder
from attribute_based_watermarking.attributes import (
    AttributeExtractor,
    KeywordClassifier,
)
from attribute_based_watermarking.constraints import InnerProductCPRF
from attribute_based_watermarking.prc.retokenization import (
    ExactPrefixRetokenizationDefense,
)
from attribute_based_watermarking.prc.watermark import (
    PRCWatermark,
    PRCWatermarkConfig,
)
from attribute_based_watermarking.synthid.watermark import (
    SynthIDWatermark,
    SynthIDWatermarkConfig,
)
from helpers import FakeChannel, FakePRC, FakeSynthIDBackend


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


class AttributeWatermarkTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cprf = InnerProductCPRF()
        self.attributes = AttributeExtractor(
            ("medicine", "sports"), KeywordClassifier(), self.cprf, cutoff=0.5, tail_size=4
        )
        self.prompt = "A short explanation of medicine"

    def schemes(self):
        yield AttributeBasedWatermark(
            attributes=self.attributes,
            watermark=PRCWatermark(
                code=FakePRC(),
                channel=FakeChannel(),
                config=PRCWatermarkConfig(burn_in_tokens=0, redundancy=1),
            ),
        )
        yield AttributeBasedWatermark(
            attributes=self.attributes,
            watermark=SynthIDWatermark(
                backend=FakeSynthIDBackend(),
                config=SynthIDWatermarkConfig(depth=4, detection_threshold=0.7),
            ),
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

    def test_prc_detection_majority_votes_repeated_bits(self) -> None:
        code = FakePRC()
        scheme = AttributeBasedWatermark(
            attributes=self.attributes,
            watermark=PRCWatermark(
                code=code,
                channel=FakeChannel(),
                config=PRCWatermarkConfig(burn_in_tokens=0, redundancy=3),
            ),
        )
        master = scheme.keygen()
        key = scheme.issue(master, AttributePolicy.require("medicine"))
        text = scheme.generate(master, self.prompt).text
        prefix, payload = text.rsplit("|bits=", 1)
        word = payload[:code.code_length]
        flipped = "".join(str(1 - int(bit)) for bit in word)
        for first, detected in ((word, True), (flipped, False)):
            with self.subTest(detected=detected):
                with MetadataRecorder().capture() as events:
                    result = scheme.detect(key, f"{prefix}|bits={first}{flipped}{word}")
                self.assertEqual(result.detected, detected)
                recovery = next(event["payload"] for event in events if event.get("name") == "recovery_summary")
                self.assertEqual(recovery["received_bits"], [int(bit) for bit in first])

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

    def test_retokenization_defense_stabilizes_prefix_and_isolates_payload(
        self,
    ) -> None:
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

    def test_retokenization_rejects_a_round_trip_that_changes_length(self):
        codec = Mock()
        codec.decode.side_effect = ["ab", "b"]
        codec.encode.side_effect = lambda text, **_: {"a": [1], "ab": [1, 2], "b": [2]}[text]
        defense = ExactPrefixRetokenizationDefense()
        with self.assertRaisesRegex(ValueError, "round trip changed"):
            defense.stabilize_prefix(codec, [4, 5], 2)


if __name__ == "__main__":
    unittest.main()
