"""Run the PRC and CPRF-keyed SynthID schemes through their shared API."""

from __future__ import annotations

import argparse

from attribute_based_watermarking import AttributePolicy, GenerationOptions
from attribute_based_watermarking.attributes import (
    BGERerankerClassifier,
    ClosedVocabularyAttributes,
    KeywordClassifier,
)
from attribute_based_watermarking.constraints import InnerProductCPRF
from attribute_based_watermarking.models import HuggingFaceLanguageModel
from attribute_based_watermarking.prc import (
    BalancedPartitionChannel,
    ComposedPRCWatermarkScheme,
    NativeLdpcPRC,
    PRCWatermarkConfig,
)
from attribute_based_watermarking.synthid import (
    SynthIDAttributeWatermarkScheme,
    SynthIDWatermarkConfig,
    TransformersSynthIDBackend,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scheme", choices=("prc", "synthid", "all"), default="all")
    parser.add_argument("--model", default="distilgpt2")
    parser.add_argument("--device")
    parser.add_argument("--dtype")
    parser.add_argument("--classifier", choices=("keyword", "bge"), default="keyword")
    parser.add_argument(
        "--prompt",
        default="Explain how software is changing modern medicine.",
    )
    parser.add_argument("--policy", nargs="*", default=["medicine"])
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--prc-length", type=int, default=100)
    parser.add_argument("--prc-redundancy", type=int, default=3)
    parser.add_argument("--burn-in", type=int, default=50)
    parser.add_argument("--synthid-depth", type=int, default=30)
    parser.add_argument("--synthid-threshold", type=float, default=0.55)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    classifier = (
        BGERerankerClassifier()
        if args.classifier == "bge"
        else KeywordClassifier()
    )
    attributes = ClosedVocabularyAttributes(classifier)
    cprf = InnerProductCPRF()
    language_model = HuggingFaceLanguageModel(
        args.model, device=args.device, dtype=args.dtype
    )
    options = GenerationOptions(
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
    )
    policy = AttributePolicy.require(*args.policy)

    schemes = {}
    if args.scheme in ("prc", "all"):
        schemes["prc"] = ComposedPRCWatermarkScheme(
            attributes=attributes,
            constrained_prf=cprf,
            code=NativeLdpcPRC(args.prc_length),
            channel=BalancedPartitionChannel(
                language_model,
                partition_options=options,
            ),
            config=PRCWatermarkConfig(
                burn_in_tokens=args.burn_in,
                redundancy=args.prc_redundancy,
            ),
        )
    if args.scheme in ("synthid", "all"):
        schemes["synthid"] = SynthIDAttributeWatermarkScheme(
            attributes=attributes,
            constrained_prf=cprf,
            backend=TransformersSynthIDBackend(language_model),
            config=SynthIDWatermarkConfig(
                depth=args.synthid_depth,
                detection_threshold=args.synthid_threshold,
            ),
        )

    for name, scheme in schemes.items():
        print(f"\n=== {name} ===")
        master_key = scheme.keygen()
        detection_key = scheme.issue(master_key, policy)
        generated = scheme.generate(master_key, args.prompt, options=options)
        result = scheme.detect(detection_key, generated.text)
        print(generated.text)
        print(f"attributes={generated.attributes}")
        print(f"detected={result.detected} score={result.score}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

