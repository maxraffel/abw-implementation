"""Run PRC, SynthID, and KGW through the shared attribute watermark connector."""

from __future__ import annotations

import argparse

from attribute_based_watermarking import AttributeBasedWatermark, AttributePolicy, GenerationOptions
from attribute_based_watermarking.attributes import (
    BGERerankerClassifier,
    AttributeExtractor,
    DEFAULT_VOCABULARY,
    KeywordClassifier,
)
from attribute_based_watermarking.constraints import InnerProductCPRF
from attribute_based_watermarking.greenlist import GreenlistWatermark, GreenlistWatermarkConfig
from attribute_based_watermarking.models import HuggingFaceLanguageModel
from attribute_based_watermarking.prc import (
    BalancedPartitionChannel,
    PRCWatermark,
    NativeLdpcPRC,
    PRCWatermarkConfig,
)
from attribute_based_watermarking.synthid import (
    SynthIDWatermark,
    SynthIDWatermarkConfig,
    TransformersSynthIDBackend,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scheme", choices=("prc", "synthid", "greenlist", "all"), default="all")
    parser.add_argument("--model", default="distilgpt2")
    parser.add_argument(
        "--model-revision",
        help="Model/tokenizer revision; pin a commit for reproducibility",
    )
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
    parser.add_argument(
        "--prc-start-token-id", type=int,
        help="Explicit PRC context start token for tokenizers without a BOS token",
    )
    parser.add_argument("--prc-redundancy", type=int, default=3)
    parser.add_argument("--burn-in", type=int, default=50)
    parser.add_argument("--synthid-depth", type=int, default=28)
    parser.add_argument("--synthid-threshold", type=float, default=0.52)
    parser.add_argument("--greenlist-gamma", type=float, default=0.25)
    parser.add_argument("--greenlist-delta", type=float, default=2.0)
    parser.add_argument("--greenlist-seeding", choices=("selfhash", "lefthash"), default="selfhash")
    parser.add_argument("--greenlist-threshold", type=float, default=4.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    classifier = (
        BGERerankerClassifier(device=args.device)
        if args.classifier == "bge"
        else KeywordClassifier()
    )
    attributes = AttributeExtractor(
        DEFAULT_VOCABULARY, classifier, InnerProductCPRF()
    )
    language_model = HuggingFaceLanguageModel(
        args.model, device=args.device, dtype=args.dtype, revision=args.model_revision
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
        schemes["prc"] = AttributeBasedWatermark(
            attributes=attributes,
            watermark=PRCWatermark(
                code=NativeLdpcPRC(args.prc_length),
                channel=BalancedPartitionChannel(
                    language_model,
                    partition_options=options,
                    start_token_id=args.prc_start_token_id,
                ),
                config=PRCWatermarkConfig(
                    burn_in_tokens=args.burn_in,
                    redundancy=args.prc_redundancy,
                ),
            ),
        )
    if args.scheme in ("synthid", "all"):
        schemes["synthid"] = AttributeBasedWatermark(
            attributes=attributes,
            watermark=SynthIDWatermark(
                backend=TransformersSynthIDBackend(language_model),
                config=SynthIDWatermarkConfig(
                    depth=args.synthid_depth,
                    detection_threshold=args.synthid_threshold,
                ),
            ),
        )

    if args.scheme in ("greenlist", "all"):
        schemes["greenlist"] = AttributeBasedWatermark(
            attributes=attributes,
            watermark=GreenlistWatermark(
                language_model,
                config=GreenlistWatermarkConfig(
                    gamma=args.greenlist_gamma,
                    delta=args.greenlist_delta,
                    seeding_scheme=args.greenlist_seeding,
                    z_threshold=args.greenlist_threshold,
                ),
            ),
        )

    for name, scheme in schemes.items():
        print(f"\n=== {name} ===")
        print(f"settings_fingerprint={scheme.fingerprint}")
        if isinstance(scheme.watermark, PRCWatermark):
            print(f"required_output_tokens={scheme.watermark.required_output_tokens}")
        master_key = scheme.keygen()
        detection_key = scheme.issue(master_key, policy)
        generated = scheme.generate(master_key, args.prompt, options=options)
        result = scheme.detect(detection_key, generated.text)
        print(generated.text)
        print(f"detected={result.detected} score={result.score}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
