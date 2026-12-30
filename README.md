# Attribute-Based Watermarking

Research implementations of PRC and SynthID text watermarks with attribute-constrained detection keys. An attribute classifier derives topics from an initial unwatermarked response; the watermark uses those attributes to generate text and restrict which topic policies can detect it.

## Quick start

Use Python 3.11+ and [uv](https://docs.astral.sh/uv/). Run commands from the repository root.

```sh
uv run --extra models python examples/run_watermarks.py --scheme synthid
```

To run both PRC and SynthID, install a Rust toolchain and use the `full` extra:

```sh
uv run --extra full python examples/run_watermarks.py --scheme all
```

Model weights download on first use. Add `--classifier bge` to use the BGE reranker instead of the keyword classifier. See [the example](examples/run_watermarks.py) or pass `--help` for model, prompt, policy, and sampling options.

## Usage

`AttributeBasedWatermark` connects an attribute extractor to a regular watermark. This example uses SynthID:

```python
from attribute_based_watermarking import AttributeBasedWatermark, AttributePolicy
from attribute_based_watermarking.attributes import AttributeExtractor, KeywordClassifier
from attribute_based_watermarking.constraints import InnerProductCPRF
from attribute_based_watermarking.models import HuggingFaceLanguageModel
from attribute_based_watermarking.synthid import SynthIDWatermark, TransformersSynthIDBackend

model = HuggingFaceLanguageModel("distilgpt2")
watermark = SynthIDWatermark(backend=TransformersSynthIDBackend(model))
scheme = AttributeBasedWatermark(
    attributes=AttributeExtractor(
        vocabulary=("medicine", "sports"),
        classifier=KeywordClassifier(),
        constrained_prf=InnerProductCPRF(),
    ),
    watermark=watermark,
)

master_key = scheme.keygen()
detection_key = scheme.issue(master_key, AttributePolicy.require("medicine"))
generated = scheme.generate(master_key, "Explain recent advances in medicine.")
result = scheme.detect(detection_key, generated.text)
print(result.detected, result.score)
```

Both `PRCWatermark` and `SynthIDWatermark` also work independently through `keygen()`, `generate(key, prompt)`, and `detect(key, text)`. See [the example](examples/run_watermarks.py) for PRC construction. PRC emits a fixed burn-in plus repeated codeword; SynthID uses the requested generation budget.

These are research implementations: attribute drift between the initial and watermarked responses can affect detection. Preserve keys and `scheme.specification` together to reproduce compatible settings.

## Benchmarks

Inspect a plan without loading models, collect a run, then generate reports:

```sh
uv run python -m experiments.benchmarks.run plan --suite generic --scheme synthid
uv run --extra models python -m experiments.benchmarks.run run --suite generic --scheme synthid --output runs/generic
uv run python -m experiments.benchmarks.analyze report runs/generic --output reports/generic
```

Use `--scheme prc` or `--scheme all` with the `full` extra for PRC runs. Presets include `paper`, `comparison`, and SynthID studies; see [suite definitions](experiments/benchmarks/suites.py) and `python -m experiments.benchmarks.run --help` for settings. The `comparison` suite uses independent keys with separate calibration and held-out repetitions.

Raw runs contain `manifest.json` and `events.jsonl`. Reports include trial completion, detection rates, and run settings. Read detection rates alongside scoring coverage, especially for interrupted runs. Resume unfinished work with `--retry-from PATH`, the original plan options, and a fresh output directory.

### Google Colab

Use an L4 runtime for experiments. Open [PRC_Run_All_L4.ipynb](experiments/notebooks/PRC_Run_All_L4.ipynb) in Colab and run all cells for the PRC comparison benchmark. It saves checkpoints to Google Drive and downloads verified results when complete.

For other suites, [the Colab launcher](experiments/benchmarks/colab.py) provides checkpoint exports, and [the supervisor](experiments/benchmarks/supervise.py) manages remote runs through the authenticated Colab CLI. Both expose their options through `--help`.

## Development

- [src/attribute_based_watermarking/](src/attribute_based_watermarking/): watermark implementations, attributes, constraints, and model adapters.
- [native/prc/](native/prc/): Rust PRC extension.
- [experiments/benchmarks/](experiments/benchmarks/): collection, analysis, and prompt libraries.
- [tests/](tests/): regression tests.

```sh
uv run --extra full python -m unittest discover -s tests -v
cargo test --locked --manifest-path native/prc/Cargo.toml --lib
```

## Third-party components

- PRC: [Cloudflare Research's MIT-licensed implementation](https://github.com/cloudflareresearch/poc-watermark/tree/main/prc), with copyright headers retained in the native extension.
- SynthID: Hugging Face Transformers' implementation, based on Google DeepMind's Apache-2.0 SynthID Text reference implementation.
- Inner-product CPRF: [Sacha Servan-Schreiber's MIT-licensed research implementation](https://github.com/sachaservan/cprf).
