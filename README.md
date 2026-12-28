# Attribute-Based Watermarking

Research implementations of attribute-gated text watermarking. PRC and SynthID
share an interface for generating text and issuing detection keys constrained
to a set of required topics.

## Repository layout

- `src/` contains the Python package and `native/prc/` contains the Rust extension.
- `experiments/benchmarks/` contains the benchmark CLI and prompt libraries.
  `runtime.py` orchestrates model runs; `adapters.py` records component activity.
- `examples/` contains a runnable example and `tests/` contains regression checks.
- `artifacts/` holds historical run bundles, source snapshots (including
  `legacy_benchmark_source.tar.gz`), replay assets, and
  one-off scripts from this checkout. It is Git-ignored, as are new outputs in
  `runs/` and `reports/`.

## Install and run

Use Python 3.11 or newer and install `uv` for the dependency-managed commands.
Run these commands from the repository root.

```sh
uv run --extra models python examples/run_watermarks.py --scheme synthid
uv run --extra full python examples/run_watermarks.py --scheme all
PYTHONPATH=src python -m unittest discover -s tests -v
```

The `models` extra installs Torch and Transformers. The `full` extra adds the
native PRC extension, which requires a Rust toolchain. Model-backed examples
download weights on first use. Use `--classifier bge` for the BGE reranker or
`--help` for model, prompt, policy, and sampling options.

Run the native unit tests with `cargo test --locked --manifest-path native/prc/Cargo.toml --lib`.

## Code organization

- `types.py`: shared policies, sampling options, and results.
- `watermark.py`: the regular `Watermark` contract.
- `attribute_watermark.py`: `AttributeWatermarkBase` and the concrete
  `AttributeBasedWatermark` connector.
- `configuration.py`: component descriptions and `WatermarkKey` envelopes.
- `prc/` and `synthid/`: regular watermark implementations and their components.
- `attributes/`, `constraints/`, and `models/`: independent supporting components.

Shared types and main contracts are exported from `attribute_based_watermarking`.
The former `api.py` and `connector.py` imports have moved to the modules above.
`AttributeBasedWatermarkScheme` is now `AttributeWatermarkBase`; `SchemeKey` is
now `WatermarkKey`. Their serialized key fields are unchanged.
Reference-generation methods are now `generate_reference` and
`generate_reference_batch`; benchmark baseline field names remain unchanged.

## Regular watermarks and attribute integration

`Watermark` is the shared parent of `PRCWatermark` and `SynthIDWatermark`.
Both accept one pseudorandom byte key in `generate(key, prompt)` and
`detect(key, text)` and derive their internal keys themselves. Use `keygen()`
to create a regular watermark key. Regular generation does not classify text
or generate an attribute reference.

```python
from attribute_based_watermarking import AttributeBasedWatermark
from attribute_based_watermarking.synthid import SynthIDWatermark

watermark = SynthIDWatermark(backend=backend)
key = watermark.keygen()
generated = watermark.generate(key, prompt)
result = watermark.detect(key, generated.text)

scheme = AttributeBasedWatermark(attributes=attributes, watermark=watermark)
```

`PRCWatermark(code=code, channel=channel)` connects through the same interface.
The connector owns reference generation, attribute extraction, policy issuance,
and constrained detection. It supplies the extractor's bytes directly to the
regular watermark. Batch methods accept one byte key per input, allowing the
connector to preserve SynthID's batched model calls.

Use `AttributeBasedWatermark(attributes=attributes, watermark=watermark)` for
either family. Pass backend, code, channel, and watermark configuration to the
regular watermark constructor. The former family-specific attribute scheme
classes have been removed. Existing detection bundles retain their configuration
format and key envelopes. Access PRC output length through
`scheme.watermark.required_output_tokens`.

## Attribute watermark API

`AttributeExtractor` owns an ordered attribute vocabulary, a classifier, and its
constrained PRF. It is concrete and implements classification and encoding.
Classifiers receive the vocabulary for each `score(text, vocabulary)`
call and can be reused across extractors with different vocabularies.

```python
from attribute_based_watermarking.attributes import (
    AttributeExtractor,
    KeywordClassifier,
)
from attribute_based_watermarking.constraints import InnerProductCPRF

attributes = AttributeExtractor(
    vocabulary=("medicine", "sports"),
    classifier=KeywordClassifier(),
    constrained_prf=InnerProductCPRF(),
)
```

Pass the extractor as `attributes=` and the regular watermark as `watermark=`
to `AttributeBasedWatermark`.
The shared extractor handles key generation, policy issuance, and evaluation.
`extract(master_key, text)` and `constrained_extract(detection_key, text)` return
only CPRF bytes. `GeneratedText` contains only `text`; `DetectionResult` contains
only `detected` and `score`. Attribute vectors, labels, classifier scores, and
other diagnostics are emitted through the shared metadata recorder.
Scheme specifications include the vocabulary, classifier, and CPRF under the
extractor settings. Recreate schemes and keys together when changing these settings.
The offline bundle loader accepts historical extractor names and layouts
and migrates verified detection keys to the equivalent current settings.

See [the runnable example](examples/run_watermarks.py) for construction. For a
configured `AttributeBasedWatermark`, issue a key for the topics the
detector should require.

```python
from attribute_based_watermarking import AttributePolicy, GenerationOptions

master_key = scheme.keygen()
detection_key = scheme.issue(master_key, AttributePolicy.require("medicine"))
generated = scheme.generate(master_key, prompt, options=GenerationOptions())
result = scheme.detect(detection_key, generated.text)
```

`generate_batch` and `detect_batch` keep input order and share one key across
the call. Batch size can affect sampling. PRC publishes
`scheme.watermark.required_output_tokens`, the burn-in plus the full repeated codeword.
SynthID uses the requested generation budget. Detection raises `ValueError`
when a text is too short or has no usable scoring context.
PRC uses the tokenizer's BOS token for prompt-free replay. Set
`--prc-start-token-id` explicitly for models without a BOS token. Generation
fails if the fixed burn-in cannot be published or the requested sampling
support has no viable payload token.

Persist the complete key envelope and `scheme.specification` so you can
reconstruct compatible settings. Scheme fingerprints detect accidental
configuration mismatches. Pin model and classifier revisions when you need
reproducible weights and tokenizers. These schemes are experimental. Attribute
drift between reference and generated text can affect detection.

### Metadata recording

Use one recorder around an operation. Nested components get the same recorder
through `get_metadata()`; metadata is never read by watermark algorithms as an
input. Without an active recorder, diagnostics are discarded.

```python
from attribute_based_watermarking import MetadataRecorder

recorder = MetadataRecorder()
with recorder.scope(trial_id="example"), recorder.capture() as events:
    generated = scheme.generate(master_key, prompt)
    result = scheme.detect(detection_key, generated.text)

# Logging and analysis consume events separately from functional results.
attribute_events = [
    event for event in events
    if event.get("namespace") == "attributes" and event.get("name") == "encoded"
]
```

A recorder also accepts a sink, such as `MetadataRecorder(events.append)`.
`scope()` attaches context, `timing()` records stages and durations, and `emit()`
records versioned component events. Context is local to each execution context;
batch events include a row index. Event payloads are detached JSON snapshots,
and built-in events exclude keys and CPRF output bytes.

The benchmark `BundleWriter` is the same recorder with an `events.jsonl` sink.
Benchmark logging captures attribute events and links them to response and
detection records. The existing bundle and report formats remain supported.
Logging errors propagate; computation does not retry after a logging failure.

### Offline SynthID detection

For the included keyword classifier, save a private detection bundle alongside
the original output text.

```python
from attribute_based_watermarking.synthid import (
    load_detection_bundle,
    save_detection_bundle,
)

save_detection_bundle(scheme, detection_key, "saved-detector")
restored_scheme, restored_key = load_detection_bundle("saved-detector")
result = restored_scheme.detect(restored_key, generated.text)
```

The bundle includes the detection key, scheme settings, and exact tokenizer
files. The loader checks the stored digests and requires matching Unicode and
tokenizer library versions. Detection can run offline without model weights.

## Benchmarks

Use `plan` to inspect resolved settings and trial IDs without loading a model,
`run` to collect a raw bundle, and `analyze` to build tables from saved data.
The CLI lists presets and options with `--help`.

```sh
python -m experiments.benchmarks.run plan --suite paper --scheme synthid
uv run --extra models python -m experiments.benchmarks.run run \
  --suite generic --scheme synthid --output runs/generic
python -m experiments.benchmarks.analyze report runs/generic --output reports/generic
```

The `paper` suite adapts the paper protocol with reconstructed repeat counts.
Use `--prompt-library NAME_OR_JSON` to supply a built-in library or a JSON file
with an ordered `cases` array. Each case needs an `id` and a `prompt`, with
optional `targets` and `source`. Use the included
[paper prompt library](experiments/benchmarks/prompt_libraries/paper.json) as a
reference.

Use `--prompt-library vocabulary-essays` to generate one essay prompt per
attribute in the suite's vocabulary, in vocabulary order. Prompts request about
three words per four required output tokens (rounded up), a heuristic rather
than a token-length guarantee. PRC includes burn-in and all codeword repetitions;
SynthID uses the condition's token budget. For natural-length conditions without
a token budget, the target uses the larger of the suite's largest minimum output
length and the nominal burn-in plus repeated codeword length. This keeps prompts
identical across the minimum-length comparison. Each condition records its resolved
prompts in the plan. `--cases` still caps the generated library when requested.
For example:

```sh
python -m experiments.benchmarks.run plan --suite paper --scheme all \
  --prompt-library vocabulary-essays --experiment tpr
```

Raw bundles contain `manifest.json` and `events.jsonl`. For current runs, start with
`completeness.csv` for coverage and run status, `conditions.csv` for protocol
and environment, and `analysis.json` for provenance. Analysis runs locally
without model dependencies. Use `compare` for side-by-side runs, `--legacy-paper`
for older paper directories with `runs.jsonl`, or `--plots` with the analysis
extra for SVG figures.

Each SynthID detection saves just two detector scores: `score` (unweighted mean)
and `weighted_mean_score` (reference weights decreasing linearly from 10 to 1).
These are saved for watermarked texts and every evaluated baseline/policy pair.
The existing trial, response, policy, baseline-source and warmup labels identify
which result each score belongs to. Original-generation-key diagnostics, when
requested, also contain both scores.

Model/tokenizer identifiers, immutable revisions, tokenizer implementation,
package versions and source commit/checksum identify the run. Benchmarks do not
save private keys, per-token evidence, masks, layer totals, or tokenizer/source
snapshots. Layer totals are computed transiently to obtain the two scores.

Compare scores and change cutoffs without loading models or regenerating text:

```sh
PYTHONPATH=src python -m experiments.benchmarks.replay runs/generic \
  --mean-cutoff 0.52 --weighted-cutoff 0.55 --output synthid-detectors.csv
```

Exports/checkpoints contain the manifest and event log. Retried runs also retain
parent manifests/logs under `parents/` for inherited completed trials. Older
runs without weighted scores export a blank weighted score; the comparison does
not infer it from their unweighted score. Existing historical files are unchanged.

Point the analyzer at a raw run directory under `artifacts/` to rebuild its
tables. For historical launchers that depend on a prior code layout, use the
run's saved source snapshot. Historical checksum manifests describe the original
artifacts, including archived narrative reports.

Collection stops at the first failed operation. A partial bundle retains the
observations already written and records the failure. Batch errors propagate
without a scalar retry. A batch method defined as an ordered series of scalar
calls uses that execution mode from the start.

The Hugging Face adapter uses EOS for masked padding when a tokenizer has no
PAD token. Prompt formatting can remove a duplicated BOS only after checking
that the resulting input IDs match the chat template exactly.

### Colab L4 and recovery

Use a Colab L4 runtime for experiments unless a different runtime was requested.
Run the launcher from the same checkout or source snapshot, with Torch,
Transformers and model access. Install `./native/prc` into the runtime before
launching a PRC run. Store exports on persistent storage. Outside a Git
checkout, pass `--source-archive` to record its identifying checksum in the bundle.

```sh
python -m experiments.benchmarks.colab \
  --output /content/runs/paper-smoke \
  --exports /content/drive/MyDrive/benchmark-exports \
  -- --suite paper --scheme synthid --experiment matrix --cases 2 --repeats 1
```

Download the archive and its matching `.sha256` file. To retry an interrupted
checkpoint, unpack it and pass its directory to `run --retry-from` with the
original plan options and a fresh output path. A retried key group can contain
previously completed cases.

```sh
python -m experiments.benchmarks.transfer unpack paper-smoke.tar.gz runs/paper-smoke
python -m experiments.benchmarks.analyze report runs/paper-smoke --output reports/paper-smoke
```

## Third-party components

- The native Rust extension retains the Cloudflare Research copyright headers. Its `LdpcCode` instances own their code parameters. Import PEM keys using the original settings because the PEM format omits them. [MIT-licensed Cloudflare PRC implementation](https://github.com/cloudflareresearch/poc-watermark/tree/main/prc)
- The SynthID adapter calls the implementation shipped by Hugging Face Transformers, which is based on Google DeepMind's Apache-2.0 SynthID Text reference implementation.
- The inner-product CPRF follows the random-oracle construction from Sacha Servan-Schreiber's research implementation. [MIT-licensed CPRF repository](https://github.com/sachaservan/cprf)
