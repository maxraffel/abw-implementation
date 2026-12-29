# Attribute-Based Watermarking

Research implementations of attribute-gated text watermarking. PRC, SynthID, and KGW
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
- `prc/`, `synthid/`, and `greenlist/`: regular watermark implementations and their components.
- `attributes/`, `constraints/`, and `models/`: independent supporting components.

Shared types and main contracts are exported from `attribute_based_watermarking`.
The former `api.py` and `connector.py` imports have moved to the modules above.
`AttributeBasedWatermarkScheme` is now `AttributeWatermarkBase`; `SchemeKey` is
now `WatermarkKey`. Their serialized key fields are unchanged.
Baseline-generation methods are `generate_baseline` and
`generate_baseline_batch`.

## Regular watermarks and attribute integration

`Watermark` is the shared parent of `PRCWatermark`, `SynthIDWatermark`, and
`GreenlistWatermark`. All accept one pseudorandom byte key in `generate(key, prompt)` and
`detect(key, text)` and derive their internal keys themselves. Use `keygen()`
to create a regular watermark key. Regular generation does not classify text
or generate a baseline for attribute extraction.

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
The connector owns baseline generation, attribute extraction, policy issuance,
and constrained detection. It supplies the extractor's bytes directly to the
regular watermark. Batch methods accept one byte key per input, allowing the
connector to preserve SynthID's batched model calls.

Use `AttributeBasedWatermark(attributes=attributes, watermark=watermark)` for
any family. Pass backend, code, channel, and watermark configuration to the
regular watermark constructor. The former family-specific attribute scheme
classes have been removed. Existing detection bundles retain their configuration
format and key envelopes. Access PRC output length through
`scheme.watermark.required_output_tokens`.

### KGW greenlist watermark

`GreenlistWatermark` wraps the KGW authors' extended processor and detector at
commit `82922516930c02f8aa322765defdb5863d07a00e`. Install the `greenlist` extra
(or `full`) for Torch, Transformers, and SciPy.

```python
from attribute_based_watermarking.greenlist import GreenlistWatermark

watermark = GreenlistWatermark(language_model)
scheme = AttributeBasedWatermark(attributes=attributes, watermark=watermark)
```

Defaults follow the authors' recommendations: SelfHash, `gamma=0.25`,
`delta=2.0`, and repeated n-grams counted once. `DetectionResult.score` is the
KGW z-score; detection requires a score strictly greater than 4 by default.
`GreenlistWatermarkConfig` also supports `lefthash` for the original one-token
context scheme. Byte keys are expanded into the KGW hash key using the shared
domain-separated key helper. Generation applies the authors' logits processor
before temperature, top-k, and top-p. Batches use ordered scalar calls.

```sh
uv run --extra greenlist python examples/run_watermarks.py --scheme greenlist
```

SelfHash prompts need at least four tokens of context. Detection needs at least
five published tokens and uses only the tokenizer, not model weights. Preserve
the same Torch RNG device type, compatible library versions, tokenizer revision,
and watermark settings for generation and detection. Optional KGW text
normalizers are disabled. Attribute drift between the baseline and watermarked
response can change the extracted key, as with the other watermark families.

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
The baseline is the initial unwatermarked generation classified to obtain the
attributes used for watermarked generation.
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
drift between baseline and watermarked text can affect detection.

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

Greenlist is available through `--scheme greenlist` and included in `--scheme all`.
Its benchmark adapter batches distinct KGW keys per row and applies the authors'
logits processor before temperature and sampling filters.

The `comparison` suite reproduces the protocol of the last large SynthID essay
run: pinned Qwen2.5-7B and BGE checkpoints, the same three combined-topic prompts,
128 fresh independent-key pairs per prompt and scheme, 400 published tokens,
top-k 40, top-p 0.95, and temperature 1. Baselines, SynthID, and Greenlist use
464-token raw draws; PRC emits its fixed 400-token burn-in and codeword directly.
SynthID depth
is 23; Greenlist defaults to SelfHash, gamma 0.25, delta 2, and z > 4; PRC uses
a 100-token burn-in and a 100-bit code repeated three times. The PRC context
start is explicitly Qwen's token 151645. Every pair is scored under the five
singleton policies and the unconstrained policy. Generation baselines serve as
paired unwatermarked controls. Original embedding-key diagnostics are retained.

The first 32 repetitions per prompt are calibration; the remaining 96 are
held out. Thresholds are recorded before evaluation generation starts. Selection
uses calibration intended-policy detections against equally weighted non-target
and unwatermarked attribute decisions. PRC retains its native boolean decision.
The comparison exporter includes both fixed-cutoff full-cohort results and
calibration-selected held-out results, without fitting thresholds to held-out data.

```sh
python -m experiments.benchmarks.run plan --suite comparison --scheme all
python -m experiments.benchmarks.comparison runs/comparison/raw --output reports/comparison
```

Comparison defaults are BF16 and batches of eight, matching the historical L4
run. For T4, explicitly use `--dtype fp16 --stream-weights --classifier-device cpu`
and batch limits that pass a memory pilot, for example
`--generation-batch-size 1 --baseline-batch-size 1 --detection-batch-size 1`.
`--stream-weights` uses Accelerate to load weights directly onto the selected
device without first materializing a full CPU model. These hardware, precision,
classifier placement, and batch changes are recorded and should be distinguished
from the historical L4 run. The Colab launcher and supervisor accept `--gpu T4`;
their default remains L4. The three repeated prompts are a controlled comparison,
not evidence of performance across a broad prompt distribution.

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

### Explicit execution settings

Every resolved condition in `plan` contains its execution settings. Suites supply
presets in `experiments/benchmarks/suites.py`; individual conditions can override
any execution setting. Shared views require matching execution/detector settings.
The collector and adapters use those
settings directly. Selecting `--scheme all` preserves each method's standalone
protocol. The paper preset uses independent controls for both methods.

| Setting / CLI flag | Meaning |
| --- | --- |
| `--token-budget`, `--min-new-tokens` | Ordinary generation maximum and minimum; a minimum of zero permits early EOS. Natural-length suites use a null maximum. |
| `--publish-exact` / `--no-publish-exact` | Publish a stabilized prefix of exactly the token budget for ordinary model draws. This does not set a minimum generation length. |
| `--raw-margin`, `--raw-min-new-tokens` | Extra maximum tokens and the independently chosen minimum for draws used by exact publication. These settings apply only when exact publication is enabled. |
| `--baseline-sources independent generation_baseline` | Select either or both controls. The generation baseline is the initial text classified to derive attributes for watermarked generation. Each control retains its own detection metrics. |
| `--reuse-baselines` / `--no-reuse-baselines` | Reuse compatible independent controls across conditions, separately from selecting their source. Controls selected as `generation_baseline` use that trial's own initial baseline. |
| `--generation-batch-size`, `--baseline-batch-size`, `--detection-batch-size` | Independent batch limits for generation (including its baseline pass), independent controls, and detection. |
| `--key-group-size N` or `all` | Trials sharing one master key, independently of batch sizes. Key groups remain separated by policy where the policy source requires it. |
| `--policy-source`, `--cutoff` | Choose policy assignment and the attribute classifier cutoff explicitly. |
| `--classifier-cache-size`, `--classifier-cache-scope` (`condition` or `run`) | Classifier score cache capacity and lifetime; capacity zero disables reuse. |
| `--prc-recovery-cache-size` | PRC recovery cache capacity within a condition; zero recomputes recovery for each detection. Complete detection decisions are always recomputed. |
| `--share-synthid-paper-samples` / `--no-share-synthid-paper-samples` | Share samples across SynthID paper views at the same budget, or collect each view separately. |
| `--warmup`, `--warmup-cases` | Warmup rounds and cases per round, using the configured stage batch limits and key grouping. |
| `--record-agreement`, `--text-quality`, `--original-key-diagnostic` | Independently enable diagnostics; each also accepts a `--no-` form. Original-key scores apply to SynthID. |
| `--diagnostics-before-detection` / `--no-diagnostics-before-detection` | Choose whether agreement and quality diagnostics run before or after detection. The default is after detection. |

Classifier caching defaults to disabled. Baseline reuse and PRC recovery caching
are explicit preset values; no runtime branch enables them based on the suite name.
Batch limits can be reduced by key-group boundaries, policy eligibility, and the
number of remaining inputs. PRC's generation implementation is a scalar loop even
when inputs are grouped into a batch. The plan records `generation_implementation`
and `required_watermarked_tokens`: PRC publishes its fixed burn-in plus repeated
codeword length regardless of EOS or ordinary publication settings. Its baseline
and control model draws follow the explicit length/publication settings above.

For example, inspect independently configured batching and reuse without loading models:

```sh
python -m experiments.benchmarks.run plan --suite paper --scheme all \
  --generation-batch-size 4 --baseline-batch-size 2 --detection-batch-size 1 \
  --key-group-size 8 --baseline-sources independent generation_baseline \
  --no-reuse-baselines --classifier-cache-size 0 --prc-recovery-cache-size 0
```

Unwatermarked response records use `role="baseline"` and an explicit
`baseline_source`: `generation_baseline` for the initial attribute-classification
generation, or `independent` for a separately generated control.

The manifest saves every resolved condition; configuration events and
`conditions.csv` also include an `execution` object. Actual batch sizes and reuse
hits remain in the event log. The coupled `--batch-size`, `exact`, and
`shared_control` settings have been replaced by these independent controls.

Raw bundles contain `manifest.json` and `events.jsonl`. For current runs, start with
`completeness.csv` for coverage and run status, `conditions.csv` for protocol
and environment, and `analysis.json` for provenance. Analysis runs locally
without model dependencies. Use `compare` for side-by-side runs or `--plots`
with the analysis extra for SVG figures.

Rate summaries in `detection_rates.csv`, `classifier_agreement.csv`,
`paper_metrics.csv`, and `paper_matrices.csv` use the same fields:

- `eligible`: requested observations within started trials and the named metric subset.
- `scored`: eligible observations with a recorded value, including negative decisions.
- `unavailable`: `eligible - scored`.
- `positives`: positive scored observations (matches for classifier agreement).
- `conditional_rate`: `positives / scored`; blank when nothing was scored.
- `scoring_coverage`: `scored / eligible`; blank when there are no eligible observations.

Both ratios are fractions from zero to one. One positive and 99 unavailable
observations therefore gives `conditional_rate=1.0` and `scoring_coverage=0.01`.
Requested observations with no scores have zero coverage; unrequested policies
and empty subsets have no coverage denominator. Metrics describing all policies
require that all those policies were requested. Observed-label and
attribute-matched metrics are additionally restricted to their named observable
subsets. These scoring summaries exclude trials that never started; planned-trial
completion remains separate in `completeness.csv` and `trials.csv`.
The ambiguous `rate` and `acceptance_rate` columns have been replaced.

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
parent manifests/logs under `parents/` for inherited completed trials. Analysis and
score replay include inherited results once, preferring the newest attempt for
rerun trials. Record IDs are local to `source_run_id`; condition and timing rows
retain their source run so environments and setup costs are not pooled. A missing
weighted score exports as blank. Historical files are unchanged; analyze older
bundle formats and `runs.jsonl` directories using their matching source snapshot.

### Failure handling and recovery

Bundle schema 3 uses one lifecycle: `trial` starts work, `trial_complete` certifies
success, and operation timing records retain outcomes and exception details.
The bundle writer closes the run with `complete`, `failed`, or `interrupted`.
Summary counts are derived from these observations; the collector keeps no
separate completion or error counters.

`trials.csv` lists every planned trial. `completeness.csv` reports four disjoint
counts that sum to `planned`:

- `completed`: a successful completion marker was recorded.
- `failed`: unfinished work was affected by the innermost recorded failed operation.
- `interrupted`: work started without completion or attributable failure evidence.
- `not_started`: no start was recorded.

A failed batch identifies affected work, not which input caused the failure.
`failures.csv` records the innermost failure/interruption once per source attempt,
including its stage, affected trial IDs, exception type, and message. Setup and
warmup failures remain visible there without being counted as failed planned
trials. Paper metrics use the same derived trial outcomes.

Collection stops at the first exception and propagates it. Keyboard interrupts
and process exits are interruptions. Once an event write fails, no more logging
is attempted; the readable prefix remains interrupted, and a logging failure
while unwinding cannot replace the original computation exception. Existing
successful observations remain available for analysis even if later work fails.

Checkpoint recovery inherits only successfully completed trials and reruns whole
unfinished key groups. Analysis selects the newest attempt for rerun trials;
superseded failures remain in the archived parent bundle for auditing. Recovery
is explicitly requested with `--retry-from`; operations do not retry automatically.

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

### Unattended Colab supervisor

Run from `abw-implementation/` with the authenticated `colab` CLI on `PATH`.
The local supervisor allocates an L4, uploads a snapshot of the current source
(including uncommitted changes), installs model dependencies, and starts a
remote worker detached from the kernel connection. It checks for exports every
120 seconds using ordinary Python; no agent polling is needed.

```sh
.venv/bin/python -m experiments.benchmarks.supervise start \
  --output artifacts/paper-smoke \
  -- --suite paper --scheme synthid --experiment matrix --cases 2 --repeats 1
```

Choose a fresh local output directory for each attempt. All benchmark flags go
after `--`; paths in those flags refer to the remote checkout, not your laptop.
Custom prompt files must be inside `experiments/` to be included in the snapshot.
The supervisor owns output, device, and checkpoint options. It does not retry
benchmark work automatically. Use the explicit recovery procedure above for
unfinished benchmark trials.

For a session already configured with model access or mounted Drive, supply
`--session NAME`. Reused sessions are never stopped automatically. Supply
`--exports /content/drive/MyDrive/benchmark-exports` before `--` to save exports
under a unique subdirectory of an **existing, mounted** persistent directory.
The supervisor does not mount Drive or perform interactive authentication.
Without `--exports`, checkpoints are backed up locally as they arrive; uncollected
work is lost if Colab removes the VM. Detached execution cannot prevent runtime
preemption or extend Colab's lifetime limits.

`--setup-script path/to/setup.sh` runs a local bash script remotely, before
installing dependencies. Use it for additional environment preparation (for
example Rust/Cargo required to build `native/prc`, or pip constraints). Torch
and the actual L4 device are checked first. Native PRC is installed only when
the requested plan needs it. Model access must be configured before an
unattended run; no credentials are included in the source snapshot.

To survive closing the terminal on macOS, keep the local collector awake in
the background (keep the laptop open and connected):

```sh
nohup caffeinate -i .venv/bin/python -m experiments.benchmarks.supervise start \
  --output artifacts/paper-run \
  -- --suite paper --scheme synthid \
  > paper-supervisor.log 2>&1 < /dev/null &
```

If the collector is interrupted, reconnect to the same remote job:

```sh
.venv/bin/python -m experiments.benchmarks.supervise watch \
  --output artifacts/paper-run
```

`watch` never starts another benchmark. Temporary connection/transfer errors
are retried up to five consecutive times, then collection exits with a resumable
state. Checksum or bundle validation failures stop collection immediately.
Each archive and checksum is saved under `archives/`; verified extracted bundles
are under `bundles/`. Reconnection revalidates saved bundles without downloading
verified archives again. `source.tar.gz` preserves the executed source (and `setup.sh`, when supplied,
is retained alongside it);
`supervisor.json` records session paths, collected checkpoints, completion counts,
errors, and whether the runtime was stopped. Final logs and `exit.json` are also
collected, including on benchmark failure when available. Persistent exports
also retain the worker's final log and exit status.

The process exits zero only after the final bundle passes checksum, structure,
and planned-trial completion checks. Only then does it stop a runtime it created;
`--keep` retains it. Failed runs and collection/verification errors leave the
runtime available for inspection and explicit recovery. No paid runtime is
allocated by the supervisor's unit tests.

## Third-party components

- KGW's Apache-2.0 extended implementation and hashing helpers are vendored under
  `greenlist/_kgw/`, with the upstream license, source hashes, and local changes
  recorded in [NOTICE.md](src/attribute_based_watermarking/greenlist/_kgw/NOTICE.md).

- The native Rust extension retains the Cloudflare Research copyright headers. Its `LdpcCode` instances own their code parameters. Import PEM keys using the original settings because the PEM format omits them. [MIT-licensed Cloudflare PRC implementation](https://github.com/cloudflareresearch/poc-watermark/tree/main/prc)
- The SynthID adapter calls the implementation shipped by Hugging Face Transformers, which is based on Google DeepMind's Apache-2.0 SynthID Text reference implementation.
- The inner-product CPRF follows the random-oracle construction from Sacha Servan-Schreiber's research implementation. [MIT-licensed CPRF repository](https://github.com/sachaservan/cprf)
