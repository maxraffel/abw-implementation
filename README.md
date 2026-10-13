# Attribute-Based Watermarking

A small research codebase for comparing attribute-gated text watermarking
schemes through one common interface.

The public interface is `AttributeBasedWatermarkScheme`:

```python
master_key = scheme.keygen()
detection_key = scheme.issue(master_key, AttributePolicy.require("medicine"))
generated = scheme.generate(master_key, prompt, options=GenerationOptions())
result = scheme.detect(detection_key, generated.text)
```

Every general benchmark should depend only on those four operations and the
shared result/configuration dataclasses.

## Implemented scheme families

### PRC watermark

`PRCWatermarkScheme` supplies the orchestration used by the original project,
but exposes each constituent primitive independently:

- `AttributeExtractor`: text to an attribute vector and policy to a constraint.
- `ConstrainedPRF`: master/constrained key derivation.
- `PseudorandomCode`: randomized codeword creation and detection.
- `BitChannel`: embedding and recovery of noisy bits through an LM.
- `RetokenizationDefense`: stabilization of the published token channel.

`ComposedPRCWatermarkScheme` is the concrete composition. The included
implementations are:

- closed-vocabulary binary attributes with either a lightweight keyword
  classifier or the original BGE reranker classifier;
- the random-oracle inner-product CPRF construction, now implemented directly
  in Python with fixed-width hashing, a large prime field, and nonzero delta;
- the original native Christ-Gunn LDPC PRC backend;
- a compact balanced-partition LM bit channel following the original channel's
  prompt-free recovery design;
- exact-length burn-in stabilization plus payload-token rejection sampling that
  preserves the detector's token stream despite tokenizer decode/encode drift.

### CPRF-keyed SynthID

`SynthIDAttributeWatermarkScheme` implements the basic key-derivation version
of Option A:

1. Generate an unwatermarked reference response and derive its attributes.
2. Evaluate the master CPRF on those attributes.
3. Expand that result into the per-depth SynthID key vector.
4. Generate with Hugging Face's SynthID logits processor.
5. At detection, derive attributes from the candidate text, constrained-evaluate
   the CPRF, reconstruct the key vector, and apply a mean g-value threshold.

The mean detector is deliberately used instead of the Bayesian detector because
the Bayesian detector requires training for each distinct SynthID key.

## Install

Core interfaces and unit tests have no third-party dependencies:

```powershell
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -v
```

Install all concrete model and PRC implementations with:

```powershell
uv sync --extra full
```

The native PRC requires a Rust toolchain. Model-backed examples download their
configured Hugging Face models on first use.

## Run both schemes

```powershell
uv run --extra full python examples/run_schemes.py --scheme all
```

Use `--classifier bge` to use the original BGE reranker instead of the small
keyword classifier used by default. Run `--help` for model, prompt, policy, and
watermark parameters.

## Research limitations

- Both included schemes first classify an unwatermarked reference response but
  classify the final response at detection. Detection therefore requires a
  stable attribute vector across the two generations.
- The included inner-product CPRF follows a single-constrained-key construction;
  it is not collusion resistant across differently constrained keys.
- The SynthID implementation uses Hugging Face's reference-compatible hashing,
  which is not a cryptographic PRF.
- The native LDPC PRC and shortened experimental code lengths are research
  implementations, not production security parameters.
- The compact balanced channel prioritizes clarity over throughput. Its default
  retokenization defense stabilizes the burn-in to an exact token count and
  accepts only payload tokens that preserve exact decode/encode alignment.
  This adds rejection-sampling cost. If a requested top-k/top-p support has no
  stable token in the selected watermark partition, that token is sampled from
  the untruncated temperature-scaled distribution while staying in the same
  partition. Prompt-free partition sampling parameters are fixed when the
  channel is constructed so the detector can reproduce them without generation
  metadata.

