# Third-party components

`native/prc` is ported from Cloudflare Research's MIT-licensed
[`poc-watermark/prc`](https://github.com/cloudflareresearch/poc-watermark/tree/main/prc)
implementation and retains its source copyright headers.

The SynthID backend calls the implementation shipped by Hugging Face
Transformers, based on Google DeepMind's Apache-2.0 SynthID Text reference
implementation. No SynthID source is copied into this repository.

The inner-product CPRF implementation follows the random-oracle construction in
Sacha Servan-Schreiber's MIT-licensed
[`cprf`](https://github.com/sachaservan/cprf) research repository.

