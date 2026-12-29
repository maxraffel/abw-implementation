# KGW reference implementation

Source: https://github.com/jwkirchenbauer/lm-watermarking
Commit: `82922516930c02f8aa322765defdb5863d07a00e`

Copyright 2023 Authors of "A Watermark for Large Language Models".
Licensed under Apache-2.0; see LICENSE.md. The extended processor also includes
an NLTK n-gram utility with its upstream copyright and license link retained.

Local changes to extended_watermark_processor.py:
- Use a relative import for alternative_prf_schemes.
- Disable optional text normalizers and their imports. The adapter scores the
  published text without normalization. No normalizer modules/data are bundled.

The hashing, logit bias, SelfHash candidate search (including its upstream
41-candidate compute limit), and detector scoring are unchanged. Generation and
detection must use the same Torch RNG device type and compatible Torch version.

Original upstream SHA-256 hashes:

```json
{
  "extended_watermark_processor.py": "a07b845b5f483c4e12123f6b51dcb2f327b5c01e6a30899febd4fc71fd6b30bc",
  "alternative_prf_schemes.py": "f330a63b6994821e5dd2ae454d5dc5a473cb6fa912b2a2ffbe92253ad7355554",
  "LICENSE.md": "e0f04bdc07f492d6237bf6d675a4a55c352e18554240ef8ecd4f6e4dbb4f12ae"
}
```
