"""Exact literal-prefix publication used by the historical large SynthID run."""

from attribute_based_watermarking.metadata import get_metadata
from attribute_based_watermarking.prc.retokenization import ExactPrefixRetokenizationDefense, StabilizedPrefix


class LiteralPrefixPublication(ExactPrefixRetokenizationDefense):
    def stabilize_prefix(self, language_model, raw_token_ids, target_token_count):
        try:
            return super().stabilize_prefix(language_model, raw_token_ids, target_token_count)
        except ValueError:
            text = language_model.decode(raw_token_ids)
            boundary = len(language_model.decode(raw_token_ids[:target_token_count]))
            for cut in sorted(range(len(text) + 1), key=lambda value: abs(value - boundary)):
                prefix = text[:cut]
                ids = language_model.encode(prefix, add_special_tokens=False)
                if len(ids) == target_token_count and language_model.decode(ids) == prefix:
                    get_metadata().emit("publication", "exact_prefix_fallback", {
                        "target_tokens": target_token_count, "raw_tokens": len(raw_token_ids), "character_cut": cut,
                    })
                    return StabilizedPrefix(prefix, tuple(ids))
            raise
