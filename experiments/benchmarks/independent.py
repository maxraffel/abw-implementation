"""Batch the existing attribute connector with a separate master key per row."""

from attribute_based_watermarking.configuration import unwrap_key


def generate_batch(scheme, masters, prompts, options, writer):
    baselines = scheme.watermark.generate_baseline_batch(prompts, options=options)
    if len(baselines) != len(prompts):
        raise ValueError("Expected one generation baseline per independent row")
    keys = []
    for index, (master, text) in enumerate(zip(masters, baselines, strict=True)):
        with writer.scope(batch_index=index):
            material = unwrap_key(master, scheme.fingerprint, "master")
            keys.append(scheme.attributes.extract(material, text))
    return scheme.watermark.generate_batch(keys, prompts, options=options)


def detect_batch(scheme, keys, texts, writer):
    watermark_keys = []
    for index, (key, text) in enumerate(zip(keys, texts, strict=True)):
        with writer.scope(batch_index=index):
            material = unwrap_key(key, scheme.fingerprint, "detection")
            watermark_keys.append(scheme.attributes.constrained_extract(material, text))
    return scheme.watermark.detect_batch(watermark_keys, texts)
