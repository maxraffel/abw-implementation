"""Offline detection bundles for the included keyword/inner-product scheme."""

import hashlib
import json
import os
import unicodedata
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path

from attribute_based_watermarking.attributes import (
    AttributeExtractor,
    KeywordClassifier,
)
from attribute_based_watermarking.configuration import (
    WatermarkKey,
    configuration_fingerprint,
    unwrap_key,
)
from attribute_based_watermarking.constraints import InnerProductCPRF
from attribute_based_watermarking.constraints.inner_product import (
    InnerProductConstrainedKey,
)
from attribute_based_watermarking.models import HuggingFaceLanguageModel
from attribute_based_watermarking.attribute_watermark import AttributeBasedWatermark
from attribute_based_watermarking.synthid.watermark import (
    SynthIDWatermark,
    SynthIDWatermarkConfig,
)
from attribute_based_watermarking.synthid.transformers_backend import (
    TransformersSynthIDBackend,
)


def _files(directory):
    return {
        path.relative_to(directory).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def _upgrade_specification(spec):
    """Upgrade earlier extractor names and settings without changing detection."""
    legacy_module = "attribute_based_watermarking.attributes.closed_vocabulary"
    legacy_extractor = f"{legacy_module}.ClosedVocabularyAttributes"
    classified_extractor = (
        "attribute_based_watermarking.attributes.extractor.ClassifiedAttributeExtractor"
    )
    implementation = spec["attributes"]["implementation"]
    if implementation not in (legacy_extractor, classified_extractor):
        return spec
    spec = deepcopy(spec)
    attributes = spec["attributes"]
    attributes["implementation"] = (
        f"{AttributeExtractor.__module__}.{AttributeExtractor.__qualname__}"
    )
    if implementation == classified_extractor:
        return spec
    settings = attributes["settings"]
    classifier = settings["classifier"]
    if classifier["implementation"] != f"{legacy_module}.KeywordClassifier":
        raise TypeError("legacy portable bundles require the keyword classifier")
    classifier["implementation"] = (
        f"{KeywordClassifier.__module__}.{KeywordClassifier.__qualname__}"
    )
    settings["vocabulary"] = classifier["settings"].pop("vocabulary")
    settings["constrained_prf"] = spec.pop("constrained_prf")
    return spec


def save_detection_bundle(scheme, detection_key, path):
    """Save the detection key privately, configuration, and exact tokenizer files.

    This deliberately supports the included concrete components only. A semantic
    classifier or custom backend needs its own archival implementation.
    """
    material = unwrap_key(detection_key, scheme.fingerprint, "detection")
    if not (
        type(scheme) is AttributeBasedWatermark
        and type(scheme.watermark) is SynthIDWatermark
        and type(scheme.watermark.backend) is TransformersSynthIDBackend
        and type(scheme.watermark.backend.language_model) is HuggingFaceLanguageModel
        and type(scheme.attributes) is AttributeExtractor
        and type(scheme.attributes.classifier) is KeywordClassifier
        and type(scheme.attributes.constrained_prf) is InnerProductCPRF
        and type(material) is InnerProductConstrainedKey
    ):
        raise TypeError(
            "portable bundles support the included SynthID/keyword/inner-product components"
        )
    directory = Path(path)
    directory.mkdir(mode=0o700)
    tokenizer_directory = directory / "tokenizer"
    scheme.watermark.backend.language_model.tokenizer.save_pretrained(tokenizer_directory)
    manifest = {
        "specification": scheme.specification,
        "detection_key": asdict(detection_key),
        "tokenizer_files": _files(tokenizer_directory),
        "unicode_version": unicodedata.unidata_version,
    }
    manifest["integrity_sha256"] = configuration_fingerprint(manifest)
    fd = os.open(
        directory / "manifest.json", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600
    )
    with os.fdopen(fd, "w") as output:
        json.dump(manifest, output, indent=2)


def load_detection_bundle(path):
    """Load a trusted private bundle offline, without generation model weights.

    Tokenizer environment mismatches or modified files fail before scoring. The
    manifest contains a secret detection key; its digests are corruption checks,
    not authentication against someone who can rewrite the whole bundle.
    """
    from transformers import AutoTokenizer

    directory = Path(path)
    manifest = json.loads((directory / "manifest.json").read_text())
    expected_digest = manifest.pop("integrity_sha256")
    if configuration_fingerprint(manifest) != expected_digest:
        raise ValueError("detection bundle manifest checksum mismatch")
    if manifest["unicode_version"] != unicodedata.unidata_version:
        raise ValueError("classifier Unicode version differs from saved bundle")
    if _files(directory / "tokenizer") != manifest["tokenizer_files"]:
        raise ValueError("tokenizer snapshot does not match saved digests")
    saved_fingerprint = configuration_fingerprint(manifest["specification"])
    spec = _upgrade_specification(manifest["specification"])
    backend_settings = spec["backend"]["settings"]
    codec = backend_settings["tokenizer"]
    if codec["libraries"] != TransformersSynthIDBackend._tokenizer_libraries():
        raise ValueError(
            f"install the saved tokenizer library versions: {codec['libraries']}"
        )
    lm = HuggingFaceLanguageModel(
        codec["model_id"], revision=codec["revision"], device="cpu"
    )
    lm._tokenizer = AutoTokenizer.from_pretrained(
        directory / "tokenizer", local_files_only=True
    )
    attribute_settings = spec["attributes"]["settings"]
    scheme = AttributeBasedWatermark(
        attributes=AttributeExtractor(
            vocabulary=attribute_settings["vocabulary"],
            classifier=KeywordClassifier(),
            constrained_prf=InnerProductCPRF(
                attribute_settings["constrained_prf"]["settings"]["modulus"]
            ),
            cutoff=attribute_settings["cutoff"],
            tail_size=attribute_settings["tail_size"],
        ),
        watermark=SynthIDWatermark(
            backend=TransformersSynthIDBackend(
                lm,
                ngram_length=backend_settings["ngram_length"],
                context_history_size=backend_settings["context_history_size"],
                sampling_table_seed=backend_settings["sampling_table_seed"],
                sampling_table_size=backend_settings["sampling_table_size"],
            ),
            config=SynthIDWatermarkConfig(**spec["config"]),
        ),
    )
    saved = manifest["detection_key"]
    primitive = saved["material"]
    key = WatermarkKey(
        InnerProductConstrainedKey(primitive["modulus"], tuple(primitive["vector"])),
        saved["fingerprint"],
        saved["role"],
    )
    unwrap_key(key, saved_fingerprint, "detection")
    key = replace(key, fingerprint=configuration_fingerprint(spec))
    unwrap_key(key, scheme.fingerprint, "detection")
    return scheme, key
