"""Resolved benchmark protocols and stable trial identities."""

from math import isfinite

from attribute_based_watermarking import GenerationOptions

from .bundle import read_json
from .prompts import load_prompt_library

TOPIC_VOCABULARY = ("medicine", "economics", "art", "software", "sports")
EXTENDED_VOCABULARY = (
    *TOPIC_VOCABULARY,
    "science",
    "history",
    "politics",
    "law",
    "education",
    "literature",
    "music",
    "geography",
    "engineering",
    "mathematics",
    "business",
    "food",
    "travel",
    "environment",
    "everyday life",
)


def experiment_plan(experiment="all", repeats=None, *, cases=None):
    """Use reconstructed per-prompt repeat counts for the adapted paper protocol."""
    if cases is None:
        cases, _ = load_prompt_library("paper")
    sweep_cases = cases[:5]
    groups = {
        "matrix": [(100, 3, 50, cases)],
        "fpr": [(n, 1, 40, sweep_cases) for n in (50, 100, 150, 200, 250, 300)],
        "tpr": [(100, r, 50, sweep_cases) for r in (1, 3, 5, 7)],
        "timing": [(100, r, 30, sweep_cases) for r in (3, 5)],
    }
    return [
        {
            "experiment": name,
            "code_length": code_length,
            "redundancy": redundancy,
            "token_budget": 100 + code_length * redundancy,
            "repeats": default_repeats if repeats is None else repeats,
            "cases": point_cases,
        }
        for name, points in groups.items()
        if experiment in ("all", name)
        for code_length, redundancy, default_repeats, point_cases in points
    ]


def synthid_plan(plan):
    """Different paper views at the same length share independent response pairs."""
    by_budget = {}
    for point in plan:
        budget = point["token_budget"]
        if budget not in by_budget:
            by_budget[budget] = {
                **point,
                "point_id": f"synthid-budget-{budget}",
                "views": [],
                "cases": [],
            }
        merged = by_budget[budget]
        settings = (*EXECUTION_FIELDS, "depth", "threshold", "temperature", "top_k", "top_p")
        if any(merged.get(field) != point.get(field) for field in settings):
            raise ValueError("Shared SynthID views must have identical execution and detector settings")
        merged["repeats"] = max(merged["repeats"], point["repeats"])
        present = {c["id"] for c in merged["cases"]}
        merged["cases"].extend(c for c in point["cases"] if c["id"] not in present)
        merged["views"].append(
            {
                "point_id": f"{point['experiment']}-n{point['code_length']}-r{point['redundancy']}",
                "repeats": point["repeats"],
                "case_ids": [c["id"] for c in point["cases"]],
            }
        )
    return list(by_budget.values())


SUITES = (
    "comparison",
    "paper",
    "generic",
    "construction-topics",
    "construction-dolly",
    "synthid-study",
    "synthid-throughput",
    "synthid-depth",
    "synthid-minimum",
)
DEFAULT_MODEL = "Qwen/Qwen3.5-9B"
DEFAULT_MODEL_REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
BGE_REVISION = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"


EXECUTION_FIELDS = (
    "min_new_tokens", "publish_exact", "raw_margin", "raw_min_new_tokens",
    "baseline_sources", "reuse_baselines", "generation_batch_size",
    "baseline_batch_size", "detection_batch_size", "key_group_size",
    "classifier_cache_size", "classifier_cache_scope", "prc_recovery_cache_size",
    "share_samples_across_views", "record_agreement", "diagnostics_before_detection",
    "text_quality", "original_key_diagnostic", "warmup", "warmup_cases",
    "generation_implementation", "required_watermarked_tokens",
    "independent_keys", "calibration_repeats",
)


def resolve(args):
    suite = args.suite
    families = ["greenlist", "synthid", "prc"] if args.scheme == "all" else [args.scheme]
    if suite.startswith("synthid-"):
        if args.scheme not in ("all", "synthid"):
            raise ValueError(f"{suite} requires SynthID")
        families = ["synthid"]
    if args.share_synthid_paper_samples is not None and (suite != "paper" or "synthid" not in families):
        raise ValueError("--share-synthid-paper-samples requires a SynthID paper condition")
    start_token_id = getattr(args, "prc_start_token_id", None)
    if start_token_id is not None and (start_token_id < 0 or "prc" not in families):
        raise ValueError("--prc-start-token-id requires a PRC condition and a non-negative token ID")
    default_library = {
        "comparison": "comparison-essays",
        "synthid-study": "synthid-essays",
        "synthid-throughput": "synthid-essays",
        "synthid-minimum": "construction-topics-100",
    }.get(suite, suite)
    vocabulary = list(
        EXTENDED_VOCABULARY
        if suite in {"construction-dolly", "synthid-depth"}
        else TOPIC_VOCABULARY
    )
    selection = getattr(args, "prompt_library", None) or default_library
    # Initial cases establish IDs for paper views; lengths resolve per point below.
    cases, library = load_prompt_library(selection, vocabulary=vocabulary, token_budget=200)
    defaults = {
        "seed": 42,
        "model": DEFAULT_MODEL,
        "classifier": "bge",
        "model_revision": DEFAULT_MODEL_REVISION,
        "classifier_revision": None,
        "cutoff": 0.001,
        "policy_source": "all_labels",
        "classifier_device": None,
        "stream_weights": False,
    }
    default_point = {
        "code_length": 100,
        "redundancy": 1,
        "burn_in": 100,
        "depth": 28,
        "threshold": 0.52,
        "top_k": 0,
        "temperature": 1.0,
        "top_p": 0.95,
        "repeats": 1,
        "min_new_tokens": 0,
        "publish_exact": False,
        "raw_margin": 0,
        "raw_min_new_tokens": 0,
        "baseline_sources": ["independent"],
        "reuse_baselines": False,
        "generation_batch_size": 1,
        "baseline_batch_size": 1,
        "detection_batch_size": 1,
        "key_group_size": 1,
        "classifier_cache_size": 0,
        "classifier_cache_scope": "condition",
        "prc_recovery_cache_size": 0,
        "share_samples_across_views": False,
        "record_agreement": True,
        "diagnostics_before_detection": False,
        "text_quality": False,
        "original_key_diagnostic": False,
        "warmup": 1,
        "warmup_cases": 1,
        "independent_keys": False,
        "calibration_repeats": 0,
        "greenlist_gamma": 0.25,
        "greenlist_delta": 2.0,
        "greenlist_seeding": "selfhash",
        "greenlist_threshold": 4.0,
    }
    if suite == "comparison":
        defaults.update(
            model="Qwen/Qwen2.5-7B-Instruct",
            model_revision="a09a35458c702b33eeacc393d103063234e8bc28",
            classifier_revision=BGE_REVISION,
            seed=2026122303,
        )
        points = [
            {
                "family": family, "point_id": "comparison-400", "experiment": "matrix",
                "cases": cases, "token_budget": 400, "min_new_tokens": 400,
                "code_length": 100, "redundancy": 3, "burn_in": 100,
                "depth": 23, "threshold": 0.52, "top_k": 40,
                "repeats": 128, "calibration_repeats": 32,
                "publish_exact": True, "raw_margin": 64, "raw_min_new_tokens": 464,
                "baseline_sources": ["generation_baseline"],
                "generation_batch_size": 8, "baseline_batch_size": 8,
                "detection_batch_size": 8, "key_group_size": 1,
                "independent_keys": True, "original_key_diagnostic": True,
                "classifier_cache_size": 256, "prc_recovery_cache_size": 256,
                "warmup": 0,
                **({"prc_start_token_id": 151645} if family == "prc" else {}),
            }
            for family in families
        ]
    elif suite == "paper":
        paper = experiment_plan(args.experiment, args.repeats, cases=cases)
        points = []
        for family in families:
            for point in paper:
                points.append(
                    {
                        **point,
                        "family": family,
                        "baseline_sources": ["independent"],
                        "min_new_tokens": point["token_budget"],
                        "publish_exact": True,
                        "raw_margin": 64,
                        "raw_min_new_tokens": point["token_budget"] + 64,
                        "prc_recovery_cache_size": 256,
                        "share_samples_across_views": family == "synthid",
                    }
                )
    elif suite == "generic":
        defaults.update(
            seed=0,
            classifier="keyword",
            policy_source="open",
        )
        default_point.update(
            warmup=0, generation_batch_size=8, baseline_batch_size=8,
            detection_batch_size=8, key_group_size=8,
        )
        points = [
            {
                "family": family,
                "point_id": f"temperature-{temp}",
                "cases": cases,
                "temperature": temp,
                "top_k": 40,
                "token_budget": 110,
                "burn_in": 10,
                "min_new_tokens": 0,
                "publish_exact": family == "prc",
                "raw_margin": 64 if family == "prc" else 0,
                "raw_min_new_tokens": 174 if family == "prc" else 0,
                "baseline_sources": ["generation_baseline"]
                if family != "prc"
                else ["independent"],
            }
            for family in families
            for temp in (0.8, 1.0)
        ]
    elif suite.startswith("construction-"):
        dolly = suite == "construction-dolly"
        if dolly:
            vocabulary = list(EXTENDED_VOCABULARY)
        defaults.update(
            classifier_revision=BGE_REVISION,
            cutoff=0.001,
            seed=20261104 if dolly else 20261103,
            policy_source="bge_prompt_top1" if dolly else "assigned_topic",
        )
        default_point.update(
            warmup=0, generation_batch_size=4, baseline_batch_size=4,
            detection_batch_size=4, key_group_size=1 if dolly else 4,
        )
        points = [
            {
                "family": family,
                "point_id": "construction",
                "cases": cases,
                "code_length": 300,
                "burn_in": 50,
                "token_budget": 350,
                "min_new_tokens": 350,
                "raw_margin": 162 if dolly else 34,
                "raw_min_new_tokens": 512 if dolly else 384,
                "top_k": 40,
                "publish_exact": True,
                "text_quality": True,
                "baseline_sources": ["independent"],
                "reuse_baselines": True,
            }
            for family in families
        ]
    elif suite == "synthid-minimum":
        defaults.update(
            classifier_revision=BGE_REVISION,
            cutoff=0.001,
            seed=20261103,
            policy_source="assigned_topic",
        )
        default_point.update(
            warmup=0, generation_batch_size=20, baseline_batch_size=20,
            detection_batch_size=20, key_group_size=20,
        )
        points = [
            {
                "family": "synthid",
                "point_id": f"minimum-{minimum}",
                "cases": cases,
                "token_budget": None,
                "min_new_tokens": minimum,
                "depth": 10,
                "threshold": 0.55,
                "top_k": 40,
                "repeats": 2,
                "baseline_sources": ["independent", "generation_baseline"],
                "original_key_diagnostic": True,
            }
            for minimum in (0, 400)
        ]
    elif suite in {"synthid-study", "synthid-throughput"}:
        defaults.update(
            classifier="keyword",
            policy_source="open",
            seed=101,
        )
        default_point.update(
            warmup=0, generation_batch_size=8, baseline_batch_size=8,
            detection_batch_size=8, key_group_size=None,
        )
        if suite == "synthid-study":
            points = [
                {
                    "family": "synthid",
                    "point_id": f"depth-{depth}",
                    "cases": cases,
                    "depth": depth,
                    "top_k": 40,
                    "token_budget": 512,
                    "repeats": 10,
                    "baseline_sources": ["independent", "generation_baseline"],
                    "reuse_baselines": True,
                }
                for depth in (4, 10)
            ]
        else:
            defaults.update(seed=999)
            points = [
                {
                    "family": "synthid",
                    "point_id": f"batch-{size}",
                    "cases": cases[:8],
                    "depth": 4,
                    "top_k": 40,
                    "token_budget": 128,
                    "generation_batch_size": size,
                    "baseline_sources": ["generation_baseline"],
                }
                for size in (1, 4, 8)
            ]
    else:
        vocabulary = list(EXTENDED_VOCABULARY)
        defaults.update(
            classifier_revision=BGE_REVISION,
            cutoff=0.001,
            policy_source="open",
        )
        points = [
            {
                "family": "synthid",
                "point_id": f"depth-{depth}",
                "cases": cases,
                "depth": depth,
                "token_budget": 128,
                "min_new_tokens": 128,
                "top_k": 40,
                "baseline_sources": ["generation_baseline"],
            }
            for depth in (4, 10, 28)
        ]
    if (retry_from := getattr(args, "retry_from", None)) and args.model is None:
        manifest = retry_from / "manifest.json"
        original = read_json(manifest.read_text(encoding="utf-8"))["plan"]
        defaults.update(
            model=original["model"], model_revision=original["model_revision"]
        )
    for field in (
        "model",
        "model_revision",
        "classifier",
        "classifier_revision",
        "cutoff",
        "policy_source",
        "seed",
        "classifier_device",
        "stream_weights",
    ):
        value = getattr(args, field, None)
        if value is not None:
            defaults[field] = value
    if not isfinite(defaults["cutoff"]):
        raise ValueError("classifier cutoff must be finite")
    if args.model and args.model_revision is None:
        defaults["model_revision"] = None
    resolved = []
    for point in points:
        point = {**default_point, **point}
        for field in (*EXECUTION_FIELDS, "token_budget"):
            value = getattr(args, field, None)
            if value is not None:
                point[field] = value
        if getattr(args, "key_group_size", None) == "all":
            point["key_group_size"] = None
        elif getattr(args, "key_group_size", None) is not None:
            point["key_group_size"] = int(args.key_group_size)
        if len(set(point["baseline_sources"])) != len(point["baseline_sources"]):
            raise ValueError("baseline_sources must not contain duplicates")
        if point["family"] == "synthid" and suite == "paper":
            if args.share_synthid_paper_samples is not None:
                point["share_samples_across_views"] = args.share_synthid_paper_samples
        point["generation_implementation"] = {
            "prc": "scalar_loop", "synthid": "model_batch", "greenlist": "model_batch",
        }[point["family"]]
        point["required_watermarked_tokens"] = (
            point["burn_in"] + point["code_length"] * point["redundancy"]
            if point["family"] == "prc" else None
        )
        if point["family"] == "prc" and point["token_budget"] != point["required_watermarked_tokens"]:
            raise ValueError("PRC token budget must match burn-in plus the repeated codeword length")
        for field in ("generation_batch_size", "baseline_batch_size", "detection_batch_size", "warmup_cases"):
            if point[field] < 1:
                raise ValueError(f"{field} must be positive")
        if point["key_group_size"] is not None and point["key_group_size"] < 1:
            raise ValueError("key_group_size must be positive or all")
        for field in ("warmup", "raw_margin", "raw_min_new_tokens", "classifier_cache_size", "prc_recovery_cache_size"):
            if point[field] < 0:
                raise ValueError(f"{field} must be nonnegative")
        GenerationOptions(
            max_new_tokens=point["token_budget"], min_new_tokens=point["min_new_tokens"],
            temperature=point["temperature"], top_k=point["top_k"], top_p=point["top_p"],
        )
        if point["publish_exact"]:
            if point["token_budget"] is None:
                raise ValueError("Exact publication requires a finite token budget")
            if point["raw_min_new_tokens"] > point["token_budget"] + point["raw_margin"]:
                raise ValueError("raw_min_new_tokens exceeds the raw generation budget")
        if point["family"] == "prc" and start_token_id is not None:
            point["prc_start_token_id"] = start_token_id
        if library.get("generator") == "vocabulary-essays":
            required_tokens = point["burn_in"] + point["code_length"] * point["redundancy"]
            if point["family"] != "prc":
                required_tokens = point["token_budget"] or max(
                    args.min_new_tokens if args.min_new_tokens is not None
                    else max(p.get("min_new_tokens", 0) for p in points),
                    required_tokens,
                )
            point["cases"], _ = load_prompt_library(
                selection, vocabulary=vocabulary, token_budget=required_tokens
            )
        if args.cases is not None:
            point["cases"] = point["cases"][: args.cases]
        if args.repeats is not None:
            point["repeats"] = args.repeats
            if args.calibration_repeats is None:
                point["calibration_repeats"] = min(point["calibration_repeats"], args.repeats)
        if args.synthid_depth is not None:
            point["depth"] = args.synthid_depth
        if args.synthid_threshold is not None:
            point["threshold"] = args.synthid_threshold
        for field in ("greenlist_gamma", "greenlist_delta", "greenlist_seeding", "greenlist_threshold"):
            if (value := getattr(args, field, None)) is not None:
                point[field] = value
        if point["family"] == "greenlist":
            from attribute_based_watermarking.greenlist import GreenlistWatermarkConfig
            GreenlistWatermarkConfig(
                gamma=point["greenlist_gamma"], delta=point["greenlist_delta"],
                seeding_scheme=point["greenlist_seeding"], z_threshold=point["greenlist_threshold"],
            )
        if point["independent_keys"] and point["key_group_size"] != 1:
            raise ValueError("Independent-key batches require key_group_size=1")
        if not 0 <= point["calibration_repeats"] <= point["repeats"]:
            raise ValueError("calibration_repeats must be between zero and repeats")
        if "point_id" not in point:
            point["point_id"] = (
                f"{point['experiment']}-n{point['code_length']}-r{point['redundancy']}"
            )
        resolved.append(point)
    if suite == "paper":
        shared = [point for point in resolved if point["share_samples_across_views"]]
        if shared:
            resolved = [point for point in resolved if not point["share_samples_across_views"]] + synthid_plan(shared)
    policy_source = defaults["policy_source"]
    if policy_source in {"assigned_topic", "all_labels"}:
        selected = {case["id"]: case for point in resolved for case in point["cases"]}
        for case in selected.values():
            if policy_source == "assigned_topic" and len(case["targets"]) != 1:
                raise ValueError(
                    f"{suite} requires one target for prompt case {case['id']!r}"
                )
            unknown = set(case["targets"]) - set(vocabulary)
            if unknown:
                raise ValueError(
                    f"Unknown targets for prompt case {case['id']!r}: {', '.join(sorted(unknown))}"
                )
    return {
        **defaults,
        "suite": suite,
        "vocabulary": vocabulary,
        "prompt_library": library,
        "points": resolved,
        "device": args.device,
        "dtype": args.dtype or ("bf16" if suite == "comparison" else "fp16"),
        "detailed_timing": args.detailed_timing,
    }


def trial_id(point, repeat, case):
    return f"{point['family']}:{point['point_id']}:{repeat}:{case['id']}"


def planned_ids(plan):
    return [
        trial_id(point, repeat, case)
        for point in plan["points"]
        for repeat in range(point["repeats"])
        for case in point["cases"]
    ]
