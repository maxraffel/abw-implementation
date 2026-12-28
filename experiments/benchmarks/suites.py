"""Resolved benchmark protocols and stable trial identities."""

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


def resolve(args):
    suite = args.suite
    families = ["prc", "synthid"] if args.scheme == "all" else [args.scheme]
    if suite.startswith("synthid-"):
        if args.scheme == "prc":
            raise ValueError(f"{suite} requires SynthID")
        families = ["synthid"]
    start_token_id = getattr(args, "prc_start_token_id", None)
    if start_token_id is not None and (start_token_id < 0 or "prc" not in families):
        raise ValueError("--prc-start-token-id requires a PRC condition and a non-negative token ID")
    default_library = {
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
        "batch_size": 1,
        "key_group": 1,
        "model": DEFAULT_MODEL,
        "classifier": "bge",
        "model_revision": DEFAULT_MODEL_REVISION,
        "classifier_revision": None,
        "cutoff": None,
        "warmup": 1,
        "policy_source": "all_labels",
    }
    default_point = {
        "code_length": 100,
        "redundancy": 1,
        "burn_in": 100,
        "depth": 28,
        "threshold": 0.52,
        "top_k": 0,
        "temperature": 1.0,
        "exact": True,
        "repeats": 1,
        "raw_margin": 64,
    }
    if suite == "paper":
        paper = experiment_plan(args.experiment, args.repeats, cases=cases)
        points = []
        for family in families:
            for point in synthid_plan(paper) if args.scheme == "synthid" else paper:
                points.append(
                    {
                        **point,
                        "family": family,
                        "baseline_sources": ["generation_reference"]
                        if args.scheme == "synthid"
                        else ["independent"],
                        "publish_exact": args.scheme == "synthid",
                    }
                )
    elif suite == "generic":
        defaults.update(
            seed=0,
            classifier="keyword",
            warmup=0,
            batch_size=8,
            key_group=8,
            policy_source="open",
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
                "exact": False,
                "baseline_sources": ["generation_reference"]
                if family == "synthid"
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
            batch_size=4,
            warmup=0,
            key_group=1 if dolly else 4,
            policy_source="bge_prompt_top1" if dolly else "assigned_topic",
        )
        points = [
            {
                "family": family,
                "point_id": "construction",
                "cases": cases,
                "code_length": 300,
                "burn_in": 50,
                "token_budget": 350,
                "raw_margin": 162 if dolly else 34,
                "top_k": 40,
                "publish_exact": True,
                "text_quality": True,
                "baseline_sources": ["shared_control"],
            }
            for family in families
        ]
    elif suite == "synthid-minimum":
        defaults.update(
            classifier_revision=BGE_REVISION,
            cutoff=0.001,
            seed=20261103,
            batch_size=20,
            key_group=20,
            warmup=0,
            policy_source="assigned_topic",
        )
        points = [
            {
                "family": "synthid",
                "point_id": f"minimum-{minimum}",
                "cases": cases,
                "token_budget": None,
                "min_new_tokens": minimum,
                "exact": False,
                "depth": 10,
                "threshold": 0.55,
                "top_k": 40,
                "repeats": 2,
                "baseline_sources": ["independent", "generation_reference"],
                "original_key_diagnostic": True,
            }
            for minimum in (0, 400)
        ]
    elif suite in {"synthid-study", "synthid-throughput"}:
        defaults.update(
            classifier="keyword",
            policy_source="open",
            batch_size=8,
            key_group=None,
            warmup=0,
            seed=101,
        )
        if suite == "synthid-study":
            points = [
                {
                    "family": "synthid",
                    "point_id": f"depth-{depth}",
                    "cases": cases,
                    "depth": depth,
                    "exact": False,
                    "top_k": 40,
                    "token_budget": 512,
                    "repeats": 10,
                    "baseline_sources": ["shared_control", "generation_reference"],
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
                    "exact": False,
                    "top_k": 40,
                    "token_budget": 128,
                    "batch_size": size,
                    "baseline_sources": ["generation_reference"],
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
                "top_k": 40,
                "baseline_sources": ["generation_reference"],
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
        "seed",
        "warmup",
        "batch_size",
    ):
        value = getattr(args, field, None)
        if value is not None:
            defaults[field] = value
    if args.model and args.model_revision is None:
        defaults["model_revision"] = None
    resolved = []
    for point in points:
        point = {**default_point, "batch_size": defaults["batch_size"], **point}
        if point["family"] == "prc" and start_token_id is not None:
            point["prc_start_token_id"] = start_token_id
        if library.get("generator") == "vocabulary-essays":
            required_tokens = point["burn_in"] + point["code_length"] * point["redundancy"]
            if point["family"] == "synthid":
                required_tokens = point["token_budget"] or max(
                    max(p.get("min_new_tokens", 0) for p in points), required_tokens
                )
            point["cases"], _ = load_prompt_library(
                selection, vocabulary=vocabulary, token_budget=required_tokens
            )
        if args.cases is not None:
            point["cases"] = point["cases"][: args.cases]
        if args.repeats is not None:
            point["repeats"] = args.repeats
        if args.synthid_depth is not None:
            point["depth"] = args.synthid_depth
        if args.synthid_threshold is not None:
            point["threshold"] = args.synthid_threshold
        if "point_id" not in point:
            point["point_id"] = (
                f"{point['experiment']}-n{point['code_length']}-r{point['redundancy']}"
            )
        resolved.append(point)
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
        "dtype": args.dtype,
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
