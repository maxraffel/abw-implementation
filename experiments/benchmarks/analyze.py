"""Build local reports from saved bundles, with no generation dependencies."""

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean, median

from .bundle import failure_events, read_experiment, trial_outcomes
from .paper_metrics import aggregate, summarize_rate
from .suites import trial_id as planned_trial_id

ANALYZER_VERSION = 5


def paper_trials(events, points):
    point_by_id = {(p["family"], p["point_id"]): p for p in points}
    trials = {}
    outcomes = trial_outcomes(
        [event["trial_id"] for event in events if event["kind"] == "trial" and not event.get("warmup")],
        events,
    )
    detection_seconds = {}
    for event in events:
        trial_id = event.get("trial_id")
        if event.get("warmup") or trial_id is None:
            continue
        kind = event["kind"]
        if kind == "trial":
            point = point_by_id[(event["scheme"], event["condition"])]
            trials[trial_id] = {
                "scheme": event["scheme"],
                "point_id": event["condition"],
                "views": event["views"],
                "repeat": event["repeat"],
                "case_id": event["case_id"],
                "targets": event["targets"],
                "policies": event["policies"],
                "token_budget": point["token_budget"],
                "baseline_sources": point["baseline_sources"],
                "detections": {},
                "status": outcomes[trial_id],
                "generation_attributes": None,
                "generation_labels": None,
                "watermarked_tokens": None,
                "baseline_tokens": {source: None for source in point["baseline_sources"]},
                "seconds": {},
            }
        elif kind == "response":
            row = trials[trial_id]
            if event["role"] == "watermarked":
                row["generation_attributes"] = event["attributes"]
                row["generation_labels"] = event["labels"]
                row["watermarked_tokens"] = event.get("actual_tokens")
            else:
                source = event["baseline_source"]
                if source in row["baseline_sources"]:
                    row["baseline_tokens"][source] = (
                        len(event["token_ids"]) if event["token_ids"] is not None else None
                    )
        elif kind == "timing" and event["stage"] == "detect":
            detection_seconds[(trial_id, event["baseline_source"], event["policy"])] = (
                event["elapsed_ns"] / 1e9
            )
        elif kind == "detection" and event["status"] == "complete":
            name = event["baseline_source"]
            key = f"{name}:{event['policy'] or 'open'}"
            seconds = detection_seconds.get(
                (trial_id, event["baseline_source"], event["policy"])
            )
            trials[trial_id]["detections"][key] = {**event, "seconds": seconds}
    return list(trials.values())


def collect_tables(manifest, events, truncated):
    run_id = manifest["run_id"]
    plan = manifest["plan"]
    tables = defaultdict(list)
    outcomes = trial_outcomes(manifest["planned_ids"], events)
    agreements = defaultdict(list)
    detections = defaultdict(list)
    expected_detections = defaultdict(int)
    expected_agreements = defaultdict(int)
    timings = defaultdict(list)
    conditions = {}
    responses = {}
    terminal = None
    environments = {}
    condition_sources = defaultdict(set)
    points = {(p["family"], p["point_id"]): p for p in plan["points"]}
    for event in events:
        if event.get("warmup"):
            continue
        kind = event["kind"]
        trial_id = event.get("trial_id")
        source = event["source_run_id"]
        if kind == "trial":
            scheme, condition = event["scheme"], event["condition"]
            condition_sources[scheme, condition].add(source)
            sources = points[(scheme, condition)]["baseline_sources"]
            if points[scheme, condition]["record_agreement"]:
                for baseline_source in sources:
                    expected_agreements[scheme, condition, baseline_source] += 1
            for baseline_source in ("watermarked", *sources):
                for policy in event["policies"]:
                    expected_detections[scheme, condition, baseline_source, policy] += 1
        elif kind == "environment":
            environments[source] = event
        elif kind == "configuration":
            conditions[(source, event["scheme"], event["condition"])] = event
        elif kind == "response":
            responses[source, event["id"]] = event
            tables["responses"].append({"run_id": run_id, **event})
        elif kind == "quality":
            text = responses[source, event["response_id"]]
            words = re.findall(r"\w+", text["text"].casefold())
            ngrams = list(zip(words, words[1:], words[2:], words[3:]))
            losses = event.get("token_nll", [])
            tables["text_quality"].append(
                {
                    "run_id": run_id,
                    "scheme": event["scheme"],
                    "condition": event["condition"],
                    "trial_id": trial_id,
                    "response_id": event["response_id"],
                    "source_run_id": source,
                    "source": event["source"],
                    "status": event["status"],
                    "words": len(words),
                    "tokens": len(losses) if losses else None,
                    "mean_nll": fmean(losses) if losses else None,
                    "repeated_4gram_fraction": 1 - len(set(ngrams)) / len(ngrams)
                    if ngrams
                    else 0.0,
                }
            )
        elif kind == "detection":
            detections[
                event["scheme"],
                event["condition"],
                event["baseline_source"],
                event["policy"],
            ].append(event)
            tables["detections"].append({"run_id": run_id, **event})
        elif kind == "agreement":
            agreements[
                event["scheme"], event["condition"], event["baseline_source"]
            ].append(event)
        elif kind == "timing" and event["status"] == "complete":
            size = event.get("batch_size")
            timing_key = (
                source,
                event.get("scheme"),
                event.get("condition"),
                event["stage"],
                event["method"],
                size,
                event.get("reused"),
            )
            timings[timing_key].append(event["elapsed_ns"] / 1e9)
        elif kind == "run_end":
            terminal = event
    inherited = {
        event["trial_id"] for event in events
        if event["kind"] == "trial" and not event.get("warmup")
        and event["source_run_id"] != run_id and outcomes[event["trial_id"]] == "complete"
    }
    failures = failure_events(events)
    counts = Counter(outcomes.values())
    tables["completeness"].append(
        {
            "run_id": run_id,
            "suite": plan["suite"],
            "status": terminal["status"] if terminal else "interrupted",
            "planned": len(outcomes),
            "attempted": len(outcomes) - counts["not_started"],
            "completed": counts["complete"],
            "failed": counts["failed"],
            "interrupted": counts["interrupted"],
            "not_started": counts["not_started"],
            "inherited": len(inherited),
            "run_failures": sum(failure["status"] == "failed" for failure in failures),
            "logging_errors": sum(event["kind"] == "logging_error" for event in events),
            "truncated": truncated,
        }
    )
    trials = {event["trial_id"]: event for event in events if event["kind"] == "trial"}
    for point in plan["points"]:
        for repeat in range(point["repeats"]):
            for case in point["cases"]:
                trial = planned_trial_id(point, repeat, case)
                tables["trials"].append({
                    "run_id": run_id, "trial_id": trial, "status": outcomes[trial],
                    "source_run_id": trials.get(trial, {}).get("source_run_id"),
                    "scheme": point["family"], "condition": point["point_id"],
                    "case_id": case["id"], "repeat": repeat,
                })
    tables["failures"].extend({"run_id": run_id, **failure} for failure in failures)
    for (scheme, condition, source), eligible in expected_agreements.items():
        values = agreements[scheme, condition, source]
        tables["classifier_agreement"].append(
            {
                "run_id": run_id,
                "scheme": scheme,
                "condition": condition,
                "baseline_source": source,
                "both_empty": sum(bool(row["both_empty"]) for row in values),
                **summarize_rate((row["attributes_match"] for row in values), eligible=eligible),
            }
        )
    for (scheme, condition, source, policy), eligible in expected_detections.items():
        values = detections[scheme, condition, source, policy]
        tables["detection_rates"].append(
            {
                "run_id": run_id,
                "scheme": scheme,
                "condition": condition,
                "baseline_source": source,
                "policy": policy or "open",
                **summarize_rate(
                    (row["detected"] for row in values if row["status"] == "complete"),
                    eligible=eligible,
                ),
            }
        )
    for (source, scheme, condition, stage, method, size, reused), values in timings.items():
        ordered = sorted(values)
        tables["timings"].append(
            {
                "run_id": run_id,
                "scheme": scheme,
                "condition": condition,
                "source_run_id": source,
                "stage": stage,
                "method": method,
                "batch_size": size,
                "reused": reused,
                "measurements": len(values),
                "mean_seconds": fmean(values),
                "median_seconds": median(values),
                "p95_seconds": ordered[(95 * len(values) + 99) // 100 - 1],
                "amortized_seconds_per_item": fmean(values) / size
                if size and stage in {"generate_batch", "detect_batch"}
                else None,
                "items_per_second": size * len(values) / sum(values)
                if size and stage in {"generate_batch", "detect_batch"} and sum(values)
                else None,
            }
        )
    library = plan.get("prompt_library", {})
    for point in plan["points"]:
        scheme, condition = point["family"], point["point_id"]
        for source in sorted(condition_sources[scheme, condition] or {run_id}):
            config = conditions.get((source, scheme, condition), {})
            environment = environments.get(source, {})
            tables["conditions"].append(
                {
                    "run_id": run_id,
                    "source_run_id": source,
                    "suite": plan["suite"],
                    "scheme": scheme,
                    "condition": condition,
                    "fingerprint": config.get("fingerprint"),
                    "requested_tokens": point["token_budget"],
                    "actual_lengths": sorted(
                        {
                            len(row["token_ids"])
                            for row in responses.values()
                            if row.get("token_ids") is not None
                            and row["scheme"] == scheme
                            and row["condition"] == condition
                            and row["role"] == "watermarked"
                            and row["source_run_id"] == source
                        }
                    ),
                    "model": environment.get("model", plan["model"]),
                    "classifier": environment.get("classifier", plan["classifier"]),
                    "gpu": environment.get("gpu"),
                    "detailed_timing": plan["detailed_timing"],
                    "policies": plan["policy_source"],
                    "baselines": point["baseline_sources"],
                    "prompt_library": library.get("name"),
                    "prompt_library_sha256": library.get("sha256"),
                    "prompts": [case["prompt"] for case in point["cases"]],
                    "options": config.get("options"),
                    "execution": config.get("execution"),
                    "threshold": (point["threshold"] if scheme == "synthid" else
                                  point["greenlist_threshold"] if scheme == "greenlist" else None),
                }
            )
    if plan["suite"] in {"paper", "comparison"}:
        metrics, matrices, _ = aggregate(
            paper_trials(events, plan["points"]), plan["vocabulary"]
        )
        tables["paper_metrics"].extend({"run_id": run_id, **row} for row in metrics)
        tables["paper_matrices"].extend({"run_id": run_id, **row} for row in matrices)
    return tables


def write_table(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: json.dumps(value, ensure_ascii=False)
                    if isinstance(value, (dict, list))
                    else value
                    for key, value in row.items()
                }
            )


def plots(output, tables):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ValueError("Install the analysis extra to generate figures") from exc

    series = {}
    for row in tables["detections"]:
        if row.get("score") is not None:
            series.setdefault(
                (row["run_id"], row["scheme"], row["baseline_source"]), []
            ).append(row["score"])
    if series:
        figure, axes = plt.subplots()
        for (run, scheme, source), scores in series.items():
            axes.hist(scores, bins=20, alpha=0.45, label=f"{run[:8]} {scheme} {source}")
        axes.set(xlabel="Detector score", ylabel="Detection calls")
        axes.legend(fontsize="small")
        figure.savefig(output / "scores.svg", bbox_inches="tight")
        plt.close(figure)
    for y, filename in (
        ("median_seconds", "latency"),
        ("items_per_second", "throughput"),
    ):
        rows = [
            row
            for row in tables["timings"]
            if row.get(y) is not None
            and row["stage"] in {"generate", "generate_batch", "detect", "detect_batch"}
        ]
        if not rows:
            continue
        figure, axes = plt.subplots(figsize=(10, max(2.5, len(rows) * 0.3)))
        labels = [
            f"{r['run_id'][:8]} {r['scheme']} {r['condition']} {r['stage']} ({r['batch_size']})"
            for r in rows
        ]
        axes.barh(labels, [row[y] for row in rows])
        axes.set_xlabel(
            "Median seconds" if y == "median_seconds" else "Items per second"
        )
        figure.savefig(output / f"{filename}.svg", bbox_inches="tight")
        plt.close(figure)


def report(paths, output, *, figures=False, scheme=None, condition=None):
    output = Path(output).resolve()
    paths = [Path(path).resolve() for path in paths]
    if any(output.is_relative_to(path) for path in paths):
        raise ValueError("Reports must be written outside the raw run directories")
    tables = defaultdict(list)
    seen = set()
    sources = set()
    for path in paths:
        manifest, events, truncated = read_experiment(path)
        sources.add(manifest["run_id"])
        sources.update(event["source_run_id"] for event in events)
        result = collect_tables(manifest, events, truncated)
        run_id = result["completeness"][0]["run_id"]
        if run_id in seen:
            raise ValueError(f"Run supplied more than once: {run_id}")
        seen.add(run_id)
        for name, rows in result.items():
            tables[name].extend(
                row
                for row in rows
                if (scheme is None or row.get("scheme", scheme) == scheme)
                and (
                    condition is None
                    or row.get("condition", row.get("point_id", condition)) == condition
                )
            )
    output.mkdir(parents=True, exist_ok=False)
    for name, rows in tables.items():
        write_table(output / f"{name}.csv", rows)
    provenance = {
        "analyzer_version": ANALYZER_VERSION,
        "source_run_ids": sorted(sources),
        "filters": {"scheme": scheme, "condition": condition},
        "pooling": "none",
        "classifier_agreement": "exact attribute vector equality",
        "detection_unit": "policy decision",
        "agreement_unit": "response pair",
        "conditional_rate": "positives / scored",
        "scoring_coverage": "scored / eligible",
        "eligibility": "requested observations in started trials within the named metric subset",
        "planned_trial_completion": "reported separately in completeness.csv and trials.csv",
    }
    (output / "analysis.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
    )
    if figures:
        plots(output, tables)
    return tables


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "command", choices=("report", "compare"),
        help="Analyze one run or compare runs side by side",
    )
    cli.add_argument("inputs", nargs="+", type=Path, help="Raw run directories")
    cli.add_argument(
        "--output", required=True, type=Path,
        help="New directory for CSV tables and analysis.json",
    )
    cli.add_argument(
        "--plots", action="store_true", help="Write SVG figures using the analysis extra"
    )
    cli.add_argument("--scheme", choices=("prc", "synthid"))
    cli.add_argument("--condition")
    args = cli.parse_args()
    if (args.command == "report" and len(args.inputs) != 1) or (
        args.command == "compare" and len(args.inputs) < 2
    ):
        cli.error("report takes one bundle and compare takes at least two")
    report(
        args.inputs,
        args.output,
        figures=args.plots,
        scheme=args.scheme,
        condition=args.condition,
    )


if __name__ == "__main__":
    main()
