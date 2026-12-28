"""Build local reports from saved bundles, with no generation dependencies."""

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median

from .bundle import read_bundle, read_json
from .paper_metrics import aggregate

ANALYZER_VERSION = 1


def paper_trials(events, points):
    point_by_id = {(p["family"], p["point_id"]): p for p in points}
    trials = {}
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
                "token_budget": point["token_budget"],
                "baseline_source": point["baseline_sources"][0],
                "detections": {},
                "errors": [],
                "generation_attributes": None,
                "generation_labels": None,
                "watermarked_tokens": None,
                "baseline_tokens": None,
                "seconds": {},
            }
        elif kind == "response":
            row = trials[trial_id]
            if event["role"] == "watermarked":
                row["generation_attributes"] = event["attributes"]
                row["generation_labels"] = event["labels"]
                row["watermarked_tokens"] = event.get("actual_tokens")
            elif (
                event["role"] == "baseline"
                or row["baseline_source"] == "generation_reference"
            ):
                row["baseline_tokens"] = (
                    len(event["token_ids"]) if event["token_ids"] is not None else None
                )
        elif kind == "timing" and event["stage"] == "detect":
            detection_seconds[(trial_id, event["baseline_source"], event["policy"])] = (
                event["elapsed_ns"] / 1e9
            )
        elif kind == "detection" and event["status"] == "ok":
            name = (
                "watermarked"
                if event["baseline_source"] == "watermarked"
                else "baseline"
            )
            key = f"{name}:{event['policy'] or 'open'}"
            seconds = detection_seconds.get(
                (trial_id, event["baseline_source"], event["policy"])
            )
            trials[trial_id]["detections"][key] = {**event, "seconds": seconds}
        elif kind == "trial_end" and event["status"] == "error":
            trials[trial_id]["errors"].append("trial_error")
    return list(trials.values())


def collect_tables(manifest, events, truncated):
    run_id = manifest["run_id"]
    plan = manifest["plan"]
    tables = defaultdict(list)
    statuses = {}
    agreements = defaultdict(list)
    detections = defaultdict(list)
    expected_detections = defaultdict(int)
    timings = defaultdict(list)
    conditions = {}
    responses = {}
    terminal = None
    attempted = set()
    environment = {}
    points = {(p["family"], p["point_id"]): p for p in plan["points"]}
    for event in events:
        if event.get("warmup"):
            continue
        kind = event["kind"]
        trial_id = event.get("trial_id")
        if kind == "trial":
            attempted.add(trial_id)
            scheme, condition = event["scheme"], event["condition"]
            sources = points[(scheme, condition)]["baseline_sources"]
            for source in ("watermarked", *sources):
                for policy in event["policies"]:
                    expected_detections[scheme, condition, source, policy] += 1
        elif kind == "environment":
            environment = event
        elif kind == "configuration":
            conditions[(event["scheme"], event["condition"])] = event
        elif kind == "trial_end":
            statuses[trial_id] = event["status"]
        elif kind == "response":
            responses[event["id"]] = event
            resolved_text = (
                responses[event["source_response_id"]]["text"]
                if event.get("source_response_id")
                else event["text"]
            )
            tables["responses"].append(
                {"run_id": run_id, **event, "text": resolved_text}
            )
        elif kind == "quality":
            text = responses[event["response_id"]]
            if text.get("source_response_id"):
                text = responses[text["source_response_id"]]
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
        elif kind == "timing" and event["status"] == "ok":
            size = event.get("batch_size")
            timing_key = (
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
    inherited = set(manifest.get("inherited_completed", []))
    tables["completeness"].append(
        {
            "run_id": run_id,
            "suite": plan["suite"],
            "status": terminal["status"] if terminal else "interrupted",
            "planned": len(manifest["planned_ids"]),
            "attempted": len(attempted),
            "recorded": len(statuses),
            "inherited": len(inherited - statuses.keys()),
            "unavailable": len(
                set(manifest["planned_ids"]) - statuses.keys() - inherited
            ),
            "errors": sum(status == "error" for status in statuses.values()),
            "logging_errors": sum(event["kind"] == "logging_error" for event in events),
            "truncated": truncated,
        }
    )
    for (scheme, condition, source), values in agreements.items():
        matched = sum(row["attributes_match"] is True for row in values)
        mismatched = sum(row["attributes_match"] is False for row in values)
        scored = matched + mismatched
        tables["classifier_agreement"].append(
            {
                "run_id": run_id,
                "scheme": scheme,
                "condition": condition,
                "baseline_source": source,
                "pairs": len(values),
                "matched": matched,
                "mismatched": mismatched,
                "unavailable": len(values) - scored,
                "both_empty": sum(bool(row["both_empty"]) for row in values),
                "rate": matched / scored if scored else None,
            }
        )
    for (scheme, condition, source, policy), eligible in expected_detections.items():
        values = detections[scheme, condition, source, policy]
        scored = [row for row in values if row["status"] == "ok"]
        detected = sum(row["detected"] for row in scored)
        tables["detection_rates"].append(
            {
                "run_id": run_id,
                "scheme": scheme,
                "condition": condition,
                "baseline_source": source,
                "policy": policy or "open",
                "eligible": eligible,
                "scored": len(scored),
                "unavailable": eligible - len(scored),
                "missing": eligible - len(values),
                "detected": detected,
                "acceptance_rate": detected / len(scored) if scored else None,
            }
        )
    for (scheme, condition, stage, method, size, reused), values in timings.items():
        ordered = sorted(values)
        tables["timings"].append(
            {
                "run_id": run_id,
                "scheme": scheme,
                "condition": condition,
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
        config = conditions.get((scheme, condition), {})
        tables["conditions"].append(
            {
                "run_id": run_id,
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
                "threshold": point["threshold"] if scheme == "synthid" else None,
            }
        )
    if plan["suite"] == "paper":
        metrics, matrices, _ = aggregate(
            paper_trials(events, plan["points"]), plan["vocabulary"]
        )
        tables["paper_metrics"].extend({"run_id": run_id, **row} for row in metrics)
        tables["paper_matrices"].extend({"run_id": run_id, **row} for row in matrices)
    return tables


def legacy_paper(path):
    env_file = path / "environment.json"
    metadata = read_json(env_file.read_bytes()) if env_file.exists() else {}
    with (path / "runs.jsonl").open("rb") as stream:
        rows = []
        truncated = False
        for line in stream:
            if not line.endswith(b"\n"):
                truncated = True
                break
            rows.append(read_json(line))
    if any(
        not {"case_id", "detections", "scheme", "point_id", "token_budget"}
        <= row.keys()
        for row in rows
    ):
        raise ValueError(f"Unsupported legacy paper format: {path}")
    from .suites import TOPIC_VOCABULARY

    run_id = f"legacy:{path.resolve()}"
    metrics, matrices, timings = aggregate(rows, TOPIC_VOCABULARY)
    planned = metadata.get("plan")
    expected = (
        sum(point["repeats"] * len(point["cases"]) for point in planned)
        * len(metadata.get("families", []))
        if planned
        else None
    )
    return {
        "paper_metrics": [{"run_id": run_id, **row} for row in metrics],
        "paper_matrices": [{"run_id": run_id, **row} for row in matrices],
        "legacy_timings": [{"run_id": run_id, **row} for row in timings],
        "completeness": [
            {
                "run_id": run_id,
                "suite": "paper",
                "status": "legacy",
                "planned": expected,
                "recorded": len(rows),
                "errors": sum(bool(r["errors"]) for r in rows),
                "truncated": truncated,
                "unavailable": expected - len(rows) if expected else None,
            }
        ],
    }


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


def report(paths, output, *, legacy=False, figures=False, scheme=None, condition=None):
    output = Path(output).resolve()
    paths = [Path(path).resolve() for path in paths]
    if any(output.is_relative_to(path) for path in paths):
        raise ValueError("Reports must be written outside the raw run directories")
    tables = defaultdict(list)
    seen = set()
    for path in paths:
        if legacy and not (path / "manifest.json").exists():
            result = legacy_paper(path)
        else:
            result = collect_tables(*read_bundle(path))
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
        "source_run_ids": sorted(seen),
        "filters": {"scheme": scheme, "condition": condition},
        "pooling": "none",
        "classifier_agreement": "exact attribute vector equality",
        "detection_unit": "policy decision",
        "agreement_unit": "response pair",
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
        "--legacy-paper", action="store_true",
        help="Read older paper directories containing runs.jsonl",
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
        legacy=args.legacy_paper,
        figures=args.plots,
        scheme=args.scheme,
        condition=args.condition,
    )


if __name__ == "__main__":
    main()
