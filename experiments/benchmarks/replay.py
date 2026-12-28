"""Compare saved SynthID mean scores and apply new cutoffs without models."""

import argparse
import csv
import sys
from math import isfinite
from pathlib import Path

from .bundle import read_bundle


def comparison_rows(directory):
    manifest, events, _ = read_bundle(directory)
    if manifest.get("parent_run_id"):
        parent = Path(directory) / "parents" / manifest["parent_run_id"]
        for row in comparison_rows(parent):
            if row["trial_id"] in manifest["inherited_completed"]:
                yield row
    for event in events:
        if event["kind"] != "detection" or event.get("scheme") != "synthid":
            continue
        yield {
            "run_id": manifest["run_id"],
            **{field: event.get(field) for field in (
                "scheme", "condition", "trial_id", "response_id", "policy", "baseline_source", "warmup",
            )},
            "mean_score": event["score"],
            "weighted_mean_score": event.get("weighted_mean_score"),
        }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("bundle", type=Path)
    cli.add_argument("--output", type=Path, help="CSV destination; defaults to stdout")
    cli.add_argument("--mean-cutoff", type=float)
    cli.add_argument("--weighted-cutoff", type=float)
    args = cli.parse_args()
    for value in (args.mean_cutoff, args.weighted_cutoff):
        if value is not None and (not isfinite(value) or not 0 <= value <= 1):
            cli.error("Cutoffs must be finite and between zero and one")
    rows = list(comparison_rows(args.bundle))
    if not rows:
        cli.error("Bundle has no saved SynthID detections")
    for row in rows:
        for score, cutoff, decision in (
            ("mean_score", args.mean_cutoff, "mean_detected"),
            ("weighted_mean_score", args.weighted_cutoff, "weighted_detected"),
        ):
            if cutoff is not None:
                row[decision] = row[score] >= cutoff if row[score] is not None else None
    stream = args.output.open("w", newline="", encoding="utf-8") if args.output else sys.stdout
    try:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    finally:
        if args.output:
            stream.close()


if __name__ == "__main__":
    main()
