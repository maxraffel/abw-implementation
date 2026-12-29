"""Compare fixed operating points and calibration-frozen held-out decisions."""

import argparse
from bisect import bisect_left, bisect_right
from collections import defaultdict
import csv
import json
import math
from pathlib import Path

from .bundle import read_experiment, trial_outcomes


def fit_threshold(positives, non_targets, controls, *, strict=False):
    groups = [sorted(values) for values in (positives, non_targets, controls)]
    if any(not values for values in groups):
        raise ValueError("Calibration needs intended, non-target, and control scores")
    candidates = sorted(set(value for values in groups for value in values))
    candidates = [math.nextafter(candidates[0], -math.inf), *candidates,
                  math.nextafter(candidates[-1], math.inf)]
    split = bisect_right if strict else bisect_left

    def quality(cutoff):
        tpr, non_target_fpr, control_fpr = [
            (len(values) - split(values, cutoff)) / len(values) for values in groups
        ]
        balanced = (tpr + 1 - (non_target_fpr + control_fpr) / 2) / 2
        return balanced, -control_fpr, -non_target_fpr, -cutoff

    return max(candidates, key=quality)


def detector_fields(family):
    if family == "synthid":
        return {"mean": "score", "weighted_mean": "weighted_mean_score"}
    return {"z_score": "score"} if family == "greenlist" else {"native": None}


def calibration(manifest, events, family, condition):
    point = next(p for p in manifest["plan"]["points"]
                 if p["family"] == family and p["point_id"] == condition)
    trials = {e["trial_id"]: e for e in events if e["kind"] == "trial"
              and e.get("scheme") == family and e.get("condition") == condition and not e.get("warmup")}
    eligible = {trial: e for trial, e in trials.items() if e["repeat"] < point["calibration_repeats"]}
    expected = point["calibration_repeats"] * len(point["cases"])
    if len(eligible) != expected:
        raise ValueError("Calibration cohort is incomplete")
    completed = trial_outcomes(list(eligible), events)
    if any(status != "complete" for status in completed.values()):
        raise ValueError("Calibration trials must finish before thresholds are frozen")
    result = {}
    for name, field in detector_fields(family).items():
        if field is None:
            result[name] = {"threshold": None, "calibration_pairs": expected, "operator": "native"}
            continue
        groups = defaultdict(list)
        for event in events:
            trial = eligible.get(event.get("trial_id"))
            if event["kind"] != "detection" or trial is None or not event["policy"]:
                continue
            category = ("controls" if event["baseline_source"] != "watermarked" else
                        "positives" if event["policy"] in trial["targets"] else "non_targets")
            groups[category].append(event[field])
        strict = family == "greenlist"
        cutoff = fit_threshold(groups["positives"], groups["non_targets"], groups["controls"], strict=strict)
        result[name] = {"threshold": cutoff, "calibration_pairs": expected, "operator": ">" if strict else ">="}
    return result


def summarize(paths, output):
    rows, matrices, provenance = [], [], []
    for path in paths:
        manifest, events, truncated = read_experiment(path)
        outcomes = trial_outcomes(manifest["planned_ids"], events)
        if truncated or any(value != "complete" for value in outcomes.values()):
            raise ValueError(f"Comparison requires a complete run: {path}")
        environment = next(e for e in events if e["kind"] == "environment")
        provenance.append({"path": str(path), "run_id": manifest["run_id"],
                           "source": manifest["source"], "environment": environment,
                           "plan": manifest["plan"]})
        for point in manifest["plan"]["points"]:
            family, condition = point["family"], point["point_id"]
            trials = {e["trial_id"]: e for e in events if e["kind"] == "trial" and not e.get("warmup")
                      and e.get("scheme") == family and e.get("condition") == condition}
            selected = [e for e in events if e.get("scheme") == family and e.get("condition") == condition]
            frozen = next((e["thresholds"] for e in selected if e["kind"] == "calibration"), None)
            if point["calibration_repeats"] and point["calibration_repeats"] < point["repeats"]:
                if frozen != calibration(manifest, events, family, condition):
                    raise ValueError("Frozen thresholds differ from calibration-only selection")
            for name, field in detector_fields(family).items():
                fixed = point["greenlist_threshold"] if family == "greenlist" else point["threshold"]
                configurations = [("fixed_all", set(trials), fixed)]
                if frozen and point["calibration_repeats"] < point["repeats"]:
                    configurations.append(("calibrated_heldout", {t for t, e in trials.items()
                                           if e["repeat"] >= point["calibration_repeats"]}, frozen[name]["threshold"]))
                for cohort, cohort_trials, cutoff in configurations:
                    observations, cells = defaultdict(list), defaultdict(list)
                    for event in selected:
                        trial = trials.get(event.get("trial_id"))
                        if event.get("trial_id") not in cohort_trials:
                            continue
                        if event["kind"] == "agreement":
                            observations["attribute_agreement"].append(event["attributes_match"])
                            continue
                        if event.get("name") == "original_key_detection":
                            payload = event["payload"]
                            accepted = (payload["detected"] if field is None else
                                        payload[field] > cutoff if family == "greenlist" else payload[field] >= cutoff)
                            observations["original_key"].append(accepted)
                            continue
                        if event["kind"] != "detection":
                            continue
                        accepted = (event["detected"] if field is None else
                                    event[field] > cutoff if family == "greenlist" else event[field] >= cutoff)
                        source, policy = event["baseline_source"], event["policy"]
                        category = ("baseline_open" if not policy else "baseline_attribute") if source != "watermarked" else (
                            "watermarked_open" if not policy else "intended" if policy in trial["targets"] else "non_target")
                        observations[category].append(accepted)
                        if source == "watermarked":
                            cells[trial["case_id"], policy or "open"].append(accepted)
                    common = {"scheme": family, "detector": name, "cohort": cohort,
                              "pairs": len(cohort_trials), "threshold": cutoff if field else None}
                    for category, values in observations.items():
                        rows.append({**common, "metric": category, "positives": sum(values),
                                     "observations": len(values), "rate": sum(values) / len(values)})
                    for (case, policy), values in cells.items():
                        matrices.append({**common, "case": case, "policy": policy,
                                         "positives": sum(values), "observations": len(values),
                                         "rate": sum(values) / len(values)})
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    for name, records in (("metrics", rows), ("matrices", matrices)):
        with (output / f"{name}.csv").open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2))
    (output / "metrics.json").write_text(json.dumps(rows, indent=2))
    return rows


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("runs", nargs="+", type=Path)
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    summarize(args.runs, args.output)


if __name__ == "__main__":
    main()
