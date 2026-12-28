"""Paper protocol statistics on saved observations."""

from collections import defaultdict
from statistics import fmean, stdev


def aggregate(rows, vocabulary):
    """Keep unavailable decisions in the eligible count for each rate."""
    groups = defaultdict(list)
    for row in rows:
        if row.get("views"):
            for view in row["views"]:
                if (
                    row["repeat"] < view["repeats"]
                    and row["case_id"] in view["case_ids"]
                ):
                    groups[(row["scheme"], view["point_id"])].append(row)
        else:
            groups[(row["scheme"], row["point_id"])].append(row)
    metrics, matrices, timings = [], [], []
    for (scheme, point), trials in sorted(groups.items()):
        counters = defaultdict(list)
        for name in ("observed_label_tpr", "observed_label_out_of_policy_fpr"):
            counters[name] = []
            counters[name + "_attribute_matched"] = []
        cells = defaultdict(list)
        seconds = defaultdict(list)

        def add(name, value):
            counters[name].append(value)

        for trial in trials:
            detections = trial["detections"]
            final = next(
                (v for k, v in detections.items() if k.startswith("watermarked:")), None
            )
            baseline = next(
                (v for k, v in detections.items() if k.startswith("baseline:")), None
            )
            generated = trial["generation_attributes"]
            match = (
                final["attributes"] == generated
                if final and generated is not None
                else None
            )
            add("attribute_agreement", match)
            add("empty_final_labels", not final["labels"] if final else None)
            add(
                "empty_reference_labels",
                not trial["generation_labels"] if generated is not None else None,
            )
            if trial.get("baseline_source") != "generation_reference":
                add(
                    "reference_control_attribute_agreement",
                    baseline["attributes"] == generated
                    if baseline and generated is not None
                    else None,
                )
            add("trial_with_errors", bool(trial["errors"]))
            for stage, value in trial["seconds"].items():
                seconds[stage].append(value)
            for label in vocabulary:
                wm = detections.get(f"watermarked:{label}")
                ctrl = detections.get(f"baseline:{label}")
                got = wm["detected"] if wm else None
                add(
                    "baseline_false_positive_"
                    + trial.get("baseline_source", "independent"),
                    ctrl["detected"] if ctrl else None,
                )
                if trial["targets"]:
                    add(
                        "intended_topic_detection"
                        if label in trial["targets"]
                        else "non_target_policy_acceptance",
                        got,
                    )
                cells[(trial["case_id"], label, "all_trials")].append(got)
                cells[(trial["case_id"], label, "attribute_matched")]
                if match:
                    cells[(trial["case_id"], label, "attribute_matched")].append(got)
                if wm:
                    observed = label in wm["labels"]
                    name = (
                        "observed_label_tpr"
                        if observed
                        else "observed_label_out_of_policy_fpr"
                    )
                    add(name, got)
                    if match:
                        add(name + "_attribute_matched", got)
                for kind, item in (("watermarked", wm), ("baseline", ctrl)):
                    if item and item["seconds"] is not None:
                        seconds[f"{kind}_detect_per_constrained_key"].append(
                            item["seconds"]
                        )
            required = [
                detections.get(f"watermarked:{label}") for label in trial["targets"]
            ]
            other = [
                detections.get(f"watermarked:{label}")
                for label in vocabulary
                if label not in trial["targets"]
            ]
            controls = [detections.get(f"baseline:{label}") for label in vocabulary]
            add(
                "all_intended_policies_accept",
                all(v["detected"] for v in required)
                if required and all(required)
                else None,
            )
            add(
                "any_non_target_policy_accepts",
                any(v["detected"] for v in other)
                if trial["targets"] and other and all(other)
                else None,
            )
            add(
                "baseline_any_policy_accepts",
                any(v["detected"] for v in controls) if all(controls) else None,
            )
            for kind in ("watermarked", "baseline"):
                result = detections.get(f"{kind}:open")
                add(f"{kind}_open_acceptance", result["detected"] if result else None)
                if result and result["seconds"] is not None:
                    seconds[f"{kind}_detect_first_key_including_recovery"].append(
                        result["seconds"]
                    )
        common = {
            "scheme": scheme,
            "point_id": point,
            "token_budget": trials[0]["token_budget"],
            "trials": len(trials),
        }
        for name, values in sorted(counters.items()):
            policy_metrics = {
                "baseline_false_positive",
                "intended_topic_detection",
                "non_target_policy_acceptance",
            }
            unit = (
                "policy_decision"
                if name in policy_metrics
                or name.startswith(("observed_label_", "baseline_false_positive_"))
                else "response_pair"
            )
            metrics.append({**common, "metric": name, "unit": unit, **rate(values)})
        for (case, policy, subset), values in sorted(cells.items()):
            matrices.append(
                {
                    **common,
                    "case_id": case,
                    "policy": policy,
                    "subset": subset,
                    **rate(values),
                }
            )
        for stage, values in sorted(seconds.items()):
            timings.append(
                {
                    **common,
                    "stage": stage,
                    "measurements": len(values),
                    "unit": "seconds",
                    "mean": fmean(values),
                    "std": stdev(values) if len(values) > 1 else None,
                }
            )
        for kind in ("watermarked", "baseline"):
            lengths = [
                t[f"{kind}_tokens"] for t in trials if t[f"{kind}_tokens"] is not None
            ]
            if lengths:
                timings.append(
                    {
                        **common,
                        "stage": f"{kind}_published_token_count",
                        "measurements": len(lengths),
                        "unit": "tokens",
                        "mean": fmean(lengths),
                        "std": stdev(lengths) if len(lengths) > 1 else None,
                    }
                )
    return metrics, matrices, timings


def rate(values):
    scored = [v for v in values if v is not None]
    positives = sum(scored)
    return {
        "eligible": len(values),
        "scored": len(scored),
        "unavailable": len(values) - len(scored),
        "positives": positives,
        "rate": positives / len(scored) if scored else None,
    }
