"""Paper protocol statistics on saved observations."""

from collections import defaultdict
from statistics import fmean, stdev


def aggregate(rows, vocabulary):
    """Summarize requested observations within started trials and paper views."""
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
        for name in ("all_intended_policies_accept", "any_non_target_policy_accepts", "watermarked_open_acceptance"):
            counters[name] = []
        cells = defaultdict(list)
        seconds = defaultdict(list)

        def add(name, value):
            counters[name].append(value)

        for trial in trials:
            detections = trial["detections"]
            final = next(
                (v for k, v in detections.items() if k.startswith("watermarked:")), None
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
                "empty_baseline_labels",
                not trial["generation_labels"] if generated is not None else None,
            )
            for status in ("complete", "failed", "interrupted"):
                add(f"trial_{status}", trial["status"] == status)
            for stage, value in trial["seconds"].items():
                seconds[stage].append(value)
            policies = trial["policies"]
            for label in vocabulary:
                cells[(trial["case_id"], label, "all_trials")]
                cells[(trial["case_id"], label, "attribute_matched")]
                if label not in policies:
                    continue
                wm = detections.get(f"watermarked:{label}")
                got = wm["detected"] if wm else None
                if trial["targets"]:
                    add(
                        "intended_topic_detection"
                        if label in trial["targets"]
                        else "non_target_policy_acceptance",
                        got,
                    )
                cells[(trial["case_id"], label, "all_trials")].append(got)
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
                if wm and wm["seconds"] is not None:
                    seconds["watermarked_detect_per_constrained_key"].append(wm["seconds"])
            if trial["targets"] and all(label in policies for label in trial["targets"]):
                required = [detections.get(f"watermarked:{label}") for label in trial["targets"]]
                add(
                    "all_intended_policies_accept",
                    all(value["detected"] for value in required) if all(required) else None,
                )
            other_labels = [label for label in vocabulary if label not in trial["targets"]]
            if trial["targets"] and other_labels and all(label in policies for label in other_labels):
                other = [detections.get(f"watermarked:{label}") for label in other_labels]
                add(
                    "any_non_target_policy_accepts",
                    any(value["detected"] for value in other) if all(other) else None,
                )
            if "" in policies:
                result = detections.get("watermarked:open")
                add("watermarked_open_acceptance", result["detected"] if result else None)
                if result and result["seconds"] is not None:
                    seconds["watermarked_detect_first_key_including_recovery"].append(result["seconds"])
            for source in trial["baseline_sources"]:
                for name in ("baseline_false_positive", "baseline_any_policy_accepts", "baseline_open_acceptance"):
                    counters.setdefault(f"{name}_{source}", [])
                baseline = next(
                    (value for key, value in detections.items() if key.startswith(f"{source}:")), None
                )
                if source != "generation_baseline":
                    add(
                        f"baseline_control_attribute_agreement_{source}",
                        baseline["attributes"] == generated
                        if baseline and generated is not None else None,
                    )
                controls = [detections.get(f"{source}:{label}") for label in vocabulary if label in policies]
                for ctrl in controls:
                    add(f"baseline_false_positive_{source}", ctrl["detected"] if ctrl else None)
                    if ctrl and ctrl["seconds"] is not None:
                        seconds[f"{source}_detect_per_constrained_key"].append(ctrl["seconds"])
                if all(label in policies for label in vocabulary):
                    add(
                        f"baseline_any_policy_accepts_{source}",
                        any(value["detected"] for value in controls) if all(controls) else None,
                    )
                if "" in policies:
                    result = detections.get(f"{source}:open")
                    add(f"baseline_open_acceptance_{source}", result["detected"] if result else None)
                    if result and result["seconds"] is not None:
                        seconds[f"{source}_detect_first_key_including_recovery"].append(result["seconds"])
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
                "trial" if name.startswith("trial_") else
                "policy_decision"
                if name in policy_metrics
                or name.startswith(("observed_label_", "baseline_false_positive_"))
                else "response_pair"
            )
            metrics.append({**common, "metric": name, "unit": unit, **summarize_rate(values, eligible=len(values))})
        for (case, policy, subset), values in sorted(cells.items()):
            matrices.append(
                {
                    **common,
                    "case_id": case,
                    "policy": policy,
                    "subset": subset,
                    **summarize_rate(values, eligible=len(values)),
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
        for kind in ("watermarked", *trials[0]["baseline_sources"]):
            lengths = [
                trial["watermarked_tokens"] if kind == "watermarked" else trial["baseline_tokens"][kind]
                for trial in trials
            ]
            lengths = [value for value in lengths if value is not None]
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


def summarize_rate(values, *, eligible):
    """Describe scored eligible observations without imputing missing decisions."""
    scored = [value for value in values if value is not None]
    positives = sum(scored)
    return {
        "eligible": eligible,
        "scored": len(scored),
        "unavailable": eligible - len(scored),
        "positives": positives,
        "conditional_rate": positives / len(scored) if scored else None,
        "scoring_coverage": len(scored) / eligible if eligible else None,
    }
