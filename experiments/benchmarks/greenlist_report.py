"""Reproduce the large SynthID report for a completed Greenlist notebook bundle.

Run with the downloaded bundle directory, the historical SynthID artifact directory,
and a new output directory. Analysis uses saved scores only; no model inference.
"""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LABELS = ["medicine", "economics", "art", "software", "sports"]
POLICIES = ["", *LABELS]
POLICY_NAMES = ["Unconstrained", *[label.title() for label in LABELS]]
CASES = ["sports_econ", "art_software", "medicine_software"]
CASE_NAMES = ["Sports +\nEconomics", "Art +\nSoftware", "Medicine +\nSoftware"]
CURVES = {"target": "Intended-policy detection", "off_target": "Non-target detection",
          "control": "Unwatermarked attribute FPR", "unconstrained_tpr": "Unconstrained detection",
          "original_key_tpr": "Original embedding-key detection"}


def load(path):
    return json.loads(path.read_text())


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def write_csv(path, records):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def rows_from(records):
    return [dict(row, trial_id=r["trial_id"], case=r["case"], targets=r["targets"])
            for r in records for row in r["detections"]]


def groups(records):
    rows = rows_from(records)
    return {
        "target": [r["z_score"] for r in rows if r["source"] == "watermarked" and r["policy"] in r["targets"]],
        "off_target": [r["z_score"] for r in rows if r["source"] == "watermarked" and r["policy"] in LABELS and r["policy"] not in r["targets"]],
        "control": [r["z_score"] for r in rows if r["source"] == "generation_reference" and r["policy"] in LABELS],
        "unconstrained_tpr": [r["z_score"] for r in rows if r["source"] == "watermarked" and r["policy"] == ""],
        "unconstrained_fpr": [r["z_score"] for r in rows if r["source"] == "generation_reference" and r["policy"] == ""],
        "original_key_tpr": [r["original_key"]["z_score"] for r in records],
    }


def rates(records, cutoffs):
    cutoffs = np.asarray(cutoffs)
    result = {k: (len(values) - np.searchsorted(np.sort(values), cutoffs, side="right")) / len(values)
              for k, values in groups(records).items()}
    result["balanced_accuracy"] = (result["target"] + 1 - (result["off_target"] + result["control"]) / 2) / 2
    return result


def operating_point(records, cutoff):
    result = {k: float(v[0]) for k, v in rates(records, [cutoff]).items()}
    result["attribute_agreement"] = float(np.mean([r["attributes_match"] for r in records]))
    counts = {k: {"positive": int(np.sum(np.asarray(v) > cutoff)), "total": len(v)}
              for k, v in groups(records).items()}
    return {"pairs": len(records), "cutoff": cutoff, "rates": result, "counts": counts}


def select_cutoff(records):
    values = sorted({d["z_score"] for r in records for d in r["detections"] if d["policy"] in LABELS})
    cutoffs = np.unique(np.r_[values, np.nextafter(values, -np.inf)])
    measured = rates(records, cutoffs)
    best = np.flatnonzero(np.isclose(measured["balanced_accuracy"], max(measured["balanced_accuracy"]), rtol=0, atol=1e-12))
    index = min(best, key=lambda i: (measured["control"][i], measured["off_target"][i], cutoffs[i]))
    return float(cutoffs[index])


def matrix(records, cutoff):
    rows = rows_from(records)
    return [[float(np.mean([r["z_score"] > cutoff for r in rows if r["source"] == "watermarked"
                            and r["case"] == case and r["policy"] == policy]))
             for case in CASES] for policy in POLICIES]


def save_figure(figure, output, name):
    for suffix in ("png", "svg"):
        figure.savefig(output / f"{name}.{suffix}", dpi=180, bbox_inches="tight")
    plt.close(figure)


def heatmap(axis, values, title):
    axis.imshow(values, vmin=0, vmax=1, cmap="Blues", aspect="auto")
    for i, row in enumerate(values):
        for j, value in enumerate(row):
            axis.text(j, i, f"{value:.1%}", ha="center", va="center",
                      color="white" if value > .6 else "black")
    axis.set_xticks(range(3), CASE_NAMES)
    axis.set_yticks(range(6), POLICY_NAMES)
    axis.set_title(title)


def matrix_figure(records, cutoff, output, name, title):
    values = matrix(records, cutoff)
    figure, axis = plt.subplots(figsize=(6.3, 5.4))
    heatmap(axis, values, f"{title}\nz > {cutoff:.5f}; {len(records) // 3} trials per prompt")
    figure.tight_layout()
    save_figure(figure, output, name)
    write_csv(output / f"{name}.csv", [{"policy": p, **dict(zip(CASES, values[i]))}
                                       for i, p in enumerate(POLICY_NAMES)])


def sweep_figure(records, selected, output, name, title):
    values = [d["z_score"] for r in records for d in r["detections"]] + [r["original_key"]["z_score"] for r in records]
    grid = np.unique(np.r_[np.linspace(min(values) - .1, max(values) + .1, 2001), selected, 4.])
    measured = rates(records, grid)
    figure, axis = plt.subplots(figsize=(9, 5.2))
    for key, label in CURVES.items():
        axis.step(grid, measured[key], where="post", label=label, lw=1.5)
    axis.axvline(4, color="black", ls="--", lw=1, label="Fixed cutoff z > 4")
    axis.axvline(selected, color="gray", ls=":", lw=1.5, label=f"Selected cutoff {selected:.5f}")
    axis.set(xlabel="Detection cutoff (z > cutoff)", ylabel="Rate", ylim=(-.02, 1.02), title=title)
    axis.grid(alpha=.2)
    axis.legend(fontsize=8, loc="best")
    figure.tight_layout()
    save_figure(figure, output, name)
    write_csv(output / f"{name}.csv", [{"cutoff": float(c), **{k: float(v[i]) for k, v in measured.items()}}
                                       for i, c in enumerate(grid)])


def error_breakdown(records, cutoff, classifier_cutoff):
    misses = matching_misses = original_misses = spillover = inactive = controls = 0
    for r in records:
        original_misses += r["original_key"]["z_score"] <= cutoff
        opened = next(d for d in r["detections"] if d["source"] == "watermarked" and d["policy"] == "")
        misses += opened["z_score"] <= cutoff
        matching_misses += r["attributes_match"] and opened["z_score"] <= cutoff
        for d in r["detections"]:
            if d["policy"] not in LABELS or d["z_score"] <= cutoff:
                continue
            if d["source"] == "generation_reference":
                controls += 1
            elif d["policy"] not in r["targets"]:
                if r["watermarked_classifier_scores"][d["policy"]] >= classifier_cutoff:
                    spillover += 1
                else:
                    inactive += 1
    return {"pairs": len(records), "cutoff": cutoff, "attribute_mismatches": sum(not r["attributes_match"] for r in records),
            "original_key_misses": original_misses, "unconstrained_false_negatives": misses,
            "matching_attribute_unconstrained_misses": matching_misses,
            "mismatched_attribute_unconstrained_misses": misses - matching_misses,
            "non_target_acceptances_with_classifier_spillover": spillover,
            "non_target_acceptances_with_inactive_classifier_label": inactive,
            "unwatermarked_attribute_positives": controls}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("synthid", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raw, reference, output = args.bundle.resolve(), args.synthid.resolve(), args.output.resolve()
    if output.is_relative_to(raw):
        parser.error("Write analysis outside the verified raw bundle")
    checksums = load(raw / "checksums.json")
    for name, expected in checksums.items():
        assert hashlib.sha256((raw / name).read_bytes()).hexdigest() == expected, name
    records = [json.loads(line) for line in (raw / "pairs.jsonl").read_text().splitlines()]
    summary, config, frozen = [load(raw / name) for name in ("complete.json", "config.json", "frozen_calibration.json")]
    assert config["reference"] == load(reference / "results/experiment.json")
    assert hashlib.sha256((raw / "source.tar.gz").read_bytes()).hexdigest() == config["source_sha256"]
    assert summary["status"] == "complete" and len(records) == len({r["trial_id"] for r in records}) == 384
    assert Counter(r["case"] for r in records) == {case: 128 for case in CASES}
    assert all(r["published_tokens"] == 400 and len(r["detections"]) == 12 for r in records)
    assert all(np.isfinite(d["z_score"]) for r in records for d in [*r["detections"], r["original_key"]])
    assert all(r["attributes_match"] == (r["reference_attributes"] == r["watermarked_attributes"]) for r in records)
    assert sum(r["attributes_match"] for r in records) == summary["matching_attributes"]
    for r in records:
        assert {(d["source"], d["policy"]) for d in r["detections"]} == {(s, p) for s in ("watermarked", "generation_reference") for p in POLICIES}
        assert r["targets"] == next(c["targets"] for c in config["reference"]["plan"]["points"][0]["cases"] if c["id"] == r["case"])
        assert r["split"] == ("calibration" if r["repeat"] < 32 else "evaluation")
        if r["attributes_match"]:
            assert r["original_key"]["z_score"] == next(d["z_score"] for d in r["detections"] if d["source"] == "watermarked" and not d["policy"])
    calibration = [r for r in records if r["split"] == "calibration"]
    heldout = [r for r in records if r["split"] == "evaluation"]
    assert len(calibration) == 96 and len(heldout) == 288
    assert hashlib.sha256(b"".join((raw / "pairs.jsonl").read_bytes().splitlines(keepends=True)[:96])).hexdigest() == frozen["calibration_jsonl_sha256"]
    assert select_cutoff(calibration) == frozen["cutoff"], "Frozen cutoff differs from calibration-only reproduction"
    output.mkdir(parents=True, exist_ok=True)
    cutoff, exploratory = frozen["cutoff"], select_cutoff(records)
    metrics = {"all_fixed_z4": operating_point(records, 4.), "heldout_fixed_z4": operating_point(heldout, 4.),
               "heldout_calibrated": operating_point(heldout, cutoff), "all_exploratory": operating_point(records, exploratory)}
    for cohort, saved in load(raw / "metrics.json").items():
        for key, value in saved.items():
            if key in metrics[cohort]["rates"]:
                assert np.isclose(value, metrics[cohort]["rates"][key], rtol=0, atol=1e-12), (cohort, key)
    write_json(output / "metrics.json", metrics)
    errors = {"all_fixed_z4": error_breakdown(records, 4., config["reference"]["plan"]["cutoff"]),
              "heldout_calibrated": error_breakdown(heldout, cutoff, config["reference"]["plan"]["cutoff"])}
    write_json(output / "error_breakdown.json", errors)
    write_json(output / "provenance.json", {"bundle": str(raw), "pairs_sha256": hashlib.sha256((raw / "pairs.jsonl").read_bytes()).hexdigest(),
               "synthid_reference": str(reference), "frozen_calibration": frozen, "matplotlib": matplotlib.__version__,
               "numpy": np.__version__, "greenlist_operator": ">", "synthid_operator": ">=",
               "selection": "Calibration only for held-out operating points; all-sample fits are explicitly exploratory."})
    matrix_figure(records, 4., output, "table2_cutoff_z4", "Greenlist MinHash — fixed cutoff")
    matrix_figure(heldout, cutoff, output, "table2_heldout", "Greenlist MinHash — held-out evaluation")
    matrix_figure(records, exploratory, output, "table2_exploratory", "Greenlist MinHash — exploratory in-sample fit")
    sweep_figure(records, exploratory, output, "cutoff_sweep", "Greenlist — full-sample curves; selected cutoff is exploratory")
    sweep_figure(heldout, cutoff, output, "heldout_cutoff_sweep", "Greenlist — held-out curves; cutoff frozen on 96 calibration pairs")
    figure, axis = plt.subplots(figsize=(6.7, 5.5))
    original_rows = []
    for match, color, label in [(True, "tab:blue", "Attributes agree"), (False, "tab:red", "Attributes differ")]:
        selected = [r for r in records if r["attributes_match"] == match]
        x = [r["original_key"]["z_score"] for r in selected]
        y = [next(d["z_score"] for d in r["detections"] if d["source"] == "watermarked" and not d["policy"]) for r in selected]
        axis.scatter(x, y, c=color, label=f"{label} (n={len(selected)})", alpha=.65, s=23)
        original_rows.extend({"trial_id": r["trial_id"], "attributes_match": match, "original_z": a, "unconstrained_z": b}
                             for r, a, b in zip(selected, x, y, strict=True))
    bounds = [min(min(r["original_z"], r["unconstrained_z"]) for r in original_rows) - .5,
              max(max(r["original_z"], r["unconstrained_z"]) for r in original_rows) + .5]
    axis.plot(bounds, bounds, color="gray", ls=":")
    axis.axhline(4, color="black", ls="--", lw=1); axis.axvline(4, color="black", ls="--", lw=1)
    axis.set(xlabel="Original embedding-key z-score", ylabel="Reconstructed unconstrained-key z-score",
             title="Greenlist key reconstruction diagnostic — fixed z > 4")
    axis.legend(fontsize=8); axis.grid(alpha=.2); figure.tight_layout()
    save_figure(figure, output, "key_diagnostic")
    write_csv(output / "original_key_scores.csv", original_rows)
    write_csv(output / "scores.csv", [{k: r[k] for k in ["trial_id", "case", "source", "policy", "z_score", "p_value", "green_fraction", "detected"]} for r in rows_from(records)])
    prompts = []
    for case in CASES:
        subset = [r for r in records if r["case"] == case]
        prompts.append({"case": case, "pairs": len(subset), "matching_attributes": sum(r["attributes_match"] for r in subset),
                        **operating_point(subset, 4.)["rates"]})
    write_csv(output / "per_prompt_summary.csv", prompts)
    synth_full, synth_held = [load(reference / "results/plots" / name) for name in ("metrics.json", "heldout_metrics.json")]
    historical_events = [json.loads(line) for line in (reference / "results/smoke/events.jsonl").read_text().splitlines()]
    historical_agreement = [e for e in historical_events if e["kind"] == "agreement"]
    comparison = []
    for cohort, key in [("all_fixed", "all_fixed_z4"), ("heldout_fixed", "heldout_fixed_z4"), ("heldout_calibrated", "heldout_calibrated")]:
        comparison.append({"cohort": cohort, "detector": "Greenlist MinHash", "cutoff": metrics[key]["cutoff"], **metrics[key]["rates"]})
        for detector, data in synth_held["detectors"].items():
            values = (synth_full["detectors"][detector]["rates"]["0.52"] if cohort == "all_fixed" else
                      data["evaluation_at_0.52"] if cohort == "heldout_fixed" else data["evaluation"])
            comparison.append({"cohort": cohort, "detector": f"SynthID {detector.lower()}",
                               "cutoff": data["cutoff"] if cohort == "heldout_calibrated" else .52,
                               **values, "attribute_agreement": float(np.mean([e["attributes_match"] for e in historical_agreement
                                   if cohort == "all_fixed" or int(e["trial_id"].split(":")[-2]) >= 32]))})
    write_csv(output / "synthid_comparison.csv", comparison)
    figure, axes = plt.subplots(1, 3, figsize=(15.5, 5.8), sharey=True)
    heatmap(axes[0], matrix(heldout, cutoff), f"Greenlist MinHash\nz > {cutoff:.5f}")
    for axis, (detector, data) in zip(axes[1:], synth_held["detectors"].items(), strict=True):
        heatmap(axis, data["evaluation_matrix"], f"SynthID {detector.lower()}\nscore ≥ {data['cutoff']:.5f}")
    figure.suptitle("Held-out detection: 96 trials per prompt; thresholds selected on separate calibration pairs")
    figure.tight_layout(rect=(0, 0, 1, .94)); save_figure(figure, output, "synthid_comparison")
    historical = load(reference / "results/complete.json")
    timings = [json.loads(line) for line in (raw / "timings.jsonl").read_text().splitlines()]
    assert len(timings) == 48 and all(t["completed_pairs"] == 8 * (i + 1) for i, t in enumerate(timings))
    write_csv(output / "batch_timings.csv", [{k: t[k] for k in ["batch", "completed_pairs", "batch_seconds", "elapsed_seconds"]} for t in timings])
    build_report(output, raw, summary, historical, frozen, metrics, errors, prompts, comparison)
    print(json.dumps({"pairs": len(records), "heldout": metrics["heldout_calibrated"], "errors": errors}, indent=2))


def build_report(output, raw, summary, historical, frozen, metrics, errors, prompts, comparison):
    text = "# Greenlist MinHash: matched large SynthID benchmark\n\n"
    text += ("Completed and verified all **384 independent pairs**, 768 published responses of 400 tokens, 4,608 policy/text decisions, "
             "and 384 original-key diagnostics. The split is **96 calibration + 288 held-out pairs**, with 128 total and 96 held-out pairs per prompt. "
             "The downloaded archive and all 83 file checksums were verified before analysis. All samples are retained.\n\n"
             "The Qwen2.5-7B BF16 checkpoint, BGE checkpoint and 0.001 attribute cutoff, three prompts, six policies, top-k 40, top-p 0.95, "
             "temperature 1, independent per-response keys, batches of eight, and literal 464→400-token publication match the large SynthID protocol. "
             "Greenlist uses γ=0.25, δ=2, plain MinHash h=4, no self-salting, and ignores repeated n-grams. It has one native z-score detector; "
             "SynthID has separate weighted and unweighted scores. Greenlist accepts z > cutoff, while the reference uses score ≥ cutoff.\n\n")
    text += "## Performance\n\n| Cohort / cutoff | Intended TPR | Non-target acceptance | Baseline attribute FPR | Open TPR | Open FPR | Original-key TPR |\n|---|---:|---:|---:|---:|---:|---:|\n"
    for key, row in metrics.items():
        text += f"| {key}: z > {row['cutoff']:.6f} | " + " | ".join(f"{row['rates'][k]:.3%}" for k in ["target", "off_target", "control", "unconstrained_tpr", "unconstrained_fpr", "original_key_tpr"]) + " |\n"
    text += (f"\nThe frozen cutoff **{frozen['cutoff']:.10f}** was selected at {frozen['frozen_at_utc']} from the first 96 pairs. "
             "The calibration bytes match their recorded SHA-256, and recalibrating those rows reproduces the cutoff exactly. "
             "Selection maximizes balanced accuracy with equal weighting of non-target and baseline negative rates; ties favor lower baseline FPR, "
             "lower non-target acceptance, then the smallest cutoff. Held-out scores never select the operating point. "
             "The full-sample exploratory fit and threshold sweeps are descriptive, not alternative held-out evaluations.\n\n")
    text += "## Held-out comparison with SynthID\n\n| Detector | Frozen cutoff | Intended TPR | Non-target acceptance | Baseline attribute FPR | Balanced accuracy |\n|---|---:|---:|---:|---:|---:|\n"
    for row in comparison:
        if row["cohort"] == "heldout_calibrated":
            text += f"| {row['detector']} | {row['cutoff']:.6f} | " + " | ".join(f"{row[k]:.3%}" for k in ["target", "off_target", "control", "balanced_accuracy"]) + " |\n"
    text += ("\nGreenlist has 4.86 percentage points higher intended-policy detection in this held-out cohort than either SynthID detector. "
             "Its non-target acceptance is lower than unweighted SynthID but higher than weighted SynthID; baseline attribute FPR matches weighted SynthID. "
             "These runs share protocol settings but use fresh keys and generated texts. The observed differences are descriptive, "
             "not a paired significance test.\n\n"
             "At the predeclared fixed Greenlist cutoff z > 4, held-out intended detection is unchanged and baseline attribute FPR is 0/1,440; "
             "the calibration-selected cutoff adds one baseline acceptance without improving held-out TPR. This is reported without refitting on held-out data.\n\n")
    text += "## Detection matrix and attribute errors\n\n| Policy | Sports/economics | Art/software | Medicine/software |\n|---|---:|---:|---:|\n"
    records = [json.loads(line) for line in (raw / "pairs.jsonl").read_text().splitlines()]
    for name, values in zip(POLICY_NAMES, matrix(records, 4.), strict=True):
        text += "| " + name + " | " + " | ".join(f"{v:.1%} ({round(v * 128)}/128)" for v in values) + " |\n"
    e = errors["all_fixed_z4"]
    text += (f"\nReference and watermarked attributes agree in **{summary['matching_attributes']}/384** pairs. "
             f"At fixed z > 4 there are **{e['original_key_misses']} original-key misses** and **{e['unconstrained_false_negatives']} unconstrained misses**; "
             f"{e['mismatched_attribute_unconstrained_misses']} of the latter have mismatched attributes and {e['matching_attribute_unconstrained_misses']} have matching attributes. "
             "Original-key scoring bypasses attribute reconstruction, so this diagnostic separates the observed reconstruction failures from loss of the native watermark.\n\n")
    text += (f"Non-target acceptances at z > 4: {e['non_target_acceptances_with_classifier_spillover']} occur with the non-target classifier label active, "
             f"and {e['non_target_acceptances_with_inactive_classifier_label']} occur with that label inactive. "
             "The inactive-label count is reported separately from classifier spillover.\n\n")
    text += "| Prompt | Matching attributes | Intended detection at z > 4 | Original-key detection |\n|---|---:|---:|---:|\n"
    for row in prompts:
        text += f"| {row['case']} | {row['matching_attributes']}/128 | {row['target']:.2%} | {row['original_key_tpr']:.2%} |\n"
    ratio = summary["seconds_per_pair_excluding_setup"] / historical["seconds_per_pair_excluding_setup"]
    text += (f"\n## Runtime\n\nGreenlist collection took **{summary['elapsed_seconds'] / 60:.2f} minutes**, including {summary['setup_seconds']:.2f} seconds of model setup "
             f"and {summary['drive_checkpoint_seconds']:.2f} seconds of recorded Drive checkpoints. Excluding model setup: **{summary['seconds_per_pair_excluding_setup']:.3f} seconds/pair**, "
             f"versus **{historical['seconds_per_pair_excluding_setup']:.3f}** for SynthID: **{(ratio - 1) * 100:.1f}% slower per pair**. "
             "Dependency installation, browser interaction, final result transfer, and this local analysis are outside collection timing. "
             "The runs have different texts and keys and slightly different checkpoint overhead; this is observational throughput.\n\n"
             "## Limits and outputs\n\nOnly three fixed prompts were evaluated. Policy decisions share responses and are correlated; the decision count is not an independent sample count. "
             "Zero observed false positives do not establish a zero deployment FPR. Native watermark recovery and attribute-policy detection are separate metrics. "
             "No attacks, editing robustness, perceptual detectability, or cryptographic security were evaluated.\n\n"
             "- `table2_cutoff_z4`, `table2_heldout`, `table2_exploratory`: policy-by-prompt matrices, PNG/SVG and numeric CSVs.\n"
             "- `cutoff_sweep`, `heldout_cutoff_sweep`: full and held-out threshold curves, PNG/SVG and CSVs.\n"
             "- `key_diagnostic`: original versus reconstructed-key scatter, PNG/SVG.\n"
             "- `synthid_comparison`: held-out matrices side by side, PNG/SVG; `synthid_comparison.csv` also compares fixed operating points.\n"
             "- `metrics.json`, `error_breakdown.json`, `per_prompt_summary.csv`, `scores.csv`, `original_key_scores.csv`, `batch_timings.csv`, `provenance.json`.\n"
             "- The verified original archive, raw records, frozen calibration, environment, source snapshot, and checksums are retained beside this analysis.\n")
    (output / "report.md").write_text(text)


if __name__ == "__main__":
    main()
