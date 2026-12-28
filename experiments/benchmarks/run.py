"""Plan and collect observations. Reporting runs independently."""

import argparse
import os
import shutil
import subprocess
from dataclasses import asdict
from math import isfinite
from pathlib import Path
from time import monotonic, perf_counter_ns

from .bundle import BundleWriter, encode_json, read_bundle
from .suites import SUITES, planned_ids, resolve, trial_id


def chunks(values, size):
    if size < 1:
        raise ValueError("batch or key-group size must be positive")
    for start in range(0, len(values), size):
        yield values[start : start + size]


def error(writer, stage, exc):
    writer.record("error", stage=stage, error_type=type(exc).__name__)


def add_response(
    writer,
    runtime,
    role,
    text,
    *,
    options,
    source_response_id=None,
    attributes=None,
    labels=None,
    baseline_source=None,
):
    return writer.record_response(
        text,
        role=role,
        requested_tokens=options.max_new_tokens,
        tokenize=runtime.token_ids,
        attributes=attributes,
        labels=labels,
        source_response_id=source_response_id,
        baseline_source=baseline_source,
    )


def agreement(writer, runtime, responses, sources):
    classified = {}
    for text, response_id in responses.values():
        if response_id in classified:
            continue
        with writer.timing(
            "pair_classification", response_id=response_id, synchronize=runtime.sync
        ):
            value = runtime.classify(text)
        observation = writer.record(
            "classification",
            response_id=response_id,
            phase="published_pair",
            status="ok",
            **value,
        )
        classified[response_id] = observation, value
    marked_id = responses["watermarked"][1]
    marked_observation, marked = classified[marked_id]
    for source in sources:
        baseline_id = responses[source][1]
        base_observation, base = classified[baseline_id]
        writer.record(
            "agreement",
            baseline_source=source,
            baseline_response_id=baseline_id,
            watermarked_response_id=marked_id,
            baseline_classification_id=base_observation,
            watermarked_classification_id=marked_observation,
            reason=None,
            attributes_match=base["attributes"] == marked["attributes"],
            both_empty=not base["labels"] and not marked["labels"],
        )


def attribute_metadata(events, role, index=0):
    """Read diagnostics only while formatting benchmark observations."""
    matches = [
        event["payload"] for event in events
        if event.get("namespace") == "attributes"
        and event.get("name") == "encoded"
        and event.get("attribute_role") == role
        and event.get("batch_index", 0) == index
    ]
    if not matches:
        return {"attributes": None, "labels": None}
    if len(matches) != 1:
        raise ValueError("Expected one attribute observation per result")
    return {key: matches[0][key] for key in ("attributes", "labels")}


def record_detection(writer, result, diagnostics, index=0):
    if result.score is not None and not isfinite(result.score):
        raise ValueError("detector returned a non-finite score")
    weighted = [
        event["payload"]["weighted_mean_score"] for event in diagnostics
        if event.get("namespace") == "synthid" and event.get("name") == "detector_scores"
        and event.get("batch_index", 0) == index
    ]
    writer.record(
        "detection",
        detected=result.detected,
        score=result.score,
        **attribute_metadata(diagnostics, "detection", index),
        status="ok",
        **({"weighted_mean_score": weighted[0]} if weighted else {}),
    )


def detect_group(
    writer, runtime, scheme, responses, policies, keys, sources, batch_limit
):
    for source in ["watermarked", *sources]:
        for policy, key in keys.items():
            fields = {"policy": policy, "baseline_source": source}
            candidates = [
                (trial, trial_responses[source])
                for trial, trial_responses in responses.items()
                if policy in policies[trial]
            ]
            for group in chunks(candidates, batch_limit):
                if len(group) == 1:
                    ((trial, (text, response_id)),) = group
                    with writer.scope(
                        trial_id=trial, response_id=response_id, batch_size=1, **fields
                    ):
                        with writer.capture() as diagnostics:
                            with writer.timing("detect", synchronize=runtime.sync):
                                result = scheme.detect(key, text)
                        record_detection(writer, result, diagnostics)
                    continue

                trial_ids = [trial for trial, _ in group]
                texts = [text for _, (text, _) in group]
                with writer.capture() as diagnostics:
                    with (
                        writer.scope(trial_ids=trial_ids, batch_size=len(group), **fields),
                        writer.timing("detect_batch", synchronize=runtime.sync),
                    ):
                        results = list(scheme.detect_batch(key, texts))
                        if len(results) != len(texts):
                            raise ValueError("Detection batch did not return one result per response")
                for index, ((trial, (_, response_id)), result) in enumerate(zip(group, results, strict=True)):
                    with writer.scope(trial_id=trial, response_id=response_id, **fields):
                        record_detection(writer, result, diagnostics, index)


def run_group(
    writer, runtime, scheme, point, options, group, keys_for, *, batch_limit, repeat
):
    from attribute_based_watermarking import AttributePolicy

    sources = point["baseline_sources"]
    trials = [trial for trial, _, _ in group]
    policies = {trial: keys_for[case["id"]] for trial, case, _ in group}
    for trial, case, (effective, tokens) in group:
        writer.record(
            "trial",
            trial_id=trial,
            case_id=case["id"],
            prompt=case["prompt"],
            effective_prompt=effective,
            input_ids=tokens,
            targets=case["targets"],
            policies=list(policies[trial]),
            key_group_id=trials[0],
            repeat=repeat,
            views=point.get("views", []),
        )
    responses = {trial: {} for trial in trials}
    keys = {}
    with writer.scope(trial_ids=trials, key_group_id=trials[0]):
        with writer.timing("keygen", synchronize=runtime.sync):
            master = scheme.keygen()
        for policy in dict.fromkeys(
            policy for trial in trials for policy in policies[trial]
        ):
            with writer.timing("issue", synchronize=runtime.sync, policy=policy):
                keys[policy] = scheme.issue(
                    master, AttributePolicy.require(*((policy,) if policy else ()))
                )
        generate_marked(
            writer, runtime, scheme, point, options, group, responses, master, batch_limit
        )
        for trial in trials:
            reference = runtime.references.pop(trial, None)
            if "generation_reference" in sources:
                if reference is None:
                    raise ValueError(f"Missing generation reference for trial {trial}")
                with (
                    writer.scope(trial_id=trial),
                    writer.timing(
                        "baseline_reference_reuse",
                        response_id=reference[1],
                        reused=True,
                    ),
                ):
                    responses[trial]["generation_reference"] = reference
        for source in (item for item in sources if item != "generation_reference"):
            for batch in chunks(group, batch_limit):
                generate_controls(
                    writer,
                    runtime,
                    point,
                    options,
                    source,
                    repeat,
                    batch,
                    responses,
                )
        for trial, trial_responses in responses.items():
            with writer.scope(trial_id=trial):
                agreement(writer, runtime, trial_responses, sources)
        if point.get("text_quality"):
            record_quality(writer, runtime, responses, group)
        detect_group(
            writer, runtime, scheme, responses, policies, keys, sources, batch_limit
        )
    for trial in trials:
        writer.record("trial_end", trial_id=trial, status="ok")


def generate_marked(
    writer, runtime, scheme, point, options, group, responses, master, batch_limit
):
    size = batch_limit if point["family"] == "synthid" else 1
    for batch in chunks(group, size):
        ids = [trial for trial, _, _ in batch]
        prompts = [rendered[0] for _, _, rendered in batch]
        with writer.scope(trial_ids=ids, batch_id=ids[0], batch_size=len(ids)):
            with writer.capture() as diagnostics:
                if len(ids) == 1:
                    with (
                        writer.scope(trial_id=ids[0]),
                        writer.timing("generate", synchronize=runtime.sync),
                    ):
                        generated = [scheme.generate(master, prompts[0], options=options)]
                else:
                    with writer.timing("generate_batch", synchronize=runtime.sync):
                        generated = list(scheme.generate_batch(master, prompts, options=options))
                        if len(generated) != len(ids):
                            raise ValueError("Generation batch did not return one result per prompt")
            for index, (trial, output) in enumerate(zip(ids, generated, strict=True)):
                with writer.scope(trial_id=trial):
                    response_id = add_response(
                        writer, runtime, "watermarked", output.text, options=options,
                        **attribute_metadata(diagnostics, "generation", index),
                    )
                    for event in diagnostics:
                        if (
                            event.get("namespace") == "synthid"
                            and event.get("name") == "original_key_score"
                            and event.get("batch_index", 0) == index
                        ):
                            writer.emit("synthid", "original_key_detection", event["payload"], response_id=response_id)
                responses[trial]["watermarked"] = (output.text, response_id)


def record_quality(writer, runtime, responses, group):
    for trial, _, prompt in group:
        with writer.scope(trial_id=trial):
            for role, (text, response_id) in responses[trial].items():
                with writer.timing(
                    "quality.token_nll", synchronize=runtime.sync, response_id=response_id
                ):
                    scores = runtime.token_nll(prompt[1], text)
                writer.record(
                    "quality",
                    response_id=response_id,
                    source=role,
                    token_nll=scores,
                    scorer="generation_model",
                    status="ok",
                )


def generate_controls(
    writer, runtime, point, options, source, repeat, batch, responses
):
    pending = []
    shared = source == "shared_control"
    for trial, case, (prompt, _) in batch:
        cache_key = (case["id"], repeat, prompt, options, point["raw_margin"])
        cached = runtime.shared_controls.get(cache_key) if shared else None
        if cached is None:
            pending.append((trial, prompt, cache_key))
            continue
        text, original_id = cached
        with (
            writer.scope(trial_id=trial),
            writer.timing(
                "baseline_shared_reuse", response_id=original_id, reused=True
            ),
        ):
            response_id = add_response(
                writer,
                runtime,
                "baseline",
                text,
                options=options,
                source_response_id=original_id,
                baseline_source=source,
            )
        responses[trial][source] = (text, response_id)
    if not pending:
        return
    ids = [item[0] for item in pending]
    with writer.scope(trial_ids=ids, batch_size=len(ids), batch_id=ids[0]):
        with writer.timing(
            "baseline_generate", synchronize=runtime.sync, baseline_source=source
        ):
            texts = list(runtime.controls([item[1] for item in pending], options, point))
            if len(texts) != len(ids):
                raise ValueError("Control batch did not return one result per prompt")
        for (trial, _, cache_key), text in zip(pending, texts, strict=True):
            with writer.scope(trial_id=trial):
                response_id = add_response(
                    writer,
                    runtime,
                    "baseline",
                    text,
                    options=options,
                    baseline_source=source,
                )
            responses[trial][source] = (text, response_id)
            if shared:
                runtime.shared_controls[cache_key] = (text, response_id)


def policies_and_groups(runtime, plan, cases):
    source = plan["policy_source"]
    if source in {"all_labels", "open"}:
        policy = ("", *plan["vocabulary"]) if source == "all_labels" else ("",)
        return {case["id"]: policy for case in cases}, [cases]
    if source not in {"assigned_topic", "bge_prompt_top1"}:
        raise ValueError(f"Unknown benchmark policy source: {source!r}")
    groups = {}
    policies = {}
    for case in cases:
        label = (
            case["targets"][0]
            if source == "assigned_topic"
            else runtime.pick_policy(case["prompt"])
        )
        case["targets"] = [label]
        policies[case["id"]] = (label,)
        groups.setdefault(label, []).append(case)
    return policies, list(groups.values())


def git_source():
    snapshot = os.environ.get("BENCHMARK_SOURCE_ARCHIVE")
    signature = os.environ.get("BENCHMARK_SOURCE_SHA256")
    if snapshot is not None or signature is not None:
        from .transfer import digest

        if not snapshot or not signature or digest(snapshot) != signature:
            raise ValueError("source archive and its matching SHA-256 are required")
        return {"snapshot_sha256": signature}
    root = Path(__file__).resolve().parents[2]

    def git(*args):
        return subprocess.run(
            ["git", *args], cwd=root, capture_output=True, text=True, check=True
        ).stdout.strip()

    try:
        return {
            "commit": git("rev-parse", "HEAD"),
            "dirty": bool(git("status", "--porcelain")),
        }
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError("Run from a Git checkout or supply a verified source archive") from exc


def collect(plan, output, *, runtime_factory=None, checkpoint=None, retry_from=None):
    """Collect into a new bundle, replaying whole key groups on retry."""
    if runtime_factory is None:
        from .runtime import BenchmarkRuntime

        runtime_factory = BenchmarkRuntime
    from .runtime import options_for

    finished = set()
    parent = None
    if retry_from:
        parent, events, _ = read_bundle(retry_from)
        original = parent["plan"]
        comparable = plan
        if "prompt_library" not in original:
            # Older bundles captured prompt inputs in their resolved points.
            original = {
                key: value for key, value in original.items() if key != "source"
            }
            comparable = {
                key: value for key, value in plan.items() if key != "prompt_library"
            }
        if comparable != original:
            raise ValueError("Retry requires the same resolved plan as its source run")
        finished = set(parent.get("inherited_completed", []))
        finished.update(
            event["trial_id"]
            for event in events
            if event["kind"] == "trial_end" and not event.get("warmup")
        )
        if set(planned_ids(plan)) <= finished:
            raise ValueError("Source run has no unfinished trials")
    manifest = {
        "plan": plan,
        "planned_ids": planned_ids(plan),
        "protocol_version": 1,
        "source": git_source(),
        "parent_run_id": parent["run_id"] if parent else None,
        "inherited_completed": sorted(finished),
        "synthid_weighting": {"schedule": "linear", "start": 10, "end": 1},
    }
    started = perf_counter_ns()
    completed = 0
    with BundleWriter(output, manifest) as writer:
        def finish(status):
            writer.record(
                "run_end",
                status=status,
                completed_trials=completed,
                trial_errors=0,
                logging_errors=writer.extension_errors,
                elapsed_ns=perf_counter_ns() - started,
            )

        try:
            if retry_from:
                destination = writer.directory / "parents" / parent["run_id"]
                destination.parent.mkdir(mode=0o700)
                destination.mkdir(mode=0o700)
                for name in ("manifest.json", "events.jsonl"):
                    if (retry_from / name).is_file():
                        shutil.copyfile(retry_from / name, destination / name)
                        (destination / name).chmod(0o600)
                if (retry_from / "parents").is_dir():
                    shutil.copytree(retry_from / "parents", destination / "parents")
            with writer.timing("setup"):
                runtime = runtime_factory(plan, writer)
            for point in plan["points"]:
                options = options_for(point)
                cases = [dict(case) for case in point["cases"]]
                with writer.scope(scheme=point["family"], condition=point["point_id"]):
                    scheme = runtime.scheme(point, options)
                    writer.record(
                        "configuration",
                        fingerprint=scheme.fingerprint,
                        specification=scheme.specification,
                        options=asdict(options),
                        token_budget=point["token_budget"],
                        baseline_sources=point["baseline_sources"],
                    )
                    policies, groups = policies_and_groups(runtime, plan, cases)
                    warmup = cases[0]
                    for index in range(plan["warmup"]):
                        warmup_id = f"warmup:{trial_id(point, index, warmup)}"
                        with writer.scope(warmup=True):
                            run_group(
                                writer,
                                runtime,
                                scheme,
                                point,
                                options,
                                [(warmup_id, warmup, runtime.prompt(warmup["prompt"]))],
                                policies,
                                batch_limit=1,
                                repeat=-1 - index,
                            )
                    for repeat in range(point["repeats"]):
                        runtime.set_seed(plan["seed"] + repeat)
                        for group in groups:
                            key_group = plan["key_group"]
                            group_size = len(group) if key_group is None else key_group
                            for items in chunks(group, group_size):
                                trials = [trial_id(point, repeat, case) for case in items]
                                if all(trial in finished for trial in trials):
                                    continue
                                work = [
                                    (trial, case, runtime.prompt(case["prompt"]))
                                    for trial, case in zip(trials, items)
                                ]
                                run_group(
                                    writer,
                                    runtime,
                                    scheme,
                                    point,
                                    options,
                                    work,
                                    policies,
                                    batch_limit=point["batch_size"],
                                    repeat=repeat,
                                )
                                completed += len(work)
                                if checkpoint is not None:
                                    checkpoint(writer)
        except BaseException as exc:
            error(writer, "collection", exc)
            finish("failed")
            raise
        finish("complete")
        return 0


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "command", choices=("plan", "run"),
        help="Print the resolved plan without loading models, or collect a raw run bundle",
    )
    cli.add_argument("--suite", choices=SUITES, default="paper")
    cli.add_argument(
        "--prompt-library",
        metavar="NAME_OR_JSON",
        help="Use a built-in library (including vocabulary-essays) or a JSON library path",
    )
    cli.add_argument(
        "--experiment", choices=("all", "matrix", "fpr", "tpr", "timing"), default="all"
    )
    cli.add_argument("--scheme", choices=("all", "prc", "synthid"), default="all")
    cli.add_argument(
        "--cases", type=int, help="Cap prompt cases per condition in library order"
    )
    cli.add_argument("--repeats", type=int, help="Override repetitions per prompt")
    cli.add_argument("--model")
    cli.add_argument("--model-revision")
    cli.add_argument("--classifier", choices=("bge", "keyword"))
    cli.add_argument("--classifier-revision")
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--dtype", choices=("fp16", "bf16", "fp32"), default="fp16")
    cli.add_argument(
        "--seed", type=int, help="Seed model sampling. Watermark keys use system randomness"
    )
    cli.add_argument("--warmup", type=int)
    cli.add_argument("--batch-size", type=int)
    cli.add_argument("--synthid-depth", type=int)
    cli.add_argument("--synthid-threshold", type=float)
    cli.add_argument(
        "--prc-start-token-id", type=int,
        help="Explicit PRC context start token for tokenizers without a BOS token",
    )
    cli.add_argument(
        "--detailed-timing", action="store_true", help="Synchronize nested CUDA timings"
    )
    cli.add_argument(
        "--output", type=Path, help="New directory for manifest.json and events.jsonl"
    )
    cli.add_argument(
        "--checkpoint-dir", type=Path, help="Export archives at key-group boundaries"
    )
    cli.add_argument("--checkpoint-seconds", type=float, default=120.0)
    cli.add_argument(
        "--retry-from", type=Path, help="Resume unfinished key groups from a previous raw bundle"
    )
    return cli


def main():
    cli = parser()
    args = cli.parse_args()
    for name in (
        "cases",
        "repeats",
        "batch_size",
        "synthid_depth",
        "checkpoint_seconds",
    ):
        value = getattr(args, name)
        if value is not None and (value <= 0 or not isfinite(value)):
            cli.error(f"--{name.replace('_', '-')} must be positive")
    if args.warmup is not None and args.warmup < 0:
        cli.error("--warmup must be nonnegative")
    if args.command == "run" and args.output is None:
        cli.error("run requires --output")
    if (
        args.checkpoint_dir
        and args.output
        and args.checkpoint_dir.resolve().is_relative_to(args.output.resolve())
    ):
        cli.error("--checkpoint-dir must be outside the raw bundle")
    try:
        plan = resolve(args)
    except (TypeError, ValueError) as exc:
        cli.error(str(exc))
    if args.command == "plan":
        print(encode_json({"plan": plan, "planned_ids": planned_ids(plan)}))
        return 0
    next_checkpoint = monotonic() + args.checkpoint_seconds

    def checkpoint(writer):
        nonlocal next_checkpoint
        if monotonic() >= next_checkpoint:
            from .transfer import pack

            with writer.timing("checkpoint_export"):
                pack(
                    writer.directory,
                    args.checkpoint_dir
                    / f"{writer.manifest['run_id']}-{writer.next_id}.tar.gz",
                )
            next_checkpoint = monotonic() + args.checkpoint_seconds

    return collect(
        plan,
        args.output,
        checkpoint=checkpoint if args.checkpoint_dir else None,
        retry_from=args.retry_from,
    )


if __name__ == "__main__":
    raise SystemExit(main())
