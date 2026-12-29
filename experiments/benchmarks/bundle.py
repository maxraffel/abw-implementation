"""Store and validate observations using the shared diagnostic recorder."""

import json
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter_ns
from uuid import uuid4

from attribute_based_watermarking.metadata import MetadataRecorder, encode_json

SCHEMA_VERSION = 3
OUTCOMES = {"complete", "failed", "interrupted"}
REFERENCES = {
    "stage": ("parent_stage_id", "response_id"),
    "timing": ("parent_stage_id", "response_id"),
    "response": ("source_response_id",),
    "classification": ("response_id",),
    "detection": ("response_id",),
    "quality": ("response_id",),
    "agreement": (
        "baseline_response_id",
        "watermarked_response_id",
        "baseline_classification_id",
        "watermarked_classification_id",
    ),
    "scheme": ("response_id",),
}


def now():
    return datetime.now(UTC).isoformat()


def read_json(data):
    def reject(value):
        raise ValueError(f"Non-finite JSON value: {value}")

    return json.loads(data, parse_constant=reject)


class BundleWriter(MetadataRecorder):
    def __init__(self, directory, manifest):
        self.directory = Path(directory)
        self.manifest = {
            **manifest,
            "schema_version": SCHEMA_VERSION,
            "run_id": uuid4().hex,
            "started_at": now(),
        }
        self.directory.mkdir(parents=True, exist_ok=False, mode=0o700)
        (self.directory / "manifest.json").write_text(
            encode_json(self.manifest) + "\n",
            encoding="utf-8",
        )
        self.stream = (self.directory / "events.jsonl").open("x", encoding="utf-8")
        super().__init__(self._write_event)

    def _write_event(self, event):
        self.stream.write(encode_json(event) + "\n")
        self.stream.flush()

    def __enter__(self):
        self.started = perf_counter_ns()
        return self

    def __exit__(self, exc_type, exc, traceback):
        try:
            if self.sink_error is None:
                status = "complete" if exc is None else "failed" if isinstance(exc, Exception) else "interrupted"
                try:
                    self.record(
                        "run_end", status=status,
                        error_type=exc_type.__name__ if exc_type else None,
                        error_message=str(exc) if exc is not None else None,
                        elapsed_ns=perf_counter_ns() - self.started,
                    )
                except BaseException:
                    if exc is None:
                        raise
        finally:
            try:
                self.stream.close()
            except OSError:
                if exc is None and self.sink_error is None:
                    raise

    def record_response(
        self,
        text,
        *,
        role,
        requested_tokens,
        tokenize,
        source_response_id=None,
        tokenization_stage="response_tokenization",
        **fields,
    ):
        with self.timing(tokenization_stage):
            token_ids = tokenize(text)
        return self.record(
            "response",
            role=role,
            text=None if source_response_id else text,
            token_ids=token_ids,
            requested_tokens=requested_tokens,
            actual_tokens=len(token_ids),
            source_response_id=source_response_id,
            **fields,
        )


def read_bundle(directory):
    directory = Path(directory)
    manifest = read_json((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported bundle schema {manifest.get('schema_version')!r}"
        )
    planned_ids = manifest["planned_ids"]
    planned = set(planned_ids)
    if len(planned) != len(planned_ids):
        raise ValueError("Duplicate planned trial ID")
    events = []
    inherited = set(manifest.get("inherited_completed", []))
    if inherited - planned:
        raise ValueError("Unknown inherited trial ID")
    started = set()
    finished = set()
    terminal = None
    truncated = False
    with (directory / "events.jsonl").open("rb") as stream:
        for number, line in enumerate(stream, 1):
            if not line.endswith(b"\n"):
                if terminal:
                    raise ValueError("Trailing data after run_end")
                truncated = True
                break
            try:
                event = read_json(line)
                kind = event["kind"]
                if not isinstance(kind, str) or event["id"] != number or terminal:
                    raise ValueError("Invalid event sequence")
                trial = event.get("trial_id")
                if kind == "trial":
                    if trial in started or (
                        not event.get("warmup") and trial not in planned
                    ):
                        raise ValueError(f"Unexpected trial {trial}")
                    started.add(trial)
                elif trial is not None and trial not in started:
                    raise ValueError(f"Unknown trial {trial}")
                if kind == "trial_complete":
                    if trial is None or trial in finished:
                        raise ValueError(f"Invalid trial completion {trial}")
                    finished.add(trial)
                if kind in {"timing", "run_end"} and event["status"] not in OUTCOMES:
                    raise ValueError("Invalid operation outcome")
                if kind == "run_end":
                    terminal = event
                if any(item not in started for item in event.get("trial_ids", ())):
                    raise ValueError("Unknown trial in batch")
                for field in (*REFERENCES.get(kind, ()), "stage_id"):
                    value = event.get(field)
                    if value is None:
                        continue
                    if type(value) is not int or not 0 < value < number:
                        raise ValueError(f"Invalid reference {field}={value}")
                    expected = (
                        "stage"
                        if field.endswith("stage_id")
                        else "classification"
                        if field.endswith("classification_id")
                        else "response"
                    )
                    if events[value - 1]["kind"] != expected:
                        raise ValueError(f"Invalid target of {field}={value}")
                events.append(event)
            except (KeyError, ValueError, TypeError) as exc:
                raise ValueError(
                    f"{directory}/events.jsonl line {number}: {exc}"
                ) from exc
    if terminal and terminal["status"] == "complete" and planned - finished - inherited:
        raise ValueError("Run marked complete with unfinished trials")
    return manifest, events, truncated


def failure_events(events):
    """Return the innermost failed/interrupted operation of each run attempt."""
    failures = {}
    for event in events:
        if event["kind"] not in {"timing", "run_end"} or event["status"] not in {"failed", "interrupted"}:
            continue
        source = event.get("source_run_id")
        if source in failures:
            continue
        trials = event.get("trial_ids", [])
        if event.get("trial_id") is not None:
            trials = [event["trial_id"]]
        elif trials and "batch_index" in event:
            trials = [trials[event["batch_index"]]]
        failures[source] = {**event, "trial_ids": trials}
    return list(failures.values())


def trial_outcomes(planned_ids, events):
    """Derive disjoint outcomes from starts, successful completions, and failures.

    Failed means affected by the recorded operation, not proven to have caused
    a batch failure. Unfinished work without that evidence remains interrupted.
    """
    outcomes = dict.fromkeys(planned_ids, "not_started")
    for event in events:
        trial = event.get("trial_id")
        if trial not in outcomes:
            continue
        if event["kind"] == "trial":
            outcomes[trial] = "interrupted"
        elif event["kind"] == "trial_complete":
            outcomes[trial] = "complete"
    for failure in failure_events(events):
        if failure["status"] == "failed":
            for trial in failure["trial_ids"]:
                if outcomes.get(trial) == "interrupted":
                    outcomes[trial] = "failed"
    return outcomes


def read_experiment(directory):
    """Read effective trial observations across checkpoints; newer attempts win.

    IDs remain local to source_run_id. Resolve shared response text before
    filtering, since its original trial may have been superseded. Inherited
    timings include only scalar trials or batches selected in their entirety.
    """
    manifest, events, truncated = read_bundle(directory)
    responses = {}
    for event in events:
        event["source_run_id"] = manifest["run_id"]
        if event["kind"] == "response":
            if event.get("source_response_id"):
                event["text"] = responses[event["source_response_id"]]["text"]
            responses[event["id"]] = event
    attempted = {event["trial_id"] for event in events if event["kind"] == "trial"}
    inherited = set(manifest.get("inherited_completed", [])) - attempted
    if inherited:
        parent = Path(directory) / "parents" / manifest["parent_run_id"]
        _, previous, parent_truncated = read_experiment(parent)
        completed = {
            trial for trial, status in trial_outcomes(manifest["planned_ids"], previous).items()
            if status == "complete"
        }
        if inherited - completed:
            raise ValueError("Inherited trials are missing from parent observations")
        sources = {
            event["source_run_id"] for event in previous
            if event["kind"] == "trial" and event["trial_id"] in inherited
        }
        previous = [
            event for event in previous
            if event.get("trial_id") in inherited
            or (event.get("trial_ids") and set(event["trial_ids"]) <= inherited)
            or (event["kind"] in {"environment", "configuration"}
                and event["source_run_id"] in sources)
        ]
        events = previous + events
        truncated = truncated or parent_truncated
    return manifest, events, truncated
