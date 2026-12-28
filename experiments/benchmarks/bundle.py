"""Store and validate observations using the shared diagnostic recorder."""

import json
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from attribute_based_watermarking.metadata import MetadataRecorder, encode_json

SCHEMA_VERSION = 1
TERMINAL = {"complete", "complete_with_errors", "failed"}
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
        return self

    def __exit__(self, *exc):
        self.stream.close()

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
        try:
            token_ids = tokenize(text)
        except Exception as exc:
            self.record("error", stage=tokenization_stage, error_type=type(exc).__name__)
            raise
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
                if kind == "trial_end":
                    if (
                        trial is None
                        or trial in finished
                        or event["status"] not in {"ok", "error"}
                    ):
                        raise ValueError(f"Invalid trial end {trial}")
                    finished.add(trial)
                if kind == "run_end":
                    if event["status"] not in TERMINAL:
                        raise ValueError("Invalid terminal status")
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
    if terminal and terminal["status"] != "failed" and planned - finished - inherited:
        raise ValueError("Run marked complete with unfinished trials")
    if terminal and terminal["completed_trials"] != len(planned & finished):
        raise ValueError("Terminal trial count does not match events")
    return manifest, events, truncated
