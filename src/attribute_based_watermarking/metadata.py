"""One diagnostic event recorder, independent of watermark inputs and outputs."""

from __future__ import annotations

import json
import re
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from functools import partial
from time import perf_counter_ns

NAME = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*\Z")
_ACTIVE = ContextVar("watermark_metadata", default=None)


def encode_json(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False)


class MetadataRecorder:
    """Emit JSON diagnostics to a sink; recording never supplies algorithm inputs.

    Activate with scope() or capture(). Nested components use get_metadata().
    Context and capture buffers are local to the current execution context.
    The default sink discards events; pass e.g. events.append to retain them.
    """

    def __init__(self, sink=None):
        self._sink = sink
        self._context = ContextVar("metadata_context", default={})
        self._stage = ContextVar("metadata_stage", default=None)
        self._captures = ContextVar("metadata_captures", default=())
        self.next_id = 1
        self.sink_error = None
        self.response_ids = set()
        self.terminal_written = False

    @property
    def context(self):
        return dict(self._context.get())

    @property
    def current_stage(self):
        return self._stage.get()

    @current_stage.setter
    def current_stage(self, value):
        self._stage.set(value)

    def record(self, kind, **fields):
        if self.terminal_written:
            raise ValueError("The run has already ended")
        if self.sink_error is not None:
            raise self.sink_error
        event_id = self.next_id
        event = json.loads(encode_json({
            **self.context, **fields, "id": event_id, "kind": kind,
        }))
        if self._sink is not None:
            try:
                self._sink(deepcopy(event))
            except BaseException as exc:
                self.sink_error = exc
                raise
        for capture in self._captures.get():
            capture.append(deepcopy(event))
        if kind == "response":
            self.response_ids.add(event_id)
        self.next_id += 1
        self.terminal_written = kind == "run_end"
        return event_id

    @contextmanager
    def scope(self, **fields):
        token = self._context.set({**self.context, **fields})
        active = _ACTIVE.set(self)
        try:
            yield
        finally:
            _ACTIVE.reset(active)
            self._context.reset(token)

    @contextmanager
    def capture(self):
        """Collect a detached event snapshot for logging or analysis consumers."""
        events = []
        token = self._captures.set((*self._captures.get(), events))
        with self.scope():
            try:
                yield events
            finally:
                self._captures.reset(token)

    def emit(self, namespace, name, payload, *, version=1, response_id=None):
        """Record versioned JSON payloads with the current trial and stage context.

        Pass a recorded response ID to link a single response within a batch.
        Payloads belong in portable bundles and must exclude private data.
        """
        if not NAME.fullmatch(namespace):
            raise ValueError(f"Invalid implementation namespace: {namespace!r}")

        try:
            if response_id is None:
                response_id = self.context.get("response_id")
            if not isinstance(name, str) or not NAME.fullmatch(name):
                raise ValueError("Invalid event name")
            if type(version) is not int or version < 1:
                raise ValueError("Invalid payload version")
            if not isinstance(payload, dict):
                raise TypeError("Payload must be a JSON object")
            if response_id is not None and (
                type(response_id) is not int or response_id not in self.response_ids
            ):
                raise ValueError("Invalid response ID")
            encode_json(payload)
        except (ValueError, TypeError, OverflowError, RecursionError):
            self.record(
                "logging_error",
                namespace=namespace,
                stage_id=self.current_stage,
                reason="invalid extension event",
            )
            raise
        return self.record(
            "scheme",
            namespace=namespace,
            name=name,
            version=version,
            payload=payload,
            response_id=response_id,
            stage_id=self.current_stage,
        )

    def observer(self, namespace):
        """Return a namespaced callback backed by this same recorder."""
        return partial(self.emit, namespace)

    @contextmanager
    def timing(self, stage, *, synchronize=None, **fields):
        with self.scope():
            stage_id = self.record(
                "stage", stage=stage, parent_stage_id=self.current_stage, **fields
            )
            previous = self.current_stage
            self.current_stage = stage_id
            started = perf_counter_ns()
            status = "complete"
            error_type = error_message = None
            try:
                if synchronize is not None:
                    synchronize()
                    started = perf_counter_ns()
                yield
                if synchronize is not None:
                    synchronize()
            except BaseException as exc:
                status = "failed" if isinstance(exc, Exception) else "interrupted"
                error_type = type(exc).__name__
                error_message = str(exc)
                raise
            finally:
                elapsed = perf_counter_ns() - started
                self.current_stage = previous
                if self.sink_error is None:
                    try:
                        self.record(
                            "timing",
                            stage=stage,
                            stage_id=stage_id,
                            parent_stage_id=previous,
                            elapsed_ns=elapsed,
                            status=status,
                            error_type=error_type,
                            error_message=error_message,
                            method="cuda_synchronized" if synchronize is not None else "wall",
                            **fields,
                        )
                    except BaseException:
                        if status == "complete":
                            raise


_DEFAULT = MetadataRecorder()


def get_metadata() -> MetadataRecorder:
    """Return the active diagnostic recorder without exposing computation state."""
    active = _ACTIVE.get()
    return _DEFAULT if active is None else active
