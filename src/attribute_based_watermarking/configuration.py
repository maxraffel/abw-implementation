"""Explicit, non-secret component descriptions and configuration-bound keys."""

from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Generic, TypeVar


class Configurable(ABC):
    @property
    @abstractmethod
    def configuration(self) -> Mapping[str, object]:
        """JSON-compatible settings affecting behavior; never include keys or caches.

        Implementations must include all behavior-affecting settings. Nested
        components should be described with ``component_spec``.
        """


def component_spec(component: Configurable) -> dict[str, object]:
    kind = type(component)
    return {
        "implementation": f"{kind.__module__}.{kind.__qualname__}",
        "settings": dict(component.configuration),
    }


def configuration_fingerprint(specification: Mapping[str, object]) -> str:
    encoded = json.dumps(
        specification, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


KeyT = TypeVar("KeyT")


@dataclass(frozen=True)
class WatermarkKey(Generic[KeyT]):
    """A primitive key bound to an attribute watermark's settings and permitted role.

    This detects accidental configuration mismatches; it is not an authenticated
    serialization format. Preserve both metadata fields when persisting a key.
    """

    material: KeyT
    fingerprint: str
    role: str


class ConfigurationMismatchError(ValueError):
    """A key was created for a different scheme configuration."""


def unwrap_key(key: WatermarkKey[KeyT], fingerprint: str, role: str) -> KeyT:
    if not isinstance(key, WatermarkKey):
        raise TypeError("expected a WatermarkKey returned by keygen() or issue()")
    if key.fingerprint != fingerprint:
        raise ConfigurationMismatchError(
            "key configuration does not match this scheme; recreate the original "
            "scheme settings or generate a new key"
        )
    if key.role != role:
        raise ValueError(f"expected a {role} key, received {key.role!r}")
    return key.material
