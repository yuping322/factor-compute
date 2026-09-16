"""Single point of access to the frozen legacy registry snapshot.

Before this module existed, four call sites each parsed the (multi-megabyte)
``legacy_manifest.json`` independently -- ``manifest.py`` (twice), ``compat.py``,
``legacy_catalog.py`` and ``provider_specs.py`` (twice) -- and one of them,
``legacy_aliases_for``, was called once per non-provider spec (~1690 times) while
building the default catalog. That made ``import factor_compute`` take ~26s.
This module parses the file exactly once per process; every other module reads
the cached payload instead of re-parsing it.
"""

from __future__ import annotations

import json
from functools import lru_cache
from importlib.resources import files
from typing import Any


@lru_cache(maxsize=1)
def load_payload() -> dict[str, Any]:
    """Parse and cache the legacy registry snapshot."""

    return json.loads(
        files("factor_compute.data")
        .joinpath("legacy_manifest.json")
        .read_text(encoding="utf-8")
    )


def records() -> list[dict[str, Any]]:
    """Return the raw manifest records (shared list; treat as read-only)."""

    return load_payload()["records"]


def alias_targets() -> dict[str, Any]:
    """Return the raw ``legacy_alias_targets`` mapping (shared dict; read-only)."""

    targets = load_payload().get("legacy_alias_targets", {})
    return targets if isinstance(targets, dict) else {}


__all__ = ["alias_targets", "load_payload", "records"]
