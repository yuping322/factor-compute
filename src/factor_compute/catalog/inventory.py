"""Single point of access to the frozen legacy registry snapshot.

Before this module existed, four call sites each parsed the (multi-megabyte)
``legacy_manifest.json`` independently, and one of them was called once per
non-provider spec (~1690 times) while building the default catalog -- that
made ``import factor_compute`` take ~26s. This module parses the file exactly
once per process (``load_payload``); every other module reads the cached
payload, or one of the two derived alias queries below, instead of
re-parsing it.

Merges what used to be two files (legacy_inventory.py's raw JSON access and
manifest.py's alias-query wrappers over it) into one: they were always the
same concern -- "what does the manifest say" -- split only by which layer of
processing (raw records vs. resolved alias table) each function did.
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


def legacy_alias_targets() -> dict[str, str]:
    """Return the legacy runtime's resolved alias map when available."""

    return {
        str(alias).lower(): str(target)
        for alias, target in alias_targets().items()
        if isinstance(alias, str) and isinstance(target, str)
    }


@lru_cache(maxsize=1)
def _aliases_by_canonical_name() -> dict[str, tuple[str, ...]]:
    grouped: dict[str, list[str]] = {}
    for record in records():
        name = record.get("canonical_name")
        if not isinstance(name, str):
            continue
        grouped.setdefault(name, []).extend(
            alias for alias in record.get("aliases", ()) if isinstance(alias, str)
        )
    return {
        name: tuple(dict.fromkeys(alias for alias in aliases if alias != name))
        for name, aliases in grouped.items()
    }


def legacy_aliases_for(name: str) -> tuple[str, ...]:
    """Return all aliases ever registered for a canonical name, deduplicated."""

    return _aliases_by_canonical_name().get(name, ())


__all__ = [
    "alias_targets",
    "legacy_alias_targets",
    "legacy_aliases_for",
    "load_payload",
    "records",
]
