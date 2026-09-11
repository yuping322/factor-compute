"""Compatibility metadata for the analysis_v2 migration.

This module contains no import of ``analysis_v2``.  The checked-in manifest is a
syntax-only snapshot of the old registry and is used to preserve names and aliases
while implementations move to pure ``FactorSpec`` functions.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from importlib.resources import files
from typing import Any

from .catalog import CATALOG


@dataclass(frozen=True, slots=True)
class LegacyEntry:
    canonical_name: str | None
    aliases: tuple[str, ...]
    source_file: str
    source_line: int
    registration_kind: str
    status: str


def load_legacy_manifest() -> tuple[LegacyEntry, ...]:
    """Return the frozen legacy registry inventory."""

    resource = files("factor_compute.data").joinpath("legacy_manifest.json")
    payload: dict[str, Any] = json.loads(resource.read_text(encoding="utf-8"))
    return tuple(LegacyEntry(**record) for record in payload["records"])


def legacy_name_map() -> dict[str, str]:
    """Map every literal legacy name/alias to its canonical legacy name."""

    mapping: dict[str, str] = {}
    for entry in load_legacy_manifest():
        if entry.canonical_name is None:
            continue
        for value in (entry.canonical_name, *entry.aliases):
            mapping.setdefault(value.lower(), entry.canonical_name)
    return mapping


def migration_status(name: str) -> str:
    """Return ``migrated`` when a legacy name resolves to a new pure factor."""

    try:
        spec = CATALOG.get(name)
    except KeyError:
        return "pending"
    return "migrated" if spec.status == "active" else spec.status


__all__ = ["LegacyEntry", "legacy_name_map", "load_legacy_manifest", "migration_status"]
