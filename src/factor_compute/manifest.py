"""Read-only helpers for the packaged legacy registry snapshot."""

from __future__ import annotations

import json
from importlib.resources import files


def _records() -> list[dict]:
    payload = json.loads(
        files("factor_compute.data")
        .joinpath("legacy_manifest.json")
        .read_text(encoding="utf-8")
    )
    return payload["records"]


def legacy_aliases_for(name: str) -> tuple[str, ...]:
    """Return all aliases ever registered for a canonical name, deduplicated."""

    values: list[str] = []
    for record in _records():
        if record.get("canonical_name") == name:
            values.extend(alias for alias in record.get("aliases", ()) if isinstance(alias, str))
    return tuple(dict.fromkeys(alias for alias in values if alias != name))


__all__ = ["legacy_aliases_for"]
