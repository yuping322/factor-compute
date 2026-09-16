"""Build pending specs from the frozen legacy registry snapshot."""

from __future__ import annotations

import json
from importlib.resources import files

from .pending import pending_spec
from .model import FactorSpec


def pending_specs(existing: set[str], existing_aliases: set[str] | None = None) -> tuple[FactorSpec, ...]:
    payload = json.loads(
        files("factor_compute.data")
        .joinpath("legacy_manifest.json")
        .read_text(encoding="utf-8")
    )
    result: list[FactorSpec] = []
    seen = set(existing)
    alias_owner: dict[str, str] = {}
    blocked_aliases = {item.lower() for item in (existing_aliases or set())}
    grouped: dict[str, dict] = {}
    for record in payload["records"]:
        name = record.get("canonical_name")
        if isinstance(name, str):
            grouped.setdefault(name, {**record, "aliases": []})["aliases"].extend(
                alias for alias in record.get("aliases", ()) if isinstance(alias, str)
            )
    for record in grouped.values():
        name = record.get("canonical_name")
        if not isinstance(name, str) or name in seen:
            continue
        aliases = tuple(dict.fromkeys(record.get("aliases", ())))
        aliases = tuple(
            alias
            for alias in aliases
            if alias.lower() not in alias_owner and alias.lower() not in blocked_aliases
        )
        spec = pending_spec(name, aliases=aliases, source=record.get("source_file", ""))
        result.append(spec)
        seen.add(name)
        blocked_aliases.add(name.lower())
        blocked_aliases.update(alias.lower() for alias in aliases)
        alias_owner.update({alias.lower(): name for alias in aliases})
    return tuple(result)


__all__ = ["pending_specs"]
