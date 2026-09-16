"""Read-only helpers for the packaged legacy registry snapshot."""

from __future__ import annotations

from functools import lru_cache

from . import legacy_inventory


def legacy_alias_targets() -> dict[str, str]:
    """Return the legacy runtime's resolved alias map when available."""

    return {
        str(alias).lower(): str(target)
        for alias, target in legacy_inventory.alias_targets().items()
        if isinstance(alias, str) and isinstance(target, str)
    }


@lru_cache(maxsize=1)
def _aliases_by_canonical_name() -> dict[str, tuple[str, ...]]:
    grouped: dict[str, list[str]] = {}
    for record in legacy_inventory.records():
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


__all__ = ["legacy_alias_targets", "legacy_aliases_for"]
