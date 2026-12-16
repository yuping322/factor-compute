"""Explicit placeholders for legacy factors not migrated yet."""

from __future__ import annotations

from typing import Any

from ..model import FactorSpec


class PendingFactorError(NotImplementedError):
    """Raised when a legacy name has not passed the pure-factor migration gate."""


def pending_spec(
    name: str, *, aliases: tuple[str, ...] = (), source: str = ""
) -> FactorSpec:
    def compute(**_: Any):
        detail = f" (source: {source})" if source else ""
        raise PendingFactorError(
            f"factor {name!r} is inventoried but not migrated to quant-core{detail}"
        )

    compute.__name__ = name
    return FactorSpec(
        name=name,
        compute=compute,
        inputs={},
        status="pending",
        aliases=aliases,
        category="legacy",
        description="Inventory placeholder; migrate before production use.",
    )


def pending_specs(
    existing: set[str], existing_aliases: set[str] | None = None
) -> tuple[FactorSpec, ...]:
    """Build pending specs for every manifest canonical name not already covered."""

    # Deferred: catalog/default.py imports this function, so an eager
    # top-level `from ..catalog import inventory` here would be circular
    # with catalog/__init__.py's own `from .default import CATALOG`.
    from ..catalog import inventory as legacy_inventory

    result: list[FactorSpec] = []
    seen = set(existing)
    alias_owner: dict[str, str] = {}
    blocked_aliases = {item.lower() for item in (existing_aliases or set())}
    grouped: dict[str, dict] = {}
    for record in legacy_inventory.records():
        name = record.get("canonical_name")
        if isinstance(name, str):
            grouped.setdefault(name, {**record, "aliases": []})["aliases"].extend(
                alias for alias in record.get("aliases", ()) if isinstance(alias, str)
            )
    for record in grouped.values():
        name = record.get("canonical_name")
        if not isinstance(name, str) or name in seen or name.lower() in blocked_aliases:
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


__all__ = ["PendingFactorError", "pending_spec", "pending_specs"]
