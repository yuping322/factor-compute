"""Migration progress report used by CI and release checks."""

from __future__ import annotations

from collections import Counter

from .status import load_legacy_manifest


def migration_report() -> dict[str, int]:
    # Deferred: catalog.py imports migration.pending, so importing this module
    # eagerly at package-init time (via migration/__init__.py) before catalog.py
    # has finished defining CATALOG would be circular.
    from ..catalog import CATALOG

    entries = load_legacy_manifest()
    statuses = Counter(entry.status for entry in entries)
    active = tuple(spec for spec in CATALOG.values() if spec.status == "active")
    pure = tuple(spec for spec in active if spec.category != "provider")
    provider = tuple(spec for spec in active if spec.category == "provider")
    return {
        "legacy_registration_records": len(entries),
        "legacy_literal_names": sum(
            entry.canonical_name is not None for entry in entries
        ),
        "legacy_alias_entries": sum(len(entry.aliases) for entry in entries),
        "manifest_migrated": statuses.get("migrated", 0),
        "manifest_pending": statuses.get("pending", 0),
        "manifest_duplicates": statuses.get("duplicate-registration", 0),
        "manifest_unresolved": statuses.get("unresolved", 0),
        "active_specs": len(active),
        "pending_specs": len(CATALOG.list(status="pending")),
        # Provider specs are pass-through contracts (no quant-core computation);
        # only ``pure_specs`` are actually backed by a quant-core formula.
        "pure_specs": len(pure),
        "provider_specs": len(provider),
    }


def provider_breakdown() -> dict[str, int]:
    """Count active provider-backed specs by their (documented) data dependency.

    This distinguishes true external-data providers (news/macro/analyst/...) from
    provider entries that are still waiting on a quant-core migration. See
    ``docs/provider-factor-contract.md`` for the category definitions.
    """

    from ..catalog import CATALOG
    from ..provider_specs import provider_reason

    counts: Counter[str] = Counter()
    for spec in CATALOG.values():
        if spec.status == "active" and spec.category == "provider":
            counts[provider_reason(spec.name)] += 1
    return dict(counts)


__all__ = ["migration_report", "provider_breakdown"]
