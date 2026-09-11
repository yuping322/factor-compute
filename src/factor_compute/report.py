"""Migration progress report used by CI and release checks."""

from __future__ import annotations

from collections import Counter

from .catalog import CATALOG
from .compat import load_legacy_manifest


def migration_report() -> dict[str, int]:
    entries = load_legacy_manifest()
    statuses = Counter(entry.status for entry in entries)
    return {
        "legacy_registration_records": len(entries),
        "legacy_literal_names": sum(entry.canonical_name is not None for entry in entries),
        "legacy_alias_entries": sum(len(entry.aliases) for entry in entries),
        "manifest_migrated": statuses.get("migrated", 0),
        "manifest_pending": statuses.get("pending", 0),
        "manifest_duplicates": statuses.get("duplicate-registration", 0),
        "manifest_unresolved": statuses.get("unresolved", 0),
        "active_specs": len(CATALOG.list(status="active")),
        "pending_specs": len(CATALOG.list(status="pending")),
    }


__all__ = ["migration_report"]
