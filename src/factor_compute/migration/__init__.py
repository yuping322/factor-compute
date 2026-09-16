"""Legacy-compatibility surface: adapters, pending placeholders, and status/report.

Everything here exists to bridge the old runtime registry into the pure
FactorSpec catalog. It may depend on the core model and the catalog, but
nothing in ``model.py``, ``catalog.py``/``catalog_compiler.py``, or
``execution/`` may import from here -- see ``tools/check_architecture.py``.
"""

from __future__ import annotations

from .adapters import (
    LegacyBatchAdapter,
    LegacyFactorAdapter,
    PanelDataSource,
    bind_legacy_factors,
)
from .pending import PendingFactorError, pending_spec, pending_specs
from .report import migration_report, provider_breakdown
from .status import LegacyEntry, legacy_name_map, load_legacy_manifest, migration_status

__all__ = [
    "LegacyBatchAdapter",
    "LegacyEntry",
    "LegacyFactorAdapter",
    "PanelDataSource",
    "PendingFactorError",
    "bind_legacy_factors",
    "legacy_name_map",
    "load_legacy_manifest",
    "migration_report",
    "migration_status",
    "pending_spec",
    "pending_specs",
    "provider_breakdown",
]
