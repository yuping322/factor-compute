"""Independent factor computation package."""

from .api import get_factors
from .catalog import CATALOG, FactorCatalog, FactorSpec, factor
from .compat import LegacyEntry, legacy_name_map, load_legacy_manifest, migration_status
from .legacy import LegacyFactorAdapter
from .parametric import parameterized_spec
from .provider import PanelLoader, PanelProvider, loader_from_provider
from .runner import FactorRunner

__all__ = [
    "CATALOG",
    "FactorCatalog",
    "FactorRunner",
    "FactorSpec",
    "LegacyEntry",
    "LegacyFactorAdapter",
    "PanelLoader",
    "PanelProvider",
    "factor",
    "get_factors",
    "legacy_name_map",
    "load_legacy_manifest",
    "migration_status",
    "loader_from_provider",
    "parameterized_spec",
]
