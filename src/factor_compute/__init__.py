"""Independent factor computation package."""

from .api import get_factors, get_factors_from_qdata, list_factors
from .bindings import bind_legacy_factors
from .catalog import CATALOG, FactorCatalog, FactorSpec, factor
from .compat import LegacyEntry, legacy_name_map, load_legacy_manifest, migration_status
from .expression import compile_expression, expression_spec
from .family import family_specs
from .legacy import LegacyFactorAdapter
from .parametric import parameterized_spec
from .pending import PendingFactorError
from .provider import (
    PanelLoader,
    PanelProvider,
    loader_from_provider,
    validate_point_in_time,
)
from .qdata_provider import QDataPanelProvider, QDataProviderError, UnsupportedReferenceError
from .report import migration_report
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
    "PendingFactorError",
    "bind_legacy_factors",
    "compile_expression",
    "expression_spec",
    "factor",
    "family_specs",
    "get_factors",
    "get_factors_from_qdata",
    "legacy_name_map",
    "list_factors",
    "load_legacy_manifest",
    "loader_from_provider",
    "migration_report",
    "migration_status",
    "QDataPanelProvider",
    "QDataProviderError",
    "parameterized_spec",
    "validate_point_in_time",
    "UnsupportedReferenceError",
]
