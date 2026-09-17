"""Independent factor computation package."""

from .api import get_factors, get_factors_from_qdata, list_factors
from .authoring import (
    compile_expression,
    expression_spec,
    family_specs,
    parameterized_spec,
)
from .catalog import CATALOG, FactorCatalog, FactorSpec, factor
from .execution import (
    FactorRunner,
    PanelLoader,
    PanelProvider,
    loader_from_provider,
    validate_point_in_time,
)
from .migration import (
    LegacyEntry,
    LegacyFactorAdapter,
    PendingFactorError,
    bind_legacy_factors,
    legacy_name_map,
    load_legacy_manifest,
    migration_report,
    migration_status,
)
from .qdata_provider import (
    QDataPanelProvider,
    QDataProviderError,
    UnsupportedReferenceError,
)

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
    "QDataPanelProvider",
    "QDataProviderError",
    "UnsupportedReferenceError",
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
    "parameterized_spec",
    "validate_point_in_time",
]
