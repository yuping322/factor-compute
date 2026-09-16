"""Default catalog assembly: active -> provider -> pending, in that order."""

from __future__ import annotations

from .catalog_compiler import CatalogCompiler
from .factors import FACTORS
from .factors.legacy_financial_ratios import FINANCIAL_RATIO_FACTORS
from .factors.legacy_qlib_alpha158 import QLIB_ALPHA158_FACTORS
from .factors.legacy_raw import RAW_FACTORS
from .factors.legacy_talib import TALIB_FACTORS
from .migration.pending import pending_specs
from .model import FactorCatalog, FactorSpec, factor
from .provider_specs import provider_specs

_ALL_FACTORS = (
    FACTORS
    + RAW_FACTORS
    + TALIB_FACTORS
    + QLIB_ALPHA158_FACTORS
    + FINANCIAL_RATIO_FACTORS
)

_compiler = CatalogCompiler()
_compiler.seed(_ALL_FACTORS)
_active_factors = tuple(_compiler.resolve(spec) for spec in _ALL_FACTORS)
_existing_names = {spec.name for spec in _active_factors}
_existing_aliases = {
    alias.lower() for spec in _active_factors for alias in (spec.name, *spec.aliases)
}

_provider_factors = tuple(
    _compiler.resolve(spec) for spec in provider_specs(_existing_names)
)
_existing_names.update(spec.name for spec in _provider_factors)
_existing_aliases.update(
    alias.lower() for spec in _provider_factors for alias in (spec.name, *spec.aliases)
)

_all_specs = (
    _active_factors
    + _provider_factors
    + pending_specs(_existing_names, _existing_aliases)
)
CATALOG = _compiler.finalize(_all_specs)

__all__ = ["CATALOG", "FactorCatalog", "FactorSpec", "factor"]
