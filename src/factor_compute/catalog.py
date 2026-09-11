"""Public catalog assembly and compatibility metadata."""

from .definitions import FACTORS
from .legacy_catalog import pending_specs
from .spec import FactorCatalog, FactorSpec, factor

_existing_names = {spec.name for spec in FACTORS}
_existing_aliases = {
    alias.lower() for spec in FACTORS for alias in (spec.name, *spec.aliases)
}
CATALOG = FactorCatalog(FACTORS + pending_specs(_existing_names, _existing_aliases)).freeze()

__all__ = ["CATALOG", "FactorCatalog", "FactorSpec", "factor"]
