"""Public catalog assembly and compatibility metadata."""

from dataclasses import replace

from .definitions import FACTORS
from .legacy_catalog import pending_specs
from .manifest import legacy_aliases_for
from .spec import FactorCatalog, FactorSpec, factor


_claimed_aliases = {
    alias.lower(): spec.name
    for spec in FACTORS
    for alias in (spec.name, *spec.aliases)
}


def _with_manifest_aliases(spec: FactorSpec) -> FactorSpec:
    aliases = list(spec.aliases)
    for alias in legacy_aliases_for(spec.name):
        owner = _claimed_aliases.get(alias.lower())
        if owner is None or owner == spec.name:
            aliases.append(alias)
            _claimed_aliases.setdefault(alias.lower(), spec.name)
    return replace(spec, aliases=tuple(dict.fromkeys(aliases)))


_active_factors = tuple(_with_manifest_aliases(spec) for spec in FACTORS)
_existing_names = {spec.name for spec in _active_factors}
_existing_aliases = {
    alias.lower() for spec in _active_factors for alias in (spec.name, *spec.aliases)
}
CATALOG = FactorCatalog(_active_factors + pending_specs(_existing_names, _existing_aliases)).freeze()

__all__ = ["CATALOG", "FactorCatalog", "FactorSpec", "factor"]
