"""Public catalog assembly and compatibility metadata."""

from dataclasses import replace

from .definitions import FACTORS
from .legacy_catalog import pending_specs
from .legacy_financial_ratios import FINANCIAL_RATIO_FACTORS
from .legacy_qlib_alpha158 import QLIB_ALPHA158_FACTORS
from .legacy_raw import RAW_FACTORS
from .legacy_talib import TALIB_FACTORS
from .manifest import legacy_alias_targets, legacy_aliases_for
from .provider_specs import provider_specs
from .spec import FactorCatalog, FactorSpec, factor

_ALL_FACTORS = FACTORS + RAW_FACTORS + TALIB_FACTORS + QLIB_ALPHA158_FACTORS + FINANCIAL_RATIO_FACTORS
_legacy_alias_targets = legacy_alias_targets()
_claimed_aliases = {
    alias.lower(): spec.name
    for spec in _ALL_FACTORS
    for alias in (spec.name, *spec.aliases)
    if _legacy_alias_targets.get(alias.lower()) in {None, spec.name}
}


def _with_manifest_aliases(spec: FactorSpec) -> FactorSpec:
    aliases: list[str] = []
    for alias in spec.aliases:
        target = _legacy_alias_targets.get(alias.lower())
        if target is not None and target != spec.name:
            continue
        owner = _claimed_aliases.get(alias.lower())
        if owner is None or owner == spec.name or target == spec.name:
            aliases.append(alias)
            _claimed_aliases.setdefault(alias.lower(), spec.name)
    if spec.category == "provider":
        return replace(spec, aliases=tuple(dict.fromkeys(aliases)))
    for alias in legacy_aliases_for(spec.name):
        target = _legacy_alias_targets.get(alias.lower())
        if target is not None and target != spec.name:
            continue
        owner = _claimed_aliases.get(alias.lower())
        if owner is None or owner == spec.name:
            aliases.append(alias)
            _claimed_aliases.setdefault(alias.lower(), spec.name)
    return replace(spec, aliases=tuple(dict.fromkeys(aliases)))


_active_factors = tuple(_with_manifest_aliases(spec) for spec in _ALL_FACTORS)
_existing_names = {spec.name for spec in _active_factors}
_existing_aliases = {
    alias.lower() for spec in _active_factors for alias in (spec.name, *spec.aliases)
}
_provider_factors = tuple(
    _with_manifest_aliases(spec) for spec in provider_specs(_existing_names)
)
_existing_names.update(spec.name for spec in _provider_factors)
_existing_aliases.update(
    alias.lower() for spec in _provider_factors for alias in (spec.name, *spec.aliases)
)
_all_specs = _active_factors + _provider_factors + pending_specs(_existing_names, _existing_aliases)
CATALOG = FactorCatalog(_all_specs)
# Preserve the legacy registry's resolved alias table exactly where its target
# canonical name is present.  This is needed for historical aliases that shadow
# a later canonical registration (for example ``roa`` -> ``roa_ttm``).
for alias, target in _legacy_alias_targets.items():
    if target in CATALOG._by_name:
        CATALOG._aliases[alias] = target
CATALOG.freeze()

__all__ = ["CATALOG", "FactorCatalog", "FactorSpec", "factor"]
