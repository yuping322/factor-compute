"""Public catalog assembly and compatibility metadata."""

from dataclasses import replace

from .definitions import FACTORS
from .legacy_alpha101 import ALPHA101_FACTORS
from .legacy_alpha191 import ALPHA191_FACTORS
from .legacy_barra import BARRA_FACTORS
from .legacy_catalog import pending_specs
from .legacy_defense_event import DEFENSE_EVENT_FACTORS
from .legacy_defense_liquidity_ext import DEFENSE_LIQUIDITY_EXT_FACTORS
from .legacy_defense_sector import DEFENSE_SECTOR_FACTORS
from .legacy_defense_vpin import DEFENSE_VPIN_FACTORS
from .legacy_financial_ratios import FINANCIAL_RATIO_FACTORS
from .legacy_gs_quant import GS_QUANT_FACTORS
from .legacy_guosheng import GUOSHENG_FACTORS
from .legacy_qlib_alpha158 import QLIB_ALPHA158_FACTORS
from .legacy_raw import RAW_FACTORS
from .legacy_style_quality import STYLE_QUALITY_FACTORS
from .legacy_talib import TALIB_FACTORS
from .manifest import legacy_alias_targets, legacy_aliases_for
from .provider_specs import provider_specs
from .spec import FactorCatalog, FactorSpec, factor

_ALL_FACTORS = (
    FACTORS
    + RAW_FACTORS
    + TALIB_FACTORS
    + QLIB_ALPHA158_FACTORS
    + FINANCIAL_RATIO_FACTORS
    + STYLE_QUALITY_FACTORS
    + GUOSHENG_FACTORS
    + GS_QUANT_FACTORS
    + BARRA_FACTORS
    + DEFENSE_VPIN_FACTORS
    + DEFENSE_LIQUIDITY_EXT_FACTORS
    + DEFENSE_EVENT_FACTORS
    + DEFENSE_SECTOR_FACTORS
    + ALPHA101_FACTORS
    + ALPHA191_FACTORS
)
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
#
# Guard: an alias key can itself collide with the *canonical* name of a real,
# independently-authored spec (for example ``ema_5``, which is a genuine
# hand-written FactorSpec, not a manifest-derived placeholder, yet the legacy
# runtime snapshot also lists ``ema_5`` as an alias of ``a_ema_5``). Direct-name
# lookup must take precedence over any alias redirect for such specs -- the
# same precedence rule ``FactorCatalog.add()`` already applies while specs are
# being added -- so only redirect when the entry that would be shadowed is
# itself a manifest-derived placeholder (a ``provider`` identity stub or a
# ``pending`` NotImplementedError stub), never a real computed spec.
for alias, target in _legacy_alias_targets.items():
    if target not in CATALOG._by_name:
        continue
    shadowed = CATALOG._by_name.get(alias)
    if shadowed is not None and shadowed.name != target and shadowed.category != "provider" and shadowed.status == "active":
        continue
    CATALOG._aliases[alias] = target
CATALOG.freeze()

__all__ = ["CATALOG", "FactorCatalog", "FactorSpec", "factor"]
