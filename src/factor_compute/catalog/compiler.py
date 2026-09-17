"""Resolve legacy alias ownership for the default catalog assembly.

This is the one place that knows how a manifest alias redirect and a
hand-declared ``FactorSpec.aliases`` collision get arbitrated. ``FactorCatalog``
itself (in ``catalog.py``, this package) stays a pure name/alias index that
only ever sees already-decided specs and alias overrides -- it does not know
a manifest exists. ``default.py`` sequences the active/provider/pending
stages (each stage's existing names/aliases gate the next); this module
supplies the per-spec alias resolution and the final legacy-redirect pass
that sequence calls at each step.
"""

from __future__ import annotations

from dataclasses import replace

from ..model import FactorSpec
from . import inventory
from .catalog import FactorCatalog


class CatalogCompiler:
    """Stateful alias-ownership resolver for one catalog assembly run."""

    def __init__(self) -> None:
        self._legacy_alias_targets = inventory.legacy_alias_targets()
        self._claimed_aliases: dict[str, str] = {}

    def seed(self, specs: tuple[FactorSpec, ...]) -> None:
        """Pre-claim every alias a group of specs declares on themselves.

        Iterated in the given order with plain key assignment (not
        ``setdefault``): if two specs in the same group declare the same
        alias, the *later* one in iteration order wins the seed, and
        ``resolve()`` below will honor that when it later processes the
        earlier spec. This mirrors the previous module-level
        ``_claimed_aliases`` dict comprehension in ``catalog.py`` exactly --
        it is not "first claim wins", and changing that would silently
        move an alias to a different canonical name.
        """

        for spec in specs:
            for alias in (spec.name, *spec.aliases):
                if self._legacy_alias_targets.get(alias.lower()) in {None, spec.name}:
                    self._claimed_aliases[alias.lower()] = spec.name

    def resolve(self, spec: FactorSpec) -> FactorSpec:
        """Return ``spec`` with its aliases filtered by ownership + manifest redirects."""

        aliases: list[str] = []
        for alias in spec.aliases:
            target = self._legacy_alias_targets.get(alias.lower())
            if target is not None and target != spec.name:
                continue
            owner = self._claimed_aliases.get(alias.lower())
            if owner is None or owner == spec.name or target == spec.name:
                aliases.append(alias)
                self._claimed_aliases.setdefault(alias.lower(), spec.name)
        if spec.category != "provider":
            for alias in inventory.legacy_aliases_for(spec.name):
                target = self._legacy_alias_targets.get(alias.lower())
                if target is not None and target != spec.name:
                    continue
                owner = self._claimed_aliases.get(alias.lower())
                if owner is None or owner == spec.name:
                    aliases.append(alias)
                    self._claimed_aliases.setdefault(alias.lower(), spec.name)
        return replace(spec, aliases=tuple(dict.fromkeys(aliases)))

    def finalize(self, all_specs: tuple[FactorSpec, ...]) -> FactorCatalog:
        """Build the catalog, apply legacy alias redirects, and freeze it."""

        catalog = FactorCatalog(all_specs)
        # Preserve the legacy registry's resolved alias table exactly where its
        # target canonical name is present. Needed for historical aliases that
        # shadow a later canonical registration (e.g. ``roa`` -> ``roa_ttm``).
        #
        # Guard: an alias key can itself collide with the *canonical* name of a
        # real, independently-authored spec (e.g. ``ema_5``, a genuine
        # hand-written FactorSpec, while the legacy runtime snapshot also lists
        # ``ema_5`` as an alias of ``a_ema_5``). Direct-name lookup must take
        # precedence over any alias redirect for such specs -- so only redirect
        # when the entry that would be shadowed is itself a manifest-derived
        # placeholder (a ``provider`` identity stub or a ``pending``
        # NotImplementedError stub), never a real computed spec.
        for alias, target in self._legacy_alias_targets.items():
            if not catalog.has_canonical(target):
                continue
            shadowed = catalog.get_direct(alias)
            if (
                shadowed is not None
                and shadowed.name != target
                and shadowed.category != "provider"
                and shadowed.status == "active"
            ):
                continue
            catalog.set_alias(alias, target)
        return catalog.freeze()


__all__ = ["CatalogCompiler"]
