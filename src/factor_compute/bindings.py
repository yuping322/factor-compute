"""Build an application catalog with explicitly supplied legacy bindings."""

from __future__ import annotations

from collections.abc import Mapping

from .legacy import LegacyBatchAdapter, LegacyFactorAdapter
from .model import FactorCatalog


def bind_legacy_factors(
    catalog: FactorCatalog,
    bindings: Mapping[str, LegacyBatchAdapter | LegacyFactorAdapter],
) -> FactorCatalog:
    """Return a frozen catalog replacing selected pending specs with adapters.

    The global catalog remains immutable. Applications can create a bound catalog
    during their compatibility window and pass it to ``FactorRunner``.
    """

    replacements = {}
    for key, adapter in bindings.items():
        old = catalog.get(key)
        replacement = adapter.to_spec()
        aliases = tuple(dict.fromkeys((*old.aliases, *replacement.aliases)))
        replacements[old.name] = replacement.__class__(
            name=old.name,
            compute=replacement.compute,
            inputs=replacement.inputs,
            lookback=replacement.lookback,
            category=replacement.category,
            aliases=aliases,
            description=replacement.description,
            status=replacement.status,
        )
    specs = tuple(replacements.get(spec.name, spec) for spec in catalog.values())
    return FactorCatalog(specs).freeze()


__all__ = ["bind_legacy_factors"]
