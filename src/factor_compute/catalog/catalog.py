"""Deterministic name/alias lookup for immutable factor specifications.

Pure query class: it knows nothing about a manifest, a legacy runtime, or
provider prefixes -- it only ever sees already-decided specs and alias
overrides. ``compiler.py`` is the one place that resolves *which* alias goes
where; this class just stores and looks up the result.
"""

from __future__ import annotations

from ..model import FactorSpec


class FactorCatalog:
    """Deterministic name/alias lookup for immutable factor specifications."""

    def __init__(self, specs: tuple[FactorSpec, ...] = ()) -> None:
        self._by_name: dict[str, FactorSpec] = {}
        self._aliases: dict[str, str] = {}
        self._frozen = False
        for spec in specs:
            self.add(spec)

    def add(self, spec: FactorSpec) -> FactorSpec:
        if self._frozen:
            raise RuntimeError("factor catalog is frozen")
        if spec.name in self._by_name:
            raise ValueError(f"duplicate factor name: {spec.name}")
        self._by_name[spec.name] = spec
        for alias in (spec.name, *spec.aliases):
            key = alias.lower()
            existing = self._aliases.get(key)
            if existing is not None and existing != spec.name:
                if key == spec.name.lower():
                    # Canonical names take precedence over aliases, matching the
                    # legacy registry's direct-name lookup behavior.
                    if existing.lower() != key:
                        self._aliases[key] = spec.name
                    continue
                if key in self._by_name:
                    # A later legacy alias may differ only by punctuation/case
                    # from an already registered canonical name. Keep direct
                    # canonical lookup authoritative and discard that alias.
                    continue
                raise ValueError(
                    f"alias {alias!r} maps to both {existing!r} and {spec.name!r}"
                )
            self._aliases[key] = spec.name
        return spec

    def get_direct(self, name: str) -> FactorSpec | None:
        """Return the spec registered under ``name`` as a canonical name.

        Unlike ``get()``, this never follows an alias redirect -- used by the
        catalog compiler to check what a canonical-name slot currently holds
        without triggering alias resolution.
        """

        return self._by_name.get(name)

    def has_canonical(self, name: str) -> bool:
        return name in self._by_name

    def set_alias(self, alias: str, target: str) -> None:
        """Explicitly (re)point an alias at an already-registered canonical name.

        The only supported way to override an alias decided by ``add()``'s
        insertion-order arbitration; used by the catalog compiler to apply a
        resolved alias-precedence decision before the catalog is frozen.
        """

        if self._frozen:
            raise RuntimeError("factor catalog is frozen")
        if target not in self._by_name:
            raise KeyError(f"unknown canonical name: {target}")
        self._aliases[alias.lower()] = target

    def freeze(self) -> FactorCatalog:
        """Prevent accidental runtime registration after application startup."""

        self._frozen = True
        return self

    @property
    def is_frozen(self) -> bool:
        return self._frozen

    def get(self, name: str) -> FactorSpec:
        if not isinstance(name, str):
            raise TypeError("factor name must be a string")
        try:
            # Legacy FactorRegistry resolves the alias table first; this also
            # preserves deterministic behaviour for duplicate registrations
            # such as ``tata``/``TATA`` where the later alias target wins.
            return self._by_name[self._aliases.get(name.lower(), name)]
        except KeyError as exc:
            raise KeyError(f"unknown factor: {name}") from exc

    def list(
        self, *, category: str | None = None, status: str | None = "active"
    ) -> list[str]:
        return [
            spec.name
            for spec in self._by_name.values()
            if (category is None or spec.category == category)
            and (status is None or spec.status == status)
        ]

    def values(self) -> tuple[FactorSpec, ...]:
        return tuple(self._by_name.values())


__all__ = ["FactorCatalog"]
