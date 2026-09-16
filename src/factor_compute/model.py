"""Canonical factor definition protocol.

Factor definitions are pure panel functions.  I/O, cache, PIT and scheduling stay in
the runner/provider layer and never enter a factor function.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Protocol, TypeAlias, cast

import pandas as pd

Panel: TypeAlias = pd.Series | pd.DataFrame
PanelFunction: TypeAlias = Callable[..., Panel]


class FactorFunction(Protocol):
    """A panel function carrying the ``FactorSpec`` that ``@factor`` attached.

    The factor family modules collect their specs by reading ``.factor_spec``
    off the decorated functions, so the decorator's return type has to declare
    that attribute -- a plain ``Callable`` does not have it.
    """

    factor_spec: FactorSpec

    def __call__(self, *args: Panel, **kwargs: Panel) -> Panel: ...


@dataclass(frozen=True, slots=True)
class FactorSpec:
    """Immutable metadata and pure computation function for one factor output."""

    name: str
    compute: PanelFunction
    inputs: Mapping[str, str]
    lookback: int = 0
    category: str = ""
    aliases: tuple[str, ...] = ()
    description: str = ""
    status: str = "active"

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("factor name must be non-empty")
        if self.lookback < 0:
            raise ValueError("lookback must be non-negative")
        if self.status not in {"active", "pending", "deprecated", "retired"}:
            raise ValueError("status must be active, pending, deprecated, or retired")
        if not callable(self.compute):
            raise TypeError("compute must be callable")
        object.__setattr__(self, "inputs", dict(self.inputs))
        object.__setattr__(self, "aliases", tuple(self.aliases))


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
                    continue
                if key in self._by_name:
                    # A later legacy alias may differ only by punctuation/case
                    # from an already registered canonical name. Keep direct
                    # canonical lookup authoritative and discard that alias.
                    continue
                raise ValueError(f"alias {alias!r} maps to both {existing!r} and {spec.name!r}")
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

    def list(self, *, category: str | None = None, status: str | None = "active") -> list[str]:
        return [
            spec.name
            for spec in self._by_name.values()
            if (category is None or spec.category == category)
            and (status is None or spec.status == status)
        ]

    def values(self) -> tuple[FactorSpec, ...]:
        return tuple(self._by_name.values())


def factor(
    *,
    name: str,
    inputs: Mapping[str, str],
    lookback: int = 0,
    category: str = "",
    aliases: tuple[str, ...] = (),
    description: str = "",
    status: str = "active",
) -> Callable[[PanelFunction], FactorFunction]:
    """Decorator attaching canonical metadata to a pure panel function."""

    def decorate(fn: PanelFunction) -> FactorFunction:
        spec = FactorSpec(
            name=name,
            compute=fn,
            inputs=inputs,
            lookback=lookback,
            category=category,
            aliases=aliases,
            description=description,
            status=status,
        )
        # cast is a runtime no-op: this is the same function object, now
        # carrying the attribute the FactorFunction protocol declares, so
        # `fn.factor_spec` type-checks at the collection sites in factors/.
        decorated = cast(FactorFunction, fn)
        decorated.factor_spec = spec
        return decorated

    return decorate
