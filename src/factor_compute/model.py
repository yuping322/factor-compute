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
