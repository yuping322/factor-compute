"""Panel input sourcing: caller-supplied panels, loader adapters, and the
loader-call cache that lets two specs sharing a reference+lookback pair
load it only once.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Protocol

import pandas as pd


class PanelProvider(Protocol):
    """Load one point-in-time panel; implementations may use DB/cache/files."""

    def load(
        self,
        reference: str,
        start: str | None,
        end: str | None,
        lookback: int,
    ) -> pd.DataFrame: ...


PanelLoader = Callable[[str, str | None, str | None, int], pd.DataFrame]


def loader_from_provider(provider: PanelProvider) -> PanelLoader:
    """Adapt a provider object to the small callable accepted by ``get_factors``."""

    return provider.load


class InputResolver:
    """Resolve ``(reference, lookback)`` panel requests for one ``compute()`` call.

    A caller-supplied ``panels`` entry always wins (no loader call, no
    caching needed -- it's just a dict lookup). Otherwise the loader is
    called at most once per distinct ``(reference, lookback)`` pair: two
    specs that both declare e.g. ``daily.close`` at ``lookback=5`` share one
    call, but a third at ``lookback=20`` still gets its own, since the
    loader's own interpretation of ``lookback`` (rows? calendar days?) is
    opaque to the runner -- collapsing that to "load once per reference at
    the max lookback" would silently change every recursive/EMA-style
    factor's warm-up window and its output.
    """

    def __init__(
        self,
        panels: Mapping[str, pd.DataFrame],
        loader: PanelLoader | None,
        *,
        start: str | None,
        end: str | None,
    ) -> None:
        self._panels = panels
        self._loader = loader
        self._start = start
        self._end = end
        self._cache: dict[tuple[str, int], pd.DataFrame] = {}

    def resolve(
        self, reference: str, lookback: int, *, requested_by: str
    ) -> pd.DataFrame:
        panel = self._panels.get(reference)
        if panel is not None:
            return panel
        key = (reference, lookback)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        if self._loader is None:
            raise KeyError(
                f"missing input panel {reference!r} for factor {requested_by!r}"
            )
        panel = self._loader(reference, self._start, self._end, lookback)
        self._cache[key] = panel
        return panel


__all__ = ["InputResolver", "PanelLoader", "PanelProvider", "loader_from_provider"]
