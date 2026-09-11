"""Imperative data-provider boundary for factor computation."""

from __future__ import annotations

from collections.abc import Callable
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


__all__ = ["PanelLoader", "PanelProvider", "loader_from_provider"]
