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


def validate_point_in_time(panel: pd.DataFrame, *, as_of: str | pd.Timestamp) -> pd.DataFrame:
    """Validate a provider result does not contain observations after ``as_of``."""

    cutoff = pd.Timestamp(as_of)
    if not isinstance(panel.index, pd.DatetimeIndex):
        raise TypeError("PIT panels must use a DatetimeIndex")
    if (panel.index > cutoff).any():
        raise ValueError(f"PIT panel contains data after as_of={cutoff.date()}")
    return panel


def loader_from_provider(provider: PanelProvider) -> PanelLoader:
    """Adapt a provider object to the small callable accepted by ``get_factors``."""

    return provider.load


__all__ = ["PanelLoader", "PanelProvider", "loader_from_provider", "validate_point_in_time"]
