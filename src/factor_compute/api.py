"""Small business-facing API."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import pandas as pd

from .catalog import CATALOG
from .runner import FactorRunner, PanelLoader
from .spec import FactorCatalog


def get_factors(
    names: Sequence[str] | str,
    *,
    panels: Mapping[str, pd.DataFrame] | None = None,
    loader: PanelLoader | None = None,
    start: str | None = None,
    end: str | None = None,
    symbols: Sequence[str] | None = None,
    catalog: FactorCatalog | None = None,
) -> pd.DataFrame:
    """Compute named factors into a MultiIndex(date, symbol) DataFrame."""

    requested = [names] if isinstance(names, str) else names
    return FactorRunner(catalog or CATALOG, loader=loader).compute(
        requested, panels=panels, start=start, end=end, symbols=symbols
    )


def list_factors(*, category: str | None = None, status: str | None = "active") -> list[str]:
    """List canonical names; active is the default business-facing view."""

    return CATALOG.list(category=category, status=status)
