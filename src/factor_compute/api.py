"""Small business-facing API."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from typing import Literal

import pandas as pd

from .catalog import CATALOG, FactorCatalog
from .execution import FactorRunner, PanelLoader, apply_causal_rank_ema


def get_factors(
    names: Sequence[str] | str,
    *,
    panels: Mapping[str, pd.DataFrame] | None = None,
    loader: PanelLoader | None = None,
    start: str | None = None,
    end: str | None = None,
    symbols: Sequence[str] | None = None,
    catalog: FactorCatalog | None = None,
    output: str = "long",
    as_of: str | None = None,
) -> pd.DataFrame:
    """Compute named factors into a business-facing frame.

    ``output="long"`` (default): MultiIndex(date, symbol) rows, one column
    per factor. ``output="wide"``: date-indexed rows with a two-level
    ``(factor, symbol)`` column index, skipping the long-format reshape --
    see ``FactorRunner.compute``.
    """

    requested = [names] if isinstance(names, str) else names
    return FactorRunner(catalog or CATALOG, loader=loader).compute(
        requested,
        panels=panels,
        start=start,
        end=end,
        symbols=symbols,
        output=output,
        as_of=as_of,
    )


def get_factors_from_qdata(
    names: Sequence[str] | str,
    qdata_root: str | None = None,
    *,
    snapshot: str = "latest",
    start: str | None = None,
    end: str | None = None,
    symbols: Sequence[str] | None = None,
    universe: Sequence[str] | None = None,
    strict: bool = True,
    price_adjustment: Literal["hfq", "qfq", "none"] = "hfq",
    catalog: FactorCatalog | None = None,
    output: str = "long",
    as_of: str | None = None,
) -> pd.DataFrame:
    """Compute factors from one committed quant-data-platform snapshot.

    Set universe to the full calculation pool (empty sequence for all).
    With universe omitted, symbols retains its historical input pushdown.
    """

    from .qdata_provider import QDataPanelProvider

    resolved_root = qdata_root or os.environ.get("QDATA_ROOT") or os.environ.get("QDATA_MARKET_DATA_DIR")
    if not resolved_root:
        raise ValueError("qdata_root is required unless QDATA_ROOT or QDATA_MARKET_DATA_DIR is set")
    provider = QDataPanelProvider.from_root(
        resolved_root,
        snapshot=snapshot,
        instruments=(symbols or ()) if universe is None else universe,
        strict=strict,
        price_adjustment=price_adjustment,
    )
    return get_factors(
        names,
        loader=provider.load,
        start=start,
        end=end,
        symbols=symbols,
        catalog=catalog,
        output=output,
        as_of=as_of,
    )


def list_factors(*, category: str | None = None, status: str | None = "active") -> list[str]:
    """List canonical names; active is the default business-facing view."""

    return CATALOG.list(category=category, status=status)


__all__ = [
    "apply_causal_rank_ema",
    "get_factors",
    "get_factors_from_qdata",
    "list_factors",
]
