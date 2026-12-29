"""Panel input sourcing: caller-supplied panels, loader adapters, and the
loader-call cache that lets two specs sharing a reference+lookback pair
load it only once.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Protocol

import pandas as pd
import quant_core.factors as qf

# Migration only for hand-supplied inputs. Never infer quarters from changes
# in daily provider values, or convert a provider's percentage twice.
_QUARTER_PANELS = {
    "fundamental.revenue_quarter_yoy": "fundamental.revenue_quarterly",
    "fundamental.operating_profit_quarter_yoy": "fundamental.operating_profit_quarterly",
    "fundamental.net_profit_quarter_yoy": "fundamental.net_profit_quarterly",
    "fundamental.total_assets_report_yoy": "fundamental.total_assets_quarterly",
    "fundamental.earnings_ttm_strict": "fundamental.earnings_quarterly",
}
_HAND_PERCENT = {
    "pit.roe_pct",
    "pit.ebit_margin_pct",
    "pit.operating_profit_yoy_pct",
    "pit.net_profit_cut_yoy_pct",
}


def _legacy_panel(
    panels: Mapping[str, pd.DataFrame],
    ref: str,
    name: str,
) -> pd.DataFrame | None:
    if ref in _HAND_PERCENT:
        return panels.get(ref.removesuffix("_pct"))
    if ref == "event.repurchase_flow":
        return panels.get("event.repurchase_amount")
    if ref == "event.forecast_lower_45d":
        events = panels.get("event.performance_forecast_change_ratio_lower")
        return None if events is None else events.ffill(limit=45)
    if ref not in _QUARTER_PANELS:
        return None
    key = "fundamental.earnings" if name == "earnings_yoy" else _QUARTER_PANELS[ref]
    values = panels.get(key)
    if values is None:
        return None
    if not isinstance(values.index, pd.DatetimeIndex):
        raise TypeError(f"{key} requires dated quarterly observations")
    periods = values.index.to_period("Q")
    if periods.has_duplicates or not periods.is_monotonic_increasing:
        raise ValueError(f"{key} needs one row per quarter, or supply {ref} directly")
    if values.empty:
        return values
    grid = values.set_axis(periods).reindex(pd.period_range(periods[0], periods[-1]))
    if ref == "fundamental.earnings_ttm_strict":
        result = qf.trailing_twelve_months(grid)
    else:
        result = qf.year_over_year(grid, periods_per_year=4)
    return result.loc[periods].set_axis(values.index)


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
        if panel is None and self._panels:
            panel = _legacy_panel(self._panels, reference, requested_by)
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
