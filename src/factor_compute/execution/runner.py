"""Business-side panel runner: loading, dependency resolution and output shaping."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import pandas as pd

from ..catalog import FactorCatalog
from ..model import FactorSpec
from .inputs import InputResolver, PanelLoader
from .validation import coerce_output, validate_panel, validate_point_in_time


class FactorRunner:
    """Execute canonical factors over aligned panels without hidden state."""

    def __init__(
        self, catalog: FactorCatalog, loader: PanelLoader | None = None
    ) -> None:
        self.catalog = catalog
        self.loader = loader

    def _load_inputs(
        self,
        spec: FactorSpec,
        resolver: InputResolver,
        *,
        as_of: str | None = None,
    ) -> dict[str, pd.DataFrame]:
        result: dict[str, pd.DataFrame] = {}
        for arg, ref in spec.inputs.items():
            panel = resolver.resolve(ref, spec.lookback, requested_by=spec.name)
            validate_panel(ref, panel)
            if as_of is not None:
                validate_point_in_time(panel, as_of=as_of)
            result[arg] = panel
        if len(result) >= 2:
            panels_list = list(result.values())
            first = panels_list[0]
            if any(
                not p.index.equals(first.index) or not p.columns.equals(first.columns)
                for p in panels_list[1:]
            ):
                common_index = first.index
                for panel in panels_list[1:]:
                    common_index = common_index.intersection(panel.index)
                common_index = common_index.sort_values()
                multi_panels = [p for p in panels_list if p.shape[1] > 1]
                if multi_panels:
                    stock_columns = multi_panels[0].columns
                    for panel in multi_panels[1:]:
                        stock_columns = stock_columns.union(panel.columns)
                    for panel in panels_list:
                        if panel.shape[1] == 1 and panel.columns[0] in stock_columns:
                            stock_columns = stock_columns.union(panel.columns)
                    stock_columns = stock_columns.sort_values()

                    def _align_panel(panel: pd.DataFrame) -> pd.DataFrame:
                        if panel.shape[1] == 1 and panel.columns[0] not in stock_columns:
                            return panel.reindex(index=common_index)
                        return panel.reindex(index=common_index, columns=stock_columns)

                    result = {arg: _align_panel(panel) for arg, panel in result.items()}
                else:
                    common_columns = first.columns
                    for panel in panels_list[1:]:
                        common_columns = common_columns.union(panel.columns)
                    common_columns = common_columns.sort_values()
                    result = {
                        arg: panel.reindex(index=common_index, columns=common_columns)
                        for arg, panel in result.items()
                    }
        return result

    @staticmethod
    def _crop(
        frame: pd.DataFrame, *, start: str | None, end: str | None
    ) -> pd.DataFrame:
        result = frame
        idx_tz = result.index.tz if isinstance(result.index, pd.DatetimeIndex) else None

        def _bound(value: str) -> pd.Timestamp:
            ts = pd.Timestamp(value)
            if idx_tz is not None:
                return ts.tz_localize(idx_tz) if ts.tzinfo is None else ts.tz_convert(idx_tz)
            return ts.tz_localize(None) if ts.tzinfo is not None else ts

        if start is not None:
            result = result.loc[result.index >= _bound(start)]
        if end is not None:
            result = result.loc[result.index <= _bound(end)]
        return result

    def compute(
        self,
        names: Sequence[str],
        *,
        panels: Mapping[str, pd.DataFrame] | None = None,
        start: str | None = None,
        end: str | None = None,
        symbols: Sequence[str] | None = None,
        output: str = "long",
        as_of: str | None = None,
    ) -> pd.DataFrame:
        """Compute factors and return one business-facing frame.

        ``output="long"`` (default): rows are a ``MultiIndex(date, symbol)``,
        one column per factor.

        ``output="wide"``: skip the ``stack()`` reshape and return the
        date-indexed frame with a two-level ``(factor, symbol)`` column
        index instead. For a caller that wants a wide panel anyway, this
        avoids reshape/assembly work that is otherwise the majority of a
        batched call's wall time for cheap factors.

        ``as_of``: optional point-in-time cutoff date. When provided, each
        input panel is validated to contain no observations after ``as_of``
        before the factor function runs.
        """

        if output not in ("long", "wide"):
            raise ValueError(f"output must be 'long' or 'wide', got {output!r}")
        if not names:
            raise ValueError("at least one factor is required")
        resolver = InputResolver(panels or {}, self.loader, start=start, end=end)
        outputs: dict[str, pd.DataFrame] = {}
        for requested in dict.fromkeys(names):
            spec = self.catalog.get(requested)
            inputs = self._load_inputs(spec, resolver, as_of=as_of)
            value = coerce_output(spec.name, spec.compute(**inputs), inputs)
            outputs[spec.name] = self._crop(value, start=start, end=end)

        # Keep a two-level (factor, symbol) column index while combining panels.
        # This prevents duplicate-index rows when more than one factor is requested.
        wide = pd.concat(outputs, axis=1, join="outer")
        wide.columns = wide.columns.set_names(["factor", "symbol"])
        if symbols is not None:
            wanted = list(dict.fromkeys(symbols))
            wide = wide.loc[:, wide.columns.get_level_values("symbol").isin(wanted)]
        if output == "wide":
            return wide
        if wide.empty:
            return pd.DataFrame(
                index=pd.MultiIndex.from_arrays([[], []], names=["date", "symbol"]),
                columns=list(outputs),
            )
        result = wide.stack(level="symbol", future_stack=True)
        result.index.names = ["date", "symbol"]
        result = result.reindex(columns=list(outputs))
        result.columns.name = None
        return result


__all__ = ["FactorRunner"]
