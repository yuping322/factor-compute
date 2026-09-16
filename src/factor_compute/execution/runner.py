"""Business-side panel runner: loading, dependency resolution and output shaping."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import pandas as pd

from ..model import FactorCatalog, FactorSpec
from .inputs import InputResolver, PanelLoader
from .validation import coerce_output, validate_panel


class FactorRunner:
    """Execute canonical factors over aligned panels without hidden state."""

    def __init__(
        self, catalog: FactorCatalog, loader: PanelLoader | None = None
    ) -> None:
        self.catalog = catalog
        self.loader = loader

    def _load_inputs(
        self, spec: FactorSpec, resolver: InputResolver
    ) -> dict[str, pd.DataFrame]:
        result: dict[str, pd.DataFrame] = {}
        for arg, ref in spec.inputs.items():
            panel = resolver.resolve(ref, spec.lookback, requested_by=spec.name)
            validate_panel(ref, panel)
            result[arg] = panel
        return result

    @staticmethod
    def _crop(
        frame: pd.DataFrame, *, start: str | None, end: str | None
    ) -> pd.DataFrame:
        result = frame
        if start is not None:
            result = result.loc[result.index >= pd.Timestamp(start)]
        if end is not None:
            result = result.loc[result.index <= pd.Timestamp(end)]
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
    ) -> pd.DataFrame:
        """Compute factors and return one business-facing frame.

        ``output="long"`` (default): rows are a ``MultiIndex(date, symbol)``,
        one column per factor.

        ``output="wide"``: skip the ``stack()`` reshape and return the
        date-indexed frame with a two-level ``(factor, symbol)`` column
        index instead. For a caller that wants a wide panel anyway, this
        avoids reshape/assembly work that is otherwise the majority of a
        batched call's wall time for cheap factors.
        """

        if output not in ("long", "wide"):
            raise ValueError(f"output must be 'long' or 'wide', got {output!r}")
        if not names:
            raise ValueError("at least one factor is required")
        resolver = InputResolver(panels or {}, self.loader, start=start, end=end)
        outputs: dict[str, pd.DataFrame] = {}
        for requested in dict.fromkeys(names):
            spec = self.catalog.get(requested)
            inputs = self._load_inputs(spec, resolver)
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
        try:
            result = wide.stack(level="symbol", future_stack=True)
        except TypeError:  # pandas 2.1 compatibility
            result = wide.stack(level="symbol", dropna=False)
        result.index.names = ["date", "symbol"]
        result = result.reindex(columns=list(outputs))
        result.columns.name = None
        return result


__all__ = ["FactorRunner"]
