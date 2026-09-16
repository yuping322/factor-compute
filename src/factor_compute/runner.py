"""Business-side panel runner: loading, dependency resolution and output shaping."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import pandas as pd

from .model import FactorCatalog, FactorSpec
from .provider import PanelLoader


def _validate_panel(name: str, panel: pd.DataFrame) -> None:
    if not isinstance(panel, pd.DataFrame):
        raise TypeError(f"input {name!r} must be a pandas DataFrame")
    if not panel.index.is_unique or not panel.columns.is_unique:
        raise ValueError(f"input {name!r} must have unique date and symbol axes")
    if not isinstance(panel.index, pd.DatetimeIndex):
        raise TypeError(f"input {name!r} index must be DatetimeIndex")


class FactorRunner:
    """Execute canonical factors over aligned panels without hidden state."""

    def __init__(self, catalog: FactorCatalog, loader: PanelLoader | None = None) -> None:
        self.catalog = catalog
        self.loader = loader

    def _load_inputs(
        self,
        spec: FactorSpec,
        panels: Mapping[str, pd.DataFrame],
        *,
        start: str | None,
        end: str | None,
    ) -> dict[str, pd.DataFrame]:
        result: dict[str, pd.DataFrame] = {}
        for arg, ref in spec.inputs.items():
            panel = panels.get(ref)
            if panel is None:
                if self.loader is None:
                    raise KeyError(f"missing input panel {ref!r} for factor {spec.name!r}")
                panel = self.loader(ref, start, end, spec.lookback)
            _validate_panel(ref, panel)
            result[arg] = panel
        return result

    @staticmethod
    def _crop(frame: pd.DataFrame, *, start: str | None, end: str | None) -> pd.DataFrame:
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
        source = panels or {}
        outputs: dict[str, pd.DataFrame] = {}
        for requested in dict.fromkeys(names):
            spec = self.catalog.get(requested)
            inputs = self._load_inputs(spec, source, start=start, end=end)
            value = spec.compute(**inputs)
            if isinstance(value, pd.Series):
                if not inputs:
                    raise TypeError(f"factor {spec.name!r} returned a Series without an input panel")
                first = next(iter(inputs.values()))
                if first.shape[1] != 1:
                    raise TypeError(
                        f"factor {spec.name!r} returned a Series for a multi-symbol panel; "
                        "return a date×symbol DataFrame instead"
                    )
                value = value.to_frame(name=first.columns[0])
            if not isinstance(value, pd.DataFrame):
                raise TypeError(f"factor {spec.name!r} must return Series or DataFrame")
            _validate_panel(spec.name, value)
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
