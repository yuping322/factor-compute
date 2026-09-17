"""Temporary bridge for incrementally migrating legacy factor objects.

The bridge intentionally accepts only an already-bound, panel-only callable.  It
does not import ``analysis_v2`` and cannot access a data source.  Legacy classes
that still perform I/O or implement ``compute_batch`` must be rewritten before
they can enter the new catalog.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Any

from ..catalog import FactorCatalog
from ..model import FactorSpec, Panel


@dataclass(frozen=True, slots=True)
class LegacyFactorAdapter:
    """Wrap a legacy object's panel-only ``compute`` method as a ``FactorSpec``."""

    legacy: Any
    name: str
    inputs: Mapping[str, str]
    lookback: int = 0
    aliases: tuple[str, ...] = ()
    category: str = "legacy"

    def to_spec(self) -> FactorSpec:
        method = getattr(self.legacy, "compute", None)
        if not callable(method):
            raise TypeError("legacy factor must expose a callable compute method")
        if hasattr(self.legacy, "compute_batch"):
            warnings.warn(
                f"{self.name}: compute_batch is ignored by the new runner; migrate to a panel function",
                DeprecationWarning,
                stacklevel=2,
            )

        def compute(**panels: Panel) -> Panel:
            # The adapter's only supported legacy contract is compute(**panels).
            # Calling it with named panels makes hidden data loading impossible.
            return method(**panels)

        compute.__name__ = self.name
        return FactorSpec(
            name=self.name,
            compute=compute,
            inputs=self.inputs,
            lookback=self.lookback,
            category=self.category,
            aliases=self.aliases,
            status="deprecated",
            description="Temporary legacy adapter; replace with a pure quant-core-backed function.",
        )


class PanelDataSource:
    """Read-only data-source facade backed by aligned wide panels."""

    def __init__(self, panels: Mapping[str, Panel]) -> None:
        self._panels = panels

    def get_stock_daily(
        self,
        symbol: str,
        *,
        end_date: str | None = None,
        count: int | None = None,
        adjust: str | None = None,
        **_: Any,
    ):
        import pandas as pd

        columns = {}
        for field, panel in self._panels.items():
            if not isinstance(panel, pd.DataFrame) or symbol not in panel.columns:
                continue
            columns[field] = panel[symbol]
        result = pd.DataFrame(columns)
        if end_date is not None:
            result = result.loc[result.index <= pd.Timestamp(end_date)]
        if count is not None:
            result = result.tail(count)
        return result


@dataclass(frozen=True, slots=True)
class LegacyBatchAdapter:
    """Execute an old symbol-oriented factor behind a pure panel spec.

    This is a compatibility bridge only. The old object is supplied by the caller;
    the new package never imports ``analysis_v2`` and the facade performs no I/O.
    """

    legacy: Any
    name: str
    inputs: Mapping[str, str]
    lookback: int = 0
    aliases: tuple[str, ...] = ()
    category: str = "legacy"
    data_source_binder: Any | None = None

    def to_spec(self) -> FactorSpec:
        method = getattr(self.legacy, "compute", None)
        batch_method = getattr(self.legacy, "compute_batch", None)
        if not callable(method) and not callable(batch_method):
            raise TypeError("legacy factor must expose compute or compute_batch")

        def compute(**panels: Panel) -> Panel:
            import pandas as pd

            data_source = PanelDataSource(panels)

            def run():
                frames = [
                    panel
                    for panel in panels.values()
                    if isinstance(panel, pd.DataFrame)
                ]
                symbols = list(frames[0].columns) if frames else []
                if callable(method):
                    values = {}
                    end_date = max(
                        (panel.index.max() for panel in frames), default=None
                    )
                    for symbol in symbols:
                        value = method(symbol, end_date=end_date)
                        if isinstance(value, pd.Series):
                            values[symbol] = value
                    return pd.DataFrame(values)
                result = batch_method(
                    symbols,
                    end_date=max((panel.index.max() for panel in frames), default=None),
                )
                if isinstance(result, pd.DataFrame):
                    return result
                raise TypeError(
                    f"legacy factor {self.name!r} returned a non-panel result"
                )

            if self.data_source_binder is not None:
                context = self.data_source_binder(data_source)
                if not isinstance(context, AbstractContextManager):
                    raise TypeError("data_source_binder must return a context manager")
                with context:
                    return run()

            had_data_source = hasattr(self.legacy, "data_source")
            old_data_source = getattr(self.legacy, "data_source", None)
            try:
                self.legacy.data_source = data_source
            except AttributeError as exc:
                raise TypeError(
                    f"legacy factor {self.name!r} has a read-only data_source; "
                    "provide data_source_binder"
                ) from exc
            try:
                return run()
            finally:
                if had_data_source:
                    self.legacy.data_source = old_data_source
                else:
                    del self.legacy.data_source

        compute.__name__ = self.name
        return FactorSpec(
            name=self.name,
            compute=compute,
            inputs=self.inputs,
            lookback=self.lookback,
            category=self.category,
            aliases=self.aliases,
            status="deprecated",
            description="Temporary symbol-oriented legacy adapter; replace with a pure quant-core function.",
        )


def bind_legacy_factors(
    catalog: FactorCatalog,
    bindings: Mapping[str, LegacyBatchAdapter | LegacyFactorAdapter],
) -> FactorCatalog:
    """Return a frozen catalog replacing selected pending specs with adapters.

    The global catalog remains immutable. Applications can create a bound catalog
    during their compatibility window and pass it to ``FactorRunner``.
    """

    replacements = {}
    for key, adapter in bindings.items():
        old = catalog.get(key)
        replacement = adapter.to_spec()
        aliases = tuple(dict.fromkeys((*old.aliases, *replacement.aliases)))
        replacements[old.name] = replacement.__class__(
            name=old.name,
            compute=replacement.compute,
            inputs=replacement.inputs,
            lookback=replacement.lookback,
            category=replacement.category,
            aliases=aliases,
            description=replacement.description,
            status=replacement.status,
        )
    specs = tuple(replacements.get(spec.name, spec) for spec in catalog.values())
    return FactorCatalog(specs).freeze()


__all__ = [
    "LegacyBatchAdapter",
    "LegacyFactorAdapter",
    "PanelDataSource",
    "bind_legacy_factors",
]
