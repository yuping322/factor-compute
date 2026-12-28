"""Canonical factor definition protocol.

Factor definitions are pure panel functions.  I/O, cache, PIT and scheduling stay in
the runner/provider layer and never enter a factor function.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import wraps
from typing import Protocol, TypeAlias, cast

import numpy as np
import pandas as pd

Panel: TypeAlias = pd.Series | pd.DataFrame
PanelFunction: TypeAlias = Callable[..., Panel]


class FactorFunction(Protocol):
    """A panel function carrying the ``FactorSpec`` that ``@factor`` attached.

    The factor family modules collect their specs by reading ``.factor_spec``
    off the decorated functions, so the decorator's return type has to declare
    that attribute -- a plain ``Callable`` does not have it.
    """

    factor_spec: FactorSpec

    def __call__(self, *args: Panel, **kwargs: Panel) -> Panel: ...


@dataclass(frozen=True, slots=True)
class FactorSpec:
    """Immutable metadata and pure computation function for one factor output."""

    name: str
    compute: PanelFunction
    inputs: Mapping[str, str]
    lookback: int = 0
    category: str = ""
    aliases: tuple[str, ...] = ()
    description: str = ""
    status: str = "active"

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("factor name must be non-empty")
        if self.lookback < 0:
            raise ValueError("lookback must be non-negative")
        if self.status not in {"active", "pending", "deprecated", "retired"}:
            raise ValueError("status must be active, pending, deprecated, or retired")
        if not callable(self.compute):
            raise TypeError("compute must be callable")
        object.__setattr__(self, "inputs", dict(self.inputs))
        object.__setattr__(self, "aliases", tuple(self.aliases))
        if not getattr(self.compute, "_fc_aligned_wrapper", False):
            raw_compute = self.compute
            multi_input = len(self.inputs) >= 2

            def _normalize_panel(panel: Panel) -> Panel:
                if isinstance(panel, pd.DataFrame):
                    dtypes = panel.dtypes
                    if not any(
                        isinstance(dt, pd.api.extensions.ExtensionDtype) or dt == np.dtype("O")
                        for dt in dtypes
                    ):
                        return panel
                    cols_out: dict[object, object] = {}
                    changed = False
                    for col, dt in zip(panel.columns, dtypes, strict=True):
                        s = panel[col]
                        if isinstance(dt, pd.api.extensions.ExtensionDtype) and (
                            pd.api.types.is_numeric_dtype(dt) or pd.api.types.is_bool_dtype(dt)
                        ):
                            cols_out[col] = s.to_numpy(dtype=np.float64, na_value=np.nan)
                            changed = True
                        elif dt == np.dtype("O") and bool(s.isna().all()):
                            cols_out[col] = np.full(len(panel), np.nan, dtype=np.float64)
                            changed = True
                        else:
                            cols_out[col] = s
                    if not changed:
                        return panel
                    return pd.DataFrame(cols_out, index=panel.index, columns=panel.columns)
                if isinstance(panel, pd.Series):
                    dt = panel.dtype
                    if isinstance(dt, pd.api.extensions.ExtensionDtype) and (
                        pd.api.types.is_numeric_dtype(dt) or pd.api.types.is_bool_dtype(dt)
                    ):
                        return pd.Series(
                            panel.to_numpy(dtype=np.float64, na_value=np.nan),
                            index=panel.index,
                            name=panel.name,
                        )
                    if dt == np.dtype("O") and bool(panel.isna().all()):
                        return pd.Series(
                            np.full(len(panel), np.nan, dtype=np.float64),
                            index=panel.index,
                            name=panel.name,
                        )
                return panel

            @wraps(raw_compute)
            def _aligned_compute(*args: Panel, **kwargs: Panel) -> Panel:
                if args:
                    args = tuple(
                        _normalize_panel(v) if isinstance(v, (pd.DataFrame, pd.Series)) else v
                        for v in args
                    )
                if kwargs:
                    kwargs = {
                        k: (_normalize_panel(v) if isinstance(v, (pd.DataFrame, pd.Series)) else v)
                        for k, v in kwargs.items()
                    }
                if multi_input:
                    dfs = [v for v in args if isinstance(v, pd.DataFrame)]
                    dfs.extend(v for v in kwargs.values() if isinstance(v, pd.DataFrame))
                    if len(dfs) >= 2:
                        first = dfs[0]
                        if any(
                            not p.index.equals(first.index)
                            or not p.columns.equals(first.columns)
                            for p in dfs[1:]
                        ):
                            anchor = (
                                kwargs["close"]
                                if isinstance(kwargs.get("close"), pd.DataFrame)
                                else first
                            )
                            common_index = anchor.index
                            for p in dfs:
                                if not p.index.equals(common_index):
                                    common_index = common_index.intersection(p.index)
                            if not common_index.is_monotonic_increasing:
                                common_index = common_index.sort_values()
                            anchor_columns = anchor.columns

                            def _reindex_df(v: pd.DataFrame) -> pd.DataFrame:
                                if (
                                    v.shape[1] == 1
                                    and len(anchor_columns) > 1
                                    and v.columns[0] not in anchor_columns
                                ):
                                    return v.reindex(index=common_index)
                                return v.reindex(index=common_index, columns=anchor_columns)

                            args = tuple(
                                _reindex_df(v) if isinstance(v, pd.DataFrame) else v for v in args
                            )
                            kwargs = {
                                k: (_reindex_df(v) if isinstance(v, pd.DataFrame) else v)
                                for k, v in kwargs.items()
                            }
                return raw_compute(*args, **kwargs)

            _aligned_compute._fc_aligned_wrapper = True  # type: ignore[attr-defined]
            object.__setattr__(self, "compute", _aligned_compute)


def factor(
    *,
    name: str,
    inputs: Mapping[str, str],
    lookback: int = 0,
    category: str = "",
    aliases: tuple[str, ...] = (),
    description: str = "",
    status: str = "active",
) -> Callable[[PanelFunction], FactorFunction]:
    """Decorator attaching canonical metadata to a pure panel function."""

    def decorate(fn: PanelFunction) -> FactorFunction:
        spec = FactorSpec(
            name=name,
            compute=fn,
            inputs=inputs,
            lookback=lookback,
            category=category,
            aliases=aliases,
            description=description,
            status=status,
        )
        # cast is a runtime no-op: this is the same function object, now
        # carrying the attribute the FactorFunction protocol declares, so
        # `fn.factor_spec` type-checks at the collection sites in factors/.
        decorated = cast(FactorFunction, fn)
        decorated.factor_spec = spec
        return decorated

    return decorate
