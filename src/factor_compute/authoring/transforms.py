"""Declarative causal spec transforms for authoring derived FactorSpecs."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..model import FactorSpec, Panel


def _causal_rank_ema_panel(panel: Panel, *, span: int) -> Panel:
    """Cross-sectional percentile rank followed by strictly causal NumPy EMA.

    Handles both 2D DataFrames and 1D Series, nullable ExtensionDtypes, and
    unsorted row indices without reverse-time leakage.
    """

    is_series = isinstance(panel, pd.Series)
    df: pd.DataFrame = panel.to_frame() if is_series else panel

    needs_sort = len(df.index) > 1 and not df.index.is_monotonic_increasing
    if needs_sort:
        order = np.argsort(df.index.to_numpy(), kind="mergesort")
        work = df.iloc[order]
    else:
        order = None
        work = df

    raw_arr = work.to_numpy(dtype=np.float64, na_value=np.nan)
    clean_arr = np.where(np.isfinite(raw_arr), raw_arr, np.nan)
    clean = pd.DataFrame(clean_arr, index=work.index, columns=work.columns)
    ranked = clean.rank(axis=1, pct=True)
    if span <= 1:
        result = ranked
    else:
        arr = ranked.to_numpy(dtype=np.float64, na_value=np.nan)
        n_rows, n_cols = arr.shape
        out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
        alpha = 2.0 / (float(span) + 1.0)
        one_m = 1.0 - alpha
        state = np.full(n_cols, np.nan, dtype=np.float64)
        for t in range(n_rows):
            row = arr[t]
            valid = np.isfinite(row)
            init = valid & ~np.isfinite(state)
            upd = valid & np.isfinite(state)
            state = np.where(init, row, np.where(upd, alpha * row + one_m * state, state))
            out[t] = np.where(valid, state, np.nan)
        result = pd.DataFrame(out, index=work.index, columns=work.columns)

    if order is not None:
        inv_order = np.empty_like(order)
        inv_order[order] = np.arange(len(order))
        result = result.iloc[inv_order]

    if is_series:
        return result.iloc[:, 0].rename(panel.name)
    return result


def rank_ema(
    spec: FactorSpec,
    *,
    span: int = 20,
    name: str | None = None,
    aliases: tuple[str, ...] = (),
) -> FactorSpec:
    """Return a new FactorSpec applying strictly causal cross-sectional rank EMA.

    Designed for high-turnover Alpha101/Alpha191 signals so turnover reduction
    can be declared directly at the ``FactorSpec`` level with zero lookahead.
    """

    if span < 1:
        raise ValueError(f"span must be >= 1, got {span}")
    derived_name = name or f"{spec.name}_rank_ema{span}"
    base_compute = spec.compute

    def _compute(**panels: Panel) -> Panel:
        raw = base_compute(**panels)
        return _causal_rank_ema_panel(raw, span=span)

    _compute.__name__ = derived_name
    return FactorSpec(
        name=derived_name,
        compute=_compute,
        inputs=dict(spec.inputs),
        lookback=spec.lookback + span,
        category=spec.category,
        aliases=aliases,
        description=f"Causal rank-EMA({span}) of {spec.name}",
    )


__all__ = ["rank_ema"]
