"""Strictly causal post-processing transforms for computed factor frames."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _causal_ema_panel(panel: pd.DataFrame, *, span: int) -> pd.DataFrame:
    """Apply cross-sectional percentile rank followed by causal per-symbol EMA."""

    if span < 1:
        raise ValueError(f"span must be >= 1, got {span}")
    ranked = panel.rank(axis=1, pct=True)
    if span == 1:
        return ranked
    arr = ranked.to_numpy(dtype=np.float64)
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
    return pd.DataFrame(out, index=panel.index, columns=panel.columns)


def apply_causal_rank_ema(
    frame: pd.DataFrame, *, span: int = 20
) -> pd.DataFrame:
    """Smooth high-turnover factor signals via causal cross-sectional rank EMA.

    Accepts any of:
    - a single wide panel (date index, symbol columns),
    - ``get_factors(..., output="wide")`` (date index, MultiIndex(factor, symbol) columns), or
    - ``get_factors(..., output="long")`` (MultiIndex(date, symbol) index, factor columns).

    Preserves the exact input layout and guarantees zero lookahead leakage.
    """

    if span < 1:
        raise ValueError(f"span must be >= 1, got {span}")

    # Case 1: output="wide" from get_factors -> MultiIndex(factor, symbol) columns
    if isinstance(frame.columns, pd.MultiIndex) and frame.columns.nlevels == 2:
        factors = list(dict.fromkeys(frame.columns.get_level_values(0)))
        smoothed = {
            fac: _causal_ema_panel(frame[fac], span=span) for fac in factors
        }
        return pd.concat(smoothed, axis=1)

    # Case 2: output="long" from get_factors -> MultiIndex(date, symbol) index
    if isinstance(frame.index, pd.MultiIndex) and frame.index.nlevels == 2:
        smoothed_cols: dict[str, pd.Series] = {}
        for col in frame.columns:
            wide = frame[col].unstack(level=1)
            sm = _causal_ema_panel(wide, span=span)
            smoothed_cols[col] = sm.stack(future_stack=True).reindex(frame.index)
        return pd.DataFrame(smoothed_cols, index=frame.index)

    # Case 3: single wide panel (date x symbol)
    return _causal_ema_panel(frame, span=span)


__all__ = ["apply_causal_rank_ema"]
