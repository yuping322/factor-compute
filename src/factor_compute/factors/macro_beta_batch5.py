"""Stock-level macro rolling Beta factors (Batch 5: 4 READY_IN_FC REGIME_SCOPED specs).

All computations are strictly causal pure-NumPy panel functions (zero .rolling/.ewm).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from factor_compute.factors._panel_ops import rolling_cov_2d, rolling_std_2d
from factor_compute.model import FactorSpec


def _arr(df: pd.DataFrame) -> np.ndarray:
    return df.to_numpy(dtype=np.float64, copy=False)


def _wrap(arr: np.ndarray, ref: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(arr, index=ref.index, columns=ref.columns)


def _shift_2d(a: np.ndarray, n: int) -> np.ndarray:
    out = np.full_like(a, np.nan, dtype=np.float64)
    if n <= 0:
        return a.copy()
    if n < a.shape[0]:
        out[n:] = a[:-n]
    return out


def _daily_returns(c: np.ndarray) -> np.ndarray:
    prev = _shift_2d(c, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where((prev > 0.0) & np.isfinite(c), c / prev - 1.0, np.nan)


def _broadcast_macro(macro: pd.DataFrame | pd.Series, ref: pd.DataFrame) -> np.ndarray:
    if isinstance(macro, pd.Series):
        v = macro.reindex(ref.index).to_numpy(dtype=np.float64)
        return np.broadcast_to(v[:, None], ref.shape).copy()
    arr = macro.to_numpy(dtype=np.float64, copy=False)
    if arr.shape == ref.shape:
        return arr
    if arr.shape[1] == 1:
        return np.broadcast_to(arr, ref.shape).copy()
    return macro.reindex(index=ref.index, columns=ref.columns).to_numpy(dtype=np.float64)


def _rolling_macro_beta(
    close: pd.DataFrame,
    macro: pd.DataFrame | pd.Series,
    *,
    pct_change: bool = False,
    window: int = 60,
    clip_abs: float = 5.0,
) -> pd.DataFrame:
    c = _arr(close)
    ret = _daily_returns(c)
    m = _broadcast_macro(macro, close)
    m_prev = _shift_2d(m, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        if pct_change:
            dm = np.where((m_prev != 0.0) & np.isfinite(m), m / m_prev - 1.0, np.nan)
        else:
            dm = m - m_prev
        # T-1 lag macro innovation to ensure strict causal availability
        dm_lag = _shift_2d(dm, 1)
        cov = rolling_cov_2d(ret, dm_lag, window)
        sd_m = rolling_std_2d(dm_lag, window)
        var_m = sd_m * sd_m
        beta = np.where(np.isfinite(cov) & np.isfinite(var_m) & (var_m > 1e-12), cov / var_m, np.nan)
        # Standardize cross-sectionally per date so beta magnitude is unit-free
        out = np.full_like(beta, np.nan, dtype=np.float64)
        for i in range(beta.shape[0]):
            fin = np.isfinite(beta[i])
            if np.sum(fin) >= 3:
                v = beta[i, fin]
                sd = float(np.std(v, ddof=0))
                if sd > 1e-12:
                    out[i, fin] = np.clip((v - float(np.mean(v))) / sd, -clip_abs, clip_abs)
    return _wrap(out, close)


def _macro_beta_bond10y_60d(close: pd.DataFrame, bond_yield_10y: pd.DataFrame) -> pd.DataFrame:
    """60d standardized stock return sensitivity to 10Y CGB yield changes."""
    return _rolling_macro_beta(close, bond_yield_10y, pct_change=False, window=60)


def _macro_beta_usdcny_60d(close: pd.DataFrame, usd_cny: pd.DataFrame) -> pd.DataFrame:
    """60d standardized stock return sensitivity to USD/CNY exchange rate moves."""
    return _rolling_macro_beta(close, usd_cny, pct_change=True, window=60)


def _macro_beta_term_spread_60d(
    close: pd.DataFrame, yield_spread_10_2: pd.DataFrame
) -> pd.DataFrame:
    """60d standardized stock return sensitivity to 10Y-2Y yield curve steepening."""
    return _rolling_macro_beta(close, yield_spread_10_2, pct_change=False, window=60)


def _macro_beta_shibor3m_60d(close: pd.DataFrame, shibor_3m: pd.DataFrame) -> pd.DataFrame:
    """60d standardized stock return sensitivity to 3M SHIBOR liquidity shifts."""
    return _rolling_macro_beta(close, shibor_3m, pct_change=False, window=60)


_MACRO_BETA_BATCH5_FACTORS: tuple[FactorSpec, ...] = (
    FactorSpec(
        name="macro_beta_bond10y_60d",
        compute=_macro_beta_bond10y_60d,
        inputs={"close": "daily.close", "bond_yield_10y": "macro.bond_yield_10y"},
        lookback=62,
        category="macro_beta",
        description="REGIME_SCOPED: 60d cross-sectionally standardized Beta to 10Y CGB yield changes.",
    ),
    FactorSpec(
        name="macro_beta_usdcny_60d",
        compute=_macro_beta_usdcny_60d,
        inputs={"close": "daily.close", "usd_cny": "macro.usd_cny"},
        lookback=62,
        category="macro_beta",
        description="REGIME_SCOPED: 60d cross-sectionally standardized Beta to USD/CNY FX moves.",
    ),
    FactorSpec(
        name="macro_beta_term_spread_60d",
        compute=_macro_beta_term_spread_60d,
        inputs={"close": "daily.close", "yield_spread_10_2": "macro.yield_spread_10_2"},
        lookback=62,
        category="macro_beta",
        description="REGIME_SCOPED: 60d cross-sectionally standardized Beta to 10Y-2Y term spread.",
    ),
    FactorSpec(
        name="macro_beta_shibor3m_60d",
        compute=_macro_beta_shibor3m_60d,
        inputs={"close": "daily.close", "shibor_3m": "macro.shibor_3m"},
        lookback=62,
        category="macro_beta",
        description="REGIME_SCOPED: 60d cross-sectionally standardized Beta to 3M SHIBOR shifts.",
    ),
)

__all__ = ["_MACRO_BETA_BATCH5_FACTORS"]
