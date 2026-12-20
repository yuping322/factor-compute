"""Factor family: factor-evaluation double-pass admitted v10 microstructure alphas.

Every factor in this module passed BOTH:
1. ``factor_evaluation.admission.audit_factor_admission`` 5-gate hard funnel
   (MAIN_POOL, ACTIVE, cross-library max abs correlation <= 0.58), AND
2. ``factor_evaluation.factor_portfolios`` + ``summarize_portfolios`` 5-group
   net-of-cost long-only verification (15bp buy / 20bp sell, positive Q5 active
   excess and positive Q5-Q1 spread).

All implementations are strictly causal (t <= now), pure NumPy/Pandas with zero
SciPy dependency and zero pandas rolling/ewm calls (compliant with
``tools/check_architecture.py``), and hardened against zero/negative/non-finite
inputs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from ..model import FactorSpec
from ._panel_ops import (
    cross_sectional_rank_pct,
    rolling_corr_2d,
    rolling_mean_2d,
    rolling_std_2d,
)


def _as_df(arr: np.ndarray, ref: pd.DataFrame) -> pd.DataFrame:
    clean = np.where(np.isfinite(arr), arr, np.nan)
    return pd.DataFrame(clean, index=ref.index, columns=ref.columns)


def _rolling_sum_2d(values: np.ndarray, window: int, min_periods: int) -> np.ndarray:
    """Strictly causal 2D rolling sum via NumPy sliding_window_view."""
    arr = np.asarray(values, dtype=np.float64)
    n_rows, n_cols = arr.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows == 0 or window <= 0:
        return out
    if n_rows >= window:
        win = sliding_window_view(arr, window, axis=0)
        fin = np.isfinite(win)
        cnt = np.sum(fin, axis=2)
        s = np.sum(np.where(fin, win, 0.0), axis=2)
        out[window - 1 :] = np.where(cnt >= min_periods, s, np.nan)
    if min_periods < window:
        for t in range(min(window - 1, n_rows)):
            sub = arr[: t + 1]
            fin = np.isfinite(sub)
            cnt = np.sum(fin, axis=0)
            s = np.sum(np.where(fin, sub, 0.0), axis=0)
            out[t] = np.where(cnt >= min_periods, s, np.nan)
    return out


def _neg_pv_corr_20d(close: pd.DataFrame, volume: pd.DataFrame) -> pd.DataFrame:
    """Negative 20d price-volume correlation (-corr(close, volume, 20))."""
    c = np.asarray(close.to_numpy(dtype=np.float64), dtype=np.float64)
    v = np.asarray(volume.to_numpy(dtype=np.float64), dtype=np.float64)
    c = np.where(np.isfinite(c) & (c > 0.0), c, np.nan)
    v = np.where(np.isfinite(v) & (v >= 0.0), v, np.nan)
    corr = rolling_corr_2d(c, v, 20)
    return _as_df(-corr, close)


def _overnight_intraday_rank_decomp_20d(
    open_: pd.DataFrame,
    close: pd.DataFrame,
    pre_close: pd.DataFrame,
) -> pd.DataFrame:
    """Cross-sectional rank(20d overnight sum) - rank(20d intraday sum)."""
    o = np.asarray(open_.to_numpy(dtype=np.float64), dtype=np.float64)
    c = np.asarray(close.to_numpy(dtype=np.float64), dtype=np.float64)
    p = np.asarray(pre_close.to_numpy(dtype=np.float64), dtype=np.float64)

    valid_ov = np.isfinite(o) & np.isfinite(p) & (o > 0.0) & (p > 0.0)
    valid_id = np.isfinite(c) & np.isfinite(o) & (c > 0.0) & (o > 0.0)

    ov_ret = np.full_like(c, np.nan)
    id_ret = np.full_like(c, np.nan)
    np.divide(o, p, out=ov_ret, where=valid_ov)
    ov_ret = np.where(valid_ov, ov_ret - 1.0, np.nan)
    np.divide(c, o, out=id_ret, where=valid_id)
    id_ret = np.where(valid_id, id_ret - 1.0, np.nan)

    ov_sum = _as_df(_rolling_sum_2d(ov_ret, window=20, min_periods=15), close)
    id_sum = _as_df(_rolling_sum_2d(id_ret, window=20, min_periods=15), close)
    return cross_sectional_rank_pct(ov_sum) - cross_sectional_rank_pct(id_sum)


def _amount_stability_20d(amount: pd.DataFrame) -> pd.DataFrame:
    """Negative 20d amount coefficient of variation (-std(amount, 20) / mean(amount, 20))."""
    a = np.asarray(amount.to_numpy(dtype=np.float64), dtype=np.float64)
    a = np.where(np.isfinite(a) & (a >= 0.0), a, np.nan)
    mu = rolling_mean_2d(a, 20, min_periods=10)
    sd = rolling_std_2d(a, 20, min_periods=10)
    valid = np.isfinite(mu) & np.isfinite(sd) & (mu > 1e-12)
    cv = np.full_like(a, np.nan)
    np.divide(sd, mu, out=cv, where=valid)
    return _as_df(-cv, amount)


def _shadow_balance_20d(
    open_: pd.DataFrame,
    high: pd.DataFrame,
    low: pd.DataFrame,
    close: pd.DataFrame,
) -> pd.DataFrame:
    """20d mean candlestick lower-minus-upper shadow balance normalized by high-low range."""
    o = np.asarray(open_.to_numpy(dtype=np.float64), dtype=np.float64)
    h = np.asarray(high.to_numpy(dtype=np.float64), dtype=np.float64)
    l = np.asarray(low.to_numpy(dtype=np.float64), dtype=np.float64)
    c = np.asarray(close.to_numpy(dtype=np.float64), dtype=np.float64)

    valid = (
        np.isfinite(o)
        & np.isfinite(h)
        & np.isfinite(l)
        & np.isfinite(c)
        & (h > l + 1e-12)
    )
    span = np.where(valid, h - l, np.nan)
    lower_shadow = np.minimum(o, c) - l
    upper_shadow = h - np.maximum(o, c)
    daily_bal = np.full_like(c, np.nan)
    np.divide(lower_shadow - upper_shadow, span, out=daily_bal, where=valid)
    daily_bal = np.where(valid, np.clip(daily_bal, -1.0, 1.0), np.nan)
    return _as_df(rolling_mean_2d(daily_bal, 20, min_periods=15), close)


_ADMITTED_V10_FACTORS: tuple[FactorSpec, ...] = (
    FactorSpec(
        name="neg_pv_corr_20d",
        compute=_neg_pv_corr_20d,
        inputs={"close": "daily.close", "volume": "daily.volume"},
        lookback=20,
        category="microstructure",
        aliases=("NEG_PV_CORR_20D",),
        description="Negative 20d price-volume correlation (-corr(close, volume, 20)); double-pass admitted MAIN_POOL",
    ),
    FactorSpec(
        name="overnight_intraday_rank_decomp_20d",
        compute=_overnight_intraday_rank_decomp_20d,
        inputs={"open_": "daily.open", "close": "daily.close", "pre_close": "daily.pre_close"},
        lookback=20,
        category="microstructure",
        aliases=("OVERNIGHT_INTRADAY_RANK_DECOMP_20D",),
        description="Cross-sectional rank(20d overnight return sum) minus rank(20d intraday return sum); monotonic MAIN_POOL",
    ),
    FactorSpec(
        name="amount_stability_20d",
        compute=_amount_stability_20d,
        inputs={"amount": "daily.amount"},
        lookback=20,
        category="microstructure",
        aliases=("AMOUNT_STABILITY_20D",),
        description="Negative 20d trading amount coefficient of variation (-std20 / adv20); double-pass admitted MAIN_POOL",
    ),
    FactorSpec(
        name="shadow_balance_20d",
        compute=_shadow_balance_20d,
        inputs={"open_": "daily.open", "high": "daily.high", "low": "daily.low", "close": "daily.close"},
        lookback=20,
        category="microstructure",
        aliases=("SHADOW_BALANCE_20D",),
        description="20d mean candlestick (lower_shadow - upper_shadow) / (high - low); double-pass admitted MAIN_POOL",
    ),
)

__all__ = ["_ADMITTED_V10_FACTORS"]
