"""Batch 3 pure PIT macro, cross-asset, ETF timing, convertible bond & CTA factor specs.

Implements all 96 canonical specs from bucket ``5_macro_cross_asset_etf_cb`` as
standalone pure 2D NumPy / pandas panel functions with zero local I/O, zero
pandas ``.rolling()``/``.ewm()``, and strict point-in-time (PIT) truncation
invariance.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from ..model import FactorSpec


# ---------------------------------------------------------------------------
# Pure 2D NumPy strictly causal panel primitives (zero pandas .rolling / .ewm)
# ---------------------------------------------------------------------------


def _as_arr(frame: pd.DataFrame) -> np.ndarray:
    return frame.to_numpy(dtype=np.float64, copy=False)


def _wrap(arr: np.ndarray, template: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(arr, index=template.index, columns=template.columns)


def _broadcast_1d(vec: np.ndarray, template: pd.DataFrame) -> pd.DataFrame:
    arr = np.broadcast_to(np.asarray(vec, dtype=np.float64)[:, None], template.shape)
    return pd.DataFrame(arr.copy(), index=template.index, columns=template.columns)


def _safe_div_arr(num: np.ndarray, denom: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(np.isfinite(denom) & (np.abs(denom) > eps), num / denom, np.nan)
    return out


def _shift_2d(arr: np.ndarray, periods: int = 1) -> np.ndarray:
    n_rows, n_cols = arr.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if periods <= 0:
        return arr.copy()
    if periods < n_rows:
        out[periods:] = arr[:-periods]
    return out


def _diff_2d(arr: np.ndarray, periods: int = 1) -> np.ndarray:
    return arr - _shift_2d(arr, periods)


def _pct_change_2d(arr: np.ndarray, periods: int = 1) -> np.ndarray:
    prev = _shift_2d(arr, periods)
    return _safe_div_arr(arr - prev, prev)


def _log_return_2d(arr: np.ndarray) -> np.ndarray:
    prev = _shift_2d(arr, 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.where((arr > 0.0) & (prev > 0.0), arr / prev, np.nan)
        return np.log(ratio)


def _macro_chunk_size(n_cols: int, window: int, bytes_budget: int = 32 * 1024 * 1024) -> int:
    """Row chunk size bounding 3D sliding_window_view intermediates to ~bytes_budget."""
    row_bytes = max(1, int(n_cols) * int(window) * 8)
    return max(1, bytes_budget // row_bytes)


def _rolling_mean_2d(
    arr: np.ndarray, window: int, min_periods: int | None = None
) -> np.ndarray:
    n_rows, n_cols = arr.shape
    min_p = window if min_periods is None else max(1, min_periods)
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows == 0 or window <= 0:
        return out
    if n_rows >= window:
        n_win = n_rows - window + 1
        step = _macro_chunk_size(n_cols, window)
        with np.errstate(invalid="ignore", divide="ignore"):
            for s0 in range(0, n_win, step):
                s1 = min(s0 + step, n_win)
                win = sliding_window_view(arr[s0 : s1 + window - 1], window, axis=0)
                valid = np.isfinite(win)
                cnt = np.sum(valid, axis=2)
                s = np.sum(np.where(valid, win, 0.0), axis=2)
                out[window - 1 + s0 : window - 1 + s1] = np.where(cnt >= min_p, s / cnt, np.nan)
    if min_p < window:
        for t in range(min(window - 1, n_rows)):
            sub = arr[: t + 1]
            valid = np.isfinite(sub)
            cnt = np.sum(valid, axis=0)
            s = np.sum(np.where(valid, sub, 0.0), axis=0)
            with np.errstate(invalid="ignore", divide="ignore"):
                out[t] = np.where(cnt >= min_p, s / cnt, np.nan)
    return out


def _rolling_sum_2d(
    arr: np.ndarray, window: int, min_periods: int | None = None
) -> np.ndarray:
    n_rows, n_cols = arr.shape
    min_p = window if min_periods is None else max(1, min_periods)
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows == 0 or window <= 0:
        return out
    if n_rows >= window:
        n_win = n_rows - window + 1
        step = _macro_chunk_size(n_cols, window)
        for s0 in range(0, n_win, step):
            s1 = min(s0 + step, n_win)
            win = sliding_window_view(arr[s0 : s1 + window - 1], window, axis=0)
            valid = np.isfinite(win)
            cnt = np.sum(valid, axis=2)
            s = np.sum(np.where(valid, win, 0.0), axis=2)
            out[window - 1 + s0 : window - 1 + s1] = np.where(cnt >= min_p, s, np.nan)
    if min_p < window:
        for t in range(min(window - 1, n_rows)):
            sub = arr[: t + 1]
            valid = np.isfinite(sub)
            cnt = np.sum(valid, axis=0)
            s = np.sum(np.where(valid, sub, 0.0), axis=0)
            out[t] = np.where(cnt >= min_p, s, np.nan)
    return out


def _rolling_var_2d(
    arr: np.ndarray, window: int, ddof: int = 1, min_periods: int | None = None
) -> np.ndarray:
    n_rows, n_cols = arr.shape
    min_p = window if min_periods is None else max(ddof + 1, min_periods)
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows == 0 or window <= ddof:
        return out
    if n_rows >= window:
        n_win = n_rows - window + 1
        step = _macro_chunk_size(n_cols, window)
        with np.errstate(invalid="ignore", divide="ignore"):
            for s0 in range(0, n_win, step):
                s1 = min(s0 + step, n_win)
                win = sliding_window_view(arr[s0 : s1 + window - 1], window, axis=0)
                valid = np.isfinite(win)
                cnt = np.sum(valid, axis=2)
                s = np.sum(np.where(valid, win, 0.0), axis=2)
                mu = s / cnt
                diff = np.where(valid, win - mu[:, :, None], 0.0)
                ss = np.sum(diff * diff, axis=2)
                out[window - 1 + s0 : window - 1 + s1] = np.where(
                    cnt >= min_p, ss / (cnt - ddof), np.nan
                )
    if min_p < window:
        for t in range(min(window - 1, n_rows)):
            sub = arr[: t + 1]
            valid = np.isfinite(sub)
            cnt = np.sum(valid, axis=0)
            s = np.sum(np.where(valid, sub, 0.0), axis=0)
            with np.errstate(invalid="ignore", divide="ignore"):
                mu = s / cnt
                diff = np.where(valid, sub - mu[None, :], 0.0)
                ss = np.sum(diff * diff, axis=0)
                out[t] = np.where(cnt >= min_p, ss / (cnt - ddof), np.nan)
    return out


def _rolling_std_2d(
    arr: np.ndarray, window: int, ddof: int = 1, min_periods: int | None = None
) -> np.ndarray:
    var = _rolling_var_2d(arr, window=window, ddof=ddof, min_periods=min_periods)
    return np.sqrt(np.maximum(var, 0.0))


def _rolling_max_2d(
    arr: np.ndarray, window: int, min_periods: int | None = None
) -> np.ndarray:
    n_rows, n_cols = arr.shape
    min_p = window if min_periods is None else max(1, min_periods)
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows == 0 or window <= 0:
        return out
    if n_rows >= window:
        n_win = n_rows - window + 1
        step = _macro_chunk_size(n_cols, window)
        for s0 in range(0, n_win, step):
            s1 = min(s0 + step, n_win)
            win = sliding_window_view(arr[s0 : s1 + window - 1], window, axis=0)
            valid = np.isfinite(win)
            cnt = np.sum(valid, axis=2)
            filled = np.where(valid, win, -np.inf)
            mx = np.max(filled, axis=2)
            out[window - 1 + s0 : window - 1 + s1] = np.where(cnt >= min_p, mx, np.nan)
    if min_p < window:
        for t in range(min(window - 1, n_rows)):
            sub = arr[: t + 1]
            valid = np.isfinite(sub)
            cnt = np.sum(valid, axis=0)
            filled = np.where(valid, sub, -np.inf)
            mx = np.max(filled, axis=0)
            out[t] = np.where(cnt >= min_p, mx, np.nan)
    return out


def _rolling_cov_var_beta_2d(
    y: np.ndarray,
    x: np.ndarray,
    window: int,
    min_periods: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal trailing pairwise Cov(y, x), Var(x), and Beta = Cov(y, x) / Var(x)."""
    n_rows, n_cols = y.shape
    min_p = window if min_periods is None else max(2, min_periods)
    cov_out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    var_out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    beta_out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows == 0 or window < 2:
        return cov_out, var_out, beta_out

    if n_rows >= window:
        n_win = n_rows - window + 1
        step = _macro_chunk_size(n_cols, window)
        with np.errstate(invalid="ignore", divide="ignore"):
            for s0 in range(0, n_win, step):
                s1 = min(s0 + step, n_win)
                wy = sliding_window_view(y[s0 : s1 + window - 1], window, axis=0)
                wx = sliding_window_view(x[s0 : s1 + window - 1], window, axis=0)
                valid = np.isfinite(wy) & np.isfinite(wx)
                cnt = np.sum(valid, axis=2)
                my = np.sum(np.where(valid, wy, 0.0), axis=2) / cnt
                mx = np.sum(np.where(valid, wx, 0.0), axis=2) / cnt
                dy = np.where(valid, wy - my[:, :, None], 0.0)
                dx = np.where(valid, wx - mx[:, :, None], 0.0)
                sxy = np.sum(dx * dy, axis=2)
                sxx = np.sum(dx * dx, axis=2)
                cov = np.where(cnt >= min_p, sxy / (cnt - 1.0), np.nan)
                varx = np.where(cnt >= min_p, sxx / (cnt - 1.0), np.nan)
                beta = np.where((cnt >= min_p) & (varx > 1e-18), cov / varx, np.nan)
                cov_out[window - 1 + s0 : window - 1 + s1] = cov
                var_out[window - 1 + s0 : window - 1 + s1] = varx
                beta_out[window - 1 + s0 : window - 1 + s1] = beta

    if min_p < window:
        for t in range(min(window - 1, n_rows)):
            sub_y = y[: t + 1]
            sub_x = x[: t + 1]
            valid = np.isfinite(sub_y) & np.isfinite(sub_x)
            cnt = np.sum(valid, axis=0)
            with np.errstate(invalid="ignore", divide="ignore"):
                my = np.sum(np.where(valid, sub_y, 0.0), axis=0) / cnt
                mx = np.sum(np.where(valid, sub_x, 0.0), axis=0) / cnt
                dy = np.where(valid, sub_y - my[None, :], 0.0)
                dx = np.where(valid, sub_x - mx[None, :], 0.0)
                sxy = np.sum(dx * dy, axis=0)
                sxx = np.sum(dx * dx, axis=0)
                cov = np.where(cnt >= min_p, sxy / (cnt - 1.0), np.nan)
                varx = np.where(cnt >= min_p, sxx / (cnt - 1.0), np.nan)
                beta = np.where((cnt >= min_p) & (varx > 1e-18), cov / varx, np.nan)
                cov_out[t] = cov
                var_out[t] = varx
                beta_out[t] = beta

    return cov_out, var_out, beta_out


def _rolling_corr_2d(
    x: np.ndarray, y: np.ndarray, window: int, min_periods: int | None = None
) -> np.ndarray:
    n_rows, n_cols = x.shape
    min_p = window if min_periods is None else max(2, min_periods)
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows == 0 or window < 2:
        return out
    if n_rows >= window:
        n_win = n_rows - window + 1
        step = _macro_chunk_size(n_cols, window)
        with np.errstate(invalid="ignore", divide="ignore"):
            for s0 in range(0, n_win, step):
                s1 = min(s0 + step, n_win)
                wx = sliding_window_view(x[s0 : s1 + window - 1], window, axis=0)
                wy = sliding_window_view(y[s0 : s1 + window - 1], window, axis=0)
                valid = np.isfinite(wx) & np.isfinite(wy)
                cnt = np.sum(valid, axis=2)
                mx = np.sum(np.where(valid, wx, 0.0), axis=2) / cnt
                my = np.sum(np.where(valid, wy, 0.0), axis=2) / cnt
                dx = np.where(valid, wx - mx[:, :, None], 0.0)
                dy = np.where(valid, wy - my[:, :, None], 0.0)
                sxx = np.sum(dx * dx, axis=2)
                syy = np.sum(dy * dy, axis=2)
                sxy = np.sum(dx * dy, axis=2)
                denom = np.sqrt(sxx * syy)
                corr = np.where((cnt >= min_p) & (denom > 1e-18), sxy / denom, np.nan)
                out[window - 1 + s0 : window - 1 + s1] = np.clip(corr, -1.0, 1.0)
    if min_p < window:
        for t in range(min(window - 1, n_rows)):
            sx = x[: t + 1]
            sy = y[: t + 1]
            valid = np.isfinite(sx) & np.isfinite(sy)
            cnt = np.sum(valid, axis=0)
            with np.errstate(invalid="ignore", divide="ignore"):
                mx = np.sum(np.where(valid, sx, 0.0), axis=0) / cnt
                my = np.sum(np.where(valid, sy, 0.0), axis=0) / cnt
                dx = np.where(valid, sx - mx[None, :], 0.0)
                dy = np.where(valid, sy - my[None, :], 0.0)
                sxx = np.sum(dx * dx, axis=0)
                syy = np.sum(dy * dy, axis=0)
                sxy = np.sum(dx * dy, axis=0)
                denom = np.sqrt(sxx * syy)
                corr = np.where((cnt >= min_p) & (denom > 1e-18), sxy / denom, np.nan)
                out[t] = np.clip(corr, -1.0, 1.0)
    return out


def _rolling_zscore_2d(
    arr: np.ndarray,
    window: int,
    min_periods: int | None = None,
    eps: float = 1e-12,
    clip_val: float | None = None,
) -> np.ndarray:
    mu = _rolling_mean_2d(arr, window=window, min_periods=min_periods)
    sd = _rolling_std_2d(arr, window=window, ddof=1, min_periods=min_periods)
    z = _safe_div_arr(arr - mu, sd, eps=eps)
    if clip_val is not None:
        z = np.clip(z, -clip_val, clip_val)
    return z


def _rolling_pct_rank_2d(
    arr: np.ndarray, window: int, min_periods: int | None = None
) -> np.ndarray:
    """Strictly causal trailing percentile rank of arr[t] within arr[t-window+1:t+1]."""
    n_rows, n_cols = arr.shape
    min_p = window if min_periods is None else max(1, min_periods)
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows == 0 or window <= 0:
        return out
    for t in range(n_rows):
        start = max(0, t - window + 1)
        sub = arr[start : t + 1]  # (L, N)
        cur = arr[t]  # (N,)
        valid_sub = np.isfinite(sub)
        cnt = np.sum(valid_sub, axis=0)
        valid_cur = np.isfinite(cur) & (cnt >= min_p)
        if not np.any(valid_cur):
            continue
        less = np.sum(valid_sub & (sub < cur[None, :]), axis=0)
        equal = np.sum(valid_sub & (sub == cur[None, :]), axis=0)
        avg_rank = less + 0.5 * (equal + 1.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[t] = np.where(valid_cur, avg_rank / cnt, np.nan)
    return out


def _causal_ema_2d(
    arr: np.ndarray, span: int, min_periods: int | None = None
) -> np.ndarray:
    """Strictly causal exponential moving average (adjust=False)."""
    n_rows, n_cols = arr.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows == 0 or span <= 0:
        return out
    alpha = 2.0 / (span + 1.0)
    min_p = 1 if min_periods is None else max(1, min_periods)
    state = np.full(n_cols, np.nan, dtype=np.float64)
    seen = np.zeros(n_cols, dtype=np.int64)
    for t in range(n_rows):
        row = arr[t]
        finite = np.isfinite(row)
        first = finite & np.isnan(state)
        cont = finite & ~np.isnan(state)
        state = np.where(first, row, state)
        state = np.where(cont, alpha * row + (1.0 - alpha) * state, state)
        seen = seen + finite.astype(np.int64)
        out[t] = np.where(seen >= min_p, state, np.nan)
    return out


def _rolling_ols_r2_2d(arr: np.ndarray, window: int) -> np.ndarray:
    """Strictly causal trailing linear regression R^2 against time index 0..window-1."""
    n_rows, n_cols = arr.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows < window or window < 3:
        return out
    min_valid = max(int(window * 0.6), 5)
    n_win = n_rows - window + 1
    step = _macro_chunk_size(n_cols, window)
    x = np.arange(window, dtype=np.float64)[None, None, :]
    with np.errstate(invalid="ignore", divide="ignore"):
        for s0 in range(0, n_win, step):
            s1 = min(s0 + step, n_win)
            win = sliding_window_view(arr[s0 : s1 + window - 1], window, axis=0)
            valid = np.isfinite(win)
            cnt = np.sum(valid, axis=2)
            mx = np.sum(np.where(valid, x, 0.0), axis=2) / cnt
            my = np.sum(np.where(valid, win, 0.0), axis=2) / cnt
            dx = np.where(valid, x - mx[:, :, None], 0.0)
            dy = np.where(valid, win - my[:, :, None], 0.0)
            sxx = np.sum(dx * dx, axis=2)
            syy = np.sum(dy * dy, axis=2)
            sxy = np.sum(dx * dy, axis=2)
            denom = sxx * syy
            r2 = np.where((cnt >= min_valid) & (denom > 1e-12), (sxy * sxy) / denom, np.nan)
            out[window - 1 + s0 : window - 1 + s1] = np.clip(r2, 0.0, 1.0)
    return out


def _cs_rank_2d(arr: np.ndarray) -> np.ndarray:
    """Per-date cross-sectional average rank (1-indexed), preserving NaNs."""
    df = pd.DataFrame(arr)
    return df.rank(axis=1, method="average", na_option="keep").to_numpy(dtype=np.float64)


def _ts_momentum_arr(price: np.ndarray, lookback: int) -> np.ndarray:
    """Moskowitz-Ooi-Pedersen (2012) vol-scaled TS momentum clipped to [-1, 1]."""
    ret = _pct_change_2d(price, 1)
    vol = _rolling_std_2d(ret, window=lookback, ddof=1) * np.sqrt(252.0)
    cum_ret = _rolling_sum_2d(ret, window=lookback)
    with np.errstate(invalid="ignore", divide="ignore"):
        sig = cum_ret / (vol + 1e-12)
    return np.clip(sig, -3.0, 3.0) / 3.0


def _daily_vol_arr(price: np.ndarray, window: int = 60) -> np.ndarray:
    ret = _pct_change_2d(price, 1)
    return _rolling_std_2d(ret, window=window, ddof=1) * np.sqrt(252.0)


def _bond_price_proxy(yield_10y: np.ndarray) -> np.ndarray:
    return _safe_div_arr(np.ones_like(yield_10y), yield_10y)


def _nanmean_stack(arrays: list[np.ndarray], min_valid: int = 1) -> np.ndarray:
    stacked = np.stack(arrays, axis=0)
    valid = np.isfinite(stacked)
    cnt = np.sum(valid, axis=0)
    s = np.sum(np.where(valid, stacked, 0.0), axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(cnt >= min_valid, s / cnt, np.nan)


# ---------------------------------------------------------------------------
# Group 1: Pure, Derived & Regime Macro Factors (macro.py + _data_loader.py)
# ---------------------------------------------------------------------------


def _make_passthrough(name: str) -> Callable[[pd.DataFrame], pd.DataFrame]:
    def _compute(value: pd.DataFrame) -> pd.DataFrame:
        return value.astype(np.float64, copy=True)

    _compute.__name__ = f"_compute_{name}"
    return _compute


def _compute_cpi_ppi_gap(cpi_yoy: pd.DataFrame, ppi_yoy: pd.DataFrame) -> pd.DataFrame:
    return _wrap(_as_arr(cpi_yoy) - _as_arr(ppi_yoy), cpi_yoy)


def _compute_m1_m2_gap(m1_yoy: pd.DataFrame, m2_yoy: pd.DataFrame) -> pd.DataFrame:
    return _wrap(_as_arr(m1_yoy) - _as_arr(m2_yoy), m1_yoy)


def _compute_yield_spread_10y_1y(
    yield_10y: pd.DataFrame, yield_1y: pd.DataFrame
) -> pd.DataFrame:
    return _wrap(_as_arr(yield_10y) - _as_arr(yield_1y), yield_10y)


def _compute_growth_regime(pmi: pd.DataFrame) -> pd.DataFrame:
    arr = _as_arr(pmi)
    ma3 = _rolling_mean_2d(arr, window=3)
    ma12 = _rolling_mean_2d(arr, window=12)
    valid = np.isfinite(arr) & np.isfinite(ma3) & np.isfinite(ma12)
    regime = np.where(valid, 1.0, np.nan)
    regime = np.where(valid & (arr > 50.0) & (ma3 > ma12), 2.0, regime)
    regime = np.where(valid & (arr < 50.0) & (ma3 < ma12), 0.0, regime)
    return _wrap(regime, pmi)


def _compute_inflation_regime(cpi_yoy: pd.DataFrame) -> pd.DataFrame:
    arr = _as_arr(cpi_yoy)
    valid = np.isfinite(arr)
    regime = np.where(valid, 1.0, np.nan)
    regime = np.where(valid & (arr > 3.0), 2.0, regime)
    regime = np.where(valid & (arr < 0.0), 0.0, regime)
    return _wrap(regime, cpi_yoy)


def _compute_liquidity_regime(
    m2_yoy: pd.DataFrame, shibor_overnight: pd.DataFrame
) -> pd.DataFrame:
    m2 = _as_arr(m2_yoy)
    sh = _as_arr(shibor_overnight)
    valid = np.isfinite(m2) & np.isfinite(sh)
    regime = np.where(valid, 1.0, np.nan)
    regime = np.where(valid & (m2 >= 10.0) & (sh <= 1.5), 2.0, regime)
    regime = np.where(valid & ((m2 < 8.0) | (sh > 2.5)), 0.0, regime)
    return _wrap(regime, m2_yoy)


def _compute_cycle_phase(pmi: pd.DataFrame, cpi_yoy: pd.DataFrame) -> pd.DataFrame:
    p = _as_arr(pmi)
    c = _as_arr(cpi_yoy)
    ma3 = _rolling_mean_2d(p, window=3)
    ma12 = _rolling_mean_2d(p, window=12)
    valid = np.isfinite(p) & np.isfinite(ma3) & np.isfinite(ma12) & np.isfinite(c)
    growth_up = (p > 50.0) & (ma3 > ma12)
    infl_over = c > 3.0
    phase = np.where(valid, 0.0, np.nan)
    phase = np.where(valid & growth_up & ~infl_over, 1.0, phase)
    phase = np.where(valid & growth_up & infl_over, 2.0, phase)
    phase = np.where(valid & ~growth_up & infl_over, 3.0, phase)
    return _wrap(phase, pmi)


def _compute_macro_stress_index(
    yield_10y: pd.DataFrame,
    yield_1y: pd.DataFrame,
    shibor_overnight: pd.DataFrame,
) -> pd.DataFrame:
    y10 = _as_arr(yield_10y)
    y1 = _as_arr(yield_1y)
    sh = _as_arr(shibor_overnight)
    valid = np.isfinite(y10) & np.isfinite(y1) & np.isfinite(sh)
    spread = y10 - y1
    spread_stress = np.clip(-spread / 1.0, 0.0, 1.0)
    shibor_stress = np.clip((sh - 1.0) / 2.0, 0.0, 1.0)
    stress = np.where(valid, np.floor((0.5 * spread_stress + 0.5 * shibor_stress) * 100.0), np.nan)
    return _wrap(stress, yield_10y)


def _compute_shibor_beta(
    close: pd.DataFrame, shibor_overnight: pd.DataFrame
) -> pd.DataFrame:
    ret = _pct_change_2d(_as_arr(close), 1)
    d_sh = _diff_2d(_as_arr(shibor_overnight), 1)
    _, _, beta = _rolling_cov_var_beta_2d(ret, d_sh, window=60)
    return _wrap(beta, close)


# ---------------------------------------------------------------------------
# Group 2: Macro Sensitivity Betas (macro_beta.py)
# ---------------------------------------------------------------------------


def _compute_rate_beta(close: pd.DataFrame, yield_10y: pd.DataFrame) -> pd.DataFrame:
    ret = _pct_change_2d(_as_arr(close), 1)
    d_y = _diff_2d(_as_arr(yield_10y), 1)
    _, _, beta = _rolling_cov_var_beta_2d(ret, d_y, window=60)
    return _wrap(beta, close)


def _compute_gold_beta(
    close: pd.DataFrame, gold_change_pct: pd.DataFrame
) -> pd.DataFrame:
    ret = _pct_change_2d(_as_arr(close), 1)
    g = _as_arr(gold_change_pct)
    _, _, beta = _rolling_cov_var_beta_2d(ret, g, window=60)
    return _wrap(beta, close)


def _compute_oil_beta(
    close: pd.DataFrame, crude_oil_change_pct: pd.DataFrame
) -> pd.DataFrame:
    ret = _pct_change_2d(_as_arr(close), 1)
    o = _as_arr(crude_oil_change_pct)
    _, _, beta = _rolling_cov_var_beta_2d(ret, o, window=60)
    return _wrap(beta, close)


def _compute_fx_beta(close: pd.DataFrame, usd_cny: pd.DataFrame) -> pd.DataFrame:
    ret = _pct_change_2d(_as_arr(close), 1)
    d_fx = _diff_2d(_as_arr(usd_cny), 1)
    _, _, beta = _rolling_cov_var_beta_2d(ret, d_fx, window=60)
    return _wrap(beta, close)


def _compute_liquidity_beta(
    close: pd.DataFrame, shibor_overnight: pd.DataFrame
) -> pd.DataFrame:
    ret = _pct_change_2d(_as_arr(close), 1)
    d_sh = _diff_2d(_as_arr(shibor_overnight), 1)
    _, _, beta = _rolling_cov_var_beta_2d(ret, d_sh, window=60)
    return _wrap(beta, close)


# ---------------------------------------------------------------------------
# Group 3: Defense Macro Betas & Composite (defense_macro.py)
# ---------------------------------------------------------------------------


def _make_defense_macro_beta(window: int) -> Callable[[pd.DataFrame, pd.DataFrame], pd.DataFrame]:
    def _compute(close: pd.DataFrame, macro_series: pd.DataFrame) -> pd.DataFrame:
        ret = _pct_change_2d(_as_arr(close), 1)
        d_m = _diff_2d(_as_arr(macro_series), 1)
        _, _, beta = _rolling_cov_var_beta_2d(ret, d_m, window=window, min_periods=30)
        return _wrap(beta, close)

    _compute.__name__ = f"_compute_defense_macro_beta_{window}"
    return _compute


def _compute_macro_defensive_composite(
    close: pd.DataFrame, yield_10y: pd.DataFrame
) -> pd.DataFrame:
    ret = _pct_change_2d(_as_arr(close), 1)
    d_y = _diff_2d(_as_arr(yield_10y), 1)
    _, _, b60 = _rolling_cov_var_beta_2d(ret, d_y, window=60, min_periods=30)
    _, _, b120 = _rolling_cov_var_beta_2d(ret, d_y, window=120, min_periods=30)
    comp = _nanmean_stack([-b60, -b120], min_valid=1)
    return _wrap(comp, close)


# ---------------------------------------------------------------------------
# Group 4: Cross-Asset Time-Series Momentum (cross_asset_momentum.py)
# ---------------------------------------------------------------------------


def _compute_gold_ts_momentum(gold_price: pd.DataFrame) -> pd.DataFrame:
    return _wrap(_ts_momentum_arr(_as_arr(gold_price), 252), gold_price)


def _compute_oil_ts_momentum(oil_price: pd.DataFrame) -> pd.DataFrame:
    return _wrap(_ts_momentum_arr(_as_arr(oil_price), 252), oil_price)


def _compute_bond_price_momentum(yield_10y: pd.DataFrame) -> pd.DataFrame:
    bp = _bond_price_proxy(_as_arr(yield_10y))
    return _wrap(_ts_momentum_arr(bp, 252), yield_10y)


def _compute_fx_ts_momentum(usd_cny: pd.DataFrame) -> pd.DataFrame:
    return _wrap(_ts_momentum_arr(_as_arr(usd_cny), 252), usd_cny)


def _compute_shibor_ts_momentum(shibor_1w: pd.DataFrame) -> pd.DataFrame:
    return _wrap(_ts_momentum_arr(_as_arr(shibor_1w), 126), shibor_1w)


def _cross_asset_momentum_arr(
    gold_price: np.ndarray,
    oil_price: np.ndarray,
    yield_10y: np.ndarray,
    usd_cny: np.ndarray,
    shibor_1w: np.ndarray,
) -> np.ndarray:
    sigs = [
        _ts_momentum_arr(gold_price, 252),
        _ts_momentum_arr(oil_price, 252),
        _ts_momentum_arr(_bond_price_proxy(yield_10y), 252),
        _ts_momentum_arr(usd_cny, 252),
        _ts_momentum_arr(shibor_1w, 126),
    ]
    return _nanmean_stack(sigs, min_valid=3)


def _compute_cross_asset_momentum(
    gold_price: pd.DataFrame,
    oil_price: pd.DataFrame,
    yield_10y: pd.DataFrame,
    usd_cny: pd.DataFrame,
    shibor_1w: pd.DataFrame,
) -> pd.DataFrame:
    arr = _cross_asset_momentum_arr(
        _as_arr(gold_price),
        _as_arr(oil_price),
        _as_arr(yield_10y),
        _as_arr(usd_cny),
        _as_arr(shibor_1w),
    )
    return _wrap(arr, gold_price)


# ---------------------------------------------------------------------------
# Group 5: Cross-Asset Volatility & Safe Haven (cross_asset_volatility.py)
# ---------------------------------------------------------------------------


def _compute_gold_vol(gold_price: pd.DataFrame) -> pd.DataFrame:
    return _wrap(_daily_vol_arr(_as_arr(gold_price), 60), gold_price)


def _compute_oil_vol(oil_price: pd.DataFrame) -> pd.DataFrame:
    return _wrap(_daily_vol_arr(_as_arr(oil_price), 60), oil_price)


def _compute_bond_vol(yield_10y: pd.DataFrame) -> pd.DataFrame:
    return _wrap(_daily_vol_arr(_as_arr(yield_10y), 60), yield_10y)


def _compute_fx_vol(usd_cny: pd.DataFrame) -> pd.DataFrame:
    return _wrap(_daily_vol_arr(_as_arr(usd_cny), 60), usd_cny)


def _cross_asset_vol_arr(
    gold_price: np.ndarray,
    oil_price: np.ndarray,
    yield_10y: np.ndarray,
    usd_cny: np.ndarray,
) -> np.ndarray:
    vols = [
        _rolling_zscore_2d(_daily_vol_arr(gold_price, 60), window=252, min_periods=20),
        _rolling_zscore_2d(_daily_vol_arr(oil_price, 60), window=252, min_periods=20),
        _rolling_zscore_2d(_daily_vol_arr(yield_10y, 60), window=252, min_periods=20),
        _rolling_zscore_2d(_daily_vol_arr(usd_cny, 60), window=252, min_periods=20),
    ]
    return _nanmean_stack(vols, min_valid=2)


def _compute_cross_asset_vol(
    gold_price: pd.DataFrame,
    oil_price: pd.DataFrame,
    yield_10y: pd.DataFrame,
    usd_cny: pd.DataFrame,
) -> pd.DataFrame:
    arr = _cross_asset_vol_arr(
        _as_arr(gold_price),
        _as_arr(oil_price),
        _as_arr(yield_10y),
        _as_arr(usd_cny),
    )
    return _wrap(arr, gold_price)


def _safe_haven_flow_arr(
    gold_price: np.ndarray,
    yield_10y: np.ndarray,
    usd_cny: np.ndarray,
) -> np.ndarray:
    g = _ts_momentum_arr(gold_price, 252)
    b = _ts_momentum_arr(_bond_price_proxy(yield_10y), 252)
    fx = _ts_momentum_arr(usd_cny, 252)
    return 0.4 * g + 0.4 * b - 0.2 * fx


def _compute_safe_haven_flow(
    gold_price: pd.DataFrame,
    yield_10y: pd.DataFrame,
    usd_cny: pd.DataFrame,
) -> pd.DataFrame:
    return _wrap(
        _safe_haven_flow_arr(_as_arr(gold_price), _as_arr(yield_10y), _as_arr(usd_cny)),
        gold_price,
    )


def _compute_cross_asset_correlation(
    equity_close: pd.DataFrame,
    yield_10y: pd.DataFrame,
    gold_price: pd.DataFrame,
) -> pd.DataFrame:
    eq_ret = _pct_change_2d(_as_arr(equity_close), 1)
    bond_ret = _pct_change_2d(_bond_price_proxy(_as_arr(yield_10y)), 1)
    gold_ret = _pct_change_2d(_as_arr(gold_price), 1)
    eq_bond = _rolling_corr_2d(eq_ret, bond_ret, window=60)
    eq_gold = _rolling_corr_2d(eq_ret, gold_ret, window=60)
    return _wrap(-0.5 * (eq_bond + eq_gold), equity_close)


# ---------------------------------------------------------------------------
# Group 6: Independent Alpha & Statistical Arbitrage + Northbound
# ---------------------------------------------------------------------------


def _ah_premium_spread_arr(ah_premium: np.ndarray) -> np.ndarray:
    return _rolling_zscore_2d(ah_premium, window=252, min_periods=20, clip_val=3.0)


def _compute_ah_premium_spread(ah_premium: pd.DataFrame) -> pd.DataFrame:
    return _wrap(_ah_premium_spread_arr(_as_arr(ah_premium)), ah_premium)


def _bond_stock_ratio_arr(yield_10y: np.ndarray, index_pe: np.ndarray) -> np.ndarray:
    eps = _safe_div_arr(np.ones_like(index_pe), index_pe / 100.0)
    ratio = _safe_div_arr(eps, yield_10y / 100.0)
    return _rolling_zscore_2d(ratio, window=252, min_periods=20, clip_val=3.0)


def _compute_bond_stock_ratio(
    yield_10y: pd.DataFrame, index_pe: pd.DataFrame
) -> pd.DataFrame:
    return _wrap(_bond_stock_ratio_arr(_as_arr(yield_10y), _as_arr(index_pe)), yield_10y)


def _compute_cross_asset_reversal(
    gold_price: pd.DataFrame,
    oil_price: pd.DataFrame,
    yield_10y: pd.DataFrame,
    usd_cny: pd.DataFrame,
    shibor_1w: pd.DataFrame,
) -> pd.DataFrame:
    cam = _cross_asset_momentum_arr(
        _as_arr(gold_price),
        _as_arr(oil_price),
        _as_arr(yield_10y),
        _as_arr(usd_cny),
        _as_arr(shibor_1w),
    )
    return _wrap(-(cam - _shift_2d(cam, 5)), gold_price)


def _compute_independent_alpha_corr(
    equity_close: pd.DataFrame,
    gold_price: pd.DataFrame,
    oil_price: pd.DataFrame,
    yield_10y: pd.DataFrame,
    usd_cny: pd.DataFrame,
    shibor_1w: pd.DataFrame,
    ah_premium: pd.DataFrame,
    index_pe: pd.DataFrame,
) -> pd.DataFrame:
    eq_ret = _pct_change_2d(_as_arr(equity_close), 1)
    g = _as_arr(gold_price)
    o = _as_arr(oil_price)
    y = _as_arr(yield_10y)
    fx = _as_arr(usd_cny)
    sh = _as_arr(shibor_1w)
    ah = _as_arr(ah_premium)
    pe = _as_arr(index_pe)

    sub_signals = [
        _cross_asset_momentum_arr(g, o, y, fx, sh),
        _ts_momentum_arr(g, 252),
        _ts_momentum_arr(o, 252),
        _ts_momentum_arr(_bond_price_proxy(y), 252),
        _ts_momentum_arr(fx, 252),
        _cross_asset_vol_arr(g, o, y, fx),
        _safe_haven_flow_arr(g, y, fx),
        _ah_premium_spread_arr(ah),
        _bond_stock_ratio_arr(y, pe),
    ]
    abs_corrs = [
        np.abs(_rolling_corr_2d(eq_ret, _diff_2d(sig, 1), window=60, min_periods=20))
        for sig in sub_signals
    ]
    return _wrap(_nanmean_stack(abs_corrs, min_valid=1), equity_close)


def _compute_independent_alpha_score(
    gold_price: pd.DataFrame,
    oil_price: pd.DataFrame,
    yield_10y: pd.DataFrame,
    usd_cny: pd.DataFrame,
    shibor_1w: pd.DataFrame,
    ah_premium: pd.DataFrame,
    index_pe: pd.DataFrame,
) -> pd.DataFrame:
    g = _as_arr(gold_price)
    o = _as_arr(oil_price)
    y = _as_arr(yield_10y)
    fx = _as_arr(usd_cny)
    sh = _as_arr(shibor_1w)
    ah = _as_arr(ah_premium)
    pe = _as_arr(index_pe)

    cam = _cross_asset_momentum_arr(g, o, y, fx, sh)
    comps = [
        cam,
        _safe_haven_flow_arr(g, y, fx),
        _ah_premium_spread_arr(ah),
        _bond_stock_ratio_arr(y, pe),
        -(cam - _shift_2d(cam, 5)),
    ]
    z_comps = [
        _rolling_zscore_2d(c, window=252, min_periods=20) for c in comps
    ]
    return _wrap(_nanmean_stack(z_comps, min_valid=3), gold_price)


def _compute_north_net_inflow(hold_shares: pd.DataFrame) -> pd.DataFrame:
    return _wrap(_diff_2d(_as_arr(hold_shares), 1), hold_shares)


# ---------------------------------------------------------------------------
# Group 7: Convertible Bond Factors (cb_factors.py)
# ---------------------------------------------------------------------------


def _compute_cb_premium(conversion_premium: pd.DataFrame) -> pd.DataFrame:
    return _wrap(-_as_arr(conversion_premium), conversion_premium)


def _compute_cb_double_low(
    close: pd.DataFrame, conversion_premium: pd.DataFrame
) -> pd.DataFrame:
    c = _as_arr(close)
    p = _as_arr(conversion_premium)
    price_rank = _cs_rank_2d(c)
    prem_rank = _cs_rank_2d(p)
    return _wrap(-(0.6 * price_rank + 0.4 * prem_rank), close)


def _compute_cb_ytm(bond_ytm: pd.DataFrame) -> pd.DataFrame:
    return bond_ytm.astype(np.float64, copy=True)


def _compute_cb_delta(
    conversion_value: pd.DataFrame, bond_value: pd.DataFrame
) -> pd.DataFrame:
    cv = _as_arr(conversion_value)
    bv = _as_arr(bond_value)
    bv_safe = np.where(np.abs(bv) > 1e-12, bv, np.nan)
    return _wrap(_safe_div_arr(cv, cv + bv_safe), conversion_value)


def _compute_cb_premium_reversal(conversion_premium: pd.DataFrame) -> pd.DataFrame:
    rev = -_diff_2d(_as_arr(conversion_premium), 20)
    return _wrap(_cs_rank_2d(rev), conversion_premium)


def _compute_cb_underlying_momentum(underlying_close: pd.DataFrame) -> pd.DataFrame:
    mom = _diff_2d(_as_arr(underlying_close), 60)
    return _wrap(_cs_rank_2d(mom), underlying_close)


def _compute_cb_implied_vol_skew(
    conversion_value: pd.DataFrame,
    bond_value: pd.DataFrame,
    conversion_premium: pd.DataFrame,
) -> pd.DataFrame:
    cv = _as_arr(conversion_value)
    bv = _as_arr(bond_value)
    prem = _as_arr(conversion_premium)
    moneyness = _safe_div_arr(cv, bv)
    iv = np.abs(prem)
    n_rows, n_cols = cv.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    for t in range(n_rows):
        m_row = moneyness[t]
        iv_row = iv[t]
        valid = np.isfinite(m_row) & np.isfinite(iv_row)
        atm = valid & (m_row > 0.95) & (m_row < 1.05)
        itm = valid & (m_row >= 1.05)
        otm = valid & (m_row <= 0.95)
        if not (np.any(atm) and np.any(itm) and np.any(otm)):
            continue
        atm_iv = float(np.median(iv_row[atm]))
        itm_iv = float(np.median(iv_row[itm]))
        otm_iv = float(np.median(iv_row[otm]))
        avg_wing = 0.5 * (itm_iv + otm_iv)
        if abs(avg_wing) <= 1e-12:
            continue
        skew = atm_iv / avg_wing - 1.0
        out[t] = np.where(atm, skew, -skew)
    return _wrap(out, conversion_value)


def _compute_cb_size_anomaly(balance: pd.DataFrame) -> pd.DataFrame:
    return _wrap(_cs_rank_2d(-_as_arr(balance)), balance)


def _compute_cb_dist_to_conv(
    underlying_close: pd.DataFrame, convert_price: pd.DataFrame
) -> pd.DataFrame:
    dist = _safe_div_arr(_as_arr(underlying_close), _as_arr(convert_price)) - 1.0
    return _wrap(_cs_rank_2d(dist), underlying_close)


# ---------------------------------------------------------------------------
# Group 8: CTA Futures Factors (cta_factors.py)
# ---------------------------------------------------------------------------


def _compute_cta_roll_proxy(close: pd.DataFrame, settle: pd.DataFrame) -> pd.DataFrame:
    c = _as_arr(close)
    s = _as_arr(settle)
    return _wrap(_safe_div_arr(s - c, s), close)


def _compute_cta_oi_signal(open_interest: pd.DataFrame) -> pd.DataFrame:
    return _wrap(_pct_change_2d(_as_arr(open_interest), 20), open_interest)


def _compute_cta_basis_z(close: pd.DataFrame, settle: pd.DataFrame) -> pd.DataFrame:
    basis = _safe_div_arr(_as_arr(close), _as_arr(settle)) - 1.0
    z = _rolling_zscore_2d(basis, window=60, min_periods=20)
    return _wrap(z, close)


# ---------------------------------------------------------------------------
# Group 9: ETF Timing Factors (etf_timing/_registers.py)
# ---------------------------------------------------------------------------


def _compute_etf_donchian_breakout(close: pd.DataFrame) -> pd.DataFrame:
    c = _as_arr(close)
    prev_high = _rolling_max_2d(_shift_2d(c, 1), window=20)
    out = np.where(np.isfinite(c) & np.isfinite(prev_high) & (c > prev_high), 1.0, 0.0)
    return _wrap(out, close)


def _compute_etf_adx_trend(
    high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame
) -> pd.DataFrame:
    h = _as_arr(high)
    lo = _as_arr(low)
    c = _as_arr(close)
    prev_c = _shift_2d(c, 1)
    tr = np.fmax(np.fmax(np.abs(h - lo), np.abs(h - prev_c)), np.abs(lo - prev_c))
    up = _diff_2d(h, 1)
    dn = -_diff_2d(lo, 1)
    plus_dm = np.where(np.isfinite(up) & np.isfinite(dn) & (up > dn) & (up > 0.0), up, 0.0)
    minus_dm = np.where(np.isfinite(up) & np.isfinite(dn) & (dn > up) & (dn > 0.0), dn, 0.0)
    atr = _rolling_mean_2d(tr, window=14)
    plus_di = 100.0 * _safe_div_arr(_rolling_mean_2d(plus_dm, window=14), atr)
    minus_di = 100.0 * _safe_div_arr(_rolling_mean_2d(minus_dm, window=14), atr)
    dx = 100.0 * _safe_div_arr(np.abs(plus_di - minus_di), plus_di + minus_di)
    adx = _rolling_mean_2d(dx, window=14)
    out = np.where(
        np.isfinite(adx) & np.isfinite(plus_di) & np.isfinite(minus_di)
        & (adx > 25.0) & (plus_di > minus_di),
        1.0,
        0.0,
    )
    return _wrap(out, close)


def _compute_etf_ma_alignment(close: pd.DataFrame) -> pd.DataFrame:
    c = _as_arr(close)
    ma20 = _rolling_mean_2d(c, window=20, min_periods=12)
    ma60 = _rolling_mean_2d(c, window=60, min_periods=36)
    ma120 = _rolling_mean_2d(c, window=120, min_periods=72)
    cond = (
        np.isfinite(c)
        & np.isfinite(ma20)
        & np.isfinite(ma60)
        & np.isfinite(ma120)
        & (c >= ma20)
        & (ma20 >= ma60)
        & (ma60 >= ma120)
    )
    return _wrap(np.where(cond, 1.0, 0.0), close)


def _compute_etf_macd_cross_signal(close: pd.DataFrame) -> pd.DataFrame:
    c = _as_arr(close)
    ema_fast = _causal_ema_2d(c, span=12, min_periods=12)
    ema_slow = _causal_ema_2d(c, span=26, min_periods=26)
    macd_line = ema_fast - ema_slow
    sig_line = _causal_ema_2d(macd_line, span=9, min_periods=9)
    hist = macd_line - sig_line
    prev_hist = _shift_2d(hist, 1)
    out = np.zeros_like(c)
    valid = np.isfinite(hist) & np.isfinite(prev_hist)
    out = np.where(valid & (hist > 0.0) & (prev_hist <= 0.0), 1.0, out)
    out = np.where(valid & (hist < 0.0) & (prev_hist >= 0.0), -1.0, out)
    return _wrap(out, close)


def _compute_etf_trend_r2_60d(close: pd.DataFrame) -> pd.DataFrame:
    r2 = _rolling_ols_r2_2d(_as_arr(close), window=60)
    return _wrap(np.where(np.isfinite(r2), r2, 0.0), close)


def _compute_etf_realized_vol_pct_60d(close: pd.DataFrame) -> pd.DataFrame:
    log_ret = _log_return_2d(_as_arr(close))
    vol = _rolling_std_2d(log_ret, window=60, ddof=1, min_periods=36) * np.sqrt(252.0)
    pct = _rolling_pct_rank_2d(vol, window=756, min_periods=226)
    return _wrap(np.where(np.isfinite(pct), pct, 0.5), close)


def _compute_etf_vol_target_weight(close: pd.DataFrame) -> pd.DataFrame:
    log_ret = _log_return_2d(_as_arr(close))
    vol = _rolling_std_2d(log_ret, window=20, ddof=1, min_periods=12) * np.sqrt(252.0)
    w = np.clip(_safe_div_arr(np.full_like(vol, 0.15), vol), 0.0, 1.0)
    return _wrap(np.where(np.isfinite(w), w, 0.0), close)


def _compute_etf_industry_breadth_chg_pct(
    industry_change_pct: pd.DataFrame,
) -> pd.DataFrame:
    arr = _as_arr(industry_change_pct)
    valid = np.isfinite(arr)
    above = np.sum(valid & (arr > 0.0), axis=1).astype(np.float64)
    total = np.sum(valid, axis=1).astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.where(total > 0.0, above / total, 0.5)
    return _broadcast_1d(ratio, industry_change_pct)


def _compute_etf_north_money_signal_z(north_net_inflow: pd.DataFrame) -> pd.DataFrame:
    cum = _rolling_sum_2d(_as_arr(north_net_inflow), window=10, min_periods=1)
    z = _rolling_zscore_2d(cum, window=252, min_periods=75)
    return _wrap(np.where(np.isfinite(z), z, 0.0), north_net_inflow)


def _compute_etf_super_large_inflow_z(
    super_large_inflow: pd.DataFrame,
) -> pd.DataFrame:
    ma = _rolling_mean_2d(_as_arr(super_large_inflow), window=20, min_periods=1)
    z = _rolling_zscore_2d(ma, window=252, min_periods=75)
    return _wrap(np.where(np.isfinite(z), z, 0.0), super_large_inflow)


def _compute_etf_margin_balance_chg_5d(margin_balance: pd.DataFrame) -> pd.DataFrame:
    pct = _pct_change_2d(_as_arr(margin_balance), 5)
    z = _rolling_zscore_2d(pct, window=60, min_periods=18)
    return _wrap(np.where(np.isfinite(z), z, 0.0), margin_balance)


def _compute_etf_large_small_rotation(
    hs300_close: pd.DataFrame, csi1000_close: pd.DataFrame
) -> pd.DataFrame:
    ratio = _safe_div_arr(_as_arr(hs300_close), _as_arr(csi1000_close))
    z = _rolling_zscore_2d(ratio, window=60, min_periods=18)
    return _wrap(np.where(np.isfinite(z), z, 0.0), hs300_close)


def _compute_etf_ind_mom_12m1m(industry_close: pd.DataFrame) -> pd.DataFrame:
    c = _as_arr(industry_close)
    long_ret = _safe_div_arr(c, _shift_2d(c, 252)) - 1.0
    short_ret = _safe_div_arr(c, _shift_2d(c, 231)) - 1.0
    diff = long_ret - short_ret
    valid = np.isfinite(diff)
    cnt = np.sum(valid, axis=1)
    s = np.sum(np.where(valid, diff, 0.0), axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        vec = np.where(cnt > 0, s / cnt, 0.0)
    return _broadcast_1d(vec, industry_close)


def _compute_etf_ind_mansfield_rs_240d(industry_close: pd.DataFrame) -> pd.DataFrame:
    c = _as_arr(industry_close)
    ret = _safe_div_arr(c, _shift_2d(c, 240)) - 1.0
    valid = np.isfinite(ret)
    cnt = np.sum(valid, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        avg = np.where(cnt > 0, np.sum(np.where(valid, ret, 0.0), axis=1) / cnt, np.nan)
        rs = ret - avg[:, None]
        rs_valid = np.isfinite(rs)
        rs_cnt = np.sum(rs_valid, axis=1)
        rs_mean = np.where(
            rs_cnt > 0, np.sum(np.where(rs_valid, rs, 0.0), axis=1) / rs_cnt, np.nan
        )
        rs_diff = np.where(rs_valid, rs - rs_mean[:, None], 0.0)
        rs_std = np.where(
            rs_cnt > 1,
            np.sqrt(np.sum(rs_diff * rs_diff, axis=1) / (rs_cnt - 1.0)),
            np.nan,
        )
        z = np.where(
            (rs_std[:, None] > 1e-12) & rs_valid,
            (rs - rs_mean[:, None]) / rs_std[:, None],
            np.nan,
        )
        z_valid = np.isfinite(z)
        z_cnt = np.sum(z_valid, axis=1)
        vec = np.where(z_cnt > 0, np.sum(np.where(z_valid, z, 0.0), axis=1) / z_cnt, 0.0)
    return _broadcast_1d(vec, industry_close)


def _compute_etf_ind_crowding_5_60(industry_amount: pd.DataFrame) -> pd.DataFrame:
    amt = _as_arr(industry_amount)
    short_avg = _rolling_mean_2d(amt, window=5, min_periods=1)
    long_avg = _rolling_mean_2d(amt, window=60, min_periods=60)
    ratio = _safe_div_arr(short_avg, long_avg) - 1.0
    valid = np.isfinite(ratio)
    cnt = np.sum(valid, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        vec = np.where(cnt > 0, np.sum(np.where(valid, ratio, 0.0), axis=1) / cnt, 0.0)
    return _broadcast_1d(vec, industry_amount)


def _compute_etf_dt_activity_5_60(dt_count: pd.DataFrame) -> pd.DataFrame:
    arr = _as_arr(dt_count)
    short_ma = _rolling_mean_2d(arr, window=5, min_periods=1)
    long_ma = _rolling_mean_2d(arr, window=60, min_periods=60)
    ratio = _safe_div_arr(short_ma, long_ma) - 1.0
    return _wrap(np.where(np.isfinite(ratio), ratio, 0.0), dt_count)


def _compute_etf_limit_up_ratio_5d_ma(
    limit_up_count: pd.DataFrame, limit_down_count: pd.DataFrame
) -> pd.DataFrame:
    up = _as_arr(limit_up_count)
    dn = np.where(np.isfinite(_as_arr(limit_down_count)), _as_arr(limit_down_count), 0.0)
    ratio = _safe_div_arr(up, up + dn)
    ma = _rolling_mean_2d(ratio, window=5, min_periods=1)
    return _wrap(np.where(np.isfinite(ma), ma, 0.5), limit_up_count)


def _compute_etf_index_pe_percentile(pe_ratio: pd.DataFrame) -> pd.DataFrame:
    pe = _as_arr(pe_ratio)
    pos = np.where(np.isfinite(pe) & (pe > 0.0), pe, np.nan)
    with np.errstate(all="ignore"):
        med = np.nanmedian(pos, axis=1)
    med_2d = np.broadcast_to(med[:, None], pe.shape).copy()
    pct = _rolling_pct_rank_2d(med_2d, window=756, min_periods=226)
    return _wrap(np.where(np.isfinite(pct), pct, 0.5), pe_ratio)


def _compute_etf_eyby(
    pe_ratio: pd.DataFrame, yield_10y: pd.DataFrame
) -> pd.DataFrame:
    pe = _as_arr(pe_ratio)
    pos = np.where(np.isfinite(pe) & (pe > 0.0), pe, np.nan)
    with np.errstate(all="ignore"):
        med = np.nanmedian(pos, axis=1)
    med_2d = np.broadcast_to(med[:, None], pe.shape).copy()
    ey = _safe_div_arr(np.ones_like(med_2d), med_2d)
    by = _as_arr(yield_10y) / 100.0
    eyby = ey - by
    pct = _rolling_pct_rank_2d(eyby, window=756, min_periods=226)
    return _wrap(np.where(np.isfinite(pct), pct, 0.5), pe_ratio)


def _compute_etf_div_yield_premium(
    dividend_yield: pd.DataFrame, yield_10y: pd.DataFrame
) -> pd.DataFrame:
    prem = (_as_arr(dividend_yield) / 100.0) - (_as_arr(yield_10y) / 100.0)
    pct = _rolling_pct_rank_2d(prem, window=756, min_periods=226)
    return _wrap(np.where(np.isfinite(pct), pct, 0.5), dividend_yield)


def _compute_etf_usd_index_trend_z(usd_cny: pd.DataFrame) -> pd.DataFrame:
    pct = _pct_change_2d(_as_arr(usd_cny), 60)
    z = _rolling_zscore_2d(pct, window=252, min_periods=60)
    return _wrap(np.where(np.isfinite(z), -z, 0.0), usd_cny)


def _compute_etf_ah_premium_z_60d(ah_premium: pd.DataFrame) -> pd.DataFrame:
    z = _rolling_zscore_2d(_as_arr(ah_premium), window=60, min_periods=18)
    return _wrap(np.where(np.isfinite(z), -z, 0.0), ah_premium)


def _compute_etf_dispersion_20d(close: pd.DataFrame) -> pd.DataFrame:
    c = _as_arr(close)
    ret = _safe_div_arr(c, _shift_2d(c, 20)) - 1.0
    valid = np.isfinite(ret)
    cnt = np.sum(valid, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mu = np.where(cnt > 0, np.sum(np.where(valid, ret, 0.0), axis=1) / cnt, np.nan)
        diff = np.where(valid, ret - mu[:, None], 0.0)
        sd = np.where(cnt > 1, np.sqrt(np.sum(diff * diff, axis=1) / (cnt - 1.0)), np.nan)
        disp = np.where(np.isfinite(sd) & (np.abs(mu) > 1e-12), sd / np.abs(mu), 0.0)
    return _broadcast_1d(disp, close)


# ---------------------------------------------------------------------------
# Spec Registry Tuple (96 canonical FactorSpecs)
# ---------------------------------------------------------------------------


_PURE_MACRO_SPECS: tuple[FactorSpec, ...] = (
    FactorSpec(
        name="shibor_overnight",
        compute=_make_passthrough("shibor_overnight"),
        inputs={"value": "macro.shibor_overnight"},
        lookback=0,
        category="risk",
        aliases=("shibor隔夜", "隔夜shibor"),
        description="Shibor overnight interbank rate (PIT macro series)",
    ),
    FactorSpec(
        name="shibor_1w",
        compute=_make_passthrough("shibor_1w"),
        inputs={"value": "macro.shibor_1w"},
        lookback=0,
        category="risk",
        aliases=("shibor1周", "一周shibor"),
        description="Shibor 1-week interbank rate (PIT macro series)",
    ),
    FactorSpec(
        name="shibor_3m",
        compute=_make_passthrough("shibor_3m"),
        inputs={"value": "macro.shibor_3m"},
        lookback=0,
        category="risk",
        aliases=("shibor3月", "三月shibor"),
        description="Shibor 3-month interbank rate (PIT macro series)",
    ),
    FactorSpec(
        name="bond_yield_10y",
        compute=_make_passthrough("bond_yield_10y"),
        inputs={"value": "macro.bond_yield_10y"},
        lookback=0,
        category="risk",
        aliases=("10y国债", "十年期国债"),
        description="10-year China government bond yield (PIT macro series)",
    ),
    FactorSpec(
        name="bond_yield_1y",
        compute=_make_passthrough("bond_yield_1y"),
        inputs={"value": "macro.bond_yield_1y"},
        lookback=0,
        category="risk",
        aliases=("1y国债", "一年期国债"),
        description="1-year China government bond yield (PIT macro series)",
    ),
    FactorSpec(
        name="cpi_yoy",
        compute=_make_passthrough("cpi_yoy"),
        inputs={"value": "macro.cpi_yoy"},
        lookback=0,
        category="risk",
        aliases=("cpi同比", "居民消费价格指数"),
        description="China CPI year-over-year growth rate (PIT macro series)",
    ),
    FactorSpec(
        name="cpi_mom",
        compute=_make_passthrough("cpi_mom"),
        inputs={"value": "macro.cpi_mom"},
        lookback=0,
        category="risk",
        aliases=("cpi月率", "cpi环比"),
        description="China CPI month-over-month growth rate (PIT macro series)",
    ),
    FactorSpec(
        name="ppi_yoy",
        compute=_make_passthrough("ppi_yoy"),
        inputs={"value": "macro.ppi_yoy"},
        lookback=0,
        category="risk",
        aliases=("ppi同比", "工业生产者出厂价格"),
        description="China PPI year-over-year growth rate (PIT macro series)",
    ),
    FactorSpec(
        name="pmi_manufacturing",
        compute=_make_passthrough("pmi_manufacturing"),
        inputs={"value": "macro.pmi_manufacturing"},
        lookback=0,
        category="risk",
        aliases=("pmi", "制造业pmi"),
        description="China official manufacturing PMI (PIT macro series)",
    ),
    FactorSpec(
        name="pmi_non_manufacturing",
        compute=_make_passthrough("pmi_non_manufacturing"),
        inputs={"value": "macro.pmi_non_manufacturing"},
        lookback=0,
        category="risk",
        aliases=("服务业pmi", "非制造业pmi"),
        description="China official non-manufacturing PMI (PIT macro series)",
    ),
    FactorSpec(
        name="m2_yoy",
        compute=_make_passthrough("m2_yoy"),
        inputs={"value": "macro.m2_yoy"},
        lookback=0,
        category="risk",
        aliases=("m2同比", "广义货币增速"),
        description="China M2 money supply YoY growth rate (PIT macro series)",
    ),
    FactorSpec(
        name="m1_yoy",
        compute=_make_passthrough("m1_yoy"),
        inputs={"value": "macro.m1_yoy"},
        lookback=0,
        category="risk",
        aliases=("m1同比", "狭义货币增速"),
        description="China M1 money supply YoY growth rate (PIT macro series)",
    ),
    FactorSpec(
        name="social_financing_yoy",
        compute=_make_passthrough("social_financing_yoy"),
        inputs={"value": "macro.social_financing_yoy"},
        lookback=0,
        category="risk",
        aliases=("社会融资规模增速", "社融同比"),
        description="Total social financing stock YoY growth rate (PIT macro series)",
    ),
    FactorSpec(
        name="usd_cny",
        compute=_make_passthrough("usd_cny"),
        inputs={"value": "macro.usd_cny"},
        lookback=0,
        category="risk",
        aliases=("usd/cny", "人民币汇率", "美元人民币"),
        description="Onshore USD/CNY exchange rate (PIT macro series)",
    ),
    FactorSpec(
        name="gold_change_pct",
        compute=_make_passthrough("gold_change_pct"),
        inputs={"value": "cross_asset.gold_change_pct"},
        lookback=0,
        category="risk",
        aliases=("金价变化", "黄金涨跌"),
        description="Daily gold price percentage change",
    ),
    FactorSpec(
        name="crude_oil_change_pct",
        compute=_make_passthrough("crude_oil_change_pct"),
        inputs={"value": "cross_asset.crude_oil_change_pct"},
        lookback=0,
        category="risk",
        aliases=("原油涨跌", "油价变化"),
        description="Daily crude oil price percentage change",
    ),
    FactorSpec(
        name="export_yoy",
        compute=_make_passthrough("export_yoy"),
        inputs={"value": "macro.export_yoy"},
        lookback=0,
        category="risk",
        aliases=("出口同比", "出口增速"),
        description="China USD-denominated export YoY growth rate (PIT macro series)",
    ),
    FactorSpec(
        name="import_yoy",
        compute=_make_passthrough("import_yoy"),
        inputs={"value": "macro.import_yoy"},
        lookback=0,
        category="risk",
        aliases=("进口同比", "进口增速"),
        description="China USD-denominated import YoY growth rate (PIT macro series)",
    ),
    FactorSpec(
        name="trade_balance",
        compute=_make_passthrough("trade_balance"),
        inputs={"value": "macro.trade_balance"},
        lookback=0,
        category="risk",
        aliases=("贸易差额", "贸易顺差"),
        description="China USD-denominated monthly trade balance (PIT macro series)",
    ),
    FactorSpec(
        name="gdp_yoy",
        compute=_make_passthrough("gdp_yoy"),
        inputs={"value": "macro.gdp_yoy"},
        lookback=0,
        category="risk",
        aliases=("gdp同比", "经济增速"),
        description="China GDP YoY growth rate (PIT macro series)",
    ),
    FactorSpec(
        name="qvix_300etf",
        compute=_make_passthrough("qvix_300etf"),
        inputs={"value": "cross_asset.qvix_300etf"},
        lookback=0,
        category="volatility",
        aliases=("qvix300", "国内vix", "沪深300隐含波动率"),
        description="CSI 300 ETF option implied volatility index (QVIX)",
    ),
)

_DERIVED_MACRO_SPECS: tuple[FactorSpec, ...] = (
    FactorSpec(
        name="cpi_ppi_gap",
        compute=_compute_cpi_ppi_gap,
        inputs={"cpi_yoy": "macro.cpi_yoy", "ppi_yoy": "macro.ppi_yoy"},
        lookback=0,
        category="risk",
        aliases=("cpi-ppi剪刀差", "通胀剪刀差"),
        description="CPI YoY minus PPI YoY inflation scissors spread",
    ),
    FactorSpec(
        name="m1_m2_gap",
        compute=_compute_m1_m2_gap,
        inputs={"m1_yoy": "macro.m1_yoy", "m2_yoy": "macro.m2_yoy"},
        lookback=0,
        category="risk",
        aliases=("m1-m2剪刀差", "货币活化"),
        description="M1 YoY minus M2 YoY money activation spread",
    ),
    FactorSpec(
        name="yield_spread_10y_1y",
        compute=_compute_yield_spread_10y_1y,
        inputs={"yield_10y": "macro.bond_yield_10y", "yield_1y": "macro.bond_yield_1y"},
        lookback=0,
        category="risk",
        aliases=("10y-1y利差", "期限利差"),
        description="10Y minus 1Y China government bond term spread",
    ),
    FactorSpec(
        name="growth_regime",
        compute=_compute_growth_regime,
        inputs={"pmi": "macro.pmi_manufacturing"},
        lookback=12,
        category="risk",
        aliases=("增长状态", "经济周期位置"),
        description="Growth regime classification (0=slowdown, 1=stable, 2=accel) from PMI 3m vs 12m MA",
    ),
    FactorSpec(
        name="inflation_regime",
        compute=_compute_inflation_regime,
        inputs={"cpi_yoy": "macro.cpi_yoy"},
        lookback=0,
        category="risk",
        aliases=("通胀状态", "物价周期"),
        description="Inflation regime classification (0=deflation, 1=moderate, 2=overheat) from CPI YoY",
    ),
    FactorSpec(
        name="liquidity_regime",
        compute=_compute_liquidity_regime,
        inputs={"m2_yoy": "macro.m2_yoy", "shibor_overnight": "macro.shibor_overnight"},
        lookback=0,
        category="risk",
        aliases=("流动性状态", "货币环境"),
        description="Liquidity regime classification (0=tight, 1=neutral, 2=loose) from M2 & Shibor O/N",
    ),
    FactorSpec(
        name="cycle_phase",
        compute=_compute_cycle_phase,
        inputs={"pmi": "macro.pmi_manufacturing", "cpi_yoy": "macro.cpi_yoy"},
        lookback=12,
        category="risk",
        aliases=("美林时钟", "经济周期象限"),
        description="Merrill Lynch Investment Clock phase (0=recession, 1=recovery, 2=overheat, 3=stagflation)",
    ),
    FactorSpec(
        name="macro_stress_index",
        compute=_compute_macro_stress_index,
        inputs={
            "yield_10y": "macro.bond_yield_10y",
            "yield_1y": "macro.bond_yield_1y",
            "shibor_overnight": "macro.shibor_overnight",
        },
        lookback=0,
        category="risk",
        aliases=("宏观压力指数", "宏观风险"),
        description="Composite macro stress index (0-100) from term-spread inversion and Shibor level",
    ),
    FactorSpec(
        name="shibor_beta",
        compute=_compute_shibor_beta,
        inputs={"close": "daily.close", "shibor_overnight": "macro.shibor_overnight"},
        lookback=61,
        category="risk",
        aliases=("shibor_beta", "利率敏感度"),
        description="60-day causal rolling beta of stock returns to Shibor overnight rate changes",
    ),
)

_MACRO_BETA_SPECS: tuple[FactorSpec, ...] = (
    FactorSpec(
        name="rate_beta",
        compute=_compute_rate_beta,
        inputs={"close": "daily.close", "yield_10y": "macro.bond_yield_10y"},
        lookback=61,
        category="risk",
        aliases=("rate_beta",),
        description="60-day causal rolling beta of asset returns to 10Y bond yield changes",
    ),
    FactorSpec(
        name="gold_beta",
        compute=_compute_gold_beta,
        inputs={"close": "daily.close", "gold_change_pct": "cross_asset.gold_change_pct"},
        lookback=61,
        category="risk",
        aliases=("黄金敏感度", "gold_beta"),
        description="60-day causal rolling beta of asset returns to gold daily returns",
    ),
    FactorSpec(
        name="oil_beta",
        compute=_compute_oil_beta,
        inputs={
            "close": "daily.close",
            "crude_oil_change_pct": "cross_asset.crude_oil_change_pct",
        },
        lookback=61,
        category="risk",
        aliases=("原油敏感度", "oil_beta"),
        description="60-day causal rolling beta of asset returns to crude oil daily returns",
    ),
    FactorSpec(
        name="fx_beta",
        compute=_compute_fx_beta,
        inputs={"close": "daily.close", "usd_cny": "macro.usd_cny"},
        lookback=61,
        category="risk",
        aliases=("汇率敏感度", "fx_beta"),
        description="60-day causal rolling beta of asset returns to USD/CNY changes",
    ),
    FactorSpec(
        name="liquidity_beta",
        compute=_compute_liquidity_beta,
        inputs={"close": "daily.close", "shibor_overnight": "macro.shibor_overnight"},
        lookback=61,
        category="risk",
        aliases=("流动性敏感度", "liquidity_beta"),
        description="60-day causal rolling beta of asset returns to Shibor overnight changes",
    ),
)

_DEFENSE_MACRO_SPECS: tuple[FactorSpec, ...] = (
    FactorSpec(
        name="macro_rate_beta_60",
        compute=_make_defense_macro_beta(60),
        inputs={"close": "daily.close", "macro_series": "macro.bond_yield_10y"},
        lookback=61,
        category="defense",
        aliases=("MACRO_RATE_BETA_60",),
        description="60-day defense rolling beta to 10Y China government bond yield changes",
    ),
    FactorSpec(
        name="macro_rate_beta_120",
        compute=_make_defense_macro_beta(120),
        inputs={"close": "daily.close", "macro_series": "macro.bond_yield_10y"},
        lookback=121,
        category="defense",
        aliases=("MACRO_RATE_BETA_120",),
        description="120-day defense rolling beta to 10Y China government bond yield changes",
    ),
    FactorSpec(
        name="macro_spread_beta_60",
        compute=_make_defense_macro_beta(60),
        inputs={"close": "daily.close", "macro_series": "macro.yield_spread_10_2"},
        lookback=61,
        category="defense",
        aliases=("MACRO_SPREAD_BETA_60",),
        description="60-day defense rolling beta to 10Y-2Y yield spread changes",
    ),
    FactorSpec(
        name="macro_spread_beta_120",
        compute=_make_defense_macro_beta(120),
        inputs={"close": "daily.close", "macro_series": "macro.yield_spread_10_2"},
        lookback=121,
        category="defense",
        aliases=("MACRO_SPREAD_BETA_120",),
        description="120-day defense rolling beta to 10Y-2Y yield spread changes",
    ),
    FactorSpec(
        name="macro_shibor_beta_60",
        compute=_make_defense_macro_beta(60),
        inputs={"close": "daily.close", "macro_series": "macro.shibor_3m"},
        lookback=61,
        category="defense",
        aliases=("MACRO_SHIBOR_BETA_60",),
        description="60-day defense rolling beta to Shibor 3M rate changes",
    ),
    FactorSpec(
        name="macro_shibor_beta_120",
        compute=_make_defense_macro_beta(120),
        inputs={"close": "daily.close", "macro_series": "macro.shibor_3m"},
        lookback=121,
        category="defense",
        aliases=("MACRO_SHIBOR_BETA_120",),
        description="120-day defense rolling beta to Shibor 3M rate changes",
    ),
    FactorSpec(
        name="macro_defensive_composite",
        compute=_compute_macro_defensive_composite,
        inputs={"close": "daily.close", "yield_10y": "macro.bond_yield_10y"},
        lookback=121,
        category="defense",
        aliases=("MACRO_DEFENSIVE_COMPOSITE",),
        description="Macro defensive composite: negative mean of 60d and 120d 10Y rate betas",
    ),
)

_CROSS_ASSET_MOMENTUM_SPECS: tuple[FactorSpec, ...] = (
    FactorSpec(
        name="gold_ts_momentum",
        compute=_compute_gold_ts_momentum,
        inputs={"gold_price": "cross_asset.gold_price"},
        lookback=253,
        category="momentum",
        aliases=("gold_ts_mom", "黄金时序动量"),
        description="252-day vol-scaled time-series momentum signal for gold",
    ),
    FactorSpec(
        name="oil_ts_momentum",
        compute=_compute_oil_ts_momentum,
        inputs={"oil_price": "cross_asset.oil_price"},
        lookback=253,
        category="momentum",
        aliases=("oil_ts_mom", "原油时序动量"),
        description="252-day vol-scaled time-series momentum signal for crude oil",
    ),
    FactorSpec(
        name="bond_price_momentum",
        compute=_compute_bond_price_momentum,
        inputs={"yield_10y": "macro.bond_yield_10y"},
        lookback=253,
        category="momentum",
        aliases=("bond_ts_mom", "债券价格动量"),
        description="252-day vol-scaled time-series momentum for 10Y bond price proxy (1/yield)",
    ),
    FactorSpec(
        name="fx_ts_momentum",
        compute=_compute_fx_ts_momentum,
        inputs={"usd_cny": "macro.usd_cny"},
        lookback=253,
        category="momentum",
        aliases=("fx_ts_mom", "汇率时序动量"),
        description="252-day vol-scaled time-series momentum signal for USD/CNY",
    ),
    FactorSpec(
        name="shibor_ts_momentum",
        compute=_compute_shibor_ts_momentum,
        inputs={"shibor_1w": "macro.shibor_1w"},
        lookback=127,
        category="momentum",
        aliases=("shibor动量", "利率动量"),
        description="126-day vol-scaled time-series momentum signal for Shibor 1W",
    ),
    FactorSpec(
        name="cross_asset_momentum",
        compute=_compute_cross_asset_momentum,
        inputs={
            "gold_price": "cross_asset.gold_price",
            "oil_price": "cross_asset.oil_price",
            "yield_10y": "macro.bond_yield_10y",
            "usd_cny": "macro.usd_cny",
            "shibor_1w": "macro.shibor_1w",
        },
        lookback=253,
        category="momentum",
        aliases=("跨资产动量", "ca_momentum"),
        description="Equal-weight composite of gold/oil/bond/FX/Shibor TS momentum signals",
    ),
)

_CROSS_ASSET_VOL_SPECS: tuple[FactorSpec, ...] = (
    FactorSpec(
        name="gold_vol",
        compute=_compute_gold_vol,
        inputs={"gold_price": "cross_asset.gold_price"},
        lookback=61,
        category="volatility",
        aliases=("gold_volatility", "黄金波动率"),
        description="60-day annualized volatility of gold price",
    ),
    FactorSpec(
        name="oil_vol",
        compute=_compute_oil_vol,
        inputs={"oil_price": "cross_asset.oil_price"},
        lookback=61,
        category="volatility",
        aliases=("oil_volatility", "原油波动率"),
        description="60-day annualized volatility of crude oil price",
    ),
    FactorSpec(
        name="bond_vol",
        compute=_compute_bond_vol,
        inputs={"yield_10y": "macro.bond_yield_10y"},
        lookback=61,
        category="volatility",
        aliases=("bond_volatility", "债券波动率"),
        description="60-day annualized volatility of 10Y bond yield",
    ),
    FactorSpec(
        name="fx_vol",
        compute=_compute_fx_vol,
        inputs={"usd_cny": "macro.usd_cny"},
        lookback=61,
        category="volatility",
        aliases=("fx_volatility", "汇率波动率"),
        description="60-day annualized volatility of USD/CNY exchange rate",
    ),
    FactorSpec(
        name="cross_asset_vol",
        compute=_compute_cross_asset_vol,
        inputs={
            "gold_price": "cross_asset.gold_price",
            "oil_price": "cross_asset.oil_price",
            "yield_10y": "macro.bond_yield_10y",
            "usd_cny": "macro.usd_cny",
        },
        lookback=313,
        category="volatility",
        aliases=("跨资产波动率", "ca_vol"),
        description="Equal-weight composite of 252d causal z-scored gold/oil/bond/FX volatilities",
    ),
    FactorSpec(
        name="safe_haven_flow",
        compute=_compute_safe_haven_flow,
        inputs={
            "gold_price": "cross_asset.gold_price",
            "yield_10y": "macro.bond_yield_10y",
            "usd_cny": "macro.usd_cny",
        },
        lookback=253,
        category="risk",
        aliases=("避险情绪", "flight_to_safety"),
        description="Flight-to-safety composite: 0.4*gold_mom + 0.4*bond_mom - 0.2*fx_mom",
    ),
    FactorSpec(
        name="cross_asset_correlation",
        compute=_compute_cross_asset_correlation,
        inputs={
            "equity_close": "cross_asset.hs300_close",
            "yield_10y": "macro.bond_yield_10y",
            "gold_price": "cross_asset.gold_price",
        },
        lookback=61,
        category="risk",
        aliases=("跨资产相关性", "ca_corr"),
        description="Negated mean 60d causal rolling correlation of CSI 300 with bond price and gold",
    ),
)

_INDEPENDENT_ALPHA_SPECS: tuple[FactorSpec, ...] = (
    FactorSpec(
        name="ah_premium_spread",
        compute=_compute_ah_premium_spread,
        inputs={"ah_premium": "cross_asset.ah_premium"},
        lookback=252,
        category="risk",
        aliases=("AH溢价差", "ah_premium"),
        description="252-day causal rolling z-score (clipped [-3, 3]) of AH premium rate",
    ),
    FactorSpec(
        name="bond_stock_ratio",
        compute=_compute_bond_stock_ratio,
        inputs={"yield_10y": "macro.bond_yield_10y", "index_pe": "cross_asset.hs300_pe"},
        lookback=252,
        category="risk",
        aliases=("债股比价", "bond_stock_relative"),
        description="252-day causal rolling z-score of CSI 300 earnings yield / 10Y bond yield",
    ),
    FactorSpec(
        name="cross_asset_reversal",
        compute=_compute_cross_asset_reversal,
        inputs={
            "gold_price": "cross_asset.gold_price",
            "oil_price": "cross_asset.oil_price",
            "yield_10y": "macro.bond_yield_10y",
            "usd_cny": "macro.usd_cny",
            "shibor_1w": "macro.shibor_1w",
        },
        lookback=258,
        category="momentum",
        aliases=("跨资产反转", "ca_reversal"),
        description="Short-term 5-day reversal of cross-asset momentum signal",
    ),
    FactorSpec(
        name="independent_alpha_corr",
        compute=_compute_independent_alpha_corr,
        inputs={
            "equity_close": "cross_asset.hs300_close",
            "gold_price": "cross_asset.gold_price",
            "oil_price": "cross_asset.oil_price",
            "yield_10y": "macro.bond_yield_10y",
            "usd_cny": "macro.usd_cny",
            "shibor_1w": "macro.shibor_1w",
            "ah_premium": "cross_asset.ah_premium",
            "index_pe": "cross_asset.hs300_pe",
        },
        lookback=313,
        category="risk",
        aliases=("独立alpha相关性", "ia_corr"),
        description="Mean absolute 60d causal rolling correlation of 9 independent alpha signals vs CSI 300",
    ),
    FactorSpec(
        name="independent_alpha_score",
        compute=_compute_independent_alpha_score,
        inputs={
            "gold_price": "cross_asset.gold_price",
            "oil_price": "cross_asset.oil_price",
            "yield_10y": "macro.bond_yield_10y",
            "usd_cny": "macro.usd_cny",
            "shibor_1w": "macro.shibor_1w",
            "ah_premium": "cross_asset.ah_premium",
            "index_pe": "cross_asset.hs300_pe",
        },
        lookback=313,
        category="risk",
        aliases=("独立alpha得分", "ia_score"),
        description="Equal-weight causal z-score composite of 5 independent cross-asset alpha signals",
    ),
    FactorSpec(
        name="north_net_inflow",
        compute=_compute_north_net_inflow,
        inputs={"hold_shares": "northbound.hold_shares"},
        lookback=1,
        category="custom",
        aliases=("NORTH_NET_INFLOW",),
        description="Daily northbound net inflow as 1-day difference of Stock Connect held shares",
    ),
)

_CB_SPECS: tuple[FactorSpec, ...] = (
    FactorSpec(
        name="cb_premium",
        compute=_compute_cb_premium,
        inputs={"conversion_premium": "cb.conversion_premium"},
        lookback=0,
        category="custom",
        aliases=("CB_PREMIUM",),
        description="Negated convertible bond conversion premium rate (lower premium = cheaper)",
    ),
    FactorSpec(
        name="cb_double_low",
        compute=_compute_cb_double_low,
        inputs={"close": "cb.close", "conversion_premium": "cb.conversion_premium"},
        lookback=0,
        category="custom",
        aliases=("CB_DOUBLE_LOW",),
        description="Convertible bond double-low score: -(0.6*cs_rank(price) + 0.4*cs_rank(premium))",
    ),
    FactorSpec(
        name="cb_ytm",
        compute=_compute_cb_ytm,
        inputs={"bond_ytm": "cb.bond_ytm"},
        lookback=0,
        category="custom",
        aliases=("CB_YTM",),
        description="Convertible bond yield to maturity (or negated pure-bond premium proxy)",
    ),
    FactorSpec(
        name="cb_delta",
        compute=_compute_cb_delta,
        inputs={"conversion_value": "cb.conversion_value", "bond_value": "cb.bond_value"},
        lookback=0,
        category="custom",
        aliases=("CB_DELTA",),
        description="Convertible bond equity sensitivity delta proxy: cv / (cv + bv)",
    ),
    FactorSpec(
        name="cb_premium_reversal",
        compute=_compute_cb_premium_reversal,
        inputs={"conversion_premium": "cb.conversion_premium"},
        lookback=20,
        category="momentum",
        aliases=("CB_PREMIUM_REV",),
        description="Cross-sectional rank of negated 20-day change in CB conversion premium",
    ),
    FactorSpec(
        name="cb_underlying_momentum",
        compute=_compute_cb_underlying_momentum,
        inputs={"underlying_close": "cb.underlying_close"},
        lookback=60,
        category="momentum",
        aliases=("CB_UNDERLYING_MOM",),
        description="Cross-sectional rank of 60-day underlying stock price change",
    ),
    FactorSpec(
        name="cb_implied_vol_skew",
        compute=_compute_cb_implied_vol_skew,
        inputs={
            "conversion_value": "cb.conversion_value",
            "bond_value": "cb.bond_value",
            "conversion_premium": "cb.conversion_premium",
        },
        lookback=0,
        category="volatility",
        aliases=("CB_IV_SKEW",),
        description="Convertible bond implied-vol skew: ATM IV / avg(ITM, OTM IV) - 1 signed by ATM",
    ),
    FactorSpec(
        name="cb_size_anomaly",
        compute=_compute_cb_size_anomaly,
        inputs={"balance": "cb.balance"},
        lookback=0,
        category="custom",
        aliases=("CB_SIZE_ANOMALY",),
        description="Convertible bond small-cap size anomaly: cross-sectional rank(-balance)",
    ),
    FactorSpec(
        name="cb_dist_to_conv",
        compute=_compute_cb_dist_to_conv,
        inputs={"underlying_close": "cb.underlying_close", "convert_price": "cb.convert_price"},
        lookback=0,
        category="custom",
        aliases=("CB_DIST_TO_CONV",),
        description="Cross-sectional rank of distance to conversion price: underlying/conv_price - 1",
    ),
)

_CTA_SPECS: tuple[FactorSpec, ...] = (
    FactorSpec(
        name="cta_roll_proxy",
        compute=_compute_cta_roll_proxy,
        inputs={"close": "futures.close", "settle": "futures.settle"},
        lookback=0,
        category="momentum",
        aliases=("CTA_ROLL_PROXY",),
        description="CTA futures roll yield proxy: (settle - close) / settle",
    ),
    FactorSpec(
        name="cta_oi_signal",
        compute=_compute_cta_oi_signal,
        inputs={"open_interest": "futures.open_interest"},
        lookback=20,
        category="momentum",
        aliases=("CTA_OI_SIGNAL",),
        description="CTA futures open-interest 20-day percentage change momentum",
    ),
    FactorSpec(
        name="cta_basis_z",
        compute=_compute_cta_basis_z,
        inputs={"close": "futures.close", "settle": "futures.settle"},
        lookback=60,
        category="momentum",
        aliases=("CTA_BASIS_Z",),
        description="CTA futures basis (close/settle - 1) 60-day causal rolling z-score",
    ),
)

_ETF_TIMING_SPECS: tuple[FactorSpec, ...] = (
    FactorSpec(
        name="etf_donchian_breakout",
        compute=_compute_etf_donchian_breakout,
        inputs={"close": "daily.close"},
        lookback=21,
        category="momentum",
        aliases=("donchian_breakout_20",),
        description="Donchian 20-day channel breakout indicator (close > prior 20d max -> 1/0)",
    ),
    FactorSpec(
        name="etf_adx_trend",
        compute=_compute_etf_adx_trend,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"},
        lookback=29,
        category="momentum",
        aliases=("adx_trend_14_25",),
        description="ADX(14) > 25 and +DI > -DI uptrend indicator (1/0)",
    ),
    FactorSpec(
        name="etf_ma_alignment",
        compute=_compute_etf_ma_alignment,
        inputs={"close": "daily.close"},
        lookback=120,
        category="momentum",
        aliases=("ma_alignment_20_60_120",),
        description="Bullish moving-average alignment indicator: close >= MA20 >= MA60 >= MA120 (1/0)",
    ),
    FactorSpec(
        name="etf_macd_cross_signal",
        compute=_compute_etf_macd_cross_signal,
        inputs={"close": "daily.close"},
        lookback=35,
        category="momentum",
        aliases=("macd_cross_12_26_9",),
        description="MACD(12,26,9) histogram zero-cross signal (+1 golden, -1 dead, 0 else)",
    ),
    FactorSpec(
        name="etf_trend_r2_60d",
        compute=_compute_etf_trend_r2_60d,
        inputs={"close": "daily.close"},
        lookback=60,
        category="momentum",
        aliases=("trend_r2_60",),
        description="60-day causal rolling linear regression R^2 trend linearity score [0, 1]",
    ),
    FactorSpec(
        name="etf_realized_vol_pct_60d",
        compute=_compute_etf_realized_vol_pct_60d,
        inputs={"close": "daily.close"},
        lookback=816,
        category="volatility",
        aliases=("realized_vol_pct_60d",),
        description="60-day annualized log-return volatility trailing 3-year percentile rank [0, 1]",
    ),
    FactorSpec(
        name="etf_vol_target_weight",
        compute=_compute_etf_vol_target_weight,
        inputs={"close": "daily.close"},
        lookback=21,
        category="volatility",
        aliases=("vol_target_weight_20_15",),
        description="Volatility targeting position weight: clip(0.15 / realized_vol_20d, 0, 1)",
    ),
    FactorSpec(
        name="etf_industry_breadth_chg_pct",
        compute=_compute_etf_industry_breadth_chg_pct,
        inputs={"industry_change_pct": "cross_asset.industry_change_pct"},
        lookback=0,
        category="custom",
        aliases=("industry_breadth_chg_pct",),
        description="Market breadth: fraction of industries with positive daily return",
    ),
    FactorSpec(
        name="etf_north_money_signal_z",
        compute=_compute_etf_north_money_signal_z,
        inputs={"north_net_inflow": "northbound.market_net_inflow"},
        lookback=262,
        category="custom",
        aliases=("north_money_signal_z",),
        description="252-day causal rolling z-score of 10-day cumulative northbound net inflow",
    ),
    FactorSpec(
        name="etf_super_large_inflow_z",
        compute=_compute_etf_super_large_inflow_z,
        inputs={"super_large_inflow": "cross_asset.super_large_net_inflow"},
        lookback=272,
        category="custom",
        aliases=("super_large_inflow_z",),
        description="252-day causal rolling z-score of 20-day MA market super-large net inflow",
    ),
    FactorSpec(
        name="etf_margin_balance_chg_5d",
        compute=_compute_etf_margin_balance_chg_5d,
        inputs={"margin_balance": "cross_asset.margin_balance"},
        lookback=65,
        category="custom",
        aliases=("margin_balance_chg_5d",),
        description="60-day causal rolling z-score of 5-day market margin balance percentage change",
    ),
    FactorSpec(
        name="etf_large_small_rotation",
        compute=_compute_etf_large_small_rotation,
        inputs={
            "hs300_close": "cross_asset.hs300_close",
            "csi1000_close": "cross_asset.csi1000_close",
        },
        lookback=60,
        category="momentum",
        aliases=("large_small_rotation_60d",),
        description="60-day causal rolling z-score of CSI 300 / CSI 1000 relative price ratio",
    ),
    FactorSpec(
        name="etf_ind_mom_12m1m",
        compute=_compute_etf_ind_mom_12m1m,
        inputs={"industry_close": "cross_asset.industry_close"},
        lookback=252,
        category="momentum",
        aliases=("ind_mom_12m1m",),
        description="Cross-sectional mean industry 12M-1M momentum signal",
    ),
    FactorSpec(
        name="etf_ind_mansfield_rs_240d",
        compute=_compute_etf_ind_mansfield_rs_240d,
        inputs={"industry_close": "cross_asset.industry_close"},
        lookback=240,
        category="momentum",
        aliases=("ind_mansfield_rs_240d",),
        description="Cross-sectional mean standardized 240-day industry Mansfield relative strength",
    ),
    FactorSpec(
        name="etf_ind_crowding_5_60",
        compute=_compute_etf_ind_crowding_5_60,
        inputs={"industry_amount": "cross_asset.industry_amount"},
        lookback=60,
        category="custom",
        aliases=("ind_crowding_5_60",),
        description="Cross-sectional mean industry turnover crowding: 5d/60d amount MA ratio - 1",
    ),
    FactorSpec(
        name="etf_dt_activity_5_60",
        compute=_compute_etf_dt_activity_5_60,
        inputs={"dt_count": "cross_asset.dragon_tiger_count"},
        lookback=60,
        category="custom",
        aliases=("dt_activity_5_60",),
        description="Dragon-tiger list activity ratio: 5d MA / 60d MA - 1",
    ),
    FactorSpec(
        name="etf_limit_up_ratio_5d_ma",
        compute=_compute_etf_limit_up_ratio_5d_ma,
        inputs={
            "limit_up_count": "cross_asset.limit_up_count",
            "limit_down_count": "cross_asset.limit_down_count",
        },
        lookback=5,
        category="custom",
        aliases=("limit_up_ratio_5d_ma",),
        description="5-day moving average of limit-up / (limit-up + limit-down) ratio",
    ),
    FactorSpec(
        name="etf_index_pe_percentile",
        compute=_compute_etf_index_pe_percentile,
        inputs={"pe_ratio": "valuation.pe_ratio"},
        lookback=756,
        category="custom",
        aliases=("index_pe_percentile",),
        description="Cross-sectional median PE trailing 3-year causal percentile rank [0, 1]",
    ),
    FactorSpec(
        name="etf_eyby",
        compute=_compute_etf_eyby,
        inputs={"pe_ratio": "valuation.pe_ratio", "yield_10y": "macro.bond_yield_10y"},
        lookback=756,
        category="risk",
        aliases=("eyby",),
        description="Equity-bond yield spread (1/median_PE - 10Y_yield/100) trailing 3y percentile",
    ),
    FactorSpec(
        name="etf_div_yield_premium",
        compute=_compute_etf_div_yield_premium,
        inputs={
            "dividend_yield": "cross_asset.index_dividend_yield",
            "yield_10y": "macro.bond_yield_10y",
        },
        lookback=756,
        category="risk",
        aliases=("div_yield_premium",),
        description="Index dividend yield minus 10Y bond yield trailing 3-year percentile rank",
    ),
    FactorSpec(
        name="etf_usd_index_trend_z",
        compute=_compute_etf_usd_index_trend_z,
        inputs={"usd_cny": "macro.usd_cny"},
        lookback=312,
        category="risk",
        aliases=("usd_index_trend_z",),
        description="Negated 252-day causal rolling z-score of 60-day USD/CNY return",
    ),
    FactorSpec(
        name="etf_ah_premium_z_60d",
        compute=_compute_etf_ah_premium_z_60d,
        inputs={"ah_premium": "cross_asset.ah_premium"},
        lookback=60,
        category="risk",
        aliases=("ah_premium_z_60d",),
        description="Negated 60-day causal rolling z-score of AH premium index",
    ),
    FactorSpec(
        name="etf_dispersion_20d",
        compute=_compute_etf_dispersion_20d,
        inputs={"close": "daily.close"},
        lookback=20,
        category="volatility",
        aliases=("dispersion_20d",),
        description="Cross-sectional 20-day return dispersion: std(ret20) / |mean(ret20)|",
    ),
)

_MACRO_CROSS_ASSET_BATCH3_FACTORS: tuple[FactorSpec, ...] = (
    *_PURE_MACRO_SPECS,
    *_DERIVED_MACRO_SPECS,
    *_MACRO_BETA_SPECS,
    *_DEFENSE_MACRO_SPECS,
    *_CROSS_ASSET_MOMENTUM_SPECS,
    *_CROSS_ASSET_VOL_SPECS,
    *_INDEPENDENT_ALPHA_SPECS,
    *_CB_SPECS,
    *_CTA_SPECS,
    *_ETF_TIMING_SPECS,
)

__all__ = ["_MACRO_CROSS_ASSET_BATCH3_FACTORS"]
