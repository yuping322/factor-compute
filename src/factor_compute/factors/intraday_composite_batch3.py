"""Batch 3 pure PIT daily-bar proxy microstructure, cross-sectional, network, and composite factor specs.

All 72 canonical specs from bucket ``6b_intraday_composite`` are daily-bar proxy
microstructure/composite factors (0 minute-bar inputs), implemented as pure causal
2D NumPy/pandas panel functions with zero local I/O, zero pandas ``.rolling()``
or ``.ewm()``, and strict PIT truncation invariance.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from factor_compute.model import FactorSpec

from ._panel_ops import rolling_quantile_2d

# ---------------------------------------------------------------------------
# Pure NumPy strictly causal 2D panel primitives (zero .rolling / .ewm)
# ---------------------------------------------------------------------------


def _to_f64(frame: pd.DataFrame) -> np.ndarray:
    return frame.to_numpy(dtype=np.float64, copy=False)


def _to_f64_like(frame: pd.DataFrame, ref: pd.DataFrame) -> np.ndarray:
    return frame.reindex_like(ref).to_numpy(dtype=np.float64, copy=False)


def _wrap(arr: np.ndarray, ref: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(arr, index=ref.index, columns=ref.columns)


def _safe_div_arr(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    out = np.full(np.broadcast_shapes(a.shape, b.shape), np.nan, dtype=np.float64)
    a_b, b_b = np.broadcast_arrays(a, b)
    mask = np.isfinite(a_b) & np.isfinite(b_b) & (np.abs(b_b) > eps)
    out[mask] = a_b[mask] / b_b[mask]
    return out


def _safe_div(a: pd.DataFrame, b: pd.DataFrame, eps: float = 1e-12) -> pd.DataFrame:
    return _wrap(_safe_div_arr(_to_f64(a), _to_f64_like(b, a), eps=eps), a)


def _shift_arr(arr: np.ndarray, periods: int = 1) -> np.ndarray:
    n_rows, n_cols = arr.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if periods == 0:
        return arr.copy()
    if periods > 0 and periods < n_rows:
        out[periods:] = arr[:-periods]
    elif periods < 0 and -periods < n_rows:
        out[:periods] = arr[-periods:]
    return out


def _pct_change_arr(arr: np.ndarray, periods: int = 1) -> np.ndarray:
    prev = _shift_arr(arr, periods)
    return _safe_div_arr(arr - prev, prev)


def _yoy_growth_arr(arr: np.ndarray, lag: int = 252) -> np.ndarray:
    prev = _shift_arr(arr, lag)
    return _safe_div_arr(arr - prev, np.abs(prev))


def _batch3_chunk_size(
    n_cols: int, window: int, bytes_budget: int = 32 * 1024 * 1024
) -> int:
    denom = max(1, int(n_cols) * int(window) * 8)
    return max(1, min(256, bytes_budget // denom))


def _rolling_sum_arr(
    arr: np.ndarray, window: int, min_periods: int | None = None
) -> np.ndarray:
    n_rows, n_cols = arr.shape
    min_p = window if min_periods is None else min_periods
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows == 0 or window <= 0:
        return out
    if n_rows >= window:
        n_win = n_rows - window + 1
        step = _batch3_chunk_size(n_cols, window)
        for s0 in range(0, n_win, step):
            s1 = min(n_win, s0 + step)
            win = sliding_window_view(arr[s0 : s1 + window - 1], window, axis=0)
            finite = np.isfinite(win)
            cnt = np.sum(finite, axis=2)
            s = np.sum(np.where(finite, win, 0.0), axis=2)
            out[window - 1 + s0 : window - 1 + s1] = np.where(cnt >= min_p, s, np.nan)
    if min_p < window:
        for t in range(min(window - 1, n_rows)):
            sub = arr[: t + 1]
            finite = np.isfinite(sub)
            cnt = np.sum(finite, axis=0)
            s = np.sum(np.where(finite, sub, 0.0), axis=0)
            out[t] = np.where(cnt >= min_p, s, np.nan)
    return out


def _rolling_mean_arr(
    arr: np.ndarray, window: int, min_periods: int | None = None
) -> np.ndarray:
    n_rows, n_cols = arr.shape
    min_p = window if min_periods is None else min_periods
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows == 0 or window <= 0:
        return out
    if n_rows >= window:
        n_win = n_rows - window + 1
        step = _batch3_chunk_size(n_cols, window)
        with np.errstate(divide="ignore", invalid="ignore"):
            for s0 in range(0, n_win, step):
                s1 = min(n_win, s0 + step)
                win = sliding_window_view(arr[s0 : s1 + window - 1], window, axis=0)
                finite = np.isfinite(win)
                cnt = np.sum(finite, axis=2)
                s = np.sum(np.where(finite, win, 0.0), axis=2)
                out[window - 1 + s0 : window - 1 + s1] = np.where(
                    cnt >= min_p, s / cnt, np.nan
                )
    if min_p < window:
        for t in range(min(window - 1, n_rows)):
            sub = arr[: t + 1]
            finite = np.isfinite(sub)
            cnt = np.sum(finite, axis=0)
            s = np.sum(np.where(finite, sub, 0.0), axis=0)
            with np.errstate(divide="ignore", invalid="ignore"):
                out[t] = np.where(cnt >= min_p, s / cnt, np.nan)
    return out


def _rolling_var_arr(
    arr: np.ndarray,
    window: int,
    *,
    ddof: int = 1,
    min_periods: int | None = None,
) -> np.ndarray:
    n_rows, n_cols = arr.shape
    min_p = window if min_periods is None else min_periods
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows == 0 or window <= 0:
        return out
    if n_rows >= window:
        n_win = n_rows - window + 1
        step = _batch3_chunk_size(n_cols, window)
        with np.errstate(divide="ignore", invalid="ignore"):
            for s0 in range(0, n_win, step):
                s1 = min(n_win, s0 + step)
                win = sliding_window_view(arr[s0 : s1 + window - 1], window, axis=0)
                finite = np.isfinite(win)
                cnt = np.sum(finite, axis=2)
                s = np.sum(np.where(finite, win, 0.0), axis=2)
                mean = s / cnt
                diff = np.where(finite, win - mean[:, :, None], 0.0)
                denom = cnt - ddof
                var = np.sum(diff * diff, axis=2) / denom
                out[window - 1 + s0 : window - 1 + s1] = np.where(
                    (cnt >= min_p) & (denom > 0), var, np.nan
                )
    if min_p < window:
        for t in range(min(window - 1, n_rows)):
            sub = arr[: t + 1]
            finite = np.isfinite(sub)
            cnt = np.sum(finite, axis=0)
            s = np.sum(np.where(finite, sub, 0.0), axis=0)
            with np.errstate(divide="ignore", invalid="ignore"):
                mean = s / cnt
                diff = np.where(finite, sub - mean[None, :], 0.0)
                denom = cnt - ddof
                var = np.sum(diff * diff, axis=0) / denom
                out[t] = np.where((cnt >= min_p) & (denom > 0), var, np.nan)
    return out


def _rolling_std_arr(
    arr: np.ndarray,
    window: int,
    *,
    ddof: int = 1,
    min_periods: int | None = None,
) -> np.ndarray:
    var = _rolling_var_arr(arr, window, ddof=ddof, min_periods=min_periods)
    return np.sqrt(np.maximum(var, 0.0))


def _rolling_min_arr(
    arr: np.ndarray, window: int, min_periods: int | None = None
) -> np.ndarray:
    n_rows, n_cols = arr.shape
    min_p = window if min_periods is None else min_periods
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows == 0 or window <= 0:
        return out
    if n_rows >= window:
        n_win = n_rows - window + 1
        step = _batch3_chunk_size(n_cols, window)
        for s0 in range(0, n_win, step):
            s1 = min(n_win, s0 + step)
            win = sliding_window_view(arr[s0 : s1 + window - 1], window, axis=0)
            finite = np.isfinite(win)
            cnt = np.sum(finite, axis=2)
            mn = np.min(np.where(finite, win, np.inf), axis=2)
            out[window - 1 + s0 : window - 1 + s1] = np.where(cnt >= min_p, mn, np.nan)
    if min_p < window:
        for t in range(min(window - 1, n_rows)):
            sub = arr[: t + 1]
            finite = np.isfinite(sub)
            cnt = np.sum(finite, axis=0)
            mn = np.min(np.where(finite, sub, np.inf), axis=0)
            out[t] = np.where(cnt >= min_p, mn, np.nan)
    return out


def _rolling_max_arr(
    arr: np.ndarray, window: int, min_periods: int | None = None
) -> np.ndarray:
    n_rows, n_cols = arr.shape
    min_p = window if min_periods is None else min_periods
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows == 0 or window <= 0:
        return out
    if n_rows >= window:
        n_win = n_rows - window + 1
        step = _batch3_chunk_size(n_cols, window)
        for s0 in range(0, n_win, step):
            s1 = min(n_win, s0 + step)
            win = sliding_window_view(arr[s0 : s1 + window - 1], window, axis=0)
            finite = np.isfinite(win)
            cnt = np.sum(finite, axis=2)
            mx = np.max(np.where(finite, win, -np.inf), axis=2)
            out[window - 1 + s0 : window - 1 + s1] = np.where(cnt >= min_p, mx, np.nan)
    if min_p < window:
        for t in range(min(window - 1, n_rows)):
            sub = arr[: t + 1]
            finite = np.isfinite(sub)
            cnt = np.sum(finite, axis=0)
            mx = np.max(np.where(finite, sub, -np.inf), axis=0)
            out[t] = np.where(cnt >= min_p, mx, np.nan)
    return out


def _rolling_quantile_arr(
    arr: np.ndarray, window: int, q: float, min_periods: int | None = None
) -> np.ndarray:
    return rolling_quantile_2d(arr, window=window, q=q, min_periods=min_periods)


def _rolling_corr_arr(
    x: np.ndarray, y: np.ndarray, window: int, min_periods: int | None = None
) -> np.ndarray:
    n_rows, n_cols = x.shape
    min_p = window if min_periods is None else min_periods
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows == 0 or window <= 1:
        return out
    if n_rows >= window:
        n_win = n_rows - window + 1
        step = _batch3_chunk_size(n_cols, window)
        with np.errstate(divide="ignore", invalid="ignore"):
            for s0 in range(0, n_win, step):
                s1 = min(n_win, s0 + step)
                wx = sliding_window_view(x[s0 : s1 + window - 1], window, axis=0)
                wy = sliding_window_view(y[s0 : s1 + window - 1], window, axis=0)
                valid = np.isfinite(wx) & np.isfinite(wy)
                cnt = np.sum(valid, axis=2)
                sx = np.sum(np.where(valid, wx, 0.0), axis=2)
                sy = np.sum(np.where(valid, wy, 0.0), axis=2)
                mx = sx / cnt
                my = sy / cnt
                dx = np.where(valid, wx - mx[:, :, None], 0.0)
                dy = np.where(valid, wy - my[:, :, None], 0.0)
                cov = np.sum(dx * dy, axis=2)
                vx = np.sum(dx * dx, axis=2)
                vy = np.sum(dy * dy, axis=2)
                denom = np.sqrt(vx * vy)
                out[window - 1 + s0 : window - 1 + s1] = np.where(
                    (cnt >= min_p) & (denom > 1e-12), cov / denom, np.nan
                )
    if min_p < window:
        for t in range(min(window - 1, n_rows)):
            sx_w = x[: t + 1]
            sy_w = y[: t + 1]
            valid = np.isfinite(sx_w) & np.isfinite(sy_w)
            cnt = np.sum(valid, axis=0)
            with np.errstate(divide="ignore", invalid="ignore"):
                mx = np.sum(np.where(valid, sx_w, 0.0), axis=0) / cnt
                my = np.sum(np.where(valid, sy_w, 0.0), axis=0) / cnt
                dx = np.where(valid, sx_w - mx[None, :], 0.0)
                dy = np.where(valid, sy_w - my[None, :], 0.0)
                cov = np.sum(dx * dy, axis=0)
                denom = np.sqrt(np.sum(dx * dx, axis=0) * np.sum(dy * dy, axis=0))
                out[t] = np.where((cnt >= min_p) & (denom > 1e-12), cov / denom, np.nan)
    return out


def _rolling_cov_1d_arr(
    x: np.ndarray, y_1d: np.ndarray, window: int, min_periods: int | None = None
) -> np.ndarray:
    """Rolling sample covariance of each column of x (T, N) with 1D series y_1d (T,)."""
    y = np.broadcast_to(y_1d[:, None], x.shape)
    n_rows, n_cols = x.shape
    min_p = window if min_periods is None else min_periods
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows == 0 or window <= 1:
        return out
    if n_rows >= window:
        n_win = n_rows - window + 1
        step = _batch3_chunk_size(n_cols, window)
        with np.errstate(divide="ignore", invalid="ignore"):
            for s0 in range(0, n_win, step):
                s1 = min(n_win, s0 + step)
                wx = sliding_window_view(x[s0 : s1 + window - 1], window, axis=0)
                wy = sliding_window_view(y[s0 : s1 + window - 1], window, axis=0)
                valid = np.isfinite(wx) & np.isfinite(wy)
                cnt = np.sum(valid, axis=2)
                mx = np.sum(np.where(valid, wx, 0.0), axis=2) / cnt
                my = np.sum(np.where(valid, wy, 0.0), axis=2) / cnt
                dx = np.where(valid, wx - mx[:, :, None], 0.0)
                dy = np.where(valid, wy - my[:, :, None], 0.0)
                cov = np.sum(dx * dy, axis=2) / (cnt - 1)
                out[window - 1 + s0 : window - 1 + s1] = np.where(
                    (cnt >= min_p) & (cnt > 1), cov, np.nan
                )
    if min_p < window:
        for t in range(min(window - 1, n_rows)):
            sx_w = x[: t + 1]
            sy_w = y[: t + 1]
            valid = np.isfinite(sx_w) & np.isfinite(sy_w)
            cnt = np.sum(valid, axis=0)
            with np.errstate(divide="ignore", invalid="ignore"):
                mx = np.sum(np.where(valid, sx_w, 0.0), axis=0) / cnt
                my = np.sum(np.where(valid, sy_w, 0.0), axis=0) / cnt
                dx = np.where(valid, sx_w - mx[None, :], 0.0)
                dy = np.where(valid, sy_w - my[None, :], 0.0)
                cov = np.sum(dx * dy, axis=0) / (cnt - 1)
                out[t] = np.where((cnt >= min_p) & (cnt > 1), cov, np.nan)
    return out


def _rolling_skew_arr(
    arr: np.ndarray, window: int, min_periods: int | None = None
) -> np.ndarray:
    """Causal rolling unbiased sample skewness (matching pandas.Series.skew)."""
    n_rows, n_cols = arr.shape
    min_p = max(3, window if min_periods is None else min_periods)
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows < min_p or window < 3:
        return out
    if n_rows >= window:
        n_win = n_rows - window + 1
        step = _batch3_chunk_size(n_cols, window)
        with np.errstate(divide="ignore", invalid="ignore"):
            for s0 in range(0, n_win, step):
                s1 = min(n_win, s0 + step)
                win = sliding_window_view(arr[s0 : s1 + window - 1], window, axis=0)
                valid = np.isfinite(win)
                cnt = np.sum(valid, axis=2).astype(np.float64)
                mean = np.sum(np.where(valid, win, 0.0), axis=2) / cnt
                d = np.where(valid, win - mean[:, :, None], 0.0)
                m2 = np.sum(d * d, axis=2) / (cnt - 1.0)
                s = np.sqrt(m2)
                m3 = np.sum(d * d * d, axis=2)
                skew = (cnt / ((cnt - 1.0) * (cnt - 2.0))) * (m3 / (s ** 3))
                out[window - 1 + s0 : window - 1 + s1] = np.where(
                    (cnt >= min_p) & (s > 1e-12), skew, np.nan
                )
    return out


def _rolling_kurt_arr(
    arr: np.ndarray, window: int, min_periods: int | None = None
) -> np.ndarray:
    """Causal rolling Fisher excess kurtosis (matching scipy.stats.kurtosis(fisher=True))."""
    n_rows, n_cols = arr.shape
    min_p = max(4, window if min_periods is None else min_periods)
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows < min_p or window < 4:
        return out
    if n_rows >= window:
        n_win = n_rows - window + 1
        step = _batch3_chunk_size(n_cols, window)
        with np.errstate(divide="ignore", invalid="ignore"):
            for s0 in range(0, n_win, step):
                s1 = min(n_win, s0 + step)
                win = sliding_window_view(arr[s0 : s1 + window - 1], window, axis=0)
                valid = np.isfinite(win)
                cnt = np.sum(valid, axis=2).astype(np.float64)
                mean = np.sum(np.where(valid, win, 0.0), axis=2) / cnt
                d = np.where(valid, win - mean[:, :, None], 0.0)
                m2 = np.sum(d * d, axis=2) / cnt
                m4 = np.sum(d ** 4, axis=2) / cnt
                kurt = m4 / (m2 * m2) - 3.0
                out[window - 1 + s0 : window - 1 + s1] = np.where(
                    (cnt >= min_p) & (m2 > 1e-12), kurt, np.nan
                )
    return out


def _causal_ema_arr(arr: np.ndarray, span: int) -> np.ndarray:
    n_rows, n_cols = arr.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows == 0 or span <= 0:
        return out
    alpha = 2.0 / (span + 1.0)
    one_m = 1.0 - alpha
    state = np.full(n_cols, np.nan, dtype=np.float64)
    for t in range(n_rows):
        row = arr[t]
        finite = np.isfinite(row)
        init = (~np.isfinite(state)) & finite
        upd = np.isfinite(state) & finite
        state = np.where(init, row, np.where(upd, alpha * row + one_m * state, state))
        out[t] = state
    return out


def _cs_rank_arr(arr: np.ndarray) -> np.ndarray:
    """Cross-sectional percentile rank in (0, 1] per row, preserving NaNs."""
    df = pd.DataFrame(arr)
    return df.rank(axis=1, pct=True, na_option="keep").to_numpy(dtype=np.float64)


def _cs_zscore_arr(arr: np.ndarray, min_valid: int = 2) -> np.ndarray:
    """Cross-sectional z-score per row."""
    finite = np.isfinite(arr)
    cnt = np.sum(finite, axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = np.sum(np.where(finite, arr, 0.0), axis=1, keepdims=True) / cnt
        diff = np.where(finite, arr - mean, 0.0)
        std = np.sqrt(np.sum(diff * diff, axis=1, keepdims=True) / np.maximum(cnt - 1, 1))
        z = np.where((cnt >= min_valid) & (std > 1e-12) & finite, (arr - mean) / std, np.nan)
    return z


def _cs_robust_zscore_arr(arr: np.ndarray, cap: float = 5.0) -> np.ndarray:
    """Cross-sectional MAD-based robust z-score with 5-MAD cap (portfolio_composite)."""
    n_rows, n_cols = arr.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    for t in range(n_rows):
        row = arr[t]
        mask = np.isfinite(row)
        if np.sum(mask) < 2:
            continue
        vals = row[mask]
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med))) * 1.4826
        if mad > 1e-12:
            capped = np.clip(vals, med - cap * mad, med + cap * mad)
            std = float(np.std(capped, ddof=1))
            if std > 1e-12:
                out[t, mask] = (capped - float(np.mean(capped))) / std
            else:
                out[t, mask] = 0.0
        else:
            std = float(np.std(vals, ddof=1))
            if std > 1e-12:
                out[t, mask] = (vals - med) / std
            else:
                out[t, mask] = 0.0
    return out


def _nanmean_stack(arrays: list[np.ndarray]) -> np.ndarray:
    stack = np.stack(arrays, axis=-1)
    finite = np.isfinite(stack)
    cnt = np.sum(finite, axis=-1)
    s = np.sum(np.where(finite, stack, 0.0), axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(cnt > 0, s / cnt, np.nan)


# ---------------------------------------------------------------------------
# Group 1: intraday_autocorr.py (6)
# ---------------------------------------------------------------------------


def _compute_return_autocorr(close: pd.DataFrame) -> pd.DataFrame:
    ret = _pct_change_arr(_to_f64(close), 1)
    prev = _shift_arr(ret, 1)
    return _wrap(_rolling_corr_arr(ret, prev, window=20, min_periods=5), close)


def _compute_abs_return_autocorr(close: pd.DataFrame) -> pd.DataFrame:
    abs_ret = np.abs(_pct_change_arr(_to_f64(close), 1))
    prev = _shift_arr(abs_ret, 1)
    return _wrap(_rolling_corr_arr(abs_ret, prev, window=20, min_periods=5), close)


def _compute_volatility_clustering(close: pd.DataFrame) -> pd.DataFrame:
    sq_ret = _pct_change_arr(_to_f64(close), 1) ** 2
    prev = _shift_arr(sq_ret, 1)
    return _wrap(_rolling_corr_arr(sq_ret, prev, window=20, min_periods=5), close)


def _compute_half_life(close: pd.DataFrame) -> pd.DataFrame:
    ret = _pct_change_arr(_to_f64(close), 1)
    prev = _shift_arr(ret, 1)
    n_rows, n_cols = ret.shape
    window = 20
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows >= window:
        n_win = n_rows - window + 1
        step = _batch3_chunk_size(n_cols, window)
        with np.errstate(divide="ignore", invalid="ignore"):
            for s0 in range(0, n_win, step):
                s1 = min(n_win, s0 + step)
                wy = sliding_window_view(ret[s0 : s1 + window - 1], window, axis=0)
                wx = sliding_window_view(prev[s0 : s1 + window - 1], window, axis=0)
                valid = np.isfinite(wx) & np.isfinite(wy)
                cnt = np.sum(valid, axis=2)
                mx = np.sum(np.where(valid, wx, 0.0), axis=2) / cnt
                my = np.sum(np.where(valid, wy, 0.0), axis=2) / cnt
                dx = np.where(valid, wx - mx[:, :, None], 0.0)
                dy = np.where(valid, wy - my[:, :, None], 0.0)
                num = np.sum(dx * dy, axis=2)
                den = np.sum(dx * dx, axis=2)
                phi = np.where((cnt >= 5) & (den > 1e-12), num / den, np.nan)
                in_unit = (phi > 0.0) & (phi < 1.0)
                hl = np.where(
                    np.isfinite(phi),
                    np.where(in_unit, -math.log(2.0) / np.log(np.where(in_unit, phi, 0.5)), 0.0),
                    np.nan,
                )
                out[window - 1 + s0 : window - 1 + s1] = hl
    return _wrap(out, close)


def _compute_intraday_high_low_ratio(high: pd.DataFrame, low: pd.DataFrame) -> pd.DataFrame:
    return _safe_div(high, low)


def _compute_open_to_high_low(
    open_: pd.DataFrame, high: pd.DataFrame, low: pd.DataFrame
) -> pd.DataFrame:
    o, h, low_value = _to_f64(open_), _to_f64_like(high, open_), _to_f64_like(low, open_)
    rng = h - low_value
    finite = np.isfinite(o) & np.isfinite(h) & np.isfinite(low_value)
    with np.errstate(divide="ignore", invalid="ignore"):
        pos = np.where(finite, np.where(np.abs(rng) > 1e-12, (o - low_value) / rng, 0.5), np.nan)
    return _wrap(pos, open_)


# ---------------------------------------------------------------------------
# Group 2: intraday_volatility.py (6)
# ---------------------------------------------------------------------------


def _rv_bv_20(close_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ret = _pct_change_arr(close_arr, 1)
    rv = _rolling_sum_arr(ret * ret, window=20, min_periods=5)
    abs_r = np.abs(ret)
    prod = abs_r * _shift_arr(abs_r, 1)
    bv = math.sqrt(math.pi / 2.0) * _rolling_sum_arr(prod, window=19, min_periods=4)
    return rv, bv


def _compute_realized_variance(close: pd.DataFrame) -> pd.DataFrame:
    rv, _ = _rv_bv_20(_to_f64(close))
    return _wrap(rv, close)


def _compute_bipower_variation(close: pd.DataFrame) -> pd.DataFrame:
    _, bv = _rv_bv_20(_to_f64(close))
    return _wrap(bv, close)


def _compute_jump_indicator(close: pd.DataFrame) -> pd.DataFrame:
    rv, bv = _rv_bv_20(_to_f64(close))
    both = np.isfinite(rv) & np.isfinite(bv)
    out = np.where(both, np.maximum(rv - bv, 0.0), np.nan)
    return _wrap(out, close)


def _compute_jump_ratio(close: pd.DataFrame) -> pd.DataFrame:
    rv, bv = _rv_bv_20(_to_f64(close))
    both = np.isfinite(rv) & np.isfinite(bv)
    jump = np.maximum(rv - bv, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(both, np.where(rv > 1e-12, jump / rv, 0.0), np.nan)
    return _wrap(out, close)


def _compute_quantile_volatility(close: pd.DataFrame) -> pd.DataFrame:
    ret = _pct_change_arr(_to_f64(close), 1)
    q95 = _rolling_quantile_arr(ret, window=20, q=0.95, min_periods=10)
    q05 = _rolling_quantile_arr(ret, window=20, q=0.05, min_periods=10)
    return _wrap(q95 - q05, close)


def _compute_intermittency(close: pd.DataFrame) -> pd.DataFrame:
    ret = _pct_change_arr(_to_f64(close), 1)
    r2_sum = _rolling_sum_arr(ret ** 2, window=20, min_periods=5)
    r4_sum = _rolling_sum_arr(ret ** 4, window=20, min_periods=5)
    both = np.isfinite(r2_sum) & np.isfinite(r4_sum)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(both, np.where(r4_sum > 1e-10, (r2_sum ** 2) / r4_sum, 0.0), np.nan)
    return _wrap(out, close)


# ---------------------------------------------------------------------------
# Group 3: intraday_price_volume.py (5)
# ---------------------------------------------------------------------------


def _compute_vwap_deviation(
    close: pd.DataFrame, volume: pd.DataFrame, amount: pd.DataFrame
) -> pd.DataFrame:
    c, v, a = _to_f64(close), _to_f64_like(volume, close), _to_f64_like(amount, close)
    vwap = _safe_div_arr(a, v)
    return _wrap(_safe_div_arr(c - vwap, vwap), close)


def _compute_price_impact(close: pd.DataFrame, volume: pd.DataFrame) -> pd.DataFrame:
    abs_r = np.abs(_pct_change_arr(_to_f64(close), 1))
    v = _to_f64_like(volume, close)
    v_pos = np.where(v > 0.0, v, np.nan)
    daily_imp = _safe_div_arr(abs_r, v_pos)
    return _wrap(_rolling_mean_arr(daily_imp, window=20, min_periods=5), close)


def _compute_intraday_turnover(volume: pd.DataFrame) -> pd.DataFrame:
    v = _to_f64(volume)
    total_v = _rolling_sum_arr(v, window=20, min_periods=5)
    med_v = _rolling_quantile_arr(v, window=20, q=0.5, min_periods=5)
    return _wrap(_safe_div_arr(total_v, med_v), volume)


def _compute_volume_skewness(volume: pd.DataFrame) -> pd.DataFrame:
    return _wrap(_rolling_skew_arr(_to_f64(volume), window=20, min_periods=5), volume)


def _compute_volume_kurtosis(volume: pd.DataFrame) -> pd.DataFrame:
    return _wrap(_rolling_kurt_arr(_to_f64(volume), window=20, min_periods=5), volume)


# ---------------------------------------------------------------------------
# Group 4: intraday_distribution.py (4)
# ---------------------------------------------------------------------------


def _compute_intraday_kurtosis(close: pd.DataFrame) -> pd.DataFrame:
    ret = _pct_change_arr(_to_f64(close), 1)
    return _wrap(_rolling_kurt_arr(ret, window=20, min_periods=5), close)


def _compute_return_range_ratio(
    close: pd.DataFrame, high: pd.DataFrame, low: pd.DataFrame
) -> pd.DataFrame:
    c_max = _rolling_max_arr(_to_f64(close), window=20, min_periods=5)
    c_min = _rolling_min_arr(_to_f64(close), window=20, min_periods=5)
    h_max = _rolling_max_arr(_to_f64_like(high, close), window=20, min_periods=5)
    l_min = _rolling_min_arr(_to_f64_like(low, close), window=20, min_periods=5)
    p_rng = h_max - l_min
    c_rng = c_max - c_min
    both = np.isfinite(p_rng) & np.isfinite(c_rng)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(both, np.where(np.abs(p_rng) > 1e-12, c_rng / p_rng, 0.0), np.nan)
    return _wrap(out, close)


def _compute_up_down_ratio(close: pd.DataFrame) -> pd.DataFrame:
    ret = _pct_change_arr(_to_f64(close), 1)
    up = np.where(np.isfinite(ret), (ret > 0.0).astype(np.float64), np.nan)
    dn = np.where(np.isfinite(ret), (ret < 0.0).astype(np.float64), np.nan)
    up_cnt = _rolling_sum_arr(up, window=20, min_periods=5)
    dn_cnt = _rolling_sum_arr(dn, window=20, min_periods=5)
    both = np.isfinite(up_cnt) & np.isfinite(dn_cnt)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(
            both,
            np.where(dn_cnt > 0.0, up_cnt / dn_cnt, np.where(up_cnt == 0.0, 1.0, up_cnt)),
            np.nan,
        )
    return _wrap(out, close)


def _compute_tail_ratio(close: pd.DataFrame) -> pd.DataFrame:
    ret = _pct_change_arr(_to_f64(close), 1)
    q95 = np.abs(_rolling_quantile_arr(ret, window=20, q=0.95, min_periods=10))
    q05 = np.abs(_rolling_quantile_arr(ret, window=20, q=0.05, min_periods=10))
    both = np.isfinite(q95) & np.isfinite(q05)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(
            both,
            np.where(q05 > 1e-12, q95 / q05, np.where(q95 <= 1e-12, 1.0, q95 / 1e-12)),
            np.nan,
        )
    return _wrap(out, close)


# ---------------------------------------------------------------------------
# Group 5: intraday_pattern.py (4)
# ---------------------------------------------------------------------------


def _compute_opening_return(open_: pd.DataFrame, pre_close: pd.DataFrame) -> pd.DataFrame:
    o, pc = _to_f64(open_), _to_f64_like(pre_close, open_)
    return _wrap(_safe_div_arr(o - pc, pc), open_)


def _compute_closing_return(open_: pd.DataFrame, close: pd.DataFrame) -> pd.DataFrame:
    o, c = _to_f64_like(open_, close), _to_f64(close)
    return _wrap(_safe_div_arr(c - o, o), close)


def _compute_intraday_reversal(close: pd.DataFrame) -> pd.DataFrame:
    c = _to_f64(close)
    med = _rolling_quantile_arr(c, window=20, q=0.5, min_periods=5)
    return _wrap(_safe_div_arr(c - med, med), close)


def _compute_midday_return(
    close: pd.DataFrame, high: pd.DataFrame, low: pd.DataFrame
) -> pd.DataFrame:
    c, h, low_value = _to_f64(close), _to_f64_like(high, close), _to_f64_like(low, close)
    mid = 0.5 * (h + low_value)
    return _wrap(_safe_div_arr(c - mid, mid), close)


# ---------------------------------------------------------------------------
# Group 6: intraday.py (2)
# ---------------------------------------------------------------------------


def _compute_realized_volatility(close: pd.DataFrame) -> pd.DataFrame:
    rv, _ = _rv_bv_20(_to_f64(close))
    return _wrap(np.sqrt(np.maximum(rv, 0.0)) * math.sqrt(252.0 / 20.0), close)


def _compute_intraday_skewness(close: pd.DataFrame) -> pd.DataFrame:
    ret = _pct_change_arr(_to_f64(close), 1)
    return _wrap(_rolling_skew_arr(ret, window=20, min_periods=10), close)


# ---------------------------------------------------------------------------
# Group 7: defense_composite.py (8)
# ---------------------------------------------------------------------------


def _compute_dividend_stability(dv_ttm: pd.DataFrame) -> pd.DataFrame:
    arr = _to_f64(dv_ttm)
    m = _rolling_mean_arr(arr, window=20, min_periods=3)
    s = _rolling_std_arr(arr, window=20, ddof=1, min_periods=3)
    return _wrap(-_safe_div_arr(s, m), dv_ttm)


def _compute_value_pcf_inv(pcf_ratio: pd.DataFrame) -> pd.DataFrame:
    arr = _to_f64(pcf_ratio)
    return _wrap(_safe_div_arr(np.ones_like(arr), arr), pcf_ratio)


def _compute_yoy_eps_q(eps: pd.DataFrame) -> pd.DataFrame:
    return _wrap(_yoy_growth_arr(_to_f64(eps), lag=252), eps)


def _compute_yoy_ocfps(
    operating_cash_flow: pd.DataFrame, market_cap: pd.DataFrame, close: pd.DataFrame
) -> pd.DataFrame:
    ocf, mc, c = _to_f64(operating_cash_flow), _to_f64_like(market_cap, operating_cash_flow), _to_f64_like(close, operating_cash_flow)
    shares = _safe_div_arr(mc, c)
    ocfps = _safe_div_arr(ocf, shares)
    return _wrap(_yoy_growth_arr(ocfps, lag=252), operating_cash_flow)


def _growth_composite_arr(
    eps: pd.DataFrame,
    net_profit: pd.DataFrame,
    revenue: pd.DataFrame,
    operating_cash_flow: pd.DataFrame,
) -> np.ndarray:
    parts = [
        _cs_rank_arr(_yoy_growth_arr(_to_f64(eps), lag=252)),
        _cs_rank_arr(_yoy_growth_arr(_to_f64_like(net_profit, eps), lag=252)),
        _cs_rank_arr(_yoy_growth_arr(_to_f64_like(revenue, eps), lag=252)),
        _cs_rank_arr(_yoy_growth_arr(_to_f64_like(operating_cash_flow, eps), lag=252)),
    ]
    return _nanmean_stack(parts)


def _compute_growth_composite(
    eps: pd.DataFrame,
    net_profit: pd.DataFrame,
    revenue: pd.DataFrame,
    operating_cash_flow: pd.DataFrame,
) -> pd.DataFrame:
    return _wrap(_growth_composite_arr(eps, net_profit, revenue, operating_cash_flow), eps)


def _compute_growth_composite_z(
    eps: pd.DataFrame,
    net_profit: pd.DataFrame,
    revenue: pd.DataFrame,
    operating_cash_flow: pd.DataFrame,
) -> pd.DataFrame:
    gc = _growth_composite_arr(eps, net_profit, revenue, operating_cash_flow)
    return _wrap(_cs_zscore_arr(gc), eps)


def _macro_composite_arr(close: pd.DataFrame) -> np.ndarray:
    ret = _pct_change_arr(_to_f64(close), 1)
    finite = np.isfinite(ret)
    cnt = np.sum(finite, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        mkt = np.where(cnt > 0, np.sum(np.where(finite, ret, 0.0), axis=1) / cnt, np.nan)
    cov = _rolling_cov_1d_arr(ret, mkt, window=60, min_periods=20)
    var_m = _rolling_var_arr(mkt[:, None], window=60, ddof=1, min_periods=20)[:, 0]
    beta = _safe_div_arr(cov, var_m[:, None])
    vol = _rolling_std_arr(ret, window=60, ddof=1, min_periods=20)
    return _nanmean_stack([_cs_rank_arr(-beta), _cs_rank_arr(-vol)])


def _compute_macro_composite(close: pd.DataFrame) -> pd.DataFrame:
    return _wrap(_macro_composite_arr(close), close)


def _compute_macro_composite_z(close: pd.DataFrame) -> pd.DataFrame:
    return _wrap(_cs_zscore_arr(_macro_composite_arr(close)), close)


# ---------------------------------------------------------------------------
# Group 8: portfolio_composite.py (5)
# ---------------------------------------------------------------------------


def _portfolio_composite_rank(components: list[tuple[np.ndarray, bool]]) -> np.ndarray:
    zs = []
    for arr, invert in components:
        z = _cs_robust_zscore_arr(arr)
        if invert:
            z = -z
        zs.append(z)
    comp = _nanmean_stack(zs)
    return _cs_rank_arr(comp)


def _compute_defense_score(
    close: pd.DataFrame, pe_ratio: pd.DataFrame, pb_ratio: pd.DataFrame
) -> pd.DataFrame:
    ret = _pct_change_arr(_to_f64(close), 1)
    mean_60 = _rolling_mean_arr(ret, window=60, min_periods=20)
    std_60 = _rolling_std_arr(ret, window=60, ddof=1, min_periods=20)
    sharpe_60 = _safe_div_arr(mean_60, std_60)
    down = np.where(np.isfinite(ret), np.minimum(ret, 0.0), np.nan)
    down_std_60 = np.sqrt(
        np.maximum(_rolling_mean_arr(down * down, window=60, min_periods=20), 0.0)
    )
    sortino_60 = _safe_div_arr(mean_60, down_std_60)
    var_60 = _rolling_var_arr(ret, window=60, ddof=1, min_periods=20)
    var_20 = _rolling_var_arr(ret, window=20, ddof=1, min_periods=10)
    out = _portfolio_composite_rank(
        [
            (sharpe_60, False),
            (sortino_60, False),
            (_to_f64_like(pe_ratio, close), True),
            (_to_f64_like(pb_ratio, close), True),
            (var_60, True),
            (var_20, True),
        ]
    )
    return _wrap(out, close)


def _compute_alpha_composite_score(
    close: pd.DataFrame, net_inflow: pd.DataFrame
) -> pd.DataFrame:
    c = _to_f64(close)
    mom_1m = _pct_change_arr(c, 20)
    mom_3m = _pct_change_arr(c, 60)
    ema1 = _causal_ema_arr(c, 10)
    ema2 = _causal_ema_arr(ema1, 10)
    ema3 = _causal_ema_arr(ema2, 10)
    trix_10 = _pct_change_arr(ema3, 1)
    ma3 = _rolling_mean_arr(c, 3, min_periods=2)
    ma6 = _rolling_mean_arr(c, 6, min_periods=3)
    ma12 = _rolling_mean_arr(c, 12, min_periods=6)
    ma24 = _rolling_mean_arr(c, 24, min_periods=10)
    bbic = _safe_div_arr(0.25 * (ma3 + ma6 + ma12 + ma24), c) - 1.0
    plrc_6 = _safe_div_arr(c - _shift_arr(c, 5), _shift_arr(c, 5))
    out = _portfolio_composite_rank(
        [
            (mom_1m, False),
            (mom_3m, False),
            (trix_10, False),
            (_to_f64_like(net_inflow, close), False),
            (bbic, False),
            (plrc_6, False),
        ]
    )
    return _wrap(out, close)


def _compute_theme_temp_composite(
    open_: pd.DataFrame,
    high: pd.DataFrame,
    low: pd.DataFrame,
    close: pd.DataFrame,
    volume: pd.DataFrame,
) -> pd.DataFrame:
    o, h, low_value, c, v = (
        _to_f64_like(open_, close),
        _to_f64_like(high, close),
        _to_f64_like(low, close),
        _to_f64(close),
        _to_f64_like(volume, close),
    )
    prev_c = _shift_arr(c, 1)
    up_flag = np.where(np.isfinite(c) & np.isfinite(prev_c), (c > prev_c).astype(np.float64), np.nan)
    psy = _rolling_mean_arr(up_flag, 12, min_periods=6) * 100.0
    up_v = np.where(c > prev_c, v, 0.0)
    dn_v = np.where(c < prev_c, v, 0.0)
    eq_v = np.where(c == prev_c, v, 0.0)
    vr = _safe_div_arr(
        _rolling_sum_arr(up_v + 0.5 * eq_v, 26, min_periods=10),
        _rolling_sum_arr(dn_v + 0.5 * eq_v, 26, min_periods=10),
    )
    ar = _safe_div_arr(
        _rolling_sum_arr(h - o, 26, min_periods=10),
        _rolling_sum_arr(o - low_value, 26, min_periods=10),
    )
    br = _safe_div_arr(
        _rolling_sum_arr(np.maximum(0.0, h - prev_c), 26, min_periods=10),
        _rolling_sum_arr(np.maximum(0.0, prev_c - low_value), 26, min_periods=10),
    )
    clv = _safe_div_arr((c - low_value) - (h - c), h - low_value)
    cmf_20 = _safe_div_arr(
        _rolling_sum_arr(clv * v, 20, min_periods=10),
        _rolling_sum_arr(v, 20, min_periods=10),
    )
    body_ratio = _safe_div_arr(c - o, h - low_value)
    out = _portfolio_composite_rank(
        [
            (psy, False),
            (vr, False),
            (ar, False),
            (br, False),
            (cmf_20, False),
            (clv, False),
            (body_ratio, False),
        ]
    )
    return _wrap(out, close)


def _compute_smb_composite_score(market_cap: pd.DataFrame) -> pd.DataFrame:
    mc = _to_f64(market_cap)
    log_mc = np.where(mc > 0.0, np.log(np.where(mc > 0.0, mc, 1.0)), np.nan)
    return _wrap(_portfolio_composite_rank([(log_mc, True)]), market_cap)


def _compute_growth_composite_score(
    eps: pd.DataFrame,
    net_profit: pd.DataFrame,
    revenue: pd.DataFrame,
    operating_cash_flow: pd.DataFrame,
) -> pd.DataFrame:
    out = _portfolio_composite_rank(
        [
            (_yoy_growth_arr(_to_f64(eps), lag=252), False),
            (_yoy_growth_arr(_to_f64(net_profit), lag=252), False),
            (_yoy_growth_arr(_to_f64(revenue), lag=252), False),
            (_yoy_growth_arr(_to_f64(operating_cash_flow), lag=252), False),
        ]
    )
    return _wrap(out, eps)


# ---------------------------------------------------------------------------
# Group 9: defense_liquidity_ext.py (4)
# ---------------------------------------------------------------------------


def _amt_per_share_arr(
    amount: pd.DataFrame, market_cap: pd.DataFrame, close: pd.DataFrame
) -> np.ndarray:
    a, mc, c = _to_f64(amount), _to_f64_like(market_cap, amount), _to_f64_like(close, amount)
    shares = _safe_div_arr(mc, c)
    return _safe_div_arr(a, shares)


def _compute_liquidity_amt_per_share(
    amount: pd.DataFrame, market_cap: pd.DataFrame, close: pd.DataFrame
) -> pd.DataFrame:
    return _wrap(_amt_per_share_arr(amount, market_cap, close), amount)


def _compute_liquidity_amt_per_share_ma20(
    amount: pd.DataFrame, market_cap: pd.DataFrame, close: pd.DataFrame
) -> pd.DataFrame:
    aps = _amt_per_share_arr(amount, market_cap, close)
    return _wrap(_rolling_mean_arr(aps, window=20, min_periods=5), amount)


def _liq_beta_arr(volume: pd.DataFrame, turnover_rate: pd.DataFrame, window: int) -> np.ndarray:
    v = _to_f64(volume)
    if v.shape[0] == 0:
        return np.full(v.shape, np.nan, dtype=np.float64)
    tr = _to_f64_like(turnover_rate, volume)
    mkt_v = np.nansum(v, axis=1)
    mkt_v = np.where(np.any(np.isfinite(v), axis=1), mkt_v, np.nan)
    prev_mv = np.empty_like(mkt_v)
    prev_mv[0] = np.nan
    prev_mv[1:] = mkt_v[:-1]
    mkt_v_pct = _safe_div_arr(mkt_v - prev_mv, prev_mv)
    tr_clean = np.where(tr > 0.0, tr, np.nan)
    liq_chg = _pct_change_arr(tr_clean, 1)
    cov = _rolling_cov_1d_arr(liq_chg, mkt_v_pct, window=window, min_periods=30)
    var_m = _rolling_var_arr(mkt_v_pct[:, None], window=window, ddof=1, min_periods=30)[:, 0]
    return _safe_div_arr(cov, var_m[:, None])


def _compute_liquidity_liq_beta_60(
    volume: pd.DataFrame, turnover_rate: pd.DataFrame
) -> pd.DataFrame:
    return _wrap(_liq_beta_arr(volume, turnover_rate, window=60), volume)


def _compute_liquidity_liq_beta_120(
    volume: pd.DataFrame, turnover_rate: pd.DataFrame
) -> pd.DataFrame:
    return _wrap(_liq_beta_arr(volume, turnover_rate, window=120), volume)


# ---------------------------------------------------------------------------
# Group 10: defense_sentiment_ext.py (3)
# ---------------------------------------------------------------------------


def _compute_sent_vol_ratio(close: pd.DataFrame) -> pd.DataFrame:
    ret = _pct_change_arr(_to_f64(close), 1)
    vol_20 = _rolling_std_arr(ret, window=20, ddof=1, min_periods=10)
    finite = np.isfinite(vol_20)
    cnt = np.sum(finite, axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        mkt_vol = np.where(cnt > 0, np.sum(np.where(finite, vol_20, 0.0), axis=1, keepdims=True) / cnt, np.nan)
    return _wrap(_safe_div_arr(vol_20, mkt_vol), close)


def _sent_adv_ratio_1d(close: pd.DataFrame) -> np.ndarray:
    ret = _pct_change_arr(_to_f64(close), 1)
    finite = np.isfinite(ret)
    cnt = np.sum(finite, axis=1)
    up = np.sum(finite & (ret > 0.0), axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(cnt > 0, up / cnt, np.nan)


def _compute_sent_adv_ratio(close: pd.DataFrame) -> pd.DataFrame:
    adv = _sent_adv_ratio_1d(close)
    out = np.broadcast_to(adv[:, None], close.shape).copy()
    return _wrap(out, close)


def _compute_sent_adv_ma5(close: pd.DataFrame) -> pd.DataFrame:
    adv = _sent_adv_ratio_1d(close)
    ma5 = _rolling_mean_arr(adv[:, None], window=5, min_periods=5)[:, 0]
    out = np.broadcast_to(ma5[:, None], close.shape).copy()
    return _wrap(out, close)


# ---------------------------------------------------------------------------
# Group 11: cross_sectional_transforms.py (3) + cs_* (5)
# ---------------------------------------------------------------------------


def _ff3_rolling_60(
    close: pd.DataFrame, market_cap: pd.DataFrame, pb_ratio: pd.DataFrame, mode: str
) -> np.ndarray:
    """Causal rolling 60d FF3 OLS regression returning ivol or ivr (1 - R^2)."""
    c = _to_f64(close)
    mc = _to_f64_like(market_cap, close)
    pb = _to_f64_like(pb_ratio, close)
    ret = _pct_change_arr(c, 1)
    n_rows, n_cols = ret.shape
    window = 60
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows < window or n_cols < 2:
        return out

    # Precompute daily market, SMB, HML factor returns causally at each date s
    bp = _safe_div_arr(np.ones_like(pb), pb)
    mkt = np.full(n_rows, np.nan, dtype=np.float64)
    smb = np.full(n_rows, np.nan, dtype=np.float64)
    hml = np.full(n_rows, np.nan, dtype=np.float64)
    for s in range(n_rows):
        r_s = ret[s]
        fin = np.isfinite(r_s)
        if np.sum(fin) < 2:
            continue
        mkt[s] = float(np.mean(r_s[fin]))
        mc_s = mc[s]
        mc_fin = fin & np.isfinite(mc_s) & (mc_s > 0.0)
        if np.sum(mc_fin) >= 2:
            med_mc = float(np.median(mc_s[mc_fin]))
            sm = mc_fin & (mc_s <= med_mc)
            bg = mc_fin & (mc_s > med_mc)
            smb[s] = (
                float(np.mean(r_s[sm])) - float(np.mean(r_s[bg]))
                if (np.any(sm) and np.any(bg))
                else 0.0
            )
        else:
            smb[s] = 0.0
        bp_s = bp[s]
        bp_fin = fin & np.isfinite(bp_s)
        if np.sum(bp_fin) >= 2:
            med_bp = float(np.median(bp_s[bp_fin]))
            hi = bp_fin & (bp_s >= med_bp)
            lo = bp_fin & (bp_s < med_bp)
            hml[s] = (
                float(np.mean(r_s[hi])) - float(np.mean(r_s[lo]))
                if (np.any(hi) and np.any(lo))
                else 0.0
            )
        else:
            hml[s] = 0.0

    ones = np.ones(window, dtype=np.float64)
    for t in range(window - 1, n_rows):
        sl = slice(t - window + 1, t + 1)
        f_mkt = mkt[sl]
        f_smb = smb[sl]
        f_hml = hml[sl]
        f_ok = np.isfinite(f_mkt) & np.isfinite(f_smb) & np.isfinite(f_hml)
        n_fok = int(np.sum(f_ok))
        if n_fok < 20:
            continue
        X_full = np.column_stack([ones, f_mkt, f_smb, f_hml])
        X_fok = X_full[f_ok]
        Y_fok = ret[sl][f_ok]  # (n_fok, n_cols)
        fin_y = np.isfinite(Y_fok)
        cnt_y = fin_y.sum(axis=0)

        # Fast BLAS path: all columns with complete finite data on f_ok
        full_cols = np.flatnonzero(cnt_y == n_fok)
        if len(full_cols) > 0:
            Y_sub = Y_fok[:, full_cols]
            beta, _, _, _ = np.linalg.lstsq(X_fok, Y_sub, rcond=None)
            resid = Y_sub - X_fok @ beta
            if mode == "ivol":
                out[t, full_cols] = np.std(resid, axis=0, ddof=1)
            else:
                ss_res = np.sum(resid * resid, axis=0)
                y_c = Y_sub - np.mean(Y_sub, axis=0, keepdims=True)
                ss_tot = np.sum(y_c * y_c, axis=0)
                out[t, full_cols] = np.where(ss_tot > 1e-12, ss_res / np.where(ss_tot > 1e-12, ss_tot, 1.0), 1.0)

        # Fallback only for columns with partial NaNs (>= 20 valid obs)
        part_cols = np.flatnonzero((cnt_y >= 20) & (cnt_y < n_fok))
        for j in part_cols:
            ok = fin_y[:, j]
            X = X_fok[ok]
            y = Y_fok[ok, j]
            beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
            resid = y - X @ beta
            if mode == "ivol":
                out[t, j] = float(np.std(resid, ddof=1))
            else:
                ss_res = float(np.sum(resid * resid))
                y_c = y - float(np.mean(y))
                ss_tot = float(np.sum(y_c * y_c))
                out[t, j] = ss_res / ss_tot if ss_tot > 1e-12 else 1.0
    return out


def _value_residual_arr(
    market_cap: pd.DataFrame, total_assets: pd.DataFrame, net_profit: pd.DataFrame
) -> np.ndarray:
    """Cross-sectional OLS residual: log(market_cap) ~ 1 + log(total_assets) + log(|net_profit|)."""
    mc = _to_f64(market_cap)
    ta = _to_f64_like(total_assets, market_cap)
    np_arr = _to_f64_like(net_profit, market_cap)
    n_rows, n_cols = mc.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    for t in range(n_rows):
        ok = (
            np.isfinite(mc[t])
            & (mc[t] > 0.0)
            & np.isfinite(ta[t])
            & (ta[t] > 0.0)
            & np.isfinite(np_arr[t])
            & (np.abs(np_arr[t]) > 1e-12)
        )
        n_ok = int(np.sum(ok))
        if n_ok < 3:
            continue
        y = np.log(mc[t, ok])
        x1 = np.log(ta[t, ok])
        if n_ok >= 4:
            x2 = np.log(np.abs(np_arr[t, ok]))
            X = np.column_stack([np.ones(len(y), dtype=np.float64), x1, x2])
        else:
            X = np.column_stack([np.ones(len(y), dtype=np.float64), x1])
        beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        out[t, ok] = y - X @ beta
    return out


def _compute_gs_ivol_60(
    close: pd.DataFrame, market_cap: pd.DataFrame, pb_ratio: pd.DataFrame
) -> pd.DataFrame:
    return _wrap(_ff3_rolling_60(close, market_cap, pb_ratio, mode="ivol"), close)


def _compute_gs_ivr_60(
    close: pd.DataFrame, market_cap: pd.DataFrame, pb_ratio: pd.DataFrame
) -> pd.DataFrame:
    return _wrap(_ff3_rolling_60(close, market_cap, pb_ratio, mode="ivr"), close)


def _compute_value_residual(
    market_cap: pd.DataFrame, total_assets: pd.DataFrame, net_profit: pd.DataFrame
) -> pd.DataFrame:
    return _wrap(_value_residual_arr(market_cap, total_assets, net_profit), market_cap)


def _compute_cs_gs_ivol_60(
    close: pd.DataFrame, market_cap: pd.DataFrame, pb_ratio: pd.DataFrame
) -> pd.DataFrame:
    return _wrap(_cs_zscore_arr(_ff3_rolling_60(close, market_cap, pb_ratio, mode="ivol")), close)


def _compute_cs_gs_ivr_60(
    close: pd.DataFrame, market_cap: pd.DataFrame, pb_ratio: pd.DataFrame
) -> pd.DataFrame:
    return _wrap(_cs_zscore_arr(_ff3_rolling_60(close, market_cap, pb_ratio, mode="ivr")), close)


def _compute_cs_rank_1m(close: pd.DataFrame) -> pd.DataFrame:
    ret_1m = _pct_change_arr(_to_f64(close), 20)
    return _wrap(1.0 - _cs_rank_arr(ret_1m), close)


def _compute_cs_relative_strength(close: pd.DataFrame) -> pd.DataFrame:
    mom_60 = _pct_change_arr(_to_f64(close), 60)
    return _wrap(_cs_zscore_arr(mom_60), close)


def _compute_cs_value_residual(
    market_cap: pd.DataFrame, total_assets: pd.DataFrame, net_profit: pd.DataFrame
) -> pd.DataFrame:
    return _wrap(_cs_zscore_arr(_value_residual_arr(market_cap, total_assets, net_profit)), market_cap)


# ---------------------------------------------------------------------------
# Group 12: stock_network_centrality.py (3)
# ---------------------------------------------------------------------------


def _calc_scc_window(win: np.ndarray) -> np.ndarray:
    """Spatial centrality on (window, n_stocks) returns."""
    arr = np.nan_to_num(win, nan=0.0, posinf=0.0, neginf=0.0)
    std = arr.std(axis=0)
    valid = std > 1e-12
    n = arr.shape[1]
    out = np.full(n, np.nan, dtype=np.float64)
    if int(np.sum(valid)) < 2:
        return out
    sub = arr[:, valid]
    corr = np.corrcoef(sub, rowvar=False)
    m = corr.shape[0]
    sum_corr = np.nansum(corr, axis=1) - np.nan_to_num(np.diag(corr), nan=1.0)
    p_bar = sum_corr / max(m - 1, 1)
    out[valid] = 1.0 / (2.0 * np.maximum(1.0 - p_bar, 1e-6))
    return out


def _calc_tcc_window(win: np.ndarray) -> np.ndarray:
    """Temporal centrality on (window, n_stocks) returns."""
    arr = np.nan_to_num(win, nan=0.0, posinf=0.0, neginf=0.0)
    r_m = np.mean(arr, axis=1, keepdims=True)
    sigma_m = np.std(arr, axis=1, keepdims=True)
    z = (arr - r_m) / np.maximum(sigma_m, 1e-12)
    e_z_sq = np.mean(z * z, axis=0)
    return 1.0 / np.maximum(e_z_sq, 1e-12)


def _network_centrality_arrays(close: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    ret = _pct_change_arr(_to_f64(close), 1)
    n_rows, n_cols = ret.shape
    window = 60
    scc = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    tcc = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    for t in range(window, n_rows):
        win = ret[t - window + 1 : t + 1]
        scc[t] = _calc_scc_window(win)
        tcc[t] = _calc_tcc_window(win)
    return scc, tcc


def _compute_network_scc(close: pd.DataFrame) -> pd.DataFrame:
    scc, _ = _network_centrality_arrays(close)
    return _wrap(scc, close)


def _compute_network_tcc(close: pd.DataFrame) -> pd.DataFrame:
    _, tcc = _network_centrality_arrays(close)
    return _wrap(tcc, close)


def _compute_network_cc(close: pd.DataFrame) -> pd.DataFrame:
    scc, tcc = _network_centrality_arrays(close)
    return _wrap(0.5 * _cs_zscore_arr(scc) + 0.5 * _cs_zscore_arr(tcc), close)


# ---------------------------------------------------------------------------
# Group 13: strategy_a_novel.py (4)
# ---------------------------------------------------------------------------


def _compute_val_pb_amt_corr(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    amount: pd.DataFrame,
    pb_ratio: pd.DataFrame,
) -> pd.DataFrame:
    c, v, a, pb = _to_f64(close), _to_f64_like(volume, close), _to_f64_like(amount, close), _to_f64_like(pb_ratio, close)
    ts_corr = _rolling_corr_arr(c, v, window=10, min_periods=5)
    log_amt = np.log1p(np.maximum(a, 0.0))
    ts_amt_std = _rolling_std_arr(log_amt, window=20, ddof=1, min_periods=10)
    val = _cs_zscore_arr(-pb) + _cs_zscore_arr(-ts_amt_std) + _cs_zscore_arr(-ts_corr)
    return _wrap(_cs_rank_arr(val), close)


def _compute_val_pb_corr_only(
    close: pd.DataFrame, volume: pd.DataFrame, pb_ratio: pd.DataFrame
) -> pd.DataFrame:
    c, v, pb = _to_f64(close), _to_f64_like(volume, close), _to_f64_like(pb_ratio, close)
    ts_corr = _rolling_corr_arr(c, v, window=10, min_periods=5)
    val = _cs_zscore_arr(-pb) + _cs_zscore_arr(-ts_corr)
    return _wrap(_cs_rank_arr(val), close)


def _compute_xa_qvix500_mom10_amt_corr(
    close: pd.DataFrame, volume: pd.DataFrame, amount: pd.DataFrame
) -> pd.DataFrame:
    c, v, a = _to_f64(close), _to_f64_like(volume, close), _to_f64_like(amount, close)
    ret = _pct_change_arr(c, 1)
    finite = np.isfinite(ret)
    cnt = np.sum(finite, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        mkt_ret = np.where(cnt > 0, np.sum(np.where(finite, ret, 0.0), axis=1) / cnt, np.nan)
    rv20 = _rolling_std_arr(mkt_ret[:, None], window=20, ddof=0, min_periods=10)[:, 0] * math.sqrt(252.0)
    ts_mom = c - _shift_arr(c, 10)
    qvix_term = ts_mom * (-rv20[:, None])
    ts_corr = _rolling_corr_arr(c, v, window=10, min_periods=5)
    log_amt = np.log1p(np.maximum(a, 0.0))
    ts_amt_std = _rolling_std_arr(log_amt, window=20, ddof=1, min_periods=10)
    val = _cs_zscore_arr(qvix_term) + _cs_zscore_arr(-ts_amt_std) + _cs_zscore_arr(-ts_corr)
    return _wrap(_cs_rank_arr(val), close)


def _compute_v34a_simple(
    close: pd.DataFrame,
    high: pd.DataFrame,
    low: pd.DataFrame,
    volume: pd.DataFrame,
    circulating_market_cap: pd.DataFrame,
    turnover_rate: pd.DataFrame,
    large_net_inflow: pd.DataFrame,
) -> pd.DataFrame:
    c, h, low_value, v = (
        _to_f64(close),
        _to_f64_like(high, close),
        _to_f64_like(low, close),
        _to_f64_like(volume, close),
    )
    cmv, tr, mf = (
        _to_f64_like(circulating_market_cap, close),
        _to_f64_like(turnover_rate, close),
        _to_f64_like(large_net_inflow, close),
    )
    ts_corr = _rolling_corr_arr(c, v, window=10, min_periods=5)
    narrow = _rolling_mean_arr(_safe_div_arr(h - low_value, c), window=20, min_periods=10)
    ts_mean = _rolling_mean_arr(c, window=60, min_periods=20)
    ts_std = _rolling_std_arr(c, window=60, ddof=0, min_periods=20)
    llr = _safe_div_arr(c - ts_mean, ts_std)
    comp_a = (
        0.40 * _cs_zscore_arr(-ts_corr)
        + 0.30 * _cs_zscore_arr(-narrow)
        + 0.30 * _cs_zscore_arr(-llr)
    )
    val = (
        0.55 * _cs_zscore_arr(comp_a)
        + 0.15 * _cs_zscore_arr(-cmv)
        + 0.15 * _cs_zscore_arr(-tr)
        + 0.15 * _cs_zscore_arr(-mf)
    )
    return _wrap(_cs_rank_arr(val), close)


# ---------------------------------------------------------------------------
# Group 14: top5_composite.py (4)
# ---------------------------------------------------------------------------


def _top5_base_factors(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    pb_ratio: pd.DataFrame,
    market_cap: pd.DataFrame,
) -> tuple[list[np.ndarray], np.ndarray]:
    c, v, pb, mc = _to_f64(close), _to_f64_like(volume, close), _to_f64_like(pb_ratio, close), _to_f64_like(market_cap, close)
    ret = _pct_change_arr(c, 1)
    f1 = _cs_zscore_arr(-_pct_change_arr(c, 20))
    f2 = _cs_zscore_arr(-_rolling_std_arr(ret, window=20, ddof=1, min_periods=10))
    log_pb = np.where(pb > 0.0, np.log(np.where(pb > 0.0, pb, 1.0)), np.nan)
    f3 = _cs_zscore_arr(-log_pb)
    log_mc = np.where(mc > 0.0, np.log(np.where(mc > 0.0, mc, 1.0)), np.nan)
    f4 = _cs_zscore_arr(-log_mc)
    f5 = _cs_zscore_arr(-_rolling_corr_arr(c, v, window=10, min_periods=5))
    return [f1, f2, f3, f4, f5], ret


def _realized_daily_ic(factors: list[np.ndarray], ret: np.ndarray) -> np.ndarray:
    """Causal daily cross-sectional IC between lagged factor f_{t-1} and realized return r_t."""
    n_rows = ret.shape[0]
    k = len(factors)
    ic = np.full((n_rows, k), np.nan, dtype=np.float64)
    for t in range(1, n_rows):
        r_t = ret[t]
        for idx, f_arr in enumerate(factors):
            f_prev = f_arr[t - 1]
            ok = np.isfinite(f_prev) & np.isfinite(r_t)
            if int(np.sum(ok)) < 3:
                continue
            x = f_prev[ok]
            y = r_t[ok]
            dx = x - float(np.mean(x))
            dy = y - float(np.mean(y))
            denom = math.sqrt(float(np.sum(dx * dx) * np.sum(dy * dy)))
            if denom > 1e-12:
                ic[t, idx] = float(np.sum(dx * dy)) / denom
    return ic


def _compute_top5_eq_raw(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    pb_ratio: pd.DataFrame,
    market_cap: pd.DataFrame,
) -> pd.DataFrame:
    factors, _ = _top5_base_factors(close, volume, pb_ratio, market_cap)
    return _wrap(_cs_rank_arr(_nanmean_stack(factors)), close)


def _compute_top5_eq_full_ic(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    pb_ratio: pd.DataFrame,
    market_cap: pd.DataFrame,
) -> pd.DataFrame:
    factors, ret = _top5_base_factors(close, volume, pb_ratio, market_cap)
    ic = _realized_daily_ic(factors, ret)
    n_rows, n_cols = close.shape
    k = len(factors)
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    for t in range(n_rows):
        # Strictly causal expanding-to-date IC mean
        sub_ic = ic[: t + 1]
        signs = np.ones(k, dtype=np.float64)
        for j in range(k):
            v = sub_ic[:, j]
            fin = v[np.isfinite(v)]
            if len(fin) >= 5:
                m = float(np.mean(fin))
                signs[j] = -1.0 if m < 0.0 else 1.0
        row_stack = np.stack([factors[j][t] * signs[j] for j in range(k)], axis=-1)
        fin_r = np.isfinite(row_stack)
        cnt = np.sum(fin_r, axis=-1)
        with np.errstate(divide="ignore", invalid="ignore"):
            out[t] = np.where(cnt > 0, np.sum(np.where(fin_r, row_stack, 0.0), axis=-1) / cnt, np.nan)
    return _wrap(_cs_rank_arr(out), close)


def _compute_top5_eq_rolling(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    pb_ratio: pd.DataFrame,
    market_cap: pd.DataFrame,
) -> pd.DataFrame:
    factors, ret = _top5_base_factors(close, volume, pb_ratio, market_cap)
    ic = _realized_daily_ic(factors, ret)
    ic_mean = _rolling_mean_arr(ic, window=60, min_periods=10)
    n_rows, n_cols = close.shape
    k = len(factors)
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    for t in range(n_rows):
        signs = np.where(np.isfinite(ic_mean[t]) & (ic_mean[t] < 0.0), -1.0, 1.0)
        row_stack = np.stack([factors[j][t] * signs[j] for j in range(k)], axis=-1)
        fin_r = np.isfinite(row_stack)
        cnt = np.sum(fin_r, axis=-1)
        with np.errstate(divide="ignore", invalid="ignore"):
            out[t] = np.where(cnt > 0, np.sum(np.where(fin_r, row_stack, 0.0), axis=-1) / cnt, np.nan)
    return _wrap(_cs_rank_arr(out), close)


def _compute_top5_icw_rolling(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    pb_ratio: pd.DataFrame,
    market_cap: pd.DataFrame,
) -> pd.DataFrame:
    factors, ret = _top5_base_factors(close, volume, pb_ratio, market_cap)
    ic = _realized_daily_ic(factors, ret)
    ic_mean = _rolling_mean_arr(ic, window=60, min_periods=10)
    n_rows, n_cols = close.shape
    k = len(factors)
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    for t in range(n_rows):
        w = np.where(np.isfinite(ic_mean[t]), ic_mean[t], 0.0)
        abs_sum = float(np.sum(np.abs(w)))
        if abs_sum > 1e-12:
            w = w / abs_sum
        else:
            w = np.full(k, 1.0 / k, dtype=np.float64)
        row_stack = np.stack([factors[j][t] for j in range(k)], axis=-1)
        fin_r = np.isfinite(row_stack)
        num = np.sum(np.where(fin_r, row_stack * w[None, :], 0.0), axis=-1)
        den = np.sum(np.where(fin_r, np.abs(w)[None, :], 0.0), axis=-1)
        with np.errstate(divide="ignore", invalid="ignore"):
            out[t] = np.where(den > 1e-12, num / den, np.nan)
    return _wrap(_cs_rank_arr(out), close)


# ---------------------------------------------------------------------------
# Group 15: portfolio_info_asymmetry.py (2)
# ---------------------------------------------------------------------------


def _compute_pin_20(net_inflow: pd.DataFrame, amount: pd.DataFrame) -> pd.DataFrame:
    ni, a = _to_f64(net_inflow), _to_f64_like(amount, net_inflow)
    daily_pin = np.clip(_safe_div_arr(np.abs(ni), np.abs(a)), 0.0, 1.0)
    return _wrap(_rolling_mean_arr(daily_pin, window=20, min_periods=10), net_inflow)


def _compute_order_flow_imbalance_20(
    net_inflow: pd.DataFrame, amount: pd.DataFrame
) -> pd.DataFrame:
    ni, a = _to_f64(net_inflow), _to_f64_like(amount, net_inflow)
    ofi = _safe_div_arr(ni, np.abs(a))
    return _wrap(_rolling_mean_arr(ofi, window=20, min_periods=10), net_inflow)


# ---------------------------------------------------------------------------
# Group 16: Single-factor files (4)
# ---------------------------------------------------------------------------


def _compute_str_salience(close: pd.DataFrame) -> pd.DataFrame:
    ret = _pct_change_arr(_to_f64(close), 1)
    abs_r = np.abs(ret)
    num = _rolling_sum_arr(abs_r * np.sign(ret), window=5, min_periods=5)
    den = _rolling_sum_arr(abs_r, window=5, min_periods=5)
    both = np.isfinite(num) & np.isfinite(den)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(both, np.where(den > 1e-12, num / den, 0.0), np.nan)
    return _wrap(out, close)


def _compute_zt_count_full_a(
    close: pd.DataFrame, pre_close: pd.DataFrame
) -> pd.DataFrame:
    c = _to_f64(close)
    pc = _to_f64_like(pre_close, close)
    cols = [str(col).strip() for col in close.columns]
    keep = np.array(
        [
            not (
                sym.startswith(("688", "689", "4", "8", "92"))
                or (sym[:1] == "3" and not sym.startswith("30"))
            )
            for sym in cols
        ],
        dtype=bool,
    )
    if not np.any(keep):
        any_input_valid = np.any(np.isfinite(c) & np.isfinite(pc) & (pc > 0.0), axis=1)
        counts = np.where(any_input_valid, 0.0, np.nan)
        out = np.broadcast_to(counts[:, None], close.shape).copy()
        return _wrap(out, close)
    c_sub = c[:, keep]
    pc_sub = pc[:, keep]
    kept_cols = [sym for sym, k in zip(cols, keep) if k]
    is_chinext = np.array([sym.startswith("30") for sym in kept_cols], dtype=bool)
    idx_dt = pd.to_datetime(close.index)
    if getattr(idx_dt, "tz", None) is not None:
        idx_dt = idx_dt.tz_convert(None)
    is_post_chinext_reform = np.asarray(idx_dt >= pd.Timestamp("2020-08-24"), dtype=bool)
    thresh = np.where(
        is_post_chinext_reform[:, None] & is_chinext[None, :],
        1.195,
        1.095,
    )
    valid = np.isfinite(c_sub) & np.isfinite(pc_sub) & (pc_sub > 0.0)
    zt = valid & (c_sub >= pc_sub * thresh)
    counts = np.sum(zt, axis=1).astype(np.float64)
    any_valid = np.any(valid, axis=1)
    counts = np.where(any_valid, counts, np.nan)
    out = np.broadcast_to(counts[:, None], close.shape).copy()
    return _wrap(out, close)


def _compute_alpha191_120(
    open_: pd.DataFrame,
    high: pd.DataFrame,
    low: pd.DataFrame,
    volume: pd.DataFrame,
) -> pd.DataFrame:
    o, h, low_value, v = _to_f64(open_), _to_f64_like(high, open_), _to_f64_like(low, open_), _to_f64_like(volume, open_)
    typical = 0.5 * (h + low_value)
    sum_typ = _rolling_sum_arr(typical, window=20, min_periods=20)
    mean_v60 = _rolling_mean_arr(v, window=60, min_periods=60)
    sum_mv = _rolling_sum_arr(mean_v60, window=20, min_periods=20)
    corr_val = _rolling_corr_arr(sum_typ, sum_mv, window=9, min_periods=9)
    rank_corr = _cs_rank_arr(corr_val)
    rank_open_min = _cs_rank_arr(o - _rolling_min_arr(o, window=14, min_periods=14))
    both = np.isfinite(rank_corr) & np.isfinite(rank_open_min)
    out = np.where(both, -1.0 * (rank_corr < rank_open_min).astype(np.float64), np.nan)
    return _wrap(out, open_)


def _compute_strategy_a_composite(
    close: pd.DataFrame,
    amount: pd.DataFrame,
    pe_ratio: pd.DataFrame,
    pb_ratio: pd.DataFrame,
    net_inflow: pd.DataFrame,
) -> pd.DataFrame:
    c, a = _to_f64(close), _to_f64_like(amount, close)
    pe, pb, ni = (
        _to_f64_like(pe_ratio, close),
        _to_f64_like(pb_ratio, close),
        _to_f64_like(net_inflow, close),
    )
    ret = _pct_change_arr(c, 1)
    sharpe_60 = _safe_div_arr(
        _rolling_mean_arr(ret, 60, min_periods=20),
        _rolling_std_arr(ret, 60, ddof=1, min_periods=20),
    )
    dim_quality = 0.5 * _cs_rank_arr(_safe_div_arr(np.ones_like(pe), pe)) + 0.5 * _cs_rank_arr(
        _safe_div_arr(np.ones_like(pb), pb)
    )
    amihud = _rolling_mean_arr(_safe_div_arr(np.abs(ret), np.abs(a)), 20, min_periods=5)
    flow_mom = _rolling_mean_arr(_safe_div_arr(ni, np.abs(a)), 20, min_periods=5)

    r1 = _cs_rank_arr(sharpe_60)
    r2 = _cs_rank_arr(dim_quality)
    r3 = _cs_rank_arr(-amihud)
    r4 = _cs_rank_arr(flow_mom)
    weights = np.array([0.40, 0.30, 0.15, 0.15], dtype=np.float64)
    stack = np.stack([r1, r2, r3, r4], axis=-1)
    fin = np.isfinite(stack)
    num = np.sum(np.where(fin, stack * weights, 0.0), axis=-1)
    den = np.sum(np.where(fin, weights, 0.0), axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(den > 1e-12, num / den, np.nan)
    return _wrap(out, close)


# ---------------------------------------------------------------------------
# Exported 72 canonical FactorSpec tuple
# ---------------------------------------------------------------------------


_INTRADAY_COMPOSITE_BATCH3_FACTORS: tuple[FactorSpec, ...] = (
    # --- intraday_autocorr.py (6) ---
    FactorSpec(
        name="return_autocorr",
        compute=_compute_return_autocorr,
        inputs={"close": "daily.close"},
        lookback=21,
        category="microstructure",
        aliases=("ret_ac1", "收益率自相关"),
        description="Lag-1 autocorrelation of returns over a causal 20-bar window.",
    ),
    FactorSpec(
        name="abs_return_autocorr",
        compute=_compute_abs_return_autocorr,
        inputs={"close": "daily.close"},
        lookback=21,
        category="microstructure",
        aliases=("abs_ret_ac1", "绝对收益自相关"),
        description="Lag-1 autocorrelation of absolute returns over a causal 20-bar window.",
    ),
    FactorSpec(
        name="volatility_clustering",
        compute=_compute_volatility_clustering,
        inputs={"close": "daily.close"},
        lookback=21,
        category="volatility",
        aliases=("vol_cluster", "波动率聚类"),
        description="Lag-1 autocorrelation of squared returns over a causal 20-bar window.",
    ),
    FactorSpec(
        name="half_life",
        compute=_compute_half_life,
        inputs={"close": "daily.close"},
        lookback=21,
        category="microstructure",
        aliases=("mean_rev_halflife", "均值回复半衰期"),
        description="Mean-reversion half-life -ln(2)/ln(phi) from rolling 20-bar AR(1) fit.",
    ),
    FactorSpec(
        name="intraday_high_low_ratio",
        compute=_compute_intraday_high_low_ratio,
        inputs={"high": "daily.high", "low": "daily.low"},
        lookback=0,
        category="microstructure",
        aliases=("intraday_hl_ratio", "日内高低点比"),
        description="Intraday high-to-low price expansion ratio high / low.",
    ),
    FactorSpec(
        name="open_to_high_low",
        compute=_compute_open_to_high_low,
        inputs={"open_": "daily.open", "high": "daily.high", "low": "daily.low"},
        lookback=0,
        category="microstructure",
        aliases=("open_hl_pos", "开盘相对位置"),
        description="Relative position of open within the high-low range (open - low) / (high - low).",
    ),
    # --- intraday_volatility.py (6) ---
    FactorSpec(
        name="realized_variance",
        compute=_compute_realized_variance,
        inputs={"close": "daily.close"},
        lookback=21,
        category="volatility",
        aliases=("realized_var", "已实现方差"),
        description="Realized variance sum(r^2) over a causal 20-bar window.",
    ),
    FactorSpec(
        name="bipower_variation",
        compute=_compute_bipower_variation,
        inputs={"close": "daily.close"},
        lookback=21,
        category="volatility",
        aliases=("bv", "双幂变差"),
        description="Jump-robust bipower variation sqrt(pi/2) * sum(|r_t| * |r_{t-1}|).",
    ),
    FactorSpec(
        name="jump_indicator",
        compute=_compute_jump_indicator,
        inputs={"close": "daily.close"},
        lookback=21,
        category="volatility",
        aliases=("jump_test", "跳跃指示器"),
        description="Price jump component max(RV - BV, 0).",
    ),
    FactorSpec(
        name="jump_ratio",
        compute=_compute_jump_ratio,
        inputs={"close": "daily.close"},
        lookback=21,
        category="volatility",
        aliases=("jump_ratio_intraday", "跳跃占比"),
        description="Share of realized variance attributable to jumps max(RV - BV, 0) / RV.",
    ),
    FactorSpec(
        name="quantile_volatility",
        compute=_compute_quantile_volatility,
        inputs={"close": "daily.close"},
        lookback=21,
        category="volatility",
        aliases=("q_vol", "分位数波动率"),
        description="Non-parametric quantile volatility Q(0.95) - Q(0.05) over 20 bars.",
    ),
    FactorSpec(
        name="intermittency",
        compute=_compute_intermittency,
        inputs={"close": "daily.close"},
        lookback=21,
        category="volatility",
        aliases=("intermittency_index", "间歇性"),
        description="Volatility intermittency index (sum(r^2))^2 / sum(r^4) over 20 bars.",
    ),
    # --- intraday_price_volume.py (5) ---
    FactorSpec(
        name="vwap_deviation",
        compute=_compute_vwap_deviation,
        inputs={
            "close": "daily.close",
            "volume": "daily.volume",
            "amount": "daily.amount",
        },
        lookback=0,
        category="microstructure",
        aliases=("vwap_dev", "量价偏离"),
        description="Close deviation from VWAP: (close - vwap) / vwap.",
    ),
    FactorSpec(
        name="price_impact",
        compute=_compute_price_impact,
        inputs={"close": "daily.close", "volume": "daily.volume"},
        lookback=21,
        category="liquidity",
        aliases=("price_impact_coef", "价格冲击系数"),
        description="20-bar mean price impact |r| / volume.",
    ),
    FactorSpec(
        name="intraday_turnover",
        compute=_compute_intraday_turnover,
        inputs={"volume": "daily.volume"},
        lookback=20,
        category="microstructure",
        aliases=("intraday_to", "日内换手率"),
        description="Relative volume turnover sum(volume) / median(volume) over 20 bars.",
    ),
    FactorSpec(
        name="volume_skewness",
        compute=_compute_volume_skewness,
        inputs={"volume": "daily.volume"},
        lookback=20,
        category="microstructure",
        aliases=("vol_skew", "成交量偏度"),
        description="Rolling 20-bar sample skewness of trading volume.",
    ),
    FactorSpec(
        name="volume_kurtosis",
        compute=_compute_volume_kurtosis,
        inputs={"volume": "daily.volume"},
        lookback=20,
        category="microstructure",
        aliases=("vol_kurt", "成交量峰度"),
        description="Rolling 20-bar Fisher excess kurtosis of trading volume.",
    ),
    # --- intraday_distribution.py (4) ---
    FactorSpec(
        name="intraday_kurtosis",
        compute=_compute_intraday_kurtosis,
        inputs={"close": "daily.close"},
        lookback=21,
        category="microstructure",
        aliases=("intraday_kurt", "日内峰度"),
        description="Rolling 20-bar Fisher excess kurtosis of returns.",
    ),
    FactorSpec(
        name="return_range_ratio",
        compute=_compute_return_range_ratio,
        inputs={"close": "daily.close", "high": "daily.high", "low": "daily.low"},
        lookback=20,
        category="microstructure",
        aliases=("rr_ratio", "涨跌区间比"),
        description="Ratio of close range to high-low range over 20 bars.",
    ),
    FactorSpec(
        name="up_down_ratio",
        compute=_compute_up_down_ratio,
        inputs={"close": "daily.close"},
        lookback=21,
        category="microstructure",
        aliases=("up_down", "上涨下跌比"),
        description="Ratio of positive-return bars to negative-return bars over 20 bars.",
    ),
    FactorSpec(
        name="tail_ratio",
        compute=_compute_tail_ratio,
        inputs={"close": "daily.close"},
        lookback=21,
        category="microstructure",
        aliases=("tail_index", "肥尾比率"),
        description="Tail asymmetry ratio |Q(0.95)| / |Q(0.05)| of returns over 20 bars.",
    ),
    # --- intraday_pattern.py (4) ---
    FactorSpec(
        name="opening_return",
        compute=_compute_opening_return,
        inputs={"open_": "daily.open", "pre_close": "daily.pre_close"},
        lookback=0,
        category="microstructure",
        aliases=("open_ret", "开盘收益率"),
        description="Overnight opening return (open - pre_close) / pre_close.",
    ),
    FactorSpec(
        name="closing_return",
        compute=_compute_closing_return,
        inputs={"open_": "daily.open", "close": "daily.close"},
        lookback=0,
        category="microstructure",
        aliases=("close_ret", "收盘收益率"),
        description="Intraday open-to-close return (close - open) / open.",
    ),
    FactorSpec(
        name="intraday_reversal",
        compute=_compute_intraday_reversal,
        inputs={"close": "daily.close"},
        lookback=20,
        category="microstructure",
        aliases=("intraday_rev", "日内反转"),
        description="Deviation of close from rolling 20-bar median price.",
    ),
    FactorSpec(
        name="midday_return",
        compute=_compute_midday_return,
        inputs={"close": "daily.close", "high": "daily.high", "low": "daily.low"},
        lookback=0,
        category="microstructure",
        aliases=("midday_ret", "午间收益"),
        description="Close return relative to intraday midpoint (high + low) / 2.",
    ),
    # --- intraday.py (2) ---
    FactorSpec(
        name="realized_volatility",
        compute=_compute_realized_volatility,
        inputs={"close": "daily.close"},
        lookback=21,
        category="volatility",
        aliases=("realized_vol", "已实现波动率"),
        description="Annualized 20-bar realized volatility sqrt(sum(r^2)) * sqrt(252/20).",
    ),
    FactorSpec(
        name="intraday_skewness",
        compute=_compute_intraday_skewness,
        inputs={"close": "daily.close"},
        lookback=21,
        category="microstructure",
        aliases=("intraday_skew", "日内偏度"),
        description="Rolling 20-bar sample skewness of returns.",
    ),
    # --- defense_composite.py (8) ---
    FactorSpec(
        name="dividend_stability",
        compute=_compute_dividend_stability,
        inputs={"dv_ttm": "valuation.dv_ttm"},
        lookback=20,
        category="defense_composite",
        aliases=("DIVIDEND_STABILITY",),
        description="Dividend yield stability -CV(dv_ttm, 20d).",
    ),
    FactorSpec(
        name="value_pcf_inv",
        compute=_compute_value_pcf_inv,
        inputs={"pcf_ratio": "valuation.pcf_ratio"},
        lookback=0,
        category="defense_composite",
        aliases=("VALUE_PCF_INV",),
        description="Cash flow yield 1 / pcf_ratio.",
    ),
    FactorSpec(
        name="yoy_eps_q",
        compute=_compute_yoy_eps_q,
        inputs={"eps": "fundamental.eps"},
        lookback=252,
        category="defense_composite",
        aliases=("yoy_eps_q",),
        description="Year-over-year EPS growth rate.",
    ),
    FactorSpec(
        name="yoy_ocfps",
        compute=_compute_yoy_ocfps,
        inputs={
            "operating_cash_flow": "fundamental.operating_cash_flow",
            "market_cap": "valuation.market_cap",
            "close": "daily.close",
        },
        lookback=252,
        category="defense_composite",
        aliases=("yoy_ocfps",),
        description="Year-over-year operating cash flow per share growth rate.",
    ),
    FactorSpec(
        name="growth_composite",
        compute=_compute_growth_composite,
        inputs={
            "eps": "fundamental.eps",
            "net_profit": "fundamental.net_profit",
            "revenue": "fundamental.revenue",
            "operating_cash_flow": "fundamental.operating_cash_flow",
        },
        lookback=252,
        category="defense_composite",
        aliases=("GROWTH_COMPOSITE",),
        description="Equal-weight cross-sectional rank composite of YoY growth metrics.",
    ),
    FactorSpec(
        name="growth_composite_z",
        compute=_compute_growth_composite_z,
        inputs={
            "eps": "fundamental.eps",
            "net_profit": "fundamental.net_profit",
            "revenue": "fundamental.revenue",
            "operating_cash_flow": "fundamental.operating_cash_flow",
        },
        lookback=252,
        category="defense_composite",
        aliases=("GROWTH_COMPOSITE_Z",),
        description="Cross-sectional z-score of growth_composite.",
    ),
    FactorSpec(
        name="macro_composite",
        compute=_compute_macro_composite,
        inputs={"close": "daily.close"},
        lookback=61,
        category="defense_composite",
        aliases=("MACRO_COMPOSITE",),
        description="Defensive macro sensitivity composite combining low market beta and low volatility.",
    ),
    FactorSpec(
        name="macro_composite_z",
        compute=_compute_macro_composite_z,
        inputs={"close": "daily.close"},
        lookback=61,
        category="defense_composite",
        aliases=("MACRO_COMPOSITE_Z",),
        description="Cross-sectional z-score of macro_composite.",
    ),
    # --- portfolio_composite.py (5) ---
    FactorSpec(
        name="defense_score",
        compute=_compute_defense_score,
        inputs={
            "close": "daily.close",
            "pe_ratio": "valuation.pe_ratio",
            "pb_ratio": "valuation.pb_ratio",
        },
        lookback=61,
        category="compound",
        aliases=("防御得分", "DEFENSE"),
        description="Defense composite score combining quality, value, and low volatility.",
    ),
    FactorSpec(
        name="alpha_composite_score",
        compute=_compute_alpha_composite_score,
        inputs={"close": "daily.close", "net_inflow": "money_flow.net_inflow"},
        lookback=61,
        category="compound",
        aliases=("进攻得分", "ALPHA"),
        description="Alpha composite score combining momentum, trend, and money flow.",
    ),
    FactorSpec(
        name="theme_temp_composite",
        compute=_compute_theme_temp_composite,
        inputs={
            "open_": "daily.open",
            "high": "daily.high",
            "low": "daily.low",
            "close": "daily.close",
            "volume": "daily.volume",
        },
        lookback=26,
        category="compound",
        aliases=("题材得分", "THEME"),
        description="Short-term theme temperature composite combining sentiment, CMF, and candlestick cues.",
    ),
    FactorSpec(
        name="smb_composite_score",
        compute=_compute_smb_composite_score,
        inputs={"market_cap": "valuation.market_cap"},
        lookback=0,
        category="compound",
        aliases=("小盘得分", "SMB"),
        description="Small-cap exposure composite rank(-log(market_cap)).",
    ),
    FactorSpec(
        name="growth_composite_score",
        compute=_compute_growth_composite_score,
        inputs={
            "eps": "fundamental.eps",
            "net_profit": "fundamental.net_profit",
            "revenue": "fundamental.revenue",
            "operating_cash_flow": "fundamental.operating_cash_flow",
        },
        lookback=252,
        category="compound",
        aliases=("成长得分",),
        description="Portfolio growth composite score using robust MAD z-scores across YoY fundamentals.",
    ),
    # --- defense_liquidity_ext.py (4) ---
    FactorSpec(
        name="liquidity_amt_per_share",
        compute=_compute_liquidity_amt_per_share,
        inputs={
            "amount": "daily.amount",
            "market_cap": "valuation.market_cap",
            "close": "daily.close",
        },
        lookback=0,
        category="defense_liquidity",
        aliases=("LIQUIDITY_AMT_PER_SHARE",),
        description="Daily trading amount per share: amount / (market_cap / close).",
    ),
    FactorSpec(
        name="liquidity_amt_per_share_ma20",
        compute=_compute_liquidity_amt_per_share_ma20,
        inputs={
            "amount": "daily.amount",
            "market_cap": "valuation.market_cap",
            "close": "daily.close",
        },
        lookback=20,
        category="defense_liquidity",
        aliases=("LIQUIDITY_AMT_PER_SHARE_MA20",),
        description="20-day moving average of liquidity_amt_per_share.",
    ),
    FactorSpec(
        name="liquidity_liq_beta_60",
        compute=_compute_liquidity_liq_beta_60,
        inputs={"volume": "daily.volume", "turnover_rate": "daily.turnover_rate"},
        lookback=61,
        category="defense_liquidity",
        aliases=("LIQUIDITY_LIQ_BETA_60",),
        description="60-day rolling liquidity beta of stock turnover changes against market volume changes.",
    ),
    FactorSpec(
        name="liquidity_liq_beta_120",
        compute=_compute_liquidity_liq_beta_120,
        inputs={"volume": "daily.volume", "turnover_rate": "daily.turnover_rate"},
        lookback=121,
        category="defense_liquidity",
        aliases=("LIQUIDITY_LIQ_BETA_120",),
        description="120-day rolling liquidity beta of stock turnover changes against market volume changes.",
    ),
    # --- defense_sentiment_ext.py (3) ---
    FactorSpec(
        name="sent_vol_ratio",
        compute=_compute_sent_vol_ratio,
        inputs={"close": "daily.close"},
        lookback=21,
        category="defense_sentiment",
        aliases=("SENT_VOL_RATIO",),
        description="Ratio of 20-day stock return volatility to cross-sectional mean volatility.",
    ),
    FactorSpec(
        name="sent_adv_ratio",
        compute=_compute_sent_adv_ratio,
        inputs={"close": "daily.close"},
        lookback=1,
        category="defense_sentiment",
        aliases=("SENT_ADV_RATIO",),
        description="Cross-sectional advance ratio (fraction of stocks with positive daily return).",
    ),
    FactorSpec(
        name="sent_adv_ma5",
        compute=_compute_sent_adv_ma5,
        inputs={"close": "daily.close"},
        lookback=6,
        category="defense_sentiment",
        aliases=("SENT_ADV_MA5",),
        description="5-day moving average of the market advance ratio.",
    ),
    # --- cross_sectional_transforms.py (3) + cs_* (5) ---
    FactorSpec(
        name="gs_ivol_60",
        compute=_compute_gs_ivol_60,
        inputs={
            "close": "daily.close",
            "market_cap": "valuation.market_cap",
            "pb_ratio": "valuation.pb_ratio",
        },
        lookback=61,
        category="cross_sectional",
        aliases=("gs_ivol_60",),
        description="60-day FF3 idiosyncratic return volatility (residual std).",
    ),
    FactorSpec(
        name="gs_ivr_60",
        compute=_compute_gs_ivr_60,
        inputs={
            "close": "daily.close",
            "market_cap": "valuation.market_cap",
            "pb_ratio": "valuation.pb_ratio",
        },
        lookback=61,
        category="cross_sectional",
        aliases=("gs_ivr_60",),
        description="60-day FF3 idiosyncratic volatility ratio (1 - R^2).",
    ),
    FactorSpec(
        name="value_residual",
        compute=_compute_value_residual,
        inputs={
            "market_cap": "valuation.market_cap",
            "total_assets": "fundamental.total_assets",
            "net_profit": "fundamental.net_profit",
        },
        lookback=0,
        category="cross_sectional",
        aliases=("value_residual",),
        description="Cross-sectional OLS residual of log(market_cap) on log(total_assets) and log(|net_profit|).",
    ),
    FactorSpec(
        name="cs_gs_ivol_60",
        compute=_compute_cs_gs_ivol_60,
        inputs={
            "close": "daily.close",
            "market_cap": "valuation.market_cap",
            "pb_ratio": "valuation.pb_ratio",
        },
        lookback=61,
        category="cross_sectional",
        aliases=(),
        description="Cross-sectional z-score of 60-day FF3 idiosyncratic volatility.",
    ),
    FactorSpec(
        name="cs_gs_ivr_60",
        compute=_compute_cs_gs_ivr_60,
        inputs={
            "close": "daily.close",
            "market_cap": "valuation.market_cap",
            "pb_ratio": "valuation.pb_ratio",
        },
        lookback=61,
        category="cross_sectional",
        aliases=(),
        description="Cross-sectional z-score of 60-day FF3 idiosyncratic volatility ratio.",
    ),
    FactorSpec(
        name="cs_rank_1m",
        compute=_compute_cs_rank_1m,
        inputs={"close": "daily.close"},
        lookback=20,
        category="cross_sectional",
        aliases=(),
        description="Cross-sectional inverted percentile rank of 20-day return.",
    ),
    FactorSpec(
        name="cs_relative_strength",
        compute=_compute_cs_relative_strength,
        inputs={"close": "daily.close"},
        lookback=60,
        category="cross_sectional",
        aliases=(),
        description="Cross-sectional z-score of 60-day price momentum.",
    ),
    FactorSpec(
        name="cs_value_residual",
        compute=_compute_cs_value_residual,
        inputs={
            "market_cap": "valuation.market_cap",
            "total_assets": "fundamental.total_assets",
            "net_profit": "fundamental.net_profit",
        },
        lookback=0,
        category="cross_sectional",
        aliases=(),
        description="Cross-sectional z-score of value_residual.",
    ),
    # --- stock_network_centrality.py (3) ---
    FactorSpec(
        name="network_scc",
        compute=_compute_network_scc,
        inputs={"close": "daily.close"},
        lookback=61,
        category="cross_sectional",
        aliases=("SCC",),
        description="60-day rolling spatial network centrality 1 / (2 * (1 - mean_corr)).",
    ),
    FactorSpec(
        name="network_tcc",
        compute=_compute_network_tcc,
        inputs={"close": "daily.close"},
        lookback=61,
        category="cross_sectional",
        aliases=("TCC",),
        description="60-day rolling temporal network centrality 1 / E[z^2].",
    ),
    FactorSpec(
        name="network_cc",
        compute=_compute_network_cc,
        inputs={"close": "daily.close"},
        lookback=61,
        category="cross_sectional",
        aliases=("CC",),
        description="Composite stock network centrality 0.5 * z(SCC) + 0.5 * z(TCC).",
    ),
    # --- strategy_a_novel.py (4) ---
    FactorSpec(
        name="val_pb_amt_corr",
        compute=_compute_val_pb_amt_corr,
        inputs={
            "close": "daily.close",
            "volume": "daily.volume",
            "amount": "daily.amount",
            "pb_ratio": "valuation.pb_ratio",
        },
        lookback=20,
        category="strategy_a_novel",
        aliases=("VAL_PB_AMT_CORR",),
        description="Cross-sectional rank of low PB + amount stability + price-volume decorrelation.",
    ),
    FactorSpec(
        name="val_pb_corr_only",
        compute=_compute_val_pb_corr_only,
        inputs={
            "close": "daily.close",
            "volume": "daily.volume",
            "pb_ratio": "valuation.pb_ratio",
        },
        lookback=10,
        category="strategy_a_novel",
        aliases=("VAL_PB_CORR_ONLY",),
        description="Cross-sectional rank of low PB + price-volume decorrelation.",
    ),
    FactorSpec(
        name="xa_qvix500_mom10_amt_corr",
        compute=_compute_xa_qvix500_mom10_amt_corr,
        inputs={
            "close": "daily.close",
            "volume": "daily.volume",
            "amount": "daily.amount",
        },
        lookback=21,
        category="strategy_a_novel",
        aliases=("XA_QVIX500_MOM10_AMT_CORR",),
        description="Cross-asset market vol regime times 10d momentum plus amount stability and price-volume decorrelation.",
    ),
    FactorSpec(
        name="v34a_simple",
        compute=_compute_v34a_simple,
        inputs={
            "close": "daily.close",
            "high": "daily.high",
            "low": "daily.low",
            "volume": "daily.volume",
            "circulating_market_cap": "valuation.circulating_market_cap",
            "turnover_rate": "daily.turnover_rate",
            "large_net_inflow": "money_flow.large_net_inflow",
        },
        lookback=60,
        category="strategy_a_novel",
        aliases=("V34A_SIMPLE",),
        description="Strategy A V34a simple composite of narrow range, low price level, price-volume decorrelation, size, turnover, and outflow.",
    ),
    # --- top5_composite.py (4) ---
    FactorSpec(
        name="top5_eq_raw",
        compute=_compute_top5_eq_raw,
        inputs={
            "close": "daily.close",
            "volume": "daily.volume",
            "pb_ratio": "valuation.pb_ratio",
            "market_cap": "valuation.market_cap",
        },
        lookback=21,
        category="compound",
        aliases=(),
        description="Top-5 equal-weight multi-factor composite without sign correction.",
    ),
    FactorSpec(
        name="top5_eq_full_ic",
        compute=_compute_top5_eq_full_ic,
        inputs={
            "close": "daily.close",
            "volume": "daily.volume",
            "pb_ratio": "valuation.pb_ratio",
            "market_cap": "valuation.market_cap",
        },
        lookback=61,
        category="compound",
        aliases=(),
        description="Top-5 equal-weight composite with causal expanding-to-date IC sign detection.",
    ),
    FactorSpec(
        name="top5_eq_rolling",
        compute=_compute_top5_eq_rolling,
        inputs={
            "close": "daily.close",
            "volume": "daily.volume",
            "pb_ratio": "valuation.pb_ratio",
            "market_cap": "valuation.market_cap",
        },
        lookback=81,
        category="compound",
        aliases=(),
        description="Top-5 equal-weight composite with 60-day rolling walk-forward IC sign.",
    ),
    FactorSpec(
        name="top5_icw_rolling",
        compute=_compute_top5_icw_rolling,
        inputs={
            "close": "daily.close",
            "volume": "daily.volume",
            "pb_ratio": "valuation.pb_ratio",
            "market_cap": "valuation.market_cap",
        },
        lookback=81,
        category="compound",
        aliases=(),
        description="Top-5 IC-weighted composite using 60-day rolling walk-forward IC weights.",
    ),
    # --- portfolio_info_asymmetry.py (2) ---
    FactorSpec(
        name="pin_20",
        compute=_compute_pin_20,
        inputs={"net_inflow": "money_flow.net_inflow", "amount": "daily.amount"},
        lookback=20,
        category="microstructure",
        aliases=("PIN20日", "pin20"),
        description="20-day rolling Easley-O'Hara PIN proxy |net_inflow| / amount.",
    ),
    FactorSpec(
        name="order_flow_imbalance_20",
        compute=_compute_order_flow_imbalance_20,
        inputs={"net_inflow": "money_flow.net_inflow", "amount": "daily.amount"},
        lookback=20,
        category="microstructure",
        aliases=("订单流不平衡20", "ofi_20"),
        description="20-day rolling order flow imbalance net_inflow / amount.",
    ),
    # --- Single-factor files (4) ---
    FactorSpec(
        name="str_salience",
        compute=_compute_str_salience,
        inputs={"close": "daily.close"},
        lookback=6,
        category="salience",
        aliases=("STR", "凸显性因子", "salience_theory"),
        description="Salience Theory Ratio sum(|r| * sign(r)) / sum(|r|) over a 5-day window.",
    ),
    FactorSpec(
        name="zt_count_full_a",
        compute=_compute_zt_count_full_a,
        inputs={"close": "daily.close", "pre_close": "daily.pre_close"},
        lookback=0,
        category="market_breadth",
        aliases=("ZT_COUNT_FULL_A",),
        description="Full A-share limit-up stock count (close >= 1.095 * pre_close, excluding 688/4/8 prefixes).",
    ),
    FactorSpec(
        name="alpha191_120",
        compute=_compute_alpha191_120,
        inputs={
            "open_": "daily.open",
            "high": "daily.high",
            "low": "daily.low",
            "volume": "daily.volume",
        },
        lookback=86,
        category="alpha191",
        aliases=("alpha191_120",),
        description="Alpha191 #120: -1 * (rank(corr(sum((high+low)/2, 20), sum(mean(volume, 60), 20), 9)) < rank(open - min(open, 14))).",
    ),
    FactorSpec(
        name="strategy_a_composite",
        compute=_compute_strategy_a_composite,
        inputs={
            "close": "daily.close",
            "amount": "daily.amount",
            "pe_ratio": "valuation.pe_ratio",
            "pb_ratio": "valuation.pb_ratio",
            "net_inflow": "money_flow.net_inflow",
        },
        lookback=61,
        category="strategy_a",
        aliases=("STRATEGY_A",),
        description="Strategy A top-level weighted rank composite: profitability (40%), quality (30%), inverse Amihud (15%), net flow momentum (15%).",
    ),
)

__all__ = ["_INTRADAY_COMPOSITE_BATCH3_FACTORS"]
