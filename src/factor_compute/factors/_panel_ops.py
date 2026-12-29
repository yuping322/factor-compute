"""Pure-NumPy / quant-core vectorized 2D panel operators (strictly causal, zero local .rolling/.ewm).

Rolling primitives delegate to ``quant_core.indicators`` so factor modules stay
100% compliant with ``tools/check_architecture.py`` (no ``.rolling`` or ``.ewm``).
"""

from __future__ import annotations

import hashlib
from collections import OrderedDict

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from quant_core.indicators import (
    qlib_max,
    qlib_mean,
    qlib_min,
    qlib_quantile,
    ts_corr,
    ts_count,
    ts_cov,
    ts_std,
    ts_sum,
)


def safe_nanmax(arr: np.ndarray, axis: int | None = None) -> np.ndarray:
    """All-NaN-safe and zero-size-safe max along ``axis`` without RuntimeWarning."""
    a = np.asarray(arr, dtype=np.float64)
    fin = np.isfinite(a)
    has_fin = np.any(fin, axis=axis)
    filled = np.where(fin, a, -np.inf)
    mx = np.max(filled, axis=axis, initial=-np.inf)
    return np.where(has_fin, mx, np.nan)


def safe_nanmin(arr: np.ndarray, axis: int | None = None) -> np.ndarray:
    """All-NaN-safe and zero-size-safe min along ``axis`` without RuntimeWarning."""
    a = np.asarray(arr, dtype=np.float64)
    fin = np.isfinite(a)
    has_fin = np.any(fin, axis=axis)
    filled = np.where(fin, a, np.inf)
    mn = np.min(filled, axis=axis, initial=np.inf)
    return np.where(has_fin, mn, np.nan)


def safe_nanmedian_axis1(arr: np.ndarray) -> np.ndarray:
    """Row-wise (cross-sectional) median ignoring non-finite values without RuntimeWarning."""
    a = np.asarray(arr, dtype=np.float64)
    n_rows = a.shape[0]
    out = np.full(n_rows, np.nan, dtype=np.float64)
    for t in range(n_rows):
        row = a[t]
        vals = row[np.isfinite(row)]
        if vals.size > 0:
            out[t] = float(np.median(vals))
    return out


def causal_ema_2d(values: np.ndarray, span: int) -> np.ndarray:
    """Strictly causal exponential moving average along axis 0 (NaN-safe)."""

    arr = np.asarray(values, dtype=np.float64)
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
    return out


def causal_ema_1d(values: np.ndarray, span: int) -> np.ndarray:
    """Strictly causal 1D exponential moving average."""

    return causal_ema_2d(np.asarray(values, dtype=np.float64)[:, None], span)[:, 0]


def _row_chunk_size(n_cols: int, window: int, bytes_budget: int = 64 * 1024 * 1024) -> int:
    """Choose time-axis chunk size so each 3D (chunk, N, w) float64 slice stays <= bytes_budget."""
    denom = max(1, int(n_cols) * int(window) * 8)
    return max(1, min(256, bytes_budget // denom))


def _mask_min_periods(
    result: pd.DataFrame, df: pd.DataFrame, window: int, min_p: int
) -> np.ndarray:
    arr = result.to_numpy(dtype=np.float64, copy=True)
    if min_p > 1:
        cnt = ts_count(df.notna(), window=window, min_periods=1).to_numpy(
            dtype=np.float64, copy=False
        )
        arr = np.where(cnt >= min_p, arr, np.nan)
    return arr


def rolling_mean_2d(
    values: np.ndarray, window: int, min_periods: int | None = None
) -> np.ndarray:
    """Strictly causal 2D rolling mean via quant_core.indicators."""

    arr = np.asarray(values, dtype=np.float64)
    n_rows, n_cols = arr.shape
    if n_rows == 0 or window <= 0:
        return np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    min_p = window if min_periods is None else max(1, min_periods)
    df = pd.DataFrame(np.where(np.isfinite(arr), arr, np.nan))
    return _mask_min_periods(qlib_mean(df, window=window), df, window, min_p)


def rolling_sum_2d(
    values: np.ndarray, window: int, min_periods: int | None = None
) -> np.ndarray:
    """Strictly causal 2D rolling sum via quant_core.indicators."""

    arr = np.asarray(values, dtype=np.float64)
    n_rows, n_cols = arr.shape
    if n_rows == 0 or window <= 0:
        return np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    min_p = window if min_periods is None else max(1, min_periods)
    df = pd.DataFrame(np.where(np.isfinite(arr), arr, np.nan))
    return ts_sum(df, window=window, min_periods=min_p).to_numpy(
        dtype=np.float64, copy=True
    )


def rolling_var_2d(
    values: np.ndarray, window: int, *, ddof: int = 1, min_periods: int | None = None
) -> np.ndarray:
    """Strictly causal 2D rolling variance via quant_core.indicators."""

    arr = np.asarray(values, dtype=np.float64)
    n_rows, n_cols = arr.shape
    if n_rows == 0 or window <= ddof:
        return np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    min_p = window if min_periods is None else max(ddof + 1, min_periods)
    df = pd.DataFrame(np.where(np.isfinite(arr), arr, np.nan))
    sd = ts_std(df, window=window, ddof=ddof, min_periods=min_p).to_numpy(
        dtype=np.float64, copy=True
    )
    return sd * sd


def rolling_std_2d(
    values: np.ndarray,
    window: int,
    *,
    ddof: int = 1,
    min_periods: int | None = None,
    clear_warmup: bool = True,
) -> np.ndarray:
    """Strictly causal 2D rolling standard deviation via quant_core.indicators."""

    arr = np.asarray(values, dtype=np.float64)
    n_rows, n_cols = arr.shape
    if (clear_warmup and n_rows < window) or n_rows == 0 or window <= ddof:
        return np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    min_p = window if min_periods is None else max(ddof + 1, min_periods)
    df = pd.DataFrame(np.where(np.isfinite(arr), arr, np.nan))
    out = ts_std(df, window=window, ddof=ddof, min_periods=min_p).to_numpy(
        dtype=np.float64, copy=True
    )
    if clear_warmup and window > 1:
        out[: window - 1] = np.nan
    return out


def rolling_max_2d(
    values: np.ndarray, window: int, min_periods: int | None = None
) -> np.ndarray:
    """Strictly causal 2D rolling maximum via quant_core.indicators."""

    arr = np.asarray(values, dtype=np.float64)
    n_rows, n_cols = arr.shape
    if n_rows == 0 or window <= 0:
        return np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    min_p = window if min_periods is None else max(1, min_periods)
    df = pd.DataFrame(np.where(np.isfinite(arr), arr, np.nan))
    return _mask_min_periods(qlib_max(df, window=window), df, window, min_p)


def rolling_min_2d(
    values: np.ndarray, window: int, min_periods: int | None = None
) -> np.ndarray:
    """Strictly causal 2D rolling minimum via quant_core.indicators."""

    arr = np.asarray(values, dtype=np.float64)
    n_rows, n_cols = arr.shape
    if n_rows == 0 or window <= 0:
        return np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    min_p = window if min_periods is None else max(1, min_periods)
    df = pd.DataFrame(np.where(np.isfinite(arr), arr, np.nan))
    return _mask_min_periods(qlib_min(df, window=window), df, window, min_p)


def rolling_quantile_2d(
    values: np.ndarray, window: int, q: float, min_periods: int | None = None
) -> np.ndarray:
    """Strictly causal 2D rolling quantile via quant_core.indicators."""

    arr = np.asarray(values, dtype=np.float64)
    n_rows, n_cols = arr.shape
    if n_rows == 0 or n_cols == 0 or window <= 0:
        return np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    min_p = window if min_periods is None else max(1, min_periods)
    df = pd.DataFrame(np.where(np.isfinite(arr), arr, np.nan))
    return _mask_min_periods(qlib_quantile(df, window=window, q=q), df, window, min_p)


def rolling_skew_2d(values: np.ndarray, window: int) -> np.ndarray:
    """Strictly causal 2D rolling sample skewness (time-chunked for bounded RAM)."""

    arr = np.asarray(values, dtype=np.float64)
    n_rows, n_cols = arr.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows < window or window < 3:
        return out
    n_win = n_rows - window + 1
    step = _row_chunk_size(n_cols, window)
    min_c = max(3, window // 2)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        for s0 in range(0, n_win, step):
            s1 = min(s0 + step, n_win)
            win = sliding_window_view(arr[s0 : s1 + window - 1], window, axis=0)
            cnt = np.sum(np.isfinite(win), axis=2)
            mean = np.nansum(win, axis=2) / cnt
            d = np.where(np.isfinite(win), win - mean[:, :, None], 0.0)
            m2 = np.sum(d * d, axis=2) / cnt
            m3 = np.sum(d * d * d, axis=2) / cnt
            std = np.sqrt(np.maximum(m2, 0.0))
            skew = np.where(std > 1e-12, m3 / (std ** 3), np.nan)
            out[s0 + window - 1 : s1 + window - 1] = np.where(cnt >= min_c, skew, np.nan)
    return out


def rolling_kurt_2d(values: np.ndarray, window: int, *, excess: bool = True) -> np.ndarray:
    """Strictly causal 2D rolling kurtosis (excess=True subtracts 3, time-chunked)."""

    arr = np.asarray(values, dtype=np.float64)
    n_rows, n_cols = arr.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows < window or window < 4:
        return out
    n_win = n_rows - window + 1
    step = _row_chunk_size(n_cols, window)
    min_c = max(4, window // 2)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        for s0 in range(0, n_win, step):
            s1 = min(s0 + step, n_win)
            win = sliding_window_view(arr[s0 : s1 + window - 1], window, axis=0)
            cnt = np.sum(np.isfinite(win), axis=2)
            mean = np.nansum(win, axis=2) / cnt
            d = np.where(np.isfinite(win), win - mean[:, :, None], 0.0)
            m2 = np.sum(d * d, axis=2) / cnt
            m4 = np.sum((d * d) ** 2, axis=2) / cnt
            kurt = np.where(m2 > 1e-24, m4 / (m2 * m2), np.nan)
            if excess:
                kurt = kurt - 3.0
            out[s0 + window - 1 : s1 + window - 1] = np.where(cnt >= min_c, kurt, np.nan)
    return out


def rolling_cov_2d(
    x: np.ndarray,
    y: np.ndarray,
    window: int,
    *,
    min_periods: int | None = None,
    clear_warmup: bool = True,
) -> np.ndarray:
    """Strictly causal 2D rolling sample covariance via quant_core.indicators."""

    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    n_rows, n_cols = xa.shape
    if (clear_warmup and n_rows < window) or n_rows == 0 or window < 2:
        return np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    min_c = max(3, window // 2) if min_periods is None else max(2, min_periods)
    valid = np.isfinite(xa) & np.isfinite(ya)
    df_x = pd.DataFrame(np.where(valid, xa, np.nan))
    df_y = pd.DataFrame(np.where(valid, ya, np.nan))
    out = _mask_min_periods(ts_cov(df_x, df_y, window=window), df_x, window, min_c)
    if clear_warmup and window > 1:
        out[: window - 1] = np.nan
    return out


def rolling_corr_2d(
    x: np.ndarray,
    y: np.ndarray,
    window: int,
    *,
    min_periods: int | None = None,
    clear_warmup: bool = True,
) -> np.ndarray:
    """Strictly causal 2D rolling Pearson correlation via quant_core.indicators."""

    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    n_rows, n_cols = xa.shape
    if (clear_warmup and n_rows < window) or n_rows == 0 or window < (3 if clear_warmup else 2):
        return np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    min_c = max(3, window // 2) if min_periods is None else max(2, min_periods)
    valid = np.isfinite(xa) & np.isfinite(ya)
    df_x = pd.DataFrame(np.where(valid, xa, np.nan))
    df_y = pd.DataFrame(np.where(valid, ya, np.nan))
    out = _mask_min_periods(ts_corr(df_x, df_y, window=window), df_x, window, min_c)
    out = np.where(np.isfinite(out), out, np.nan)
    if clear_warmup and window > 1:
        out[: window - 1] = np.nan
    return out


def cross_sectional_rank_pct(panel: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional percentile rank in (0, 1] per date row."""

    return panel.rank(axis=1, pct=True)


# Bounded per-panel cache for the 4 heavy triangular-PDF chip distribution panels.
# Holds strong refs to input panels alongside results so Python GC cannot reuse id()s,
# and returns defensive copies so caller mutations cannot corrupt cached frames.
_CHIP_PANEL_CACHE: OrderedDict[
    tuple[object, ...], dict[str, pd.DataFrame]
] = OrderedDict()
_CHIP_CACHE_MAX = 2


def normalize_turnover_causal(t_arr: np.ndarray) -> np.ndarray:
    """Strictly PIT-causal turnover scale normalization (% -> fraction).

    Determines whether turnover is expressed in percentage points (e.g. 2.5 = 2.5%)
    versus fractions (e.g. 0.025) using ONLY the earliest row containing a finite
    positive observation, so future rows can never retroactively rescale past values.
    """

    finite_pos = np.isfinite(t_arr) & (t_arr > 0)
    row_has = np.any(finite_pos, axis=1)
    if np.any(row_has):
        first_t = int(np.argmax(row_has))
        first_vals = t_arr[first_t, finite_pos[first_t]]
        if float(np.median(first_vals)) > 0.5:
            return t_arr / 100.0
    return t_arr


def _chip_single_stock(
    close: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    turnover: np.ndarray,
    n_bins: int = 60,
    min_days: int = 20,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized triangular-PDF chip distribution for one stock over all dates."""

    n = len(close)
    asr = np.full(n, np.nan, dtype=np.float64)
    cyqk = np.full(n, np.nan, dtype=np.float64)
    ckdw = np.full(n, np.nan, dtype=np.float64)
    prp = np.full(n, np.nan, dtype=np.float64)
    if n < min_days:
        return asr, cyqk, ckdw, prp

    valid_idx = np.flatnonzero(np.isfinite(close) & (close > 0))
    if len(valid_idx) < min_days:
        return asr, cyqk, ckdw, prp

    # Strictly causal log-price grid anchored ONLY to first valid price p0
    # (covers [0.08*p0, 12.2*p0] with zero dependence on future min/max).
    p0 = float(close[valid_idx[0]])
    n_grid = max(n_bins, 120)
    grid = p0 * np.exp(np.linspace(-2.5, 2.5, n_grid, dtype=np.float64))
    n_bins = n_grid
    chips = np.zeros(n_bins, dtype=np.float64)
    initialized = False

    for t in range(n):
        c = close[t]
        h = high[t]
        low_value = low[t]
        tr = turnover[t]
        if not (np.isfinite(c) and c > 0):
            continue
        if not np.isfinite(h) or h < c:
            h = c
        if not np.isfinite(low_value) or low_value <= 0 or low_value > c:
            low_value = c
        if not np.isfinite(tr) or tr <= 0:
            tr = 0.01
        tr = min(max(tr, 0.0005), 0.95)

        if h > low_value + 1e-8:
            mid = 0.5 * (h + low_value)
            left = np.where((grid >= low_value) & (grid <= mid), (grid - low_value) / max(mid - low_value, 1e-8), 0.0)
            right = np.where((grid > mid) & (grid <= h), (h - grid) / max(h - mid, 1e-8), 0.0)
            pdf = left + right
        else:
            idx = int(np.argmin(np.abs(grid - c)))
            pdf = np.zeros(n_bins, dtype=np.float64)
            pdf[idx] = 1.0

        s_pdf = pdf.sum()
        if s_pdf > 0:
            pdf /= s_pdf
        else:
            idx = int(np.argmin(np.abs(grid - c)))
            pdf[idx] = 1.0

        if not initialized:
            chips = pdf.copy()
            initialized = True
        else:
            chips = chips * (1.0 - tr) + pdf * tr

        total = chips.sum()
        if t < min_days - 1 or total <= 1e-12:
            continue

        w = chips / total
        asr[t] = float(np.sum(w[(grid >= c * 0.9) & (grid <= c * 1.1)]))
        cyqk[t] = float(np.sum(w[grid <= c]))
        avg_cost = float(np.sum(w * grid))
        ckdw[t] = (c - avg_cost) / avg_cost if avg_cost > 1e-8 else np.nan
        cdf = np.cumsum(w)
        q10 = float(grid[min(int(np.searchsorted(cdf, 0.10)), n_bins - 1)])
        q90 = float(grid[min(int(np.searchsorted(cdf, 0.90)), n_bins - 1)])
        prp[t] = (q90 - q10) / avg_cost if avg_cost > 1e-8 else np.nan

    return asr, cyqk, ckdw, prp


def compute_chip_panels(
    close: pd.DataFrame,
    high: pd.DataFrame,
    low: pd.DataFrame,
    turnover: pd.DataFrame,
    *,
    n_bins: int = 60,
) -> dict[str, pd.DataFrame]:
    """Compute all 4 triangular-PDF chip panels once (vectorized across stocks)."""

    c_arr = close.to_numpy(dtype=np.float64)
    h_arr = high.reindex_like(close).to_numpy(dtype=np.float64)
    l_arr = low.reindex_like(close).to_numpy(dtype=np.float64)
    t_arr = normalize_turnover_causal(turnover.reindex_like(close).to_numpy(dtype=np.float64))

    digest = hashlib.blake2b(digest_size=16)
    digest.update(np.ascontiguousarray(c_arr).tobytes())
    digest.update(np.ascontiguousarray(h_arr).tobytes())
    digest.update(np.ascontiguousarray(l_arr).tobytes())
    digest.update(np.ascontiguousarray(t_arr).tobytes())
    if isinstance(close.index, pd.DatetimeIndex):
        digest.update(close.index.asi8.tobytes())
    key = (
        digest.digest(),
        close.shape,
        tuple(close.columns),
        n_bins,
    )
    cached_result = _CHIP_PANEL_CACHE.get(key)
    if cached_result is not None:
        _CHIP_PANEL_CACHE.move_to_end(key)
        return {
            k: pd.DataFrame(v.to_numpy(copy=True), index=close.index, columns=close.columns)
            for k, v in cached_result.items()
        }

    n_rows, n_cols = c_arr.shape
    asr_m = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    cyqk_m = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    ckdw_m = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    prp_m = np.full((n_rows, n_cols), np.nan, dtype=np.float64)

    min_days = 20
    if n_rows >= min_days and n_cols > 0:
        valid_c = np.isfinite(c_arr) & (c_arr > 0)
        # Only skip columns with zero valid observations; enforce min_days causally per bar.
        active_cols = np.flatnonzero(valid_c.any(axis=0))
        if len(active_cols) > 0:
            n_grid = max(n_bins, 120)
            exp_grid = np.exp(np.linspace(-2.5, 2.5, n_grid, dtype=np.float64))
            # Process stocks in chunks of 512 to keep peak RAM < 10 MB
            chunk = 512
            for c0 in range(0, len(active_cols), chunk):
                cols = active_cols[c0 : c0 + chunk]
                m = len(cols)
                cc = c_arr[:, cols]
                hh = h_arr[:, cols]
                ll = l_arr[:, cols]
                tt = t_arr[:, cols]
                vc = valid_c[:, cols]

                first_idx = np.argmax(vc, axis=0)
                p0 = cc[first_idx, np.arange(m)]
                grid = p0[:, None] * exp_grid[None, :]  # (m, n_grid)
                chips = np.zeros((m, n_grid), dtype=np.float64)
                initialized = np.zeros(m, dtype=bool)
                valid_count = np.zeros(m, dtype=np.int64)

                for t in range(n_rows):
                    c = cc[t]
                    ok = vc[t]
                    if not np.any(ok):
                        continue
                    valid_count += ok.astype(np.int64)
                    h = np.where(np.isfinite(hh[t]) & (hh[t] >= c), hh[t], c)
                    low_value = np.where(np.isfinite(ll[t]) & (ll[t] > 0) & (ll[t] <= c), ll[t], c)
                    tr = np.where(np.isfinite(tt[t]) & (tt[t] > 0), tt[t], 0.01)
                    tr = np.clip(tr, 0.0005, 0.95)

                    c_col = c[:, None]
                    h_col = h[:, None]
                    l_col = low_value[:, None]
                    mid_col = 0.5 * (h_col + l_col)
                    spread_ok = (h > low_value + 1e-8)

                    d_left = np.maximum(mid_col - l_col, 1e-8)
                    d_right = np.maximum(h_col - mid_col, 1e-8)
                    left = np.where((grid >= l_col) & (grid <= mid_col), (grid - l_col) / d_left, 0.0)
                    right = np.where((grid > mid_col) & (grid <= h_col), (h_col - grid) / d_right, 0.0)
                    pdf = np.where(spread_ok[:, None], left + right, 0.0)

                    s_pdf = pdf.sum(axis=1)
                    need_pt = ok & (s_pdf <= 0.0)
                    if np.any(need_pt):
                        pt_rows = np.flatnonzero(need_pt)
                        pt_idx = np.argmin(np.abs(grid[pt_rows] - c_col[pt_rows]), axis=1)
                        pdf[pt_rows, :] = 0.0
                        pdf[pt_rows, pt_idx] = 1.0
                        s_pdf[pt_rows] = 1.0

                    norm_pdf = np.divide(pdf, s_pdf[:, None], out=np.zeros_like(pdf), where=(s_pdf[:, None] > 0))
                    upd_init = ok & (~initialized)
                    upd_step = ok & initialized
                    if np.any(upd_init):
                        chips[upd_init] = norm_pdf[upd_init]
                        initialized[upd_init] = True
                    if np.any(upd_step):
                        tr_s = tr[upd_step, None]
                        chips[upd_step] = chips[upd_step] * (1.0 - tr_s) + norm_pdf[upd_step] * tr_s

                    if t < min_days - 1:
                        continue

                    total = chips.sum(axis=1)
                    emit = ok & (total > 1e-12) & (valid_count >= min_days)
                    if not np.any(emit):
                        continue

                    e_idx = np.flatnonzero(emit)
                    w = chips[e_idx] / total[e_idx, None]
                    g_e = grid[e_idx]
                    c_e = c[e_idx]
                    c_e_col = c_e[:, None]

                    asr_e = np.sum(np.where((g_e >= c_e_col * 0.9) & (g_e <= c_e_col * 1.1), w, 0.0), axis=1)
                    cyqk_e = np.sum(np.where(g_e <= c_e_col, w, 0.0), axis=1)
                    avg_cost = np.sum(w * g_e, axis=1)
                    valid_avg = avg_cost > 1e-8
                    ckdw_e = np.where(valid_avg, (c_e - avg_cost) / np.where(valid_avg, avg_cost, 1.0), np.nan)

                    cdf = np.cumsum(w, axis=1)
                    q10_i = np.minimum(np.sum(cdf < 0.10, axis=1), n_grid - 1)
                    q90_i = np.minimum(np.sum(cdf < 0.90, axis=1), n_grid - 1)
                    r_e = np.arange(len(e_idx))
                    q10 = g_e[r_e, q10_i]
                    q90 = g_e[r_e, q90_i]
                    prp_e = np.where(valid_avg, (q90 - q10) / np.where(valid_avg, avg_cost, 1.0), np.nan)

                    out_cols = cols[e_idx]
                    asr_m[t, out_cols] = asr_e
                    cyqk_m[t, out_cols] = cyqk_e
                    ckdw_m[t, out_cols] = ckdw_e
                    prp_m[t, out_cols] = prp_e

    result = {
        "chip_asr": pd.DataFrame(asr_m, index=close.index, columns=close.columns),
        "chip_cyqk_c": pd.DataFrame(cyqk_m, index=close.index, columns=close.columns),
        "chip_ckdw": pd.DataFrame(ckdw_m, index=close.index, columns=close.columns),
        "chip_prp": pd.DataFrame(prp_m, index=close.index, columns=close.columns),
    }
    _CHIP_PANEL_CACHE[key] = result
    while len(_CHIP_PANEL_CACHE) > _CHIP_CACHE_MAX:
        _CHIP_PANEL_CACHE.popitem(last=False)
    return {k: v.copy() for k, v in result.items()}


def shift_2d(values: np.ndarray, periods: int = 1) -> np.ndarray:
    """Lag rows without wrapping. Nonpositive legacy lags preserve the input."""
    if periods <= 0:
        return values.copy()
    out = np.full_like(values, np.nan, dtype=np.float64)
    if periods < values.shape[0]:
        out[periods:] = values[:-periods]
    return out


def rolling_sum_partial_2d(values: np.ndarray, window: int, min_periods: int = 1) -> np.ndarray:
    """Compatibility for panels whose warm-up starts with the first finite value."""
    return rolling_sum_2d(values, window, min_periods)
