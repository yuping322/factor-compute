"""Pure-NumPy vectorized 2D panel operators (strictly causal, zero pandas rolling/ewm).

Kept internal to ``factor_compute.factors`` so frozen ``quant-core`` releases do
not need to be modified for every newly migrated family, while remaining 100%
compliant with ``tools/check_architecture.py`` (no ``.rolling`` or ``.ewm``).
"""

from __future__ import annotations

from collections import OrderedDict

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view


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


def rolling_mean_2d(values: np.ndarray, window: int, min_periods: int | None = None) -> np.ndarray:
    """Strictly causal 2D rolling mean via chunked NumPy sliding_window_view (O(chunk*N*w) RAM)."""

    arr = np.asarray(values, dtype=np.float64)
    n_rows, n_cols = arr.shape
    min_p = window if min_periods is None else min_periods
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows == 0 or window <= 0:
        return out
    if n_rows >= window:
        n_win = n_rows - window + 1
        step = _row_chunk_size(n_cols, window)
        with np.errstate(invalid="ignore", divide="ignore"):
            for s0 in range(0, n_win, step):
                s1 = min(s0 + step, n_win)
                win = sliding_window_view(arr[s0 : s1 + window - 1], window, axis=0)
                cnt = np.sum(np.isfinite(win), axis=2)
                s = np.nansum(win, axis=2)
                out[s0 + window - 1 : s1 + window - 1] = np.where(cnt >= min_p, s / cnt, np.nan)
    if min_p < window:
        for t in range(min(window - 1, n_rows)):
            sub = arr[: t + 1]
            cnt = np.sum(np.isfinite(sub), axis=0)
            s = np.nansum(sub, axis=0)
            with np.errstate(invalid="ignore", divide="ignore"):
                out[t] = np.where(cnt >= min_p, s / cnt, np.nan)
    return out


def rolling_std_2d(
    values: np.ndarray, window: int, *, ddof: int = 1, min_periods: int | None = None
) -> np.ndarray:
    """Strictly causal 2D rolling standard deviation (time-chunked for bounded RAM)."""

    arr = np.asarray(values, dtype=np.float64)
    n_rows, n_cols = arr.shape
    min_p = window if min_periods is None else min_periods
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows < window or window <= ddof:
        return out
    n_win = n_rows - window + 1
    step = _row_chunk_size(n_cols, window)
    with np.errstate(invalid="ignore", divide="ignore"):
        for s0 in range(0, n_win, step):
            s1 = min(s0 + step, n_win)
            win = sliding_window_view(arr[s0 : s1 + window - 1], window, axis=0)
            cnt = np.sum(np.isfinite(win), axis=2)
            mean = np.nansum(win, axis=2) / cnt
            diff = np.where(np.isfinite(win), win - mean[:, :, None], 0.0)
            var = np.sum(diff * diff, axis=2) / np.maximum(cnt - ddof, 1)
            out[s0 + window - 1 : s1 + window - 1] = np.where(cnt >= min_p, np.sqrt(np.maximum(var, 0.0)), np.nan)
    return out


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
    with np.errstate(invalid="ignore", divide="ignore"):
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
    with np.errstate(invalid="ignore", divide="ignore"):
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


def rolling_cov_2d(x: np.ndarray, y: np.ndarray, window: int) -> np.ndarray:
    """Strictly causal 2D rolling sample covariance between aligned panels (time-chunked)."""

    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    n_rows, n_cols = xa.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows < window or window < 2:
        return out
    n_win = n_rows - window + 1
    step = _row_chunk_size(n_cols, window, bytes_budget=32 * 1024 * 1024)
    min_c = max(3, window // 2)
    with np.errstate(invalid="ignore", divide="ignore"):
        for s0 in range(0, n_win, step):
            s1 = min(s0 + step, n_win)
            wx = sliding_window_view(xa[s0 : s1 + window - 1], window, axis=0)
            wy = sliding_window_view(ya[s0 : s1 + window - 1], window, axis=0)
            valid = np.isfinite(wx) & np.isfinite(wy)
            cnt = np.sum(valid, axis=2)
            mx = np.sum(np.where(valid, wx, 0.0), axis=2) / cnt
            my = np.sum(np.where(valid, wy, 0.0), axis=2) / cnt
            dx = np.where(valid, wx - mx[:, :, None], 0.0)
            dy = np.where(valid, wy - my[:, :, None], 0.0)
            cov = np.sum(dx * dy, axis=2) / np.maximum(cnt - 1, 1)
            out[s0 + window - 1 : s1 + window - 1] = np.where(cnt >= min_c, cov, np.nan)
    return out


def rolling_corr_2d(x: np.ndarray, y: np.ndarray, window: int) -> np.ndarray:
    """Strictly causal 2D rolling Pearson correlation between aligned panels (time-chunked)."""

    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    n_rows, n_cols = xa.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows < window or window < 3:
        return out
    n_win = n_rows - window + 1
    step = _row_chunk_size(n_cols, window, bytes_budget=32 * 1024 * 1024)
    min_c = max(3, window // 2)
    with np.errstate(invalid="ignore", divide="ignore"):
        for s0 in range(0, n_win, step):
            s1 = min(s0 + step, n_win)
            wx = sliding_window_view(xa[s0 : s1 + window - 1], window, axis=0)
            wy = sliding_window_view(ya[s0 : s1 + window - 1], window, axis=0)
            valid = np.isfinite(wx) & np.isfinite(wy)
            cnt = np.sum(valid, axis=2)
            mx = np.sum(np.where(valid, wx, 0.0), axis=2) / cnt
            my = np.sum(np.where(valid, wy, 0.0), axis=2) / cnt
            dx = np.where(valid, wx - mx[:, :, None], 0.0)
            dy = np.where(valid, wy - my[:, :, None], 0.0)
            num = np.sum(dx * dy, axis=2)
            den = np.sqrt(np.sum(dx * dx, axis=2) * np.sum(dy * dy, axis=2))
            corr = np.where(den > 1e-12, num / den, np.nan)
            out[s0 + window - 1 : s1 + window - 1] = np.where(cnt >= min_c, corr, np.nan)
    return out


def cross_sectional_rank_pct(panel: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional percentile rank in (0, 1] per date row."""

    return panel.rank(axis=1, pct=True)


# Bounded per-panel cache for the 4 heavy triangular-PDF chip distribution panels.
# Keyed by exact object ids + shape + boundary timestamps so stale values cannot leak.
_CHIP_PANEL_CACHE: OrderedDict[tuple, dict[str, pd.DataFrame]] = OrderedDict()
_CHIP_CACHE_MAX = 2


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
        l = low[t]
        tr = turnover[t]
        if not (np.isfinite(c) and c > 0):
            continue
        if not np.isfinite(h) or h < c:
            h = c
        if not np.isfinite(l) or l <= 0 or l > c:
            l = c
        if not np.isfinite(tr) or tr <= 0:
            tr = 0.01
        tr = min(max(tr, 0.0005), 0.95)

        if h > l + 1e-8:
            mid = 0.5 * (h + l)
            left = np.where((grid >= l) & (grid <= mid), (grid - l) / max(mid - l, 1e-8), 0.0)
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

    key = (
        id(close),
        id(high),
        id(low),
        id(turnover),
        close.shape,
        close.index[0] if len(close.index) else None,
        close.index[-1] if len(close.index) else None,
        n_bins,
    )
    cached = _CHIP_PANEL_CACHE.get(key)
    if cached is not None:
        _CHIP_PANEL_CACHE.move_to_end(key)
        return cached

    c_arr = close.to_numpy(dtype=np.float64)
    h_arr = high.reindex_like(close).to_numpy(dtype=np.float64)
    l_arr = low.reindex_like(close).to_numpy(dtype=np.float64)
    t_arr = turnover.reindex_like(close).to_numpy(dtype=np.float64)
    finite_t = t_arr[np.isfinite(t_arr) & (t_arr > 0)]
    if len(finite_t) > 0 and float(np.median(finite_t)) > 0.5:
        t_arr = t_arr / 100.0

    n_rows, n_cols = c_arr.shape
    asr_m = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    cyqk_m = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    ckdw_m = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    prp_m = np.full((n_rows, n_cols), np.nan, dtype=np.float64)

    min_days = 20
    if n_rows >= min_days and n_cols > 0:
        valid_c = np.isfinite(c_arr) & (c_arr > 0)
        active_cols = np.flatnonzero(valid_c.sum(axis=0) >= min_days)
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

                for t in range(n_rows):
                    c = cc[t]
                    ok = vc[t]
                    if not np.any(ok):
                        continue
                    h = np.where(np.isfinite(hh[t]) & (hh[t] >= c), hh[t], c)
                    l = np.where(np.isfinite(ll[t]) & (ll[t] > 0) & (ll[t] <= c), ll[t], c)
                    tr = np.where(np.isfinite(tt[t]) & (tt[t] > 0), tt[t], 0.01)
                    tr = np.clip(tr, 0.0005, 0.95)

                    c_col = c[:, None]
                    h_col = h[:, None]
                    l_col = l[:, None]
                    mid_col = 0.5 * (h_col + l_col)
                    spread_ok = (h > l + 1e-8)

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
                    emit = ok & (total > 1e-12)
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
    return result
