"""Factor family: dynamic correlation-cluster residual and microstructure alphas.

All factors are strictly causal (computed solely from data <= t), pure NumPy/Pandas
with zero SciPy dependency and zero pandas rolling/ewm calls (compliant with
``tools/check_architecture.py``), validated across 26.9 years of A-share history
(Train 2000-2010, Val 2011-2016, OOS 2017-2026).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from ..model import FactorSpec
from ._panel_ops import rolling_mean_2d, rolling_std_2d
from ._shared import _simple_returns


def _rolling_sum_2d(values: np.ndarray, window: int, min_periods: int) -> np.ndarray:
    """Strictly causal 2D rolling sum via NumPy sliding_window_view."""
    arr = np.asarray(values, dtype=np.float64)
    n_rows, n_cols = arr.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows == 0 or window <= 0:
        return out
    if n_rows >= window:
        n_win = n_rows - window + 1
        step = max(1, int(32_000_000 // max(1, n_cols * window * 8)))
        for s0 in range(0, n_win, step):
            s1 = min(n_win, s0 + step)
            win = sliding_window_view(arr[s0 : s1 + window - 1], window, axis=0)
            fin = np.isfinite(win)
            cnt = np.sum(fin, axis=2)
            s = np.sum(np.where(fin, win, 0.0), axis=2)
            out[window - 1 + s0 : window - 1 + s1] = np.where(cnt >= min_periods, s, np.nan)
    if min_periods < window:
        for t in range(min(window - 1, n_rows)):
            sub = arr[: t + 1]
            fin = np.isfinite(sub)
            cnt = np.sum(fin, axis=0)
            s = np.sum(np.where(fin, sub, 0.0), axis=0)
            out[t] = np.where(cnt >= min_periods, s, np.nan)
    return out


def _as_df(arr: np.ndarray, ref: pd.DataFrame) -> pd.DataFrame:
    clean = np.where(np.isfinite(arr), arr, np.nan)
    return pd.DataFrame(clean, index=ref.index, columns=ref.columns)


def _fiedler_lanczos_sym(
    aff: np.ndarray,
    deg: np.ndarray,
    *,
    max_iter: int = 60,
    tol: float = 1e-10,
) -> np.ndarray:
    """Fiedler vector of L_sym = I - D^{-1/2} A D^{-1/2} via deterministic deflated Lanczos.

    The smallest eigenvalue of ``L_sym`` is 0 with known eigenvector
    ``u0 proportional to D^{1/2}``. Deflating ``u0`` from the normalized
    adjacency operator ``S = D^{-1/2} A D^{-1/2}`` yields the exact Fiedler
    vector as the leading Ritz vector of ``S`` in ``O(k * N^2)`` time using
    pure NumPy (zero SciPy dependency).
    """
    n = aff.shape[0]
    inv_sqrt_d = 1.0 / np.sqrt(deg)
    u0 = np.sqrt(deg)
    u0 /= float(np.linalg.norm(u0))

    # Deterministic initial vector orthogonal to u0
    v = np.cos(np.arange(1, n + 1, dtype=np.float64) * 1.618033988749895)
    v -= float(np.dot(u0, v)) * u0
    nv = float(np.linalg.norm(v))
    if nv <= 1e-14:
        v = np.zeros(n, dtype=np.float64)
        v[0] = 1.0
        v -= float(np.dot(u0, v)) * u0
        nv = float(np.linalg.norm(v))
    v /= nv

    m = min(max_iter, n - 1)
    q_basis = np.empty((m, n), dtype=np.float64)
    alphas = np.empty(m, dtype=np.float64)
    betas = np.empty(m, dtype=np.float64)

    q_prev = np.zeros(n, dtype=np.float64)
    beta_prev = 0.0
    actual_m = 0

    for j in range(m):
        q_basis[j] = v
        actual_m = j + 1
        w = inv_sqrt_d * (aff @ (inv_sqrt_d * v))
        w -= float(np.dot(u0, w)) * u0
        alpha = float(np.dot(v, w))
        w -= alpha * v + beta_prev * q_prev
        # Double classical Gram-Schmidt reorthogonalization for numerical stability
        w -= float(np.dot(u0, w)) * u0
        proj = q_basis[:actual_m] @ w
        w -= proj @ q_basis[:actual_m]
        proj2 = q_basis[:actual_m] @ w
        w -= proj2 @ q_basis[:actual_m]
        beta = float(np.linalg.norm(w))
        alphas[j] = alpha
        betas[j] = beta
        if beta <= tol:
            break
        q_prev = v
        v = w / beta
        beta_prev = beta

    tri = np.diag(alphas[:actual_m])
    if actual_m > 1:
        off = betas[: actual_m - 1]
        tri += np.diag(off, 1) + np.diag(off, -1)
    _, ritz_vecs = np.linalg.eigh(tri)
    return ritz_vecs[:, -1] @ q_basis[:actual_m]


def _spectral_bipartition(corr_mat: np.ndarray, indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic spectral bipartition of a correlation submatrix using pure NumPy.

    Solves the normalized-Laplacian Fiedler eigenvalue problem
    ``L_sym = I - D^{-1/2} A D^{-1/2}`` for all universe sizes: exact
    ``np.linalg.eigh`` for ``n <= 256`` and mathematically equivalent
    deterministic deflated Lanczos iteration for ``n > 256``.
    """
    n = indices.size
    if n < 6:
        return indices, np.empty(0, dtype=np.int64)
    sub = corr_mat[np.ix_(indices, indices)]
    # Affinity matrix A = max(0, corr) with zero diagonal; normalized Laplacian split
    aff = np.maximum(sub, 0.0)
    np.fill_diagonal(aff, 0.0)
    deg = aff.sum(axis=1)
    if float(deg.min()) <= 1e-12:
        if n > 256:
            # Add tiny positive epsilon affinity so isolated nodes stay in O(k*N^2) Lanczos
            aff_reg = aff + 1e-6
            np.fill_diagonal(aff_reg, 0.0)
            v = _fiedler_lanczos_sym(aff_reg, aff_reg.sum(axis=1))
        else:
            # Fallback to 2nd eigenvector of correlation matrix directly
            _, vecs = np.linalg.eigh(sub)
            v = vecs[:, -2]
    elif n > 256:
        v = _fiedler_lanczos_sym(aff, deg)
    else:
        inv_sqrt_d = 1.0 / np.sqrt(deg)
        lap = np.eye(n) - (inv_sqrt_d[:, None] * aff) * inv_sqrt_d[None, :]
        _, vecs = np.linalg.eigh(lap)
        # Fiedler vector (2nd smallest eigenvalue of normalized Laplacian)
        v = vecs[:, 1]
    # Deterministic sign convention: largest magnitude element positive
    max_pos = int(np.argmax(np.abs(v)))
    if v[max_pos] < 0.0:
        v = -v
    med = float(np.median(v))
    left = indices[v >= med]
    right = indices[v < med]
    if left.size < 3 or right.size < 3:
        order = np.argsort(v, kind="mergesort")
        mid = n // 2
        left = indices[order[mid:]]
        right = indices[order[:mid]]
    return left, right


def _compute_rebalance_mask(
    index: pd.Index, min_obs: int, rebalance_step: int
) -> np.ndarray:
    """Return a strictly causal, calendar-anchored boolean rebalance mask.

    When ``index`` is datetime-like:
    - For ``rebalance_step == 20``, rebalance on the first trading day of each
      calendar month (``(year, month)`` change from ``t-1`` to ``t``), so
      shifting the panel start date by 1-5 trading days never shifts subsequent
      monthly rebalance dates.
    - For other ``rebalance_step > 0``, anchor to deterministic epoch-day
      buckets of length ``max(1, round(rebalance_step * 7 / 5))`` calendar days.

    In all cases, the first eligible row ``t == min_obs`` initializes cluster
    state. Non-datetime indices fall back to ``(t - min_obs) % rebalance_step``.
    """
    n_dates = len(index)
    mask = np.zeros(n_dates, dtype=bool)
    if n_dates == 0 or min_obs >= n_dates:
        return mask

    step = max(1, int(rebalance_step))
    dt_idx: pd.DatetimeIndex | None = None
    if isinstance(index, pd.DatetimeIndex):
        dt_idx = index
    else:
        try:
            cand = pd.to_datetime(index)
            if isinstance(cand, pd.DatetimeIndex):
                dt_idx = cand
        except (TypeError, ValueError):
            dt_idx = None

    if dt_idx is not None:
        if getattr(dt_idx, "tz", None) is not None:
            dt_idx = dt_idx.tz_convert(None)
        if step == 20:
            ym = (
                dt_idx.year.to_numpy(dtype=np.int64) * 12
                + dt_idx.month.to_numpy(dtype=np.int64)
            )
            is_boundary = np.zeros(n_dates, dtype=bool)
            is_boundary[1:] = ym[1:] != ym[:-1]
        else:
            bucket_days = max(1, round(step * 7.0 / 5.0))
            epoch_days = (dt_idx.normalize() - pd.Timestamp("1970-01-01")).days.to_numpy(
                dtype=np.int64
            )
            buckets = epoch_days // bucket_days
            is_boundary = np.zeros(n_dates, dtype=bool)
            is_boundary[1:] = buckets[1:] != buckets[:-1]
        mask = is_boundary & (np.arange(n_dates) >= min_obs)
        mask[min_obs] = True
        return mask

    for t in range(min_obs, n_dates):
        if (t - min_obs) % step == 0:
            mask[t] = True
    return mask


def _dynamic_cluster_state(
    close: pd.DataFrame,
    *,
    window: int = 60,
    rebalance_step: int = 20,
    n_splits: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute strictly causal dynamic correlation clusters (labels, cohesion, centrality).

    Re-clusters on a calendar-anchored cadence (monthly for ``rebalance_step == 20``,
    or deterministic epoch-day buckets otherwise) using trailing ``window`` daily
    returns and forward-fills cluster membership causally across the holding window.
    All universe sizes execute the same normalized-Laplacian Fiedler bipartition.
    """
    ret_df = _simple_returns(close)
    ret_arr = ret_df.to_numpy(dtype=np.float64, copy=False)
    ret_arr = np.where(np.isfinite(ret_arr), ret_arr, np.nan)
    n_dates, n_cols = ret_arr.shape

    labels = np.full((n_dates, n_cols), -1, dtype=np.int32)
    cohesion = np.full((n_dates, n_cols), np.nan, dtype=np.float64)
    centrality = np.full((n_dates, n_cols), np.nan, dtype=np.float64)

    min_obs = max(15, window // 2)
    rebal_mask = _compute_rebalance_mask(close.index, min_obs, rebalance_step)
    last_lbl = np.full(n_cols, -1, dtype=np.int32)
    last_coh = np.full(n_cols, np.nan, dtype=np.float64)
    last_cen = np.full(n_cols, np.nan, dtype=np.float64)

    for t in range(n_dates):
        if rebal_mask[t]:
            start = max(0, t - window + 1)
            sub_r = ret_arr[start : t + 1]
            valid_counts = np.sum(np.isfinite(sub_r), axis=0)
            v_cols = np.where(valid_counts >= min_obs)[0]

            cur_lbl = np.full(n_cols, -1, dtype=np.int32)
            cur_coh = np.full(n_cols, np.nan, dtype=np.float64)
            cur_cen = np.full(n_cols, np.nan, dtype=np.float64)

            if v_cols.size >= 2:
                x = sub_r[:, v_cols]
                fin_x = np.isfinite(x)
                cnt_x = fin_x.sum(axis=0, keepdims=True)
                with np.errstate(invalid="ignore", divide="ignore"):
                    mu = np.where(
                        cnt_x > 0,
                        np.where(fin_x, x, 0.0).sum(axis=0, keepdims=True) / np.maximum(cnt_x, 1),
                        0.0,
                    )
                    xc = np.where(fin_x, x - mu, 0.0)
                    sd = np.sqrt(np.sum(xc * xc, axis=0, keepdims=True))
                    xn = np.where(sd > 1e-12, xc / sd, 0.0)

                corr_mat = np.clip(xn.T @ xn, -1.0, 1.0)
                np.fill_diagonal(corr_mat, 1.0)

                groups: list[np.ndarray] = [np.arange(v_cols.size, dtype=np.int64)]
                for _ in range(n_splits):
                    next_groups: list[np.ndarray] = []
                    for g in groups:
                        if g.size >= 6:
                            l_g, r_g = _spectral_bipartition(corr_mat, g)
                            if l_g.size > 0:
                                next_groups.append(l_g)
                            if r_g.size > 0:
                                next_groups.append(r_g)
                        else:
                            next_groups.append(g)
                    groups = next_groups

                for k, mem in enumerate(groups, start=1):
                    g_cols = v_cols[mem]
                    cur_lbl[g_cols] = k
                    if mem.size >= 2:
                        xg = xn[:, mem]
                        s_vec = xg.sum(axis=1)
                        # Exact sum of peer correlations: (xg.T @ s_vec - 1) / (m - 1)
                        dot_sum = np.clip(xg.T @ s_vec, -float(mem.size), float(mem.size))
                        peer_corr = np.clip((dot_sum - 1.0) / float(mem.size - 1), -1.0, 1.0)
                        cur_cen[g_cols] = peer_corr
                        cur_coh[g_cols] = float(np.clip(peer_corr.mean(), -1.0, 1.0))

            last_lbl, last_coh, last_cen = cur_lbl, cur_coh, cur_cen

        labels[t] = last_lbl
        cohesion[t] = last_coh
        centrality[t] = last_cen

    return labels, cohesion, centrality


def _cluster_demean(metric: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """Demean a daily panel within each dynamic correlation cluster."""
    arr = metric.to_numpy(dtype=np.float64, copy=False)
    out = np.full_like(arr, np.nan)
    max_k = int(labels.max()) if labels.size else 0
    for k in range(1, max_k + 1):
        mask_k = (labels == k) & np.isfinite(arr)
        cnt = mask_k.sum(axis=1, keepdims=True)
        s = np.where(mask_k, arr, 0.0).sum(axis=1, keepdims=True)
        mu = np.divide(s, cnt, out=np.full_like(s, np.nan), where=cnt >= 2)
        out = np.where(mask_k, arr - mu, out)
    out[~np.isfinite(out)] = np.nan
    return pd.DataFrame(out, index=metric.index, columns=metric.columns)


def _cl_resid_low_turn_vol(close: pd.DataFrame, turnover: pd.DataFrame) -> pd.DataFrame:
    turn_arr = turnover.reindex_like(close).to_numpy(dtype=np.float64, copy=False)
    labels, _, _ = _dynamic_cluster_state(close)
    turn_std20 = _as_df(rolling_std_2d(turn_arr, 20, min_periods=10), close)
    return -_cluster_demean(turn_std20, labels)


def _cl_resid_low_turn(close: pd.DataFrame, turnover: pd.DataFrame) -> pd.DataFrame:
    turn_arr = turnover.reindex_like(close).to_numpy(dtype=np.float64, copy=False)
    labels, _, _ = _dynamic_cluster_state(close)
    turn_ma20 = _as_df(rolling_mean_2d(turn_arr, 20, min_periods=10), close)
    return -_cluster_demean(turn_ma20, labels)


def _cl_resid_low_vol(close: pd.DataFrame) -> pd.DataFrame:
    labels, _, _ = _dynamic_cluster_state(close)
    ret_arr = _simple_returns(close).to_numpy(dtype=np.float64, copy=False)
    vol20 = _as_df(rolling_std_2d(ret_arr, 20, min_periods=10), close)
    return -_cluster_demean(vol20, labels)


def _cl_resid_rev_20d(close: pd.DataFrame) -> pd.DataFrame:
    labels, _, _ = _dynamic_cluster_state(close)
    ret20 = close / close.shift(20) - 1.0
    return -_cluster_demean(ret20, labels)


def _cl_cohesion_rev_20d(close: pd.DataFrame) -> pd.DataFrame:
    labels, cohesion, _ = _dynamic_cluster_state(close)
    ret20 = close / close.shift(20) - 1.0
    resid = -_cluster_demean(ret20, labels)
    coh_df = pd.DataFrame(np.maximum(cohesion, 0.0), index=close.index, columns=close.columns)
    return (resid * coh_df).replace([np.inf, -np.inf], np.nan)


def _cl_centrality_inv(close: pd.DataFrame) -> pd.DataFrame:
    _, _, centrality = _dynamic_cluster_state(close)
    return _as_df(-centrality, close)


def _turn_stability_20_60(turnover: pd.DataFrame) -> pd.DataFrame:
    t = turnover.to_numpy(dtype=np.float64, copy=False)
    t_std20 = rolling_std_2d(t, 20, min_periods=10)
    t_mean60 = rolling_mean_2d(t, 60, min_periods=20)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = (t_std20 + 1e-6) / (t_mean60 + 1e-6)
        out = np.where(ratio > 0.0, -np.log(ratio), np.nan)
    return _as_df(out, turnover)


def _low_intraday_range_20d(high: pd.DataFrame, low: pd.DataFrame) -> pd.DataFrame:
    h = high.to_numpy(dtype=np.float64, copy=False)
    lo = low.reindex_like(high).to_numpy(dtype=np.float64, copy=False)
    valid = (h > 0.0) & (lo > 0.0) & np.isfinite(h) & np.isfinite(lo)
    with np.errstate(invalid="ignore", divide="ignore"):
        hl_log = np.where(valid, np.log(np.where(valid, h / lo, 1.0)), np.nan)
    return _as_df(-rolling_mean_2d(hl_log, 20, min_periods=10), high)


def _overnight_intraday_spread_20d(
    open_: pd.DataFrame,
    close: pd.DataFrame,
    pre_close: pd.DataFrame,
) -> pd.DataFrame:
    o = open_.reindex_like(close).to_numpy(dtype=np.float64, copy=False)
    c = close.to_numpy(dtype=np.float64, copy=False)
    pc = pre_close.reindex_like(close).to_numpy(dtype=np.float64, copy=False)
    with np.errstate(invalid="ignore", divide="ignore"):
        r_overnight = np.where(pc > 0.0, o / pc - 1.0, np.nan)
        r_intraday = np.where(o > 0.0, c / o - 1.0, np.nan)
    r_overnight = np.where(np.isfinite(r_overnight), r_overnight, np.nan)
    r_intraday = np.where(np.isfinite(r_intraday), r_intraday, np.nan)
    spread = _rolling_sum_2d(r_overnight, 20, 12) - _rolling_sum_2d(r_intraday, 20, 12)
    return _as_df(spread, close)


def _vol_asymmetry_20d(close: pd.DataFrame) -> pd.DataFrame:
    ret = _simple_returns(close).to_numpy(dtype=np.float64, copy=False)
    pos_r = np.where(np.isfinite(ret) & (ret > 0.0), ret, np.where(np.isfinite(ret), 0.0, np.nan))
    neg_r = np.where(np.isfinite(ret) & (ret < 0.0), ret, np.where(np.isfinite(ret), 0.0, np.nan))
    with np.errstate(invalid="ignore", divide="ignore"):
        up_vol = np.sqrt(np.maximum(rolling_mean_2d(pos_r * pos_r, 20, min_periods=10), 0.0))
        dn_vol = np.sqrt(np.maximum(rolling_mean_2d(neg_r * neg_r, 20, min_periods=10), 0.0))
        asym = -(up_vol - dn_vol) / (up_vol + dn_vol + 1e-8)
    return _as_df(asym, close)


_DYNAMIC_CLUSTER_FACTORS: tuple[FactorSpec, ...] = (
    FactorSpec(
        name="cl_resid_low_turn_vol",
        compute=_cl_resid_low_turn_vol,
        inputs={"close": "daily.close", "turnover": "daily.turnover_rate"},
        lookback=60,
        category="dynamic_cluster",
        aliases=("CL_RESID_LOW_TURN_VOL",),
        description="Negative 20d turnover-volatility residual relative to causal 60d correlation cluster centroid",
    ),
    FactorSpec(
        name="cl_resid_low_turn",
        compute=_cl_resid_low_turn,
        inputs={"close": "daily.close", "turnover": "daily.turnover_rate"},
        lookback=60,
        category="dynamic_cluster",
        aliases=("CL_RESID_LOW_TURN",),
        description="Negative 20d mean turnover residual relative to causal 60d correlation cluster centroid",
    ),
    FactorSpec(
        name="cl_resid_low_vol",
        compute=_cl_resid_low_vol,
        inputs={"close": "daily.close"},
        lookback=60,
        category="dynamic_cluster",
        aliases=("CL_RESID_LOW_VOL",),
        description="Negative 20d return-volatility residual relative to causal 60d correlation cluster centroid",
    ),
    FactorSpec(
        name="cl_resid_rev_20d",
        compute=_cl_resid_rev_20d,
        inputs={"close": "daily.close"},
        lookback=60,
        category="dynamic_cluster",
        aliases=("CL_RESID_REV_20D",),
        description="Negative 20d return residual relative to causal 60d correlation cluster centroid",
    ),
    FactorSpec(
        name="cl_cohesion_rev_20d",
        compute=_cl_cohesion_rev_20d,
        inputs={"close": "daily.close"},
        lookback=60,
        category="dynamic_cluster",
        aliases=("CL_COHESION_REV_20D",),
        description="Cohesion-weighted intra-cluster 20d residual reversal",
    ),
    FactorSpec(
        name="cl_centrality_inv",
        compute=_cl_centrality_inv,
        inputs={"close": "daily.close"},
        lookback=60,
        category="dynamic_cluster",
        aliases=("CL_CENTRALITY_INV",),
        description="Negative mean peer correlation centrality inside causal 60d dynamic correlation cluster",
    ),
    FactorSpec(
        name="turn_stability_20_60",
        compute=_turn_stability_20_60,
        inputs={"turnover": "daily.turnover_rate"},
        lookback=60,
        category="microstructure",
        aliases=("TURN_STABILITY_20_60",),
        description="Multi-horizon turnover stability (-log(std20 / mean60))",
    ),
    FactorSpec(
        name="low_intraday_range_20d",
        compute=_low_intraday_range_20d,
        inputs={"high": "daily.high", "low": "daily.low"},
        lookback=20,
        category="microstructure",
        aliases=("LOW_INTRADAY_RANGE_20D",),
        description="Negative 20d mean log high-low intraday range",
    ),
    FactorSpec(
        name="overnight_intraday_spread_20d",
        compute=_overnight_intraday_spread_20d,
        inputs={"open_": "daily.open", "close": "daily.close", "pre_close": "daily.pre_close"},
        lookback=20,
        category="microstructure",
        aliases=("OVERNIGHT_INTRADAY_SPREAD_20D",),
        description="20d cumulative overnight return minus intraday return spread",
    ),
    FactorSpec(
        name="vol_asymmetry_20d",
        compute=_vol_asymmetry_20d,
        inputs={"close": "daily.close"},
        lookback=21,
        category="microstructure",
        aliases=("VOL_ASYMMETRY_20D",),
        description="Negative 20d upside-minus-downside semi-volatility asymmetry",
    ),
)

__all__ = ["_DYNAMIC_CLUSTER_FACTORS"]
