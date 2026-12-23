"""Analyst consensus & earnings revision factors (Batch 4, Wave 1: 4 READY_IN_FC specs).

All computations are strictly causal pure-NumPy panel functions (zero .rolling/.ewm).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from factor_compute.factors._panel_ops import rolling_mean_2d, rolling_std_2d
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


def _rolling_sum_2d(a: np.ndarray, window: int, min_periods: int = 1) -> np.ndarray:
    t, n = a.shape
    out = np.full((t, n), np.nan, dtype=np.float64)
    if t == 0 or window <= 0:
        return out
    finite = np.isfinite(a)
    clean = np.where(finite, a, 0.0)
    cs = np.cumsum(clean, axis=0)
    cnt = np.cumsum(finite.astype(np.int64), axis=0)
    s = cs.copy()
    c = cnt.copy()
    if t > window:
        s[window:] = cs[window:] - cs[:-window]
        c[window:] = cnt[window:] - cnt[:-window]
    valid = c >= min_periods
    out[valid] = s[valid]
    return out


def _cs_zscore_mad(a: np.ndarray, mad_clip: float = 4.0) -> np.ndarray:
    out = np.full_like(a, np.nan, dtype=np.float64)
    for t in range(a.shape[0]):
        row = a[t]
        fin = np.isfinite(row)
        if np.sum(fin) < 3:
            continue
        v = row[fin]
        med = float(np.median(v))
        mad = float(np.median(np.abs(v - med)))
        scale = 1.4826 * mad
        if scale > 1e-12:
            v = np.clip(v, med - mad_clip * scale, med + mad_clip * scale)
        mu = float(np.mean(v))
        sd = float(np.std(v, ddof=0))
        if sd > 1e-12:
            out[t, fin] = (v - mu) / sd
    return out


def _cons_eps_fy1_fy2_rev_accel_20_60(
    eps_fy1: pd.DataFrame,
    eps_fy2: pd.DataFrame,
    num_analysts: pd.DataFrame,
    close: pd.DataFrame,
) -> pd.DataFrame:
    """Joint FY1+FY2 consensus EPS 20d vs 60d revision acceleration (T+1 lagged)."""
    e1 = _shift_2d(_arr(eps_fy1), 1)
    e2 = _shift_2d(_arr(eps_fy2), 1)
    na = _shift_2d(_arr(num_analysts), 1)
    c_lag = _shift_2d(_arr(close), 1)
    floor = np.where(np.isfinite(c_lag) & (c_lag > 0.0), 0.05 * c_lag, 0.05)

    with np.errstate(divide="ignore", invalid="ignore"):
        e1_20 = _shift_2d(e1, 20)
        e1_60 = _shift_2d(e1, 60)
        g1_20 = (e1 - e1_20) / np.maximum(np.abs(e1_20), floor)
        g1_60 = (e1 - e1_60) / np.maximum(np.abs(e1_60), floor)
        acc1 = g1_20 - (20.0 / 60.0) * g1_60

        e2_20 = _shift_2d(e2, 20)
        e2_60 = _shift_2d(e2, 60)
        g2_20 = (e2 - e2_20) / np.maximum(np.abs(e2_20), floor)
        g2_60 = (e2 - e2_60) / np.maximum(np.abs(e2_60), floor)
        acc2 = g2_20 - (20.0 / 60.0) * g2_60

        raw = np.where(
            np.isfinite(acc1) & np.isfinite(acc2),
            0.60 * acc1 + 0.40 * acc2,
            np.where(np.isfinite(acc1), acc1, acc2),
        )
        raw = np.where(np.isfinite(na) & (na >= 2.0), raw, np.nan)
    return _wrap(_cs_zscore_mad(raw, mad_clip=4.0), close)


def _cons_eps_disp_conv_rev_20d(
    eps_mean: pd.DataFrame,
    eps_max: pd.DataFrame,
    eps_min: pd.DataFrame,
    num_analysts: pd.DataFrame,
) -> pd.DataFrame:
    """Consensus EPS 20d upward revision interacted with dispersion convergence (n>=3)."""
    em = _shift_2d(_arr(eps_mean), 1)
    eh = _shift_2d(_arr(eps_max), 1)
    el = _shift_2d(_arr(eps_min), 1)
    na = _shift_2d(_arr(num_analysts), 1)

    with np.errstate(divide="ignore", invalid="ignore"):
        disp = (eh - el) / np.maximum(np.abs(em), 0.05)
        em_20 = _shift_2d(em, 20)
        rev20 = (em - em_20) / np.maximum(np.abs(em_20), 0.05)
        d_disp = disp - _shift_2d(disp, 20)
        mask = np.isfinite(na) & (na >= 3.0)
        rev20 = np.where(mask, rev20, np.nan)
        d_disp = np.where(mask, d_disp, np.nan)

    z_rev = _cs_zscore_mad(rev20, mad_clip=4.0)
    z_conv = np.clip(-_cs_zscore_mad(d_disp, mad_clip=4.0), -2.0, 2.0)
    return _wrap(z_rev * z_conv, eps_mean)


def _cons_target_upside_vol_adj_20d(
    target_price: pd.DataFrame,
    num_analysts: pd.DataFrame,
    close: pd.DataFrame,
) -> pd.DataFrame:
    """Volatility-adjusted sell-side target price upside (T+1 lagged, n>=3)."""
    tp = _shift_2d(_arr(target_price), 1)
    na = _shift_2d(_arr(num_analysts), 1)
    c = _arr(close)
    c_lag = _shift_2d(c, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ret = np.where((c_lag > 0.0) & np.isfinite(c), c / c_lag - 1.0, np.nan)
        vol60 = rolling_std_2d(ret, 60, min_periods=20) * np.sqrt(252.0)
        vol_denom = np.maximum(vol60, 0.15)
        upside = np.where(
            (tp > 0.0) & (c_lag > 0.0) & np.isfinite(na) & (na >= 3.0),
            np.clip(tp / c_lag - 1.0, -0.5, 2.0),
            np.nan,
        )
        score = upside / vol_denom
    return _wrap(score, close)


def _cons_report_surge_price_unreacted_20d(
    report_count: pd.DataFrame,
    close: pd.DataFrame,
) -> pd.DataFrame:
    """Stealth analyst report-count surge penalized by already-realized 20d price move."""
    rc = _shift_2d(_arr(report_count), 1)
    rc20 = _rolling_sum_2d(rc, 20, min_periods=5)
    mu60 = rolling_mean_2d(rc20, 60, min_periods=20)
    sd60 = np.maximum(rolling_std_2d(rc20, 60, min_periods=20), 0.5)
    c = _arr(close)
    c20 = _shift_2d(c, 20)
    with np.errstate(divide="ignore", invalid="ignore"):
        z_rc = (rc20 - mu60) / sd60
        ret20 = np.where((c20 > 0.0) & np.isfinite(c), c / c20 - 1.0, np.nan)
        score = np.where(
            np.isfinite(rc20) & (rc20 >= 2.0) & np.isfinite(ret20),
            z_rc / (1.0 + np.clip(np.abs(ret20), 0.0, 0.5) * 4.0),
            np.nan,
        )
    return _wrap(_cs_zscore_mad(score, mad_clip=4.0), close)


_CONSENSUS_REVISION_BATCH4_FACTORS: tuple[FactorSpec, ...] = (
    FactorSpec(
        name="cons_eps_fy1_fy2_rev_accel_20_60",
        compute=_cons_eps_fy1_fy2_rev_accel_20_60,
        inputs={
            "eps_fy1": "analyst.eps_mean_fy1",
            "eps_fy2": "analyst.eps_mean_fy2",
            "num_analysts": "analyst.num_analysts",
            "close": "daily.close",
        },
        lookback=61,
        category="consensus",
        description="MAIN_POOL: Joint FY1+FY2 consensus EPS 20d vs 60d revision acceleration.",
    ),
    FactorSpec(
        name="cons_eps_disp_conv_rev_20d",
        compute=_cons_eps_disp_conv_rev_20d,
        inputs={
            "eps_mean": "analyst.eps_mean",
            "eps_max": "analyst.eps_max",
            "eps_min": "analyst.eps_min",
            "num_analysts": "analyst.num_analysts",
        },
        lookback=21,
        category="consensus",
        description="MAIN_POOL: 20d consensus EPS revision interacted with dispersion convergence (n>=3).",
    ),
    FactorSpec(
        name="cons_target_upside_vol_adj_20d",
        compute=_cons_target_upside_vol_adj_20d,
        inputs={
            "target_price": "analyst.target_price",
            "num_analysts": "analyst.num_analysts",
            "close": "daily.close",
        },
        lookback=61,
        category="consensus",
        description="MAIN_POOL: 60d volatility-adjusted sell-side target price upside (n>=3).",
    ),
    FactorSpec(
        name="cons_report_surge_price_unreacted_20d",
        compute=_cons_report_surge_price_unreacted_20d,
        inputs={"report_count": "analyst.report_count", "close": "daily.close"},
        lookback=81,
        category="consensus",
        description="ENTRY_OVERLAY: Analyst report-count surge discounted by realized 20d price move.",
    ),
)

__all__ = ["_CONSENSUS_REVISION_BATCH4_FACTORS"]
