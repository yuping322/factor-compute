"""Dynamic cluster graph lead-lag & relative fundamental factors (Batch 4: 6 READY_IN_FC specs).

Consumes causal dynamic cluster assignments from dynamic_cluster._dynamic_cluster_state
(strictly causal <= t-1) with zero .rolling/.ewm calls.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from factor_compute.factors._panel_ops import rolling_mean_2d, rolling_std_2d
from factor_compute.factors.dynamic_cluster import _dynamic_cluster_state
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


def _lagged_cluster_state(close: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return strictly t-1 lagged (labels, cohesion) from causal spectral clustering."""
    labels, cohesion, _ = _dynamic_cluster_state(close)
    lag_labels = np.full_like(labels, -1)
    lag_cohesion = np.full_like(cohesion, np.nan)
    if labels.shape[0] > 1:
        lag_labels[1:] = labels[:-1]
        lag_cohesion[1:] = cohesion[:-1]
    return lag_labels, lag_cohesion


def _cl_lead_lag_cross_mom_5_20(
    close: pd.DataFrame, circ_mcap: pd.DataFrame
) -> pd.DataFrame:
    """Cluster cap-leader lagged 5d return minus follower 5d return, scaled by cohesion."""
    c = _arr(close)
    m = _arr(circ_mcap)
    c5 = _shift_2d(c, 5)
    with np.errstate(divide="ignore", invalid="ignore"):
        ret5 = np.where((c5 > 0.0) & np.isfinite(c), np.clip(c / c5 - 1.0, -0.25, 0.25), np.nan)
    ret5_lag = _shift_2d(ret5, 1)
    labels, cohesion = _lagged_cluster_state(close)
    t, n = c.shape
    out = np.full((t, n), np.nan, dtype=np.float64)

    for i in range(t):
        row_l = labels[i]
        uniq = np.unique(row_l[row_l >= 0])
        for cid in uniq:
            idx = np.where(row_l == cid)[0]
            if idx.size < 5:
                continue
            mc = m[i, idx]
            valid_mc = np.isfinite(mc) & (mc > 0.0)
            if np.sum(valid_mc) < 5:
                continue
            cut = float(np.nanquantile(mc[valid_mc], 0.80))
            leaders = idx[valid_mc & (mc >= cut)]
            followers = idx[~(valid_mc & (mc >= cut))]
            if leaders.size == 0 or followers.size == 0:
                continue
            lead_vals = ret5_lag[i, leaders]
            if not np.any(np.isfinite(lead_vals)):
                continue
            lead_ret = float(np.nanmean(lead_vals))
            coh = cohesion[i, followers]
            coh_w = np.where(np.isfinite(coh), np.maximum(coh, 0.0), 0.0)
            out[i, followers] = (lead_ret - ret5[i, followers]) * coh_w
    return _wrap(out, close)


def _cl_rel_ep_divergence(close: pd.DataFrame, pe_ttm: pd.DataFrame) -> pd.DataFrame:
    """Intra-cluster robust (median/MAD) earnings-yield (EP) divergence."""
    pe = _arr(pe_ttm)
    with np.errstate(divide="ignore", invalid="ignore"):
        ep = np.where((pe > 0.0) & (pe < 500.0) & np.isfinite(pe), 1.0 / pe, np.nan)
    labels, _ = _lagged_cluster_state(close)
    t, n = pe.shape
    out = np.full((t, n), np.nan, dtype=np.float64)
    for i in range(t):
        row_l = labels[i]
        for cid in np.unique(row_l[row_l >= 0]):
            idx = np.where(row_l == cid)[0]
            vals = ep[i, idx]
            fin = np.isfinite(vals)
            if np.sum(fin) < 5:
                continue
            v = vals[fin]
            med = float(np.median(v))
            mad = float(np.median(np.abs(v - med)))
            denom = max(1.4826 * mad, 1e-4)
            out[i, idx[fin]] = np.clip((v - med) / denom, -4.0, 4.0)
    return _wrap(out, close)


def _cl_rel_rev_growth_spread(
    close: pd.DataFrame, operating_revenue: pd.DataFrame
) -> pd.DataFrame:
    """Intra-cluster percentile rank spread: YoY revenue growth minus 60d price return."""
    c = _arr(close)
    rev = _arr(operating_revenue)
    rev_lag = _shift_2d(rev, 252)
    c60 = _shift_2d(c, 60)
    with np.errstate(divide="ignore", invalid="ignore"):
        rev_yoy = np.where(
            np.isfinite(rev) & np.isfinite(rev_lag) & (rev_lag > 1e7),
            (rev - rev_lag) / rev_lag,
            np.nan,
        )
        ret60 = np.where((c60 > 0.0) & np.isfinite(c), c / c60 - 1.0, np.nan)

    labels, _ = _lagged_cluster_state(close)
    t, n = c.shape
    out = np.full((t, n), np.nan, dtype=np.float64)
    for i in range(t):
        row_l = labels[i]
        for cid in np.unique(row_l[row_l >= 0]):
            idx = np.where(row_l == cid)[0]
            ok = np.isfinite(rev_yoy[i, idx]) & np.isfinite(ret60[i, idx])
            if np.sum(ok) < 5:
                continue
            sub = idx[ok]
            g = rev_yoy[i, sub]
            r = ret60[i, sub]
            k = sub.size
            rg = (np.argsort(np.argsort(g)).astype(np.float64) + 0.5) / k
            rr = (np.argsort(np.argsort(r)).astype(np.float64) + 0.5) / k
            out[i, sub] = rg - rr
    return _wrap(out, close)


def _cl_mom_crowding_fade_20d(
    close: pd.DataFrame, amount: pd.DataFrame
) -> pd.DataFrame:
    """Fade 20d return amplified when dynamic cluster turnover share is historically crowded."""
    c = _arr(close)
    amt = np.where(np.isfinite(_arr(amount)) & (_arr(amount) > 0.0), _arr(amount), 0.0)
    c20 = _shift_2d(c, 20)
    with np.errstate(divide="ignore", invalid="ignore"):
        ret20 = np.where((c20 > 0.0) & np.isfinite(c), c / c20 - 1.0, np.nan)
    labels, cohesion = _lagged_cluster_state(close)
    t, n = c.shape

    # Per-stock cluster turnover share panel
    cl_share = np.full((t, n), np.nan, dtype=np.float64)
    tot_amt = np.sum(amt, axis=1)
    for i in range(t):
        if tot_amt[i] <= 0.0:
            continue
        row_l = labels[i]
        for cid in np.unique(row_l[row_l >= 0]):
            idx = np.where(row_l == cid)[0]
            cl_share[i, idx] = np.sum(amt[i, idx]) / tot_amt[i]

    share20 = rolling_mean_2d(cl_share, 20, min_periods=5)
    # Trailing causal percentile rank over [t-252, t-1]
    pct_crowd = np.full((t, n), np.nan, dtype=np.float64)
    for i in range(60, t):
        lo = max(0, i - 252)
        hist = share20[lo:i]
        cur = share20[i]
        valid_hist = np.sum(np.isfinite(hist), axis=0) >= 40
        if np.any(valid_hist):
            less = np.sum(hist[:, valid_hist] <= cur[valid_hist][None, :], axis=0)
            denom = np.sum(np.isfinite(hist[:, valid_hist]), axis=0)
            pct_crowd[i, valid_hist] = less / np.maximum(denom, 1)

    c_crowd = pct_crowd * np.clip(np.nan_to_num(cohesion, nan=0.5), 0.0, 1.0)
    # Cross-sectional z-score of ret20
    z_ret = np.full((t, n), np.nan, dtype=np.float64)
    for i in range(t):
        fin = np.isfinite(ret20[i])
        if np.sum(fin) >= 3:
            v = ret20[i, fin]
            sd = float(np.std(v, ddof=0))
            if sd > 1e-12:
                z_ret[i, fin] = (v - float(np.mean(v))) / sd

    weight = np.where(np.isfinite(c_crowd) & (c_crowd >= 0.75), c_crowd, 0.25)
    out = np.where(np.isfinite(z_ret) & np.isfinite(c_crowd), -z_ret * weight, np.nan)
    return _wrap(out, close)


def _cl_flow_diffusion_10d(
    close: pd.DataFrame,
    super_large_inflow: pd.DataFrame,
    large_inflow: pd.DataFrame,
    amount: pd.DataFrame,
    circ_mcap: pd.DataFrame,
) -> pd.DataFrame:
    """Institutional capital diffusion from cluster cap-leaders to accumulating followers."""
    sl = np.nan_to_num(_arr(super_large_inflow), nan=0.0)
    lg = np.nan_to_num(_arr(large_inflow), nan=0.0)
    amt = _arr(amount)
    m = _arr(circ_mcap)
    with np.errstate(divide="ignore", invalid="ignore"):
        inst_flow = np.where((amt > 1e6) & np.isfinite(amt), (sl + lg) / amt, np.nan)
    f5 = rolling_mean_2d(inst_flow, 5, min_periods=3)
    f10 = rolling_mean_2d(inst_flow, 10, min_periods=5)
    f5_lag = _shift_2d(f5, 1)
    labels, _ = _lagged_cluster_state(close)
    t, n = amt.shape
    out = np.full((t, n), np.nan, dtype=np.float64)

    for i in range(t):
        row_l = labels[i]
        for cid in np.unique(row_l[row_l >= 0]):
            idx = np.where(row_l == cid)[0]
            if idx.size < 5:
                continue
            mc = m[i, idx]
            valid_mc = np.isfinite(mc) & (mc > 0.0)
            if np.sum(valid_mc) < 5:
                continue
            cut = float(np.nanquantile(mc[valid_mc], 0.80))
            leaders = idx[valid_mc & (mc >= cut)]
            followers = idx[~(valid_mc & (mc >= cut))]
            if leaders.size == 0 or followers.size == 0:
                continue
            lv = f5_lag[i, leaders]
            if not np.any(np.isfinite(lv)):
                continue
            lead_f5 = float(np.nanmean(lv))
            accel = np.sign(f5[i, followers] - f10[i, followers])
            mult = np.clip(1.0 + np.nan_to_num(accel, nan=0.0), 0.25, 2.0)
            out[i, followers] = (lead_f5 - f5[i, followers]) * mult
    return _wrap(out, close)


def _cl_residual_alpha_stability_60d(close: pd.DataFrame) -> pd.DataFrame:
    """60d idiosyncratic Sharpe relative to leave-one-out dynamic cluster return."""
    c = _arr(close)
    ret = _daily_returns(c)
    labels, _ = _lagged_cluster_state(close)
    t, n = c.shape
    eps = np.full((t, n), np.nan, dtype=np.float64)

    for i in range(t):
        row_r = ret[i]
        row_l = labels[i]
        mkt_fin = np.isfinite(row_r)
        mkt_mean = float(np.mean(row_r[mkt_fin])) if np.any(mkt_fin) else np.nan
        for cid in np.unique(row_l[row_l >= 0]):
            idx = np.where(row_l == cid)[0]
            vals = row_r[idx]
            fin = np.isfinite(vals)
            cnt = int(np.sum(fin))
            if cnt >= 4:
                tot = float(np.sum(vals[fin]))
                loo = (tot - vals[fin]) / (cnt - 1)
                eps[i, idx[fin]] = np.clip(vals[fin] - loo, -0.10, 0.10)
            elif cnt > 0 and np.isfinite(mkt_mean):
                eps[i, idx[fin]] = np.clip(vals[fin] - mkt_mean, -0.10, 0.10)

    mu60 = rolling_mean_2d(eps, 60, min_periods=30)
    sd60 = np.maximum(rolling_std_2d(eps, 60, min_periods=30), 1e-4)
    return _wrap(mu60 / sd60, close)


_CLUSTER_GRAPH_BATCH4_FACTORS: tuple[FactorSpec, ...] = (
    FactorSpec(
        name="cl_lead_lag_cross_mom_5_20",
        compute=_cl_lead_lag_cross_mom_5_20,
        inputs={"close": "daily.close", "circ_mcap": "valuation.circulating_market_cap"},
        lookback=65,
        category="cluster",
        description="ENTRY_OVERLAY: Dynamic cluster cap-leader lagged 5d return minus follower return.",
    ),
    FactorSpec(
        name="cl_rel_ep_divergence",
        compute=_cl_rel_ep_divergence,
        inputs={"close": "daily.close", "pe_ttm": "valuation.pe_ttm"},
        lookback=61,
        category="cluster",
        description="MAIN_POOL: Intra-cluster robust median/MAD earnings-yield divergence.",
    ),
    FactorSpec(
        name="cl_rel_rev_growth_spread",
        compute=_cl_rel_rev_growth_spread,
        inputs={"close": "daily.close", "operating_revenue": "pit.operating_revenue"},
        lookback=252,
        category="cluster",
        description="MAIN_POOL: Intra-cluster rank spread of YoY revenue growth minus 60d return.",
    ),
    FactorSpec(
        name="cl_mom_crowding_fade_20d",
        compute=_cl_mom_crowding_fade_20d,
        inputs={"close": "daily.close", "amount": "daily.amount"},
        lookback=272,
        category="cluster",
        description="REGIME_SCOPED (RISK_OFF/STRESS): Crowding-amplified 20d reversal inside dynamic clusters.",
    ),
    FactorSpec(
        name="cl_flow_diffusion_10d",
        compute=_cl_flow_diffusion_10d,
        inputs={
            "close": "daily.close",
            "super_large_inflow": "money_flow.super_large_net_inflow",
            "large_inflow": "money_flow.large_net_inflow",
            "amount": "daily.amount",
            "circ_mcap": "valuation.circulating_market_cap",
        },
        lookback=65,
        category="cluster",
        description="REGIME_SCOPED (RISK_ON/NEUTRAL): Institutional flow diffusion from cluster leaders to followers.",
    ),
    FactorSpec(
        name="cl_residual_alpha_stability_60d",
        compute=_cl_residual_alpha_stability_60d,
        inputs={"close": "daily.close"},
        lookback=120,
        category="cluster",
        description="MAIN_POOL: 60d idiosyncratic Sharpe relative to leave-one-out dynamic cluster return.",
    ),
)

__all__ = ["_CLUSTER_GRAPH_BATCH4_FACTORS"]
