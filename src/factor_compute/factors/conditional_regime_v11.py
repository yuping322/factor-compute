"""Alpha-Governor v11 Conditional Regime (Top-10) + Cluster-Relative Alpha Batch-1 (3) factors.

All 13 factors are strictly causal (t <= now), pure NumPy/Pandas with zero SciPy
dependency and zero pandas rolling/ewm calls (100% compliant with
``tools/check_architecture.py``). Every input field is a verified canonical field
from ``qdata_provider.py``; margin fields are explicitly lagged by 1 trading day
to respect Tushare's T+1 08:30 CST publication schedule.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from ..model import FactorSpec
from ._panel_ops import rolling_mean_2d


def _to_f64(panel: pd.DataFrame) -> np.ndarray:
    arr = np.asarray(panel.to_numpy(dtype=np.float64), dtype=np.float64)
    return np.where(np.isfinite(arr), arr, np.nan)


def _as_df(arr: np.ndarray, ref: pd.DataFrame) -> pd.DataFrame:
    clean = np.where(np.isfinite(arr), arr, np.nan)
    return pd.DataFrame(clean, index=ref.index, columns=ref.columns)


def _safe_div(num: np.ndarray, den: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    out = np.full_like(num, np.nan, dtype=np.float64)
    valid = np.isfinite(num) & np.isfinite(den) & (np.abs(den) > eps)
    np.divide(num, den, out=out, where=valid)
    return out


def _shift_2d(arr: np.ndarray, periods: int) -> np.ndarray:
    out = np.full_like(arr, np.nan, dtype=np.float64)
    if 0 < periods < arr.shape[0]:
        out[periods:] = arr[:-periods]
    return out


def _daily_returns(close: pd.DataFrame) -> np.ndarray:
    c = _to_f64(close)
    c = np.where(c > 0.0, c, np.nan)
    return _safe_div(c, _shift_2d(c, 1)) - 1.0


def _rolling_sum_2d(values: np.ndarray, window: int, min_periods: int) -> np.ndarray:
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


def _rolling_max_2d(values: np.ndarray, window: int, min_periods: int) -> np.ndarray:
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
            mx = np.max(np.where(fin, win, -np.inf), axis=2)
            out[window - 1 + s0 : window - 1 + s1] = np.where(cnt >= min_periods, mx, np.nan)
    if min_periods < window:
        for t in range(min(window - 1, n_rows)):
            sub = arr[: t + 1]
            fin = np.isfinite(sub)
            cnt = np.sum(fin, axis=0)
            mx = np.max(np.where(fin, sub, -np.inf), axis=0)
            out[t] = np.where(cnt >= min_periods, mx, np.nan)
    return out


def _rolling_min_2d(values: np.ndarray, window: int, min_periods: int) -> np.ndarray:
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
            mn = np.min(np.where(fin, win, np.inf), axis=2)
            out[window - 1 + s0 : window - 1 + s1] = np.where(cnt >= min_periods, mn, np.nan)
    if min_periods < window:
        for t in range(min(window - 1, n_rows)):
            sub = arr[: t + 1]
            fin = np.isfinite(sub)
            cnt = np.sum(fin, axis=0)
            mn = np.min(np.where(fin, sub, np.inf), axis=0)
            out[t] = np.where(cnt >= min_periods, mn, np.nan)
    return out


def _group_stats_row(
    vals: np.ndarray,
    groups: np.ndarray,
    *,
    min_group_size: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-group (mean, std, top_decile_mean) for one cross-section."""
    n = vals.size
    g_mean = np.full(n, np.nan, dtype=np.float64)
    g_std = np.full(n, np.nan, dtype=np.float64)
    g_top = np.full(n, np.nan, dtype=np.float64)

    fin_all = np.isfinite(vals)
    if int(np.sum(fin_all)) < 2:
        return g_mean, g_std, g_top

    global_mean = float(np.mean(vals[fin_all]))
    global_std = float(np.std(vals[fin_all], ddof=0))
    global_top = float(np.quantile(vals[fin_all], 0.90))

    buckets: dict[str, list[int]] = {}
    for j in range(n):
        if not fin_all[j]:
            continue
        raw_g = groups[j]
        lbl = "" if (raw_g is None or (isinstance(raw_g, float) and np.isnan(raw_g))) else str(raw_g).strip()
        if lbl:
            buckets.setdefault(lbl, []).append(j)

    g_mean[fin_all] = global_mean
    g_std[fin_all] = global_std
    g_top[fin_all] = global_top

    for idxs in buckets.values():
        if len(idxs) < min_group_size:
            continue
        idx_arr = np.asarray(idxs, dtype=np.int64)
        sub = vals[idx_arr]
        g_mean[idx_arr] = float(np.mean(sub))
        g_std[idx_arr] = float(np.std(sub, ddof=0))
        g_top[idx_arr] = float(np.quantile(sub, 0.90))

    return g_mean, g_std, g_top


# =====================================================================
# Part 1: Top-5 Risk-On Conditional Factors (regime_affinity = +1)
# =====================================================================

def _cond_ro_up_vol_skew_20d(close: pd.DataFrame, volume: pd.DataFrame) -> pd.DataFrame:
    ret = _daily_returns(close)
    vol = np.maximum(_to_f64(volume.reindex_like(close)), 0.0)
    up = np.where(np.isfinite(ret) & (ret > 0.0), ret * vol, 0.0)
    dn = np.where(np.isfinite(ret) & (ret < 0.0), np.abs(ret) * vol, 0.0)
    valid = np.isfinite(ret) & np.isfinite(vol)
    s_up = _rolling_sum_2d(np.where(valid, up, np.nan), 20, 10)
    s_dn = _rolling_sum_2d(np.where(valid, dn, np.nan), 20, 10)
    return _as_df(_safe_div(s_up - s_dn, s_up + s_dn + 1e-8), close)


def _cond_ro_super_large_flow_accel_10d(
    super_large_net_inflow: pd.DataFrame,
    large_net_inflow: pd.DataFrame,
    amount: pd.DataFrame,
) -> pd.DataFrame:
    sl = _to_f64(super_large_net_inflow.reindex_like(amount))
    lg = _to_f64(large_net_inflow.reindex_like(amount))
    a = _to_f64(amount)
    ratio = _safe_div(sl + lg, np.maximum(a, 1e-6))
    m5 = rolling_mean_2d(ratio, 5, min_periods=3)
    m20 = rolling_mean_2d(ratio, 20, min_periods=10)
    return _as_df(m5 - m20, amount)


def _cond_ro_margin_buy_momentum_10d(
    margin_buy: pd.DataFrame,
    circulating_market_cap: pd.DataFrame,
) -> pd.DataFrame:
    # Strict PIT lag: Tushare margin_detail publishes at T+1 08:30 CST
    buy_lag1 = _shift_2d(_to_f64(margin_buy), 1)
    cmv_lag1 = _shift_2d(_to_f64(circulating_market_cap.reindex_like(margin_buy)), 1)
    intensity = _safe_div(buy_lag1, np.maximum(cmv_lag1, 1e-6))
    m5 = rolling_mean_2d(intensity, 5, min_periods=3)
    m20 = rolling_mean_2d(intensity, 20, min_periods=10)
    return _as_df(_safe_div(m5 - m20, np.abs(m20) + 1e-8), margin_buy)


def _cond_ro_breakout_efficiency_20d(
    close: pd.DataFrame,
    high: pd.DataFrame,
    low: pd.DataFrame,
) -> pd.DataFrame:
    c = _to_f64(close)
    h = _to_f64(high.reindex_like(close))
    l = _to_f64(low.reindex_like(close))
    net_move = c - _shift_2d(c, 20)
    path_len = _rolling_sum_2d(np.abs(c - _shift_2d(c, 1)), 20, 10)
    eff = _safe_div(net_move, path_len + 1e-8)
    hi20 = _rolling_max_2d(h, 20, 10)
    lo20 = _rolling_min_2d(l, 20, 10)
    pos = _safe_div(c - lo20, hi20 - lo20 + 1e-8)
    return _as_df(eff * pos, close)


def _cond_ro_retail_crowd_fade_10d(
    small_net_inflow: pd.DataFrame,
    amount: pd.DataFrame,
) -> pd.DataFrame:
    sm = _to_f64(small_net_inflow.reindex_like(amount))
    a = _to_f64(amount)
    share = _safe_div(sm, np.maximum(a, 1e-6))
    m5 = rolling_mean_2d(share, 5, min_periods=3)
    m20 = rolling_mean_2d(share, 20, min_periods=10)
    return _as_df(-(m5 - m20), amount)


# =====================================================================
# Part 2: Top-5 Risk-Off Conditional Factors (regime_affinity = -1)
# =====================================================================

def _cond_rf_fcf_yield_quality(
    net_operate_cash_flow_ttm: pd.DataFrame,
    market_cap: pd.DataFrame,
    total_liabilities: pd.DataFrame,
    total_assets: pd.DataFrame,
) -> pd.DataFrame:
    ocf = _to_f64(net_operate_cash_flow_ttm)
    mc = _to_f64(market_cap.reindex_like(net_operate_cash_flow_ttm))
    liab = _to_f64(total_liabilities.reindex_like(net_operate_cash_flow_ttm))
    assets = _to_f64(total_assets.reindex_like(net_operate_cash_flow_ttm))
    cf_yield = _safe_div(ocf, np.maximum(mc, 1e-6))
    lev = np.clip(_safe_div(liab, np.maximum(assets, 1e-6)), 0.0, 1.0)
    return _as_df(cf_yield * (1.0 - lev), net_operate_cash_flow_ttm)


def _cond_rf_dividend_stability_yield(
    dv_ttm: pd.DataFrame,
    close: pd.DataFrame,
) -> pd.DataFrame:
    dv = np.maximum(_to_f64(dv_ttm), 0.0)
    ret = _daily_returns(close.reindex_like(dv_ttm))
    neg_ret = np.where(np.isfinite(ret), np.minimum(ret, 0.0), np.nan)
    down_vol = np.sqrt(np.maximum(rolling_mean_2d(neg_ret ** 2, 60, min_periods=20), 1e-10))
    return _as_df(_safe_div(dv, down_vol + 1e-4), dv_ttm)


def _cond_rf_repurchase_intensity(
    repurchase_amount: pd.DataFrame,
    market_cap: pd.DataFrame,
) -> pd.DataFrame:
    r_arr = np.maximum(_to_f64(repurchase_amount), 0.0)
    mc = _to_f64(market_cap.reindex_like(repurchase_amount))
    return _as_df(_safe_div(r_arr, np.maximum(mc, 1e-6)), repurchase_amount)


def _cond_rf_downside_beta_defense_60d(close: pd.DataFrame) -> pd.DataFrame:
    c = _to_f64(close)
    ret = _daily_returns(close)
    neg_sq = np.where(np.isfinite(ret), np.minimum(ret, 0.0) ** 2, np.nan)
    down_vol = np.sqrt(np.maximum(rolling_mean_2d(neg_sq, 60, min_periods=20), 0.0))
    peak60 = _rolling_max_2d(c, 60, 20)
    dd60 = _safe_div(c, peak60) - 1.0
    return _as_df(-down_vol + 0.25 * dd60, close)


def _cond_rf_shareholder_concentration_change(
    num_shareholders_change_pct: pd.DataFrame,
) -> pd.DataFrame:
    return _as_df(-_to_f64(num_shareholders_change_pct), num_shareholders_change_pct)


# =====================================================================
# Part 3: Pure Stateless Cluster-Relative Alpha Batch-1 Operators
# =====================================================================

def compute_cluster_relative_mr_5d(
    close: pd.DataFrame,
    group_panel: pd.DataFrame,
    *,
    min_group_size: int = 3,
) -> pd.DataFrame:
    """5-day mean-reversion relative to dynamic cluster (or SW-L1 peer group)."""
    c = _to_f64(close)
    ret5 = _safe_div(c, _shift_2d(c, 5)) - 1.0
    g_arr = group_panel.reindex(index=close.index, columns=close.columns).to_numpy(dtype=object)
    out = np.full_like(ret5, np.nan, dtype=np.float64)
    for t in range(ret5.shape[0]):
        g_mean, g_std, _ = _group_stats_row(ret5[t], g_arr[t], min_group_size=min_group_size)
        out[t] = -_safe_div(ret5[t] - g_mean, np.maximum(g_std, 1e-6))
    return _as_df(out, close)


def compute_cluster_relative_lf_3d(
    close: pd.DataFrame,
    group_panel: pd.DataFrame,
    *,
    min_group_size: int = 3,
) -> pd.DataFrame:
    """3-day leader-follower catch-up spread within cluster/peer group."""
    c = _to_f64(close)
    ret3 = _safe_div(c, _shift_2d(c, 3)) - 1.0
    g_arr = group_panel.reindex(index=close.index, columns=close.columns).to_numpy(dtype=object)
    out = np.full_like(ret3, np.nan, dtype=np.float64)
    for t in range(ret3.shape[0]):
        _, g_std, g_top = _group_stats_row(ret3[t], g_arr[t], min_group_size=min_group_size)
        out[t] = _safe_div(g_top - ret3[t], np.maximum(g_std, 1e-6))
    return _as_df(out, close)


def compute_cluster_dispersion_gr_5d(
    close: pd.DataFrame,
    group_panel: pd.DataFrame,
    *,
    min_group_size: int = 3,
) -> pd.DataFrame:
    """5-day dispersion-gated reversal: amplifies peer reversal when intra-group dispersion is high."""
    c = _to_f64(close)
    ret5 = _safe_div(c, _shift_2d(c, 5)) - 1.0
    g_arr = group_panel.reindex(index=close.index, columns=close.columns).to_numpy(dtype=object)
    n_rows, n_cols = ret5.shape
    raw_rev = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    disp_mat = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    for t in range(n_rows):
        g_mean, g_std, _ = _group_stats_row(ret5[t], g_arr[t], min_group_size=min_group_size)
        raw_rev[t] = -(ret5[t] - g_mean)
        disp_mat[t] = g_std
    disp_base = rolling_mean_2d(disp_mat, 60, min_periods=20)
    disp_gate = np.clip(_safe_div(disp_mat, np.maximum(disp_base, 1e-6)), 0.5, 2.0)
    return _as_df(raw_rev * disp_gate, close)


def _cr_mr_5d(close: pd.DataFrame, sw_l1: pd.DataFrame) -> pd.DataFrame:
    return compute_cluster_relative_mr_5d(close, sw_l1)


def _cr_lf_3d(close: pd.DataFrame, sw_l1: pd.DataFrame) -> pd.DataFrame:
    return compute_cluster_relative_lf_3d(close, sw_l1)


def _cd_gr_5d(close: pd.DataFrame, sw_l1: pd.DataFrame) -> pd.DataFrame:
    return compute_cluster_dispersion_gr_5d(close, sw_l1)


_CONDITIONAL_REGIME_V11_FACTORS: tuple[FactorSpec, ...] = (
    FactorSpec(
        name="cond_ro_up_vol_skew_20d",
        compute=_cond_ro_up_vol_skew_20d,
        inputs={"close": "daily.close", "volume": "daily.volume"},
        lookback=21,
        category="conditional_risk_on",
        description="Risk-On conditional: 20d upside vs downside volume-weighted return asymmetry.",
    ),
    FactorSpec(
        name="cond_ro_super_large_flow_accel_10d",
        compute=_cond_ro_super_large_flow_accel_10d,
        inputs={
            "super_large_net_inflow": "money_flow.super_large_net_inflow",
            "large_net_inflow": "money_flow.large_net_inflow",
            "amount": "daily.amount",
        },
        lookback=20,
        category="conditional_risk_on",
        description="Risk-On conditional: 5d vs 20d super-large+large net inflow acceleration scaled by amount.",
    ),
    FactorSpec(
        name="cond_ro_margin_buy_momentum_10d",
        compute=_cond_ro_margin_buy_momentum_10d,
        inputs={
            "margin_buy": "margin.buy",
            "circulating_market_cap": "valuation.circulating_market_cap",
        },
        lookback=21,
        category="conditional_risk_on",
        description="Risk-On conditional: T-1 lagged margin buy surge vs 20d baseline scaled by circulating market cap.",
    ),
    FactorSpec(
        name="cond_ro_breakout_efficiency_20d",
        compute=_cond_ro_breakout_efficiency_20d,
        inputs={"close": "daily.close", "high": "daily.high", "low": "daily.low"},
        lookback=21,
        category="conditional_risk_on",
        description="Risk-On conditional: 20d Kaufman efficiency ratio times 20d high proximity.",
    ),
    FactorSpec(
        name="cond_ro_retail_crowd_fade_10d",
        compute=_cond_ro_retail_crowd_fade_10d,
        inputs={"small_net_inflow": "money_flow.small_net_inflow", "amount": "daily.amount"},
        lookback=20,
        category="conditional_risk_on",
        description="Risk-On conditional: negative 5d vs 20d small-order net inflow share surge.",
    ),
    FactorSpec(
        name="cond_rf_fcf_yield_quality",
        compute=_cond_rf_fcf_yield_quality,
        inputs={
            "net_operate_cash_flow_ttm": "fundamental.net_operate_cash_flow_ttm",
            "market_cap": "valuation.market_cap",
            "total_liabilities": "fundamental.total_liabilities",
            "total_assets": "fundamental.total_assets",
        },
        lookback=1,
        category="conditional_risk_off",
        description="Risk-Off conditional: operating cash flow TTM yield damped by leverage ratio.",
    ),
    FactorSpec(
        name="cond_rf_dividend_stability_yield",
        compute=_cond_rf_dividend_stability_yield,
        inputs={"dv_ttm": "valuation.dv_ttm", "close": "daily.close"},
        lookback=61,
        category="conditional_risk_off",
        description="Risk-Off conditional: TTM dividend yield divided by 60d downside semi-volatility.",
    ),
    FactorSpec(
        name="cond_rf_repurchase_intensity",
        compute=_cond_rf_repurchase_intensity,
        inputs={"repurchase_amount": "fundamental.repurchase_amount", "market_cap": "valuation.market_cap"},
        lookback=1,
        category="conditional_risk_off",
        description="Risk-Off conditional: share repurchase amount scaled by total market cap.",
    ),
    FactorSpec(
        name="cond_rf_downside_beta_defense_60d",
        compute=_cond_rf_downside_beta_defense_60d,
        inputs={"close": "daily.close"},
        lookback=61,
        category="conditional_risk_off",
        description="Risk-Off conditional: negative 60d downside semi-volatility plus drawdown resilience.",
    ),
    FactorSpec(
        name="cond_rf_shareholder_concentration_change",
        compute=_cond_rf_shareholder_concentration_change,
        inputs={"num_shareholders_change_pct": "shareholder.num_shareholders_change_pct"},
        lookback=1,
        category="conditional_risk_off",
        description="Risk-Off conditional: negative shareholder count change pct (chip concentration).",
    ),
    FactorSpec(
        name="cr_mr_5d",
        compute=_cr_mr_5d,
        inputs={"close": "daily.close", "sw_l1": "industry.sw_l1"},
        lookback=6,
        category="cluster_relative_alpha",
        description="Cluster-relative 5d mean-reversion z-score (dynamic cluster or SW-L1 peer group).",
    ),
    FactorSpec(
        name="cr_lf_3d",
        compute=_cr_lf_3d,
        inputs={"close": "daily.close", "sw_l1": "industry.sw_l1"},
        lookback=4,
        category="cluster_relative_alpha",
        description="Cluster-relative 3d leader-follower catch-up spread (peer top-decile minus stock).",
    ),
    FactorSpec(
        name="cd_gr_5d",
        compute=_cd_gr_5d,
        inputs={"close": "daily.close", "sw_l1": "industry.sw_l1"},
        lookback=66,
        category="cluster_relative_alpha",
        description="Cluster-relative 5d dispersion-gated peer reversal.",
    ),
)

__all__ = [
    "_CONDITIONAL_REGIME_V11_FACTORS",
    "compute_cluster_dispersion_gr_5d",
    "compute_cluster_relative_lf_3d",
    "compute_cluster_relative_mr_5d",
]
