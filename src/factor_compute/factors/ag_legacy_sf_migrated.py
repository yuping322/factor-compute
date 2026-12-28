"""Migrated truly-missing alpha-governor legacy SF01-SF15 causal operators (17 specs)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from ..model import FactorSpec
from ._panel_ops import (
    cross_sectional_rank_pct,
    rolling_mean_2d,
    rolling_skew_2d,
    rolling_std_2d,
)
from .admitted_v10 import _as_df, _daily_returns, _ind_demean, _rolling_sum_2d

_EPS = 1e-8


def _diff_2d(values: np.ndarray, periods: int) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    out = np.full_like(arr, np.nan, dtype=np.float64)
    if arr.shape[0] > periods >= 1:
        out[periods:] = arr[periods:] - arr[:-periods]
    return out


def _rolling_max_2d(values: np.ndarray, window: int, min_periods: int | None = None) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    n_rows, n_cols = arr.shape
    mp = window if min_periods is None else min_periods
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows >= window >= 1:
        n_win = n_rows - window + 1
        step = max(1, int(32_000_000 // max(1, n_cols * window * 8)))
        for s0 in range(0, n_win, step):
            s1 = min(n_win, s0 + step)
            win = sliding_window_view(arr[s0 : s1 + window - 1], window, axis=0)
            fin = np.isfinite(win)
            cnt = np.sum(fin, axis=2)
            mx = np.max(np.where(fin, win, -np.inf), axis=2)
            out[window - 1 + s0 : window - 1 + s1] = np.where(cnt >= mp, mx, np.nan)
    return out


def _vol_confirm_rev_3d(close: pd.DataFrame, volume: pd.DataFrame) -> pd.DataFrame:
    c = np.asarray(close.to_numpy(dtype=np.float64), dtype=np.float64)
    v = np.asarray(volume.to_numpy(dtype=np.float64), dtype=np.float64)
    rev_r = cross_sectional_rank_pct(_as_df(-_diff_2d(c, 3), close))
    vol_r = cross_sectional_rank_pct(_as_df(rolling_mean_2d(v, 5, min_periods=5), volume))
    return rev_r * vol_r


def _ind_neutral_rev_3d(close: pd.DataFrame, sw_l1: pd.DataFrame) -> pd.DataFrame:
    ret = _daily_returns(close)
    neg_sum3 = -_rolling_sum_2d(ret, window=3, min_periods=3)
    return cross_sectional_rank_pct(_as_df(_ind_demean(neg_sum3, sw_l1), close))


def _vol_surge_3d(volume: pd.DataFrame) -> pd.DataFrame:
    v = np.asarray(volume.to_numpy(dtype=np.float64), dtype=np.float64)
    m3 = rolling_mean_2d(v, 3, min_periods=3)
    m20 = rolling_mean_2d(v, 20, min_periods=20)
    return _as_df(-m3 / (m20 + _EPS), volume)


def _pv_divergence_5d(close: pd.DataFrame, volume: pd.DataFrame) -> pd.DataFrame:
    c = np.asarray(close.to_numpy(dtype=np.float64), dtype=np.float64)
    v = np.asarray(volume.to_numpy(dtype=np.float64), dtype=np.float64)
    return _as_df(-(_diff_2d(c, 5) * _diff_2d(v, 5)), close)


def _ret_skew_5d(close: pd.DataFrame) -> pd.DataFrame:
    ret = _daily_returns(close)
    return _as_df(-rolling_skew_2d(ret, 5), close)


def _turnover_vol_ratio_20d(turnover_rate: pd.DataFrame, volume: pd.DataFrame) -> pd.DataFrame:
    tr = np.asarray(turnover_rate.to_numpy(dtype=np.float64), dtype=np.float64)
    v = np.asarray(volume.to_numpy(dtype=np.float64), dtype=np.float64)
    v_std = rolling_std_2d(v, 20, ddof=1, min_periods=20)
    return _as_df(tr / (v_std + _EPS), turnover_rate)


def _amount_rank_std_20d(amount: pd.DataFrame) -> pd.DataFrame:
    amt_r = cross_sectional_rank_pct(amount).to_numpy(dtype=np.float64)
    return _as_df(-rolling_std_2d(amt_r, 20, ddof=1, min_periods=20), amount)


def _price_structure_5d(high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame) -> pd.DataFrame:
    h = np.asarray(high.to_numpy(dtype=np.float64), dtype=np.float64)
    low_value = np.asarray(low.to_numpy(dtype=np.float64), dtype=np.float64)
    c = np.asarray(close.to_numpy(dtype=np.float64), dtype=np.float64)
    rel_range = (h - low_value) / (c + 0.01)
    return _as_df(-rolling_mean_2d(rel_range, 5, min_periods=5), close)


def _close_to_max_120d(close: pd.DataFrame) -> pd.DataFrame:
    c = np.asarray(close.to_numpy(dtype=np.float64), dtype=np.float64)
    mx = _rolling_max_2d(c, 120, min_periods=120)
    return _as_df(c / (mx + _EPS), close)


def _mom_60d_risk_adj(close: pd.DataFrame) -> pd.DataFrame:
    c = np.asarray(close.to_numpy(dtype=np.float64), dtype=np.float64)
    return _as_df(_diff_2d(c, 60) / (rolling_std_2d(c, 60, ddof=1, min_periods=60) + _EPS), close)


def _log_vol_std_60d(volume: pd.DataFrame) -> pd.DataFrame:
    v = np.asarray(volume.to_numpy(dtype=np.float64), dtype=np.float64)
    lv = np.log1p(np.maximum(v, 0.0))
    return _as_df(-rolling_std_2d(lv, 60, ddof=1, min_periods=60), volume)


def _vol_of_vol_20d(close: pd.DataFrame) -> pd.DataFrame:
    ret = _daily_returns(close)
    short_vol = rolling_std_2d(ret, 5, ddof=1, min_periods=5)
    return _as_df(-rolling_std_2d(short_vol, 20, ddof=1, min_periods=20), close)


def _ind_low_vol_20d(close: pd.DataFrame, sw_l1: pd.DataFrame) -> pd.DataFrame:
    c = np.asarray(close.to_numpy(dtype=np.float64), dtype=np.float64)
    lv_rank = cross_sectional_rank_pct(_as_df(-rolling_std_2d(c, 20, ddof=1, min_periods=20), close)).to_numpy(dtype=np.float64)
    return cross_sectional_rank_pct(_as_df(_ind_demean(lv_rank, sw_l1), close))


def _sharpe_ratio_20d(close: pd.DataFrame) -> pd.DataFrame:
    ret = _daily_returns(close)
    mu = rolling_mean_2d(ret, 20, min_periods=20)
    sd = rolling_std_2d(ret, 20, ddof=1, min_periods=20)
    return _as_df(mu / (sd + _EPS), close)


def _margin_ind_neut_20d(margin_balance: pd.DataFrame, sw_l1: pd.DataFrame) -> pd.DataFrame:
    mb = np.asarray(margin_balance.to_numpy(dtype=np.float64), dtype=np.float64)
    mb_20 = rolling_mean_2d(-mb, 20, min_periods=10)
    return cross_sectional_rank_pct(_as_df(_ind_demean(mb_20, sw_l1), margin_balance))


def _north_margin_combo_20d(north_net_inflow: pd.DataFrame, margin_balance: pd.DataFrame) -> pd.DataFrame:
    nf = np.asarray(north_net_inflow.to_numpy(dtype=np.float64), dtype=np.float64)
    mb = np.asarray(margin_balance.to_numpy(dtype=np.float64), dtype=np.float64)
    r_nf = cross_sectional_rank_pct(_as_df(rolling_mean_2d(nf, 20, min_periods=20), north_net_inflow))
    r_mb = cross_sectional_rank_pct(_as_df(rolling_mean_2d(-mb, 20, min_periods=20), margin_balance))
    return r_nf + r_mb


def _neg_smart_money_20d(close: pd.DataFrame, volume: pd.DataFrame) -> pd.DataFrame:
    ret = _daily_returns(close)
    v = np.asarray(volume.to_numpy(dtype=np.float64), dtype=np.float64)
    daily_sm = np.abs(ret) / (np.sqrt(np.maximum(v, 0.0)) + _EPS)
    return _as_df(-rolling_mean_2d(daily_sm, 20, min_periods=20), close)


_AG_LEGACY_SF_MIGRATED_FACTORS: tuple[FactorSpec, ...] = (
    FactorSpec(name="vol_confirm_rev_3d", compute=_vol_confirm_rev_3d, inputs={"close": "daily.close", "volume": "daily.volume"}, lookback=5, category="microstructure", description="rank(-delta(close,3)) * rank(mean(volume,5))"),
    FactorSpec(name="ind_neutral_rev_3d", compute=_ind_neutral_rev_3d, inputs={"close": "daily.close", "sw_l1": "industry.sw_l1"}, lookback=4, category="momentum", description="rank(ind_demean(-sum(returns,3), sw_l1))"),
    FactorSpec(name="vol_surge_3d", compute=_vol_surge_3d, inputs={"volume": "daily.volume"}, lookback=20, category="volume", description="-mean(volume,3) / (mean(volume,20) + 1e-8)"),
    FactorSpec(name="pv_divergence_5d", compute=_pv_divergence_5d, inputs={"close": "daily.close", "volume": "daily.volume"}, lookback=5, category="price_volume", description="-(delta(close,5) * delta(volume,5))"),
    FactorSpec(name="ret_skew_5d", compute=_ret_skew_5d, inputs={"close": "daily.close"}, lookback=6, category="higher_moment", description="-rolling_skew(returns, 5)"),
    FactorSpec(name="turnover_vol_ratio_20d", compute=_turnover_vol_ratio_20d, inputs={"turnover_rate": "daily.turnover_rate", "volume": "daily.volume"}, lookback=20, category="microstructure", description="turnover_rate / (std(volume,20) + 1e-8)"),
    FactorSpec(name="amount_rank_std_20d", compute=_amount_rank_std_20d, inputs={"amount": "daily.amount"}, lookback=20, category="microstructure", description="-std(rank(amount), 20)"),
    FactorSpec(name="price_structure_5d", compute=_price_structure_5d, inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"}, lookback=5, category="microstructure", description="-mean((high-low)/(close+0.01), 5)"),
    FactorSpec(name="close_to_max_120d", compute=_close_to_max_120d, inputs={"close": "daily.close"}, lookback=120, category="momentum", description="close / (rolling_max(close,120) + 1e-8)"),
    FactorSpec(name="mom_60d_risk_adj", compute=_mom_60d_risk_adj, inputs={"close": "daily.close"}, lookback=60, category="momentum", description="delta(close,60) / (std(close,60) + 1e-8)"),
    FactorSpec(name="log_vol_std_60d", compute=_log_vol_std_60d, inputs={"volume": "daily.volume"}, lookback=60, category="volume", description="-std(log1p(volume), 60)"),
    FactorSpec(name="vol_of_vol_20d", compute=_vol_of_vol_20d, inputs={"close": "daily.close"}, lookback=25, category="volatility", description="-std(std(returns,5), 20)"),
    FactorSpec(name="ind_low_vol_20d", compute=_ind_low_vol_20d, inputs={"close": "daily.close", "sw_l1": "industry.sw_l1"}, lookback=20, category="volatility", description="rank(ind_demean(rank(-std(close,20)), sw_l1))"),
    FactorSpec(name="sharpe_ratio_20d", compute=_sharpe_ratio_20d, inputs={"close": "daily.close"}, lookback=20, category="risk", description="mean(returns,20) / (std(returns,20) + 1e-8)"),
    FactorSpec(name="margin_ind_neut_20d", compute=_margin_ind_neut_20d, inputs={"margin_balance": "cross_asset.margin_balance", "sw_l1": "industry.sw_l1"}, lookback=20, category="smart_money", description="rank(ind_demean(mean(-margin_balance,20), sw_l1))"),
    FactorSpec(name="north_margin_combo_20d", compute=_north_margin_combo_20d, inputs={"north_net_inflow": "northbound.market_net_inflow", "margin_balance": "cross_asset.margin_balance"}, lookback=20, category="smart_money", description="rank(mean(north_net_inflow,20)) + rank(mean(-margin_balance,20))"),
    FactorSpec(name="neg_smart_money_20d", compute=_neg_smart_money_20d, inputs={"close": "daily.close", "volume": "daily.volume"}, lookback=21, category="smart_money", description="-mean(|returns| / (sqrt(volume) + 1e-8), 20) OHLCV proxy"),
)

__all__ = ["_AG_LEGACY_SF_MIGRATED_FACTORS"]
