"""Migrated truly-missing alpha-governor v9.2 candidate factors (17 specs).

Strictly causal (t <= now), pure NumPy/Pandas with zero SciPy dependency and
zero pandas rolling/ewm calls.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from ..model import FactorSpec
from ._panel_ops import rolling_mean_2d, rolling_std_2d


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


def _rolling_median_2d(values: np.ndarray, window: int, min_periods: int) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    n_rows, n_cols = arr.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows == 0 or window <= 0:
        return out
    for t in range(n_rows):
        lo = max(0, t - window + 1)
        sub = arr[lo : t + 1]
        fin = np.isfinite(sub)
        cnt = np.sum(fin, axis=0)
        ok = cnt >= min_periods
        if np.any(ok):
            with np.errstate(all="ignore"):
                med = np.nanmedian(sub[:, ok], axis=0)
            out[t, ok] = med
    return out


def _cs_zscore_2d(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    out = np.full_like(arr, np.nan, dtype=np.float64)
    for t in range(arr.shape[0]):
        row = arr[t]
        fin = np.isfinite(row)
        if int(np.sum(fin)) < 2:
            continue
        vals = row[fin]
        sd = float(np.std(vals, ddof=1))
        if sd > 1e-12:
            out[t, fin] = (vals - float(np.mean(vals))) / sd
    return out


def _intraday_rev_clean_20d(open_: pd.DataFrame, close: pd.DataFrame) -> pd.DataFrame:
    o = _to_f64(open_.reindex_like(close))
    c = _to_f64(close)
    id_ret = _safe_div(c, np.where(o > 0.0, o, np.nan)) - 1.0
    return _as_df(-_rolling_sum_2d(id_ret, window=20, min_periods=12), close)


def _amihud_elasticity_60d(close: pd.DataFrame, amount: pd.DataFrame) -> pd.DataFrame:
    ret = np.abs(_daily_returns(close))
    amt = _to_f64(amount.reindex_like(close))
    amihud = _safe_div(ret, np.where(amt > 0.0, amt, np.nan))
    a20 = rolling_mean_2d(amihud, 20, min_periods=12)
    a60 = rolling_mean_2d(amihud, 60, min_periods=35)
    ratio = np.clip(_safe_div(a20 + 1e-12, a60 + 1e-12), 1e-4, 1e4)
    out = np.where(np.isfinite(ratio) & (ratio > 0.0), -np.log(ratio), np.nan)
    return _as_df(out, close)


def _vol_of_vol_60d(close: pd.DataFrame) -> pd.DataFrame:
    ret = _daily_returns(close)
    v10 = rolling_std_2d(ret, 10, ddof=1, min_periods=7)
    vov = rolling_std_2d(v10, 60, ddof=1, min_periods=35)
    return _as_df(-vov, close)


def _downside_semi_vol_ratio_60d(close: pd.DataFrame) -> pd.DataFrame:
    ret = _daily_returns(close)
    neg_sq = np.where(np.isfinite(ret), np.minimum(ret, 0.0) ** 2, np.nan)
    tot_sq = np.where(np.isfinite(ret), ret ** 2, np.nan)
    m_neg = rolling_mean_2d(neg_sq, 60, min_periods=35)
    m_tot = rolling_mean_2d(tot_sq, 60, min_periods=35)
    share = np.clip(_safe_div(m_neg, m_tot), 0.0, 1.0)
    return _as_df(-np.sqrt(share), close)


def _range_efficiency_20d(
    open_: pd.DataFrame, high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame
) -> pd.DataFrame:
    o = _to_f64(open_.reindex_like(close))
    h = _to_f64(high.reindex_like(close))
    lo = _to_f64(low.reindex_like(close))
    c = _to_f64(close)
    span = np.maximum(h - lo, 1e-8)
    eff = np.clip(_safe_div(np.abs(c - o), span), 0.0, 1.0)
    mom20 = _safe_div(c, _shift_2d(c, 20)) - 1.0
    out = rolling_mean_2d(eff, 20, min_periods=12) * np.sign(mom20)
    return _as_df(out, close)


def _high_vol_ret_divergence_20d(close: pd.DataFrame, turnover: pd.DataFrame) -> pd.DataFrame:
    ret = _daily_returns(close)
    to = _to_f64(turnover.reindex_like(close))
    to_med = _rolling_median_2d(to, 20, min_periods=12)
    hi_ret = np.where(np.isfinite(ret) & np.isfinite(to) & np.isfinite(to_med), np.where(to > to_med, ret, 0.0), np.nan)
    return _as_df(-rolling_mean_2d(hi_ret, 20, min_periods=12), close)


def _low_vol_drift_20d(close: pd.DataFrame, turnover: pd.DataFrame) -> pd.DataFrame:
    ret = _daily_returns(close)
    to = _to_f64(turnover.reindex_like(close))
    to_med = _rolling_median_2d(to, 20, min_periods=12)
    lo_ret = np.where(np.isfinite(ret) & np.isfinite(to) & np.isfinite(to_med), np.where(to <= to_med, ret, 0.0), np.nan)
    return _as_df(rolling_mean_2d(lo_ret, 20, min_periods=12), close)


def _turnover_cv_60d(turnover: pd.DataFrame) -> pd.DataFrame:
    to = _to_f64(turnover)
    mu = rolling_mean_2d(to, 60, min_periods=35)
    sd = rolling_std_2d(to, 60, ddof=1, min_periods=35)
    return _as_df(-_safe_div(sd, mu), turnover)


def _close_pos_in_range_20d(high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame) -> pd.DataFrame:
    h = _to_f64(high.reindex_like(close))
    lo = _to_f64(low.reindex_like(close))
    c = _to_f64(close)
    span = np.maximum(h - lo, 1e-8)
    cpr = np.clip(_safe_div(c - lo, span), 0.0, 1.0)
    return _as_df(-rolling_mean_2d(cpr, 20, min_periods=12), close)


def _mf_elg_net_ratio_20d(super_large_net_inflow: pd.DataFrame, amount: pd.DataFrame) -> pd.DataFrame:
    elg = _to_f64(super_large_net_inflow)
    amt = _to_f64(amount.reindex_like(super_large_net_inflow))
    ratio = _safe_div(elg, np.where(amt > 0.0, amt, np.nan))
    return _as_df(rolling_mean_2d(ratio, 20, min_periods=12), super_large_net_inflow)


def _mf_smart_minus_retail_20d(
    super_large_net_inflow: pd.DataFrame,
    large_net_inflow: pd.DataFrame,
    small_net_inflow: pd.DataFrame,
    amount: pd.DataFrame,
) -> pd.DataFrame:
    elg = _to_f64(super_large_net_inflow)
    lg = _to_f64(large_net_inflow.reindex_like(super_large_net_inflow))
    sm = _to_f64(small_net_inflow.reindex_like(super_large_net_inflow))
    amt = _to_f64(amount.reindex_like(super_large_net_inflow))
    ratio = _safe_div((elg + lg) - sm, np.where(amt > 0.0, amt, np.nan))
    return _as_df(rolling_mean_2d(ratio, 20, min_periods=12), super_large_net_inflow)


def _mf_inflow_persistence_20d(net_inflow: pd.DataFrame) -> pd.DataFrame:
    nf = _to_f64(net_inflow)
    pos = np.where(np.isfinite(nf), (nf > 0.0).astype(np.float64), np.nan)
    return _as_df(rolling_mean_2d(pos, 20, min_periods=12), net_inflow)


def _mf_elg_accel_10_40d(super_large_net_inflow: pd.DataFrame, amount: pd.DataFrame) -> pd.DataFrame:
    elg = _to_f64(super_large_net_inflow)
    amt = _to_f64(amount.reindex_like(super_large_net_inflow))
    ratio = _safe_div(elg, np.where(amt > 0.0, amt, np.nan))
    m10 = rolling_mean_2d(ratio, 10, min_periods=7)
    m40 = rolling_mean_2d(ratio, 40, min_periods=25)
    return _as_df(m10 - m40, super_large_net_inflow)


def _mf_price_divergence_20d(
    super_large_net_inflow: pd.DataFrame, amount: pd.DataFrame, close: pd.DataFrame
) -> pd.DataFrame:
    elg = _to_f64(super_large_net_inflow.reindex_like(close))
    amt = _to_f64(amount.reindex_like(close))
    c = _to_f64(close)
    elg20 = rolling_mean_2d(_safe_div(elg, np.where(amt > 0.0, amt, np.nan)), 20, min_periods=12)
    ret20 = _safe_div(c, _shift_2d(c, 20)) - 1.0
    return _as_df(_cs_zscore_2d(elg20) - _cs_zscore_2d(ret20), close)


def _margin_net_buy_20d(
    margin_buy: pd.DataFrame, margin_repay: pd.DataFrame, market_cap: pd.DataFrame
) -> pd.DataFrame:
    buy = _to_f64(margin_buy)
    repay = _to_f64(margin_repay.reindex_like(margin_buy))
    mv = _to_f64(market_cap.reindex_like(margin_buy))
    ratio = _safe_div(buy - repay, np.where(mv > 0.0, mv, np.nan))
    return _as_df(rolling_mean_2d(ratio, 20, min_periods=12), margin_buy)


def _margin_bal_chg_20d(margin_balance: pd.DataFrame) -> pd.DataFrame:
    bal = _to_f64(margin_balance)
    return _as_df(_safe_div(bal, _shift_2d(bal, 20)) - 1.0, margin_balance)


def _margin_crowding_rev_60d(margin_balance: pd.DataFrame, market_cap: pd.DataFrame) -> pd.DataFrame:
    bal = _to_f64(margin_balance)
    mv = _to_f64(market_cap.reindex_like(margin_balance))
    ratio = _safe_div(bal, np.where(mv > 0.0, mv, np.nan))
    return _as_df(-rolling_mean_2d(ratio, 60, min_periods=20), margin_balance)


_AG_CANDIDATE_MIGRATED_FACTORS: tuple[FactorSpec, ...] = (
    FactorSpec(name="intraday_rev_clean_20d", compute=_intraday_rev_clean_20d, inputs={"open_": "daily.open", "close": "daily.close"}, lookback=20, category="microstructure", aliases=("INTRADAY_REV_CLEAN_20D",), description="Negative 20d cumulative intraday return"),
    FactorSpec(name="amihud_elasticity_60d", compute=_amihud_elasticity_60d, inputs={"close": "daily.close", "amount": "daily.amount"}, lookback=61, category="microstructure", aliases=("AMIHUD_ELASTICITY_60D",), description="Negative log ratio of 20d vs 60d Amihud illiquidity"),
    FactorSpec(name="vol_of_vol_60d", compute=_vol_of_vol_60d, inputs={"close": "daily.close"}, lookback=71, category="microstructure", aliases=("VOL_OF_VOL_60D",), description="Negative 60d std of rolling 10d return volatility"),
    FactorSpec(name="downside_semi_vol_ratio_60d", compute=_downside_semi_vol_ratio_60d, inputs={"close": "daily.close"}, lookback=61, category="microstructure", aliases=("DOWNSIDE_SEMI_VOL_RATIO_60D",), description="Negative 60d downside semivolatility share"),
    FactorSpec(name="range_efficiency_20d", compute=_range_efficiency_20d, inputs={"open_": "daily.open", "high": "daily.high", "low": "daily.low", "close": "daily.close"}, lookback=21, category="microstructure", aliases=("RANGE_EFFICIENCY_20D",), description="20d mean bar body-to-range efficiency signed by 20d momentum"),
    FactorSpec(name="high_vol_ret_divergence_20d", compute=_high_vol_ret_divergence_20d, inputs={"close": "daily.close", "turnover": "daily.turnover_rate"}, lookback=21, category="microstructure", aliases=("HIGH_VOL_RET_DIVERGENCE_20D",), description="Negative mean return on high-turnover days (>20d median)"),
    FactorSpec(name="low_vol_drift_20d", compute=_low_vol_drift_20d, inputs={"close": "daily.close", "turnover": "daily.turnover_rate"}, lookback=21, category="microstructure", aliases=("LOW_VOL_DRIFT_20D",), description="Mean return on quiet-turnover days (<=20d median)"),
    FactorSpec(name="turnover_cv_60d", compute=_turnover_cv_60d, inputs={"turnover": "daily.turnover_rate"}, lookback=60, category="microstructure", aliases=("TURNOVER_CV_60D",), description="Negative 60d coefficient of variation of turnover rate"),
    FactorSpec(name="close_pos_in_range_20d", compute=_close_pos_in_range_20d, inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"}, lookback=20, category="microstructure", aliases=("CLOSE_POS_IN_RANGE_20D",), description="Negative 20d mean close position within intraday high-low range"),
    FactorSpec(name="mf_elg_net_ratio_20d", compute=_mf_elg_net_ratio_20d, inputs={"super_large_net_inflow": "money_flow.super_large_net_inflow", "amount": "daily.amount"}, lookback=20, category="smart_money", aliases=("MF_ELG_NET_RATIO_20D",), description="20d mean super-large order net inflow divided by traded amount"),
    FactorSpec(name="mf_smart_minus_retail_20d", compute=_mf_smart_minus_retail_20d, inputs={"super_large_net_inflow": "money_flow.super_large_net_inflow", "large_net_inflow": "money_flow.large_net_inflow", "small_net_inflow": "money_flow.small_net_inflow", "amount": "daily.amount"}, lookback=20, category="smart_money", aliases=("MF_SMART_MINUS_RETAIL_20D",), description="20d mean (ELG + LG - SM) net inflow divided by traded amount"),
    FactorSpec(name="mf_inflow_persistence_20d", compute=_mf_inflow_persistence_20d, inputs={"net_inflow": "money_flow.net_inflow"}, lookback=20, category="smart_money", aliases=("MF_INFLOW_PERSISTENCE_20D",), description="20d fraction of trading days with positive net money inflow"),
    FactorSpec(name="mf_elg_accel_10_40d", compute=_mf_elg_accel_10_40d, inputs={"super_large_net_inflow": "money_flow.super_large_net_inflow", "amount": "daily.amount"}, lookback=40, category="smart_money", aliases=("MF_ELG_ACCEL_10_40D",), description="10d minus 40d mean super-large net inflow ratio"),
    FactorSpec(name="mf_price_divergence_20d", compute=_mf_price_divergence_20d, inputs={"super_large_net_inflow": "money_flow.super_large_net_inflow", "amount": "daily.amount", "close": "daily.close"}, lookback=21, category="smart_money", aliases=("MF_PRICE_DIVERGENCE_20D",), description="Cross-sectional z-score of 20d super-large inflow minus z-score of 20d return"),
    FactorSpec(name="margin_net_buy_20d", compute=_margin_net_buy_20d, inputs={"margin_buy": "margin.buy", "margin_repay": "margin.repay", "market_cap": "valuation.market_cap"}, lookback=20, category="margin", aliases=("MARGIN_NET_BUY_20D",), description="20d mean net financing buy (buy - repay) divided by total market cap"),
    FactorSpec(name="margin_bal_chg_20d", compute=_margin_bal_chg_20d, inputs={"margin_balance": "margin.balance"}, lookback=20, category="margin", aliases=("MARGIN_BAL_CHG_20D",), description="20d percentage change in margin financing balance"),
    FactorSpec(name="margin_crowding_rev_60d", compute=_margin_crowding_rev_60d, inputs={"margin_balance": "margin.balance", "market_cap": "valuation.market_cap"}, lookback=60, category="margin", aliases=("MARGIN_CROWDING_REV_60D",), description="Negative 60d mean financing balance to total market cap ratio"),
)

__all__ = ["_AG_CANDIDATE_MIGRATED_FACTORS"]
