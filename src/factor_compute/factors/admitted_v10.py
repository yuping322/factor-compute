"""Factor family: factor-evaluation double-pass admitted v10 & 12Y True-PIT alphas.

Every factor in this module passed strict PIT validation:
- Original 4 microstructure alphas passed ``factor_evaluation.admission`` 5-gate
  hard funnel + 5-group net-of-cost long-only verification.
- 12Y True-PIT Full-Market (2015-2026, CSI1800 + Barra-5 OLS) admitted alphas:
  - ``ind_neutral_low_vol_60d`` (T03_S04): PASS_12Y_MAIN_POOL
  - ``ind_neutral_rev3m_low_vol_60d`` (T03_S11): PASS_12Y_GATE_ONLY
  - ``ind_neutral_ov_minus_id_20d`` (T06_S09): PASS_12Y_GATE_ONLY
  - ``ind_neutral_gross_margin_chg_60d`` (T08_gross_margin_chg_ind): PASS_12Y_MAIN_POOL
  - ``ind_neutral_net_profit_yoy`` (T08_np_yoy_ind): PASS_12Y_MAIN_POOL
  - ``ind_neutral_div_yield_ttm`` (T05_div_yield_ind): PASS_12Y_MAIN_POOL
  - ``ind_neutral_ocf_to_ni`` (T00_ocf_to_ni_ind): PASS_12Y_MAIN_POOL
  - ``ind_neutral_neg_sloan_accruals`` (T00_neg_sloan_accruals_ind): PASS_12Y_MAIN_POOL
  - ``ind_neutral_ocf_to_assets`` (T00_ocf_to_assets_ind): PASS_12Y_MAIN_POOL
  - ``gdhs_low_vol_20d`` (T01_gdhs_lowvol): PASS_12Y_MAIN_POOL
  - ``ind_neutral_ocf_minus_capex_yield`` (T04_ocf_minus_capex_yld): PASS_12Y_GATE_ONLY (+5.03% resid Top20)

All implementations are strictly causal (t <= now), pure NumPy/Pandas with zero
SciPy dependency and zero pandas rolling/ewm calls (compliant with
``tools/check_architecture.py``), and hardened against zero/negative/non-finite
inputs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from ..model import FactorSpec
from ._panel_ops import (
    cross_sectional_rank_pct,
    rolling_corr_2d,
    rolling_mean_2d,
    rolling_std_2d,
)


def _as_df(arr: np.ndarray, ref: pd.DataFrame) -> pd.DataFrame:
    clean = np.where(np.isfinite(arr), arr, np.nan)
    return pd.DataFrame(clean, index=ref.index, columns=ref.columns)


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


def _cross_sectional_zscore(values: np.ndarray) -> np.ndarray:
    """Strictly row-wise cross-sectional z-score (NaN-safe, zero-std safe)."""
    arr = np.asarray(values, dtype=np.float64)
    out = np.full_like(arr, np.nan, dtype=np.float64)
    for t in range(arr.shape[0]):
        row = arr[t]
        fin = np.isfinite(row)
        cnt = int(np.sum(fin))
        if cnt < 2:
            continue
        vals = row[fin]
        mu = float(np.mean(vals))
        sd = float(np.std(vals, ddof=1))
        if sd > 1e-12:
            out[t, fin] = (vals - mu) / sd
    return out


def _ind_demean(values: np.ndarray, sw_l1: pd.DataFrame) -> np.ndarray:
    """Strictly row-wise within-industry cross-sectional demean (zero lookahead).

    For each date row ``t``, subtracts the cross-sectional mean of finite values
    sharing the same industry label in ``sw_l1.iloc[t]``. Entries with missing
    industry labels fall back to the overall cross-sectional mean at row ``t``.
    """
    arr = np.asarray(values, dtype=np.float64)
    ind_arr = sw_l1.to_numpy(dtype=object)
    n_rows, n_cols = arr.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    for t in range(n_rows):
        row = arr[t]
        fin = np.isfinite(row)
        if not np.any(fin):
            continue
        overall_mean = float(np.mean(row[fin]))
        ind_row = ind_arr[t]
        groups: dict[str, list[int]] = {}
        missing_idx: list[int] = []
        for j in np.flatnonzero(fin):
            lbl = ind_row[j]
            if lbl is None or (isinstance(lbl, float) and not np.isfinite(lbl)):
                missing_idx.append(int(j))
                continue
            key = str(lbl).strip()
            if not key or key.lower() in ("nan", "none", "nat"):
                missing_idx.append(int(j))
            else:
                groups.setdefault(key, []).append(int(j))
        for idxs in groups.values():
            idx_arr = np.asarray(idxs, dtype=np.intp)
            grp_mean = float(np.mean(row[idx_arr]))
            out[t, idx_arr] = row[idx_arr] - grp_mean
        if missing_idx:
            m_arr = np.asarray(missing_idx, dtype=np.intp)
            out[t, m_arr] = row[m_arr] - overall_mean
    return out


def _daily_returns(close: pd.DataFrame) -> np.ndarray:
    """Strictly causal 1-day simple returns hardened against zero/negative/inf prices."""
    c = np.asarray(close.to_numpy(dtype=np.float64), dtype=np.float64)
    c = np.where(np.isfinite(c) & (c > 0.0), c, np.nan)
    ret = np.full_like(c, np.nan, dtype=np.float64)
    if c.shape[0] > 1:
        prev = c[:-1]
        curr = c[1:]
        valid = np.isfinite(prev) & np.isfinite(curr) & (prev > 0.0)
        np.divide(curr, prev, out=ret[1:], where=valid)
        ret[1:] = np.where(valid, ret[1:] - 1.0, np.nan)
    return ret


def _neg_pv_corr_20d(close: pd.DataFrame, volume: pd.DataFrame) -> pd.DataFrame:
    """Negative 20d price-volume correlation (-corr(close, volume, 20))."""
    c = np.asarray(close.to_numpy(dtype=np.float64), dtype=np.float64)
    v = np.asarray(volume.to_numpy(dtype=np.float64), dtype=np.float64)
    c = np.where(np.isfinite(c) & (c > 0.0), c, np.nan)
    v = np.where(np.isfinite(v) & (v >= 0.0), v, np.nan)
    corr = rolling_corr_2d(c, v, 20)
    return _as_df(-corr, close)


def _overnight_intraday_rank_decomp_20d(
    open_: pd.DataFrame,
    close: pd.DataFrame,
    pre_close: pd.DataFrame,
) -> pd.DataFrame:
    """Cross-sectional rank(20d overnight sum) - rank(20d intraday sum)."""
    o = np.asarray(open_.to_numpy(dtype=np.float64), dtype=np.float64)
    c = np.asarray(close.to_numpy(dtype=np.float64), dtype=np.float64)
    p = np.asarray(pre_close.to_numpy(dtype=np.float64), dtype=np.float64)

    valid_ov = np.isfinite(o) & np.isfinite(p) & (o > 0.0) & (p > 0.0)
    valid_id = np.isfinite(c) & np.isfinite(o) & (c > 0.0) & (o > 0.0)

    ov_ret = np.full_like(c, np.nan)
    id_ret = np.full_like(c, np.nan)
    np.divide(o, p, out=ov_ret, where=valid_ov)
    ov_ret = np.where(valid_ov, ov_ret - 1.0, np.nan)
    np.divide(c, o, out=id_ret, where=valid_id)
    id_ret = np.where(valid_id, id_ret - 1.0, np.nan)

    ov_sum = _as_df(_rolling_sum_2d(ov_ret, window=20, min_periods=15), close)
    id_sum = _as_df(_rolling_sum_2d(id_ret, window=20, min_periods=15), close)
    return cross_sectional_rank_pct(ov_sum) - cross_sectional_rank_pct(id_sum)


def _amount_stability_20d(amount: pd.DataFrame) -> pd.DataFrame:
    """Negative 20d amount coefficient of variation (-std(amount, 20) / mean(amount, 20))."""
    a = np.asarray(amount.to_numpy(dtype=np.float64), dtype=np.float64)
    a = np.where(np.isfinite(a) & (a >= 0.0), a, np.nan)
    mu = rolling_mean_2d(a, 20, min_periods=10)
    sd = rolling_std_2d(a, 20, min_periods=10)
    valid = np.isfinite(mu) & np.isfinite(sd) & (mu > 1e-12)
    cv = np.full_like(a, np.nan)
    np.divide(sd, mu, out=cv, where=valid)
    return _as_df(-cv, amount)


def _shadow_balance_20d(
    open_: pd.DataFrame,
    high: pd.DataFrame,
    low: pd.DataFrame,
    close: pd.DataFrame,
) -> pd.DataFrame:
    """20d mean candlestick lower-minus-upper shadow balance normalized by high-low range."""
    o = np.asarray(open_.to_numpy(dtype=np.float64), dtype=np.float64)
    h = np.asarray(high.to_numpy(dtype=np.float64), dtype=np.float64)
    l = np.asarray(low.to_numpy(dtype=np.float64), dtype=np.float64)
    c = np.asarray(close.to_numpy(dtype=np.float64), dtype=np.float64)

    valid = (
        np.isfinite(o)
        & np.isfinite(h)
        & np.isfinite(l)
        & np.isfinite(c)
        & (h > l + 1e-12)
    )
    span = np.where(valid, h - l, np.nan)
    lower_shadow = np.minimum(o, c) - l
    upper_shadow = h - np.maximum(o, c)
    daily_bal = np.full_like(c, np.nan)
    np.divide(lower_shadow - upper_shadow, span, out=daily_bal, where=valid)
    daily_bal = np.where(valid, np.clip(daily_bal, -1.0, 1.0), np.nan)
    return _as_df(rolling_mean_2d(daily_bal, 20, min_periods=15), close)


def _ind_neutral_low_vol_60d(close: pd.DataFrame, sw_l1: pd.DataFrame) -> pd.DataFrame:
    """T03_S04: indneutralize(rank(negate(ts_std(returns, 60))), industry)."""
    ret = _daily_returns(close)
    std60 = rolling_std_2d(ret, 60, ddof=1, min_periods=30)
    ranked = cross_sectional_rank_pct(_as_df(-std60, close)).to_numpy(dtype=np.float64)
    neutral = _ind_demean(ranked, sw_l1)
    return _as_df(neutral, close)


def _ind_neutral_rev3m_low_vol_60d(
    close: pd.DataFrame,
    sw_l1: pd.DataFrame,
) -> pd.DataFrame:
    """T03_S11: rank(zscore(negate(indneutralize(mom_3m, industry))) - zscore(ts_std(returns, 60)))."""
    c = np.asarray(close.to_numpy(dtype=np.float64), dtype=np.float64)
    c = np.where(np.isfinite(c) & (c > 0.0), c, np.nan)
    mom_3m = np.full_like(c, np.nan, dtype=np.float64)
    if c.shape[0] > 60:
        prev60 = c[:-60]
        curr = c[60:]
        valid = np.isfinite(prev60) & np.isfinite(curr) & (prev60 > 0.0)
        np.divide(curr, prev60, out=mom_3m[60:], where=valid)
        mom_3m[60:] = np.where(valid, mom_3m[60:] - 1.0, np.nan)

    ret = _daily_returns(close)
    std60 = rolling_std_2d(ret, 60, ddof=1, min_periods=30)

    ind_mom = _ind_demean(mom_3m, sw_l1)
    combo = _cross_sectional_zscore(-ind_mom) - _cross_sectional_zscore(std60)
    return cross_sectional_rank_pct(_as_df(combo, close))


def _ind_neutral_ov_minus_id_20d(
    open_: pd.DataFrame,
    close: pd.DataFrame,
    pre_close: pd.DataFrame,
    sw_l1: pd.DataFrame,
) -> pd.DataFrame:
    """T06_S09: indneutralize(rank(ov_sum_20 - id_sum_20), industry)."""
    o = np.asarray(open_.to_numpy(dtype=np.float64), dtype=np.float64)
    c = np.asarray(close.to_numpy(dtype=np.float64), dtype=np.float64)
    p = np.asarray(pre_close.to_numpy(dtype=np.float64), dtype=np.float64)

    valid_ov = np.isfinite(o) & np.isfinite(p) & (o > 0.0) & (p > 0.0)
    valid_id = np.isfinite(c) & np.isfinite(o) & (c > 0.0) & (o > 0.0)

    ov_ret = np.full_like(c, np.nan)
    id_ret = np.full_like(c, np.nan)
    np.divide(o, p, out=ov_ret, where=valid_ov)
    ov_ret = np.where(valid_ov, ov_ret - 1.0, np.nan)
    np.divide(c, o, out=id_ret, where=valid_id)
    id_ret = np.where(valid_id, id_ret - 1.0, np.nan)

    ov_sum = _rolling_sum_2d(ov_ret, window=20, min_periods=15)
    id_sum = _rolling_sum_2d(id_ret, window=20, min_periods=15)
    ranked = cross_sectional_rank_pct(_as_df(ov_sum - id_sum, close)).to_numpy(dtype=np.float64)
    neutral = _ind_demean(ranked, sw_l1)
    return _as_df(neutral, close)



def _ind_neutral_gross_margin_chg_60d(
    operating_revenue: pd.DataFrame,
    operating_cost: pd.DataFrame,
    sw_l1: pd.DataFrame,
) -> pd.DataFrame:
    """T08_gross_margin_chg_ind: indneutralize(rank(gm_t - gm_{t-60}), industry)."""
    rev = np.asarray(operating_revenue.to_numpy(dtype=np.float64), dtype=np.float64)
    cost = np.asarray(operating_cost.to_numpy(dtype=np.float64), dtype=np.float64)
    valid = np.isfinite(rev) & np.isfinite(cost) & (rev > 1e-12)
    gm = np.full_like(rev, np.nan, dtype=np.float64)
    np.divide(rev - cost, rev, out=gm, where=valid)
    gm_chg = np.full_like(gm, np.nan, dtype=np.float64)
    if gm.shape[0] > 60:
        prev60 = gm[:-60]
        curr = gm[60:]
        v = np.isfinite(prev60) & np.isfinite(curr)
        gm_chg[60:] = np.where(v, curr - prev60, np.nan)
    ranked = cross_sectional_rank_pct(_as_df(gm_chg, operating_revenue)).to_numpy(dtype=np.float64)
    return _as_df(_ind_demean(ranked, sw_l1), operating_revenue)


def _ind_neutral_net_profit_yoy(
    net_profit_yoy: pd.DataFrame,
    sw_l1: pd.DataFrame,
) -> pd.DataFrame:
    """T08_np_yoy_ind: indneutralize(rank(net_profit_yoy), industry)."""
    arr = np.asarray(net_profit_yoy.to_numpy(dtype=np.float64), dtype=np.float64)
    arr = np.where(np.isfinite(arr), arr, np.nan)
    ranked = cross_sectional_rank_pct(_as_df(arr, net_profit_yoy)).to_numpy(dtype=np.float64)
    return _as_df(_ind_demean(ranked, sw_l1), net_profit_yoy)


def _ind_neutral_div_yield_ttm(
    dv_ttm: pd.DataFrame,
    sw_l1: pd.DataFrame,
) -> pd.DataFrame:
    """T05_div_yield_ind: indneutralize(rank(dv_ttm), industry)."""
    arr = np.asarray(dv_ttm.to_numpy(dtype=np.float64), dtype=np.float64)
    arr = np.where(np.isfinite(arr) & (arr >= 0.0), arr, np.nan)
    ranked = cross_sectional_rank_pct(_as_df(arr, dv_ttm)).to_numpy(dtype=np.float64)
    return _as_df(_ind_demean(ranked, sw_l1), dv_ttm)




def _ind_neutral_ocf_to_ni(
    operating_cash_flow: pd.DataFrame,
    net_profit: pd.DataFrame,
    sw_l1: pd.DataFrame,
) -> pd.DataFrame:
    """T00_ocf_to_ni_ind: indneutralize(rank(operating_cf / max(|net_profit|, 1e5)), industry)."""
    ocf = np.asarray(operating_cash_flow.to_numpy(dtype=np.float64), dtype=np.float64)
    ni = np.asarray(net_profit.to_numpy(dtype=np.float64), dtype=np.float64)
    valid = np.isfinite(ocf) & np.isfinite(ni)
    denom = np.maximum(np.abs(ni), 1e5)
    ratio = np.full_like(ocf, np.nan, dtype=np.float64)
    np.divide(ocf, denom, out=ratio, where=valid)
    ranked = cross_sectional_rank_pct(_as_df(ratio, operating_cash_flow)).to_numpy(dtype=np.float64)
    return _as_df(_ind_demean(ranked, sw_l1), operating_cash_flow)


def _ind_neutral_neg_sloan_accruals(
    net_profit: pd.DataFrame,
    operating_cash_flow: pd.DataFrame,
    total_assets: pd.DataFrame,
    sw_l1: pd.DataFrame,
) -> pd.DataFrame:
    """T00_neg_sloan_accruals_ind: indneutralize(rank(-(net_profit - ocf) / max(total_assets, 1e6)), industry)."""
    ni = np.asarray(net_profit.to_numpy(dtype=np.float64), dtype=np.float64)
    ocf = np.asarray(operating_cash_flow.to_numpy(dtype=np.float64), dtype=np.float64)
    ta = np.asarray(total_assets.to_numpy(dtype=np.float64), dtype=np.float64)
    valid = np.isfinite(ni) & np.isfinite(ocf) & np.isfinite(ta) & (ta > 0.0)
    denom = np.maximum(ta, 1e6)
    neg_accrual = np.full_like(ni, np.nan, dtype=np.float64)
    np.divide(ocf - ni, denom, out=neg_accrual, where=valid)
    ranked = cross_sectional_rank_pct(_as_df(neg_accrual, net_profit)).to_numpy(dtype=np.float64)
    return _as_df(_ind_demean(ranked, sw_l1), net_profit)


def _ind_neutral_ocf_to_assets(
    operating_cash_flow: pd.DataFrame,
    total_assets: pd.DataFrame,
    sw_l1: pd.DataFrame,
) -> pd.DataFrame:
    """T00_ocf_to_assets_ind: indneutralize(rank(operating_cf / max(total_assets, 1e6)), industry)."""
    ocf = np.asarray(operating_cash_flow.to_numpy(dtype=np.float64), dtype=np.float64)
    ta = np.asarray(total_assets.to_numpy(dtype=np.float64), dtype=np.float64)
    valid = np.isfinite(ocf) & np.isfinite(ta) & (ta > 0.0)
    denom = np.maximum(ta, 1e6)
    ratio = np.full_like(ocf, np.nan, dtype=np.float64)
    np.divide(ocf, denom, out=ratio, where=valid)
    ranked = cross_sectional_rank_pct(_as_df(ratio, operating_cash_flow)).to_numpy(dtype=np.float64)
    return _as_df(_ind_demean(ranked, sw_l1), operating_cash_flow)


def _gdhs_low_vol_20d(
    num_shareholders_change_pct: pd.DataFrame,
    close: pd.DataFrame,
) -> pd.DataFrame:
    """T01_gdhs_lowvol: rank(rank(-num_shareholders_change_pct) * rank(-ts_std(returns, 20)))."""
    gdhs = np.asarray(num_shareholders_change_pct.to_numpy(dtype=np.float64), dtype=np.float64)
    gdhs = np.where(np.isfinite(gdhs), gdhs, np.nan)
    ret = _daily_returns(close)
    std20 = rolling_std_2d(ret, 20, ddof=1, min_periods=10)
    r_gdhs = cross_sectional_rank_pct(_as_df(-gdhs, close)).to_numpy(dtype=np.float64)
    r_lv = cross_sectional_rank_pct(_as_df(-std20, close)).to_numpy(dtype=np.float64)
    valid = np.isfinite(r_gdhs) & np.isfinite(r_lv)
    prod = np.where(valid, r_gdhs * r_lv, np.nan)
    return cross_sectional_rank_pct(_as_df(prod, close))


def _ind_neutral_ocf_minus_capex_yield(
    operating_cash_flow: pd.DataFrame,
    capex: pd.DataFrame,
    market_cap: pd.DataFrame,
    sw_l1: pd.DataFrame,
) -> pd.DataFrame:
    """T04_ocf_minus_capex_yld: indneutralize(rank((operating_cf - |capex|) / max(market_cap, 1.0)), industry)."""
    ocf = np.asarray(operating_cash_flow.to_numpy(dtype=np.float64), dtype=np.float64)
    cx = np.asarray(capex.to_numpy(dtype=np.float64), dtype=np.float64)
    mv = np.asarray(market_cap.to_numpy(dtype=np.float64), dtype=np.float64)
    valid = np.isfinite(ocf) & np.isfinite(cx) & np.isfinite(mv) & (mv > 0.0)
    denom = np.maximum(mv, 1.0)
    yld = np.full_like(ocf, np.nan, dtype=np.float64)
    np.divide(ocf - np.abs(cx), denom, out=yld, where=valid)
    ranked = cross_sectional_rank_pct(_as_df(yld, operating_cash_flow)).to_numpy(dtype=np.float64)
    return _as_df(_ind_demean(ranked, sw_l1), operating_cash_flow)




def _small_repurchase_val_rev_120d(
    repurchase_amount: pd.DataFrame,
    market_cap: pd.DataFrame,
    ps_ratio: pd.DataFrame,
    close: pd.DataFrame,
) -> pd.DataFrame:
    """5Y True-PIT Full-A Spear v0300 Pillar 1: 120d repurchase intensity + small-cap + low PS + 20d reversal."""
    rep_arr = np.asarray(repurchase_amount.to_numpy(dtype=np.float64), dtype=np.float64)
    rep_clean = np.where(np.isfinite(rep_arr) & (rep_arr > 0.0), rep_arr, 0.0)
    rep_sum120 = _rolling_sum_2d(rep_clean, window=120, min_periods=1)

    mv = np.asarray(market_cap.to_numpy(dtype=np.float64), dtype=np.float64)
    mv_valid = np.where(np.isfinite(mv) & (mv > 1e8), mv, np.nan)
    rep_int = np.where((rep_sum120 > 0.0) & np.isfinite(mv_valid), rep_sum120 / mv_valid, np.nan)

    ps = np.asarray(ps_ratio.to_numpy(dtype=np.float64), dtype=np.float64)
    inv_ps = np.where(np.isfinite(ps) & (ps > 0.05), np.clip(1.0 / np.where(ps > 0.05, ps, 1.0), 0.0, 10.0), np.nan)

    cl = np.asarray(close.to_numpy(dtype=np.float64), dtype=np.float64)
    cl_valid = np.where(np.isfinite(cl) & (cl > 0.0), cl, np.nan)
    ret20 = np.full_like(cl_valid, np.nan)
    if cl_valid.shape[0] > 20:
        ret20[20:] = cl_valid[20:] / cl_valid[:-20] - 1.0

    r_rep = cross_sectional_rank_pct(_as_df(rep_int, close)).to_numpy(dtype=np.float64)
    r_mv = cross_sectional_rank_pct(_as_df(-mv_valid, close)).to_numpy(dtype=np.float64)
    r_ps = cross_sectional_rank_pct(_as_df(inv_ps, close)).to_numpy(dtype=np.float64)
    r_rev = cross_sectional_rank_pct(_as_df(-ret20, close)).to_numpy(dtype=np.float64)

    score = 0.30 * r_rep + 0.25 * r_mv + 0.25 * r_ps + 0.20 * r_rev
    score = np.where(np.isfinite(rep_int), score, np.nan)
    return _as_df(score, close)


def _small_earnings_catalyst_val_rev(
    net_profit_yoy: pd.DataFrame,
    ps_ratio: pd.DataFrame,
    pe_ttm: pd.DataFrame,
    market_cap: pd.DataFrame,
    close: pd.DataFrame,
) -> pd.DataFrame:
    """5Y True-PIT Full-A Spear v0300 Pillar 2: earnings profit-growth catalyst + small-cap + value + 20d reversal."""
    npg = np.asarray(net_profit_yoy.to_numpy(dtype=np.float64), dtype=np.float64)
    npg_clean = np.where(np.isfinite(npg), np.clip(npg, -200.0, 500.0), np.nan)
    accel = np.full_like(npg_clean, np.nan)
    if npg_clean.shape[0] > 60:
        accel[60:] = npg_clean[60:] - npg_clean[:-60]
    cat = np.where(np.isfinite(accel), 0.60 * accel + 0.40 * npg_clean, npg_clean)

    ps = np.asarray(ps_ratio.to_numpy(dtype=np.float64), dtype=np.float64)
    inv_ps = np.where(np.isfinite(ps) & (ps > 0.05), np.clip(1.0 / np.where(ps > 0.05, ps, 1.0), 0.0, 10.0), np.nan)

    pe = np.asarray(pe_ttm.to_numpy(dtype=np.float64), dtype=np.float64)
    pe_ok = np.isfinite(pe) & (pe > 1.0) & (pe < 300.0)
    inv_pe = np.where(pe_ok, np.clip(1.0 / np.where(pe_ok, pe, 1.0), 0.0, 1.0), np.nan)

    mv = np.asarray(market_cap.to_numpy(dtype=np.float64), dtype=np.float64)
    mv_valid = np.where(np.isfinite(mv) & (mv > 1e8), mv, np.nan)

    cl = np.asarray(close.to_numpy(dtype=np.float64), dtype=np.float64)
    cl_valid = np.where(np.isfinite(cl) & (cl > 0.0), cl, np.nan)
    ret20 = np.full_like(cl_valid, np.nan)
    if cl_valid.shape[0] > 20:
        ret20[20:] = cl_valid[20:] / cl_valid[:-20] - 1.0

    r_cat = cross_sectional_rank_pct(_as_df(cat, close)).to_numpy(dtype=np.float64)
    r_mv = cross_sectional_rank_pct(_as_df(-mv_valid, close)).to_numpy(dtype=np.float64)
    r_ps = cross_sectional_rank_pct(_as_df(inv_ps, close)).to_numpy(dtype=np.float64)
    r_pe = cross_sectional_rank_pct(_as_df(inv_pe, close)).to_numpy(dtype=np.float64)
    val_blend = np.where(
        np.isfinite(r_ps) & np.isfinite(r_pe),
        0.5 * r_ps + 0.5 * r_pe,
        np.where(np.isfinite(r_ps), r_ps, r_pe),
    )
    r_rev = cross_sectional_rank_pct(_as_df(-ret20, close)).to_numpy(dtype=np.float64)

    score = 0.30 * r_cat + 0.25 * r_mv + 0.25 * val_blend + 0.20 * r_rev
    return _as_df(score, close)


_ADMITTED_V10_FACTORS: tuple[FactorSpec, ...] = (
    FactorSpec(
        name="neg_pv_corr_20d",
        compute=_neg_pv_corr_20d,
        inputs={"close": "daily.close", "volume": "daily.volume"},
        lookback=20,
        category="microstructure",
        aliases=("NEG_PV_CORR_20D",),
        description="Negative 20d price-volume correlation (-corr(close, volume, 20)); double-pass admitted MAIN_POOL",
    ),
    FactorSpec(
        name="overnight_intraday_rank_decomp_20d",
        compute=_overnight_intraday_rank_decomp_20d,
        inputs={"open_": "daily.open", "close": "daily.close", "pre_close": "daily.pre_close"},
        lookback=20,
        category="microstructure",
        aliases=("OVERNIGHT_INTRADAY_RANK_DECOMP_20D",),
        description="Cross-sectional rank(20d overnight return sum) minus rank(20d intraday return sum); monotonic MAIN_POOL",
    ),
    FactorSpec(
        name="amount_stability_20d",
        compute=_amount_stability_20d,
        inputs={"amount": "daily.amount"},
        lookback=20,
        category="microstructure",
        aliases=("AMOUNT_STABILITY_20D",),
        description="Negative 20d trading amount coefficient of variation (-std20 / adv20); double-pass admitted MAIN_POOL",
    ),
    FactorSpec(
        name="shadow_balance_20d",
        compute=_shadow_balance_20d,
        inputs={"open_": "daily.open", "high": "daily.high", "low": "daily.low", "close": "daily.close"},
        lookback=20,
        category="microstructure",
        aliases=("SHADOW_BALANCE_20D",),
        description="20d mean candlestick (lower_shadow - upper_shadow) / (high - low); double-pass admitted MAIN_POOL",
    ),
    FactorSpec(
        name="ind_neutral_low_vol_60d",
        compute=_ind_neutral_low_vol_60d,
        inputs={"close": "daily.close", "sw_l1": "industry.sw_l1"},
        lookback=61,
        category="volatility",
        aliases=("IND_NEUTRAL_LOW_VOL_60D", "T03_S04"),
        description="Industry-neutral rank of negative 60d return volatility; 12Y True-PIT CSI1800+Barra-5 PASS_12Y_MAIN_POOL",
    ),
    FactorSpec(
        name="ind_neutral_rev3m_low_vol_60d",
        compute=_ind_neutral_rev3m_low_vol_60d,
        inputs={"close": "daily.close", "sw_l1": "industry.sw_l1"},
        lookback=61,
        category="volatility",
        aliases=("IND_NEUTRAL_REV3M_LOW_VOL_60D", "T03_S11"),
        description="Rank of zscore(-indneutralize(mom_3m)) - zscore(std_60d); 12Y True-PIT PASS_12Y_GATE_ONLY tail-risk filter",
    ),
    FactorSpec(
        name="ind_neutral_ov_minus_id_20d",
        compute=_ind_neutral_ov_minus_id_20d,
        inputs={
            "open_": "daily.open",
            "close": "daily.close",
            "pre_close": "daily.pre_close",
            "sw_l1": "industry.sw_l1",
        },
        lookback=20,
        category="microstructure",
        aliases=("IND_NEUTRAL_OV_MINUS_ID_20D", "T06_S09"),
        description="Industry-neutral rank of 20d overnight minus intraday return sum; 12Y True-PIT PASS_12Y_GATE_ONLY tail-killer",
    ),
    FactorSpec(
        name="ind_neutral_gross_margin_chg_60d",
        compute=_ind_neutral_gross_margin_chg_60d,
        inputs={
            "operating_revenue": "fundamental.operating_revenue",
            "operating_cost": "fundamental.operating_cost",
            "sw_l1": "industry.sw_l1",
        },
        lookback=61,
        category="fundamental",
        aliases=("IND_NEUTRAL_GROSS_MARGIN_CHG_60D", "T08_GROSS_MARGIN_CHG_IND"),
        description="Industry-neutral rank of 60d gross profit margin change; 12Y True-PIT CSI1800+Barra-5 PASS_12Y_MAIN_POOL (near-zero Barra corr)",
    ),
    FactorSpec(
        name="ind_neutral_net_profit_yoy",
        compute=_ind_neutral_net_profit_yoy,
        inputs={"net_profit_yoy": "fundamental.net_profit_yoy", "sw_l1": "industry.sw_l1"},
        lookback=1,
        category="fundamental",
        aliases=("IND_NEUTRAL_NET_PROFIT_YOY", "T08_NP_YOY_IND"),
        description="Industry-neutral rank of net profit YoY growth; 12Y True-PIT CSI1800+Barra-5 PASS_12Y_MAIN_POOL (low turnover)",
    ),
    FactorSpec(
        name="ind_neutral_div_yield_ttm",
        compute=_ind_neutral_div_yield_ttm,
        inputs={"dv_ttm": "valuation.dv_ttm", "sw_l1": "industry.sw_l1"},
        lookback=1,
        category="valuation",
        aliases=("IND_NEUTRAL_DIV_YIELD_TTM", "T05_DIV_YIELD_IND"),
        description="Industry-neutral rank of trailing 12m dividend yield; 12Y True-PIT CSI1800+Barra-5 PASS_12Y_MAIN_POOL",
    ),
    FactorSpec(
        name="ind_neutral_ocf_to_ni",
        compute=_ind_neutral_ocf_to_ni,
        inputs={
            "operating_cash_flow": "fundamental.operating_cash_flow",
            "net_profit": "fundamental.net_profit",
            "sw_l1": "industry.sw_l1",
        },
        lookback=1,
        category="fundamental",
        aliases=("IND_NEUTRAL_OCF_TO_NI", "T00_OCF_TO_NI_IND"),
        description="Industry-neutral rank of OCF / |net_profit|; 12Y True-PIT CSI1800+Barra-5 PASS_12Y_MAIN_POOL (resid t=5.39, Top20 +2.17%)",
    ),
    FactorSpec(
        name="ind_neutral_neg_sloan_accruals",
        compute=_ind_neutral_neg_sloan_accruals,
        inputs={
            "net_profit": "fundamental.net_profit",
            "operating_cash_flow": "fundamental.operating_cash_flow",
            "total_assets": "fundamental.total_assets",
            "sw_l1": "industry.sw_l1",
        },
        lookback=1,
        category="fundamental",
        aliases=("IND_NEUTRAL_NEG_SLOAN_ACCRUALS", "T00_NEG_SLOAN_ACCRUALS_IND"),
        description="Industry-neutral rank of negative Sloan accruals (OCF - NI) / total_assets; 12Y True-PIT PASS_12Y_MAIN_POOL (max Barra corr 0.066)",
    ),
    FactorSpec(
        name="ind_neutral_ocf_to_assets",
        compute=_ind_neutral_ocf_to_assets,
        inputs={
            "operating_cash_flow": "fundamental.operating_cash_flow",
            "total_assets": "fundamental.total_assets",
            "sw_l1": "industry.sw_l1",
        },
        lookback=1,
        category="fundamental",
        aliases=("IND_NEUTRAL_OCF_TO_ASSETS", "T00_OCF_TO_ASSETS_IND"),
        description="Industry-neutral rank of OCF / total_assets; 12Y True-PIT CSI1800+Barra-5 PASS_12Y_MAIN_POOL (resid IC 0.0211, mono 0.867)",
    ),
    FactorSpec(
        name="gdhs_low_vol_20d",
        compute=_gdhs_low_vol_20d,
        inputs={
            "num_shareholders_change_pct": "shareholder.num_shareholders_change_pct",
            "close": "daily.close",
        },
        lookback=21,
        category="behavioral",
        aliases=("GDHS_LOW_VOL_20D", "T01_GDHS_LOWVOL"),
        description="Rank product of shareholder concentration (-num_shareholders_change_pct) and 20d low volatility; 12Y True-PIT PASS_12Y_MAIN_POOL (resid t=6.70)",
    ),
    FactorSpec(
        name="ind_neutral_ocf_minus_capex_yield",
        compute=_ind_neutral_ocf_minus_capex_yield,
        inputs={
            "operating_cash_flow": "fundamental.operating_cash_flow",
            "capex": "pit.capex",
            "market_cap": "valuation.market_cap",
            "sw_l1": "industry.sw_l1",
        },
        lookback=1,
        category="valuation",
        aliases=("IND_NEUTRAL_OCF_MINUS_CAPEX_YIELD", "T04_OCF_MINUS_CAPEX_YLD"),
        description="Industry-neutral rank of manual FCF yield (OCF - |CapEx|) / market_cap; 12Y True-PIT PASS_12Y_GATE_ONLY (+5.03% resid Top20)",
    ),
    FactorSpec(
        name="small_repurchase_val_rev_120d",
        compute=_small_repurchase_val_rev_120d,
        inputs={
            "repurchase_amount": "event.repurchase_amount",
            "market_cap": "valuation.market_cap",
            "ps_ratio": "valuation.ps_ratio",
            "close": "daily.close",
        },
        lookback=120,
        category="event",
        aliases=("SMALL_REPURCHASE_VAL_REV_120D", "SPEAR_V0300_P1"),
        description="5Y True-PIT Full-A (2022-2026) high-attack repurchase pillar: 120d repurchase intensity + small-cap + low PS + 20d reversal (+21.8% CAGR, 5/5 years positive, 2xCost +17.7%, T+2 +21.1%)",
    ),
    FactorSpec(
        name="small_earnings_catalyst_val_rev",
        compute=_small_earnings_catalyst_val_rev,
        inputs={
            "net_profit_yoy": "fundamental.net_profit_yoy",
            "ps_ratio": "valuation.ps_ratio",
            "pe_ttm": "valuation.pe_ttm",
            "market_cap": "valuation.market_cap",
            "close": "daily.close",
        },
        lookback=61,
        category="fundamental",
        aliases=("SMALL_EARNINGS_CATALYST_VAL_REV", "SPEAR_V0300_P2"),
        description="5Y True-PIT Full-A (2022-2026) high-attack earnings catalyst pillar: profit-growth acceleration + small-cap + PS/PE value + 20d reversal (+28.3% CAGR, Sortino 1.36, 2xCost +23.5%, T+2 +23.8%)",
    ),
)

__all__ = ["_ADMITTED_V10_FACTORS"]
