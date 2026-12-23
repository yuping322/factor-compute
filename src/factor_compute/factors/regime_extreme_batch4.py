"""Extreme STRESS defense & RISK_ON mainline conditional factors (Batch 4: 6 READY_IN_FC specs).

All computations are strictly causal pure-NumPy panel functions (zero .rolling/.ewm).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from factor_compute.factors._panel_ops import (
    cross_sectional_rank_pct,
    rolling_mean_2d,
    rolling_std_2d,
)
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


def _rolling_extrema_2d(
    a: np.ndarray, window: int, mode: str, min_periods: int = 5
) -> np.ndarray:
    t, n = a.shape
    out = np.full((t, n), np.nan, dtype=np.float64)
    if t == 0 or window <= 0:
        return out
    is_max = mode == "max"
    fill_val = -np.inf if is_max else np.inf
    for i in range(min(window - 1, t)):
        sl = a[: i + 1]
        cnt = np.sum(np.isfinite(sl), axis=0)
        ok = cnt >= min_periods
        if np.any(ok):
            out[i, ok] = np.nanmax(sl[:, ok], axis=0) if is_max else np.nanmin(sl[:, ok], axis=0)
    if t >= window:
        win = sliding_window_view(a, window_shape=window, axis=0)
        cnt = np.sum(np.isfinite(win), axis=2)
        ok = cnt >= min_periods
        filled = np.where(np.isfinite(win), win, fill_val)
        ext = np.max(filled, axis=2) if is_max else np.min(filled, axis=2)
        out[window - 1 :] = np.where(ok, ext, np.nan)
    return out


def _cond_st_net_cash_to_mv(
    cash: pd.DataFrame,
    st_loan: pd.DataFrame,
    lt_debt: pd.DataFrame,
    bonds_payable: pd.DataFrame,
    market_cap: pd.DataFrame,
) -> pd.DataFrame:
    """STRESS/RISK_OFF: Net cash (cash - interest-bearing debt) / market cap."""
    c = _arr(cash)
    ibd = (
        np.nan_to_num(_arr(st_loan), nan=0.0)
        + np.nan_to_num(_arr(lt_debt), nan=0.0)
        + np.nan_to_num(_arr(bonds_payable), nan=0.0)
    )
    mv = _arr(market_cap)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(
            np.isfinite(c) & np.isfinite(mv) & (mv > 1e6),
            np.clip((c - ibd) / mv, -2.0, 1.5),
            np.nan,
        )
    return _wrap(ratio, market_cap)


def _cond_st_cash_moat_low_lev(
    ocf_ttm: pd.DataFrame,
    total_liabilities: pd.DataFrame,
    total_assets: pd.DataFrame,
    st_loan: pd.DataFrame,
    lt_debt: pd.DataFrame,
    bonds_payable: pd.DataFrame,
) -> pd.DataFrame:
    """STRESS/RISK_OFF: Composite rank of OCF debt-coverage and low leverage."""
    ocf = _arr(ocf_ttm)
    liab = _arr(total_liabilities)
    ta = _arr(total_assets)
    ibd = (
        np.nan_to_num(_arr(st_loan), nan=0.0)
        + np.nan_to_num(_arr(lt_debt), nan=0.0)
        + np.nan_to_num(_arr(bonds_payable), nan=0.0)
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        cov = np.where(np.isfinite(ocf), ocf / np.maximum(ibd, 1e6), np.nan)
        low_lev = np.where(
            np.isfinite(liab) & np.isfinite(ta) & (ta > 0.0),
            1.0 - np.clip(liab / ta, 0.0, 1.0),
            np.nan,
        )
    r_cov = cross_sectional_rank_pct(_wrap(cov, ocf_ttm)).to_numpy(dtype=np.float64)
    r_lev = cross_sectional_rank_pct(_wrap(low_lev, total_assets)).to_numpy(dtype=np.float64)
    out = 0.5 * r_cov + 0.5 * r_lev
    return _wrap(out, ocf_ttm)


def _cond_st_left_tail_cvar_resilience_60d(close: pd.DataFrame) -> pd.DataFrame:
    """STRESS: Excess return resilience on the worst 10% market crash days over trailing 60d."""
    c = _arr(close)
    ret = _daily_returns(c)
    t, n = ret.shape
    mkt = np.full(t, np.nan, dtype=np.float64)
    for i in range(t):
        fin = np.isfinite(ret[i])
        if np.any(fin):
            mkt[i] = float(np.mean(ret[i, fin]))

    ex_ret = np.clip(ret - mkt[:, None], -0.10, 0.10)
    out = np.full((t, n), np.nan, dtype=np.float64)
    window = 60
    for i in range(window - 1, t):
        m_win = mkt[i - window + 1 : i + 1]
        if np.sum(np.isfinite(m_win)) < 30:
            continue
        q10 = float(np.nanquantile(m_win, 0.10))
        crash_mask = np.isfinite(m_win) & (m_win <= q10)
        if int(np.sum(crash_mask)) < 5:
            continue
        sub = ex_ret[i - window + 1 : i + 1][crash_mask]
        cnt = np.sum(np.isfinite(sub), axis=0)
        ok = cnt >= 3
        if np.any(ok):
            out[i, ok] = np.nanmean(sub[:, ok], axis=0)
    return _wrap(out, close)


def _cond_st_liquidity_buffer_amihud_20d(
    close: pd.DataFrame, amount: pd.DataFrame
) -> pd.DataFrame:
    """STRESS: Negative log 20d Amihud illiquidity (high liquidity crash buffer)."""
    c = _arr(close)
    amt = _arr(amount)
    ret = _daily_returns(c)
    with np.errstate(divide="ignore", invalid="ignore"):
        illiq = np.where(
            np.isfinite(ret) & np.isfinite(amt) & (amt > 1e5),
            np.abs(ret) / amt,
            np.nan,
        )
    m20 = rolling_mean_2d(illiq, 20, min_periods=10)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(np.isfinite(m20), -np.log(m20 + 1e-12), np.nan)
    return _wrap(out, close)


def _cond_ro_mainline_dominance_20d(
    close: pd.DataFrame, amount: pd.DataFrame, industry: pd.DataFrame
) -> pd.DataFrame:
    """RISK_ON: Industry 20d return rank * industry turnover share expansion * intra-industry liquidity rank."""
    c = _arr(close)
    amt = np.where(np.isfinite(_arr(amount)) & (_arr(amount) > 0.0), _arr(amount), 0.0)
    c20 = _shift_2d(c, 20)
    with np.errstate(divide="ignore", invalid="ignore"):
        ret20 = np.where((c20 > 0.0) & np.isfinite(c), c / c20 - 1.0, np.nan)

    ind_vals = industry.to_numpy(dtype=object, copy=False)
    t, n = c.shape
    ind_ret = np.full((t, n), np.nan, dtype=np.float64)
    ind_share = np.full((t, n), np.nan, dtype=np.float64)
    intra_amt_rank = np.full((t, n), np.nan, dtype=np.float64)
    tot_amt = np.sum(amt, axis=1)

    for i in range(t):
        if tot_amt[i] <= 0.0:
            continue
        groups: dict[str, list[int]] = {}
        for j in range(n):
            v = ind_vals[i, j]
            if v is not None and str(v).strip():
                groups.setdefault(str(v).strip(), []).append(j)
        for members in groups.values():
            idx = np.array(members, dtype=np.int64)
            rv = ret20[i, idx]
            if np.any(np.isfinite(rv)):
                ind_ret[i, idx] = float(np.nanmean(rv))
            ind_share[i, idx] = float(np.sum(amt[i, idx])) / tot_amt[i]
            av = amt[i, idx]
            if idx.size > 1:
                intra_amt_rank[i, idx] = (
                    np.argsort(np.argsort(av)).astype(np.float64) + 0.5
                ) / idx.size
            else:
                intra_amt_rank[i, idx] = 0.5

    share_exp = rolling_mean_2d(ind_share, 5, min_periods=3) / np.maximum(
        rolling_mean_2d(ind_share, 20, min_periods=10), 1e-6
    )
    r_ind_ret = cross_sectional_rank_pct(_wrap(ind_ret, close)).to_numpy(dtype=np.float64)
    r_share_exp = cross_sectional_rank_pct(_wrap(share_exp, close)).to_numpy(dtype=np.float64)
    out = r_ind_ret * r_share_exp * intra_amt_rank
    return _wrap(out, close)


def _cond_ro_vol_contraction_breakout_15d(
    close: pd.DataFrame,
    high: pd.DataFrame,
    low: pd.DataFrame,
    volume: pd.DataFrame,
) -> pd.DataFrame:
    """RISK_ON: Volatility Contraction Pattern (VCP) breakout efficiency with volume confirmation."""
    c = _arr(close)
    h = _arr(high)
    lo = _arr(low)
    vol = _arr(volume)
    ret = _daily_returns(c)
    sd10 = np.maximum(rolling_std_2d(ret, 10, min_periods=6), 1e-4)
    sd60 = np.maximum(rolling_std_2d(ret, 60, min_periods=20), 1e-4)
    hi15 = _rolling_extrema_2d(h, 15, "max", min_periods=5)
    lo15 = _rolling_extrema_2d(lo, 15, "min", min_periods=5)
    v5 = rolling_mean_2d(vol, 5, min_periods=3)
    v20 = np.maximum(rolling_mean_2d(vol, 20, min_periods=10), 1.0)

    with np.errstate(divide="ignore", invalid="ignore"):
        contraction = -np.log(sd10 / sd60)
        pos15 = np.clip((c - lo15) / np.maximum(hi15 - lo15, 1e-4), 0.0, 1.0)
        vol_conf = np.clip(v5 / v20, 0.5, 2.0)
        out = np.where(
            np.isfinite(contraction) & np.isfinite(pos15) & np.isfinite(vol_conf),
            contraction * pos15 * vol_conf,
            np.nan,
        )
    return _wrap(out, close)


_REGIME_EXTREME_BATCH4_FACTORS: tuple[FactorSpec, ...] = (
    FactorSpec(
        name="cond_st_net_cash_to_mv",
        compute=_cond_st_net_cash_to_mv,
        inputs={
            "cash": "fundamental.cash_equivalents",
            "st_loan": "fundamental.short_term_loan",
            "lt_debt": "fundamental.long_term_debt",
            "bonds_payable": "fundamental.bonds_payable",
            "market_cap": "valuation.market_cap",
        },
        lookback=0,
        category="conditional_regime",
        description="CONDITIONAL_REGIME (STRESS/RISK_OFF): Net cash / market cap balance-sheet fortress.",
    ),
    FactorSpec(
        name="cond_st_cash_moat_low_lev",
        compute=_cond_st_cash_moat_low_lev,
        inputs={
            "ocf_ttm": "fundamental.net_operate_cash_flow_ttm",
            "total_liabilities": "fundamental.total_liabilities",
            "total_assets": "fundamental.total_assets",
            "st_loan": "fundamental.short_term_loan",
            "lt_debt": "fundamental.long_term_debt",
            "bonds_payable": "fundamental.bonds_payable",
        },
        lookback=0,
        category="conditional_regime",
        description="CONDITIONAL_REGIME (STRESS/RISK_OFF): OCF debt coverage + low leverage composite rank.",
    ),
    FactorSpec(
        name="cond_st_left_tail_cvar_resilience_60d",
        compute=_cond_st_left_tail_cvar_resilience_60d,
        inputs={"close": "daily.close"},
        lookback=61,
        category="conditional_regime",
        description="CONDITIONAL_REGIME (STRESS): Excess return resilience on worst 10% market crash days.",
    ),
    FactorSpec(
        name="cond_st_liquidity_buffer_amihud_20d",
        compute=_cond_st_liquidity_buffer_amihud_20d,
        inputs={"close": "daily.close", "amount": "daily.amount"},
        lookback=21,
        category="conditional_regime",
        description="CONDITIONAL_REGIME (STRESS): Negative log 20d Amihud illiquidity crash buffer.",
    ),
    FactorSpec(
        name="cond_ro_mainline_dominance_20d",
        compute=_cond_ro_mainline_dominance_20d,
        inputs={"close": "daily.close", "amount": "daily.amount", "industry": "industry.sw_l1"},
        lookback=21,
        category="conditional_regime",
        description="CONDITIONAL_REGIME (RISK_ON): Industry momentum * turnover share expansion * core liquidity rank.",
    ),
    FactorSpec(
        name="cond_ro_vol_contraction_breakout_15d",
        compute=_cond_ro_vol_contraction_breakout_15d,
        inputs={
            "close": "daily.close",
            "high": "daily.high",
            "low": "daily.low",
            "volume": "daily.volume",
        },
        lookback=61,
        category="conditional_regime",
        description="CONDITIONAL_REGIME (RISK_ON): VCP volatility contraction breakout with volume confirmation.",
    ),
)

__all__ = ["_REGIME_EXTREME_BATCH4_FACTORS"]
