"""Batch 3 pure PIT fundamental, valuation, quality, Guosheng & commercial factor specs.

Implements all 92 factors from bucket ``3_fundamental_pit_commercial`` as pure
2D panel ``FactorSpec`` functions with zero local I/O, zero pandas
``.rolling()``/``.ewm()``, and strict PIT causality.

Exported symbol:
    ``_FUNDAMENTAL_COMMERCIAL_BATCH3_FACTORS: tuple[FactorSpec, ...]``
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..model import FactorSpec

# ---------------------------------------------------------------------------
# Pure NumPy 2D (T, N) causal & cross-sectional helpers (no .rolling/.ewm)
# ---------------------------------------------------------------------------

_RISK_FREE_RATE = 0.03
_EQUITY_RISK_PREMIUM = 0.06
_TAX_RATE = 0.25


def _safe_div(a, b) -> pd.DataFrame:
    if isinstance(b, pd.DataFrame):
        denom = b.where(b.abs() > 1e-12)
        out = a / denom
    else:
        out = a / b
    if isinstance(out, pd.DataFrame):
        return out.replace([np.inf, -np.inf], np.nan)
    return out


def _as_2d(frame: pd.DataFrame) -> np.ndarray:
    return frame.to_numpy(dtype=float, copy=False)


def _wrap(arr: np.ndarray, ref: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(arr, index=ref.index, columns=ref.columns)


def _rolling_mean_2d(arr: np.ndarray, window: int, min_periods: int | None = None) -> np.ndarray:
    t_len, n_cols = arr.shape
    mp = window if min_periods is None else min_periods
    out = np.full((t_len, n_cols), np.nan, dtype=float)
    if t_len == 0 or window <= 0:
        return out
    for t in range(t_len):
        s = max(0, t - window + 1)
        win = arr[s : t + 1]
        valid = np.isfinite(win)
        cnt = valid.sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            total = np.where(valid, win, 0.0).sum(axis=0)
            out[t] = np.where(cnt >= mp, total / cnt, np.nan)
    return out


def _rolling_sum_2d(arr: np.ndarray, window: int, min_periods: int | None = None) -> np.ndarray:
    t_len, n_cols = arr.shape
    mp = window if min_periods is None else min_periods
    out = np.full((t_len, n_cols), np.nan, dtype=float)
    if t_len == 0 or window <= 0:
        return out
    for t in range(t_len):
        s = max(0, t - window + 1)
        win = arr[s : t + 1]
        valid = np.isfinite(win)
        cnt = valid.sum(axis=0)
        total = np.where(valid, win, 0.0).sum(axis=0)
        out[t] = np.where(cnt >= mp, total, np.nan)
    return out


def _rolling_var_2d(
    arr: np.ndarray, window: int, min_periods: int | None = None, ddof: int = 1
) -> np.ndarray:
    t_len, n_cols = arr.shape
    mp = window if min_periods is None else min_periods
    out = np.full((t_len, n_cols), np.nan, dtype=float)
    if t_len == 0 or window <= 0:
        return out
    for t in range(t_len):
        s = max(0, t - window + 1)
        win = arr[s : t + 1]
        valid = np.isfinite(win)
        cnt = valid.sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.where(cnt > 0, np.where(valid, win, 0.0).sum(axis=0) / cnt, np.nan)
            diff = np.where(valid, win - mean, 0.0)
            ss = (diff * diff).sum(axis=0)
            denom = cnt - ddof
            out[t] = np.where((cnt >= mp) & (denom > 0), ss / denom, np.nan)
    return out


def _rolling_std_2d(
    arr: np.ndarray, window: int, min_periods: int | None = None, ddof: int = 1
) -> np.ndarray:
    return np.sqrt(_rolling_var_2d(arr, window=window, min_periods=min_periods, ddof=ddof))


def _rolling_max_2d(arr: np.ndarray, window: int, min_periods: int | None = None) -> np.ndarray:
    t_len, n_cols = arr.shape
    mp = window if min_periods is None else min_periods
    out = np.full((t_len, n_cols), np.nan, dtype=float)
    if t_len == 0 or window <= 0:
        return out
    for t in range(t_len):
        s = max(0, t - window + 1)
        win = arr[s : t + 1]
        valid = np.isfinite(win)
        cnt = valid.sum(axis=0)
        filled = np.where(valid, win, -np.inf)
        mx = filled.max(axis=0)
        out[t] = np.where(cnt >= mp, mx, np.nan)
    return out


def _rolling_min_2d(arr: np.ndarray, window: int, min_periods: int | None = None) -> np.ndarray:
    t_len, n_cols = arr.shape
    mp = window if min_periods is None else min_periods
    out = np.full((t_len, n_cols), np.nan, dtype=float)
    if t_len == 0 or window <= 0:
        return out
    for t in range(t_len):
        s = max(0, t - window + 1)
        win = arr[s : t + 1]
        valid = np.isfinite(win)
        cnt = valid.sum(axis=0)
        filled = np.where(valid, win, np.inf)
        mn = filled.min(axis=0)
        out[t] = np.where(cnt >= mp, mn, np.nan)
    return out


def _causal_ema_2d(arr: np.ndarray, alpha: float, init_val: float | None = None) -> np.ndarray:
    t_len, n_cols = arr.shape
    out = np.full((t_len, n_cols), np.nan, dtype=float)
    if t_len == 0:
        return out
    if init_val is not None:
        prev = np.full(n_cols, float(init_val), dtype=float)
        started = np.ones(n_cols, dtype=bool)
    else:
        prev = np.full(n_cols, np.nan, dtype=float)
        started = np.zeros(n_cols, dtype=bool)
    for t in range(t_len):
        x = arr[t]
        finite = np.isfinite(x)
        first = finite & (~started)
        prev = np.where(first, x, prev)
        started = started | first
        upd = finite & started & (~first)
        prev = np.where(upd, alpha * x + (1.0 - alpha) * prev, prev)
        out[t] = np.where(started, prev, np.nan)
    return out


def _cs_zscore(frame: pd.DataFrame) -> pd.DataFrame:
    arr = _as_2d(frame)
    valid = np.isfinite(arr)
    cnt = valid.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(cnt > 0, np.where(valid, arr, 0.0).sum(axis=1, keepdims=True) / cnt, np.nan)
        diff = np.where(valid, arr - mean, 0.0)
        var = np.where(cnt > 1, (diff * diff).sum(axis=1, keepdims=True) / (cnt - 1.0), np.nan)
        std = np.sqrt(var)
        z = np.where(valid, np.where(std > 1e-12, (arr - mean) / std, 0.0), np.nan)
    return _wrap(z, frame)


def _cs_rank(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.rank(axis=1, pct=True)


def _cs_ols_cube_residual(market_cap: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional OLS residual of z^3 ~ 1 + z where z = cs_zscore(ln(mcap))."""
    mc = _as_2d(market_cap)
    with np.errstate(invalid="ignore", divide="ignore"):
        ln_mc = np.where(mc > 0.0, np.log(np.where(mc > 0.0, mc, np.nan)), np.nan)
    z_df = _cs_zscore(_wrap(ln_mc, market_cap))
    z = _as_2d(z_df)
    t_len, n_cols = z.shape
    out = np.full((t_len, n_cols), np.nan, dtype=float)
    for t in range(t_len):
        row = z[t]
        mask = np.isfinite(row)
        k = int(mask.sum())
        if k < 3:
            continue
        zv = row[mask]
        z3 = zv ** 3
        design = np.column_stack([np.ones(k, dtype=float), zv])
        beta, _, _, _ = np.linalg.lstsq(design, z3, rcond=None)
        out[t, mask] = z3 - design @ beta
    return _wrap(out, market_cap)


def _returns(close: pd.DataFrame) -> pd.DataFrame:
    prev = close.shift(1)
    return _safe_div(close - prev, prev)


def _yoy(x: pd.DataFrame, lag: int = 252) -> pd.DataFrame:
    prev = x.shift(lag)
    return _safe_div(x - prev, prev.abs())


def _avg_4q(x: pd.DataFrame) -> pd.DataFrame:
    """Causal 4-quarter average sampled at lags 0, 63, 126, 189 trading days."""
    stack = np.stack([_as_2d(x.shift(k)) for k in (0, 63, 126, 189)], axis=0)
    valid = np.isfinite(stack)
    cnt = valid.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(cnt > 0, np.where(valid, stack, 0.0).sum(axis=0) / cnt, np.nan)
    return _wrap(mean, x)


def _avg_yoy(x: pd.DataFrame, lag: int = 252) -> pd.DataFrame:
    prev = x.shift(lag)
    return 0.5 * (x + prev)


def _geom_mean_8q(x: pd.DataFrame, min_periods: int = 2) -> pd.DataFrame:
    """Causal 8-period geometric mean: prod(1 + x_k)^(1/m) - 1 across quarterly lags."""
    lags = (0, 63, 126, 189, 252, 315, 378, 441)
    stack = np.stack([_as_2d(x.shift(k)) for k in lags], axis=0)
    one_plus = 1.0 + stack
    valid = np.isfinite(one_plus) & (one_plus > 1e-6)
    cnt = valid.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        log_vals = np.where(valid, np.log(np.where(valid, one_plus, 1.0)), 0.0)
        mean_log = np.where(cnt >= min_periods, log_vals.sum(axis=0) / cnt, np.nan)
        out = np.exp(mean_log) - 1.0
    return _wrap(out, x)


def _std_8q(x: pd.DataFrame, min_periods: int = 2) -> pd.DataFrame:
    """Causal 8-quarter sample standard deviation across quarterly lags."""
    lags = (0, 63, 126, 189, 252, 315, 378, 441)
    stack = np.stack([_as_2d(x.shift(k)) for k in lags], axis=0)
    valid = np.isfinite(stack)
    cnt = valid.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(cnt > 0, np.where(valid, stack, 0.0).sum(axis=0) / cnt, np.nan)
        diff = np.where(valid, stack - mean, 0.0)
        var = np.where(cnt >= min_periods, (diff * diff).sum(axis=0) / (cnt - 1.0), np.nan)
        out = np.sqrt(var)
    return _wrap(out, x)


def _causal_beta(close: pd.DataFrame, window: int = 60, min_periods: int = 20) -> pd.DataFrame:
    """Causal rolling CAPM beta vs cross-sectional equal-weight market return."""
    ret = _as_2d(_returns(close))
    valid_r = np.isfinite(ret)
    cnt_r = valid_r.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        mkt = np.where(cnt_r > 0, np.where(valid_r, ret, 0.0).sum(axis=1, keepdims=True) / cnt_r, np.nan)
    mkt_1d = mkt[:, 0]
    t_len, n_cols = ret.shape
    out = np.full((t_len, n_cols), np.nan, dtype=float)
    for t in range(t_len):
        s = max(0, t - window + 1)
        r_win = ret[s : t + 1]
        m_win = mkt_1d[s : t + 1, None]
        mask = np.isfinite(r_win) & np.isfinite(m_win)
        cnt = mask.sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            r_mean = np.where(cnt > 0, np.where(mask, r_win, 0.0).sum(axis=0) / cnt, np.nan)
            m_mean = np.where(cnt > 0, np.where(mask, m_win, 0.0).sum(axis=0) / cnt, np.nan)
            dr = np.where(mask, r_win - r_mean, 0.0)
            dm = np.where(mask, m_win - m_mean, 0.0)
            cov = (dr * dm).sum(axis=0)
            var_m = (dm * dm).sum(axis=0)
            out[t] = np.where((cnt >= min_periods) & (var_m > 1e-12), cov / var_m, np.nan)
    return _wrap(out, close)


def _spec(
    name: str,
    compute,
    inputs: dict[str, str],
    lookback: int,
    category: str,
    aliases: tuple[str, ...] = (),
    description: str = "",
) -> FactorSpec:
    compute.__name__ = name
    return FactorSpec(
        name=name,
        compute=compute,
        inputs=inputs,
        lookback=lookback,
        category=category,
        aliases=aliases,
        description=description or f"Pure PIT {category} factor: {name}",
    )


# ---------------------------------------------------------------------------
# 1. Analyst Forecast Factors (3)
# ---------------------------------------------------------------------------


def _predicted_earnings_to_price_ratio(eps_mean: pd.DataFrame, close: pd.DataFrame) -> pd.DataFrame:
    return _safe_div(eps_mean, close.shift(1))


def _short_term_predicted_earnings_growth(eps_mean: pd.DataFrame, eps: pd.DataFrame) -> pd.DataFrame:
    prev_eps = eps.shift(1)
    return _safe_div(eps_mean - prev_eps, prev_eps.abs())


def _long_term_predicted_earnings_growth(
    eps_mean_fy1: pd.DataFrame, eps_mean_fy2: pd.DataFrame
) -> pd.DataFrame:
    return _safe_div(eps_mean_fy2 - eps_mean_fy1, eps_mean_fy1.abs())


# ---------------------------------------------------------------------------
# 2. Batch Extension & Size Derived (4)
# ---------------------------------------------------------------------------


def _variance_120(close: pd.DataFrame) -> pd.DataFrame:
    ret = _returns(close)
    return _wrap(_rolling_var_2d(_as_2d(ret), window=120, min_periods=20, ddof=1), close)


def _non_linear_size_cs(market_cap: pd.DataFrame) -> pd.DataFrame:
    mc = _as_2d(market_cap)
    with np.errstate(invalid="ignore", divide="ignore"):
        ln_mc = np.where(mc > 0.0, np.log(np.where(mc > 0.0, mc, np.nan)), np.nan)
    z = _cs_zscore(_wrap(ln_mc, market_cap))
    return (z ** 3) - 0.5 * z


# ---------------------------------------------------------------------------
# 3. Piotroski F-Score, RFScore7_PB10, TATA (4)
# ---------------------------------------------------------------------------


def _piotroski_f_score(
    net_profit: pd.DataFrame,
    operating_cash_flow: pd.DataFrame,
    total_assets: pd.DataFrame,
    non_current_liabilities: pd.DataFrame,
    current_assets: pd.DataFrame,
    current_liabilities: pd.DataFrame,
    total_shares: pd.DataFrame,
    revenue: pd.DataFrame,
    operating_cost: pd.DataFrame,
) -> pd.DataFrame:
    roa = _safe_div(net_profit, total_assets)
    cfoa = _safe_div(operating_cash_flow, total_assets)
    lever = _safe_div(non_current_liabilities, total_assets)
    cr = _safe_div(current_assets, current_liabilities)
    gm = _safe_div(revenue - operating_cost, revenue)
    turn = _safe_div(revenue, total_assets)

    s1 = (roa > 0).astype(float)
    s2 = (cfoa > 0).astype(float)
    s3 = ((roa - roa.shift(252)) > 0).astype(float)
    s4 = (cfoa > roa).astype(float)
    s5 = ((lever - lever.shift(252)) < 0).astype(float)
    s6 = ((cr - cr.shift(252)) > 0).astype(float)
    s7 = ((total_shares - total_shares.shift(252)) <= 0).astype(float)
    s8 = ((gm - gm.shift(252)) > 0).astype(float)
    s9 = ((turn - turn.shift(252)) > 0).astype(float)
    return s1 + s2 + s3 + s4 + s5 + s6 + s7 + s8 + s9


def _rfscore7_pb10(
    net_profit: pd.DataFrame,
    revenue: pd.DataFrame,
    operating_cost: pd.DataFrame,
    operating_cash_flow: pd.DataFrame,
    total_assets: pd.DataFrame,
    total_liabilities: pd.DataFrame,
    pb_ratio: pd.DataFrame,
) -> pd.DataFrame:
    roa = _safe_div(net_profit, total_assets)
    ocfoa = _safe_div(operating_cash_flow, total_assets)
    lever = _safe_div(total_liabilities, total_assets)
    gm = _safe_div(revenue - operating_cost, revenue)
    turn = _safe_div(revenue, total_assets)

    score = (
        (roa > 0).astype(float)
        + ((roa - roa.shift(252)) > 0).astype(float)
        + (ocfoa > 0).astype(float)
        + ((ocfoa - roa) < 0).astype(float)
        + ((lever - lever.shift(252)) < 0).astype(float)
        + ((gm - gm.shift(252)) > 0).astype(float)
        + ((turn - turn.shift(252)) > 0).astype(float)
    )
    sc_arr = _as_2d(score)
    pb_arr = _as_2d(pb_ratio)
    t_len, n_cols = sc_arr.shape
    out = np.zeros((t_len, n_cols), dtype=float)
    for t in range(t_len):
        mask = (sc_arr[t] == 7.0) & np.isfinite(pb_arr[t])
        if int(mask.sum()) >= 10:
            thresh = float(np.quantile(pb_arr[t, mask], 0.1))
            out[t, mask & (pb_arr[t] <= thresh)] = 1.0
    return _wrap(out, pb_ratio)


def _tata(
    current_assets: pd.DataFrame,
    cash_equivalents: pd.DataFrame,
    current_liabilities: pd.DataFrame,
    short_term_loan: pd.DataFrame,
    depreciation: pd.DataFrame,
    total_assets: pd.DataFrame,
) -> pd.DataFrame:
    dca = current_assets - current_assets.shift(63)
    dcash = cash_equivalents - cash_equivalents.shift(63)
    dcl = current_liabilities - current_liabilities.shift(63)
    dstd = short_term_loan - short_term_loan.shift(63)
    acc = dca - dcash - dcl + dstd - depreciation.fillna(0.0)
    return _safe_div(acc, total_assets)


# ---------------------------------------------------------------------------
# 4. Distress & Valuation (4): o_score, campbell_distress, wacc_estimate, eva
# ---------------------------------------------------------------------------


def _o_score(
    total_assets: pd.DataFrame,
    total_liabilities: pd.DataFrame,
    current_assets: pd.DataFrame,
    current_liabilities: pd.DataFrame,
    net_profit: pd.DataFrame,
    operating_cash_flow: pd.DataFrame,
) -> pd.DataFrame:
    ta = _as_2d(total_assets)
    with np.errstate(invalid="ignore", divide="ignore"):
        size = _wrap(np.where(ta > 0.0, np.log(np.where(ta > 0.0, ta, np.nan)), np.nan), total_assets)
    tlta = _safe_div(total_liabilities, total_assets)
    wcta = _safe_div(current_assets - current_liabilities, total_assets)
    clca = _safe_div(current_liabilities, current_assets)
    oeneg = (total_liabilities > total_assets).astype(float)
    nita = _safe_div(net_profit, total_assets)
    futl = _safe_div(operating_cash_flow, total_liabilities)
    ni_lag = net_profit.shift(252)
    intwo = ((net_profit < 0.0) & (ni_lag < 0.0)).astype(float)
    chin = _safe_div(net_profit - ni_lag, net_profit.abs() + ni_lag.abs())
    return (
        -1.32
        - 0.407 * size
        + 6.03 * tlta
        - 1.43 * wcta
        + 0.076 * clca
        - 1.72 * oeneg
        - 2.37 * nita
        - 1.83 * futl
        + 0.285 * intwo
        - 0.521 * chin
    )


def _campbell_distress(
    close: pd.DataFrame,
    market_cap: pd.DataFrame,
    total_liabilities: pd.DataFrame,
    total_equity: pd.DataFrame,
    net_profit: pd.DataFrame,
    cash_equivalents: pd.DataFrame,
) -> pd.DataFrame:
    mv_plus_liab = market_cap + total_liabilities
    nimta = _safe_div(net_profit, mv_plus_liab)
    tlmta = _safe_div(total_liabilities, mv_plus_liab)
    cashmta = _safe_div(cash_equivalents, mv_plus_liab)
    book_floor = _wrap(np.maximum(_as_2d(total_equity), 0.01 * _as_2d(market_cap)), market_cap)
    mb = _safe_div(market_cap, book_floor)

    stock_ret = _as_2d(_returns(close))
    valid_r = np.isfinite(stock_ret)
    cnt_r = valid_r.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        mkt_ret = np.where(cnt_r > 0, np.where(valid_r, stock_ret, 0.0).sum(axis=1, keepdims=True) / cnt_r, np.nan)
    exret = _wrap(stock_ret - mkt_ret, close)
    sigma = _wrap(_rolling_std_2d(stock_ret, window=60, min_periods=5, ddof=1) * np.sqrt(252.0), close)
    price = _wrap(np.log(np.maximum(_as_2d(close), 0.01)), close)

    mc_arr = _as_2d(market_cap)
    valid_mc = np.isfinite(mc_arr) & (mc_arr > 0.0)
    date_total = np.where(valid_mc, mc_arr, 0.0).sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.where(valid_mc & (date_total > 0.0), mc_arr / date_total, np.nan)
        rsize_arr = np.log(ratio)
        rsize_arr = np.where(np.isfinite(rsize_arr), rsize_arr, 0.0)
    rsize = _wrap(rsize_arr, market_cap)

    return (
        -9.164
        - 20.264 * nimta
        + 1.416 * tlmta
        - 7.129 * exret
        + 1.411 * sigma
        - 0.045 * rsize
        - 2.132 * cashmta
        + 0.075 * mb
        - 0.058 * price
    )


def _wacc_estimate(
    close: pd.DataFrame,
    long_term_debt: pd.DataFrame,
    bonds_payable: pd.DataFrame,
    interest_expense: pd.DataFrame,
    market_cap: pd.DataFrame,
) -> pd.DataFrame:
    beta = _causal_beta(close, window=60, min_periods=20)
    ibd = long_term_debt.fillna(0.0) + bonds_payable.fillna(0.0)
    cost_equity = _RISK_FREE_RATE + beta * _EQUITY_RISK_PREMIUM
    cost_debt_after_tax = _safe_div(interest_expense, ibd).fillna(0.0) * (1.0 - _TAX_RATE)
    total_cap = market_cap + ibd
    w_eq = _safe_div(market_cap, total_cap)
    w_debt = _safe_div(ibd, total_cap)
    return w_eq * cost_equity + w_debt * cost_debt_after_tax


def _eva(
    close: pd.DataFrame,
    net_profit: pd.DataFrame,
    total_profit: pd.DataFrame,
    income_tax_expense: pd.DataFrame,
    interest_expense: pd.DataFrame,
    total_equity: pd.DataFrame,
    total_liabilities: pd.DataFrame,
    accounts_payable: pd.DataFrame,
    long_term_debt: pd.DataFrame,
    bonds_payable: pd.DataFrame,
    market_cap: pd.DataFrame,
) -> pd.DataFrame:
    ebit = net_profit + income_tax_expense.fillna(0.0) + interest_expense.fillna(0.0)
    eff_tax = _safe_div(income_tax_expense, total_profit).clip(lower=0.0, upper=0.33).fillna(_TAX_RATE)
    nopat = ebit * (1.0 - eff_tax)
    invested_capital = total_equity + total_liabilities - accounts_payable.fillna(0.0)
    wacc = _wacc_estimate(close, long_term_debt, bonds_payable, interest_expense, market_cap)
    return nopat - wacc * invested_capital


# ---------------------------------------------------------------------------
# 5. Equity Issuance & MGMT Mispricing (4)
# ---------------------------------------------------------------------------


def _net_stock_issuance(total_shares: pd.DataFrame) -> pd.DataFrame:
    now = _as_2d(total_shares)
    lag = _as_2d(total_shares.shift(252))
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(
            (now > 0.0) & (lag > 0.0),
            np.log(np.where(now > 0.0, now, np.nan)) - np.log(np.where(lag > 0.0, lag, np.nan)),
            np.nan,
        )
    return _wrap(out, total_shares)


def _composite_equity_issuance(market_cap: pd.DataFrame, close: pd.DataFrame) -> pd.DataFrame:
    mc = _as_2d(market_cap)
    mc_lag = _as_2d(market_cap.shift(252))
    with np.errstate(invalid="ignore", divide="ignore"):
        mc_growth = np.where(
            (mc > 0.0) & (mc_lag > 0.0),
            np.log(np.where(mc > 0.0, mc, np.nan)) - np.log(np.where(mc_lag > 0.0, mc_lag, np.nan)),
            np.nan,
        )
    close_lag = close.shift(252)
    cum_ret = _safe_div(close - close_lag, close_lag)
    return _wrap(mc_growth, market_cap) - cum_ret


def _net_operating_assets(
    total_assets: pd.DataFrame,
    financial_assets: pd.DataFrame,
    total_liabilities: pd.DataFrame,
    financial_liability: pd.DataFrame,
) -> pd.DataFrame:
    oa = total_assets - financial_assets.fillna(0.0)
    ol = total_liabilities - financial_liability.fillna(0.0)
    return _safe_div(oa - ol, total_assets.shift(252))


def _mgmt_mispricing(
    total_shares: pd.DataFrame,
    market_cap: pd.DataFrame,
    close: pd.DataFrame,
    net_profit: pd.DataFrame,
    operating_cash_flow: pd.DataFrame,
    total_assets: pd.DataFrame,
    financial_assets: pd.DataFrame,
    total_liabilities: pd.DataFrame,
    financial_liability: pd.DataFrame,
    invest_cash_flow: pd.DataFrame,
) -> pd.DataFrame:
    nsi = _net_stock_issuance(total_shares)
    cei = _composite_equity_issuance(market_cap, close)
    accrual = _safe_div(net_profit - operating_cash_flow, total_assets)
    noa = _net_operating_assets(total_assets, financial_assets, total_liabilities, financial_liability)
    asset_growth = _yoy(total_assets, 252)
    inv_assets = _safe_div(-invest_cash_flow, total_assets)

    ranked = [_as_2d(_cs_rank(c)) for c in (nsi, cei, accrual, noa, asset_growth, inv_assets)]
    stack = np.stack(ranked, axis=0)
    valid = np.isfinite(stack)
    cnt = valid.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(cnt > 0, np.where(valid, stack, 0.0).sum(axis=0) / cnt, np.nan)
    return _wrap(out, close)


# ---------------------------------------------------------------------------
# 6. External Meta Technical & Fundamental (9)
# ---------------------------------------------------------------------------


def _kdj_components(high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    llv = _rolling_min_2d(_as_2d(low), window=9, min_periods=9)
    hhv = _rolling_max_2d(_as_2d(high), window=9, min_periods=9)
    c = _as_2d(close)
    denom = hhv - llv
    with np.errstate(invalid="ignore", divide="ignore"):
        rsv = np.where(np.abs(denom) > 1e-12, 100.0 * (c - llv) / denom, np.nan)
    k = _causal_ema_2d(rsv, alpha=1.0 / 3.0, init_val=50.0)
    d = _causal_ema_2d(k, alpha=1.0 / 3.0, init_val=50.0)
    j = 3.0 * k - 2.0 * d
    # Preserve warmup NaN for first 8 rows matching standard 9-day RSV warmup
    valid_rsv = np.isfinite(rsv)
    k = np.where(valid_rsv, k, np.nan)
    d = np.where(valid_rsv, d, np.nan)
    j = np.where(valid_rsv, j, np.nan)
    return _wrap(k, close), _wrap(d, close), _wrap(j, close)


def _macd_components(close: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    c = _as_2d(close)
    ema12 = _causal_ema_2d(c, alpha=2.0 / 13.0)
    ema26 = _causal_ema_2d(c, alpha=2.0 / 27.0)
    dif = ema12 - ema26
    dea = _causal_ema_2d(dif, alpha=2.0 / 10.0)
    hist = 2.0 * (dif - dea)
    return _wrap(dif, close), _wrap(dea, close), _wrap(hist, close)


def _seal_quality(
    open_: pd.DataFrame,
    high: pd.DataFrame,
    low: pd.DataFrame,
    close: pd.DataFrame,
    pre_close: pd.DataFrame,
    amount: pd.DataFrame,
    circulating_market_cap: pd.DataFrame,
) -> pd.DataFrame:
    ratio = _safe_div(amount, circulating_market_cap)
    close_pos = _safe_div(close - low, high - low).clip(lower=0.0, upper=1.0).fillna(0.0)
    ret_body = _safe_div(close - open_, pre_close).clip(lower=0.0).fillna(0.0)
    return (ratio * close_pos * (1.0 + ret_body)).fillna(0.0)


# ---------------------------------------------------------------------------
# 7. Guosheng & Portfolio Dividend & Quality Composite Helpers
# ---------------------------------------------------------------------------


def _amihud_illiquidity(close: pd.DataFrame, amount: pd.DataFrame) -> pd.DataFrame:
    ret = _returns(close).abs()
    daily_illiq = _safe_div(ret, amount.where(amount > 0.0))
    return _wrap(_rolling_mean_2d(_as_2d(daily_illiq), window=20, min_periods=5), close)


def _fcffp(
    operating_cash_flow: pd.DataFrame,
    interest_expense: pd.DataFrame,
    total_non_current_assets: pd.DataFrame,
    market_cap: pd.DataFrame,
) -> pd.DataFrame:
    nca_prev = total_non_current_assets.shift(252).fillna(total_non_current_assets)
    nca_incr = total_non_current_assets - nca_prev
    fcff = operating_cash_flow + 0.75 * interest_expense.fillna(0.0) - nca_incr
    return _safe_div(fcff, market_cap)


def _dps_ttm(cash_dividend: pd.DataFrame) -> pd.DataFrame:
    return _wrap(_rolling_sum_2d(_as_2d(cash_dividend.fillna(0.0)), window=252, min_periods=1), cash_dividend)


def _dividend_payout_ratio(
    cash_dividend: pd.DataFrame,
    total_shares: pd.DataFrame,
    net_profit_parent: pd.DataFrame,
) -> pd.DataFrame:
    total_div = _dps_ttm(cash_dividend) * total_shares
    return _safe_div(total_div, net_profit_parent)


def _dividend_consistency_3y(cash_dividend: pd.DataFrame) -> pd.DataFrame:
    """Strictly causal 3-year dividend consistency: fraction of last 3 252d windows with cash_dividend > 0."""
    arr = _as_2d(cash_dividend)
    pos = np.where(np.isfinite(arr) & (arr > 0.0), 1.0, 0.0)
    y1 = (_rolling_sum_2d(pos, window=252, min_periods=1) > 0.0).astype(float)
    pos_lag1 = np.vstack([np.zeros((min(252, len(pos)), pos.shape[1])), pos[:-252]]) if len(pos) > 252 else np.zeros_like(pos)
    pos_lag2 = np.vstack([np.zeros((min(504, len(pos)), pos.shape[1])), pos[:-504]]) if len(pos) > 504 else np.zeros_like(pos)
    y2 = (_rolling_sum_2d(pos_lag1, window=252, min_periods=1) > 0.0).astype(float)
    y3 = (_rolling_sum_2d(pos_lag2, window=252, min_periods=1) > 0.0).astype(float)
    return _wrap((y1 + y2 + y3) / 3.0, cash_dividend)


def _dividend_growth_3y(cash_dividend: pd.DataFrame) -> pd.DataFrame:
    dps = _dps_ttm(cash_dividend)
    dps_3y = dps.shift(756)
    g3y = _safe_div(dps, dps_3y.where(dps_3y > 0.0)) - 1.0
    dps_1y = dps.shift(252)
    g1y = _safe_div(dps, dps_1y.where(dps_1y > 0.0)) - 1.0
    return g3y.where(g3y.notna(), g1y)


def _dividend_coverage(
    cash_dividend: pd.DataFrame,
    total_shares: pd.DataFrame,
    operating_cash_flow: pd.DataFrame,
) -> pd.DataFrame:
    total_div = _dps_ttm(cash_dividend) * total_shares
    return _safe_div(total_div, operating_cash_flow.where(operating_cash_flow > 0.0))


def _sustainable_growth(
    net_profit: pd.DataFrame,
    total_equity: pd.DataFrame,
    cash_dividend: pd.DataFrame,
    total_shares: pd.DataFrame,
    net_profit_parent: pd.DataFrame,
) -> pd.DataFrame:
    roe = _safe_div(net_profit, total_equity)
    payout = _dividend_payout_ratio(cash_dividend, total_shares, net_profit_parent)
    return roe * (1.0 - payout)


def _net_payout_yield(
    dv_ttm: pd.DataFrame,
    repurchase_amount: pd.DataFrame,
    market_cap: pd.DataFrame,
    total_shares: pd.DataFrame,
) -> pd.DataFrame:
    rp = _safe_div(repurchase_amount, market_cap)
    nsi = _net_stock_issuance(total_shares)
    dy_a, rp_a, nsi_a = _as_2d(dv_ttm), _as_2d(rp), _as_2d(nsi)
    all_nan = np.isnan(dy_a) & np.isnan(rp_a) & np.isnan(nsi_a)
    res = np.nan_to_num(dy_a, nan=0.0) + np.nan_to_num(rp_a, nan=0.0) - np.nan_to_num(nsi_a, nan=0.0)
    res = np.where(all_nan, np.nan, res)
    return _wrap(res, market_cap)


# ---------------------------------------------------------------------------
# 8. Smallcap Value (3)
# ---------------------------------------------------------------------------


def _smallcap_value_universe(
    close: pd.DataFrame,
    market_cap: pd.DataFrame,
    pb_ratio: pd.DataFrame,
    pe_ratio: pd.DataFrame,
) -> pd.DataFrame:
    traded = close.notna() & (close > 0.0)
    mc_yi = market_cap.where(market_cap <= 1e6, market_cap / 1e8)
    cap_ok = (mc_yi >= 15.0) & (mc_yi <= 60.0)
    pb_ok = (pb_ratio > 0.0) & (pb_ratio < 1.5)
    pe_ok = (pe_ratio > 0.0) & (pe_ratio < 20.0)
    return (traded & cap_ok & pb_ok & pe_ok).astype(float)


def _smallcap_value_score(
    close: pd.DataFrame,
    market_cap: pd.DataFrame,
    pb_ratio: pd.DataFrame,
    pe_ratio: pd.DataFrame,
) -> pd.DataFrame:
    uni = _smallcap_value_universe(close, market_cap, pb_ratio, pe_ratio)
    pb_v = pb_ratio.where(uni > 0.0)
    pe_v = pe_ratio.where(uni > 0.0)
    scoped = (0.5 * (_cs_rank(pb_v) + _cs_rank(pe_v))).where(uni > 0.0)
    fallback_mask = (close.notna() & (close > 0.0) & (pb_ratio > 0.0) & (pe_ratio > 0.0))
    fallback = (
        0.5 * (_cs_rank(pb_ratio.where(fallback_mask)) + _cs_rank(pe_ratio.where(fallback_mask)))
    ).where(fallback_mask)
    has_uni = uni.sum(axis=1) > 0.0
    return scoped.where(has_uni, fallback, axis=0)


def _smallcap_value_selected(
    close: pd.DataFrame,
    market_cap: pd.DataFrame,
    pb_ratio: pd.DataFrame,
    pe_ratio: pd.DataFrame,
) -> pd.DataFrame:
    score = _smallcap_value_score(close, market_cap, pb_ratio, pe_ratio)
    arr = _as_2d(score)
    t_len, n_cols = arr.shape
    out = np.zeros((t_len, n_cols), dtype=float)
    for t in range(t_len):
        row = arr[t]
        valid_idx = np.flatnonzero(np.isfinite(row))
        if len(valid_idx) == 0:
            continue
        k = min(15, len(valid_idx))
        order = valid_idx[np.argsort(row[valid_idx])[:k]]
        out[t, order] = 1.0
    return _wrap(out, close)


# ---------------------------------------------------------------------------
# 9. Style Quality & Commercial Helpers
# ---------------------------------------------------------------------------


def _degm(revenue: pd.DataFrame, operating_cost: pd.DataFrame) -> pd.DataFrame:
    gm = _safe_div(revenue - operating_cost, revenue)
    return _yoy(gm, 252)


def _degm_8y(revenue: pd.DataFrame, operating_cost: pd.DataFrame) -> pd.DataFrame:
    return _geom_mean_8q(_degm(revenue, operating_cost), min_periods=1)


def _degm_ttm_8y(revenue: pd.DataFrame, operating_cost: pd.DataFrame) -> pd.DataFrame:
    gm = _safe_div(revenue - operating_cost, revenue)
    degm_ratio = _safe_div(gm, gm.shift(252)) - 1.0
    return _geom_mean_8q(degm_ratio, min_periods=1)


def _binary_yoy_gt0(series: pd.DataFrame) -> pd.DataFrame:
    diff = series - series.shift(252)
    return pd.DataFrame(
        np.where(np.isfinite(_as_2d(diff)), np.where(_as_2d(diff) > 0.0, 1.0, 0.0), np.nan),
        index=series.index,
        columns=series.columns,
    )


def _binary_yoy_le0(series: pd.DataFrame) -> pd.DataFrame:
    diff = series - series.shift(252)
    return pd.DataFrame(
        np.where(np.isfinite(_as_2d(diff)), np.where(_as_2d(diff) <= 0.0, 1.0, 0.0), np.nan),
        index=series.index,
        columns=series.columns,
    )


def _aqi(current_assets: pd.DataFrame, total_assets: pd.DataFrame) -> pd.DataFrame:
    ncr = 1.0 - _safe_div(current_assets, total_assets)
    return _safe_div(ncr.shift(252), ncr)


def _depi(
    depreciation: pd.DataFrame,
    total_assets: pd.DataFrame,
    current_assets: pd.DataFrame,
) -> pd.DataFrame:
    nca = total_assets - current_assets
    dep_ratio = _safe_div(depreciation, depreciation + nca)
    return _safe_div(dep_ratio.shift(252), dep_ratio)


# ---------------------------------------------------------------------------
# All 92 FactorSpecs for bucket "3_fundamental_pit_commercial"
# ---------------------------------------------------------------------------

_FUNDAMENTAL_COMMERCIAL_BATCH3_FACTORS: tuple[FactorSpec, ...] = (
    # --- analyst_forecast_factors.py (3) ---
    _spec(
        "long_term_predicted_earnings_growth",
        _long_term_predicted_earnings_growth,
        {"eps_mean_fy1": "analyst.eps_mean_fy1", "eps_mean_fy2": "analyst.eps_mean_fy2"},
        1,
        "financial",
        aliases=("long_term_predicted_earnings_growth", "长期预测盈利增长", "长期预测盈利增长率", "long_term_eps_growth"),
        description="(FY2 consensus EPS - FY1 consensus EPS) / |FY1 consensus EPS|",
    ),
    _spec(
        "predicted_earnings_to_price_ratio",
        _predicted_earnings_to_price_ratio,
        {"eps_mean": "analyst.eps_mean", "close": "daily.close"},
        1,
        "valuation",
        aliases=("predicted_earnings_to_price_ratio", "预测EPS/C", "预测市盈率倒数", "forward_earnings_yield"),
        description="Consensus predicted EPS divided by prior close price",
    ),
    _spec(
        "short_term_predicted_earnings_growth",
        _short_term_predicted_earnings_growth,
        {"eps_mean": "analyst.eps_mean", "eps": "fundamental.eps"},
        1,
        "financial",
        aliases=("short_term_predicted_earnings_growth", "短期预测盈利增长", "短期预测盈利增长率", "short_term_eps_growth"),
        description="(Consensus predicted EPS - prior historical EPS) / |prior historical EPS|",
    ),
    # --- batch_extension.py (2) ---
    _spec(
        "Variance120",
        _variance_120,
        {"close": "daily.close"},
        121,
        "barra",
        aliases=("variance120",),
        description="120-day rolling variance of daily close returns",
    ),
    _spec(
        "cube_of_size",
        _cs_ols_cube_residual,
        {"market_cap": "valuation.market_cap"},
        1,
        "barra",
        aliases=("cube_of_size", "规模立方"),
        description="Cross-sectional OLS residual of z^3 ~ 1 + z, where z = zscore(ln(market_cap))",
    ),
    # --- commercial_aliases.py (22) ---
    _spec(
        "MLEV",
        lambda non_current_liabilities, market_cap: _safe_div(non_current_liabilities, non_current_liabilities + market_cap),
        {"non_current_liabilities": "fundamental.non_current_liabilities", "market_cap": "valuation.market_cap"},
        1,
        "barra",
        aliases=("MLEV",),
        description="Market leverage: non_current_liabilities / (non_current_liabilities + market_cap)",
    ),
    _spec(
        "cash_to_current_liability",
        lambda cash_equivalents, current_liabilities: _safe_div(cash_equivalents, _avg_4q(current_liabilities)),
        {"cash_equivalents": "fundamental.cash_equivalents", "current_liabilities": "fundamental.current_liabilities"},
        189,
        "quality",
        aliases=("cash_to_current_liability", "现金比率", "moneycap_assets"),
        description="Cash and equivalents divided by 4-quarter average current liabilities",
    ),
    _spec(
        "cfo_to_ev",
        lambda operating_cash_flow, market_cap, total_liabilities, cash_equivalents: _safe_div(
            operating_cash_flow, market_cap + total_liabilities - cash_equivalents
        ),
        {
            "operating_cash_flow": "fundamental.operating_cash_flow",
            "market_cap": "valuation.market_cap",
            "total_liabilities": "fundamental.total_liabilities",
            "cash_equivalents": "fundamental.cash_equivalents",
        },
        1,
        "valuation",
        aliases=("cfo_to_ev", "经营活动产生的现金流量净额与企业价值之比TTM"),
        description="Operating cash flow TTM divided by enterprise value (market_cap + total_liabilities - cash)",
    ),
    _spec(
        "current_asset_turnover_rate",
        lambda revenue, current_assets: _safe_div(revenue, _avg_4q(current_assets)),
        {"revenue": "fundamental.revenue", "current_assets": "fundamental.current_assets"},
        189,
        "quality",
        aliases=("current_asset_turnover_rate", "流动资产周转率TTM"),
        description="Revenue TTM divided by 4-quarter average current assets",
    ),
    _spec(
        "current_ratio",
        lambda current_assets, current_liabilities: _safe_div(current_assets, current_liabilities),
        {"current_assets": "fundamental.current_assets", "current_liabilities": "fundamental.current_liabilities"},
        1,
        "quality",
        aliases=("current_ratio", "流动比率"),
        description="Current assets divided by current liabilities",
    ),
    _spec(
        "fina_exp_ratio",
        lambda financial_expense, revenue: _safe_div(financial_expense.fillna(0.0), revenue),
        {"financial_expense": "fundamental.financial_expense", "revenue": "fundamental.revenue"},
        1,
        "guosheng",
        aliases=("财务费用与营业总收入之比", "fina_exp_ratio"),
        description="Financial expense divided by operating revenue",
    ),
    _spec(
        "goods_service_cash_to_operating_revenue_ttm",
        lambda goods_sale_and_service_render_cash, revenue: _safe_div(goods_sale_and_service_render_cash, revenue),
        {
            "goods_sale_and_service_render_cash": "fundamental.goods_sale_and_service_render_cash",
            "revenue": "fundamental.revenue",
        },
        1,
        "quality",
        aliases=("goods_service_cash_to_operating_revenue_ttm",),
        description="Cash received from sale of goods and services divided by operating revenue",
    ),
    _spec(
        "intangible_asset_ratio",
        lambda intangible_assets, development_expenditure, goodwill, total_assets: _safe_div(
            intangible_assets.fillna(0.0) + development_expenditure.fillna(0.0) + goodwill.fillna(0.0),
            total_assets,
        ),
        {
            "intangible_assets": "fundamental.intangible_assets",
            "development_expenditure": "fundamental.development_expenditure",
            "goodwill": "fundamental.goodwill",
            "total_assets": "fundamental.total_assets",
        },
        1,
        "quality",
        aliases=("intangible_asset_ratio", "无形资产比率"),
        description="(Intangible assets + R&D expenditure + goodwill) / total assets",
    ),
    _spec(
        "invest_income_associates_to_total_profit",
        lambda invest_income_associates, total_profit: _safe_div(invest_income_associates, total_profit),
        {
            "invest_income_associates": "fundamental.invest_income_associates",
            "total_profit": "fundamental.total_profit",
        },
        1,
        "quality",
        aliases=("invest_income_associates_to_total_profit",),
        description="Investment income from associates and joint ventures divided by total profit",
    ),
    _spec(
        "long_debt_to_asset_ratio",
        lambda long_term_debt, total_assets: _safe_div(long_term_debt, total_assets),
        {"long_term_debt": "fundamental.long_term_debt", "total_assets": "fundamental.total_assets"},
        1,
        "quality",
        aliases=("long_debt_to_asset_ratio", "长期借款与资产总计之比"),
        description="Long-term debt divided by total assets",
    ),
    _spec(
        "long_debt_to_working_capital_ratio",
        lambda non_current_liabilities, current_assets, current_liabilities: _safe_div(
            non_current_liabilities, current_assets - current_liabilities
        ),
        {
            "non_current_liabilities": "fundamental.non_current_liabilities",
            "current_assets": "fundamental.current_assets",
            "current_liabilities": "fundamental.current_liabilities",
        },
        1,
        "quality",
        aliases=("long_debt_to_working_capital_ratio", "长期负债与营运资金比率"),
        description="Non-current liabilities divided by working capital (current assets - current liabilities)",
    ),
    _spec(
        "margin_stability",
        lambda revenue, operating_cost: _std_8q(_safe_div(revenue - operating_cost, revenue), min_periods=2),
        {"revenue": "fundamental.revenue", "operating_cost": "fundamental.operating_cost"},
        252,
        "financial",
        aliases=("margin_stability", "毛利率标准差"),
        description="8-quarter rolling standard deviation of gross profit margin",
    ),
    _spec(
        "market_leverage",
        lambda non_current_liabilities, market_cap: _safe_div(non_current_liabilities, non_current_liabilities + market_cap),
        {"non_current_liabilities": "fundamental.non_current_liabilities", "market_cap": "valuation.market_cap"},
        1,
        "barra",
        aliases=("市场杠杆", "MLEV_alt"),
        description="Market leverage: non_current_liabilities / (non_current_liabilities + market_cap)",
    ),
    _spec(
        "maximum_margin",
        lambda close: _wrap(_rolling_max_2d(_as_2d(_returns(close)), window=20, min_periods=5), close),
        {"close": "daily.close"},
        21,
        "financial",
        aliases=("MAXIMUM_MARGIN", "最大盈利水平"),
        description="20-day rolling maximum single-day return",
    ),
    _spec(
        "moneycap_assets",
        lambda cash_equivalents, total_assets: _safe_div(cash_equivalents, total_assets),
        {"cash_equivalents": "fundamental.cash_equivalents", "total_assets": "fundamental.total_assets"},
        1,
        "guosheng",
        aliases=("cash_to_current_liability", "现金比率", "moneycap_assets"),
        description="Cash and cash equivalents divided by total assets",
    ),
    _spec(
        "networkcap_assets",
        lambda current_assets, current_liabilities, total_assets: _safe_div(
            current_assets.fillna(0.0) - current_liabilities.fillna(0.0), total_assets
        ),
        {
            "current_assets": "fundamental.current_assets",
            "current_liabilities": "fundamental.current_liabilities",
            "total_assets": "fundamental.total_assets",
        },
        1,
        "guosheng",
        aliases=("非流动资产/总资产", "非流动资产比率", "networkcap_assets"),
        description="Net working capital (current assets - current liabilities) divided by total assets",
    ),
    _spec(
        "operating_tax_to_operating_revenue_ratio_ttm",
        lambda operating_tax, revenue: _safe_div(operating_tax, revenue),
        {"operating_tax": "fundamental.operating_tax", "revenue": "fundamental.revenue"},
        1,
        "quality",
        aliases=("operating_tax_to_operating_revenue_ratio_ttm", "销售税金率"),
        description="Operating tax and surcharges divided by operating revenue",
    ),
    _spec(
        "quick_ratio",
        lambda current_assets, inventory, current_liabilities: _safe_div(
            current_assets - inventory, current_liabilities
        ),
        {
            "current_assets": "fundamental.current_assets",
            "inventory": "fundamental.inventory",
            "current_liabilities": "fundamental.current_liabilities",
        },
        1,
        "quality",
        aliases=("quick_ratio", "速动比率"),
        description="Quick ratio: (current assets - inventory) / current liabilities",
    ),
    _spec(
        "retained_profit_per_share",
        lambda undistributed_profit, total_shares: _safe_div(undistributed_profit, total_shares),
        {"undistributed_profit": "fundamental.undistributed_profit", "total_shares": "fundamental.total_shares"},
        1,
        "financial",
        aliases=("每股未分配利润",),
        description="Undistributed profit divided by total shares",
    ),
    _spec(
        "roa_ttm_8y",
        lambda net_profit, total_assets: _geom_mean_8q(_safe_div(net_profit, total_assets), min_periods=2),
        {"net_profit": "fundamental.net_profit", "total_assets": "fundamental.total_assets"},
        252,
        "financial",
        aliases=("roa_ttm_8y", "8年滚动ROA", "长期资产回报率TTM"),
        description="8-period geometric mean of ROA TTM",
    ),
    _spec(
        "roe_ttm_8y",
        lambda net_profit, total_equity: _geom_mean_8q(_safe_div(net_profit, total_equity), min_periods=2),
        {"net_profit": "fundamental.net_profit", "total_equity": "fundamental.total_equity"},
        252,
        "financial",
        aliases=("roe_ttm_8y", "8年滚动ROE", "长期权益回报率TTM"),
        description="8-period geometric mean of ROE TTM",
    ),
    _spec(
        "sales_growth",
        lambda revenue: _yoy(revenue, 252),
        {"revenue": "fundamental.revenue"},
        252,
        "financial",
        aliases=("sales_growth", "营收增长率", "operating_revenue_growth_rate"),
        description="Year-over-year operating revenue growth rate",
    ),
    # --- commercial/factor_mapping.py (5) ---
    _spec(
        "DEGM",
        _degm,
        {"revenue": "fundamental.revenue", "operating_cost": "fundamental.operating_cost"},
        252,
        "quality",
        aliases=("degm", "毛利率增长率"),
        description="Year-over-year gross profit margin growth rate",
    ),
    _spec(
        "DEGM_8y",
        _degm_8y,
        {"revenue": "fundamental.revenue", "operating_cost": "fundamental.operating_cost"},
        252,
        "quality",
        aliases=("degm_8y", "8年复合毛利率增长"),
        description="8-period compound gross profit margin growth rate",
    ),
    _spec(
        "liquidity",
        lambda current_assets, current_liabilities: _safe_div(current_assets, current_liabilities),
        {"current_assets": "fundamental.current_assets", "current_liabilities": "fundamental.current_liabilities"},
        1,
        "quality",
        aliases=(),
        description="Short-term liquidity ratio (current assets / current liabilities)",
    ),
    _spec(
        "net_operate_cash_flow_to_operate_income",
        lambda operating_cash_flow, operating_profit: _safe_div(operating_cash_flow, operating_profit),
        {"operating_cash_flow": "fundamental.operating_cash_flow", "operating_profit": "fundamental.operating_profit"},
        1,
        "quality",
        aliases=("net_operate_cash_flow_to_operate_income",),
        description="Operating cash flow divided by operating profit",
    ),
    _spec(
        "rnoa_ttm",
        lambda operating_profit, total_assets, current_liabilities: _safe_div(
            operating_profit, _avg_yoy(total_assets - current_liabilities, 252)
        ),
        {
            "operating_profit": "fundamental.operating_profit",
            "total_assets": "fundamental.total_assets",
            "current_liabilities": "fundamental.current_liabilities",
        },
        252,
        "financial",
        aliases=("rnoa_ttm", "RNOA"),
        description="Return on net operating assets TTM: operating_profit / avg_yoy(total_assets - current_liabilities)",
    ),
    # --- commercial/financial_ratios_3.py (1) ---
    _spec(
        "roa",
        lambda net_profit, total_assets: _safe_div(net_profit, total_assets),
        {"net_profit": "fundamental.net_profit", "total_assets": "fundamental.total_assets"},
        1,
        "financial",
        aliases=("ROA", "总资产收益率", "roa"),
        description="Return on assets: net_profit / total_assets",
    ),
    # --- composite/dedup_research.py (1) ---
    _spec(
        "yoy_bps",
        lambda equity_parent, total_shares: _yoy(_safe_div(equity_parent, total_shares), 252),
        {"equity_parent": "fundamental.equity_parent", "total_shares": "fundamental.total_shares"},
        252,
        "guosheng",
        aliases=("yoy_bps",),
        description="Year-over-year growth rate of book value per share",
    ),
    # --- composite/fscore_quality.py (2) ---
    _spec(
        "f_score",
        _piotroski_f_score,
        {
            "net_profit": "fundamental.net_profit",
            "operating_cash_flow": "fundamental.operating_cash_flow",
            "total_assets": "fundamental.total_assets",
            "non_current_liabilities": "fundamental.non_current_liabilities",
            "current_assets": "fundamental.current_assets",
            "current_liabilities": "fundamental.current_liabilities",
            "total_shares": "fundamental.total_shares",
            "revenue": "fundamental.revenue",
            "operating_cost": "fundamental.operating_cost",
        },
        252,
        "quality",
        aliases=("F_SCORE", "FScore", "Piotroski_FScore"),
        description="Piotroski 9-signal F-Score (0-9)",
    ),
    _spec(
        "grossprofit",
        lambda revenue, operating_cost, total_assets: _safe_div(revenue - operating_cost, total_assets),
        {
            "revenue": "fundamental.revenue",
            "operating_cost": "fundamental.operating_cost",
            "total_assets": "fundamental.total_assets",
        },
        1,
        "quality",
        aliases=("GP_A", "毛利总资产比", "GrossProfit", "GPO", "gp_a", "gpo", "grossprofit"),
        description="Novy-Marx gross profitability: (revenue - operating_cost) / total_assets",
    ),
    # --- defense_dividend.py (1) ---
    _spec(
        "dividend_yield_trailing",
        lambda dv_ratio: dv_ratio.astype(float),
        {"dv_ratio": "valuation.dv_ratio"},
        1,
        "defense_dividend",
        aliases=("DIVIDEND_YIELD_TRAILING", "股息率"),
        description="Trailing dividend yield (dv_ratio)",
    ),
    # --- defense_p10p11.py (2) ---
    _spec(
        "F_SCORE",
        _piotroski_f_score,
        {
            "net_profit": "fundamental.net_profit",
            "operating_cash_flow": "fundamental.operating_cash_flow",
            "total_assets": "fundamental.total_assets",
            "non_current_liabilities": "fundamental.non_current_liabilities",
            "current_assets": "fundamental.current_assets",
            "current_liabilities": "fundamental.current_liabilities",
            "total_shares": "fundamental.total_shares",
            "revenue": "fundamental.revenue",
            "operating_cost": "fundamental.operating_cost",
        },
        252,
        "defense",
        aliases=("F_SCORE", "FScore", "Piotroski_FScore"),
        description="Piotroski 9-signal F-Score (defense canonical uppercase)",
    ),
    _spec(
        "tata",
        _tata,
        {
            "current_assets": "fundamental.current_assets",
            "cash_equivalents": "fundamental.cash_equivalents",
            "current_liabilities": "fundamental.current_liabilities",
            "short_term_loan": "fundamental.short_term_loan",
            "depreciation": "fundamental.depreciation",
            "total_assets": "fundamental.total_assets",
        },
        63,
        "defense",
        aliases=("总应计利润/总资产", "tata"),
        description="Total accruals to total assets: (dCA - dCash - dCL + dSTD - Dep) / TA",
    ),
    # --- defense_rfscore7.py (1) ---
    _spec(
        "rfscore7_pb10",
        _rfscore7_pb10,
        {
            "net_profit": "fundamental.net_profit",
            "revenue": "fundamental.revenue",
            "operating_cost": "fundamental.operating_cost",
            "operating_cash_flow": "fundamental.operating_cash_flow",
            "total_assets": "fundamental.total_assets",
            "total_liabilities": "fundamental.total_liabilities",
            "pb_ratio": "valuation.pb_ratio",
        },
        252,
        "defense",
        aliases=("RFScore7_PB10",),
        description="RFScore7 == 7 and bottom-10% PB cross-sectional selection indicator",
    ),
    # --- distress_valuation.py (4) ---
    _spec(
        "campbell_distress",
        _campbell_distress,
        {
            "close": "daily.close",
            "market_cap": "valuation.market_cap",
            "total_liabilities": "fundamental.total_liabilities",
            "total_equity": "fundamental.total_equity",
            "net_profit": "fundamental.net_profit",
            "cash_equivalents": "fundamental.cash_equivalents",
        },
        61,
        "distress_valuation",
        aliases=("CAMPBELL_DISTRESS", "Campbell财务困境"),
        description="Campbell-Hilscher-Szilagyi (2008) financial distress score",
    ),
    _spec(
        "eva",
        _eva,
        {
            "close": "daily.close",
            "net_profit": "fundamental.net_profit",
            "total_profit": "fundamental.total_profit",
            "income_tax_expense": "fundamental.income_tax_expense",
            "interest_expense": "fundamental.interest_expense",
            "total_equity": "fundamental.total_equity",
            "total_liabilities": "fundamental.total_liabilities",
            "accounts_payable": "fundamental.accounts_payable",
            "long_term_debt": "fundamental.long_term_debt",
            "bonds_payable": "fundamental.bonds_payable",
            "market_cap": "valuation.market_cap",
        },
        61,
        "distress_valuation",
        aliases=("EVA", "经济增加值"),
        description="Economic Value Added: NOPAT - WACC * Invested Capital",
    ),
    _spec(
        "o_score",
        _o_score,
        {
            "total_assets": "fundamental.total_assets",
            "total_liabilities": "fundamental.total_liabilities",
            "current_assets": "fundamental.current_assets",
            "current_liabilities": "fundamental.current_liabilities",
            "net_profit": "fundamental.net_profit",
            "operating_cash_flow": "fundamental.operating_cash_flow",
        },
        252,
        "distress_valuation",
        aliases=("O_SCORE", "OScore", "奥尔森困境评分"),
        description="Ohlson (1980) 9-term O-Score bankruptcy distress metric",
    ),
    _spec(
        "wacc_estimate",
        _wacc_estimate,
        {
            "close": "daily.close",
            "long_term_debt": "fundamental.long_term_debt",
            "bonds_payable": "fundamental.bonds_payable",
            "interest_expense": "fundamental.interest_expense",
            "market_cap": "valuation.market_cap",
        },
        61,
        "distress_valuation",
        aliases=("WACC_ESTIMATE", "WACC", "加权平均资本成本"),
        description="CAPM-based weighted average cost of capital estimate",
    ),
    # --- equity_issuance.py (4) ---
    _spec(
        "composite_equity_issuance",
        _composite_equity_issuance,
        {"market_cap": "valuation.market_cap", "close": "daily.close"},
        252,
        "equity_issuance",
        aliases=("COMPOSITE_EQUITY_ISSUANCE", "复合股权发行"),
        description="Daniel & Titman (2006) composite equity issuance: ln(MC_t/MC_{t-252}) - r_cum",
    ),
    _spec(
        "mgmt_mispricing",
        _mgmt_mispricing,
        {
            "total_shares": "fundamental.total_shares",
            "market_cap": "valuation.market_cap",
            "close": "daily.close",
            "net_profit": "fundamental.net_profit",
            "operating_cash_flow": "fundamental.operating_cash_flow",
            "total_assets": "fundamental.total_assets",
            "financial_assets": "fundamental.financial_assets",
            "total_liabilities": "fundamental.total_liabilities",
            "financial_liability": "fundamental.financial_liability",
            "invest_cash_flow": "fundamental.invest_cash_flow",
        },
        252,
        "equity_issuance",
        aliases=("MGMT_MISPRICING", "MGMT错定价"),
        description="Stambaugh & Yuan (2017) 6-anomaly MGMT mispricing composite rank",
    ),
    _spec(
        "net_operating_assets",
        _net_operating_assets,
        {
            "total_assets": "fundamental.total_assets",
            "financial_assets": "fundamental.financial_assets",
            "total_liabilities": "fundamental.total_liabilities",
            "financial_liability": "fundamental.financial_liability",
        },
        252,
        "equity_issuance",
        aliases=("NET_OPERATING_ASSETS", "NOA", "净经营资产"),
        description="Hirshleifer et al. (2004) net operating assets scaled by lagged total assets",
    ),
    _spec(
        "net_stock_issuance",
        _net_stock_issuance,
        {"total_shares": "fundamental.total_shares"},
        252,
        "equity_issuance",
        aliases=("NET_STOCK_ISSUANCE", "净股票发行"),
        description="Net stock issuance: ln(total_shares_t / total_shares_{t-252})",
    ),
    # --- external_meta.py (9) ---
    _spec(
        "gross_margin",
        lambda revenue, operating_cost: _safe_div(revenue - operating_cost, revenue),
        {"revenue": "fundamental.revenue", "operating_cost": "fundamental.operating_cost"},
        1,
        "financial",
        aliases=(),
        description="Gross profit margin: (revenue - operating_cost) / revenue",
    ),
    _spec(
        "kdj_kdj_d",
        lambda high, low, close: _kdj_components(high, low, close)[1],
        {"high": "daily.high", "low": "daily.low", "close": "daily.close"},
        12,
        "technical",
        aliases=(),
        description="KDJ stochastic indicator D line",
    ),
    _spec(
        "kdj_kdj_j",
        lambda high, low, close: _kdj_components(high, low, close)[2],
        {"high": "daily.high", "low": "daily.low", "close": "daily.close"},
        12,
        "technical",
        aliases=(),
        description="KDJ stochastic indicator J line (3*K - 2*D)",
    ),
    _spec(
        "kdj_kdj_k",
        lambda high, low, close: _kdj_components(high, low, close)[0],
        {"high": "daily.high", "low": "daily.low", "close": "daily.close"},
        12,
        "technical",
        aliases=(),
        description="KDJ stochastic indicator K line",
    ),
    _spec(
        "macd_macd_dea",
        lambda close: _macd_components(close)[1],
        {"close": "daily.close"},
        35,
        "technical",
        aliases=(),
        description="MACD signal line DEA = EMA9(DIF)",
    ),
    _spec(
        "macd_macd_dif",
        lambda close: _macd_components(close)[0],
        {"close": "daily.close"},
        26,
        "technical",
        aliases=(),
        description="MACD fast-slow line DIF = EMA12(close) - EMA26(close)",
    ),
    _spec(
        "macd_macd_hist",
        lambda close: _macd_components(close)[2],
        {"close": "daily.close"},
        35,
        "technical",
        aliases=(),
        description="MACD histogram = 2 * (DIF - DEA)",
    ),
    _spec(
        "seal_quality",
        _seal_quality,
        {
            "open_": "daily.open",
            "high": "daily.high",
            "low": "daily.low",
            "close": "daily.close",
            "pre_close": "daily.pre_close",
            "amount": "daily.amount",
            "circulating_market_cap": "valuation.circulating_market_cap",
        },
        1,
        "technical",
        aliases=(),
        description="Limit-up seal quality proxy from turnover-to-float and intraday close strength",
    ),
    _spec(
        "test_range_amplitude",
        lambda high, low, pre_close: _safe_div(high - low, pre_close) * 100.0,
        {"high": "daily.high", "low": "daily.low", "pre_close": "daily.pre_close"},
        1,
        "technical",
        aliases=(),
        description="Intraday amplitude percentage: (high - low) / pre_close * 100",
    ),
    # --- guosheng.py (13) ---
    _spec(
        "amihud_illiquidity",
        _amihud_illiquidity,
        {"close": "daily.close", "amount": "daily.amount"},
        21,
        "guosheng",
        aliases=("amihud_intraday", "日内非流动性"),
        description="20-day rolling Amihud illiquidity: mean(|return| / amount)",
    ),
    _spec(
        "asset_turnover",
        lambda revenue, total_assets: _safe_div(revenue, _avg_yoy(total_assets, 252)),
        {"revenue": "fundamental.revenue", "total_assets": "fundamental.total_assets"},
        252,
        "guosheng",
        aliases=("asset_turnover",),
        description="Asset turnover: revenue TTM / average total assets",
    ),
    _spec(
        "bps",
        lambda equity_parent, total_shares: _safe_div(equity_parent, total_shares),
        {"equity_parent": "fundamental.equity_parent", "total_shares": "fundamental.total_shares"},
        1,
        "guosheng",
        aliases=("net_assets", "每股净资产", "BPS", "bps"),
        description="Book value per share: parent equity / total shares",
    ),
    _spec(
        "currency_ratio",
        lambda operating_cash_flow, net_profit: _safe_div(operating_cash_flow, net_profit),
        {"operating_cash_flow": "fundamental.operating_cash_flow", "net_profit": "fundamental.net_profit"},
        1,
        "guosheng",
        aliases=("currency_ratio",),
        description="Cash earnings ratio: operating cash flow / net profit",
    ),
    _spec(
        "current_liab_ratio",
        lambda current_liabilities, total_assets: _safe_div(current_liabilities, total_assets),
        {"current_liabilities": "fundamental.current_liabilities", "total_assets": "fundamental.total_assets"},
        1,
        "guosheng",
        aliases=("current_liab_ratio",),
        description="Current liabilities divided by total assets",
    ),
    _spec(
        "current_ratio_gs",
        lambda current_assets, current_liabilities: _safe_div(current_assets, current_liabilities),
        {"current_assets": "fundamental.current_assets", "current_liabilities": "fundamental.current_liabilities"},
        1,
        "guosheng",
        aliases=("流动比率_gs",),
        description="Guosheng current ratio: current assets / current liabilities",
    ),
    _spec(
        "dividend_yield_ratio",
        lambda dv_ratio: dv_ratio.astype(float),
        {"dv_ratio": "valuation.dv_ratio"},
        1,
        "guosheng",
        aliases=("股息率_gs",),
        description="Guosheng trailing dividend yield ratio",
    ),
    _spec(
        "fcffp",
        _fcffp,
        {
            "operating_cash_flow": "fundamental.operating_cash_flow",
            "interest_expense": "fundamental.interest_expense",
            "total_non_current_assets": "fundamental.total_non_current_assets",
            "market_cap": "valuation.market_cap",
        },
        252,
        "guosheng",
        aliases=("fcffp",),
        description="Free cash flow to firm divided by market cap",
    ),
    _spec(
        "illiq",
        _amihud_illiquidity,
        {"close": "daily.close", "amount": "daily.amount"},
        21,
        "guosheng",
        aliases=("illiq",),
        description="Guosheng Amihud illiquidity: 20-day mean(|return| / amount)",
    ),
    _spec(
        "roic",
        lambda operating_profit, income_tax_expense, total_assets: _safe_div(
            operating_profit - income_tax_expense.fillna(0.0), total_assets
        ),
        {
            "operating_profit": "fundamental.operating_profit",
            "income_tax_expense": "fundamental.income_tax_expense",
            "total_assets": "fundamental.total_assets",
        },
        1,
        "guosheng",
        aliases=("ROIC", "投入资本回报率", "roic"),
        description="Return on invested capital proxy: (operating_profit - income_tax) / total_assets",
    ),
    _spec(
        "yoy_eps",
        lambda eps: _yoy(eps, 252),
        {"eps": "fundamental.eps"},
        252,
        "guosheng",
        aliases=("yoy_eps",),
        description="Year-over-year EPS growth rate",
    ),
    _spec(
        "yoy_ocf",
        lambda operating_cash_flow: _yoy(operating_cash_flow, 252),
        {"operating_cash_flow": "fundamental.operating_cash_flow"},
        252,
        "guosheng",
        aliases=("yoy_ocf",),
        description="Year-over-year operating cash flow growth rate",
    ),
    _spec(
        "yoy_ocf_q",
        lambda operating_cash_flow: _yoy(operating_cash_flow, 63),
        {"operating_cash_flow": "fundamental.operating_cash_flow"},
        63,
        "guosheng",
        aliases=("yoy_ocf_q",),
        description="Single-quarter operating cash flow growth rate",
    ),
    # --- portfolio_dividend.py (4) ---
    _spec(
        "dividend_consistency_3y",
        _dividend_consistency_3y,
        {"cash_dividend": "fundamental.cash_dividend"},
        756,
        "defense_dividend",
        aliases=("分红连续性3年", "dcon3y"),
        description="Fraction of past 3 rolling 252-day years with positive cash dividend",
    ),
    _spec(
        "dividend_coverage",
        _dividend_coverage,
        {
            "cash_dividend": "fundamental.cash_dividend",
            "total_shares": "fundamental.total_shares",
            "operating_cash_flow": "fundamental.operating_cash_flow",
        },
        252,
        "defense_dividend",
        aliases=("分红覆盖率", "dcoverage"),
        description="Trailing 12-month cash dividends divided by operating cash flow TTM",
    ),
    _spec(
        "dividend_growth_3y",
        _dividend_growth_3y,
        {"cash_dividend": "fundamental.cash_dividend"},
        1008,
        "defense_dividend",
        aliases=("分红增长率3年", "dgr3y"),
        description="3-year dividend per share growth: DPS_ttm / DPS_ttm(t-756) - 1",
    ),
    _spec(
        "dividend_payout_ratio",
        _dividend_payout_ratio,
        {
            "cash_dividend": "fundamental.cash_dividend",
            "total_shares": "fundamental.total_shares",
            "net_profit_parent": "fundamental.net_profit_parent",
        },
        252,
        "defense_dividend",
        aliases=("分红比例", "dpr"),
        description="Trailing 12-month total cash dividends divided by parent net profit TTM",
    ),
    # --- quality_composite.py (2) ---
    _spec(
        "net_payout_yield",
        _net_payout_yield,
        {
            "dv_ttm": "valuation.dv_ttm",
            "repurchase_amount": "fundamental.repurchase_amount",
            "market_cap": "valuation.market_cap",
            "total_shares": "fundamental.total_shares",
        },
        252,
        "quality",
        aliases=("NET_PAYOUT_YIELD", "净股东收益率"),
        description="Net payout yield: dv_ttm + repurchase_intensity - net_stock_issuance",
    ),
    _spec(
        "sustainable_growth",
        _sustainable_growth,
        {
            "net_profit": "fundamental.net_profit",
            "total_equity": "fundamental.total_equity",
            "cash_dividend": "fundamental.cash_dividend",
            "total_shares": "fundamental.total_shares",
            "net_profit_parent": "fundamental.net_profit_parent",
        },
        252,
        "quality",
        aliases=("SUSTAINABLE_GROWTH", "可持续增长率"),
        description="Sustainable growth rate: ROE * (1 - dividend_payout_ratio)",
    ),
    # --- size_derived.py (2) ---
    _spec(
        "cube_of_size_barra",
        _cs_ols_cube_residual,
        {"market_cap": "valuation.market_cap"},
        1,
        "barra",
        aliases=("cube_of_size_barra",),
        description="Barra OLS(z^3 ~ 1 + z) residual of ln(market_cap)",
    ),
    _spec(
        "non_linear_size_cs",
        _non_linear_size_cs,
        {"market_cap": "valuation.market_cap"},
        1,
        "barra",
        aliases=("non_linear_size_cs",),
        description="Cross-sectional non-linear size: z^3 - 0.5*z, where z = cs_zscore(ln(market_cap))",
    ),
    # --- smallcap_value.py (3) ---
    _spec(
        "smallcap_value_score",
        _smallcap_value_score,
        {
            "close": "daily.close",
            "market_cap": "valuation.market_cap",
            "pb_ratio": "valuation.pb_ratio",
            "pe_ratio": "valuation.pe_ratio",
        },
        1,
        "valuation",
        aliases=("SMALLCAP_VALUE_SCORE",),
        description="Mean of PB and PE percentile ranks within smallcap value universe",
    ),
    _spec(
        "smallcap_value_selected",
        _smallcap_value_selected,
        {
            "close": "daily.close",
            "market_cap": "valuation.market_cap",
            "pb_ratio": "valuation.pb_ratio",
            "pe_ratio": "valuation.pe_ratio",
        },
        1,
        "valuation",
        aliases=("SMALLCAP_VALUE_SELECTED",),
        description="Top-15 lowest smallcap_value_score stocks indicator (1/0)",
    ),
    _spec(
        "smallcap_value_universe",
        _smallcap_value_universe,
        {
            "close": "daily.close",
            "market_cap": "valuation.market_cap",
            "pb_ratio": "valuation.pb_ratio",
            "pe_ratio": "valuation.pe_ratio",
        },
        1,
        "valuation",
        aliases=("SMALLCAP_VALUE_UNIVERSE",),
        description="Smallcap value universe mask: cap in [15,60], PB in (0,1.5), PE in (0,20)",
    ),
    # --- style_quality.py (10) ---
    _spec(
        "AQI",
        _aqi,
        {"current_assets": "fundamental.current_assets", "total_assets": "fundamental.total_assets"},
        252,
        "quality",
        aliases=("AQI", "资产质量指数"),
        description="Beneish Asset Quality Index: (1 - CA/TA)_{t-252} / (1 - CA/TA)_t",
    ),
    _spec(
        "DELTA_CATURN",
        lambda revenue, current_assets: _binary_yoy_gt0(_safe_div(revenue, current_assets)),
        {"revenue": "fundamental.revenue", "current_assets": "fundamental.current_assets"},
        252,
        "quality",
        aliases=("DELTA_CATURN", "流动资产周转率变化_FScore"),
        description="F-Score binary indicator for YoY increase in current asset turnover",
    ),
    _spec(
        "DEPI",
        _depi,
        {
            "depreciation": "fundamental.depreciation",
            "total_assets": "fundamental.total_assets",
            "current_assets": "fundamental.current_assets",
        },
        252,
        "quality",
        aliases=("DEPI", "折旧指数"),
        description="Beneish Depreciation Index: dep_ratio_{t-252} / dep_ratio_t",
    ),
    _spec(
        "DLTA_LIQUID",
        lambda current_assets, current_liabilities: _binary_yoy_gt0(_safe_div(current_assets, current_liabilities)),
        {"current_assets": "fundamental.current_assets", "current_liabilities": "fundamental.current_liabilities"},
        252,
        "quality",
        aliases=("DLTA_LIQUID", "流动性变化_FScore"),
        description="F-Score binary indicator for YoY increase in current ratio",
    ),
    _spec(
        "EQ_OFFSER",
        lambda total_shares: _binary_yoy_le0(total_shares),
        {"total_shares": "fundamental.total_shares"},
        252,
        "quality",
        aliases=("EQ_OFFSER", "股权融资变化_FScore"),
        description="F-Score binary indicator for no YoY equity dilution (delta shares <= 0)",
    ),
    _spec(
        "degm_ttm_8y",
        _degm_ttm_8y,
        {"revenue": "fundamental.revenue", "operating_cost": "fundamental.operating_cost"},
        252,
        "quality",
        aliases=("degm_ttm_8y", "长期毛利率增长(TTM)"),
        description="8-period compound growth rate of TTM gross profit margin",
    ),
    _spec(
        "long_term_debt_ratio",
        lambda long_term_debt, total_assets: _safe_div(long_term_debt, total_assets),
        {"long_term_debt": "fundamental.long_term_debt", "total_assets": "fundamental.total_assets"},
        1,
        "quality",
        aliases=("long_term_debt_to_asset_ratio",),
        description="Long-term debt divided by total assets",
    ),
    _spec(
        "long_term_debt_to_asset_ratio",
        lambda non_current_liabilities, total_assets: _safe_div(non_current_liabilities, total_assets),
        {"non_current_liabilities": "fundamental.non_current_liabilities", "total_assets": "fundamental.total_assets"},
        1,
        "quality",
        aliases=("long_term_debt_to_asset_ratio",),
        description="Non-current liabilities divided by total assets",
    ),
    _spec(
        "net_non_operating_income_to_total_profit",
        lambda non_operating_income, non_operating_expense, total_profit: _safe_div(
            non_operating_income.fillna(0.0) - non_operating_expense.fillna(0.0), total_profit
        ),
        {
            "non_operating_income": "fundamental.non_operating_income",
            "non_operating_expense": "fundamental.non_operating_expense",
            "total_profit": "fundamental.total_profit",
        },
        1,
        "quality",
        aliases=("net_non_operating_income_to_total_profit",),
        description="(Non-operating income - non-operating expense) / total profit",
    ),
    _spec(
        "quality_roic_ttm",
        lambda net_profit_parent, total_equity, total_liabilities, accounts_payable: _safe_div(
            net_profit_parent, _avg_4q(total_equity + total_liabilities - accounts_payable.fillna(0.0))
        ),
        {
            "net_profit_parent": "fundamental.net_profit_parent",
            "total_equity": "fundamental.total_equity",
            "total_liabilities": "fundamental.total_liabilities",
            "accounts_payable": "fundamental.accounts_payable",
        },
        189,
        "quality",
        aliases=("quality_roic_ttm", "投资资本回报率TTM"),
        description="Parent net profit TTM divided by 4-quarter average invested capital",
    ),
    # --- style_value.py (1) ---
    _spec(
        "ebit_to_ev",
        lambda operating_profit, market_cap, long_term_debt, short_term_loan, bonds_payable, cash_equivalents: _safe_div(
            operating_profit,
            market_cap
            + long_term_debt.fillna(0.0)
            + short_term_loan.fillna(0.0)
            + bonds_payable.fillna(0.0)
            - cash_equivalents.fillna(0.0),
        ),
        {
            "operating_profit": "fundamental.operating_profit",
            "market_cap": "valuation.market_cap",
            "long_term_debt": "fundamental.long_term_debt",
            "short_term_loan": "fundamental.short_term_loan",
            "bonds_payable": "fundamental.bonds_payable",
            "cash_equivalents": "fundamental.cash_equivalents",
        },
        1,
        "valuation",
        aliases=("ebit_ev", "企业倍数", "EBIT/EV"),
        description="Loughran-Wellman enterprise multiple: EBIT / (market_cap + net_debt)",
    ),
)


_DUPLICATE_ALIAS_FUNDAMENTAL_NAMES = frozenset(['f_score', 'sales_growth', 'tata', 'fina_exp_ratio', 'moneycap_assets', 'grossprofit', 'asset_turnover', 'bps', 'long_term_debt_to_asset_ratio'])
_FUNDAMENTAL_COMMERCIAL_BATCH3_FACTORS = tuple(
    spec
    for spec in _FUNDAMENTAL_COMMERCIAL_BATCH3_FACTORS
    if spec.name not in _DUPLICATE_ALIAS_FUNDAMENTAL_NAMES
)

__all__ = ["_FUNDAMENTAL_COMMERCIAL_BATCH3_FACTORS"]
