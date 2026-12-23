"""Stage-1 GATE_ONLY A-share risk-exclusion factors (Wave 1: 9 READY_IN_FC specs).

All computations are strictly causal pure-NumPy panel functions (zero .rolling/.ewm).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from factor_compute.model import FactorSpec

_FINANCIAL_SW_L1: frozenset[str] = frozenset(
    {"银行", "非银金融", "Bank", "Non-Bank Financial", "801780", "801790"}
)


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


def _rolling_max_2d(a: np.ndarray, window: int, min_periods: int = 20) -> np.ndarray:
    t, n = a.shape
    out = np.full((t, n), np.nan, dtype=np.float64)
    if t == 0 or window <= 0:
        return out
    for i in range(min(window - 1, t)):
        sl = a[: i + 1]
        cnt = np.sum(np.isfinite(sl), axis=0)
        ok = cnt >= min_periods
        if np.any(ok):
            out[i, ok] = np.nanmax(sl[:, ok], axis=0)
    if t >= window:
        win = sliding_window_view(a, window_shape=window, axis=0)  # (t-w+1, n, w)
        cnt = np.sum(np.isfinite(win), axis=2)
        ok = cnt >= min_periods
        filled = np.where(np.isfinite(win), win, -np.inf)
        mx = np.max(filled, axis=2)
        out[window - 1 :] = np.where(ok, mx, np.nan)
    return out


def _is_financial_mask(industry: pd.DataFrame) -> np.ndarray:
    vals = industry.to_numpy(dtype=object, copy=False)
    mask = np.zeros(vals.shape, dtype=bool)
    for r in range(vals.shape[0]):
        for c in range(vals.shape[1]):
            v = vals[r, c]
            if v is not None and str(v).strip() in _FINANCIAL_SW_L1:
                mask[r, c] = True
    return mask


def _gate_insider_net_sell_20d(
    sell_shares: pd.DataFrame,
    buy_shares: pd.DataFrame,
    close: pd.DataFrame,
    circ_mcap: pd.DataFrame,
) -> pd.DataFrame:
    """20d insider net sell RMB value divided by circulating market cap (T+1 lagged)."""
    s = np.nan_to_num(_arr(sell_shares), nan=0.0)
    b = np.nan_to_num(_arr(buy_shares), nan=0.0)
    c = _arr(close)
    m = _arr(circ_mcap)
    net_rmb = _shift_2d((s - b) * c, 1)
    sum_20 = _rolling_sum_2d(net_rmb, 20, min_periods=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where((m > 0.0) & np.isfinite(m), sum_20 / m, np.nan)
    return _wrap(ratio, close)


def _gate_pledge_ratio_high(pledge_ratio: pd.DataFrame) -> pd.DataFrame:
    """Normalized equity pledge ratio in [0, 1] (T+1 lagged, NaN preserved fail-open)."""
    p = _shift_2d(_arr(pledge_ratio), 1)
    # Normalize percentage-scale inputs (> 1.0) into [0, 1]
    with np.errstate(invalid="ignore"):
        scaled = np.where(p > 1.0, p / 100.0, p)
        scaled = np.where(np.isfinite(scaled), np.clip(scaled, 0.0, 1.0), np.nan)
    return _wrap(scaled, pledge_ratio)


def _gate_pledge_margin_call_risk(
    pledge_ratio: pd.DataFrame, close: pd.DataFrame
) -> pd.DataFrame:
    """Pledge ratio weighted by 120d drawdown proxy for forced-liquidation risk."""
    p = _shift_2d(_arr(pledge_ratio), 1)
    with np.errstate(invalid="ignore"):
        p = np.where(p > 1.0, p / 100.0, p)
        p = np.where(np.isfinite(p), np.clip(p, 0.0, 1.0), np.nan)
    c = _arr(close)
    mx = _rolling_max_2d(c, 120, min_periods=20)
    with np.errstate(divide="ignore", invalid="ignore"):
        dd = np.where((mx > 0.0) & np.isfinite(c), np.clip((mx - c) / mx, 0.0, 1.0), np.nan)
        risk = p * dd
    return _wrap(risk, close)


def _gate_goodwill_to_equity(
    goodwill: pd.DataFrame, equity_parent: pd.DataFrame
) -> pd.DataFrame:
    """Goodwill / parent equity; sentinel 99.0 when equity_parent <= 0 and goodwill > 0."""
    gw = _arr(goodwill)
    eq = _arr(equity_parent)
    out = np.full_like(gw, np.nan, dtype=np.float64)
    finite = np.isfinite(gw) & np.isfinite(eq)
    pos_eq = finite & (eq > 0.0)
    neg_eq_gw = finite & (eq <= 0.0) & (gw > 0.0)
    neg_eq_zero = finite & (eq <= 0.0) & (gw <= 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        out[pos_eq] = gw[pos_eq] / eq[pos_eq]
    out[neg_eq_gw] = 99.0
    out[neg_eq_zero] = 0.0
    return _wrap(out, goodwill)


def _gate_double_high_cash_debt(
    cash: pd.DataFrame,
    st_loan: pd.DataFrame,
    lt_debt: pd.DataFrame,
    bonds_payable: pd.DataFrame,
    total_assets: pd.DataFrame,
    interest_income: pd.DataFrame,
    industry: pd.DataFrame,
) -> pd.DataFrame:
    """Binary double-high cash & interest-bearing debt flag (exempting financials)."""
    c = _arr(cash)
    ibd = (
        np.nan_to_num(_arr(st_loan), nan=0.0)
        + np.nan_to_num(_arr(lt_debt), nan=0.0)
        + np.nan_to_num(_arr(bonds_payable), nan=0.0)
    )
    ta = _arr(total_assets)
    inc = _arr(interest_income)
    fin_mask = _is_financial_mask(industry)
    valid = np.isfinite(c) & np.isfinite(ta) & (ta > 0.0) & np.isfinite(inc) & (c > 0.0)
    out = np.full_like(c, np.nan, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        flag = (
            (c >= 0.25 * ta)
            & (ibd >= 0.25 * ta)
            & ((inc / c) < 0.015)
            & (~fin_mask)
        )
    out[valid] = np.where(flag[valid], 1.0, 0.0)
    out[fin_mask & np.isfinite(ta)] = 0.0
    return _wrap(out, cash)


def _gate_audit_opinion_nonstandard(audit_opinion: pd.DataFrame) -> pd.DataFrame:
    """Binary flag (1.0) strictly for explicit non-standard audit opinions (< 1.0)."""
    op = _arr(audit_opinion)
    out = np.full_like(op, np.nan, dtype=np.float64)
    finite = np.isfinite(op)
    # Standard unqualified opinion encodes to 1.0; emphasis/qualified/adverse/disclaimer < 1.0
    out[finite] = np.where(op[finite] < 0.999, 1.0, 0.0)
    return _wrap(out, audit_opinion)


def _gate_ar_inv_surge_anomaly(
    accounts_receivable: pd.DataFrame,
    inventory: pd.DataFrame,
    operating_revenue: pd.DataFrame,
    industry: pd.DataFrame,
) -> pd.DataFrame:
    """Continuous YoY excess growth of AR or Inventory over Revenue (exempts financials)."""
    ar = _arr(accounts_receivable)
    inv = _arr(inventory)
    rev = _arr(operating_revenue)
    ar_lag = _shift_2d(ar, 252)
    inv_lag = _shift_2d(inv, 252)
    rev_lag = _shift_2d(rev, 252)
    fin_mask = _is_financial_mask(industry)
    with np.errstate(divide="ignore", invalid="ignore"):
        rev_yoy = np.where(
            np.isfinite(rev) & np.isfinite(rev_lag) & (rev_lag > 1e7),
            (rev - rev_lag) / rev_lag,
            np.nan,
        )
        ar_yoy = np.where(
            np.isfinite(ar) & np.isfinite(ar_lag) & (ar_lag > 1e6),
            (ar - ar_lag) / ar_lag,
            np.nan,
        )
        inv_yoy = np.where(
            np.isfinite(inv) & np.isfinite(inv_lag) & (inv_lag > 1e6),
            (inv - inv_lag) / inv_lag,
            np.nan,
        )
        ex_ar = ar_yoy - rev_yoy
        ex_inv = inv_yoy - rev_yoy
        # Elementwise nan-aware max
        both_nan = np.isnan(ex_ar) & np.isnan(ex_inv)
        mx = np.fmax(ex_ar, ex_inv)
        out = np.where(both_nan | fin_mask, np.nan, np.clip(mx, -5.0, 5.0))
    return _wrap(out, operating_revenue)


def _gate_ocf_ni_divergence_2q(
    operating_cf: pd.DataFrame,
    net_profit: pd.DataFrame,
    industry: pd.DataFrame,
) -> pd.DataFrame:
    """Binary flag (1.0) for 2 consecutive quarters (~63d apart) of NI > 0 and OCF < 0."""
    ocf = _arr(operating_cf)
    ni = _arr(net_profit)
    ocf_prev = _shift_2d(ocf, 63)
    ni_prev = _shift_2d(ni, 63)
    fin_mask = _is_financial_mask(industry)
    valid = (
        np.isfinite(ocf)
        & np.isfinite(ni)
        & np.isfinite(ocf_prev)
        & np.isfinite(ni_prev)
    )
    out = np.full_like(ocf, np.nan, dtype=np.float64)
    div = (ni > 0.0) & (ocf < 0.0) & (ni_prev > 0.0) & (ocf_prev < 0.0) & (~fin_mask)
    out[valid] = np.where(div[valid], 1.0, 0.0)
    out[fin_mask & np.isfinite(ni)] = 0.0
    return _wrap(out, net_profit)


def _gate_deducted_loss_streak_2y(net_profit_cut: pd.DataFrame) -> pd.DataFrame:
    """Binary flag (1.0) for 2 consecutive annual/TTM periods (~252d apart) with deducted net profit < 0."""
    np_cut = _arr(net_profit_cut)
    np_cut_prev = _shift_2d(np_cut, 252)
    valid = np.isfinite(np_cut) & np.isfinite(np_cut_prev)
    out = np.full_like(np_cut, np.nan, dtype=np.float64)
    out[valid] = np.where((np_cut[valid] < 0.0) & (np_cut_prev[valid] < 0.0), 1.0, 0.0)
    return _wrap(out, net_profit_cut)


_RISK_GATES_V12_FACTORS: tuple[FactorSpec, ...] = (
    FactorSpec(
        name="gate_insider_net_sell_20d",
        compute=_gate_insider_net_sell_20d,
        inputs={
            "sell_shares": "event.insider_sell_amount",
            "buy_shares": "event.insider_buy_amount",
            "close": "daily.close",
            "circ_mcap": "valuation.circulating_market_cap",
        },
        lookback=21,
        category="risk_gate",
        description="Stage-1 GATE_ONLY: 20d T+1 insider net sell RMB / circulating market cap.",
    ),
    FactorSpec(
        name="gate_pledge_ratio_high",
        compute=_gate_pledge_ratio_high,
        inputs={"pledge_ratio": "event.pledge_ratio"},
        lookback=1,
        category="risk_gate",
        description="Stage-1 GATE_ONLY: T+1 normalized equity pledge ratio in [0, 1] (NaN fail-open).",
    ),
    FactorSpec(
        name="gate_pledge_margin_call_risk",
        compute=_gate_pledge_margin_call_risk,
        inputs={"pledge_ratio": "event.pledge_ratio", "close": "daily.close"},
        lookback=120,
        category="risk_gate",
        description="Stage-1 GATE_ONLY: Equity pledge ratio weighted by 120d price drawdown proxy.",
    ),
    FactorSpec(
        name="gate_goodwill_to_equity",
        compute=_gate_goodwill_to_equity,
        inputs={"goodwill": "pit.goodwill", "equity_parent": "pit.equity_parent"},
        lookback=0,
        category="risk_gate",
        description="Stage-1 GATE_ONLY: Goodwill / parent equity with sentinel 99.0 for insolvent goodwill.",
    ),
    FactorSpec(
        name="gate_double_high_cash_debt",
        compute=_gate_double_high_cash_debt,
        inputs={
            "cash": "pit.cash_equivalents",
            "st_loan": "pit.short_term_loan",
            "lt_debt": "pit.long_term_debt",
            "bonds_payable": "pit.bonds_payable",
            "total_assets": "pit.total_assets",
            "interest_income": "pit.interest_income",
            "industry": "industry.sw_l1",
        },
        lookback=0,
        category="risk_gate",
        description="Stage-1 GATE_ONLY: Binary double-high cash & interest-bearing debt anomaly (financials exempt).",
    ),
    FactorSpec(
        name="gate_audit_opinion_nonstandard",
        compute=_gate_audit_opinion_nonstandard,
        inputs={"audit_opinion": "event.audit_opinion_type"},
        lookback=0,
        category="risk_gate",
        description="Stage-1 GATE_ONLY: Binary flag for explicit non-standard audit opinion (< 1.0).",
    ),
    FactorSpec(
        name="gate_ar_inv_surge_anomaly",
        compute=_gate_ar_inv_surge_anomaly,
        inputs={
            "accounts_receivable": "pit.accounts_receivable",
            "inventory": "pit.inventory",
            "operating_revenue": "pit.operating_revenue",
            "industry": "industry.sw_l1",
        },
        lookback=252,
        category="risk_gate",
        description="Stage-1 GATE_ONLY: Continuous YoY AR/Inventory surge over Revenue (financials exempt).",
    ),
    FactorSpec(
        name="gate_ocf_ni_divergence_2q",
        compute=_gate_ocf_ni_divergence_2q,
        inputs={
            "operating_cf": "pit.operating_cf",
            "net_profit": "pit.net_profit",
            "industry": "industry.sw_l1",
        },
        lookback=63,
        category="risk_gate",
        description="Stage-1 GATE_ONLY: Binary 2-quarter consecutive NI > 0 & OCF < 0 divergence (financials exempt).",
    ),
    FactorSpec(
        name="gate_deducted_loss_streak_2y",
        compute=_gate_deducted_loss_streak_2y,
        inputs={"net_profit_cut": "pit.net_profit_cut"},
        lookback=252,
        category="risk_gate",
        description="Stage-1 GATE_ONLY: Binary 2-year consecutive negative deducted net profit.",
    ),
)

__all__ = ["_RISK_GATES_V12_FACTORS"]
