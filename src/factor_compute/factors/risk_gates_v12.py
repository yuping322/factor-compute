"""Stage-1 GATE_ONLY A-share risk-exclusion factors (Wave 1: 9 READY_IN_FC specs).

All computations are strictly causal pure-NumPy panel functions (zero .rolling/.ewm).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from factor_compute.factors._panel_ops import rolling_max_2d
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
    return rolling_max_2d(a, window=window, min_periods=min_periods)


def _is_financial_mask(industry: pd.DataFrame) -> np.ndarray:
    vals = industry.to_numpy(dtype=object, copy=False)
    flat = vals.ravel()
    uniques, inv = np.unique(
        [str(v).strip() if v is not None else "" for v in flat],
        return_inverse=True,
    ) if flat.size <= 200_000 else (None, None)
    if uniques is not None:
        hit = np.isin(uniques, list(_FINANCIAL_SW_L1))
        return hit[inv].reshape(vals.shape)
    # Fast vectorized path for large 10Y panels: factorize unique values via pandas
    s = pd.Series(flat)
    codes, cats = pd.factorize(s, sort=False)
    hit = np.array([isinstance(c, str) and c.strip() in _FINANCIAL_SW_L1 for c in cats], dtype=bool)
    mask = np.zeros(flat.size, dtype=bool)
    valid = codes >= 0
    mask[valid] = hit[codes[valid]]
    return mask.reshape(vals.shape)


def _annualize_ytd_interest_income(inc: np.ndarray) -> np.ndarray:
    """Causally annualize YTD cumulative interest_income without lookahead.

    Detects fiscal-year resets (Q1 < 0.65 * prior FY when prior > 0) and tracks
    elapsed reporting-period steps within the fiscal year:
      - step 1 (Q1): * 4.0
      - step 2 (H1/Q2): * 2.0
      - step 3 (Q3): * 4.0 / 3.0
      - step 4 (FY/Q4): * 1.0
    Before any FY->Q1 reset is observed (e.g., already-annualized/TTM or flat
    inputs), the scaling factor stays 1.0 so non-YTD panels are not distorted.
    """
    t, n = inc.shape
    out = np.full((t, n), np.nan, dtype=np.float64)
    if t == 0 or n == 0:
        return out
    prev = np.full(n, np.nan, dtype=np.float64)
    # 0 = unknown/non-YTD mode (factor 1.0), 1..4 = detected YTD quarter count
    q_count = np.zeros(n, dtype=np.int8)
    for row_idx in range(t):
        cur = inc[row_idx]
        fin = np.isfinite(cur)
        has_prev = np.isfinite(prev)
        first = fin & (~has_prev)
        both = fin & has_prev

        changed = np.zeros(n, dtype=bool)
        if np.any(both):
            tol = 1e-6 * np.maximum(1.0, np.abs(prev))
            changed[both] = np.abs(cur - prev)[both] > tol[both]

        if np.any(changed):
            is_reset = changed & (prev > 0.0) & (cur >= 0.0) & (cur < 0.65 * prev)
            is_step = changed & (~is_reset) & (q_count > 0)
            q_count[is_reset] = 1
            q_count[is_step] = np.minimum(q_count[is_step] + 1, 4)

        update_prev = first | changed
        if np.any(update_prev):
            prev[update_prev] = cur[update_prev]

        factor = np.ones(n, dtype=np.float64)
        factor[q_count == 1] = 4.0
        factor[q_count == 2] = 2.0
        factor[q_count == 3] = 4.0 / 3.0
        out[row_idx] = np.where(fin, cur * factor, np.nan)
    return out


def _detect_ocf_ni_divergence_2q(
    ocf: np.ndarray, ni: np.ndarray, fin_mask: np.ndarray
) -> np.ndarray:
    """Detect 2 consecutive quarters of NI > 0 & OCF < 0 across reporting periods.

    For sparse step-function PIT panels (where consecutive value updates are
    >= 15 trading days apart), computes single-quarter increments (resetting on
    FY->Q1 drops where |cur| < 0.65 * |prev| for both series) so YTD
    cumulative figures cannot distort consecutive-quarter divergence checks.
    For dense panels (values changing frequently, e.g. TTM or daily series),
    falls back to comparing the current row against a 63-trading-day lag.
    """
    t, n = ocf.shape
    out = np.full((t, n), np.nan, dtype=np.float64)
    if t == 0 or n == 0:
        return out

    # Detect whether the panel behaves as a sparse reporting-period step panel.
    valid_both = np.isfinite(ocf) & np.isfinite(ni)
    change_count = np.zeros(n, dtype=np.int64)
    if t > 1:
        tol_o = 1e-6 * np.maximum(1.0, np.abs(ocf[:-1]))
        tol_n = 1e-6 * np.maximum(1.0, np.abs(ni[:-1]))
        step_pair = valid_both[1:] & valid_both[:-1]
        changed_any = step_pair & (
            (np.abs(ocf[1:] - ocf[:-1]) > tol_o) | (np.abs(ni[1:] - ni[:-1]) > tol_n)
        )
        change_count = np.sum(changed_any, axis=0)
    # Real quarterly reporting changes at most ~4-5 times per 252 trading days.
    max_sparse_changes = max(6, int(np.ceil(t / 20.0)) + 2)
    is_sparse = change_count <= max_sparse_changes

    if np.any(~is_sparse):
        ocf_prev_lag = _shift_2d(ocf, 63)
        ni_prev_lag = _shift_2d(ni, 63)
        valid_dense = (
            valid_both & np.isfinite(ocf_prev_lag) & np.isfinite(ni_prev_lag)
        )
        div_dense = (
            (ni > 0.0)
            & (ocf < 0.0)
            & (ni_prev_lag > 0.0)
            & (ocf_prev_lag < 0.0)
            & (~fin_mask)
        )
        dense_cols = ~is_sparse
        vd = valid_dense[:, dense_cols]
        out[:, dense_cols] = np.where(vd, np.where(div_dense[:, dense_cols], 1.0, 0.0), np.nan)
        fm_dense = fin_mask[:, dense_cols] & np.isfinite(ni[:, dense_cols])
        out[:, dense_cols] = np.where(fm_dense, 0.0, out[:, dense_cols])

    sparse_indices = np.flatnonzero(is_sparse)
    if sparse_indices.size > 0:
        for col in sparse_indices:
            prev_o = np.nan
            prev_n = np.nan
            prev_div = np.nan  # NaN until first quarter evaluated
            cur_div = np.nan
            has_two_periods = False
            periods_seen = 0
            last_change_t = -1000
            for row_idx in range(t):
                if fin_mask[row_idx, col] and np.isfinite(ni[row_idx, col]):
                    out[row_idx, col] = 0.0
                    continue
                co = ocf[row_idx, col]
                cn = ni[row_idx, col]
                if not (np.isfinite(co) and np.isfinite(cn)):
                    continue
                if not (np.isfinite(prev_o) and np.isfinite(prev_n)):
                    prev_o = co
                    prev_n = cn
                    cur_div = 1.0 if (cn > 0.0 and co < 0.0) else 0.0
                    periods_seen = 1
                    last_change_t = row_idx
                    continue
                tol_o = 1e-6 * max(1.0, abs(prev_o))
                tol_n = 1e-6 * max(1.0, abs(prev_n))
                changed = (abs(co - prev_o) > tol_o) or (abs(cn - prev_n) > tol_n)
                if changed and (row_idx - last_change_t) >= 15:
                    # Detect FY->Q1 YTD reset when both series drop substantially
                    # (or sign-neutral magnitude contraction after prior report).
                    is_reset = (
                        abs(prev_n) > 0.0
                        and abs(cn) < 0.65 * abs(prev_n)
                        and abs(prev_o) > 0.0
                        and abs(co) < 0.65 * abs(prev_o)
                    )
                    if is_reset:
                        q_o = co
                        q_n = cn
                    else:
                        q_o = co - prev_o
                        q_n = cn - prev_n
                    prev_div = cur_div
                    cur_div = 1.0 if (q_n > 0.0 and q_o < 0.0) else 0.0
                    prev_o = co
                    prev_n = cn
                    periods_seen += 1
                    has_two_periods = periods_seen >= 2
                    last_change_t = row_idx
                if has_two_periods:
                    out[row_idx, col] = 1.0 if (cur_div == 1.0 and prev_div == 1.0) else 0.0
    return out


def _gate_insider_net_sell_20d(
    sell_shares: pd.DataFrame,
    buy_shares: pd.DataFrame,
    close: pd.DataFrame,
    circ_mcap: pd.DataFrame,
) -> pd.DataFrame:
    """20d insider net sell RMB value divided by circulating market cap (T+1 lagged).

    Unit contract: `event.insider_sell_amount` and `event.insider_buy_amount`
    hold share counts (`change_shares` in `parquet_tushare_provider`), NOT RMB
    value. Multiplying `(sell_shares - buy_shares) * close` converts net sold
    shares to RMB before dividing by `valuation.circulating_market_cap` (RMB).
    """
    s = np.nan_to_num(_arr(sell_shares.reindex_like(close)), nan=0.0)
    b = np.nan_to_num(_arr(buy_shares.reindex_like(close)), nan=0.0)
    c = _arr(close)
    m = _arr(circ_mcap.reindex_like(close))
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
    p = _shift_2d(_arr(pledge_ratio.reindex_like(close)), 1)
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
    eq = _arr(equity_parent.reindex_like(goodwill))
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
    """Binary double-high cash & interest-bearing debt flag (exempting financials).

    Threshold: cash >= 25% total assets, interest-bearing debt >= 25% total
    assets, and annualized interest_income / cash < 1.5%. Because
    `pit.interest_income` is YTD cumulative in A-share financial statements,
    values are causally annualized after detected FY->Q1 resets to prevent
    false triggers in Q1/Q2.
    """
    c = _arr(cash)
    ibd = (
        np.nan_to_num(_arr(st_loan.reindex_like(cash)), nan=0.0)
        + np.nan_to_num(_arr(lt_debt.reindex_like(cash)), nan=0.0)
        + np.nan_to_num(_arr(bonds_payable.reindex_like(cash)), nan=0.0)
    )
    ta = _arr(total_assets.reindex_like(cash))
    inc_raw = _arr(interest_income.reindex_like(cash))
    inc_ann = _annualize_ytd_interest_income(inc_raw)
    fin_mask = _is_financial_mask(industry.reindex_like(cash))
    valid = (
        np.isfinite(c)
        & np.isfinite(ta)
        & (ta > 0.0)
        & np.isfinite(inc_ann)
        & (c > 0.0)
    )
    out = np.full_like(c, np.nan, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        flag = (
            (c >= 0.25 * ta)
            & (ibd >= 0.25 * ta)
            & ((inc_ann / c) < 0.015)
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
    ar = _arr(accounts_receivable.reindex_like(operating_revenue))
    inv = _arr(inventory.reindex_like(operating_revenue))
    rev = _arr(operating_revenue)
    ar_lag = _shift_2d(ar, 252)
    inv_lag = _shift_2d(inv, 252)
    rev_lag = _shift_2d(rev, 252)
    fin_mask = _is_financial_mask(industry.reindex_like(operating_revenue))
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
    """Binary flag (1.0) for 2 consecutive quarters of NI > 0 and OCF < 0 (financials exempt)."""
    ocf = _arr(operating_cf.reindex_like(net_profit))
    ni = _arr(net_profit)
    fin_mask = _is_financial_mask(industry.reindex_like(net_profit))
    out = _detect_ocf_ni_divergence_2q(ocf, ni, fin_mask)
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
