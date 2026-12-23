"""True-PIT fundamental depth factors (Batch 5: 4 READY_IN_FC specs).

All computations are strictly causal pure-NumPy panel functions (zero .rolling/.ewm).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from factor_compute.factors._panel_ops import cross_sectional_rank_pct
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


def _fund_fcf_to_ev_pit(
    ocf_ttm: pd.DataFrame,
    investing_cf: pd.DataFrame,
    market_cap: pd.DataFrame,
    net_debt: pd.DataFrame,
) -> pd.DataFrame:
    """PIT Free Cash Flow to Enterprise Value yield: (ocf - capex_proxy) / EV."""
    ocf = _arr(ocf_ttm)
    inv_cf = np.nan_to_num(_arr(investing_cf), nan=0.0)
    capex_proxy = np.maximum(-inv_cf, 0.0)
    mv = _arr(market_cap)
    nd = np.nan_to_num(_arr(net_debt), nan=0.0)
    ev = mv + nd
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(
            np.isfinite(ocf) & np.isfinite(ev) & (ev > 1e6),
            np.clip((ocf - capex_proxy) / ev, -1.0, 1.0),
            np.nan,
        )
    return _wrap(out, market_cap)


def _fund_capex_to_dep_inflection_pit(
    investing_cf: pd.DataFrame,
    dep_amort: pd.DataFrame,
    rev_yoy: pd.DataFrame,
) -> pd.DataFrame:
    """Capex-to-Depreciation harvest inflection interacted with positive revenue growth."""
    capex = np.maximum(-_arr(investing_cf), 0.0)
    dep = _arr(dep_amort)
    ry = _arr(rev_yoy)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(
            np.isfinite(capex) & np.isfinite(dep) & (dep > 1e5),
            np.clip(capex / dep, 0.0, 20.0),
            np.nan,
        )
    d_ratio = ratio - _shift_2d(ratio, 252)
    # Negative change in Capex/Dep = transitioning from heavy spend to harvest phase
    r_harv = cross_sectional_rank_pct(_wrap(-d_ratio, dep_amort)).to_numpy(dtype=np.float64)
    r_rev = cross_sectional_rank_pct(_wrap(ry, rev_yoy)).to_numpy(dtype=np.float64)
    out = np.where(np.isfinite(r_harv) & np.isfinite(r_rev), 0.60 * r_harv + 0.40 * r_rev, r_harv)
    return _wrap(out, dep_amort)


def _fund_contract_liab_to_rev_chg_pit(
    contract_liabilities: pd.DataFrame,
    operating_revenue: pd.DataFrame,
) -> pd.DataFrame:
    """YoY change in contract liabilities (prepayments / order backlog) to operating revenue."""
    cl = _arr(contract_liabilities)
    rev = _arr(operating_revenue)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(
            np.isfinite(cl) & np.isfinite(rev) & (rev > 1e6) & (cl >= 0.0),
            np.clip(cl / rev, 0.0, 5.0),
            np.nan,
        )
    chg = ratio - _shift_2d(ratio, 252)
    return _wrap(np.clip(chg, -2.0, 2.0), operating_revenue)


def _fund_cash_sales_quality_pit(
    cash_from_sales_ttm: pd.DataFrame,
    operating_revenue_ttm: pd.DataFrame,
) -> pd.DataFrame:
    """Cash received from selling goods/services TTM divided by operating revenue TTM."""
    cs = _arr(cash_from_sales_ttm)
    rev = _arr(operating_revenue_ttm)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(
            np.isfinite(cs) & np.isfinite(rev) & (rev > 1e6),
            np.clip(cs / rev, 0.0, 3.0),
            np.nan,
        )
    return _wrap(ratio, operating_revenue_ttm)


_FUNDAMENTAL_DEPTH_BATCH5_FACTORS: tuple[FactorSpec, ...] = (
    FactorSpec(
        name="fund_fcf_to_ev_pit",
        compute=_fund_fcf_to_ev_pit,
        inputs={
            "ocf_ttm": "fundamental.net_operate_cash_flow_ttm",
            "investing_cf": "pit.investing_cf",
            "market_cap": "valuation.market_cap",
            "net_debt": "fundamental.net_debt",
        },
        lookback=0,
        category="quality",
        description="MAIN_POOL/CONDITIONAL_REGIME: True-PIT Free Cash Flow to Enterprise Value yield.",
    ),
    FactorSpec(
        name="fund_capex_to_dep_inflection_pit",
        compute=_fund_capex_to_dep_inflection_pit,
        inputs={
            "investing_cf": "pit.investing_cf",
            "dep_amort": "pit.depreciation_amortization",
            "rev_yoy": "pit.operating_revenue_yoy",
        },
        lookback=252,
        category="quality",
        description="MAIN_POOL: Capex-to-Depreciation harvest cycle inflection paired with revenue growth.",
    ),
    FactorSpec(
        name="fund_contract_liab_to_rev_chg_pit",
        compute=_fund_contract_liab_to_rev_chg_pit,
        inputs={
            "contract_liabilities": "pit.contract_liabilities",
            "operating_revenue": "pit.operating_revenue",
        },
        lookback=252,
        category="growth",
        description="MAIN_POOL: YoY change in contract liabilities (order backlog) / operating revenue.",
    ),
    FactorSpec(
        name="fund_cash_sales_quality_pit",
        compute=_fund_cash_sales_quality_pit,
        inputs={
            "cash_from_sales_ttm": "fundamental.goods_sale_and_service_render_cash_ttm",
            "operating_revenue_ttm": "fundamental.operating_revenue_ttm",
        },
        lookback=0,
        category="quality",
        description="MAIN_POOL/GATE_ONLY: TTM cash received from sales / TTM operating revenue.",
    ),
)

__all__ = ["_FUNDAMENTAL_DEPTH_BATCH5_FACTORS"]
