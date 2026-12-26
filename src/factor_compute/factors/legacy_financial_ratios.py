"""Financial ratio factor family (batch 4 of the provider-stub reduction).

Formulas below are transcribed from
``analysis_v2/factors/commercial/financial_ratios.py``,
``.../financial_ratios_extra.py`` and ``.../distress_valuation.py``: each is
a direct ratio (or, for ``cape_ratio``, a multi-year average) of raw PIT
financial-statement fields, matching this repository's existing
``fundamental.<field>`` convention (see ``_FINANCIAL_PROFITABILITY_COMPAT_
FACTORS`` in ``definitions.py`` for the established ``ebit``/
``gross_income_ratio``-style precedent this batch follows).

Two cadences of ``fundamental.*`` panel coexist in this project (see
``_FINANCIAL_FACTORS`` in ``definitions.py``: ``fundamental.earnings`` vs.
``fundamental.earnings_quarterly``): a same-day PIT-filled panel for
elementwise ratio combination, and a genuine one-row-per-quarter panel for
``quant_core.factors.year_over_year``'s 4-row lag to actually mean "four
quarters ago" rather than "four calendar rows ago". This batch's YoY growth
factors (``operating_profit_growth_rate``/``sales_growth``/
``total_asset_growth_rate``/``inc_net_profit_yoy``/``inc_op_profit_yoy``)
use the ``_quarterly`` suffix accordingly.

This batch deliberately excludes the ROE/ROA family that averages
period-start and period-end balance-sheet fields
(``roa``/``roe``/``roic``/``rnoa`` and their ``_ttm``/``_q``/``_pct``
variants), the multi-year rolling variants (``DEGM_8y``/``roa_ttm_8y``/
``roe_ttm_8y``/``margin_stability``), and the multi-term academic distress
models (``o_score``, ``eva``, ``kz_index``, ``wacc_estimate``) -- these
need either a "balance at the start of this reporting period" input this
project has no established panel convention for yet, or published-model
coefficients verified against more than a single source read. Shipping an
approximately-transcribed multi-term formula under a frozen contract name
is worse than leaving it as a provider stub; they remain unresolved
migration items rather than computable ones.
"""

from __future__ import annotations

import numpy as np
import quant_core.factors as qf
import quant_core.indicators as qi

from ..authoring.families import parameterized_spec
from ..model import FactorSpec

_CAPE_YEARS = 10
_CAPE_TRADING_DAYS_PER_YEAR = 252


def _ratio(numerator, denominator):
    return numerator.div(denominator.replace(0, np.nan))


def _identity(value):
    return value


def _average_share_turnover_quarterly(series):
    return qi.ma(series, window=60)


def _yoy_pct(values, *, periods_per_year: int = 4):
    return qf.year_over_year(values, periods_per_year=periods_per_year) * 100.0


def _working_capital_ratio(long_term_debt, current_assets, current_liabilities):
    working_capital = current_assets - current_liabilities
    return _ratio(long_term_debt, working_capital)


def _net_debt_coverage(operating_cash_flow, total_liabilities, cash_equivalents):
    net_debt = total_liabilities - cash_equivalents
    return _ratio(operating_cash_flow, net_debt)


def _super_quick_ratio(cash_equivalents, trading_financial_assets, current_liabilities):
    numerator = cash_equivalents.add(trading_financial_assets.fillna(0.0), fill_value=0.0)
    return _ratio(numerator, current_liabilities)


def _cape_ratio(net_profit_ttm, market_cap):
    snapshots = [
        qi.ref(net_profit_ttm, periods=_CAPE_TRADING_DAYS_PER_YEAR * k) for k in range(_CAPE_YEARS)
    ]
    total = snapshots[0].fillna(0.0)
    count = snapshots[0].notna().astype(float)
    for snap in snapshots[1:]:
        total = total.add(snap.fillna(0.0), fill_value=0.0)
        count = count.add(snap.notna().astype(float), fill_value=0.0)
    earnings_avg = total.div(count.replace(0, np.nan))
    return _ratio(market_cap, earnings_avg)


_FR = "fundamental."
_VAL = "valuation."

FINANCIAL_RATIO_FACTORS: tuple[FactorSpec, ...] = (
    parameterized_spec(
        name="non_current_asset_ratio", function=_ratio,
        inputs={"numerator": f"{_FR}non_current_assets", "denominator": f"{_FR}total_assets"},
        category="financial",
    ),
    parameterized_spec(
        name="operating_cost_to_operating_revenue_ratio", function=_ratio,
        inputs={"numerator": f"{_FR}operating_cost", "denominator": f"{_FR}revenue"},
        category="financial",
    ),
    parameterized_spec(
        name="operating_profit_to_operating_revenue", function=_ratio,
        inputs={"numerator": f"{_FR}operating_profit", "denominator": f"{_FR}revenue"},
        category="financial",
    ),
    parameterized_spec(
        name="operating_profit_to_total_profit", function=_ratio,
        inputs={"numerator": f"{_FR}operating_profit", "denominator": f"{_FR}total_profit"},
        category="financial",
    ),
    parameterized_spec(
        name="sale_expense_to_operating_revenue", function=_ratio,
        inputs={"numerator": f"{_FR}sale_expense", "denominator": f"{_FR}revenue"},
        category="financial",
    ),
    parameterized_spec(
        name="total_operating_revenue_per_share", function=_ratio,
        inputs={"numerator": f"{_FR}revenue", "denominator": f"{_FR}total_shares"},
        category="financial",
    ),
    parameterized_spec(
        name="total_operating_revenue_per_share_ttm", function=_ratio,
        inputs={"numerator": f"{_FR}operating_revenue_ttm", "denominator": f"{_FR}total_shares"},
        category="financial",
    ),
    parameterized_spec(
        name="total_profit_to_cost_ratio", function=_ratio,
        inputs={"numerator": f"{_FR}total_profit", "denominator": f"{_FR}operating_cost"},
        category="financial",
    ),
    parameterized_spec(
        name="net_profit_to_total_operate_revenue_ttm", function=_ratio,
        inputs={"numerator": f"{_FR}net_profit_ttm", "denominator": f"{_FR}operating_revenue_ttm"},
        category="financial",
    ),
    parameterized_spec(
        name="sales_to_price_ratio", function=_ratio,
        inputs={"numerator": f"{_FR}operating_revenue_ttm", "denominator": f"{_VAL}market_cap"},
        category="financial",
    ),
    parameterized_spec(
        name="total_operating_cost_ttm", function=_identity,
        inputs={"value": f"{_FR}operating_cost_ttm"},
        category="financial",
        description="Provider-owned point-in-time financial field.",
    ),
    parameterized_spec(
        name="average_share_turnover_quarterly", function=_average_share_turnover_quarterly,
        inputs={"series": "daily.turnover_rate"}, lookback=60,
        category="technical",
    ),
    parameterized_spec(
        name="operating_profit_growth_rate", function=qf.year_over_year,
        inputs={"values": f"{_FR}operating_profit_quarterly"},
        params={"periods_per_year": 4, "zero_denominator": "nan"},
        lookback=4,
        category="financial",
    ),
    parameterized_spec(
        # Registered as "sales_growth" in financial_ratios.py, but a *different*
        # source file (style_growth.py) also registers this exact concept
        # (identical alias set: 营收增长率/sales_growth/operating_revenue_growth_rate)
        # under the canonical name "revenue_growth", and the legacy runtime's
        # own alias table resolves "sales_growth" to that name, not this one.
        # Using "sales_growth" as the canonical name here would make this spec
        # unreachable under its own name (shadowed by the alias override in
        # catalog.py) -- confirmed by the audit in tests/test_contract.py.
        name="revenue_growth", function=qf.year_over_year,
        inputs={"values": f"{_FR}revenue_quarterly"},
        params={"periods_per_year": 4, "zero_denominator": "nan"},
        lookback=4,
        category="financial",
        aliases=("sales_growth",),
    ),
    parameterized_spec(
        name="total_asset_growth_rate", function=qf.year_over_year,
        inputs={"values": f"{_FR}total_assets_quarterly"},
        params={"periods_per_year": 4, "zero_denominator": "nan"},
        lookback=4,
        category="financial",
    ),
    parameterized_spec(
        name="inc_net_profit_yoy", function=_yoy_pct,
        inputs={"values": f"{_FR}net_profit_quarterly"},
        lookback=4,
        category="financial",
    ),
    parameterized_spec(
        name="inc_op_profit_yoy", function=_yoy_pct,
        inputs={"values": f"{_FR}operating_profit_quarterly"},
        lookback=4,
        category="financial",
    ),
    parameterized_spec(
        name="adjusted_profit_per_share", function=_ratio,
        inputs={"numerator": f"{_FR}adjusted_net_profit", "denominator": f"{_FR}total_shares"},
        category="financial",
    ),
    parameterized_spec(
        name="lt_debt_to_working_capital_ratio", function=_working_capital_ratio,
        inputs={
            "long_term_debt": f"{_FR}long_term_debt",
            "current_assets": f"{_FR}current_assets",
            "current_liabilities": f"{_FR}current_liabilities",
        },
        category="financial",
    ),
    parameterized_spec(
        name="net_operate_cash_flow_to_net_debt", function=_net_debt_coverage,
        inputs={
            "operating_cash_flow": f"{_FR}operating_cash_flow",
            "total_liabilities": f"{_FR}total_liabilities",
            "cash_equivalents": f"{_FR}cash_equivalents",
        },
        category="financial",
    ),
    parameterized_spec(
        name="net_operate_cash_flow_to_total_current_liability", function=_ratio,
        inputs={"numerator": f"{_FR}operating_cash_flow", "denominator": f"{_FR}current_liabilities"},
        category="financial",
    ),
    parameterized_spec(
        name="net_operate_cash_flow_to_total_liability", function=_ratio,
        inputs={"numerator": f"{_FR}operating_cash_flow", "denominator": f"{_FR}total_liabilities"},
        category="financial",
    ),
    parameterized_spec(
        name="net_operating_cash_flow_coverage", function=_ratio,
        inputs={"numerator": f"{_FR}operating_cash_flow", "denominator": f"{_FR}total_liabilities"},
        category="financial",
    ),
    parameterized_spec(
        name="super_quick_ratio", function=_super_quick_ratio,
        inputs={
            "cash_equivalents": f"{_FR}cash_equivalents",
            "trading_financial_assets": f"{_FR}trading_financial_assets",
            "current_liabilities": f"{_FR}current_liabilities",
        },
        category="financial",
    ),
    parameterized_spec(
        name="cash_earnings_to_price_ratio", function=_ratio,
        inputs={"numerator": f"{_FR}operating_cash_flow", "denominator": f"{_VAL}market_cap"},
        category="financial",
    ),
    parameterized_spec(
        name="tobin_q", function=_ratio,
        inputs={"numerator": f"{_VAL}market_cap", "denominator": f"{_FR}total_assets"},
        category="financial",
    ),
    parameterized_spec(
        name="cape_ratio", function=_cape_ratio,
        inputs={"net_profit_ttm": f"{_FR}net_profit_ttm", "market_cap": f"{_VAL}market_cap"},
        lookback=_CAPE_TRADING_DAYS_PER_YEAR * (_CAPE_YEARS - 1),
        category="financial",
    ),
)

__all__ = ["FINANCIAL_RATIO_FACTORS"]
