"""Factor family: financial. Extracted from the former definitions.py."""

from __future__ import annotations

import numpy as np
import quant_core.factors as qf
import quant_core.indicators as qi

from ..authoring.families import parameterized_spec
from ._shared import _identity_panel


def _safe_ratio(numerator, denominator):
    denominator = denominator.mask(denominator == 0)
    return numerator / denominator


def _market_capitalization(market_cap, close):
    return _safe_ratio(market_cap, close)


def _log_market_cap(market_cap):
    return np.log(market_cap.where(market_cap > 0))


_VALUATION_FIELDS = (
    ("market_cap", ("market_cap", "MCAP", "总市值")),
    ("circulating_market_cap", ("circulating_market_cap", "CMCAP", "流通市值")),
    ("pe_ratio", ("pe_ratio", "PE", "市盈率")),
    ("pb_ratio", ("pb_ratio", "PB", "市净率")),
    ("ps_ratio", ("ps_ratio", "PS", "市销率")),
    ("pcf_ratio", ("pcf_ratio", "PCF", "市现率")),
)


_VALUATION_FACTORS = tuple(
    parameterized_spec(
        name=name,
        function=_identity_panel,
        inputs={"value": f"valuation.{name}"},
        category="valuation",
        aliases=aliases,
    )
    for name, aliases in _VALUATION_FIELDS
)


_DERIVED_VALUATION_FACTORS = (
    parameterized_spec(
        name="capitalization",
        function=_market_capitalization,
        inputs={"market_cap": "valuation.market_cap", "close": "daily.close"},
        category="valuation",
        aliases=("capitalization", "总股本"),
    ),
    parameterized_spec(
        name="circulating_cap",
        function=_market_capitalization,
        inputs={
            "market_cap": "valuation.circulating_market_cap",
            "close": "daily.close",
        },
        category="valuation",
        aliases=("circulating_cap", "流通股本"),
    ),
    parameterized_spec(
        name="turnover_ratio",
        function=_identity_panel,
        inputs={"value": "daily.turnover_rate"},
        category="valuation",
        aliases=("turnover", "换手率"),
    ),
    parameterized_spec(
        name="natural_log_of_market_cap",
        function=_log_market_cap,
        inputs={"market_cap": "valuation.market_cap"},
        category="valuation",
        aliases=("ln_market_cap", "市值对数"),
    ),
)


def _average_panel(value):
    previous = qi.ref(value, periods=1)
    return (value + previous) / 2.0


def _financial_turnover(revenue, balance):
    return revenue.div(_average_panel(balance).replace(0, np.nan))


def _accounts_payable_days(cost, accounts_payable):
    turnover = _financial_turnover(cost, accounts_payable)
    return 360.0 / turnover.replace(0, np.nan)


def _inventory_days(cost, inventory):
    turnover = _financial_turnover(cost, inventory)
    return 365.0 / turnover.replace(0, np.nan)


def _operating_cycle(cost, revenue, inventory, accounts_receivable):
    return _inventory_days(cost, inventory) + _inventory_days(
        revenue, accounts_receivable
    )


_FINANCIAL_LIQUIDITY_COMPAT_FACTORS = (
    parameterized_spec(
        name="account_receivable_turnover",
        function=_financial_turnover,
        inputs={
            "revenue": "fundamental.revenue",
            "balance": "fundamental.accounts_receivable",
        },
        lookback=1,
        category="financial",
        aliases=("应收账款周转率",),
    ),
    parameterized_spec(
        name="accounts_payable_turnover_days",
        function=_accounts_payable_days,
        inputs={
            "cost": "fundamental.operating_cost",
            "accounts_payable": "fundamental.accounts_payable",
        },
        lookback=1,
        category="financial",
        aliases=("应付账款周转天数",),
    ),
    parameterized_spec(
        name="inventory_turnover",
        function=_financial_turnover,
        inputs={
            "revenue": "fundamental.operating_cost",
            "balance": "fundamental.inventory",
        },
        lookback=1,
        category="financial",
        aliases=("存货周转率",),
    ),
    parameterized_spec(
        name="inventory_turnover_days_q",
        function=_inventory_days,
        inputs={
            "cost": "fundamental.operating_cost",
            "inventory": "fundamental.inventory",
        },
        lookback=1,
        category="financial",
        aliases=("存货周转天数",),
    ),
    parameterized_spec(
        name="operating_cycle",
        function=_operating_cycle,
        inputs={
            "cost": "fundamental.operating_cost",
            "revenue": "fundamental.revenue",
            "inventory": "fundamental.inventory",
            "accounts_receivable": "fundamental.accounts_receivable",
        },
        lookback=1,
        category="financial",
        aliases=("营业周期",),
    ),
    parameterized_spec(
        name="total_asset_turnover",
        function=_financial_turnover,
        inputs={
            "revenue": "fundamental.revenue",
            "balance": "fundamental.total_assets",
        },
        lookback=1,
        category="financial",
        aliases=("总资产周转率",),
    ),
)


_FINANCIAL_FACTORS = (
    parameterized_spec(
        name="earnings_yoy",
        function=qf.year_over_year,
        inputs={"values": "fundamental.earnings"},
        params={"periods_per_year": 4, "zero_denominator": "nan"},
        lookback=4,
        category="financial",
        aliases=("EARNINGS_YOY",),
    ),
    parameterized_spec(
        name="earnings_ttm",
        function=qf.trailing_twelve_months,
        inputs={"quarterly": "fundamental.earnings_quarterly"},
        lookback=4,
        category="financial",
        aliases=("EARNINGS_TTM",),
    ),
)


_FINANCIAL_FIELD_NAMES = (
    "financial_liability",
    "interest_carry_current_liability",
    "interest_free_current_liability",
    "operating_liability",
    "non_recurring_gain_loss",
    "capital_reserve_fund_per_share",
    "cash_and_equivalents_per_share",
    "cash_flow_to_price_ratio",
    "cashflow_per_share_ttm",
    "financial_assets",
    "net_operate_cash_flow_per_share",
    "net_working_capital",
    "operating_assets",
    "operating_profit_per_share",
    "operating_profit_per_share_ttm",
    "operating_revenue_per_share",
    "operating_revenue_per_share_ttm",
    "surplus_reserve_fund_per_share",
    "total_operating_cost_per_share",
    "eps",
    "eps_ttm",
    "gross_profit_ttm",
    "net_debt",
    "net_interest_expense",
    "net_finance_cash_flow_ttm",
    "net_invest_cash_flow_ttm",
    "net_operate_cashflow_growth_rate",
    "net_profit_margin_pct",
    "operating_cost_ttm",
    "retained_earnings",
    "sale_expense_ttm",
    "total_operating_revenue_ttm",
    "total_profit_growth_rate",
    "total_profit_ttm",
    "value_change_profit_ttm",
    "inc_revenue_yoy",
    "inc_total_revenue_yoy",
    "net_asset_growth_rate",
    "PEG",
    "net_asset_per_share",
    "net_assets_per_share",
    "retained_earnings_per_share",
)


_PIT_FINANCIAL_FIELD_FACTORS = tuple(
    parameterized_spec(
        name=name,
        function=_identity_panel,
        inputs={"value": f"fundamental.{name}"},
        category="financial",
        description="Provider-owned point-in-time field; calculation stays outside the factor.",
    )
    for name in _FINANCIAL_FIELD_NAMES
)


_FINANCIAL_DIRECT_FIELD_MAP = {
    "OperateNetIncome": "operate_net_income",
    "adjusted_profit": "adjusted_net_profit",
    "administration_expense_ttm": "administration_expense_ttm",
    "asset_impairment_loss_ttm": "asset_impairment_loss_ttm",
    "financial_expense_ttm": "financial_expense_ttm",
    "financing_cash_growth_rate": "financing_cash_growth_rate",
    "goods_sale_and_service_render_cash_ttm": "goods_sale_and_service_render_cash_ttm",
    "net_operate_cash_flow_ttm": "net_operate_cash_flow_ttm",
    "net_profit_ttm": "net_profit_ttm",
    "non_operating_net_profit_ttm": "non_operating_net_profit_ttm",
    "np_parent_company_owners_ttm": "np_parent_company_owners_ttm",
    "operating_profit_ttm": "operating_profit_ttm",
    "operating_revenue_ttm": "operating_revenue_ttm",
    "development_expenditure": "development_expenditure",
}


_FINANCIAL_DIRECT_FIELD_FACTORS = tuple(
    parameterized_spec(
        name=name,
        function=_identity_panel,
        inputs={"value": f"fundamental.{field}"},
        category="financial",
        description="Provider-owned point-in-time financial field.",
    )
    for name, field in _FINANCIAL_DIRECT_FIELD_MAP.items()
)


def _ebit(net_profit, income_tax_expense, interest_expense):
    return net_profit + income_tax_expense.fillna(0) + interest_expense.fillna(0)


def _ebitda(
    net_profit, income_tax_expense, interest_expense, depreciation, amortization
):
    return (
        _ebit(net_profit, income_tax_expense, interest_expense)
        + depreciation.fillna(0)
        + amortization.fillna(0)
    )


def _gross_income_ratio(revenue, operating_cost):
    return (revenue - operating_cost).div(revenue.replace(0, np.nan))


def _gross_profit_margin_pct(revenue, operating_cost):
    return _gross_income_ratio(revenue, operating_cost) * 100.0


def _net_profit_margin(net_profit, revenue):
    return net_profit.div(revenue.replace(0, np.nan))


def _cashflow_ratio(operating_cash_flow, denominator):
    return operating_cash_flow.div(denominator.replace(0, np.nan))


_FINANCIAL_PROFITABILITY_COMPAT_FACTORS = (
    parameterized_spec(
        name="ebit",
        function=_ebit,
        inputs={
            "net_profit": "fundamental.net_profit",
            "income_tax_expense": "fundamental.income_tax_expense",
            "interest_expense": "fundamental.interest_expense",
        },
        category="financial",
        aliases=("EBIT", "息税前利润"),
    ),
    parameterized_spec(
        name="ebitda",
        function=_ebitda,
        inputs={
            "net_profit": "fundamental.net_profit",
            "income_tax_expense": "fundamental.income_tax_expense",
            "interest_expense": "fundamental.interest_expense",
            "depreciation": "fundamental.depreciation",
            "amortization": "fundamental.amortization",
        },
        category="financial",
        aliases=("EBITDA", "息税折旧摊销前利润"),
    ),
    parameterized_spec(
        name="gross_income_ratio",
        function=_gross_income_ratio,
        inputs={
            "revenue": "fundamental.revenue",
            "operating_cost": "fundamental.operating_cost",
        },
        category="financial",
        aliases=("毛利率",),
    ),
    parameterized_spec(
        name="gross_profit_margin_pct",
        function=_gross_profit_margin_pct,
        inputs={
            "revenue": "fundamental.revenue",
            "operating_cost": "fundamental.operating_cost",
        },
        category="financial",
        aliases=("毛利率%",),
    ),
    parameterized_spec(
        name="net_profit_margin_q",
        function=_net_profit_margin,
        inputs={
            "net_profit": "fundamental.net_profit",
            "revenue": "fundamental.revenue",
        },
        category="financial",
        aliases=("净利率(单季)",),
    ),
    parameterized_spec(
        name="ocf_to_op_profit",
        function=_cashflow_ratio,
        inputs={
            "operating_cash_flow": "fundamental.operating_cash_flow",
            "denominator": "fundamental.operating_profit",
        },
        category="financial",
        aliases=("ocf_to_operating_profit", "经营现金流/营业利润"),
    ),
    parameterized_spec(
        name="ocf_to_revenue",
        function=_cashflow_ratio,
        inputs={
            "operating_cash_flow": "fundamental.operating_cash_flow",
            "denominator": "fundamental.revenue",
        },
        category="financial",
        aliases=("经营现金流/营收",),
    ),
)
