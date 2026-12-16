"""Batch 3 raw PIT & contract-backed factor specs (109 pure specs).

Implements all 109 ``raw_*`` specs from bucket ``2_raw_pit_contracts``:
  - ``raw_finance_indicators_*`` / ``raw_financial_{balance,cashflow,income}_*``
    -> canonical ``pit.<field>`` panels (category ``"financial"``)
  - ``raw_analyst_*`` -> canonical ``analyst.<field>`` panels (category ``"raw"``)
  - ``raw_performance_*`` / ``raw_restricted_*`` / ``raw_audit_*``
    -> canonical ``event.<field>`` panels (category ``"raw"``)
  - ``raw_shareholder_*`` -> canonical ``shareholder.<field>`` panels (category ``"raw"``)
  - ``raw_industry_*`` -> canonical ``industry.<field>`` panels (category ``"raw"``)

Every spec performs strictly causal elementwise float64 sanitization
(replacing ``+/-inf`` with ``NaN``) with zero lookback and zero local I/O.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..authoring.families import parameterized_spec
from ..model import FactorSpec, Panel


def _sanitize_pit_panel(value: Panel) -> Panel:
    """Strictly causal elementwise float64 sanitization (replaces +/-inf with NaN)."""
    if isinstance(value, pd.DataFrame):
        numeric = (
            value
            if all(np.issubdtype(dt, np.number) for dt in value.dtypes)
            else value.apply(pd.to_numeric, errors="coerce")
        )
        arr = numeric.to_numpy(dtype=np.float64, copy=True)
        arr[~np.isfinite(arr)] = np.nan
        return pd.DataFrame(
            arr, index=value.index, columns=value.columns, dtype=np.float64
        )
    if isinstance(value, pd.Series):
        numeric = (
            value
            if np.issubdtype(value.dtype, np.number)
            else pd.to_numeric(value, errors="coerce")
        )
        arr = numeric.to_numpy(dtype=np.float64, copy=True)
        arr[~np.isfinite(arr)] = np.nan
        return pd.Series(arr, index=value.index, name=value.name, dtype=np.float64)
    arr = np.asarray(value, dtype=np.float64).copy()
    arr[~np.isfinite(arr)] = np.nan
    return pd.Series(arr, dtype=np.float64)


# (name, input_key, category, aliases, description)
_RAW_PIT_CONTRACT_DEFS: tuple[tuple[str, str, str, tuple[str, ...], str], ...] = (
    ('raw_analyst_forecast_eps_mean', 'analyst.forecast_eps_mean', 'raw', (), 'Raw PIT analyst consensus contract panel: analyst.forecast_eps_mean.'),
    ('raw_analyst_forecast_num_analysts', 'analyst.forecast_num_analysts', 'raw', (), 'Raw PIT analyst consensus contract panel: analyst.forecast_num_analysts.'),
    ('raw_audit_opinion_opinion_type', 'event.audit_opinion_type', 'raw', (), 'Raw PIT audit-opinion event contract panel: event.audit_opinion_type.'),
    ('raw_finance_indicators_bps', 'pit.bps', 'financial', (), 'Raw PIT finance indicator contract panel: pit.bps.'),
    ('raw_finance_indicators_current_ratio', 'pit.current_ratio', 'financial', (), 'Raw PIT finance indicator contract panel: pit.current_ratio.'),
    ('raw_finance_indicators_debt_to_asset', 'pit.debt_to_asset', 'financial', (), 'Raw PIT finance indicator contract panel: pit.debt_to_asset.'),
    ('raw_finance_indicators_ebit', 'pit.ebit', 'financial', (), 'Raw PIT finance indicator contract panel: pit.ebit.'),
    ('raw_finance_indicators_ebit_margin', 'pit.ebit_margin', 'financial', (), 'Raw PIT finance indicator contract panel: pit.ebit_margin.'),
    ('raw_finance_indicators_ebitda', 'pit.ebitda', 'financial', (), 'Raw PIT finance indicator contract panel: pit.ebitda.'),
    ('raw_finance_indicators_eps', 'pit.eps', 'financial', (), 'Raw PIT finance indicator contract panel: pit.eps.'),
    ('raw_finance_indicators_eps_adjusted', 'pit.eps_adjusted', 'financial', (), 'Raw PIT finance indicator contract panel: pit.eps_adjusted.'),
    ('raw_finance_indicators_eps_deducted', 'pit.eps_deducted', 'financial', (), 'Raw PIT finance indicator contract panel: pit.eps_deducted.'),
    ('raw_finance_indicators_eps_diluted', 'pit.eps_diluted', 'financial', (), 'Raw PIT finance indicator contract panel: pit.eps_diluted.'),
    ('raw_finance_indicators_eps_kc', 'pit.eps_kc', 'financial', (), 'Raw PIT finance indicator contract panel: pit.eps_kc.'),
    ('raw_finance_indicators_eps_weighted', 'pit.eps_weighted', 'financial', (), 'Raw PIT finance indicator contract panel: pit.eps_weighted.'),
    ('raw_finance_indicators_eps_yoy', 'pit.eps_yoy', 'financial', (), 'Raw PIT finance indicator contract panel: pit.eps_yoy.'),
    ('raw_finance_indicators_equity_multiplier', 'pit.equity_multiplier', 'financial', (), 'Raw PIT finance indicator contract panel: pit.equity_multiplier.'),
    ('raw_finance_indicators_gross_profit_margin', 'pit.gross_profit_margin', 'financial', (), 'Raw PIT finance indicator contract panel: pit.gross_profit_margin.'),
    ('raw_finance_indicators_inventory_turnover', 'pit.inventory_turnover', 'financial', (), 'Raw PIT finance indicator contract panel: pit.inventory_turnover.'),
    ('raw_finance_indicators_net_profit', 'pit.net_profit', 'financial', (), 'Raw PIT finance indicator contract panel: pit.net_profit.'),
    ('raw_finance_indicators_net_profit_cut', 'pit.net_profit_cut', 'financial', (), 'Raw PIT finance indicator contract panel: pit.net_profit_cut.'),
    ('raw_finance_indicators_net_profit_cut_yoy', 'pit.net_profit_cut_yoy', 'financial', (), 'Raw PIT finance indicator contract panel: pit.net_profit_cut_yoy.'),
    ('raw_finance_indicators_net_profit_margin', 'pit.net_profit_margin', 'financial', (), 'Raw PIT finance indicator contract panel: pit.net_profit_margin.'),
    ('raw_finance_indicators_net_profit_yoy', 'pit.net_profit_yoy', 'financial', (), 'Raw PIT finance indicator contract panel: pit.net_profit_yoy.'),
    ('raw_finance_indicators_operating_profit_yoy', 'pit.operating_profit_yoy', 'financial', (), 'Raw PIT finance indicator contract panel: pit.operating_profit_yoy.'),
    ('raw_finance_indicators_operating_revenue_yoy', 'pit.operating_revenue_yoy', 'financial', (), 'Raw PIT finance indicator contract panel: pit.operating_revenue_yoy.'),
    ('raw_finance_indicators_quick_ratio', 'pit.quick_ratio', 'financial', (), 'Raw PIT finance indicator contract panel: pit.quick_ratio.'),
    ('raw_finance_indicators_receivables_turnover', 'pit.receivables_turnover', 'financial', (), 'Raw PIT finance indicator contract panel: pit.receivables_turnover.'),
    ('raw_finance_indicators_revenue', 'pit.revenue', 'financial', (), 'Raw PIT finance indicator contract panel: pit.revenue.'),
    ('raw_finance_indicators_roa', 'pit.roa', 'financial', (), 'Raw PIT finance indicator contract panel: pit.roa.'),
    ('raw_finance_indicators_roe', 'pit.roe', 'financial', (), 'Raw PIT finance indicator contract panel: pit.roe.'),
    ('raw_finance_indicators_total_asset_turnover', 'pit.total_asset_turnover', 'financial', (), 'Raw PIT finance indicator contract panel: pit.total_asset_turnover.'),
    ('raw_financial_balance_accounts_payable', 'pit.accounts_payable', 'financial', (), 'Raw PIT balance-sheet contract panel: pit.accounts_payable.'),
    ('raw_financial_balance_accounts_receivable', 'pit.accounts_receivable', 'financial', (), 'Raw PIT balance-sheet contract panel: pit.accounts_receivable.'),
    ('raw_financial_balance_bonds_payable', 'pit.bonds_payable', 'financial', (), 'Raw PIT balance-sheet contract panel: pit.bonds_payable.'),
    ('raw_financial_balance_capital_reserve', 'pit.capital_reserve', 'financial', (), 'Raw PIT balance-sheet contract panel: pit.capital_reserve.'),
    ('raw_financial_balance_cash_equivalents', 'pit.cash_equivalents', 'financial', (), 'Raw PIT balance-sheet contract panel: pit.cash_equivalents.'),
    ('raw_financial_balance_contract_liabilities', 'pit.contract_liabilities', 'financial', (), 'Raw PIT balance-sheet contract panel: pit.contract_liabilities.'),
    ('raw_financial_balance_current_assets', 'pit.current_assets', 'financial', (), 'Raw PIT balance-sheet contract panel: pit.current_assets.'),
    ('raw_financial_balance_current_liabilities', 'pit.current_liabilities', 'financial', (), 'Raw PIT balance-sheet contract panel: pit.current_liabilities.'),
    ('raw_financial_balance_deferred_tax_assets', 'pit.deferred_tax_assets', 'financial', (), 'Raw PIT balance-sheet contract panel: pit.deferred_tax_assets.'),
    ('raw_financial_balance_deferred_tax_liabilities', 'pit.deferred_tax_liabilities', 'financial', (), 'Raw PIT balance-sheet contract panel: pit.deferred_tax_liabilities.'),
    ('raw_financial_balance_equity_parent', 'pit.equity_parent', 'financial', (), 'Raw PIT balance-sheet contract panel: pit.equity_parent.'),
    ('raw_financial_balance_fixed_assets', 'pit.fixed_assets', 'financial', (), 'Raw PIT balance-sheet contract panel: pit.fixed_assets.'),
    ('raw_financial_balance_goodwill', 'pit.goodwill', 'financial', (), 'Raw PIT balance-sheet contract panel: pit.goodwill.'),
    ('raw_financial_balance_inventory', 'pit.inventory', 'financial', (), 'Raw PIT balance-sheet contract panel: pit.inventory.'),
    ('raw_financial_balance_long_term_debt', 'pit.long_term_debt', 'financial', (), 'Raw PIT balance-sheet contract panel: pit.long_term_debt.'),
    ('raw_financial_balance_notes_receivable', 'pit.notes_receivable', 'financial', (), 'Raw PIT balance-sheet contract panel: pit.notes_receivable.'),
    ('raw_financial_balance_other_current_assets', 'pit.other_current_assets', 'financial', (), 'Raw PIT balance-sheet contract panel: pit.other_current_assets.'),
    ('raw_financial_balance_short_term_loan', 'pit.short_term_loan', 'financial', (), 'Raw PIT balance-sheet contract panel: pit.short_term_loan.'),
    ('raw_financial_balance_surplus_reserve', 'pit.surplus_reserve', 'financial', (), 'Raw PIT balance-sheet contract panel: pit.surplus_reserve.'),
    ('raw_financial_balance_total_assets', 'pit.total_assets', 'financial', (), 'Raw PIT balance-sheet contract panel: pit.total_assets.'),
    ('raw_financial_balance_total_liabilities', 'pit.total_liabilities', 'financial', (), 'Raw PIT balance-sheet contract panel: pit.total_liabilities.'),
    ('raw_financial_balance_total_shares', 'pit.total_shares', 'financial', (), 'Raw PIT balance-sheet contract panel: pit.total_shares.'),
    ('raw_financial_balance_undistributed_profit', 'pit.undistributed_profit', 'financial', (), 'Raw PIT balance-sheet contract panel: pit.undistributed_profit.'),
    ('raw_financial_cashflow_borrow_cash', 'pit.borrow_cash', 'financial', (), 'Raw PIT cash-flow contract panel: pit.borrow_cash.'),
    ('raw_financial_cashflow_capex', 'pit.capex', 'financial', (), 'Raw PIT cash-flow contract panel: pit.capex.'),
    ('raw_financial_cashflow_depreciation_amortization', 'pit.depreciation_amortization', 'financial', (), 'Raw PIT cash-flow contract panel: pit.depreciation_amortization.'),
    ('raw_financial_cashflow_dividend_interest_cash', 'pit.dividend_interest_cash', 'financial', (), 'Raw PIT cash-flow contract panel: pit.dividend_interest_cash.'),
    ('raw_financial_cashflow_employee_cash', 'pit.employee_cash', 'financial', (), 'Raw PIT cash-flow contract panel: pit.employee_cash.'),
    ('raw_financial_cashflow_financing_cf', 'pit.financing_cf', 'financial', (), 'Raw PIT cash-flow contract panel: pit.financing_cf.'),
    ('raw_financial_cashflow_free_cash_flow', 'pit.free_cash_flow', 'financial', (), 'Raw PIT cash-flow contract panel: pit.free_cash_flow.'),
    ('raw_financial_cashflow_goods_service_cash', 'pit.goods_service_cash', 'financial', (), 'Raw PIT cash-flow contract panel: pit.goods_service_cash.'),
    ('raw_financial_cashflow_investing_cf', 'pit.investing_cf', 'financial', (), 'Raw PIT cash-flow contract panel: pit.investing_cf.'),
    ('raw_financial_cashflow_net_increase_cash', 'pit.net_increase_cash', 'financial', (), 'Raw PIT cash-flow contract panel: pit.net_increase_cash.'),
    ('raw_financial_cashflow_operating_cf', 'pit.operating_cf', 'financial', (), 'Raw PIT cash-flow contract panel: pit.operating_cf.'),
    ('raw_financial_cashflow_repay_debt_cash', 'pit.repay_debt_cash', 'financial', (), 'Raw PIT cash-flow contract panel: pit.repay_debt_cash.'),
    ('raw_financial_cashflow_tax_cash', 'pit.tax_cash', 'financial', (), 'Raw PIT cash-flow contract panel: pit.tax_cash.'),
    ('raw_financial_income_adjusted_net_profit', 'pit.adjusted_net_profit', 'financial', (), 'Raw PIT income-statement contract panel: pit.adjusted_net_profit.'),
    ('raw_financial_income_admin_expense', 'pit.admin_expense', 'financial', (), 'Raw PIT income-statement contract panel: pit.admin_expense.'),
    ('raw_financial_income_asset_impairment_loss', 'pit.asset_impairment_loss', 'financial', (), 'Raw PIT income-statement contract panel: pit.asset_impairment_loss.'),
    ('raw_financial_income_comprehensive_income', 'pit.comprehensive_income', 'financial', (), 'Raw PIT income-statement contract panel: pit.comprehensive_income.'),
    ('raw_financial_income_credit_impairment_loss', 'pit.credit_impairment_loss', 'financial', (), 'Raw PIT income-statement contract panel: pit.credit_impairment_loss.'),
    ('raw_financial_income_diluted_eps', 'pit.diluted_eps', 'financial', (), 'Raw PIT income-statement contract panel: pit.diluted_eps.'),
    ('raw_financial_income_eps', 'pit.eps', 'financial', (), 'Raw PIT income-statement contract panel: pit.eps.'),
    ('raw_financial_income_fair_value_change_income', 'pit.fair_value_change_income', 'financial', (), 'Raw PIT income-statement contract panel: pit.fair_value_change_income.'),
    ('raw_financial_income_financial_expense', 'pit.financial_expense', 'financial', (), 'Raw PIT income-statement contract panel: pit.financial_expense.'),
    ('raw_financial_income_income_tax_expense', 'pit.income_tax_expense', 'financial', (), 'Raw PIT income-statement contract panel: pit.income_tax_expense.'),
    ('raw_financial_income_interest_expense', 'pit.interest_expense', 'financial', (), 'Raw PIT income-statement contract panel: pit.interest_expense.'),
    ('raw_financial_income_interest_income', 'pit.interest_income', 'financial', (), 'Raw PIT income-statement contract panel: pit.interest_income.'),
    ('raw_financial_income_invest_income', 'pit.invest_income', 'financial', (), 'Raw PIT income-statement contract panel: pit.invest_income.'),
    ('raw_financial_income_net_profit', 'pit.net_profit', 'financial', (), 'Raw PIT income-statement contract panel: pit.net_profit.'),
    ('raw_financial_income_net_profit_cut', 'pit.net_profit_cut', 'financial', (), 'Raw PIT income-statement contract panel: pit.net_profit_cut.'),
    ('raw_financial_income_net_profit_parent', 'pit.net_profit_parent', 'financial', (), 'Raw PIT income-statement contract panel: pit.net_profit_parent.'),
    ('raw_financial_income_net_profit_yoy', 'pit.net_profit_yoy', 'financial', (), 'Raw PIT income-statement contract panel: pit.net_profit_yoy.'),
    ('raw_financial_income_non_operating_expense', 'pit.non_operating_expense', 'financial', (), 'Raw PIT income-statement contract panel: pit.non_operating_expense.'),
    ('raw_financial_income_non_operating_income', 'pit.non_operating_income', 'financial', (), 'Raw PIT income-statement contract panel: pit.non_operating_income.'),
    ('raw_financial_income_operate_net_income', 'pit.operate_net_income', 'financial', (), 'Raw PIT income-statement contract panel: pit.operate_net_income.'),
    ('raw_financial_income_operating_cost', 'pit.operating_cost', 'financial', (), 'Raw PIT income-statement contract panel: pit.operating_cost.'),
    ('raw_financial_income_operating_profit', 'pit.operating_profit', 'financial', (), 'Raw PIT income-statement contract panel: pit.operating_profit.'),
    ('raw_financial_income_operating_revenue', 'pit.operating_revenue', 'financial', (), 'Raw PIT income-statement contract panel: pit.operating_revenue.'),
    ('raw_financial_income_operating_revenue_yoy', 'pit.operating_revenue_yoy', 'financial', (), 'Raw PIT income-statement contract panel: pit.operating_revenue_yoy.'),
    ('raw_financial_income_sale_expense', 'pit.sale_expense', 'financial', (), 'Raw PIT income-statement contract panel: pit.sale_expense.'),
    ('raw_financial_income_total_operating_revenue', 'pit.total_operating_revenue', 'financial', (), 'Raw PIT income-statement contract panel: pit.total_operating_revenue.'),
    ('raw_financial_income_total_profit', 'pit.total_profit', 'financial', (), 'Raw PIT income-statement contract panel: pit.total_profit.'),
    ('raw_financial_income_total_revenue', 'pit.total_revenue', 'financial', (), 'Raw PIT income-statement contract panel: pit.total_revenue.'),
    ('raw_financial_income_total_shares', 'pit.total_shares', 'financial', (), 'Raw PIT income-statement contract panel: pit.total_shares.'),
    ('raw_industry_industry', 'industry.industry', 'raw', (), 'Raw PIT industry contract panel: industry.industry.'),
    ('raw_industry_industry_code', 'industry.industry_code', 'raw', (), 'Raw PIT industry contract panel: industry.industry_code.'),
    ('raw_performance_forecast_change_ratio_lower', 'event.performance_forecast_change_ratio_lower', 'raw', (), 'Raw PIT performance-forecast event contract panel: event.performance_forecast_change_ratio_lower.'),
    ('raw_performance_forecast_change_ratio_upper', 'event.performance_forecast_change_ratio_upper', 'raw', (), 'Raw PIT performance-forecast event contract panel: event.performance_forecast_change_ratio_upper.'),
    ('raw_performance_forecast_net_profit_lower', 'event.performance_forecast_net_profit_lower', 'raw', (), 'Raw PIT performance-forecast event contract panel: event.performance_forecast_net_profit_lower.'),
    ('raw_performance_forecast_net_profit_upper', 'event.performance_forecast_net_profit_upper', 'raw', (), 'Raw PIT performance-forecast event contract panel: event.performance_forecast_net_profit_upper.'),
    ('raw_restricted_release_release_market_value', 'event.restricted_release_market_value', 'raw', (), 'Raw PIT restricted-release event contract panel: event.restricted_release_market_value.'),
    ('raw_restricted_release_release_ratio', 'event.restricted_release_ratio', 'raw', (), 'Raw PIT restricted-release event contract panel: event.restricted_release_ratio.'),
    ('raw_restricted_release_release_shares', 'event.restricted_release_shares', 'raw', (), 'Raw PIT restricted-release event contract panel: event.restricted_release_shares.'),
    ('raw_shareholder_num_shareholders', 'shareholder.num_shareholders', 'raw', (), 'Raw PIT shareholder contract panel: shareholder.num_shareholders.'),
    ('raw_shareholder_num_shareholders_change', 'shareholder.num_shareholders_change', 'raw', (), 'Raw PIT shareholder contract panel: shareholder.num_shareholders_change.'),
    ('raw_shareholder_num_shareholders_change_pct', 'shareholder.num_shareholders_change_pct', 'raw', (), 'Raw PIT shareholder contract panel: shareholder.num_shareholders_change_pct.'),
)


_RAW_PIT_BATCH3_FACTORS: tuple[FactorSpec, ...] = tuple(
    parameterized_spec(
        name=name,
        function=_sanitize_pit_panel,
        inputs={"value": input_key},
        lookback=0,
        category=category,
        aliases=aliases,
        description=description,
    )
    for name, input_key, category, aliases, description in _RAW_PIT_CONTRACT_DEFS
)

__all__ = ["_RAW_PIT_BATCH3_FACTORS"]
