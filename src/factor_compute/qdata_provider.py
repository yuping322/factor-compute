"""qdata-backed panel provider for the factor-compute boundary (v6 full-catalog).

The factor package deliberately keeps qdata optional at import time.  qdata is
imported only when a provider is constructed or a panel is loaded, so the pure
factor runtime remains usable with in-memory panels and other providers.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from .execution import PanelProvider


class QDataProviderError(RuntimeError):
    """Raised when a qdata result cannot satisfy a factor panel request."""


class UnsupportedReferenceError(QDataProviderError):
    """Raised when a factor input has no canonical qdata mapping yet."""


_DAILY_FIELDS: dict[str, str] = {
    "daily.open": "open",
    "daily.high": "high",
    "daily.low": "low",
    "daily.close": "close",
    "daily.pre_close": "pre_close",
    "daily.volume": "volume",
    "daily.amount": "amount",
    "daily.turnover_rate": "turnover_rate",
}

_DERIVED_DAILY_FIELDS: frozenset[str] = frozenset(
    {
        "daily.returns",
        "daily.change",
        "daily.change_pct",
    }
)

_VALUATION_FIELDS: dict[str, str] = {
    "valuation.market_cap": "market_cap",
    "valuation.circulating_market_cap": "circulating_market_cap",
    "valuation.pe_ratio": "pe_ratio",
    "valuation.pe_ttm": "pe_ttm",
    "valuation.pb_ratio": "pb_ratio",
    "valuation.ps_ratio": "ps_ratio",
    "valuation.pcf_ratio": "pcf_ratio",
    "valuation.peg_ratio": "peg_ratio",
    "valuation.dv_ratio": "dv_ratio",
    "valuation.dv_ttm": "dv_ttm",
}

_FUNDAMENTAL_VALUATION_FIELDS: dict[str, str] = {
    "fundamental.market_cap": "market_cap",
    "fundamental.circulating_market_cap": "circulating_market_cap",
    "fundamental.pb_ratio": "pb_ratio",
    "fundamental.pe_ratio": "pe_ratio",
    "fundamental.pe_ttm": "pe_ttm",
    "fundamental.ps_ratio": "ps_ratio",
    "fundamental.pcf_ratio": "pcf_ratio",
    "fundamental.PEG": "peg_ratio",
    "fundamental.dv_ratio": "dv_ratio",
    "fundamental.dv_ttm": "dv_ttm",
    "fundamental.total_shares": "total_shares",
}

_FINANCIAL_RAW_FIELDS: dict[str, tuple[str, str]] = {
    # Income statement
    "operating_revenue": ("financial_income", "operating_revenue"),
    "revenue": ("financial_income", "operating_revenue"),
    "total_revenue": ("financial_income", "total_revenue"),
    "total_operating_revenue": ("financial_income", "total_operating_revenue"),
    "operating_cost": ("financial_income", "operating_cost"),
    "total_operating_cost": ("financial_income", "total_operating_cost"),
    "operating_profit": ("financial_income", "operating_profit"),
    "total_profit": ("financial_income", "total_profit"),
    "net_profit": ("financial_income", "net_profit"),
    "net_profit_parent": ("financial_income", "net_profit_parent"),
    "adjusted_net_profit": ("financial_income", "adjusted_net_profit"),
    "net_profit_cut": ("financial_income", "net_profit_cut"),
    "income_tax_expense": ("financial_income", "income_tax_expense"),
    "operating_tax": ("financial_income", "income_tax_expense"),
    "sale_expense": ("financial_income", "sale_expense"),
    "admin_expense": ("financial_income", "admin_expense"),
    "financial_expense": ("financial_income", "financial_expense"),
    "research_expense": ("financial_income", "research_expense"),
    "development_expenditure": ("financial_income", "research_expense"),
    "eps": ("financial_income", "eps"),
    "diluted_eps": ("financial_income", "diluted_eps"),
    "eps_diluted": ("financial_income", "diluted_eps"),
    "interest_expense": ("financial_income", "interest_expense"),
    "interest_income": ("financial_income", "interest_income"),
    "non_operating_income": ("financial_income", "non_operating_income"),
    "non_operating_expense": ("financial_income", "non_operating_expense"),
    "fair_value_change_income": ("financial_income", "fair_value_change_income"),
    "invest_income": ("financial_income", "invest_income"),
    "invest_income_associates": ("financial_income", "invest_income"),
    "operate_net_income": ("financial_income", "operate_net_income"),
    "asset_impairment_loss": ("financial_income", "asset_impairment_loss"),
    "credit_impairment_loss": ("financial_income", "credit_impairment_loss"),
    "comprehensive_income": ("financial_income", "comprehensive_income"),
    "operating_revenue_yoy": ("financial_income", "operating_revenue_yoy"),
    "net_profit_yoy": ("financial_income", "net_profit_yoy"),
    "inc_revenue_yoy": ("financial_income", "operating_revenue_yoy"),
    "inc_total_revenue_yoy": ("financial_income", "operating_revenue_yoy"),
    "earnings": ("financial_income", "net_profit"),
    # Balance sheet
    "total_assets": ("financial_balance", "total_assets"),
    "current_assets": ("financial_balance", "current_assets"),
    "total_current_assets": ("financial_balance", "total_current_assets"),
    "non_current_assets": ("financial_balance", "total_non_current_assets"),
    "total_non_current_assets": ("financial_balance", "total_non_current_assets"),
    "total_liabilities": ("financial_balance", "total_liabilities"),
    "current_liabilities": ("financial_balance", "current_liabilities"),
    "total_current_liabilities": ("financial_balance", "total_current_liabilities"),
    "non_current_liabilities": ("financial_balance", "total_non_current_liabilities"),
    "total_non_current_liabilities": ("financial_balance", "total_non_current_liabilities"),
    "total_equity": ("financial_balance", "total_equity"),
    "equity_parent": ("financial_balance", "equity_parent"),
    "capital_reserve": ("financial_balance", "capital_reserve"),
    "surplus_reserve": ("financial_balance", "surplus_reserve"),
    "undistributed_profit": ("financial_balance", "undistributed_profit"),
    "cash_equivalents": ("financial_balance", "cash_equivalents"),
    "trading_financial_assets": ("financial_balance", "other_current_assets"),
    "long_term_debt": ("financial_balance", "long_term_debt"),
    "short_term_loan": ("financial_balance", "short_term_loan"),
    "bonds_payable": ("financial_balance", "bonds_payable"),
    "fixed_assets": ("financial_balance", "fixed_assets"),
    "notes_receivable": ("financial_balance", "notes_receivable"),
    "accounts_receivable": ("financial_balance", "accounts_receivable"),
    "inventory": ("financial_balance", "inventory"),
    "intangible_assets": ("financial_balance", "intangible_assets"),
    "accounts_payable": ("financial_balance", "accounts_payable"),
    "contract_liabilities": ("financial_balance", "contract_liabilities"),
    "deferred_tax_assets": ("financial_balance", "deferred_tax_assets"),
    "deferred_tax_liabilities": ("financial_balance", "deferred_tax_liabilities"),
    "goodwill": ("financial_balance", "goodwill"),
    "other_current_assets": ("financial_balance", "other_current_assets"),
    "total_shares": ("financial_balance", "total_shares"),
    # Cash flow statement
    "operating_cash_flow": ("financial_cashflow", "operating_cf"),
    "operating_cf": ("financial_cashflow", "operating_cf"),
    "investing_cf": ("financial_cashflow", "investing_cf"),
    "invest_cash_flow": ("financial_cashflow", "investing_cf"),
    "financing_cf": ("financial_cashflow", "financing_cf"),
    "net_increase_cash": ("financial_cashflow", "net_increase_cash"),
    "goods_service_cash": ("financial_cashflow", "goods_service_cash"),
    "goods_sale_and_service_render_cash": ("financial_cashflow", "goods_sale_cash"),
    "employee_cash": ("financial_cashflow", "employee_cash"),
    "tax_cash": ("financial_cashflow", "tax_cash"),
    "free_cash_flow": ("financial_cashflow", "free_cash_flow"),
    "capex": ("financial_cashflow", "capex"),
    "depreciation_amortization": ("financial_cashflow", "depreciation_amortization"),
    "depreciation": ("financial_cashflow", "depreciation_amortization"),
    "amortization": ("financial_cashflow", "depreciation_amortization"),
    "repay_debt_cash": ("financial_cashflow", "repay_debt_cash"),
    "dividend_interest_cash": ("financial_cashflow", "dividend_interest_cash"),
    "cash_dividend": ("financial_cashflow", "dividend_interest_cash"),
    "borrow_cash": ("financial_cashflow", "borrow_cash"),
}

_FUNDAMENTAL_FIELDS: dict[str, tuple[str, str]] = {
    f"fundamental.{k}": v
    for k, v in _FINANCIAL_RAW_FIELDS.items()
    if f"fundamental.{k}" not in _FUNDAMENTAL_VALUATION_FIELDS
}

_PIT_FIELDS: dict[str, tuple[str, str]] = {
    f"pit.{k}": v for k, v in _FINANCIAL_RAW_FIELDS.items()
}

_DERIVED_PIT_SPECS: frozenset[str] = frozenset(
    {
        "pit.roe",
        "pit.roa",
        "pit.bps",
        "pit.gross_profit_margin",
        "pit.net_profit_margin",
        "pit.current_ratio",
        "pit.quick_ratio",
        "pit.debt_to_asset",
        "pit.equity_multiplier",
        "pit.ebit",
        "pit.ebit_margin",
        "pit.ebitda",
        "pit.total_asset_turnover",
        "pit.inventory_turnover",
        "pit.receivables_turnover",
        "pit.eps_adjusted",
        "pit.eps_deducted",
        "pit.eps_kc",
        "pit.eps_weighted",
        "pit.eps_yoy",
        "pit.operating_profit_yoy",
        "pit.net_profit_cut_yoy",
        "fundamental.net_working_capital",
        "fundamental.net_debt",
        "fundamental.net_interest_expense",
        "fundamental.retained_earnings",
        "fundamental.operating_revenue_ttm",
        "fundamental.total_operating_revenue_ttm",
        "fundamental.operating_cost_ttm",
        "fundamental.gross_profit_ttm",
        "fundamental.operating_profit_ttm",
        "fundamental.total_profit_ttm",
        "fundamental.net_profit_ttm",
        "fundamental.np_parent_company_owners_ttm",
        "fundamental.net_operate_cash_flow_ttm",
        "fundamental.net_invest_cash_flow_ttm",
        "fundamental.net_finance_cash_flow_ttm",
        "fundamental.sale_expense_ttm",
        "fundamental.administration_expense_ttm",
        "fundamental.financial_expense_ttm",
        "fundamental.asset_impairment_loss_ttm",
        "fundamental.value_change_profit_ttm",
        "fundamental.goods_sale_and_service_render_cash_ttm",
        "fundamental.non_operating_net_profit_ttm",
        "fundamental.eps_ttm",
        "fundamental.net_profit_margin_pct",
        "fundamental.net_asset_per_share",
        "fundamental.net_assets_per_share",
        "fundamental.operating_revenue_per_share",
        "fundamental.operating_revenue_per_share_ttm",
        "fundamental.operating_profit_per_share",
        "fundamental.operating_profit_per_share_ttm",
        "fundamental.net_operate_cash_flow_per_share",
        "fundamental.cashflow_per_share_ttm",
        "fundamental.cash_and_equivalents_per_share",
        "fundamental.capital_reserve_fund_per_share",
        "fundamental.surplus_reserve_fund_per_share",
        "fundamental.retained_earnings_per_share",
        "fundamental.total_operating_cost_per_share",
        "fundamental.cash_flow_to_price_ratio",
        "fundamental.financial_liability",
        "fundamental.financial_assets",
        "fundamental.operating_assets",
        "fundamental.operating_liability",
        "fundamental.interest_carry_current_liability",
        "fundamental.interest_free_current_liability",
        "fundamental.non_recurring_gain_loss",
        "fundamental.revenue_quarterly",
        "fundamental.net_profit_quarterly",
        "fundamental.operating_profit_quarterly",
        "fundamental.earnings_quarterly",
        "fundamental.total_assets_quarterly",
        "fundamental.total_profit_growth_rate",
        "fundamental.net_asset_growth_rate",
        "fundamental.net_operate_cashflow_growth_rate",
        "fundamental.financing_cash_growth_rate",
        "fundamental.numerator",
        "fundamental.denominator",
        "fundamental.repurchase_amount",
    }
)

_MONEY_FLOW_FIELDS: dict[str, str] = {
    "money_flow.net_inflow": "net_inflow",
    "money_flow.large_net_inflow": "large_net_inflow",
    "money_flow.super_large_net_inflow": "super_large_net_inflow",
    "money_flow.small_net_inflow": "small_net_inflow",
    "money_flow.net_inflow_pct": "net_inflow_pct",
}

_INDUSTRY_FIELDS: dict[str, str] = {
    "industry.sw_l1": "industry_l1",
    "industry.industry": "industry",
    "industry.industry_code": "industry_code",
}

_MACRO_FIELDS: dict[str, tuple[str, str]] = {
    "macro.bond_yield_10y": ("bond_yield", "yield_cn_10y"),
    "macro.bond_yield_1y": ("bond_yield", "yield_cn_2y"),
    "macro.yield_spread_10_2": ("bond_yield", "yield_cn_spread_10_2"),
    "macro.gdp_yoy": ("bond_yield", "cn_gdp_yoy"),
    "macro.usd_cny": ("currency_exchange_rate", "usd_cny"),
    "macro.cpi_yoy": ("macro_series", "cpi_yoy"),
    "macro.cpi_mom": ("macro_series", "cpi_mom"),
    "macro.ppi_yoy": ("macro_series", "ppi_yoy"),
    "macro.m1_yoy": ("macro_series", "m1_yoy"),
    "macro.m2_yoy": ("macro_series", "m2_yoy"),
    "macro.shibor_overnight": ("macro_series", "shibor_overnight"),
    "macro.shibor_1w": ("macro_series", "shibor_1w"),
    "macro.shibor_3m": ("macro_series", "shibor_3m"),
    "macro.pmi_manufacturing": ("macro_series", "pmi_manufacturing"),
    "macro.pmi_non_manufacturing": ("macro_series", "pmi_non_manufacturing"),
    "macro.social_financing_yoy": ("macro_series", "social_financing_yoy"),
    "macro.export_yoy": ("foreign_trade", "export_yoy"),
    "macro.import_yoy": ("foreign_trade", "import_yoy"),
    "macro.trade_balance": ("foreign_trade", "trade_balance"),
}

_BLOCK_TRADE_FIELDS: dict[str, str] = {
    "block_trade.count": "trade_count",
    "block_trade.premium_rate": "premium_rate",
    "block_trade.volume": "volume",
    "block_trade.amount": "amount",
}

_LHB_FIELDS: dict[str, str] = {
    "lhb.buy_amount": "buy_amount",
    "lhb.sell_amount": "sell_amount",
    "lhb.net_amount": "net_amount",
    "lhb.total_amount": "total_amount",
    "lhb.appearances": "appearances",
    "lhb.inst_net_amount": "inst_net_amount",
    "lhb.inst_buy_amount": "inst_buy_amount",
    "lhb.inst_top3_buy_amount": "inst_top3_buy_amount",
    "lhb.retail_net_amount": "retail_net_amount",
}

_MARGIN_FIELDS: dict[str, str] = {
    "margin.balance": "margin_balance",
    "margin.buy": "margin_buy",
    "margin.repay": "margin_repay",
}

_NORTHBOUND_FIELDS: dict[str, str] = {
    "northbound.hold_shares": "holding_shares",
    "northbound.hold_amount": "hold_amount",
    "northbound.market_net_inflow": "market_net_inflow",
}

_SHAREHOLDER_FIELDS: dict[str, str] = {
    "shareholder.num_shareholders": "num_shareholders",
    "shareholder.num_shareholders_change": "num_shareholders_change",
    "shareholder.num_shareholders_change_pct": "num_shareholders_change_pct",
    "shareholder.count_change_pct": "num_shareholders_change_pct",
    "shareholder.avg_hold_shares": "avg_hold_shares",
    "shareholder.total_shares": "total_shares",
    "shareholder.top3_hold_ratio": "top3_hold_ratio",
    "shareholder.top10_hhi": "top10_hhi",
    "shareholder.inst_hold_ratio": "inst_hold_ratio",
    "shareholder.inst_count": "inst_count",
}

_ANALYST_FIELDS: dict[str, str] = {
    "analyst.eps_mean": "eps_mean",
    "analyst.forecast_eps_mean": "eps_mean",
    "analyst.num_analysts": "num_analysts",
    "analyst.forecast_num_analysts": "num_analysts",
    "analyst.rating_score": "rating_score",
    "analyst.target_price": "target_price",
    "analyst.eps_max": "eps_max",
    "analyst.eps_min": "eps_min",
    "analyst.eps_mean_fy1": "eps_mean_fy1",
    "analyst.eps_mean_fy2": "eps_mean_fy2",
    "analyst.eps_next_year_mean": "eps_next_year_mean",
    "analyst.report_count": "report_count",
}

_EVENT_FIELDS: dict[str, str] = {
    "event.audit_opinion_type": "audit_opinion_type",
    "event.audit_opinion": "audit_opinion",
    "event.performance_forecast_change_ratio_lower": "change_ratio_lower",
    "event.performance_forecast_change_ratio_upper": "change_ratio_upper",
    "event.forecast_change_lower": "change_ratio_lower",
    "event.forecast_change_upper": "change_ratio_upper",
    "event.performance_forecast_net_profit_lower": "net_profit_lower",
    "event.performance_forecast_net_profit_upper": "net_profit_upper",
    "event.restricted_release_market_value": "release_market_value",
    "event.restricted_release_mv": "release_market_value",
    "event.restricted_release_ratio": "release_ratio",
    "event.restricted_release_shares": "release_shares",
    "event.pledge_ratio": "pledge_ratio",
    "event.repurchase_amount": "repurchase_amount",
    "event.insider_buy_amount": "insider_buy_amount",
    "event.insider_sell_amount": "insider_sell_amount",
    "event.insider_net_amount": "insider_net_amount",
    "event.announcement_count": "announcement_count",
    "event.contract_revenue_ratio": "contract_revenue_ratio",
}

_CROSS_ASSET_FIELDS: frozenset[str] = frozenset(
    {
        "cross_asset.gold_price",
        "cross_asset.gold_change_pct",
        "cross_asset.oil_price",
        "cross_asset.crude_oil_change_pct",
        "cross_asset.hs300_close",
        "cross_asset.hs300_pe",
        "cross_asset.csi1000_close",
        "cross_asset.index_dividend_yield",
        "cross_asset.ah_premium",
        "cross_asset.qvix_300etf",
        "cross_asset.industry_close",
        "cross_asset.industry_change_pct",
        "cross_asset.industry_amount",
        "cross_asset.super_large_net_inflow",
        "cross_asset.margin_balance",
        "cross_asset.dragon_tiger_count",
        "cross_asset.limit_up_count",
        "cross_asset.limit_down_count",
    }
)

_CB_FIELDS: dict[str, str] = {
    "cb.close": "close",
    "cb.conversion_premium": "conversion_premium",
    "cb.conversion_value": "conversion_value",
    "cb.bond_value": "bond_value",
    "cb.bond_ytm": "bond_ytm",
    "cb.balance": "balance",
    "cb.convert_price": "convert_price",
    "cb.underlying_close": "underlying_close",
}

_FUTURES_FIELDS: dict[str, str] = {
    "futures.close": "close",
    "futures.settle": "settle",
    "futures.open_interest": "open_interest",
}

_ATTENTION_FIELDS: dict[str, str] = {
    "attention.institution_participation": "institution_participation",
    "attention.stock_attention_index": "stock_attention_index",
}

_NEWS_FIELDS: dict[str, str] = {
    "news.sentiment_mean": "sentiment_mean",
    "news.sentiment_std": "sentiment_std",
    "news.volume": "news_volume",
    "news.positive_ratio": "positive_ratio",
    "news.sentiment_zscore": "sentiment_zscore",
    "news.source_count": "source_count",
    "news.concept_heat": "concept_heat",
    "news.concept_sentiment": "concept_sentiment",
    "news.hot_rank": "hot_rank",
    "news.policy_keyword_hit": "policy_keyword_hit",
    "news.qa_sentiment": "qa_sentiment",
}

_ESG_FIELDS: tuple[str, ...] = (
    "esg.score",
    "esg.env_score",
    "esg.social_score",
    "esg.gov_score",
    "esg.sina_score",
    "esg.msci_score",
    "esg.rft_score",
    "esg.zd_score",
    "esg.hz_score",
)

_LLM_FIELDS: tuple[str, ...] = (
    "llm.ai_earn_continuation",
    "llm.ai_earn_grade_id",
    "llm.ai_earn_surprise",
    "llm.ai_earn_undertraded",
    "llm.ai_flow_crowding_risk",
    "llm.ai_flow_fragility_risk",
    "llm.ai_flow_quality",
    "llm.ai_flow_regime_id",
    "llm.ai_flow_source_quality",
    "llm.ai_flow_stability",
    "llm.ai_flow_structure_health",
    "llm.ai_foren_band_id",
    "llm.ai_foren_fq",
    "llm.ai_foren_fragility",
    "llm.ai_foren_goodwill_risk",
    "llm.ai_foren_gv",
    "llm.ai_foren_ocf_risk",
    "llm.ai_foren_pledge_risk",
    "llm.ai_foren_receivables_risk",
    "llm.ai_reg_confidence",
    "llm.ai_reg_earnings_prob",
    "llm.ai_reg_liquidity_prob",
    "llm.ai_reg_policy_prob",
    "llm.ai_reg_riskoff_prob",
    "llm.ai_reg_shock_prob",
    "llm.ai_reg_state_id",
    "llm.ai_val_confidence",
    "llm.ai_val_upside_pct",
    "llm.announcement_impact",
    "llm.forecast_impact",
    "llm.news_sentiment",
    "llm.qa_evasion",
    "llm.qa_sentiment",
)


def _safe_div(num: pd.DataFrame, den: pd.DataFrame) -> pd.DataFrame:
    return num.div(den.replace(0.0, np.nan))


def compute_derived_financial_panel(
    reference: str,
    loader: Callable[[str], pd.DataFrame],
) -> pd.DataFrame:
    """Compute a derived strict-PIT financial ratio or per-share panel from base panels."""
    if reference == "pit.roe":
        return _safe_div(loader("pit.net_profit"), loader("pit.total_equity"))
    if reference == "pit.roa":
        return _safe_div(loader("pit.net_profit"), loader("pit.total_assets"))
    if reference == "pit.bps":
        return _safe_div(loader("pit.equity_parent"), loader("pit.total_shares"))
    if reference == "pit.gross_profit_margin":
        rev = loader("pit.operating_revenue")
        return _safe_div(rev - loader("pit.operating_cost"), rev)
    if reference in ("pit.net_profit_margin", "fundamental.net_profit_margin_pct"):
        ratio = _safe_div(loader("pit.net_profit"), loader("pit.operating_revenue"))
        return ratio * 100.0 if reference.endswith("_pct") else ratio
    if reference == "pit.current_ratio":
        return _safe_div(loader("pit.current_assets"), loader("pit.current_liabilities"))
    if reference == "pit.quick_ratio":
        return _safe_div(
            loader("pit.current_assets") - loader("pit.inventory").fillna(0.0),
            loader("pit.current_liabilities"),
        )
    if reference == "pit.debt_to_asset":
        return _safe_div(loader("pit.total_liabilities"), loader("pit.total_assets"))
    if reference == "pit.equity_multiplier":
        return _safe_div(loader("pit.total_assets"), loader("pit.total_equity"))
    if reference == "pit.ebit":
        return loader("pit.total_profit") + loader("pit.interest_expense").fillna(0.0)
    if reference == "pit.ebit_margin":
        return _safe_div(
            compute_derived_financial_panel("pit.ebit", loader),
            loader("pit.operating_revenue"),
        )
    if reference == "pit.ebitda":
        return (
            compute_derived_financial_panel("pit.ebit", loader)
            + loader("pit.depreciation_amortization").fillna(0.0)
        )
    if reference == "pit.total_asset_turnover":
        return _safe_div(loader("pit.operating_revenue"), loader("pit.total_assets"))
    if reference == "pit.inventory_turnover":
        return _safe_div(loader("pit.operating_cost"), loader("pit.inventory"))
    if reference == "pit.receivables_turnover":
        return _safe_div(loader("pit.operating_revenue"), loader("pit.accounts_receivable"))
    if reference in ("pit.eps_adjusted", "pit.eps_deducted", "pit.eps_kc"):
        return _safe_div(loader("pit.net_profit_cut"), loader("pit.total_shares"))
    if reference == "pit.eps_weighted":
        return loader("pit.eps")
    if reference == "pit.eps_yoy":
        return loader("pit.eps").pct_change(252)
    if reference == "pit.operating_profit_yoy":
        return loader("pit.operating_profit").pct_change(252)
    if reference == "pit.net_profit_cut_yoy":
        return loader("pit.net_profit_cut").pct_change(252)
    if reference == "fundamental.net_working_capital":
        return loader("fundamental.current_assets") - loader("fundamental.current_liabilities")
    if reference == "fundamental.net_debt":
        debt = (
            loader("fundamental.short_term_loan").fillna(0.0)
            + loader("fundamental.long_term_debt").fillna(0.0)
            + loader("fundamental.bonds_payable").fillna(0.0)
        )
        return debt - loader("fundamental.cash_equivalents").fillna(0.0)
    if reference == "fundamental.net_interest_expense":
        return (
            loader("fundamental.interest_expense").fillna(0.0)
            - loader("pit.interest_income").fillna(0.0)
        )
    if reference == "fundamental.retained_earnings":
        return (
            loader("pit.surplus_reserve").fillna(0.0)
            + loader("pit.undistributed_profit").fillna(0.0)
        )
    if reference == "fundamental.gross_profit_ttm":
        return loader("fundamental.revenue") - loader("fundamental.operating_cost")
    if reference in (
        "fundamental.operating_revenue_ttm",
        "fundamental.total_operating_revenue_ttm",
        "fundamental.revenue_quarterly",
    ):
        return loader("fundamental.revenue")
    if reference == "fundamental.operating_cost_ttm":
        return loader("fundamental.operating_cost")
    if reference in ("fundamental.operating_profit_ttm", "fundamental.operating_profit_quarterly"):
        return loader("fundamental.operating_profit")
    if reference == "fundamental.total_profit_ttm":
        return loader("fundamental.total_profit")
    if reference in (
        "fundamental.net_profit_ttm",
        "fundamental.net_profit_quarterly",
        "fundamental.earnings_quarterly",
    ):
        return loader("fundamental.net_profit")
    if reference == "fundamental.np_parent_company_owners_ttm":
        return loader("fundamental.net_profit_parent")
    if reference == "fundamental.net_operate_cash_flow_ttm":
        return loader("fundamental.operating_cash_flow")
    if reference == "fundamental.net_invest_cash_flow_ttm":
        return loader("pit.investing_cf")
    if reference == "fundamental.net_finance_cash_flow_ttm":
        return loader("pit.financing_cf")
    if reference == "fundamental.sale_expense_ttm":
        return loader("pit.sale_expense")
    if reference == "fundamental.administration_expense_ttm":
        return loader("pit.admin_expense")
    if reference == "fundamental.financial_expense_ttm":
        return loader("pit.financial_expense")
    if reference == "fundamental.asset_impairment_loss_ttm":
        return loader("pit.asset_impairment_loss")
    if reference == "fundamental.value_change_profit_ttm":
        return loader("pit.fair_value_change_income")
    if reference == "fundamental.goods_sale_and_service_render_cash_ttm":
        return loader("fundamental.goods_sale_and_service_render_cash")
    if reference == "fundamental.non_operating_net_profit_ttm":
        return (
            loader("pit.non_operating_income").fillna(0.0)
            - loader("pit.non_operating_expense").fillna(0.0)
        )
    if reference == "fundamental.eps_ttm":
        return loader("fundamental.eps")
    if reference in ("fundamental.net_asset_per_share", "fundamental.net_assets_per_share"):
        return _safe_div(loader("fundamental.total_equity"), loader("fundamental.total_shares"))
    if reference in (
        "fundamental.operating_revenue_per_share",
        "fundamental.operating_revenue_per_share_ttm",
    ):
        return _safe_div(loader("fundamental.revenue"), loader("fundamental.total_shares"))
    if reference in (
        "fundamental.operating_profit_per_share",
        "fundamental.operating_profit_per_share_ttm",
    ):
        return _safe_div(loader("fundamental.operating_profit"), loader("fundamental.total_shares"))
    if reference in (
        "fundamental.net_operate_cash_flow_per_share",
        "fundamental.cashflow_per_share_ttm",
    ):
        return _safe_div(loader("fundamental.operating_cash_flow"), loader("fundamental.total_shares"))
    if reference == "fundamental.cash_and_equivalents_per_share":
        return _safe_div(loader("fundamental.cash_equivalents"), loader("fundamental.total_shares"))
    if reference == "fundamental.capital_reserve_fund_per_share":
        return _safe_div(loader("pit.capital_reserve"), loader("fundamental.total_shares"))
    if reference == "fundamental.surplus_reserve_fund_per_share":
        return _safe_div(loader("pit.surplus_reserve"), loader("fundamental.total_shares"))
    if reference == "fundamental.retained_earnings_per_share":
        return _safe_div(
            compute_derived_financial_panel("fundamental.retained_earnings", loader),
            loader("fundamental.total_shares"),
        )
    if reference == "fundamental.total_operating_cost_per_share":
        return _safe_div(loader("pit.total_operating_cost"), loader("fundamental.total_shares"))
    if reference == "fundamental.cash_flow_to_price_ratio":
        return _safe_div(loader("fundamental.operating_cash_flow"), loader("valuation.market_cap"))
    if reference == "fundamental.financial_liability":
        return (
            loader("fundamental.short_term_loan").fillna(0.0)
            + loader("fundamental.long_term_debt").fillna(0.0)
            + loader("fundamental.bonds_payable").fillna(0.0)
        )
    if reference == "fundamental.financial_assets":
        return loader("fundamental.cash_equivalents").fillna(0.0)
    if reference == "fundamental.operating_assets":
        return (
            loader("fundamental.total_assets")
            - loader("fundamental.cash_equivalents").fillna(0.0)
        )
    if reference == "fundamental.operating_liability":
        return (
            loader("fundamental.total_liabilities")
            - compute_derived_financial_panel("fundamental.financial_liability", loader)
        )
    if reference == "fundamental.interest_carry_current_liability":
        return loader("fundamental.short_term_loan").fillna(0.0)
    if reference == "fundamental.interest_free_current_liability":
        return (
            loader("fundamental.current_liabilities")
            - loader("fundamental.short_term_loan").fillna(0.0)
        )
    if reference == "fundamental.non_recurring_gain_loss":
        return loader("fundamental.net_profit") - loader("fundamental.adjusted_net_profit")
    if reference == "fundamental.total_assets_quarterly":
        return loader("fundamental.total_assets")
    if reference == "fundamental.total_profit_growth_rate":
        return loader("fundamental.total_profit").pct_change(252)
    if reference == "fundamental.net_asset_growth_rate":
        return loader("fundamental.total_equity").pct_change(252)
    if reference == "fundamental.net_operate_cashflow_growth_rate":
        return loader("fundamental.operating_cash_flow").pct_change(252)
    if reference == "fundamental.financing_cash_growth_rate":
        return loader("pit.financing_cf").pct_change(252)
    if reference == "fundamental.numerator":
        return loader("fundamental.net_profit")
    if reference == "fundamental.denominator":
        return loader("valuation.market_cap")
    if reference == "fundamental.repurchase_amount":
        return loader("event.repurchase_amount")
    raise UnsupportedReferenceError(f"Unsupported derived financial reference: {reference!r}")


class QDataPanelProvider(PanelProvider):
    """Adapt one committed qdata snapshot to factor-compute panels."""

    def __init__(
        self,
        client,
        *,
        instruments: Sequence[str] = (),
        strict: bool = True,
        price_adjustment: Literal["hfq", "qfq", "none"] = "hfq",
    ) -> None:
        if price_adjustment not in {"hfq", "qfq", "none"}:
            raise ValueError(
                f"price_adjustment must be 'hfq', 'qfq', or 'none'; got {price_adjustment!r}"
            )
        snapshot_id = client.resolved_snapshot_id
        if not snapshot_id:
            raise QDataProviderError("qdata has no committed snapshot")
        self.snapshot_id = snapshot_id
        self.client = client.snapshot(snapshot_id)
        self.instruments = tuple(str(value) for value in instruments)
        self.strict = strict
        self.price_adjustment = price_adjustment

    @classmethod
    def from_root(
        cls,
        root: str | Path,
        *,
        snapshot: str = "latest",
        instruments: Sequence[str] = (),
        strict: bool = True,
        price_adjustment: Literal["hfq", "qfq", "none"] = "hfq",
    ) -> QDataPanelProvider:
        from qdata import open_client

        return cls(
            open_client(root, snapshot=snapshot),
            instruments=instruments,
            strict=strict,
            price_adjustment=price_adjustment,
        )

    @property
    def supported_references(self) -> tuple[str, ...]:
        return tuple(
            dict.fromkeys(
                (
                    *_DAILY_FIELDS,
                    *_DERIVED_DAILY_FIELDS,
                    *_VALUATION_FIELDS,
                    *_FUNDAMENTAL_VALUATION_FIELDS,
                    *_FUNDAMENTAL_FIELDS,
                    *_PIT_FIELDS,
                    *_DERIVED_PIT_SPECS,
                    *_MONEY_FLOW_FIELDS,
                    *_INDUSTRY_FIELDS,
                    *_MACRO_FIELDS,
                    *_BLOCK_TRADE_FIELDS,
                    *_LHB_FIELDS,
                    *_MARGIN_FIELDS,
                    *_NORTHBOUND_FIELDS,
                    *_SHAREHOLDER_FIELDS,
                    *_ANALYST_FIELDS,
                    *_EVENT_FIELDS,
                    *_CROSS_ASSET_FIELDS,
                    *_CB_FIELDS,
                    *_FUTURES_FIELDS,
                    *_ATTENTION_FIELDS,
                    *_NEWS_FIELDS,
                )
            )
        )

    def load(
        self,
        reference: str,
        start: str | None,
        end: str | None,
        lookback: int,
    ) -> pd.DataFrame:
        if reference == "daily.returns":
            close = self.load("daily.close", start, end, lookback + 1)
            return close.pct_change()
        if reference == "daily.change":
            close = self.load("daily.close", start, end, lookback)
            pre_close = self.load("daily.pre_close", start, end, lookback)
            return close - pre_close
        if reference == "daily.change_pct":
            close = self.load("daily.close", start, end, lookback)
            pre_close = self.load("daily.pre_close", start, end, lookback)
            return _safe_div(close - pre_close, pre_close) * 100.0
        if reference in _DAILY_FIELDS:
            return self._load_daily(reference, start, end, lookback)
        if reference in _VALUATION_FIELDS:
            return self._load_valuation(reference, start, end)
        if reference in _FUNDAMENTAL_VALUATION_FIELDS:
            return self._load_valuation(
                reference,
                start,
                end,
                value_field=_FUNDAMENTAL_VALUATION_FIELDS[reference],
            )
        if reference in _FUNDAMENTAL_FIELDS:
            return self._load_fundamental(reference, start, end, mapping=_FUNDAMENTAL_FIELDS)
        if reference in _PIT_FIELDS:
            return self._load_fundamental(reference, start, end, mapping=_PIT_FIELDS)
        if reference in _DERIVED_PIT_SPECS:
            return compute_derived_financial_panel(
                reference,
                lambda ref: self.load(ref, start, end, lookback),
            )
        if reference in _MONEY_FLOW_FIELDS:
            return self._load_dated_panel("money_flow", _MONEY_FLOW_FIELDS[reference], start, end, lookback)
        if reference in _BLOCK_TRADE_FIELDS:
            return self._load_dated_panel("block_trade", _BLOCK_TRADE_FIELDS[reference], start, end, lookback)
        if reference in _MARGIN_FIELDS:
            return self._load_dated_panel("margin_trading", _MARGIN_FIELDS[reference], start, end, lookback)
        if reference in _NEWS_FIELDS:
            return self._load_dated_panel("news_sentiment_daily", _NEWS_FIELDS[reference], start, end, lookback)
        raise UnsupportedReferenceError(
            f"No qdata mapping for factor input {reference!r}; add it to the governed mapping first"
        )

    def _load_daily(self, reference: str, start: str | None, end: str | None, lookback: int):
        dates = self._calendar_dates()
        query_start = self._warmup_start(start, dates, lookback)
        value_field = _DAILY_FIELDS[reference]
        if value_field == "volume" and self.price_adjustment != "none":
            raw_frame = self._query_frame(
                "stock_daily",
                columns=("symbol", "date", "volume", "close"),
                start=query_start,
                end=end,
                adjustment="none",
                require_complete=True,
            )
            adj_frame = self._query_frame(
                "stock_daily",
                columns=("symbol", "date", "close"),
                start=query_start,
                end=end,
                adjustment=self.price_adjustment,
                require_complete=True,
            )
            raw_vol = _pivot(raw_frame, date_field="date", value_field="volume", instruments=self.instruments)
            raw_close = _pivot(raw_frame, date_field="date", value_field="close", instruments=self.instruments)
            adj_close = _pivot(adj_frame, date_field="date", value_field="close", instruments=self.instruments)
            adj_close = adj_close.reindex_like(raw_vol)
            raw_close = raw_close.reindex_like(raw_vol)
            adj_ratio = adj_close.div(raw_close.where(raw_close > 0.0))
            adj_ratio = adj_ratio.where(np.isfinite(adj_ratio) & (adj_ratio > 0.0), 1.0)
            return raw_vol.div(adj_ratio)
        frame = self._query_frame(
            "stock_daily",
            columns=("symbol", "date", value_field),
            start=query_start,
            end=end,
            adjustment=(
                self.price_adjustment
                if value_field in {"open", "high", "low", "close", "pre_close"}
                else "none"
            ),
            require_complete=True,
        )
        return _pivot(frame, date_field="date", value_field=value_field, instruments=self.instruments)

    def _load_dated_panel(
        self,
        dataset: str,
        value_field: str,
        start: str | None,
        end: str | None,
        lookback: int,
    ) -> pd.DataFrame:
        dates = self._calendar_dates()
        query_start = self._warmup_start(start, dates, lookback)
        frame = self._query_frame(
            dataset,
            columns=("symbol", "date", value_field),
            start=query_start,
            end=end,
            adjustment="none",
            require_complete=False,
        )
        return _pivot(frame, date_field="date", value_field=value_field, instruments=self.instruments)

    def _load_valuation(
        self,
        reference: str,
        start: str | None,
        end: str | None,
        *,
        value_field: str | None = None,
    ):
        value_field = value_field or _VALUATION_FIELDS[reference]
        frame = self._query_frame(
            "stock_valuation",
            columns=("symbol", "date", "pub_date", value_field),
            start=start,
            end=end,
            all_revisions=True,
            require_complete=True,
        )
        evaluation_dates = self._evaluation_dates(start, end, frame)
        return _as_of_panel(
            frame,
            value_field=value_field,
            evaluation_dates=evaluation_dates,
            instruments=self.instruments,
            require_published=True,
        )

    def _load_fundamental(
        self,
        reference: str,
        start: str | None,
        end: str | None,
        *,
        mapping: dict[str, tuple[str, str]] | None = None,
    ):
        source_map = mapping or _FUNDAMENTAL_FIELDS
        dataset, value_field = source_map[reference]
        if start is None or end is None:
            raise QDataProviderError(
                f"Point-in-time financial input {reference!r} requires both start and end"
            )
        history_start = (pd.Timestamp(start) - pd.Timedelta(days=365 * 5)).strftime("%Y-%m-%d")
        frame = self._query_frame(
            dataset,
            columns=("symbol", "report_date", "pub_date", "report_type", value_field),
            start=history_start,
            end=end,
            all_revisions=True,
            require_complete=False,
        )
        evaluation_dates = self._evaluation_dates(start, end, frame)
        return _as_of_panel(
            frame,
            value_field=value_field,
            evaluation_dates=evaluation_dates,
            instruments=self.instruments,
            date_field="report_date",
            require_published=True,
        )

    def _query_frame(
        self,
        dataset: str,
        *,
        columns: Sequence[str],
        start: str | None = None,
        end: str | None = None,
        adjustment: str = "none",
        all_revisions: bool = False,
        require_complete: bool,
    ) -> pd.DataFrame:
        from qdata import DataQuery

        result = self.client.query(
            DataQuery(
                dataset,
                instruments=self.instruments,
                start=start,
                end=end,
                columns=tuple(columns),
                snapshot_id=self.snapshot_id,
                adjustment=adjustment,
                all_revisions=all_revisions,
            )
        )
        result.raise_for_failure()
        if require_complete and self.strict:
            result.require_complete()
        frame = result.to_pandas()
        if frame.empty:
            raise QDataProviderError(
                f"qdata returned no rows for dataset={dataset!r}, range=({start!r}, {end!r})"
            )
        return frame

    def _calendar_dates(self) -> pd.DatetimeIndex:
        from qdata import DataQuery

        result = self.client.query(
            DataQuery(
                "trading_calendar",
                columns=("date", "is_trading_day", "fetch_date"),
                snapshot_id=self.snapshot_id,
            )
        )
        result.raise_for_failure()
        frame = result.to_pandas()
        if frame.empty:
            if self.strict:
                raise QDataProviderError("qdata snapshot has no trading calendar")
            return pd.DatetimeIndex([])
        if "fetch_date" in frame.columns:
            frame["fetch_date"] = pd.to_datetime(frame["fetch_date"], errors="coerce")
            frame = (
                frame.sort_values(["date", "fetch_date"], kind="mergesort")
                .drop_duplicates("date", keep="last")
            )
        else:
            frame = frame.drop_duplicates("date", keep="last")
        dates = pd.to_datetime(
            frame.loc[frame["is_trading_day"].astype("boolean").fillna(False), "date"],
            errors="coerce",
        ).dropna()
        return pd.DatetimeIndex(sorted(dates.unique()))

    def _evaluation_dates(
        self,
        start: str | None,
        end: str | None,
        frame: pd.DataFrame,
    ) -> pd.DatetimeIndex:
        dates = self._calendar_dates()
        if len(dates) == 0:
            date_field = "date" if "date" in frame.columns else "report_date"
            dates = pd.DatetimeIndex(pd.to_datetime(frame[date_field], errors="coerce").dropna().unique())
        if start is not None:
            dates = dates[dates >= pd.Timestamp(start)]
        if end is not None:
            dates = dates[dates <= pd.Timestamp(end)]
        if len(dates) == 0:
            raise QDataProviderError(f"qdata has no evaluation dates in range=({start!r}, {end!r})")
        return dates

    @staticmethod
    def _warmup_start(
        start: str | None,
        calendar_dates: pd.DatetimeIndex,
        lookback: int,
    ) -> str | None:
        if start is None or lookback <= 0 or len(calendar_dates) == 0:
            return start
        prior = calendar_dates[calendar_dates < pd.Timestamp(start)]
        if len(prior) == 0:
            return start
        return prior[max(0, len(prior) - lookback)].strftime("%Y-%m-%d")


def _pivot(
    frame: pd.DataFrame,
    *,
    date_field: str,
    value_field: str,
    instruments: Sequence[str],
) -> pd.DataFrame:
    required = {"symbol", date_field, value_field}
    missing = required - set(frame.columns)
    if missing:
        raise QDataProviderError(f"qdata panel is missing columns: {sorted(missing)}")
    data = frame.copy()
    data[date_field] = pd.to_datetime(data[date_field], errors="coerce")
    data = data.dropna(subset=["symbol", date_field])
    data["symbol"] = data["symbol"].astype(str)
    if instruments:
        data = data.loc[data["symbol"].isin({str(value) for value in instruments})]
    if data.duplicated([date_field, "symbol"]).any():
        raise QDataProviderError(
            f"qdata returned duplicate observations for {date_field!r}/{value_field!r}"
        )
    panel = data.pivot(index=date_field, columns="symbol", values=value_field)
    panel.index.name = None
    panel.columns.name = None
    return panel.sort_index().sort_index(axis=1)


def _to_ns_int64(values: pd.Index | pd.Series) -> np.ndarray:
    """Convert dates to timezone-naive nanosecond epoch int64 regardless of input resolution."""
    dt = pd.to_datetime(values, errors="coerce")
    if isinstance(dt, pd.Series):
        if dt.dt.tz is not None:
            dt = dt.dt.tz_convert("UTC").dt.tz_localize(None)
        return dt.astype("datetime64[ns]").astype("int64").to_numpy(dtype=np.int64)
    if dt.tz is not None:
        dt = dt.tz_convert("UTC").tz_localize(None)
    return np.asarray(dt.astype("datetime64[ns]").astype("int64"), dtype=np.int64)


def _as_of_panel(
    frame: pd.DataFrame,
    *,
    value_field: str,
    evaluation_dates: pd.DatetimeIndex,
    instruments: Sequence[str],
    date_field: str = "date",
    require_published: bool,
) -> pd.DataFrame:
    """Strict point-in-time panel alignment using vectorized searchsorted per symbol."""
    required = {"symbol", date_field, "pub_date", value_field}
    missing = required - set(frame.columns)
    if missing:
        raise QDataProviderError(f"qdata PIT panel is missing columns: {sorted(missing)}")
    data = frame.loc[:, ["symbol", date_field, "pub_date", value_field]].copy()
    data[date_field] = pd.to_datetime(data[date_field], errors="coerce")
    data["pub_date"] = pd.to_datetime(data["pub_date"], errors="coerce")
    data["symbol"] = data["symbol"].astype(str)
    if instruments:
        data = data.loc[data["symbol"].isin({str(value) for value in instruments})]
    if require_published and data["pub_date"].notna().sum() == 0:
        raise QDataProviderError(f"qdata PIT field {value_field!r} has no publication dates")

    symbols = list(dict.fromkeys(str(s) for s in instruments)) if instruments else sorted(data["symbol"].dropna().unique())
    sym_to_col = {s: i for i, s in enumerate(symbols)}
    valid = data.dropna(subset=[date_field, "pub_date", value_field])
    eval_ns = _to_ns_int64(evaluation_dates)
    n_eval = len(eval_ns)
    n_syms = len(symbols)
    out_mat = np.full((n_eval, n_syms), np.nan, dtype=np.float64)

    if not valid.empty and n_eval > 0 and n_syms > 0:
        v_all = pd.to_numeric(valid[value_field], errors="coerce").to_numpy(dtype=np.float64)
        fin_mask = np.isfinite(v_all)
        if np.any(fin_mask):
            sym_codes = valid["symbol"].map(sym_to_col).to_numpy(dtype=np.float64)
            keep = fin_mask & np.isfinite(sym_codes)
            if np.any(keep):
                sc = sym_codes[keep].astype(np.int64)
                d_ns = _to_ns_int64(valid[date_field])[keep]
                p_ns = _to_ns_int64(valid["pub_date"])[keep]
                eff_all = np.maximum(d_ns, p_ns)
                val_all = v_all[keep]

                order = np.lexsort((p_ns, d_ns, eff_all, sc))
                sc = sc[order]
                eff_all = eff_all[order]
                d_ns = d_ns[order]
                p_ns = p_ns[order]
                val_all = val_all[order]

                splits = np.flatnonzero(np.diff(sc)) + 1
                starts = np.concatenate(([0], splits))
                ends = np.concatenate((splits, [len(sc)]))

                for s0, s1 in zip(starts, ends):
                    col_idx = int(sc[s0])
                    eff = eff_all[s0:s1]
                    d_arr = d_ns[s0:s1]
                    v_arr = val_all[s0:s1]
                    if s1 - s0 == 1:
                        eff_np = eff
                        val_np = v_arr
                    elif np.all(d_arr[1:] >= d_arr[:-1]) and np.all(eff[1:] > eff[:-1]):
                        # Fast path (99%+ of stocks): strictly increasing eff & non-decreasing report_date
                        eff_np = eff
                        val_np = v_arr
                    else:
                        p_arr = p_ns[s0:s1]
                        win_eff: list[int] = []
                        win_val: list[float] = []
                        best_d = -1
                        best_p = -1
                        for k in range(len(eff)):
                            d_i = int(d_arr[k])
                            p_i = int(p_arr[k])
                            if (d_i > best_d) or (d_i == best_d and p_i >= best_p):
                                best_d = d_i
                                best_p = p_i
                                e_i = int(eff[k])
                                if win_eff and win_eff[-1] == e_i:
                                    win_val[-1] = float(v_arr[k])
                                else:
                                    win_eff.append(e_i)
                                    win_val.append(float(v_arr[k]))
                        if not win_eff:
                            continue
                        eff_np = np.asarray(win_eff, dtype=np.int64)
                        val_np = np.asarray(win_val, dtype=np.float64)

                    idx = np.searchsorted(eff_np, eval_ns, side="right") - 1
                    mask = idx >= 0
                    if np.any(mask):
                        out_mat[mask, col_idx] = val_np[idx[mask]]

    output = pd.DataFrame(out_mat, index=evaluation_dates, columns=symbols, dtype=float)
    output.columns.name = None
    return output


__all__ = [
    "QDataPanelProvider",
    "QDataProviderError",
    "UnsupportedReferenceError",
    "compute_derived_financial_panel",
]
