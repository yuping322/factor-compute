"""qdata-backed panel provider for the factor-compute boundary (v6 full-catalog).

The factor package deliberately keeps qdata optional at import time.  qdata is
imported only when a provider is constructed or a panel is loaded, so the pure
factor runtime remains usable with in-memory panels and other providers.
"""

from __future__ import annotations

import json
import os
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
    "macro.bond_yield_1y": ("bond_yield", "yield_cn_1y"),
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


_CONSOLIDATED_REPORT_TYPES: frozenset[str] = frozenset(
    {"1", "1.0", "408001000", "合并报表"}
)


def _safe_div(num: pd.DataFrame, den: pd.DataFrame) -> pd.DataFrame:
    return num.div(den.replace(0.0, np.nan))


def _nan_sum(*panels: pd.DataFrame) -> pd.DataFrame:
    """Elementwise sum across panels that preserves NaN where all inputs are NaN."""
    if not panels:
        raise ValueError("_nan_sum requires at least one panel")
    idx = panels[0].index
    cols = panels[0].columns
    for p in panels[1:]:
        idx = idx.union(p.index)
        cols = cols.union(p.columns)
    aligned = [p.reindex(index=idx, columns=cols) for p in panels]
    total = aligned[0].fillna(0.0)
    has_any = aligned[0].notna()
    for p in aligned[1:]:
        total = total + p.fillna(0.0)
        has_any = has_any | p.notna()
    return total.where(has_any)


def _safe_growth(panel: pd.DataFrame, periods: int = 252) -> pd.DataFrame:
    """Compute growth rate without forward-fill and with abs(prev) denominator."""
    prev = panel.shift(periods)
    denom = prev.abs().where(prev.abs() > 0.0)
    return (panel - prev).div(denom)


def _filter_consolidated_report_type(frame: pd.DataFrame) -> pd.DataFrame:
    """Prefer consolidated financial statements when report_type is present."""
    if "report_type" not in frame.columns or frame.empty:
        return frame
    rt = frame["report_type"].astype(str).str.strip()
    is_consolidated = rt.isin(_CONSOLIDATED_REPORT_TYPES)
    if is_consolidated.any():
        return frame.loc[is_consolidated]
    return frame


def _encode_audit_opinion(series: pd.Series) -> pd.Series:
    """Map Chinese/English audit opinion strings to numeric quality scores."""
    def _map(val: object) -> float:
        if pd.isna(val):
            return np.nan
        s = str(val)
        if "标准无保留" in s or "unqualified" in s.lower():
            return 1.0
        if "带强调" in s or "无保留" in s:
            return 0.5
        if "保留" in s:
            return 0.0
        if "无法表示" in s or "否定" in s:
            return -1.0
        return 0.0

    return series.map(_map).astype(float)


def _as_of_string_panel(
    frame: pd.DataFrame,
    *,
    value_field: str,
    date_field: str,
    evaluation_dates: pd.DatetimeIndex,
    instruments: Sequence[str],
) -> pd.DataFrame:
    """Strictly causal forward-fill of string/object values (e.g., industry labels)."""
    syms = list(dict.fromkeys(str(s) for s in instruments))
    sub = frame.loc[:, ["symbol", date_field, value_field]].copy()
    sub["symbol"] = sub["symbol"].astype(str)
    if syms:
        sub = sub.loc[sub["symbol"].isin(set(syms))]
    sub[date_field] = pd.to_datetime(sub[date_field], errors="coerce")
    sub = sub.dropna(subset=["symbol", date_field, value_field]).sort_values(date_field)
    sub = sub.drop_duplicates(subset=[date_field, "symbol"], keep="last")
    if sub.empty:
        return pd.DataFrame(np.nan, index=evaluation_dates, columns=syms, dtype=object)
    piv = sub.pivot(index=date_field, columns="symbol", values=value_field)
    aligned = (
        piv.reindex(evaluation_dates.union(piv.index))
        .sort_index()
        .ffill()
        .reindex(index=evaluation_dates, columns=syms)
    )
    aligned.index.name = None
    aligned.columns.name = None
    return aligned


def _window_zscore_panel(panel: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """Trailing window z-score per column delegated to quant-core indicators."""
    import quant_core.indicators as qi

    mu = qi.ma(panel, window=window)
    sd = qi.ts_std(panel, window=window)
    return _safe_div(panel - mu, sd)


def _compute_pit_period_frame(
    frame: pd.DataFrame,
    value_field: str,
    mode: Literal["ttm", "quarterly"],
) -> pd.DataFrame:
    """Convert cumulative YTD financial rows into strictly PIT TTM or single-quarter rows.

    Each derived row inherits an effective date equal to the max of its component rows'
    ``max(report_date, pub_date)``, guaranteeing zero look-ahead bias.
    """
    required = {"symbol", "report_date", "pub_date", value_field}
    missing = required - set(frame.columns)
    if missing:
        raise QDataProviderError(f"qdata PIT panel is missing columns: {sorted(missing)}")
    if frame.empty:
        return frame.loc[:, ["symbol", "report_date", "pub_date", value_field]].copy()

    work = frame.loc[:, ["symbol", "report_date", "pub_date", value_field]].copy()
    work["report_date"] = pd.to_datetime(work["report_date"], errors="coerce")
    work["pub_date"] = pd.to_datetime(work["pub_date"], errors="coerce")
    work["symbol"] = work["symbol"].astype(str)
    work[value_field] = pd.to_numeric(work[value_field], errors="coerce")
    work = work.dropna(subset=["symbol", "report_date", "pub_date", value_field])
    if work.empty:
        return work

    work["_year"] = work["report_date"].dt.year
    work["_quarter"] = work["report_date"].dt.quarter
    work["_eff"] = work[["report_date", "pub_date"]].max(axis=1)
    work = work.sort_values(["symbol", "report_date", "pub_date", "_eff"], kind="mergesort")

    out_rows: list[tuple[str, pd.Timestamp, pd.Timestamp, float]] = []
    for sym, grp in work.groupby("symbol", sort=False):
        # Track all known (year, quarter) -> list of (eff_ts, value) sorted by eff_ts.
        history: dict[tuple[int, int], list[tuple[pd.Timestamp, float]]] = {}

        def _latest_as_of(
            yq: tuple[int, int],
            cutoff: pd.Timestamp,
            _hist: dict[tuple[int, int], list[tuple[pd.Timestamp, float]]] = history,
        ) -> tuple[pd.Timestamp, float] | None:
            entries = _hist.get(yq)
            if not entries:
                return None
            found: tuple[pd.Timestamp, float] | None = None
            for e_ts, e_val in entries:
                if e_ts <= cutoff:
                    found = (e_ts, e_val)
                else:
                    break
            return found

        for _, r_date, p_date, raw_val, raw_yr, raw_q, eff_ts in grp.itertuples(
            index=False, name=None
        ):
            val = float(raw_val)
            yr = int(raw_yr)
            q = int(raw_q)

            history.setdefault((yr, q), []).append((eff_ts, val))

            derived_val: float | None = None
            derived_pub = p_date
            if mode == "quarterly":
                if q == 1:
                    derived_val = val
                else:
                    prev_q = _latest_as_of((yr, q - 1), eff_ts)
                    if prev_q is not None:
                        derived_val = val - prev_q[1]
                        derived_pub = max(p_date, prev_q[0])
            else:  # mode == "ttm"
                if q == 4:
                    derived_val = val
                else:
                    fy_prev = _latest_as_of((yr - 1, 4), eff_ts)
                    yoy_q = _latest_as_of((yr - 1, q), eff_ts)
                    if fy_prev is not None and yoy_q is not None:
                        derived_val = val + fy_prev[1] - yoy_q[1]
                        derived_pub = max(p_date, fy_prev[0], yoy_q[0])
                    else:
                        # Clean fallback when prior-year same-quarter is absent: annualize YTD
                        derived_val = val * (4.0 / q)

            if derived_val is not None and np.isfinite(derived_val):
                out_rows.append((sym, r_date, derived_pub, derived_val))

    return pd.DataFrame(
        out_rows,
        columns=["symbol", "report_date", "pub_date", value_field],
    )


def compute_derived_financial_panel(
    reference: str,
    loader: Callable[[str], pd.DataFrame],
    *,
    period_loader: Callable[[str, Literal["ttm", "quarterly"]], pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """Compute a derived strict-PIT financial ratio or per-share panel from base panels."""
    def _load_period(base_ref: str, mode: Literal["ttm", "quarterly"]) -> pd.DataFrame:
        if period_loader is not None:
            return period_loader(base_ref, mode)
        return loader(base_ref)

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
            compute_derived_financial_panel("pit.ebit", loader, period_loader=period_loader),
            loader("pit.operating_revenue"),
        )
    if reference == "pit.ebitda":
        return (
            compute_derived_financial_panel("pit.ebit", loader, period_loader=period_loader)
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
        return _safe_growth(loader("pit.eps"), 252)
    if reference == "pit.operating_profit_yoy":
        return _safe_growth(loader("pit.operating_profit"), 252)
    if reference == "pit.net_profit_cut_yoy":
        return _safe_growth(loader("pit.net_profit_cut"), 252)
    if reference == "fundamental.net_working_capital":
        return loader("fundamental.current_assets") - loader("fundamental.current_liabilities")
    if reference == "fundamental.net_debt":
        debt = _nan_sum(
            loader("fundamental.short_term_loan"),
            loader("fundamental.long_term_debt"),
            loader("fundamental.bonds_payable"),
        )
        return _nan_sum(debt, -loader("fundamental.cash_equivalents"))
    if reference == "fundamental.net_interest_expense":
        return _nan_sum(
            loader("fundamental.interest_expense"),
            -loader("pit.interest_income"),
        )
    if reference == "fundamental.retained_earnings":
        return _nan_sum(
            loader("pit.surplus_reserve"),
            loader("pit.undistributed_profit"),
        )
    if reference == "fundamental.gross_profit_ttm":
        return _load_period("fundamental.revenue", "ttm") - _load_period("fundamental.operating_cost", "ttm")
    if reference in (
        "fundamental.operating_revenue_ttm",
        "fundamental.total_operating_revenue_ttm",
    ):
        return _load_period("fundamental.revenue", "ttm")
    if reference == "fundamental.revenue_quarterly":
        return _load_period("fundamental.revenue", "quarterly")
    if reference == "fundamental.operating_cost_ttm":
        return _load_period("fundamental.operating_cost", "ttm")
    if reference == "fundamental.operating_profit_ttm":
        return _load_period("fundamental.operating_profit", "ttm")
    if reference == "fundamental.operating_profit_quarterly":
        return _load_period("fundamental.operating_profit", "quarterly")
    if reference == "fundamental.total_profit_ttm":
        return _load_period("fundamental.total_profit", "ttm")
    if reference == "fundamental.net_profit_ttm":
        return _load_period("fundamental.net_profit", "ttm")
    if reference in (
        "fundamental.net_profit_quarterly",
        "fundamental.earnings_quarterly",
    ):
        return _load_period("fundamental.net_profit", "quarterly")
    if reference == "fundamental.np_parent_company_owners_ttm":
        return _load_period("fundamental.net_profit_parent", "ttm")
    if reference == "fundamental.net_operate_cash_flow_ttm":
        return _load_period("fundamental.operating_cash_flow", "ttm")
    if reference == "fundamental.net_invest_cash_flow_ttm":
        return _load_period("pit.investing_cf", "ttm")
    if reference == "fundamental.net_finance_cash_flow_ttm":
        return _load_period("pit.financing_cf", "ttm")
    if reference == "fundamental.sale_expense_ttm":
        return _load_period("pit.sale_expense", "ttm")
    if reference == "fundamental.administration_expense_ttm":
        return _load_period("pit.admin_expense", "ttm")
    if reference == "fundamental.financial_expense_ttm":
        return _load_period("pit.financial_expense", "ttm")
    if reference == "fundamental.asset_impairment_loss_ttm":
        return _load_period("pit.asset_impairment_loss", "ttm")
    if reference == "fundamental.value_change_profit_ttm":
        return _load_period("pit.fair_value_change_income", "ttm")
    if reference == "fundamental.goods_sale_and_service_render_cash_ttm":
        return _load_period("fundamental.goods_sale_and_service_render_cash", "ttm")
    if reference == "fundamental.non_operating_net_profit_ttm":
        return _nan_sum(
            _load_period("pit.non_operating_income", "ttm"),
            -_load_period("pit.non_operating_expense", "ttm"),
        )
    if reference == "fundamental.eps_ttm":
        return _load_period("fundamental.eps", "ttm")
    if reference in ("fundamental.net_asset_per_share", "fundamental.net_assets_per_share"):
        return _safe_div(loader("fundamental.total_equity"), loader("fundamental.total_shares"))
    if reference == "fundamental.operating_revenue_per_share":
        return _safe_div(loader("fundamental.revenue"), loader("fundamental.total_shares"))
    if reference == "fundamental.operating_revenue_per_share_ttm":
        return _safe_div(_load_period("fundamental.revenue", "ttm"), loader("fundamental.total_shares"))
    if reference == "fundamental.operating_profit_per_share":
        return _safe_div(loader("fundamental.operating_profit"), loader("fundamental.total_shares"))
    if reference == "fundamental.operating_profit_per_share_ttm":
        return _safe_div(_load_period("fundamental.operating_profit", "ttm"), loader("fundamental.total_shares"))
    if reference == "fundamental.net_operate_cash_flow_per_share":
        return _safe_div(loader("fundamental.operating_cash_flow"), loader("fundamental.total_shares"))
    if reference == "fundamental.cashflow_per_share_ttm":
        return _safe_div(_load_period("fundamental.operating_cash_flow", "ttm"), loader("fundamental.total_shares"))
    if reference == "fundamental.cash_and_equivalents_per_share":
        return _safe_div(loader("fundamental.cash_equivalents"), loader("fundamental.total_shares"))
    if reference == "fundamental.capital_reserve_fund_per_share":
        return _safe_div(loader("pit.capital_reserve"), loader("fundamental.total_shares"))
    if reference == "fundamental.surplus_reserve_fund_per_share":
        return _safe_div(loader("pit.surplus_reserve"), loader("fundamental.total_shares"))
    if reference == "fundamental.retained_earnings_per_share":
        return _safe_div(
            compute_derived_financial_panel("fundamental.retained_earnings", loader, period_loader=period_loader),
            loader("fundamental.total_shares"),
        )
    if reference == "fundamental.total_operating_cost_per_share":
        return _safe_div(loader("pit.total_operating_cost"), loader("fundamental.total_shares"))
    if reference == "fundamental.cash_flow_to_price_ratio":
        return _safe_div(loader("fundamental.operating_cash_flow"), loader("valuation.market_cap"))
    if reference == "fundamental.financial_liability":
        return _nan_sum(
            loader("fundamental.short_term_loan"),
            loader("fundamental.long_term_debt"),
            loader("fundamental.bonds_payable"),
        )
    if reference == "fundamental.financial_assets":
        return loader("fundamental.cash_equivalents")
    if reference == "fundamental.operating_assets":
        return loader("fundamental.total_assets") - loader("fundamental.cash_equivalents")
    if reference == "fundamental.operating_liability":
        return (
            loader("fundamental.total_liabilities")
            - compute_derived_financial_panel("fundamental.financial_liability", loader, period_loader=period_loader)
        )
    if reference == "fundamental.interest_carry_current_liability":
        return loader("fundamental.short_term_loan")
    if reference == "fundamental.interest_free_current_liability":
        cl = loader("fundamental.current_liabilities")
        stl = loader("fundamental.short_term_loan")
        return _nan_sum(cl, -stl).where(cl.notna())
    if reference == "fundamental.non_recurring_gain_loss":
        return loader("fundamental.net_profit") - loader("fundamental.adjusted_net_profit")
    if reference == "fundamental.total_assets_quarterly":
        return loader("fundamental.total_assets")
    if reference == "fundamental.total_profit_growth_rate":
        return _safe_growth(loader("fundamental.total_profit"), 252)
    if reference == "fundamental.net_asset_growth_rate":
        return _safe_growth(loader("fundamental.total_equity"), 252)
    if reference == "fundamental.net_operate_cashflow_growth_rate":
        return _safe_growth(loader("fundamental.operating_cash_flow"), 252)
    if reference == "fundamental.financing_cash_growth_rate":
        return _safe_growth(loader("pit.financing_cf"), 252)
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
        allow_proxies: bool = False,
        allow_static_industry: bool = False,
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
        self.allow_proxies = allow_proxies
        self.allow_static_industry = allow_static_industry
        self._universe_symbols_cache: list[str] | None = None

    @classmethod
    def from_root(
        cls,
        root: str | Path,
        *,
        snapshot: str = "latest",
        instruments: Sequence[str] = (),
        strict: bool = True,
        price_adjustment: Literal["hfq", "qfq", "none"] = "hfq",
        allow_proxies: bool = False,
        allow_static_industry: bool = False,
    ) -> QDataPanelProvider:
        from qdata import __version__, open_client

        if not __version__.startswith("2."):
            raise QDataProviderError("Install qdata v2 with pip install -r requirements-qdata.txt")
        root = Path(root).expanduser()
        if root.name in {"snapshots", "market_data"}:
            root = root.parent
        if snapshot == "latest":
            snapshot = os.environ.get("QDATA_SNAPSHOT_ID", "").strip() or "latest"
        if snapshot == "latest":
            snapshot = (root / "snapshots" / "CURRENT").read_text(encoding="utf-8").strip()
        if not snapshot or snapshot == "latest" or Path(snapshot).name != snapshot:
            raise RuntimeError(f"Invalid qdata snapshot id: {snapshot!r}")
        manifest = root / "snapshots" / f"{snapshot}.json"
        state = json.loads(manifest.read_text(encoding="utf-8"))
        if (state.get("snapshot_id") != snapshot or state.get("status") != "COMMITTED"
                or not state.get("partitions")):
            raise RuntimeError(f"Invalid qdata publication: {manifest}")

        return cls(
            open_client(root, snapshot=snapshot),
            instruments=instruments,
            strict=strict,
            price_adjustment=price_adjustment,
            allow_proxies=allow_proxies,
            allow_static_industry=allow_static_industry,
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
            return close.pct_change(fill_method=None)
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
            return self._load_valuation(reference, start, end, lookback=lookback)
        if reference in _FUNDAMENTAL_VALUATION_FIELDS:
            return self._load_valuation(
                reference,
                start,
                end,
                lookback=lookback,
                value_field=_FUNDAMENTAL_VALUATION_FIELDS[reference],
            )
        if reference in _FUNDAMENTAL_FIELDS:
            return self._load_fundamental(
                reference, start, end, lookback=lookback, mapping=_FUNDAMENTAL_FIELDS
            )
        if reference in _PIT_FIELDS:
            return self._load_fundamental(
                reference, start, end, lookback=lookback, mapping=_PIT_FIELDS
            )
        if reference in _DERIVED_PIT_SPECS:
            return compute_derived_financial_panel(
                reference,
                lambda ref: self.load(ref, start, end, lookback),
                period_loader=lambda ref, mode: self._load_fundamental_period(
                    ref, start, end, lookback=lookback, mode=mode
                ),
            )
        if reference in _MONEY_FLOW_FIELDS:
            return self._load_dated_panel("money_flow", _MONEY_FLOW_FIELDS[reference], start, end, lookback)
        if reference in _INDUSTRY_FIELDS:
            return self._load_industry(reference, start, end, lookback)
        if reference in _MACRO_FIELDS:
            return self._load_macro(reference, start, end, lookback)
        if reference in _BLOCK_TRADE_FIELDS:
            return self._load_dated_panel("block_trade", _BLOCK_TRADE_FIELDS[reference], start, end, lookback)
        if reference in _LHB_FIELDS:
            return self._load_lhb(reference, start, end, lookback)
        if reference in _MARGIN_FIELDS:
            return self._load_dated_panel("margin_trading", _MARGIN_FIELDS[reference], start, end, lookback)
        if reference in _NORTHBOUND_FIELDS:
            return self._load_northbound(reference, start, end, lookback)
        if reference in _SHAREHOLDER_FIELDS:
            return self._load_shareholder(reference, start, end, lookback)
        if reference in _ANALYST_FIELDS:
            return self._load_analyst(reference, start, end, lookback)
        if reference in _EVENT_FIELDS:
            return self._load_event(reference, start, end, lookback)
        if reference in _CROSS_ASSET_FIELDS:
            return self._load_cross_asset(reference, start, end, lookback)
        if reference in _CB_FIELDS:
            return self._load_dated_panel("convert_bond_hist", _CB_FIELDS[reference], start, end, lookback)
        if reference in _FUTURES_FIELDS:
            return self._load_futures(reference, start, end, lookback)
        if reference in _ATTENTION_FIELDS:
            return self._load_attention(reference, start, end, lookback)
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

    def _resolve_universe_symbols(
        self,
        start: str | None,
        end: str | None,
    ) -> list[str]:
        if self.instruments:
            return list(dict.fromkeys(str(s) for s in self.instruments))
        if self._universe_symbols_cache is not None:
            return list(self._universe_symbols_cache)
        try:
            daily = self._query_frame(
                "stock_daily",
                columns=("symbol",),
                start=start,
                end=end,
                require_complete=False,
                use_instruments=False,
            )
            if "symbol" in daily.columns:
                syms = sorted(daily["symbol"].dropna().astype(str).unique().tolist())
                if syms:
                    self._universe_symbols_cache = syms
                    return list(syms)
        except (QDataProviderError, KeyError, AttributeError, ImportError):
            return []
        return []

    def _resolve_eval_window(
        self,
        start: str | None,
        end: str | None,
        lookback: int,
        frame: pd.DataFrame | None = None,
        *,
        broadcast_universe: bool = False,
    ) -> tuple[pd.DatetimeIndex, list[str]]:
        dates = self._calendar_dates()
        query_start = self._warmup_start(start, dates, lookback)
        if len(dates) == 0:
            if frame is None:
                raise QDataProviderError(f"qdata has no evaluation dates in range=({start!r}, {end!r})")
            date_field = "date" if "date" in frame.columns else "report_date"
            dates = pd.DatetimeIndex(
                sorted(pd.to_datetime(frame[date_field], errors="coerce").dropna().unique())
            )
        if query_start is not None:
            dates = dates[dates >= pd.Timestamp(query_start)]
        if end is not None:
            dates = dates[dates <= pd.Timestamp(end)]
        if len(dates) == 0:
            raise QDataProviderError(f"qdata has no evaluation dates in range=({start!r}, {end!r})")
        if self.instruments:
            syms = list(dict.fromkeys(str(s) for s in self.instruments))
        elif broadcast_universe:
            syms = self._resolve_universe_symbols(query_start, end)
        elif frame is not None and "symbol" in frame.columns:
            syms = sorted(frame["symbol"].dropna().astype(str).unique())
        else:
            syms = self._resolve_universe_symbols(query_start, end)
        return dates, syms

    @staticmethod
    def _broadcast_series(
        series: pd.Series,
        dates: pd.DatetimeIndex,
        syms: list[str],
    ) -> pd.DataFrame:
        if series.empty or not syms:
            return pd.DataFrame(np.nan, index=dates, columns=syms, dtype=float)
        s = pd.to_numeric(series, errors="coerce").dropna().sort_index()
        s = s[~s.index.duplicated(keep="last")]
        if s.empty:
            return pd.DataFrame(np.nan, index=dates, columns=syms, dtype=float)
        aligned = s.reindex(dates.union(s.index)).sort_index().ffill().reindex(dates)
        arr = np.broadcast_to(aligned.to_numpy(dtype=float)[:, None], (len(dates), len(syms)))
        return pd.DataFrame(arr.copy(), index=dates, columns=syms, dtype=float)

    def _pivot_daily_agg(
        self,
        frame: pd.DataFrame,
        *,
        date_field: str,
        value_field: str,
        dates: pd.DatetimeIndex,
        syms: list[str],
        agg: Literal["sum", "mean", "count"] = "sum",
        fill_value: float | None = None,
    ) -> pd.DataFrame:
        data = frame.copy()
        data[date_field] = pd.to_datetime(data[date_field], errors="coerce")
        data["symbol"] = data["symbol"].astype(str)
        data = data.dropna(subset=[date_field, "symbol"])
        if syms:
            data = data.loc[data["symbol"].isin(set(syms))]
        if data.empty:
            out = pd.DataFrame(np.nan, index=dates, columns=syms, dtype=float)
            return out.fillna(fill_value) if fill_value is not None else out
        if agg == "count":
            sub = data.groupby([date_field, "symbol"], as_index=False)[value_field].count()
        elif agg == "mean":
            data[value_field] = pd.to_numeric(data[value_field], errors="coerce")
            sub = data.groupby([date_field, "symbol"], as_index=False)[value_field].mean()
        else:
            data[value_field] = pd.to_numeric(data[value_field], errors="coerce")
            sub = data.groupby([date_field, "symbol"], as_index=False)[value_field].sum()
        panel = sub.pivot(index=date_field, columns="symbol", values=value_field)
        panel = panel.reindex(index=dates, columns=syms)
        panel.index.name = None
        panel.columns.name = None
        return panel.fillna(fill_value) if fill_value is not None else panel

    def _load_industry(
        self,
        reference: str,
        start: str | None,
        end: str | None,
        lookback: int,
    ) -> pd.DataFrame:
        col = _INDUSTRY_FIELDS[reference]
        frame = self._query_frame(
            "industry",
            columns=(),
            require_complete=False,
        )
        if col not in frame.columns:
            raise QDataProviderError(f"qdata dataset 'industry' missing column {col!r}")
        dates, syms = self._resolve_eval_window(start, end, lookback, frame)
        date_col = next(
            (c for c in ("pub_date", "in_date", "date", "entry_date", "effective_date") if c in frame.columns),
            None,
        )
        if date_col is not None:
            return _as_of_string_panel(
                frame,
                value_field=col,
                date_field=date_col,
                evaluation_dates=dates,
                instruments=syms,
            )
        if not self.allow_static_industry:
            raise QDataProviderError(
                f"{reference!r} has only static industry labels with no effective date column; "
                "pass allow_static_industry=True to opt in to static broadcast"
            )
        clean = frame.dropna(subset=["symbol", col]).copy()
        clean["symbol"] = clean["symbol"].astype(str)
        mapping = clean.drop_duplicates("symbol", keep="last").set_index("symbol")[col].to_dict()
        row = [mapping.get(s, np.nan) for s in syms]
        return pd.DataFrame([row] * len(dates), index=dates, columns=syms)

    def _load_macro(
        self,
        reference: str,
        start: str | None,
        end: str | None,
        lookback: int,
    ) -> pd.DataFrame:
        dataset, col = _MACRO_FIELDS[reference]
        dates = self._calendar_dates()
        query_start = self._warmup_start(start, dates, lookback)
        if dataset == "macro_series":
            frame = self._query_frame(
                dataset,
                columns=("date", "indicator", "value"),
                start=query_start,
                end=end,
                require_complete=False,
                use_instruments=False,
            )
            sub = frame.loc[frame["indicator"] == col, ["date", "value"]].copy()
            if sub.empty:
                raise QDataProviderError(f"macro_series has no indicator {col!r}")
            sub["date"] = pd.to_datetime(sub["date"], errors="coerce")
            series = sub.dropna(subset=["date"]).set_index("date")["value"]
        else:
            frame = self._query_frame(
                dataset,
                columns=("date", col),
                start=query_start,
                end=end,
                require_complete=False,
                use_instruments=False,
            )
            if col not in frame.columns:
                raise QDataProviderError(f"qdata dataset {dataset!r} missing column {col!r}")
            sub = frame.loc[:, ["date", col]].copy()
            sub["date"] = pd.to_datetime(sub["date"], errors="coerce")
            series = sub.dropna(subset=["date"]).set_index("date")[col]
        eval_dates, syms = self._resolve_eval_window(start, end, lookback, frame, broadcast_universe=True)
        return self._broadcast_series(series, eval_dates, syms)

    def _load_lhb(
        self,
        reference: str,
        start: str | None,
        end: str | None,
        lookback: int,
    ) -> pd.DataFrame:
        if reference == "lhb.total_amount":
            return (
                self._load_lhb("lhb.buy_amount", start, end, lookback).abs()
                + self._load_lhb("lhb.sell_amount", start, end, lookback).abs()
            )
        if reference == "lhb.appearances":
            return (self._load_lhb("lhb.total_amount", start, end, lookback) > 0).astype(float)
        dates = self._calendar_dates()
        query_start = self._warmup_start(start, dates, lookback)
        if reference in ("lhb.buy_amount", "lhb.sell_amount", "lhb.net_amount"):
            col = _LHB_FIELDS[reference]
            frame = self._query_frame(
                "dragon_tiger",
                columns=("symbol", "date", col),
                start=query_start,
                end=end,
                require_complete=False,
            )
            eval_dates, syms = self._resolve_eval_window(start, end, lookback, frame)
            return self._pivot_daily_agg(
                frame, date_field="date", value_field=col, dates=eval_dates, syms=syms, agg="sum", fill_value=0.0
            )
        val_col = "buy_amount" if reference in ("lhb.inst_buy_amount", "lhb.inst_top3_buy_amount") else "net_amount"
        frame = self._query_frame(
            "dragon_tiger_detail",
            columns=("symbol", "date", "broker", val_col),
            start=query_start,
            end=end,
            require_complete=False,
        )
        eval_dates, syms = self._resolve_eval_window(start, end, lookback, frame)
        data = frame.copy()
        data["date"] = pd.to_datetime(data["date"], errors="coerce")
        data["symbol"] = data["symbol"].astype(str)
        data[val_col] = pd.to_numeric(data[val_col], errors="coerce")
        data = data.dropna(subset=["date", "symbol"])
        if syms:
            data = data.loc[data["symbol"].isin(set(syms))]
        is_inst = data["broker"].astype(str).str.contains("机构|沪股通|深股通", regex=True, na=False)
        if reference == "lhb.inst_top3_buy_amount":
            sub = (
                data.loc[is_inst]
                .sort_values(["date", "symbol", val_col], ascending=[True, True, False])
                .groupby(["date", "symbol"])[val_col]
                .apply(lambda s: s.head(3).sum())
                .unstack("symbol")
            )
            return sub.reindex(index=eval_dates, columns=syms).fillna(0.0)
        filtered = data.loc[~is_inst] if reference == "lhb.retail_net_amount" else data.loc[is_inst]
        return self._pivot_daily_agg(
            filtered, date_field="date", value_field=val_col, dates=eval_dates, syms=syms, agg="sum", fill_value=0.0
        )

    def _load_northbound(
        self,
        reference: str,
        start: str | None,
        end: str | None,
        lookback: int,
    ) -> pd.DataFrame:
        if reference == "northbound.market_net_inflow":
            dates = self._calendar_dates()
            query_start = self._warmup_start(start, dates, lookback)
            frame = self._query_frame(
                "moneyflow_hsgt",
                columns=("date", "north_money"),
                start=query_start,
                end=end,
                require_complete=False,
                use_instruments=False,
            )
            eval_dates, syms = self._resolve_eval_window(start, end, lookback, frame, broadcast_universe=True)
            sub = frame.copy()
            sub["date"] = pd.to_datetime(sub["date"], errors="coerce")
            series = sub.dropna(subset=["date"]).set_index("date")["north_money"]
            return self._broadcast_series(series, eval_dates, syms)
        return self._load_dated_panel("north_holdings", _NORTHBOUND_FIELDS[reference], start, end, lookback)

    def _load_shareholder(
        self,
        reference: str,
        start: str | None,
        end: str | None,
        lookback: int,
    ) -> pd.DataFrame:
        if reference == "shareholder.total_shares":
            return self.load("fundamental.total_shares", start, end, lookback)
        if reference == "shareholder.avg_hold_shares":
            return _safe_div(
                self.load("shareholder.total_shares", start, end, lookback),
                self.load("shareholder.num_shareholders", start, end, lookback),
            )
        col = _SHAREHOLDER_FIELDS[reference]
        if start is None or end is None:
            raise QDataProviderError(
                f"Point-in-time shareholder input {reference!r} requires both start and end"
            )
        cal_dates = self._calendar_dates()
        query_start = self._warmup_start(start, cal_dates, lookback)
        history_start = (pd.Timestamp(query_start) - pd.Timedelta(days=365 * 5)).strftime("%Y-%m-%d")
        if reference in (
            "shareholder.num_shareholders",
            "shareholder.num_shareholders_change",
            "shareholder.num_shareholders_change_pct",
            "shareholder.count_change_pct",
        ):
            frame = self._query_frame(
                "shareholder",
                columns=("symbol", "report_date", "pub_date", col),
                start=history_start,
                end=end,
                all_revisions=True,
                require_complete=False,
            )
            date_field = "report_date"
        else:
            frame = self._query_frame(
                "top10_holders",
                columns=("symbol", "end_date", "pub_date", col),
                start=history_start,
                end=end,
                all_revisions=True,
                require_complete=False,
            )
            date_field = "end_date"
        eval_dates = self._evaluation_dates(query_start, end, frame)
        return _as_of_panel(
            frame,
            value_field=col,
            evaluation_dates=eval_dates,
            instruments=self.instruments,
            date_field=date_field,
            require_published=True,
        )

    def _load_analyst(
        self,
        reference: str,
        start: str | None,
        end: str | None,
        lookback: int,
    ) -> pd.DataFrame:
        col = _ANALYST_FIELDS[reference]
        if start is None or end is None:
            raise QDataProviderError(
                f"Point-in-time analyst input {reference!r} requires both start and end"
            )
        cal_dates = self._calendar_dates()
        query_start = self._warmup_start(start, cal_dates, lookback)
        history_start = (pd.Timestamp(query_start) - pd.Timedelta(days=365 * 2)).strftime("%Y-%m-%d")
        frame = self._query_frame(
            "analyst_forecast",
            columns=("symbol", "report_date", "pub_date", col),
            start=history_start,
            end=end,
            all_revisions=True,
            require_complete=False,
        )
        eval_dates = self._evaluation_dates(query_start, end, frame)
        return _as_of_panel(
            frame,
            value_field=col,
            evaluation_dates=eval_dates,
            instruments=self.instruments,
            date_field="report_date",
            require_published=True,
        )

    def _load_event(
        self,
        reference: str,
        start: str | None,
        end: str | None,
        lookback: int,
    ) -> pd.DataFrame:
        if reference == "event.contract_revenue_ratio":
            cl = self.load("pit.contract_liabilities", start, end, lookback).fillna(0.0)
            rev = self.load("pit.operating_revenue", start, end, lookback)
            return _safe_div(cl, rev)
        cal_dates = self._calendar_dates()
        query_start = self._warmup_start(start, cal_dates, lookback)
        history_start = (
            (pd.Timestamp(query_start) - pd.Timedelta(days=365 * 3)).strftime("%Y-%m-%d")
            if query_start is not None
            else None
        )
        if reference in ("event.audit_opinion_type", "event.audit_opinion"):
            frame = self._query_frame(
                "audit_opinion",
                columns=("symbol", "report_date", "announce_date", "opinion_type"),
                start=history_start,
                end=end,
                all_revisions=True,
                require_complete=False,
            )
            data = frame.copy()
            fallback_pub = pd.to_datetime(data["report_date"], errors="coerce") + pd.Timedelta(days=120)
            ann_dt = pd.to_datetime(data["announce_date"], errors="coerce") if "announce_date" in data.columns else pd.Series(pd.NaT, index=data.index)
            data["pub_date"] = ann_dt.where(ann_dt.notna(), fallback_pub)
            data["score"] = _encode_audit_opinion(data["opinion_type"])
            eval_dates = self._evaluation_dates(query_start, end, data)
            return _as_of_panel(
                data,
                value_field="score",
                evaluation_dates=eval_dates,
                instruments=self.instruments,
                date_field="report_date",
                require_published=True,
            )
        if reference in (
            "event.performance_forecast_change_ratio_lower",
            "event.performance_forecast_change_ratio_upper",
            "event.forecast_change_lower",
            "event.forecast_change_upper",
            "event.performance_forecast_net_profit_lower",
            "event.performance_forecast_net_profit_upper",
        ):
            col = _EVENT_FIELDS[reference]
            frame = self._query_frame(
                "performance_forecast",
                columns=("symbol", "announce_date", col),
                start=history_start,
                end=end,
                all_revisions=True,
                require_complete=False,
            )
            data = frame.copy()
            data["pub_date"] = data["announce_date"]
            eval_dates = self._evaluation_dates(query_start, end, data)
            return _as_of_panel(
                data,
                value_field=col,
                evaluation_dates=eval_dates,
                instruments=self.instruments,
                date_field="announce_date",
                require_published=True,
            )
        if reference in (
            "event.restricted_release_market_value",
            "event.restricted_release_mv",
            "event.restricted_release_ratio",
            "event.restricted_release_shares",
        ):
            col = _EVENT_FIELDS[reference]
            frame = self._query_frame(
                "restricted_release",
                columns=("symbol", "release_date", "announce_date", col),
                start=history_start,
                end=end,
                all_revisions=True,
                require_complete=False,
            )
            data = frame.copy()
            ann_dt = pd.to_datetime(data["announce_date"], errors="coerce") if "announce_date" in data.columns else pd.Series(pd.NaT, index=data.index)
            rel_dt = pd.to_datetime(data["release_date"], errors="coerce")
            data["pub_date"] = ann_dt.where(ann_dt.notna(), rel_dt)
            data["_eff_date"] = data["pub_date"]
            eval_dates = self._evaluation_dates(query_start, end, data)
            return _as_of_panel(
                data,
                value_field=col,
                evaluation_dates=eval_dates,
                instruments=self.instruments,
                date_field="_eff_date",
                require_published=True,
            ).fillna(0.0)
        if reference == "event.pledge_ratio":
            frame = self._query_frame(
                "equity_pledge",
                columns=("symbol", "announce_date", "pledge_ratio"),
                start=history_start,
                end=end,
                all_revisions=True,
                require_complete=False,
            )
            data = frame.copy()
            data["pub_date"] = data["announce_date"]
            eval_dates = self._evaluation_dates(query_start, end, data)
            return _as_of_panel(
                data,
                value_field="pledge_ratio",
                evaluation_dates=eval_dates,
                instruments=self.instruments,
                date_field="announce_date",
                require_published=True,
            )
        if reference == "event.repurchase_amount":
            frame = self._query_frame(
                "repurchase",
                columns=("symbol", "announce_date", "repurchase_amount"),
                start=history_start,
                end=end,
                all_revisions=True,
                require_complete=False,
            )
            data = frame.copy()
            data["pub_date"] = data["announce_date"]
            eval_dates = self._evaluation_dates(query_start, end, data)
            return _as_of_panel(
                data,
                value_field="repurchase_amount",
                evaluation_dates=eval_dates,
                instruments=self.instruments,
                date_field="announce_date",
                require_published=True,
            ).fillna(0.0)
        if reference in (
            "event.insider_buy_amount",
            "event.insider_sell_amount",
            "event.insider_net_amount",
        ):
            frame = self._query_frame(
                "shareholder_changes",
                columns=("symbol", "announce_date", "change_shares"),
                start=query_start,
                end=end,
                require_complete=False,
            )
            data = frame.copy()
            data["change_shares"] = pd.to_numeric(data["change_shares"], errors="coerce").fillna(0.0)
            if reference == "event.insider_buy_amount":
                data["val"] = data["change_shares"].clip(lower=0.0)
            elif reference == "event.insider_sell_amount":
                data["val"] = (-data["change_shares"]).clip(lower=0.0)
            else:
                data["val"] = data["change_shares"]
            eval_dates, syms = self._resolve_eval_window(start, end, lookback, data)
            return self._pivot_daily_agg(
                data, date_field="announce_date", value_field="val", dates=eval_dates, syms=syms, agg="sum", fill_value=0.0
            )
        if reference == "event.announcement_count":
            if not self.allow_proxies:
                raise QDataProviderError(
                    "event.announcement_count uses institutional_research survey counts as a proxy; "
                    "pass allow_proxies=True to opt in"
                )
            frame = self._query_frame(
                "institutional_research",
                columns=("symbol", "survey_date", "institution"),
                start=query_start,
                end=end,
                require_complete=False,
            )
            eval_dates, syms = self._resolve_eval_window(start, end, lookback, frame)
            return self._pivot_daily_agg(
                frame, date_field="survey_date", value_field="institution", dates=eval_dates, syms=syms, agg="count", fill_value=0.0
            )
        raise UnsupportedReferenceError(f"Unsupported event reference: {reference!r}")

    def _load_cross_asset(
        self,
        reference: str,
        start: str | None,
        end: str | None,
        lookback: int,
    ) -> pd.DataFrame:
        cal_dates = self._calendar_dates()
        query_start = self._warmup_start(start, cal_dates, lookback)
        if reference in (
            "cross_asset.gold_price",
            "cross_asset.gold_change_pct",
            "cross_asset.oil_price",
            "cross_asset.crude_oil_change_pct",
        ):
            frame = self._query_frame(
                "commodity_futures_daily",
                columns=("symbol", "date", "close"),
                start=query_start,
                end=end,
                require_complete=False,
                use_instruments=False,
            )
            data = frame.copy()
            data["date"] = pd.to_datetime(data["date"], errors="coerce")
            pat = "AU|GOLD" if "gold" in reference else "SC|OIL|CL"
            sub = data.loc[data["symbol"].astype(str).str.upper().str.contains(pat, regex=True, na=False)]
            if sub.empty:
                raise QDataProviderError(f"commodity_futures_daily has no matching series for {reference!r}")
            s = sub.groupby("date")["close"].mean().sort_index()
            if "change_pct" in reference:
                s = s.pct_change(fill_method=None) * 100.0
            eval_dates, syms = self._resolve_eval_window(start, end, lookback, frame, broadcast_universe=True)
            return self._broadcast_series(s, eval_dates, syms)
        if reference == "cross_asset.hs300_pe":
            frame = self._query_frame(
                "index_daily_basic",
                columns=("index_code", "date", "pe"),
                start=query_start,
                end=end,
                require_complete=False,
                use_instruments=False,
            )
            sub = frame.loc[frame["index_code"].astype(str).str.contains("000300", na=False)].copy()
            sub["date"] = pd.to_datetime(sub["date"], errors="coerce")
            s = sub.dropna(subset=["date"]).set_index("date")["pe"]
            eval_dates, syms = self._resolve_eval_window(start, end, lookback, frame, broadcast_universe=True)
            return self._broadcast_series(s, eval_dates, syms)
        if reference in ("cross_asset.hs300_close", "cross_asset.csi1000_close"):
            frame = self._query_frame(
                "index_daily",
                columns=("symbol", "date", "close"),
                start=query_start,
                end=end,
                require_complete=False,
                use_instruments=False,
            )
            code = "000300" if "hs300" in reference else "000852"
            sub = frame.loc[frame["symbol"].astype(str).str.contains(code, na=False)].copy()
            sub["date"] = pd.to_datetime(sub["date"], errors="coerce")
            s = sub.dropna(subset=["date"]).set_index("date")["close"]
            eval_dates, syms = self._resolve_eval_window(start, end, lookback, frame, broadcast_universe=True)
            return self._broadcast_series(s, eval_dates, syms)
        if reference == "cross_asset.index_dividend_yield":
            dv = self.load("valuation.dv_ttm", start, end, lookback)
            return self._broadcast_series(dv.median(axis=1), dv.index, list(dv.columns))
        if reference == "cross_asset.ah_premium":
            frame = self._query_frame(
                "ah_premium",
                columns=("date", "ah_premium"),
                start=query_start,
                end=end,
                require_complete=False,
                use_instruments=False,
            )
            sub = frame.copy()
            sub["date"] = pd.to_datetime(sub["date"], errors="coerce")
            s = sub.dropna(subset=["date"]).set_index("date")["ah_premium"]
            eval_dates, syms = self._resolve_eval_window(start, end, lookback, frame, broadcast_universe=True)
            return self._broadcast_series(s, eval_dates, syms)
        if reference == "cross_asset.qvix_300etf":
            if not self.allow_proxies:
                raise QDataProviderError(
                    "cross_asset.qvix_300etf uses HS300 20d realized volatility as a proxy; "
                    "pass allow_proxies=True to opt in"
                )
            import quant_core.factors as qf

            hs300 = self._load_cross_asset("cross_asset.hs300_close", start, end, lookback + 20)
            if hs300.shape[1] == 0:
                eval_dates, syms = self._resolve_eval_window(start, end, lookback, broadcast_universe=True)
                return pd.DataFrame(np.nan, index=eval_dates, columns=syms, dtype=float)
            rets = hs300.iloc[:, [0]].pct_change(fill_method=None)
            rv20 = qf.realized_volatility(rets, window=20, ddof=1, periods_per_year=252.0).iloc[:, 0] * 100.0
            eval_dates, syms = self._resolve_eval_window(start, end, lookback, broadcast_universe=True)
            return self._broadcast_series(rv20, eval_dates, syms)
        if reference in (
            "cross_asset.industry_close",
            "cross_asset.industry_change_pct",
            "cross_asset.industry_amount",
        ):
            ind = self.load("industry.sw_l1", start, end, lookback)
            ind_row = ind.iloc[0]
            if reference == "cross_asset.industry_amount":
                amt = self.load("daily.amount", start, end, lookback)
                return amt.T.groupby(ind_row).transform("sum").T.reindex_like(ind)
            ret = self.load("daily.returns", start, end, lookback)
            ind_ret = ret.T.groupby(ind_row).transform("mean").T
            if reference == "cross_asset.industry_change_pct":
                return (ind_ret * 100.0).reindex_like(ind)
            return ((1.0 + ind_ret.fillna(0.0)).cumprod() * 100.0).reindex_like(ind)
        if reference == "cross_asset.super_large_net_inflow":
            sl = self.load("money_flow.super_large_net_inflow", start, end, lookback)
            return self._broadcast_series(sl.sum(axis=1), sl.index, list(sl.columns))
        if reference == "cross_asset.margin_balance":
            mb = self.load("margin.balance", start, end, lookback)
            return self._broadcast_series(mb.sum(axis=1), mb.index, list(mb.columns))
        if reference == "cross_asset.dragon_tiger_count":
            app = self.load("lhb.appearances", start, end, lookback)
            return self._broadcast_series(app.sum(axis=1), app.index, list(app.columns))
        if reference in ("cross_asset.limit_up_count", "cross_asset.limit_down_count"):
            close = self.load("daily.close", start, end, lookback)
            pre = self.load("daily.pre_close", start, end, lookback)
            ret = _safe_div(close - pre, pre)
            syms = list(close.columns)
            codes = [str(s).split(".")[0] for s in syms]
            is_bse = np.asarray([c.startswith(("4", "8", "92")) for c in codes], dtype=bool)
            is_star = np.asarray([c.startswith(("688", "689")) for c in codes], dtype=bool)
            is_chinext = np.asarray([c.startswith(("300", "301")) for c in codes], dtype=bool)
            post_reform = (close.index >= pd.Timestamp("2020-08-24")).to_numpy(dtype=bool)
            thresh_arr = np.full((len(close.index), len(syms)), 0.095, dtype=np.float64)
            thresh_arr[:, is_star] = 0.195
            thresh_arr[:, is_bse] = 0.295
            if np.any(is_chinext) and np.any(post_reform):
                thresh_arr[np.ix_(post_reform, is_chinext)] = 0.195
            thresh = pd.DataFrame(thresh_arr, index=close.index, columns=syms)
            flags = (ret >= thresh).astype(float) if reference == "cross_asset.limit_up_count" else (ret <= -thresh).astype(float)
            return self._broadcast_series(flags.sum(axis=1), close.index, syms)
        raise UnsupportedReferenceError(f"Unsupported cross_asset reference: {reference!r}")

    def _load_futures(
        self,
        reference: str,
        start: str | None,
        end: str | None,
        lookback: int,
    ) -> pd.DataFrame:
        col = _FUTURES_FIELDS[reference]
        cal_dates = self._calendar_dates()
        query_start = self._warmup_start(start, cal_dates, lookback)
        frame = self._query_frame(
            "commodity_futures_daily",
            columns=("symbol", "date", col),
            start=query_start,
            end=end,
            require_complete=False,
            use_instruments=False,
        )
        data = frame.copy()
        data["date"] = pd.to_datetime(data["date"], errors="coerce")
        data[col] = pd.to_numeric(data[col], errors="coerce")
        data = data.dropna(subset=["date", col]).sort_values("date")
        if "symbol" in data.columns and col in ("open", "high", "low", "close", "settle"):
            piv = data.pivot_table(index="date", columns="symbol", values=col, aggfunc="last").sort_index()
            base = piv.apply(lambda c: c.dropna().iloc[0] if c.notna().any() else np.nan)
            base = base.where(base.abs() > 0.0)
            s = piv.div(base, axis=1).mul(100.0).mean(axis=1).sort_index()
        else:
            s = data.groupby("date")[col].mean().sort_index()
        eval_dates, syms = self._resolve_eval_window(start, end, lookback, frame, broadcast_universe=True)
        return self._broadcast_series(s, eval_dates, syms)

    def _load_attention(
        self,
        reference: str,
        start: str | None,
        end: str | None,
        lookback: int,
    ) -> pd.DataFrame:
        if reference == "attention.institution_participation":
            cal_dates = self._calendar_dates()
            query_start = self._warmup_start(start, cal_dates, lookback)
            frame = self._query_frame(
                "institutional_research",
                columns=("symbol", "survey_date", "num_participants"),
                start=query_start,
                end=end,
                require_complete=False,
            )
            eval_dates, syms = self._resolve_eval_window(start, end, lookback, frame)
            return self._pivot_daily_agg(
                frame,
                date_field="survey_date",
                value_field="num_participants",
                dates=eval_dates,
                syms=syms,
                agg="sum",
                fill_value=0.0,
            )
        if reference == "attention.stock_attention_index":
            if not self.allow_proxies:
                raise QDataProviderError(
                    "attention.stock_attention_index uses 20d turnover_rate z-score as a proxy; "
                    "pass allow_proxies=True to opt in"
                )
            tr = self.load("daily.turnover_rate", start, end, lookback + 20)
            z = _window_zscore_panel(tr, window=20)
            if start is not None:
                cal_dates = self._calendar_dates()
                query_start = self._warmup_start(start, cal_dates, lookback)
                z = z.loc[z.index >= pd.Timestamp(query_start)]
            return z
        raise UnsupportedReferenceError(f"Unsupported attention reference: {reference!r}")

    def _load_valuation(
        self,
        reference: str,
        start: str | None,
        end: str | None,
        *,
        lookback: int = 0,
        value_field: str | None = None,
    ):
        value_field = value_field or _VALUATION_FIELDS[reference]
        query_start = self._warmup_start(start, self._calendar_dates(), lookback)
        frame = self._query_frame(
            "stock_valuation",
            columns=("symbol", "date", "pub_date", value_field),
            start=query_start,
            end=end,
            all_revisions=True,
            require_complete=True,
        )
        evaluation_dates = self._evaluation_dates(query_start, end, frame)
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
        lookback: int = 0,
        mapping: dict[str, tuple[str, str]] | None = None,
    ):
        source_map = mapping or _FUNDAMENTAL_FIELDS
        dataset, value_field = source_map[reference]
        if start is None or end is None:
            raise QDataProviderError(
                f"Point-in-time financial input {reference!r} requires both start and end"
            )
        query_start = self._warmup_start(start, self._calendar_dates(), lookback)
        history_start = (pd.Timestamp(query_start) - pd.Timedelta(days=365 * 5)).strftime("%Y-%m-%d")
        frame = self._query_frame(
            dataset,
            columns=("symbol", "report_date", "pub_date", "report_type", value_field),
            start=history_start,
            end=end,
            all_revisions=True,
            require_complete=False,
        )
        frame = _filter_consolidated_report_type(frame)
        evaluation_dates = self._evaluation_dates(query_start, end, frame)
        return _as_of_panel(
            frame,
            value_field=value_field,
            evaluation_dates=evaluation_dates,
            instruments=self.instruments,
            date_field="report_date",
            require_published=True,
        )

    def _load_fundamental_period(
        self,
        reference: str,
        start: str | None,
        end: str | None,
        *,
        lookback: int = 0,
        mode: Literal["ttm", "quarterly"],
    ) -> pd.DataFrame:
        source_map = _FUNDAMENTAL_FIELDS if reference in _FUNDAMENTAL_FIELDS else _PIT_FIELDS
        if reference not in source_map:
            return self.load(reference, start, end, lookback)
        dataset, value_field = source_map[reference]
        if start is None or end is None:
            raise QDataProviderError(
                f"Point-in-time financial input {reference!r} requires both start and end"
            )
        query_start = self._warmup_start(start, self._calendar_dates(), lookback)
        history_start = (pd.Timestamp(query_start) - pd.Timedelta(days=365 * 5)).strftime("%Y-%m-%d")
        frame = self._query_frame(
            dataset,
            columns=("symbol", "report_date", "pub_date", "report_type", value_field),
            start=history_start,
            end=end,
            all_revisions=True,
            require_complete=False,
        )
        frame = _filter_consolidated_report_type(frame)
        period_frame = _compute_pit_period_frame(frame, value_field, mode)
        evaluation_dates = self._evaluation_dates(query_start, end, frame)
        return _as_of_panel(
            period_frame,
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
        use_instruments: bool = True,
    ) -> pd.DataFrame:
        from qdata import DataQuery

        result = self.client.query(
            DataQuery(
                dataset,
                instruments=self.instruments if use_instruments else (),
                start=start,
                end=end,
                columns=tuple(columns),
                snapshot_id=self.snapshot_id,
                adjustment=adjustment,
                all_revisions=all_revisions,
            )
        )
        result.raise_for_failure()
        for warning in getattr(result, "warnings", ()):
            if warning.code in {"PARTITION_UNREADABLE", "ADJ_FACTOR_MISSING", "ADJ_FACTOR_UNUSABLE"}:
                raise QDataProviderError(f"{warning.code}: {warning.message}")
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
        for warning in getattr(result, "warnings", ()):
            if warning.code in {"PARTITION_UNREADABLE", "ADJ_FACTOR_MISSING", "ADJ_FACTOR_UNUSABLE"}:
                raise QDataProviderError(f"{warning.code}: {warning.message}")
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
