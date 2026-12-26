"""Provider-backed factor contracts for data-owned legacy families.

Some legacy families are not mathematical OHLCV transforms: news, macro, ETF,
Barra and defense signals depend on upstream datasets and publication timing.
The canonical repository keeps those values as explicit provider panels rather
than importing the old data clients.  This preserves names/aliases while keeping
the factor layer pure and I/O-free.
"""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

from .model import FactorSpec

PROVIDER_BACKED_PREFIXES = (
    "analysis_v2/runtime_registry",
    "analysis_v2/factors/news_",
    "analysis_v2/factors/sector_news_factors.py",
    "analysis_v2/factors/defense_",
    "analysis_v2/factors/etf_timing/",
    "analysis_v2/factors/gs_quant_factors.py",
    "analysis_v2/factors/barra.py",
    "analysis_v2/factors/macro.py",
    "analysis_v2/factors/intraday_",
    "analysis_v2/factors/cross_asset_",
    "analysis_v2/factors/market_breadth.py",
    "analysis_v2/factors/chip_distribution.py",
    "analysis_v2/factors/events.py",
    "analysis_v2/factors/northbound.py",
    "analysis_v2/factors/analyst",
    "analysis_v2/factors/consensus_revision.py",
    "analysis_v2/factors/shareholder_structure.py",
    "analysis_v2/factors/dragon_tiger.py",
    "analysis_v2/factors/esg.py",
    "analysis_v2/factors/capital_gain_overhang.py",
    "analysis_v2/factors/cb_factors.py",
    "analysis_v2/factors/macro_beta.py",
    "analysis_v2/factors/strategy_a.py",
    "analysis_v2/factors/strategy_a_novel.py",
    "analysis_v2/factors/llm_factors.py",
    "analysis_v2/factors/migrated_jq.py",
    "analysis_v2/factors/portfolio_",
    "analysis_v2/factors/etf_alpha_layer.py",
    "analysis_v2/factors/independent_alpha_eval.py",
    "analysis_v2/factors/investor_attention.py",
    "analysis_v2/factors/stock_network_centrality.py",
    "analysis_v2/factors/industry_relative_valuation.py",
    "analysis_v2/factors/industry_reversal.py",
    "analysis_v2/factors/style_quality.py",
    "analysis_v2/factors/guosheng.py",
    "analysis_v2/factors/cpv.py",
    "analysis_v2/factors/custom.py",
    "analysis_v2/factors/equity_issuance.py",
    "analysis_v2/factors/jk2bt.py",
    "analysis_v2/factors/smart_money_20.py",
    "analysis_v2/factors/synergy_factor.py",
    "analysis_v2/factors/quality_composite.py",
    "analysis_v2/factors/salience_str.py",
    "analysis_v2/factors/smallcap_value.py",
    "analysis_v2/factors/statistical_arbitrage.py",
    "analysis_v2/factors/style_growth.py",
    "analysis_v2/factors/style_value.py",
    "analysis_v2/factors/volume_extended.py",
    "analysis_v2/factors/compound.py",
    "analysis_v2/factors/intraday.py",
    "analysis_v2/factors/seasonality.py",
    "analysis_v2/factors/size_derived.py",
    "analysis_v2/factors/volatility_extended.py",
    "analysis_v2/factors/consolidation.py",
    "analysis_v2/factors/pca_factors.py",
    "analysis_v2/factors/value_extended.py",
    "analysis_v2/factors/momentum_decomposition.py",
    "analysis_v2/factors/commercial/",
    "analysis_v2/factors/distress_valuation.py",
    "analysis_v2/factors/cta_factors.py",
    "analysis_v2/factors/higher_moment_risk.py",
    "analysis_v2/factors/liquidity_spread.py",
    "analysis_v2/factors/momentum_extended.py",
    "analysis_v2/factors/financials/leverage.py",
    "analysis_v2/factors/financials/valuation.py",
    "analysis_v2/factors/price_position.py",
    "analysis_v2/factors/financials/profitability.py",
    "analysis_v2/factors/technical.py",
    "analysis_v2/factors/qlib_alpha.py",
    "analysis_v2/factors/technical_talib.py",
)


def _make_identity(name: str):
    def _identity(value: pd.DataFrame) -> pd.DataFrame:
        return value.copy()

    _identity.__name__ = name
    return _identity


def _is_provider_source(source_file: str) -> bool:
    return any(source_file.startswith(prefix) for prefix in PROVIDER_BACKED_PREFIXES)


# Classification used only for the human-facing migration report
# (``report.provider_breakdown``). It does not affect which names become
# provider specs -- that is governed entirely by ``PROVIDER_BACKED_PREFIXES``
# and ``existing_names`` in ``provider_specs`` below.
_EXTERNAL_SOURCE_MARKERS = (
    "news_",
    "sector_news_factors.py",
    "macro.py",
    "macro_beta.py",
    "northbound.py",
    "analyst",
    "consensus_revision.py",
    "esg.py",
    "llm_factors.py",
    "dragon_tiger.py",
    "shareholder_structure.py",
    "chip_distribution.py",
    "events.py",
    "equity_issuance.py",
    "defense_macro.py",
    "defense_fund_flow.py",
    "investor_attention.py",
    "cb_factors.py",
    "commercial/analyst",
    "gs_quant_factors.py",
    "etf_timing/",
    "etf_alpha_layer.py",
)
_MACRO_NAMES = {
    "cpi_mom", "cpi_ppi_gap", "cpi_yoy", "gdp_yoy", "m1_m2_gap", "m1_yoy", "m2_yoy",
    "ppi_yoy", "export_yoy", "import_yoy", "trade_balance", "pmi_manufacturing",
    "pmi_non_manufacturing", "social_financing_yoy", "usd_cny", "yield_spread_10y_1y",
    "shibor_1w", "shibor_3m", "shibor_overnight", "shibor_ts_momentum",
    "bond_yield_10y", "bond_yield_1y", "bond_vol", "bond_price_momentum",
    "crude_oil_change_pct", "gold_change_pct", "gold_ts_momentum", "gold_vol",
    "oil_ts_momentum", "oil_vol", "fx_ts_momentum", "fx_vol", "qvix_300etf",
}
_INDUSTRY_RETURN_NAMES = {
    "agriculture_forestry_fishery", "automobile", "banking", "building_decoration",
    "building_materials", "chemical", "communications", "computer",
    "electronics", "environmental_protection", "food_beverage",
    "household_appliances", "light_manufacturing", "machinery", "media",
    "mining", "national_defense", "nonbank_finance", "nonferrous_metals",
    "pharmaceutical_biotech", "power_equipment", "real_estate", "retail_trade",
    "social_services", "steel", "textile_apparel", "transportation",
    "utilities",
}


def provider_reason(name: str) -> str:
    """Classify an active provider spec's data dependency for reporting.

    Returns one of ``"pit_field"`` (disclosure-timed fundamental/PIT field
    passthrough), ``"intraday"`` (minute-bar dependent), ``"external"``
    (news/macro/analyst/ESG/LLM/... upstream dataset) or ``"unclassified"``
    (still provider-backed but not yet bucketed -- a candidate for a future
    migration batch).
    """

    # Deferred: catalog/default.py imports provider_specs (this module), so an
    # eager top-level `from .catalog import inventory` here would be circular
    # with catalog/__init__.py's own `from .default import CATALOG`.
    from .catalog import inventory as legacy_inventory

    source = ""
    for record in legacy_inventory.records():
        if record.get("canonical_name") == name:
            source = record.get("source_file", "")
            break
    if name.startswith("ai_") or name in _MACRO_NAMES or name in _INDUSTRY_RETURN_NAMES:
        return "external"
    if any(marker in source for marker in _EXTERNAL_SOURCE_MARKERS):
        return "external"
    if "intraday" in source or "intraday" in name:
        return "intraday"
    if name.startswith("raw_"):
        return "pit_field"
    return "unclassified"


def provider_specs(
    existing: Iterable[str] = (),
    existing_aliases: Iterable[str] = (),
) -> tuple[FactorSpec, ...]:
    """Build active specs for provider-owned legacy names not yet canonicalized."""

    from .catalog import inventory as legacy_inventory

    alias_targets = legacy_inventory.alias_targets()
    existing_names = set(existing)
    existing_alias_set = {a.lower() for a in existing_aliases}
    distinct_alias_targets = {
        target for alias, target in alias_targets.items() if alias.lower() != target.lower()
    }
    grouped: dict[str, list[str]] = {}
    for record in legacy_inventory.records():
        name = record.get("canonical_name")
        source = record.get("source_file", "")
        if not isinstance(name, str) or not isinstance(source, str):
            continue
        if not _is_provider_source(source) and record.get("status") != "duplicate-registration":
            continue
        if name in existing_names:
            continue
        if name.lower() in existing_alias_set and name not in distinct_alias_targets:
            continue
        item_aliases = grouped.setdefault(name, [])
        for alias in record.get("aliases", ()):
            if not isinstance(alias, str):
                continue
            target = alias_targets.get(alias.lower())
            if target is None or target == name:
                item_aliases.append(alias)

    # Runtime aliases are authoritative when duplicate registrations disagree
    # about ownership.  Add only aliases whose resolved target is this provider.
    for alias, target in alias_targets.items():
        if target in grouped and target not in existing_names:
            grouped[target].append(alias)

    result: list[FactorSpec] = []
    alias_claims: dict[str, str] = {}
    for name, raw_aliases in sorted(grouped.items()):
        aliases_list: list[str] = []
        for alias in dict.fromkeys(raw_aliases):
            key = alias.lower()
            if key not in alias_claims:
                alias_claims[key] = name
                aliases_list.append(alias)
        aliases = tuple(aliases_list)
        compute = _make_identity(name)
        result.append(
            FactorSpec(
                name=name,
                compute=compute,
                inputs={"value": f"provider.{name}"},
                category="provider",
                aliases=aliases,
                description=(
                    "Provider-backed factor contract. The upstream provider must supply "
                    "the point-in-time date×symbol panel under provider.<name>."
                ),
            )
        )
    return tuple(result)


__all__ = ["PROVIDER_BACKED_PREFIXES", "provider_reason", "provider_specs"]
