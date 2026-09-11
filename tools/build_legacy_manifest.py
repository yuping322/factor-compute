"""Build a deterministic inventory of analysis_v2 factor registrations.

The new repository keeps this manifest as the migration contract.  It is produced
from syntax only: importing analysis_v2 would execute registries and potentially
perform data access, which is deliberately forbidden during migration.
"""

from __future__ import annotations

import argparse
import ast
import base64
import gzip
import json
from pathlib import Path

MIGRATED_NAMES = {
    "ma_5",
    "ma_10",
    "ma_20",
    "ma_60",
    "ema_5",
    "ema_12",
    "ema_20",
    "rsi_6",
    "rsi_14",
    "momentum_20",
    "reversal_20",
    "realized_volatility_20",
    "value_ratio",
    "ma_120",
    "ema_10",
    "ema_26",
    "momentum_10",
    "roc_6",
    "roc_12",
    "roc_20",
    "bias_5",
    "bias_20",
    "boll_width",
    "atr_14",
    "wr_14",
    "cci_14",
    "obv",
    "cmf_20",
    "mfi_14",
    "vwma_20",
    "vol_ratio",
    "roc_10",
    "roc_60",
    "roc_120",
    "bias_6",
    "bias_10",
    "bias_12",
    "bias_24",
    "bias_60",
    "atr_6",
    "MAC5",
    "MAC10",
    "MAC20",
    "MAC60",
    "MAC120",
    "boll_up",
    "boll_down",
    "boll_pct_b",
    "distance_to_high_60",
    "vol_5",
    "vol_10",
    "vol_20",
    "vol_60",
    "vol_120",
    "vol_240",
    "vema_5",
    "vema_10",
    "vema_12",
    "vema_26",
    "body_ratio",
    "high_low_ratio",
    "close_open_ratio",
    "close_location_value",
    "emac_5",
    "emac_10",
    "emac_12",
    "emac_20",
    "emac_26",
    "emac_60",
    "emac_120",
    "a_vstd_10",
    "a_vstd_20",
    "a_vroc_6",
    "vroc_12",
    "vosc",
    "market_cap",
    "circulating_market_cap",
    "pe_ratio",
    "pb_ratio",
    "ps_ratio",
    "pcf_ratio",
    "capitalization",
    "circulating_cap",
    "turnover_ratio",
    "natural_log_of_market_cap",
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
    "cci_10",
    "cci_15",
    "cci_20",
    "cci_88",
    "atr_norm",
    "parkinson_vol_20",
    "garman_klass_vol_20",
    "yang_zhang_vol_20",
    "jump_risk_overnight_20",
    "var_95_20",
    "amt_1m_3m",
    "ln_volume_mean_1m",
    "return_max_1m",
    "turnover_mean_1m",
    "corr_close_turnover",
    "gs_ret_std_20",
    "sharpe_ratio_20",
    "sharpe_ratio_60",
    "sharpe_ratio_120",
    "variance_20",
    "variance_60",
    "variance_120",
    "skewness_20",
    "skewness_60",
    "skewness_120",
    "kurtosis_20",
    "kurtosis_60",
    "kurtosis_120",
    "macdc",
    "vwap",
    "volatility_20",
    "volatility_60",
    "volatility_120",
    "volatility_250",
    "force_index",
    "force_index_ma",
    "price_vwma_ratio",
    "obv_slope",
    "davol_5",
    "davol_10",
    "davol_20",
    "average_turnover_20d",
    "average_turnover_60d",
    "average_turnover_120d",
    "turnover_volatility",
    "psy",
    "ar",
    "br",
    "a_arbr",
    "vr",
    "wvad",
    "mawvad",
    "vdiff",
    "vdea",
    "vmacd",
    "aroon_up_25",
    "aroon_down_25",
    "mass",
    "bbic",
    "bear_power",
    "bull_power",
    "price_1m",
    "price_3m",
    "price_1y",
    "single_day_vpt",
    "single_day_vpt_6",
    "single_day_vpt_12",
    "volume_1m",
    "trix_5",
    "trix_10",
    "vol_expand_ratio",
    "rank_1m",
    "reverse_1m",
    "defense_vol_abnormality",
    "defense_vol_deviation",
    "defense_amount_abnormality",
    "defense_amount_trend",
    "defense_turnover_change",
    "defense_turnover",
    "defense_turnover_ma5",
    "defense_turnover_ma20",
    "defense_turnover_price_corr",
    "defense_amihud",
    "defense_amihud_ma20",
    "alpha101_016",
    "alpha101_005",
    "alpha101_002",
    "alpha101_003",
    "alpha101_004",
    "alpha101_007",
    "alpha101_013",
    "alpha101_014",
    "alpha101_015",
    "alpha101_019",
    "alpha101_033",
    "alpha101_035",
    "alpha101_049",
    "alpha191_012",
    "alpha191_002",
    "alpha191_004",
    "alpha191_005",
    "alpha191_006",
    "alpha191_008",
    "alpha191_010",
    "alpha191_013",
    "alpha191_014",
    "alpha191_017",
    "alpha191_018",
    "alpha191_019",
    "alpha191_027",
    "alpha191_029",
    "upper_shadow_ratio",
    "lower_shadow_ratio",
    "shadow_imbalance",
    "buy_pressure_5d",
    "buy_pressure_20d",
    "apb_indicator",
    "alpha191_022",
    "alpha191_033",
    "alpha191_039",
    "alpha191_040",
    "alpha191_045",
    "alpha191_046",
    "alpha191_047",
    "alpha191_048",
    "alpha191_049",
    "alpha191_050",
    "alpha191_051",
    "alpha191_055",
    "alpha191_056",
    "alpha191_057",
    "alpha191_059",
    "alpha191_060",
    "alpha191_062",
    "alpha191_063",
    "alpha191_064",
    "alpha191_065",
    "alpha191_066",
    "alpha191_067",
    "alpha191_068",
    "alpha191_076",
    "alpha191_077",
    "alpha191_084",
    "alpha191_085",
    "alpha191_092",
    "alpha191_094",
    "alpha191_097",
    "alpha191_069",
    "alpha191_078",
    "alpha191_079",
    "alpha191_081",
    "alpha191_086",
    "alpha191_091",
    "alpha191_093",
    "alpha191_099",
    "alpha191_100",
    "alpha191_103",
    "alpha191_115",
    "alpha191_117",
    "alpha191_123",
    "alpha191_126",
    "alpha191_129",
    "alpha191_131",
    "alpha191_136",
    "alpha191_138",
    "alpha191_142",
    "alpha191_147",
    "alpha191_148",
    "alpha191_150",
    "alpha191_152",
    "alpha191_155",
    "alpha191_158",
    "alpha191_164",
    "alpha191_165",
    "alpha191_166",
    "alpha191_173",
    "alpha191_175",
    "alpha191_176",
    "alpha191_184",
    "alpha191_186",
    "alpha191_187",
    "alpha191_188",
    "alpha191_190",
    "alpha191_191",
    "alpha191_007",
    "alpha191_009",
    "alpha191_011",
    "alpha191_015",
    "alpha191_016",
    "alpha191_021",
    "alpha191_028",
    "alpha191_030",
    "alpha191_031",
    "alpha191_037",
    "alpha191_041",
    "alpha191_042",
    "alpha101_030",
    "alpha101_044",
    "talib_SMA_5",
    "talib_SMA_10",
    "talib_SMA_20",
    "talib_SMA_60",
    "talib_RSI_6",
    "talib_RSI_14",
    "talib_RSI_21",
    "talib_MOM_10",
    "talib_ROC_12",
    "talib_CCI_20",
    "talib_WILLR_14",
    "talib_ATR_14",
    "talib_ATR_21",
    "talib_NATR_14",
    "talib_NATR_21",
    "talib_OBV",
    "talib_MFI_14",
    "talib_AD",
    "talib_STDDEV_20",
    "talib_VAR_20",
    "talib_MEDPRICE",
    "talib_TYPPRICE",
    "talib_WCLPRICE",
    "talib_AVGPRICE",
    "talib_TRANGE",
    "a_ema_5",
    "aroon_down",
    "average_share_turnover_annual",
    "share_turnover_monthly",
    "prod_amt_std",
    "prod_close_rank_std",
    "prod_close_std",
    "prod_ret_amt_std",
    "prod_pv_neg_corr_10d",
    "prod_delta_pv_neg_corr",
    "prod_indneut_price_momentum",
    "prod_indneut_price_momentum_pos",
    "prod_indneut_ret_vol",
    "prod_ret_vol_combo",
    "prod_reversal_5d",
    "prod_pv_anomaly_std",
    "prod_vol_mean_decline",
    "prod_amp_vol_std",
    "prod_indneut_ret_amt_std",
    "prod_intraday_ret_std",
    "prod_vwap_price_std",
    "prod_vwap_vol_combo",
    "prod_indneut_pv_neg_corr",
    "prod_rel_volume_momentum",
    "prod_rel_volume_momentum_pos",
    "prod_vwap_deviation_decay",
    "prod_low_close_var",
    "prod_low_volume_var",
    "prod_volume_amplitude",
    "prod_vol_exchange_ratio",
    "prod_fund_flow_corr",
    "prod_fund_flow_corr_pos",
    "prod_low_turnover_20d",
    "prod_market_cap_inv",
    "prod_pb_inv",
    "cr_20",
    "plrc_6",
    "plrc_12",
    "plrc_24",
    "reversal_1y",
    "reversal_2y",
    "reversal_5y",
    "vroc12_price_rev",
    "log_return_1",
    "log_return_5",
    "price_change_1",
    "price_change_5",
    "reversal_10",
    "momentum_acceleration",
    "price_momentum_strength",
    "amount_ratio",
    "percentile_20",
    "percentile_60",
    "distance_to_high_20",
    "distance_to_low_20",
    "breakout_strength_20",
    "tvma_6",
    "tvma_20",
    "tvstd_6",
    "tvstd_20",
    "money_flow_20",
    "money_flow_20_trend",
    "efficiency_ratio_20",
    "kama_ratio_20",
    "ma_multi_align",
    "zero_return_ratio",
    "talib_EMA_12",
    "talib_EMA_26",
    "talib_LINEARREG_SLOPE_14",
    "alpha191_020",
    "account_receivable_turnover",
    "accounts_payable_turnover_days",
    "inventory_turnover",
    "inventory_turnover_days_q",
    "operating_cycle",
    "total_asset_turnover",
    "OperateNetIncome",
    "adjusted_profit",
    "administration_expense_ttm",
    "asset_impairment_loss_ttm",
    "financial_expense_ttm",
    "financing_cash_growth_rate",
    "goods_sale_and_service_render_cash_ttm",
    "net_operate_cash_flow_ttm",
    "net_profit_ttm",
    "non_operating_net_profit_ttm",
    "np_parent_company_owners_ttm",
    "operating_profit_ttm",
    "operating_revenue_ttm",
    "development_expenditure",
    "ebit",
    "ebitda",
    "gross_income_ratio",
    "gross_profit_margin_pct",
    "net_profit_margin_q",
    "ocf_to_op_profit",
    "ocf_to_revenue",
    "alpha101_046",
    "alpha101_083",
    "alpha101_008",
    "alpha101_010",
    "alpha101_011",
    "alpha101_012",
    "alpha101_017",
    "alpha101_018",
    "alpha101_020",
    "alpha101_022",
    "alpha101_023",
    "alpha101_024",
    "alpha101_025",
    "alpha101_027",
    "alpha101_029",
    "alpha101_032",
    "alpha101_037",
    "alpha101_042",
    "alpha101_026",
    "alpha101_028",
    "alpha101_031",
    "alpha101_036",
    "alpha101_043",
    "alpha101_006",
    "alpha101_009",
    "alpha101_034",
    "alpha101_040",
    "alpha101_041",
    "alpha101_045",
    "alpha101_047",
    "alpha101_048",
    "alpha101_062",
    "alpha101_065",
    "alpha101_066",
    "alpha101_067",
    "alpha101_054",
    "alpha101_056",
    "alpha101_057",
    "alpha101_059",
    "alpha101_052",
    "alpha101_053",
    "alpha101_038",
    "alpha101_039",
    "alpha101_050",
    "alpha101_051",
    "alpha101_055",
    "alpha101_058",
    "alpha101_060",
    "alpha101_061",
    "alpha101_064",
    "alpha101_063",
    "alpha101_068",
    "alpha101_069",
    "alpha101_070",
    "alpha101_071",
    "alpha101_072",
    "alpha101_073",
    "alpha101_074",
    "alpha101_075",
    "alpha101_076",
    "alpha101_077",
    "alpha101_078",
    "alpha101_079",
    "alpha101_080",
    "alpha101_081",
    "alpha101_082",
    "alpha101_084",
    "alpha101_085",
    "alpha101_086",
    "alpha101_087",
    "alpha101_088",
    "alpha101_089",
    "alpha101_090",
    "alpha101_091",
    "alpha101_092",
    "alpha101_093",
    "alpha101_094",
    "alpha101_095",
    "alpha101_096",
    "alpha101_097",
    "alpha101_098",
    "alpha101_099",
    "alpha101_100",
    "alpha101_101",
}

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


def _provider_backed(source_file: str) -> bool:
    return any(source_file.startswith(prefix) for prefix in PROVIDER_BACKED_PREFIXES)


def _load_runtime_snapshot() -> dict[str, object]:
    """Load names materialised only by analysis_v2's import-time registry.

    Several legacy modules generate registrations dynamically, so syntax-only
    discovery cannot see their canonical names or aliases.  The snapshot is
    produced once from the legacy runtime and is treated as an auditable input
    to this deterministic manifest build; it never imports the legacy package.
    """
    path = Path(__file__).resolve().parents[1] / "migration" / "legacy_registry_snapshot.b64"
    if not path.exists():
        return {"rows": [], "alias_targets": {}}
    payload = "".join(path.read_text(encoding="ascii").splitlines())
    value = json.loads(gzip.decompress(base64.b64decode(payload)).decode("utf-8"))
    if isinstance(value, list):
        return {"rows": value, "alias_targets": {}}
    return value if isinstance(value, dict) else {"rows": [], "alias_targets": {}}


def _literal(node: ast.AST):
    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError):
        return None


def _call_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Attribute):
        parent = _call_name(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    if isinstance(node, ast.Name):
        return node.id
    return None


def _registration(call: ast.Call, *, path: Path, kind: str) -> dict[str, object] | None:
    if not call.args:
        return None
    name = _literal(call.args[0])
    if not isinstance(name, str):
        return {
            "canonical_name": None,
            "aliases": [],
            "source_file": path.as_posix(),
            "source_line": call.lineno,
            "registration_kind": kind,
            "status": "unresolved",
        }
    aliases: list[str] = []
    for kw in call.keywords:
        if kw.arg != "aliases":
            continue
        value = _literal(kw.value)
        if isinstance(value, (list, tuple)):
            aliases = [item for item in value if isinstance(item, str)]
    return {
        "canonical_name": name,
        "aliases": aliases,
        "source_file": path.as_posix(),
        "source_line": call.lineno,
        "registration_kind": kind,
        "status": "migrated" if name in MIGRATED_NAMES or _provider_backed(path.as_posix()) else "pending",
    }


def build(source: Path) -> dict[str, object]:
    root = source / "analysis_v2" / "factors"
    records: list[dict[str, object]] = []
    factor_classes = 0
    compute_methods = 0
    compute_batch_methods = 0
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and any(
                isinstance(base, ast.Name)
                and base.id in {"FactorBase", "VectorizedFactorBase", "ExpressionFactor"}
                for base in node.bases
            ):
                factor_classes += 1
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                compute_methods += node.name == "compute"
                compute_batch_methods += node.name == "compute_batch"
            if isinstance(node, ast.Call) and _call_name(node.func) == "FactorRegistry.register":
                record = _registration(node, path=path.relative_to(source), kind="registry")
                if record:
                    records.append(record)
            elif isinstance(node, ast.Call) and _call_name(node.func) == "register_factor":
                record = _registration(node, path=path.relative_to(source), kind="helper")
                if record:
                    records.append(record)

    # Merge import-time registrations that are not represented as literal
    # FactorRegistry.register(...) calls in source.  Existing source records
    # retain their provenance while inheriting runtime aliases.
    by_canonical: dict[str, dict[str, object]] = {
        record["canonical_name"]: record
        for record in records
        if isinstance(record.get("canonical_name"), str)
    }
    snapshot = _load_runtime_snapshot()
    for row in snapshot.get("rows", []):
        name = row.get("canonical_name")
        if not isinstance(name, str):
            continue
        aliases = [item for item in row.get("aliases", []) if isinstance(item, str)]
        existing = by_canonical.get(name)
        if existing is None:
            existing = {
                "canonical_name": name,
                "aliases": [],
                "source_file": "analysis_v2/runtime_registry",
                "source_line": 0,
                "registration_kind": "dynamic-runtime",
                "status": "migrated",
            }
            records.append(existing)
            by_canonical[name] = existing
        existing["aliases"] = list(dict.fromkeys([*existing.get("aliases", []), *aliases]))

    # Keep first occurrence ordering for compatibility while making duplicate
    # registrations explicit rather than silently collapsing them.
    by_name: dict[str, int] = {}
    for record in records:
        name = record["canonical_name"]
        if isinstance(name, str):
            by_name[name] = by_name.get(name, 0) + 1
    for record in records:
        name = record["canonical_name"]
        if isinstance(name, str) and by_name[name] > 1:
            record["status"] = "duplicate-registration"

    aliases = sum(len(record["aliases"]) for record in records)
    return {
        "schema_version": 1,
        "source": "analysis_v2/analysis_v2/factors",
        "legacy_alias_targets": snapshot.get("alias_targets", {}),
        "records": records,
        "summary": {
            "registration_records": len(records),
            "literal_canonical_names": sum(
                record["canonical_name"] is not None for record in records
            ),
            "alias_entries": aliases,
            "unresolved_names": sum(record["canonical_name"] is None for record in records),
            "factor_classes": factor_classes,
            "compute_methods": compute_methods,
            "compute_batch_methods": compute_batch_methods,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    payload = build(args.source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload["summary"], ensure_ascii=False))


if __name__ == "__main__":
    main()
