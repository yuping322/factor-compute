"""Build a deterministic inventory of analysis_v2 factor registrations.

The new repository keeps this manifest as the migration contract.  It is produced
from syntax only: importing analysis_v2 would execute registries and potentially
perform data access, which is deliberately forbidden during migration.
"""

from __future__ import annotations

import argparse
import ast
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
        "status": "migrated" if name in MIGRATED_NAMES else "pending",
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
