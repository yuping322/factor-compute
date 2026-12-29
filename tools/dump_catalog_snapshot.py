"""Generate the frozen catalog structure snapshot used by test_catalog_snapshot.py.

Run after any change that is expected to affect canonical names, aliases,
status, category, lookback, inputs, list() order, or the migration report --
review the diff before committing the regenerated file.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from factor_compute.catalog import CATALOG
from factor_compute.migration.report import migration_report, provider_breakdown

_OUT = Path(__file__).parents[1] / "tests" / "data" / "catalog_snapshot.json"


def build_snapshot() -> dict:
    ordered = CATALOG.list(status=None)
    specs = {
        spec.name: {
            "category": spec.category,
            "status": spec.status,
            "lookback": spec.lookback,
            "inputs": dict(sorted(spec.inputs.items())),
            "aliases": sorted(spec.aliases),
        }
        for spec in CATALOG.values()
    }
    # The resolved alias -> canonical table, read directly off the frozen
    # catalog: this is the ground truth the compiler must reproduce exactly,
    # including the post-hoc legacy_alias_targets overwrite in catalog.py
    # that a spec's own `.aliases` tuple does not capture.
    lookup = dict(sorted(CATALOG._aliases.items()))
    return {
        "list_order": ordered,
        "specs": specs,
        "lookup": lookup,
        "migration_report": migration_report(),
        "provider_breakdown": provider_breakdown(),
    }


def _contract_notes(refs: set[str]) -> set[str]:
    """Static requirements for requirements-qdata.txt (c2ef5076), never a live probe."""
    notes = set()
    for ref in refs:
        if ref.startswith(("industry.", "cross_asset.industry_")):
            notes.add("industry 缺历史生效日")
        if ref.startswith("analyst."):
            notes.add("analyst_forecast 缺 pub_date，另核预测字段与财年")
        if ref.startswith("shareholder.") and ref != "shareholder.total_shares":
            if ref.startswith("shareholder.num_") or ref in {
                "shareholder.avg_hold_shares",
                "shareholder.count_change_pct",
            }:
                notes.add("shareholder 缺 pub_date")
            else:
                notes.add("缺 top10_holders 和真实发布时间")
        if ref.startswith("event.audit_opinion"):
            notes.add("audit_opinion 缺 announce_date")
        if ref == "event.repurchase_flow":
            notes.add("仅独立公告，进度和修订需 plan_id")
    return notes


def audit_rows() -> list[dict[str, str]]:
    """Join resolved names, restrictions and stored fingerprints without computing factors."""
    from factor_compute.qdata_provider import (
        _DERIVED_PIT_SPECS,
        _GROWTH_252,
        _PERCENT_INPUTS,
        _REPORT_INPUTS,
        QDataPanelProvider,
    )

    snapshot = build_snapshot()
    numeric = json.loads((_OUT.parent / "factor_values_snapshot.json").read_text())
    by_hash: dict[str, list[str]] = defaultdict(list)
    digests = {k: v["sha256"] for k, v in numeric.items()}
    for name, digest in digests.items():
        by_hash[digest].append(name)
    aliases: dict[str, list[str]] = defaultdict(list)
    for alias, target in snapshot["lookup"].items():
        if alias != target.lower():
            aliases[target].append(alias)
    # supported_references is a table of class constants with no I/O.
    mapped = set(QDataPanelProvider.mapped_references())
    proxies = {
        "attention.stock_attention_index",
        "event.announcement_count",
        "cross_asset.qvix_300etf",
    }
    periods = {r for r in _DERIVED_PIT_SPECS if r.endswith(("_quarterly", "_ttm"))}
    periods.discard("fundamental.total_assets_quarterly")
    notes = {
        "alpha191_030": "031 直接复用 030",
        "alpha191_031": "直接调用 030",
        "reverse_1m": "20 日正向动量，与 momentum_20 同向",
        "momentum_20": "20 日正向动量",
        "dividend_yield_ttm": "正经营现金流和正净利的较小值除市值，分配能力代理",
        "dividend_growth_ttm": "分配能力代理的同比",
        "etf_limit_up_ratio_5d_ma": "按板块涨跌幅估计，非交易所实际限价",
        "gate_deducted_loss_streak_2y": "252 交易日间隔近似",
        "gate_ocf_ni_divergence_2q": "根据变化推断报告期",
        "gate_double_high_cash_debt": "根据变化推断年化倍数",
    }

    def join(items):
        return " | ".join(sorted(items))

    rows = []
    for name, spec in sorted(snapshot["specs"].items()):
        refs = set(spec["inputs"].values())
        missing = refs - mapped
        issues = _contract_notes(refs)
        description = CATALOG.get(name).description
        role = "待核准入"
        if name == "future_return_1d":
            role = "仅评估标签"
        elif spec["category"] == "risk_gate" or "PASS_12Y_GATE_ONLY" in description:
            role = "仅过滤"
        elif description.startswith("ENTRY_OVERLAY"):
            role = "仅入场"
        elif spec["category"] == "raw":
            role = "原始输入"
        conflicts = {
            a.lower(): CATALOG.get(a).name
            for a in spec["aliases"]
            if CATALOG.get(a).name != name
        }
        digest = digests.get(name, "")
        changes = set()
        if refs & (periods | _REPORT_INPUTS.keys()):
            changes.add("报告期间和修订")
        if refs & _GROWTH_252 or {_PERCENT_INPUTS.get(r) for r in refs} & _GROWTH_252:
            changes.add("252 日预热")
        if refs & _PERCENT_INPUTS.keys():
            changes.add("百分点输入")
        if refs & {"event.forecast_lower_45d", "event.repurchase_flow"}:
            changes.add("公告事件")
        if spec["lookback"] in {441, 693}:
            changes.add("八点采样")
        if name in {
            "gate_double_high_cash_debt",
            "gate_ar_inv_surge_anomaly",
            "gate_ocf_ni_divergence_2q",
        }:
            changes.add("风险门缺失或预热")
        if any(
            r.startswith(
                (
                    "cross_asset.industry_",
                    "cross_asset.limit_",
                    "event.audit_opinion",
                    "industry.",
                )
            )
            or r
            in {
                "cross_asset.super_large_net_inflow",
                "cross_asset.margin_balance",
                "cross_asset.dragon_tiger_count",
            }
            for r in refs
        ):
            changes.add("行业或市场聚合或审计")
        unit = "待核"
        if name in {"inc_op_profit_yoy", "inc_net_profit_yoy"}:
            unit = "百分点"
        elif name == "earnings_ttm":
            unit = "净利润原币单位"
        elif refs & _REPORT_INPUTS.keys() or name in {
            "net_profit_margin_q",
            "profit_margin_ttm",
        }:
            unit = "小数比率"

        frequency = "按输入日期"
        if refs & (periods | _REPORT_INPUTS.keys()):
            frequency = "按报告期计算后日频展开"
        elif refs & {"event.forecast_lower_45d", "event.repurchase_flow"}:
            frequency = "公告对齐交易日"
        elif spec["lookback"] in {441, 693}:
            frequency = "每63交易日采样，共8点"
        elif "252 日预热" in changes:
            frequency = "交易日同比"
        if spec["category"] == "high_attack":
            unit = (
                "横截面百分位"
                if name
                in {
                    "ha_smallmid_highroe_lowturn",
                    "ha_roic_oplev_inflection",
                    "ha_multi_horizon_clean_accel",
                    "ha_margin_roe_inflection",
                    "ha_repurchase_intensity_mom",
                    "ha_forecast_high_surprise",
                }
                else unit
            )

        rows.append(
            {
                "正式名": name,
                "分类": spec["category"],
                "用途限制": role,
                "QData映射": "未映射"
                if missing
                else "代理默认关闭"
                if refs & proxies
                else "须核来源"
                if issues
                else "已映射未测覆盖",
                "未映射输入": join(missing),
                "合约限制": join(issues),
                "默认关闭代理": join(refs & proxies),
                "相对5a587caf复核范围": join(changes),
                "声明回看": str(spec["lookback"]),
                "频率": frequency,
                "已知输出单位": unit,
                "版本核验": "需按新口径复核" if changes else "以FE版本清单为准",
                "口径与方向": notes.get(name, ""),
                "有效别名": join(aliases[name]),
                "冲突别名": join(f"{a} → {b}" for a, b in conflicts.items()),
                "指纹不同的重定向": join(
                    a
                    for a, b in conflicts.items()
                    if digest and digests.get(b) and digest != digests[b]
                ),
                "同指纹候选": join(set(by_hash[digest]) - {name}),
                "合成值SHA256": digest,
                "输入": join(refs),
                "原登记描述": description,
            }
        )
    return rows


def write_audit(path: Path) -> None:
    rows = audit_rows()
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {path} ({len(rows)} specs)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--audit-csv", type=Path, help="export read-only compatibility audit only"
    )
    args = parser.parse_args()
    if args.audit_csv:
        write_audit(args.audit_csv)
        return
    snapshot = build_snapshot()
    _OUT.write_text(
        json.dumps(snapshot, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"wrote {_OUT} ({len(snapshot['specs'])} specs, {len(snapshot['lookup'])} lookup keys)"
    )


if __name__ == "__main__":
    main()
