from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from factor_compute import (
    CATALOG,
    CompositePanelProvider,
    FactorRunner,
    ParquetStorePanelProvider,
    QDataProviderError,
    TusharePanelProvider,
    UnsupportedReferenceError,
    loader_from_provider,
)
from factor_compute.qdata_provider import _as_of_panel


def _build_fixture_store(root):
    dates = pd.bdate_range("2026-01-05", periods=10)
    syms = ["000001.SZ", "600519.SH"]

    daily_rows, val_rows, mf_rows = [], [], []
    for i, dt in enumerate(dates):
        for j, sym in enumerate(syms):
            base = 10.0 * (j + 1)
            close = base + i * 0.5
            pre = base + (i - 1) * 0.5 if i > 0 else base - 0.5
            daily_rows.append(
                {
                    "symbol": sym, "date": dt.strftime("%Y-%m-%d"),
                    "open": close - 0.1, "high": close + 0.3, "low": close - 0.3,
                    "close": close, "pre_close": pre,
                    "volume": 1000.0 + i * 10, "amount": (1000.0 + i * 10) * close,
                    "turnover_rate": 0.02 + 0.001 * i, "adjust": "none", "_source": "tushare",
                }
            )
            val_rows.append(
                {
                    "symbol": sym, "date": dt.strftime("%Y-%m-%d"), "pub_date": dt.strftime("%Y-%m-%d"),
                    "pe_ratio": 12.0 + i, "pe_ttm": 11.5 + i, "pb_ratio": 1.5 + 0.05 * i,
                    "ps_ratio": 2.0, "pcf_ratio": 8.0, "peg_ratio": 1.1,
                    "market_cap": 1e9 * (j + 1), "circulating_market_cap": 8e8 * (j + 1),
                    "total_shares": 1e8, "dv_ratio": 0.03 + 0.001 * j, "dv_ttm": 0.032 + 0.001 * j,
                    "_source": "tushare",
                }
            )
            mf_rows.append(
                {
                    "symbol": sym, "date": dt.strftime("%Y-%m-%d"),
                    "net_inflow": 1e5 * (i - 4), "super_large_net_inflow": 6e4 * (i - 4),
                    "large_net_inflow": 4e4 * (i - 4), "small_net_inflow": -5e4 * (i - 4),
                    "net_inflow_pct": 1.5 * (i - 4), "_source": "tushare",
                }
            )
    # Poison synthetic_fixture row that MUST be filtered out
    daily_rows.append(
        {
            "symbol": "000000.SZ", "date": "2026-01-05",
            "open": 999.0, "high": 999.0, "low": 999.0, "close": 999.0, "pre_close": 999.0,
            "volume": 1.0, "amount": 1.0, "turnover_rate": 0.01, "adjust": "none", "_source": "synthetic_fixture",
        }
    )

    pd.DataFrame(daily_rows).to_parquet(root / "stock_daily_2026.parquet")
    pd.DataFrame(val_rows).to_parquet(root / "stock_valuation_2026.parquet")
    pd.DataFrame(mf_rows).to_parquet(root / "money_flow_2026.parquet")

    pd.DataFrame([
        {"symbol": "000001.SZ", "report_date": "2025-09-30", "pub_date": "2025-10-30", "operating_revenue": 1000.0, "operating_cost": 600.0, "operating_profit": 250.0, "total_profit": 260.0, "net_profit": 200.0, "interest_expense": 10.0, "eps": 2.0, "_source": "tushare"},
        {"symbol": "000001.SZ", "report_date": "2025-12-31", "pub_date": "2026-01-12", "operating_revenue": 1500.0, "operating_cost": 900.0, "operating_profit": 400.0, "total_profit": 420.0, "net_profit": 320.0, "interest_expense": 12.0, "eps": 3.2, "_source": "tushare"},
    ]).to_parquet(root / "financial_income.parquet")
    pd.DataFrame([
        {"symbol": "000001.SZ", "report_date": "2025-09-30", "pub_date": "2025-10-30", "total_assets": 2000.0, "total_liabilities": 1000.0, "total_equity": 1000.0, "equity_parent": 1000.0, "current_assets": 800.0, "current_liabilities": 400.0, "inventory": 100.0, "total_shares": 100.0, "_source": "tushare"},
    ]).to_parquet(root / "financial_balance.parquet")
    pd.DataFrame([
        {"symbol": "000001.SZ", "industry_l1": "银行", "industry": "银行", "industry_code": "801780"},
        {"symbol": "600519.SH", "industry_l1": "食品饮料", "industry": "白酒", "industry_code": "801120"},
    ]).to_parquet(root / "industry.parquet")
    pd.DataFrame([
        {"date": "2026-01-05", "yield_cn_10y": 2.15, "yield_cn_2y": 1.70, "yield_cn_spread_10_2": 0.45, "cn_gdp_yoy": 5.0},
        {"date": "2026-01-12", "yield_cn_10y": 2.20, "yield_cn_2y": 1.70, "yield_cn_spread_10_2": 0.50, "cn_gdp_yoy": 5.0},
    ]).to_parquet(root / "bond_yield.parquet")
    pd.DataFrame([
        {"symbol": "000001.SZ", "announce_date": "2026-01-06", "repurchase_amount": 5e7, "_source": "tushare"},
    ]).to_parquet(root / "repurchase.parquet")
    pd.DataFrame([
        {"symbol": "000001.SZ", "report_date": "2025-04-30", "opinion_type": "标准无保留意见", "_source": "tushare"},
    ]).to_parquet(root / "audit_opinion.parquet")
    pd.DataFrame([
        {"date": "2026-01-05", "symbol": "000001.SZ", "broker": "机构专用", "buy_amount": 1e7, "sell_amount": 2e6, "net_amount": 8e6, "type": "buy", "_source": "tushare"},
        {"date": "2026-01-05", "symbol": "000001.SZ", "broker": "东方财富拉萨营业部", "buy_amount": 3e6, "sell_amount": 5e6, "net_amount": -2e6, "type": "sell", "_source": "tushare"},
    ]).to_parquet(root / "dragon_tiger_detail.parquet")
    pd.DataFrame([
        {"symbol": "AU0", "date": "2026-01-05", "close": 620.0, "open_interest": 100000.0},
        {"symbol": "AU0", "date": "2026-01-06", "close": 626.2, "open_interest": 105000.0},
    ]).to_parquet(root / "commodity_futures_daily.parquet")


def test_parquet_provider_excludes_synthetic_and_supports_v6_namespaces(tmp_path):
    _build_fixture_store(tmp_path)
    prov = ParquetStorePanelProvider(tmp_path)

    close = prov.load("daily.close", "2026-01-05", "2026-01-16", 0)
    assert "000000.SZ" not in close.columns
    assert np.allclose(prov.load("daily.change", "2026-01-05", "2026-01-16", 0)["000001.SZ"], 0.5)
    assert np.allclose(prov.load("valuation.dv_ttm", "2026-01-05", "2026-01-16", 0)["000001.SZ"], 0.032)

    # Event & LHB & Cross-Asset v6 checks
    rep = prov.load("event.repurchase_amount", "2026-01-05", "2026-01-16", 0)
    assert rep.loc[pd.Timestamp("2026-01-05"), "000001.SZ"] == 0.0
    assert rep.loc[pd.Timestamp("2026-01-06"), "000001.SZ"] == pytest.approx(5e7)

    aud = prov.load("event.audit_opinion", "2026-01-05", "2026-01-16", 0)
    assert aud.loc[pd.Timestamp("2026-01-05"), "000001.SZ"] == pytest.approx(1.0)

    inst = prov.load("lhb.inst_net_amount", "2026-01-05", "2026-01-16", 0)
    assert inst.loc[pd.Timestamp("2026-01-05"), "000001.SZ"] == pytest.approx(8e6)
    retail = prov.load("lhb.retail_net_amount", "2026-01-05", "2026-01-16", 0)
    assert retail.loc[pd.Timestamp("2026-01-05"), "000001.SZ"] == pytest.approx(-2e6)

    gold = prov.load("cross_asset.gold_price", "2026-01-05", "2026-01-16", 0)
    assert gold.loc[pd.Timestamp("2026-01-06"), "000001.SZ"] == pytest.approx(626.2)


def test_strict_pit_pub_date_and_derived_ratios(tmp_path):
    _build_fixture_store(tmp_path)
    prov = ParquetStorePanelProvider(tmp_path)

    rev = prov.load("fundamental.revenue", "2026-01-05", "2026-01-16", 0)
    assert rev.loc[pd.Timestamp("2026-01-09"), "000001.SZ"] == pytest.approx(1000.0)
    assert rev.loc[pd.Timestamp("2026-01-12"), "000001.SZ"] == pytest.approx(1500.0)

    roe = prov.load("pit.roe", "2026-01-05", "2026-01-16", 0)
    assert roe.loc[pd.Timestamp("2026-01-09"), "000001.SZ"] == pytest.approx(0.20)
    assert roe.loc[pd.Timestamp("2026-01-12"), "000001.SZ"] == pytest.approx(0.32)


def test_factor_runner_executes_v6_factors_and_coverage_thresholds(tmp_path):
    _build_fixture_store(tmp_path)
    prov_real = ParquetStorePanelProvider(tmp_path, enable_optional_external_hooks=False)
    prov_full = ParquetStorePanelProvider(tmp_path, enable_optional_external_hooks=True)

    pure_specs = [
        CATALOG.get(n)
        for n in CATALOG.list()
        if "provider.future_return_1d" not in CATALOG.get(n).inputs.values()
    ]
    real_unlocked = sum(1 for s in pure_specs if set(s.inputs.values()) <= set(prov_real.supported_references))
    full_wired = sum(1 for s in pure_specs if set(s.inputs.values()) <= set(prov_full.supported_references))
    assert real_unlocked >= 2740
    assert full_wired == len(pure_specs)

    runner = FactorRunner(CATALOG, loader_from_provider(prov_real))
    out = runner.compute(["MA5", "PE", "raw_finance_indicators_roe", "repurchase_intensity"], start="2026-01-09", end="2026-01-16")
    assert {"ma_5", "pe_ratio", "raw_finance_indicators_roe", "repurchase_intensity"}.issubset(out.columns)


def test_vectorized_as_of_panel_matches_pit_tiebreak():
    frame = pd.DataFrame([
        {"symbol": "A", "report_date": "2025-09-30", "pub_date": "2025-10-25", "v": 10.0},
        {"symbol": "A", "report_date": "2025-09-30", "pub_date": "2025-11-01", "v": 12.0},
        {"symbol": "A", "report_date": "2025-12-31", "pub_date": "2026-03-10", "v": 20.0},
        {"symbol": "A", "report_date": "2025-06-30", "pub_date": "2026-03-15", "v": 5.0},
    ])
    dates = pd.to_datetime(["2025-10-24", "2025-10-25", "2025-11-01", "2026-03-09", "2026-03-10", "2026-03-16"])
    panel = _as_of_panel(frame, value_field="v", evaluation_dates=dates, instruments=["A"], date_field="report_date", require_published=True)
    vals = panel["A"].tolist()
    assert np.isnan(vals[0])
    assert vals[1:] == [10.0, 12.0, 12.0, 20.0, 20.0]


def test_tushare_provider_requires_token_and_composite_fallback(tmp_path, monkeypatch):
    monkeypatch.delenv("TUSHARE_TOKEN", raising=False)
    with pytest.raises(QDataProviderError):
        TusharePanelProvider()

    _build_fixture_store(tmp_path)
    comp = CompositePanelProvider([ParquetStorePanelProvider(tmp_path)])
    assert not comp.load("daily.close", "2026-01-05", "2026-01-16", 0).empty
    with pytest.raises(UnsupportedReferenceError):
        comp.load("nonexistent.field", "2026-01-05", "2026-01-16", 0)
