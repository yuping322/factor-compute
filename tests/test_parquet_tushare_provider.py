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
        {"symbol": "000001.SZ", "report_date": "2025-04-30", "announce_date": "2025-05-02", "opinion_type": "标准无保留意见", "_source": "tushare"},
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


def test_parquet_default_hfq_and_pit_industry(tmp_path):
    pd.DataFrame([
        {"symbol": "000001.SZ", "date": "2026-01-05", "open": 10.0, "high": 10.5, "low": 9.8, "close": 10.0, "pre_close": 10.0, "volume": 100.0, "amount": 1000.0, "turnover_rate": 0.01, "adjust": "none"},
        {"symbol": "000001.SZ", "date": "2026-01-05", "open": 20.0, "high": 21.0, "low": 19.6, "close": 20.0, "pre_close": 20.0, "volume": 100.0, "amount": 2000.0, "turnover_rate": 0.01, "adjust": "hfq"},
    ]).to_parquet(tmp_path / "stock_daily.parquet")
    # Dated industry table: switches from 银行 to 计算机 on 2026-01-07
    pd.DataFrame([
        {"symbol": "000001.SZ", "in_date": "2026-01-06", "industry_l1": "银行"},
        {"symbol": "000001.SZ", "in_date": "2026-01-08", "industry_l1": "计算机"},
    ]).to_parquet(tmp_path / "industry.parquet")

    prov = ParquetStorePanelProvider(tmp_path)
    assert prov.prefer_adjust == "hfq"
    close = prov.load("daily.close", "2026-01-05", "2026-01-05", 0)
    assert close.loc[pd.Timestamp("2026-01-05"), "000001.SZ"] == pytest.approx(20.0)

    # Expand daily dates to test industry transition
    dates = pd.to_datetime(["2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08"])
    pd.DataFrame([
        {"symbol": "000001.SZ", "date": d.strftime("%Y-%m-%d"), "open": 20.0, "high": 21.0, "low": 19.6, "close": 20.0, "pre_close": 20.0, "volume": 100.0, "amount": 2000.0, "turnover_rate": 0.01, "adjust": "hfq"}
        for d in dates
    ]).to_parquet(tmp_path / "stock_daily.parquet")
    prov2 = ParquetStorePanelProvider(tmp_path)
    ind = prov2.load("industry.sw_l1", "2026-01-05", "2026-01-08", 0)
    assert pd.isna(ind.loc[pd.Timestamp("2026-01-05"), "000001.SZ"])
    assert ind.loc[pd.Timestamp("2026-01-06"), "000001.SZ"] == "银行"
    assert ind.loc[pd.Timestamp("2026-01-07"), "000001.SZ"] == "银行"
    assert ind.loc[pd.Timestamp("2026-01-08"), "000001.SZ"] == "计算机"

    # Undated industry raises when allow_static_industry=False
    pd.DataFrame([{"symbol": "000001.SZ", "industry_l1": "银行"}]).to_parquet(tmp_path / "industry.parquet")
    prov_strict = ParquetStorePanelProvider(tmp_path, allow_static_industry=False)
    with pytest.raises(QDataProviderError):
        prov_strict.load("industry.sw_l1", "2026-01-05", "2026-01-08", 0)


def test_parquet_pit_refuses_report_date_fallback_and_fixes_restricted_release(tmp_path):
    _build_fixture_store(tmp_path)
    # Missing pub_date / ann_date / announce_date MUST raise QDataProviderError
    pd.DataFrame([
        {"symbol": "000001.SZ", "report_date": "2025-12-31", "num_shareholders": 50000.0},
    ]).to_parquet(tmp_path / "shareholder.parquet")
    pd.DataFrame([
        {"symbol": "000001.SZ", "report_date": "2025-12-31", "eps_mean": 2.5},
    ]).to_parquet(tmp_path / "analyst_forecast.parquet")
    # restricted_release announced on 2026-01-06, releasing on 2026-01-20
    pd.DataFrame([
        {"symbol": "000001.SZ", "announce_date": "2026-01-06", "release_date": "2026-01-20", "release_shares": 1e6},
    ]).to_parquet(tmp_path / "restricted_release.parquet")

    prov = ParquetStorePanelProvider(tmp_path)
    with pytest.raises(QDataProviderError):
        prov.load("shareholder.num_shareholders", "2026-01-05", "2026-01-16", 0)
    with pytest.raises(QDataProviderError):
        prov.load("analyst.eps_mean", "2026-01-05", "2026-01-16", 0)

    rr = prov.load("event.restricted_release_shares", "2026-01-05", "2026-01-16", 0)
    assert rr.loc[pd.Timestamp("2026-01-05"), "000001.SZ"] == 0.0
    assert rr.loc[pd.Timestamp("2026-01-06"), "000001.SZ"] == pytest.approx(1e6)


def test_parquet_limit_board_rules_and_consecutive_streaks(tmp_path):
    rows = [
        # ChiNext 300001.SZ: +10% before 2020-08-24 is limit-up; +10% on 2020-08-24 is NOT
        {"symbol": "300001.SZ", "date": "2020-08-20", "open": 10.0, "high": 11.0, "low": 10.0, "close": 11.0, "pre_close": 10.0, "volume": 100.0, "amount": 1100.0, "turnover_rate": 0.01, "adjust": "hfq"},
        {"symbol": "300001.SZ", "date": "2020-08-21", "open": 11.0, "high": 12.1, "low": 11.0, "close": 12.1, "pre_close": 11.0, "volume": 100.0, "amount": 1210.0, "turnover_rate": 0.01, "adjust": "hfq"},
        {"symbol": "300001.SZ", "date": "2020-08-24", "open": 12.1, "high": 13.31, "low": 12.1, "close": 13.31, "pre_close": 12.1, "volume": 100.0, "amount": 1331.0, "turnover_rate": 0.01, "adjust": "hfq"},
        # STAR 688001.SH: needs 20%
        {"symbol": "688001.SH", "date": "2020-08-20", "open": 10.0, "high": 11.0, "low": 10.0, "close": 11.0, "pre_close": 10.0, "volume": 100.0, "amount": 1100.0, "turnover_rate": 0.01, "adjust": "hfq"},
        {"symbol": "688001.SH", "date": "2020-08-21", "open": 11.0, "high": 13.2, "low": 11.0, "close": 13.2, "pre_close": 11.0, "volume": 100.0, "amount": 1320.0, "turnover_rate": 0.01, "adjust": "hfq"},
        {"symbol": "688001.SH", "date": "2020-08-24", "open": 13.2, "high": 15.84, "low": 13.2, "close": 15.84, "pre_close": 13.2, "volume": 100.0, "amount": 1584.0, "turnover_rate": 0.01, "adjust": "hfq"},
        # BSE 920001.BJ: needs 30%
        {"symbol": "920001.BJ", "date": "2020-08-20", "open": 10.0, "high": 12.0, "low": 10.0, "close": 12.0, "pre_close": 10.0, "volume": 100.0, "amount": 1200.0, "turnover_rate": 0.01, "adjust": "hfq"},
        {"symbol": "920001.BJ", "date": "2020-08-21", "open": 12.0, "high": 15.6, "low": 12.0, "close": 15.6, "pre_close": 12.0, "volume": 100.0, "amount": 1560.0, "turnover_rate": 0.01, "adjust": "hfq"},
        {"symbol": "920001.BJ", "date": "2020-08-24", "open": 15.6, "high": 20.28, "low": 15.6, "close": 20.28, "pre_close": 15.6, "volume": 100.0, "amount": 2028.0, "turnover_rate": 0.01, "adjust": "hfq"},
    ]
    pd.DataFrame(rows).to_parquet(tmp_path / "stock_daily.parquet")
    prov = ParquetStorePanelProvider(tmp_path)
    lu_flag = prov.load("limit.up_flag", "2020-08-20", "2020-08-24", 0)
    lu_times = prov.load("limit.up_times", "2020-08-20", "2020-08-24", 0)

    assert lu_flag["300001.SZ"].tolist() == [1.0, 1.0, 0.0]
    assert lu_times["300001.SZ"].tolist() == [1.0, 2.0, 0.0]
    assert lu_flag["688001.SH"].tolist() == [0.0, 1.0, 1.0]
    assert lu_times["688001.SH"].tolist() == [0.0, 1.0, 2.0]
    assert lu_flag["920001.BJ"].tolist() == [0.0, 1.0, 1.0]
    assert lu_times["920001.BJ"].tolist() == [0.0, 1.0, 2.0]


def test_parquet_proxy_gating_and_futures_normalization(tmp_path):
    _build_fixture_store(tmp_path)
    # Multi-contract futures with wildly different units (gold ~600 vs copper ~70000)
    pd.DataFrame([
        {"symbol": "AU0", "date": "2026-01-05", "close": 600.0},
        {"symbol": "AU0", "date": "2026-01-06", "close": 660.0},
        {"symbol": "CU0", "date": "2026-01-05", "close": 70000.0},
        {"symbol": "CU0", "date": "2026-01-06", "close": 77000.0},
    ]).to_parquet(tmp_path / "commodity_futures_daily.parquet")

    prov_strict = ParquetStorePanelProvider(tmp_path)
    assert prov_strict.allow_proxies is False
    for ref in ("cross_asset.qvix_300etf", "attention.stock_attention_index", "event.announcement_count"):
        with pytest.raises(QDataProviderError):
            prov_strict.load(ref, "2026-01-05", "2026-01-16", 0)

    prov_proxy = ParquetStorePanelProvider(tmp_path, allow_proxies=True)
    assert not prov_proxy.load("cross_asset.qvix_300etf", "2026-01-05", "2026-01-16", 0).empty
    assert not prov_proxy.load("attention.stock_attention_index", "2026-01-05", "2026-01-16", 0).empty
    ann = prov_proxy.load("event.announcement_count", "2026-01-05", "2026-01-16", 0)
    assert (ann == 0.0).all().all()

    fut = prov_strict.load("futures.close", "2026-01-05", "2026-01-06", 0)
    # Both contracts grew +10% -> normalized index moves 100.0 -> 110.0
    assert fut.loc[pd.Timestamp("2026-01-05"), "000001.SZ"] == pytest.approx(100.0)
    assert fut.loc[pd.Timestamp("2026-01-06"), "000001.SZ"] == pytest.approx(110.0)


def test_tushare_security_retry_hfq_macro_and_analyst(monkeypatch):
    import io
    import json
    import urllib.error
    import urllib.request

    prov = TusharePanelProvider(token="dummy-token", instruments=["000001.SZ"], max_retries=2, backoff_base=0.0)
    assert prov.API_URL.startswith("https://")
    assert "daily.close" in prov.supported_references
    assert "macro.social_financing_yoy" in prov.supported_references
    assert "analyst.rating_score" in prov.supported_references

    captured_headers: list[str | None] = []
    calls = {"count": 0}

    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def _fake_urlopen(req, timeout=30):
        captured_headers.append(req.headers.get("User-agent") or req.headers.get("User-Agent"))
        calls["count"] += 1
        if calls["count"] == 1:
            raise urllib.error.HTTPError(req.full_url, 503, "Service Unavailable", hdrs=None, fp=None)
        payload = json.dumps({"code": 0, "data": {"fields": ["cal_date"], "items": [["20260105"]]}}).encode("utf-8")
        return _FakeResp(payload)

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    df = prov.query_api("trade_cal", {"exchange": "SSE"})
    assert len(df) == 1
    assert calls["count"] == 2
    assert captured_headers[0] == "factor-compute/0.1"

    # Mock query_api for lookback, hfq, macro lag/YoY, analyst FY1/FY2/target/rating
    def _mock_query(api_name, params, fields=""):
        if api_name == "trade_cal":
            return pd.DataFrame({"cal_date": ["20260102", "20260105", "20260116"]})
        if api_name == "daily":
            td = params["trade_date"]
            return pd.DataFrame({"ts_code": ["000001.SZ"], "trade_date": [td], "close": [10.0]})
        if api_name == "adj_factor":
            td = params["trade_date"]
            af = 2.0 if td == "20260102" else 2.5
            return pd.DataFrame({"ts_code": ["000001.SZ"], "trade_date": [td], "adj_factor": [af]})
        if api_name == "cn_pmi":
            return pd.DataFrame({"month": ["202512"], "pmi010000": [50.2]})
        if api_name == "sf_month":
            return pd.DataFrame({
                "month": ["202412", "202512"],
                "stk_endval": [400.0, 440.0],
                "inc_month": [20.0, 22.0],
            })
        if api_name == "report_rc":
            td = params["trade_date"]
            if td != "20260105":
                return pd.DataFrame()
            return pd.DataFrame({
                "ts_code": ["000001.SZ", "000001.SZ"],
                "trade_date": [td, td],
                "quarter": ["2026Q4", "2027Q4"],
                "eps": [1.5, 2.5],
                "min_price": [10.0, 20.0],
                "max_price": [14.0, 24.0],
                "rating": ["买入", "UNKNOWN_RATING"],
                "org_name": ["A", "B"],
            })
        raise AssertionError(f"Unexpected api_name: {api_name}")

    monkeypatch.setattr(prov, "query_api", _mock_query)

    close = prov.load("daily.close", "2026-01-05", "2026-01-16", lookback=1)
    assert pd.Timestamp("2026-01-02") in close.index
    assert close.loc[pd.Timestamp("2026-01-02"), "000001.SZ"] == pytest.approx(20.0)
    assert close.loc[pd.Timestamp("2026-01-05"), "000001.SZ"] == pytest.approx(25.0)

    pmi = prov.load("macro.pmi_manufacturing", "2026-01-05", "2026-01-16", 0)
    assert pmi.loc[pd.Timestamp("2026-01-05"), "000001.SZ"] == pytest.approx(50.2)

    sf = prov.load("macro.social_financing_yoy", "2026-01-05", "2026-01-16", 0)
    # 202512 published 2026-01-15 -> NaN on 2026-01-05, 10.0% YoY on 2026-01-16
    assert pd.isna(sf.loc[pd.Timestamp("2026-01-05"), "000001.SZ"])
    assert sf.loc[pd.Timestamp("2026-01-16"), "000001.SZ"] == pytest.approx(10.0)

    fy1 = prov.load("analyst.eps_mean_fy1", "2026-01-05", "2026-01-16", 0)
    fy2 = prov.load("analyst.eps_mean_fy2", "2026-01-05", "2026-01-16", 0)
    assert fy1.loc[pd.Timestamp("2026-01-05"), "000001.SZ"] == pytest.approx(1.5)
    assert fy2.loc[pd.Timestamp("2026-01-05"), "000001.SZ"] == pytest.approx(2.5)

    tgt = prov.load("analyst.target_price", "2026-01-05", "2026-01-16", 0)
    # Midpoints: (10+14)/2 = 12, (20+24)/2 = 22 -> mean = 17
    assert tgt.loc[pd.Timestamp("2026-01-05"), "000001.SZ"] == pytest.approx(17.0)

    rscore = prov.load("analyst.rating_score", "2026-01-05", "2026-01-16", 0)
    # UNKNOWN_RATING maps to NaN -> mean of [5.0, NaN] = 5.0
    assert rscore.loc[pd.Timestamp("2026-01-05"), "000001.SZ"] == pytest.approx(5.0)



def test_tushare_pre_close_ex_dividend_and_volume_hfq_scaling():
    """Tushare pre_close[t] multiplies adj_factor[t] (no shift(1)), and vol divides by adj_factor."""
    from factor_compute.parquet_tushare_provider import TusharePanelProvider

    prov = TusharePanelProvider(token="dummy", instruments=("000001.SZ",), price_adjustment="hfq")

    def fake_query_api(api_name, params, fields=""):
        if api_name == "trade_cal":
            return pd.DataFrame({"cal_date": ["20240509", "20240510"]})
        if api_name == "cn_pmi":
            assert params["start_m"] <= "202401"
            return pd.DataFrame({"month": ["202401", "202404"], "pmi010000": [49.2, 50.4]})
        return pd.DataFrame()

    def fake_fetch(api, trade_dates, fields=""):
        if api == "daily":
            return pd.DataFrame(
                {
                    "symbol": ["000001.SZ", "000001.SZ"],
                    "date": pd.to_datetime(["2024-05-09", "2024-05-10"]),
                    "close": [20.0, 10.0],
                    "pre_close": [20.0, 10.0],
                    "vol": [100.0, 200.0],
                }
            )
        if api == "adj_factor":
            return pd.DataFrame(
                {
                    "symbol": ["000001.SZ", "000001.SZ"],
                    "date": pd.to_datetime(["2024-05-09", "2024-05-10"]),
                    "adj_factor": [1.0, 2.0],
                }
            )
        return pd.DataFrame()

    prov.query_api = fake_query_api  # type: ignore[method-assign]
    prov.fetch_by_trade_dates = fake_fetch  # type: ignore[method-assign]

    close = prov.load("daily.close", "2024-05-09", "2024-05-10", 0)
    pre_close = prov.load("daily.pre_close", "2024-05-09", "2024-05-10", 0)
    vol = prov.load("daily.volume", "2024-05-09", "2024-05-10", 0)
    assert np.allclose(close.iloc[:, 0].to_numpy(), [20.0, 20.0])
    assert np.allclose(pre_close.iloc[:, 0].to_numpy(), [20.0, 20.0])
    assert np.allclose(vol.iloc[:, 0].to_numpy(), [100.0, 100.0])


def test_parquet_provider_defaults_allow_static_industry_false(tmp_path):
    from factor_compute.parquet_tushare_provider import ParquetStorePanelProvider

    prov = ParquetStorePanelProvider(tmp_path)
    assert prov.allow_static_industry is False
    assert prov.allow_proxies is False
