"""Small, independently valued fixtures through both public provider paths."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from factor_compute import get_factors
from factor_compute.parquet_tushare_provider import ParquetStorePanelProvider
from factor_compute.qdata_provider import QDataPanelProvider


def providers(tmp_path, dates, **tables):
    client = SimpleNamespace(resolved_snapshot_id="test", snapshot=lambda _: None)
    q = QDataPanelProvider(client, instruments=("A",))
    q._calendar_dates = lambda: dates

    def query(dataset, *, columns, start, end, **kwargs):
        df = tables[dataset]
        key = "report_date" if "report_date" in df else "announce_date"
        return df.loc[
            pd.to_datetime(df[key]).between(start or "1900-01-01", end),
            list(columns or df.columns),
        ].copy()

    q._query_frame = query
    tables["stock_daily"] = pd.DataFrame({"symbol": "A", "date": dates, "close": 10.0})
    for name, df in tables.items():
        df.to_parquet(tmp_path / f"{name}.parquet")
    return q, ParquetStorePanelProvider(tmp_path, instruments=("A",))


def statements():
    return pd.DataFrame(
        {
            "symbol": "A",
            "report_type": "1",
            "report_date": pd.date_range("2023-03-31", periods=6, freq="QE"),
            "pub_date": pd.to_datetime(
                [
                    "2023-04-18",
                    "2023-08-22",
                    "2023-10-25",
                    "2024-04-15",
                    "2024-04-15",
                    "2024-08-01",
                ]
            ),
            "net_profit": [10, 30, 60, 100, 50, 110],
            "operating_profit": [10, 30, 60, 100, 50, 110],
            "operating_revenue": [100, 300, 600, 1000, 200, 500],
            "total_assets": [100, 105, 110, 115, 120, 125],
        }
    )


def test_report_clock(tmp_path):
    dates = pd.bdate_range("2024-04-12", "2024-08-02")
    df = statements()
    correction = df.iloc[[0]].assign(pub_date=pd.Timestamp("2024-04-23"), net_profit=12)
    df = pd.concat([correction, df], ignore_index=True)
    expected = {
        "earnings_ttm": 140,
        "earnings_yoy": 4,
        "inc_net_profit_yoy": 400,
        "inc_op_profit_yoy": 400,
        "revenue_growth": 1,
        "total_asset_growth_rate": 0.2,
        "operating_profit_growth_rate": 4,
        "net_profit_margin_q": 0.25,
        "profit_margin_ttm": 140 / 1100,
    }
    results = []
    for provider in providers(
        tmp_path, dates, financial_income=df, financial_balance=df
    ):
        result = get_factors(
            list(expected), loader=provider.load, start="2024-04-12", end="2024-08-02"
        ).xs("A", level="symbol")
        for name, value in expected.items():
            np.testing.assert_allclose(
                result[name].loc["2024-04-15":"2024-04-19"], value
            )
        assert result.earnings_ttm.loc["2024-04-23"] == 138
        assert result.earnings_yoy.loc["2024-04-23"] == pytest.approx(38 / 12)
        assert result.net_profit_margin_q.iloc[-1] == pytest.approx(60 / 300)
        assert result.profit_margin_ttm.iloc[-1] == pytest.approx(180 / 1200)
        results.append(result)
    pd.testing.assert_frame_equal(*results, check_freq=False)


def test_missing_period_invalidates_result(tmp_path):
    df = statements().drop(4)
    for provider in providers(
        tmp_path, pd.bdate_range("2024-07-31", "2024-08-02"), financial_income=df
    ):
        result = get_factors(
            ["earnings_ttm", "earnings_yoy", "net_profit_margin_q"],
            loader=provider.load,
            start="2024-07-31",
            end="2024-08-02",
        )
        assert result.earnings_ttm.iloc[0] == 100
        assert result.iloc[-1].isna().all()


def test_old_quarterly_panels_require_distinct_periods():
    values = pd.DataFrame(
        {"A": [10, 20, 30, 40, 50]}, index=statements().report_date[:5]
    )
    panels = {"fundamental.earnings_quarterly": values, "fundamental.earnings": values}
    result = get_factors(["earnings_ttm", "earnings_yoy"], panels=panels)
    assert result.iloc[-1].tolist() == [140, 4]
    gap = values.drop(values.index[2])
    assert np.isnan(
        get_factors(
            "earnings_ttm", panels={"fundamental.earnings_quarterly": gap}
        ).iloc[-1, 0]
    )
    with pytest.raises(ValueError, match="one row per quarter"):
        get_factors(
            "earnings_yoy",
            panels={
                "fundamental.earnings": values.set_axis(
                    pd.bdate_range("2024-04-02", periods=5)
                )
            },
        )


def test_growth_history_and_cli_batch(tmp_path):
    from factor_compute.qdata_provider import _GROWTH_252
    from run_factors import _PanelCache

    dates = pd.bdate_range("2023-05-01", periods=400)
    df = statements()
    for col in [
        "eps",
        "net_profit_cut",
        "total_profit",
        "total_equity",
        "operating_cf",
        "financing_cf",
    ]:
        df[col] = df.net_profit
    start, end = str(dates[0].date()), str(dates[-1].date())
    for provider in providers(
        tmp_path,
        dates,
        financial_income=df,
        financial_balance=df,
        financial_cashflow=df,
    ):
        for ref in sorted(_GROWTH_252):
            full = provider.load(ref, start, end, 0)
            assert full.iloc[:252].isna().all().all()
            assert full.iloc[252, 0] == 4.0
            for lb in [0, 120]:
                short = provider.load(ref, end, end, lb)
                pd.testing.assert_frame_equal(
                    full.tail(lb + 1), short, check_freq=False
                )
            mixed = _PanelCache(provider, {ref: 130}, end, end)
            for lb in (0, 130, 0):
                pd.testing.assert_frame_equal(
                    mixed(ref, end, end, lb), full.tail(lb + 1), check_freq=False
                )


@pytest.mark.parametrize(
    "roe,margin,passes", [(1.99, 4.99, False), (2.0, 5.0, False), (2.01, 5.01, True)]
)
def test_percentage_boundaries(tmp_path, roe, margin, passes):
    dates = pd.bdate_range("2023-04-20", periods=390)
    df = statements().assign(
        total_equity=100.0,
        net_profit=roe,
        operating_revenue=100.0,
        total_profit=margin,
        interest_expense=0.0,
        operating_revenue_yoy=20.0,
    )
    end = str(dates[-1].date())
    names = ["ha_smallmid_highroe_lowturn", "ha_roic_oplev_inflection"]
    for provider in providers(
        tmp_path, dates, financial_income=df, financial_balance=df
    ):

        def load(ref, start, end, lb, source=provider):
            if ref.startswith(("daily.", "valuation.")):
                return pd.DataFrame(1.0, index=dates[-lb - 1 :], columns=list("ABCDE"))
            series = source.load(ref, start, end, lb)["A"]
            return pd.DataFrame({symbol: series for symbol in "ABCDE"})

        assert load("pit.roe_pct", end, end, 0).iloc[-1, 0] == pytest.approx(roe)
        assert load("pit.ebit_margin_pct", end, end, 0).iloc[-1, 0] == pytest.approx(
            margin
        )
        assert load("pit.operating_profit_yoy_pct", end, end, 0).iloc[-1, 0] > 20.0
        result = get_factors(names, loader=load, start=end, end=end)
        assert (result.notna().to_numpy() == passes).all()
        fixed = {
            ref: load(ref, end, end, 120)
            for ref in (
                "daily.close",
                "daily.turnover_rate",
                "valuation.circulating_market_cap",
                "pit.operating_revenue_yoy",
                "pit.operating_profit_yoy_pct",
                "pit.ebit_margin_pct",
                "pit.roe_pct",
            )
        }
        manual = {ref.removesuffix("_pct"): value for ref, value in fixed.items()}
        pd.testing.assert_frame_equal(
            result, get_factors(names, panels=manual, start=end, end=end)
        )
        manual["pit.operating_profit_yoy"] = manual["pit.operating_revenue_yoy"]
        assert (
            get_factors(names[1], panels=manual, start=end, end=end).isna().all().all()
        )


def test_disclosure_flows_and_expiry(tmp_path):
    dates = pd.bdate_range("2024-04-05", periods=55)
    rep = pd.DataFrame(
        {
            "symbol": "A",
            "announce_date": ["2024-04-06"] * 3 + ["2024-04-09"],
            "repurchase_amount": [100.0, 100.0, 20.0, 10.0],
        }
    )
    forecast = pd.DataFrame(
        {"symbol": ["A"], "announce_date": ["2024-04-06"], "change_ratio_lower": [75.0]}
    )
    for provider in providers(
        tmp_path, dates, repurchase=rep, performance_forecast=forecast
    ):
        start, end = "2024-04-05", str(dates[-1].date())
        flow = provider.load("event.repurchase_flow", start, end, 0)
        assert flow.A.sum() == 130
        assert flow.A.iloc[:4].tolist() == [0, 120, 10, 0]
        assert provider.load("event.repurchase_flow", end, end, 0).iloc[0, 0] == 0
        assert (
            provider.load("fundamental.repurchase_amount", start, end, 0).iloc[-1, 0]
            == 10
        )
        state = provider.load("event.forecast_lower_45d", start, end, 0)
        assert state.A.notna().sum() == 46
        assert state.A.iloc[46] == 75 and np.isnan(state.A.iloc[47])
        assert np.isnan(
            provider.load("event.forecast_lower_45d", end, end, 0).iloc[0, 0]
        )


def test_event_versions_and_unknown(tmp_path):
    from factor_compute.qdata_provider import QDataProviderError, _announcement_panel

    dates = pd.bdate_range("2024-01-01", periods=5)
    data = pd.DataFrame(
        {
            "symbol": "A",
            "plan_id": "p",
            "announce_date": dates[:4],
            "status": ["progress", "progress", "revision", "withdrawn"],
            "repurchase_amount": [10.0, 30.0, 25.0, np.nan],
        }
    )
    actual = _announcement_panel(data, "repurchase_amount", dates, ["A", "B"])
    assert actual.A.tolist() == [10, 20, -5, -25, 0] and actual.B.sum() == 0
    with pytest.raises(QDataProviderError, match="plan_id"):
        _announcement_panel(
            data.drop(columns="plan_id"), "repurchase_amount", dates, ["A"]
        )
    with pytest.raises(QDataProviderError, match="Missing event"):
        _announcement_panel(pd.DataFrame(), "repurchase_amount", dates, ["A"])
    cancelled = _announcement_panel(
        data.assign(change_ratio_lower=60.0), "change_ratio_lower", dates, ["A"]
    )
    assert cancelled.A.iloc[3:].isna().all()
    with pytest.raises(QDataProviderError, match="publication date"):
        providers(
            tmp_path,
            dates,
            audit_opinion=pd.DataFrame(
                {
                    "symbol": ["A"],
                    "report_date": ["2022-12-31"],
                    "opinion_type": ["标准无保留意见"],
                }
            ),
        )[1].load("event.audit_opinion", None, None, 0)


def test_market_history_and_output_pool(tmp_path, monkeypatch):
    from factor_compute import get_factors_from_qdata

    dates = pd.bdate_range("2020-08-21", periods=4)
    codes = ["300001.SZ", "000002.SZ", "000003.SZ"]
    daily = pd.DataFrame(
        {
            "symbol": codes * 4,
            "date": dates.repeat(3),
            "amount": [10, 20, 40] * 4,
            "pre_close": 100.0,
            "close": [
                110.0,
                110.0,
                100.0,
                110.0,
                110.0,
                100.0,
                120.0,
                90.0,
                100.0,
                np.nan,
                np.nan,
                np.nan,
            ],
        }
    )
    industry = pd.DataFrame(
        {
            "symbol": codes + [codes[1]],
            "industry_l1": ["X", "Y", "X", "X"],
            "in_date": dates[[0, 0, 1, 1]],
            "pub_date": dates[[0, 0, 1, 2]],
        }
    )
    daily.to_parquet(tmp_path / "stock_daily.parquet")
    industry.to_parquet(tmp_path / "industry.parquet")
    pq = ParquetStorePanelProvider(tmp_path, instruments=codes)
    q = QDataPanelProvider(
        SimpleNamespace(resolved_snapshot_id="test", snapshot=lambda _: None),
        instruments=codes,
    )
    q._calendar_dates = lambda: dates
    q._query_frame = lambda dataset, **kw: industry if dataset == "industry" else daily
    for provider in (q, pq):
        amount = provider.load("cross_asset.industry_amount", None, None, 0)
        assert amount.iloc[:, 0].tolist() == [10, 50, 70, 70]
        assert np.isnan(amount.iloc[0, 2])
        for side, expected in [("up", [2, 1, 1, np.nan]), ("down", [0, 0, 1, np.nan])]:
            flags = provider.load(f"cross_asset.limit_{side}_count", None, None, 0)
            np.testing.assert_allclose(flags.iloc[:, 0], expected, equal_nan=True)

    def from_root(root, *, instruments, **kwargs):
        assert list(instruments) == codes
        return q

    monkeypatch.setattr(QDataPanelProvider, "from_root", from_root)
    request = {
        "names": "etf_limit_up_ratio_5d_ma",
        "qdata_root": "test",
        "universe": codes,
        "start": "2020-08-21",
        "end": "2020-08-26",
    }
    result = get_factors_from_qdata(**request)
    assert result.iloc[-1].isna().all()
    assert result.iloc[0, 0] == 1.0
    subset = get_factors_from_qdata(**request, symbols=codes[:1])
    pd.testing.assert_frame_equal(
        subset, result.loc[result.index.get_level_values("symbol") == codes[0]]
    )


def test_eight_samples_split_and_cli_order(tmp_path, monkeypatch, capsys):
    import run_factors
    from factor_compute import CATALOG

    dates = pd.bdate_range("2021-01-04", periods=800)
    periods = pd.date_range("2020-12-31", periods=13, freq="QE")
    df = pd.DataFrame(
        {
            "symbol": "A",
            "report_type": "1",
            "report_date": periods,
            "pub_date": periods + pd.Timedelta(days=10),
            "operating_revenue": 100.0,
            "operating_cost": np.arange(13) + 35.0,
            "total_assets": 200.0,
            "total_equity": 150.0,
            "net_profit": np.arange(13) + 20.0,
        }
    )
    q, pq = providers(tmp_path, dates, financial_income=df, financial_balance=df)
    names = ["roa_ttm_8y", "roe_ttm_8y", "margin_stability", "DEGM_8y", "degm_ttm_8y"]
    end = str(dates[-1].date())
    start = str(dates[0].date())
    full = get_factors(names, loader=q.load, start=start, end=end)
    assert full.iloc[-1].notna().all()
    assert [CATALOG.get(n).lookback for n in names] == [441, 441, 441, 693, 693]
    for provider in (q, pq):
        for i, j in [(710, 743), (744, 799), (799, 799)]:
            part = get_factors(
                names[::-1],
                start=str(dates[i].date()),
                end=str(dates[j].date()),
                loader=provider.load,
            )
            pd.testing.assert_frame_equal(
                part[names], full.iloc[i : j + 1], check_freq=False
            )
    monkeypatch.setattr(run_factors, "_build_provider", lambda args, symbols: q)
    path = tmp_path / "batch.parquet"
    for batch in [names[2:3], names[::-1]]:
        assert (
            run_factors.main(
                [
                    "--start",
                    end,
                    "--end",
                    end,
                    "--symbols",
                    "A",
                    "--universe",
                    "all",
                    "--factors",
                    ",".join(batch),
                    "--save",
                    str(path),
                ]
            )
            == 0
        )
        pd.testing.assert_frame_equal(
            pd.read_parquet(path), full.tail(1)[batch], check_freq=False
        )
    assert "coverage margin_stability: ok" in capsys.readouterr().out


def test_risk_inputs_cannot_assume_safe():
    from factor_compute import CATALOG

    values = pd.DataFrame({"A": [1.0]}, index=pd.to_datetime(["2024-02-01"]))
    for name in [
        "gate_double_high_cash_debt",
        "gate_ar_inv_surge_anomaly",
        "gate_ocf_ni_divergence_2q",
    ]:
        spec = CATALOG.get(name)
        inputs = dict.fromkeys(spec.inputs, values)
        inputs["industry"] = values * np.nan
        assert spec.compute(**inputs).isna().all().all()


def test_compatibility_manifest():
    import csv
    from pathlib import Path

    from factor_compute import CATALOG
    from tools.dump_catalog_snapshot import audit_rows

    path = Path(__file__).parents[1] / "docs" / "factor-compatibility.csv"
    rows = audit_rows()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        assert list(csv.DictReader(stream)) == rows
    index = {row["正式名"]: row for row in rows}
    assert set(index) == set(CATALOG.list(status=None))
    for name, row in index.items():
        assert CATALOG.get(name).name == name
        for alias in filter(None, row["有效别名"].split(" | ")):
            assert CATALOG.get(alias).name == name
    assert index["future_return_1d"]["用途限制"] == "仅评估标签"
    assert index["chip_lhb_inst_vs_retail_20d"]["用途限制"] == "仅入场"
    for name in [
        "ind_neutral_rev3m_low_vol_60d",
        "ind_neutral_ov_minus_id_20d",
        "ind_neutral_ocf_minus_capex_yield",
    ]:
        assert index[name]["用途限制"] == "仅过滤"
    assert "networkcap_assets" in index["non_current_asset_ratio"]["冲突别名"]
    assert "sales_growth" in index["revenue_growth"]["有效别名"]
    assert "alpha191_031" in index["alpha191_030"]["同指纹候选"]
    assert index["dividend_yield_ttm"]["口径与方向"].endswith("代理")
    assert "历史生效日" in index["ind_neutral_low_vol_60d"]["合约限制"]
    assert (
        index["net_profit_margin_q"]["合成值SHA256"]
        != index["profit_margin_ttm"]["合成值SHA256"]
    )


def test_statement_selection_does_not_depend_on_future_reports(tmp_path):
    dates = pd.bdate_range("2023-04-18", "2023-08-23")
    df = statements().iloc[:2].copy()
    df["report_type"] = ["6", "1"]
    for provider in providers(tmp_path, dates, financial_income=df):
        for ref in ["fundamental.net_profit", "fundamental.net_profit_quarterly"]:
            short = provider.load(ref, "2023-04-18", "2023-04-20", 0)
            long = provider.load(ref, "2023-04-18", "2023-08-23", 0)
            pd.testing.assert_frame_equal(short, long.iloc[:3])
            assert short.isna().all().all()
        assert long.isna().all().all()  # No mixing of parent Q1 and consolidated H1.


def test_mixed_disclosure_timezone():
    from factor_compute.qdata_provider import _financial_panel

    df = statements().iloc[:1].copy()
    df["pub_date"] = df.pub_date.dt.tz_localize("UTC")
    dates = pd.date_range("2023-04-17", periods=3, tz="UTC")
    panel = _financial_panel(df, "net_profit", "quarterly", dates, ["A"])
    assert panel.index.equals(dates)
    np.testing.assert_allclose(panel.A, [np.nan, 10.0, 10.0], equal_nan=True)


def test_industry_older_correction_cannot_replace_new_membership():
    from factor_compute.qdata_provider import _as_of_string_panel

    dates = pd.date_range("2024-01-01", periods=5)
    frame = pd.DataFrame(
        {
            "symbol": "A",
            "industry_l1": ["old", "new", "old-revised", "new-revised"],
            "in_date": dates[[0, 2, 0, 2]],
            "pub_date": dates[[0, 2, 3, 4]],
            "out_date": [dates[2], pd.NaT, dates[2], pd.NaT],
        }
    )
    panel = _as_of_string_panel(
        frame,
        value_field="industry_l1",
        date_field="pub_date",
        evaluation_dates=dates,
        instruments=["A"],
    )
    assert panel.A.tolist() == ["old", "old", "new", "new", "new-revised"]


def test_unrelated_missing_timestamp_does_not_block_requested_symbol():
    from factor_compute.qdata_provider import _announcement_panel

    dates = pd.bdate_range("2024-04-22", periods=3)
    events = pd.DataFrame(
        {
            "symbol": ["A", "B"],
            "announce_date": [dates[1], pd.NaT],
            "repurchase_amount": [10.0, 20.0],
        }
    )
    assert _announcement_panel(
        events, "repurchase_amount", dates, ["A"]
    ).A.tolist() == [0, 10, 0]
