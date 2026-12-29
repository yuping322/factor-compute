from __future__ import annotations

import pandas as pd
import pytest

qdata = pytest.importorskip("qdata")


def _binding(dataset: str, source_id: str):
    from qdata.contracts import DEFAULT_CONTRACTS
    from qdata.providers import ProviderBinding

    return ProviderBinding(
        source_id=source_id,
        provider_family="fixture",
        upstream="fixture",
        endpoint=dataset,
        dataset=dataset,
        role="authoritative",
        priority=10,
        supported_fields=DEFAULT_CONTRACTS.get(dataset).field_names,
    )


def _service(root, frames):
    from qdata.ingestion import IngestionService
    from qdata.providers import FrameProvider, ProviderRegistry

    registry = ProviderRegistry()
    bindings = []
    for dataset, source_id, per_partition in frames:
        binding = _binding(dataset, source_id)
        bindings.append(binding)
        registry.register(source_id, FrameProvider(binding, per_partition))
    service = IngestionService(root, providers=registry)
    service.register_contracts()
    service.register_bindings(bindings)
    return service


def _publish_fixture(root):
    days = pd.bdate_range("2025-01-02", "2025-01-10").strftime("%Y-%m-%d").tolist()
    calendar = pd.DataFrame(
        {"date": days, "is_trading_day": True, "fetch_date": "2025-01-10"}
    )
    calendar_service = _service(
        root, [("trading_calendar", "fixture.calendar", {"2025-01-10": calendar})]
    )
    calendar_service.run(
        calendar_service.plan(
            ["trading_calendar"], start="2025-01-10", end="2025-01-10", mode="full"
        )
    )

    daily = {
        day: pd.DataFrame(
            {
                "symbol": ["000001.SZ"],
                "date": [day],
                "adjust": ["none"],
                "open": [10.0 + i],
                "high": [10.5 + i],
                "low": [9.5 + i],
                "close": [10.0 + i],
                "pre_close": [9.5 + i],
                "volume": [1000.0 + i],
                "amount": [10000.0 + i],
                "turnover_rate": [0.05],
            }
        )
        for i, day in enumerate(days)
    }
    factors = {
        day: pd.DataFrame(
            {
                "symbol": ["000001.SZ"],
                "date": [day],
                "adj_factor": [1.0],
            }
        )
        for day in days
    }
    valuation = {
        day: pd.DataFrame(
            {
                "symbol": ["000001.SZ"],
                "date": [day],
                "pub_date": [day],
                "pe_ratio": [10.0 + i],
                "pb_ratio": [1.0 + i / 10.0],
                "ps_ratio": [2.0],
                "pcf_ratio": [8.0],
                "market_cap": [1000000.0],
                "circulating_market_cap": [800000.0],
            }
        )
        for i, day in enumerate(days)
    }
    income = {
        day: pd.DataFrame(
            {
                "symbol": ["000001.SZ"],
                "report_date": [day],
                "pub_date": ["2025-01-11" if day == "2025-01-10" else day],
                "report_type": ["1"],
                "operating_revenue": [100.0 + i],
                "operating_cost": [60.0 + i],
            }
        )
        for i, day in enumerate(days)
    }
    service = _service(
        root,
        [
            ("stock_daily", "fixture.daily", daily),
            ("adj_factor", "fixture.adj", factors),
            ("stock_valuation", "fixture.valuation", valuation),
            ("financial_income", "fixture.income", income),
        ],
    )
    receipt = service.run(
        service.plan(
            ["stock_daily", "adj_factor", "stock_valuation"],
            start=days[0],
            end=days[-1],
            mode="full",
        )
    )
    service.run(
        service.plan(
            ["financial_income"], start=days[0], end=days[-1], mode="full"
        )
    )
    assert receipt.snapshot_id


def test_qdata_snapshot_runs_daily_and_valuation_factors(tmp_path):
    _publish_fixture(tmp_path)

    from factor_compute import get_factors_from_qdata

    result = get_factors_from_qdata(
        ["MA5", "PE"],
        str(tmp_path),
        start="2025-01-08",
        end="2025-01-10",
        symbols=["000001.SZ"],
    )

    assert list(result.index.names) == ["date", "symbol"]
    assert result.index.get_level_values("date").unique().strftime("%Y-%m-%d").tolist() == [
        "2025-01-08",
        "2025-01-09",
        "2025-01-10",
    ]
    assert result["ma_5"].round(6).tolist() == [12.0, 13.0, 14.0]
    assert result["pe_ratio"].tolist() == [14.0, 15.0, 16.0]


def test_qdata_financial_panel_respects_publication_date(tmp_path):
    _publish_fixture(tmp_path)

    from factor_compute import get_factors_from_qdata

    result = get_factors_from_qdata(
        "gross_income_ratio",
        str(tmp_path),
        start="2025-01-08",
        end="2025-01-10",
        symbols=["000001.SZ"],
    )

    assert result["gross_income_ratio"].round(6).tolist() == [
        round(40.0 / 104.0, 6),
        round(40.0 / 105.0, 6),
        round(40.0 / 105.0, 6),
    ]


def test_qdata_provider_uses_latest_calendar_revision(tmp_path):
    first = pd.DataFrame(
        {
            "date": ["2025-01-04", "2025-01-06"],
            "is_trading_day": [True, True],
            "fetch_date": ["2025-01-08"] * 2,
        }
    )
    latest = first.copy()
    latest["is_trading_day"] = [False, True]
    service = _service(
        tmp_path,
        [
            (
                "trading_calendar",
                "fixture.calendar",
                {"2025-01-08": first, "2025-01-09": latest},
            )
        ],
    )
    receipt = service.run(
        service.plan(
            ["trading_calendar"],
            start="2025-01-08",
            end="2025-01-09",
            mode="full",
        )
    )
    assert receipt.snapshot_id

    from factor_compute import QDataPanelProvider

    dates = QDataPanelProvider.from_root(tmp_path)._calendar_dates()

    assert dates.strftime("%Y-%m-%d").tolist() == ["2025-01-06"]


def test_qdata_provider_defaults_to_causal_hfq_and_scale_matches_vwap(tmp_path):
    days = pd.bdate_range("2025-01-02", "2025-01-10").strftime("%Y-%m-%d").tolist()
    assert len(days) >= 6
    calendar = pd.DataFrame(
        {"date": days, "is_trading_day": True, "fetch_date": days[-1]}
    )
    cal_svc = _service(tmp_path, [("trading_calendar", "fixture.calendar", {days[-1]: calendar})])
    cal_svc.run(cal_svc.plan(["trading_calendar"], start=days[-1], end=days[-1], mode="full"))

    # 2-for-1 split mid-window:
    # Pre-split: raw close=20.0, volume=1000, amount=20200 (raw vwap=20.2), adj_factor=1.0
    # Post-split: raw close=10.0, volume=2000, amount=20200 (raw vwap=10.1), adj_factor=2.0
    daily = {}
    factors = {}
    for i, day in enumerate(days):
        if i < 3:
            raw_c, raw_h, raw_l, vol, af = 20.0, 21.0, 19.0, 1000.0, 1.0
        else:
            raw_c, raw_h, raw_l, vol, af = 10.0, 10.5, 9.5, 2000.0, 2.0
        daily[day] = pd.DataFrame(
            {
                "symbol": ["000001.SZ"],
                "date": [day],
                "adjust": ["none"],
                "open": [raw_c],
                "high": [raw_h],
                "low": [raw_l],
                "close": [raw_c],
                "pre_close": [raw_c],
                "volume": [vol],
                "amount": [20200.0],
                "turnover_rate": [0.05],
            }
        )
        factors[day] = pd.DataFrame(
            {"symbol": ["000001.SZ"], "date": [day], "adj_factor": [af]}
        )

    svc = _service(
        tmp_path,
        [("stock_daily", "fixture.daily", daily), ("adj_factor", "fixture.adj", factors)],
    )
    svc.run(svc.plan(["stock_daily", "adj_factor"], start=days[0], end=days[-1], mode="full"))

    from factor_compute import QDataPanelProvider, get_factors_from_qdata

    provider = QDataPanelProvider.from_root(tmp_path)
    assert provider.price_adjustment == "hfq"

    close_panel = provider.load("daily.close", days[0], days[-1], 0)
    vol_panel = provider.load("daily.volume", days[0], days[-1], 0)
    # HFQ anchored at earliest day (af=1.0): continuous 20.0 close & 1000.0 split-adjusted volume
    assert close_panel["000001.SZ"].round(9).tolist() == [20.0] * len(days)
    assert vol_panel["000001.SZ"].round(9).tolist() == [1000.0] * len(days)

    res = get_factors_from_qdata(
        ["vwap_deviation"],
        str(tmp_path),
        start=days[0],
        end=days[-1],
        symbols=["000001.SZ"],
    )
    expected_dev = (20.0 - 20.2) / 20.2
    for val in res["vwap_deviation"].to_numpy():
        assert abs(val - expected_dev) < 1e-9


def test_qdata_provider_aligns_lookback_for_valuation_and_fundamental(tmp_path):
    _publish_fixture(tmp_path)

    from factor_compute import QDataPanelProvider

    provider = QDataPanelProvider.from_root(tmp_path, instruments=["000001.SZ"])
    daily = provider.load("daily.close", "2025-01-08", "2025-01-10", 2)
    val = provider.load("valuation.pe_ratio", "2025-01-08", "2025-01-10", 2)
    fund = provider.load("fundamental.operating_revenue", "2025-01-08", "2025-01-10", 2)

    assert val.index.tolist() == daily.index.tolist()
    assert fund.index.tolist() == daily.index.tolist()





def test_v2_pin_portable_and_missing_partition(tmp_path, monkeypatch):
    from factor_compute.qdata_provider import QDataPanelProvider, QDataProviderError

    _publish_fixture(tmp_path)
    (tmp_path / "catalog").rename(tmp_path / "offline")
    pointer = tmp_path / "snapshots/CURRENT"
    sid = pointer.read_text().strip()
    pointer.rename(tmp_path / "unpublished")
    monkeypatch.delenv("QDATA_SNAPSHOT_ID", raising=False)
    with pytest.raises(FileNotFoundError):
        QDataPanelProvider.from_root(tmp_path)
    monkeypatch.setenv("QDATA_SNAPSHOT_ID", sid)
    provider = QDataPanelProvider.from_root(tmp_path / "market_data", strict=False)
    assert provider.snapshot_id == sid
    assert len(provider._calendar_dates()) == 7
    path = next(p for p in (tmp_path / "canonical").rglob("data.parquet") if "trading_calendar" in str(p))
    path.rename(tmp_path / "unreadable")
    with pytest.raises(QDataProviderError, match="PARTITION_UNREADABLE"):
        provider._calendar_dates()


def test_report_periods_through_committed_snapshot(tmp_path):
    """A five-session flat disclosure state must not accumulate daily earnings."""
    from factor_compute import get_factors_from_qdata

    days = pd.bdate_range("2024-04-15", periods=5).strftime("%Y-%m-%d").tolist()
    calendar = pd.DataFrame(
        {"date": days, "is_trading_day": True, "fetch_date": days[-1]}
    )
    periods = pd.date_range("2023-03-31", periods=5, freq="QE").strftime("%Y-%m-%d")
    income = {
        day: pd.DataFrame(
            {
                "symbol": ["000001.SZ"],
                "report_type": ["1"],
                "report_date": [day],
                "pub_date": [day if i < 3 else days[0]],
                "net_profit": [profit],
                "operating_revenue": [10 * profit],
            }
        )
        for i, (day, profit) in enumerate(zip(periods, [10, 30, 60, 100, 50], strict=True))
    }
    service = _service(
        tmp_path,
        [
            ("trading_calendar", "fixture.calendar", {days[-1]: calendar}),
            ("financial_income", "fixture.income", income),
        ],
    )
    for table, partitions in [("trading_calendar", [days[-1]]), ("financial_income", periods)]:
        for day in partitions:
            service.run(service.plan([table], start=day, end=day, mode="full"))
    result = get_factors_from_qdata(
        ["earnings_ttm", "revenue_growth", "inc_net_profit_yoy"],
        str(tmp_path), start=days[0], end=days[-1], symbols=["000001.SZ"],
    )
    assert result.earnings_ttm.tolist() == [140.] * 5
    assert result.revenue_growth.tolist() == [4.] * 5
    assert result.inc_net_profit_yoy.tolist() == [400.] * 5


def test_missing_event_dataset_and_failed_cli_factor(tmp_path, capsys):
    import run_factors
    from factor_compute.qdata_provider import QDataPanelProvider, QDataProviderError

    _publish_fixture(tmp_path)
    provider = QDataPanelProvider.from_root(tmp_path, instruments=["000001.SZ"])
    for ref in ("event.forecast_lower_45d", "event.repurchase_flow"):
        with pytest.raises(QDataProviderError, match="DATASET_NOT_PUBLISHED"):
            provider.load(ref, "2025-01-08", "2025-01-10", 0)
    status = run_factors.main([
        "--provider", "qdata", "--qdata-root", str(tmp_path), "--start", "2025-01-08",
        "--end", "2025-01-10", "--symbols", "000001.SZ",
        "--factors", "gate_audit_opinion_nonstandard,PE",
    ])
    output = capsys.readouterr().out
    assert status == 1
    assert "1 succeeded, 1 failed" in output
    assert (
        "DATASET_NOT_PUBLISHED" in output
        and "audit_opinion" in output
        and "missing-contract" in output
    )


def test_only_confirmed_empty_window_means_no_events():
    from types import SimpleNamespace

    from qdata.api.models import Coverage, DataResult, ProvenanceRef, ResultStatus

    from factor_compute.qdata_provider import QDataPanelProvider, QDataProviderError

    def result(status):
        return DataResult(
            data=pd.DataFrame(columns=["symbol", "announce_date", "repurchase_amount"]),
            status=status,
            coverage=Coverage(),
            snapshot_id="test",
            contract_version="test",
            provenance=ProvenanceRef(snapshot_id="test", dataset="repurchase"),
        )

    client = SimpleNamespace(resolved_snapshot_id="test", snapshot=lambda _: client)
    provider = QDataPanelProvider(client, instruments=["A"])
    provider._calendar_dates = lambda: pd.bdate_range("2024-01-01", periods=3)
    client.query = lambda query: result(ResultStatus.EMPTY)
    assert provider.load("event.repurchase_flow", "2024-01-01", "2024-01-03", 0).A.tolist() == [0, 0, 0]
    for status in (ResultStatus.MISSING, ResultStatus.PARTIAL):
        client.query = lambda query, status=status: result(status)
        with pytest.raises(QDataProviderError, match="repurchase"):
            provider.load("event.repurchase_flow", "2024-01-01", "2024-01-03", 0)
