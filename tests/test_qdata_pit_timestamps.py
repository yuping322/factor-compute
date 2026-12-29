"""Regression tests for mixed datetime resolutions in qdata PIT alignment."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from factor_compute.qdata_provider import _as_of_panel


@pytest.mark.parametrize("date_unit", ["s", "us", "ms", "ns"])
@pytest.mark.parametrize("eval_unit", ["s", "us", "ns"])
def test_as_of_panel_handles_mixed_datetime_resolutions_without_lookahead(
    date_unit: str,
    eval_unit: str,
) -> None:
    frame = pd.DataFrame(
        {
            "symbol": ["000001.SZ", "000001.SZ"],
            "report_date": pd.to_datetime(["2024-12-31", "2025-03-31"]).astype(
                f"datetime64[{date_unit}]"
            ),
            "pub_date": pd.to_datetime(["2025-01-10", "2025-01-15"]).astype(
                f"datetime64[{date_unit}]"
            ),
            "operating_revenue": [100.0, 200.0],
        }
    )
    eval_dates = pd.DatetimeIndex(
        pd.to_datetime(
            ["2025-01-09", "2025-01-10", "2025-01-14", "2025-01-15", "2025-03-30", "2025-03-31"]
        ).astype(f"datetime64[{eval_unit}]")
    )

    panel = _as_of_panel(
        frame,
        value_field="operating_revenue",
        evaluation_dates=eval_dates,
        instruments=["000001.SZ"],
        date_field="report_date",
        require_published=True,
    )

    vals = panel["000001.SZ"].to_numpy(dtype=np.float64)
    # 2025-01-09: before pub_date 2025-01-10 -> NaN (no look-ahead)
    assert np.isnan(vals[0])
    # 2025-01-10 & 2025-01-14: first report visible
    assert vals[1] == 100.0
    assert vals[2] == 100.0
    # 2025-01-15 & 2025-03-30: second report has report_date 2025-03-31 > pub_date 2025-01-15
    assert vals[3] == 100.0
    assert vals[4] == 100.0
    # 2025-03-31: max(report_date, pub_date) reached -> second report visible
    assert vals[5] == 200.0


def test_as_of_panel_handles_tz_aware_and_mixed_columns() -> None:
    frame = pd.DataFrame(
        {
            "symbol": ["000001.SZ"],
            "report_date": pd.to_datetime(["2025-01-02"]).astype("datetime64[us]"),
            "pub_date": pd.to_datetime(["2025-01-05"], utc=True),
            "metric": [42.0],
        }
    )
    eval_dates = pd.DatetimeIndex(["2025-01-04", "2025-01-05"], tz="UTC")

    panel = _as_of_panel(
        frame,
        value_field="metric",
        evaluation_dates=eval_dates,
        instruments=["000001.SZ"],
        date_field="report_date",
        require_published=True,
    )

    vals = panel["000001.SZ"].to_numpy(dtype=np.float64)
    assert np.isnan(vals[0])
    assert vals[1] == 42.0


class _StubResult:
    def __init__(self, frame: pd.DataFrame) -> None:
        self._frame = frame

    def raise_for_failure(self) -> None:
        return None

    def require_complete(self) -> None:
        return None

    def to_pandas(self) -> pd.DataFrame:
        return self._frame


class _StubClient:
    """Minimal stub mirroring qdata client for contract & dispatch tests."""

    def __init__(self, *, datasets: dict[str, pd.DataFrame] | None = None) -> None:
        self.resolved_snapshot_id = "snap-test"
        self.calls: list[dict[str, object]] = []
        self._datasets = datasets or {}

    def snapshot(self, snapshot_id: str) -> _StubClient:
        return self

    def query(self, dq: object) -> _StubResult:
        dataset = getattr(dq, "dataset", "")
        cols = tuple(getattr(dq, "columns", ()))
        self.calls.append(
            {
                "dataset": dataset,
                "columns": cols,
                "start": getattr(dq, "start", None),
                "end": getattr(dq, "end", None),
                "all_revisions": getattr(dq, "all_revisions", False),
            }
        )
        if dataset in self._datasets:
            return _StubResult(self._datasets[dataset])
        if dataset == "trading_calendar":
            days = pd.bdate_range("2025-01-02", "2025-01-15").strftime("%Y-%m-%d").tolist()
            return _StubResult(
                pd.DataFrame({"date": days, "is_trading_day": True, "fetch_date": days[-1]})
            )
        return _StubResult(pd.DataFrame(columns=list(cols)))


def _make_stub_provider(datasets: dict[str, pd.DataFrame] | None = None):
    import sys
    import types

    from factor_compute.qdata_provider import QDataPanelProvider

    if "qdata" not in sys.modules:
        fake_qdata = types.ModuleType("qdata")

        class _FakeDataQuery:
            def __init__(
                self,
                dataset: str,
                *,
                instruments=(),
                start=None,
                end=None,
                columns=(),
                snapshot_id=None,
                adjustment="none",
                all_revisions=False,
            ) -> None:
                self.dataset = dataset
                self.instruments = instruments
                self.start = start
                self.end = end
                self.columns = columns
                self.snapshot_id = snapshot_id
                self.adjustment = adjustment
                self.all_revisions = all_revisions

        fake_qdata.DataQuery = _FakeDataQuery  # type: ignore[attr-defined]
        sys.modules["qdata"] = fake_qdata

    client = _StubClient(datasets=datasets)
    provider = QDataPanelProvider(client, instruments=("000001.SZ",), strict=False)
    return provider, client


def test_supported_references_dispatch_without_unsupported_error() -> None:
    from factor_compute.qdata_provider import (
        QDataProviderError,
        UnsupportedReferenceError,
    )

    provider, _ = _make_stub_provider()
    unsupported: list[str] = []
    for ref in provider.supported_references:
        try:
            provider.load(ref, "2025-01-06", "2025-01-10", 0)
        except UnsupportedReferenceError:
            unsupported.append(ref)
        except QDataProviderError:
            # Expected when stub returns empty frames for a valid dispatched dataset.
            pass
    assert unsupported == [], f"Unsupported references in supported_references: {unsupported}"


def test_macro_bond_yield_1y_uses_yield_cn_1y() -> None:
    from factor_compute.qdata_provider import _MACRO_FIELDS

    assert _MACRO_FIELDS["macro.bond_yield_1y"] == ("bond_yield", "yield_cn_1y")

    frame = pd.DataFrame(
        {"date": ["2025-01-06", "2025-01-07"], "yield_cn_1y": [1.25, 1.30]}
    )
    provider, client = _make_stub_provider(datasets={"bond_yield": frame})
    panel = provider.load("macro.bond_yield_1y", "2025-01-06", "2025-01-07", 0)
    assert "yield_cn_1y" in next(c["columns"] for c in client.calls if c["dataset"] == "bond_yield")
    assert panel["000001.SZ"].tolist() == [1.25, 1.30]


def test_lookback_warmup_shifts_valuation_and_fundamental_queries() -> None:
    val_frame = pd.DataFrame(
        {
            "symbol": ["000001.SZ"] * 5,
            "date": ["2025-01-02", "2025-01-03", "2025-01-06", "2025-01-07", "2025-01-08"],
            "pub_date": ["2025-01-02", "2025-01-03", "2025-01-06", "2025-01-07", "2025-01-08"],
            "pe_ratio": [10.0, 11.0, 12.0, 13.0, 14.0],
        }
    )
    inc_frame = pd.DataFrame(
        {
            "symbol": ["000001.SZ"],
            "report_date": ["2024-12-31"],
            "pub_date": ["2025-01-02"],
            "report_type": ["1"],
            "operating_revenue": [500.0],
        }
    )
    provider, client = _make_stub_provider(
        datasets={"stock_valuation": val_frame, "financial_income": inc_frame}
    )

    val_panel = provider.load("valuation.pe_ratio", "2025-01-08", "2025-01-10", 2)
    val_call = next(c for c in client.calls if c["dataset"] == "stock_valuation")
    assert val_call["start"] == "2025-01-06"
    assert val_panel.index[0].strftime("%Y-%m-%d") == "2025-01-06"

    fund_panel = provider.load("fundamental.operating_revenue", "2025-01-08", "2025-01-10", 2)
    assert fund_panel.index[0].strftime("%Y-%m-%d") == "2025-01-06"


def test_filter_consolidated_report_type_prefers_consolidated() -> None:
    from factor_compute.qdata_provider import _filter_consolidated_report_type

    frame = pd.DataFrame(
        {
            "symbol": ["000001.SZ"] * 4,
            "report_date": ["2024-12-31"] * 4,
            "pub_date": ["2025-03-01"] * 4,
            "report_type": ["6", "408001000", "2", "合并报表"],
            "net_profit": [10.0, 100.0, 95.0, 101.0],
        }
    )
    filtered = _filter_consolidated_report_type(frame)
    assert filtered["report_type"].tolist() == ["408001000", "合并报表"]
    assert filtered["net_profit"].tolist() == [100.0, 101.0]


def test_compute_pit_period_frame_true_ttm_and_quarterly() -> None:
    from factor_compute.qdata_provider import _compute_pit_period_frame

    frame = pd.DataFrame(
        {
            "symbol": ["000001.SZ"] * 6,
            "report_date": [
                "2023-03-31",
                "2023-12-31",
                "2024-03-31",
                "2024-06-30",
                "2024-09-30",
                "2024-12-31",
            ],
            "pub_date": [
                "2023-04-20",
                "2024-03-20",
                "2024-04-20",
                "2024-08-20",
                "2024-10-20",
                "2025-03-20",
            ],
            "operating_revenue": [100.0, 500.0, 120.0, 260.0, 410.0, 600.0],
        }
    )

    sq = _compute_pit_period_frame(frame, "operating_revenue", "quarterly").set_index("report_date")
    # 2024 Q1 = 120, Q2 = 260-120 = 140, Q3 = 410-260 = 150, Q4 = 600-410 = 190
    assert sq.loc[pd.Timestamp("2024-03-31"), "operating_revenue"] == 120.0
    assert sq.loc[pd.Timestamp("2024-06-30"), "operating_revenue"] == 140.0
    assert sq.loc[pd.Timestamp("2024-09-30"), "operating_revenue"] == 150.0
    assert sq.loc[pd.Timestamp("2024-12-31"), "operating_revenue"] == 190.0

    ttm = _compute_pit_period_frame(frame, "operating_revenue", "ttm").set_index("report_date")
    # 2023 Q4 TTM = FY 500
    assert ttm.loc[pd.Timestamp("2023-12-31"), "operating_revenue"] == 500.0
    # 2024 Q1 TTM = YTD 120 + FY2023 500 - Q1_2023 100 = 520
    assert ttm.loc[pd.Timestamp("2024-03-31"), "operating_revenue"] == 520.0
    # 2024 Q2 has no 2023 Q2 -> falls back cleanly to annualized 260 * (4 / 2) = 520
    assert ttm.loc[pd.Timestamp("2024-06-30"), "operating_revenue"] == 520.0
    # 2024 Q4 TTM = FY 600
    assert ttm.loc[pd.Timestamp("2024-12-31"), "operating_revenue"] == 600.0


def test_derived_balance_sheet_preserves_nan_and_growth_uses_abs_prev() -> None:
    from factor_compute.qdata_provider import compute_derived_financial_panel

    dates = pd.date_range("2024-01-01", periods=253, freq="B")
    nan_panel = pd.DataFrame(np.nan, index=dates, columns=["000001.SZ"])
    loss_to_smaller_loss = pd.DataFrame(
        [-100.0] * 252 + [-50.0], index=dates, columns=["000001.SZ"]
    )
    store = {
        "fundamental.short_term_loan": nan_panel,
        "fundamental.long_term_debt": nan_panel,
        "fundamental.bonds_payable": nan_panel,
        "fundamental.cash_equivalents": nan_panel,
        "fundamental.total_assets": pd.DataFrame(500.0, index=dates, columns=["000001.SZ"]),
        "pit.surplus_reserve": nan_panel,
        "pit.undistributed_profit": nan_panel,
        "pit.eps": loss_to_smaller_loss,
        "pit.operating_profit": loss_to_smaller_loss,
        "pit.net_profit_cut": loss_to_smaller_loss,
        "fundamental.total_profit": loss_to_smaller_loss,
        "fundamental.total_equity": loss_to_smaller_loss,
        "fundamental.operating_cash_flow": loss_to_smaller_loss,
        "pit.financing_cf": loss_to_smaller_loss,
    }

    def loader(ref):
        return store[ref]

    for ref in (
        "fundamental.net_debt",
        "fundamental.retained_earnings",
        "fundamental.financial_liability",
        "fundamental.operating_assets",
    ):
        assert np.isnan(compute_derived_financial_panel(ref, loader).iloc[-1, 0])

    for ref in (
        "pit.eps_yoy",
        "pit.operating_profit_yoy",
        "pit.net_profit_cut_yoy",
        "fundamental.total_profit_growth_rate",
        "fundamental.net_asset_growth_rate",
        "fundamental.net_operate_cashflow_growth_rate",
        "fundamental.financing_cash_growth_rate",
    ):
        res = compute_derived_financial_panel(ref, loader)
        # (-50 - (-100)) / abs(-100) = +0.5 (not -0.5!)
        assert abs(res.iloc[-1, 0] - 0.5) < 1e-12
        assert np.isnan(res.iloc[0, 0])


def test_fundamental_repurchase_amount_dispatches_to_event() -> None:
    rep_frame = pd.DataFrame(
        {
            "symbol": ["000001.SZ"],
            "announce_date": ["2025-01-06"],
            "repurchase_amount": [123456.0],
        }
    )
    provider, _ = _make_stub_provider(datasets={"repurchase": rep_frame})
    panel = provider.load("fundamental.repurchase_amount", "2025-01-06", "2025-01-08", 0)
    assert panel["000001.SZ"].tolist() == [123456.0, 123456.0, 123456.0]



def test_qdata_non_stock_tables_omit_instruments_and_broadcast_universe(monkeypatch):
    """Non-stock tables must not filter by stock instruments and must broadcast to stock universe."""
    import sys
    import types

    from factor_compute.qdata_provider import QDataPanelProvider, QDataProviderError

    class _FakeDQ:
        def __init__(self, dataset, **kwargs):
            self.dataset = dataset
            self.kwargs = kwargs

    fake_qdata = types.ModuleType("qdata")
    fake_qdata.DataQuery = _FakeDQ  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "qdata", fake_qdata)

    class _Res:
        def __init__(self, df):
            self._df = df
        def raise_for_failure(self):
            return None
        def require_complete(self):
            return None
        def to_pandas(self):
            return self._df

    class _Client:
        resolved_snapshot_id = "snap-1"
        def snapshot(self, sid):
            return self
        def query(self, dq):
            inst = tuple(dq.kwargs.get("instruments", ()))
            if dq.dataset == "trading_calendar":
                return _Res(pd.DataFrame({"date": ["2024-01-02", "2024-01-03"], "is_trading_day": [True, True], "fetch_date": ["2024-01-04", "2024-01-04"]}))
            if dq.dataset == "stock_daily":
                return _Res(pd.DataFrame({"symbol": ["000001.SZ", "600000.SH"], "date": ["2024-01-02", "2024-01-02"], "close": [10.0, 20.0]}))
            if dq.dataset == "macro_series":
                assert inst == (), f"macro_series must not filter by stock instruments, got {inst}"
                return _Res(pd.DataFrame({"date": ["2024-01-02", "2024-01-03"], "indicator": ["pmi_manufacturing", "pmi_manufacturing"], "value": [49.5, 49.8]}))
            if dq.dataset == "industry":
                return _Res(pd.DataFrame({"symbol": ["000001.SZ"], "industry_l1": ["银行"]}))
            if dq.dataset == "commodity_futures_daily":
                assert inst == ()
                return _Res(pd.DataFrame({
                    "symbol": ["CU2403", "CU2403", "RB2405", "RB2405"],
                    "date": ["2024-01-02", "2024-01-03", "2024-01-02", "2024-01-03"],
                    "close": [70000.0, 77000.0, 4000.0, 4000.0],
                }))
            return _Res(pd.DataFrame())

    prov = QDataPanelProvider(_Client(), instruments=("000001.SZ",))
    mac = prov.load("macro.pmi_manufacturing", "2024-01-02", "2024-01-03", 0)
    assert list(mac.columns) == ["000001.SZ"]
    assert np.allclose(mac["000001.SZ"].to_numpy(), [49.5, 49.8])

    prov_all = QDataPanelProvider(_Client(), instruments=())
    mac_all = prov_all.load("macro.pmi_manufacturing", "2024-01-02", "2024-01-03", 0)
    assert list(mac_all.columns) == ["000001.SZ", "600000.SH"]
    fut = prov_all.load("futures.close", "2024-01-02", "2024-01-03", 0)
    assert list(fut.columns) == ["000001.SZ", "600000.SH"]
    assert np.allclose(fut["000001.SZ"].to_numpy(), [100.0, 105.0])

    assert prov.allow_proxies is False
    assert prov.allow_static_industry is False
    with pytest.raises(QDataProviderError, match="allow_proxies"):
        prov.load("cross_asset.qvix_300etf", "2024-01-02", "2024-01-03", 0)
    with pytest.raises(QDataProviderError, match="allow_proxies"):
        prov.load("attention.stock_attention_index", "2024-01-02", "2024-01-03", 0)
    with pytest.raises(QDataProviderError, match="allow_proxies"):
        prov.load("event.announcement_count", "2024-01-02", "2024-01-03", 0)
    with pytest.raises(QDataProviderError, match="allow_static_industry"):
        prov.load("industry.sw_l1", "2024-01-02", "2024-01-03", 0)


def test_integer_publication_is_not_epoch_time():
    frame = pd.DataFrame({"symbol": ["A"], "report_date": [20241231], "pub_date": [20250110], "value": [42]})
    panel = _as_of_panel(frame, value_field="value", date_field="report_date",
                         evaluation_dates=pd.date_range("2025-01-09", periods=2),
                         instruments=["A"], require_published=True)
    assert panel["A"].isna().tolist() == [True, False]


@pytest.mark.parametrize("cutoff", ["NaT", "", pd.NaT])
def test_explicit_invalid_cutoff_is_rejected(cutoff):
    from factor_compute.execution.validation import validate_point_in_time

    with pytest.raises(ValueError, match="as_of"):
        validate_point_in_time(pd.DataFrame(index=pd.date_range("2026-01-01", periods=1)), as_of=cutoff)


def test_compact_integer_dates_across_disclosure_paths(tmp_path):
    from factor_compute.parquet_tushare_provider import ParquetStorePanelProvider

    symbol = "000001.SZ"
    dates = [20250417, 20250418, 20250421]
    report = {"symbol": [symbol], "report_date": [20250331]}
    tables = {
        "stock_daily": pd.DataFrame({"date": dates, "symbol": symbol, "close": 10.0}),
        "financial_income": pd.DataFrame(
            {**report, "pub_date": [20250418], "net_profit": [42.0], "report_type": ["1"]}
        ),
        "audit_opinion": pd.DataFrame(
            {**report, "announce_date": [20250418], "opinion_type": ["标准无保留意见"]}
        ),
        "repurchase": pd.DataFrame(
            {"symbol": [symbol], "announce_date": [20250419], "repurchase_amount": [12.0]}
        ),
        "industry": pd.DataFrame({
            "symbol": [symbol], "industry_l1": ["X"], "in_date": [20250417],
            "pub_date": [20250418], "out_date": [20250421],
        }),
    }
    for name, table in tables.items():
        table.to_parquet(tmp_path / f"{name}.parquet")
    tables["trading_calendar"] = pd.DataFrame(
        {"date": dates, "is_trading_day": True, "fetch_date": 20250421}
    )
    qdata, _ = _make_stub_provider(tables)
    parquet = ParquetStorePanelProvider(tmp_path, instruments=(symbol,))
    for provider in (qdata, parquet):
        for ref, expected in {
            "daily.close": [10.0, 10.0, 10.0],
            "fundamental.net_profit_quarterly": [np.nan, 42.0, 42.0],
            "event.audit_opinion": [np.nan, 1.0, 1.0],
            "event.repurchase_flow": [0.0, 0.0, 12.0],
        }.items():
            values = provider.load(ref, "2025-04-17", "2025-04-21", 0)[symbol]
            np.testing.assert_allclose(values, expected, equal_nan=True)
        industry = provider.load("industry.sw_l1", "2025-04-17", "2025-04-21", 0)[symbol]
        assert industry.fillna("-").tolist() == ["-", "X", "-"]
