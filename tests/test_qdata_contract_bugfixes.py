"""Regression tests for qdata data-contract compatibility fixes."""

from __future__ import annotations

import math
import sys
import types
from types import SimpleNamespace

import pandas as pd
import pytest

from factor_compute.qdata_provider import QDataPanelProvider, QDataProviderError


class _StubResult:
    def __init__(self, frame: pd.DataFrame) -> None:
        self._frame = frame

    def raise_for_failure(self) -> None:
        return None

    def require_complete(self) -> None:
        return None

    def to_pandas(self) -> pd.DataFrame:
        return self._frame


class _StubContractRegistry:
    def __init__(self, fields: dict[str, tuple[str, ...]]) -> None:
        self._fields = fields

    def get_or_none(self, name: str):
        if name not in self._fields:
            return None
        return SimpleNamespace(field_names=self._fields[name])


class _StubClient:
    def __init__(
        self,
        datasets: dict[str, pd.DataFrame],
        contract_fields: dict[str, tuple[str, ...]] | None = None,
    ) -> None:
        self.resolved_snapshot_id = "snap-test"
        self.calls: list[dict[str, object]] = []
        self._datasets = datasets
        if contract_fields is not None:
            self.contracts = _StubContractRegistry(contract_fields)

    def snapshot(self, snapshot_id: str) -> _StubClient:
        return self

    def query(self, dq: object) -> _StubResult:
        dataset = getattr(dq, "dataset", "")
        cols = tuple(getattr(dq, "columns", ()))
        self.calls.append({"dataset": dataset, "columns": cols})
        if dataset == "trading_calendar":
            days = (
                pd.bdate_range("2025-01-02", "2025-05-15")
                .strftime("%Y-%m-%d")
                .tolist()
            )
            return _StubResult(
                pd.DataFrame(
                    {"date": days, "is_trading_day": True, "fetch_date": days[-1]}
                )
            )
        if dataset in self._datasets:
            frame = self._datasets[dataset]
            if cols:
                missing = [c for c in cols if c not in frame.columns]
                if missing:
                    raise ValueError(f"Unknown fields for {dataset}: {missing}")
                return _StubResult(frame[list(cols)])
            return _StubResult(frame)
        return _StubResult(pd.DataFrame(columns=list(cols)))


def _ensure_qdata_stub() -> None:
    if "qdata" in sys.modules:
        return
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


def _make_provider(
    datasets: dict[str, pd.DataFrame],
    contract_fields: dict[str, tuple[str, ...]] | None = None,
) -> tuple[QDataPanelProvider, _StubClient]:
    _ensure_qdata_stub()
    client = _StubClient(datasets=datasets, contract_fields=contract_fields)
    provider = QDataPanelProvider(client, instruments=("000001.SZ",), strict=False)
    return provider, client


@pytest.mark.parametrize(
    "dates",
    [
        ["2025-01-06", "2025-01-07", "2025-01-08"],
        [20250106, 20250107, 20250108],
    ],
)
def test_valuation_null_pub_date_falls_back_to_trade_date(
    dates: list[str] | list[int],
) -> None:
    val = pd.DataFrame(
        {
            "symbol": ["000001.SZ", "000001.SZ", "000001.SZ"],
            "date": dates,
            "pub_date": [None, pd.NaT, None],
            "circulating_market_cap": [100.0, 105.0, 110.0],
        }
    )
    provider, _ = _make_provider({"stock_valuation": val})
    panel = provider.load(
        "valuation.circulating_market_cap", "2025-01-06", "2025-01-08", 0
    )
    assert panel["000001.SZ"].tolist() == [100.0, 105.0, 110.0]


def test_valuation_explicit_pub_date_still_gates_causally() -> None:
    val = pd.DataFrame(
        {
            "symbol": ["000001.SZ", "000001.SZ"],
            "date": ["2025-01-06", "2025-01-07"],
            "pub_date": ["2025-01-08", "2025-01-07"],
            "circulating_market_cap": [100.0, 105.0],
        }
    )
    provider, _ = _make_provider({"stock_valuation": val})
    panel = provider.load(
        "valuation.circulating_market_cap", "2025-01-06", "2025-01-08", 0
    )
    vals = panel["000001.SZ"].tolist()
    # 2025-01-06 row has pub_date=2025-01-08, so it is not yet visible on 2025-01-06.
    assert math.isnan(vals[0])
    # 2025-01-07 row is visible on 2025-01-07.
    assert vals[1] == 105.0
    # On 2025-01-08, both are visible and latest business date (2025-01-07) wins.
    assert vals[2] == 105.0


def test_audit_opinion_intersects_contract_and_uses_ann_date() -> None:
    audit = pd.DataFrame(
        {
            "symbol": ["000001.SZ"],
            "report_date": [20241231],
            "ann_date": [20250410],
            "opinion_type": ["标准无保留意见"],
        }
    )
    provider, client = _make_provider(
        {"audit_opinion": audit},
        contract_fields={
            "audit_opinion": (
                "symbol",
                "report_date",
                "ann_date",
                "auditor",
                "opinion_type",
            )
        },
    )
    panel = provider.load("event.audit_opinion_type", "2025-04-09", "2025-04-11", 0)
    audit_call = next(c for c in client.calls if c["dataset"] == "audit_opinion")
    assert audit_call["columns"] == (
        "symbol",
        "report_date",
        "ann_date",
        "opinion_type",
    )
    assert math.isnan(panel.loc[pd.Timestamp("2025-04-09"), "000001.SZ"])
    assert panel.loc[pd.Timestamp("2025-04-10"), "000001.SZ"] == 1.0


def test_audit_opinion_precedence_and_fail_closed_without_disclosure_date() -> None:
    audit = pd.DataFrame(
        {
            "symbol": ["000001.SZ", "000001.SZ"],
            "report_date": ["2024-12-31", "2025-03-31"],
            "announce_date": [None, "2025-04-15"],
            "ann_date": ["2025-04-10", "2025-04-20"],
            "opinion_type": ["标准无保留意见", "保留意见"],
        }
    )
    provider, client = _make_provider(
        {"audit_opinion": audit},
        contract_fields={
            "audit_opinion": (
                "symbol",
                "report_date",
                "announce_date",
                "ann_date",
                "opinion_type",
            )
        },
    )
    panel = provider.load("event.audit_opinion_type", "2025-04-09", "2025-04-21", 0)
    audit_call = next(c for c in client.calls if c["dataset"] == "audit_opinion")
    assert audit_call["columns"] == (
        "symbol",
        "report_date",
        "announce_date",
        "ann_date",
        "opinion_type",
    )
    # Row 1: announce_date is null -> falls back to ann_date=2025-04-10 (score=1.0).
    assert math.isnan(panel.loc[pd.Timestamp("2025-04-09"), "000001.SZ"])
    assert panel.loc[pd.Timestamp("2025-04-10"), "000001.SZ"] == 1.0
    # Row 2: announce_date=2025-04-15 takes precedence over ann_date=2025-04-20 (score=0.0).
    assert panel.loc[pd.Timestamp("2025-04-14"), "000001.SZ"] == 1.0
    assert panel.loc[pd.Timestamp("2025-04-15"), "000001.SZ"] == 0.0

    # Without either announce_date or ann_date, fail closed instead of synthesizing report_date + 120d.
    undated = pd.DataFrame(
        {
            "symbol": ["000001.SZ"],
            "report_date": ["2024-12-31"],
            "opinion_type": ["标准无保留意见"],
        }
    )
    undated_provider, undated_client = _make_provider(
        {"audit_opinion": undated},
        contract_fields={
            "audit_opinion": ("symbol", "report_date", "auditor", "opinion_type")
        },
    )
    with pytest.raises(QDataProviderError, match="publication date"):
        undated_provider.load("event.audit_opinion_type", "2025-04-28", "2025-05-02", 0)
    undated_call = next(
        c for c in undated_client.calls if c["dataset"] == "audit_opinion"
    )
    assert undated_call["columns"] == ("symbol", "report_date", "opinion_type")
