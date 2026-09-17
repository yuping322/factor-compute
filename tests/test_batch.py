from __future__ import annotations

import pandas as pd
import pytest

from factor_compute.sources.batch import compute_factor_panel_batched, full_universe
from factor_compute.spec import FactorCatalog, FactorSpec


class _FakeResult:
    def __init__(self, data: pd.DataFrame):
        self.data = data


class _FakeClient:
    """Duck-types the subset of qdata.DataClient used by batching + QdataPanelLoader."""

    def __init__(self, symbols: list[str], n_days: int = 10):
        self.symbols = symbols
        self._calendar = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2025-01-01", periods=n_days)]
        index = pd.DatetimeIndex(self._calendar)
        self._close = pd.DataFrame(
            {s: [float(i + n) for i in range(n_days)] for n, s in enumerate(symbols)}, index=index
        )
        self.panel_calls: list[tuple] = []

    def query(self, query):
        if query.dataset == "trading_calendar":
            return _FakeResult(pd.DataFrame({"date": self._calendar}))
        # universe-resolution query: dataset="stock_daily", columns=("symbol",)
        return _FakeResult(pd.DataFrame({"symbol": self.symbols}))

    def panel(self, dataset, fields, *, start=None, end=None, adjustment="none", instruments=()):
        self.panel_calls.append((dataset, fields, instruments))
        assert dataset == "stock_daily"
        (field,) = fields
        out = self._close
        if instruments:
            out = out[[c for c in out.columns if c in instruments]]
        if start is not None:
            out = out.loc[out.index >= pd.Timestamp(start)]
        if end is not None:
            out = out.loc[out.index <= pd.Timestamp(end)]
        return {field: out}


def _double(close):
    return close * 2


def _make_catalog() -> FactorCatalog:
    spec = FactorSpec(name="double_close", compute=_double, inputs={"close": "daily.close"}, lookback=0, category="test")
    return FactorCatalog((spec,)).freeze()


def test_batches_the_full_universe_and_writes_one_file_per_batch(tmp_path):
    symbols = [f"S{i:03d}" for i in range(7)]
    client = _FakeClient(symbols)
    catalog = _make_catalog()

    summary = compute_factor_panel_batched(
        client, ["double_close"], start="2025-01-02", end="2025-01-08",
        batch_size=3, output_dir=tmp_path, catalog=catalog,
    )

    assert len(summary.batches) == 3  # 7 symbols / batch_size 3 -> 3,3,1
    assert not summary.failed
    assert summary.total_rows > 0
    for b in summary.batches:
        assert b.path is not None
        frame = pd.read_parquet(b.path)
        assert list(frame.columns) == ["double_close"]
        assert set(frame.index.get_level_values("symbol")) == set(b.symbols)

    # Peak memory bound: no single QdataPanelLoader instance saw more than
    # batch_size symbols at once.
    for _, _, instruments in client.panel_calls:
        assert len(instruments) <= 3


def test_explicit_symbols_skips_universe_resolution(tmp_path):
    client = _FakeClient(["A", "B", "C", "D"])
    catalog = _make_catalog()
    summary = compute_factor_panel_batched(
        client, ["double_close"], symbols=["A", "B"], start="2025-01-02", end="2025-01-08",
        batch_size=10, output_dir=tmp_path, catalog=catalog,
    )
    assert len(summary.batches) == 1
    assert set(summary.batches[0].symbols) == {"A", "B"}


def test_skip_existing_avoids_recomputing_a_finished_batch(tmp_path):
    symbols = ["A", "B"]
    client = _FakeClient(symbols)
    catalog = _make_catalog()
    compute_factor_panel_batched(
        client, ["double_close"], symbols=symbols, start="2025-01-02", end="2025-01-08",
        batch_size=10, output_dir=tmp_path, catalog=catalog,
    )
    calls_after_first_run = len(client.panel_calls)

    summary = compute_factor_panel_batched(
        client, ["double_close"], symbols=symbols, start="2025-01-02", end="2025-01-08",
        batch_size=10, output_dir=tmp_path, catalog=catalog,
    )
    assert len(client.panel_calls) == calls_after_first_run  # no new fetches
    assert summary.batches[0].rows > 0


def test_a_failing_batch_is_recorded_not_raised(tmp_path):
    client = _FakeClient(["A", "B"])
    catalog = _make_catalog()
    summary = compute_factor_panel_batched(
        client, ["nonexistent_factor"], symbols=["A"], start="2025-01-02", end="2025-01-08",
        batch_size=10, output_dir=tmp_path, catalog=catalog,
    )
    assert len(summary.failed) == 1
    assert "nonexistent_factor" in summary.failed[0].error


def test_full_universe_resolves_distinct_sorted_symbols():
    client = _FakeClient(["B", "A", "A", "C"])
    assert full_universe(client, as_of="2025-01-08") == ("A", "B", "C")


def test_rejects_empty_names():
    client = _FakeClient(["A"])
    with pytest.raises(ValueError):
        compute_factor_panel_batched(client, [], start="2025-01-02", end="2025-01-08", output_dir="/tmp/x")
