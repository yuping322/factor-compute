from __future__ import annotations

import pandas as pd
import pytest

from factor_compute.sources import QdataPanelLoader


class _FakeResult:
    def __init__(self, data: pd.DataFrame):
        self.data = data


class _FakeClient:
    """Duck-types the subset of qdata.DataClient used by QdataPanelLoader."""

    def __init__(self, calendar: list[str], panels_by_field: dict[str, pd.DataFrame]):
        self._calendar = calendar
        self._panels_by_field = panels_by_field
        self.panel_calls: list[tuple] = []

    def query(self, query):
        return _FakeResult(pd.DataFrame({"date": self._calendar}))

    def panel(self, dataset, fields, *, start=None, end=None, adjustment="none"):
        assert dataset == "stock_daily"
        self.panel_calls.append((fields, start, end))
        (field,) = fields
        frame = self._panels_by_field[field]
        out = frame
        if start is not None:
            out = out.loc[out.index >= pd.Timestamp(start)]
        if end is not None:
            out = out.loc[out.index <= pd.Timestamp(end)]
        return {field: out}


def _make_client(n_days: int = 30) -> _FakeClient:
    calendar = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2025-01-01", periods=n_days)]
    index = pd.DatetimeIndex(calendar)
    close = pd.DataFrame({"A": range(1, n_days + 1), "B": range(2, n_days + 2)}, index=index, dtype=float)
    volume = close * 10
    return _FakeClient(calendar, {"close": close, "volume": volume})


def test_loads_daily_field_and_extends_start_for_lookback():
    client = _make_client()
    loader = QdataPanelLoader(client)
    frame = loader("daily.close", "2025-01-15", "2025-01-20", 5)
    assert frame.index.min() < pd.Timestamp("2025-01-15")
    assert frame.index.max() == pd.Timestamp("2025-01-20")


def test_second_call_with_narrower_window_reuses_cache_without_requery():
    client = _make_client()
    loader = QdataPanelLoader(client)
    loader("daily.close", "2025-01-05", "2025-01-25", 10)
    calls_after_first = len(client.panel_calls)
    loader("daily.close", "2025-01-10", "2025-01-20", 2)
    assert len(client.panel_calls) == calls_after_first  # served from cache, no new query


def test_returns_is_derived_from_close_pct_change():
    client = _make_client()
    loader = QdataPanelLoader(client)
    # One extra warmup day so the first requested date has a real (non-NaN) return.
    close_with_warmup = loader("daily.close", "2025-01-09", "2025-01-15", 0)
    returns = loader("daily.returns", "2025-01-10", "2025-01-15", 0)
    expected = close_with_warmup["A"].pct_change().reindex(returns.index)
    pd.testing.assert_series_equal(returns["A"], expected, check_names=False)
    assert not returns["A"].isna().any()


def test_unknown_namespace_raises_not_implemented():
    client = _make_client()
    loader = QdataPanelLoader(client)
    with pytest.raises(NotImplementedError):
        loader("valuation.market_cap", None, None, 0)


def test_provider_namespace_raises_not_implemented():
    client = _make_client()
    loader = QdataPanelLoader(client)
    with pytest.raises(NotImplementedError):
        loader("provider.news_sentiment", None, None, 0)
