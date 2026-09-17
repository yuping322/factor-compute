from __future__ import annotations

import pandas as pd
import pytest

from factor_compute.sources import QdataPanelLoader


class _FakeResult:
    def __init__(self, data: pd.DataFrame):
        self.data = data


class _FakeClient:
    """Duck-types the subset of qdata.DataClient used by QdataPanelLoader."""

    def __init__(
        self,
        calendar: list[str],
        panels_by_dataset: dict[str, dict[str, pd.DataFrame]],
        *,
        calendar_dataset: str = "trading_calendar",
        pit_data: dict[str, pd.DataFrame] | None = None,
    ):
        self._calendar = calendar
        self._panels_by_dataset = panels_by_dataset
        self._calendar_dataset = calendar_dataset
        self._pit_data = pit_data or {}
        self.panel_calls: list[tuple] = []
        self.query_calls: list[str] = []

    def query(self, query):
        self.query_calls.append(query.dataset)
        if query.dataset == self._calendar_dataset:
            return _FakeResult(pd.DataFrame({"date": self._calendar}))
        return _FakeResult(self._pit_data[query.dataset])

    def panel(self, dataset, fields, *, start=None, end=None, adjustment="none", instruments=()):
        self.panel_calls.append((dataset, fields, start, end, instruments))
        (field,) = fields
        frame = self._panels_by_dataset[dataset][field]
        out = frame
        if instruments:
            out = out[[c for c in out.columns if c in instruments]]
        if start is not None:
            out = out.loc[out.index >= pd.Timestamp(start)]
        if end is not None:
            out = out.loc[out.index <= pd.Timestamp(end)]
        # Mirror real DataClient.panel(): a symbol with zero rows in the
        # requested window has no column at all (not an all-NaN column) —
        # this is what makes the window-mismatch bug reproducible below.
        out = out.dropna(axis=1, how="all")
        return {field: out}


def _make_client(n_days: int = 30) -> _FakeClient:
    calendar = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2025-01-01", periods=n_days)]
    index = pd.DatetimeIndex(calendar)
    close = pd.DataFrame({"A": range(1, n_days + 1), "B": range(2, n_days + 2)}, index=index, dtype=float)
    volume = close * 10
    return _FakeClient(calendar, {"stock_daily": {"close": close, "volume": volume}})


def _make_client_with_late_listing(n_days: int = 30, listed_from: int = 25) -> _FakeClient:
    """Symbol C only trades from day ``listed_from`` onward (a late IPO), so a
    wide window's pivot includes it but a narrow window entirely before day
    ``listed_from`` legitimately would not."""
    calendar = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2025-01-01", periods=n_days)]
    index = pd.DatetimeIndex(calendar)
    panels: dict[str, pd.DataFrame] = {}
    for field, base in (("close", 1.0), ("high", 1.1), ("low", 0.9)):
        c_col = pd.Series([float("nan")] * n_days, index=index)
        c_col.iloc[listed_from:] = base * 5
        panels[field] = pd.DataFrame(
            {"A": [base + i for i in range(n_days)], "B": [base + 2 + i for i in range(n_days)], "C": c_col},
            index=index,
        )
    return _FakeClient(calendar, {"stock_daily": panels})


def test_loads_daily_field_and_extends_start_for_lookback():
    client = _make_client()
    loader = QdataPanelLoader(client)
    frame = loader("daily.close", "2025-01-15", "2025-01-20", 5)
    assert frame.index.min() < pd.Timestamp("2025-01-15")
    assert frame.index.max() == pd.Timestamp("2025-01-20")


def test_repeated_call_with_identical_window_reuses_cache_without_requery():
    client = _make_client()
    loader = QdataPanelLoader(client)
    loader("daily.close", "2025-01-05", "2025-01-25", 10)
    calls_after_first = len(client.panel_calls)
    loader("daily.close", "2025-01-05", "2025-01-25", 10)  # identical window
    assert len(client.panel_calls) == calls_after_first  # served from cache, no new query


def test_narrower_window_does_not_reuse_a_wider_cached_frame():
    # Regression: caching-by-containment previously served a narrower request
    # by slicing rows out of a wider cached frame while keeping that wider
    # frame's *columns* (symbol universe). A symbol only present near the
    # wider window's start (e.g. delisted before the narrower window) then
    # leaked into the narrower result as an all-NaN column that a sibling
    # field's fresh fetch for the same narrow window never had — breaking
    # quant_core's require_aligned check for multi-input factors like atr_14
    # (high/low/close). The fix requires an exact (field, start, end) match.
    client = _make_client_with_late_listing(n_days=30, listed_from=25)
    loader = QdataPanelLoader(client)

    # A wide-window factor (e.g. a long moving average) runs first and
    # populates the cache for "close" with C included.
    wide_close = loader("daily.close", "2025-01-01", "2025-02-10", 0)
    assert "C" in wide_close.columns

    # A later, narrower multi-input factor (like atr_14) needs high/low/close
    # for a window entirely before C's first trade — C must be absent from
    # all three, not just high/low.
    narrow_start, narrow_end = "2025-01-06", "2025-01-10"
    high = loader("daily.high", narrow_start, narrow_end, 0)
    low = loader("daily.low", narrow_start, narrow_end, 0)
    close = loader("daily.close", narrow_start, narrow_end, 0)
    assert "C" not in close.columns
    assert list(high.columns) == list(low.columns) == list(close.columns)


def test_returns_is_derived_from_close_pct_change():
    client = _make_client()
    loader = QdataPanelLoader(client)
    # One extra warmup day so the first requested date has a real (non-NaN) return.
    close_with_warmup = loader("daily.close", "2025-01-09", "2025-01-15", 0)
    returns = loader("daily.returns", "2025-01-10", "2025-01-15", 0)
    expected = close_with_warmup["A"].pct_change().reindex(returns.index)
    pd.testing.assert_series_equal(returns["A"], expected, check_names=False)
    assert not returns["A"].isna().any()


def test_unknown_daily_field_raises_key_error():
    client = _make_client()
    loader = QdataPanelLoader(client)
    with pytest.raises(KeyError):
        loader("daily.nonsense", None, None, 0)


def test_provider_namespace_raises_not_implemented():
    client = _make_client()
    loader = QdataPanelLoader(client)
    with pytest.raises(NotImplementedError):
        loader("provider.news_sentiment", None, None, 0)


def test_unknown_top_level_namespace_raises_not_implemented():
    client = _make_client()
    loader = QdataPanelLoader(client)
    with pytest.raises(NotImplementedError):
        loader("macro.gdp", None, None, 0)


def test_instruments_are_passed_through_to_the_client():
    client = _make_client()
    loader = QdataPanelLoader(client, instruments=("A",))
    loader("daily.close", "2025-01-10", "2025-01-15", 0)
    assert client.panel_calls[0][4] == ("A",)


# --- valuation.* -------------------------------------------------------


def _make_client_with_daily_basic(n_days: int = 30) -> _FakeClient:
    calendar = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2025-01-01", periods=n_days)]
    index = pd.DatetimeIndex(calendar)
    total_mv = pd.DataFrame({"A": range(100, 100 + n_days)}, index=index, dtype=float)
    pb = pd.DataFrame({"A": [2.0] * n_days}, index=index)
    return _FakeClient(calendar, {"daily_basic": {"total_mv": total_mv, "pb": pb}})


def test_valuation_market_cap_reads_daily_basic_total_mv():
    client = _make_client_with_daily_basic()
    loader = QdataPanelLoader(client)
    frame = loader("valuation.market_cap", "2025-01-05", "2025-01-10", 0)
    assert client.panel_calls[0][0] == "daily_basic"
    assert client.panel_calls[0][1] == ("total_mv",)
    assert not frame.empty


def test_valuation_pcf_ratio_is_not_implemented():
    client = _make_client_with_daily_basic()
    loader = QdataPanelLoader(client)
    with pytest.raises(NotImplementedError, match="pcf_ratio"):
        loader("valuation.pcf_ratio", None, None, 0)


# --- fundamental.* -------------------------------------------------------


def _make_client_with_financials(n_days: int = 40) -> _FakeClient:
    calendar = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2025-01-01", periods=n_days)]
    income = pd.DataFrame(
        {
            "symbol": ["A", "A", "B"],
            "report_date": ["2024-09-30", "2024-12-31", "2024-12-31"],
            # A's Q4 report is announced *after* the validation window starts
            # for one of the tests below (used to check no-lookahead). B's is
            # announced before the window, so it should be visible throughout.
            "pub_date": ["2024-10-20", "2025-01-20", "2024-12-20"],
            "operating_revenue": [100.0, 400.0, 250.0],
        }
    )
    return _FakeClient(calendar, {}, pit_data={"financial_income": income})


def test_fundamental_revenue_is_forward_filled_from_pub_date_not_report_date():
    client = _make_client_with_financials()
    loader = QdataPanelLoader(client)
    frame = loader("fundamental.revenue", "2025-01-01", "2025-01-25", 0)
    # Before A's Q4 filing is announced (pub_date 2025-01-20), the panel must
    # still show the *previous* (Q3) figure, not the new one and not NaN —
    # this is the no-lookahead guarantee.
    assert frame.loc["2025-01-15", "A"] == 100.0
    assert frame.loc["2025-01-21", "A"] == 400.0  # visible the next trading day
    # B's single filing is announced before the window; visible throughout.
    assert (frame["B"] == 250.0).all()


def test_fundamental_unmapped_field_raises_not_implemented_with_explanation():
    client = _make_client_with_financials()
    loader = QdataPanelLoader(client)
    with pytest.raises(NotImplementedError, match="PEG"):
        loader("fundamental.PEG", None, None, 0)
