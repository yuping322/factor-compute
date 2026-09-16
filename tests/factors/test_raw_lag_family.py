"""raw_<table>_<field>_lag<N> shift-semantics contract."""

from __future__ import annotations

import pandas as pd

from factor_compute import CATALOG, get_factors


def test_raw_lag_family_matches_shift_semantics(panel: pd.DataFrame) -> None:
    """raw_<table>_<field>_lag<N> mirrors analysis_v2 batch_compute/raw_formatter.py:
    ``row[f"raw_{prefix}_{field}_lag{lag}"] = data[n - 1 - lag, j]``, i.e. plain
    ``series.shift(lag)`` with lag0 the current bar.
    """

    close = panel
    result = get_factors(
        ["raw_daily_close_lag0", "raw_daily_close_lag1", "raw_daily_close_lag5"],
        panels={"daily.close": close},
    )
    for lag, name in [
        (0, "raw_daily_close_lag0"),
        (1, "raw_daily_close_lag1"),
        (5, "raw_daily_close_lag5"),
    ]:
        expected = close.shift(lag).stack(future_stack=True)
        expected.index.names = ["date", "symbol"]
        pd.testing.assert_series_equal(result[name], expected, check_names=False)

    market_cap = close * 3.0
    valuation_result = get_factors(
        ["raw_valuation_market_cap_lag2"], panels={"valuation.market_cap": market_cap}
    )
    expected_valuation = market_cap.shift(2).stack(future_stack=True)
    expected_valuation.index.names = ["date", "symbol"]
    pd.testing.assert_series_equal(
        valuation_result["raw_valuation_market_cap_lag2"],
        expected_valuation,
        check_names=False,
    )

    # turnover_ratio reuses the daily.turnover_rate ref, matching the plain
    # ``turnover_ratio`` factor rather than a separate valuation panel.
    assert CATALOG.get("raw_valuation_turnover_ratio_lag0").inputs == {
        "series": "daily.turnover_rate"
    }

    # Bare OHLCV pass-throughs are now pure identities over daily.* panels,
    # not separate provider.<name> stubs.
    for name in ("close", "open", "high", "low", "volume", "amount"):
        spec = CATALOG.get(name)
        assert spec.category != "provider", f"{name} should be a pure identity spec"
        assert spec.inputs == {"value": f"daily.{name}"}
