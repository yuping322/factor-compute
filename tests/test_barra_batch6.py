"""Batch-6 barra_* migration: hand-computed/pinned regression fixtures.

Formulas are transcribed from ``analysis_v2/factors/barra.py``'s
``compute_batch`` methods; see ``legacy_barra.py``'s module docstring for
the source verification notes and the full list of names deliberately
left as provider stubs (``beta``/``beta_raw``/``residual_volatility``/
etc, all needing a benchmark-index panel this project has no convention
for).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from factor_compute import CATALOG, get_factors
from factor_compute.legacy_barra import BARRA_FACTORS


def _panel(values: list[float], *, symbol: str = "AAA", freq: str = "D") -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=len(values), freq=freq)
    return pd.DataFrame({symbol: values}, index=dates)


def test_momentum_matches_ema_halflife_of_lagged_log_returns() -> None:
    rng = np.random.default_rng(1)
    values = 50.0 + np.cumsum(rng.normal(0, 0.3, size=60))
    panels = {"daily.close": _panel(list(values))}
    result = get_factors(["momentum"], panels=panels)
    close = pd.Series(values, index=panels["daily.close"].index)
    log_returns = np.log(close / close.shift(1))
    lagged = log_returns.shift(21)
    expected = lagged.ewm(halflife=126, adjust=True).mean()
    actual = result["momentum"].xs("AAA", level="symbol")
    np.testing.assert_allclose(actual.to_numpy(), expected.to_numpy(), equal_nan=True)


def test_relative_strength_is_an_exact_duplicate_of_momentum() -> None:
    # RelativeStrengthFactor.compute_batch forwards verbatim to momentum's
    # own compute_batch -- no z-scoring at this layer (see module docstring).
    rng = np.random.default_rng(2)
    values = 50.0 + np.cumsum(rng.normal(0, 0.3, size=60))
    panels = {"daily.close": _panel(list(values))}
    result = get_factors(["momentum", "relative_strength"], panels=panels)
    momentum = result["momentum"].xs("AAA", level="symbol")
    relative_strength = result["relative_strength"].xs("AAA", level="symbol")
    pd.testing.assert_series_equal(momentum, relative_strength, check_names=False)


def test_cumulative_range_matches_rolling_mean_of_range_over_prev_close() -> None:
    # 21 rows -> 20 valid (high-low)/prev_close values, exactly meeting
    # min_periods=min(20, 252)=20 at the last row (window=252 > available
    # data, so pandas caps the window to everything seen so far).
    close = [100.0 + i for i in range(21)]
    high = [c + 1.0 for c in close]
    low = [c - 1.0 for c in close]
    dates = pd.date_range("2024-01-01", periods=21, freq="D")
    panels = {
        "daily.high": pd.DataFrame({"AAA": high}, index=dates),
        "daily.low": pd.DataFrame({"AAA": low}, index=dates),
        "daily.close": pd.DataFrame({"AAA": close}, index=dates),
    }
    result = get_factors(["cumulative_range"], panels=panels)
    actual = result["cumulative_range"].xs("AAA", level="symbol")
    close_s = pd.Series(close, index=dates)
    prev_close = close_s.shift(1)
    range_ratio = (pd.Series(high, index=dates) - pd.Series(low, index=dates)) / prev_close
    expected_last = range_ratio.dropna().mean()
    assert actual.iloc[:19].isna().all()
    np.testing.assert_allclose(actual.iloc[-1], expected_last)


def test_historical_sigma_and_annualized_match_rolling_std_of_returns() -> None:
    rng = np.random.default_rng(4)
    values = 100.0 + np.cumsum(rng.normal(0, 1, size=21))
    dates = pd.date_range("2024-01-01", periods=21, freq="D")
    panels = {"daily.close": pd.DataFrame({"AAA": values}, index=dates)}
    result = get_factors(["historical_sigma", "historical_sigma_annualized"], panels=panels)
    close = pd.Series(values, index=dates)
    returns = close.pct_change(fill_method=None)
    expected_last = returns.dropna().std(ddof=1)
    sigma = result["historical_sigma"].xs("AAA", level="symbol")
    sigma_ann = result["historical_sigma_annualized"].xs("AAA", level="symbol")
    np.testing.assert_allclose(sigma.iloc[-1], expected_last)
    np.testing.assert_allclose(sigma_ann.iloc[-1], expected_last * np.sqrt(252))


def test_liquidity_barra_matches_weighted_log_rolling_means() -> None:
    rng = np.random.default_rng(5)
    values = np.abs(rng.normal(2.0, 0.3, size=10))
    dates = pd.date_range("2024-01-01", periods=10, freq="D")
    panels = {"daily.turnover_rate": pd.DataFrame({"AAA": values}, index=dates)}
    result = get_factors(["liquidity_barra"], panels=panels)
    turnover = pd.Series(values, index=dates)
    monthly = turnover.rolling(window=21, min_periods=1).mean()
    quarterly = turnover.rolling(window=63, min_periods=1).mean()
    annual = turnover.rolling(window=252, min_periods=1).mean()
    expected = 0.35 * np.log(monthly) + 0.35 * np.log(quarterly) + 0.30 * np.log(annual)
    actual = result["liquidity_barra"].xs("AAA", level="symbol")
    np.testing.assert_allclose(actual.to_numpy(), expected.to_numpy())


def test_earnings_yield_and_book_to_price_are_positive_denominator_ratios() -> None:
    dates = pd.date_range("2024-01-01", periods=3, freq="D")
    net_profit_ttm = pd.DataFrame({"AAA": [40.0, 40.0, 40.0]}, index=dates)
    total_equity = pd.DataFrame({"AAA": [700.0, 700.0, 700.0]}, index=dates)
    market_cap = pd.DataFrame({"AAA": [1000.0, 0.0, -5.0]}, index=dates)
    result = get_factors(
        ["earnings_yield", "book_to_price"],
        panels={
            "fundamental.net_profit_ttm": net_profit_ttm,
            "fundamental.total_equity": total_equity,
            "valuation.market_cap": market_cap,
        },
    )
    ey = result["earnings_yield"].xs("AAA", level="symbol")
    bp = result["book_to_price"].xs("AAA", level="symbol")
    np.testing.assert_allclose(ey.iloc[0], 40.0 / 1000.0)
    np.testing.assert_allclose(bp.iloc[0], 700.0 / 1000.0)
    # market_cap <= 0 (zero or negative) masks to NaN, not just exact zero.
    assert ey.iloc[1:].isna().all()
    assert bp.iloc[1:].isna().all()


def test_size_masks_non_positive_market_cap() -> None:
    dates = pd.date_range("2024-01-01", periods=2, freq="D")
    market_cap = pd.DataFrame({"AAA": [1000.0, -1.0]}, index=dates)
    result = get_factors(["size"], panels={"valuation.market_cap": market_cap})
    size = result["size"].xs("AAA", level="symbol")
    np.testing.assert_allclose(size.iloc[0], np.log(1000.0))
    assert np.isnan(size.iloc[1])


def test_non_linear_size_is_cross_sectional_zscore_cubed_minus_half_zscore() -> None:
    dates = pd.date_range("2024-01-01", periods=1, freq="D")
    caps = {"AAA": 1000.0, "BBB": 2000.0, "CCC": 500.0, "DDD": 3000.0, "EEE": 1500.0}
    market_cap = pd.DataFrame({k: [v] for k, v in caps.items()}, index=dates)
    result = get_factors(["non_linear_size"], panels={"valuation.market_cap": market_cap})
    log_caps = np.log(np.array(list(caps.values())))
    z = (log_caps - log_caps.mean()) / log_caps.std(ddof=0)
    expected = z**3 - 0.5 * z
    for symbol, exp in zip(caps.keys(), expected, strict=True):
        actual = result["non_linear_size"].xs(symbol, level="symbol").iloc[0]
        np.testing.assert_allclose(actual, exp)


def test_non_linear_size_is_nan_below_min_valid_count() -> None:
    dates = pd.date_range("2024-01-01", periods=1, freq="D")
    # Only 4 valid (positive) market caps -- below the source's min-5 floor.
    market_cap = pd.DataFrame(
        {"AAA": [1000.0], "BBB": [2000.0], "CCC": [500.0], "DDD": [3000.0], "EEE": [-1.0]},
        index=dates,
    )
    result = get_factors(["non_linear_size"], panels={"valuation.market_cap": market_cap})
    row = result["non_linear_size"].xs("2024-01-01", level="date")
    assert row.isna().all()


def test_profitability_and_leverage_are_positive_denominator_ratios() -> None:
    dates = pd.date_range("2024-01-01", periods=2, freq="D")
    operating_profit = pd.DataFrame({"AAA": [50.0, 50.0]}, index=dates)
    total_equity = pd.DataFrame({"AAA": [200.0, -10.0]}, index=dates)
    total_liabilities = pd.DataFrame({"AAA": [300.0, 300.0]}, index=dates)
    total_assets = pd.DataFrame({"AAA": [1000.0, 0.0]}, index=dates)
    result = get_factors(
        ["profitability", "leverage"],
        panels={
            "fundamental.operating_profit": operating_profit,
            "fundamental.total_equity": total_equity,
            "fundamental.total_liabilities": total_liabilities,
            "fundamental.total_assets": total_assets,
        },
    )
    prof = result["profitability"].xs("AAA", level="symbol")
    lev = result["leverage"].xs("AAA", level="symbol")
    np.testing.assert_allclose(prof.iloc[0], 50.0 / 200.0)
    assert np.isnan(prof.iloc[1])
    np.testing.assert_allclose(lev.iloc[0], 300.0 / 1000.0)
    assert np.isnan(lev.iloc[1])


def test_growth_matches_year_over_year_on_quarterly_cadence() -> None:
    quarterly_dates = pd.date_range("2020-03-31", periods=8, freq="QE")
    values = pd.DataFrame({"AAA": [100 * (1.05**i) for i in range(8)]}, index=quarterly_dates)
    result = get_factors(["growth"], panels={"fundamental.revenue_quarterly": values})
    series = result["growth"].xs("AAA", level="symbol")
    valid = series.dropna()
    assert not valid.empty
    np.testing.assert_allclose(valid.iloc[0], 1.05**4 - 1, rtol=1e-9)


def test_no_active_non_provider_barra_spec_is_shadowed() -> None:
    """Same regression class as
    ``test_no_active_non_provider_spec_is_shadowed_by_a_legacy_alias`` in
    ``tests/test_contract.py``, scoped to this batch's barra module."""

    for spec in BARRA_FACTORS:
        resolved = CATALOG.get(spec.name)
        assert resolved.name == spec.name, (
            f"{spec.name!r} is shadowed by legacy alias resolution -> "
            f"CATALOG.get({spec.name!r}) returns {resolved.name!r} instead"
        )
