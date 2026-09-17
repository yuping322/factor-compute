"""Batch-6 gs_quant_* migration: hand-computed/pinned regression fixtures.

Formulas are transcribed from ``analysis_v2/indicators/gs_quant.py`` as
wired up by ``analysis_v2/factors/gs_quant_factors.py``; see
``legacy_gs_quant.py``'s module docstring for the source verification
notes (in particular why ``gs_rolling_sharpe``/``gs_rolling_sortino`` use
the *class*-based ``compute_batch`` formula, not the earlier
function-registration one that it silently shadows) and the full list of
what was deliberately left as a provider stub.

Each test's "expected" value is computed with a direct, independent
pandas/numpy expression of the documented source formula (never by
importing this batch's own private helper functions), matching the style
of ``tests/test_style_quality_batch5.py``/``tests/test_guosheng_batch5.py``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from factor_compute import CATALOG, get_factors
from factor_compute.legacy_gs_quant import GS_QUANT_FACTORS


def _close_panel(values: list[float], *, symbol: str = "AAA") -> dict[str, pd.DataFrame]:
    dates = pd.date_range("2024-01-01", periods=len(values), freq="D")
    return {"daily.close": pd.DataFrame({symbol: values}, index=dates)}


def test_gs_volatility_and_gs_rolling_volatility_match_rolling_std_annualized() -> None:
    values = [100.0, 101.0, 99.0, 103.0, 102.0, 105.0, 104.0, 108.0, 107.0, 110.0,
              109.0, 112.0, 111.0, 115.0, 114.0, 118.0, 117.0, 121.0, 120.0, 124.0]
    panels = _close_panel(values)
    result = get_factors(["gs_volatility", "gs_rolling_volatility"], panels=panels)
    close = pd.Series(values, index=panels["daily.close"].index)
    returns = close.pct_change(fill_method=None)
    expected = returns.rolling(window=20).std() * np.sqrt(252)
    for name in ("gs_volatility", "gs_rolling_volatility"):
        actual = result[name].xs("AAA", level="symbol")
        np.testing.assert_allclose(actual.to_numpy(), expected.to_numpy(), equal_nan=True)


def test_gs_rolling_returns_matches_rolling_mean_of_pct_change() -> None:
    values = [10.0, 10.5, 10.2, 10.8, 11.0, 10.7, 11.2, 11.5, 11.3, 11.8,
              12.0, 11.9, 12.3, 12.5, 12.4, 12.8, 13.0, 12.9, 13.2, 13.5]
    panels = _close_panel(values)
    result = get_factors(["gs_rolling_returns"], panels=panels)
    close = pd.Series(values, index=panels["daily.close"].index)
    expected = close.pct_change(fill_method=None).rolling(window=20).mean()
    actual = result["gs_rolling_returns"].xs("AAA", level="symbol")
    np.testing.assert_allclose(actual.to_numpy(), expected.to_numpy(), equal_nan=True)


def test_gs_downside_deviation_matches_rolling_downside_rms() -> None:
    values = [10.0, 9.5, 10.2, 9.0, 10.8, 9.3, 11.2, 9.8, 11.5, 9.6,
              12.0, 9.9, 12.3, 10.1, 12.4, 10.3, 13.0, 10.4, 13.2, 10.6]
    panels = _close_panel(values)
    result = get_factors(["gs_downside_deviation"], panels=panels)
    close = pd.Series(values, index=panels["daily.close"].index)
    ret = close.pct_change(fill_method=None)
    downside = ret.clip(upper=0.0)
    expected = downside.pow(2).rolling(window=20).mean().pow(0.5)
    actual = result["gs_downside_deviation"].xs("AAA", level="symbol")
    np.testing.assert_allclose(actual.to_numpy(), expected.to_numpy(), equal_nan=True)


def test_gs_cumulative_returns_anchored_to_panel_start() -> None:
    values = [50.0, 55.0, 60.0, 45.0, 50.0]
    panels = _close_panel(values)
    result = get_factors(["gs_cumulative_returns"], panels=panels)
    actual = result["gs_cumulative_returns"].xs("AAA", level="symbol")
    expected = np.array(values) / values[0] - 1.0
    np.testing.assert_allclose(actual.to_numpy(), expected)


def test_gs_drawdown_series_matches_cummax_formula() -> None:
    values = [100.0, 110.0, 90.0, 95.0, 120.0, 80.0]
    panels = _close_panel(values)
    result = get_factors(["gs_drawdown_series"], panels=panels)
    actual = result["gs_drawdown_series"].xs("AAA", level="symbol")
    close = pd.Series(values)
    cummax = close.cummax()
    expected = ((close - cummax) / cummax).to_numpy()
    np.testing.assert_allclose(actual.to_numpy(), expected)
    # Hand-checked spot values: no drawdown at the running peaks (index 0, 1, 4);
    # -90/110 at index 2 relative to peak 110; -80/120 at index 5.
    np.testing.assert_allclose(actual.to_numpy()[[0, 1, 4]], [0.0, 0.0, 0.0])
    np.testing.assert_allclose(actual.to_numpy()[2], (90.0 - 110.0) / 110.0)
    np.testing.assert_allclose(actual.to_numpy()[5], (80.0 - 120.0) / 120.0)


def test_gs_autocorrelation_matches_rolling_series_autocorr() -> None:
    rng = np.random.default_rng(7)
    values = 100.0 + np.cumsum(rng.normal(0, 1, size=40))
    panels = _close_panel(list(values))
    result = get_factors(["gs_autocorrelation"], panels=panels)
    close = pd.Series(values, index=panels["daily.close"].index)
    ret = close.pct_change(fill_method=None)
    expected = ret.rolling(window=11).apply(lambda x: pd.Series(x).autocorr(lag=5), raw=False)
    actual = result["gs_autocorrelation"].xs("AAA", level="symbol")
    np.testing.assert_allclose(actual.to_numpy(), expected.to_numpy(), equal_nan=True)


def test_gs_rolling_sharpe_matches_winning_class_formula() -> None:
    # 35 closes -> 34 returns; window=60 exceeds available data, so pandas'
    # rolling caps the window to everything available (min_periods=30/2 are
    # both satisfied at the last position), giving one hand-checkable point:
    # the plain mean/std over all 34 returns.
    rng = np.random.default_rng(3)
    values = 100.0 + np.cumsum(rng.normal(0, 0.5, size=35))
    panels = _close_panel(list(values))
    result = get_factors(["gs_rolling_sharpe"], panels=panels)
    close = pd.Series(values, index=panels["daily.close"].index)
    ret = close.pct_change(fill_method=None)
    rf_daily = 0.02 / 252
    mean_ret = ret.dropna().mean()
    std_ret = ret.dropna().std(ddof=1)
    expected_last = (mean_ret - rf_daily) / std_ret * np.sqrt(252)
    actual = result["gs_rolling_sharpe"].xs("AAA", level="symbol")
    np.testing.assert_allclose(actual.to_numpy()[-1], expected_last)


def test_gs_rolling_sharpe_returns_zero_not_nan_on_flat_returns() -> None:
    # Constant price -> zero returns -> std == 0 exactly -> the winning
    # class formula returns 0.0 (not NaN); see module docstring.
    values = [100.0] * 35
    panels = _close_panel(values)
    result = get_factors(["gs_rolling_sharpe"], panels=panels)
    actual = result["gs_rolling_sharpe"].xs("AAA", level="symbol")
    assert actual.to_numpy()[-1] == 0.0


def test_gs_rolling_sortino_matches_winning_class_formula() -> None:
    rng = np.random.default_rng(11)
    values = 100.0 + np.cumsum(rng.normal(0, 0.5, size=35))
    panels = _close_panel(list(values))
    result = get_factors(["gs_rolling_sortino"], panels=panels)
    close = pd.Series(values, index=panels["daily.close"].index)
    ret = close.pct_change(fill_method=None).dropna()
    rf_daily = 0.02 / 252
    mean_ret = ret.mean()
    down = ret.clip(upper=0.0)
    down_std = np.sqrt((down**2).mean())
    expected_last = (mean_ret - rf_daily) / down_std * np.sqrt(252)
    actual = result["gs_rolling_sortino"].xs("AAA", level="symbol")
    np.testing.assert_allclose(actual.to_numpy()[-1], expected_last)


def test_no_active_non_provider_gs_quant_spec_is_shadowed() -> None:
    """Same regression class as
    ``test_no_active_non_provider_spec_is_shadowed_by_a_legacy_alias`` in
    ``tests/test_contract.py``, scoped to this batch's gs_quant module."""

    for spec in GS_QUANT_FACTORS:
        resolved = CATALOG.get(spec.name)
        assert resolved.name == spec.name, (
            f"{spec.name!r} is shadowed by legacy alias resolution -> "
            f"CATALOG.get({spec.name!r}) returns {resolved.name!r} instead"
        )
