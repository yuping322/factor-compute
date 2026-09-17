"""Batch-7 liquidity_* (defense_liquidity_ext) migration: hand-computed/pinned
regression fixtures.

Formulas are transcribed from the *registered* single-symbol ``compute()``
methods in ``analysis_v2/factors/defense_liquidity_ext.py`` (not from the
unregistered ``compute_liquidity_panels``/``LiquidityBatch`` in the same
file); see ``legacy_defense_liquidity_ext.py``'s module docstring for the
source verification notes, including why ``liquidity_liq_beta_60``/``120``
are deliberately left as provider stubs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from factor_compute import CATALOG, get_factors
from factor_compute.legacy_defense_liquidity_ext import DEFENSE_LIQUIDITY_EXT_FACTORS


def _panel(values: list[float], *, symbol: str = "AAA") -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=len(values), freq="D")
    return pd.DataFrame({symbol: values}, index=dates)


def test_liquidity_turnover_is_the_identity_of_daily_turnover_rate() -> None:
    values = [0.01, 0.02, 0.015, 0.03, 0.025]
    panels = {"daily.turnover_rate": _panel(values)}
    result = get_factors(["liquidity_turnover"], panels=panels)
    actual = result["liquidity_turnover"].xs("AAA", level="symbol")
    np.testing.assert_allclose(actual.to_numpy(), values)


def test_liquidity_turnover_ma5_and_ma20_match_rolling_means_with_own_min_periods() -> None:
    rng = np.random.default_rng(1)
    values = list(np.abs(rng.normal(0.02, 0.005, size=25)))
    panels = {"daily.turnover_rate": _panel(values)}
    result = get_factors(["liquidity_turnover_ma5", "liquidity_turnover_ma20"], panels=panels)
    turnover = pd.Series(values, index=panels["daily.turnover_rate"].index)
    expected_ma5 = turnover.rolling(5, min_periods=2).mean()
    expected_ma20 = turnover.rolling(20, min_periods=5).mean()
    np.testing.assert_allclose(
        result["liquidity_turnover_ma5"].xs("AAA", level="symbol").to_numpy(),
        expected_ma5.to_numpy(),
        equal_nan=True,
    )
    np.testing.assert_allclose(
        result["liquidity_turnover_ma20"].xs("AAA", level="symbol").to_numpy(),
        expected_ma20.to_numpy(),
        equal_nan=True,
    )
    # First value is defined as soon as 2 observations exist.
    assert not np.isnan(result["liquidity_turnover_ma5"].xs("AAA", level="symbol").iloc[1])


def test_liquidity_turnover_rank_is_a_whole_panel_percentile_rank_not_rolling() -> None:
    values = [0.01, 0.05, 0.02, 0.04, 0.03]
    panels = {"daily.turnover_rate": _panel(values)}
    result = get_factors(["liquidity_turnover_rank"], panels=panels)
    expected = pd.Series(values).rank(pct=True)
    actual = result["liquidity_turnover_rank"].xs("AAA", level="symbol")
    np.testing.assert_allclose(actual.to_numpy(), expected.to_numpy())
    # Hand-checked: smallest value (0.01) ranks 1/5 = 0.2, largest (0.05)
    # ranks 5/5 = 1.0 -- confirming this is a percentile rank over every
    # date supplied, not a rolling/windowed one.
    np.testing.assert_allclose(actual.iloc[0], 0.2)
    np.testing.assert_allclose(actual.iloc[1], 1.0)


def test_turnover_price_corr_matches_rolling_20_min_periods_8_corr_of_lagged_series() -> None:
    rng = np.random.default_rng(2)
    close = list(100.0 + np.cumsum(rng.normal(0, 1, size=30)))
    turnover = list(np.abs(rng.normal(0.02, 0.005, size=30)))
    panels = {
        "daily.close": _panel(close),
        "daily.turnover_rate": _panel(turnover),
    }
    result = get_factors(["liquidity_turnover_price_corr"], panels=panels)
    close_s = pd.Series(close, index=panels["daily.close"].index)
    turnover_s = pd.Series(turnover, index=panels["daily.turnover_rate"].index)
    ret_5 = close_s.pct_change(5, fill_method=None)
    turnover_lag5 = turnover_s.shift(5)
    expected = ret_5.rolling(20, min_periods=8).corr(turnover_lag5)
    actual = result["liquidity_turnover_price_corr"].xs("AAA", level="symbol")
    np.testing.assert_allclose(actual.to_numpy(), expected.to_numpy(), equal_nan=True)
    # Confirm the stricter min_periods=8 floor actually bites: fewer than
    # min_periods valid pairs anywhere in the first 8 windows -> NaN there,
    # not the looser min_periods=1 default ts_corr previously hardcoded.
    assert actual.iloc[:12].isna().all()


def test_amihud_ext_and_ma20_and_rank_chain_matches_hand_formula() -> None:
    rng = np.random.default_rng(3)
    close = list(100.0 + np.cumsum(rng.normal(0, 1, size=25)))
    amount = list(np.abs(rng.normal(1_000_000, 100_000, size=25)))
    panels = {"daily.close": _panel(close), "daily.amount": _panel(amount)}
    result = get_factors(
        ["liquidity_amihud_ext", "liquidity_amihud_ma20", "liquidity_amihud_rank"],
        panels=panels,
    )
    close_s = pd.Series(close, index=panels["daily.close"].index)
    amount_s = pd.Series(amount, index=panels["daily.amount"].index)
    ret_abs = close_s.pct_change(fill_method=None).abs()
    expected_ext = ret_abs / amount_s.replace(0, np.nan)
    expected_ma20 = expected_ext.rolling(20, min_periods=5).mean()
    expected_rank = expected_ma20.rank(pct=True)
    np.testing.assert_allclose(
        result["liquidity_amihud_ext"].xs("AAA", level="symbol").to_numpy(),
        expected_ext.to_numpy(),
        equal_nan=True,
    )
    np.testing.assert_allclose(
        result["liquidity_amihud_ma20"].xs("AAA", level="symbol").to_numpy(),
        expected_ma20.to_numpy(),
        equal_nan=True,
    )
    np.testing.assert_allclose(
        result["liquidity_amihud_rank"].xs("AAA", level="symbol").to_numpy(),
        expected_rank.to_numpy(),
        equal_nan=True,
    )
    # liquidity_amihud_rank ranks the *smoothed* ma20 series, not the raw
    # un-smoothed liquidity_amihud_ext series -- confirm they actually
    # differ (a rank-of-raw would disagree with this at some position).
    raw_rank = expected_ext.rank(pct=True)
    assert not np.allclose(
        result["liquidity_amihud_rank"].xs("AAA", level="symbol").fillna(-1).to_numpy(),
        raw_rank.fillna(-1).to_numpy(),
    )


def test_amt_per_share_and_ma20_match_amount_over_total_shares() -> None:
    amount = [100_000.0, 200_000.0, 150_000.0, 300_000.0, 250_000.0] * 5
    total_shares = [1_000_000.0] * 25
    panels = {
        "daily.amount": _panel(amount),
        "fundamental.total_shares": _panel(total_shares),
    }
    result = get_factors(
        ["liquidity_amt_per_share", "liquidity_amt_per_share_ma20"], panels=panels
    )
    amount_s = pd.Series(amount, index=panels["daily.amount"].index)
    shares_s = pd.Series(total_shares, index=panels["fundamental.total_shares"].index)
    expected_aps = amount_s / shares_s.replace(0, np.nan)
    expected_ma20 = expected_aps.rolling(20, min_periods=5).mean()
    np.testing.assert_allclose(
        result["liquidity_amt_per_share"].xs("AAA", level="symbol").to_numpy(),
        expected_aps.to_numpy(),
    )
    np.testing.assert_allclose(
        result["liquidity_amt_per_share_ma20"].xs("AAA", level="symbol").to_numpy(),
        expected_ma20.to_numpy(),
        equal_nan=True,
    )


def test_liquidity_liq_beta_names_remain_deferred_provider_stubs() -> None:
    # These two need a whole-market volume aggregate this project has no
    # convention for (see module docstring) -- they must NOT appear in
    # DEFENSE_LIQUIDITY_EXT_FACTORS, and must still resolve to a provider
    # stub in the catalog.
    migrated_names = {spec.name for spec in DEFENSE_LIQUIDITY_EXT_FACTORS}
    assert "liquidity_liq_beta_60" not in migrated_names
    assert "liquidity_liq_beta_120" not in migrated_names
    for name in ("liquidity_liq_beta_60", "liquidity_liq_beta_120"):
        assert CATALOG.get(name).category == "provider"


def test_no_active_non_provider_liquidity_ext_spec_is_shadowed() -> None:
    """Same regression class as
    ``test_no_active_non_provider_spec_is_shadowed_by_a_legacy_alias`` in
    ``tests/test_contract.py``, scoped to this batch's liquidity_ext module."""

    for spec in DEFENSE_LIQUIDITY_EXT_FACTORS:
        resolved = CATALOG.get(spec.name)
        assert resolved.name == spec.name, (
            f"{spec.name!r} is shadowed by legacy alias resolution -> "
            f"CATALOG.get({spec.name!r}) returns {resolved.name!r} instead"
        )
