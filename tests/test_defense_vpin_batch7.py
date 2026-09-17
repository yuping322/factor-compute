"""Batch-7 defense_vpin_* migration: hand-computed/pinned regression fixtures.

Formulas are transcribed from ``analysis_v2/factors/defense_vpin.py``'s
``compute_vpin_panels`` function; see ``legacy_defense_vpin.py``'s module
docstring for the source verification notes (in particular the two rolling-
window ``min_periods`` asymmetries preserved exactly, and the ``self.name``
wiring bug in the registered classes that this batch deliberately does not
reproduce).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from factor_compute import CATALOG, get_factors
from factor_compute.legacy_defense_vpin import DEFENSE_VPIN_FACTORS


def _panel(values: list[float], *, symbol: str = "AAA") -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=len(values), freq="D")
    return pd.DataFrame({symbol: values}, index=dates)


def _close_volume_panels(close: list[float], volume: list[float]) -> dict[str, pd.DataFrame]:
    return {"daily.close": _panel(close), "daily.volume": _panel(volume)}


def test_vpin_matches_abs_signed_volume_sum_over_volume_sum_both_min_periods_5() -> None:
    rng = np.random.default_rng(1)
    close = list(100.0 + np.cumsum(rng.normal(0, 1, size=15)))
    volume = list(np.abs(rng.normal(1000, 100, size=15)))
    panels = _close_volume_panels(close, volume)
    result = get_factors(["defense_vpin_5"], panels=panels)
    close_s = pd.Series(close, index=panels["daily.close"].index)
    volume_s = pd.Series(volume, index=panels["daily.volume"].index)
    log_ret = np.log(close_s / close_s.shift(1))
    signed = volume_s * np.sign(log_ret.fillna(0.0))
    cum_signed = signed.rolling(5, min_periods=5).sum()
    cum_vol = volume_s.rolling(5, min_periods=5).sum()
    expected = cum_signed.abs() / cum_vol.replace(0, np.nan)
    actual = result["defense_vpin_5"].xs("AAA", level="symbol")
    np.testing.assert_allclose(actual.to_numpy(), expected.to_numpy(), equal_nan=True)
    # First 4 rows lack the min_periods=5 warm-up on both sums -> NaN.
    assert actual.iloc[:4].isna().all()
    assert actual.iloc[4:].notna().all()


def test_order_imbalance_numerator_and_denominator_have_asymmetric_min_periods() -> None:
    # Denominator (v.rolling(w).sum(), no min_periods override) is strict
    # (defaults to the full window w); numerator only needs min_periods=3.
    # window=5 -> rows 2,3 (0-indexed) have >=3 obs for the numerator but
    # <5 obs for the denominator, so the ratio must still be NaN there.
    rng = np.random.default_rng(2)
    close = list(100.0 + np.cumsum(rng.normal(0, 1, size=10)))
    volume = list(np.abs(rng.normal(1000, 100, size=10)))
    panels = _close_volume_panels(close, volume)
    result = get_factors(["defense_order_imbalance_5"], panels=panels)
    close_s = pd.Series(close, index=panels["daily.close"].index)
    volume_s = pd.Series(volume, index=panels["daily.volume"].index)
    log_ret = np.log(close_s / close_s.shift(1))
    signed = volume_s * np.sign(log_ret.fillna(0.0))
    numerator = signed.rolling(5, min_periods=3).sum()
    denominator = volume_s.rolling(5).sum()
    expected = numerator / denominator.replace(0, np.nan)
    actual = result["defense_order_imbalance_5"].xs("AAA", level="symbol")
    np.testing.assert_allclose(actual.to_numpy(), expected.to_numpy(), equal_nan=True)
    # Numerator alone would already be defined from index 2 onward
    # (min_periods=3), but the strict full-window denominator delays the
    # first valid ratio until index 4.
    assert actual.iloc[:4].isna().all()
    assert actual.iloc[4:].notna().all()
    assert numerator.iloc[2:4].notna().all()


def test_amihud_illiq_matches_negative_rolling_mean_of_abs_return_over_amount() -> None:
    rng = np.random.default_rng(3)
    close = list(100.0 + np.cumsum(rng.normal(0, 1, size=25)))
    amount = list(np.abs(rng.normal(1_000_000, 100_000, size=25)))
    panels = {"daily.close": _panel(close), "daily.amount": _panel(amount)}
    result = get_factors(["defense_amihud_illiq_20"], panels=panels)
    close_s = pd.Series(close, index=panels["daily.close"].index)
    amount_s = pd.Series(amount, index=panels["daily.amount"].index)
    ret_abs = close_s.pct_change(fill_method=None).abs()
    amihud = ret_abs / amount_s.replace(0, np.nan)
    expected = -amihud.rolling(20, min_periods=10).mean()
    actual = result["defense_amihud_illiq_20"].xs("AAA", level="symbol")
    np.testing.assert_allclose(actual.to_numpy(), expected.to_numpy(), equal_nan=True)


def test_dvol_matches_rolling_mean_of_amount() -> None:
    rng = np.random.default_rng(4)
    amount = list(np.abs(rng.normal(1_000_000, 100_000, size=25)))
    panels = {"daily.amount": _panel(amount)}
    result = get_factors(["defense_dvol_20"], panels=panels)
    amount_s = pd.Series(amount, index=panels["daily.amount"].index)
    expected = amount_s.rolling(20, min_periods=10).mean()
    actual = result["defense_dvol_20"].xs("AAA", level="symbol")
    np.testing.assert_allclose(actual.to_numpy(), expected.to_numpy(), equal_nan=True)


def test_price_impact_matches_negative_rolling_mean_of_abs_return_over_volume() -> None:
    rng = np.random.default_rng(5)
    close = list(100.0 + np.cumsum(rng.normal(0, 1, size=25)))
    volume = list(np.abs(rng.normal(1000, 100, size=25)))
    panels = _close_volume_panels(close, volume)
    result = get_factors(["defense_price_impact_20"], panels=panels)
    close_s = pd.Series(close, index=panels["daily.close"].index)
    volume_s = pd.Series(volume, index=panels["daily.volume"].index)
    ret_abs = close_s.pct_change(fill_method=None).abs()
    impact = (ret_abs / volume_s).replace([np.inf, -np.inf], np.nan)
    expected = -impact.rolling(20, min_periods=10).mean()
    actual = result["defense_price_impact_20"].xs("AAA", level="symbol")
    np.testing.assert_allclose(actual.to_numpy(), expected.to_numpy(), equal_nan=True)


def test_defense_vpin_aliases_resolve_to_the_canonical_name() -> None:
    # ``vpin_vpin_5`` etc are the source's own panel-dict keys, deliberately
    # kept as aliases (see module docstring's "self.name mismatch" note) --
    # confirm none of them collide with an unrelated catalog entry.
    for spec in DEFENSE_VPIN_FACTORS:
        for alias in spec.aliases:
            resolved = CATALOG.get(alias)
            assert resolved.name == spec.name, (
                f"alias {alias!r} of {spec.name!r} resolves to "
                f"{resolved.name!r} instead"
            )


def test_no_active_non_provider_defense_vpin_spec_is_shadowed() -> None:
    """Same regression class as
    ``test_no_active_non_provider_spec_is_shadowed_by_a_legacy_alias`` in
    ``tests/test_contract.py``, scoped to this batch's defense_vpin module."""

    for spec in DEFENSE_VPIN_FACTORS:
        resolved = CATALOG.get(spec.name)
        assert resolved.name == spec.name, (
            f"{spec.name!r} is shadowed by legacy alias resolution -> "
            f"CATALOG.get({spec.name!r}) returns {resolved.name!r} instead"
        )
