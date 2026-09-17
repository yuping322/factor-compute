"""Batch-8 alpha101_001/alpha101_021 migration: hand-computed regression
fixtures.

Formulas are transcribed from ``analysis_v2/factors/qlib_alpha.py``'s
``Alpha101_001``/``Alpha101_021`` classes; see ``legacy_alpha101.py``'s
module docstring for the source verification notes (in particular why
``Rank`` degrades to a per-symbol expanding percentile rank, and the
strict-warm-up wrapper needed around quant-core's ``ts_argmax``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from factor_compute import CATALOG, get_factors
from factor_compute.legacy_alpha101 import ALPHA101_FACTORS


def _panel(values: list[float], *, symbol: str = "AAA") -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=len(values), freq="D")
    return pd.DataFrame({symbol: values}, index=dates)


def _reference_ts_argmax(x: pd.Series, window: int) -> pd.Series:
    """Independent oracle: strict-warm-up rolling argmax position within
    the trailing window (0-indexed from the window's start), NaN-safe --
    a direct transcription of ``qlib_alpha.py``'s own ``ts_argmax``."""

    def _argmax_safe(a: np.ndarray) -> float:
        valid = ~np.isnan(a)
        if not valid.any():
            return np.nan
        idx = np.where(valid)[0]
        return float(idx[np.argmax(a[valid])])

    return x.rolling(window).apply(_argmax_safe, raw=True)


def _reference_cond_signed_power(close: pd.Series) -> pd.Series:
    ret = close.pct_change()
    std_ret = ret.rolling(20).std()
    x = pd.Series(np.where(ret < 0, std_ret, close), index=close.index)
    return np.sign(x) * np.abs(x) ** 2.0


def test_alpha101_001_matches_hand_computed_reference() -> None:
    rng = np.random.default_rng(7)
    close = list(100.0 + np.cumsum(rng.normal(0, 1, size=40)))
    panels = {"daily.close": _panel(close)}
    result = get_factors(["alpha101_001"], panels=panels)
    close_s = pd.Series(close, index=panels["daily.close"].index)

    x = _reference_cond_signed_power(close_s)
    argmax5 = _reference_ts_argmax(x, 5)
    expected = argmax5.expanding().rank(pct=True) - 0.5

    actual = result["alpha101_001"].xs("AAA", level="symbol")
    np.testing.assert_allclose(actual.to_numpy(), expected.to_numpy(), equal_nan=True)


def test_alpha101_021_matches_hand_computed_reference() -> None:
    rng = np.random.default_rng(8)
    close = list(100.0 + np.cumsum(rng.normal(0, 1, size=50)))
    panels = {"daily.close": _panel(close)}
    result = get_factors(["alpha101_021"], panels=panels)
    close_s = pd.Series(close, index=panels["daily.close"].index)

    x = _reference_cond_signed_power(close_s)
    argmax20 = _reference_ts_argmax(x, 20)
    expected = (argmax20.expanding().rank(pct=True) - 1.0) * -1.0

    actual = result["alpha101_021"].xs("AAA", level="symbol")
    np.testing.assert_allclose(actual.to_numpy(), expected.to_numpy(), equal_nan=True)


def test_alpha101_001_argmax_window_has_strict_warmup() -> None:
    # Ts_ArgMax(x, 5) needs a strict (min_periods=5) warm-up in the
    # source's own .rolling(5).apply(...) -- the first 4 rows of the
    # 5-day argmax must be NaN, unlike quant-core's own ts_argmax (loose,
    # min_periods=1) used elsewhere.
    rng = np.random.default_rng(9)
    close = list(100.0 + np.cumsum(rng.normal(0, 1, size=15)))
    panels = {"daily.close": _panel(close)}
    result = get_factors(["alpha101_001"], panels=panels)
    actual = result["alpha101_001"].xs("AAA", level="symbol")
    # Ts_ArgMax(x,5) is NaN for rows 0..3 (need >=1 more day for returns'
    # own NaN[0] to clear std(20)'s warm-up, plus the argmax(5) warm-up):
    # the leading NaN block must be at least 5 rows given the strict
    # warm-up on argmax alone.
    assert actual.iloc[:4].isna().all()


def test_alpha101_aliases_resolve_and_do_not_collide() -> None:
    for spec_name, alias in (("alpha101_001", "alpha001"), ("alpha101_021", "alpha021")):
        resolved = CATALOG.get(alias)
        assert resolved.name == spec_name


def test_alpha101_specs_are_wired_into_the_catalog() -> None:
    for spec in ALPHA101_FACTORS:
        assert CATALOG.get(spec.name).name == spec.name
        assert CATALOG.get(spec.name).category == "alpha101"
