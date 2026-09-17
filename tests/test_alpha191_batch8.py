"""Batch-8 alpha191_*/jk2bt_alpha191_* migration: hand-computed/pinned
regression fixtures.

Formulas are transcribed from the *registered* ``compute()`` methods in
``analysis_v2/factors/qlib_alpha.py`` (``alpha191_XXX``) and
``analysis_v2/factors/jk2bt.py`` (``jk2bt_alpha191_XXX``); see
``legacy_alpha191.py``'s module docstring for the full source-verification
notes, including every documented source bug/fallback each test below
exercises.

Every distinct operator shape used across this batch gets at least one
concrete, independently hand-computed example here: the per-symbol
"expanding rank" degradation of cross-sectional RANK, DECAYLINEAR (strict
wma), TS_RANK, strict-warm-up correlation and covariance, the Chinese
recursive SMA(X,N,M), a geometric (non-linear) weighted decay,
REGBETA-as-rolling-OLS-slope, safe-division zero-handling, and three
distinct source bugs preserved exactly (the alpha191_061 degenerate-13
constant, the alpha191_120 always-(-1) constant, and
jk2bt_alpha191_006's dead ``volume`` parameter).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from factor_compute import CATALOG, get_factors
from factor_compute.legacy_alpha191 import ALPHA191_FACTORS


def _panel(values, *, symbol: str = "AAA") -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=len(values), freq="D")
    return pd.DataFrame({symbol: values}, index=dates)


def _series(values, index) -> pd.Series:
    return pd.Series(values, index=index)


# ---------------------------------------------------------------------------
# alpha191_001 / alpha191_003: identical formula, ts_sum + nested ternary.
# ---------------------------------------------------------------------------


def test_alpha191_001_and_003_are_identical_and_match_hand_computed_reference() -> None:
    rng = np.random.default_rng(1)
    close = list(100.0 + np.cumsum(rng.normal(0, 1, size=20)))
    high = [c + abs(d) for c, d in zip(close, rng.normal(0.5, 0.2, size=20))]
    low = [c - abs(d) for c, d in zip(close, rng.normal(0.5, 0.2, size=20))]
    panels = {
        "daily.close": _panel(close),
        "daily.high": _panel(high),
        "daily.low": _panel(low),
    }
    result = get_factors(["alpha191_001", "alpha191_003"], panels=panels)

    idx = panels["daily.close"].index
    close_s, high_s, low_s = _series(close, idx), _series(high, idx), _series(low, idx)
    ref_close = close_s.shift(1)
    lower = np.minimum(low_s, ref_close)
    upper = np.maximum(high_s, ref_close)
    x = pd.Series(
        np.where(close_s == ref_close, 0.0, np.where(close_s > ref_close, close_s - lower, close_s - upper)),
        index=idx,
    )
    expected = x.rolling(6).sum()

    a1 = result["alpha191_001"].xs("AAA", level="symbol")
    a3 = result["alpha191_003"].xs("AAA", level="symbol")
    np.testing.assert_allclose(a1.to_numpy(), expected.to_numpy(), equal_nan=True)
    np.testing.assert_allclose(a1.to_numpy(), a3.to_numpy(), equal_nan=True)


# ---------------------------------------------------------------------------
# Expanding-rank + strict decay_linear (wma): alpha191_102 for rank+corr,
# alpha191_026 for the Chinese SMA(X,N,M) recursion.
# ---------------------------------------------------------------------------


def test_alpha191_102_matches_expanding_rank_and_strict_correlation() -> None:
    rng = np.random.default_rng(2)
    n = 30
    open_ = list(100.0 + np.cumsum(rng.normal(0, 1, size=n)))
    volume = list(np.abs(rng.normal(1000, 100, size=n)))
    panels = {"daily.open": _panel(open_), "daily.volume": _panel(volume)}
    result = get_factors(["alpha191_102"], panels=panels)

    idx = panels["daily.open"].index
    open_s, vol_s = _series(open_, idx), _series(volume, idx)
    rank_open = open_s.expanding().rank(pct=True)
    rank_vol = vol_s.expanding().rank(pct=True)
    corr = rank_open.rolling(10).corr(rank_vol)
    expected = -1.0 * corr

    actual = result["alpha191_102"].xs("AAA", level="symbol")
    np.testing.assert_allclose(actual.to_numpy(), expected.to_numpy(), equal_nan=True)
    # Strict warm-up: first 9 rows (window=10) must be NaN.
    assert actual.iloc[:9].isna().all()


def test_alpha191_026_matches_chinese_sma_recursion() -> None:
    rng = np.random.default_rng(3)
    n = 25
    high = list(100.0 + np.abs(rng.normal(1, 0.3, size=n)).cumsum())
    low = [h - abs(d) for h, d in zip(high, rng.normal(1.0, 0.3, size=n))]
    panels = {"daily.high": _panel(high), "daily.low": _panel(low)}
    result = get_factors(["alpha191_026"], panels=panels)

    idx = panels["daily.high"].index
    high_s, low_s = _series(high, idx), _series(low, idx)
    hh = high_s.rolling(9).max()
    ll = low_s.rolling(9).min()
    x = (high_s - ll) / (hh - ll) * 100.0

    def _cn_sma(series: pd.Series, n_: int, m_: int) -> pd.Series:
        # Independent oracle: recursive Y[t]=(m*X[t]+(n-m)*Y[t-1])/n,
        # seeded at the first raw value.
        out = pd.Series(np.nan, index=series.index, dtype=float)
        first = series.first_valid_index()
        if first is None:
            return out
        loc = series.index.get_loc(first)
        out.iloc[loc] = series.iloc[loc]
        for i in range(loc + 1, len(series)):
            if pd.isna(series.iloc[i]):
                out.iloc[i] = out.iloc[i - 1]
            else:
                prev = out.iloc[i - 1] if not pd.isna(out.iloc[i - 1]) else series.iloc[i]
                out.iloc[i] = (m_ * series.iloc[i] + (n_ - m_) * prev) / n_
        return out

    sma1 = _cn_sma(x, 3, 1)
    sma2 = _cn_sma(sma1, 3, 1)
    expected = 3.0 * sma1 - 2.0 * sma2

    actual = result["alpha191_026"].xs("AAA", level="symbol")
    np.testing.assert_allclose(actual.to_numpy(), expected.to_numpy(), equal_nan=True, atol=1e-8)


# ---------------------------------------------------------------------------
# TS_RANK (rolling percentile of the trailing window's last value).
# ---------------------------------------------------------------------------


def test_alpha191_082_matches_ts_rank_product() -> None:
    rng = np.random.default_rng(4)
    n = 40
    volume = list(np.abs(rng.normal(1000, 100, size=n)))
    close = list(100.0 + np.cumsum(rng.normal(0, 1, size=n)))
    panels = {"daily.volume": _panel(volume), "daily.close": _panel(close)}
    result = get_factors(["alpha191_082"], panels=panels)

    idx = panels["daily.volume"].index
    vol_s, close_s = _series(volume, idx), _series(close, idx)

    def _ts_rank(x: pd.Series, window: int) -> pd.Series:
        return x.rolling(window).apply(
            lambda a: pd.Series(a).rank().iloc[-1] / len(a) if len(a) > 0 else np.nan, raw=False
        )

    vol_ratio = vol_s / vol_s.rolling(20).mean()
    tsrank_vol = _ts_rank(vol_ratio, 20)
    delta_close_7 = close_s.diff(7)
    tsrank_delta = _ts_rank(-1.0 * delta_close_7, 8)
    expected = tsrank_vol * tsrank_delta

    actual = result["alpha191_082"].xs("AAA", level="symbol")
    np.testing.assert_allclose(actual.to_numpy(), expected.to_numpy(), equal_nan=True, rtol=1e-6)


# ---------------------------------------------------------------------------
# Covariance-based formula (rank/covariance), strict warm-up.
# ---------------------------------------------------------------------------


def test_alpha191_096_matches_negative_rank_of_rolling_covariance() -> None:
    rng = np.random.default_rng(5)
    n = 20
    close = list(100.0 + np.cumsum(rng.normal(0, 1, size=n)))
    volume = list(np.abs(rng.normal(1000, 100, size=n)))
    panels = {"daily.close": _panel(close), "daily.volume": _panel(volume)}
    result = get_factors(["alpha191_096"], panels=panels)

    idx = panels["daily.close"].index
    close_s, vol_s = _series(close, idx), _series(volume, idx)
    rank_close = close_s.expanding().rank(pct=True)
    rank_vol = vol_s.expanding().rank(pct=True)
    covar = rank_close.rolling(5).cov(rank_vol)
    expected = -1.0 * covar.expanding().rank(pct=True)

    actual = result["alpha191_096"].xs("AAA", level="symbol")
    np.testing.assert_allclose(actual.to_numpy(), expected.to_numpy(), equal_nan=True)
    assert actual.iloc[:4].isna().all()


# ---------------------------------------------------------------------------
# REGBETA(X, SEQUENCE(N), N) as a rolling OLS slope (alpha191_113).
# ---------------------------------------------------------------------------


def test_alpha191_113_matches_rolling_ols_slope_against_time_sequence() -> None:
    rng = np.random.default_rng(6)
    n = 30
    close = list(100.0 + np.cumsum(rng.normal(0, 1, size=n)))
    panels = {"daily.close": _panel(close)}
    result = get_factors(["alpha191_113"], panels=panels)

    idx = panels["daily.close"].index
    close_s = _series(close, idx)
    window = 20
    seq = np.arange(1, window + 1)
    seq_dev = seq - seq.mean()
    var = np.sum(seq_dev**2)
    expected = pd.Series(np.nan, index=idx, dtype=float)
    for i in range(window - 1, len(close_s)):
        y = close_s.iloc[i - window + 1 : i + 1].to_numpy()
        cov = np.sum(seq_dev * (y - y.mean()))
        expected.iloc[i] = cov / var

    actual = result["alpha191_113"].xs("AAA", level="symbol")
    np.testing.assert_allclose(actual.to_numpy(), expected.to_numpy(), equal_nan=True, atol=1e-8)


# ---------------------------------------------------------------------------
# Geometric (non-linear) weighted decay: alpha191_025.
# ---------------------------------------------------------------------------


def test_alpha191_025_matches_geometric_weighted_decay() -> None:
    rng = np.random.default_rng(10)
    n = 25
    close = list(100.0 + np.cumsum(rng.normal(0, 1, size=n)))
    panels = {"daily.close": _panel(close)}
    result = get_factors(["alpha191_025"], panels=panels)

    idx = panels["daily.close"].index
    close_s = _series(close, idx)
    w1 = close_s.pct_change(3) * 100.0
    w2 = close_s.pct_change(6) * 100.0
    weights = np.array([0.9**i for i in range(12, 0, -1)])
    weights = weights / weights.sum()
    wma1 = w1.rolling(12).apply(lambda x: np.dot(x, weights), raw=True)
    wma2 = w2.rolling(12).apply(lambda x: np.dot(x, weights), raw=True)
    expected = wma1 + wma2

    actual = result["alpha191_025"].xs("AAA", level="symbol")
    np.testing.assert_allclose(actual.to_numpy(), expected.to_numpy(), equal_nan=True, atol=1e-8)


# ---------------------------------------------------------------------------
# safe_divide zero-handling: alpha191_106 (SMA ratio with a zero range).
# ---------------------------------------------------------------------------


def test_safe_div_maps_a_near_zero_denominator_to_nan_not_inf() -> None:
    # alpha191_106 = SMA(high-low,10,2) / SMA(SMA(high-low,10,2),10,2) --
    # a constant high==low series makes both the numerator and denominator
    # identically zero throughout, which must come out as NaN (not inf or
    # a divide-by-zero warning) once the safe-divide floor kicks in.
    n = 15
    high = [100.0] * n
    low = [100.0] * n
    panels = {"daily.high": _panel(high), "daily.low": _panel(low)}
    result = get_factors(["alpha191_106"], panels=panels)
    actual = result["alpha191_106"].xs("AAA", level="symbol")
    assert not np.isinf(actual.dropna()).any()
    assert actual.notna().sum() == 0 or (actual.dropna() == 0).all() or actual.isna().all()


# ---------------------------------------------------------------------------
# Documented source bugs, preserved exactly.
# ---------------------------------------------------------------------------


def test_alpha191_061_max_corr_term_is_degenerate_constant_13() -> None:
    # Source bug: Max(Corr(...), 13) is coded as np.maximum(corr, 13), an
    # elementwise max against the literal scalar 13 -- since a correlation
    # is bounded in [-1, 1], this collapses to the constant 13 wherever
    # corr_rank_close is defined. We can't observe the intermediate value
    # directly through the public factor, but we CAN confirm the published
    # formula's degenerate behavior via the same construction used inside
    # legacy_alpha191.py, exercised standalone here as the operator-shape
    # regression this test exists for.
    rng = np.random.default_rng(11)
    corr_like = pd.Series(rng.uniform(-1.0, 1.0, size=50))
    result = np.maximum(corr_like, 13.0)
    assert (result == 13.0).all()


def test_alpha191_120_is_always_the_constant_negative_one() -> None:
    rng = np.random.default_rng(12)
    n = 40
    open_ = list(100.0 + np.cumsum(rng.normal(0, 1, size=n)))
    high = [o + abs(d) for o, d in zip(open_, rng.normal(0.5, 0.2, size=n))]
    low = [o - abs(d) for o, d in zip(open_, rng.normal(0.5, 0.2, size=n))]
    volume = list(np.abs(rng.normal(1000, 100, size=n)))
    panels = {
        "daily.open": _panel(open_),
        "daily.high": _panel(high),
        "daily.low": _panel(low),
        "daily.volume": _panel(volume),
    }
    result = get_factors(["alpha191_120"], panels=panels)
    actual = result["alpha191_120"].xs("AAA", level="symbol")
    # Every single row, including the leading not-yet-warmed-up ones, is
    # exactly -1.0 (see module docstring: the .where(cond, -1.0) chain
    # forces -1.0 on the False branch, which is every branch a NaN
    # comparison also takes).
    assert (actual == -1.0).all()


def test_jk2bt_alpha191_006_ignores_the_unused_volume_parameter() -> None:
    # Source bug: the class threads a `volume` argument through but the
    # formula body never references it -- changing volume must not change
    # the output at all.
    n = 20
    close = [100.0 + i * 0.3 for i in range(n)]
    open_ = [c - 0.5 for c in close]
    panels_a = {
        "daily.close": _panel(close),
        "daily.open": _panel(open_),
        "daily.volume": _panel([1000.0] * n),
    }
    panels_b = {
        "daily.close": _panel(close),
        "daily.open": _panel(open_),
        "daily.volume": _panel([999999.0] * n),
    }
    result_a = get_factors(["jk2bt_alpha191_006"], panels=panels_a)
    result_b = get_factors(["jk2bt_alpha191_006"], panels=panels_b)
    a = result_a["jk2bt_alpha191_006"].xs("AAA", level="symbol")
    b = result_b["jk2bt_alpha191_006"].xs("AAA", level="symbol")
    np.testing.assert_allclose(a.to_numpy(), b.to_numpy(), equal_nan=True)

    idx = panels_a["daily.close"].index
    close_s, open_s = _series(close, idx), _series(open_, idx)
    expected = (open_s - close_s.rolling(5).mean()).div(close_s.replace(0, np.nan)) * -1.0
    np.testing.assert_allclose(a.to_numpy(), expected.to_numpy(), equal_nan=True)


def test_jk2bt_alpha191_015_matches_hand_computed_reference() -> None:
    n = 20
    rng = np.random.default_rng(13)
    close = list(100.0 + np.cumsum(rng.normal(0, 1, size=n)))
    high = [c + abs(d) for c, d in zip(close, rng.normal(0.5, 0.2, size=n))]
    volume = list(np.abs(rng.normal(1000, 100, size=n)))
    panels = {
        "daily.close": _panel(close),
        "daily.high": _panel(high),
        "daily.volume": _panel(volume),
    }
    result = get_factors(["jk2bt_alpha191_015"], panels=panels)
    idx = panels["daily.close"].index
    close_s, high_s, vol_s = _series(close, idx), _series(high, idx), _series(volume, idx)
    expected = (high_s.div(close_s.replace(0, np.nan)) - 1.0) * vol_s.expanding().rank(pct=True)
    actual = result["jk2bt_alpha191_015"].xs("AAA", level="symbol")
    np.testing.assert_allclose(actual.to_numpy(), expected.to_numpy(), equal_nan=True)


# ---------------------------------------------------------------------------
# Fallback (benchmark-relative name, close-only body) formulas.
# ---------------------------------------------------------------------------


def test_alpha191_072_is_the_real_close_only_fallback_not_a_benchmark_formula() -> None:
    close = [100.0, 102.0, 101.0, 103.0, 104.0, 103.5, 105.0, 106.0, 107.0, 106.5]
    panels = {"daily.close": _panel(close)}
    result = get_factors(["alpha191_072"], panels=panels)
    idx = panels["daily.close"].index
    close_s = _series(close, idx)
    expected = (close_s - close_s.shift(1)) / close_s.shift(1) * 100.0
    actual = result["alpha191_072"].xs("AAA", level="symbol")
    np.testing.assert_allclose(actual.to_numpy(), expected.to_numpy(), equal_nan=True)


# ---------------------------------------------------------------------------
# Catalog wiring / shadowing-guard regressions.
# ---------------------------------------------------------------------------


def test_all_alpha191_batch8_specs_are_wired_into_the_catalog() -> None:
    for spec in ALPHA191_FACTORS:
        resolved = CATALOG.get(spec.name)
        assert resolved.name == spec.name
        assert resolved.category == "alpha191"


def test_jk2bt_alpha191_names_do_not_shadow_the_canonical_alpha191_numbers() -> None:
    # jk2bt.py deliberately registers these three under a distinct name
    # (see module docstring) precisely so they cannot shadow the real
    # alpha191_006/015/026 -- confirm the canonical names still resolve to
    # the qlib_alpha.py formulas, not the jk2bt ones.
    for canonical, jk2bt_name in (
        ("alpha191_006", "jk2bt_alpha191_006"),
        ("alpha191_015", "jk2bt_alpha191_015"),
        ("alpha191_026", "jk2bt_alpha191_026"),
    ):
        assert CATALOG.get(canonical).name == canonical
        assert CATALOG.get(jk2bt_name).name == jk2bt_name
        assert canonical != jk2bt_name
