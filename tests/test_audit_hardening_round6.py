"""Regression tests for Round 6 deep audit hardening (FC-R6-01 .. FC-R6-04)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from factor_compute import CATALOG, FactorSpec, apply_causal_rank_ema
from factor_compute.authoring.expressions import compile_expression
from factor_compute.authoring.transforms import rank_ema
from factor_compute.factors.fundamental_commercial_batch3 import _geom_mean_8q

# ---------------------------------------------------------------------------
# FC-R6-01: Rank-EMA chronological sorting, 1D Series, and nullable dtype safety
# ---------------------------------------------------------------------------


def test_apply_causal_rank_ema_unsorted_wide_matches_ascending() -> None:
    dates = pd.bdate_range("2025-01-01", periods=30)
    rng = np.random.default_rng(101)
    asc = pd.DataFrame(rng.normal(size=(30, 5)), index=dates, columns=list("ABCDE"))
    desc = asc.iloc[::-1].copy()
    perm = rng.permutation(len(dates))
    shuffled = asc.iloc[perm].copy()

    out_asc = apply_causal_rank_ema(asc, span=10)
    out_desc = apply_causal_rank_ema(desc, span=10)
    out_shuf = apply_causal_rank_ema(shuffled, span=10)

    assert list(out_desc.index) == list(desc.index)
    assert list(out_shuf.index) == list(shuffled.index)
    pd.testing.assert_frame_equal(out_desc.reindex(asc.index), out_asc)
    pd.testing.assert_frame_equal(out_shuf.reindex(asc.index), out_asc)


def test_apply_causal_rank_ema_nullable_float64_and_inf() -> None:
    dates = pd.bdate_range("2025-01-01", periods=10)
    df = pd.DataFrame(
        {
            "A": pd.array([1.0, pd.NA, 3.0, np.inf, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0], dtype="Float64"),
            "B": pd.array([2.0, 4.0, -np.inf, 8.0, pd.NA, 5.0, 4.0, 3.0, 2.0, 1.0], dtype="Float64"),
        },
        index=dates,
    )
    out = apply_causal_rank_ema(df, span=5)
    assert not np.isinf(out.to_numpy(dtype=np.float64)).any()
    assert pd.isna(out.loc[dates[1], "A"])
    assert pd.isna(out.loc[dates[3], "A"])
    assert pd.isna(out.loc[dates[2], "B"])
    assert np.isfinite(out.loc[dates[-1], "A"])


def test_authoring_rank_ema_unsorted_and_series_and_nullable() -> None:
    dates = pd.bdate_range("2025-01-01", periods=20)
    rng = np.random.default_rng(202)
    asc = pd.DataFrame(rng.normal(size=(20, 4)), index=dates, columns=list("ABCD"))
    desc = asc.iloc[::-1].copy()

    base_spec = FactorSpec(
        name="dummy_signal",
        compute=lambda x: x,
        inputs={"x": "daily.close"},
        lookback=1,
        category="test",
    )
    ema_spec = rank_ema(base_spec, span=8)

    out_asc = ema_spec.compute(x=asc)
    out_desc = ema_spec.compute(x=desc)
    assert isinstance(out_asc, pd.DataFrame)
    assert isinstance(out_desc, pd.DataFrame)
    pd.testing.assert_frame_equal(out_desc.reindex(asc.index), out_asc)

    # 1D Series output must not crash with axis=1 error
    s_asc = pd.Series(rng.normal(size=20), index=dates, name="sig")
    s_desc = s_asc.iloc[::-1].copy()
    ser_spec = rank_ema(
        FactorSpec(
            name="dummy_series",
            compute=lambda x: x,
            inputs={"x": "daily.close"},
            lookback=1,
            category="test",
        ),
        span=5,
    )
    out_s_asc = ser_spec.compute(x=s_asc)
    out_s_desc = ser_spec.compute(x=s_desc)
    assert isinstance(out_s_asc, pd.Series)
    assert isinstance(out_s_desc, pd.Series)
    assert out_s_asc.name == "sig"
    pd.testing.assert_series_equal(out_s_desc.reindex(s_asc.index), out_s_asc)

    # Nullable Float64 input
    nullable_df = pd.DataFrame(
        {"A": pd.array([1.0, pd.NA, 3.0, 4.0], dtype="Float64"), "B": pd.array([2.0, 3.0, pd.NA, 1.0], dtype="Float64")},
        index=dates[:4],
    )
    out_null = ema_spec.compute(x=nullable_df)
    assert isinstance(out_null, pd.DataFrame)
    assert not np.isinf(out_null.to_numpy(dtype=np.float64)).any()


# ---------------------------------------------------------------------------
# FC-R6-02: Expression compiler causality & numerical guards
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("expr", ["delay(close, -1)", "delta(close, -2)", "ref(close, -1)"])
def test_compile_expression_rejects_negative_lags(expr: str) -> None:
    dates = pd.bdate_range("2025-01-01", periods=10)
    close = pd.DataFrame({"A": np.arange(1.0, 11.0)}, index=dates)
    fn = compile_expression(expr)
    with pytest.raises(ValueError, match="must be >= 0"):
        fn(close=close)


def test_compile_expression_pow_and_scalar_zero_div_no_inf() -> None:
    dates = pd.bdate_range("2025-01-01", periods=6)
    close = pd.DataFrame({"A": [0.0, 2.0, 1e10, 4.0, 0.0, 5.0]}, index=dates)

    res_neg_pow = compile_expression("close ** -1")(close=close)
    assert isinstance(res_neg_pow, pd.DataFrame)
    assert not np.isinf(res_neg_pow.to_numpy(dtype=np.float64)).any()
    assert pd.isna(res_neg_pow.iloc[0, 0])
    assert pytest.approx(res_neg_pow.iloc[1, 0]) == 0.5

    res_overflow_pow = compile_expression("close ** 1000")(close=close)
    assert isinstance(res_overflow_pow, pd.DataFrame)
    assert not np.isinf(res_overflow_pow.to_numpy(dtype=np.float64)).any()
    assert pd.isna(res_overflow_pow.iloc[2, 0])

    res_zero_div = compile_expression("close / 0")(close=close)
    assert isinstance(res_zero_div, pd.DataFrame)
    assert res_zero_div.shape == close.shape
    assert res_zero_div.isna().all().all()


# ---------------------------------------------------------------------------
# FC-R6-03: Fixed-window lookback metadata & tail-window invariance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "expected_lookback"),
    [
        ("alpha101_044", 37),
        ("alpha101_060", 13),
        ("alpha191_015", 13),
        ("cl_resid_low_vol", 85),
        ("cl_resid_rev_20d", 85),
        ("cl_cohesion_rev_20d", 85),
        ("cl_centrality_inv", 85),
        ("gs_max_drawdown", 119),
        ("gs_average_drawdown", 311),
    ],
)
def test_round6_lookback_metadata_and_tail_invariance(name: str, expected_lookback: int) -> None:
    spec = CATALOG.get(name)
    assert spec.lookback == expected_lookback

    n_rows = expected_lookback + 40
    dates = pd.bdate_range("2023-01-02", periods=n_rows)
    syms = ["S0", "S1", "S2", "S3", "S4", "S5"]
    rng = np.random.default_rng(77)
    close = pd.DataFrame(
        20.0 + rng.normal(0.0, 0.4, (n_rows, 6)).cumsum(axis=0).clip(-10, 60),
        index=dates,
        columns=syms,
    )
    high = close * (1.0 + np.abs(rng.normal(0.01, 0.01, close.shape)))
    low = close * (1.0 - np.abs(rng.normal(0.01, 0.01, close.shape))).clip(0.1)
    vol = pd.DataFrame(rng.uniform(1e4, 1e6, close.shape), index=dates, columns=syms)
    pool = {"daily.close": close, "daily.high": high, "daily.low": low, "daily.volume": vol}

    full = spec.compute(**{k: pool[v] for k, v in spec.inputs.items()})
    tail = spec.compute(**{k: pool[v].iloc[-(expected_lookback + 1) :] for k, v in spec.inputs.items()})
    assert isinstance(full, pd.DataFrame) and isinstance(tail, pd.DataFrame)
    a = full.iloc[-1].to_numpy(dtype=np.float64)
    b = tail.iloc[-1].to_numpy(dtype=np.float64)
    assert np.array_equal(np.isfinite(a), np.isfinite(b))
    if np.isfinite(a).any():
        np.testing.assert_allclose(a[np.isfinite(a)], b[np.isfinite(b)], rtol=1e-9, atol=1e-9)


# ---------------------------------------------------------------------------
# FC-R6-04: _geom_mean_8q exp() overflow guard
# ---------------------------------------------------------------------------


def test_geom_mean_8q_extreme_float64_no_inf() -> None:
    dates = pd.bdate_range("2022-01-03", periods=500)
    big = pd.DataFrame(
        {"A": np.full(500, 1.7976931348623157e308), "B": np.full(500, 1e308)},
        index=dates,
    )
    res = _geom_mean_8q(big)
    assert not np.isinf(res.to_numpy(dtype=np.float64)).any()


def test_macro_beta_single_column_macro_preserved() -> None:
    """1-column macro DataFrame must not be reindexed onto stock columns and wiped to NaN."""
    dates = pd.bdate_range("2024-01-02", periods=90)
    rng = np.random.default_rng(7)
    stocks = ["000001.SZ", "000002.SZ", "600000.SH"]
    close = pd.DataFrame(
        10.0 * np.exp(np.cumsum(rng.normal(0.0, 0.015, size=(90, 3)), axis=0)),
        index=dates,
        columns=stocks,
    )
    bond = pd.DataFrame(
        {"bond_yield_10y": 2.5 + np.cumsum(rng.normal(0.0, 0.02, size=90))},
        index=dates,
    )
    spec = CATALOG.get("macro_beta_bond10y_60d")
    out = spec.compute(close=close, bond_yield_10y=bond)
    assert isinstance(out, pd.DataFrame)
    assert list(out.columns) == stocks
    assert np.isfinite(out.iloc[-1].to_numpy(dtype=np.float64)).any()

