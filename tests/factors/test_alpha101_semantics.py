"""Semantic and PIT invariance tests for WorldQuant Alpha101 fixes in alpha.py."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from factor_compute.catalog import CATALOG
from factor_compute.factors import alpha as alpha_mod

ALPHA101_68_101 = tuple(f"alpha101_{n:03d}" for n in range(68, 102) if n != 83)


def _make_panel(n_days: int = 320, n_stocks: int = 12, seed: int = 42) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-03", periods=n_days)
    cols = [f"S{i:02d}" for i in range(n_stocks)]

    log_ret = rng.normal(0.0005, 0.02, size=(n_days, n_stocks))
    close = 50.0 * np.exp(np.cumsum(log_ret, axis=0))
    open_ = close * np.exp(rng.normal(0.0, 0.008, size=(n_days, n_stocks)))
    spread_hi = np.abs(rng.normal(0.0, 0.012, size=(n_days, n_stocks)))
    spread_lo = np.abs(rng.normal(0.0, 0.012, size=(n_days, n_stocks)))
    high = np.maximum(open_, close) * (1.0 + spread_hi)
    low = np.minimum(open_, close) * (1.0 - spread_lo)
    volume = rng.lognormal(mean=14.0, sigma=0.5, size=(n_days, n_stocks))

    return {
        "daily.open": pd.DataFrame(open_, index=dates, columns=cols),
        "daily.high": pd.DataFrame(high, index=dates, columns=cols),
        "daily.low": pd.DataFrame(low, index=dates, columns=cols),
        "daily.close": pd.DataFrame(close, index=dates, columns=cols),
        "daily.volume": pd.DataFrame(volume, index=dates, columns=cols),
    }


def _compute_spec(spec, data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    kwargs = {param: data[key] for param, key in spec.inputs.items()}
    return spec.compute(**kwargs)


def test_no_expanding_or_rank_pair_stub_in_alpha_py() -> None:
    alpha_path = Path(alpha_mod.__file__)
    source = alpha_path.read_text(encoding="utf-8")
    assert ".expanding(" not in source
    assert "_expanding_rank" not in source
    assert "_alpha101_rank_pair" not in source


def test_cross_rank_is_cross_sectional_and_start_date_invariant() -> None:
    data = _make_panel(n_days=80, n_stocks=10, seed=7)
    close = data["daily.close"]

    full = alpha_mod._cross_rank(close)
    trunc = alpha_mod._cross_rank(close.iloc[25:])

    # Each row has cross-sectional percentile ranks summing to (N + 1) / 2
    row_sums = full.sum(axis=1)
    expected = (close.shape[1] + 1) / 2.0
    np.testing.assert_allclose(row_sums.to_numpy(), expected, rtol=1e-12, atol=1e-12)

    # Identical regardless of earlier start date
    pd.testing.assert_frame_equal(full.iloc[25:], trunc)

    # Series fallback matches 1-column DataFrame behavior
    s = close.iloc[:, 0]
    s_rank = alpha_mod._cross_rank(s)
    df_rank = alpha_mod._cross_rank(s.to_frame()).iloc[:, 0]
    pd.testing.assert_series_equal(s_rank, df_rank)


def test_alpha101_068_to_101_are_33_distinct_finite_non_constant() -> None:
    catalog = CATALOG
    data = _make_panel(n_days=320, n_stocks=12, seed=42)

    assert len(ALPHA101_68_101) == 33
    seen_hashes: dict[str, str] = {}

    for name in ALPHA101_68_101:
        spec = catalog.get(name)
        out = _compute_spec(spec, data)

        # Must return a DataFrame aligned to input index/columns
        assert isinstance(out, pd.DataFrame), f"{name} did not return DataFrame"
        assert out.shape == data["daily.close"].shape, f"{name} shape mismatch"

        tail = out.iloc[-60:]
        vals = tail.to_numpy(dtype=float)
        finite_mask = np.isfinite(vals)
        assert finite_mask.all(), f"{name} has non-finite values in tail"
        assert np.nanstd(vals) > 0.0, f"{name} is constant in tail"

        digest = hashlib.sha256(np.round(vals, 10).tobytes()).hexdigest()
        assert digest not in seen_hashes, (
            f"Hash collision between {name} and {seen_hashes[digest]}"
        )
        seen_hashes[digest] = name


@pytest.mark.parametrize("name", ALPHA101_68_101)
def test_alpha101_068_to_101_strict_pit_and_start_date_invariance(name: str) -> None:
    catalog = CATALOG
    spec = catalog.get(name)
    data = _make_panel(n_days=340, n_stocks=10, seed=123)

    full = _compute_spec(spec, data)

    # 1. No look-ahead bias: truncating future rows leaves prefix identical.
    end_cut = 280
    prefix_data = {k: v.iloc[:end_cut] for k, v in data.items()}
    prefix = _compute_spec(spec, prefix_data)
    pd.testing.assert_frame_equal(
        full.iloc[:end_cut],
        prefix,
        check_exact=False,
        rtol=1e-10,
        atol=1e-10,
    )

    # 2. No path dependence: dropping early history leaves post-warmup tail identical.
    start_cut = 30
    trimmed_data = {k: v.iloc[start_cut:] for k, v in data.items()}
    trimmed = _compute_spec(spec, trimmed_data)
    tail_len = 50
    pd.testing.assert_frame_equal(
        full.iloc[-tail_len:],
        trimmed.iloc[-tail_len:],
        check_exact=False,
        rtol=1e-10,
        atol=1e-10,
    )


def test_alpha101_earlier_factors_start_date_invariant() -> None:
    """Factors migrated from _expanding_rank to _cross_rank are start-date invariant."""
    catalog = CATALOG
    data = _make_panel(n_days=220, n_stocks=10, seed=99)

    # Alpha101_003/013/014/083 use _shared._strict_corr / _strict_cov (pandas O(N)
    # rolling accumulator), which can emit inf vs nan on constant-rank windows;
    # all other migrated alphas must match strictly bit-for-bit after warmup.
    strict_names = (
        "alpha101_001",
        "alpha101_002",
        "alpha101_004",
        "alpha101_005",
        "alpha101_010",
        "alpha101_011",
        "alpha101_015",
        "alpha101_018",
        "alpha101_020",
        "alpha101_022",
        "alpha101_042",
        "alpha101_044",
        "alpha101_045",
        "alpha101_047",
        "alpha101_048",
    )
    start_cut = 40
    trimmed_data = {k: v.iloc[start_cut:] for k, v in data.items()}
    for name in strict_names:
        spec = catalog.get(name)
        full = _compute_spec(spec, data)
        trimmed = _compute_spec(spec, trimmed_data)
        pd.testing.assert_frame_equal(
            full.iloc[-40:],
            trimmed.iloc[-40:],
            check_exact=False,
            rtol=1e-10,
            atol=1e-10,
        )
