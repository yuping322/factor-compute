"""Unit, causality, and edge-case tests for admitted_v10 microstructure factors."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from factor_compute import CATALOG

ADMITTED_V10_NAMES = [
    "neg_pv_corr_20d",
    "overnight_intraday_rank_decomp_20d",
    "amount_stability_20d",
    "shadow_balance_20d",
]


def _make_inputs(n_days: int = 80, n_stocks: int = 16, seed: int = 123) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-01-02", periods=n_days)
    cols = [f"S{i:02d}" for i in range(n_stocks)]
    rets = rng.normal(0.0005, 0.02, size=(n_days, n_stocks))
    close = pd.DataFrame(10.0 * np.cumprod(1.0 + rets, axis=0), index=dates, columns=cols)
    pre_close = close.shift(1).bfill()
    open_ = pre_close * (1.0 + rng.normal(0.0, 0.006, size=(n_days, n_stocks)))
    high = np.maximum(open_, close) * (1.0 + rng.uniform(0.002, 0.025, size=(n_days, n_stocks)))
    low = np.minimum(open_, close) * (1.0 - rng.uniform(0.002, 0.025, size=(n_days, n_stocks)))
    volume = pd.DataFrame(rng.lognormal(mean=14.0, sigma=0.5, size=(n_days, n_stocks)), index=dates, columns=cols)
    amount = volume * close
    return {
        "daily.open": open_,
        "daily.high": high,
        "daily.low": low,
        "daily.close": close,
        "daily.pre_close": pre_close,
        "daily.volume": volume,
        "daily.amount": amount,
    }


@pytest.mark.parametrize("name", ADMITTED_V10_NAMES)
def test_registered_and_non_empty(name: str) -> None:
    spec = CATALOG.get(name)
    assert spec.name == name
    inputs = _make_inputs()
    kwargs = {arg: inputs[key] for arg, key in spec.inputs.items()}
    out = spec.compute(**kwargs)
    assert isinstance(out, pd.DataFrame)
    assert out.shape == inputs["daily.close"].shape
    assert np.isfinite(out.iloc[25:].to_numpy()).mean() > 0.90


@pytest.mark.parametrize("name", ADMITTED_V10_NAMES)
def test_strict_pit_truncation_causality(name: str) -> None:
    """Truncating future rows after t must produce bit-identical values at <= t."""
    spec = CATALOG.get(name)
    inputs = _make_inputs(n_days=80)
    full = spec.compute(**{arg: inputs[key] for arg, key in spec.inputs.items()})

    cutoff = 50
    trunc = spec.compute(**{arg: inputs[key].iloc[:cutoff] for arg, key in spec.inputs.items()})
    pd.testing.assert_frame_equal(full.iloc[:cutoff], trunc, check_exact=False, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("name", ADMITTED_V10_NAMES)
def test_hardening_against_zero_negative_and_inf(name: str) -> None:
    spec = CATALOG.get(name)
    inputs = _make_inputs(n_days=50, n_stocks=8)
    for k in inputs:
        inputs[k] = inputs[k].copy()
    inputs["daily.close"].iloc[10, 0] = 0.0
    inputs["daily.open"].iloc[12, 1] = -5.0
    inputs["daily.high"].iloc[15, 2] = inputs["daily.low"].iloc[15, 2]  # zero range
    inputs["daily.volume"].iloc[18, 3] = np.inf
    inputs["daily.amount"].iloc[20, 4] = 0.0

    out = spec.compute(**{arg: inputs[key] for arg, key in spec.inputs.items()})
    arr = out.to_numpy(dtype=np.float64)
    assert not np.isinf(arr).any(), f"{name} produced non-finite +/-inf values"
