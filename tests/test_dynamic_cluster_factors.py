"""Unit and causality tests for dynamic correlation-cluster and microstructure factors."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from factor_compute import CATALOG

NEW_FACTOR_NAMES = [
    "cl_resid_low_turn_vol",
    "cl_resid_low_turn",
    "cl_resid_low_vol",
    "cl_resid_rev_20d",
    "cl_cohesion_rev_20d",
    "cl_centrality_inv",
    "turn_stability_20_60",
    "low_intraday_range_20d",
    "overnight_intraday_spread_20d",
    "vol_asymmetry_20d",
]


def _make_panel_inputs(
    n_days: int = 120, n_stocks: int = 24, seed: int = 42
) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-03", periods=n_days)
    cols = [f"S{i:02d}" for i in range(n_stocks)]

    # 4 correlated stock communities
    comm_factors = rng.normal(0.0, 0.015, size=(n_days, 4))
    rets = np.empty((n_days, n_stocks), dtype=np.float64)
    for j in range(n_stocks):
        rets[:, j] = comm_factors[:, j % 4] + rng.normal(0.0, 0.01, size=n_days)

    close = pd.DataFrame(10.0 * np.cumprod(1.0 + rets, axis=0), index=dates, columns=cols)
    pre_close = close.shift(1).bfill()
    open_ = pre_close * (1.0 + rng.normal(0.0, 0.005, size=(n_days, n_stocks)))
    high = np.maximum(open_, close) * (1.0 + rng.uniform(0.002, 0.02, size=(n_days, n_stocks)))
    low = np.minimum(open_, close) * (1.0 - rng.uniform(0.002, 0.02, size=(n_days, n_stocks)))
    turnover = pd.DataFrame(
        rng.lognormal(mean=0.5, sigma=0.6, size=(n_days, n_stocks)), index=dates, columns=cols
    )

    return {
        "daily.close": close,
        "daily.open": open_,
        "daily.high": high,
        "daily.low": low,
        "daily.pre_close": pre_close,
        "daily.turnover_rate": turnover,
    }


@pytest.mark.parametrize("name", NEW_FACTOR_NAMES)
def test_new_factor_registered_finite_and_informative(name: str) -> None:
    spec = CATALOG.get(name)
    assert spec.name == name
    inputs = _make_panel_inputs()
    kwargs = {arg: inputs[key] for arg, key in spec.inputs.items()}
    out = spec.compute(**kwargs)

    assert isinstance(out, pd.DataFrame)
    assert out.index.equals(inputs["daily.close"].index)
    assert out.columns.equals(inputs["daily.close"].columns)

    arr = out.to_numpy(dtype=np.float64)
    assert not np.isinf(arr).any(), f"{name} produced +/-inf values"
    tail = out.iloc[-20:].to_numpy(dtype=np.float64)
    finite_tail = tail[np.isfinite(tail)]
    assert finite_tail.size > 0
    assert float(np.std(finite_tail)) > 1e-6


@pytest.mark.parametrize("name", NEW_FACTOR_NAMES)
def test_new_factor_strictly_causal_zero_lookahead(name: str) -> None:
    spec = CATALOG.get(name)
    inputs_base = _make_panel_inputs(n_days=110, n_stocks=20, seed=7)
    inputs_pert = {k: v.copy() for k, v in inputs_base.items()}

    cutoff = 85
    # Heavily perturb all future rows strictly after cutoff
    for df in inputs_pert.values():
        df.iloc[cutoff + 1 :] = df.iloc[cutoff + 1 :] * 3.5 + 1.0

    out_base = spec.compute(**{a: inputs_base[k] for a, k in spec.inputs.items()})
    out_pert = spec.compute(**{a: inputs_pert[k] for a, k in spec.inputs.items()})

    pd.testing.assert_frame_equal(
        out_base.iloc[: cutoff + 1],
        out_pert.iloc[: cutoff + 1],
        check_exact=False,
        rtol=1e-12,
        atol=1e-12,
    )
