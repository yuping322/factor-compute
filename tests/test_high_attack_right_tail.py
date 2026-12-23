"""Tests for High-Attack Right-Tail causal factors (Batches 1-5 deduplicated)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from factor_compute.factors.high_attack_right_tail import (
    _HIGH_ATTACK_RIGHT_TAIL_FACTORS,
)


def _make_synthetic_inputs(seed: int = 42, n_days: int = 320, n_stocks: int = 30) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-01-02", periods=n_days)
    syms = [f"{600000 + i:06d}.SH" for i in range(n_stocks)]

    rets = rng.normal(0.001, 0.025, size=(n_days, n_stocks))
    # Inject a few clean upward gaps
    rets[150, 0] = 0.045
    rets[180, 3] = 0.038
    close = 10.0 * np.exp(np.cumsum(rets, axis=0))
    open_ = close / np.exp(rng.normal(0.0, 0.008, size=(n_days, n_stocks)))
    open_[150, 0] = close[149, 0] * 1.035
    close[150, 0] = open_[150, 0] * 1.02
    open_[180, 3] = close[179, 3] * 1.03
    close[180, 3] = open_[180, 3] * 1.015
    high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0.01, 0.008, size=(n_days, n_stocks))))
    low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0.01, 0.008, size=(n_days, n_stocks))))

    def df(a: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(a, index=dates, columns=syms)

    ps = rng.uniform(0.8, 15.0, size=(n_days, n_stocks))
    mv = rng.uniform(2e9, 8e10, size=(n_days, n_stocks))
    tr = rng.uniform(0.5, 8.0, size=(n_days, n_stocks))
    ry = rng.uniform(-10.0, 80.0, size=(n_days, n_stocks))
    npy = rng.uniform(-20.0, 120.0, size=(n_days, n_stocks))
    em = rng.uniform(2.0, 25.0, size=(n_days, n_stocks))
    opy = ry + rng.uniform(-10.0, 30.0, size=(n_days, n_stocks))
    gm = rng.uniform(15.0, 60.0, size=(n_days, n_stocks))
    roe = rng.uniform(1.0, 25.0, size=(n_days, n_stocks))
    rep = np.where(rng.random((n_days, n_stocks)) < 0.05, rng.uniform(1e7, 5e8, size=(n_days, n_stocks)), 0.0)
    fl = np.where(rng.random((n_days, n_stocks)) < 0.08, rng.uniform(40.0, 180.0, size=(n_days, n_stocks)), np.nan)
    mb = rng.uniform(1e6, 5e7, size=(n_days, n_stocks))
    mr = rng.uniform(1e6, 4.5e7, size=(n_days, n_stocks))
    bal = np.cumsum(np.maximum(mb - mr, 0.0), axis=0) + 1e8
    rev = rng.uniform(5e8, 5e9, size=(n_days, n_stocks))
    inv = rev * (rng.uniform(0.10, 0.30, size=(n_days, n_stocks)) + np.linspace(0.0, 0.06, n_days)[:, None])
    ar = rev * (rng.uniform(0.08, 0.25, size=(n_days, n_stocks)) - np.linspace(0.0, 0.04, n_days)[:, None])
    inds = ["电子", "计算机", "电力设备", "医药生物", "机械设备", "汽车"]
    sw_arr = np.tile(np.array([inds[i % len(inds)] for i in range(n_stocks)], dtype=object), (n_days, 1))
    # Ensure positive trend drift so unbroken momentum gates populate cleanly
    close = close * np.exp(np.linspace(0.0, 0.35, n_days)[:, None])
    open_ = open_ * np.exp(np.linspace(0.0, 0.35, n_days)[:, None])
    high = high * np.exp(np.linspace(0.0, 0.35, n_days)[:, None])
    low = low * np.exp(np.linspace(0.0, 0.35, n_days)[:, None])

    return {
        "daily.open": df(open_),
        "daily.high": df(high),
        "daily.low": df(low),
        "daily.close": df(close),
        "daily.turnover_rate": df(tr),
        "valuation.ps_ratio": df(ps),
        "valuation.circulating_market_cap": df(mv),
        "pit.operating_revenue_yoy": df(ry),
        "pit.net_profit_cut_yoy": df(npy),
        "pit.ebit_margin": df(em),
        "pit.operating_profit_yoy": df(opy),
        "pit.gross_profit_margin": df(gm),
        "pit.roe": df(roe),
        "event.repurchase_amount": df(rep),
        "event.performance_forecast_change_ratio_lower": df(fl),
        "margin.buy": df(mb),
        "margin.repay": df(mr),
        "margin.balance": df(bal),
        "pit.inventory": df(inv),
        "pit.accounts_receivable": df(ar),
        "pit.operating_revenue": df(rev),
        "industry.sw_l1": pd.DataFrame(sw_arr, index=dates, columns=syms),
    }


def test_zero_collision_with_existing_fc_catalog() -> None:
    snap_path = Path(__file__).parent / "data" / "catalog_snapshot.json"
    snap = json.loads(snap_path.read_text(encoding="utf-8"))
    existing = set(snap["list_order"])
    new_names = [s.name for s in _HIGH_ATTACK_RIGHT_TAIL_FACTORS]
    assert len(new_names) == len(set(new_names)) == 11
    assert set(new_names) <= existing and len(snap["list_order"]) == len(existing)


@pytest.mark.parametrize("spec", _HIGH_ATTACK_RIGHT_TAIL_FACTORS, ids=lambda s: s.name)
def test_strict_pit_causality_and_no_inf(spec) -> None:
    inputs = _make_synthetic_inputs()
    kwargs = {arg: inputs[key] for arg, key in spec.inputs.items()}
    full_out = spec.compute(**kwargs)

    # Check shape, finite bounds, no inf
    assert full_out.shape == inputs["daily.close"].shape
    arr = full_out.to_numpy(dtype=np.float64)
    assert not np.isinf(arr).any(), f"{spec.name} produced inf"
    finite_vals = arr[np.isfinite(arr)]
    assert len(finite_vals) > 0, f"{spec.name} produced all-NaN on synthetic panel"
    assert (finite_vals >= 0.0).all() and (finite_vals <= 1.0).all()

    # Strict PIT future-perturbation truncation invariance at t_cut = 200
    t_cut = 280
    perturbed_kwargs = {}
    for arg, df in kwargs.items():
        p = df.copy()
        if pd.api.types.is_numeric_dtype(p.iloc[:, 0]):
            p.iloc[t_cut + 1 :] = p.iloc[t_cut + 1 :] * 9.7 + 123.45
        else:
            p.iloc[t_cut + 1 :] = "国防军工"
        perturbed_kwargs[arg] = p
    pert_out = spec.compute(**perturbed_kwargs)

    pd.testing.assert_frame_equal(
        full_out.iloc[: t_cut + 1],
        pert_out.iloc[: t_cut + 1],
        check_exact=False,
        rtol=0.0,
        atol=1e-12,
    )


def test_ha_mainline_follower_v2_prefers_near_leader_over_deep_laggard() -> None:
    """v2 hotfix regression: inside the mainline gate, near-leader + active turnover outranks deep laggard."""
    dates = pd.bdate_range("2025-01-02", periods=140)
    cols = [f"S{i}" for i in range(15)]
    # 5 industries x 3 stocks; industry IND0 is the strong top-20% momentum industry
    sw = pd.DataFrame(
        [[f"IND{j // 3}" for j in range(15)] for _ in range(len(dates))],
        index=dates,
        columns=cols,
    )
    close_arr = np.full((len(dates), 15), 10.0)
    t = np.arange(len(dates), dtype=float)
    # Weak industries IND1..IND4: flat/slight drift
    for j in range(3, 15):
        close_arr[:, j] = 10.0 * (1.0 + 0.0002 * t)
    # Strong industry IND0: S0 leader (+90%), S1 near-leader (+75%), S2 deep laggard (+25%)
    close_arr[:, 0] = 10.0 * (1.0 + 0.0065 * t)
    close_arr[:, 1] = 10.0 * (1.0 + 0.0055 * t)
    close_arr[:, 2] = 10.0 * (1.0 + 0.0020 * t)
    close = pd.DataFrame(close_arr, index=dates, columns=cols)
    high = close * 1.01
    # S1 has higher (non-crowded) turnover than S2; S3..S14 have slightly higher turnover so S1/S2 pass <=85% gate
    tr_vals = np.full((len(dates), 15), 3.0)
    tr_vals[:, 0] = 2.5
    tr_vals[:, 1] = 2.2  # active near-leader
    tr_vals[:, 2] = 0.8  # dead laggard
    turn = pd.DataFrame(tr_vals, index=dates, columns=cols)
    rev_yoy = pd.DataFrame(30.0, index=dates, columns=cols)

    spec = next(s for s in _HIGH_ATTACK_RIGHT_TAIL_FACTORS if s.name == "ha_mainline_follower_revgrowth")
    out = spec.compute(close=close, high=high, turnover_rate=turn, rev_yoy=rev_yoy, sw_l1=sw)
    last = out.iloc[-1]
    assert np.isfinite(last["S1"]) and np.isfinite(last["S2"])
    assert last["S1"] > last["S2"], f"Expected near-leader S1 ({last['S1']}) > deep laggard S2 ({last['S2']})"
