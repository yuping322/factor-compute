"""Unit tests for Batch 5 (12 READY_IN_FC chip, fundamental-depth & macro-beta factors)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from factor_compute.factors import FACTORS
from factor_compute.factors.chip_inst_batch5 import _CHIP_INST_BATCH5_FACTORS
from factor_compute.factors.fundamental_depth_batch5 import (
    _FUNDAMENTAL_DEPTH_BATCH5_FACTORS,
)
from factor_compute.factors.macro_beta_batch5 import _MACRO_BETA_BATCH5_FACTORS


def _make_batch5_panels(seed: int = 99, t: int = 300, n: int = 20) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=t)
    syms = [f"{i:06d}.SZ" for i in range(1, n + 1)]
    rets = rng.normal(0.0004, 0.02, size=(t, n))
    close = pd.DataFrame(12.0 * np.exp(np.cumsum(rets, axis=0)), index=dates, columns=syms)
    volume = pd.DataFrame(rng.uniform(1e6, 6e6, size=(t, n)), index=dates, columns=syms)
    amount = close * volume
    turn = pd.DataFrame(rng.uniform(0.005, 0.08, size=(t, n)), index=dates, columns=syms)
    circ_mcap = pd.DataFrame(rng.uniform(3e9, 4e10, size=(t, n)), index=dates, columns=syms)
    market_cap = circ_mcap * 1.15

    lhb_inst = pd.DataFrame(rng.normal(2e6, 2e7, size=(t, n)), index=dates, columns=syms)
    lhb_ret = pd.DataFrame(rng.normal(-1e6, 1.5e7, size=(t, n)), index=dates, columns=syms)
    ihr = pd.DataFrame(
        np.clip(0.30 + np.cumsum(rng.normal(0.0, 0.005, size=(t, n)), axis=0), 0.01, 0.90),
        index=dates,
        columns=syms,
    )
    hhi = pd.DataFrame(rng.uniform(0.05, 0.45, size=(t, n)), index=dates, columns=syms)
    ic = pd.DataFrame(rng.integers(5, 120, size=(t, n)).astype(float), index=dates, columns=syms)
    t3 = pd.DataFrame(rng.uniform(0.15, 0.65, size=(t, n)), index=dates, columns=syms)

    rev = pd.DataFrame(
        np.linspace(2e8, 3.5e8, t)[:, None] * rng.uniform(0.7, 1.4, size=(1, n)),
        index=dates,
        columns=syms,
    )
    ocf = rev * rng.uniform(0.05, 0.25, size=(t, n))
    inv_cf = -rev * rng.uniform(0.02, 0.15, size=(t, n))
    net_debt = market_cap * rng.uniform(-0.15, 0.35, size=(t, n))
    dep = rev * rng.uniform(0.03, 0.08, size=(t, n))
    rev_yoy = pd.DataFrame(rng.normal(0.12, 0.20, size=(t, n)), index=dates, columns=syms)
    cl = rev * np.clip(0.10 + np.cumsum(rng.normal(0.0, 0.002, size=(t, n)), axis=0), 0.01, 0.80)
    cash_sales = rev * rng.uniform(0.85, 1.15, size=(t, n))

    # Broadcast 1D macro series into (t, n) DataFrames
    def _macro(base: float, sd: float) -> pd.DataFrame:
        s = base + np.cumsum(rng.normal(0.0, sd, size=t))
        return pd.DataFrame(np.repeat(s[:, None], n, axis=1), index=dates, columns=syms)

    return {
        "daily.close": close,
        "daily.amount": amount,
        "daily.volume": volume,
        "daily.turnover_rate": turn,
        "valuation.circulating_market_cap": circ_mcap,
        "valuation.market_cap": market_cap,
        "lhb.inst_net_amount": lhb_inst,
        "lhb.retail_net_amount": lhb_ret,
        "shareholder.inst_hold_ratio": ihr,
        "shareholder.top10_hhi": hhi,
        "shareholder.inst_count": ic,
        "shareholder.top3_hold_ratio": t3,
        "fundamental.net_operate_cash_flow_ttm": ocf,
        "pit.investing_cf": inv_cf,
        "fundamental.net_debt": net_debt,
        "pit.depreciation_amortization": dep,
        "pit.operating_revenue_yoy": rev_yoy,
        "pit.contract_liabilities": cl,
        "pit.operating_revenue": rev,
        "fundamental.goods_sale_and_service_render_cash_ttm": cash_sales,
        "fundamental.operating_revenue_ttm": rev,
        "macro.bond_yield_10y": _macro(2.3, 0.02),
        "macro.usd_cny": _macro(7.2, 0.015),
        "macro.yield_spread_10_2": _macro(0.45, 0.01),
        "macro.shibor_3m": _macro(1.9, 0.01),
    }


ALL_BATCH5_SPECS = (
    _CHIP_INST_BATCH5_FACTORS
    + _FUNDAMENTAL_DEPTH_BATCH5_FACTORS
    + _MACRO_BETA_BATCH5_FACTORS
)


def test_batch5_all_12_factors_registered_and_unique():
    assert len(ALL_BATCH5_SPECS) == 12
    all_names = [f.name for f in FACTORS]
    assert len(all_names) == len(set(all_names))
    reg = set(all_names)
    for spec in ALL_BATCH5_SPECS:
        assert spec.name in reg


@pytest.mark.parametrize("spec", ALL_BATCH5_SPECS, ids=lambda s: s.name)
def test_batch5_factor_computes_and_strictly_causal(spec):
    panels = _make_batch5_panels(seed=101, t=300, n=20)
    kwargs = {arg: panels[ref] for arg, ref in spec.inputs.items()}
    out = spec.compute(**kwargs)
    assert isinstance(out, pd.DataFrame)
    assert out.shape == (300, 20)
    assert np.isfinite(out.iloc[-1].to_numpy(dtype=np.float64)).any()

    # Strict causality: perturbing last 5 rows must not alter row -6
    perturbed = {}
    for arg, ref in spec.inputs.items():
        df = panels[ref].copy()
        df.iloc[-5:] = df.iloc[-5:] * 2.5 + 0.5
        perturbed[arg] = df
    out_p = spec.compute(**perturbed)
    np.testing.assert_allclose(
        out.iloc[-6].to_numpy(dtype=np.float64),
        out_p.iloc[-6].to_numpy(dtype=np.float64),
        equal_nan=True,
        rtol=1e-10,
        atol=1e-10,
    )
