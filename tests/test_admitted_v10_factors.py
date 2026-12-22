"""Unit, causality, and edge-case tests for admitted_v10 microstructure & 12Y PIT factors."""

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
    "ind_neutral_low_vol_60d",
    "ind_neutral_rev3m_low_vol_60d",
    "ind_neutral_ov_minus_id_20d",
    "ind_neutral_gross_margin_chg_60d",
    "ind_neutral_net_profit_yoy",
    "ind_neutral_div_yield_ttm",
    "ind_neutral_ocf_to_ni",
    "ind_neutral_neg_sloan_accruals",
    "ind_neutral_ocf_to_assets",
    "gdhs_low_vol_20d",
    "ind_neutral_ocf_minus_capex_yield",
    "small_repurchase_val_rev_120d",
    "small_earnings_catalyst_val_rev",
]


def _make_inputs(n_days: int = 100, n_stocks: int = 16, seed: int = 123) -> dict[str, pd.DataFrame]:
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
    industries = [f"IND_{i % 4}" for i in range(n_stocks)]
    sw_l1 = pd.DataFrame(
        np.tile(np.array(industries, dtype=object), (n_days, 1)),
        index=dates,
        columns=cols,
    )
    return {
        "daily.open": open_,
        "daily.high": high,
        "daily.low": low,
        "daily.close": close,
        "daily.pre_close": pre_close,
        "daily.volume": volume,
        "daily.amount": amount,
        "industry.sw_l1": sw_l1,
        "fundamental.operating_revenue": pd.DataFrame(rng.uniform(1e8, 5e9, size=(n_days, n_stocks)), index=dates, columns=cols),
        "fundamental.operating_cost": pd.DataFrame(rng.uniform(5e7, 3e9, size=(n_days, n_stocks)), index=dates, columns=cols),
        "fundamental.net_profit_yoy": pd.DataFrame(rng.normal(15.0, 30.0, size=(n_days, n_stocks)), index=dates, columns=cols),
        "valuation.dv_ttm": pd.DataFrame(rng.uniform(0.0, 6.0, size=(n_days, n_stocks)), index=dates, columns=cols),
        "fundamental.operating_cash_flow": pd.DataFrame(rng.normal(2e8, 1.5e8, size=(n_days, n_stocks)), index=dates, columns=cols),
        "fundamental.net_profit": pd.DataFrame(rng.normal(1.5e8, 1.0e8, size=(n_days, n_stocks)), index=dates, columns=cols),
        "fundamental.total_assets": pd.DataFrame(rng.uniform(5e8, 2e10, size=(n_days, n_stocks)), index=dates, columns=cols),
        "pit.capex": pd.DataFrame(rng.uniform(1e7, 5e8, size=(n_days, n_stocks)), index=dates, columns=cols),
        "valuation.market_cap": pd.DataFrame(rng.uniform(2e9, 1e11, size=(n_days, n_stocks)), index=dates, columns=cols),
        "shareholder.num_shareholders_change_pct": pd.DataFrame(rng.normal(0.0, 12.0, size=(n_days, n_stocks)), index=dates, columns=cols),
        "event.repurchase_amount": pd.DataFrame(rng.uniform(1e6, 5e7, size=(n_days, n_stocks)), index=dates, columns=cols),
        "valuation.ps_ratio": pd.DataFrame(rng.uniform(0.5, 12.0, size=(n_days, n_stocks)), index=dates, columns=cols),
        "valuation.pe_ttm": pd.DataFrame(rng.uniform(8.0, 120.0, size=(n_days, n_stocks)), index=dates, columns=cols),
    }


@pytest.mark.parametrize("name", ADMITTED_V10_NAMES)
def test_registered_and_non_empty(name: str) -> None:
    spec = CATALOG.get(name)
    assert spec.name == name
    inputs = _make_inputs(n_days=140)
    kwargs = {arg: inputs[key] for arg, key in spec.inputs.items()}
    out = spec.compute(**kwargs)
    assert isinstance(out, pd.DataFrame)
    assert out.shape == inputs["daily.close"].shape
    warmup = min(max(25, spec.lookback + 2), len(out) - 5)
    assert np.isfinite(out.iloc[warmup:].to_numpy()).mean() > 0.90


@pytest.mark.parametrize("name", ADMITTED_V10_NAMES)
def test_strict_pit_truncation_causality(name: str) -> None:
    """Truncating future rows after t must produce bit-identical values at <= t."""
    spec = CATALOG.get(name)
    inputs = _make_inputs(n_days=140)
    full = spec.compute(**{arg: inputs[key] for arg, key in spec.inputs.items()})

    cutoff = 125
    trunc = spec.compute(**{arg: inputs[key].iloc[:cutoff] for arg, key in spec.inputs.items()})
    pd.testing.assert_frame_equal(full.iloc[:cutoff], trunc, check_exact=False, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("name", ADMITTED_V10_NAMES)
def test_hardening_against_zero_negative_and_inf(name: str) -> None:
    spec = CATALOG.get(name)
    inputs = _make_inputs(n_days=90, n_stocks=8)
    for k in inputs:
        inputs[k] = inputs[k].copy()
    inputs["daily.close"].iloc[10, 0] = 0.0
    inputs["daily.open"].iloc[12, 1] = -5.0
    inputs["daily.high"].iloc[15, 2] = inputs["daily.low"].iloc[15, 2]  # zero range
    inputs["daily.volume"].iloc[18, 3] = np.inf
    inputs["daily.amount"].iloc[20, 4] = 0.0
    inputs["industry.sw_l1"].iloc[70, 0] = None
    inputs["industry.sw_l1"].iloc[70, 1] = np.nan
    inputs["fundamental.operating_revenue"].iloc[10, 0] = 0.0
    inputs["fundamental.operating_revenue"].iloc[12, 1] = -100.0
    inputs["fundamental.net_profit_yoy"].iloc[15, 2] = np.inf
    inputs["valuation.dv_ttm"].iloc[20, 3] = -2.0
    inputs["fundamental.total_assets"].iloc[10, 0] = 0.0
    inputs["fundamental.total_assets"].iloc[12, 1] = -1e7
    inputs["fundamental.net_profit"].iloc[14, 2] = 0.0
    inputs["fundamental.operating_cash_flow"].iloc[16, 3] = np.inf
    inputs["pit.capex"].iloc[18, 4] = -5e7
    inputs["valuation.market_cap"].iloc[20, 5] = 0.0
    inputs["shareholder.num_shareholders_change_pct"].iloc[22, 6] = np.inf
    inputs["event.repurchase_amount"].iloc[10, 0] = -1e6
    inputs["valuation.ps_ratio"].iloc[12, 1] = 0.0
    inputs["valuation.pe_ttm"].iloc[14, 2] = -5.0

    out = spec.compute(**{arg: inputs[key] for arg, key in spec.inputs.items()})
    arr = out.to_numpy(dtype=np.float64)
    assert not np.isinf(arr).any(), f"{name} produced non-finite +/-inf values"


def test_ind_neutral_low_vol_60d_zero_industry_mean() -> None:
    """Within each industry group, ind_neutral_low_vol_60d must average to ~0."""
    spec = CATALOG.get("ind_neutral_low_vol_60d")
    inputs = _make_inputs(n_days=80, n_stocks=16)
    out = spec.compute(**{arg: inputs[key] for arg, key in spec.inputs.items()})
    last_row = out.iloc[-1]
    ind_row = inputs["industry.sw_l1"].iloc[-1]
    for grp, grp_vals in last_row.groupby(ind_row):
        assert abs(float(grp_vals.mean())) < 1e-12, f"Industry {grp} mean not zero"
