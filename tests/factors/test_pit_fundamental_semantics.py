"""Exact accounting-semantics and PIT causality tests for pit_fundamental_batch2 fixes."""

from __future__ import annotations

import numpy as np
import pandas as pd

from factor_compute import get_factors
from factor_compute.factors.pit_fundamental_batch2 import (
    _PIT_FUNDAMENTAL_BATCH2_FACTORS,
)
from factor_compute.qdata_provider import _FUNDAMENTAL_FIELDS

_FIXED_NAMES = (
    "debt_asset_ratio",
    "debt_to_asset_ratio",
    "debt_to_equity_ratio",
    "debt_to_tangible_equity_ratio",
    "equity_ratio",
    "leverage_quality",
    "financial_liability_ratio",
    "fix_ratio",
    "adm_exp_ratio",
    "admin_expense_rate",
    "degm_ttm",
)


def _df(data: dict[str, list[float]], dates: pd.DatetimeIndex) -> pd.DataFrame:
    return pd.DataFrame(data, index=dates, dtype=float)


def _build_panels() -> tuple[pd.DatetimeIndex, dict[str, pd.DataFrame]]:
    dates = pd.bdate_range("2024-01-02", periods=3)
    panels = {
        "fundamental.total_assets": _df({"A": [1000.0, 1000.0, 1000.0], "B": [500.0, 500.0, 500.0]}, dates),
        "fundamental.total_liabilities": _df({"A": [600.0, 550.0, 400.0], "B": [100.0, 300.0, 200.0]}, dates),
        "fundamental.total_equity": _df({"A": [400.0, 450.0, 600.0], "B": [400.0, 200.0, 300.0]}, dates),
        "fundamental.goodwill": _df({"A": [50.0, 0.0, np.nan], "B": [40.0, 20.0, 0.0]}, dates),
        "fundamental.intangible_assets": _df({"A": [50.0, np.nan, np.nan], "B": [60.0, 30.0, 0.0]}, dates),
        "fundamental.accounts_payable": _df({"A": [150.0, np.nan, 500.0], "B": [25.0, 50.0, 0.0]}, dates),
        "fundamental.fixed_assets": _df({"A": [250.0, 300.0, 350.0], "B": [100.0, 150.0, 200.0]}, dates),
        "fundamental.admin_expense": _df({"A": [30.0, 40.0, 50.0], "B": [15.0, 20.0, 25.0]}, dates),
        "fundamental.revenue": _df({"A": [500.0, 500.0, 1000.0], "B": [200.0, 400.0, 500.0]}, dates),
        # Distractor/proxy fields deliberately inconsistent with true balance-sheet items
        "valuation.market_cap": _df({"A": [9999.0, 9999.0, 9999.0], "B": [10.0, 10.0, 10.0]}, dates),
        "valuation.pb_ratio": _df({"A": [10.0, 10.0, 10.0], "B": [0.1, 0.1, 0.1]}, dates),
        "fundamental.inventory": _df({"A": [10.0, 10.0, 10.0], "B": [5.0, 5.0, 5.0]}, dates),
        "fundamental.accounts_receivable": _df({"A": [20.0, 20.0, 20.0], "B": [10.0, 10.0, 10.0]}, dates),
        "fundamental.operating_cost": _df({"A": [300.0, 300.0, 600.0], "B": [100.0, 200.0, 250.0]}, dates),
        "fundamental.operating_profit": _df({"A": [50.0, 50.0, 100.0], "B": [20.0, 40.0, 50.0]}, dates),
    }
    return dates, panels


def test_fixed_specs_use_supported_qdata_references() -> None:
    specs = {spec.name: spec for spec in _PIT_FUNDAMENTAL_BATCH2_FACTORS}
    for name in _FIXED_NAMES:
        assert name in specs, f"Missing registered factor: {name}"
        spec = specs[name]
        for ref in spec.inputs.values():
            assert ref in _FUNDAMENTAL_FIELDS, f"{name} uses unsupported ref: {ref}"

    assert specs["degm_ttm"].lookback == 252
    assert "fundamental.goodwill" in specs["debt_to_tangible_equity_ratio"].inputs.values()
    assert "fundamental.intangible_assets" in specs["debt_to_tangible_equity_ratio"].inputs.values()
    assert "fundamental.fixed_assets" in specs["fix_ratio"].inputs.values()
    assert "fundamental.admin_expense" in specs["adm_exp_ratio"].inputs.values()
    assert "fundamental.admin_expense" in specs["admin_expense_rate"].inputs.values()


def test_balance_sheet_leverage_ratios_exact_values() -> None:
    dates, panels = _build_panels()
    result = get_factors(
        [
            "debt_asset_ratio",
            "debt_to_asset_ratio",
            "debt_to_equity_ratio",
            "debt_to_tangible_equity_ratio",
            "equity_ratio",
            "leverage_quality",
            "financial_liability_ratio",
        ],
        panels=panels,
    )

    def _get(name: str) -> pd.DataFrame:
        return result[name].unstack("symbol").reindex(index=dates, columns=["A", "B"])

    expected_da = _df({"A": [0.60, 0.55, 0.40], "B": [0.20, 0.60, 0.40]}, dates)
    expected_de = _df({"A": [1.50, 550.0 / 450.0, 400.0 / 600.0], "B": [0.25, 1.50, 200.0 / 300.0]}, dates)
    # A: t0 eq=400-50-50=300 -> 600/300=2.0; t1 eq=450-0-0=450 -> 550/450; t2 eq=600-0-0=600 -> 400/600
    # B: t0 eq=400-40-60=300 -> 100/300; t1 eq=200-20-30=150 -> 300/150=2.0; t2 eq=300-0-0=300 -> 200/300
    expected_dte = _df(
        {"A": [2.0, 550.0 / 450.0, 400.0 / 600.0], "B": [100.0 / 300.0, 2.0, 200.0 / 300.0]},
        dates,
    )
    expected_eq = _df({"A": [0.40, 0.45, 0.60], "B": [0.80, 0.40, 0.60]}, dates)
    # financial_liability_ratio = max(liab - ap.fillna(0), 0) / total_assets
    # A: t0 (600-150)/1000=0.45; t1 (550-0)/1000=0.55; t2 max(400-500,0)/1000=0.0
    # B: t0 (100-25)/500=0.15; t1 (300-50)/500=0.50; t2 (200-0)/500=0.40
    expected_flr = _df({"A": [0.45, 0.55, 0.0], "B": [0.15, 0.50, 0.40]}, dates)

    pd.testing.assert_frame_equal(_get("debt_asset_ratio"), expected_da, check_names=False)
    pd.testing.assert_frame_equal(_get("debt_to_asset_ratio"), expected_da, check_names=False)
    pd.testing.assert_frame_equal(_get("debt_to_equity_ratio"), expected_de, check_names=False)
    pd.testing.assert_frame_equal(_get("debt_to_tangible_equity_ratio"), expected_dte, check_names=False)
    pd.testing.assert_frame_equal(_get("equity_ratio"), expected_eq, check_names=False)
    pd.testing.assert_frame_equal(_get("leverage_quality"), -expected_da, check_names=False)
    pd.testing.assert_frame_equal(_get("financial_liability_ratio"), expected_flr, check_names=False)

    # Distinct from debt_to_equity_ratio when goodwill or intangibles > 0
    assert not np.isclose(_get("debt_to_tangible_equity_ratio").iloc[0, 0], _get("debt_to_equity_ratio").iloc[0, 0])
    assert not np.isclose(_get("debt_to_tangible_equity_ratio").iloc[0, 1], _get("debt_to_equity_ratio").iloc[0, 1])
    # Identical when goodwill and intangibles are zero or NaN
    assert np.isclose(_get("debt_to_tangible_equity_ratio").iloc[2, 0], _get("debt_to_equity_ratio").iloc[2, 0])
    assert np.isclose(_get("debt_to_tangible_equity_ratio").iloc[2, 1], _get("debt_to_equity_ratio").iloc[2, 1])


def test_fixed_asset_and_admin_expense_ratios_exact_values() -> None:
    dates, panels = _build_panels()
    result = get_factors(["fix_ratio", "adm_exp_ratio", "admin_expense_rate"], panels=panels)

    def _get(name: str) -> pd.DataFrame:
        return result[name].unstack("symbol").reindex(index=dates, columns=["A", "B"])

    expected_fix = _df({"A": [0.25, 0.30, 0.35], "B": [0.20, 0.30, 0.40]}, dates)
    expected_adm = _df({"A": [0.06, 0.08, 0.05], "B": [0.075, 0.05, 0.05]}, dates)

    pd.testing.assert_frame_equal(_get("fix_ratio"), expected_fix, check_names=False)
    pd.testing.assert_frame_equal(_get("adm_exp_ratio"), expected_adm, check_names=False)
    pd.testing.assert_frame_equal(_get("admin_expense_rate"), expected_adm, check_names=False)


def test_degm_ttm_gross_margin_yoy_and_pit_causality() -> None:
    n = 260
    dates = pd.bdate_range("2024-01-02", periods=n)
    rev_a = np.full(n, 100.0)
    cost_a = np.full(n, 60.0)  # gm_prev = 0.40
    cost_a[252:] = 50.0  # gm_curr = 0.50 -> (0.50 - 0.40) / 0.40 = +0.25

    rev_b = np.full(n, 100.0)
    cost_b = np.full(n, 120.0)  # gm_prev = -0.20
    cost_b[252:] = 110.0  # gm_curr = -0.10 -> (-0.10 - (-0.20)) / abs(-0.20) = +0.50

    op_profit_a = np.linspace(10.0, 90.0, n)
    op_profit_b = np.linspace(-50.0, 50.0, n)

    panels = {
        "fundamental.revenue": pd.DataFrame({"A": rev_a, "B": rev_b}, index=dates),
        "fundamental.operating_cost": pd.DataFrame({"A": cost_a, "B": cost_b}, index=dates),
        "fundamental.operating_profit": pd.DataFrame({"A": op_profit_a, "B": op_profit_b}, index=dates),
    }
    res = get_factors(["degm_ttm"], panels=panels)["degm_ttm"].unstack("symbol").reindex(index=dates, columns=["A", "B"])

    assert res.iloc[:252].isna().all().all()
    assert np.isclose(res.loc[dates[252], "A"], 0.25)
    assert np.isclose(res.loc[dates[252], "B"], 0.50)

    # Invariant to operating_profit / opex changes
    panels_opex = dict(panels)
    panels_opex["fundamental.operating_profit"] = panels["fundamental.operating_profit"] * 0.1 - 999.0
    res_opex = get_factors(["degm_ttm"], panels=panels_opex)["degm_ttm"].unstack("symbol").reindex(index=dates, columns=["A", "B"])
    pd.testing.assert_frame_equal(res, res_opex)

    # Strict PIT causality: mutating rows after cutoff t must not affect values at <= t
    cutoff = 255
    panels_mut = {k: v.copy() for k, v in panels.items()}
    panels_mut["fundamental.revenue"].iloc[cutoff + 1 :] = 9999.0
    panels_mut["fundamental.operating_cost"].iloc[cutoff + 1 :] = 1.0
    res_mut = get_factors(["degm_ttm"], panels=panels_mut)["degm_ttm"].unstack("symbol").reindex(index=dates, columns=["A", "B"])
    pd.testing.assert_frame_equal(res.iloc[: cutoff + 1], res_mut.iloc[: cutoff + 1])
