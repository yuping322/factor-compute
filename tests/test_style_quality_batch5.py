"""Batch-5 style_quality_* migration: hand-computed regression fixtures.

Formulas are pinned against the exact ``analysis_v2/factors/style_quality.py``
transcription in ``legacy_style_quality.py`` (see that module's docstring for
the source line references and cadence conventions). This does not cover
every migrated name -- see that module docstring for the list -- but covers
each distinct *shape* of formula at least once: an instant same-day ratio, a
three-field sum ratio, a TTM/TTM ratio, a fallback-on-missing ratio, a
quarterly-cadence four-period-lag ratio, and both NaN-handling idioms used
by the binary Piotroski/Beneish sub-factors.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from factor_compute import get_factors


def _daily_panel(values: dict[str, list[float]], periods: int = 6) -> dict[str, pd.DataFrame]:
    dates = pd.date_range("2024-01-01", periods=periods, freq="D")
    return {name: pd.DataFrame({"AAA": vals, "BBB": [v + 1.0 for v in vals]}, index=dates) for name, vals in values.items()}


def _quarterly_panel(values: list[float]) -> pd.DataFrame:
    dates = pd.date_range("2020-03-31", periods=len(values), freq="QE")
    return pd.DataFrame({"AAA": values}, index=dates)


def test_instant_ratio_factors_match_hand_computed_values() -> None:
    panels = _daily_panel(
        {
            "fundamental.current_assets": [200.0] * 6,
            "fundamental.current_liabilities": [100.0] * 6,
            "fundamental.total_liabilities": [300.0] * 6,
            "fundamental.total_assets": [1000.0] * 6,
            "fundamental.total_equity": [700.0] * 6,
        }
    )
    result = get_factors(
        ["current_ratio", "debt_to_asset_ratio", "leverage_quality"],
        panels=panels,
    )
    aaa = result.xs("AAA", level="symbol")
    assert (aaa["current_ratio"] == 2.0).all()
    assert (aaa["debt_to_asset_ratio"] == 0.3).all()
    np.testing.assert_allclose(aaa["leverage_quality"], 1000.0 / 700.0)


def test_fixed_asset_ratio_sums_three_fields() -> None:
    panels = _daily_panel(
        {
            "fundamental.total_assets": [1000.0] * 6,
            "fundamental.fixed_assets": [300.0] * 6,
            "fundamental.engineering_materials": [50.0] * 6,
            "fundamental.construction_in_progress": [50.0] * 6,
        }
    )
    result = get_factors(["fixed_asset_ratio"], panels=panels)
    aaa = result.xs("AAA", level="symbol")
    np.testing.assert_allclose(aaa["fixed_asset_ratio"], (300.0 + 50.0 + 50.0) / 1000.0)


def test_long_term_debt_ratio_uses_fallback_when_long_term_debt_missing() -> None:
    dates = pd.date_range("2024-01-01", periods=4, freq="D")
    long_term_debt = pd.DataFrame({"AAA": [np.nan, np.nan, 40.0, np.nan]}, index=dates)
    total_liab = pd.DataFrame({"AAA": [300.0, 300.0, 300.0, 300.0]}, index=dates)
    current_liab = pd.DataFrame({"AAA": [100.0, 100.0, 100.0, 100.0]}, index=dates)
    total_assets = pd.DataFrame({"AAA": [1000.0, 1000.0, 1000.0, 1000.0]}, index=dates)
    result = get_factors(
        ["long_term_debt_ratio"],
        panels={
            "fundamental.long_term_debt": long_term_debt,
            "fundamental.total_liabilities": total_liab,
            "fundamental.current_liabilities": current_liab,
            "fundamental.total_assets": total_assets,
        },
    )
    series = result["long_term_debt_ratio"].xs("AAA", level="symbol")
    # Row with a real long_term_debt value (40.0) uses it directly.
    np.testing.assert_allclose(series.iloc[2], 40.0 / 1000.0)
    # Rows with missing long_term_debt fall back to TotalLiabilities - CurrentLiabilities.
    np.testing.assert_allclose(series.iloc[0], (300.0 - 100.0) / 1000.0)
    np.testing.assert_allclose(series.iloc[3], (300.0 - 100.0) / 1000.0)
    # The legacy runtime's own alias table resolves "long_term_debt_to_asset_ratio"
    # to this same spec (see legacy_style_quality.py's module docstring), so
    # requesting it by that alias returns a column keyed by the canonical name.
    aliased = get_factors(
        ["long_term_debt_to_asset_ratio"],
        panels={
            "fundamental.long_term_debt": long_term_debt,
            "fundamental.total_liabilities": total_liab,
            "fundamental.current_liabilities": current_liab,
            "fundamental.total_assets": total_assets,
        },
    )
    assert list(aliased.columns) == ["long_term_debt_ratio"]


def test_ttm_over_ttm_ratio_factors() -> None:
    panels = _daily_panel(
        {
            "fundamental.net_profit_ttm": [50.0] * 6,
            "fundamental.operating_revenue_ttm": [500.0] * 6,
            "fundamental.operating_cost_ttm": [300.0] * 6,
            "fundamental.total_assets": [1000.0] * 6,
        }
    )
    result = get_factors(
        ["net_profit_ratio", "gross_income_ratio_ttm", "gross_profitability"],
        panels=panels,
    )
    aaa = result.xs("AAA", level="symbol")
    np.testing.assert_allclose(aaa["net_profit_ratio"], 50.0 / 500.0)
    np.testing.assert_allclose(aaa["gross_income_ratio_ttm"], (500.0 - 300.0) / 500.0)
    np.testing.assert_allclose(aaa["gross_profitability"], (500.0 - 300.0) / 1000.0)


def test_beneish_binary_subfactors_use_source_nan_idioms() -> None:
    dates = pd.date_range("2024-01-01", periods=3, freq="D")
    net_profit_ttm = pd.DataFrame({"AAA": [10.0, 5.0, np.nan]}, index=dates)
    cfo_ttm = pd.DataFrame({"AAA": [5.0, 10.0, 3.0]}, index=dates)
    total_assets = pd.DataFrame({"AAA": [100.0, 100.0, 100.0]}, index=dates)
    pb_ratio = pd.DataFrame({"AAA": [0.5, 1.5, np.nan]}, index=dates)
    result = get_factors(
        ["ACCRUAL", "ROA2", "PBRATIO", "TATA"],
        panels={
            "fundamental.net_profit_ttm": net_profit_ttm,
            "fundamental.net_operate_cash_flow_ttm": cfo_ttm,
            "fundamental.total_assets": total_assets,
            "valuation.pb_ratio": pb_ratio,
        },
    )
    accrual = result["ACCRUAL"].xs("AAA", level="symbol")
    roa2 = result["ROA2"].xs("AAA", level="symbol")
    pbratio = result["PBRATIO"].xs("AAA", level="symbol")
    tata = result["TATA"].xs("AAA", level="symbol")

    # ACCRUAL: "zero-init, assign 1 where <=0" idiom -> NaN input yields 0.0, not NaN.
    np.testing.assert_allclose(accrual.to_numpy(), [0.0, 1.0, 0.0])
    # ROA2: "double .where()" idiom -> NaN in the ratio (from NaN total_assets or
    # NaN numerator) surfaces as 1.0. Here CFO/A is always defined (cfo_ttm has no
    # NaN), so this only exercises the ordinary branches: 5/100>0 -> 1, 10/100>0 -> 1.
    np.testing.assert_allclose(roa2.to_numpy(), [1.0, 1.0, 1.0])
    # PBRATIO: same "double .where()" idiom -> NaN input yields 1.0.
    np.testing.assert_allclose(pbratio.to_numpy(), [1.0, 0.0, 1.0])
    # TATA = (NetProfit_TTM - CFO_TTM) / TotalAssets
    np.testing.assert_allclose(tata.to_numpy(), [(10.0 - 5.0) / 100.0, (5.0 - 10.0) / 100.0, np.nan])


def test_quarterly_cadence_beneish_and_fscore_delta_factors() -> None:
    revenue_q = _quarterly_panel([100.0, 110.0, 120.0, 130.0, 150.0, 154.0, 156.0, 143.0])
    cost_q = _quarterly_panel([60.0, 66.0, 72.0, 78.0, 60.0, 66.0, 72.0, 78.0])
    total_liab_q = _quarterly_panel([300.0, 305.0, 310.0, 315.0, 280.0, 285.0, 330.0, 335.0])
    total_assets_q = _quarterly_panel([1000.0] * 8)
    current_assets_q = _quarterly_panel([200.0, 205.0, 210.0, 215.0, 260.0, 200.0, 210.0, 215.0])

    result = get_factors(
        ["SGI", "GMI", "LVGI", "DELTA_MARGIN", "DELTA_LEVER"],
        panels={
            "fundamental.revenue_quarterly": revenue_q,
            "fundamental.operating_cost_quarterly": cost_q,
            "fundamental.total_liabilities_quarterly": total_liab_q,
            "fundamental.total_assets_quarterly": total_assets_q,
            "fundamental.current_assets_quarterly": current_assets_q,
        },
    )
    sgi = result["SGI"].xs("AAA", level="symbol")
    gmi = result["GMI"].xs("AAA", level="symbol")
    lvgi = result["LVGI"].xs("AAA", level="symbol")
    delta_margin = result["DELTA_MARGIN"].xs("AAA", level="symbol")
    delta_lever = result["DELTA_LEVER"].xs("AAA", level="symbol")

    # SGI at index 4 (row 5, first with a 4-periods-ago value) = revenue[4]/revenue[0].
    np.testing.assert_allclose(sgi.iloc[4], 150.0 / 100.0)
    np.testing.assert_allclose(sgi.iloc[7], 143.0 / 130.0)

    gm = (revenue_q["AAA"] - cost_q["AAA"]) / revenue_q["AAA"]
    np.testing.assert_allclose(gmi.iloc[4], gm.iloc[0] / gm.iloc[4])

    dar = total_liab_q["AAA"] / total_assets_q["AAA"]
    np.testing.assert_allclose(lvgi.iloc[4], dar.iloc[4] / dar.iloc[0])

    # DELTA_MARGIN: "double .where()" idiom (1 unless margin definitely fell).
    gm_diff = gm - gm.shift(4)
    np.testing.assert_allclose(delta_margin.iloc[4], 1.0 if gm_diff.iloc[4] > 0 else 0.0)
    np.testing.assert_allclose(delta_margin.iloc[7], 1.0 if gm_diff.iloc[7] > 0 else 0.0)

    # DELTA_LEVER: "zero-init" idiom -- 1 only if leverage *dropped*.
    dar_diff = dar - dar.shift(4)
    np.testing.assert_allclose(delta_lever.iloc[4], 1.0 if dar_diff.iloc[4] < 0 else 0.0)
    np.testing.assert_allclose(delta_lever.iloc[6], 1.0 if dar_diff.iloc[6] < 0 else 0.0)
