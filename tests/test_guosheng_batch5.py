"""Batch-5 guosheng_* migration: hand-computed regression fixtures.

See ``legacy_guosheng.py``'s module docstring for the source line
references, which proxies were left to resolve via the existing alias
machinery, and which were deferred outright.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from factor_compute import CATALOG, get_factors


def _daily_panel(values: dict[str, list[float]]) -> dict[str, pd.DataFrame]:
    dates = pd.date_range("2024-01-01", periods=len(next(iter(values.values()))), freq="D")
    return {name: pd.DataFrame({"AAA": vals}, index=dates) for name, vals in values.items()}


def _quarterly_panel(values: list[float]) -> pd.DataFrame:
    dates = pd.date_range("2020-03-31", periods=len(values), freq="QE")
    return pd.DataFrame({"AAA": values}, index=dates)


def test_fresh_proxy_specs_match_their_verified_targets() -> None:
    panels = _daily_panel(
        {
            "fundamental.current_assets": [200.0, 200.0],
            "fundamental.current_liabilities": [100.0, 100.0],
            "fundamental.total_liabilities": [300.0, 300.0],
            "fundamental.total_assets": [1000.0, 1000.0],
            "fundamental.cash_flow_to_price_ratio": [0.05, 0.06],
            "fundamental.operating_revenue_ttm": [500.0, 520.0],
            "valuation.market_cap": [5000.0, 5200.0],
            "fundamental.adjusted_net_profit": [40.0, 42.0],
            "fundamental.total_shares": [100.0, 100.0],
            "fundamental.revenue": [500.0, 520.0],
            "fundamental.operating_cost": [300.0, 312.0],
        }
    )
    result = get_factors(
        ["current_ratio_gs", "debt_asset_ratio", "cfp", "sp", "eps_adjust", "grossmargin_ratio"],
        panels=panels,
    )
    aaa = result.xs("AAA", level="symbol")
    np.testing.assert_allclose(aaa["current_ratio_gs"], 2.0)
    np.testing.assert_allclose(aaa["debt_asset_ratio"], 0.3)
    np.testing.assert_allclose(aaa["cfp"], [0.05, 0.06])
    np.testing.assert_allclose(aaa["sp"], [500.0 / 5000.0, 520.0 / 5200.0])
    np.testing.assert_allclose(aaa["eps_adjust"], [0.4, 0.42])
    np.testing.assert_allclose(aaa["grossmargin_ratio"], [(500 - 300) / 500 * 100, (520 - 312) / 520 * 100])

    # These proxy formulas were verified against, and match, an
    # already-migrated real spec elsewhere in the catalog.
    assert CATALOG.get("debt_to_asset_ratio").category != "provider"
    assert CATALOG.get("sales_to_price_ratio").category != "provider"


def test_ttm_sum_ratio_factors() -> None:
    panels = _daily_panel(
        {
            "fundamental.net_operate_cash_flow_ttm": [80.0],
            "fundamental.net_profit_ttm": [40.0],
            "fundamental.sale_expense_ttm": [30.0],
            "fundamental.administration_expense_ttm": [20.0],
            "fundamental.financial_expense_ttm": [10.0],
            "fundamental.operating_revenue_ttm": [500.0],
            "fundamental.operating_profit_ttm": [90.0],
            "fundamental.interest_expense_ttm": [5.0],
            "valuation.market_cap": [5000.0],
        }
    )
    result = get_factors(["currency_ratio", "safexp_operrev", "ocfp"], panels=panels)
    aaa = result.xs("AAA", level="symbol")
    np.testing.assert_allclose(aaa["currency_ratio"], 80.0 / 40.0)
    np.testing.assert_allclose(aaa["safexp_operrev"], (30.0 + 20.0 + 10.0) / 500.0)
    np.testing.assert_allclose(aaa["ocfp"], (90.0 + 5.0) / 5000.0)


def test_quarterly_yoy_factors_match_year_over_year() -> None:
    net_profit_q = _quarterly_panel([100 * (1.1**i) for i in range(8)])
    revenue_q = _quarterly_panel([200 * (1.2**i) for i in range(8)])
    total_equity_q = _quarterly_panel([1000.0] * 8)
    op_profit_q = _quarterly_panel([50 * (1.05**i) for i in range(8)])
    interest_exp_q = _quarterly_panel([2.0] * 8)
    total_assets_q = _quarterly_panel([300 * (1.02**i) for i in range(8)])

    result = get_factors(
        ["yoy_np_q", "yoy_orps_q", "yoy_ocfps_q", "yoy_total_assets"],
        panels={
            "fundamental.net_profit_quarterly": net_profit_q,
            "fundamental.revenue_quarterly": revenue_q,
            "fundamental.total_equity_quarterly": total_equity_q,
            "fundamental.operating_profit_quarterly": op_profit_q,
            "fundamental.interest_expense_quarterly": interest_exp_q,
            "fundamental.total_assets_quarterly": total_assets_q,
        },
    )
    yoy_np_q = result["yoy_np_q"].xs("AAA", level="symbol").dropna()
    yoy_orps_q = result["yoy_orps_q"].xs("AAA", level="symbol").dropna()
    yoy_ocfps_q = result["yoy_ocfps_q"].xs("AAA", level="symbol").dropna()
    yoy_total_assets = result["yoy_total_assets"].xs("AAA", level="symbol").dropna()

    # net_profit compounds at 10%/quarter, so 4-quarters-later growth is 1.1**4 - 1.
    np.testing.assert_allclose(yoy_np_q.iloc[0], 1.1**4 - 1, rtol=1e-9)
    # orps = revenue / total_equity; total_equity is constant, so orps YoY growth
    # equals revenue's own compounding: 1.2**4 - 1.
    np.testing.assert_allclose(yoy_orps_q.iloc[0], 1.2**4 - 1, rtol=1e-9)
    # ocfps = (operating_profit + interest_expense) / total_equity; interest_expense
    # is constant so this doesn't reduce to a clean closed form, but it must equal
    # the direct hand-computed ratio-of-ratios.
    ocfps = (op_profit_q["AAA"] + interest_exp_q["AAA"]) / total_equity_q["AAA"]
    expected_ocfps_yoy = (ocfps - ocfps.shift(4)) / ocfps.shift(4).abs()
    np.testing.assert_allclose(yoy_ocfps_q.iloc[0], expected_ocfps_yoy.dropna().iloc[0], rtol=1e-9)
    # total_assets_growth compounds at 2%/quarter.
    np.testing.assert_allclose(yoy_total_assets.iloc[0], 1.02**4 - 1, rtol=1e-9)


def test_dynamically_resolved_proxies_are_not_shadowed() -> None:
    """yoy_np/yoy_or/yoy_op/yoy_total_assets resolve their target
    programmatically in the source (FactorRegistry.get(target_name) inside
    __init__), so the packaged manifest captured no legacy_alias_targets
    entry for them and they were transcribed as fresh duplicate specs
    rather than left to auto-resolve. Guard against ever silently losing
    this: each name must remain reachable under its own name.
    """

    for name in ("yoy_np", "yoy_or", "yoy_op", "yoy_total_assets"):
        spec = CATALOG.get(name)
        assert spec.name == name
        assert spec.category != "provider"


def test_roa_roic_roe_remain_provider_stubs_not_shadowing_anything() -> None:
    """guosheng.py's own ``roa``/``roic``/``roe`` are pure ``_ProxyFactor``
    wrappers around ``roa_ttm``/``roic_ttm``/``roe_ttm``, which this
    repository deliberately excludes (see ``legacy_financial_ratios.py``'s
    module docstring: no established "average balance" convention). This
    batch does not invent a formula for them -- they stay provider stubs.
    Guard against a future change accidentally registering a *different*,
    unverified formula under these names that would silently diverge from
    the (currently provider-owned) ``roa_ttm``/``roic_ttm``/``roe_ttm``
    this repository will eventually ship.
    """

    for name in ("roa", "roic", "roe"):
        assert CATALOG.get(name).category == "provider"


def test_no_active_non_provider_guosheng_or_style_quality_spec_is_shadowed() -> None:
    """Same regression class as
    ``test_no_active_non_provider_spec_is_shadowed_by_a_legacy_alias`` in
    ``tests/test_contract.py``, scoped to this batch's two new modules --
    every real spec they register must remain reachable under its own
    canonical name (``fina_exp_ratio`` and ``long_term_debt_to_asset_ratio``
    were caught by exactly this check during development; see the module
    docstrings for why they were removed/skipped rather than fixed).
    """

    from factor_compute.legacy_guosheng import GUOSHENG_FACTORS
    from factor_compute.legacy_style_quality import STYLE_QUALITY_FACTORS

    for spec in list(STYLE_QUALITY_FACTORS) + list(GUOSHENG_FACTORS):
        resolved = CATALOG.get(spec.name)
        assert resolved.name == spec.name, (
            f"{spec.name!r} is shadowed by legacy alias resolution -> "
            f"CATALOG.get({spec.name!r}) returns {resolved.name!r} instead"
        )
