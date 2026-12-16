"""Smoke checks that valuation/financial/provider field families compute."""

from __future__ import annotations

import pandas as pd

from factor_compute import get_factors


def test_get_factors_computes_valuation_pe_pb(panel: pd.DataFrame) -> None:
    valuation = panel * 2.0
    result = get_factors(
        ["PE", "PB"],
        panels={
            "valuation.pe_ratio": valuation,
            "valuation.pb_ratio": valuation + 1.0,
        },
    )
    assert result["pe_ratio"].notna().any()
    assert result["pb_ratio"].notna().any()


def test_get_factors_computes_derived_valuation_fields(panel: pd.DataFrame) -> None:
    valuation = panel * 2.0
    derived = get_factors(
        ["capitalization", "natural_log_of_market_cap"],
        panels={"valuation.market_cap": valuation, "daily.close": panel},
    )
    assert derived["capitalization"].notna().any()
    assert derived["natural_log_of_market_cap"].notna().any()


def test_get_factors_computes_financial_direct_fields(panel: pd.DataFrame) -> None:
    valuation = panel * 2.0
    financial = get_factors(
        ["EPS", "eps_ttm", "金融资产"],
        panels={
            "fundamental.eps": valuation,
            "fundamental.eps_ttm": valuation + 1.0,
            "fundamental.financial_assets": valuation + 2.0,
        },
    )
    assert financial["eps"].notna().any()
    assert financial["eps_ttm"].notna().any()
    assert financial["financial_assets"].notna().any()


def test_get_factors_computes_provider_passthrough(panel: pd.DataFrame) -> None:
    valuation = panel * 2.0
    from factor_compute import CATALOG
    provider_name = next(s.name for s in CATALOG.values() if s.category == "provider")
    provider_result = get_factors([provider_name], panels={f"provider.{provider_name}": valuation})
    assert provider_result[provider_name].notna().any()
