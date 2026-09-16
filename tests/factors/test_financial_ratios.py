"""Financial-ratio factor numeric contract."""

from __future__ import annotations

import numpy as np
import pandas as pd

from factor_compute import get_factors


def test_financial_ratio_factors_match_hand_computed_values(
    panel: pd.DataFrame,
) -> None:
    close = panel
    numerator = close
    denominator = close + 1.0

    ratios = get_factors(
        ["non_current_asset_ratio", "tobin_q", "cash_earnings_to_price_ratio"],
        panels={
            "fundamental.non_current_assets": numerator,
            "fundamental.total_assets": denominator,
            "valuation.market_cap": numerator * 3.0,
            "fundamental.operating_cash_flow": numerator * 0.5,
        },
    )
    expected_ratio = (numerator / denominator.mask(denominator == 0)).stack(
        future_stack=True
    )
    expected_ratio.index.names = ["date", "symbol"]
    pd.testing.assert_series_equal(
        ratios["non_current_asset_ratio"], expected_ratio, check_names=False
    )
    expected_tobin_q = ((numerator * 3.0) / denominator.mask(denominator == 0)).stack(
        future_stack=True
    )
    expected_tobin_q.index.names = ["date", "symbol"]
    pd.testing.assert_series_equal(
        ratios["tobin_q"], expected_tobin_q, check_names=False
    )

    # cape_ratio: market_cap / mean of net_profit_ttm sampled every 252 trading
    # days for 10 years, ignoring missing points -- with a constant net_profit_ttm
    # panel every sampled point is identical, so the average degenerates to the
    # panel itself and cape_ratio reduces to a plain market_cap/net_profit_ttm ratio.
    dates = pd.date_range("2015-01-05", periods=2400, freq="B")
    constant_profit = pd.DataFrame({"AAA": 5.0, "BBB": 5.0}, index=dates)
    market_cap = pd.DataFrame({"AAA": 50.0, "BBB": 100.0}, index=dates)
    cape = get_factors(
        ["cape_ratio"],
        panels={
            "fundamental.net_profit_ttm": constant_profit,
            "valuation.market_cap": market_cap,
        },
    )
    tail = cape["cape_ratio"].dropna()
    assert not tail.empty
    assert (tail.xs("AAA", level="symbol") == 10.0).all()
    assert (tail.xs("BBB", level="symbol") == 20.0).all()


def test_year_over_year_financial_factors_use_quarterly_cadence() -> None:
    quarterly_dates = pd.date_range("2020-03-31", periods=12, freq="QE")
    values = pd.DataFrame(
        {"AAA": [100 * (1.1**i) for i in range(12)]}, index=quarterly_dates
    )
    # Requested via the legacy alias "sales_growth"; the canonical spec is
    # "revenue_growth" (see legacy_financial_ratios.py for why), so the
    # output column is keyed by the canonical name, not the alias.
    result = get_factors(
        ["sales_growth"],
        panels={"fundamental.revenue_quarterly": values},
    )
    series = result["revenue_growth"].xs("AAA", level="symbol")
    # 4 quarters = 1 year later, growth should be exactly the compounded 10%^4 ratio - 1
    valid = series.dropna()
    assert not valid.empty
    np.testing.assert_allclose(valid.iloc[0], 1.1**4 - 1, rtol=1e-9)
