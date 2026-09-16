from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import quant_core.factors as qf
import quant_core.indicators as qi

from factor_compute import (
    CATALOG,
    FactorCatalog,
    FactorRunner,
    bind_legacy_factors,
    get_factors,
    list_factors,
    load_legacy_manifest,
    migration_report,
    migration_status,
    parameterized_spec,
    validate_point_in_time,
)
from factor_compute.family import family_specs
from factor_compute.manifest import legacy_alias_targets
from factor_compute.migration import LegacyBatchAdapter


def _panel() -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=40, freq="D")
    return pd.DataFrame(
        {
            "AAA": np.linspace(10.0, 20.0, len(dates)),
            "BBB": np.linspace(20.0, 10.0, len(dates)),
        },
        index=dates,
    )


def test_first_cohort_matches_quant_core() -> None:
    close = _panel()
    returns = close.pct_change()
    result = get_factors(
        [
            "MA5",
            "ema_12",
            "RSI14",
            "momentum_20",
            "reversal_20",
            "realized_volatility_20",
        ],
        panels={"daily.close": close, "daily.returns": returns},
    )
    single = get_factors("MA5", panels={"daily.close": close})
    assert list(single.columns) == ["ma_5"]
    assert result.index.names == ["date", "symbol"]
    assert list(result.columns) == [
        "ma_5",
        "ema_12",
        "rsi_14",
        "momentum_20",
        "reversal_20",
        "realized_volatility_20",
    ]
    expected = pd.DataFrame(
        {
            "ma_5": qi.ma(close, window=5).stack(future_stack=True),
            "ema_12": qi.ema(close, span=12).stack(future_stack=True),
            "rsi_14": qi.rsi(close, window=14).stack(future_stack=True),
            "momentum_20": qf.momentum(close, window=20).stack(future_stack=True),
            "reversal_20": qf.reversal(close, window=20).stack(future_stack=True),
            "realized_volatility_20": qf.realized_volatility(
                returns, window=20, ddof=1, periods_per_year=252.0
            ).stack(future_stack=True),
        }
    )
    expected.index.names = ["date", "symbol"]
    pd.testing.assert_frame_equal(result, expected)

    expression = get_factors(["CLOSE_MA20"], panels={"daily.close": close})
    expected_expression = (close / qi.ma(close, window=20)).stack(future_stack=True)
    expected_expression.index.names = ["date", "symbol"]
    pd.testing.assert_series_equal(
        expression["close_over_ma_20"], expected_expression, check_names=False
    )

    cross = get_factors(["CLOSE_RANK"], panels={"daily.close": close})
    expected_cross = qf.cross_rank(close).stack(future_stack=True)
    expected_cross.index.names = ["date", "symbol"]
    pd.testing.assert_series_equal(
        cross["close_cross_rank"], expected_cross, check_names=False
    )

    technical = get_factors(
        ["MAC5", "BOLL_UP", "BOLL_DOWN", "BOLL_PCT_B", "DTH_60"],
        panels={"daily.close": close},
    )
    upper, _, lower = qi.boll(close, window=20, num_std=2.0)
    expected_technical = {
        "MAC5": (qi.ma(close, window=5) / close).stack(future_stack=True),
        "boll_up": upper.stack(future_stack=True),
        "boll_down": lower.stack(future_stack=True),
        "boll_pct_b": ((close - lower) / (upper - lower)).stack(future_stack=True),
        "distance_to_high_60": qi.distance_to_high(close, window=60).stack(
            future_stack=True
        ),
    }
    for name, expected_value in expected_technical.items():
        expected_value.index.names = ["date", "symbol"]
        pd.testing.assert_series_equal(
            technical[name], expected_value, check_names=False
        )

    volume = close * 100
    volume_result = get_factors(
        ["VOL5", "VEMA5", "VSTD10", "VROC6", "VOSC"], panels={"daily.volume": volume}
    )
    for name, expected_value in {
        "vol_5": qi.ma(volume, window=5).stack(future_stack=True),
        "vema_5": qi.ema(volume, span=5).stack(future_stack=True),
        "a_vstd_10": qi.ts_std(volume, window=10).stack(future_stack=True),
        "a_vroc_6": (
            (volume - qi.ref(volume, periods=5)) / qi.ref(volume, periods=5) * 100
        ).stack(future_stack=True),
        "vosc": (
            (qi.ema(volume, span=12) - qi.ema(volume, span=26))
            / qi.ema(volume, span=26)
            * 100
        ).stack(future_stack=True),
    }.items():
        expected_value.index.names = ["date", "symbol"]
        pd.testing.assert_series_equal(
            volume_result[name], expected_value, check_names=False
        )

    high = close + 1.0
    low = close - 1.0
    open_ = close - 0.25
    candle = get_factors(
        ["BODY_RATIO", "HIGH_LOW_RATIO", "CLOSE_OPEN_RATIO", "CLV"],
        panels={
            "daily.open": open_,
            "daily.high": high,
            "daily.low": low,
            "daily.close": close,
        },
    )
    expected_candle = {
        "body_ratio": qi.body_ratio(open_, high, low, close).stack(future_stack=True),
        "high_low_ratio": qi.high_low_ratio(high, low).stack(future_stack=True),
        "close_open_ratio": qi.close_open_ratio(close, open_).stack(future_stack=True),
        "close_location_value": qi.close_location_value(high, low, close).stack(
            future_stack=True
        ),
    }
    for name, expected_value in expected_candle.items():
        expected_value.index.names = ["date", "symbol"]
        pd.testing.assert_series_equal(candle[name], expected_value, check_names=False)


def test_manifest_and_alias_contract() -> None:
    entries = load_legacy_manifest()
    assert len(entries) > 1300
    for entry in entries:
        if entry.canonical_name is not None:
            assert CATALOG.get(entry.canonical_name)
        for alias in entry.aliases:
            assert CATALOG.get(alias)
    for alias, target in legacy_alias_targets().items():
        resolved = CATALOG.get(alias).name
        # The legacy runtime's resolved alias table wins *except* when the
        # alias string is itself the canonical name of a real (non-provider)
        # spec independently authored in this repository -- direct-name
        # lookup takes precedence there (see catalog.py's tail-loop guard
        # and test_ema_5_is_not_shadowed_by_a_ema_5 for the concrete case:
        # "ema5" -> "a_ema_5" in the snapshot, but "ema_5" is its own spec).
        assert resolved == target or resolved == alias
    assert CATALOG.get("MA5").name == "ma_5"
    assert CATALOG.get("ma5").name == "ma_5"
    assert CATALOG.get("ROC_10").name == "roc_10"
    assert migration_status("MA5") == "migrated"
    assert migration_status("pe_ratio") == "migrated"
    assert migration_status("definitely_not_a_factor") == "pending"
    assert "ma_5" in list_factors()
    assert "pe_ratio" in list_factors()
    report = migration_report()
    assert report["legacy_registration_records"] > 1300
    assert report["active_specs"] >= 45

    panel = _panel()
    validate_point_in_time(panel.loc[:"2024-01-10"], as_of="2024-01-10")
    with pytest.raises(ValueError, match="after as_of"):
        validate_point_in_time(panel, as_of="2024-01-10")

    valuation = panel * 2.0
    valuation_result = get_factors(
        ["PE", "PB"],
        panels={
            "valuation.pe_ratio": valuation,
            "valuation.pb_ratio": valuation + 1.0,
        },
    )
    assert valuation_result["pe_ratio"].notna().any()
    assert valuation_result["pb_ratio"].notna().any()

    derived = get_factors(
        ["capitalization", "natural_log_of_market_cap"],
        panels={"valuation.market_cap": valuation, "daily.close": panel},
    )
    assert derived["capitalization"].notna().any()
    assert derived["natural_log_of_market_cap"].notna().any()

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

    provider_result = get_factors(["altman_z"], panels={"provider.altman_z": valuation})
    assert provider_result["altman_z"].notna().any()


def test_parameterized_family_is_data_not_a_class() -> None:
    spec = parameterized_spec(
        name="ma_7",
        function=qi.ma,
        inputs={"series": "daily.close"},
        params={"window": 7},
        lookback=7,
    )
    result = FactorCatalog((spec,))
    assert result.get("ma_7") is spec

    family = family_specs(
        prefix="roc",
        windows=[3, 6],
        function=qi.roc,
        inputs={"close": "daily.close"},
        alias_template="ROC{window}",
    )
    assert [item.name for item in family] == ["roc_3", "roc_6"]


def test_legacy_batch_adapter_is_panel_bound() -> None:
    class LegacyMean:
        def compute(self, symbol, end_date=None):
            return (
                self.data_source.get_stock_daily(symbol, end_date=end_date)["close"]
                .rolling(2)
                .mean()
            )

    spec = LegacyBatchAdapter(
        LegacyMean(),
        name="legacy_mean_2",
        inputs={"close": "daily.close"},
        lookback=2,
    ).to_spec()
    frame = FactorCatalog((spec,))
    output = FactorRunner(frame).compute(
        ["legacy_mean_2"], panels={"daily.close": _panel()}
    )
    assert output.index.names == ["date", "symbol"]
    assert output["legacy_mean_2"].notna().any()

    bound = bind_legacy_factors(
        CATALOG,
        {
            "pe_ratio": LegacyBatchAdapter(
                LegacyMean(),
                name="pe_ratio",
                inputs={"close": "daily.close"},
                lookback=2,
            )
        },
    )
    assert bound.get("pe_ratio").status == "deprecated"
    bound_output = FactorRunner(bound).compute(
        ["pe_ratio"], panels={"daily.close": _panel()}
    )
    assert bound_output["pe_ratio"].notna().any()
    api_output = get_factors(
        ["pe_ratio"], catalog=bound, panels={"daily.close": _panel()}
    )
    pd.testing.assert_frame_equal(bound_output, api_output)


def test_raw_lag_family_matches_shift_semantics() -> None:
    """raw_<table>_<field>_lag<N> mirrors analysis_v2 batch_compute/raw_formatter.py:
    ``row[f"raw_{prefix}_{field}_lag{lag}"] = data[n - 1 - lag, j]``, i.e. plain
    ``series.shift(lag)`` with lag0 the current bar.
    """

    close = _panel()
    result = get_factors(
        ["raw_daily_close_lag0", "raw_daily_close_lag1", "raw_daily_close_lag5"],
        panels={"daily.close": close},
    )
    for lag, name in [
        (0, "raw_daily_close_lag0"),
        (1, "raw_daily_close_lag1"),
        (5, "raw_daily_close_lag5"),
    ]:
        expected = close.shift(lag).stack(future_stack=True)
        expected.index.names = ["date", "symbol"]
        pd.testing.assert_series_equal(result[name], expected, check_names=False)

    market_cap = close * 3.0
    valuation_result = get_factors(
        ["raw_valuation_market_cap_lag2"], panels={"valuation.market_cap": market_cap}
    )
    expected_valuation = market_cap.shift(2).stack(future_stack=True)
    expected_valuation.index.names = ["date", "symbol"]
    pd.testing.assert_series_equal(
        valuation_result["raw_valuation_market_cap_lag2"],
        expected_valuation,
        check_names=False,
    )

    # turnover_ratio reuses the daily.turnover_rate ref, matching the plain
    # ``turnover_ratio`` factor rather than a separate valuation panel.
    assert CATALOG.get("raw_valuation_turnover_ratio_lag0").inputs == {
        "series": "daily.turnover_rate"
    }

    # Bare OHLCV pass-throughs are now pure identities over daily.* panels,
    # not separate provider.<name> stubs.
    for name in ("close", "open", "high", "low", "volume", "amount"):
        spec = CATALOG.get(name)
        assert spec.category != "provider", f"{name} should be a pure identity spec"
        assert spec.inputs == {"value": f"daily.{name}"}


def test_migration_report_and_provider_breakdown_are_consistent() -> None:
    from factor_compute.migration.report import provider_breakdown

    report = migration_report()
    assert report["pure_specs"] + report["provider_specs"] == report["active_specs"]
    assert report["pure_specs"] >= 1476  # batch 1 (raw lag family) floor

    breakdown = provider_breakdown()
    assert sum(breakdown.values()) == report["provider_specs"]


def test_financial_ratio_factors_match_hand_computed_values() -> None:
    close = _panel()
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


def test_no_active_non_provider_spec_is_shadowed_by_a_legacy_alias() -> None:
    """A FactorSpec registered under canonical name X must remain reachable
    as CATALOG.get(X).name == X. It is possible for a legacy alias in the
    runtime snapshot to target a *different* canonical name (often because
    two source files independently registered the same concept), and the
    catalog assembly's tail loop intentionally lets that alias redirect a
    manifest-derived *placeholder* (a ``provider`` identity stub) at that
    name -- but it must never redirect away from a real, independently
    authored spec's own name (catalog.py's own precedence rule: canonical
    names beat aliases).

    Caught twice: "sales_growth" (a different file's "revenue_growth"
    claims it as an alias) and, once fixed, "ema_5" (a different file's
    "a_ema_5" claims it) -- the second was a pre-existing bug in the
    catalog assembly's alias tail loop itself (it did not check whether the
    alias key it was about to redirect was already a real spec's own name),
    now fixed there rather than patched per-name.
    """

    for spec in CATALOG.values():
        if spec.status != "active" or spec.category == "provider":
            continue
        resolved = CATALOG.get(spec.name)
        assert resolved.name == spec.name, (
            f"{spec.name!r} is shadowed by legacy alias resolution -> "
            f"CATALOG.get({spec.name!r}) returns {resolved.name!r} instead"
        )


def test_ema_5_is_not_shadowed_by_a_ema_5() -> None:
    """Regression test for the exact bug: analysis_v2/factors/technical.py
    registers ``a_ema_5`` with ``ema_5`` as one of its own legacy aliases,
    so the runtime alias snapshot maps ``ema5`` -> ``a_ema_5``. That must
    never redirect a lookup of the *real*, independently authored ``ema_5``
    FactorSpec away from itself.
    """

    assert CATALOG.get("ema_5").name == "ema_5"
    assert CATALOG.get("a_ema_5").name == "a_ema_5"
    close = _panel()
    result = get_factors(["ema_5"], panels={"daily.close": close})
    expected = qi.ema(close, span=5).stack(future_stack=True)
    expected.index.names = ["date", "symbol"]
    pd.testing.assert_series_equal(result["ema_5"], expected, check_names=False)
