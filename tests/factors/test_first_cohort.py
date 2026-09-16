"""Numeric contract for the first migrated cohort: every value must match
calling the underlying quant-core function directly.
"""

from __future__ import annotations

import pandas as pd
import quant_core.factors as qf
import quant_core.indicators as qi

from factor_compute import get_factors


def test_first_cohort_matches_quant_core(panel: pd.DataFrame) -> None:
    close = panel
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
