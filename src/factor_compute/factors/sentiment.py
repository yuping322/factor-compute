"""Factor family: sentiment. Extracted from the former definitions.py."""

from __future__ import annotations

import numpy as np
import quant_core.factors as qf
import quant_core.indicators as qi

from ..authoring.families import parameterized_spec
from ._shared import _simple_returns, _strict_corr


def _gs_amt_1m_3m(volume):
    short = qi.ma(volume, window=20)
    long = qi.ma(volume, window=60)
    return short / long.mask(long == 0)


def _gs_ln_volume_mean_1m(volume):
    mean = qi.ma(volume, window=20)
    return np.log(mean.mask(mean <= 0))


def _gs_return_max_1m(close):
    returns = (
        close / qi.ref(close, periods=1).mask(qi.ref(close, periods=1) == 0) - 1.0
    ).fillna(0.0)
    return qi.highest(returns, window=20)


def _gs_corr_close_turnover(close, turnover):
    return _strict_corr(close, turnover, window=20)


def _gs_ret_std(close, *, window: int = 20):
    return qi.ts_std(_simple_returns(close), window=window)


_GUOSHENG_FACTORS = (
    parameterized_spec(
        name="amt_1m_3m",
        function=_gs_amt_1m_3m,
        inputs={"volume": "daily.volume"},
        lookback=60,
        category="guosheng",
        aliases=("amt_1m_3m",),
    ),
    parameterized_spec(
        name="ln_volume_mean_1m",
        function=_gs_ln_volume_mean_1m,
        inputs={"volume": "daily.volume"},
        lookback=20,
        category="guosheng",
        aliases=("ln_volume_mean_1m",),
    ),
    parameterized_spec(
        name="return_max_1m",
        function=_gs_return_max_1m,
        inputs={"close": "daily.close"},
        lookback=20,
        category="guosheng",
        aliases=("return_max_1m",),
    ),
    parameterized_spec(
        name="turnover_mean_1m",
        function=qi.ma,
        inputs={"series": "daily.turnover_rate"},
        params={"window": 20},
        lookback=20,
        category="guosheng",
        aliases=("turnover_mean_1m",),
    ),
    parameterized_spec(
        name="corr_close_turnover",
        function=_gs_corr_close_turnover,
        inputs={"close": "daily.close", "turnover": "daily.turnover_rate"},
        lookback=20,
        category="guosheng",
        aliases=("corr_close_turnover",),
    ),
    parameterized_spec(
        name="gs_ret_std_20",
        function=_gs_ret_std,
        inputs={"close": "daily.close"},
        params={"window": 20},
        lookback=20,
        category="guosheng",
        aliases=("gs_ret_std_20", "GS_RET_STD_20", "ret_std_20"),
    ),
)


def _psy(close):
    up_days = (close > qi.ref(close, periods=1)).astype(float)
    return qi.ts_sum(up_days, window=12) / 12.0 * 100.0


_SENTIMENT_FACTORS = (
    *tuple(
        parameterized_spec(
            name=f"average_turnover_{window}d",
            function=qi.ma,
            inputs={"series": "daily.turnover_rate"},
            params={"window": window},
            lookback=window,
            category="sentiment",
            aliases=(f"AVERAGE_TURNOVER_{window}D", f"avg_turnover_{window}d"),
        )
        for window in (20, 60, 120)
    ),
    parameterized_spec(
        name="turnover_volatility",
        function=qi.ts_std,
        inputs={"series": "daily.turnover_rate"},
        params={"window": 20},
        lookback=20,
        category="sentiment",
        aliases=("TURNOVER_VOLATILITY",),
    ),
    parameterized_spec(
        name="psy",
        function=_psy,
        inputs={"close": "daily.close"},
        lookback=12,
        category="sentiment",
        aliases=("PSY", "psy_indicator"),
    ),
)


def _ar(high, low, open_):
    numerator = qi.ts_sum(high - open_, window=26)
    denominator = qi.ts_sum((open_ - low).clip(lower=0.0001), window=26)
    return qf.value_ratio(numerator, denominator, zero_denominator="nan") * 100.0


def _br(high, low, close):
    previous = qi.ref(close, periods=1)
    numerator = qi.ts_sum((high - previous).clip(lower=0.0), window=26)
    denominator = qi.ts_sum(
        (previous - low).clip(lower=0.0).replace(0, 1e-12), window=26
    )
    return qf.value_ratio(numerator, denominator, zero_denominator="nan") * 100.0


def _arbr(high, low, open_, close):
    return _ar(high, low, open_) - _br(high, low, close)


_ARBR_FACTORS = (
    parameterized_spec(
        name="ar",
        function=_ar,
        inputs={"high": "daily.high", "low": "daily.low", "open_": "daily.open"},
        lookback=26,
        category="sentiment",
        aliases=("AR", "ar_indicator"),
    ),
    parameterized_spec(
        name="br",
        function=_br,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"},
        lookback=26,
        category="sentiment",
        aliases=("BR", "br_indicator"),
    ),
    parameterized_spec(
        name="a_arbr",
        function=_arbr,
        inputs={
            "high": "daily.high",
            "low": "daily.low",
            "open_": "daily.open",
            "close": "daily.close",
        },
        lookback=26,
        category="sentiment",
        aliases=("ARBR",),
    ),
)


def _rolling_mean_min(series, *, window: int, min_periods: int):
    valid = qi.ts_count(series.notna(), window=window, min_periods=min_periods)
    return qi.ts_sum(series, window=window, min_periods=min_periods) / valid


def _defense_vol_abnormality(volume):
    mean = _rolling_mean_min(volume, window=20, min_periods=10)
    std = qi.ts_std(volume, window=20, min_periods=10)
    return (volume - mean) / std.mask(std == 0)


def _defense_vol_deviation(volume):
    mean = _rolling_mean_min(volume, window=20, min_periods=10)
    return (volume - mean) / mean.mask(mean == 0)


def _defense_amount_abnormality(amount):
    mean = _rolling_mean_min(amount, window=20, min_periods=10)
    return amount / mean.mask(mean == 0)


def _defense_amount_trend(amount):
    short = _rolling_mean_min(amount, window=20, min_periods=10)
    long = _rolling_mean_min(amount, window=60, min_periods=20)
    return short / long.mask(long == 0)


def _defense_turnover_change(turnover):
    mean = _rolling_mean_min(turnover, window=20, min_periods=10)
    std = qi.ts_std(turnover, window=20, min_periods=10)
    return (turnover - mean) / std.mask(std == 0)


def _defense_turnover(turnover):
    return turnover


def _defense_turnover_ma(turnover, *, window: int, min_periods: int):
    return _rolling_mean_min(turnover, window=window, min_periods=min_periods)


def _defense_turnover_price_corr(close, turnover):
    prev = qi.ref(close, periods=5)
    ret = close / prev.mask(prev == 0) - 1.0
    lagged = qi.ref(turnover, periods=5)
    result = qi.ts_corr(ret, lagged, window=20)
    result = result.where(np.isfinite(result) & (result.abs() <= 1.0 + 1e-6), np.nan)
    result.iloc[:12] = 0.0
    return result.fillna(0.0)


def _defense_amihud(close, amount):
    prev = qi.ref(close, periods=1)
    returns = (close / prev.mask(prev == 0) - 1.0).abs()
    return returns / amount.mask(amount == 0)


def _defense_amihud_ma(close, amount):
    return _rolling_mean_min(_defense_amihud(close, amount), window=20, min_periods=5)


def _defense_streak(close, *, window: int, up: bool):
    returns = close / qi.ref(close, periods=1) - 1.0
    condition = returns > 0 if up else returns < 0
    result = qi.ts_sum(returns, window=window, min_periods=window)
    all_condition = qi.ts_all(condition, window=window, min_periods=window).eq(1)
    result = result.where(all_condition | result.isna(), other=0.0)
    result.iloc[: window - 1] = np.nan
    return result


_DEFENSE_SENTIMENT_FACTORS = (
    parameterized_spec(
        name="defense_vol_abnormality",
        function=_defense_vol_abnormality,
        inputs={"volume": "daily.volume"},
        lookback=20,
        category="defense_sentiment",
        aliases=("VOL_ABNORMALITY", "sent_vol_abnormality"),
    ),
    parameterized_spec(
        name="defense_vol_deviation",
        function=_defense_vol_deviation,
        inputs={"volume": "daily.volume"},
        lookback=20,
        category="defense_sentiment",
        aliases=("VOL_DEVIATION", "sent_vol_deviation"),
    ),
    parameterized_spec(
        name="defense_amount_abnormality",
        function=_defense_amount_abnormality,
        inputs={"amount": "daily.amount"},
        lookback=20,
        category="defense_sentiment",
        aliases=("AMOUNT_ABNORMALITY", "sent_amount_abnormality"),
    ),
    parameterized_spec(
        name="defense_amount_trend",
        function=_defense_amount_trend,
        inputs={"amount": "daily.amount"},
        lookback=60,
        category="defense_sentiment",
        aliases=("AMOUNT_TREND", "sent_amount_trend"),
    ),
    parameterized_spec(
        name="defense_turnover_change",
        function=_defense_turnover_change,
        inputs={"turnover": "daily.turnover_rate"},
        lookback=20,
        category="defense_sentiment",
        aliases=("TURNOVER_CHANGE", "sent_turnover_change"),
    ),
    parameterized_spec(
        name="defense_turnover",
        function=_defense_turnover,
        inputs={"turnover": "daily.turnover_rate"},
        category="defense_liquidity",
    ),
    parameterized_spec(
        name="defense_turnover_ma5",
        function=_defense_turnover_ma,
        inputs={"turnover": "daily.turnover_rate"},
        params={"window": 5, "min_periods": 2},
        lookback=5,
        category="defense_liquidity",
        aliases=("TURNOVER_MA5",),
    ),
    parameterized_spec(
        name="defense_turnover_ma20",
        function=_defense_turnover_ma,
        inputs={"turnover": "daily.turnover_rate"},
        params={"window": 20, "min_periods": 5},
        lookback=20,
        category="defense_liquidity",
        aliases=("TURNOVER_MA20",),
    ),
    parameterized_spec(
        name="defense_turnover_price_corr",
        function=_defense_turnover_price_corr,
        inputs={"close": "daily.close", "turnover": "daily.turnover_rate"},
        lookback=25,
        category="defense_liquidity",
        aliases=("TURNOVER_PRICE_CORR",),
    ),
    parameterized_spec(
        name="defense_amihud",
        function=_defense_amihud,
        inputs={"close": "daily.close", "amount": "daily.amount"},
        lookback=1,
        category="defense_liquidity",
        aliases=("AMIHUD",),
    ),
    parameterized_spec(
        name="defense_amihud_ma20",
        function=_defense_amihud_ma,
        inputs={"close": "daily.close", "amount": "daily.amount"},
        lookback=20,
        category="defense_liquidity",
        aliases=("AMIHUD_MA20",),
    ),
    *tuple(
        parameterized_spec(
            name=f"defense_streak_{direction}_{window}",
            function=_defense_streak,
            inputs={"close": "daily.close"},
            params={"window": window, "up": direction == "up"},
            lookback=window,
            category="defense_sentiment",
            aliases=(
                f"STREAK_{direction.upper()}_{window}",
                f"sent_streak_{direction}_{window}",
            ),
        )
        for direction in ("up", "down")
        for window in (3, 5, 10)
    ),
)
