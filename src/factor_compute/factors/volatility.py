"""Factor family: volatility. Extracted from the former definitions.py."""

from __future__ import annotations

import numpy as np
import quant_core.factors as qf
import quant_core.indicators as qi

from ..authoring.families import family_specs, parameterized_spec
from ._shared import _simple_returns


def _yang_zhang_volatility(open_, high, low, close, *, window: int = 20):
    previous_close = qi.ref(close, periods=1)
    overnight = np.log(
        (open_ / previous_close.mask(previous_close == 0)).clip(lower=1e-10)
    )
    open_to_close = np.log((close / open_.mask(open_ == 0)).clip(lower=1e-10))
    h_o = np.log((high / open_.mask(open_ == 0)).clip(lower=1e-10))
    h_c = np.log((high / close.mask(close == 0)).clip(lower=1e-10))
    l_o = np.log((low / open_.mask(open_ == 0)).clip(lower=1e-10))
    l_c = np.log((low / close.mask(close == 0)).clip(lower=1e-10))
    rs = h_c * h_o + l_c * l_o
    var_overnight = qi.ts_std(overnight, window=window) ** 2
    var_open_close = qi.ts_std(open_to_close, window=window) ** 2
    rs_mean = qi.ts_sum(rs, window=window) / window
    k = 0.34 / (1.34 + (window + 1) / (window - 1))
    variance = var_overnight + k * var_open_close + (1.0 - k) * rs_mean
    return np.sqrt(variance.clip(lower=0)) * np.sqrt(252.0)


def _jump_risk_overnight(open_, close, *, window: int = 20):
    previous_close = qi.ref(close, periods=1)
    gap = np.log((open_ / previous_close.mask(previous_close == 0)).clip(lower=1e-10))
    daily_return = (close - previous_close) / previous_close.mask(previous_close == 0)
    rolling_std = qi.ts_std(daily_return, window=window)
    jumps = (gap.abs() > 3.0 * rolling_std).astype(float)
    return (qi.ts_sum(jumps, window=window) / window).where(open_.notna() & close.notna())


def _var_95(close, *, window: int = 20):
    previous = qi.ref(close, periods=1)
    ratio = close / previous.mask(previous == 0)
    returns = np.log(ratio.where(ratio > 0))
    quantile = qf.quantile(returns, q=0.05, window=window)
    # The first return is NaN, so a complete 20-observation return window
    # becomes available on the 21st price row.
    quantile.iloc[:window] = np.nan
    std = qi.ts_std(returns, window=window)
    return quantile.mask(std == 0)


_ADVANCED_VOLATILITY_FACTORS = (
    parameterized_spec(
        name="atr_norm",
        function=qi.atr_norm,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"},
        params={"window": 14},
        lookback=14,
        category="volatility",
        aliases=("ATR_NORM",),
    ),
    parameterized_spec(
        name="parkinson_vol_20",
        function=qi.parkinson_volatility,
        inputs={"high": "daily.high", "low": "daily.low"},
        params={"window": 20, "periods_per_year": 252.0},
        lookback=20,
        category="volatility",
        aliases=("PARKINSON_VOL_20",),
    ),
    parameterized_spec(
        name="garman_klass_vol_20",
        function=qi.garman_klass_volatility,
        inputs={
            "open_": "daily.open",
            "high": "daily.high",
            "low": "daily.low",
            "close": "daily.close",
        },
        params={"window": 20, "periods_per_year": 252.0},
        lookback=20,
        category="volatility",
        aliases=("GARMAN_KLASS_VOL_20",),
    ),
    parameterized_spec(
        name="yang_zhang_vol_20",
        function=_yang_zhang_volatility,
        inputs={
            "open_": "daily.open",
            "high": "daily.high",
            "low": "daily.low",
            "close": "daily.close",
        },
        lookback=20,
        category="volatility",
        aliases=("YANG_ZHANG_VOL_20", "YZ_VOL_20"),
    ),
    parameterized_spec(
        name="jump_risk_overnight_20",
        function=_jump_risk_overnight,
        inputs={"open_": "daily.open", "close": "daily.close"},
        params={"window": 20},
        lookback=20,
        category="volatility",
        aliases=("JUMP_RISK_OVERNIGHT_20", "跳跃风险"),
    ),
    parameterized_spec(
        name="var_95_20",
        function=_var_95,
        inputs={"close": "daily.close"},
        params={"window": 20},
        lookback=20,
        category="volatility",
        aliases=("VAR_95_20",),
    ),
)


def _historical_volatility(close, *, window: int):
    return qf.realized_volatility(
        _simple_returns(close), window=window, ddof=1, periods_per_year=252.0
    )


_HISTORICAL_VOLATILITY_FACTORS = family_specs(
    prefix="volatility",
    windows=(20, 60, 120, 250),
    function=_historical_volatility,
    inputs={"close": "daily.close"},
    category="volatility",
    alias_template="VOLATILITY_{window}",
)


def _vol_expand_ratio(close):
    returns = _simple_returns(close)
    short = qi.ts_std(returns, window=5, ddof=0)
    long = qi.ts_std(returns, window=60, ddof=0)
    return (short / (long + 1e-12) / 2.0).clip(upper=1.0)


_VOLATILITY_EXTRA_FACTORS = (
    parameterized_spec(
        name="vol_expand_ratio",
        function=_vol_expand_ratio,
        inputs={"close": "daily.close"},
        lookback=60,
        category="volatility",
        aliases=("VOL_EXPAND",),
    ),
)
