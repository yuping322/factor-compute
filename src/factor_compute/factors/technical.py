"""Factor family: technical. Extracted from the former definitions.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import quant_core.factors as qf
import quant_core.indicators as qi

from ..authoring.families import family_specs, parameterized_spec
from ..model import factor
from ._shared import _prod_mean


@factor(
    name="ma_5",
    inputs={"close": "daily.close"},
    lookback=5,
    category="technical",
    aliases=("MA5", "ma5"),
)
def ma_5(close):
    return qi.ma(close, window=5)


@factor(
    name="ma_10",
    inputs={"close": "daily.close"},
    lookback=10,
    category="technical",
    aliases=("MA10", "ma10"),
)
def ma_10(close):
    return qi.ma(close, window=10)


@factor(
    name="ma_20",
    inputs={"close": "daily.close"},
    lookback=20,
    category="technical",
    aliases=("MA20", "ma20"),
)
def ma_20(close):
    return qi.ma(close, window=20)


@factor(
    name="ma_60",
    inputs={"close": "daily.close"},
    lookback=60,
    category="technical",
    aliases=("MA60", "ma60"),
)
def ma_60(close):
    return qi.ma(close, window=60)


@factor(
    name="ma_120",
    inputs={"close": "daily.close"},
    lookback=120,
    category="technical",
    aliases=("MA120", "ma120"),
)
def ma_120(close):
    return qi.ma(close, window=120)


@factor(
    name="ema_5",
    inputs={"close": "daily.close"},
    lookback=5,
    category="technical",
    aliases=("EMA5", "ema5"),
)
def ema_5(close):
    return qi.ema(close, span=5)


@factor(
    name="ema_12",
    inputs={"close": "daily.close"},
    lookback=12,
    category="technical",
    aliases=("EMA12", "ema12"),
)
def ema_12(close):
    return qi.ema(close, span=12)


@factor(
    name="ema_20",
    inputs={"close": "daily.close"},
    lookback=20,
    category="technical",
    aliases=("EMA20", "ema20"),
)
def ema_20(close):
    return qi.ema(close, span=20)


@factor(
    name="ema_10",
    inputs={"close": "daily.close"},
    lookback=10,
    category="technical",
    aliases=("EMA10", "ema10"),
)
def ema_10(close):
    return qi.ema(close, span=10)


@factor(
    name="ema_26",
    inputs={"close": "daily.close"},
    lookback=26,
    category="technical",
    aliases=("EMA26", "ema26"),
)
def ema_26(close):
    return qi.ema(close, span=26)


@factor(
    name="rsi_6",
    inputs={"close": "daily.close"},
    lookback=6,
    category="technical",
    aliases=("RSI6", "rsi6"),
)
def rsi_6(close):
    return qi.rsi(close, window=6)


@factor(
    name="rsi_14",
    inputs={"close": "daily.close"},
    lookback=14,
    category="technical",
    aliases=("RSI14", "rsi14"),
)
def rsi_14(close):
    return qi.rsi(close, window=14)


@factor(
    name="momentum_20",
    inputs={"close": "daily.close"},
    lookback=20,
    category="momentum",
    aliases=("MOM20",),
)
def momentum_20(close):
    return qf.momentum(close, window=20)


@factor(
    name="reversal_20",
    inputs={"close": "daily.close"},
    lookback=20,
    category="momentum",
    aliases=("REV20",),
)
def reversal_20(close):
    return qf.reversal(close, window=20)


@factor(
    name="momentum_10",
    inputs={"close": "daily.close"},
    lookback=10,
    category="momentum",
    aliases=("MOMENTUM10",),
)
def momentum_10(close):
    return qi.momentum(close, window=10)


@factor(
    name="roc_6",
    inputs={"close": "daily.close"},
    lookback=6,
    category="momentum",
    aliases=("ROC6",),
)
def roc_6(close):
    return qi.roc(close, window=6)


@factor(
    name="roc_12",
    inputs={"close": "daily.close"},
    lookback=12,
    category="momentum",
    aliases=("ROC12",),
)
def roc_12(close):
    return qi.roc(close, window=12)


@factor(
    name="roc_20",
    inputs={"close": "daily.close"},
    lookback=20,
    category="momentum",
    aliases=("ROC20",),
)
def roc_20(close):
    return qi.roc(close, window=20)


@factor(
    name="bias_5",
    inputs={"close": "daily.close"},
    lookback=5,
    category="momentum",
    aliases=("BIAS5",),
)
def bias_5(close):
    return qi.bias(close, window=5)


@factor(
    name="bias_20",
    inputs={"close": "daily.close"},
    lookback=20,
    category="momentum",
    aliases=("BIAS20",),
)
def bias_20(close):
    return qi.bias(close, window=20)


@factor(
    name="boll_width",
    inputs={"close": "daily.close"},
    lookback=20,
    category="volatility",
    aliases=("BOLL_WIDTH",),
)
def boll_width(close):
    return qi.boll_width(close, window=20, num_std=2.0, relative=False)


@factor(
    name="atr_14",
    inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"},
    lookback=14,
    category="volatility",
    aliases=("ATR14", "atr14"),
)
def atr_14(high, low, close):
    return qi.atr(high, low, close, window=14)


@factor(
    name="wr_14",
    inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"},
    lookback=14,
    category="technical",
    aliases=("WR14",),
)
def wr_14(high, low, close):
    return qi.wr(high, low, close, window=14)


@factor(
    name="cci_14",
    inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"},
    lookback=14,
    category="technical",
    aliases=("CCI14",),
)
def cci_14(high, low, close):
    return qi.cci(high, low, close, window=14)


@factor(
    name="obv",
    inputs={"close": "daily.close", "volume": "daily.volume"},
    lookback=60,
    category="volume",
)
def obv(close, volume):
    if len(close) == 0:
        return close.astype(float).copy()
    return qi.obv(close, volume)


@factor(
    name="cmf_20",
    inputs={
        "high": "daily.high",
        "low": "daily.low",
        "close": "daily.close",
        "volume": "daily.volume",
    },
    lookback=20,
    category="volume",
    aliases=("CMF20", "CMF_20", "cmf"),
)
def cmf_20(high, low, close, volume):
    return qi.cmf(high, low, close, volume, window=20)


@factor(
    name="mfi_14",
    inputs={
        "high": "daily.high",
        "low": "daily.low",
        "close": "daily.close",
        "volume": "daily.volume",
    },
    lookback=14,
    category="volume",
    aliases=("MFI14",),
)
def mfi_14(high, low, close, volume):
    return qi.mfi(high, low, close, volume, window=14)


@factor(
    name="vwma_20",
    inputs={"close": "daily.close", "volume": "daily.volume"},
    lookback=20,
    category="volume",
    aliases=("VWMA20",),
)
def vwma_20(close, volume):
    return qi.vwma(close, volume, window=20)


@factor(
    name="vol_ratio",
    inputs={"volume": "daily.volume"},
    lookback=5,
    category="volume",
    aliases=("VOL_RATIO",),
)
def vol_ratio(volume):
    return qi.vol_ratio(volume, window=5)


def _boll_component(close, component: int):
    return qi.boll(close, window=20, num_std=2.0)[component]


@factor(
    name="boll_up",
    inputs={"close": "daily.close"},
    lookback=20,
    category="volatility",
    aliases=("BOLL_UP",),
)
def boll_up(close):
    return _boll_component(close, 0)


@factor(
    name="boll_down",
    inputs={"close": "daily.close"},
    lookback=20,
    category="volatility",
    aliases=("BOLL_DOWN",),
)
def boll_down(close):
    return _boll_component(close, 2)


@factor(
    name="boll_pct_b",
    inputs={"close": "daily.close"},
    lookback=20,
    category="volatility",
    aliases=("BOLL_PCT_B", "percent_b", "pct_b"),
)
def boll_pct_b(close):
    upper, _, lower = qi.boll(close, window=20, num_std=2.0)
    return (close - lower) / (upper - lower)


@factor(
    name="distance_to_high_60",
    inputs={"close": "daily.close"},
    lookback=60,
    category="technical",
    aliases=("DTH_60",),
)
def distance_to_high_60(close):
    return qi.distance_to_high(close, window=60)


@factor(
    name="macd_line",
    inputs={"close": "daily.close"},
    lookback=26,
    category="trend",
    aliases=("MACD_LINE",),
)
def macd_line(close):
    return qi.macd(close, fast=12, slow=26, signal=9)[0]


@factor(
    name="macd_signal",
    inputs={"close": "daily.close"},
    lookback=26,
    category="trend",
    aliases=("MACD_SIGNAL",),
)
def macd_signal(close):
    return qi.macd(close, fast=12, slow=26, signal=9)[1]


@factor(
    name="macd_hist",
    inputs={"close": "daily.close"},
    lookback=26,
    category="trend",
    aliases=("MACD_HIST",),
)
def macd_hist(close):
    return qi.macd(close, fast=12, slow=26, signal=9)[2]


@factor(
    name="kdj_k",
    inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"},
    lookback=9,
    category="trend",
    aliases=("KDJ_K",),
)
def kdj_k(high, low, close):
    return qi.kdj(high, low, close, n=9, m1=3, m2=3)[0]


@factor(
    name="kdj_d",
    inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"},
    lookback=9,
    category="trend",
    aliases=("KDJ_D",),
)
def kdj_d(high, low, close):
    return qi.kdj(high, low, close, n=9, m1=3, m2=3)[1]


@factor(
    name="kdj_j",
    inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"},
    lookback=9,
    category="trend",
    aliases=("KDJ_J",),
)
def kdj_j(high, low, close):
    return qi.kdj(high, low, close, n=9, m1=3, m2=3)[2]


@factor(
    name="body_ratio",
    inputs={
        "open_": "daily.open",
        "high": "daily.high",
        "low": "daily.low",
        "close": "daily.close",
    },
    category="candlestick",
    aliases=("BODY_RATIO",),
)
def body_ratio(open_, high, low, close):
    return qi.body_ratio(open_, high, low, close)


@factor(
    name="high_low_ratio",
    inputs={"high": "daily.high", "low": "daily.low"},
    category="candlestick",
    aliases=("HIGH_LOW_RATIO",),
)
def high_low_ratio(high, low):
    return qi.high_low_ratio(high, low)


@factor(
    name="close_open_ratio",
    inputs={"close": "daily.close", "open_": "daily.open"},
    category="candlestick",
    aliases=("CLOSE_OPEN_RATIO",),
)
def close_open_ratio(close, open_):
    return qi.close_open_ratio(close, open_)


@factor(
    name="close_location_value",
    inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"},
    category="candlestick",
    aliases=("CLV", "close_location_value"),
)
def close_location_value(high, low, close):
    return qi.close_location_value(high, low, close)


def _shadow_components(open_, high, low, close):
    """Element-wise OHLC shadow components for wide date×symbol panels."""
    upper = high - np.maximum(open_, close)
    lower = np.minimum(open_, close) - low
    total = (high - low).mask((high - low) == 0)
    return upper, lower, total


def _shadow_ratio(open_, high, low, close, *, side: str):
    upper, lower, total = _shadow_components(open_, high, low, close)
    numerator = upper if side == "upper" else lower
    daily = numerator / total
    return qi.ma(daily, window=10)


def _shadow_imbalance_panel(open_, high, low, close):
    upper, lower, total = _shadow_components(open_, high, low, close)
    return qi.ts_sum(lower - upper, window=10) / qi.ts_sum(total, window=10)


def _ema_ratio(close, *, span: int):
    return qi.ema(close, span=span) / close.mask(close == 0)


_EMAC_FACTORS = family_specs(
    prefix="emac",
    windows=(5, 10, 12, 20, 26, 60, 120),
    function=_ema_ratio,
    inputs={"close": "daily.close"},
    category="trend",
    aliases_by_window={
        5: ("EMAC5",),
        10: ("EMAC10",),
        12: ("EMAC12",),
        20: ("EMAC20",),
        26: ("EMAC26",),
        60: ("EMAC60",),
        120: ("EMAC120",),
    },
    parameter="span",
)


@factor(
    name="realized_volatility_20",
    inputs={"returns": "daily.returns"},
    lookback=20,
    category="volatility",
)
def realized_volatility_20(returns):
    return qf.realized_volatility(returns, window=20, ddof=1, periods_per_year=252.0)


@factor(
    name="value_ratio",
    inputs={
        "numerator": "fundamental.numerator",
        "denominator": "fundamental.denominator",
    },
    category="valuation",
)
def value_ratio(numerator, denominator):
    return qf.value_ratio(numerator, denominator, zero_denominator="nan")


def _macdc(close):
    histogram = qi.macd(close, fast=12, slow=26, signal=9)[2]
    return histogram / close.mask(close.abs() <= 1e-12)


_TECHNICAL_EXTRA_FACTORS = (
    parameterized_spec(
        name="macdc",
        function=_macdc,
        inputs={"close": "daily.close"},
        lookback=35,
        category="technical",
        aliases=("MACDC",),
        description="Normalized MACD histogram (hist / close).",
    ),
    parameterized_spec(
        name="vwap",
        function=qi.vwma,
        inputs={"close": "daily.close", "volume": "daily.volume"},
        params={"window": 20},
        lookback=20,
        category="technical",
        aliases=("VWAP",),
        description="20-day volume-weighted average price.",
    ),
)


_CANDLESTICK_EXTRA_FACTORS = (
    parameterized_spec(
        name="upper_shadow_ratio",
        function=lambda open_, high, low, close: _shadow_ratio(
            open_, high, low, close, side="upper"
        ),
        inputs={
            "open_": "daily.open",
            "high": "daily.high",
            "low": "daily.low",
            "close": "daily.close",
        },
        lookback=10,
        category="candlestick",
        aliases=("UPPER_SHADOW_RATIO", "upper_shadow", "上影线占比"),
    ),
    parameterized_spec(
        name="lower_shadow_ratio",
        function=lambda open_, high, low, close: _shadow_ratio(
            open_, high, low, close, side="lower"
        ),
        inputs={
            "open_": "daily.open",
            "high": "daily.high",
            "low": "daily.low",
            "close": "daily.close",
        },
        lookback=10,
        category="candlestick",
        aliases=("LOWER_SHADOW_RATIO", "lower_shadow", "下影线占比"),
    ),
    parameterized_spec(
        name="shadow_imbalance",
        function=_shadow_imbalance_panel,
        inputs={
            "open_": "daily.open",
            "high": "daily.high",
            "low": "daily.low",
            "close": "daily.close",
        },
        lookback=10,
        category="candlestick",
        aliases=("SHADOW_IMBALANCE", "上下影线不平衡度"),
    ),
)


def _talib_ad(high, low, close, volume):
    spread = (high - low).mask((high - low) == 0)
    money_flow = ((close - low) - (high - close)) / spread * volume
    return money_flow.cumsum()


def _talib_natr(high, low, close, *, window: int):
    return _talib_atr(high, low, close, window=window) / close.mask(close == 0) * 100.0


def _talib_atr(high, low, close, *, window: int):
    result = qi.atr(high, low, close, window=window).copy()
    result.iloc[:window] = np.nan
    return result


def _talib_obv(close, volume):
    if len(close) == 0:
        return close.astype(float).copy()
    result = qi.obv(close, volume)
    if isinstance(result, pd.DataFrame):
        return result.add(volume.iloc[0], axis="columns")
    return result + volume.iloc[0]


def _talib_stddev(series, *, window: int):
    return qi.ts_std(series, window=window, ddof=0)


def _talib_var(series, *, window: int):
    return _talib_stddev(series, window=window) ** 2


def _talib_trange(high, low, close):
    result = qi.true_range(high, low, close).copy()
    if len(result) > 0:
        result.iloc[0] = np.nan
    return result


def _talib_mfi(high, low, close, volume, *, window: int):
    result = qi.mfi(high, low, close, volume, window=window).copy()
    result.iloc[:window] = np.nan
    return result


def _talib_ppo(close, *, fast: int = 12, slow: int = 26):
    fast_ma = qi.ema(close, span=fast)
    slow_ma = qi.ema(close, span=slow)
    return (fast_ma - slow_ma) / slow_ma.mask(slow_ma == 0) * 100.0


def _talib_apo(close, *, fast: int = 12, slow: int = 26):
    return qi.ema(close, span=fast) - qi.ema(close, span=slow)


def _talib_typprice(high, low, close):
    return (high + low + close) / 3.0


def _talib_medprice(high, low):
    return (high + low) / 2.0


def _talib_wclprice(high, low, close):
    return (high + low + 2.0 * close) / 4.0


def _talib_avgprice(open_, high, low, close):
    return (open_ + high + low + close) / 4.0


def _talib_ema_compat(close, *, window: int):
    result = qi.ema(close, span=window)
    result.iloc[: window - 1] = np.nan
    return result


def _talib_linearreg_slope(close, *, window: int):
    return qi.ts_slope(close, window=window)


def _aroon_down(low, *, window: int = 25):
    result = (1.0 + qi.ts_argmin(low, window=window)) / window * 100.0
    result.iloc[: window - 1] = np.nan
    return result.where(low.notna())


def _amount_ratio(amount):
    return amount.div(_prod_mean(amount, 5).replace(0, np.nan))


def _price_percentile(close, *, window: int):
    lo = qi.lowest(close, window=window)
    hi = qi.highest(close, window=window)
    span = hi - lo
    result = (close - lo).div(span.replace(0, np.nan))
    return result.where(span != 0, 0.5)


def _distance_to_high(close, high, *, window: int):
    top = qi.highest(high, window=window)
    return (top - close).div(top.replace(0, np.nan))


def _distance_to_low(close, low, *, window: int):
    bottom = qi.lowest(low, window=window)
    return (close - bottom).div(bottom.replace(0, np.nan))


def _breakout_strength(close, high, low, *, window: int = 20, atr_window: int = 14):
    previous_high = qi.highest(high.shift(1), window=window)
    return (close - previous_high).div(
        qi.atr(high, low, close, window=atr_window) + 1e-12
    )


_TALIB_FACTORS = (
    parameterized_spec(
        name="talib_EMA_12",
        function=_talib_ema_compat,
        inputs={"close": "daily.close"},
        params={"window": 12},
        lookback=12,
        category="talib",
    ),
    parameterized_spec(
        name="talib_EMA_26",
        function=_talib_ema_compat,
        inputs={"close": "daily.close"},
        params={"window": 26},
        lookback=26,
        category="talib",
    ),
    parameterized_spec(
        name="talib_LINEARREG_SLOPE_14",
        function=_talib_linearreg_slope,
        inputs={"close": "daily.close"},
        params={"window": 14},
        lookback=14,
        category="talib",
    ),
    *tuple(
        parameterized_spec(
            name=f"talib_SMA_{window}",
            function=qi.ma,
            inputs={"series": "daily.close"},
            params={"window": window},
            lookback=window,
            category="talib",
            aliases=(f"SMA{window}",),
        )
        for window in (5, 10, 20, 60)
    ),
    *tuple(
        parameterized_spec(
            name=f"talib_RSI_{window}",
            function=qi.rsi,
            inputs={"close": "daily.close"},
            params={"window": window},
            lookback=window,
            category="talib",
        )
        for window in (6, 14, 21)
    ),
    parameterized_spec(
        name="talib_MOM_10",
        function=qi.momentum,
        inputs={"close": "daily.close"},
        params={"window": 10},
        lookback=10,
        category="talib",
        aliases=("MOM10_TALIB",),
    ),
    parameterized_spec(
        name="talib_ROC_12",
        function=qi.roc,
        inputs={"close": "daily.close"},
        params={"window": 12},
        lookback=12,
        category="talib",
        aliases=("ROC12_TALIB",),
    ),
    parameterized_spec(
        name="talib_CCI_20",
        function=qi.cci,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"},
        params={"window": 20},
        lookback=20,
        category="talib",
        aliases=("CCI20_TALIB",),
    ),
    parameterized_spec(
        name="talib_WILLR_14",
        function=qi.wr,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"},
        params={"window": 14},
        lookback=14,
        category="talib",
        aliases=("WILLR14_TALIB",),
    ),
    *tuple(
        parameterized_spec(
            name=f"talib_ATR_{window}",
            function=_talib_atr,
            inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"},
            params={"window": window},
            lookback=window,
            category="talib",
        )
        for window in (14, 21)
    ),
    *tuple(
        parameterized_spec(
            name=f"talib_NATR_{window}",
            function=_talib_natr,
            inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"},
            params={"window": window},
            lookback=window,
            category="talib",
            aliases=(f"NATR{window}_TALIB",),
        )
        for window in (14, 21)
    ),
    parameterized_spec(
        name="talib_OBV",
        function=_talib_obv,
        inputs={"close": "daily.close", "volume": "daily.volume"},
        lookback=60,
        category="talib",
        aliases=("OBV_TALIB",),
    ),
    parameterized_spec(
        name="talib_MFI_14",
        function=_talib_mfi,
        inputs={
            "high": "daily.high",
            "low": "daily.low",
            "close": "daily.close",
            "volume": "daily.volume",
        },
        params={"window": 14},
        lookback=14,
        category="talib",
        aliases=("MFI14_TALIB",),
    ),
    parameterized_spec(
        name="talib_AD",
        function=_talib_ad,
        inputs={
            "high": "daily.high",
            "low": "daily.low",
            "close": "daily.close",
            "volume": "daily.volume",
        },
        lookback=60,
        category="talib",
        aliases=("AD_TALIB",),
    ),
    *tuple(
        parameterized_spec(
            name=f"talib_STDDEV_{window}",
            function=_talib_stddev,
            inputs={"series": "daily.close"},
            params={"window": window},
            lookback=window,
            category="talib",
            aliases=(f"STDDEV{window}_TALIB",),
        )
        for window in (20,)
    ),
    parameterized_spec(
        name="talib_VAR_20",
        function=_talib_var,
        inputs={"series": "daily.close"},
        params={"window": 20},
        lookback=20,
        category="talib",
        aliases=("VAR20_TALIB",),
    ),
    parameterized_spec(
        name="talib_MEDPRICE",
        function=_talib_medprice,
        inputs={"high": "daily.high", "low": "daily.low"},
        category="talib",
    ),
    parameterized_spec(
        name="talib_TYPPRICE",
        function=_talib_typprice,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"},
        category="talib",
    ),
    parameterized_spec(
        name="talib_WCLPRICE",
        function=_talib_wclprice,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"},
        category="talib",
    ),
    parameterized_spec(
        name="talib_AVGPRICE",
        function=_talib_avgprice,
        inputs={
            "open_": "daily.open",
            "high": "daily.high",
            "low": "daily.low",
            "close": "daily.close",
        },
        category="talib",
    ),
    parameterized_spec(
        name="talib_TRANGE",
        function=_talib_trange,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"},
        lookback=1,
        category="talib",
    ),
)


_TECHNICAL_COMPAT_FACTORS = (
    parameterized_spec(
        name="a_ema_5",
        function=qi.ema,
        inputs={"series": "daily.close"},
        params={"span": 5},
        lookback=5,
        category="technical",
    ),
    parameterized_spec(
        name="aroon_down",
        function=_aroon_down,
        inputs={"low": "daily.low"},
        params={"window": 25},
        lookback=25,
        category="technical",
        aliases=("AROON_DOWN",),
    ),
    parameterized_spec(
        name="average_share_turnover_annual",
        function=qi.ma,
        inputs={"series": "daily.turnover_rate"},
        params={"window": 240},
        lookback=240,
        category="technical",
        aliases=("AVERAGE_SHARE_TURNOVER_ANNUAL",),
    ),
    parameterized_spec(
        name="share_turnover_monthly",
        function=qi.ma,
        inputs={"series": "daily.turnover_rate"},
        params={"window": 21},
        lookback=21,
        category="technical",
        aliases=("SHARE_TURNOVER_MONTHLY",),
    ),
)


_TECHNICAL_SINGLE_OUTPUT_COMPAT_FACTORS = (
    parameterized_spec(
        name="amount_ratio",
        function=_amount_ratio,
        inputs={"amount": "daily.amount"},
        lookback=5,
        category="technical",
        aliases=("AMOUNT_RATIO",),
    ),
    parameterized_spec(
        name="percentile_20",
        function=_price_percentile,
        inputs={"close": "daily.close"},
        params={"window": 20},
        lookback=20,
        category="technical",
        aliases=("PERCENTILE_20",),
    ),
    parameterized_spec(
        name="percentile_60",
        function=_price_percentile,
        inputs={"close": "daily.close"},
        params={"window": 60},
        lookback=60,
        category="technical",
        aliases=("PERCENTILE_60",),
    ),
    parameterized_spec(
        name="distance_to_high_20",
        function=_distance_to_high,
        inputs={"close": "daily.close", "high": "daily.high"},
        params={"window": 20},
        lookback=20,
        category="technical",
        aliases=("DIST_HIGH_20",),
    ),
    parameterized_spec(
        name="distance_to_low_20",
        function=_distance_to_low,
        inputs={"close": "daily.close", "low": "daily.low"},
        params={"window": 20},
        lookback=20,
        category="technical",
        aliases=("DIST_LOW_20",),
    ),
    parameterized_spec(
        name="breakout_strength_20",
        function=_breakout_strength,
        inputs={"close": "daily.close", "high": "daily.high", "low": "daily.low"},
        params={"window": 20, "atr_window": 14},
        lookback=34,
        category="technical",
        aliases=("BREAKOUT_STRENGTH_20",),
    ),
)


_FIRST_COHORT_FACTORS = tuple(
    fn.factor_spec
    for fn in (
        ma_5,
        ma_10,
        ma_20,
        ma_60,
        ma_120,
        ema_5,
        ema_12,
        ema_20,
        ema_10,
        ema_26,
        rsi_6,
        rsi_14,
        momentum_20,
        reversal_20,
        momentum_10,
        roc_6,
        roc_12,
        roc_20,
        bias_5,
        bias_20,
        boll_width,
        atr_14,
        wr_14,
        cci_14,
        obv,
        cmf_20,
        mfi_14,
        vwma_20,
        vol_ratio,
        boll_up,
        boll_down,
        boll_pct_b,
        distance_to_high_60,
        macd_line,
        macd_signal,
        macd_hist,
        kdj_k,
        kdj_d,
        kdj_j,
        body_ratio,
        high_low_ratio,
        close_open_ratio,
        close_location_value,
        realized_volatility_20,
        value_ratio,
    )
)
