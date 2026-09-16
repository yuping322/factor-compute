"""First migrated factor cohort backed entirely by quant-core."""

from __future__ import annotations

import numpy as np
import pandas as pd
import quant_core.factors as qf
import quant_core.indicators as qi

from .expression import expression_spec
from .family import family_specs
from .manifest import legacy_aliases_for
from .parametric import parameterized_spec
from .model import FactorSpec, factor


@factor(name="ma_5", inputs={"close": "daily.close"}, lookback=5, category="technical", aliases=("MA5", "ma5"))
def ma_5(close):
    return qi.ma(close, window=5)


@factor(name="ma_10", inputs={"close": "daily.close"}, lookback=10, category="technical", aliases=("MA10", "ma10"))
def ma_10(close):
    return qi.ma(close, window=10)


@factor(name="ma_20", inputs={"close": "daily.close"}, lookback=20, category="technical", aliases=("MA20", "ma20"))
def ma_20(close):
    return qi.ma(close, window=20)


@factor(name="ma_60", inputs={"close": "daily.close"}, lookback=60, category="technical", aliases=("MA60", "ma60"))
def ma_60(close):
    return qi.ma(close, window=60)


@factor(name="ma_120", inputs={"close": "daily.close"}, lookback=120, category="technical", aliases=("MA120", "ma120"))
def ma_120(close):
    return qi.ma(close, window=120)


@factor(name="ema_5", inputs={"close": "daily.close"}, lookback=5, category="technical", aliases=("EMA5", "ema5"))
def ema_5(close):
    return qi.ema(close, span=5)


@factor(name="ema_12", inputs={"close": "daily.close"}, lookback=12, category="technical", aliases=("EMA12", "ema12"))
def ema_12(close):
    return qi.ema(close, span=12)


@factor(name="ema_20", inputs={"close": "daily.close"}, lookback=20, category="technical", aliases=("EMA20", "ema20"))
def ema_20(close):
    return qi.ema(close, span=20)


@factor(name="ema_10", inputs={"close": "daily.close"}, lookback=10, category="technical", aliases=("EMA10", "ema10"))
def ema_10(close):
    return qi.ema(close, span=10)


@factor(name="ema_26", inputs={"close": "daily.close"}, lookback=26, category="technical", aliases=("EMA26", "ema26"))
def ema_26(close):
    return qi.ema(close, span=26)


@factor(name="rsi_6", inputs={"close": "daily.close"}, lookback=6, category="technical", aliases=("RSI6", "rsi6"))
def rsi_6(close):
    return qi.rsi(close, window=6)


@factor(name="rsi_14", inputs={"close": "daily.close"}, lookback=14, category="technical", aliases=("RSI14", "rsi14"))
def rsi_14(close):
    return qi.rsi(close, window=14)


@factor(name="momentum_20", inputs={"close": "daily.close"}, lookback=20, category="momentum", aliases=("MOM20",))
def momentum_20(close):
    return qf.momentum(close, window=20)


@factor(name="reversal_20", inputs={"close": "daily.close"}, lookback=20, category="momentum", aliases=("REV20",))
def reversal_20(close):
    return qf.reversal(close, window=20)


@factor(name="momentum_10", inputs={"close": "daily.close"}, lookback=10, category="momentum", aliases=("MOMENTUM10",))
def momentum_10(close):
    return qi.momentum(close, window=10)


@factor(name="roc_6", inputs={"close": "daily.close"}, lookback=6, category="momentum", aliases=("ROC6",))
def roc_6(close):
    return qi.roc(close, window=6)


@factor(name="roc_12", inputs={"close": "daily.close"}, lookback=12, category="momentum", aliases=("ROC12",))
def roc_12(close):
    return qi.roc(close, window=12)


@factor(name="roc_20", inputs={"close": "daily.close"}, lookback=20, category="momentum", aliases=("ROC20",))
def roc_20(close):
    return qi.roc(close, window=20)


@factor(name="bias_5", inputs={"close": "daily.close"}, lookback=5, category="momentum", aliases=("BIAS5",))
def bias_5(close):
    return qi.bias(close, window=5)


@factor(name="bias_20", inputs={"close": "daily.close"}, lookback=20, category="momentum", aliases=("BIAS20",))
def bias_20(close):
    return qi.bias(close, window=20)


@factor(name="boll_width", inputs={"close": "daily.close"}, lookback=20, category="volatility", aliases=("BOLL_WIDTH",))
def boll_width(close):
    return qi.boll_width(close, window=20, num_std=2.0, relative=False)


@factor(name="atr_14", inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"}, lookback=14, category="volatility", aliases=("ATR14", "atr14"))
def atr_14(high, low, close):
    return qi.atr(high, low, close, window=14)


@factor(name="wr_14", inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"}, lookback=14, category="technical", aliases=("WR14",))
def wr_14(high, low, close):
    return qi.wr(high, low, close, window=14)


@factor(name="cci_14", inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"}, lookback=14, category="technical", aliases=("CCI14",))
def cci_14(high, low, close):
    return qi.cci(high, low, close, window=14)


@factor(name="obv", inputs={"close": "daily.close", "volume": "daily.volume"}, category="volume")
def obv(close, volume):
    return qi.obv(close, volume)


@factor(name="cmf_20", inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close", "volume": "daily.volume"}, lookback=20, category="volume", aliases=("CMF20", "CMF_20", "cmf"))
def cmf_20(high, low, close, volume):
    return qi.cmf(high, low, close, volume, window=20)


@factor(name="mfi_14", inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close", "volume": "daily.volume"}, lookback=14, category="volume", aliases=("MFI14",))
def mfi_14(high, low, close, volume):
    return qi.mfi(high, low, close, volume, window=14)


@factor(name="vwma_20", inputs={"close": "daily.close", "volume": "daily.volume"}, lookback=20, category="volume", aliases=("VWMA20",))
def vwma_20(close, volume):
    return qi.vwma(close, volume, window=20)


@factor(name="vol_ratio", inputs={"volume": "daily.volume"}, lookback=5, category="volume", aliases=("VOL_RATIO",))
def vol_ratio(volume):
    return qi.vol_ratio(volume, window=5)


def _boll_component(close, component: int):
    return qi.boll(close, window=20, num_std=2.0)[component]


@factor(name="boll_up", inputs={"close": "daily.close"}, lookback=20, category="volatility", aliases=("BOLL_UP",))
def boll_up(close):
    return _boll_component(close, 0)


@factor(name="boll_down", inputs={"close": "daily.close"}, lookback=20, category="volatility", aliases=("BOLL_DOWN",))
def boll_down(close):
    return _boll_component(close, 2)


@factor(name="boll_pct_b", inputs={"close": "daily.close"}, lookback=20, category="volatility", aliases=("BOLL_PCT_B", "percent_b", "pct_b"))
def boll_pct_b(close):
    upper, _, lower = qi.boll(close, window=20, num_std=2.0)
    return (close - lower) / (upper - lower)


@factor(name="distance_to_high_60", inputs={"close": "daily.close"}, lookback=60, category="technical", aliases=("DTH_60",))
def distance_to_high_60(close):
    return qi.distance_to_high(close, window=60)


@factor(name="macd_line", inputs={"close": "daily.close"}, lookback=26, category="trend", aliases=("MACD_LINE",))
def macd_line(close):
    return qi.macd(close, fast=12, slow=26, signal=9)[0]


@factor(name="macd_signal", inputs={"close": "daily.close"}, lookback=26, category="trend", aliases=("MACD_SIGNAL",))
def macd_signal(close):
    return qi.macd(close, fast=12, slow=26, signal=9)[1]


@factor(name="macd_hist", inputs={"close": "daily.close"}, lookback=26, category="trend", aliases=("MACD_HIST",))
def macd_hist(close):
    return qi.macd(close, fast=12, slow=26, signal=9)[2]


@factor(name="kdj_k", inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"}, lookback=9, category="trend", aliases=("KDJ_K",))
def kdj_k(high, low, close):
    return qi.kdj(high, low, close, n=9, m1=3, m2=3)[0]


@factor(name="kdj_d", inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"}, lookback=9, category="trend", aliases=("KDJ_D",))
def kdj_d(high, low, close):
    return qi.kdj(high, low, close, n=9, m1=3, m2=3)[1]


@factor(name="kdj_j", inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"}, lookback=9, category="trend", aliases=("KDJ_J",))
def kdj_j(high, low, close):
    return qi.kdj(high, low, close, n=9, m1=3, m2=3)[2]


@factor(name="body_ratio", inputs={"open_": "daily.open", "high": "daily.high", "low": "daily.low", "close": "daily.close"}, category="candlestick", aliases=("BODY_RATIO",))
def body_ratio(open_, high, low, close):
    return qi.body_ratio(open_, high, low, close)


@factor(name="high_low_ratio", inputs={"high": "daily.high", "low": "daily.low"}, category="candlestick", aliases=("HIGH_LOW_RATIO",))
def high_low_ratio(high, low):
    return qi.high_low_ratio(high, low)


@factor(name="close_open_ratio", inputs={"close": "daily.close", "open_": "daily.open"}, category="candlestick", aliases=("CLOSE_OPEN_RATIO",))
def close_open_ratio(close, open_):
    return qi.close_open_ratio(close, open_)


@factor(name="close_location_value", inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"}, category="candlestick", aliases=("CLV", "close_location_value"))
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


def _rolling_vwap_panel(close, volume, *, window: int):
    volume_sum = qi.ts_sum(volume, window=window)
    return qi.ts_sum(close * volume, window=window) / volume_sum.mask(volume_sum <= 0)


def _apb_indicator_panel(close, volume):
    vwap = _rolling_vwap_panel(close, volume, window=20)
    volume_mean = qi.ma(volume, window=20)
    return (close - vwap) / vwap.mask(vwap <= 0) * (volume / volume_mean.mask(volume_mean <= 0))


def _buy_pressure_panel(close, volume, *, window: int):
    vwap = _rolling_vwap_panel(close, volume, window=window)
    apb = (close - vwap) / vwap.mask(vwap <= 0)
    positive = apb.clip(lower=0.0)
    return qi.ts_sum(positive, window=window) / qi.ts_sum(apb.abs(), window=window).mask(
        qi.ts_sum(apb.abs(), window=window) <= 0
    )


def _identity_panel(value):
    return value


def _safe_ratio(numerator, denominator):
    denominator = denominator.mask(denominator == 0)
    return numerator / denominator


def _market_capitalization(market_cap, close):
    return _safe_ratio(market_cap, close)


def _log_market_cap(market_cap):
    return np.log(market_cap.where(market_cap > 0))




_VALUATION_FIELDS = (
    ("market_cap", ("market_cap", "MCAP", "总市值")),
    ("circulating_market_cap", ("circulating_market_cap", "CMCAP", "流通市值")),
    ("pe_ratio", ("pe_ratio", "PE", "市盈率")),
    ("pb_ratio", ("pb_ratio", "PB", "市净率")),
    ("ps_ratio", ("ps_ratio", "PS", "市销率")),
    ("pcf_ratio", ("pcf_ratio", "PCF", "市现率")),
)


_VALUATION_FACTORS = tuple(
    parameterized_spec(
        name=name,
        function=_identity_panel,
        inputs={"value": f"valuation.{name}"},
        category="valuation",
        aliases=aliases,
    )
    for name, aliases in _VALUATION_FIELDS
)

_DERIVED_VALUATION_FACTORS = (
    parameterized_spec(
        name="capitalization",
        function=_market_capitalization,
        inputs={"market_cap": "valuation.market_cap", "close": "daily.close"},
        category="valuation",
        aliases=("capitalization", "总股本"),
    ),
    parameterized_spec(
        name="circulating_cap",
        function=_market_capitalization,
        inputs={"market_cap": "valuation.circulating_market_cap", "close": "daily.close"},
        category="valuation",
        aliases=("circulating_cap", "流通股本"),
    ),
    parameterized_spec(
        name="turnover_ratio",
        function=_identity_panel,
        inputs={"value": "daily.turnover_rate"},
        category="valuation",
        aliases=("turnover", "换手率"),
    ),
    parameterized_spec(
        name="natural_log_of_market_cap",
        function=_log_market_cap,
        inputs={"market_cap": "valuation.market_cap"},
        category="valuation",
        aliases=("ln_market_cap", "市值对数"),
    ),
)


def _ema_ratio(close, *, span: int):
    return qi.ema(close, span=span) / close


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


def _volume_roc(volume, *, periods: int):
    previous = qi.ref(volume, periods=periods)
    previous = previous.mask(previous == 0)
    return (volume - previous) / previous * 100.0


def _volume_oscillator(volume):
    short = qi.ema(volume, span=12)
    long = qi.ema(volume, span=26)
    long = long.mask(long == 0)
    return (short - long) / long * 100.0


_VOLUME_FACTORS = (
    *family_specs(
        prefix="a_vstd",
        windows=(10, 20),
        function=qi.ts_std,
        inputs={"series": "daily.volume"},
        category="volume",
        aliases_by_window={10: ("VSTD10", "vstd10", "vstd_10"), 20: ("VSTD20", "vstd20", "vstd_20")},
    ),
    parameterized_spec(
        name="a_vroc_6",
        function=_volume_roc,
        inputs={"volume": "daily.volume"},
        params={"periods": 5},
        lookback=6,
        category="volume",
        aliases=("VROC6", "vroc6", "vroc_6"),
    ),
    parameterized_spec(
        name="vroc_12",
        function=_volume_roc,
        inputs={"volume": "daily.volume"},
        params={"periods": 11},
        lookback=12,
        category="volume",
        aliases=("VROC12", "vroc12"),
    ),
    parameterized_spec(
        name="vosc",
        function=_volume_oscillator,
        inputs={"volume": "daily.volume"},
        lookback=26,
        category="volume",
        aliases=("VOSC", "vosc"),
    ),
)

_MOMENTUM_FAMILY_FACTORS = family_specs(
    prefix="cci",
    windows=(10, 15, 20, 88),
    function=qi.cci,
    inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"},
    category="momentum",
    alias_template="CCI{window}",
)


def _yang_zhang_volatility(open_, high, low, close, *, window: int = 20):
    previous_close = qi.ref(close, periods=1)
    overnight = np.log((open_ / previous_close.mask(previous_close == 0)).clip(lower=1e-10))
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
    return qi.ts_sum(jumps, window=window) / window


def _var_95(close, *, window: int = 20):
    previous = qi.ref(close, periods=1)
    returns = np.log(close / previous.mask(previous == 0))
    quantile = qf.quantile(returns, q=0.05, window=window)
    # The first return is NaN, so a complete 20-observation return window
    # becomes available on the 21st price row.
    quantile.iloc[:window] = np.nan
    std = qi.ts_std(returns, window=window)
    return quantile.mask(std == 0)


def _gs_amt_1m_3m(volume):
    short = qi.ma(volume, window=20)
    long = qi.ma(volume, window=60)
    return short / long.mask(long == 0)


def _gs_ln_volume_mean_1m(volume):
    mean = qi.ma(volume, window=20)
    return np.log(mean.mask(mean <= 0))


def _gs_return_max_1m(close):
    returns = (close / qi.ref(close, periods=1).mask(qi.ref(close, periods=1) == 0) - 1.0).fillna(0.0)
    return qi.highest(returns, window=20)


def _gs_corr_close_turnover(close, turnover):
    return _strict_corr(close, turnover, window=20)


def _gs_ret_std(close, *, window: int = 20):
    return qi.ts_std(_simple_returns(close), window=window)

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
        inputs={"open_": "daily.open", "high": "daily.high", "low": "daily.low", "close": "daily.close"},
        params={"window": 20, "periods_per_year": 252.0},
        lookback=20,
        category="volatility",
        aliases=("GARMAN_KLASS_VOL_20",),
    ),
    parameterized_spec(
        name="yang_zhang_vol_20",
        function=_yang_zhang_volatility,
        inputs={"open_": "daily.open", "high": "daily.high", "low": "daily.low", "close": "daily.close"},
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


@factor(name="realized_volatility_20", inputs={"returns": "daily.returns"}, lookback=20, category="volatility")
def realized_volatility_20(returns):
    return qf.realized_volatility(returns, window=20, ddof=1, periods_per_year=252.0)


@factor(name="value_ratio", inputs={"numerator": "fundamental.numerator", "denominator": "fundamental.denominator"}, category="valuation")
def value_ratio(numerator, denominator):
    return qf.value_ratio(numerator, denominator, zero_denominator="nan")


def _simple_returns(close):
    """Simple close-to-close returns, expressed through quant-core primitives."""

    previous = qi.ref(close, periods=1)
    return close / previous - 1.0


def _variance_of_returns(close, *, window: int):
    returns = _simple_returns(close)
    return qi.ts_std(returns, window=window, ddof=1) ** 2 * 252.0


def _strict_single_series_transform(panel, transform, *, window: int):
    """Use quant-core's single-series distribution transform with strict warm-up.

    The legacy per-symbol ``compute`` path uses pandas' full-window defaults,
    while quant-core's reusable skew/kurtosis transforms intentionally allow a
    shorter warm-up.  Masking only the warm-up rows preserves the legacy values
    once a complete window exists without reimplementing the rolling algorithm.
    """

    def apply_one(series):
        result = transform(series, window=window).copy()
        # Returns start with one NaN, so a complete ``window`` of returns is
        # available only at row ``window`` (not row ``window - 1``).
        result.iloc[:window] = np.nan
        return result

    if isinstance(panel, pd.Series):
        return apply_one(panel)
    return panel.apply(apply_one, axis=0)


def _skewness_of_returns(close, *, window: int):
    return _strict_single_series_transform(
        _simple_returns(close), qf.ts_skewness, window=window
    )


def _kurtosis_of_returns(close, *, window: int):
    return _strict_single_series_transform(
        _simple_returns(close), qf.ts_kurtosis, window=window
    )


def _sharpe_of_returns(close, *, window: int):
    returns = _simple_returns(close)
    annualized_mean = qi.ts_sum(returns, window=window) / window * 252.0
    annualized_std = qf.realized_volatility(
        returns, window=window, ddof=1, periods_per_year=252.0
    )
    annualized_std = annualized_std.mask(annualized_std < 1e-10)
    return (annualized_mean - 0.03) / annualized_std


def _macdc(close):
    histogram = qi.macd(close, fast=12, slow=26, signal=9)[2]
    return histogram / close.mask(close.abs() <= 1e-12)


_TECHNICAL_EXTRA_FACTORS = (
    parameterized_spec(
        name="macdc",
        function=_macdc,
        inputs={"close": "daily.close"},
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


_BUY_PRESSURE_FACTORS = (
    parameterized_spec(
        name="buy_pressure_5d",
        function=lambda close, volume: _buy_pressure_panel(close, volume, window=5),
        inputs={"close": "daily.close", "volume": "daily.volume"},
        lookback=9,
        category="buy_pressure",
        aliases=("BUY_PRESSURE_5D", "buy_pressure_5"),
    ),
    parameterized_spec(
        name="buy_pressure_20d",
        function=lambda close, volume: _buy_pressure_panel(close, volume, window=20),
        inputs={"close": "daily.close", "volume": "daily.volume"},
        lookback=39,
        category="buy_pressure",
        aliases=("BUY_PRESSURE_20D", "buy_pressure_20"),
    ),
    parameterized_spec(
        name="apb_indicator",
        function=_apb_indicator_panel,
        inputs={"close": "daily.close", "volume": "daily.volume"},
        lookback=20,
        category="buy_pressure",
        aliases=("APB", "apb"),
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


def _force_index(close, volume):
    return qi.ts_diff(close) * volume


def _force_index_ma(close, volume):
    return qi.ema(_force_index(close, volume), span=13)


def _price_vwma_ratio(close, volume):
    return qf.value_ratio(close, qi.vwma(close, volume, window=20), zero_denominator="nan") - 1.0


def _obv_slope(close, volume):
    return qi.obv(close, volume) - qi.ref(qi.obv(close, volume), periods=5)


_MONEY_FLOW_FACTORS = (
    parameterized_spec(
        name="force_index",
        function=_force_index,
        inputs={"close": "daily.close", "volume": "daily.volume"},
        category="volume",
        aliases=("FORCE_INDEX",),
    ),
    parameterized_spec(
        name="force_index_ma",
        function=_force_index_ma,
        inputs={"close": "daily.close", "volume": "daily.volume"},
        lookback=13,
        category="volume",
        aliases=("FORCE_INDEX_MA",),
    ),
    parameterized_spec(
        name="price_vwma_ratio",
        function=_price_vwma_ratio,
        inputs={"close": "daily.close", "volume": "daily.volume"},
        lookback=20,
        category="volume",
        aliases=("PRICE_VWMA_RATIO",),
    ),
    parameterized_spec(
        name="obv_slope",
        function=_obv_slope,
        inputs={"close": "daily.close", "volume": "daily.volume"},
        lookback=5,
        category="volume",
        aliases=("OBV_SLOPE",),
    ),
)


def _davol(volume, *, short_window: int):
    return qf.value_ratio(
        qi.ma(volume, window=short_window),
        qi.ma(volume, window=120),
        zero_denominator="nan",
    )


_DAVOL_FACTORS = tuple(
    parameterized_spec(
        name=f"davol_{window}",
        function=_davol,
        inputs={"volume": "daily.volume"},
        params={"short_window": window},
        lookback=120,
        category="volume",
        aliases=(f"DAVOL{window}", f"davol{window}"),
    )
    for window in (5, 10, 20)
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
    denominator = qi.ts_sum((previous - low).clip(lower=0.0).replace(0, 1e-12), window=26)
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


def _vr(close, volume):
    previous = qi.ref(close, periods=1)
    up = (close > previous).astype(float) * volume
    down = (close < previous).astype(float) * volume
    flat = (close == previous).astype(float) * volume
    numerator = qi.ts_sum(up, window=26) + 0.5 * qi.ts_sum(flat, window=26)
    denominator = qi.ts_sum(down, window=26) + 0.5 * qi.ts_sum(flat, window=26)
    return qf.value_ratio(numerator, denominator, zero_denominator="nan") * 100.0


def _wvad(high, low, open_, close, volume):
    hl = (high - low).replace(0, np.nan)
    return qi.ts_sum((close - open_) / hl * volume, window=6)


def _mawvad(high, low, open_, close, volume):
    return qi.ma(_wvad(high, low, open_, close, volume), window=6)


def _vdiff(volume):
    return qi.ema(volume, span=12) - qi.ema(volume, span=26)


def _vdea(volume):
    return qi.ema(_vdiff(volume), span=9)


def _vmacd(volume):
    return _vdiff(volume) - _vdea(volume)


_VOLUME_SENTIMENT_FACTORS = (
    parameterized_spec(
        name="vr",
        function=_vr,
        inputs={"close": "daily.close", "volume": "daily.volume"},
        lookback=26,
        category="sentiment",
        aliases=("VR", "volume_ratio"),
    ),
    parameterized_spec(
        name="wvad",
        function=_wvad,
        inputs={
            "high": "daily.high",
            "low": "daily.low",
            "open_": "daily.open",
            "close": "daily.close",
            "volume": "daily.volume",
        },
        lookback=6,
        category="volume",
        aliases=("WVAD",),
    ),
    parameterized_spec(
        name="mawvad",
        function=_mawvad,
        inputs={
            "high": "daily.high",
            "low": "daily.low",
            "open_": "daily.open",
            "close": "daily.close",
            "volume": "daily.volume",
        },
        lookback=11,
        category="volume",
        aliases=("MAWVAD",),
    ),
    parameterized_spec(
        name="vdiff",
        function=_vdiff,
        inputs={"volume": "daily.volume"},
        lookback=26,
        category="volume",
        aliases=("VDIFF",),
    ),
    parameterized_spec(
        name="vdea",
        function=_vdea,
        inputs={"volume": "daily.volume"},
        lookback=26,
        category="volume",
        aliases=("VDEA",),
    ),
    parameterized_spec(
        name="vmacd",
        function=_vmacd,
        inputs={"volume": "daily.volume"},
        lookback=26,
        category="volume",
        aliases=("VMACD",),
    ),
)


def _aroon_component(series, *, window: int, high: bool):
    position = qi.ts_argmax(series, window=window) if high else qi.ts_argmin(series, window=window)
    result = (position + 1.0) / window * 100.0
    result.iloc[: max(0, window - 1)] = np.nan
    return result


def _mass(high, low):
    ema1 = qi.ema(high - low, span=9)
    ema2 = qi.ema(ema1, span=9)
    return qi.ts_sum(qf.value_ratio(ema1, ema2, zero_denominator="zero"), window=25)


def _bbic(close):
    bbi = (qi.ma(close, window=3) + qi.ma(close, window=6) + qi.ma(close, window=12) + qi.ma(close, window=24)) / 4.0
    return qf.value_ratio(bbi, close, zero_denominator="nan").clip(lower=-20.0, upper=20.0)


def _bear_power(low, close):
    return qf.value_ratio(low - qi.ema(close, span=13), close, zero_denominator="nan")


def _bull_power(high, close):
    return qf.value_ratio(high - qi.ema(close, span=13), close, zero_denominator="nan")


def _price_ma(close, *, window: int):
    return qf.value_ratio(close, qi.ma(close, window=window), zero_denominator="nan") - 1.0


def _vpt(close, volume, *, window: int | None = None):
    vpt = (close / qi.ref(close, periods=1) - 1.0) * volume
    return vpt if window is None else qi.ma(vpt, window=window)


def _volume_1m(volume, close):
    returns = close / qi.ref(close, periods=1) - 1.0
    return qf.value_ratio(volume, qi.ma(volume, window=20), zero_denominator="nan") * (
        qi.ts_sum(returns, window=20) / 20.0
    )


def _trix(close, *, span: int):
    tr1 = qi.ema(close, span=span)
    tr2 = qi.ema(tr1, span=span)
    tr3 = qi.ema(tr2, span=span)
    previous = qi.ref(tr3, periods=1).mask(qi.ref(tr3, periods=1).abs() < 1e-10)
    return (tr3 - qi.ref(tr3, periods=1)) / previous * 100.0


def _rank_1m(close):
    return 1.0 - qf.cross_rank(qf.momentum(close, window=20))


_MOMENTUM_EXTRA_FACTORS = (
    parameterized_spec(
        name="aroon_up_25",
        function=_aroon_component,
        inputs={"series": "daily.high"},
        params={"window": 25, "high": True},
        lookback=25,
        category="momentum",
        aliases=("AROON_UP_25", "aroon_up_25"),
    ),
    parameterized_spec(
        name="aroon_down_25",
        function=_aroon_component,
        inputs={"series": "daily.low"},
        params={"window": 25, "high": False},
        lookback=25,
        category="momentum",
        aliases=("AROON_DOWN_25", "aroon_down_25"),
    ),
    parameterized_spec(
        name="mass",
        function=_mass,
        inputs={"high": "daily.high", "low": "daily.low"},
        lookback=25,
        category="momentum",
        aliases=("MASS",),
    ),
    parameterized_spec(
        name="bbic",
        function=_bbic,
        inputs={"close": "daily.close"},
        lookback=24,
        category="momentum",
        aliases=("BBIC",),
    ),
    parameterized_spec(
        name="bear_power",
        function=_bear_power,
        inputs={"low": "daily.low", "close": "daily.close"},
        lookback=13,
        category="momentum",
        aliases=("BEAR_POWER",),
    ),
    parameterized_spec(
        name="bull_power",
        function=_bull_power,
        inputs={"high": "daily.high", "close": "daily.close"},
        lookback=13,
        category="momentum",
        aliases=("BULL_POWER",),
    ),
    *tuple(
        parameterized_spec(
            name=f"price_{label}",
            function=_price_ma,
            inputs={"close": "daily.close"},
            params={"window": window},
            lookback=window,
            category="momentum",
            aliases=(f"PRICE_{label.upper()}",),
        )
        for label, window in (("1m", 21), ("3m", 61), ("1y", 250))
    ),
    parameterized_spec(
        name="single_day_vpt",
        function=_vpt,
        inputs={"close": "daily.close", "volume": "daily.volume"},
        category="momentum",
        aliases=("VPT",),
    ),
    *tuple(
        parameterized_spec(
            name=f"single_day_vpt_{window}",
            function=_vpt,
            inputs={"close": "daily.close", "volume": "daily.volume"},
            params={"window": window},
            lookback=window,
            category="momentum",
            aliases=(f"VPT{window}",),
        )
        for window in (6, 12)
    ),
    parameterized_spec(
        name="volume_1m",
        function=_volume_1m,
        inputs={"volume": "daily.volume", "close": "daily.close"},
        lookback=20,
        category="momentum",
        aliases=("VOLUME_1M",),
    ),
    *tuple(
        parameterized_spec(
            name=f"trix_{span}",
            function=_trix,
            inputs={"close": "daily.close"},
            params={"span": span},
            lookback=span,
            category="momentum",
            aliases=(f"TRIX{span}",),
        )
        for span in (5, 10)
    ),
    parameterized_spec(
        name="rank_1m",
        function=_rank_1m,
        inputs={"close": "daily.close"},
        lookback=20,
        category="cross_sectional",
        aliases=("RANK_1M", "Rank1M"),
        description="Cross-sectional reverse rank of 20-day return.",
    ),
    parameterized_spec(
        name="reverse_1m",
        function=qf.momentum,
        inputs={"close": "daily.close"},
        params={"window": 20},
        lookback=20,
        category="momentum",
        aliases=("REVERSE_1M",),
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
    ret = close / qi.ref(close, periods=5) - 1.0
    lagged = qi.ref(turnover, periods=5)
    result = qi.ts_corr(ret, lagged, window=20)
    result.iloc[:12] = 0.0
    return result.fillna(0.0)


def _defense_amihud(close, amount):
    returns = (close / qi.ref(close, periods=1) - 1.0).abs()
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
            aliases=(f"STREAK_{direction.upper()}_{window}", f"sent_streak_{direction}_{window}"),
        )
        for direction in ("up", "down")
        for window in (3, 5, 10)
    ),
)


def _strict_corr(x, y, *, window: int):
    """Legacy qlib alpha correlation uses a full rolling window."""

    result = qi.ts_corr(x, y, window=window).copy()
    result.iloc[: max(0, window - 1)] = np.nan
    return result


def _strict_cov(x, y, *, window: int):
    result = qi.ts_cov(x, y, window=window).copy()
    result.iloc[: max(0, window - 1)] = np.nan
    return result


def _alpha101_009(close):
    delta = qi.ts_diff(close, periods=1)
    minimum = qi.lowest(delta, window=5)
    maximum = qi.highest(delta, window=5)
    return delta.where((minimum > 0) | (maximum < 0), -delta)


def _alpha101_034(close):
    returns = _simple_returns(close)
    mean = qi.ts_sum(returns, window=20) / 20.0
    std = qi.ts_std(returns, window=20)
    return mean / std.mask(std == 0)


def _alpha101_052(high, low):
    midpoint = (high + low) / 2.0
    delta = midpoint - qi.ref(midpoint, periods=1)
    denominator = (high + low).mask((high + low) == 0)
    term = delta * 20.0 / denominator
    return qi.ts_sum(term, window=20)


def _alpha101_053(open_, close):
    gap = (1.0 - open_ / close.mask(close == 0)) ** 2
    return -qi.ts_diff(gap, periods=3)


def _alpha101_038(open_, close):
    return qi.ts_rank(open_, window=15) * (close - open_)


def _alpha101_039(close, volume):
    return qi.ts_rank(volume, window=19) * (1.0 - qi.ts_rank(close, window=19))


def _alpha101_050(close):
    delta = qi.ts_diff(close, periods=4)
    return qi.ts_rank(delta.abs() / close.mask(close == 0), window=18)


def _alpha101_051(open_, close):
    return qi.ts_rank(close - open_, window=12)


def _alpha101_055(close):
    delta = qi.ts_diff(close, periods=12)
    return qi.ts_rank(delta.abs() / close.mask(close == 0), window=12)


def _alpha101_058(close):
    return qi.ts_rank(qi.ts_diff(close, periods=5).abs(), window=7)


def _alpha101_060(close, volume):
    return -_strict_corr(qi.ts_rank(close, window=7), qi.ts_rank(volume, window=7), window=7)


def _alpha101_061(open_, close):
    return qi.ts_rank(open_, window=10) * qi.ts_rank(qi.ts_diff(close, periods=5).abs(), window=5)


def _alpha101_064(close):
    delta = qi.ts_diff(close, periods=7)
    return np.sign(delta) * qi.ts_rank(delta.abs(), window=10)


def _alpha101_063(close):
    return np.sign(qi.ts_diff(close, periods=3)) * qi.ts_rank(
        qi.ts_diff(close, periods=10).abs() / close.mask(close == 0), window=10
    )


def _alpha101_rank_pair(close, open_, volume, *, window: int, volume_first: bool, negative: bool):
    price_ratio = close / open_.mask(open_ == 0)
    volume_ratio = volume / qi.ma(volume, window=20).mask(qi.ma(volume, window=20) == 0)
    price_rank = qi.ts_rank(price_ratio, window=window)
    volume_rank = qi.ts_rank(volume_ratio, window=window)
    result = volume_rank * price_rank if volume_first else price_rank * volume_rank
    return -result if negative else result


def _expanding_rank(series):
    return series.expanding().rank(pct=True)


def _alpha101_045(open_, close):
    return _expanding_rank(qi.ts_diff(close, periods=4).abs()) * (close - open_)


def _alpha101_047(open_, close):
    return _expanding_rank(1.0 / close.mask(close == 0)) * (close - open_)


def _alpha101_048(close):
    return qi.highest(_expanding_rank(qi.ts_diff(close, periods=3).abs()), window=4)


def _alpha101_062(close, volume):
    price = _expanding_rank((qi.ts_sum(close, window=7) / close.mask(close == 0)).abs())
    vol = _expanding_rank(qi.ts_rank(volume, window=9))
    return price * (1.0 - vol)


def _alpha101_065(close):
    delta = qi.ts_diff(close, periods=7)
    inner = qi.lowest(_expanding_rank(delta.abs()), window=3)
    return np.sign(delta) * qi.ts_rank(inner, window=3)


def _alpha101_066(close, volume):
    return -_expanding_rank(qi.ts_rank(close, window=5)) * qi.ts_rank(
        volume / qi.ma(volume, window=20).mask(qi.ma(volume, window=20) == 0), window=5
    )


def _alpha101_067(open_, close, volume):
    return -_expanding_rank(qi.ts_rank(volume, window=5)) * qi.ts_rank(
        close / open_.mask(open_ == 0), window=5
    )


def _expanding_scale(series, *, target: float = 1.0):
    total = series.abs().fillna(0.0).cumsum()
    return series * target / total.mask(total == 0)


def _alpha101_054(close):
    delta = qi.ts_diff(close, periods=7)
    return np.sign(delta) * qi.lowest(_expanding_rank(delta.abs()), window=3)


def _alpha101_056(close):
    value = (qi.ts_sum(close, window=19) - qi.ts_sum(close, window=20)) / 20.0
    return -_expanding_scale(value)


def _alpha101_057(close):
    first = qi.highest(_expanding_rank(qi.ts_diff(close, periods=5).abs()), window=3)
    second = _expanding_rank(qi.ts_diff(close, periods=7).abs())
    return -(first + second)


def _alpha101_059(open_, close, volume):
    price_rank = _expanding_rank(close / open_.mask(open_ == 0))
    return -qi.ts_rank(volume.abs(), window=20) * (1.0 - price_rank)


def _alpha101_024(high, low, close):
    return -qi.ts_rank(qi.ref(high - low, periods=15), window=20) * np.sign(
        qi.ts_diff(close, periods=13)
    )


def _alpha101_026(open_, volume, close):
    return -_expanding_rank(qi.ts_diff(close, periods=3)) * _strict_corr(
        open_, volume, window=10
    )


def _alpha101_028(open_, volume):
    return -_strict_corr(_expanding_rank(open_), _expanding_rank(volume), window=7)


def _alpha101_031(close):
    return _expanding_rank(qi.ref(close, periods=5)) * qi.ts_diff(close, periods=20)


def _alpha101_036(close):
    return qi.ts_rank(close, window=13) * qi.ts_diff(close, periods=3).abs()


def _alpha101_043(open_, close):
    highest = qi.highest(close, window=6)
    lowest = qi.lowest(close, window=6)
    ratio = (close - highest) / (highest - lowest).mask(highest == lowest)
    return np.sign(_expanding_rank(ratio)) * (close - open_)


def _alpha101_025(close):
    returns = close / qi.ref(close, periods=1).mask(qi.ref(close, periods=1) == 0) - 1.0
    value = qi.ts_sum(qi.ref(returns, periods=10), window=10)
    return -_expanding_rank(_expanding_rank(value))


def _alpha101_027(high, low, volume):
    price = _expanding_rank(qi.ref(high - low, periods=9))
    vol = _expanding_rank(qi.ts_rank(volume, window=3))
    return -(price**vol)


def _alpha101_029(open_, close, volume):
    value = qi.ts_sum(close - open_, window=4) / qi.ref(volume, periods=4).mask(
        qi.ref(volume, periods=4) == 0
    )
    return _expanding_rank(value)


def _alpha101_032(open_, close):
    return _expanding_rank(qi.ts_rank(open_, window=10)) * _expanding_rank(
        qi.ts_diff(close, periods=3).abs()
    )


def _alpha101_037(high, low, close):
    highest = qi.highest(close, window=9)
    lowest = qi.lowest(close, window=9)
    range_ratio = (close - highest) / (highest - lowest).mask(highest == lowest)
    scaled = _expanding_scale(high, target=6.0)
    value = 1.0 - _expanding_rank(range_ratio) - _expanding_rank(qi.ts_diff(close, periods=3)) + np.sign(scaled)
    return -value


def _alpha101_042(open_, close):
    max_oc = qi.highest(open_ - close, window=3)
    rank = _expanding_rank(max_oc)
    return rank * rank


def _alpha101_005(close):
    return -qi.ts_rank(qi.ts_diff(close, periods=3).abs(), window=6)


def _alpha101_008(high, low, close, volume):
    hl_ratio = (high - low) / (close / volume.mask(volume == 0)).mask(close == 0)
    hl_ratio = hl_ratio / qi.ma(close, window=5)
    return -qi.ts_rank(qi.ref(hl_ratio, periods=2), window=8)


def _alpha101_010(close):
    delta = qi.ts_diff(close, periods=1)
    minimum = qi.lowest(delta, window=4)
    maximum = qi.highest(delta, window=4)
    inner = delta.where((minimum > 0) | (maximum < 0), -delta)
    return _expanding_rank(inner)


def _alpha101_011(close, volume):
    returns = close / qi.ref(close, periods=1).mask(qi.ref(close, periods=1) == 0) - 1.0
    return qi.ts_rank(volume, window=32) * (1.0 - qi.ts_rank(close, window=32)) * (1.0 - qi.ts_rank(returns, window=32))


def _alpha101_012(high, low, close):
    ratio = (high - low) / qi.ma(close, window=5)
    return -qi.ts_rank(qi.ref(ratio, periods=2), window=8)


def _alpha101_017(close):
    return -qi.highest(_expanding_rank(qi.ts_diff(close, periods=4).abs()), window=4)


def _alpha101_018(high, low, close):
    value = qi.highest((high * low).pow(0.5) - close, window=16)
    return -_expanding_rank(value)


def _alpha101_020(open_, close):
    return -_expanding_rank(open_ - qi.ref(close, periods=4))


def _alpha101_022(high, close):
    return -_expanding_rank(high - qi.ma(close, window=2)) * _expanding_rank(high - close)


def _alpha101_023(close):
    returns = close / qi.ref(close, periods=1).mask(qi.ref(close, periods=1) == 0) - 1.0
    return _expanding_rank(-returns) ** 3 - _expanding_rank(close)


def _alpha101_013(close, volume):
    covariance = _strict_cov(_expanding_rank(close), _expanding_rank(volume), window=6)
    return -_expanding_rank(covariance)


def _alpha101_014(high, volume):
    return -_strict_corr(_expanding_rank(high), _expanding_rank(volume), window=18)


def _alpha101_015(close):
    return -qi.ts_rank(_expanding_rank(qi.ma(close, window=50)), window=47)


def _alpha101_019(close):
    left = _expanding_rank(qi.ts_diff(close, periods=7))
    right = _expanding_rank(qi.ts_rank(qi.ref(close, periods=37), window=5))
    return -(left**right)


def _alpha101_033(open_, close):
    first = _expanding_scale(_expanding_scale(close, target=2.0), target=1.0)
    second = _expanding_scale(_expanding_scale(open_, target=2.0), target=1.0)
    value = 1.5 * first + _expanding_rank(qi.ts_diff(close, periods=16).abs()) + 0.5 * second - 3.0 * qi.lowest(close, window=4)
    return -value


def _alpha101_035(open_, close):
    ratio = qi.ts_diff(close, periods=12).abs() / open_.mask(open_ == 0)
    return _expanding_rank(qi.ts_rank(ratio, window=20)) * np.sign(qi.ts_diff(close, periods=12))


def _alpha101_049(volume):
    ratio = volume.abs() / qi.ma(volume.abs(), window=20).mask(qi.ma(volume.abs(), window=20) == 0)
    return qi.ts_rank(ratio, window=20)


def _alpha191_012(high, low, close):
    return (high * low).pow(0.5) - (high + low + close) / 3.0


def _alpha191_013(close):
    return qi.ts_diff(close, periods=5)


def _alpha191_014(open_, close):
    previous = qi.ref(close, periods=1)
    return open_ / previous.mask(previous == 0) - 1.0


def _alpha191_017(close):
    previous = qi.ref(close, periods=5)
    return close / previous.mask(previous == 0)


def _alpha191_018(close):
    previous = qi.ref(close, periods=5)
    delta = close - previous
    negative = delta / previous.mask(previous == 0)
    positive = delta / close.mask(close == 0)
    return negative.where(close < previous, positive.where(close != previous, 0.0))


def _alpha191_019(close):
    previous = qi.ref(close, periods=6)
    return qi.ts_diff(close, periods=6) / previous.mask(previous == 0) * 100.0


def _alpha191_027(close, volume):
    previous = qi.ref(close, periods=6)
    return qi.ts_diff(close, periods=6) / previous.mask(previous == 0) * volume


def _alpha191_029(close):
    mean = qi.ma(close, window=12)
    return (close - mean) / mean.mask(mean == 0) * 100.0


def _alpha191_002(high, low, close):
    x = ((close - low) - (high - close)) / (high - low).mask(high == low)
    return -qi.ts_diff(x, periods=1)


def _alpha191_004(close, volume):
    mean8 = qi.ma(close, window=8)
    mean2 = qi.ma(close, window=2)
    std8 = qi.ts_std(close, window=8)
    vol_ratio = volume / qi.ma(volume, window=20).mask(qi.ma(volume, window=20) == 0)
    cond1 = (mean8 + std8) < mean2
    cond2 = mean2 < (mean8 - std8)
    cond3 = vol_ratio >= 1.0
    # Legacy ternary semantics: cond1 -> -1, then cond2/cond3 -> +1, else -1.
    result = pd.DataFrame(-1.0, index=cond1.index, columns=cond1.columns)
    result = result.mask((~cond1) & (cond2 | cond3), 1.0)
    return result


def _alpha191_005(high, volume):
    corr = _strict_corr(qi.ts_rank(volume, window=5), qi.ts_rank(high, window=5), window=5)
    return -corr.where(corr >= 3.0, 3.0)


def _alpha191_006(open_, high):
    return -_expanding_rank(np.sign(qi.ts_diff(open_ * 0.85 + high * 0.15, periods=4)))


def _alpha191_008(high, low, close):
    vw = (high + low + close) / 3.0
    return -_expanding_rank(qi.ts_diff((high + low) / 2.0 * 0.2 + vw * 0.8, periods=4))


def _alpha191_010(close):
    returns = close / qi.ref(close, periods=1).mask(qi.ref(close, periods=1) == 0) - 1.0
    # The positive branch uses the raw close (not the return), matching the
    # legacy expression ``(RET < 0) ? Std(RET,20) : Close``.
    # ``Series.where(ret < 0, close)`` treats the first NaN return as the
    # false branch (close), matching the legacy ternary helper.
    x = qi.ts_std(returns, window=20).where(returns < 0, close)
    x = x**2
    return _expanding_rank(qi.highest(x, window=5))


def _alpha191_022(close):
    delta = qi.ts_diff(close, periods=5)
    # Chinese SMA(X, N, 1) is the recurrence alpha=1/N, equivalent to an
    # adjust=False EMA with span=2N-1.
    return qi.ema(delta, span=9)


def _alpha191_020(close):
    return qi.ts_slope(qi.ma(close, window=6), window=6)


def _alpha191_033(close):
    return qi.ma(close, window=12) / close.mask(close == 0)


def _alpha191_039(close, volume):
    previous = qi.ref(close, periods=1)
    up_volume = volume.where(close > previous, 0.0)
    down_volume = volume.where(close <= previous, 0.0)
    return qi.ts_sum(up_volume, window=26) / qi.ts_sum(down_volume, window=26).mask(
        qi.ts_sum(down_volume, window=26) == 0
    ) * 100.0


def _alpha191_040(high, low, close):
    # Legacy vwap() falls back to the typical price when amount is absent.
    vw = (high + low + close) / 3.0
    return -_expanding_rank(qi.highest(qi.ts_diff(vw, periods=3), window=5))


def _alpha191_045(close):
    return (
        qi.ma(close, window=3)
        + qi.ma(close, window=6)
        + qi.ma(close, window=12)
        + qi.ma(close, window=24)
    ) / (4.0 * close.mask(close == 0))


def _sma_wilder(panel, *, window: int):
    return qi.ema(panel, span=2 * window - 1)


def _alpha191_046(high, low, close):
    highest = qi.highest(high, window=6)
    lowest = qi.lowest(low, window=6)
    stoch = (highest - close) / (highest - lowest).mask((highest - lowest) == 0) * 100.0
    return _sma_wilder(stoch, window=9)


def _alpha191_047(close, volume):
    sign_sum = np.sign(qi.ts_diff(close, periods=1)) + np.sign(close - qi.ref(close, periods=2)) + np.sign(close - qi.ref(close, periods=3))
    return -_expanding_rank(sign_sum) * qi.ts_sum(volume, window=5) / qi.ts_sum(volume, window=20).mask(qi.ts_sum(volume, window=20) == 0)


def _alpha191_048(high, low):
    high_delta = qi.ts_diff(high, periods=1)
    low_delta = qi.ts_diff(low, periods=1)
    total = high + low
    previous = qi.ref(total, periods=1)
    magnitude = np.maximum(high_delta.abs(), low_delta.abs())
    up = magnitude.where(total < previous, 0.0)
    down = magnitude.where(total > previous, 0.0)
    valid = total.notna() & previous.notna()
    up = up.where(valid)
    down = down.where(valid)
    return qi.ts_sum(up, window=12) / (qi.ts_sum(up, window=12) + qi.ts_sum(down, window=12)).mask(
        (qi.ts_sum(up, window=12) + qi.ts_sum(down, window=12)) == 0
    )


def _alpha191_049(high, low):
    high_delta = qi.ts_diff(high, periods=1)
    low_delta = qi.ts_diff(low, periods=1)
    total = high + low
    previous = qi.ref(total, periods=1)
    magnitude = np.maximum(high_delta.abs(), low_delta.abs())
    up = magnitude.where(total < previous, 0.0)
    down = magnitude.where(total > previous, 0.0)
    valid = total.notna() & previous.notna()
    up = up.where(valid)
    down = down.where(valid)
    return (qi.ts_sum(down, window=12) - qi.ts_sum(up, window=12)) / (
        qi.ts_sum(up, window=12) + qi.ts_sum(down, window=12)
    ).mask((qi.ts_sum(up, window=12) + qi.ts_sum(down, window=12)) == 0)


def _alpha191_050(high, low, close):
    typical = (high + low + close) / 3.0
    previous = qi.ref(typical, periods=1)
    upper = qi.ts_sum((high - previous).clip(lower=0.0), window=26)
    lower = qi.ts_sum((previous - low).clip(lower=0.0), window=26)
    return upper / lower.mask(lower == 0) * 100.0


def _alpha191_051(close):
    up = close > qi.ref(close, periods=1)
    return qi.ts_count(up, window=12, min_periods=12) / 12.0 * 100.0


def _alpha191_055(high, low, close):
    lowest = qi.lowest(low, window=9)
    highest = qi.highest(high, window=9)
    stoch = (close - lowest) / (highest - lowest).mask((highest - lowest) == 0) * 100.0
    return _sma_wilder(stoch, window=3)


def _alpha191_056(close):
    up = close > qi.ref(close, periods=1)
    return qi.ts_count(up, window=20, min_periods=20) / 20.0 * 100.0


def _alpha191_057(high, low, close, volume):
    return qi.ts_sum(((close - low) - (high - close)) / (high - low).mask(high == low) * volume, window=20)


def _alpha191_059(high, volume):
    return -_strict_corr(high, _expanding_rank(volume), window=5)


def _alpha191_060(close):
    delta = qi.ts_diff(close, periods=1)
    return _sma_wilder(delta.clip(lower=0.0), window=6) / _sma_wilder(delta.abs(), window=6) * 100.0


def _alpha191_062(close):
    return qi.ma(close, window=6) / close.mask(close == 0)


def _alpha191_063(close):
    mean = qi.ma(close, window=6)
    return (close - mean) / mean.mask(mean == 0) * 100.0


def _alpha191_064(close):
    delta = qi.ts_diff(close, periods=1)
    return _sma_wilder(delta.clip(lower=0.0), window=24) / _sma_wilder(delta.abs(), window=24) * 100.0


def _alpha191_065(high, low, volume):
    hl2 = (high + low) / 2.0
    previous_hl2 = (qi.ref(high, periods=1) + qi.ref(low, periods=1)) / 2.0
    value = (hl2 - previous_hl2) * (high - low) / volume.mask(volume == 0)
    # SMA(X, 15, 2) has alpha=2/15, equivalent to EMA span=14.
    return qi.ema(value, span=14)


def _alpha191_066(open_, high, low):
    previous_high = qi.ref(high, periods=1)
    previous_low = qi.ref(low, periods=1)
    dtm = (high - previous_high).clip(lower=0.0).where(high > previous_high, (high - open_).clip(lower=0.0))
    dbm = (previous_low - low).clip(lower=0.0).where(low < previous_low, (open_ - low).clip(lower=0.0))
    sum_dtm = qi.ts_sum(dtm, window=20)
    sum_dbm = qi.ts_sum(dbm, window=20)
    ratio_dtm = (sum_dtm - sum_dbm) / sum_dtm.mask(sum_dtm == 0)
    ratio_dbm = (sum_dtm - sum_dbm) / sum_dbm.mask(sum_dbm == 0)
    result = ratio_dbm.mask(sum_dtm == sum_dbm, 0.0)
    return result.mask(sum_dtm > sum_dbm, ratio_dtm)


def _alpha191_067(amount):
    return qi.ts_std(amount, window=6)


def _alpha191_068(close):
    mean = qi.ma(close, window=24)
    return (close - mean) / mean.mask(mean == 0) * 100.0


def _alpha191_076(close):
    delta = qi.ts_diff(close, periods=1)
    return _sma_wilder(delta.clip(lower=0.0), window=12) / _sma_wilder(delta.abs(), window=12) * 100.0


def _alpha191_077(volume):
    previous = qi.ref(volume, periods=5)
    return (volume - previous) / previous.mask(previous == 0) * 100.0


def _alpha191_084(volume):
    return qi.ema(volume, span=20)


def _alpha191_085(close):
    previous = qi.ref(close, periods=20)
    return (close - previous) / previous.mask(previous == 0) * 100.0


def _alpha191_092(close, volume):
    return qi.ts_std(close * volume, window=20)


def _alpha191_094(volume):
    return qi.ts_std(volume, window=10)


def _alpha191_097(volume):
    return qi.ts_std(volume, window=20)


def _alpha191_069(high, low, close):
    highest = qi.highest(high, window=6)
    lowest = qi.lowest(low, window=6)
    stoch = (highest - close) / (highest - lowest).mask((highest - lowest) == 0) * 100.0
    return _sma_wilder(stoch, window=15)


def _alpha191_078(volume):
    return qi.ema(volume, span=20)


def _alpha191_079(high, low, close):
    highest = qi.highest(high, window=6)
    lowest = qi.lowest(low, window=6)
    stoch = (highest - close) / (highest - lowest).mask((highest - lowest) == 0) * 100.0
    return _sma_wilder(stoch, window=20)


def _alpha191_081(close, volume):
    previous = qi.ref(close, periods=1)
    up = close > previous
    down = close < previous
    return qi.ts_sum(volume.where(up, (-volume).where(down, 0.0)), window=20)


def _alpha191_086(close):
    diff = qi.ema(close, span=12) - qi.ema(close, span=26)
    return 2.0 * (diff - qi.ema(diff, span=9))


def _alpha191_091(close, volume):
    previous = qi.ref(close, periods=1)
    net = volume.where(close > previous, (-volume).where(close < previous, 0.0))
    return qi.ts_sum(net, window=30)


def _alpha191_093(high, low, close):
    lowest = qi.lowest(low, window=9)
    highest = qi.highest(high, window=9)
    stoch = (close - lowest) / (highest - lowest).mask((highest - lowest) == 0) * 100.0
    return _sma_wilder(_sma_wilder(stoch, window=3), window=3)


def _alpha191_099(volume):
    delta = qi.ts_diff(volume, periods=1)
    return _sma_wilder(delta.clip(lower=0.0), window=6) / _sma_wilder(delta.abs(), window=6) * 100.0


def _alpha191_100(low):
    days_since_low = qi.ts_argmin(low, window=20)
    result = (20.0 - days_since_low) / 20.0 * 100.0
    result.iloc[:19] = np.nan
    return result


def _alpha191_103(close):
    return close - qi.ref(close, periods=20)


def _alpha191_115(open_, high, low):
    return qi.ts_sum(high - open_, window=20) / qi.ts_sum(open_ - low, window=20).mask(
        qi.ts_sum(open_ - low, window=20) == 0
    ) * 100.0


def _alpha191_117(high, low, close):
    vw = (high + low + close) / 3.0
    return _expanding_rank(vw - close) / _expanding_rank(vw + close)


def _alpha191_123(high, low, close):
    return (close + high + low) / 3.0


def _alpha191_126(close):
    delta = qi.ts_diff(close, periods=1)
    return qi.ts_sum(delta.abs().where(delta < 0, 0.0), window=12)


def _alpha191_129(close, volume):
    return qi.ma(close * volume, window=20)


def _alpha191_131(close, volume):
    previous = qi.ref(close, periods=12)
    return (close - previous) / previous.mask(previous == 0) * volume


def _alpha191_136(open_, volume):
    return -_strict_corr(open_, volume, window=10)


def _alpha191_138(high, volume):
    corr = _strict_corr(_expanding_rank(high), _expanding_rank(qi.ma(volume, window=15)), window=9)
    corr.iloc[:22] = np.nan
    return -_expanding_rank(corr)


def _alpha191_142(volume):
    mean9 = qi.ma(volume, window=9)
    mean26 = qi.ma(volume, window=26)
    mean12 = qi.ma(volume, window=12)
    return (mean9 - mean26) / mean12.mask(mean12 == 0) * 100.0


def _alpha191_147(high, low, close, volume):
    return (close + high + low) / 3.0 * volume


def _alpha191_148(close):
    return _sma_wilder(qi.ts_diff(close, periods=20), window=20)


def _alpha191_150(close):
    return (qi.ma(close, window=3) + qi.ma(close, window=6) + qi.ma(close, window=12) + qi.ma(close, window=24)) / 4.0


def _alpha191_152(volume):
    fast = qi.ema(volume, span=12)
    slow = qi.ema(volume, span=26)
    diff = fast - slow
    return diff - qi.ema(diff, span=9)


def _alpha191_155(high, low, close):
    mean_close = qi.ema(close, span=14)
    return ((high - mean_close) - (low - mean_close)) / close.mask(close == 0)


def _alpha191_158(high, low, close):
    previous = qi.ref(close, periods=1)
    true_range = np.maximum(np.maximum(high - low, (previous - high).abs()), (previous - low).abs())
    return qi.ma(true_range, window=12)


def _alpha191_164(close):
    delta = qi.ts_diff(close, periods=1)
    positive = delta.where(delta > 0, 0.0).fillna(0.0)
    return qi.ts_sum(positive, window=12)


def _alpha191_165(high, low, close):
    previous = qi.ref(close, periods=1)
    true_range = np.maximum(np.maximum(high - low, (previous - high).abs()), (previous - low).abs())
    return qi.ma(true_range, window=20)


def _alpha191_166(volume):
    mean20 = qi.ma(volume, window=20)
    return -volume / mean20.mask(mean20 == 0)


def _alpha191_173(high, low, close):
    previous = qi.ref(close, periods=1)
    true_range = np.maximum(np.maximum(high - low, (previous - high).abs()), (previous - low).abs())
    return qi.ma(true_range, window=6)


def _alpha191_175(high):
    return (20.0 - qi.highest(high, window=20)) * 100.0 / 20.0


def _alpha191_176(close, volume):
    previous = qi.ref(close, periods=1)
    return (close - previous) / previous.mask(previous == 0) * volume


def _alpha191_184(open_, close):
    return _expanding_rank(-((1.0 - open_ / close.mask(close == 0)) ** 2))


def _alpha191_186(open_, high):
    previous = qi.ref(open_, periods=1)
    condition = open_ <= previous
    range_value = np.maximum(high - open_, open_ - previous)
    return qi.ts_sum(range_value.where(condition.notna() & ~condition, 0.0), window=20)


def _alpha191_187(high, low):
    hl = high - low
    mean_hl = qi.ema(hl, span=10)
    return (hl - mean_hl) / mean_hl.mask(mean_hl == 0) * 100.0


def _alpha191_188(close):
    mean6 = qi.ma(close, window=6)
    return qi.ma((close - mean6).abs(), window=6)


def _alpha191_190(high, low, close, volume):
    result = _strict_corr(qi.ma(volume, window=20), low, window=5) + (high + low) / 2.0 - close
    # The nested 20-day mean contributes 19 leading NaNs before the 5-day
    # correlation can produce its first value.
    result.iloc[:23] = np.nan
    return result


def _alpha191_191(close):
    value = _sma_wilder(qi.ts_diff(close, periods=20), window=20)
    value = _sma_wilder(value, window=20)
    value = _sma_wilder(value, window=20)
    return value - qi.ref(value, periods=1)


def _alpha191_001(high, low, close):
    previous = qi.ref(close, periods=1)
    lower = np.minimum(low, previous)
    upper = np.maximum(high, previous)
    value = (close - lower).where(close > previous, (close - upper).where(close < previous, 0.0))
    value = value.where(previous.notna())
    return qi.ts_sum(value, window=6, min_periods=5)


def _alpha191_003(high, low, close):
    return _alpha191_001(high, low, close)


def _alpha191_007(high, low, close, volume):
    diff = (high + low + close) / 3.0 - close
    return (_expanding_rank(qi.highest(diff, window=3)) + _expanding_rank(qi.lowest(diff, window=3))) * _expanding_rank(qi.ts_diff(volume, periods=3))


def _alpha191_009(high, low, volume):
    midpoint_delta = (high + low) / 2.0 - qi.ref((high + low) / 2.0, periods=1)
    value = midpoint_delta * (high - low) / volume.mask(volume == 0)
    return qi.ema(value, span=6)


def _alpha191_011(open_, close, high, low):
    vwap = (high + low + close) / 3.0
    return _expanding_rank(open_ - qi.ma(vwap, window=10)) * (-_expanding_rank((close - vwap).abs()))


def _alpha191_015(high, low, close, volume):
    vwap = (high + low + close) / 3.0
    corr = _strict_corr(qi.ts_rank(volume, window=5), qi.ts_rank(vwap, window=5), window=5)
    return -qi.highest(_expanding_rank(corr), window=5)


def _alpha191_016(high, low, close):
    vwap = (high + low + close) / 3.0
    base = _expanding_rank(vwap - qi.highest(vwap, window=15))
    exponent = qi.ts_diff(close, periods=5)
    return np.sign(base) * (base.abs() ** exponent)


def _alpha191_021(close):
    previous = qi.ref(close, periods=1)
    std20 = qi.ts_std(close, window=20).fillna(0.0)
    up = std20.where(close > previous, 0.0)
    down = std20.where(close <= previous, 0.0)
    numerator = qi.ema(up, span=39)
    denominator = qi.ema(up + down, span=39)
    return numerator / denominator.mask(denominator == 0) * 100.0


def _alpha191_028(close):
    ret = (close - qi.ref(close, periods=1)) / qi.ref(close, periods=1).mask(qi.ref(close, periods=1) == 0)
    return _sma_wilder(ret**2, window=20)


def _alpha191_030(high, volume):
    corr = _strict_corr(_expanding_rank(high), _expanding_rank(volume), window=3)
    return -qi.ts_sum(_expanding_rank(corr), window=3)


def _alpha191_031(high, volume):
    return _alpha191_030(high, volume)


def _alpha191_037(high):
    return (-qi.ts_diff(high, periods=2)).where(qi.ma(high, window=20) < high, 0.0)


def _alpha191_041(high, volume):
    return -_expanding_rank(qi.ts_std(high, window=10)) * _strict_corr(high, volume, window=10)


def _alpha191_042(close, volume):
    previous = qi.ref(close, periods=1)
    net = volume.where(close > previous, (-volume).where(close < previous, 0.0))
    return qi.ts_sum(net, window=6)


def _alpha101_001(close):
    ret = _simple_returns(close)
    std_ret = qi.ts_std(ret, window=20).copy()
    std_ret.iloc[:19] = np.nan
    x = std_ret.where(ret < 0, close) ** 2
    result = _expanding_rank(qi.ts_argmax(x, window=5)) - 0.5
    result.iloc[:4] = np.nan
    return result


def _alpha101_021(close):
    ret = _simple_returns(close)
    std_ret = qi.ts_std(ret, window=20).copy()
    std_ret.iloc[:19] = np.nan
    x = std_ret.where(ret < 0, close) ** 2
    result = -(1.0 - _expanding_rank(qi.ts_argmax(x, window=20)))
    result.iloc[:19] = np.nan
    return result


def _alpha101_044(close, volume):
    corr = _strict_corr(qi.ts_rank(volume, window=10), qi.ts_rank(close, window=10), window=10)
    decayed = qf.decay_linear(corr, window=10)
    result = -_expanding_rank(qi.ts_rank(decayed, window=10))
    result.iloc[:18] = np.nan
    return result


def _alpha101_030(close):
    return -qi.ts_rank(_expanding_rank(close), window=10) * qi.ts_diff(close, periods=5) * _expanding_rank(close / qi.ref(close, periods=5).mask(qi.ref(close, periods=5) == 0) - 1.0)


def _alpha101_046(close):
    delta = qi.ts_diff(close, periods=4)
    return qi.highest(_expanding_rank(delta.abs()), window=5) * np.sign(delta)


def _alpha101_083(high, volume):
    return -_expanding_rank(_strict_cov(_expanding_rank(high), _expanding_rank(volume), window=5))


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
    return result


def _prod_rank(panel):
    return qf.cross_rank(panel).fillna(0.5)


def _prod_mean(panel, window: int):
    total = qi.ts_sum(panel, window=window, min_periods=1)
    count = qi.ts_count(panel.notna(), window=window, min_periods=1)
    return total.div(count.replace(0, np.nan))


def _prod_zscore(panel):
    return qf.cross_zscore(panel, zero_variance="zero")


def _prod_vwap(close, volume, amount):
    del close
    return amount.where(volume > 0).div(volume.where(volume > 0).replace(0, np.nan))


def _prod_amt_std(amount):
    return -_prod_rank(qi.ts_std(amount, window=10, min_periods=1))


def _prod_close_rank_std(close):
    return -_prod_rank(qi.ts_std(_prod_rank(close), window=15, min_periods=1))


def _prod_close_std(close):
    return -_prod_rank(qi.ts_std(close, window=15, min_periods=1))


def _prod_ret_amt_std(close, amount):
    return -_prod_rank(qi.ts_std(close.pct_change(fill_method=None) * amount, window=10, min_periods=1))


def _prod_pv_neg_corr(close, volume):
    return _prod_rank(-qi.ts_corr(close, volume, window=10))


def _prod_delta_pv_neg_corr(close, volume):
    return _prod_rank(-qi.ts_corr(qi.ts_diff(close, periods=5), qi.ts_diff(volume, periods=5), window=15))


def _prod_price_momentum(close, *, positive: bool = False):
    value = qi.ts_diff(close, periods=20)
    return _prod_rank(value if positive else -value)


def _prod_ret_vol(close):
    return _prod_rank(-qi.ts_std(close.pct_change(fill_method=None), window=15, min_periods=1))


def _prod_ret_vol_combo(close, volume):
    ret = close.pct_change(fill_method=None)
    return _prod_rank(-qi.ts_std(ret * volume, window=15, min_periods=1))


def _prod_reversal_5d(close):
    return -_prod_rank(qi.ts_sum(close.pct_change(fill_method=None), window=5, min_periods=1))


def _prod_pv_anomaly_std(close):
    ret = close.pct_change(fill_method=None)
    return -_prod_rank(qi.ts_std(-(_prod_zscore(ret) + _prod_zscore(close)), window=15, min_periods=1))


def _prod_vol_mean_decline(amount):
    adv60 = _prod_mean(amount, 60)
    return -_prod_rank(_prod_mean(adv60, 20) - _prod_mean(adv60, 40))


def _prod_amp_vol_std(close, volume):
    z = _prod_zscore(volume) + _prod_zscore(close)
    return -_prod_rank(qi.ts_std(-z, window=13, min_periods=1))


def _prod_intraday_ret_std(open_, close):
    return -_prod_rank(qi.ts_std(close.div(open_.replace(0, np.nan)) - 1, window=15, min_periods=1))


def _prod_vwap_price_std(close, volume, amount):
    v = _prod_rank(_prod_vwap(close, volume, amount) * close)
    return -_prod_rank(qi.ts_std(v, window=15, min_periods=1))


def _prod_vwap_vol_combo(close, volume, amount):
    vwap = _prod_vwap(close, volume, amount)
    z = _prod_zscore(vwap) + _prod_zscore(volume)
    return -_prod_rank(qi.ts_std(-z, window=13, min_periods=1))


def _prod_rel_volume_momentum(amount, *, positive: bool = False):
    ratio = amount.div(_prod_mean(amount, 20).replace(0, np.nan))
    value = qi.ema(ratio, span=5)
    return _prod_rank(value if positive else -value)


def _prod_vwap_deviation_decay(close, volume, amount):
    ratio = close.div(_prod_vwap(close, volume, amount).replace(0, np.nan))
    return _prod_rank(-qi.ema(ratio, span=5))


def _prod_low_close_var(close):
    return -_prod_rank(qi.ts_std(close, window=20, min_periods=1) ** 2)


def _prod_low_volume_var(volume):
    return -_prod_rank(qi.ts_std(volume, window=20, min_periods=1) ** 2)


def _prod_volume_amplitude(close, amount):
    z = _prod_zscore(amount) + _prod_zscore(close)
    return -_prod_rank(qi.ts_std(-z, window=13, min_periods=1))


def _prod_vol_exchange_ratio(amount, volume):
    return _prod_rank(amount.div(qi.ts_std(volume, window=20, min_periods=1).replace(0, np.nan)))


def _prod_fund_flow_corr(close, amount, *, positive: bool = False):
    corr = qi.ts_corr(close, amount, window=60)
    return _prod_rank(corr if positive else -corr)


def _prod_low_turnover_20d(amount, volume):
    adv20 = _prod_mean(amount, 20)
    ratio = volume.div(adv20.replace(0, np.nan))
    return -_prod_rank(_prod_mean(ratio, 20))


def _prod_market_cap_inv(market_cap):
    return _prod_rank(-market_cap)


def _prod_pb_inv(pb_ratio):
    return _prod_rank(-pb_ratio)


def _cr20(high, low):
    mid = (high + low).shift(1) / 2.0
    rise = (high - mid).clip(lower=0)
    fall = (mid - low).clip(lower=0)
    rise_sum = qi.ts_sum(rise, window=20)
    fall_sum = qi.ts_sum(fall, window=20)
    return rise_sum.div(fall_sum.where(fall_sum != 0)).mul(100).where(fall_sum != 0, 100.0)


def _plrc(close, *, window: int):
    normalized = close.div(qi.ma(close, window=window))
    return qi.ts_slope(normalized, window=window)


def _reversal_shift(close, *, periods: int, negate: bool = False):
    result = close.div(qi.ref(close, periods=periods)) - 1.0
    return -result if negate else result


def _vroc12_price_rev(close):
    roc12 = _reversal_shift(close, periods=12)
    mom5 = _reversal_shift(close, periods=5)
    return (-roc12).where(mom5 > -0.15)


def _log_return(close, *, periods: int):
    return np.log(close.div(qi.ref(close, periods=periods)).clip(lower=1e-10, upper=1e10))


def _price_change(close, *, periods: int):
    return close.div(qi.ref(close, periods=periods)) - 1.0


def _reversal_10(close):
    return -_price_change(close, periods=10)


def _momentum_acceleration(close):
    return _price_change(close, periods=5) - _price_change(close, periods=20)


def _price_momentum_strength(close):
    return _price_change(close, periods=20).abs()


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
    return (close - previous_high).div(qi.atr(high, low, close, window=atr_window) + 1e-12)


def _money_ma(amount, *, window: int):
    return qi.ma(amount, window=window)


def _money_std(amount, *, window: int):
    return qi.ts_std(amount, window=window)


def _money_flow_trend(close, amount):
    total_money = qi.ts_sum(amount, window=20)
    up_days = qi.ts_count(qi.ts_diff(close) > 0, window=5)
    trend = (up_days / 5.0).where(up_days >= 2, 0.3)
    return total_money * trend


def _efficiency_ratio_20(close):
    change = close.diff(20).abs()
    movement = qi.ts_sum(close.diff().abs(), window=20)
    return change.div(movement + 1e-12)


def _kama_ratio_20(close):
    return close.div(qi.kama(close, window=20)) - 1.0


def _ma_multi_align(close):
    ma5, ma10 = qi.ma(close, window=5), qi.ma(close, window=10)
    ma20, ma60 = qi.ma(close, window=20), qi.ma(close, window=60)
    return ((ma5 > ma10).astype(float) + (ma10 > ma20).astype(float) + (ma20 > ma60).astype(float)) / 3.0


def _zero_return_ratio(close):
    ret = close.pct_change(fill_method=None)
    valid = ret.notna()
    zeros = (ret.abs() < 1e-6).where(valid)
    return qi.ts_sum(zeros, window=20, min_periods=10).div(
        qi.ts_count(valid, window=20, min_periods=10)
    )


def _average_panel(value):
    previous = qi.ref(value, periods=1)
    return (value + previous) / 2.0


def _financial_turnover(revenue, balance):
    return revenue.div(_average_panel(balance).replace(0, np.nan))


def _accounts_payable_days(cost, accounts_payable):
    turnover = _financial_turnover(cost, accounts_payable)
    return 360.0 / turnover.replace(0, np.nan)


def _inventory_days(cost, inventory):
    turnover = _financial_turnover(cost, inventory)
    return 365.0 / turnover.replace(0, np.nan)


def _operating_cycle(cost, revenue, inventory, accounts_receivable):
    return _inventory_days(cost, inventory) + _inventory_days(revenue, accounts_receivable)


_FINANCIAL_LIQUIDITY_COMPAT_FACTORS = (
    parameterized_spec(
        name="account_receivable_turnover", function=_financial_turnover,
        inputs={"revenue": "fundamental.revenue", "balance": "fundamental.accounts_receivable"},
        category="financial", aliases=("应收账款周转率",),
    ),
    parameterized_spec(
        name="accounts_payable_turnover_days", function=_accounts_payable_days,
        inputs={"cost": "fundamental.operating_cost", "accounts_payable": "fundamental.accounts_payable"},
        category="financial", aliases=("应付账款周转天数",),
    ),
    parameterized_spec(
        name="inventory_turnover", function=_financial_turnover,
        inputs={"revenue": "fundamental.operating_cost", "balance": "fundamental.inventory"},
        category="financial", aliases=("存货周转率",),
    ),
    parameterized_spec(
        name="inventory_turnover_days_q", function=_inventory_days,
        inputs={"cost": "fundamental.operating_cost", "inventory": "fundamental.inventory"},
        category="financial", aliases=("存货周转天数",),
    ),
    parameterized_spec(
        name="operating_cycle", function=_operating_cycle,
        inputs={
            "cost": "fundamental.operating_cost", "revenue": "fundamental.revenue",
            "inventory": "fundamental.inventory", "accounts_receivable": "fundamental.accounts_receivable",
        }, category="financial", aliases=("营业周期",),
    ),
    parameterized_spec(
        name="total_asset_turnover", function=_financial_turnover,
        inputs={"revenue": "fundamental.revenue", "balance": "fundamental.total_assets"},
        category="financial", aliases=("总资产周转率",),
    ),
)


def _alpha101_002(open_, close, volume):
    log_volume = np.log(volume.mask(volume <= 0))
    x = _expanding_rank(qi.ts_diff(log_volume, periods=2))
    y = _expanding_rank((close - open_) / open_.mask(open_ == 0))
    result = -_strict_corr(x, y, window=6)
    # Delta(volume, 2) contributes two leading NaNs before correlation.
    result.iloc[:7] = np.nan
    return result


def _alpha101_003(open_, volume):
    return -_strict_corr(_expanding_rank(open_), _expanding_rank(volume), window=10)


def _alpha101_004(low):
    return -qi.ts_rank(_expanding_rank(low), window=9)


def _alpha101_007(open_, close):
    return (
        2.21 * _expanding_rank(close)
        - 0.51 * _expanding_rank(qi.ts_rank(close, window=9))
        - 1.6 * _expanding_rank(qi.ts_diff(close, periods=6))
        - 1.2 * _expanding_rank(qi.ts_rank(open_, window=9))
    )


def _alpha101_041(open_, close):
    product = qi.ts_sum(open_, window=5) * qi.ts_sum(close, window=5)
    delta = product - qi.ref(product, periods=10)
    total = delta.abs().fillna(0.0).cumsum().mask(delta.abs().fillna(0.0).cumsum() == 0)
    return -delta * 10.0 / total


_QLIB_ALPHA_FACTORS = (
    parameterized_spec(
        name="alpha191_020", function=_alpha191_020,
        inputs={"close": "daily.close"}, lookback=11, category="alpha191",
        aliases=("alpha191_020", "Alpha191_020"),
    ),
    parameterized_spec(
        name="alpha191_022",
        function=_alpha191_022,
        inputs={"close": "daily.close"},
        lookback=9,
        category="alpha191",
        aliases=("alpha191_022", "Alpha191_022"),
    ),
    parameterized_spec(
        name="alpha191_033",
        function=_alpha191_033,
        inputs={"close": "daily.close"},
        lookback=12,
        category="alpha191",
        aliases=("alpha191_033", "Alpha191_033"),
    ),
    parameterized_spec(
        name="alpha191_039",
        function=_alpha191_039,
        inputs={"close": "daily.close", "volume": "daily.volume"},
        lookback=26,
        category="alpha191",
        aliases=("alpha191_039", "Alpha191_039"),
    ),
    parameterized_spec(
        name="alpha191_040",
        function=_alpha191_040,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"},
        lookback=8,
        category="alpha191",
        aliases=("alpha191_040", "Alpha191_040"),
    ),
    parameterized_spec(
        name="alpha191_045", function=_alpha191_045,
        inputs={"close": "daily.close"}, lookback=24, category="alpha191",
        aliases=("alpha191_045", "Alpha191_045"),
    ),
    parameterized_spec(
        name="alpha191_046", function=_alpha191_046,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"},
        lookback=14, category="alpha191", aliases=("alpha191_046", "Alpha191_046"),
    ),
    parameterized_spec(
        name="alpha191_047", function=_alpha191_047,
        inputs={"close": "daily.close", "volume": "daily.volume"}, lookback=20,
        category="alpha191", aliases=("alpha191_047", "Alpha191_047"),
    ),
    parameterized_spec(
        name="alpha191_048", function=_alpha191_048,
        inputs={"high": "daily.high", "low": "daily.low"}, lookback=12,
        category="alpha191", aliases=("alpha191_048", "Alpha191_048"),
    ),
    parameterized_spec(
        name="alpha191_049", function=_alpha191_049,
        inputs={"high": "daily.high", "low": "daily.low"}, lookback=12,
        category="alpha191", aliases=("alpha191_049", "Alpha191_049"),
    ),
    parameterized_spec(
        name="alpha191_050", function=_alpha191_050,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"},
        lookback=26, category="alpha191", aliases=("alpha191_050", "Alpha191_050"),
    ),
    parameterized_spec(
        name="alpha191_051", function=_alpha191_051,
        inputs={"close": "daily.close"}, lookback=12, category="alpha191",
        aliases=("alpha191_051", "Alpha191_051"),
    ),
    parameterized_spec(
        name="alpha191_055", function=_alpha191_055,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"},
        lookback=11, category="alpha191", aliases=("alpha191_055", "Alpha191_055"),
    ),
    parameterized_spec(
        name="alpha191_056", function=_alpha191_056,
        inputs={"close": "daily.close"}, lookback=20, category="alpha191",
        aliases=("alpha191_056", "Alpha191_056"),
    ),
    parameterized_spec(
        name="alpha191_057", function=_alpha191_057,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close", "volume": "daily.volume"},
        lookback=20, category="alpha191", aliases=("alpha191_057", "Alpha191_057"),
    ),
    parameterized_spec(
        name="alpha191_059", function=_alpha191_059,
        inputs={"high": "daily.high", "volume": "daily.volume"}, lookback=5,
        category="alpha191", aliases=("alpha191_059", "Alpha191_059"),
    ),
    parameterized_spec(
        name="alpha191_060", function=_alpha191_060,
        inputs={"close": "daily.close"}, lookback=6, category="alpha191",
        aliases=("alpha191_060", "Alpha191_060"),
    ),
    parameterized_spec(
        name="alpha191_062", function=_alpha191_062,
        inputs={"close": "daily.close"}, lookback=6, category="alpha191",
        aliases=("alpha191_062", "Alpha191_062"),
    ),
    parameterized_spec(
        name="alpha191_063", function=_alpha191_063,
        inputs={"close": "daily.close"}, lookback=6, category="alpha191",
        aliases=("alpha191_063", "Alpha191_063"),
    ),
    parameterized_spec(
        name="alpha191_064", function=_alpha191_064,
        inputs={"close": "daily.close"}, lookback=24, category="alpha191",
        aliases=("alpha191_064", "Alpha191_064"),
    ),
    parameterized_spec(
        name="alpha191_065", function=_alpha191_065,
        inputs={"high": "daily.high", "low": "daily.low", "volume": "daily.volume"},
        lookback=15, category="alpha191", aliases=("alpha191_065", "Alpha191_065"),
    ),
    parameterized_spec(
        name="alpha191_066", function=_alpha191_066,
        inputs={"open_": "daily.open", "high": "daily.high", "low": "daily.low"},
        lookback=20, category="alpha191", aliases=("alpha191_066", "Alpha191_066"),
    ),
    parameterized_spec(
        name="alpha191_067", function=_alpha191_067,
        inputs={"amount": "daily.amount"}, lookback=6, category="alpha191",
        aliases=("alpha191_067", "Alpha191_067"),
    ),
    parameterized_spec(
        name="alpha191_068", function=_alpha191_068,
        inputs={"close": "daily.close"}, lookback=24, category="alpha191",
        aliases=("alpha191_068", "Alpha191_068"),
    ),
    parameterized_spec(
        name="alpha191_076", function=_alpha191_076,
        inputs={"close": "daily.close"}, lookback=12, category="alpha191",
        aliases=("alpha191_076", "Alpha191_076"),
    ),
    parameterized_spec(
        name="alpha191_077", function=_alpha191_077,
        inputs={"volume": "daily.volume"}, lookback=5, category="alpha191",
        aliases=("alpha191_077", "Alpha191_077"),
    ),
    parameterized_spec(
        name="alpha191_084", function=_alpha191_084,
        inputs={"volume": "daily.volume"}, lookback=21, category="alpha191",
        aliases=("alpha191_084", "Alpha191_084"),
    ),
    parameterized_spec(
        name="alpha191_085", function=_alpha191_085,
        inputs={"close": "daily.close"}, lookback=20, category="alpha191",
        aliases=("alpha191_085", "Alpha191_085"),
    ),
    parameterized_spec(
        name="alpha191_092", function=_alpha191_092,
        inputs={"close": "daily.close", "volume": "daily.volume"}, lookback=20,
        category="alpha191", aliases=("alpha191_092", "Alpha191_092"),
    ),
    parameterized_spec(
        name="alpha191_094", function=_alpha191_094,
        inputs={"volume": "daily.volume"}, lookback=10, category="alpha191",
        aliases=("alpha191_094", "Alpha191_094"),
    ),
    parameterized_spec(
        name="alpha191_097", function=_alpha191_097,
        inputs={"volume": "daily.volume"}, lookback=20, category="alpha191",
        aliases=("alpha191_097", "Alpha191_097"),
    ),
    parameterized_spec(
        name="alpha191_069", function=_alpha191_069,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"},
        lookback=20, category="alpha191", aliases=("alpha191_069", "Alpha191_069"),
    ),
    parameterized_spec(
        name="alpha191_078", function=_alpha191_078,
        inputs={"volume": "daily.volume"}, lookback=21, category="alpha191",
        aliases=("alpha191_078", "Alpha191_078"),
    ),
    parameterized_spec(
        name="alpha191_079", function=_alpha191_079,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"},
        lookback=25, category="alpha191", aliases=("alpha191_079", "Alpha191_079"),
    ),
    parameterized_spec(
        name="alpha191_081", function=_alpha191_081,
        inputs={"close": "daily.close", "volume": "daily.volume"}, lookback=20,
        category="alpha191", aliases=("alpha191_081", "Alpha191_081"),
    ),
    parameterized_spec(
        name="alpha191_086", function=_alpha191_086,
        inputs={"close": "daily.close"}, lookback=35, category="alpha191",
        aliases=("alpha191_086", "Alpha191_086"),
    ),
    parameterized_spec(
        name="alpha191_091", function=_alpha191_091,
        inputs={"close": "daily.close", "volume": "daily.volume"}, lookback=30,
        category="alpha191", aliases=("alpha191_091", "Alpha191_091"),
    ),
    parameterized_spec(
        name="alpha191_093", function=_alpha191_093,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"},
        lookback=15, category="alpha191", aliases=("alpha191_093", "Alpha191_093"),
    ),
    parameterized_spec(
        name="alpha191_099", function=_alpha191_099,
        inputs={"volume": "daily.volume"}, lookback=6, category="alpha191",
        aliases=("alpha191_099", "Alpha191_099"),
    ),
    parameterized_spec(
        name="alpha191_100", function=_alpha191_100,
        inputs={"low": "daily.low"}, lookback=20, category="alpha191",
        aliases=("alpha191_100", "Alpha191_100"),
    ),
    parameterized_spec(
        name="alpha191_103", function=_alpha191_103,
        inputs={"close": "daily.close"}, lookback=20, category="alpha191",
        aliases=("alpha191_103", "Alpha191_103"),
    ),
    parameterized_spec(
        name="alpha191_115", function=_alpha191_115,
        inputs={"open_": "daily.open", "high": "daily.high", "low": "daily.low"},
        lookback=20, category="alpha191", aliases=("alpha191_115", "Alpha191_115"),
    ),
    parameterized_spec(
        name="alpha191_117", function=_alpha191_117,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"},
        category="alpha191", aliases=("alpha191_117", "Alpha191_117"),
    ),
    parameterized_spec(
        name="alpha191_123", function=_alpha191_123,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"},
        category="alpha191", aliases=("alpha191_123", "Alpha191_123"),
    ),
    parameterized_spec(
        name="alpha191_126", function=_alpha191_126,
        inputs={"close": "daily.close"}, lookback=12, category="alpha191",
        aliases=("alpha191_126", "Alpha191_126"),
    ),
    parameterized_spec(
        name="alpha191_129", function=_alpha191_129,
        inputs={"close": "daily.close", "volume": "daily.volume"}, lookback=20,
        category="alpha191", aliases=("alpha191_129", "Alpha191_129"),
    ),
    parameterized_spec(
        name="alpha191_131", function=_alpha191_131,
        inputs={"close": "daily.close", "volume": "daily.volume"}, lookback=12,
        category="alpha191", aliases=("alpha191_131", "Alpha191_131"),
    ),
    parameterized_spec(
        name="alpha191_136", function=_alpha191_136,
        inputs={"open_": "daily.open", "volume": "daily.volume"}, lookback=10,
        category="alpha191", aliases=("alpha191_136", "Alpha191_136"),
    ),
    parameterized_spec(
        name="alpha191_138", function=_alpha191_138,
        inputs={"high": "daily.high", "volume": "daily.volume"}, lookback=15,
        category="alpha191", aliases=("alpha191_138", "Alpha191_138"),
    ),
    parameterized_spec(
        name="alpha191_142", function=_alpha191_142,
        inputs={"volume": "daily.volume"}, lookback=26, category="alpha191",
        aliases=("alpha191_142", "Alpha191_142"),
    ),
    parameterized_spec(
        name="alpha191_147", function=_alpha191_147,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close", "volume": "daily.volume"},
        category="alpha191", aliases=("alpha191_147", "Alpha191_147"),
    ),
    parameterized_spec(
        name="alpha191_148", function=_alpha191_148,
        inputs={"close": "daily.close"}, lookback=39, category="alpha191",
        aliases=("alpha191_148", "Alpha191_148"),
    ),
    parameterized_spec(
        name="alpha191_150", function=_alpha191_150,
        inputs={"close": "daily.close"}, lookback=24, category="alpha191",
        aliases=("alpha191_150", "Alpha191_150"),
    ),
    parameterized_spec(
        name="alpha191_152", function=_alpha191_152,
        inputs={"volume": "daily.volume"}, lookback=35, category="alpha191",
        aliases=("alpha191_152", "Alpha191_152"),
    ),
    parameterized_spec(
        name="alpha191_155", function=_alpha191_155,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"},
        lookback=14, category="alpha191", aliases=("alpha191_155", "Alpha191_155"),
    ),
    parameterized_spec(
        name="alpha191_158", function=_alpha191_158,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"},
        lookback=12, category="alpha191", aliases=("alpha191_158", "Alpha191_158"),
    ),
    parameterized_spec(
        name="alpha191_164", function=_alpha191_164,
        inputs={"close": "daily.close"}, lookback=12, category="alpha191",
        aliases=("alpha191_164", "Alpha191_164"),
    ),
    parameterized_spec(
        name="alpha191_165", function=_alpha191_165,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"},
        lookback=20, category="alpha191", aliases=("alpha191_165", "Alpha191_165"),
    ),
    parameterized_spec(
        name="alpha191_166", function=_alpha191_166,
        inputs={"volume": "daily.volume"}, lookback=20, category="alpha191",
        aliases=("alpha191_166", "Alpha191_166"),
    ),
    parameterized_spec(
        name="alpha191_173", function=_alpha191_173,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"},
        lookback=6, category="alpha191", aliases=("alpha191_173", "Alpha191_173"),
    ),
    parameterized_spec(
        name="alpha191_175", function=_alpha191_175,
        inputs={"high": "daily.high"}, lookback=20, category="alpha191",
        aliases=("alpha191_175", "Alpha191_175"),
    ),
    parameterized_spec(
        name="alpha191_176", function=_alpha191_176,
        inputs={"close": "daily.close", "volume": "daily.volume"},
        lookback=1, category="alpha191", aliases=("alpha191_176", "Alpha191_176"),
    ),
    parameterized_spec(
        name="alpha191_184", function=_alpha191_184,
        inputs={"open_": "daily.open", "close": "daily.close"},
        category="alpha191", aliases=("alpha191_184", "Alpha191_184"),
    ),
    parameterized_spec(
        name="alpha191_186", function=_alpha191_186,
        inputs={"open_": "daily.open", "high": "daily.high"}, lookback=20,
        category="alpha191", aliases=("alpha191_186", "Alpha191_186"),
    ),
    parameterized_spec(
        name="alpha191_187", function=_alpha191_187,
        inputs={"high": "daily.high", "low": "daily.low"}, lookback=10,
        category="alpha191", aliases=("alpha191_187", "Alpha191_187"),
    ),
    parameterized_spec(
        name="alpha191_188", function=_alpha191_188,
        inputs={"close": "daily.close"}, lookback=11, category="alpha191",
        aliases=("alpha191_188", "Alpha191_188"),
    ),
    parameterized_spec(
        name="alpha191_190", function=_alpha191_190,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close", "volume": "daily.volume"},
        lookback=24, category="alpha191", aliases=("alpha191_190", "Alpha191_190"),
    ),
    parameterized_spec(
        name="alpha191_191", function=_alpha191_191,
        inputs={"close": "daily.close"}, lookback=80, category="alpha191",
        aliases=("alpha191_191", "Alpha191_191"),
    ),
    parameterized_spec(
        name="alpha191_007", function=_alpha191_007,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close", "volume": "daily.volume"},
        lookback=3, category="alpha191", aliases=("alpha191_007", "Alpha191_007"),
    ),
    parameterized_spec(
        name="alpha191_009", function=_alpha191_009,
        inputs={"high": "daily.high", "low": "daily.low", "volume": "daily.volume"}, lookback=6,
        category="alpha191", aliases=("alpha191_009", "Alpha191_009"),
    ),
    parameterized_spec(
        name="alpha191_011", function=_alpha191_011,
        inputs={"open_": "daily.open", "high": "daily.high", "low": "daily.low", "close": "daily.close"},
        lookback=10, category="alpha191", aliases=("alpha191_011", "Alpha191_011"),
    ),
    parameterized_spec(
        name="alpha191_015", function=_alpha191_015,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close", "volume": "daily.volume"},
        lookback=9, category="alpha191", aliases=("alpha191_015", "Alpha191_015"),
    ),
    parameterized_spec(
        name="alpha191_016", function=_alpha191_016,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"}, lookback=15,
        category="alpha191", aliases=("alpha191_016", "Alpha191_016"),
    ),
    parameterized_spec(
        name="alpha191_021", function=_alpha191_021,
        inputs={"close": "daily.close"}, lookback=39, category="alpha191",
        aliases=("alpha191_021", "Alpha191_021"),
    ),
    parameterized_spec(
        name="alpha191_028", function=_alpha191_028,
        inputs={"close": "daily.close"}, lookback=39, category="alpha191",
        aliases=("alpha191_028", "Alpha191_028"),
    ),
    parameterized_spec(
        name="alpha191_030", function=_alpha191_030,
        inputs={"high": "daily.high", "volume": "daily.volume"}, lookback=5,
        category="alpha191", aliases=("alpha191_030", "Alpha191_030"),
    ),
    parameterized_spec(
        name="alpha191_031", function=_alpha191_031,
        inputs={"high": "daily.high", "volume": "daily.volume"}, lookback=5,
        category="alpha191", aliases=("alpha191_031", "Alpha191_031"),
    ),
    parameterized_spec(
        name="alpha191_037", function=_alpha191_037,
        inputs={"high": "daily.high"}, lookback=20, category="alpha191",
        aliases=("alpha191_037", "Alpha191_037"),
    ),
    parameterized_spec(
        name="alpha191_041", function=_alpha191_041,
        inputs={"high": "daily.high", "volume": "daily.volume"}, lookback=10,
        category="alpha191", aliases=("alpha191_041", "Alpha191_041"),
    ),
    parameterized_spec(
        name="alpha191_042", function=_alpha191_042,
        inputs={"close": "daily.close", "volume": "daily.volume"}, lookback=6,
        category="alpha191", aliases=("alpha191_042", "Alpha191_042"),
    ),
    parameterized_spec(
        name="alpha191_002",
        function=_alpha191_002,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"},
        lookback=1,
        category="alpha191",
        aliases=("alpha191_002", "Alpha191_002"),
    ),
    parameterized_spec(
        name="alpha191_004",
        function=_alpha191_004,
        inputs={"close": "daily.close", "volume": "daily.volume"},
        lookback=20,
        category="alpha191",
        aliases=("alpha191_004", "Alpha191_004"),
    ),
    parameterized_spec(
        name="alpha191_005",
        function=_alpha191_005,
        inputs={"high": "daily.high", "volume": "daily.volume"},
        lookback=5,
        category="alpha191",
        aliases=("alpha191_005", "Alpha191_005"),
    ),
    parameterized_spec(
        name="alpha191_006",
        function=_alpha191_006,
        inputs={"open_": "daily.open", "high": "daily.high"},
        lookback=5,
        category="alpha191",
        aliases=("alpha191_006", "Alpha191_006"),
    ),
    parameterized_spec(
        name="alpha191_008",
        function=_alpha191_008,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"},
        lookback=5,
        category="alpha191",
        aliases=("alpha191_008", "Alpha191_008"),
    ),
    parameterized_spec(
        name="alpha191_010",
        function=_alpha191_010,
        inputs={"close": "daily.close"},
        lookback=20,
        category="alpha191",
        aliases=("alpha191_010", "Alpha191_010"),
    ),
    parameterized_spec(
        name="alpha191_012",
        function=_alpha191_012,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"},
        category="alpha191",
        aliases=("alpha191_012", "Alpha191_012"),
    ),
    parameterized_spec(
        name="alpha191_013",
        function=_alpha191_013,
        inputs={"close": "daily.close"},
        lookback=5,
        category="alpha191",
        aliases=("alpha191_013", "Alpha191_013"),
    ),
    parameterized_spec(
        name="alpha191_014",
        function=_alpha191_014,
        inputs={"open_": "daily.open", "close": "daily.close"},
        lookback=1,
        category="alpha191",
        aliases=("alpha191_014", "Alpha191_014"),
    ),
    parameterized_spec(
        name="alpha191_017",
        function=_alpha191_017,
        inputs={"close": "daily.close"},
        lookback=5,
        category="alpha191",
        aliases=("alpha191_017", "Alpha191_017"),
    ),
    parameterized_spec(
        name="alpha191_018",
        function=_alpha191_018,
        inputs={"close": "daily.close"},
        lookback=5,
        category="alpha191",
        aliases=("alpha191_018", "Alpha191_018"),
    ),
    parameterized_spec(
        name="alpha191_019",
        function=_alpha191_019,
        inputs={"close": "daily.close"},
        lookback=6,
        category="alpha191",
        aliases=("alpha191_019", "Alpha191_019"),
    ),
    parameterized_spec(
        name="alpha191_027",
        function=_alpha191_027,
        inputs={"close": "daily.close", "volume": "daily.volume"},
        lookback=6,
        category="alpha191",
        aliases=("alpha191_027", "Alpha191_027"),
    ),
    parameterized_spec(
        name="alpha191_029",
        function=_alpha191_029,
        inputs={"close": "daily.close"},
        lookback=12,
        category="alpha191",
        aliases=("alpha191_029", "Alpha191_029"),
    ),
    parameterized_spec(
        name="alpha101_030", function=_alpha101_030,
        inputs={"close": "daily.close"}, lookback=10, category="alpha101",
        aliases=("alpha101_030", "Alpha101_030"),
    ),
    parameterized_spec(
        name="alpha101_044", function=_alpha101_044,
        inputs={"close": "daily.close", "volume": "daily.volume"}, lookback=28,
        category="alpha101", aliases=("alpha101_044", "Alpha101_044"),
    ),
    parameterized_spec(
        name="alpha101_046", function=_alpha101_046,
        inputs={"close": "daily.close"}, lookback=8, category="alpha101",
        aliases=("alpha101_046", "Alpha101_046"),
    ),
    parameterized_spec(
        name="alpha101_083", function=_alpha101_083,
        inputs={"high": "daily.high", "volume": "daily.volume"}, lookback=5,
        category="alpha101", aliases=("alpha101_083", "Alpha101_083"),
    ),
    parameterized_spec(
        name="alpha101_002",
        function=_alpha101_002,
        inputs={"open_": "daily.open", "close": "daily.close", "volume": "daily.volume"},
        lookback=10,
        category="alpha101",
        aliases=("alpha002", "Alpha002"),
    ),
    parameterized_spec(
        name="alpha101_003",
        function=_alpha101_003,
        inputs={"open_": "daily.open", "volume": "daily.volume"},
        lookback=10,
        category="alpha101",
        aliases=("alpha003", "Alpha003"),
    ),
    parameterized_spec(
        name="alpha101_004",
        function=_alpha101_004,
        inputs={"low": "daily.low"},
        lookback=9,
        category="alpha101",
        aliases=("alpha004", "Alpha004"),
    ),
    parameterized_spec(
        name="alpha101_007",
        function=_alpha101_007,
        inputs={"open_": "daily.open", "close": "daily.close"},
        lookback=9,
        category="alpha101",
        aliases=("alpha007", "Alpha007"),
    ),
    parameterized_spec(
        name="alpha101_013",
        function=_alpha101_013,
        inputs={"close": "daily.close", "volume": "daily.volume"},
        lookback=6,
        category="alpha101",
        aliases=("alpha013", "Alpha013"),
    ),
    parameterized_spec(
        name="alpha101_014",
        function=_alpha101_014,
        inputs={"high": "daily.high", "volume": "daily.volume"},
        lookback=18,
        category="alpha101",
        aliases=("alpha014", "Alpha014"),
    ),
    parameterized_spec(
        name="alpha101_015",
        function=_alpha101_015,
        inputs={"close": "daily.close"},
        lookback=96,
        category="alpha101",
        aliases=("alpha015", "Alpha015"),
    ),
    parameterized_spec(
        name="alpha101_019",
        function=_alpha101_019,
        inputs={"close": "daily.close"},
        lookback=42,
        category="alpha101",
        aliases=("alpha019", "Alpha019"),
    ),
    parameterized_spec(
        name="alpha101_033",
        function=_alpha101_033,
        inputs={"open_": "daily.open", "close": "daily.close"},
        lookback=20,
        category="alpha101",
        aliases=("alpha033", "Alpha033"),
    ),
    parameterized_spec(
        name="alpha101_035",
        function=_alpha101_035,
        inputs={"open_": "daily.open", "close": "daily.close"},
        lookback=20,
        category="alpha101",
        aliases=("alpha035", "Alpha035"),
    ),
    parameterized_spec(
        name="alpha101_049",
        function=_alpha101_049,
        inputs={"volume": "daily.volume"},
        lookback=20,
        category="alpha101",
        aliases=("alpha049", "Alpha049"),
    ),
    parameterized_spec(
        name="alpha101_005",
        function=_alpha101_005,
        inputs={"close": "daily.close"},
        lookback=6,
        category="alpha101",
        aliases=("alpha005", "Alpha005"),
    ),
    parameterized_spec(
        name="alpha101_008",
        function=_alpha101_008,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close", "volume": "daily.volume"},
        lookback=8,
        category="alpha101",
        aliases=("alpha008", "Alpha008"),
    ),
    parameterized_spec(
        name="alpha101_010",
        function=_alpha101_010,
        inputs={"close": "daily.close"},
        lookback=4,
        category="alpha101",
        aliases=("alpha010", "Alpha010"),
    ),
    parameterized_spec(
        name="alpha101_011",
        function=_alpha101_011,
        inputs={"close": "daily.close", "volume": "daily.volume"},
        lookback=32,
        category="alpha101",
        aliases=("alpha011", "Alpha011"),
    ),
    parameterized_spec(
        name="alpha101_012",
        function=_alpha101_012,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"},
        lookback=8,
        category="alpha101",
        aliases=("alpha012", "Alpha012"),
    ),
    parameterized_spec(
        name="alpha101_017",
        function=_alpha101_017,
        inputs={"close": "daily.close"},
        lookback=7,
        category="alpha101",
        aliases=("alpha017", "Alpha017"),
    ),
    parameterized_spec(
        name="alpha101_018",
        function=_alpha101_018,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"},
        lookback=16,
        category="alpha101",
        aliases=("alpha018", "Alpha018"),
    ),
    parameterized_spec(
        name="alpha101_020",
        function=_alpha101_020,
        inputs={"open_": "daily.open", "close": "daily.close"},
        lookback=5,
        category="alpha101",
        aliases=("alpha020", "Alpha020"),
    ),
    parameterized_spec(
        name="alpha101_022",
        function=_alpha101_022,
        inputs={"high": "daily.high", "close": "daily.close"},
        lookback=2,
        category="alpha101",
        aliases=("alpha022", "Alpha022"),
    ),
    parameterized_spec(
        name="alpha101_023",
        function=_alpha101_023,
        inputs={"close": "daily.close"},
        lookback=1,
        category="alpha101",
        aliases=("alpha023", "Alpha023"),
    ),
    parameterized_spec(
        name="alpha101_025",
        function=_alpha101_025,
        inputs={"close": "daily.close"},
        lookback=20,
        category="alpha101",
        aliases=("alpha025", "Alpha025"),
    ),
    parameterized_spec(
        name="alpha101_027",
        function=_alpha101_027,
        inputs={"high": "daily.high", "low": "daily.low", "volume": "daily.volume"},
        lookback=10,
        category="alpha101",
        aliases=("alpha027", "Alpha027"),
    ),
    parameterized_spec(
        name="alpha101_029",
        function=_alpha101_029,
        inputs={"open_": "daily.open", "close": "daily.close", "volume": "daily.volume"},
        lookback=10,
        category="alpha101",
        aliases=("alpha029", "Alpha029"),
    ),
    parameterized_spec(
        name="alpha101_032",
        function=_alpha101_032,
        inputs={"open_": "daily.open", "close": "daily.close"},
        lookback=10,
        category="alpha101",
        aliases=("alpha032", "Alpha032"),
    ),
    parameterized_spec(
        name="alpha101_037",
        function=_alpha101_037,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"},
        lookback=9,
        category="alpha101",
        aliases=("alpha037", "Alpha037"),
    ),
    parameterized_spec(
        name="alpha101_042",
        function=_alpha101_042,
        inputs={"open_": "daily.open", "close": "daily.close"},
        lookback=3,
        category="alpha101",
        aliases=("alpha042", "Alpha042"),
    ),
    parameterized_spec(
        name="alpha101_024",
        function=_alpha101_024,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"},
        lookback=20,
        category="alpha101",
        aliases=("alpha024", "Alpha024"),
    ),
    parameterized_spec(
        name="alpha101_026",
        function=_alpha101_026,
        inputs={"open_": "daily.open", "volume": "daily.volume", "close": "daily.close"},
        lookback=10,
        category="alpha101",
        aliases=("alpha026", "Alpha026"),
    ),
    parameterized_spec(
        name="alpha101_028",
        function=_alpha101_028,
        inputs={"open_": "daily.open", "volume": "daily.volume"},
        lookback=7,
        category="alpha101",
        aliases=("alpha028", "Alpha028"),
    ),
    parameterized_spec(
        name="alpha101_031",
        function=_alpha101_031,
        inputs={"close": "daily.close"},
        lookback=20,
        category="alpha101",
        aliases=("alpha031", "Alpha031"),
    ),
    parameterized_spec(
        name="alpha101_036",
        function=_alpha101_036,
        inputs={"close": "daily.close"},
        lookback=13,
        category="alpha101",
        aliases=("alpha036", "Alpha036"),
    ),
    parameterized_spec(
        name="alpha101_043",
        function=_alpha101_043,
        inputs={"open_": "daily.open", "close": "daily.close"},
        lookback=6,
        category="alpha101",
        aliases=("alpha043", "Alpha043"),
    ),
    parameterized_spec(
        name="alpha101_045",
        function=_alpha101_045,
        inputs={"open_": "daily.open", "close": "daily.close"},
        lookback=5,
        category="alpha101",
        aliases=("alpha045", "Alpha045"),
    ),
    parameterized_spec(
        name="alpha101_047",
        function=_alpha101_047,
        inputs={"open_": "daily.open", "close": "daily.close"},
        lookback=1,
        category="alpha101",
        aliases=("alpha047", "Alpha047"),
    ),
    parameterized_spec(
        name="alpha101_048",
        function=_alpha101_048,
        inputs={"close": "daily.close"},
        lookback=6,
        category="alpha101",
        aliases=("alpha048", "Alpha048"),
    ),
    parameterized_spec(
        name="alpha101_038",
        function=_alpha101_038,
        inputs={"open_": "daily.open", "close": "daily.close"},
        lookback=15,
        category="alpha101",
        aliases=("alpha038", "Alpha038"),
    ),
    parameterized_spec(
        name="alpha101_039",
        function=_alpha101_039,
        inputs={"close": "daily.close", "volume": "daily.volume"},
        lookback=19,
        category="alpha101",
        aliases=("alpha039", "Alpha039"),
    ),
    parameterized_spec(
        name="alpha101_006",
        function=lambda open_, volume: -_strict_corr(open_, volume, window=10),
        inputs={"open_": "daily.open", "volume": "daily.volume"},
        lookback=10,
        category="alpha101",
        aliases=("alpha006", "Alpha006"),
        description="Alpha101 #006: -Correlation(open, volume, 10).",
    ),
    parameterized_spec(
        name="alpha101_009",
        function=lambda close: _alpha101_009(close),
        inputs={"close": "daily.close"},
        lookback=5,
        category="alpha101",
        aliases=("alpha009", "Alpha009"),
        description="Alpha101 #009: conditional sign of one-day close delta.",
    ),
    parameterized_spec(
        name="alpha101_016",
        function=lambda high, close: qi.ma(high, window=12) - close,
        inputs={"high": "daily.high", "close": "daily.close"},
        lookback=12,
        category="alpha101",
        aliases=("alpha016", "Alpha016"),
        description="Alpha101 #016: Mean(high, 12) - close.",
    ),
    parameterized_spec(
        name="alpha101_034",
        function=lambda close: _alpha101_034(close),
        inputs={"close": "daily.close"},
        lookback=20,
        category="alpha101",
        aliases=("alpha034", "Alpha034"),
        description="Alpha101 #034: rolling mean returns divided by rolling return volatility.",
    ),
    parameterized_spec(
        name="alpha101_040",
        function=lambda open_, close: _strict_corr(open_, close, window=5),
        inputs={"open_": "daily.open", "close": "daily.close"},
        lookback=5,
        category="alpha101",
        aliases=("alpha040", "Alpha040"),
        description="Alpha101 #040: rolling open-close correlation.",
    ),
    parameterized_spec(
        name="alpha101_041",
        function=_alpha101_041,
        inputs={"open_": "daily.open", "close": "daily.close"},
        lookback=15,
        category="alpha101",
        aliases=("alpha041", "Alpha041"),
    ),
    parameterized_spec(
        name="alpha101_062",
        function=_alpha101_062,
        inputs={"close": "daily.close", "volume": "daily.volume"},
        lookback=20,
        category="alpha101",
        aliases=("alpha062", "Alpha062"),
    ),
    parameterized_spec(
        name="alpha101_065",
        function=_alpha101_065,
        inputs={"close": "daily.close"},
        lookback=9,
        category="alpha101",
        aliases=("alpha065", "Alpha065"),
    ),
    parameterized_spec(
        name="alpha101_066",
        function=_alpha101_066,
        inputs={"close": "daily.close", "volume": "daily.volume"},
        lookback=20,
        category="alpha101",
        aliases=("alpha066", "Alpha066"),
    ),
    parameterized_spec(
        name="alpha101_067",
        function=_alpha101_067,
        inputs={"open_": "daily.open", "close": "daily.close", "volume": "daily.volume"},
        lookback=5,
        category="alpha101",
        aliases=("alpha067", "Alpha067"),
    ),
    parameterized_spec(
        name="alpha101_050",
        function=_alpha101_050,
        inputs={"close": "daily.close"},
        lookback=18,
        category="alpha101",
        aliases=("alpha050", "Alpha050"),
    ),
    parameterized_spec(
        name="alpha101_051",
        function=_alpha101_051,
        inputs={"open_": "daily.open", "close": "daily.close"},
        lookback=12,
        category="alpha101",
        aliases=("alpha051", "Alpha051"),
    ),
    parameterized_spec(
        name="alpha101_052",
        function=lambda high, low: _alpha101_052(high, low),
        inputs={"high": "daily.high", "low": "daily.low"},
        lookback=20,
        category="alpha101",
        aliases=("alpha052", "Alpha052"),
        description="Alpha101 #052: twenty-day sum of normalized high-low midpoint changes.",
    ),
    parameterized_spec(
        name="alpha101_053",
        function=lambda open_, close: _alpha101_053(open_, close),
        inputs={"open_": "daily.open", "close": "daily.close"},
        lookback=3,
        category="alpha101",
        aliases=("alpha053", "Alpha053"),
        description="Alpha101 #053: negative three-day change in squared open-close gap.",
    ),
    parameterized_spec(
        name="alpha101_054",
        function=_alpha101_054,
        inputs={"close": "daily.close"},
        lookback=10,
        category="alpha101",
        aliases=("alpha054", "Alpha054"),
    ),
    parameterized_spec(
        name="alpha101_056",
        function=_alpha101_056,
        inputs={"close": "daily.close"},
        lookback=20,
        category="alpha101",
        aliases=("alpha056", "Alpha056"),
    ),
    parameterized_spec(
        name="alpha101_057",
        function=_alpha101_057,
        inputs={"close": "daily.close"},
        lookback=10,
        category="alpha101",
        aliases=("alpha057", "Alpha057"),
    ),
    parameterized_spec(
        name="alpha101_059",
        function=_alpha101_059,
        inputs={"open_": "daily.open", "close": "daily.close", "volume": "daily.volume"},
        lookback=20,
        category="alpha101",
        aliases=("alpha059", "Alpha059"),
    ),
    parameterized_spec(
        name="alpha101_055",
        function=_alpha101_055,
        inputs={"close": "daily.close"},
        lookback=12,
        category="alpha101",
        aliases=("alpha055", "Alpha055"),
    ),
    parameterized_spec(
        name="alpha101_058",
        function=_alpha101_058,
        inputs={"close": "daily.close"},
        lookback=7,
        category="alpha101",
        aliases=("alpha058", "Alpha058"),
    ),
    parameterized_spec(
        name="alpha101_060",
        function=_alpha101_060,
        inputs={"close": "daily.close", "volume": "daily.volume"},
        lookback=7,
        category="alpha101",
        aliases=("alpha060", "Alpha060"),
    ),
    parameterized_spec(
        name="alpha101_061",
        function=_alpha101_061,
        inputs={"open_": "daily.open", "close": "daily.close"},
        lookback=10,
        category="alpha101",
        aliases=("alpha061", "Alpha061"),
    ),
    parameterized_spec(
        name="alpha101_064",
        function=_alpha101_064,
        inputs={"close": "daily.close"},
        lookback=10,
        category="alpha101",
        aliases=("alpha064", "Alpha064"),
    ),
    parameterized_spec(
        name="alpha101_063",
        function=_alpha101_063,
        inputs={"close": "daily.close"},
        lookback=10,
        category="alpha101",
        aliases=("alpha063", "Alpha063"),
    ),
    *tuple(
        parameterized_spec(
            name=f"alpha101_{number:03d}",
            function=_alpha101_rank_pair,
            inputs={"close": "daily.close", "open_": "daily.open", "volume": "daily.volume"},
            params={"window": window, "volume_first": volume_first, "negative": negative},
            lookback=max(20, window),
            category="alpha101",
            aliases=(f"alpha{number:03d}", f"Alpha{number:03d}"),
        )
        for number, window, volume_first, negative in (
            (68, 20, False, True),
            (69, 20, True, False),
            (70, 5, True, False),
            (71, 20, False, True),
            (72, 10, False, True),
            (73, 5, False, False),
            (74, 15, False, True),
            (75, 20, True, True),
            (76, 15, True, True),
            (77, 10, True, True),
            (78, 8, False, False),
            (79, 16, False, False),
            (80, 25, False, False),
            (81, 30, True, False),
            (82, 30, False, False),
            (84, 8, True, True),
            (85, 16, True, True),
            (86, 25, True, True),
            (87, 30, True, True),
            (88, 16, False, True),
            (89, 25, False, True),
            (90, 30, False, True),
            (91, 30, True, False),
            (92, 30, True, True),
            (93, 30, False, True),
            (94, 30, True, False),
            (95, 30, True, False),
            (96, 30, False, True),
            (97, 30, False, False),
            (98, 30, False, True),
            (99, 30, False, False),
            (100, 30, False, False),
            (101, 30, True, True),
        )
    ),
)


_RISK_FACTORS = (
    *family_specs(
        prefix="sharpe_ratio",
        windows=(20, 60, 120),
        function=_sharpe_of_returns,
        inputs={"close": "daily.close"},
        category="risk",
        alias_template="SHARPE_RATIO_{window}",
    ),
    *family_specs(
        prefix="variance",
        windows=(20, 60, 120),
        function=_variance_of_returns,
        inputs={"close": "daily.close"},
        category="risk",
        alias_template="VARIANCE_{window}",
    ),
    *family_specs(
        prefix="skewness",
        windows=(20, 60, 120),
        function=_skewness_of_returns,
        inputs={"close": "daily.close"},
        category="risk",
        alias_template="SKEWNESS_{window}",
    ),
    *family_specs(
        prefix="kurtosis",
        windows=(20, 60, 120),
        function=_kurtosis_of_returns,
        inputs={"close": "daily.close"},
        category="risk",
        alias_template="KURTOSIS_{window}",
    ),
)


_EXPRESSION_FACTORS = (
    expression_spec(
        name="close_over_ma_20",
        expression="close / ma(close, window=20)",
        inputs={"close": "daily.close"},
        lookback=20,
        category="expression",
        aliases=("CLOSE_MA20",),
    ),
    expression_spec(
        name="close_cross_rank",
        expression="rank(close)",
        inputs={"close": "daily.close"},
        category="cross_sectional",
        aliases=("CLOSE_RANK",),
    ),
    expression_spec(
        name="close_cross_zscore",
        expression="zscore(close)",
        inputs={"close": "daily.close"},
        category="cross_sectional",
        aliases=("CLOSE_ZSCORE",),
    ),
    expression_spec(
        name="MAC5",
        expression="ma(close, window=5) / close",
        inputs={"close": "daily.close"},
        lookback=5,
        category="technical",
        aliases=("mac5",),
    ),
    expression_spec(
        name="MAC10",
        expression="ma(close, window=10) / close",
        inputs={"close": "daily.close"},
        lookback=10,
        category="technical",
        aliases=("mac10",),
    ),
    expression_spec(
        name="MAC20",
        expression="ma(close, window=20) / close",
        inputs={"close": "daily.close"},
        lookback=20,
        category="technical",
        aliases=("mac20",),
    ),
    expression_spec(
        name="MAC60",
        expression="ma(close, window=60) / close",
        inputs={"close": "daily.close"},
        lookback=60,
        category="technical",
        aliases=("mac60",),
    ),
    expression_spec(
        name="MAC120",
        expression="ma(close, window=120) / close",
        inputs={"close": "daily.close"},
        lookback=120,
        category="technical",
        aliases=("mac120",),
    ),
)


_FINANCIAL_FACTORS = (
    parameterized_spec(
        name="earnings_yoy",
        function=qf.year_over_year,
        inputs={"values": "fundamental.earnings"},
        params={"periods_per_year": 4, "zero_denominator": "nan"},
        category="financial",
        aliases=("EARNINGS_YOY",),
    ),
    parameterized_spec(
        name="earnings_ttm",
        function=qf.trailing_twelve_months,
        inputs={"quarterly": "fundamental.earnings_quarterly"},
        category="financial",
        aliases=("EARNINGS_TTM",),
    ),
)

_FINANCIAL_FIELD_NAMES = (
    "financial_liability",
    "interest_carry_current_liability",
    "interest_free_current_liability",
    "operating_liability",
    "non_recurring_gain_loss",
    "capital_reserve_fund_per_share",
    "cash_and_equivalents_per_share",
    "cash_flow_to_price_ratio",
    "cashflow_per_share_ttm",
    "financial_assets",
    "net_operate_cash_flow_per_share",
    "net_working_capital",
    "operating_assets",
    "operating_profit_per_share",
    "operating_profit_per_share_ttm",
    "operating_revenue_per_share",
    "operating_revenue_per_share_ttm",
    "surplus_reserve_fund_per_share",
    "total_operating_cost_per_share",
    "eps",
    "eps_ttm",
    "gross_profit_ttm",
    "net_debt",
    "net_interest_expense",
    "net_finance_cash_flow_ttm",
    "net_invest_cash_flow_ttm",
    "net_operate_cashflow_growth_rate",
    "net_profit_margin_pct",
    "operating_cost_ttm",
    "retained_earnings",
    "sale_expense_ttm",
    "total_operating_revenue_ttm",
    "total_profit_growth_rate",
    "total_profit_ttm",
    "value_change_profit_ttm",
    "inc_revenue_yoy",
    "inc_total_revenue_yoy",
    "net_asset_growth_rate",
    "PEG",
    "net_asset_per_share",
    "net_assets_per_share",
    "retained_earnings_per_share",
)

_PIT_FINANCIAL_FIELD_FACTORS = tuple(
    parameterized_spec(
        name=name,
        function=_identity_panel,
        inputs={"value": f"fundamental.{name}"},
        category="financial",
        aliases=legacy_aliases_for(name),
        description="Provider-owned point-in-time field; calculation stays outside the factor.",
    )
    for name in _FINANCIAL_FIELD_NAMES
)

_FINANCIAL_DIRECT_FIELD_MAP = {
    "OperateNetIncome": "operate_net_income",
    "adjusted_profit": "adjusted_net_profit",
    "administration_expense_ttm": "administration_expense_ttm",
    "asset_impairment_loss_ttm": "asset_impairment_loss_ttm",
    "financial_expense_ttm": "financial_expense_ttm",
    "financing_cash_growth_rate": "financing_cash_growth_rate",
    "goods_sale_and_service_render_cash_ttm": "goods_sale_and_service_render_cash_ttm",
    "net_operate_cash_flow_ttm": "net_operate_cash_flow_ttm",
    "net_profit_ttm": "net_profit_ttm",
    "non_operating_net_profit_ttm": "non_operating_net_profit_ttm",
    "np_parent_company_owners_ttm": "np_parent_company_owners_ttm",
    "operating_profit_ttm": "operating_profit_ttm",
    "operating_revenue_ttm": "operating_revenue_ttm",
    "development_expenditure": "development_expenditure",
}

_FINANCIAL_DIRECT_FIELD_FACTORS = tuple(
    parameterized_spec(
        name=name,
        function=_identity_panel,
        inputs={"value": f"fundamental.{field}"},
        category="financial",
        aliases=legacy_aliases_for(name),
        description="Provider-owned point-in-time financial field.",
    )
    for name, field in _FINANCIAL_DIRECT_FIELD_MAP.items()
)


def _ebit(net_profit, income_tax_expense, interest_expense):
    return net_profit + income_tax_expense.fillna(0) + interest_expense.fillna(0)


def _ebitda(net_profit, income_tax_expense, interest_expense, depreciation, amortization):
    return _ebit(net_profit, income_tax_expense, interest_expense) + depreciation.fillna(0) + amortization.fillna(0)


def _gross_income_ratio(revenue, operating_cost):
    return (revenue - operating_cost).div(revenue.replace(0, np.nan))


def _gross_profit_margin_pct(revenue, operating_cost):
    return _gross_income_ratio(revenue, operating_cost) * 100.0


def _net_profit_margin(net_profit, revenue):
    return net_profit.div(revenue.replace(0, np.nan))


def _cashflow_ratio(operating_cash_flow, denominator):
    return operating_cash_flow.div(denominator.replace(0, np.nan))


_FINANCIAL_PROFITABILITY_COMPAT_FACTORS = (
    parameterized_spec(
        name="ebit", function=_ebit,
        inputs={"net_profit": "fundamental.net_profit", "income_tax_expense": "fundamental.income_tax_expense", "interest_expense": "fundamental.interest_expense"},
        category="financial", aliases=("EBIT", "息税前利润"),
    ),
    parameterized_spec(
        name="ebitda", function=_ebitda,
        inputs={"net_profit": "fundamental.net_profit", "income_tax_expense": "fundamental.income_tax_expense", "interest_expense": "fundamental.interest_expense", "depreciation": "fundamental.depreciation", "amortization": "fundamental.amortization"},
        category="financial", aliases=("EBITDA", "息税折旧摊销前利润"),
    ),
    parameterized_spec(
        name="gross_income_ratio", function=_gross_income_ratio,
        inputs={"revenue": "fundamental.revenue", "operating_cost": "fundamental.operating_cost"},
        category="financial", aliases=("毛利率",),
    ),
    parameterized_spec(
        name="gross_profit_margin_pct", function=_gross_profit_margin_pct,
        inputs={"revenue": "fundamental.revenue", "operating_cost": "fundamental.operating_cost"},
        category="financial", aliases=("毛利率%",),
    ),
    parameterized_spec(
        name="net_profit_margin_q", function=_net_profit_margin,
        inputs={"net_profit": "fundamental.net_profit", "revenue": "fundamental.revenue"},
        category="financial", aliases=("净利率(单季)",),
    ),
    parameterized_spec(
        name="ocf_to_op_profit", function=_cashflow_ratio,
        inputs={"operating_cash_flow": "fundamental.operating_cash_flow", "denominator": "fundamental.operating_profit"},
        category="financial", aliases=("ocf_to_operating_profit", "经营现金流/营业利润"),
    ),
    parameterized_spec(
        name="ocf_to_revenue", function=_cashflow_ratio,
        inputs={"operating_cash_flow": "fundamental.operating_cash_flow", "denominator": "fundamental.revenue"},
        category="financial", aliases=("经营现金流/营收",),
    ),
)


# Additional one-class-per-window families represented as data. These names are
# intentionally separate specs, so the business API still returns one column per
# factor while the implementation remains one quant-core call.
_PARAMETERIZED_FACTORS = (
    *family_specs(
        prefix="roc",
        windows=(10, 60, 120),
        function=qi.roc,
        inputs={"close": "daily.close"},
        category="momentum",
        aliases_by_window={10: ("ROC_10",), 60: ("ROC60",), 120: ("ROC120",)},
    ),
    *family_specs(
        prefix="bias",
        windows=(6, 10, 12, 24, 60),
        function=qi.bias,
        inputs={"close": "daily.close"},
        category="momentum",
        aliases_by_window={6: ("BIAS6",), 10: ("BIAS10",), 12: ("BIAS12",), 24: ("BIAS24",), 60: ("BIAS60",)},
    ),
    *family_specs(
        prefix="atr",
        windows=(6,),
        function=qi.atr,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"},
        category="volatility",
        alias_template="ATR{window}",
    ),
    *family_specs(
        prefix="vol",
        windows=(5, 10, 20, 60, 120, 240),
        function=qi.ma,
        inputs={"series": "daily.volume"},
        category="volume",
        aliases_by_window={
            5: ("VOL5", "vol5"),
            10: ("VOL10", "vol10"),
            20: ("VOL_MA20", "vol_ma20"),
            60: ("VOL_MA60", "vol_ma60"),
            120: ("VOL_MA120", "vol_ma120"),
            240: ("VOL240", "vol240"),
        },
    ),
    *family_specs(
        prefix="vema",
        windows=(5, 10, 12, 26),
        function=qi.ema,
        inputs={"series": "daily.volume"},
        category="volume",
        aliases_by_window={
            5: ("VEMA5", "vema5"),
            10: ("VEMA10", "vema10"),
            12: ("VEMA12", "vema12"),
            26: ("VEMA26", "vema26"),
        },
        parameter="span",
    ),
)


_TALIB_FACTORS = (
    parameterized_spec(
        name="talib_EMA_12", function=_talib_ema_compat,
        inputs={"close": "daily.close"}, params={"window": 12}, lookback=12,
        category="talib",
    ),
    parameterized_spec(
        name="talib_EMA_26", function=_talib_ema_compat,
        inputs={"close": "daily.close"}, params={"window": 26}, lookback=26,
        category="talib",
    ),
    parameterized_spec(
        name="talib_LINEARREG_SLOPE_14", function=_talib_linearreg_slope,
        inputs={"close": "daily.close"}, params={"window": 14}, lookback=14,
        category="talib",
    ),
    *tuple(
        parameterized_spec(
            name=f"talib_SMA_{window}", function=qi.ma,
            inputs={"series": "daily.close"}, params={"window": window},
            lookback=window, category="talib", aliases=(f"SMA{window}",),
        )
        for window in (5, 10, 20, 60)
    ),
    *tuple(
        parameterized_spec(
            name=f"talib_RSI_{window}", function=qi.rsi,
            inputs={"close": "daily.close"}, params={"window": window},
            lookback=window, category="talib",
        )
        for window in (6, 14, 21)
    ),
    parameterized_spec(
        name="talib_MOM_10", function=qi.momentum,
        inputs={"close": "daily.close"}, params={"window": 10}, lookback=10,
        category="talib", aliases=("MOM10_TALIB",),
    ),
    parameterized_spec(
        name="talib_ROC_12", function=qi.roc,
        inputs={"close": "daily.close"}, params={"window": 12}, lookback=12,
        category="talib", aliases=("ROC12_TALIB",),
    ),
    parameterized_spec(
        name="talib_CCI_20", function=qi.cci,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"},
        params={"window": 20}, lookback=20, category="talib", aliases=("CCI20_TALIB",),
    ),
    parameterized_spec(
        name="talib_WILLR_14", function=qi.wr,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"},
        params={"window": 14}, lookback=14, category="talib", aliases=("WILLR14_TALIB",),
    ),
    *tuple(
        parameterized_spec(
            name=f"talib_ATR_{window}", function=_talib_atr,
            inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"},
            params={"window": window}, lookback=window, category="talib",
        )
        for window in (14, 21)
    ),
    *tuple(
        parameterized_spec(
            name=f"talib_NATR_{window}", function=_talib_natr,
            inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"},
            params={"window": window}, lookback=window, category="talib",
            aliases=(f"NATR{window}_TALIB",),
        )
        for window in (14, 21)
    ),
    parameterized_spec(
        name="talib_OBV", function=_talib_obv,
        inputs={"close": "daily.close", "volume": "daily.volume"},
        category="talib", aliases=("OBV_TALIB",),
    ),
    parameterized_spec(
        name="talib_MFI_14", function=_talib_mfi,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close", "volume": "daily.volume"},
        params={"window": 14}, lookback=14, category="talib", aliases=("MFI14_TALIB",),
    ),
    parameterized_spec(
        name="talib_AD", function=_talib_ad,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close", "volume": "daily.volume"},
        category="talib", aliases=("AD_TALIB",),
    ),
    *tuple(
        parameterized_spec(
            name=f"talib_STDDEV_{window}", function=_talib_stddev,
            inputs={"series": "daily.close"}, params={"window": window},
            lookback=window, category="talib", aliases=(f"STDDEV{window}_TALIB",),
        )
        for window in (20,)
    ),
    parameterized_spec(
        name="talib_VAR_20", function=_talib_var,
        inputs={"series": "daily.close"}, params={"window": 20}, lookback=20,
        category="talib", aliases=("VAR20_TALIB",),
    ),
    parameterized_spec(
        name="talib_MEDPRICE", function=_talib_medprice,
        inputs={"high": "daily.high", "low": "daily.low"}, category="talib",
    ),
    parameterized_spec(
        name="talib_TYPPRICE", function=_talib_typprice,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"}, category="talib",
    ),
    parameterized_spec(
        name="talib_WCLPRICE", function=_talib_wclprice,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"}, category="talib",
    ),
    parameterized_spec(
        name="talib_AVGPRICE", function=_talib_avgprice,
        inputs={"open_": "daily.open", "high": "daily.high", "low": "daily.low", "close": "daily.close"}, category="talib",
    ),
    parameterized_spec(
        name="talib_TRANGE", function=_talib_trange,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"}, category="talib",
    ),
)


_TECHNICAL_COMPAT_FACTORS = (
    parameterized_spec(
        name="a_ema_5", function=qi.ema,
        inputs={"series": "daily.close"}, params={"span": 5}, lookback=5,
        category="technical",
    ),
    parameterized_spec(
        name="aroon_down", function=_aroon_down,
        inputs={"low": "daily.low"}, params={"window": 25}, lookback=25,
        category="technical", aliases=("AROON_DOWN",),
    ),
    parameterized_spec(
        name="average_share_turnover_annual", function=qi.ma,
        inputs={"series": "daily.turnover_rate"}, params={"window": 240}, lookback=240,
        category="technical", aliases=("AVERAGE_SHARE_TURNOVER_ANNUAL",),
    ),
    parameterized_spec(
        name="share_turnover_monthly", function=qi.ma,
        inputs={"series": "daily.turnover_rate"}, params={"window": 21}, lookback=21,
        category="technical", aliases=("SHARE_TURNOVER_MONTHLY",),
    ),
)


_MOMENTUM_COMPAT_FACTORS = (
    parameterized_spec(
        name="cr_20", function=_cr20,
        inputs={"high": "daily.high", "low": "daily.low"}, lookback=20,
        category="momentum", aliases=("CR20",),
    ),
    parameterized_spec(
        name="plrc_6", function=_plrc,
        inputs={"close": "daily.close"}, params={"window": 6}, lookback=6,
        category="momentum", aliases=("PLRC6",),
    ),
    parameterized_spec(
        name="plrc_12", function=_plrc,
        inputs={"close": "daily.close"}, params={"window": 12}, lookback=12,
        category="momentum", aliases=("PLRC12",),
    ),
    parameterized_spec(
        name="plrc_24", function=_plrc,
        inputs={"close": "daily.close"}, params={"window": 24}, lookback=24,
        category="momentum", aliases=("PLRC24",),
    ),
    parameterized_spec(
        name="reversal_1y", function=_reversal_shift,
        inputs={"close": "daily.close"}, params={"periods": 250, "negate": False}, lookback=250,
        category="momentum", aliases=("REVERSAL_1Y", "long_term_reversal_1y"),
    ),
    parameterized_spec(
        name="reversal_2y", function=_reversal_shift,
        inputs={"close": "daily.close"}, params={"periods": 400, "negate": False}, lookback=400,
        category="momentum", aliases=("REVERSAL_2Y", "long_term_reversal_2y"),
    ),
    parameterized_spec(
        name="reversal_5y", function=_reversal_shift,
        inputs={"close": "daily.close"}, params={"periods": 504, "negate": True}, lookback=504,
        category="momentum", aliases=("REVERSAL_5Y", "long_term_reversal_5y", "long_term_reversal"),
    ),
    parameterized_spec(
        name="vroc12_price_rev", function=_vroc12_price_rev,
        inputs={"close": "daily.close"}, lookback=12,
        category="momentum", aliases=("VROC12_PRICE_REV", "vroc12_price_reversal"),
    ),
)


_RETURN_DERIVED_COMPAT_FACTORS = (
    parameterized_spec(
        name="log_return_1", function=_log_return,
        inputs={"close": "daily.close"}, params={"periods": 1}, lookback=1,
        category="return_derived", aliases=("LOG_RET_1",),
    ),
    parameterized_spec(
        name="log_return_5", function=_log_return,
        inputs={"close": "daily.close"}, params={"periods": 5}, lookback=5,
        category="return_derived", aliases=("LOG_RET_5",),
    ),
    parameterized_spec(
        name="price_change_1", function=_price_change,
        inputs={"close": "daily.close"}, params={"periods": 1}, lookback=1,
        category="return_derived", aliases=("PCT_CHANGE_1",),
    ),
    parameterized_spec(
        name="price_change_5", function=_price_change,
        inputs={"close": "daily.close"}, params={"periods": 5}, lookback=5,
        category="return_derived", aliases=("PCT_CHANGE_5",),
    ),
    parameterized_spec(
        name="reversal_10", function=_reversal_10,
        inputs={"close": "daily.close"}, lookback=10,
        category="return_derived", aliases=("REVERSAL_10",),
    ),
    parameterized_spec(
        name="momentum_acceleration", function=_momentum_acceleration,
        inputs={"close": "daily.close"}, lookback=20,
        category="return_derived", aliases=("MOM_ACCEL",),
    ),
    parameterized_spec(
        name="price_momentum_strength", function=_price_momentum_strength,
        inputs={"close": "daily.close"}, lookback=20,
        category="return_derived", aliases=("MOM_STRENGTH",),
    ),
)


_TECHNICAL_SINGLE_OUTPUT_COMPAT_FACTORS = (
    parameterized_spec(
        name="amount_ratio", function=_amount_ratio,
        inputs={"amount": "daily.amount"}, lookback=5,
        category="technical", aliases=("AMOUNT_RATIO",),
    ),
    parameterized_spec(
        name="percentile_20", function=_price_percentile,
        inputs={"close": "daily.close"}, params={"window": 20}, lookback=20,
        category="technical", aliases=("PERCENTILE_20",),
    ),
    parameterized_spec(
        name="percentile_60", function=_price_percentile,
        inputs={"close": "daily.close"}, params={"window": 60}, lookback=60,
        category="technical", aliases=("PERCENTILE_60",),
    ),
    parameterized_spec(
        name="distance_to_high_20", function=_distance_to_high,
        inputs={"close": "daily.close", "high": "daily.high"}, params={"window": 20}, lookback=20,
        category="technical", aliases=("DIST_HIGH_20",),
    ),
    parameterized_spec(
        name="distance_to_low_20", function=_distance_to_low,
        inputs={"close": "daily.close", "low": "daily.low"}, params={"window": 20}, lookback=20,
        category="technical", aliases=("DIST_LOW_20",),
    ),
    parameterized_spec(
        name="breakout_strength_20", function=_breakout_strength,
        inputs={"close": "daily.close", "high": "daily.high", "low": "daily.low"},
        params={"window": 20, "atr_window": 14}, lookback=34,
        category="technical", aliases=("BREAKOUT_STRENGTH_20",),
    ),
)


_VOLUME_COMPAT_FACTORS = (
    parameterized_spec(
        name="tvma_6", function=_money_ma,
        inputs={"amount": "daily.amount"}, params={"window": 6}, lookback=6,
        category="volume", aliases=("TVMA6", "tvma6"),
    ),
    parameterized_spec(
        name="tvma_20", function=_money_ma,
        inputs={"amount": "daily.amount"}, params={"window": 20}, lookback=20,
        category="volume", aliases=("TVMA20", "tvma20"),
    ),
    parameterized_spec(
        name="tvstd_6", function=_money_std,
        inputs={"amount": "daily.amount"}, params={"window": 6}, lookback=6,
        category="volume", aliases=("TVSTD6", "tvstd6"),
    ),
    parameterized_spec(
        name="tvstd_20", function=_money_std,
        inputs={"amount": "daily.amount"}, params={"window": 20}, lookback=20,
        category="volume", aliases=("TVSTD20", "tvstd20"),
    ),
    parameterized_spec(
        name="money_flow_20", function=_money_ma,
        inputs={"amount": "daily.amount"}, params={"window": 20}, lookback=20,
        category="volume", aliases=("MONEYFLOW20", "moneyflow20"),
    ),
    parameterized_spec(
        name="money_flow_20_trend", function=_money_flow_trend,
        inputs={"close": "daily.close", "amount": "daily.amount"}, lookback=20,
        category="volume", aliases=("MONEYFLOW20_TREND", "moneyflow20_trend"),
    ),
)


_MISC_COMPAT_FACTORS = (
    parameterized_spec(
        name="efficiency_ratio_20", function=_efficiency_ratio_20,
        inputs={"close": "daily.close"}, lookback=20, category="technical",
        aliases=("ER_20",),
    ),
    parameterized_spec(
        name="kama_ratio_20", function=_kama_ratio_20,
        inputs={"close": "daily.close"}, lookback=20, category="technical",
        aliases=("KAMA_RATIO_20",),
    ),
    parameterized_spec(
        name="ma_multi_align", function=_ma_multi_align,
        inputs={"close": "daily.close"}, lookback=60, category="technical",
        aliases=("MA_MULTI_ALIGN",),
    ),
    parameterized_spec(
        name="zero_return_ratio", function=_zero_return_ratio,
        inputs={"close": "daily.close"}, lookback=20, category="liquidity",
        aliases=("ZERO_RETURN_RATIO", "零收益比率", "lot_proxy"),
    ),
)


_PRODUCTION_FACTORS = (
    parameterized_spec(
        name="prod_amt_std", function=_prod_amt_std,
        inputs={"amount": "daily.amount"}, lookback=10, category="production",
        aliases=("PROD_AMT_STD",),
    ),
    parameterized_spec(
        name="prod_close_rank_std", function=_prod_close_rank_std,
        inputs={"close": "daily.close"}, lookback=15, category="production",
        aliases=("PROD_CLOSE_RANK_STD",),
    ),
    parameterized_spec(
        name="prod_close_std", function=_prod_close_std,
        inputs={"close": "daily.close"}, lookback=15, category="production",
        aliases=("PROD_CLOSE_STD",),
    ),
    parameterized_spec(
        name="prod_ret_amt_std", function=_prod_ret_amt_std,
        inputs={"close": "daily.close", "amount": "daily.amount"}, lookback=10,
        category="production", aliases=("PROD_RET_AMT_STD",),
    ),
    parameterized_spec(
        name="prod_pv_neg_corr_10d", function=_prod_pv_neg_corr,
        inputs={"close": "daily.close", "volume": "daily.volume"}, lookback=10,
        category="production", aliases=("PROD_PV_NEG_CORR_10D",),
    ),
    parameterized_spec(
        name="prod_delta_pv_neg_corr", function=_prod_delta_pv_neg_corr,
        inputs={"close": "daily.close", "volume": "daily.volume"}, lookback=20,
        category="production", aliases=("PROD_DELTA_PV_NEG_CORR",),
    ),
    parameterized_spec(
        name="prod_indneut_price_momentum", function=_prod_price_momentum,
        inputs={"close": "daily.close"}, params={"positive": False}, lookback=20,
        category="production", aliases=("PROD_INDNEUT_PRICE_MOMENTUM",),
    ),
    parameterized_spec(
        name="prod_indneut_price_momentum_pos", function=_prod_price_momentum,
        inputs={"close": "daily.close"}, params={"positive": True}, lookback=20,
        category="production", aliases=("PROD_INDNEUT_PRICE_MOMENTUM_POS",),
    ),
    parameterized_spec(
        name="prod_indneut_ret_vol", function=_prod_ret_vol,
        inputs={"close": "daily.close"}, lookback=15, category="production",
        aliases=("PROD_INDNEUT_RET_VOL",),
    ),
    parameterized_spec(
        name="prod_ret_vol_combo", function=_prod_ret_vol_combo,
        inputs={"close": "daily.close", "volume": "daily.volume"}, lookback=15,
        category="production", aliases=("PROD_RET_VOL_COMBO",),
    ),
    parameterized_spec(
        name="prod_reversal_5d", function=_prod_reversal_5d,
        inputs={"close": "daily.close"}, lookback=5, category="production",
        aliases=("PROD_REVERSAL_5D",),
    ),
    parameterized_spec(
        name="prod_pv_anomaly_std", function=_prod_pv_anomaly_std,
        inputs={"close": "daily.close"}, lookback=15, category="production",
        aliases=("PROD_PV_ANOMALY_STD",),
    ),
    parameterized_spec(
        name="prod_vol_mean_decline", function=_prod_vol_mean_decline,
        inputs={"amount": "daily.amount"}, lookback=100, category="production",
        aliases=("PROD_VOL_MEAN_DECLINE",),
    ),
    parameterized_spec(
        name="prod_amp_vol_std", function=_prod_amp_vol_std,
        inputs={"close": "daily.close", "volume": "daily.volume"}, lookback=13,
        category="production", aliases=("PROD_AMP_VOL_STD",),
    ),
    parameterized_spec(
        name="prod_indneut_ret_amt_std", function=_prod_ret_amt_std,
        inputs={"close": "daily.close", "amount": "daily.amount"}, lookback=10,
        category="production", aliases=("PROD_INDNEUT_RET_AMT_STD",),
    ),
    parameterized_spec(
        name="prod_intraday_ret_std", function=_prod_intraday_ret_std,
        inputs={"open_": "daily.open", "close": "daily.close"}, lookback=15,
        category="production", aliases=("PROD_INTRADAY_RET_STD",),
    ),
    parameterized_spec(
        name="prod_vwap_price_std", function=_prod_vwap_price_std,
        inputs={"close": "daily.close", "volume": "daily.volume", "amount": "daily.amount"},
        lookback=15, category="production", aliases=("PROD_VWAP_PRICE_STD",),
    ),
    parameterized_spec(
        name="prod_vwap_vol_combo", function=_prod_vwap_vol_combo,
        inputs={"close": "daily.close", "volume": "daily.volume", "amount": "daily.amount"},
        lookback=13, category="production", aliases=("PROD_VWAP_VOL_COMBO",),
    ),
    parameterized_spec(
        name="prod_indneut_pv_neg_corr", function=_prod_pv_neg_corr,
        inputs={"close": "daily.close", "volume": "daily.volume"}, lookback=10,
        category="production", aliases=("PROD_INDNEUT_PV_NEG_CORR",),
    ),
    parameterized_spec(
        name="prod_rel_volume_momentum", function=_prod_rel_volume_momentum,
        inputs={"amount": "daily.amount"}, params={"positive": False}, lookback=25,
        category="production", aliases=("PROD_REL_VOLUME_MOMENTUM",),
    ),
    parameterized_spec(
        name="prod_rel_volume_momentum_pos", function=_prod_rel_volume_momentum,
        inputs={"amount": "daily.amount"}, params={"positive": True}, lookback=25,
        category="production", aliases=("PROD_REL_VOLUME_MOMENTUM_POS",),
    ),
    parameterized_spec(
        name="prod_vwap_deviation_decay", function=_prod_vwap_deviation_decay,
        inputs={"close": "daily.close", "volume": "daily.volume", "amount": "daily.amount"},
        lookback=5, category="production", aliases=("PROD_VWAP_DEVIATION_DECAY",),
    ),
    parameterized_spec(
        name="prod_low_close_var", function=_prod_low_close_var,
        inputs={"close": "daily.close"}, lookback=20, category="production",
        aliases=("PROD_LOW_CLOSE_VAR",),
    ),
    parameterized_spec(
        name="prod_low_volume_var", function=_prod_low_volume_var,
        inputs={"volume": "daily.volume"}, lookback=20, category="production",
        aliases=("PROD_LOW_VOLUME_VAR",),
    ),
    parameterized_spec(
        name="prod_volume_amplitude", function=_prod_volume_amplitude,
        inputs={"close": "daily.close", "amount": "daily.amount"}, lookback=13,
        category="production", aliases=("PROD_VOLUME_AMPLITUDE",),
    ),
    parameterized_spec(
        name="prod_vol_exchange_ratio", function=_prod_vol_exchange_ratio,
        inputs={"amount": "daily.amount", "volume": "daily.volume"}, lookback=20,
        category="production", aliases=("PROD_VOL_EXCHANGE_RATIO",),
    ),
    parameterized_spec(
        name="prod_fund_flow_corr", function=_prod_fund_flow_corr,
        inputs={"close": "daily.close", "amount": "daily.amount"}, params={"positive": False},
        lookback=60, category="production", aliases=("PROD_FUND_FLOW_CORR",),
    ),
    parameterized_spec(
        name="prod_fund_flow_corr_pos", function=_prod_fund_flow_corr,
        inputs={"close": "daily.close", "amount": "daily.amount"}, params={"positive": True},
        lookback=60, category="production", aliases=("PROD_FUND_FLOW_CORR_POS",),
    ),
    parameterized_spec(
        name="prod_low_turnover_20d", function=_prod_low_turnover_20d,
        inputs={"amount": "daily.amount", "volume": "daily.volume"}, lookback=40,
        category="production", aliases=("PROD_LOW_TURNOVER_20D",),
    ),
    parameterized_spec(
        name="prod_market_cap_inv", function=_prod_market_cap_inv,
        inputs={"market_cap": "fundamental.market_cap"}, category="production",
        aliases=("PROD_MARKET_CAP_INV",),
    ),
    parameterized_spec(
        name="prod_pb_inv", function=_prod_pb_inv,
        inputs={"pb_ratio": "fundamental.pb_ratio"}, category="production",
        aliases=("PROD_PB_INV",),
    ),
)


_FIRST_COHORT_FACTORS = tuple(
    fn.factor_spec
    for fn in (
        ma_5, ma_10, ma_20, ma_60, ma_120,
        ema_5, ema_12, ema_20, ema_10, ema_26,
        rsi_6, rsi_14,
        momentum_20, reversal_20, momentum_10,
        roc_6, roc_12, roc_20,
        bias_5, bias_20,
        boll_width, atr_14, wr_14, cci_14,
        obv, cmf_20, mfi_14, vwma_20, vol_ratio,
        boll_up, boll_down, boll_pct_b, distance_to_high_60,
        macd_line, macd_signal, macd_hist,
        kdj_k, kdj_d, kdj_j,
        body_ratio, high_low_ratio, close_open_ratio, close_location_value,
        realized_volatility_20, value_ratio,
    )
)


FACTORS = _FIRST_COHORT_FACTORS + _EXPRESSION_FACTORS + _FINANCIAL_FACTORS + _PIT_FINANCIAL_FIELD_FACTORS + _FINANCIAL_DIRECT_FIELD_FACTORS + _FINANCIAL_PROFITABILITY_COMPAT_FACTORS + _VALUATION_FACTORS + _DERIVED_VALUATION_FACTORS + _PARAMETERIZED_FACTORS + _EMAC_FACTORS + _VOLUME_FACTORS + _MOMENTUM_FAMILY_FACTORS + _MOMENTUM_EXTRA_FACTORS + _ADVANCED_VOLATILITY_FACTORS + _GUOSHENG_FACTORS + _VOLATILITY_EXTRA_FACTORS + _TECHNICAL_EXTRA_FACTORS + _CANDLESTICK_EXTRA_FACTORS + _BUY_PRESSURE_FACTORS + _HISTORICAL_VOLATILITY_FACTORS + _MONEY_FLOW_FACTORS + _DAVOL_FACTORS + _SENTIMENT_FACTORS + _ARBR_FACTORS + _VOLUME_SENTIMENT_FACTORS + _DEFENSE_SENTIMENT_FACTORS + _QLIB_ALPHA_FACTORS + _RISK_FACTORS + _TALIB_FACTORS + _TECHNICAL_COMPAT_FACTORS + _MOMENTUM_COMPAT_FACTORS + _RETURN_DERIVED_COMPAT_FACTORS + _TECHNICAL_SINGLE_OUTPUT_COMPAT_FACTORS + _VOLUME_COMPAT_FACTORS + _MISC_COMPAT_FACTORS + _FINANCIAL_LIQUIDITY_COMPAT_FACTORS + _PRODUCTION_FACTORS
