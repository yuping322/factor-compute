"""Factor family: volume. Extracted from the former definitions.py."""

from __future__ import annotations

import numpy as np
import quant_core.factors as qf
import quant_core.indicators as qi

from ..authoring.families import family_specs, parameterized_spec


def _rolling_vwap_panel(close, volume, *, window: int):
    volume_sum = qi.ts_sum(volume, window=window)
    return qi.ts_sum(close * volume, window=window) / volume_sum.mask(volume_sum <= 0)


def _apb_indicator_panel(close, volume):
    vwap = _rolling_vwap_panel(close, volume, window=20)
    volume_mean = qi.ma(volume, window=20)
    return (
        (close - vwap)
        / vwap.mask(vwap <= 0)
        * (volume / volume_mean.mask(volume_mean <= 0))
    )


def _buy_pressure_panel(close, volume, *, window: int):
    vwap = _rolling_vwap_panel(close, volume, window=window)
    apb = (close - vwap) / vwap.mask(vwap <= 0)
    positive = apb.clip(lower=0.0)
    return qi.ts_sum(positive, window=window) / qi.ts_sum(
        apb.abs(), window=window
    ).mask(qi.ts_sum(apb.abs(), window=window) <= 0)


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
        aliases_by_window={
            10: ("VSTD10", "vstd10", "vstd_10"),
            20: ("VSTD20", "vstd20", "vstd_20"),
        },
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


def _force_index(close, volume):
    return qi.ts_diff(close) * volume


def _force_index_ma(close, volume):
    return qi.ema(_force_index(close, volume), span=13)


def _price_vwma_ratio(close, volume):
    return (
        qf.value_ratio(close, qi.vwma(close, volume, window=20), zero_denominator="nan")
        - 1.0
    )


def _obv_slope(close, volume):
    if len(close) == 0:
        return close.astype(float).copy()
    return qi.obv(close, volume) - qi.ref(qi.obv(close, volume), periods=5)


_MONEY_FLOW_FACTORS = (
    parameterized_spec(
        name="force_index",
        function=_force_index,
        inputs={"close": "daily.close", "volume": "daily.volume"},
        lookback=1,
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


def _money_ma(amount, *, window: int):
    return qi.ma(amount, window=window)


def _money_std(amount, *, window: int):
    return qi.ts_std(amount, window=window)


def _money_flow_trend(close, amount):
    total_money = qi.ts_sum(amount, window=20)
    up_days = qi.ts_count(qi.ts_diff(close) > 0, window=5)
    trend = (up_days / 5.0).where(up_days >= 2, 0.3)
    return total_money * trend


_VOLUME_COMPAT_FACTORS = (
    parameterized_spec(
        name="tvma_6",
        function=_money_ma,
        inputs={"amount": "daily.amount"},
        params={"window": 6},
        lookback=6,
        category="volume",
        aliases=("TVMA6", "tvma6"),
    ),
    parameterized_spec(
        name="tvma_20",
        function=_money_ma,
        inputs={"amount": "daily.amount"},
        params={"window": 20},
        lookback=20,
        category="volume",
        aliases=("TVMA20", "tvma20"),
    ),
    parameterized_spec(
        name="tvstd_6",
        function=_money_std,
        inputs={"amount": "daily.amount"},
        params={"window": 6},
        lookback=6,
        category="volume",
        aliases=("TVSTD6", "tvstd6"),
    ),
    parameterized_spec(
        name="tvstd_20",
        function=_money_std,
        inputs={"amount": "daily.amount"},
        params={"window": 20},
        lookback=20,
        category="volume",
        aliases=("TVSTD20", "tvstd20"),
    ),
    parameterized_spec(
        name="money_flow_20",
        function=_money_ma,
        inputs={"amount": "daily.amount"},
        params={"window": 20},
        lookback=20,
        category="volume",
        aliases=("MONEYFLOW20", "moneyflow20"),
    ),
    parameterized_spec(
        name="money_flow_20_trend",
        function=_money_flow_trend,
        inputs={"close": "daily.close", "amount": "daily.amount"},
        lookback=20,
        category="volume",
        aliases=("MONEYFLOW20_TREND", "moneyflow20_trend"),
    ),
)
