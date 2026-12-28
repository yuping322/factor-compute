"""Factor family: momentum. Extracted from the former definitions.py."""

from __future__ import annotations

import numpy as np
import quant_core.factors as qf
import quant_core.indicators as qi

from ..authoring.families import family_specs, parameterized_spec

_MOMENTUM_FAMILY_FACTORS = family_specs(
    prefix="cci",
    windows=(10, 15, 20, 88),
    function=qi.cci,
    inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"},
    category="momentum",
    alias_template="CCI{window}",
)


def _aroon_component(series, *, window: int, high: bool):
    position = (
        qi.ts_argmax(series, window=window)
        if high
        else qi.ts_argmin(series, window=window)
    )
    result = (position + 1.0) / window * 100.0
    result.iloc[: max(0, window - 1)] = np.nan
    return result.where(series.notna())


def _mass(high, low):
    ema1 = qi.ema(high - low, span=9)
    ema2 = qi.ema(ema1, span=9)
    return qi.ts_sum(qf.value_ratio(ema1, ema2, zero_denominator="zero"), window=25)


def _bbic(close):
    bbi = (
        qi.ma(close, window=3)
        + qi.ma(close, window=6)
        + qi.ma(close, window=12)
        + qi.ma(close, window=24)
    ) / 4.0
    return qf.value_ratio(bbi, close, zero_denominator="nan").clip(
        lower=-20.0, upper=20.0
    )


def _bear_power(low, close):
    return qf.value_ratio(low - qi.ema(close, span=13), close, zero_denominator="nan")


def _bull_power(high, close):
    return qf.value_ratio(high - qi.ema(close, span=13), close, zero_denominator="nan")


def _price_ma(close, *, window: int):
    return (
        qf.value_ratio(close, qi.ma(close, window=window), zero_denominator="nan") - 1.0
    )


def _vpt(close, volume, *, window: int | None = None):
    prev = qi.ref(close, periods=1)
    vpt = (close / prev.mask(prev == 0) - 1.0) * volume
    return vpt if window is None else qi.ma(vpt, window=window)


def _volume_1m(volume, close):
    prev = qi.ref(close, periods=1)
    returns = close / prev.mask(prev == 0) - 1.0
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
        lookback=1,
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


def _cr20(high, low):
    mid = (high + low).shift(1) / 2.0
    rise = (high - mid).clip(lower=0)
    fall = (mid - low).clip(lower=0)
    rise_sum = qi.ts_sum(rise, window=20)
    fall_sum = qi.ts_sum(fall, window=20)
    return (
        rise_sum.div(fall_sum.where(fall_sum != 0)).mul(100).where(fall_sum != 0, 100.0)
    )


def _plrc(close, *, window: int):
    ma = qi.ma(close, window=window)
    normalized = close.div(ma.mask(ma == 0))
    return qi.ts_slope(normalized, window=window)


def _reversal_shift(close, *, periods: int, negate: bool = False):
    prev = qi.ref(close, periods=periods)
    result = close.div(prev.mask(prev == 0)) - 1.0
    return -result if negate else result


def _vroc12_price_rev(close):
    roc12 = _reversal_shift(close, periods=12)
    mom5 = _reversal_shift(close, periods=5)
    return (-roc12).where(mom5 > -0.15)


def _log_return(close, *, periods: int):
    prev = qi.ref(close, periods=periods)
    return np.log(
        close.div(prev.mask(prev == 0)).clip(lower=1e-10, upper=1e10)
    )


def _price_change(close, *, periods: int):
    prev = qi.ref(close, periods=periods)
    return close.div(prev.mask(prev == 0)) - 1.0


def _reversal_10(close):
    return -_price_change(close, periods=10)


def _momentum_acceleration(close):
    return _price_change(close, periods=5) - _price_change(close, periods=20)


def _price_momentum_strength(close):
    return _price_change(close, periods=20).abs()


_MOMENTUM_COMPAT_FACTORS = (
    parameterized_spec(
        name="cr_20",
        function=_cr20,
        inputs={"high": "daily.high", "low": "daily.low"},
        lookback=20,
        category="momentum",
        aliases=("CR20",),
    ),
    parameterized_spec(
        name="plrc_6",
        function=_plrc,
        inputs={"close": "daily.close"},
        params={"window": 6},
        lookback=10,
        category="momentum",
        aliases=("PLRC6",),
    ),
    parameterized_spec(
        name="plrc_12",
        function=_plrc,
        inputs={"close": "daily.close"},
        params={"window": 12},
        lookback=22,
        category="momentum",
        aliases=("PLRC12",),
    ),
    parameterized_spec(
        name="plrc_24",
        function=_plrc,
        inputs={"close": "daily.close"},
        params={"window": 24},
        lookback=46,
        category="momentum",
        aliases=("PLRC24",),
    ),
    parameterized_spec(
        name="reversal_1y",
        function=_reversal_shift,
        inputs={"close": "daily.close"},
        params={"periods": 250, "negate": False},
        lookback=250,
        category="momentum",
        aliases=("REVERSAL_1Y", "long_term_reversal_1y"),
    ),
    parameterized_spec(
        name="reversal_2y",
        function=_reversal_shift,
        inputs={"close": "daily.close"},
        params={"periods": 400, "negate": False},
        lookback=400,
        category="momentum",
        aliases=("REVERSAL_2Y", "long_term_reversal_2y"),
    ),
    parameterized_spec(
        name="reversal_5y",
        function=_reversal_shift,
        inputs={"close": "daily.close"},
        params={"periods": 504, "negate": True},
        lookback=504,
        category="momentum",
        aliases=("REVERSAL_5Y", "long_term_reversal_5y", "long_term_reversal"),
    ),
    parameterized_spec(
        name="vroc12_price_rev",
        function=_vroc12_price_rev,
        inputs={"close": "daily.close"},
        lookback=12,
        category="momentum",
        aliases=("VROC12_PRICE_REV", "vroc12_price_reversal"),
    ),
)


_RETURN_DERIVED_COMPAT_FACTORS = (
    parameterized_spec(
        name="log_return_1",
        function=_log_return,
        inputs={"close": "daily.close"},
        params={"periods": 1},
        lookback=1,
        category="return_derived",
        aliases=("LOG_RET_1",),
    ),
    parameterized_spec(
        name="log_return_5",
        function=_log_return,
        inputs={"close": "daily.close"},
        params={"periods": 5},
        lookback=5,
        category="return_derived",
        aliases=("LOG_RET_5",),
    ),
    parameterized_spec(
        name="price_change_1",
        function=_price_change,
        inputs={"close": "daily.close"},
        params={"periods": 1},
        lookback=1,
        category="return_derived",
        aliases=("PCT_CHANGE_1",),
    ),
    parameterized_spec(
        name="price_change_5",
        function=_price_change,
        inputs={"close": "daily.close"},
        params={"periods": 5},
        lookback=5,
        category="return_derived",
        aliases=("PCT_CHANGE_5",),
    ),
    parameterized_spec(
        name="reversal_10",
        function=_reversal_10,
        inputs={"close": "daily.close"},
        lookback=10,
        category="return_derived",
        aliases=("REVERSAL_10",),
    ),
    parameterized_spec(
        name="momentum_acceleration",
        function=_momentum_acceleration,
        inputs={"close": "daily.close"},
        lookback=20,
        category="return_derived",
        aliases=("MOM_ACCEL",),
    ),
    parameterized_spec(
        name="price_momentum_strength",
        function=_price_momentum_strength,
        inputs={"close": "daily.close"},
        lookback=20,
        category="return_derived",
        aliases=("MOM_STRENGTH",),
    ),
)
