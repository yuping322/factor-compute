"""Factor family: alpha. Extracted from the former definitions.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import quant_core.factors as qf
import quant_core.indicators as qi

from ..authoring.families import parameterized_spec
from ._shared import _simple_returns, _strict_corr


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
    return -_strict_corr(
        qi.ts_rank(close, window=7), qi.ts_rank(volume, window=7), window=7
    )


def _alpha101_061(open_, close):
    return qi.ts_rank(open_, window=10) * qi.ts_rank(
        qi.ts_diff(close, periods=5).abs(), window=5
    )


def _alpha101_064(close):
    delta = qi.ts_diff(close, periods=7)
    return np.sign(delta) * qi.ts_rank(delta.abs(), window=10)


def _alpha101_063(close):
    return np.sign(qi.ts_diff(close, periods=3)) * qi.ts_rank(
        qi.ts_diff(close, periods=10).abs() / close.mask(close == 0), window=10
    )


def _alpha101_rank_pair(
    close, open_, volume, *, window: int, volume_first: bool, negative: bool
):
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
    value = (
        1.0
        - _expanding_rank(range_ratio)
        - _expanding_rank(qi.ts_diff(close, periods=3))
        + np.sign(scaled)
    )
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
    return (
        qi.ts_rank(volume, window=32)
        * (1.0 - qi.ts_rank(close, window=32))
        * (1.0 - qi.ts_rank(returns, window=32))
    )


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
    return -_expanding_rank(high - qi.ma(close, window=2)) * _expanding_rank(
        high - close
    )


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
    value = (
        1.5 * first
        + _expanding_rank(qi.ts_diff(close, periods=16).abs())
        + 0.5 * second
        - 3.0 * qi.lowest(close, window=4)
    )
    return -value


def _alpha101_035(open_, close):
    ratio = qi.ts_diff(close, periods=12).abs() / open_.mask(open_ == 0)
    return _expanding_rank(qi.ts_rank(ratio, window=20)) * np.sign(
        qi.ts_diff(close, periods=12)
    )


def _alpha101_049(volume):
    ratio = volume.abs() / qi.ma(volume.abs(), window=20).mask(
        qi.ma(volume.abs(), window=20) == 0
    )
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
    corr = _strict_corr(
        qi.ts_rank(volume, window=5), qi.ts_rank(high, window=5), window=5
    )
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
    return (
        qi.ts_sum(up_volume, window=26)
        / qi.ts_sum(down_volume, window=26).mask(qi.ts_sum(down_volume, window=26) == 0)
        * 100.0
    )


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
    sign_sum = (
        np.sign(qi.ts_diff(close, periods=1))
        + np.sign(close - qi.ref(close, periods=2))
        + np.sign(close - qi.ref(close, periods=3))
    )
    return (
        -_expanding_rank(sign_sum)
        * qi.ts_sum(volume, window=5)
        / qi.ts_sum(volume, window=20).mask(qi.ts_sum(volume, window=20) == 0)
    )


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
    return qi.ts_sum(up, window=12) / (
        qi.ts_sum(up, window=12) + qi.ts_sum(down, window=12)
    ).mask((qi.ts_sum(up, window=12) + qi.ts_sum(down, window=12)) == 0)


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
    return qi.ts_sum(
        ((close - low) - (high - close)) / (high - low).mask(high == low) * volume,
        window=20,
    )


def _alpha191_059(high, volume):
    return -_strict_corr(high, _expanding_rank(volume), window=5)


def _alpha191_060(close):
    delta = qi.ts_diff(close, periods=1)
    return (
        _sma_wilder(delta.clip(lower=0.0), window=6)
        / _sma_wilder(delta.abs(), window=6)
        * 100.0
    )


def _alpha191_062(close):
    return qi.ma(close, window=6) / close.mask(close == 0)


def _alpha191_063(close):
    mean = qi.ma(close, window=6)
    return (close - mean) / mean.mask(mean == 0) * 100.0


def _alpha191_064(close):
    delta = qi.ts_diff(close, periods=1)
    return (
        _sma_wilder(delta.clip(lower=0.0), window=24)
        / _sma_wilder(delta.abs(), window=24)
        * 100.0
    )


def _alpha191_065(high, low, volume):
    hl2 = (high + low) / 2.0
    previous_hl2 = (qi.ref(high, periods=1) + qi.ref(low, periods=1)) / 2.0
    value = (hl2 - previous_hl2) * (high - low) / volume.mask(volume == 0)
    # SMA(X, 15, 2) has alpha=2/15, equivalent to EMA span=14.
    return qi.ema(value, span=14)


def _alpha191_066(open_, high, low):
    previous_high = qi.ref(high, periods=1)
    previous_low = qi.ref(low, periods=1)
    dtm = (
        (high - previous_high)
        .clip(lower=0.0)
        .where(high > previous_high, (high - open_).clip(lower=0.0))
    )
    dbm = (
        (previous_low - low)
        .clip(lower=0.0)
        .where(low < previous_low, (open_ - low).clip(lower=0.0))
    )
    sum_dtm = qi.ts_sum(dtm, window=20)
    sum_dbm = qi.ts_sum(dbm, window=20)
    ratio_dtm = (sum_dtm - sum_dbm) / sum_dtm.mask(sum_dtm == 0)
    ratio_dbm = (sum_dtm - sum_dbm) / sum_dbm.mask(sum_dbm == 0)
    result = ratio_dbm.mask(sum_dtm == sum_dbm, 0.0)
    return result.mask(sum_dtm > sum_dbm, ratio_dtm)


def _alpha191_067(close):
    # GTJA Alpha191 #067: SMA(MAX(CLOSE-DELAY(CLOSE,1),0),24,1) / SMA(ABS(CLOSE-DELAY(CLOSE,1)),24,1) * 100
    delta = qi.ts_diff(close, periods=1)
    denom = _sma_wilder(delta.abs(), window=24)
    return _sma_wilder(delta.clip(lower=0.0), window=24) / denom.mask(denom == 0) * 100.0


def _alpha191_068(high, low, volume):
    # GTJA Alpha191 #068: SMA(((HIGH+LOW)/2 - (DELAY(HIGH,1)+DELAY(LOW,1))/2) * (HIGH-LOW)/VOLUME, 15, 2)
    mid = 0.5 * (high + low)
    raw = (mid - qi.ref(mid, periods=1)) * (high - low) / volume.mask(volume == 0)
    return qi.ema(raw, span=14)


def _alpha191_076(close):
    delta = qi.ts_diff(close, periods=1)
    return (
        _sma_wilder(delta.clip(lower=0.0), window=12)
        / _sma_wilder(delta.abs(), window=12)
        * 100.0
    )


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
    return (
        _sma_wilder(delta.clip(lower=0.0), window=6)
        / _sma_wilder(delta.abs(), window=6)
        * 100.0
    )


def _alpha191_100(low):
    days_since_low = qi.ts_argmin(low, window=20)
    result = (20.0 - days_since_low) / 20.0 * 100.0
    result.iloc[:19] = np.nan
    return result


def _alpha191_103(close):
    return close - qi.ref(close, periods=20)


def _alpha191_115(open_, high, low):
    return (
        qi.ts_sum(high - open_, window=20)
        / qi.ts_sum(open_ - low, window=20).mask(qi.ts_sum(open_ - low, window=20) == 0)
        * 100.0
    )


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
    corr = _strict_corr(
        _expanding_rank(high), _expanding_rank(qi.ma(volume, window=15)), window=9
    )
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
    return (
        qi.ma(close, window=3)
        + qi.ma(close, window=6)
        + qi.ma(close, window=12)
        + qi.ma(close, window=24)
    ) / 4.0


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
    true_range = np.maximum(
        np.maximum(high - low, (previous - high).abs()), (previous - low).abs()
    )
    return qi.ma(true_range, window=12)


def _alpha191_164(close):
    delta = qi.ts_diff(close, periods=1)
    positive = delta.where(delta > 0, 0.0).fillna(0.0)
    return qi.ts_sum(positive, window=12)


def _alpha191_165(high, low, close):
    previous = qi.ref(close, periods=1)
    true_range = np.maximum(
        np.maximum(high - low, (previous - high).abs()), (previous - low).abs()
    )
    return qi.ma(true_range, window=20)


def _alpha191_166(volume):
    mean20 = qi.ma(volume, window=20)
    return -volume / mean20.mask(mean20 == 0)


def _alpha191_173(high, low, close):
    previous = qi.ref(close, periods=1)
    true_range = np.maximum(
        np.maximum(high - low, (previous - high).abs()), (previous - low).abs()
    )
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
    result = (
        _strict_corr(qi.ma(volume, window=20), low, window=5)
        + (high + low) / 2.0
        - close
    )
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
    value = (close - lower).where(
        close > previous, (close - upper).where(close < previous, 0.0)
    )
    value = value.where(previous.notna())
    return qi.ts_sum(value, window=6, min_periods=5)


def _alpha191_003(high, low, close):
    return _alpha191_001(high, low, close)


def _alpha191_007(high, low, close, volume):
    diff = (high + low + close) / 3.0 - close
    return (
        _expanding_rank(qi.highest(diff, window=3))
        + _expanding_rank(qi.lowest(diff, window=3))
    ) * _expanding_rank(qi.ts_diff(volume, periods=3))


def _alpha191_009(high, low, volume):
    midpoint_delta = (high + low) / 2.0 - qi.ref((high + low) / 2.0, periods=1)
    value = midpoint_delta * (high - low) / volume.mask(volume == 0)
    return qi.ema(value, span=6)


def _alpha191_011(open_, close, high, low):
    vwap = (high + low + close) / 3.0
    return _expanding_rank(open_ - qi.ma(vwap, window=10)) * (
        -_expanding_rank((close - vwap).abs())
    )


def _alpha191_015(high, low, close, volume):
    vwap = (high + low + close) / 3.0
    corr = _strict_corr(
        qi.ts_rank(volume, window=5), qi.ts_rank(vwap, window=5), window=5
    )
    return -qi.highest(_expanding_rank(corr), window=5)


def _alpha191_016(high, low, close):
    vwap = (high + low + close) / 3.0
    base = _expanding_rank(vwap - qi.highest(vwap, window=15))
    exponent = qi.ts_diff(close, periods=5).clip(lower=-20.0, upper=20.0)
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
    ret = (close - qi.ref(close, periods=1)) / qi.ref(close, periods=1).mask(
        qi.ref(close, periods=1) == 0
    )
    return _sma_wilder(ret**2, window=20)


def _alpha191_030(high, volume):
    corr = _strict_corr(_expanding_rank(high), _expanding_rank(volume), window=3)
    return -qi.ts_sum(_expanding_rank(corr), window=3)


def _alpha191_031(high, volume):
    return _alpha191_030(high, volume)


def _alpha191_037(high):
    return (-qi.ts_diff(high, periods=2)).where(qi.ma(high, window=20) < high, 0.0)


def _alpha191_041(high, volume):
    return -_expanding_rank(qi.ts_std(high, window=10)) * _strict_corr(
        high, volume, window=10
    )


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
    corr = _strict_corr(
        qi.ts_rank(volume, window=10), qi.ts_rank(close, window=10), window=10
    )
    decayed = qf.decay_linear(corr, window=10)
    result = -_expanding_rank(qi.ts_rank(decayed, window=10))
    result.iloc[:18] = np.nan
    return result


def _alpha101_030(close):
    return (
        -qi.ts_rank(_expanding_rank(close), window=10)
        * qi.ts_diff(close, periods=5)
        * _expanding_rank(
            close / qi.ref(close, periods=5).mask(qi.ref(close, periods=5) == 0) - 1.0
        )
    )


def _alpha101_046(close):
    delta = qi.ts_diff(close, periods=4)
    return qi.highest(_expanding_rank(delta.abs()), window=5) * np.sign(delta)


def _alpha101_083(high, volume):
    return -_expanding_rank(
        _strict_cov(_expanding_rank(high), _expanding_rank(volume), window=5)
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
        name="alpha191_020",
        function=_alpha191_020,
        inputs={"close": "daily.close"},
        lookback=11,
        category="alpha191",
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
        name="alpha191_045",
        function=_alpha191_045,
        inputs={"close": "daily.close"},
        lookback=24,
        category="alpha191",
        aliases=("alpha191_045", "Alpha191_045"),
    ),
    parameterized_spec(
        name="alpha191_046",
        function=_alpha191_046,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"},
        lookback=14,
        category="alpha191",
        aliases=("alpha191_046", "Alpha191_046"),
    ),
    parameterized_spec(
        name="alpha191_047",
        function=_alpha191_047,
        inputs={"close": "daily.close", "volume": "daily.volume"},
        lookback=20,
        category="alpha191",
        aliases=("alpha191_047", "Alpha191_047"),
    ),
    parameterized_spec(
        name="alpha191_048",
        function=_alpha191_048,
        inputs={"high": "daily.high", "low": "daily.low"},
        lookback=12,
        category="alpha191",
        aliases=("alpha191_048", "Alpha191_048"),
    ),
    parameterized_spec(
        name="alpha191_049",
        function=_alpha191_049,
        inputs={"high": "daily.high", "low": "daily.low"},
        lookback=12,
        category="alpha191",
        aliases=("alpha191_049", "Alpha191_049"),
    ),
    parameterized_spec(
        name="alpha191_050",
        function=_alpha191_050,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"},
        lookback=26,
        category="alpha191",
        aliases=("alpha191_050", "Alpha191_050"),
    ),
    parameterized_spec(
        name="alpha191_051",
        function=_alpha191_051,
        inputs={"close": "daily.close"},
        lookback=12,
        category="alpha191",
        aliases=("alpha191_051", "Alpha191_051"),
    ),
    parameterized_spec(
        name="alpha191_055",
        function=_alpha191_055,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"},
        lookback=11,
        category="alpha191",
        aliases=("alpha191_055", "Alpha191_055"),
    ),
    parameterized_spec(
        name="alpha191_056",
        function=_alpha191_056,
        inputs={"close": "daily.close"},
        lookback=20,
        category="alpha191",
        aliases=("alpha191_056", "Alpha191_056"),
    ),
    parameterized_spec(
        name="alpha191_057",
        function=_alpha191_057,
        inputs={
            "high": "daily.high",
            "low": "daily.low",
            "close": "daily.close",
            "volume": "daily.volume",
        },
        lookback=20,
        category="alpha191",
        aliases=("alpha191_057", "Alpha191_057"),
    ),
    parameterized_spec(
        name="alpha191_059",
        function=_alpha191_059,
        inputs={"high": "daily.high", "volume": "daily.volume"},
        lookback=5,
        category="alpha191",
        aliases=("alpha191_059", "Alpha191_059"),
    ),
    parameterized_spec(
        name="alpha191_060",
        function=_alpha191_060,
        inputs={"close": "daily.close"},
        lookback=6,
        category="alpha191",
        aliases=("alpha191_060", "Alpha191_060"),
    ),
    parameterized_spec(
        name="alpha191_062",
        function=_alpha191_062,
        inputs={"close": "daily.close"},
        lookback=6,
        category="alpha191",
        aliases=("alpha191_062", "Alpha191_062"),
    ),
    parameterized_spec(
        name="alpha191_063",
        function=_alpha191_063,
        inputs={"close": "daily.close"},
        lookback=6,
        category="alpha191",
        aliases=("alpha191_063", "Alpha191_063"),
    ),
    parameterized_spec(
        name="alpha191_064",
        function=_alpha191_064,
        inputs={"close": "daily.close"},
        lookback=24,
        category="alpha191",
        aliases=("alpha191_064", "Alpha191_064"),
    ),
    parameterized_spec(
        name="alpha191_065",
        function=_alpha191_065,
        inputs={"high": "daily.high", "low": "daily.low", "volume": "daily.volume"},
        lookback=15,
        category="alpha191",
        aliases=("alpha191_065", "Alpha191_065"),
    ),
    parameterized_spec(
        name="alpha191_066",
        function=_alpha191_066,
        inputs={"open_": "daily.open", "high": "daily.high", "low": "daily.low"},
        lookback=20,
        category="alpha191",
        aliases=("alpha191_066", "Alpha191_066"),
    ),
    parameterized_spec(
        name="alpha191_067",
        function=_alpha191_067,
        inputs={"close": "daily.close"},
        lookback=24,
        category="alpha191",
        aliases=("alpha191_067", "Alpha191_067"),
    ),
    parameterized_spec(
        name="alpha191_068",
        function=_alpha191_068,
        inputs={"high": "daily.high", "low": "daily.low", "volume": "daily.volume"},
        lookback=16,
        category="alpha191",
        aliases=("alpha191_068", "Alpha191_068"),
    ),
    parameterized_spec(
        name="alpha191_076",
        function=_alpha191_076,
        inputs={"close": "daily.close"},
        lookback=12,
        category="alpha191",
        aliases=("alpha191_076", "Alpha191_076"),
    ),
    parameterized_spec(
        name="alpha191_077",
        function=_alpha191_077,
        inputs={"volume": "daily.volume"},
        lookback=5,
        category="alpha191",
        aliases=("alpha191_077", "Alpha191_077"),
    ),
    parameterized_spec(
        name="alpha191_084",
        function=_alpha191_084,
        inputs={"volume": "daily.volume"},
        lookback=21,
        category="alpha191",
        aliases=("alpha191_084", "Alpha191_084"),
    ),
    parameterized_spec(
        name="alpha191_085",
        function=_alpha191_085,
        inputs={"close": "daily.close"},
        lookback=20,
        category="alpha191",
        aliases=("alpha191_085", "Alpha191_085"),
    ),
    parameterized_spec(
        name="alpha191_092",
        function=_alpha191_092,
        inputs={"close": "daily.close", "volume": "daily.volume"},
        lookback=20,
        category="alpha191",
        aliases=("alpha191_092", "Alpha191_092"),
    ),
    parameterized_spec(
        name="alpha191_094",
        function=_alpha191_094,
        inputs={"volume": "daily.volume"},
        lookback=10,
        category="alpha191",
        aliases=("alpha191_094", "Alpha191_094"),
    ),
    parameterized_spec(
        name="alpha191_097",
        function=_alpha191_097,
        inputs={"volume": "daily.volume"},
        lookback=20,
        category="alpha191",
        aliases=("alpha191_097", "Alpha191_097"),
    ),
    parameterized_spec(
        name="alpha191_069",
        function=_alpha191_069,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"},
        lookback=20,
        category="alpha191",
        aliases=("alpha191_069", "Alpha191_069"),
    ),
    parameterized_spec(
        name="alpha191_078",
        function=_alpha191_078,
        inputs={"volume": "daily.volume"},
        lookback=21,
        category="alpha191",
        aliases=("alpha191_078", "Alpha191_078"),
    ),
    parameterized_spec(
        name="alpha191_079",
        function=_alpha191_079,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"},
        lookback=25,
        category="alpha191",
        aliases=("alpha191_079", "Alpha191_079"),
    ),
    parameterized_spec(
        name="alpha191_081",
        function=_alpha191_081,
        inputs={"close": "daily.close", "volume": "daily.volume"},
        lookback=20,
        category="alpha191",
        aliases=("alpha191_081", "Alpha191_081"),
    ),
    parameterized_spec(
        name="alpha191_086",
        function=_alpha191_086,
        inputs={"close": "daily.close"},
        lookback=35,
        category="alpha191",
        aliases=("alpha191_086", "Alpha191_086"),
    ),
    parameterized_spec(
        name="alpha191_091",
        function=_alpha191_091,
        inputs={"close": "daily.close", "volume": "daily.volume"},
        lookback=30,
        category="alpha191",
        aliases=("alpha191_091", "Alpha191_091"),
    ),
    parameterized_spec(
        name="alpha191_093",
        function=_alpha191_093,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"},
        lookback=15,
        category="alpha191",
        aliases=("alpha191_093", "Alpha191_093"),
    ),
    parameterized_spec(
        name="alpha191_099",
        function=_alpha191_099,
        inputs={"volume": "daily.volume"},
        lookback=6,
        category="alpha191",
        aliases=("alpha191_099", "Alpha191_099"),
    ),
    parameterized_spec(
        name="alpha191_100",
        function=_alpha191_100,
        inputs={"low": "daily.low"},
        lookback=20,
        category="alpha191",
        aliases=("alpha191_100", "Alpha191_100"),
    ),
    parameterized_spec(
        name="alpha191_103",
        function=_alpha191_103,
        inputs={"close": "daily.close"},
        lookback=20,
        category="alpha191",
        aliases=("alpha191_103", "Alpha191_103"),
    ),
    parameterized_spec(
        name="alpha191_115",
        function=_alpha191_115,
        inputs={"open_": "daily.open", "high": "daily.high", "low": "daily.low"},
        lookback=20,
        category="alpha191",
        aliases=("alpha191_115", "Alpha191_115"),
    ),
    parameterized_spec(
        name="alpha191_117",
        function=_alpha191_117,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"},
        category="alpha191",
        aliases=("alpha191_117", "Alpha191_117"),
    ),
    parameterized_spec(
        name="alpha191_123",
        function=_alpha191_123,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"},
        category="alpha191",
        aliases=("alpha191_123", "Alpha191_123"),
    ),
    parameterized_spec(
        name="alpha191_126",
        function=_alpha191_126,
        inputs={"close": "daily.close"},
        lookback=12,
        category="alpha191",
        aliases=("alpha191_126", "Alpha191_126"),
    ),
    parameterized_spec(
        name="alpha191_129",
        function=_alpha191_129,
        inputs={"close": "daily.close", "volume": "daily.volume"},
        lookback=20,
        category="alpha191",
        aliases=("alpha191_129", "Alpha191_129"),
    ),
    parameterized_spec(
        name="alpha191_131",
        function=_alpha191_131,
        inputs={"close": "daily.close", "volume": "daily.volume"},
        lookback=12,
        category="alpha191",
        aliases=("alpha191_131", "Alpha191_131"),
    ),
    parameterized_spec(
        name="alpha191_136",
        function=_alpha191_136,
        inputs={"open_": "daily.open", "volume": "daily.volume"},
        lookback=10,
        category="alpha191",
        aliases=("alpha191_136", "Alpha191_136"),
    ),
    parameterized_spec(
        name="alpha191_138",
        function=_alpha191_138,
        inputs={"high": "daily.high", "volume": "daily.volume"},
        lookback=15,
        category="alpha191",
        aliases=("alpha191_138", "Alpha191_138"),
    ),
    parameterized_spec(
        name="alpha191_142",
        function=_alpha191_142,
        inputs={"volume": "daily.volume"},
        lookback=26,
        category="alpha191",
        aliases=("alpha191_142", "Alpha191_142"),
    ),
    parameterized_spec(
        name="alpha191_147",
        function=_alpha191_147,
        inputs={
            "high": "daily.high",
            "low": "daily.low",
            "close": "daily.close",
            "volume": "daily.volume",
        },
        category="alpha191",
        aliases=("alpha191_147", "Alpha191_147"),
    ),
    parameterized_spec(
        name="alpha191_148",
        function=_alpha191_148,
        inputs={"close": "daily.close"},
        lookback=39,
        category="alpha191",
        aliases=("alpha191_148", "Alpha191_148"),
    ),
    parameterized_spec(
        name="alpha191_150",
        function=_alpha191_150,
        inputs={"close": "daily.close"},
        lookback=24,
        category="alpha191",
        aliases=("alpha191_150", "Alpha191_150"),
    ),
    parameterized_spec(
        name="alpha191_152",
        function=_alpha191_152,
        inputs={"volume": "daily.volume"},
        lookback=35,
        category="alpha191",
        aliases=("alpha191_152", "Alpha191_152"),
    ),
    parameterized_spec(
        name="alpha191_155",
        function=_alpha191_155,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"},
        lookback=14,
        category="alpha191",
        aliases=("alpha191_155", "Alpha191_155"),
    ),
    parameterized_spec(
        name="alpha191_158",
        function=_alpha191_158,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"},
        lookback=12,
        category="alpha191",
        aliases=("alpha191_158", "Alpha191_158"),
    ),
    parameterized_spec(
        name="alpha191_164",
        function=_alpha191_164,
        inputs={"close": "daily.close"},
        lookback=12,
        category="alpha191",
        aliases=("alpha191_164", "Alpha191_164"),
    ),
    parameterized_spec(
        name="alpha191_165",
        function=_alpha191_165,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"},
        lookback=20,
        category="alpha191",
        aliases=("alpha191_165", "Alpha191_165"),
    ),
    parameterized_spec(
        name="alpha191_166",
        function=_alpha191_166,
        inputs={"volume": "daily.volume"},
        lookback=20,
        category="alpha191",
        aliases=("alpha191_166", "Alpha191_166"),
    ),
    parameterized_spec(
        name="alpha191_173",
        function=_alpha191_173,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"},
        lookback=6,
        category="alpha191",
        aliases=("alpha191_173", "Alpha191_173"),
    ),
    parameterized_spec(
        name="alpha191_175",
        function=_alpha191_175,
        inputs={"high": "daily.high"},
        lookback=20,
        category="alpha191",
        aliases=("alpha191_175", "Alpha191_175"),
    ),
    parameterized_spec(
        name="alpha191_176",
        function=_alpha191_176,
        inputs={"close": "daily.close", "volume": "daily.volume"},
        lookback=1,
        category="alpha191",
        aliases=("alpha191_176", "Alpha191_176"),
    ),
    parameterized_spec(
        name="alpha191_184",
        function=_alpha191_184,
        inputs={"open_": "daily.open", "close": "daily.close"},
        category="alpha191",
        aliases=("alpha191_184", "Alpha191_184"),
    ),
    parameterized_spec(
        name="alpha191_186",
        function=_alpha191_186,
        inputs={"open_": "daily.open", "high": "daily.high"},
        lookback=20,
        category="alpha191",
        aliases=("alpha191_186", "Alpha191_186"),
    ),
    parameterized_spec(
        name="alpha191_187",
        function=_alpha191_187,
        inputs={"high": "daily.high", "low": "daily.low"},
        lookback=10,
        category="alpha191",
        aliases=("alpha191_187", "Alpha191_187"),
    ),
    parameterized_spec(
        name="alpha191_188",
        function=_alpha191_188,
        inputs={"close": "daily.close"},
        lookback=11,
        category="alpha191",
        aliases=("alpha191_188", "Alpha191_188"),
    ),
    parameterized_spec(
        name="alpha191_190",
        function=_alpha191_190,
        inputs={
            "high": "daily.high",
            "low": "daily.low",
            "close": "daily.close",
            "volume": "daily.volume",
        },
        lookback=24,
        category="alpha191",
        aliases=("alpha191_190", "Alpha191_190"),
    ),
    parameterized_spec(
        name="alpha191_191",
        function=_alpha191_191,
        inputs={"close": "daily.close"},
        lookback=80,
        category="alpha191",
        aliases=("alpha191_191", "Alpha191_191"),
    ),
    parameterized_spec(
        name="alpha191_007",
        function=_alpha191_007,
        inputs={
            "high": "daily.high",
            "low": "daily.low",
            "close": "daily.close",
            "volume": "daily.volume",
        },
        lookback=3,
        category="alpha191",
        aliases=("alpha191_007", "Alpha191_007"),
    ),
    parameterized_spec(
        name="alpha191_009",
        function=_alpha191_009,
        inputs={"high": "daily.high", "low": "daily.low", "volume": "daily.volume"},
        lookback=6,
        category="alpha191",
        aliases=("alpha191_009", "Alpha191_009"),
    ),
    parameterized_spec(
        name="alpha191_011",
        function=_alpha191_011,
        inputs={
            "open_": "daily.open",
            "high": "daily.high",
            "low": "daily.low",
            "close": "daily.close",
        },
        lookback=10,
        category="alpha191",
        aliases=("alpha191_011", "Alpha191_011"),
    ),
    parameterized_spec(
        name="alpha191_015",
        function=_alpha191_015,
        inputs={
            "high": "daily.high",
            "low": "daily.low",
            "close": "daily.close",
            "volume": "daily.volume",
        },
        lookback=9,
        category="alpha191",
        aliases=("alpha191_015", "Alpha191_015"),
    ),
    parameterized_spec(
        name="alpha191_016",
        function=_alpha191_016,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"},
        lookback=15,
        category="alpha191",
        aliases=("alpha191_016", "Alpha191_016"),
    ),
    parameterized_spec(
        name="alpha191_021",
        function=_alpha191_021,
        inputs={"close": "daily.close"},
        lookback=39,
        category="alpha191",
        aliases=("alpha191_021", "Alpha191_021"),
    ),
    parameterized_spec(
        name="alpha191_028",
        function=_alpha191_028,
        inputs={"close": "daily.close"},
        lookback=39,
        category="alpha191",
        aliases=("alpha191_028", "Alpha191_028"),
    ),
    parameterized_spec(
        name="alpha191_030",
        function=_alpha191_030,
        inputs={"high": "daily.high", "volume": "daily.volume"},
        lookback=5,
        category="alpha191",
        aliases=("alpha191_030", "Alpha191_030"),
    ),
    parameterized_spec(
        name="alpha191_031",
        function=_alpha191_031,
        inputs={"high": "daily.high", "volume": "daily.volume"},
        lookback=5,
        category="alpha191",
        aliases=("alpha191_031", "Alpha191_031"),
    ),
    parameterized_spec(
        name="alpha191_037",
        function=_alpha191_037,
        inputs={"high": "daily.high"},
        lookback=20,
        category="alpha191",
        aliases=("alpha191_037", "Alpha191_037"),
    ),
    parameterized_spec(
        name="alpha191_041",
        function=_alpha191_041,
        inputs={"high": "daily.high", "volume": "daily.volume"},
        lookback=10,
        category="alpha191",
        aliases=("alpha191_041", "Alpha191_041"),
    ),
    parameterized_spec(
        name="alpha191_042",
        function=_alpha191_042,
        inputs={"close": "daily.close", "volume": "daily.volume"},
        lookback=6,
        category="alpha191",
        aliases=("alpha191_042", "Alpha191_042"),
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
        name="alpha101_030",
        function=_alpha101_030,
        inputs={"close": "daily.close"},
        lookback=10,
        category="alpha101",
        aliases=("alpha101_030", "Alpha101_030"),
    ),
    parameterized_spec(
        name="alpha101_044",
        function=_alpha101_044,
        inputs={"close": "daily.close", "volume": "daily.volume"},
        lookback=28,
        category="alpha101",
        aliases=("alpha101_044", "Alpha101_044"),
    ),
    parameterized_spec(
        name="alpha101_046",
        function=_alpha101_046,
        inputs={"close": "daily.close"},
        lookback=8,
        category="alpha101",
        aliases=("alpha101_046", "Alpha101_046"),
    ),
    parameterized_spec(
        name="alpha101_083",
        function=_alpha101_083,
        inputs={"high": "daily.high", "volume": "daily.volume"},
        lookback=5,
        category="alpha101",
        aliases=("alpha101_083", "Alpha101_083"),
    ),
    parameterized_spec(
        name="alpha101_002",
        function=_alpha101_002,
        inputs={
            "open_": "daily.open",
            "close": "daily.close",
            "volume": "daily.volume",
        },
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
        inputs={
            "high": "daily.high",
            "low": "daily.low",
            "close": "daily.close",
            "volume": "daily.volume",
        },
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
        inputs={
            "open_": "daily.open",
            "close": "daily.close",
            "volume": "daily.volume",
        },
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
        inputs={
            "open_": "daily.open",
            "volume": "daily.volume",
            "close": "daily.close",
        },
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
        inputs={
            "open_": "daily.open",
            "close": "daily.close",
            "volume": "daily.volume",
        },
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
        inputs={
            "open_": "daily.open",
            "close": "daily.close",
            "volume": "daily.volume",
        },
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
            inputs={
                "close": "daily.close",
                "open_": "daily.open",
                "volume": "daily.volume",
            },
            params={
                "window": window,
                "volume_first": volume_first,
                "negative": negative,
            },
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
