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


def _cross_rank(x):
    """Cross-sectional percentile rank per date, in (0, 1]."""
    if isinstance(x, pd.DataFrame):
        return qf.cross_rank(x)
    return qf.cross_rank(x.to_frame()).iloc[:, 0]


def _cs_demean(x):
    """Cross-sectional demean proxy for IndNeutralize when industry tags are absent."""
    if isinstance(x, pd.DataFrame):
        return x.sub(x.mean(axis=1), axis=0)
    return x


def _cs_scale(x, k: float = 1.0):
    """WorldQuant scale(x): rescale each date cross-section so sum(|x|) == k."""
    if isinstance(x, pd.DataFrame):
        denom = x.abs().sum(axis=1)
        return x.mul(k).div(denom.mask(denom == 0), axis=0)
    return np.sign(x) * k


def _lt_indicator(a, b, *, negative: bool = True):
    """NaN-preserving comparison indicator: (a < b) * (-1 if negative else 1)."""
    valid = a.notna() & b.notna()
    out = (a < b).astype(float)
    if negative:
        out = -out
    return out.where(valid)


def _strict_decay_linear(x, *, window: int):
    """Causal linearly weighted average with strict warmup masking."""
    result = qf.decay_linear(x, window=window).copy()
    if window > 1:
        result.iloc[: window - 1] = np.nan
    return result


def _safe_div(num, den):
    return num / den.mask(den == 0)


def _signed_power(base, exp):
    valid = base.notna() & exp.notna()
    mag = np.power(np.abs(base).clip(lower=1e-6), np.clip(exp, -5.0, 5.0))
    return (np.sign(base) * mag).where(valid)


def _typical_vwap(high, low, close):
    return (high + low + close) / 3.0


def _strict_ts_sum(x, *, window: int):
    """Window-local rolling sum (zero accumulator drift across start dates)."""
    is_series = isinstance(x, pd.Series)
    arr = x.to_numpy(dtype=np.float64)
    if is_series:
        arr = arr[:, None]
    n_rows, n_cols = arr.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if window >= 1 and n_rows >= window:
        w = np.lib.stride_tricks.sliding_window_view(arr, window, axis=0)
        valid = np.isfinite(w).all(axis=-1)
        out[window - 1 :] = np.where(valid, np.where(valid[..., None], w, 0.0).sum(axis=-1), np.nan)
    if is_series:
        return pd.Series(out[:, 0], index=x.index, name=x.name)
    return pd.DataFrame(out, index=x.index, columns=x.columns)


def _clean_corr(x, y, *, window: int):
    """Window-local Pearson correlation (zero accumulator drift, NaN/Inf safe).

    Matches Kakushadze (2016) convention: returns NaN during warmup or when any
    observation in the window is NaN; returns 0.0 when a full finite window has
    zero variance (e.g. a stock whose cross-sectional rank is constant).
    """
    is_series = isinstance(x, pd.Series)
    xa = x.to_numpy(dtype=np.float64)
    ya = y.to_numpy(dtype=np.float64)
    if is_series:
        xa = xa[:, None]
        ya = ya[:, None]
    n_rows, n_cols = xa.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if window >= 2 and n_rows >= window:
        wx = np.lib.stride_tricks.sliding_window_view(xa, window, axis=0)
        wy = np.lib.stride_tricks.sliding_window_view(ya, window, axis=0)
        valid = np.isfinite(wx).all(axis=-1) & np.isfinite(wy).all(axis=-1)
        wx_safe = np.where(valid[..., None], wx, 0.0)
        wy_safe = np.where(valid[..., None], wy, 0.0)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            dx = wx_safe - wx_safe.mean(axis=-1, keepdims=True)
            dy = wy_safe - wy_safe.mean(axis=-1, keepdims=True)
            num = (dx * dy).sum(axis=-1)
            den = np.sqrt((dx * dx).sum(axis=-1) * (dy * dy).sum(axis=-1))
            corr = np.where(
                np.isfinite(den) & (den > 1e-12),
                np.clip(num / np.where(den > 1e-12, den, 1.0), -1.0, 1.0),
                0.0,
            )
        out[window - 1 :] = np.where(valid, corr, np.nan)
    if is_series:
        return pd.Series(out[:, 0], index=x.index, name=x.name)
    return pd.DataFrame(out, index=x.index, columns=x.columns)


def _alpha101_068(high, low, close, volume):
    adv15 = qi.ma(volume, window=15)
    left = qi.ts_rank(
        _clean_corr(_cross_rank(high), _cross_rank(adv15), window=9), window=14
    )
    blended = close * 0.518371 + low * (1.0 - 0.518371)
    right = _cross_rank(qi.ts_diff(blended, periods=1))
    return _lt_indicator(left, right, negative=True)


def _alpha101_069(high, low, close, volume):
    vwap = _typical_vwap(high, low, close)
    adv20 = qi.ma(volume, window=20)
    left = _cross_rank(qi.highest(qi.ts_diff(_cs_demean(vwap), periods=3), window=5))
    blended = close * 0.490655 + vwap * (1.0 - 0.490655)
    right = qi.ts_rank(_clean_corr(blended, adv20, window=5), window=9)
    return -np.power(left.clip(lower=0.0), right)


def _alpha101_070(high, low, close, volume):
    vwap = _typical_vwap(high, low, close)
    adv50 = qi.ma(volume, window=50)
    left = _cross_rank(qi.ts_diff(vwap, periods=1))
    right = qi.ts_rank(_clean_corr(_cs_demean(close), adv50, window=18), window=18)
    return -np.power(left.clip(lower=0.0), right)


def _alpha101_071(open_, high, low, close, volume):
    vwap = _typical_vwap(high, low, close)
    adv180 = qi.ma(volume, window=180)
    p1 = qi.ts_rank(
        _strict_decay_linear(
            _clean_corr(
                qi.ts_rank(close, window=3), qi.ts_rank(adv180, window=12), window=18
            ),
            window=4,
        ),
        window=16,
    )
    p2 = qi.ts_rank(
        _strict_decay_linear(
            _cross_rank((low + open_) - (vwap + vwap)) ** 2,
            window=16,
        ),
        window=4,
    )
    return p1.where(p1 >= p2, p2)


def _alpha101_072(high, low, close, volume):
    vwap = _typical_vwap(high, low, close)
    mid = (high + low) / 2.0
    adv40 = qi.ma(volume, window=40)
    num = _cross_rank(_strict_decay_linear(_clean_corr(mid, adv40, window=9), window=10))
    den = _cross_rank(
        _strict_decay_linear(
            _clean_corr(
                qi.ts_rank(vwap, window=4), qi.ts_rank(volume, window=19), window=7
            ),
            window=3,
        )
    )
    return _safe_div(num, den)


def _alpha101_073(open_, high, low, close):
    vwap = _typical_vwap(high, low, close)
    blended = open_ * 0.147155 + low * (1.0 - 0.147155)
    p1 = _cross_rank(_strict_decay_linear(qi.ts_diff(vwap, periods=5), window=3))
    p2 = qi.ts_rank(
        _strict_decay_linear(
            -_safe_div(qi.ts_diff(blended, periods=2), blended),
            window=3,
        ),
        window=17,
    )
    return -p1.where(p1 >= p2, p2)


def _alpha101_074(high, low, close, volume):
    vwap = _typical_vwap(high, low, close)
    adv30 = qi.ma(volume, window=30)
    left = _cross_rank(_clean_corr(close, qi.ts_sum(adv30, window=37), window=15))
    blended = high * 0.0261661 + vwap * (1.0 - 0.0261661)
    right = _cross_rank(_clean_corr(_cross_rank(blended), _cross_rank(volume), window=11))
    return _lt_indicator(left, right, negative=True)


def _alpha101_075(high, low, close, volume):
    vwap = _typical_vwap(high, low, close)
    adv50 = qi.ma(volume, window=50)
    left = _cross_rank(_clean_corr(vwap, volume, window=4))
    right = _cross_rank(_clean_corr(_cross_rank(low), _cross_rank(adv50), window=12))
    return _lt_indicator(left, right, negative=False)


def _alpha101_076(high, low, close, volume):
    vwap = _typical_vwap(high, low, close)
    adv81 = qi.ma(volume, window=81)
    p1 = _cross_rank(_strict_decay_linear(qi.ts_diff(vwap, periods=1), window=12))
    p2 = qi.ts_rank(
        _strict_decay_linear(
            qi.ts_rank(_clean_corr(_cs_demean(low), adv81, window=8), window=20),
            window=17,
        ),
        window=19,
    )
    return -p1.where(p1 >= p2, p2)


def _alpha101_077(high, low, close, volume):
    vwap = _typical_vwap(high, low, close)
    mid = (high + low) / 2.0
    adv40 = qi.ma(volume, window=40)
    p1 = _cross_rank(_strict_decay_linear((mid + high) - (vwap + high), window=20))
    p2 = _cross_rank(_strict_decay_linear(_clean_corr(mid, adv40, window=3), window=6))
    return p1.where(p1 <= p2, p2)


def _alpha101_078(high, low, close, volume):
    vwap = _typical_vwap(high, low, close)
    adv40 = qi.ma(volume, window=40)
    blended = low * 0.352233 + vwap * (1.0 - 0.352233)
    base = _cross_rank(
        _clean_corr(qi.ts_sum(blended, window=20), qi.ts_sum(adv40, window=20), window=7)
    )
    exp = _cross_rank(_clean_corr(_cross_rank(vwap), _cross_rank(volume), window=6))
    return np.power(base.clip(lower=0.0), exp)


def _alpha101_079(open_, high, low, close, volume):
    vwap = _typical_vwap(high, low, close)
    adv150 = qi.ma(volume, window=150)
    blended = close * 0.60733 + open_ * (1.0 - 0.60733)
    left = _cross_rank(qi.ts_diff(_cs_demean(blended), periods=1))
    right = _cross_rank(
        _clean_corr(qi.ts_rank(vwap, window=4), qi.ts_rank(adv150, window=9), window=15)
    )
    return _lt_indicator(left, right, negative=False)


def _alpha101_080(open_, high, volume):
    adv10 = qi.ma(volume, window=10)
    blended = open_ * 0.868128 + high * (1.0 - 0.868128)
    base = _cross_rank(np.sign(qi.ts_diff(_cs_demean(blended), periods=4)))
    exp = qi.ts_rank(_clean_corr(high, adv10, window=5), window=6)
    return -np.power(base.clip(lower=0.0), exp)


def _alpha101_081(high, low, close, volume):
    vwap = _typical_vwap(high, low, close)
    adv10 = qi.ma(volume, window=10)
    inner = _cross_rank(
        _cross_rank(_clean_corr(vwap, qi.ts_sum(adv10, window=50), window=8)) ** 4
    )
    # log(product(x, 15)) == ts_sum(log(x), 15) — avoids rolling product underflow
    left = _cross_rank(_strict_ts_sum(np.log(inner.where(inner > 0)), window=15))
    right = _cross_rank(_clean_corr(_cross_rank(vwap), _cross_rank(volume), window=5))
    return _lt_indicator(left, right, negative=True)


def _alpha101_082(open_, volume):
    p1 = _cross_rank(_strict_decay_linear(qi.ts_diff(open_, periods=1), window=15))
    p2 = qi.ts_rank(
        _strict_decay_linear(
            _clean_corr(_cs_demean(volume), open_, window=17),
            window=7,
        ),
        window=13,
    )
    return -p1.where(p1 <= p2, p2)


def _alpha101_084(high, low, close):
    vwap = _typical_vwap(high, low, close)
    base = qi.ts_rank(vwap - qi.highest(vwap, window=15), window=21)
    exp = qi.ts_diff(close, periods=5)
    return _signed_power(base, exp)


def _alpha101_085(high, low, close, volume):
    adv30 = qi.ma(volume, window=30)
    blended = high * 0.876703 + close * (1.0 - 0.876703)
    base = _cross_rank(_clean_corr(blended, adv30, window=10))
    exp = _cross_rank(
        _clean_corr(
            qi.ts_rank((high + low) / 2.0, window=4),
            qi.ts_rank(volume, window=10),
            window=7,
        )
    )
    return np.power(base.clip(lower=0.0), exp)


def _alpha101_086(open_, high, low, close, volume):
    vwap = _typical_vwap(high, low, close)
    adv20 = qi.ma(volume, window=20)
    left = qi.ts_rank(_clean_corr(close, qi.ts_sum(adv20, window=15), window=6), window=20)
    right = _cross_rank((open_ + close) - (vwap + open_))
    return _lt_indicator(left, right, negative=True)


def _alpha101_087(high, low, close, volume):
    vwap = _typical_vwap(high, low, close)
    adv81 = qi.ma(volume, window=81)
    blended = close * 0.369701 + vwap * (1.0 - 0.369701)
    p1 = _cross_rank(_strict_decay_linear(qi.ts_diff(blended, periods=2), window=3))
    p2 = qi.ts_rank(
        _strict_decay_linear(
            _clean_corr(_cs_demean(adv81), close, window=13).abs(),
            window=5,
        ),
        window=14,
    )
    return -p1.where(p1 >= p2, p2)


def _alpha101_088(open_, high, low, close, volume):
    adv60 = qi.ma(volume, window=60)
    p1 = _cross_rank(
        _strict_decay_linear(
            (_cross_rank(open_) + _cross_rank(low))
            - (_cross_rank(high) + _cross_rank(close)),
            window=8,
        )
    )
    p2 = qi.ts_rank(
        _strict_decay_linear(
            _clean_corr(
                qi.ts_rank(close, window=8), qi.ts_rank(adv60, window=21), window=8
            ),
            window=7,
        ),
        window=3,
    )
    return p1.where(p1 <= p2, p2)


def _alpha101_089(high, low, close, volume):
    vwap = _typical_vwap(high, low, close)
    adv10 = qi.ma(volume, window=10)
    left = qi.ts_rank(
        _strict_decay_linear(_clean_corr(low, adv10, window=7), window=6),
        window=4,
    )
    right = qi.ts_rank(
        _strict_decay_linear(qi.ts_diff(_cs_demean(vwap), periods=3), window=10),
        window=15,
    )
    return left - right


def _alpha101_090(low, close, volume):
    adv40 = qi.ma(volume, window=40)
    base = _cross_rank(close - qi.highest(close, window=5))
    exp = qi.ts_rank(_clean_corr(_cs_demean(adv40), low, window=5), window=3)
    return -np.power(base.clip(lower=0.0), exp)


def _alpha101_091(high, low, close, volume):
    vwap = _typical_vwap(high, low, close)
    adv30 = qi.ma(volume, window=30)
    left = qi.ts_rank(
        _strict_decay_linear(
            _strict_decay_linear(
                _clean_corr(_cs_demean(close), volume, window=10), window=16
            ),
            window=4,
        ),
        window=5,
    )
    right = _cross_rank(_strict_decay_linear(_clean_corr(vwap, adv30, window=4), window=3))
    return -(left - right)


def _alpha101_092(open_, high, low, close, volume):
    adv30 = qi.ma(volume, window=30)
    cond = _lt_indicator(close + (high + low) / 2.0, low + open_, negative=False)
    p1 = qi.ts_rank(_strict_decay_linear(cond, window=15), window=19)
    p2 = qi.ts_rank(
        _strict_decay_linear(
            _clean_corr(_cross_rank(low), _cross_rank(adv30), window=8),
            window=7,
        ),
        window=7,
    )
    return p1.where(p1 <= p2, p2)


def _alpha101_093(high, low, close, volume):
    vwap = _typical_vwap(high, low, close)
    adv81 = qi.ma(volume, window=81)
    num = qi.ts_rank(
        _strict_decay_linear(_clean_corr(_cs_demean(vwap), adv81, window=17), window=20),
        window=8,
    )
    blended = close * 0.524434 + vwap * (1.0 - 0.524434)
    den = _cross_rank(_strict_decay_linear(qi.ts_diff(blended, periods=3), window=16))
    return _safe_div(num, den)


def _alpha101_094(high, low, close, volume):
    vwap = _typical_vwap(high, low, close)
    adv60 = qi.ma(volume, window=60)
    base = _cross_rank(vwap - qi.lowest(vwap, window=12))
    exp = qi.ts_rank(
        _clean_corr(qi.ts_rank(vwap, window=20), qi.ts_rank(adv60, window=4), window=18),
        window=3,
    )
    return -np.power(base.clip(lower=0.0), exp)


def _alpha101_095(open_, high, low, volume):
    adv40 = qi.ma(volume, window=40)
    left = _cross_rank(open_ - qi.lowest(open_, window=12))
    right = qi.ts_rank(
        _cross_rank(
            _clean_corr(
                qi.ts_sum((high + low) / 2.0, window=19),
                qi.ts_sum(adv40, window=19),
                window=13,
            )
        )
        ** 5,
        window=12,
    )
    return _lt_indicator(left, right, negative=False)


def _alpha101_096(high, low, close, volume):
    vwap = _typical_vwap(high, low, close)
    adv60 = qi.ma(volume, window=60)
    p1 = qi.ts_rank(
        _strict_decay_linear(
            _clean_corr(_cross_rank(vwap), _cross_rank(volume), window=4),
            window=4,
        ),
        window=8,
    )
    p2 = qi.ts_rank(
        _strict_decay_linear(
            qi.ts_argmax(
                _clean_corr(
                    qi.ts_rank(close, window=7), qi.ts_rank(adv60, window=4), window=4
                ),
                window=13,
            ),
            window=14,
        ),
        window=13,
    )
    return -p1.where(p1 >= p2, p2)


def _alpha101_097(high, low, close, volume):
    vwap = _typical_vwap(high, low, close)
    adv60 = qi.ma(volume, window=60)
    blended = low * 0.721001 + vwap * (1.0 - 0.721001)
    left = _cross_rank(
        _strict_decay_linear(qi.ts_diff(_cs_demean(blended), periods=3), window=20)
    )
    right = qi.ts_rank(
        _strict_decay_linear(
            qi.ts_rank(
                _clean_corr(
                    qi.ts_rank(low, window=8), qi.ts_rank(adv60, window=17), window=5
                ),
                window=19,
            ),
            window=16,
        ),
        window=7,
    )
    return -(left - right)


def _alpha101_098(open_, high, low, close, volume):
    vwap = _typical_vwap(high, low, close)
    adv5 = qi.ma(volume, window=5)
    adv15 = qi.ma(volume, window=15)
    left = _cross_rank(
        _strict_decay_linear(
            _clean_corr(vwap, qi.ts_sum(adv5, window=26), window=5),
            window=7,
        )
    )
    right = _cross_rank(
        _strict_decay_linear(
            qi.ts_rank(
                qi.ts_argmin(
                    _clean_corr(_cross_rank(open_), _cross_rank(adv15), window=21),
                    window=9,
                ),
                window=7,
            ),
            window=8,
        )
    )
    return left - right


def _alpha101_099(high, low, volume):
    adv60 = qi.ma(volume, window=60)
    left = _cross_rank(
        _clean_corr(
            qi.ts_sum((high + low) / 2.0, window=20),
            qi.ts_sum(adv60, window=20),
            window=9,
        )
    )
    right = _cross_rank(_clean_corr(low, volume, window=6))
    return _lt_indicator(left, right, negative=True)


def _alpha101_100(high, low, close, volume):
    adv20 = qi.ma(volume, window=20)
    spread = _safe_div((close - low) - (high - close), high - low)
    term1 = 1.5 * _cs_scale(_cs_demean(_cross_rank(spread * volume)))
    term2 = _cs_scale(
        _cs_demean(
            _clean_corr(close, _cross_rank(adv20), window=5)
            - _cross_rank(qi.ts_argmin(close, window=30))
        )
    )
    return -((term1 - term2) * _safe_div(volume, adv20))


def _alpha101_101(open_, high, low, close):
    return (close - open_) / ((high - low) + 0.001)


def _alpha101_045(open_, close):
    return _cross_rank(qi.ts_diff(close, periods=4).abs()) * (close - open_)


def _alpha101_047(open_, close):
    return _cross_rank(1.0 / close.mask(close == 0)) * (close - open_)


def _alpha101_048(close):
    return qi.highest(_cross_rank(qi.ts_diff(close, periods=3).abs()), window=4)


def _alpha101_062(close, volume):
    price = _cross_rank((qi.ts_sum(close, window=7) / close.mask(close == 0)).abs())
    vol = _cross_rank(qi.ts_rank(volume, window=9))
    return price * (1.0 - vol)


def _alpha101_065(close):
    delta = qi.ts_diff(close, periods=7)
    inner = qi.lowest(_cross_rank(delta.abs()), window=3)
    return np.sign(delta) * qi.ts_rank(inner, window=3)


def _alpha101_066(close, volume):
    return -_cross_rank(qi.ts_rank(close, window=5)) * qi.ts_rank(
        volume / qi.ma(volume, window=20).mask(qi.ma(volume, window=20) == 0), window=5
    )


def _alpha101_067(open_, close, volume):
    return -_cross_rank(qi.ts_rank(volume, window=5)) * qi.ts_rank(
        close / open_.mask(open_ == 0), window=5
    )


def _cross_scale(series, *, target: float = 1.0):
    """Cross-sectional L1 scaling: x * target / sum(|x|) across symbols on each date."""

    total = series.abs().sum(axis=1)
    return series.mul(target).div(total.mask(total == 0), axis=0)


def _alpha101_054(close):
    delta = qi.ts_diff(close, periods=7)
    return np.sign(delta) * qi.lowest(_cross_rank(delta.abs()), window=3)


def _alpha101_056(close):
    value = (qi.ts_sum(close, window=19) - qi.ts_sum(close, window=20)) / 20.0
    return -_cross_scale(value)


def _alpha101_057(close):
    first = qi.highest(_cross_rank(qi.ts_diff(close, periods=5).abs()), window=3)
    second = _cross_rank(qi.ts_diff(close, periods=7).abs())
    return -(first + second)


def _alpha101_059(open_, close, volume):
    price_rank = _cross_rank(close / open_.mask(open_ == 0))
    return -qi.ts_rank(volume.abs(), window=20) * (1.0 - price_rank)


def _alpha101_024(high, low, close):
    return -qi.ts_rank(qi.ref(high - low, periods=15), window=20) * np.sign(
        qi.ts_diff(close, periods=13)
    )


def _alpha101_026(open_, volume, close):
    return -_cross_rank(qi.ts_diff(close, periods=3)) * _strict_corr(
        open_, volume, window=10
    )


def _alpha101_028(open_, volume):
    return -_strict_corr(_cross_rank(open_), _cross_rank(volume), window=7)


def _alpha101_031(close):
    return _cross_rank(qi.ref(close, periods=5)) * qi.ts_diff(close, periods=20)


def _alpha101_036(close):
    return qi.ts_rank(close, window=13) * qi.ts_diff(close, periods=3).abs()


def _alpha101_043(open_, close):
    highest = qi.highest(close, window=6)
    lowest = qi.lowest(close, window=6)
    ratio = (close - highest) / (highest - lowest).mask(highest == lowest)
    return np.sign(_cross_rank(ratio)) * (close - open_)


def _alpha101_025(close):
    returns = close / qi.ref(close, periods=1).mask(qi.ref(close, periods=1) == 0) - 1.0
    value = qi.ts_sum(qi.ref(returns, periods=10), window=10)
    return -_cross_rank(_cross_rank(value))


def _alpha101_027(high, low, volume):
    price = _cross_rank(qi.ref(high - low, periods=9))
    vol = _cross_rank(qi.ts_rank(volume, window=3))
    return -(price**vol)


def _alpha101_029(open_, close, volume):
    value = qi.ts_sum(close - open_, window=4) / qi.ref(volume, periods=4).mask(
        qi.ref(volume, periods=4) == 0
    )
    return _cross_rank(value)


def _alpha101_032(open_, close):
    return _cross_rank(qi.ts_rank(open_, window=10)) * _cross_rank(
        qi.ts_diff(close, periods=3).abs()
    )


def _alpha101_037(high, low, close):
    highest = qi.highest(close, window=9)
    lowest = qi.lowest(close, window=9)
    range_ratio = (close - highest) / (highest - lowest).mask(highest == lowest)
    scaled = _cross_scale(high, target=6.0)
    value = (
        1.0
        - _cross_rank(range_ratio)
        - _cross_rank(qi.ts_diff(close, periods=3))
        + np.sign(scaled)
    )
    return -value


def _alpha101_042(open_, close):
    max_oc = qi.highest(open_ - close, window=3)
    rank = _cross_rank(max_oc)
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
    return _cross_rank(inner)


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
    return -qi.highest(_cross_rank(qi.ts_diff(close, periods=4).abs()), window=4)


def _alpha101_018(high, low, close):
    value = qi.highest((high * low).pow(0.5) - close, window=16)
    return -_cross_rank(value)


def _alpha101_020(open_, close):
    return -_cross_rank(open_ - qi.ref(close, periods=4))


def _alpha101_022(high, close):
    return -_cross_rank(high - qi.ma(close, window=2)) * _cross_rank(
        high - close
    )


def _alpha101_023(close):
    returns = close / qi.ref(close, periods=1).mask(qi.ref(close, periods=1) == 0) - 1.0
    return _cross_rank(-returns) ** 3 - _cross_rank(close)


def _alpha101_013(close, volume):
    covariance = _strict_cov(_cross_rank(close), _cross_rank(volume), window=6)
    return -_cross_rank(covariance)


def _alpha101_014(high, volume):
    return -_strict_corr(_cross_rank(high), _cross_rank(volume), window=18)


def _alpha101_015(close):
    return -qi.ts_rank(_cross_rank(qi.ma(close, window=50)), window=47)


def _alpha101_019(close):
    left = _cross_rank(qi.ts_diff(close, periods=7))
    right = _cross_rank(qi.ts_rank(qi.ref(close, periods=37), window=5))
    return -(left**right)


def _alpha101_033(open_, close):
    first = _cross_scale(_cross_scale(close, target=2.0), target=1.0)
    second = _cross_scale(_cross_scale(open_, target=2.0), target=1.0)
    value = (
        1.5 * first
        + _cross_rank(qi.ts_diff(close, periods=16).abs())
        + 0.5 * second
        - 3.0 * qi.lowest(close, window=4)
    )
    return -value


def _alpha101_035(open_, close):
    ratio = qi.ts_diff(close, periods=12).abs() / open_.mask(open_ == 0)
    return _cross_rank(qi.ts_rank(ratio, window=20)) * np.sign(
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
    return -_cross_rank(np.sign(qi.ts_diff(open_ * 0.85 + high * 0.15, periods=4)))


def _alpha191_008(high, low, close):
    vw = (high + low + close) / 3.0
    return -_cross_rank(qi.ts_diff((high + low) / 2.0 * 0.2 + vw * 0.8, periods=4))


def _alpha191_010(close):
    returns = close / qi.ref(close, periods=1).mask(qi.ref(close, periods=1) == 0) - 1.0
    # The positive branch uses the raw close (not the return), matching the
    # legacy expression ``(RET < 0) ? Std(RET,20) : Close``.
    # ``Series.where(ret < 0, close)`` treats the first NaN return as the
    # false branch (close), matching the legacy ternary helper.
    x = qi.ts_std(returns, window=20).where(returns < 0, close)
    x = x**2
    return _cross_rank(qi.highest(x, window=5))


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
    return -_cross_rank(qi.highest(qi.ts_diff(vw, periods=3), window=5))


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
        -_cross_rank(sign_sum)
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
    return -_strict_corr(high, _cross_rank(volume), window=5)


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
    return _cross_rank(vw - close) / _cross_rank(vw + close)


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
        _cross_rank(high), _cross_rank(qi.ma(volume, window=15)), window=9
    )
    corr.iloc[:22] = np.nan
    return -_cross_rank(corr)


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
    return _cross_rank(-((1.0 - open_ / close.mask(close == 0)) ** 2))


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
        _cross_rank(qi.highest(diff, window=3))
        + _cross_rank(qi.lowest(diff, window=3))
    ) * _cross_rank(qi.ts_diff(volume, periods=3))


def _alpha191_009(high, low, volume):
    midpoint_delta = (high + low) / 2.0 - qi.ref((high + low) / 2.0, periods=1)
    value = midpoint_delta * (high - low) / volume.mask(volume == 0)
    return qi.ema(value, span=6)


def _alpha191_011(open_, close, high, low):
    vwap = (high + low + close) / 3.0
    return _cross_rank(open_ - qi.ma(vwap, window=10)) * (
        -_cross_rank((close - vwap).abs())
    )


def _alpha191_015(high, low, close, volume):
    vwap = (high + low + close) / 3.0
    corr = _strict_corr(
        qi.ts_rank(volume, window=5), qi.ts_rank(vwap, window=5), window=5
    )
    return -qi.highest(_cross_rank(corr), window=5)


def _alpha191_016(high, low, close):
    vwap = (high + low + close) / 3.0
    base = _cross_rank(vwap - qi.highest(vwap, window=15))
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
    corr = _strict_corr(_cross_rank(high), _cross_rank(volume), window=3)
    return -qi.ts_sum(_cross_rank(corr), window=3)


def _alpha191_031(high, volume):
    return _alpha191_030(high, volume)


def _alpha191_037(high):
    return (-qi.ts_diff(high, periods=2)).where(qi.ma(high, window=20) < high, 0.0)


def _alpha191_041(high, volume):
    return -_cross_rank(qi.ts_std(high, window=10)) * _strict_corr(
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
    result = _cross_rank(qi.ts_argmax(x, window=5)) - 0.5
    result.iloc[:4] = np.nan
    return result


def _alpha101_021(close):
    ret = _simple_returns(close)
    std_ret = qi.ts_std(ret, window=20).copy()
    std_ret.iloc[:19] = np.nan
    x = std_ret.where(ret < 0, close) ** 2
    result = -(1.0 - _cross_rank(qi.ts_argmax(x, window=20)))
    result.iloc[:19] = np.nan
    return result


def _alpha101_044(close, volume):
    corr = _strict_corr(
        qi.ts_rank(volume, window=10), qi.ts_rank(close, window=10), window=10
    )
    decayed = qf.decay_linear(corr, window=10)
    result = -_cross_rank(qi.ts_rank(decayed, window=10))
    result.iloc[:18] = np.nan
    return result


def _alpha101_030(close):
    return (
        -qi.ts_rank(_cross_rank(close), window=10)
        * qi.ts_diff(close, periods=5)
        * _cross_rank(
            close / qi.ref(close, periods=5).mask(qi.ref(close, periods=5) == 0) - 1.0
        )
    )


def _alpha101_046(close):
    delta = qi.ts_diff(close, periods=4)
    return qi.highest(_cross_rank(delta.abs()), window=5) * np.sign(delta)


def _alpha101_083(high, volume):
    return -_cross_rank(
        _strict_cov(_cross_rank(high), _cross_rank(volume), window=5)
    )


def _alpha101_002(open_, close, volume):
    log_volume = np.log(volume.mask(volume <= 0))
    x = _cross_rank(qi.ts_diff(log_volume, periods=2))
    y = _cross_rank((close - open_) / open_.mask(open_ == 0))
    result = -_strict_corr(x, y, window=6)
    # Delta(volume, 2) contributes two leading NaNs before correlation.
    result.iloc[:7] = np.nan
    return result


def _alpha101_003(open_, volume):
    return -_strict_corr(_cross_rank(open_), _cross_rank(volume), window=10)


def _alpha101_004(low):
    return -qi.ts_rank(_cross_rank(low), window=9)


def _alpha101_007(open_, close):
    return (
        2.21 * _cross_rank(close)
        - 0.51 * _cross_rank(qi.ts_rank(close, window=9))
        - 1.6 * _cross_rank(qi.ts_diff(close, periods=6))
        - 1.2 * _cross_rank(qi.ts_rank(open_, window=9))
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
        lookback=23,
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
        lookback=13,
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
        lookback=24,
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
        lookback=37,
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
        lookback=31,
        category="alpha101",
        aliases=("alpha035", "Alpha035"),
    ),
    parameterized_spec(
        name="alpha101_049",
        function=_alpha101_049,
        inputs={"volume": "daily.volume"},
        lookback=38,
        category="alpha101",
        aliases=("alpha049", "Alpha049"),
    ),
    parameterized_spec(
        name="alpha101_005",
        function=_alpha101_005,
        inputs={"close": "daily.close"},
        lookback=8,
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
        lookback=13,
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
        lookback=13,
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
        lookback=34,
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
        lookback=11,
        category="alpha101",
        aliases=("alpha065", "Alpha065"),
    ),
    parameterized_spec(
        name="alpha101_066",
        function=_alpha101_066,
        inputs={"close": "daily.close", "volume": "daily.volume"},
        lookback=23,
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
        lookback=21,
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
        lookback=23,
        category="alpha101",
        aliases=("alpha055", "Alpha055"),
    ),
    parameterized_spec(
        name="alpha101_058",
        function=_alpha101_058,
        inputs={"close": "daily.close"},
        lookback=11,
        category="alpha101",
        aliases=("alpha058", "Alpha058"),
    ),
    parameterized_spec(
        name="alpha101_060",
        function=_alpha101_060,
        inputs={"close": "daily.close", "volume": "daily.volume"},
        lookback=13,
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
        lookback=16,
        category="alpha101",
        aliases=("alpha064", "Alpha064"),
    ),
    parameterized_spec(
        name="alpha101_063",
        function=_alpha101_063,
        inputs={"close": "daily.close"},
        lookback=19,
        category="alpha101",
        aliases=("alpha063", "Alpha063"),
    ),
    parameterized_spec(
        name="alpha101_068",
        function=_alpha101_068,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close", "volume": "daily.volume"},
        lookback=38,
        category="alpha101",
        aliases=("alpha068", "Alpha068"),
    ),
    parameterized_spec(
        name="alpha101_069",
        function=_alpha101_069,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close", "volume": "daily.volume"},
        lookback=34,
        category="alpha101",
        aliases=("alpha069", "Alpha069"),
    ),
    parameterized_spec(
        name="alpha101_070",
        function=_alpha101_070,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close", "volume": "daily.volume"},
        lookback=86,
        category="alpha101",
        aliases=("alpha070", "Alpha070"),
    ),
    parameterized_spec(
        name="alpha101_071",
        function=_alpha101_071,
        inputs={"open_": "daily.open", "high": "daily.high", "low": "daily.low", "close": "daily.close", "volume": "daily.volume"},
        lookback=230,
        category="alpha101",
        aliases=("alpha071", "Alpha071"),
    ),
    parameterized_spec(
        name="alpha101_072",
        function=_alpha101_072,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close", "volume": "daily.volume"},
        lookback=59,
        category="alpha101",
        aliases=("alpha072", "Alpha072"),
    ),
    parameterized_spec(
        name="alpha101_073",
        function=_alpha101_073,
        inputs={"open_": "daily.open", "high": "daily.high", "low": "daily.low", "close": "daily.close"},
        lookback=22,
        category="alpha101",
        aliases=("alpha073", "Alpha073"),
    ),
    parameterized_spec(
        name="alpha101_074",
        function=_alpha101_074,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close", "volume": "daily.volume"},
        lookback=82,
        category="alpha101",
        aliases=("alpha074", "Alpha074"),
    ),
    parameterized_spec(
        name="alpha101_075",
        function=_alpha101_075,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close", "volume": "daily.volume"},
        lookback=62,
        category="alpha101",
        aliases=("alpha075", "Alpha075"),
    ),
    parameterized_spec(
        name="alpha101_076",
        function=_alpha101_076,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close", "volume": "daily.volume"},
        lookback=145,
        category="alpha101",
        aliases=("alpha076", "Alpha076"),
    ),
    parameterized_spec(
        name="alpha101_077",
        function=_alpha101_077,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close", "volume": "daily.volume"},
        lookback=49,
        category="alpha101",
        aliases=("alpha077", "Alpha077"),
    ),
    parameterized_spec(
        name="alpha101_078",
        function=_alpha101_078,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close", "volume": "daily.volume"},
        lookback=67,
        category="alpha101",
        aliases=("alpha078", "Alpha078"),
    ),
    parameterized_spec(
        name="alpha101_079",
        function=_alpha101_079,
        inputs={"open_": "daily.open", "high": "daily.high", "low": "daily.low", "close": "daily.close", "volume": "daily.volume"},
        lookback=174,
        category="alpha101",
        aliases=("alpha079", "Alpha079"),
    ),
    parameterized_spec(
        name="alpha101_080",
        function=_alpha101_080,
        inputs={"open_": "daily.open", "high": "daily.high", "volume": "daily.volume"},
        lookback=21,
        category="alpha101",
        aliases=("alpha080", "Alpha080"),
    ),
    parameterized_spec(
        name="alpha101_081",
        function=_alpha101_081,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close", "volume": "daily.volume"},
        lookback=83,
        category="alpha101",
        aliases=("alpha081", "Alpha081"),
    ),
    parameterized_spec(
        name="alpha101_082",
        function=_alpha101_082,
        inputs={"open_": "daily.open", "volume": "daily.volume"},
        lookback=37,
        category="alpha101",
        aliases=("alpha082", "Alpha082"),
    ),
    parameterized_spec(
        name="alpha101_084",
        function=_alpha101_084,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"},
        lookback=36,
        category="alpha101",
        aliases=("alpha084", "Alpha084"),
    ),
    parameterized_spec(
        name="alpha101_085",
        function=_alpha101_085,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close", "volume": "daily.volume"},
        lookback=40,
        category="alpha101",
        aliases=("alpha085", "Alpha085"),
    ),
    parameterized_spec(
        name="alpha101_086",
        function=_alpha101_086,
        inputs={"open_": "daily.open", "high": "daily.high", "low": "daily.low", "close": "daily.close", "volume": "daily.volume"},
        lookback=61,
        category="alpha101",
        aliases=("alpha086", "Alpha086"),
    ),
    parameterized_spec(
        name="alpha101_087",
        function=_alpha101_087,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close", "volume": "daily.volume"},
        lookback=113,
        category="alpha101",
        aliases=("alpha087", "Alpha087"),
    ),
    parameterized_spec(
        name="alpha101_088",
        function=_alpha101_088,
        inputs={"open_": "daily.open", "high": "daily.high", "low": "daily.low", "close": "daily.close", "volume": "daily.volume"},
        lookback=99,
        category="alpha101",
        aliases=("alpha088", "Alpha088"),
    ),
    parameterized_spec(
        name="alpha101_089",
        function=_alpha101_089,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close", "volume": "daily.volume"},
        lookback=28,
        category="alpha101",
        aliases=("alpha089", "Alpha089"),
    ),
    parameterized_spec(
        name="alpha101_090",
        function=_alpha101_090,
        inputs={"low": "daily.low", "close": "daily.close", "volume": "daily.volume"},
        lookback=48,
        category="alpha101",
        aliases=("alpha090", "Alpha090"),
    ),
    parameterized_spec(
        name="alpha101_091",
        function=_alpha101_091,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close", "volume": "daily.volume"},
        lookback=37,
        category="alpha101",
        aliases=("alpha091", "Alpha091"),
    ),
    parameterized_spec(
        name="alpha101_092",
        function=_alpha101_092,
        inputs={"open_": "daily.open", "high": "daily.high", "low": "daily.low", "close": "daily.close", "volume": "daily.volume"},
        lookback=52,
        category="alpha101",
        aliases=("alpha092", "Alpha092"),
    ),
    parameterized_spec(
        name="alpha101_093",
        function=_alpha101_093,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close", "volume": "daily.volume"},
        lookback=126,
        category="alpha101",
        aliases=("alpha093", "Alpha093"),
    ),
    parameterized_spec(
        name="alpha101_094",
        function=_alpha101_094,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close", "volume": "daily.volume"},
        lookback=85,
        category="alpha101",
        aliases=("alpha094", "Alpha094"),
    ),
    parameterized_spec(
        name="alpha101_095",
        function=_alpha101_095,
        inputs={"open_": "daily.open", "high": "daily.high", "low": "daily.low", "volume": "daily.volume"},
        lookback=84,
        category="alpha101",
        aliases=("alpha095", "Alpha095"),
    ),
    parameterized_spec(
        name="alpha101_096",
        function=_alpha101_096,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close", "volume": "daily.volume"},
        lookback=108,
        category="alpha101",
        aliases=("alpha096", "Alpha096"),
    ),
    parameterized_spec(
        name="alpha101_097",
        function=_alpha101_097,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close", "volume": "daily.volume"},
        lookback=124,
        category="alpha101",
        aliases=("alpha097", "Alpha097"),
    ),
    parameterized_spec(
        name="alpha101_098",
        function=_alpha101_098,
        inputs={"open_": "daily.open", "high": "daily.high", "low": "daily.low", "close": "daily.close", "volume": "daily.volume"},
        lookback=60,
        category="alpha101",
        aliases=("alpha098", "Alpha098"),
    ),
    parameterized_spec(
        name="alpha101_099",
        function=_alpha101_099,
        inputs={"high": "daily.high", "low": "daily.low", "volume": "daily.volume"},
        lookback=89,
        category="alpha101",
        aliases=("alpha099", "Alpha099"),
    ),
    parameterized_spec(
        name="alpha101_100",
        function=_alpha101_100,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close", "volume": "daily.volume"},
        lookback=30,
        category="alpha101",
        aliases=("alpha100", "Alpha100"),
    ),
    parameterized_spec(
        name="alpha101_101",
        function=_alpha101_101,
        inputs={"open_": "daily.open", "high": "daily.high", "low": "daily.low", "close": "daily.close"},
        lookback=1,
        category="alpha101",
        aliases=("alpha101", "Alpha101"),
    ),
)
