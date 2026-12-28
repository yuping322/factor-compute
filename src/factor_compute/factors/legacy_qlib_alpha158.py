"""Alpha158 factor family (batch 3 of the provider-stub reduction).

``analysis_v2``'s ``qlib_alpha158_*`` names are not a custom
reimplementation: ``analysis_v2/factors/qlib_factors.py``'s
``QlibAlphaFactor`` calls real Microsoft qlib
(``qlib.contrib.data.handler.Alpha158``) through a binary-dataset
round-trip (``analysis_v2/indicators/qlib.py``), using qlib's *default*
feature config (``{"kbar": {}, "price": {"windows": [0], "feature": [...]},
"rolling": {}}``, i.e. every default operator over windows
``[5, 10, 20, 30, 60]``). The formulas below are transcribed directly from
``qlib.contrib.data.loader.Alpha158DL.get_feature_config`` (qlib==0.9.7),
which is itself the specification, not something reverse-engineered.

Every qlib rolling operator shares one base class whose ``_load_internal``
uses ``series.rolling(N, min_periods=1)`` (loose warm-up); the
``qi.qlib_*`` primitives in quant-core mirror that exactly and are
distinct from this package's other (strict-warm-up) rolling functions.

``analysis_v2``'s own registration only requests a hand-picked subset of
qlib's full feature set (``_get_common_qlib_factors`` in
``qlib_factors.py``) -- including six names (``RSI*``, ``MOM*``, ``VOL*``,
``SKEW*``, ``KURT*``, ``VMEAN*``) that qlib's Alpha158 handler has **never
produced** (they are not in ``get_feature_config``'s operator list at all,
so ``QlibAlphaFactor.compute`` silently returns an empty Series for them,
always, in the reference system). Those six families are left as provider
stubs rather than invented from the name alone -- there is no legacy
formula to port for them, so it is a "unresolved" migration item rather
than a computable one, and stays that way to keep the manifest that record
faithfully.

Field mapping: qlib's ``$close``/``$high``/``$low``/``$volume`` are this
project's ``daily.close``/``daily.high``/``daily.low``/``daily.volume``
panels (qlib's binary dataset is built directly from analysis_v2's own
OHLCV cache, so these are the same series, not a separate provider).
"""

from __future__ import annotations

import numpy as np
import quant_core.indicators as qi

from ..authoring.families import parameterized_spec
from ..model import FactorSpec

_WINDOWS = (5, 10, 20, 30, 60)
_C = {"close": "daily.close"}
_H = {"high": "daily.high"}
_L = {"low": "daily.low"}
_HL = {"high": "daily.high", "low": "daily.low"}
_V = {"volume": "daily.volume"}


# ---------------------------------------------------------------------------
# Price-trend / distribution features (close-only)
# ---------------------------------------------------------------------------


def _nz(panel):
    return panel.mask(panel == 0)


def _roc(close, *, window: int):
    return qi.ref(close, periods=window) / _nz(close)


def _ma(close, *, window: int):
    return qi.qlib_mean(close, window=window) / _nz(close)


def _std(close, *, window: int):
    return qi.qlib_std(close, window=window) / _nz(close)


def _beta(close, *, window: int):
    return qi.qlib_ols_slope(close, window=window) / _nz(close)


def _resi(close, *, window: int):
    return qi.qlib_ols_resi(close, window=window) / _nz(close)


def _qtlu(close, *, window: int):
    return qi.qlib_quantile(close, window=window, q=0.8) / _nz(close)


def _qtld(close, *, window: int):
    return qi.qlib_quantile(close, window=window, q=0.2) / _nz(close)


def _rank(close, *, window: int):
    return qi.qlib_rank_pct(close, window=window)


# ---------------------------------------------------------------------------
# High/low extremes and Aroon-style timing
# ---------------------------------------------------------------------------


def _max(high, *, window: int):
    return qi.qlib_max(high, window=window)


def _max_over_close(high, close, *, window: int):
    return qi.qlib_max(high, window=window) / _nz(close)


def _min_over_close(low, close, *, window: int):
    return qi.qlib_min(low, window=window) / _nz(close)


def _imax(high, *, window: int):
    return qi.qlib_idxmax(high, window=window) / window


def _imin(low, *, window: int):
    return qi.qlib_idxmin(low, window=window) / window


def _imxd(high, low, *, window: int):
    return (qi.qlib_idxmax(high, window=window) - qi.qlib_idxmin(low, window=window)) / window


# ---------------------------------------------------------------------------
# Correlation-with-volume features
# ---------------------------------------------------------------------------


def _corr(close, volume, *, window: int):
    vol_p1 = volume + 1
    return qi.qlib_corr(close, np.log(vol_p1.where(vol_p1 > 0)), window=window)


def _cord(close, volume, *, window: int):
    close_ratio = close / _nz(qi.ref(close, periods=1))
    vr_raw = volume / _nz(qi.ref(volume, periods=1)) + 1
    volume_ratio = np.log(vr_raw.where(vr_raw > 0))
    return qi.qlib_corr(close_ratio, volume_ratio, window=window)


# ---------------------------------------------------------------------------
# Up/down day counts (close only)
# ---------------------------------------------------------------------------


def _up_day(close):
    return (close > qi.ref(close, periods=1)).astype(float)


def _down_day(close):
    return (close < qi.ref(close, periods=1)).astype(float)


def _cntp(close, *, window: int):
    return qi.qlib_mean(_up_day(close), window=window).where(close.notna())


def _cntn(close, *, window: int):
    return qi.qlib_mean(_down_day(close), window=window).where(close.notna())


def _cntd(close, *, window: int):
    return _cntp(close, window=window) - _cntn(close, window=window)


# ---------------------------------------------------------------------------
# Gain/loss sum ratios (RSI-style, close and volume variants)
# ---------------------------------------------------------------------------


def _sump(close, *, window: int):
    delta = close - qi.ref(close, periods=1)
    gains = delta.clip(lower=0.0)
    total = qi.qlib_sum(delta.abs(), window=window)
    return qi.qlib_sum(gains, window=window) / (total + 1e-12)


def _sumn(close, *, window: int):
    delta = close - qi.ref(close, periods=1)
    losses = (-delta).clip(lower=0.0)
    total = qi.qlib_sum(delta.abs(), window=window)
    return qi.qlib_sum(losses, window=window) / (total + 1e-12)


def _sumd(close, *, window: int):
    delta = close - qi.ref(close, periods=1)
    gains = delta.clip(lower=0.0)
    losses = (-delta).clip(lower=0.0)
    total = qi.qlib_sum(delta.abs(), window=window)
    return (qi.qlib_sum(gains, window=window) - qi.qlib_sum(losses, window=window)) / (total + 1e-12)


def _vsump(volume, *, window: int):
    delta = volume - qi.ref(volume, periods=1)
    gains = delta.clip(lower=0.0)
    total = qi.qlib_sum(delta.abs(), window=window)
    return qi.qlib_sum(gains, window=window) / (total + 1e-12)


def _vsumn(volume, *, window: int):
    delta = volume - qi.ref(volume, periods=1)
    losses = (-delta).clip(lower=0.0)
    total = qi.qlib_sum(delta.abs(), window=window)
    return qi.qlib_sum(losses, window=window) / (total + 1e-12)


def _vsumd(volume, *, window: int):
    delta = volume - qi.ref(volume, periods=1)
    gains = delta.clip(lower=0.0)
    losses = (-delta).clip(lower=0.0)
    total = qi.qlib_sum(delta.abs(), window=window)
    return (qi.qlib_sum(gains, window=window) - qi.qlib_sum(losses, window=window)) / (total + 1e-12)


# ---------------------------------------------------------------------------
# Volume-based features
# ---------------------------------------------------------------------------


def _vma(volume, *, window: int):
    return qi.qlib_mean(volume, window=window) / (volume + 1e-12)


def _vstd(volume, *, window: int):
    return qi.qlib_std(volume, window=window) / (volume + 1e-12)


def _wvma(close, volume, *, window: int):
    x = (close / qi.ref(close, periods=1) - 1).abs() * volume
    return qi.qlib_std(x, window=window) / (qi.qlib_mean(x, window=window) + 1e-12)


def _spec(name: str, function, inputs: dict, window: int, *, lookback_scale: int = 1) -> FactorSpec:
    return parameterized_spec(
        name=f"qlib_alpha158_{name}{window}",
        function=function,
        inputs=inputs,
        params={"window": window},
        lookback=window * lookback_scale,
        category="qlib_alpha158",
    )


QLIB_ALPHA158_FACTORS: tuple[FactorSpec, ...] = tuple(
    spec
    for window in _WINDOWS
    for spec in (
        _spec("ROC", _roc, _C, window) if window in (10, 20, 30) else None,
        _spec("MA", _ma, _C, window),
        _spec("STD", _std, _C, window) if window in (5, 10, 20) else None,
        _spec("BETA", _beta, _C, window) if window in (10, 20, 30, 60) else None,
        _spec("RESI", _resi, _C, window) if window in (10, 20) else None,
        _spec("MAX", _max_over_close, {**_H, **_C}, window) if window in (5, 10, 20) else None,
        _spec("MIN", _min_over_close, {**_L, **_C}, window) if window in (5, 10, 20) else None,
        _spec("QTLU", _qtlu, _C, window) if window in (10, 20) else None,
        _spec("QTLD", _qtld, _C, window) if window in (10, 20) else None,
        _spec("RANK", _rank, _C, window) if window in (10, 20) else None,
        _spec("IMAX", _imax, _H, window) if window in (5, 10, 20) else None,
        _spec("IMIN", _imin, _L, window) if window in (5, 10, 20) else None,
        _spec("IMXD", _imxd, _HL, window) if window in (5, 10, 20) else None,
        _spec("CORR", _corr, {**_C, **_V}, window) if window in (5, 10, 20) else None,
        _spec("CORD", _cord, {**_C, **_V}, window) if window in (5, 10, 20) else None,
        _spec("CNTP", _cntp, _C, window) if window in (10, 20) else None,
        _spec("CNTN", _cntn, _C, window) if window in (10, 20) else None,
        _spec("CNTD", _cntd, _C, window) if window in (10, 20) else None,
        _spec("SUMP", _sump, _C, window) if window in (5, 10, 20) else None,
        _spec("SUMN", _sumn, _C, window) if window in (5, 10, 20) else None,
        _spec("SUMD", _sumd, _C, window) if window in (5, 10, 20) else None,
        _spec("VMA", _vma, _V, window) if window in (5, 10, 20) else None,
        _spec("VSTD", _vstd, _V, window) if window in (5, 10, 20) else None,
        _spec("WVMA", _wvma, {**_C, **_V}, window) if window in (5, 10, 20) else None,
        _spec("VSUMP", _vsump, _V, window) if window in (5, 10, 20) else None,
        _spec("VSUMN", _vsumn, _V, window) if window in (5, 10, 20) else None,
        _spec("VSUMD", _vsumd, _V, window) if window in (5, 10, 20) else None,
    )
    if spec is not None
)

__all__ = ["QLIB_ALPHA158_FACTORS"]
