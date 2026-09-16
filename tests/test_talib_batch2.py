"""Batch-2 talib_* migration: regression fixtures pinned to the real TA-Lib
C library (talib==0.8.0), captured on a deterministic synthetic OHLCV array
(not random -- reproducible without storing a large table). This does not
import ``analysis_v2`` (per the repository's compatibility policy) or
``talib`` (not a runtime dependency); it locks in the exact values that were
captured directly from real TA-Lib during migration, the same way
``tests/unit/indicators/test_wilder.py`` does in quant-core for the shared
Wilder-smoothing primitives this batch depends on.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from factor_compute import get_factors

_N = 45
_T = np.arange(_N)
_CLOSE = 100 + 10 * np.sin(_T / 4.0) + 0.3 * _T
_HIGH = _CLOSE + 1.0 + 0.2 * np.abs(np.sin(_T / 3.0))
_LOW = _CLOSE - 1.0 - 0.2 * np.abs(np.cos(_T / 5.0))
_VOLUME = 1000 + 50 * _T + 200 * np.abs(np.sin(_T / 2.0))
_INDEX = pd.date_range("2024-01-01", periods=_N, freq="B")


def _panel(values: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({"AAA": values}, index=_INDEX)


_PANELS = {
    "daily.close": _panel(_CLOSE),
    "daily.high": _panel(_HIGH),
    "daily.low": _panel(_LOW),
    "daily.volume": _panel(_VOLUME),
}

# talib.ADX(high, low, close, timeperiod=14)[27:31]
_TALIB_ADX_14_TAIL = [19.176958617410623, 21.59581738883247, 24.10572898939201, 26.62295698921186]
# talib.DX(...)[14:18]
_TALIB_DX_14_HEAD = [2.1879905045084236, 6.593837003980085, 13.111686183229784, 17.407272697870482]
# talib.PLUS_DI(...)[14:18]
_TALIB_PLUS_DI_14_HEAD = [29.4052196397736, 27.035630471738315, 25.10506867087224, 23.58345787097607]
# talib.MINUS_DI(...)[14:18]
_TALIB_MINUS_DI_14_HEAD = [28.14600432421319, 30.85269210691277, 32.68191686970051, 33.52437387480528]
# talib.ADXR(...)[40:44]
_TALIB_ADXR_14_TAIL = [23.718672212146732, 24.580955124948453, 25.666155836396324, 26.848052462971232]
# talib.AROON(...) -> (down, up); up[14:18]
_TALIB_AROON_UP_14_HEAD = [50.0, 42.85714285714286, 35.714285714285715, 28.571428571428573]
# down[14:18]
_TALIB_AROON_DOWN_14_HEAD = [0.0, 100.0, 100.0, 100.0]
# talib.BBANDS(close, 20, 2.0, 2.0) -> (upper, mid, lower); upper[19:23]
_TALIB_BBANDS_UPPER_20_HEAD = [115.92934786249889, 116.13456650093421, 116.21705806364442, 116.06516178464565]
_TALIB_BBANDS_LOWER_20_HEAD = [93.10052625981534, 92.53638334671687, 91.94755333132555, 91.51448374614972]
# talib.BETA(high, low, timeperiod=5)[5:9]
_TALIB_BETA_5_HEAD = [0.9679907860307638, 0.9734044066870272, 0.9782505058427893, 0.9870924405078247]
# talib.CORREL(high, low, timeperiod=5)[4:8]
_TALIB_CORREL_5_HEAD = [0.9999922503771014, 0.9999810361849472, 0.9999425628604225, 0.9997281111001346]
# talib.CMO(close, timeperiod=14)[14:18]
_TALIB_CMO_14_HEAD = [2.985083317787794, -5.397199129945427, -11.695642257343481, -15.897952135343074]
# talib.TRIX(close, timeperiod=5)[13:17]
_TALIB_TRIX_5_HEAD = [-0.31873646425106816, -0.5741730898870978, -0.8150815412190093, -1.0170664746349978]
# talib.T3(close, timeperiod=5, vfactor=0.7)[24:28]
_TALIB_T3_5_HEAD = [98.35014855520133, 100.37484331300149, 102.82312358226682, 105.55716973705873]
# talib.STOCH(..., 14, 3, 0, 3, 0)[0] (the %K line)[17:21]
_TALIB_STOCH_K_HEAD = [7.1160896770451165, 6.648527528721352, 6.559859362250901, 7.880351503779643]
# talib.MACDEXT(close, 12, 0, 26, 0, 9, 0)[0] (the macd line)[33:37]
_TALIB_MACDEXT_MACD_HEAD = [5.513717121122625, 6.809692671233734, 7.81284234207331, 8.460795145784985]
# talib.ADOSC(high, low, close, volume, 3, 10)[9:13]
_TALIB_ADOSC_HEAD = [-88.0937236684365, -68.2638017255162, -49.713619056047335, -38.495149266154066]


def _values(name: str, *, start: int, count: int) -> np.ndarray:
    result = get_factors([name], panels=_PANELS)
    series = result[name].xs("AAA", level="symbol")
    return series.to_numpy()[start : start + count]


@pytest.mark.parametrize(
    "name,start,expected",
    [
        ("talib_ADX_14", 27, _TALIB_ADX_14_TAIL),
        ("talib_DX_14", 14, _TALIB_DX_14_HEAD),
        ("talib_PLUS_DI_14", 14, _TALIB_PLUS_DI_14_HEAD),
        ("talib_MINUS_DI_14", 14, _TALIB_MINUS_DI_14_HEAD),
        ("talib_ADXR_14", 40, _TALIB_ADXR_14_TAIL),
        ("talib_aroon_14_up", 14, _TALIB_AROON_UP_14_HEAD),
        ("talib_aroon_14_down", 14, _TALIB_AROON_DOWN_14_HEAD),
        ("talib_bbands_20_upper", 19, _TALIB_BBANDS_UPPER_20_HEAD),
        ("talib_bbands_20_lower", 19, _TALIB_BBANDS_LOWER_20_HEAD),
        ("talib_BETA_5", 5, _TALIB_BETA_5_HEAD),
        ("talib_CORREL_5", 4, _TALIB_CORREL_5_HEAD),
        ("talib_CMO_14", 14, _TALIB_CMO_14_HEAD),
        ("talib_TRIX_5", 13, _TALIB_TRIX_5_HEAD),
        ("talib_T3_5", 24, _TALIB_T3_5_HEAD),
        ("talib_stoch_k", 17, _TALIB_STOCH_K_HEAD),
        ("talib_macdext_macd", 33, _TALIB_MACDEXT_MACD_HEAD),
        ("talib_ADOSC", 9, _TALIB_ADOSC_HEAD),
    ],
)
def test_talib_factor_matches_pinned_real_talib_values(name, start, expected) -> None:
    actual = _values(name, start=start, count=len(expected))
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-8)
