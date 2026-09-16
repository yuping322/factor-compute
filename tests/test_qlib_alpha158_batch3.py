"""Batch-3 qlib_alpha158_* migration: regression fixtures pinned to real
Microsoft qlib (qlib==0.9.7), captured on a deterministic synthetic OHLCV
array (not random -- reproducible without storing a large table). Does not
import ``analysis_v2`` or ``qlib`` (neither is a runtime dependency); it
locks in the exact values captured during migration from qlib's own
rolling operators (``qlib.data.ops``) and the ``Alpha158DL.get_feature_
config`` string expressions they implement, the same way
``tests/test_talib_batch2.py`` does for TA-Lib.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from factor_compute import get_factors

_N = 40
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

# Each value is the LAST 4 points of qlib_alpha158_<NAME>, computed via
# real qlib's rolling operators (qlib.data.ops.rolling_slope/rolling_resi
# for BETA/RESI, plain pandas .rolling(d, min_periods=1) -- the exact
# translation of qlib.data.ops.Rolling._load_internal -- for the rest).
_EXPECTED_TAIL = {
    "qlib_alpha158_BETA10": [0.0022194048744618123, -0.002414856091258093, -0.006908737706449563, -0.010969203044434732],
    "qlib_alpha158_RESI10": [-0.028598489808156168, -0.026752736820287944, -0.023165566928762017, -0.017956357763164368],
    "qlib_alpha158_MA10": [1.0186111678730785, 1.0376195892309499, 1.0542548866077859, 1.067317771463121],
    "qlib_alpha158_STD10": [0.019868689317905912, 0.019782719816977233, 0.026932264017164042, 0.03623452485961412],
    "qlib_alpha158_ROC10": [0.9567531001536236, 0.9978867737378401, 1.0390550041745021, 1.0776555516450952],
    "qlib_alpha158_MAX5": [1.050135897681381, 1.0663525223248567, 1.0788540571249108, 1.0866234428753367],
    "qlib_alpha158_MIN5": [0.9902396562970796, 0.9903605094065825, 0.9905082122679629, 0.9906843659543787],
    "qlib_alpha158_QTLU10": [1.0367977966216606, 1.0559305051197954, 1.0768337872239426, 1.098108308436459],
    "qlib_alpha158_RANK10": [0.2, 0.1, 0.1, 0.1],
    "qlib_alpha158_IMAX5": [0.2, 0.2, 0.2, 0.2],
    "qlib_alpha158_IMIN5": [1.0, 1.0, 1.0, 1.0],
    "qlib_alpha158_IMXD5": [-0.8, -0.8, -0.8, -0.8],
    "qlib_alpha158_CORR5": [-0.8290494944662381, -0.6637247287729422, -0.27073256695282943, -0.604922855062099],
    "qlib_alpha158_CORD5": [0.6454621026774681, 0.9950666852634367, 0.9110384635078642, -0.08590358855120173],
    "qlib_alpha158_CNTD10": [0.19999999999999996, 0.0, -0.19999999999999996, -0.39999999999999997],
    "qlib_alpha158_SUMP5": [0.05136827203857309, 0.0, 0.0, 0.0],
    "qlib_alpha158_SUMD5": [-0.8972634559226463, -0.9999999999998497, -0.999999999999882, -0.9999999999998966],
    "qlib_alpha158_VMA5": [0.9651923388210281, 0.9935565939790261, 0.9990577739993983, 0.9647920109427531],
    "qlib_alpha158_WVMA5": [0.7313426082213178, 0.536733682283895, 0.3206612386076939, 0.1891517992066612],
}


@pytest.mark.parametrize("name,expected", sorted(_EXPECTED_TAIL.items()))
def test_qlib_alpha158_factor_matches_pinned_real_qlib_values(name, expected) -> None:
    result = get_factors([name], panels=_PANELS)
    actual = result[name].xs("AAA", level="symbol").to_numpy()[-4:]
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-9)
