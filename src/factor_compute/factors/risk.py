"""Factor family: risk. Extracted from the former definitions.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import quant_core.factors as qf
import quant_core.indicators as qi

from ..authoring.families import family_specs
from ._shared import _simple_returns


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
        arr = series.to_numpy(dtype=float, copy=False)
        if len(arr) <= window or int(np.isfinite(arr).sum()) < 3:
            return pd.Series(np.nan, index=series.index, dtype=float)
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
