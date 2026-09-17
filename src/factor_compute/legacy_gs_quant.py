"""GS-Quant style factor family (batch 6 of the provider-stub reduction, part 1).

Source: ``analysis_v2/factors/gs_quant_factors.py``, which registers pure
functions from ``analysis_v2/indicators/gs_quant.py`` under a ``gs_``
prefix (source docstring: "移植自源系统 factor/generator/custom/gs_quant.py").
Every formula below was verified against the actual body of the
``gs_*`` function in ``indicators/gs_quant.py`` that the registration
wires up -- not the registration's own Chinese-language ``detail=`` prose,
which in a couple of places (see ``gs_rolling_sharpe``/``gs_rolling_sortino``
below) does not match what actually executes.

All migrated names here take a single ``daily.close`` panel and are
ordinary per-symbol time-series computations (rolling or expanding),
identical in shape to this project's existing technical-indicator specs --
no financial/valuation panel or new panel-cadence convention is introduced.
Two small, genuinely reusable primitives were added to ``quant_core.
indicators`` alongside this batch rather than written as local rolling
code here (this project's own architecture guard forbids a bare
``.rolling``/``.ewm`` call in ``factor_compute`` itself): ``ts_mean``
(a rolling mean with an explicit, non-strict ``min_periods`` -- the
``ts_sum``/``ts_std`` family already supported this, ``ts_mean`` did not)
and ``ts_autocorr`` (rolling window-local ``Series.autocorr(lag)``, for
``gs_autocorrelation``).

``gs_rolling_sharpe`` / ``gs_rolling_sortino`` double registration
-------------------------------------------------------------------
Both names are registered *twice* in the source: once early as a plain
function (``gs_rolling_sharpe_wrapper``/``gs_rolling_sortino_wrapper``,
a ``returns.rolling(window).apply(gs.gs_sharpe_ratio, raw=True)`` call),
and later as a ``FactorBase`` subclass with its own vectorized
``compute_batch`` using a different kernel formula. ``FactorRegistry.
_register_direct`` keeps whichever registration has a real
``compute_batch`` override when both exist (see
``analysis_v2/factors/base.py``): the class only overrides ``compute_batch``
(not the function-wrapper's implicit one), so **the class's formula wins**
and is what a batch computation actually returns under these two names.
The two formulas are mathematically close (both are a rolling
mean-excess-return-over-std, annualized by ``sqrt(annualization_factor)``)
but not identical -- the winning class version does not subtract the
risk-free rate from the denominator's ``std()`` window (equivalent, since
subtracting a constant does not change ``std``, so this is a non-issue),
uses ``min_periods=max(1, window // 2)`` for the mean and ``min_periods=2``
for the std/downside-std, and returns ``0.0`` (not ``NaN``) when the
denominator is exactly zero. This module transcribes the *winning* class
formula, verified against ``GSRollingSharpeFactor.compute_batch`` /
``GSRollingSortinoFactor.compute_batch`` directly (not the earlier,
shadowed function).

Deferred (left as provider stubs), with reasons:

* Whole-sample / point-in-time scalar statistics -- ``gs_sharpe_ratio``,
  ``gs_sortino_ratio``, ``gs_calmar_ratio``, ``gs_mar_ratio``,
  ``gs_omega_ratio``, ``gs_max_drawdown``, ``gs_cagr``,
  ``gs_var_historical``, ``gs_es_historical``, ``gs_drawdown_duration``,
  ``gs_average_drawdown``, ``gs_average_recovery_time``, ``gs_skewness``,
  ``gs_kurtosis``, ``gs_excess_kurtosis``. Every one of these is wired
  through ``IndicatorFactor.compute()``, which fetches a single *fixed-size
  trailing* window ending at whatever ``end_date`` is requested (default
  count 250, or ``count + 50``) and returns **one value, for the window's
  last date only** -- see e.g. ``gs_sharpe_wrapper``'s
  ``pd.Series([val], index=[returns.index[-1]])``, or the raw Python
  ``float`` returned by ``gs.gs_max_drawdown``/``gs.gs_cagr``/etc, which
  ``IndicatorFactor.compute()`` does not even attempt to broadcast across
  dates. This is not a rolling/windowed function that produces a
  comparable value *at every date* the way ``FactorSpec.compute`` expects
  (a value defined by that date's own trailing window) -- it is a
  snapshot statistic evaluated once, over however much history the
  caller happened to fetch. There is no fixed, finite lookback that would
  make this into "the same statistic at every date in the panel": using a
  ``rolling(250)`` (or similar) reinterpretation would produce a
  *different* concept (a genuinely windowed statistic) from what the
  source computes (a single evaluation over an open-ended trailing
  history), and this project's own architecture (a pure ``compute(**
  panels) -> Panel`` function with no notion of "the query's end date")
  has no way to express "one value, evaluated once, for whatever the
  caller's own end date happens to be" at all. Shipping any of these as a
  rolling reinterpretation would be a guess, not a transcription.
* ``gs_partial_autocorrelation`` -- its *primary* code path (when
  ``statsmodels`` is importable, i.e. ``HAS_STATSMODELS`` is ``True``) is
  not a rolling function either: ``gs_partial_autocorrelation_wrapper``
  computes the PACF **once over the whole returns series** and returns a
  single lag-``k`` value **broadcast as a constant to every date**
  (``pd.Series(pacf_values[lags], index=returns.index)``); only the
  ``except`` fallback (used when ``statsmodels`` is *not* importable) is
  a genuine rolling computation, and it differs in kind, not just in
  precision, from the primary path. Reproducing "primary path" would mean
  a value that depends on the caller's whole fetched history (the same
  problem as the whole-sample-scalar family above); reproducing
  "fallback path" would silently ship a different formula than what a
  normal (``statsmodels``-installed) environment actually returns under
  this name. Neither is a transcription of one well-defined formula, so
  this stays a provider stub. ``gs_autocorrelation`` does not have this
  problem -- its wrapper is unconditionally the rolling
  ``returns.rolling(window=2*lags+1).apply(autocorr)`` form, with no
  optional-dependency branch.
"""

from __future__ import annotations

import numpy as np
import quant_core.indicators as qi

from .parametric import parameterized_spec
from .spec import FactorSpec


def _gs_returns(close):
    return close.pct_change(fill_method=None)


def _gs_volatility(close, *, window: int = 20, annualization_factor: int = 252):
    """``gs.gs_volatility`` / ``gs.gs_rolling_volatility`` (identical body,
    registered under both ``gs_volatility`` and ``gs_rolling_volatility``).
    Source: ``returns.rolling(window).std()`` -- strict warm-up (no
    ``min_periods`` override), matching ``ts_std``'s own default."""
    returns = _gs_returns(close)
    return qi.ts_std(returns, window=window) * np.sqrt(annualization_factor)


def _gs_rolling_returns(close, *, window: int = 20):
    """Source: ``returns.rolling(window).mean()`` -- strict warm-up,
    matching :func:`quant_core.indicators.ma`'s default."""
    return qi.ma(_gs_returns(close), window=window)


def _gs_downside_deviation(close, *, threshold: float = 0.0, window: int = 20):
    """``gs_downside_deviation_wrapper`` -> ``gs.gs_downside_deviation``.
    Source: ``downside.pow(2).rolling(window).mean().pow(0.5)`` -- strict
    warm-up, matching :func:`quant_core.indicators.ma`'s default."""
    excess = _gs_returns(close) - threshold
    downside = excess.clip(upper=0.0)
    return qi.ma(downside.pow(2), window=window).pow(0.5)


def _gs_cumulative_returns(close):
    """``gs.gs_cumulative_returns``: ``prices / prices.iloc[0] - 1``,
    anchored to the first date of whatever panel/lookback window is
    loaded -- the same "expanding from the start of the loaded panel"
    convention this project already uses for the alpha101 ``_expanding_
    rank`` family in ``definitions.py``."""
    return close.div(close.iloc[0]) - 1.0


def _gs_drawdown_series(close):
    """``gs.gs_drawdown_series``: ``(price - cummax) / cummax``, 0.0 where
    ``cummax == 0`` (source uses ``np.where(cummax == 0, 0.0, ...)``)."""
    cummax = close.cummax()
    raw = (close - cummax).div(cummax.replace(0, np.nan))
    return raw.where(cummax != 0, 0.0)


def _gs_autocorrelation(close, *, lags: int = 5):
    """``gs_autocorrelation_wrapper``: rolling ``Series.autocorr(lag=lags)``
    over a ``2*lags + 1``-wide window of daily returns -- exactly
    :func:`quant_core.indicators.ts_autocorr`, added alongside this batch."""
    returns = _gs_returns(close)
    return qi.ts_autocorr(returns, window=lags * 2 + 1, lag=lags)


def _gs_rolling_sharpe(
    close, *, window: int = 60, risk_free_rate: float = 0.02, annualization_factor: int = 252
):
    """The *winning* ``GSRollingSharpeFactor.compute_batch`` formula (see
    module docstring): ``(mean_ret - rf_daily) / std_ret * sqrt(af)``,
    0.0 where ``std_ret == 0``."""
    ret = _gs_returns(close)
    rf_daily = risk_free_rate / annualization_factor
    mean_ret = qi.ts_mean(ret, window=window, min_periods=max(1, window // 2))
    std_ret = qi.ts_std(ret, window=window, min_periods=2)
    with np.errstate(divide="ignore", invalid="ignore"):
        raw = (mean_ret - rf_daily) / std_ret * np.sqrt(annualization_factor)
    return raw.where(std_ret != 0, 0.0)


def _gs_rolling_sortino(
    close, *, window: int = 60, risk_free_rate: float = 0.02, annualization_factor: int = 252
):
    """The *winning* ``GSRollingSortinoFactor.compute_batch`` formula (see
    module docstring): same numerator as sharpe, denominator is the
    rolling downside deviation of raw (non-excess) returns."""
    ret = _gs_returns(close)
    rf_daily = risk_free_rate / annualization_factor
    mean_ret = qi.ts_mean(ret, window=window, min_periods=max(1, window // 2))
    down_ret = ret.clip(upper=0.0)
    down_std = qi.ts_mean(down_ret.pow(2), window=window, min_periods=2).pow(0.5)
    with np.errstate(divide="ignore", invalid="ignore"):
        raw = (mean_ret - rf_daily) / down_std * np.sqrt(annualization_factor)
    return raw.where(down_std != 0, 0.0)


_CLOSE = {"close": "daily.close"}

GS_QUANT_FACTORS: tuple[FactorSpec, ...] = (
    parameterized_spec(
        name="gs_volatility", function=_gs_volatility,
        inputs=_CLOSE, params={"window": 20, "annualization_factor": 252},
        lookback=20, category="gs_quant",
    ),
    parameterized_spec(
        name="gs_rolling_volatility", function=_gs_volatility,
        inputs=_CLOSE, params={"window": 20, "annualization_factor": 252},
        lookback=20, category="gs_quant",
    ),
    parameterized_spec(
        name="gs_rolling_returns", function=_gs_rolling_returns,
        inputs=_CLOSE, params={"window": 20},
        lookback=20, category="gs_quant",
    ),
    parameterized_spec(
        name="gs_downside_deviation", function=_gs_downside_deviation,
        inputs=_CLOSE, params={"threshold": 0.0, "window": 20},
        lookback=20, category="gs_quant",
    ),
    parameterized_spec(
        name="gs_cumulative_returns", function=_gs_cumulative_returns,
        inputs=_CLOSE, category="gs_quant",
    ),
    parameterized_spec(
        name="gs_drawdown_series", function=_gs_drawdown_series,
        inputs=_CLOSE, category="gs_quant",
    ),
    parameterized_spec(
        name="gs_autocorrelation", function=_gs_autocorrelation,
        inputs=_CLOSE, params={"lags": 5},
        lookback=11, category="gs_quant",
    ),
    parameterized_spec(
        name="gs_rolling_sharpe", function=_gs_rolling_sharpe,
        inputs=_CLOSE,
        params={"window": 60, "risk_free_rate": 0.02, "annualization_factor": 252},
        lookback=60, category="gs_quant",
    ),
    parameterized_spec(
        name="gs_rolling_sortino", function=_gs_rolling_sortino,
        inputs=_CLOSE,
        params={"window": 60, "risk_free_rate": 0.02, "annualization_factor": 252},
        lookback=60, category="gs_quant",
    ),
)

__all__ = ["GS_QUANT_FACTORS"]
