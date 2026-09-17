"""Barra-style factor family (batch 6 of the provider-stub reduction, part 2).

Source: ``analysis_v2/factors/barra.py`` (CNE5/CNE6-style risk-model
factors). Every formula below was verified against the *vectorized*
``compute_batch`` method of the corresponding class, not the single-symbol
``compute`` method or the class/module's own Chinese-language docstrings --
in a few places (``liquidity_barra``'s ``min_periods``, ``earnings_yield``/
``book_to_price``'s TTM handling) the two methods differ, and
``compute_batch`` is what this project's own "many symbols over a date
range" panel model actually corresponds to; ``compute()`` is a single-
symbol, single-query convenience wrapper around mostly the same math with
different warm-up/trim bookkeeping.

Panel conventions
------------------
Financial-statement ratios reuse the existing ``fundamental.<field>`` /
``fundamental.<field>_ttm`` / ``fundamental.<field>_quarterly`` cadences
established in ``legacy_financial_ratios.py`` and ``legacy_style_quality.py``
(same-day PIT-filled, provider-owned trailing-twelve-months, and genuine
one-row-per-quarter, respectively). No new panel key convention is
introduced: ``growth`` reuses the exact ``fundamental.revenue_quarterly`` +
``quant_core.factors.year_over_year(periods_per_year=4)`` shape already
established for ``revenue_growth``/``operating_profit_growth_rate`` (the
source's own ``PanelContext.fin_yoy`` delegates to a report-period-aware
YoY kernel that is arithmetically the same "compare against 4 periods ago
at quarterly cadence" operation).

Every ``.rolling(...)`` call the source uses is expressed here through
``quant_core.indicators`` (``ts_mean``/``ts_std``, both with an explicit
``min_periods``) rather than as local rolling code, per this project's own
architecture guard; ``ts_mean`` is a small new addition to that package
(alongside ``ts_autocorr``, added for ``legacy_gs_quant.py``'s
``gs_autocorrelation`` in this same batch) completing the ``ts_sum``/
``ts_std`` family with an explicit-``min_periods`` rolling mean, which none
of quant-core's existing moving-average functions offered.

``momentum`` and ``quant_core.indicators.ema_halflife``
---------------------------------------------------------
``MomentumFactor.compute_batch`` ends with
``x.ewm(halflife=_halflife, adjust=True).mean()`` (and the single-symbol
``compute`` uses the equivalent ``.ewm(halflife=halflife).mean()``, since
``adjust=True`` is pandas' own default) applied to the lagged log-return
series. This is exactly ``quant_core.indicators.ema_halflife`` finished in
this same change (see that function's docstring) -- the two were verified
against each other directly, not assumed.

``non_linear_size`` -- a genuine cross-sectional factor, and why it *is*
in reach
-------------------------------------------------------------------------
``NonLinearSizeFactor.compute_batch`` z-scores ``ln(market_cap)``
*cross-sectionally, per date* (across all symbols with a valid market cap
that day, requiring at least 5), then returns ``z**3 - 0.5*z``. This is
not a per-symbol time-series operation, but this project's architecture
*does* already support true cross-sectional (same-date, across-symbol)
operators on a wide (date x symbol) panel -- ``quant_core.factors.
cross_zscore``/``cross_rank`` exist and are already used by real
(non-provider) specs in ``definitions.py`` (``close_cross_rank``,
``close_cross_zscore``, category ``"cross_sectional"``). So unlike a
factor that needs a *fitted regression* against other factors (out of
reach -- see ``beta``/``beta_raw``/``residual_volatility`` below), a
plain cross-sectional zscore is exactly what ``cross_zscore`` computes,
and this module uses it directly rather than approximating it with any
per-symbol/time-series stand-in. One documented, deliberate divergence:
the source computes each row's std with plain ``numpy.ndarray.std()``
(``ddof=0``) plus a ``+ 1e-12`` safety epsilon against division by zero;
``cross_zscore`` is called here with the matching ``ddof=0`` but its own
``zero_variance="nan"`` policy (not an epsilon) for the zero-variance
edge case -- a documented, already-established divergence in
``quant_core.factors.cross_section.cross_zscore``'s own docstring, not
introduced here, and immaterial in practice (five or more distinct real
market caps essentially never land on exactly zero cross-sectional
variance).

Deferred (left as provider stubs), with reasons:

* ``beta``, ``beta_raw``, ``residual_volatility``,
  ``residual_volatility_annualized``, ``bab`` (``-beta``) and
  ``beta_annualized`` (``beta * sqrt(252)``) all need a **benchmark index
  return series** (``get_index_daily("000300.SH", ...)``) broadcast
  against every stock's own return series -- a fundamentally different
  kind of input from every panel this project already knows how to load.
  Every existing input this project's ``FactorSpec.inputs`` map resolves
  to (``daily.*``, ``fundamental.*``, ``valuation.*``) is a per-symbol
  wide panel keyed by that same requested symbol universe; a benchmark
  index is a single, symbol-independent price series for one hardcoded
  instrument that needs to be aligned to every column of a stock panel
  and (for ``beta``) exponentially-weighted-covaried against it. There is
  no established panel-key convention, loader contract, or PIT semantics
  for "the market benchmark" anywhere in this codebase yet (confirmed:
  no ``index.*`` prefix, no benchmark broadcast helper, nothing analogous
  to ``ctx.bcast("index_close")`` in ``factor_compute``/``quant_core``).
  Inventing one unilaterally in this batch -- a new top-level input
  namespace, a hardcoded default instrument, and a broadcast convention
  no other spec in this project follows -- is exactly the kind of new
  infrastructure the task's standing instructions say to leave as a
  provider stub rather than build ad hoc.
* ``historical_sigma_annualized`` and ``cumulative_range`` remain
  implemented (see below) since both are pure per-symbol computations
  with no benchmark dependency, unlike ``residual_volatility`` (which
  blends an excess-return term against the market with two purely
  per-symbol terms and therefore cannot be split into "the deferred part"
  and "the rest").
* ``relative_strength`` is *not* deferred -- ``RelativeStrengthFactor``
  is a pure forwarding proxy to ``momentum`` (``FactorRegistry.get
  ("momentum").compute_batch(...)``, verbatim, with no z-scoring at this
  layer -- the docstring's mention of a cross-sectional z-score refers to
  a later pipeline stage outside this factor's own ``compute``/
  ``compute_batch``). The packaged legacy manifest's alias table does not
  capture this target (it is resolved programmatically via
  ``FactorRegistry.get``, not a static ``aliases=[...]`` argument, so it
  is not auto-redirected the way e.g. guosheng.py's ``bps`` -> ``net_
  assets_per_share`` is -- see ``legacy_guosheng.py``'s module docstring
  for that distinction). It is transcribed below as an exact duplicate of
  ``momentum``'s own inputs/params/function, verified by reading both the
  proxy and ``momentum``'s implementation directly.
"""

from __future__ import annotations

import numpy as np
import quant_core.factors as qf
import quant_core.indicators as qi

from .parametric import parameterized_spec
from .spec import FactorSpec

_FR = "fundamental."
_VAL = "valuation."

_MOMENTUM_LAG = 21
_MOMENTUM_HALFLIFE = 126
_SQRT_252 = np.sqrt(252.0)


def _ratio_pos_denom(numerator, denominator):
    """Like ``legacy_financial_ratios.py``'s ``_ratio``, but masks any
    non-positive (not just exactly-zero) denominator to NaN -- matching
    Barra's own ``market_cap.where(market_cap > 0, np.nan)`` /
    ``np.where(total_equity > 0, ...)`` style masking exactly."""
    return numerator.div(denominator.where(denominator > 0))


def _safe_log_positive(value):
    return np.log(value.where(value > 0))


def _momentum(close, *, lag: int = _MOMENTUM_LAG, halflife: float = _MOMENTUM_HALFLIFE):
    """``MomentumFactor``: ``ewm(halflife, adjust=True).mean()`` of the
    ``lag``-day-lagged daily log return."""
    prev_close = qi.ref(close, periods=1)
    ratio = close.div(prev_close.where(prev_close > 0))
    log_returns = np.log(ratio)
    lagged = qi.ref(log_returns, periods=lag)
    return qi.ema_halflife(lagged, halflife=halflife)


def _cumulative_range(high, low, close, *, window: int = 252):
    """``CumulativeRangeFactor``: rolling mean of ``(high - low) /
    close.shift(1)``."""
    prev_close = qi.ref(close, periods=1)
    range_ratio = (high - low).div(prev_close.replace(0, np.nan))
    range_ratio = range_ratio.mask(np.isinf(range_ratio))
    return qi.ts_mean(range_ratio, window=window, min_periods=min(20, window))


def _historical_sigma(close, *, window: int = 252):
    """``HistoricalSigmaFactor``: rolling std of daily returns."""
    returns = close.pct_change(fill_method=None)
    return qi.ts_std(returns, window=window, min_periods=min(20, window))


def _historical_sigma_annualized(close, *, window: int = 252):
    """``HistoricalSigmaAnnualizedFactor``: ``historical_sigma * sqrt(252)``."""
    return _historical_sigma(close, window=window) * _SQRT_252


def _liquidity_barra(turnover_rate):
    """``LiquidityBarraFactor.compute_batch``: 0.35/0.35/0.30-weighted sum
    of ln(rolling mean turnover) at 21/63/252-day windows, ``min_periods=1``
    (the vectorized ``compute_batch`` path -- the single-symbol ``compute``
    uses 5/20/20, but ``compute_batch`` is this project's own analogue)."""
    monthly = qi.ts_mean(turnover_rate, window=21, min_periods=1)
    quarterly = qi.ts_mean(turnover_rate, window=63, min_periods=1)
    annual = qi.ts_mean(turnover_rate, window=252, min_periods=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return 0.35 * np.log(monthly) + 0.35 * np.log(quarterly) + 0.30 * np.log(annual)


def _earnings_yield(net_profit_ttm, market_cap):
    """``EarningsYieldFactor.compute_batch``: TTM net profit / market cap."""
    return _ratio_pos_denom(net_profit_ttm, market_cap)


def _book_to_price(total_equity, market_cap):
    """``BookToPriceFactor.compute_batch``: total equity / market cap."""
    return _ratio_pos_denom(total_equity, market_cap)


def _size(market_cap):
    """``SizeFactor``: ``ln(market_cap)``, NaN where ``market_cap <= 0``."""
    return _safe_log_positive(market_cap)


def _non_linear_size(market_cap, *, min_valid: int = 5):
    """``NonLinearSizeFactor.compute_batch``: cross-sectional
    ``z**3 - 0.5*z`` of ``z = zscore(ln(market_cap))``, per date, skipping
    dates with fewer than ``min_valid`` valid observations."""
    size = _safe_log_positive(market_cap)
    z = qf.cross_zscore(size, ddof=0, zero_variance="nan")
    valid_count = size.notna().sum(axis=1)
    z = z.where(valid_count >= min_valid)
    return z**3 - 0.5 * z


def _profitability(operating_profit, total_equity):
    """``ProfitabilityFactor.compute_batch``: operating profit / total equity."""
    return _ratio_pos_denom(operating_profit, total_equity)


def _growth(revenue_quarterly):
    """``GrowthFactor``: YoY revenue growth, ``(rev_t - rev_t-4) / |rev_t-4|``."""
    return qf.year_over_year(revenue_quarterly, periods_per_year=4, zero_denominator="nan")


def _leverage(total_liabilities, total_assets):
    """``LeverageFactor.compute_batch``: total liabilities / total assets."""
    return _ratio_pos_denom(total_liabilities, total_assets)


BARRA_FACTORS: tuple[FactorSpec, ...] = (
    parameterized_spec(
        name="momentum", function=_momentum,
        inputs={"close": "daily.close"},
        params={"lag": _MOMENTUM_LAG, "halflife": _MOMENTUM_HALFLIFE},
        lookback=504 + _MOMENTUM_LAG, category="barra",
    ),
    parameterized_spec(
        name="relative_strength", function=_momentum,
        inputs={"close": "daily.close"},
        params={"lag": _MOMENTUM_LAG, "halflife": _MOMENTUM_HALFLIFE},
        lookback=504 + _MOMENTUM_LAG, category="barra",
    ),
    parameterized_spec(
        name="cumulative_range", function=_cumulative_range,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"},
        params={"window": 252}, lookback=252, category="barra",
    ),
    parameterized_spec(
        name="historical_sigma", function=_historical_sigma,
        inputs={"close": "daily.close"},
        params={"window": 252}, lookback=252, category="barra",
    ),
    parameterized_spec(
        name="historical_sigma_annualized", function=_historical_sigma_annualized,
        inputs={"close": "daily.close"},
        params={"window": 252}, lookback=252, category="barra",
    ),
    parameterized_spec(
        name="liquidity_barra", function=_liquidity_barra,
        inputs={"turnover_rate": "daily.turnover_rate"},
        lookback=252, category="barra",
    ),
    parameterized_spec(
        name="earnings_yield", function=_earnings_yield,
        inputs={"net_profit_ttm": f"{_FR}net_profit_ttm", "market_cap": f"{_VAL}market_cap"},
        category="barra",
    ),
    parameterized_spec(
        name="book_to_price", function=_book_to_price,
        inputs={"total_equity": f"{_FR}total_equity", "market_cap": f"{_VAL}market_cap"},
        category="barra",
    ),
    parameterized_spec(
        name="size", function=_size,
        inputs={"market_cap": f"{_VAL}market_cap"},
        category="barra",
    ),
    parameterized_spec(
        name="non_linear_size", function=_non_linear_size,
        inputs={"market_cap": f"{_VAL}market_cap"},
        category="cross_sectional",
    ),
    parameterized_spec(
        name="profitability", function=_profitability,
        inputs={"operating_profit": f"{_FR}operating_profit", "total_equity": f"{_FR}total_equity"},
        category="barra",
    ),
    parameterized_spec(
        name="growth", function=_growth,
        inputs={"revenue_quarterly": f"{_FR}revenue_quarterly"},
        category="barra",
    ),
    parameterized_spec(
        name="leverage", function=_leverage,
        inputs={"total_liabilities": f"{_FR}total_liabilities", "total_assets": f"{_FR}total_assets"},
        category="barra",
    ),
)

__all__ = ["BARRA_FACTORS"]
