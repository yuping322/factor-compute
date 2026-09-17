"""Extended liquidity factor family (batch 7 of the provider-stub
reduction, part 2 of 3 for the "defense" families).

Source: ``analysis_v2/factors/defense_liquidity_ext.py``. Every formula
below is transcribed from the *registered* single-symbol ``compute()``
method of each ``FactorBase`` subclass -- not from the module's own
``compute_liquidity_panels``/``LiquidityBatch``, which exists in the same
file but is never wired to the registry under any of these names (no
``@FactorRegistry.register`` decorator on ``LiquidityBatch``, and no other
registration references ``compute_liquidity_panels``); it is dead/unused
code as far as any of these ten factor names are concerned; each registered
class only overrides ``compute()``, so the *default* (loop-over-``compute``)
``FactorBase.compute_batch`` is what ``analysis_v2`` actually returns for a
symbol list under these names -- verified by reading
``FactorBase.compute_batch``'s docstring ("批量计算因子值（默认实现为循环调用
compute）") in ``analysis_v2/factors/base.py`` directly.

``liquidity_turnover`` and the ``daily.turnover_rate`` panel
--------------------------------------------------------------
The source's ``compute()`` first tries a ``turnover_ratio`` column from the
``stock_valuation`` meta table, falling back to ``stock_daily``'s
``turnover_rate`` only if that lookup is empty. This project has no
``stock_valuation``-flavoured panel key, but per ``legacy_raw.py``'s own
already-established note ("the valuation table's ``turnover_ratio`` and the
daily table's ``turnover_rate`` are the same series") -- the exact fallback
this source function itself takes -- ``daily.turnover_rate`` (already used
by ``legacy_barra.py``'s ``liquidity_barra`` and
``legacy_financial_ratios.py``'s ``average_share_turnover_quarterly``) is
not an approximation but the identical underlying quantity. Every
downstream factor in this module that consumes "the turnover series"
(``liquidity_turnover_ma5``/``_ma20``/``_rank``/``_price_corr``) is built on
top of that same ``daily.turnover_rate`` panel, matching the source's own
``LiquidityTurnoverFactor(...).compute(...)`` call chain.

``liquidity_turnover_rank`` / ``liquidity_amihud_rank``: whole-panel
percentile rank, not a rolling one
-----------------------------------------------------------------------
The source calls plain ``series.rank(pct=True)`` on whatever count of days
its single-symbol ``compute()`` fetched -- not a rolling/windowed rank. This
project has no per-query "count" concept; consistent with
``legacy_gs_quant.py``'s ``gs_cumulative_returns`` (anchored to the start of
whatever panel/lookback window is loaded), this is transcribed as a plain
``DataFrame.rank(pct=True)`` over the whole loaded panel (ranking each
symbol's own column across every date the caller supplied).

``liquidity_turnover_price_corr`` and ``ts_corr``'s new ``min_periods``
--------------------------------------------------------------------------
The source computes ``ret_5.rolling(20, min_periods=8).corr(turnover_lag5)``
-- a stricter warm-up floor than ``quant_core.indicators.ts_corr``'s
previously-hardcoded ``min_periods=1``. ``ts_corr`` gained an explicit,
backward-compatible ``min_periods`` parameter in this same change
(default unchanged) specifically so this formula could be transcribed
exactly rather than approximated with a looser warm-up.

Deferred (left as provider stubs), with reasons:

* ``liquidity_liq_beta_60`` and ``liquidity_liq_beta_120`` -- both need a
  **whole-market aggregate** (``market_vol = v.sum(axis=1)`` across every
  symbol in the universe, then a rolling covariance/variance of that
  market-wide series against each stock's own liquidity-change series) to
  produce a genuine beta. The registered classes' own single-symbol
  ``compute()`` bodies say so explicitly and un-ambiguously in their own
  source comment (``"注: 需要全市场数据，单只股票模式返回 NaN"`` -- "needs
  whole-market data, single-stock mode returns NaN") and literally always
  return an all-NaN series in that mode, regardless of input. This is the
  same category of dependency as ``legacy_barra.py``'s deferred
  ``beta``/``beta_raw``/``residual_volatility`` (a symbol-independent
  aggregate broadcast against every stock, with no established panel-key
  convention in this project for "the whole market's total volume" --
  unlike a per-symbol quantity, this cannot be expressed as one more
  ``daily.*``/``fundamental.*``/``valuation.*`` input without inventing a
  new, unprecedented panel-key convention this task's standing instructions
  say to avoid). The unregistered ``compute_liquidity_panels`` function in
  the source *does* compute a real formula for these two names (a genuine
  cross-sectional aggregate), but since it is never reachable through the
  registry under either name (see above), it is not "what analysis_v2
  actually computes" for a caller resolving ``liquidity_liq_beta_60`` by
  name -- and even if it were, it would still need the same whole-market
  volume aggregate this project has no convention for.
"""

from __future__ import annotations

import numpy as np
import quant_core.indicators as qi

from .parametric import parameterized_spec
from .spec import FactorSpec


def _identity(value):
    return value


def _rank_pct(series):
    return series.rank(pct=True)


def _turnover_price_corr(close, turnover):
    """``liquidity_turnover_price_corr``: 5-day return vs 5-day-lagged
    turnover, rolling(20, min_periods=8) correlation."""
    ret_5 = close.pct_change(5, fill_method=None)
    turnover_lag5 = turnover.shift(5)
    return qi.ts_corr(ret_5, turnover_lag5, window=20, min_periods=8)


def _amihud(close, amount):
    """``liquidity_amihud_ext``: ``|pct_change| / amount``."""
    ret_abs = close.pct_change(fill_method=None).abs()
    return ret_abs.div(amount.replace(0, np.nan))


def _amihud_ma20(close, amount):
    """``liquidity_amihud_ma20``: rolling(20, min_periods=5) mean of the
    raw Amihud series above."""
    return qi.ts_mean(_amihud(close, amount), window=20, min_periods=5)


def _amihud_rank(close, amount):
    """``liquidity_amihud_rank``: whole-panel percentile rank of
    ``liquidity_amihud_ma20`` (not of the raw, un-smoothed series)."""
    return _rank_pct(_amihud_ma20(close, amount))


def _amt_per_share(amount, total_shares):
    """``liquidity_amt_per_share``: ``amount / total_shares``."""
    return amount.div(total_shares.replace(0, np.nan))


def _amt_per_share_ma20(amount, total_shares):
    """``liquidity_amt_per_share_ma20``: rolling(20, min_periods=5) mean."""
    return qi.ts_mean(_amt_per_share(amount, total_shares), window=20, min_periods=5)


_TURNOVER = {"series": "daily.turnover_rate"}
_TURNOVER_VALUE = {"value": "daily.turnover_rate"}
_CLOSE_TURNOVER = {"close": "daily.close", "turnover": "daily.turnover_rate"}
_CLOSE_AMOUNT = {"close": "daily.close", "amount": "daily.amount"}
_AMOUNT_SHARES = {"amount": "daily.amount", "total_shares": "fundamental.total_shares"}

DEFENSE_LIQUIDITY_EXT_FACTORS: tuple[FactorSpec, ...] = (
    parameterized_spec(
        name="liquidity_turnover", function=_identity, inputs=_TURNOVER_VALUE,
        category="liquidity", aliases=("LIQUIDITY_TURNOVER",),
        description="Provider-owned turnover series (daily.turnover_rate == stock_valuation.turnover_ratio).",
    ),
    parameterized_spec(
        name="liquidity_turnover_ma5", function=qi.ts_mean, inputs=_TURNOVER,
        params={"window": 5, "min_periods": 2}, lookback=5, category="liquidity",
        aliases=("LIQUIDITY_TURNOVER_MA5",),
    ),
    parameterized_spec(
        name="liquidity_turnover_ma20", function=qi.ts_mean, inputs=_TURNOVER,
        params={"window": 20, "min_periods": 5}, lookback=20, category="liquidity",
        aliases=("LIQUIDITY_TURNOVER_MA20",),
    ),
    parameterized_spec(
        name="liquidity_turnover_rank", function=_rank_pct, inputs=_TURNOVER,
        category="liquidity", aliases=("LIQUIDITY_TURNOVER_RANK",),
        description="Whole-panel percentile rank of daily.turnover_rate, per symbol.",
    ),
    parameterized_spec(
        name="liquidity_turnover_price_corr", function=_turnover_price_corr,
        inputs=_CLOSE_TURNOVER, lookback=30, category="liquidity",
        aliases=("LIQUIDITY_TURNOVER_PRICE_CORR",),
    ),
    parameterized_spec(
        name="liquidity_amihud_ext", function=_amihud, inputs=_CLOSE_AMOUNT,
        lookback=1, category="liquidity", aliases=("LIQUIDITY_AMIHUD_EXT",),
    ),
    parameterized_spec(
        name="liquidity_amihud_ma20", function=_amihud_ma20, inputs=_CLOSE_AMOUNT,
        lookback=21, category="liquidity", aliases=("LIQUIDITY_AMIHUD_MA20",),
    ),
    parameterized_spec(
        name="liquidity_amihud_rank", function=_amihud_rank, inputs=_CLOSE_AMOUNT,
        lookback=21, category="liquidity", aliases=("LIQUIDITY_AMIHUD_RANK",),
    ),
    parameterized_spec(
        name="liquidity_amt_per_share", function=_amt_per_share, inputs=_AMOUNT_SHARES,
        category="liquidity", aliases=("LIQUIDITY_AMT_PER_SHARE",),
    ),
    parameterized_spec(
        name="liquidity_amt_per_share_ma20", function=_amt_per_share_ma20,
        inputs=_AMOUNT_SHARES, lookback=20, category="liquidity",
        aliases=("LIQUIDITY_AMT_PER_SHARE_MA20",),
    ),
)

__all__ = ["DEFENSE_LIQUIDITY_EXT_FACTORS"]
