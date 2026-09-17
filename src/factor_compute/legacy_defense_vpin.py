"""VPIN / order-flow-toxicity factor family (batch 7 of the provider-stub
reduction, part 1 of 3 for the "defense" families).

Source: ``analysis_v2/factors/defense_vpin.py``'s ``compute_vpin_panels``
function, verified directly against ``analysis_v2/evaluation/reporting/
evaluate_defense_alpha_theme.py::add_vpin_factors`` -- the two are checked
byte-for-byte identical by ``analysis_v2``'s own
``tests/factors/test_defense_panels_comprehensive.py::
TestCrossValidation::test_vpin_vs_source``, so ``compute_vpin_panels`` is
not a re-derivation but a direct, tested transcription of the reporting
module's reference formula.

VPIN here is *not* the textbook tick-level, equal-volume-bucket
Volume-Synchronized Probability of Informed Trading. The module's own
comment says so explicitly (``proxy: daily order imbalance from return x
volume``): each "bucket" is a fixed number of *trading days* (5/10/20), not
a fixed amount of traded volume, and each day's buy/sell classification is
a single ``sign(log return)`` applied to that day's *entire* volume, not a
tick-by-tick (e.g. Lee-Ready/bulk-volume) classification -- there is no
intraday/tick data anywhere in this computation. Every input this module
uses (``daily.close``, ``daily.volume``, ``daily.amount``) is exactly this
project's existing daily OHLCV+turnover-value panel convention; no new
panel key or cadence is introduced.

``self.name`` / panel-dict-key mismatch in the registered classes
-------------------------------------------------------------------
The registered ``FactorBase`` subclasses in ``defense_vpin.py``
(``DefenseVpin5Factor`` etc, canonical name e.g. ``"defense_vpin_5"``) are
``DefenseBatchFactor`` subclasses whose ``compute_batch`` does
``panels[self.name]`` -- but ``compute_vpin_panels`` returns keys prefixed
``vpin_`` (``"vpin_vpin_5"``, not ``"defense_vpin_5"``), and no alias
resolution changes ``self.name`` after registration (aliases only affect
the *lookup key*, not the registered instance's own ``.name`` attribute).
So ``panels[self.name]`` never finds a match under any of this family's
registered names or aliases, and ``DefenseVpin5Factor().compute_batch(...)``
/ ``.compute(...)`` (which calls ``compute_batch`` internally) as literally
coded today always returns an empty result -- a wiring bug in the registry
glue, not a documented, intentional "always NaN" design (contrast this
with ``liquidity_liq_beta_60``/``120`` in ``legacy_defense_liquidity_ext.py``,
whose single-symbol ``compute()`` body has an explicit comment saying it
needs cross-sectional data and *intentionally* returns NaN in single-stock
mode). This batch transcribes the well-defined, independently-tested
``compute_vpin_panels`` formula that these factor names denote -- not the
broken glue that currently prevents any caller from ever reaching it -- the
same category of judgment call as ``legacy_gs_quant.py``'s handling of the
``gs_rolling_sharpe``/``gs_rolling_sortino`` double-registration (identify
what the source's own tests treat as ground truth, transcribe that, and
document the discrepancy rather than silently reproducing it or guessing).

Two rolling-window asymmetries are preserved exactly (not simplified away):

* ``defense_vpin_{5,10,20}``: numerator and denominator both use
  ``min_periods=5`` (``ts_sum(..., min_periods=5)``).
* ``defense_order_imbalance_{5,10,20}``: the *numerator* uses
  ``min_periods=3`` but the *denominator* (``v.rolling(w).sum()``, no
  ``min_periods`` override) is strict (defaults to the full window ``w``).
  This means the ratio stays NaN until the full volume window is available
  even though the signed-volume sum alone would already be defined --
  transcribed as-is via ``ts_sum(volume, window=w)`` (no ``min_periods``).

All twelve provider names in ``analysis_v2/factors/defense_vpin.py`` are
migrated; none are deferred.
"""

from __future__ import annotations

import numpy as np
import quant_core.indicators as qi

from .parametric import parameterized_spec
from .spec import FactorSpec


def _signed_volume(close, volume):
    """``signed_vol = v * np.sign(log_ret.fillna(0))`` where
    ``log_ret = np.log(c / c.shift(1))``."""
    log_ret = np.log(close / close.shift(1))
    return volume * np.sign(log_ret.fillna(0.0))


def _vpin(close, volume, *, bucket_days: int):
    """``defense_vpin_<bucket_days>``: ``|sum(signed_vol, bucket_days)| /
    sum(volume, bucket_days)``, both sums ``min_periods=5``."""
    signed = _signed_volume(close, volume)
    cum_signed = qi.ts_sum(signed, window=bucket_days, min_periods=5)
    cum_vol = qi.ts_sum(volume, window=bucket_days, min_periods=5)
    return cum_signed.abs().div(cum_vol.replace(0, np.nan))


def _order_imbalance(close, volume, *, window: int):
    """``defense_order_imbalance_<window>``: ``sum(signed_vol, window,
    min_periods=3) / sum(volume, window)`` -- note the denominator's
    *strict* (full-window) warm-up, unlike the numerator's looser one."""
    signed = _signed_volume(close, volume)
    numerator = qi.ts_sum(signed, window=window, min_periods=3)
    denominator = qi.ts_sum(volume, window=window)
    return numerator.div(denominator.replace(0, np.nan))


def _amihud_illiq(close, amount, *, window: int):
    """``defense_amihud_illiq_<window>``: ``-mean(|pct_change| / amount,
    window, min_periods=10)`` -- negated so higher = more liquid."""
    ret_abs = close.pct_change(fill_method=None).abs()
    amihud = ret_abs.div(amount.replace(0, np.nan))
    return -qi.ts_mean(amihud, window=window, min_periods=10)


def _dollar_volume_mean(amount, *, window: int):
    """``defense_dvol_<window>``: ``mean(amount, window, min_periods=10)``."""
    return qi.ts_mean(amount, window=window, min_periods=10)


def _price_impact(close, volume, *, window: int):
    """``defense_price_impact_<window>``: ``-mean(|pct_change| / volume,
    window, min_periods=10)``."""
    ret_abs = close.pct_change(fill_method=None).abs()
    impact = ret_abs.div(volume).replace([np.inf, -np.inf], np.nan)
    return -qi.ts_mean(impact, window=window, min_periods=10)


_CLOSE_VOLUME = {"close": "daily.close", "volume": "daily.volume"}
_CLOSE_AMOUNT = {"close": "daily.close", "amount": "daily.amount"}
_AMOUNT = {"amount": "daily.amount"}

DEFENSE_VPIN_FACTORS: tuple[FactorSpec, ...] = (
    parameterized_spec(
        name="defense_vpin_5", function=_vpin, inputs=_CLOSE_VOLUME,
        params={"bucket_days": 5}, lookback=5, category="vpin",
        aliases=("VPIN_5", "vpin_vpin_5"),
    ),
    parameterized_spec(
        name="defense_vpin_10", function=_vpin, inputs=_CLOSE_VOLUME,
        params={"bucket_days": 10}, lookback=10, category="vpin",
        aliases=("VPIN_10", "vpin_vpin_10"),
    ),
    parameterized_spec(
        name="defense_vpin_20", function=_vpin, inputs=_CLOSE_VOLUME,
        params={"bucket_days": 20}, lookback=20, category="vpin",
        aliases=("VPIN_20", "vpin_vpin_20"),
    ),
    parameterized_spec(
        name="defense_order_imbalance_5", function=_order_imbalance, inputs=_CLOSE_VOLUME,
        params={"window": 5}, lookback=5, category="vpin",
        aliases=("ORDER_IMBALANCE_5", "vpin_order_imbalance_5"),
    ),
    parameterized_spec(
        name="defense_order_imbalance_10", function=_order_imbalance, inputs=_CLOSE_VOLUME,
        params={"window": 10}, lookback=10, category="vpin",
        aliases=("ORDER_IMBALANCE_10", "vpin_order_imbalance_10"),
    ),
    parameterized_spec(
        name="defense_order_imbalance_20", function=_order_imbalance, inputs=_CLOSE_VOLUME,
        params={"window": 20}, lookback=20, category="vpin",
        aliases=("ORDER_IMBALANCE_20", "vpin_order_imbalance_20"),
    ),
    parameterized_spec(
        name="defense_amihud_illiq_20", function=_amihud_illiq, inputs=_CLOSE_AMOUNT,
        params={"window": 20}, lookback=21, category="vpin",
        aliases=("AMIHUD_ILLIQ_20", "vpin_amihud_illiq_20"),
    ),
    parameterized_spec(
        name="defense_amihud_illiq_60", function=_amihud_illiq, inputs=_CLOSE_AMOUNT,
        params={"window": 60}, lookback=61, category="vpin",
        aliases=("AMIHUD_ILLIQ_60", "vpin_amihud_illiq_60"),
    ),
    parameterized_spec(
        name="defense_dvol_20", function=_dollar_volume_mean, inputs=_AMOUNT,
        params={"window": 20}, lookback=20, category="vpin",
        aliases=("DVOL_20", "vpin_dvol_20"),
    ),
    parameterized_spec(
        name="defense_dvol_60", function=_dollar_volume_mean, inputs=_AMOUNT,
        params={"window": 60}, lookback=60, category="vpin",
        aliases=("DVOL_60", "vpin_dvol_60"),
    ),
    parameterized_spec(
        name="defense_price_impact_20", function=_price_impact, inputs=_CLOSE_VOLUME,
        params={"window": 20}, lookback=21, category="vpin",
        aliases=("PRICE_IMPACT_20", "vpin_price_impact_20"),
    ),
    parameterized_spec(
        name="defense_price_impact_60", function=_price_impact, inputs=_CLOSE_VOLUME,
        params={"window": 60}, lookback=61, category="vpin",
        aliases=("PRICE_IMPACT_60", "vpin_price_impact_60"),
    ),
)

__all__ = ["DEFENSE_VPIN_FACTORS"]
