"""Alpha191 factor family, remaining provider stubs (batch 8, part 2 of 2).

Source: ``analysis_v2/factors/qlib_alpha.py`` (the ``alpha191_XXX`` names)
and ``analysis_v2/factors/jk2bt.py`` (the three ``jk2bt_alpha191_XXX``
names, an independent, differently-formulated reimplementation of a few
Alpha191 numbers that the source deliberately keeps under a *different*
canonical name -- see the "jk2bt_alpha191_* aliasing" note below). Every
formula in this module is read directly from the real ``compute()`` method
body of the matching registered class, not derived from Guotai Junan
Securities' published Alpha191 report alone: the report gives the general
shape, but ``analysis_v2``'s own transcription has specific operator
semantics, warm-up conventions, and (in a few names, documented individually
below) outright bugs that only reading the actual source reveals.

Cross-sectional operators degrade to per-symbol time series
--------------------------------------------------------------------------
Alpha191, like Alpha101, is nominally defined with ``RANK`` as a
**cross-sectional** percentile rank across the whole stock universe on a
given date. But every one of these classes' ``compute()`` methods
operates on a single symbol's own OHLCV history in isolation
(``self.data_source.get_stock_daily(symbol, ...)``), with no access to
any other symbol's data. ``qlib_alpha.py``'s own module-level ``rank()``
docstring says so explicitly: "Alpha101 原定义为跨股票截面排名，但本文件每个
因子只有单只股票的 compute()，没有截面数据可用，因此退化为时序排名" (Alpha101's
original definition is a cross-stock cross-sectional rank, but this file's
every factor only has a single stock's compute(), with no cross-sectional
data available, so it degrades to a time-series rank). Concretely,
``rank(x)`` for a ``pandas.Series`` in the source is
``x.expanding().rank(pct=True)`` -- a point-in-time-safe expanding
percentile rank down that one symbol's own history, not a same-date
cross-symbol computation. This is a genuine, load-bearing implementation
choice of the reference system (not an approximation invented for this
migration), and it means this entire family needs **no** cross-sectional
primitive and **no** industry/benchmark panel: every name below is fully
representable with this project's existing per-symbol time-series
architecture. (``jk2bt.py``'s own ``_rank_series`` docstring makes the
identical point about its own three registered names, additionally
flagging it as a look-ahead-bias bug in the *original* ``jk2bt`` research
repo this file ports from -- a bug the already-fixed ``rank()``/
``_rank_series()`` in both source files no longer has.)

New helper conventions introduced by this batch
--------------------------------------------------------------------------
* **VWAP**: ``amount / volume`` (``daily.amount`` and ``daily.volume`` are
  both always populated in ``analysis_v2``'s ``stock_daily`` schema --
  confirmed in ``analysis_v2/schemas/contracts/market_data.py`` -- so the
  source's own ``vwap(df)`` helper, which only falls back to a typical-price
  approximation ``(high+low+close)/3`` when either column is *absent*,
  always takes the ``amount/volume`` branch here). This differs from a
  handful of ``alpha191_*`` names already migrated to real specs in
  ``definitions.py`` *before* this batch-numbered convention started
  (``_alpha191_007``/``_011``/``_015``/``_016`` etc.), which use the
  typical-price fallback unconditionally -- that earlier migration did not
  have this schema fact available/verified and is out of scope to revisit
  here; this batch's own new names use the real ``amount/volume`` VWAP,
  verified against the actual source.
* **SMA(X, N, M)** (GTJA's Chinese recursive moving average): ported to
  ``quant_core.indicators.sma_cn`` (new primitive, batch 8) -- see that
  function's docstring for the algebraic equivalence to
  ``series.ewm(alpha=M/N, adjust=False).mean()`` this batch relies on.
* **DECAYLINEAR(X, D)** (WorldQuant-style linear-weight decay, most-recent
  bar weighted highest): this is exactly ``quant_core.indicators.wma``,
  *not* ``quant_core.factors.decay_linear`` -- the two differ only in
  warm-up strictness (``wma`` defaults to strict/``min_periods=window``,
  matching the source's own ``.rolling(window).apply(...)`` with no
  override; ``factors.decay_linear`` is loose/``min_periods=1`` for other,
  already-frozen callers).
* A one-off **geometric-weight** decay (``alpha191_025``'s ``0.9**i`` over
  a fixed 12-bar window, not the standard linear ``1..window`` weights) is
  ported to the new ``quant_core.indicators.weighted_ma`` primitive
  (batch 8), which generalizes ``wma`` to an arbitrary explicit weight
  vector.
* ``TS_RANK``/``TSRANK`` (rolling percentile rank of the trailing window's
  *last* value, a per-symbol time-series operator -- not to be confused
  with the cross-sectional-turned-expanding ``RANK`` above) maps directly
  to ``quant_core.indicators.ts_rank``: both default to a strict
  (``min_periods=window``) warm-up and both average the "strictly below"
  and "less-than-or-equal" rank positions for ties, so no wrapper is
  needed.
* ``CORR``/``COVIANCE`` (rolling correlation/covariance) need a **strict**
  warm-up wrapper around ``quant_core.indicators.ts_corr``/``ts_cov``
  (which default to a loose ``min_periods=1`` for other callers), matching
  ``definitions.py``'s own ``_strict_corr``/``_strict_cov`` precedent
  (duplicated here rather than imported, per this project's per-file
  self-containment convention for small operator shims -- see
  ``legacy_defense_vpin.py``'s module docstring for the same judgment
  call).
* ``TSMAX``/``TSMIN`` map to ``quant_core.indicators.highest``/``lowest``
  (both strict by default, matching the source's own
  ``.rolling(window).max()``/``.min()``).
* ``HIGHDAY``/``LOWDAY`` (days since the trailing window's high/low) use
  ``Ts_ArgMax``/``Ts_ArgMin`` under the hood, which need the same strict
  warm-up wrapper as ``alpha101_001``/``alpha101_021`` (see
  ``legacy_alpha101.py``) -- quant-core's ``ts_argmax``/``ts_argmin`` are
  loose (``min_periods=1``) for other callers.
* ``REGBETA(X, SEQUENCE(N), N)`` (rolling OLS slope of ``X`` against a
  plain ``1..N`` time index, recomputed fresh from each trailing window --
  not a single end-of-history regression broadcast backward) is exactly
  ``quant_core.indicators.ts_slope`` (strict warm-up, ``np.polyfit``-based
  slope), verified as the same closed-form OLS slope the source's own
  from-scratch loop computes (``cov(seq_dev, y-mean(y)) / var(seq_dev)``).
* ``safe_divide(a, b)`` (division that maps a near-zero -- ``|b| <=
  1e-12`` -- or otherwise non-finite result to NaN instead of ``inf``) is
  reproduced locally as ``_safe_div``, verified against
  ``analysis_v2/core/utils.py::safe_divide``'s actual Series/Series and
  Series/scalar branches.

Source bugs and simplifications preserved exactly (not "fixed")
--------------------------------------------------------------------------
Per this project's standing convention (see ``legacy_defense_vpin.py`` and
``legacy_qlib_alpha158.py``'s module docstrings for the established
precedent of transcribing what a source formula *actually* computes, not
what its name or the published paper says it should), every one of the
following is intentional, verified-against-source behavior, not something
this migration introduces or "corrects":

* ``alpha191_024``: divides an already-computed 7-day mean by 7 a second
  time (``mean_close_7 / 7 - close``, where ``mean_close_7`` is already
  ``ts_mean(close, 7)``) -- transcribed exactly.
* ``alpha191_034``: ``(open*0.65)+(open*0.35)`` is algebraically just
  ``open`` (the weights sum to 1 and both terms are the same series) --
  computed as ``open`` directly rather than the redundant arithmetic, with
  no numeric difference beyond float noise.
* ``alpha191_061``: computes ``Max(Corr(...), 13)`` as
  ``np.maximum(corr_series, 13)``, i.e. an **elementwise max against the
  literal scalar 13** rather than a 13-day rolling max -- since a
  correlation is bounded in ``[-1, 1]``, this term is **always exactly
  13** wherever the correlation is defined, a degenerate constant.
  Transcribed exactly (as the constant it evaluates to).
* ``alpha191_120``: ``result = (-1 * (a < b).astype(float)).where(a < b,
  -1.0)`` -- the ``.where(cond, -1.0)`` call replaces the ``False``-branch
  value (``-0.0``) with ``-1.0`` while leaving the ``True``-branch value
  (already ``-1.0``) unchanged, so **every** output value, including every
  leading not-yet-warmed-up row (a NaN comparison is ``False``, which is
  exactly the branch that gets forced to ``-1.0``), collapses to the
  constant ``-1.0``. Transcribed exactly as the constant it evaluates to,
  not "fixed" into the two-branch value the surrounding GTJA formula
  clearly intended.
* ``alpha191_135``: computes an unused ``Corr(TsRank(low,8),
  TsRank(mean(volume,60),17), 5)`` and then feeds ``TsRank(low, 8)``
  itself (not that correlation) into the following ``DecayLinear`` --
  dead code in the source, so this migration does not compute the unused
  correlation at all (it has zero effect on the returned value).
* ``alpha191_141``: divides by ``amount`` with a plain ``/`` (not
  ``safe_divide``) in the source when ``"amount" in df.columns`` (always
  true here, per the schema note above) -- transcribed with the same
  plain division.
* ``alpha191_168``: computes an identical ``rank2`` expression to
  ``rank1`` and never uses it in the final result -- dead code, not
  computed here.
* ``alpha191_169``, ``alpha191_161`` (final ratio only），``alpha191_073``:
  use a plain ``/`` rather than ``safe_divide`` in the source -- transcribed
  with plain division (matches the source's own choice to not guard these
  particular divisions).
* ``jk2bt_alpha191_006``: the registered class threads a ``volume``
  parameter through its ``compute()``/helper signature and the class
  ``description`` explicitly claims a ``"* rank(volume)"`` factor, but the
  actual formula body (``_alpha191_006`` in ``jk2bt.py``) never references
  ``volume`` at all -- ``rank(volume)`` is never computed or multiplied
  in. Transcribed as the volume-independent formula the code actually
  computes, matching this project's standing "transcribe what the code
  does, not what its docstring claims" rule (see
  ``legacy_defense_vpin.py``'s ``self.name``-mismatch discussion for the
  precedent).
* ``alpha191_072``/``_140``/``_146``/``_179``/``_180``: these names'
  *textbook* GTJA formulas need a benchmark-index return series this
  project has no panel convention for (same gap ``legacy_barra.py``'s
  deferred ``beta`` family and ``legacy_defense_sector.py``'s deferred
  industry-index family document) -- but the source's own registered
  ``compute()`` bodies do **not** actually use benchmark data at all; each
  one's own comment says so explicitly (e.g. "needs BanchmarkIndex data
  ... using close price momentum as fallback") and substitutes a fully
  self-contained, close/open-only proxy formula instead. This migration
  transcribes that real, already-coded fallback (which needs nothing this
  project lacks), not the unimplemented textbook formula the name
  suggests -- the same judgment already applied to
  ``legacy_qlib_alpha158.py``'s six always-empty qlib feature names, just
  the mirror-image case (here the source substitutes real working code
  instead of returning nothing).
* ``alpha191_154``: the source's own comment says the textbook formula
  ("very complex ... nested Rank/Prod/TsMin") is not implemented and
  substitutes ``TsRank(-1*Delta(Close,5), 5)`` as a simplified momentum
  proxy -- transcribed as that real fallback.
* ``alpha191_162``/``_181``: GTJA's ``SUMAC`` (cumulative sum) operator is
  not implemented in the source; both substitute a rolling max-min of the
  mean-centered close deviation instead (the source's own comment says so)
  -- transcribed as that fallback.
* ``alpha191_032``: the source dynamically clips its 240-day sum window to
  ``min(len(df), 240)`` (a fetched-history-length guard specific to the
  reference system's per-call ``get_stock_daily(count=...)`` API, which
  this project's panel-native architecture has no equivalent of -- a
  factor here always receives however much history the caller's panel
  provides), so it is implemented as a fixed 240-day
  ``quant_core.indicators.ts_sum`` here; for any panel with at least 240
  rows of history (the only case that materially matters) the two are
  identical.
* Several names (``alpha191_034``, and any WorldQuant-style formula whose
  source clips a window to ``min(<literal>, len(df)-1)`` / ``min(<literal>,
  len(df)//k)``) use that same fetched-history-length guard purely as a
  short-input safety net, not as part of the actual formula; this
  migration always uses the literal nominal window (what any panel with
  enough history already receives from the guard as a no-op), matching
  ``alpha191_032``'s note above.

``jk2bt_alpha191_006``/``015``/``026`` aliasing
--------------------------------------------------------------------------
``jk2bt.py`` registers these three under names distinct from
``alpha191_006``/``015``/``026`` *on purpose*, with an explicit comment
warning against adding the upper-cased legacy alias (e.g. ``ALPHA191_006``)
because ``qlib_alpha.py`` already claims ``alpha191_006`` as the canonical
name for its own (different) WorldQuant Alpha191 #6 formula, and alias
lookup takes precedence over canonical-name lookup in the source registry
-- adding that alias here would silently shadow the real
``alpha191_006``. This migration follows the same rule: none of the three
``jk2bt_alpha191_*`` specs below carry any alias.

Nothing in this batch is deferred: every ``alpha191_*``/``jk2bt_alpha191_*``
name that was still a provider stub is migrated to a real, source-verified
spec.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import quant_core.indicators as qi

from .parametric import parameterized_spec
from .spec import FactorSpec

# ---------------------------------------------------------------------------
# Shared operator shims (see module docstring for what each one verifies
# against in the real source).
# ---------------------------------------------------------------------------


def _rank(series):
    """Point-in-time-safe percentile rank down one symbol's own history --
    what Alpha191's cross-sectional ``Rank`` degrades to here (see module
    docstring)."""

    return series.expanding().rank(pct=True)


def _decay(series, *, window: int):
    """``DECAYLINEAR(x, window)``: strict-warm-up linear-weight decay."""

    return qi.wma(series, window=window)


def _safe_div(a, b, *, fill_value: float = np.nan, threshold: float = 1e-12):
    """Mirrors ``analysis_v2.core.utils.safe_divide``'s Series/Series and
    Series/scalar paths: a near-zero (``|b| <= threshold``) denominator,
    and any resulting non-finite value, both become ``fill_value``."""

    if isinstance(b, pd.Series):
        b_safe = b.where(b.abs() > threshold, np.nan)
    else:
        b_arr = np.asarray(b, dtype=float)
        if b_arr.ndim == 0 and abs(float(b_arr)) <= threshold:
            return pd.Series(fill_value, index=a.index, dtype=float)
        b_safe = b
    with np.errstate(divide="ignore", invalid="ignore"):
        result = a / b_safe
    return result.where(np.isfinite(result), fill_value)


def _div0(a, b):
    """Plain division with an exactly-zero denominator mapped to NaN (no
    near-zero threshold, no other non-finite guard) -- matches
    ``jk2bt.py``'s own ``a / b.replace(0, np.nan)`` call sites exactly."""

    return a.div(b.replace(0, np.nan))


def _vwap(amount, volume):
    return _safe_div(amount, volume)


def _joint_valid_count(x, y, *, window: int):
    """Rolling count of rows where *both* ``x`` and ``y`` are non-NaN --
    the same joint-validity ``min_periods`` pandas' own
    ``.rolling(window).corr()``/``.cov()`` apply by default (masking on
    just the leading ``window - 1`` rows is insufficient whenever either
    input has NaN scattered past a fixed leading block)."""

    joint = x.notna().astype(float) * y.notna().astype(float)
    return qi.ts_count(joint, window=window, min_periods=1)


def _strict_corr(x, y, *, window: int):
    raw = qi.ts_corr(x, y, window=window)
    return raw.where(_joint_valid_count(x, y, window=window) >= window, np.nan)


def _strict_cov(x, y, *, window: int):
    raw = qi.ts_cov(x, y, window=window)
    return raw.where(_joint_valid_count(x, y, window=window) >= window, np.nan)


def _strict_ts_argmax(series, *, window: int):
    """``Ts_ArgMax`` with a strict (``min_periods=window``, based on the
    *count of valid observations*, not just row position) warm-up --
    matches the source's own ``.rolling(window).apply(...)`` default. See
    ``legacy_alpha101.py``'s identical helper for why a leading-rows-only
    mask is insufficient in general."""

    raw = qi.ts_argmax(series, window=window)
    valid_count = qi.ts_count(series.notna().astype(float), window=window, min_periods=1)
    return raw.where(valid_count >= window, np.nan)


def _strict_ts_argmin(series, *, window: int):
    raw = qi.ts_argmin(series, window=window)
    valid_count = qi.ts_count(series.notna().astype(float), window=window, min_periods=1)
    return raw.where(valid_count >= window, np.nan)


def _sma(series, *, n: int, m: int):
    return qi.sma_cn(series, n=n, m=m)


def _iif(cond, a, b):
    """Elementwise ternary, shape-preserving for both a per-symbol
    ``Series`` and a full (date x symbol) ``DataFrame`` panel: ``a`` where
    ``cond`` is True, else ``b`` -- either may be a scalar, which
    broadcasts to ``cond``'s own shape/index/columns."""

    a_full = cond * 0 + a if np.isscalar(a) else a
    b_full = cond * 0 + b if np.isscalar(b) else b
    return a_full.where(cond, b_full)


def _const_like(reference, value: float):
    """A constant-filled panel matching ``reference``'s shape/index (and
    columns, for a DataFrame panel)."""

    return reference * 0.0 + value


# ---------------------------------------------------------------------------
# alpha191_001 / alpha191_003 (identical formula in the source)
# ---------------------------------------------------------------------------


def _alpha191_001_003(close, high, low):
    """``SUM(((CLOSE=DELAY(CLOSE,1))?0:CLOSE-(CLOSE>DELAY(CLOSE,1)?
    MIN(LOW,DELAY(CLOSE,1)):MAX(HIGH,DELAY(CLOSE,1)))),6)``."""

    ref_close = qi.ref(close, periods=1)
    lower = np.minimum(low, ref_close)
    upper = np.maximum(high, ref_close)
    x = _iif(
        close == ref_close,
        0.0,
        np.where(close > ref_close, close - lower, close - upper)
)
    return qi.ts_sum(x, window=6)


def _alpha191_023(close, volume):
    ret = _safe_div(close - qi.ref(close, periods=1), qi.ref(close, periods=1))
    vol_ratio = _safe_div(volume, qi.ts_mean(volume, window=20))
    decay = _decay(vol_ratio, window=9)
    decay_rank = _rank(decay)
    inner = qi.ts_diff(close, periods=7) * (1.0 - decay_rank)
    rank_val = _rank(inner)
    sum_ret_250 = qi.ts_sum(ret, window=250)
    return -1.0 * rank_val * (1.0 + _rank(sum_ret_250))


def _alpha191_024(close, amount, volume):
    vw = _vwap(amount, volume)
    mean_close_7 = qi.ts_mean(close, window=7)
    corr_val = _strict_corr(vw, qi.ref(close, periods=5), window=230)
    # Source bug: divides the already-computed 7-day mean by 7 a second
    # time (see module docstring). Preserved exactly.
    return (mean_close_7 / 7.0 - close) + corr_val


def _alpha191_025(close):
    w1 = close.pct_change(3) * 100.0
    w2 = close.pct_change(6) * 100.0
    weights = [0.9**i for i in range(12, 0, -1)]
    return qi.weighted_ma(w1, weights=weights) + qi.weighted_ma(w2, weights=weights)


def _alpha191_026(high, low):
    hh = qi.highest(high, window=9)
    ll = qi.lowest(low, window=9)
    x = _safe_div(high - ll, hh - ll) * 100.0
    sma1 = _sma(x, n=3, m=1)
    sma2 = _sma(sma1, n=3, m=1)
    return 3.0 * sma1 - 2.0 * sma2


def _alpha191_032(close, low, volume):
    ret = _safe_div(close - qi.ref(close, periods=1), qi.ref(close, periods=1))
    tsmin_low_5 = qi.lowest(low, window=5)
    sum240 = qi.ts_sum(ret, window=240)
    sum20 = qi.ts_sum(ret, window=20)
    ret_diff = _safe_div(sum240 - sum20, 220.0)
    return (
        (-1.0 * tsmin_low_5 + qi.ref(tsmin_low_5, periods=5)) * _rank(ret_diff)
    ) * qi.ts_rank(volume, window=5)


def _alpha191_034(open_, volume):
    delta_open_1 = qi.ts_diff(open_, periods=1)
    decay_delta = _decay(delta_open_1, window=15)
    rank_decay_delta = _rank(decay_delta)
    # (open*0.65)+(open*0.35) == open (see module docstring).
    corr_vol_open = _strict_corr(volume, open_, window=17)
    decay_corr = _decay(corr_vol_open, window=7)
    rank_decay_corr = _rank(decay_corr)
    return np.minimum(rank_decay_delta, rank_decay_corr) * -1.0


def _alpha191_035(volume, amount):
    vw = _vwap(amount, volume)
    corr_val = _strict_corr(_rank(volume), _rank(vw), window=6)
    sum_corr = qi.ts_sum(corr_val, window=6)
    return _rank(qi.ts_mean(sum_corr, window=2))


def _alpha191_036(close, open_):
    ret = _safe_div(close - qi.ref(close, periods=1), qi.ref(close, periods=1))
    product = qi.ts_sum(open_, window=5) * qi.ts_sum(ret, window=5)
    return -1.0 * _rank(product - qi.ref(product, periods=10))


def _alpha191_038(close, open_, volume, amount):
    vw = _vwap(amount, volume)
    decay_delta = _decay(qi.ts_diff(close, periods=2), window=8)
    rank_decay_delta = _rank(decay_delta)
    vwap_open_blend = vw * 0.3 + open_ * 0.7
    vol_sum_37 = qi.ts_sum(qi.ts_mean(volume, window=180), window=37)
    corr_val = _strict_corr(vwap_open_blend, vol_sum_37, window=14)
    decay_corr = _decay(corr_val, window=12)
    rank_decay_corr = _rank(decay_corr)
    return (rank_decay_delta - rank_decay_corr) * -1.0


def _alpha191_043(low, volume, amount):
    vw = _vwap(amount, volume)
    vol_mean_10 = qi.ts_mean(volume, window=10)
    corr_low_vol = _strict_corr(low, vol_mean_10, window=7)
    tsrank_decay_corr = qi.ts_rank(_decay(corr_low_vol, window=6), window=4)
    tsrank_decay_delta = qi.ts_rank(
        _decay(qi.ts_diff(vw, periods=3), window=10), window=15
    )
    return tsrank_decay_corr + tsrank_decay_delta


def _alpha191_044(close, open_, volume, amount):
    vw = _vwap(amount, volume)
    price_blend = close * 0.6 + open_ * 0.4
    rank_delta = _rank(qi.ts_diff(price_blend, periods=1))
    vol_mean_150 = qi.ts_mean(volume, window=150)
    rank_corr = _rank(_strict_corr(vw, vol_mean_150, window=15))
    return rank_delta * rank_corr


def _alpha191_052(close, open_):
    abs_diff = (close - open_).abs()
    std_abs_diff = qi.ts_std(abs_diff, window=10)
    corr_close_open = _strict_corr(close, open_, window=10)
    return -1.0 * _rank(std_abs_diff + (close - open_) + corr_close_open)


def _price_range_ratio_mean(close, open_, high, low):
    """Shared body of ``alpha191_053`` and ``alpha191_134`` -- the source
    registers the same formula twice under two different names (only
    differing by whether the constant ``16`` is applied before or after
    the 20-day mean, which is the same value by linearity)."""

    d_close_1 = qi.ref(close, periods=1)
    d_open_1 = qi.ref(open_, periods=1)
    h_d_close_1 = (high - d_close_1).abs()
    l_d_close_1 = (low - d_close_1).abs()
    h_d_low_1 = (high - qi.ref(low, periods=1)).abs()
    cond1 = (h_d_close_1 > l_d_close_1) & (h_d_close_1 > h_d_low_1)
    cond2 = (l_d_close_1 > h_d_low_1) & (l_d_close_1 > h_d_close_1)
    numer = (
        close - d_close_1 + (close - open_) / 2.0 + d_close_1 - d_open_1
    ) * np.maximum(h_d_close_1, l_d_close_1)
    abs_oc_delay = (d_close_1 - d_open_1).abs()
    denom = _iif(
        cond1,
        h_d_close_1 + l_d_close_1 / 2.0 + abs_oc_delay / 4.0,
        np.where(
            cond2,
            l_d_close_1 + h_d_close_1 / 2.0 + abs_oc_delay / 4.0,
            h_d_low_1 + abs_oc_delay / 4.0,
        )
)
    return 16.0 * qi.ts_mean(_safe_div(numer, denom), window=20)


def _alpha191_054(open_, high, low, volume):
    rank_open_diff = _rank(open_ - qi.lowest(open_, window=12))
    hl2 = (high + low) / 2.0
    vol_sum_19 = qi.ts_sum(qi.ts_mean(volume, window=40), window=19)
    corr_val = _strict_corr(qi.ts_sum(hl2, window=19), vol_sum_19, window=13)
    rank_corr = _rank(corr_val) ** 5
    return (rank_open_diff < rank_corr).astype(float)


def _alpha191_058(low, volume, amount):
    vw = _vwap(amount, volume)
    rank_decay_delta = _rank(_decay(qi.ts_diff(vw, periods=1), window=12))
    vol_mean_80 = qi.ts_mean(volume, window=80)
    rank_corr = _rank(_strict_corr(low, vol_mean_80, window=8))
    rank_decay_rank = _rank(_decay(rank_corr, window=17))
    return -1.0 * np.maximum(rank_decay_delta, rank_decay_rank)


def _alpha191_061(close, volume, amount):
    vw = _vwap(amount, volume)
    corr_ranked = _strict_corr(_rank(vw), _rank(volume), window=4)
    rank_decay_corr = _rank(_decay(corr_ranked, window=4))
    vol_mean_60 = qi.ts_mean(volume, window=60)
    corr_rank_close = _strict_corr(_rank(close), _rank(vol_mean_60), window=4)
    # Source bug: elementwise max against the literal scalar 13, not a
    # 13-day rolling max -- since a correlation is bounded in [-1, 1] this
    # is always exactly 13 wherever corr_rank_close is defined (see module
    # docstring). Preserved exactly.
    max_corr = np.maximum(corr_rank_close, 13.0)
    rank_decay_max = _rank(_decay(max_corr, window=14))
    return -1.0 * np.maximum(rank_decay_corr, rank_decay_max)


def _alpha191_070(close, volume, amount):
    vw = _vwap(amount, volume)
    corr_close_vol = _strict_corr(close, volume, window=10)
    decay2 = _decay(_decay(corr_close_vol, window=16), window=4)
    tsrank_decay = qi.ts_rank(decay2, window=5)
    vol_mean_30 = qi.ts_mean(volume, window=30)
    corr_vwap_vol = _strict_corr(vw, vol_mean_30, window=4)
    rank_decay = _rank(_decay(corr_vwap_vol, window=3))
    return (tsrank_decay - rank_decay) * -1.0


def _alpha191_071(low, volume, amount):
    vw = _vwap(amount, volume)
    low_vwap = low * 0.35 + vw * 0.65
    sum_low_vwap = qi.ts_sum(low_vwap, window=20)
    sum_vol_mean = qi.ts_sum(qi.ts_mean(volume, window=40), window=20)
    rank_corr1 = _rank(_strict_corr(sum_low_vwap, sum_vol_mean, window=7))
    rank_corr2 = _rank(_strict_corr(_rank(vw), _rank(volume), window=6))
    return rank_corr1 + rank_corr2


def _alpha191_072(close):
    """Source's own comment: needs benchmark-index data; falls back to
    plain close momentum (see module docstring)."""

    return _safe_div(close - qi.ref(close, periods=1), qi.ref(close, periods=1)) * 100.0


def _alpha191_073(close, volume):
    ret = _safe_div(close, qi.ref(close, periods=1)) - 1.0
    ret_abs_vol = ret.abs() / volume
    return _safe_div(
        qi.ts_std(ret_abs_vol, window=20), qi.ts_mean(ret_abs_vol, window=20)
    )


def _alpha191_074(high, low, volume, amount):
    vw = _vwap(amount, volume)
    hl2 = (high + low) / 2.0
    value1 = hl2 + high - vw + high
    rank1 = _rank(_decay(value1, window=20))
    corr_hl2_vol = _strict_corr(hl2, qi.ts_mean(volume, window=40), window=3)
    rank2 = _rank(_decay(corr_hl2_vol, window=6))
    return np.minimum(rank1, rank2)


def _alpha191_075(high, low, close):
    tp = (high + low + close) / 3.0
    tp_ma = qi.ts_mean(tp, window=12)
    return _safe_div(tp - tp_ma, 0.015 * qi.ts_mean((close - tp_ma).abs(), window=12))


def _alpha191_080(high, volume):
    covar = _strict_cov(_rank(high), _rank(volume), window=5)
    return -1.0 * _rank(covar)


def _alpha191_082(volume, close):
    vol_ratio = _safe_div(volume, qi.ts_mean(volume, window=20))
    tsrank_vol = qi.ts_rank(vol_ratio, window=20)
    tsrank_delta = qi.ts_rank(-1.0 * qi.ts_diff(close, periods=7), window=8)
    return tsrank_vol * tsrank_delta


def _alpha191_083(close):
    d_close_20 = qi.ref(close, periods=20)
    d_close_10 = qi.ref(close, periods=10)
    slope1 = _safe_div(d_close_20 - d_close_10, 10.0)
    slope2 = _safe_div(d_close_10 - close, 10.0)
    slope_diff = slope1 - slope2
    fallback = -1.0 * (close - qi.ref(close, periods=1))
    return _iif(
        slope_diff > 0.25,
        -1.0,
        np.where(slope_diff < 0.0, 1.0, fallback)
)


def _alpha191_087(volume, amount):
    vw = _vwap(amount, volume)
    return _rank(_strict_corr(vw, volume, window=5)) * -1.0


def _alpha191_088(close, volume, low):
    rank_diff = _rank(close - qi.highest(close, window=5))
    rank_corr = _rank(_strict_corr(qi.ts_mean(volume, window=40), low, window=5))
    return rank_diff * rank_corr * -1.0


def _alpha191_089(close, volume, amount):
    vw = _vwap(amount, volume)
    price_blend = close * 0.35 + vw * 0.65
    rank_decay = _rank(_decay(qi.ts_diff(price_blend, periods=2), window=3))
    vol_mean_180 = qi.ts_mean(volume, window=180)
    abs_corr = _strict_corr(vol_mean_180, close, window=13).abs()
    tsrank_decay = qi.ts_rank(_decay(abs_corr, window=5), window=15)
    return -1.0 * np.maximum(rank_decay, tsrank_decay)


def _alpha191_090(open_, low):
    cond = open_ >= qi.ref(open_, periods=1)
    gap = _iif(
        cond,
        0.0,
        np.maximum(open_ - low, open_ - qi.ref(open_, periods=1))
)
    return qi.ts_sum(gap, window=20)


def _alpha191_095(close):
    avg_close_100 = qi.ts_mean(close, window=100)
    delta_avg = qi.ts_diff(avg_close_100, periods=100)
    d_close_100 = qi.ref(close, periods=100)
    cond = _safe_div(delta_avg, d_close_100) < 0.05
    ts_min_close_100 = qi.lowest(close, window=100)
    return _iif(
        cond,
        -1.0 * (close - ts_min_close_100),
        -1.0 * qi.ts_diff(close, periods=3)
)


def _alpha191_096(close, volume):
    covar = _strict_cov(_rank(close), _rank(volume), window=5)
    return -1.0 * _rank(covar)


def _alpha191_098(close, high, volume, amount):
    vw = _vwap(amount, volume)
    vol_sum_37 = qi.ts_sum(qi.ts_mean(volume, window=30), window=37)
    rank1 = _rank(_strict_corr(close, vol_sum_37, window=15))
    high_vwap_blend = high * 0.1 + vw * 0.9
    rank2 = _rank(_strict_corr(_rank(high_vwap_blend), _rank(volume), window=11))
    return _iif(rank1 < rank2, -1.0, 1.0
)


def _alpha191_101(high, volume, close):
    delta_corr = qi.ts_diff(_strict_corr(high, volume, window=5), periods=5)
    rank_std = _rank(qi.ts_std(close, window=20))
    return -1.0 * delta_corr * rank_std


def _alpha191_102(open_, volume):
    return -1.0 * _strict_corr(_rank(open_), _rank(volume), window=10)


def _alpha191_104(open_, high, close, low):
    rank1 = -1.0 * _rank(open_ - qi.ref(high, periods=1))
    rank2 = _rank(open_ - qi.ref(close, periods=1))
    rank3 = _rank(open_ - qi.ref(low, periods=1))
    return rank1 * rank2 * rank3


def _alpha191_105(high, volume, amount):
    vw = _vwap(amount, volume)
    rank1 = _rank(high - qi.lowest(high, window=2))
    vol_mean_120 = qi.ts_mean(volume, window=120)
    rank2 = _rank(_strict_corr(vw, vol_mean_120, window=6))
    return -1.0 * (rank1**rank2)


def _alpha191_106(high, low):
    hl_range = high - low
    sma1 = _sma(hl_range, n=10, m=2)
    return _safe_div(sma1, _sma(sma1, n=10, m=2))


def _alpha191_107(high, low, close):
    d_close_1 = qi.ref(close, periods=1)
    upper = np.maximum(high - d_close_1, 0.0)
    lower = np.maximum(d_close_1 - low, 0.0)
    return _safe_div(qi.ts_sum(upper, window=20), qi.ts_sum(lower, window=20)) * 100.0


def _alpha191_108(high, low, close, volume):
    pv_change = _safe_div((close - low) - (high - close), high - low) * volume
    return _sma(pv_change, n=11, m=2) - _sma(pv_change, n=4, m=2)


def _alpha191_109(close):
    close_diff = close - qi.ref(close, periods=1)
    pos_diff = close_diff.clip(lower=0.0)
    neg_diff = (-close_diff).clip(lower=0.0)
    sum_pos = qi.ts_sum(pos_diff, window=12)
    sum_neg = qi.ts_sum(neg_diff, window=12)
    return _safe_div(sum_pos - sum_neg, sum_pos + sum_neg) * 100.0


def _alpha191_110(close, volume):
    avg_sum = _safe_div(qi.ts_sum(qi.ref(close, periods=5), window=20), 20.0)
    rank_avg = _rank(avg_sum)
    corr1 = _strict_corr(close, volume, window=2)
    corr2 = _strict_corr(
        qi.ts_sum(close, window=5), qi.ts_sum(close, window=20), window=2
    )
    return -1.0 * rank_avg * corr1 * _rank(corr2)


def _alpha191_111(high, low, close, volume, amount):
    vw = _vwap(amount, volume)
    avg_close_5 = _safe_div(qi.ts_sum(close, window=5), 5.0)
    hl_ratio = _safe_div(high - low, avg_close_5)
    rank_delta = _rank(qi.ts_diff(hl_ratio, periods=2))
    numerator = rank_delta * _rank(volume)
    denominator = _safe_div(hl_ratio, vw - close)
    return _safe_div(numerator, denominator)


def _alpha191_112(high, close, low, volume):
    high_close_blend = high * 0.9 + close * 0.1
    vol_mean_30 = qi.ts_mean(volume, window=30)
    rank_corr1 = _rank(_strict_corr(high_close_blend, vol_mean_30, window=10))
    hl2 = (high + low) / 2.0
    tsrank_hl2 = qi.ts_rank(hl2, window=4)
    tsrank_vol = qi.ts_rank(volume, window=10)
    rank_corr2 = _rank(_strict_corr(tsrank_hl2, tsrank_vol, window=7))
    return rank_corr1**rank_corr2


def _alpha191_113(close):
    """``REGBETA(Close, SEQUENCE(20), 20)``: rolling 20-day OLS slope of
    close against ``1..20``, recomputed fresh from each trailing window --
    exactly ``quant_core.indicators.ts_slope`` (see module docstring)."""

    return qi.ts_slope(close, window=20)


def _alpha191_114(close, high, low, volume):
    tsrank_vol = qi.ts_rank(volume, window=32)
    tsrank_chl = qi.ts_rank(close + high - low, window=16)
    ret = _safe_div(close - qi.ref(close, periods=1), qi.ref(close, periods=1))
    tsrank_ret = qi.ts_rank(ret, window=32)
    return tsrank_vol * (1.0 - tsrank_chl) * (1.0 - tsrank_ret)


def _alpha191_116(open_, volume, amount):
    vw = _vwap(amount, volume)
    vol_sum_26 = qi.ts_sum(qi.ts_mean(volume, window=5), window=26)
    rank1 = _rank(_decay(_strict_corr(vw, vol_sum_26, window=5), window=7))
    rank_open = _rank(open_)
    rank_vol_mean = _rank(qi.ts_mean(volume, window=15))
    corr_rank = _strict_corr(rank_open, rank_vol_mean, window=21)
    tsrank_corr = qi.ts_rank(corr_rank, window=9)
    rank2 = _rank(_decay(tsrank_corr, window=7))
    return rank1 - rank2


def _alpha191_118(volume, amount):
    vw = _vwap(amount, volume)
    rank_vw_min = _rank(vw - qi.lowest(vw, window=12))
    corr1 = _strict_corr(
        qi.ts_rank(vw, window=20), qi.ts_rank(qi.ts_mean(volume, window=60), window=2), window=18
    )
    return -1.0 * (rank_vw_min ** qi.ts_rank(corr1, window=3))


def _alpha191_119(close):
    log_close = np.log(close)
    triple_sma = _sma(_sma(_sma(log_close, n=13, m=2), n=13, m=2), n=13, m=2)
    return triple_sma - qi.ref(triple_sma, periods=1)


def _alpha191_120(open_, high, low, volume):
    """Source bug: the boolean-vs-constant ``.where`` chain collapses to
    the constant ``-1.0`` everywhere (see module docstring). Transcribed
    as that constant, over the same index the source's own inputs are
    defined on (they are always defined for a dense daily panel, so this
    is unconditionally ``-1.0``)."""

    del high, low, volume  # only open_'s shape is needed; see docstring
    return _const_like(open_, -1.0)


def _alpha191_121(close, amount, volume):
    vw = _vwap(amount, volume)
    rank_max = _rank(qi.highest(close, window=30))
    decay_rank = _decay(rank_max, window=2)
    return _safe_div(close - vw, decay_rank)


def _alpha191_122(close, volume, amount):
    vw = _vwap(amount, volume)
    vol_mean_80 = qi.ts_mean(volume, window=80)
    rank1 = _rank(_decay(_strict_corr(vw, vol_mean_80, window=17), window=20))
    price_blend = close * 0.5 + vw * 0.5
    rank2 = _rank(_decay(qi.ts_diff(price_blend, periods=3), window=16))
    return _safe_div(rank1, rank2)


def _alpha191_124(close):
    max_close_12 = qi.highest(close, window=12)
    pct_change = _safe_div(close - max_close_12, max_close_12) * 100.0
    return np.sqrt(qi.ts_mean(pct_change**2, window=12))


def _alpha191_125(high, low, close, volume):
    tp = (high + low + close) / 3.0
    tp_d1 = qi.ref(tp, periods=1)
    tp_vol_up = _iif(tp > tp_d1, tp * volume, 0.0
)
    tp_vol_down = _iif(tp < tp_d1, tp * volume, 0.0
)
    sum_up = qi.ts_sum(tp_vol_up, window=14)
    sum_down = qi.ts_sum(tp_vol_down, window=14)
    return 100.0 - _safe_div(100.0, 1.0 + _safe_div(sum_up, sum_down))


def _alpha191_127(high, low, volume, amount):
    vw = _vwap(amount, volume)
    hl2 = (high + low) / 2.0
    corr1 = _strict_corr(hl2, qi.ts_mean(volume, window=40), window=9)
    rank1 = _rank(_decay(corr1, window=10))
    corr2 = _strict_corr(_rank(vw), _rank(volume), window=7)
    rank2 = _rank(_decay(corr2, window=3))
    return _safe_div(rank1, rank2)


def _alpha191_128(close, volume, amount):
    vw = _vwap(amount, volume)
    rank_delta = _rank(qi.ts_diff(vw, periods=1))
    vol_mean_50 = qi.ts_mean(volume, window=50)
    tsrank_corr = qi.ts_rank(_strict_corr(close, vol_mean_50, window=18), window=18)
    return rank_delta**tsrank_corr


def _alpha191_130(high, low):
    days_since_high = _strict_ts_argmax(high, window=20)
    days_since_low = _strict_ts_argmin(low, window=20)
    return (
        _safe_div(20.0 - days_since_high, 20.0) * 100.0
        - _safe_div(20.0 - days_since_low, 20.0) * 100.0
    )


def _alpha191_132(close):
    close_ratio = _safe_div(close, qi.ref(close, periods=20))
    return -1.0 * _sma(qi.ref(close_ratio, periods=1), n=20, m=1)


def _alpha191_133(close, open_, volume):
    ret = _safe_div(close - qi.ref(close, periods=1), qi.ref(close, periods=1))
    ret_delta = qi.ts_diff(ret, periods=3)
    return -1.0 * _rank(ret_delta) * _strict_corr(open_, volume, window=10)


def _alpha191_135(low, volume, amount):
    vw = _vwap(amount, volume)
    low_blend = low * 0.7 + vw * 0.3
    rank1 = _rank(_decay(qi.ts_diff(low_blend, periods=3), window=20))
    tsrank_low = qi.ts_rank(low, window=8)
    # Source bug: computes an unused Corr(TsRank(low,8),
    # TsRank(mean(volume,60),17), 5) and feeds tsrank_low itself (not that
    # correlation) into the following DecayLinear -- see module docstring.
    # Not computed here since it has zero effect on the output.
    tsrank2 = qi.ts_rank(_decay(tsrank_low, window=16), window=7)
    return (rank1 - tsrank2) * -1.0


def _alpha191_137(open_, low, high, close, volume):
    value = (_rank(open_) + _rank(low)) - (_rank(high) + _rank(close))
    rank_dec1 = _rank(_decay(value, window=8))
    tsrank_close = qi.ts_rank(close, window=8)
    tsrank_vol = qi.ts_rank(qi.ts_mean(volume, window=60), window=20)
    corr_ts = _strict_corr(tsrank_close, tsrank_vol, window=8)
    tsrank2 = qi.ts_rank(_decay(corr_ts, window=7), window=3)
    return np.minimum(rank_dec1, tsrank2)


def _alpha191_139(close, volume):
    tsrank_close = qi.ts_rank(close, window=10)
    delta_close = qi.ts_diff(qi.ts_diff(close, periods=1), periods=1)
    vol_ratio = _safe_div(volume, qi.ts_mean(volume, window=20))
    ts_rank_vol = qi.ts_rank(vol_ratio, window=5)
    return -1.0 * _rank(tsrank_close) * _rank(delta_close) * _rank(ts_rank_vol)


def _alpha191_140(close):
    """Source's own comment: "Has SELF reference" (the textbook formula
    is self-referential and not implemented); falls back to plain close
    momentum (see module docstring)."""

    return _safe_div(close - qi.ref(close, periods=1), qi.ref(close, periods=1))


def _alpha191_141(close, amount):
    ret_abs = (_safe_div(close, qi.ref(close, periods=1)) - 1.0).abs()
    ret_abs_vol = ret_abs / amount
    cond = close < qi.ref(close, periods=1)
    sum_cond = qi.ts_sum(ret_abs_vol.where(cond, 0.0), window=20)
    count_cond = qi.ts_sum(cond.astype(float), window=20)
    return _safe_div(sum_cond, count_cond) * 100.0


def _alpha191_143(close):
    ret = _safe_div(close - qi.ref(close, periods=1), qi.ref(close, periods=1))
    sma_ret = _sma(ret, n=61, m=2)
    diff = ret - sma_ret
    mean_diff = qi.ts_mean(diff, window=20)
    numerator = diff - mean_diff
    denominator = np.sqrt(qi.ts_mean(numerator**2, window=60))
    return _safe_div(mean_diff * numerator, denominator)


def _alpha191_144(close):
    """``REGBETA(MEAN(Close,12), SEQUENCE(12), 12)`` -- same construction
    as ``alpha191_113`` (see its docstring) applied to a 12-day mean of
    close instead of raw close."""

    return qi.ts_slope(qi.ts_mean(close, window=12), window=12)


def _alpha191_145(open_, volume, amount):
    rank1 = _rank(open_ - qi.lowest(open_, window=14))
    vol_sum_9 = qi.ts_sum(qi.ts_mean(volume, window=60), window=9)
    rank2 = _rank(_strict_corr(open_, vol_sum_9, window=6))
    return _iif(rank2 < rank1, -1.0, 1.0
)


def _alpha191_146(close):
    """Source's own comment: needs benchmark-index regression; falls back
    to plain close momentum (see module docstring)."""

    return _safe_div(close - qi.ref(close, periods=1), qi.ref(close, periods=1)) * 100.0


def _alpha191_149(close):
    close_ratio = _safe_div(close, qi.ref(close, periods=9))
    sma1 = _sma(qi.ref(close_ratio, periods=1), n=9, m=1)
    mean_diff = qi.ts_mean(qi.ref(sma1, periods=12), window=12) - qi.ts_mean(
        qi.ref(sma1, periods=1), window=26
    )
    return _sma(mean_diff, n=9, m=1)


def _alpha191_151(volume, amount):
    vw = _vwap(amount, volume)
    vwap_min_diff = vw - qi.lowest(vw, window=16)
    corr_val = _strict_corr(vw, qi.ts_mean(volume, window=180), window=18)
    return (vwap_min_diff < corr_val).astype(float)


def _alpha191_153(open_, low, volume, amount):
    vw = _vwap(amount, volume)
    rank1 = _rank(_decay(qi.ts_diff(vw, periods=5), window=3))
    price_blend = open_ * 0.15 + low * 0.85
    pct_change = _safe_div(qi.ts_diff(price_blend, periods=2), price_blend) - 1.0
    rank2 = _rank(_decay(pct_change, window=3))
    return np.maximum(rank1, rank2) - 1.0


def _alpha191_154(close):
    """Source's own comment: the textbook nested Rank/Prod/TsMin formula
    is "very complex", not implemented; falls back to a simplified
    momentum proxy (see module docstring)."""

    return qi.ts_rank(-1.0 * qi.ts_diff(close, periods=5), window=5)


def _alpha191_156(high, low, close):
    min_low_dc = qi.ref(low, periods=1)  # ts_min(low,1).shift(1) == delay(low,1)
    max_high_dc = qi.ref(high, periods=1)
    range1 = max_high_dc - min_low_dc
    val1 = _safe_div(close - min_low_dc, range1) * 1224.0
    val2 = (
        _safe_div(close - qi.ts_sum(min_low_dc, window=12) / 12.0, qi.ts_sum(range1, window=12) / 12.0)
        * 624.0
    )
    val3 = (
        _safe_div(close - qi.ts_sum(min_low_dc, window=24) / 24.0, qi.ts_sum(range1, window=24) / 24.0)
        * 624.0
    )
    return _safe_div(val1 + val2 + val3, 100.0)


def _alpha191_157(close):
    cond = close <= qi.ref(close, periods=1)
    downside_std = _iif(cond, qi.ts_std(close, window=20), 0.0
)
    return _sma(downside_std, n=20, m=1)


def _alpha191_159(close):
    delta_c = close - qi.ref(close, periods=1)
    rsi12 = (
        _safe_div(_sma(np.maximum(0.0, delta_c), n=12, m=1), _sma(delta_c.abs(), n=12, m=1))
        * 100.0
    )
    rsi_min = qi.lowest(rsi12, window=12)
    rsi_max = qi.highest(rsi12, window=12)
    return _safe_div(rsi12 - rsi_min, rsi_max - rsi_min)


def _alpha191_160(close, high, volume, amount):
    vw = _vwap(amount, volume)
    ret = _safe_div(close - qi.ref(close, periods=1), qi.ref(close, periods=1))
    return _rank((-1.0 * ret) * qi.ts_mean(volume, window=20) * vw * (high - close))


def _alpha191_161(close, high, low):
    delta_c = close - qi.ref(close, periods=1)
    cond = close > qi.ref(close, periods=1)
    inv_ret = _iif(cond, _safe_div(1.0, delta_c), 1.0
)
    # Final ratio uses a plain "/" in the source, not safe_divide (see
    # module docstring).
    return _sma((inv_ret - qi.lowest(inv_ret, window=12)) / (high - low) * 100.0, n=13, m=2)


def _alpha191_162(close):
    """GTJA's ``SUMAC`` operator is not implemented in the source; falls
    back to a rolling max-min of the mean-centered deviation (see module
    docstring)."""

    close_dev = close - qi.ts_mean(close, window=48)
    return _safe_div(
        qi.highest(close_dev, window=48) - qi.lowest(close_dev, window=48),
        qi.ts_std(close, window=48),
    )


def _alpha191_163(close):
    ret = _safe_div(close, qi.ref(close, periods=1)) - 1.0
    diff = ret - qi.ts_mean(ret, window=20)
    numerator = -20.0 * (19.0**1.5) * qi.ts_sum(diff, window=20)
    denominator = 19.0 * 18.0 * (qi.ts_sum(ret**2, window=20) ** 1.5)
    return _safe_div(numerator, denominator)


def _alpha191_167(close):
    sma_pc = _sma(close - qi.ref(close, periods=1), n=9, m=1)
    delay_sma = qi.ref(sma_pc, periods=1)
    mean_diff = qi.ts_mean(qi.ref(delay_sma, periods=12), window=12) - qi.ts_mean(
        qi.ref(delay_sma, periods=1), window=26
    )
    return _sma(mean_diff, n=10, m=1)


def _alpha191_168(close, high, volume, amount):
    vw = _vwap(amount, volume)
    rank1 = _rank(_safe_div(1.0, close)) * volume / qi.ts_mean(volume, window=20)
    high_rank = high * _rank(high - close)
    sum_high_5 = qi.ts_sum(high, window=5) / 5.0
    return rank1 * _safe_div(high_rank, sum_high_5) - _rank(vw - qi.ref(vw, periods=5))


def _alpha191_169(close, open_, high, low):
    """Plain division in the source, not safe_divide (see module
    docstring)."""

    return -1.0 * (low - close) * (open_**5) / ((close - high) * (close**5))


def _alpha191_170(high, low, close):
    d_high = high - qi.ref(high, periods=1)
    d_low = low - qi.ref(low, periods=1)
    close_d1 = qi.ref(close, periods=1)
    tr = np.maximum(high - low, np.maximum((high - close_d1).abs(), (low - close_d1).abs()))
    ld = np.maximum(d_high - d_low, 0.0)
    hd = np.maximum(d_low - d_high, 0.0)
    cond_up = (ld > 0.0) & (ld > hd)
    cond_down = (hd > 0.0) & (hd > ld)
    val_up = _iif(cond_up, ld * 100.0 / (tr + 1e-10), 0.0
)
    val_down = _iif(cond_down, hd * 100.0 / (tr + 1e-10), 0.0
)
    diff = qi.ts_mean(val_up - val_down, window=6)
    return qi.ts_mean(diff.abs(), window=6)


def _alpha191_171(close):
    log_close = np.log(close)
    ema1 = _sma(close, n=13, m=2)
    ema2 = _sma(ema1, n=13, m=2)
    ema3 = _sma(_sma(log_close, n=13, m=2), n=13, m=2)
    return 3.0 * ema1 - 2.0 * ema2 + ema3


def _alpha191_172(close):
    cond = close > qi.ref(close, periods=1)
    upside_std = _iif(cond, qi.ts_std(close, window=20), 0.0
)
    return _sma(upside_std, n=20, m=1)


def _alpha191_174(close, high, low, volume):
    stoch = _safe_div(close - qi.lowest(low, window=12), qi.highest(high, window=12) - qi.lowest(low, window=12))
    return _strict_corr(_rank(stoch), _rank(volume), window=6)


def _alpha191_177(low, volume, amount):
    vw = _vwap(amount, volume)
    left = _rank(_strict_corr(vw, volume, window=4))
    right = _rank(_strict_corr(_rank(low), _rank(qi.ts_mean(volume, window=50)), window=12))
    return left * right


def _alpha191_178(close, volume):
    cond = qi.ts_mean(volume, window=20) < volume
    delta_close = qi.ts_diff(close, periods=7)
    tsr = qi.ts_rank(delta_close.abs(), window=60) * np.sign(delta_close)
    return _iif(cond, -1.0 * tsr, -1.0 * volume
)


def _alpha191_179(close):
    """Source's own comment: needs benchmark-relative data; falls back to
    plain close-return variance (see module docstring)."""

    ret = _safe_div(close - qi.ref(close, periods=1), qi.ref(close, periods=1))
    ret_dev = ret - qi.ts_mean(ret, window=20)
    return qi.ts_mean(ret_dev**2, window=20)


def _alpha191_180(close, open_):
    """Source's own comment: needs benchmark alignment; falls back to a
    close/open directional-consistency count (see module docstring)."""

    cond = ((close > open_) & (close > qi.ref(close, periods=1))) | (
        (close < open_) & (close < qi.ref(close, periods=1))
    )
    return qi.ts_mean(cond.astype(float), window=20) * 100.0


def _alpha191_181(close):
    """GTJA's ``SUMAC`` operator is not implemented in the source; falls
    back to a rolling max-min of the mean-centered deviation (see module
    docstring, same fallback shape as ``alpha191_162``)."""

    diff = close - qi.ts_mean(close, window=24)
    sumac_val = qi.ts_sum(diff, window=24)
    return _safe_div(
        qi.highest(sumac_val, window=24) - qi.lowest(sumac_val, window=24),
        qi.ts_std(close, window=24),
    )


def _alpha191_182(close, open_):
    oc_diff = open_ - close
    corr_val = _strict_corr(qi.ref(oc_diff, periods=1), close, window=200)
    return _rank(corr_val) + _rank(oc_diff)


def _alpha191_183(close):
    delta_c = close - qi.ref(close, periods=1)
    pos_ret = _iif(delta_c > 0.0, delta_c, 0.0
)
    sum_pos = qi.ts_sum(pos_ret, window=20)
    ratio = _safe_div(pos_ret, sum_pos)
    return qi.ts_sum((ratio > 0.5).astype(float), window=20) / 20.0


def _alpha191_185(close, high, low):
    """Source's own comment: "Complex Chande momentum formula
    (simplified)"; the actual body is a plain 14-day average true range
    (see module docstring)."""

    prev_close = qi.ref(close, periods=1)
    hl = high - low
    hpcc = (prev_close - high).abs()
    lpcc = (prev_close - low).abs()
    tr = np.maximum(np.maximum(hl, hpcc), lpcc)
    return qi.ts_mean(tr, window=14)


def _alpha191_189(close):
    ret = _safe_div(close - qi.ref(close, periods=1), qi.ref(close, periods=1))
    return np.log(qi.ts_mean(ret.abs(), window=20))


def _jk2bt_alpha191_006(close, open_):
    """``jk2bt_alpha191_006``: ``(open - MEAN(close, 5)) / close * -1`` --
    the source's own ``volume`` parameter is unused dead code (see module
    docstring)."""

    return _div0(open_ - qi.ts_mean(close, window=5), close) * -1.0


def _jk2bt_alpha191_015(close, high, volume):
    """``jk2bt_alpha191_015``: ``(high / close - 1) * rank(volume)``."""

    return (_div0(high, close) - 1.0) * _rank(volume)


def _jk2bt_alpha191_026(close, volume):
    """``jk2bt_alpha191_026``: ``(SUM(close,5) - SUM(DELAY(close,1),5)) *
    rank(SUM(volume,20)) * -1``."""

    mom = qi.ts_sum(close, window=5) - qi.ts_sum(qi.ref(close, periods=1), window=5)
    return mom * _rank(qi.ts_sum(volume, window=20)) * -1.0


# ---------------------------------------------------------------------------
# Panel key shorthands
# ---------------------------------------------------------------------------

_C = {"close": "daily.close"}
_CH = {"close": "daily.close", "high": "daily.high"}
_CHL = {"close": "daily.close", "high": "daily.high", "low": "daily.low"}
_CO = {"close": "daily.close", "open_": "daily.open"}
_CV = {"close": "daily.close", "volume": "daily.volume"}
_CVA = {"close": "daily.close", "volume": "daily.volume", "amount": "daily.amount"}
_HL = {"high": "daily.high", "low": "daily.low"}
_HV = {"high": "daily.high", "volume": "daily.volume"}
_HVA = {"high": "daily.high", "volume": "daily.volume", "amount": "daily.amount"}
_HLV = {"high": "daily.high", "low": "daily.low", "volume": "daily.volume"}
_LVA = {"low": "daily.low", "volume": "daily.volume", "amount": "daily.amount"}
_OV = {"open_": "daily.open", "volume": "daily.volume"}
_OVA = {"open_": "daily.open", "volume": "daily.volume", "amount": "daily.amount"}
_VA = {"volume": "daily.volume", "amount": "daily.amount"}

ALPHA191_FACTORS: tuple[FactorSpec, ...] = (
    parameterized_spec(
        name="alpha191_001", function=_alpha191_001_003, inputs=_CHL,
        lookback=7, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_003", function=_alpha191_001_003, inputs=_CHL,
        lookback=7, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_023", function=_alpha191_023, inputs=_CV,
        lookback=260, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_024", function=_alpha191_024, inputs=_CVA,
        lookback=240, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_025", function=_alpha191_025, inputs=_C,
        lookback=18, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_026", function=_alpha191_026, inputs=_HL,
        lookback=15, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_032", function=_alpha191_032,
        inputs={"close": "daily.close", "low": "daily.low", "volume": "daily.volume"},
        lookback=245, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_034", function=_alpha191_034, inputs=_OV,
        lookback=25, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_035", function=_alpha191_035, inputs=_VA,
        lookback=15, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_036", function=_alpha191_036, inputs=_CO,
        lookback=16, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_038", function=_alpha191_038,
        inputs={**_CO, **_VA}, lookback=220, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_043", function=_alpha191_043, inputs=_LVA,
        lookback=40, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_044", function=_alpha191_044,
        inputs={**_CO, **_VA}, lookback=165, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_052", function=_alpha191_052, inputs=_CO,
        lookback=10, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_053", function=_price_range_ratio_mean,
        inputs={**_CO, **_HL}, lookback=22, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_054", function=_alpha191_054,
        inputs={"open_": "daily.open", **_HLV}, lookback=60, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_058", function=_alpha191_058, inputs=_LVA,
        lookback=100, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_061", function=_alpha191_061,
        inputs={**_CV, "amount": "daily.amount"}, lookback=80, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_070", function=_alpha191_070, inputs=_CVA,
        lookback=65, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_071", function=_alpha191_071, inputs=_LVA,
        lookback=67, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_072", function=_alpha191_072, inputs=_C,
        lookback=1, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_073", function=_alpha191_073, inputs=_CV,
        lookback=21, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_074", function=_alpha191_074, inputs={**_HL, **_VA},
        lookback=60, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_075", function=_alpha191_075, inputs=_CHL,
        lookback=24, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_080", function=_alpha191_080, inputs=_HV,
        lookback=5, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_082", function=_alpha191_082, inputs=_CV,
        lookback=28, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_083", function=_alpha191_083, inputs=_C,
        lookback=21, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_087", function=_alpha191_087, inputs=_VA,
        lookback=5, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_088", function=_alpha191_088,
        inputs={"close": "daily.close", "volume": "daily.volume", "low": "daily.low"},
        lookback=45, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_089", function=_alpha191_089, inputs=_CVA,
        lookback=200, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_090", function=_alpha191_090,
        inputs={"open_": "daily.open", "low": "daily.low"},
        lookback=21, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_095", function=_alpha191_095, inputs=_C,
        lookback=200, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_096", function=_alpha191_096, inputs=_CV,
        lookback=5, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_098", function=_alpha191_098,
        inputs={**_CH, **_VA}, lookback=82, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_101", function=_alpha191_101, inputs={**_HV, "close": "daily.close"},
        lookback=25, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_102", function=_alpha191_102, inputs=_OV,
        lookback=10, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_104", function=_alpha191_104,
        inputs={"open_": "daily.open", **_CHL}, lookback=1, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_105", function=_alpha191_105, inputs=_HVA,
        lookback=126, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_106", function=_alpha191_106, inputs=_HL,
        lookback=20, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_107", function=_alpha191_107, inputs=_CHL,
        lookback=21, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_108", function=_alpha191_108,
        inputs={**_CHL, "volume": "daily.volume"}, lookback=15, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_109", function=_alpha191_109, inputs=_C,
        lookback=13, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_110", function=_alpha191_110, inputs=_CV,
        lookback=25, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_111", function=_alpha191_111,
        inputs={**_CHL, **_VA}, lookback=7, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_112", function=_alpha191_112, inputs={**_HLV, "close": "daily.close"},
        lookback=40, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_113", function=_alpha191_113, inputs=_C,
        lookback=20, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_114", function=_alpha191_114, inputs={**_CHL, "volume": "daily.volume"},
        lookback=32, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_116", function=_alpha191_116, inputs=_OVA,
        lookback=38, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_118", function=_alpha191_118, inputs=_VA,
        lookback=80, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_119", function=_alpha191_119, inputs=_C,
        lookback=40, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_120", function=_alpha191_120,
        inputs={"open_": "daily.open", **_HLV}, lookback=0, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_121", function=_alpha191_121, inputs=_CVA,
        lookback=32, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_122", function=_alpha191_122, inputs=_CVA,
        lookback=117, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_124", function=_alpha191_124, inputs=_C,
        lookback=24, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_125", function=_alpha191_125,
        inputs={**_CHL, "volume": "daily.volume"}, lookback=15, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_127", function=_alpha191_127, inputs={**_HL, **_VA},
        lookback=59, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_128", function=_alpha191_128, inputs=_CVA,
        lookback=68, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_130", function=_alpha191_130, inputs=_HL,
        lookback=20, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_132", function=_alpha191_132, inputs=_C,
        lookback=21, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_133", function=_alpha191_133,
        inputs={"close": "daily.close", "open_": "daily.open", "volume": "daily.volume"},
        lookback=14, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_134", function=_price_range_ratio_mean,
        inputs={**_CO, **_HL}, lookback=22, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_135", function=_alpha191_135, inputs=_LVA,
        lookback=78, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_137", function=_alpha191_137,
        inputs={"open_": "daily.open", "close": "daily.close", **_HLV}, lookback=95, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_139", function=_alpha191_139, inputs=_CV,
        lookback=30, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_140", function=_alpha191_140, inputs=_C,
        lookback=1, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_141", function=_alpha191_141,
        inputs={"close": "daily.close", "amount": "daily.amount"},
        lookback=21, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_143", function=_alpha191_143, inputs=_C,
        lookback=81, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_144", function=_alpha191_144, inputs=_C,
        lookback=24, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_145", function=_alpha191_145, inputs=_OVA,
        lookback=69, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_146", function=_alpha191_146, inputs=_C,
        lookback=1, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_149", function=_alpha191_149, inputs=_C,
        lookback=48, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_151", function=_alpha191_151, inputs=_VA,
        lookback=198, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_153", function=_alpha191_153, inputs={**_OVA, "low": "daily.low"},
        lookback=10, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_154", function=_alpha191_154, inputs=_C,
        lookback=10, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_156", function=_alpha191_156, inputs=_CHL,
        lookback=25, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_157", function=_alpha191_157, inputs=_C,
        lookback=21, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_159", function=_alpha191_159, inputs=_C,
        lookback=24, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_160", function=_alpha191_160, inputs={**_CH, **_VA},
        lookback=20, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_161", function=_alpha191_161, inputs=_CHL,
        lookback=26, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_162", function=_alpha191_162, inputs=_C,
        lookback=96, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_163", function=_alpha191_163, inputs=_C,
        lookback=21, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_167", function=_alpha191_167, inputs=_C,
        lookback=48, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_168", function=_alpha191_168, inputs={**_CH, **_VA},
        lookback=20, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_169", function=_alpha191_169,
        inputs={"open_": "daily.open", **_CHL}, lookback=0, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_170", function=_alpha191_170, inputs=_CHL,
        lookback=12, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_171", function=_alpha191_171, inputs=_C,
        lookback=40, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_172", function=_alpha191_172, inputs=_C,
        lookback=21, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_174", function=_alpha191_174, inputs={**_HLV, "close": "daily.close"},
        lookback=18, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_177", function=_alpha191_177, inputs=_LVA,
        lookback=62, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_178", function=_alpha191_178, inputs=_CV,
        lookback=67, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_179", function=_alpha191_179, inputs=_C,
        lookback=40, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_180", function=_alpha191_180, inputs=_CO,
        lookback=21, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_181", function=_alpha191_181, inputs=_C,
        lookback=48, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_182", function=_alpha191_182, inputs=_CO,
        lookback=201, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_183", function=_alpha191_183, inputs=_C,
        lookback=40, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_185", function=_alpha191_185, inputs=_CHL,
        lookback=15, category="alpha191",
    ),
    parameterized_spec(
        name="alpha191_189", function=_alpha191_189, inputs=_C,
        lookback=21, category="alpha191",
    ),
    parameterized_spec(
        name="jk2bt_alpha191_006", function=_jk2bt_alpha191_006, inputs=_CO,
        lookback=6, category="alpha191",
    ),
    parameterized_spec(
        name="jk2bt_alpha191_015", function=_jk2bt_alpha191_015,
        inputs={"close": "daily.close", "high": "daily.high", "volume": "daily.volume"},
        lookback=1, category="alpha191",
    ),
    parameterized_spec(
        name="jk2bt_alpha191_026", function=_jk2bt_alpha191_026, inputs=_CV,
        lookback=25, category="alpha191",
    ),
)

__all__ = ["ALPHA191_FACTORS"]
