"""Alpha101 factor family, remaining provider stubs (batch 8, part 1 of 2).

Source: ``analysis_v2/factors/qlib_alpha.py``'s ``Alpha101_001``/
``Alpha101_021`` classes -- 99 of the 101 WorldQuant "101 Formulaic Alphas"
names were already migrated to real specs in this project before the
batch-numbering convention started (see ``category="alpha101"`` entries in
``definitions.py``); only ``alpha101_001`` and ``alpha101_021`` were left as
provider stubs. Both are read directly from the real ``compute()`` bodies
below, not from the published paper's formula alone (see this module's
sibling ``legacy_alpha191.py`` for the full discussion of why that
distinction matters here).

Both factors share one crucial deviation from the textbook Alpha101 paper,
which ``analysis_v2``'s own ``rank()`` docstring documents explicitly:
Alpha101's ``Rank(x)`` is defined as a **cross-sectional** percentile rank
across the whole stock universe on a given date, but every
``Alpha101_*.compute()`` in the source operates on a *single* symbol's own
OHLCV history (``self.data_source.get_stock_daily(symbol, ...)``) with no
access to other symbols' data at all. So the source's ``rank()`` helper
"degrades" to a **point-in-time-safe expanding percentile rank down that
one symbol's own history** (``series.expanding().rank(pct=True)``) --
this is a real, load-bearing implementation choice of the reference
system, not an approximation invented for this migration. It is exactly
representable with this project's existing per-symbol time-series
architecture (``pandas.Series.expanding()`` is not a rolling-window
primitive quant-core owns, matching how ``definitions.py``'s own
``_expanding_rank`` helper -- used by the 99 already-migrated alpha101
names -- already does this same thing).

Both factors also use ``Ts_ArgMax`` (rolling argmax position within a
trailing window, 0-indexed from the window's start) with a **strict**
(``min_periods=window``) warm-up -- ``analysis_v2``'s own ``ts_argmax`` is
a plain ``.rolling(window).apply(...)`` with no override. quant-core's
``ts_argmax`` uses a *loose* (``min_periods=1``) warm-up for its other
(already-frozen) callers, so this module wraps it with the same
NaN-the-leading-window pattern ``definitions.py`` already uses for
``_strict_corr``/``_strict_cov`` there.

No cross-sectional primitive, industry map or benchmark panel is needed
for either name. Nothing in this batch is deferred.
"""

from __future__ import annotations

import numpy as np
import quant_core.indicators as qi

from .parametric import parameterized_spec
from .spec import FactorSpec


def _expanding_rank(series):
    """Point-in-time-safe percentile rank down a single symbol's own
    history -- what Alpha101's cross-sectional ``Rank`` degrades to when
    ``compute()`` only ever sees one symbol (see module docstring)."""

    return series.expanding().rank(pct=True)


def _strict_ts_argmax(series, *, window: int):
    """``Ts_ArgMax`` with a strict (``min_periods=window``) warm-up,
    matching the source's own ``.rolling(window).apply(...)`` default --
    quant-core's ``ts_argmax`` defaults to a loose (``min_periods=1``)
    warm-up for other, already-frozen callers, *and* does not itself
    exclude NaN values from a partially-valid window. Masking by a
    rolling count of valid observations (rather than just the leading
    ``window - 1`` rows) additionally handles ``alpha101_001``/``_021``'s
    own conditional input, which can have NaN scattered past the leading
    block (not just a fixed warm-up prefix) -- see those two factors'
    ``_cond_std_or_close`` helper."""

    raw = qi.ts_argmax(series, window=window)
    valid_count = qi.ts_count(series.notna().astype(float), window=window, min_periods=1)
    return raw.where(valid_count >= window, np.nan)


def _signed_power(series, exponent: float):
    return np.sign(series) * np.abs(series) ** exponent


def _cond_std_or_close(close):
    """``(returns < 0) ? Std(returns, 20) : close`` -- the shared
    conditional input both ``alpha101_001`` and ``alpha101_021`` feed into
    ``SignedPower``."""

    returns = close.pct_change(fill_method=None)
    std_returns = qi.ts_std(returns, window=20)
    return std_returns.where(returns < 0, close)


def _alpha101_001(close):
    """``alpha101_001`` /``Alpha001``: ``Rank(Ts_ArgMax(SignedPower(((returns
    < 0) ? Std(returns, 20) : close), 2), 5)) - 0.5``."""

    x = _signed_power(_cond_std_or_close(close), 2.0)
    argmax5 = _strict_ts_argmax(x, window=5)
    return _expanding_rank(argmax5) - 0.5


def _alpha101_021(close):
    """``alpha101_021`` / ``Alpha021``: ``(Rank(Ts_ArgMax(SignedPower(((Returns
    < 0) ? StdDev(Returns, 20) : Close), 2), 20)) - 1) * -1``. Same
    conditional/signed-power construction as ``alpha101_001``, but with a
    20-day (not 5-day) ``Ts_ArgMax`` window and a different final affine
    transform."""

    x = _signed_power(_cond_std_or_close(close), 2.0)
    argmax20 = _strict_ts_argmax(x, window=20)
    return (_expanding_rank(argmax20) - 1.0) * -1.0


_CLOSE = {"close": "daily.close"}

ALPHA101_FACTORS: tuple[FactorSpec, ...] = (
    parameterized_spec(
        name="alpha101_001",
        function=_alpha101_001,
        inputs=_CLOSE,
        lookback=25,
        category="alpha101",
        aliases=("alpha001", "Alpha001"),
        description=(
            "Alpha101 #001: Rank(Ts_ArgMax(SignedPower(((returns<0)?"
            "Std(returns,20):close),2),5))-0.5"
        ),
    ),
    parameterized_spec(
        name="alpha101_021",
        function=_alpha101_021,
        inputs=_CLOSE,
        lookback=40,
        category="alpha101",
        aliases=("alpha021", "Alpha021"),
        description=(
            "Alpha101 #021: (Rank(Ts_ArgMax(SignedPower(((Returns<0)?"
            "StdDev(Returns,20):Close),2),20))-1)*-1"
        ),
    ),
)

__all__ = ["ALPHA101_FACTORS"]
