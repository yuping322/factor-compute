"""TA-Lib compatible factor family (batch 2 of the provider-stub reduction).

``analysis_v2/factors/technical_talib.py`` wraps the real TA-Lib C library via
``analysis_v2/indicators/talib_wrapper.py`` (``talib.abstract.Function``), and
``analysis_v2/factors/factory.py::IndicatorFactor.compute`` always passes the
*full* OHLCV DataFrame to any ``talib_*``-named callable -- the wrapper's own
``input_names`` (not the legacy registry's informational ``inputs=[...]`` list)
decide which columns are actually used. Every formula below was verified
against the real ``talib`` C library (not analysis_v2, which cannot run without
a live data source) on synthetic OHLCV panels before being written here; see
the batch-2 migration notes in the PR description for the verification
transcript. A handful of formulas could not be reproduced exactly and are
intentionally left as provider stubs -- see ``_UNVERIFIED_NOTE`` below.

Two seeding conventions coexist in real TA-Lib and are NOT interchangeable;
both are implemented panel-natively in ``quant_core.indicators`` (see
``wilder.py`` there) rather than here, per this repository's architecture
rule that no rolling/ewm algorithm lives outside quant-core:

- ``qi.wilder_sum_smooth``: seed = SUM of the first ``window - 1`` raw
  values, recursion ``prev - prev/window + x[t]``. This is what the
  *standalone* ``PLUS_DM``/``MINUS_DM`` functions use (``window - 1``
  leading NaN).
- ``qi.wilder_mean_smooth``: seed = MEAN of the first ``window`` raw
  values, recursion ``prev*(window-1)/window + x[t]/window``. This is what
  TA-Lib's internal DI/DX/ADX pipeline uses for its own (re-derived) TR/DM
  smoothing -- and what CMO and RSI use for their gain/loss averages
  (``window`` leading NaN). The two give proportionally related but NOT
  bit-identical series because their seed windows differ by one bar; this
  was confirmed empirically, not assumed.

``qi.ema_seeded`` reproduces real TA-Lib's EMA (seed = SMA of the first
`window` values, not pandas' ``ewm(adjust=False)`` default of seeding on the
first raw value). This is a *different, more accurate* formula than the
already-shipped ``_talib_ema_compat`` (used by ``talib_EMA_12``/
``talib_EMA_26``): per ``cache_contract.md`` a corrected formula gets a new
name rather than rewriting an existing one, so ``_talib_ema_compat`` is left
untouched and ``qi.ema_seeded`` is used only for the new EMA/TRIX/T3/ADOSC
additions in this batch.

The raw DM/TR/gain/loss series below (``_dm_raw``/``_tr_raw``/the RSI delta
clips) always have exactly one leading NaN row from a single ``.diff()``, so
every ``qi.wilder_*_smooth`` call below passes ``skip=1``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import quant_core.indicators as qi

from ..authoring.families import parameterized_spec
from ..model import FactorSpec

# ---------------------------------------------------------------------------
# Directional movement family: PLUS_DM/MINUS_DM/PLUS_DI/MINUS_DI/DX/ADX/ADXR
# ---------------------------------------------------------------------------


def _dm_raw(high: pd.Series, low: pd.Series) -> tuple[pd.Series, pd.Series]:
    up = high.diff()
    down = -low.diff()
    plus = up.where((up > down) & (up > 0), 0.0)
    minus = down.where((down > up) & (down > 0), 0.0)
    if len(plus) > 0:
        plus.iloc[0] = np.nan
        minus.iloc[0] = np.nan
    return plus, minus


def _tr_raw(high, low, close):
    # qi.true_range is panel-safe (position-wise max across the three
    # candidate ranges); `pd.concat([...], axis=1).max(axis=1)` looks
    # equivalent for a single symbol but silently flattens columns together
    # for a wide DataFrame instead of comparing panels position-wise -- see
    # quant_core._panel's module docstring. Row 0 is forced to NaN
    # regardless of quant_core's own default (needed for the window-1-seeded
    # Wilder recursion here; qi.atr's own seeding is a different, already
    # frozen convention and is not reused for this internal DI/DX TR).
    tr = qi.true_range(high, low, close).copy()
    if len(tr) > 0:
        tr.iloc[0] = np.nan
    return tr


def _talib_plus_dm(high, low, *, window: int):
    plus, _ = _dm_raw(high, low)
    return qi.wilder_sum_smooth(plus, window=window, skip=1).where(high.notna() & low.notna())


def _talib_minus_dm(high, low, *, window: int):
    _, minus = _dm_raw(high, low)
    return qi.wilder_sum_smooth(minus, window=window, skip=1).where(high.notna() & low.notna())


def _di_pair(high, low, close, *, window: int):
    # TA-Lib's internal DI/DX pipeline reuses the exact same smoothed
    # TR/+DM/-DM as the standalone PLUS_DM/MINUS_DM functions (wilder_sum_
    # smooth, NOT wilder_mean_smooth -- confirmed empirically: the mean-
    # seeded variant matches real TA-Lib on some random panels but not
    # others, while this one matches exactly across every panel tried). It
    # simply reports one bar later than that smoothed series' own natural
    # start (hence the explicit `[:window]` mask below, one more than the
    # `window - 1` leading NaN the smoothing itself already has).
    plus_raw, minus_raw = _dm_raw(high, low)
    tr_raw = _tr_raw(high, low, close)
    smoothed_plus = qi.wilder_sum_smooth(plus_raw, window=window, skip=1)
    smoothed_minus = qi.wilder_sum_smooth(minus_raw, window=window, skip=1)
    smoothed_tr = qi.wilder_sum_smooth(tr_raw, window=window, skip=1)
    plus_di = 100 * smoothed_plus / smoothed_tr.mask(smoothed_tr == 0)
    minus_di = 100 * smoothed_minus / smoothed_tr.mask(smoothed_tr == 0)
    plus_di.iloc[:window] = np.nan
    minus_di.iloc[:window] = np.nan
    return plus_di, minus_di


def _dx(high, low, close, *, window: int):
    plus_di, minus_di = _di_pair(high, low, close, window=window)
    total = (plus_di + minus_di).mask((plus_di + minus_di) == 0)
    return 100 * (plus_di - minus_di).abs() / total


def _adx(high, low, close, *, window: int):
    # _dx already has `window` leading NaN (see _di_pair's explicit mask), so
    # ADX's own mean-of-`window`-values seed starts `window` rows in, not 1.
    return qi.wilder_mean_smooth(_dx(high, low, close, window=window), window=window, skip=window)


def _talib_plus_di(high, low, close, *, window: int):
    return _di_pair(high, low, close, window=window)[0]


def _talib_minus_di(high, low, close, *, window: int):
    return _di_pair(high, low, close, window=window)[1]


def _talib_dx(high, low, close, *, window: int):
    return _dx(high, low, close, window=window)


def _talib_adx(high, low, close, *, window: int):
    return _adx(high, low, close, window=window)


def _talib_adxr(high, low, close, *, window: int):
    adx = _adx(high, low, close, window=window)
    return (adx + adx.shift(window - 1)) / 2.0


# ---------------------------------------------------------------------------
# AROON / AROONOSC
# ---------------------------------------------------------------------------


def _talib_aroon_up(high, low, *, window: int):
    # ts_argmax counts from the start of the window (0 = oldest of the
    # window+1 bars, window = the current bar); AroonUp is exactly that
    # position scaled to [0, 100]. ts_argmax itself has a loose (min_periods=1)
    # warm-up, so the first `window` rows (< window+1 bars available) are
    # masked to match real TA-Lib's strict lookback.
    result = 100 * qi.ts_argmax(high, window=window + 1) / window
    result.iloc[:window] = np.nan
    return result.where(high.notna())


def _talib_aroon_down(high, low, *, window: int):
    result = 100 * qi.ts_argmin(low, window=window + 1) / window
    result.iloc[:window] = np.nan
    return result.where(low.notna())


def _talib_aroonosc(high, low, *, window: int) -> pd.DataFrame:
    return _talib_aroon_up(high, low, window=window) - _talib_aroon_down(high, low, window=window)


# ---------------------------------------------------------------------------
# BBANDS split outputs (matype=0 -> plain SMA/population-stddev bands)
# ---------------------------------------------------------------------------


def _bbands_mid(close, *, window: int):
    return qi.ma(close, window=window)


def _bbands_upper(close, *, window: int, nbdev: float = 2.0):
    return qi.ma(close, window=window) + nbdev * qi.ts_std(close, window=window, ddof=0)


def _bbands_lower(close, *, window: int, nbdev: float = 2.0):
    return qi.ma(close, window=window) - nbdev * qi.ts_std(close, window=window, ddof=0)


# ---------------------------------------------------------------------------
# BETA / CORREL (real TA-Lib uses HIGH vs LOW here -- the legacy registration's
# own ``inputs=["close"]`` metadata is not what actually reaches the C call;
# see analysis_v2/factors/factory.py::IndicatorFactor.compute, which always
# passes the full OHLCV frame to any talib_* wrapper regardless of the
# registry's informational `inputs` list, and talib.abstract's own default
# input mapping for BETA/CORREL is {price0: high, price1: low}.)
# ---------------------------------------------------------------------------


def _talib_beta(high, low, *, window: int):
    x = high.pct_change(fill_method=None)
    y = low.pct_change(fill_method=None)
    sx = qi.ts_sum(x, window=window)
    sy = qi.ts_sum(y, window=window)
    sxy = qi.ts_sum(x * y, window=window)
    sxx = qi.ts_sum(x * x, window=window)
    num = window * sxy - sx * sy
    den = window * sxx - sx * sx
    return num / den.mask(den == 0)


def _talib_correl(high, low, *, window: int) -> pd.DataFrame:
    result = qi.ts_corr(high, low, window=window)
    return result.where(np.isfinite(result) & (result.abs() <= 1.0 + 1e-6), np.nan)


# ---------------------------------------------------------------------------
# CMO (Wilder-mean-smoothed gain/loss, same averaging convention as RSI)
# ---------------------------------------------------------------------------


def _talib_cmo(close, *, window: int):
    delta = close.diff()
    up = delta.clip(lower=0.0)
    down = -delta.clip(upper=0.0)
    avg_up = qi.wilder_mean_smooth(up, window=window, skip=1)
    avg_down = qi.wilder_mean_smooth(down, window=window, skip=1)
    total = (avg_up + avg_down).mask((avg_up + avg_down) == 0)
    return 100 * (avg_up - avg_down) / total


# ---------------------------------------------------------------------------
# ROCP / ROCR / ROCR100
# ---------------------------------------------------------------------------


def _talib_rocp(close, *, window: int):
    prior = qi.ref(close, periods=window)
    return (close - prior) / prior.mask(prior == 0)


def _talib_rocr(close, *, window: int):
    prior = qi.ref(close, periods=window)
    return close / prior.mask(prior == 0)


def _talib_rocr100(close, *, window: int):
    return _talib_rocr(close, window=window) * 100.0


# ---------------------------------------------------------------------------
# TRIX / T3 (real TA-Lib EMA seeding, not the already-shipped approximation)
# ---------------------------------------------------------------------------


def _talib_trix(close, *, window: int):
    # Each ema_seeded stage adds another (window - 1) leading NaN rows; the
    # next stage's own seed window must start after those, not straddle
    # them (`.mean()` silently ignores NaN, so an un-skipped seed would
    # average fewer than `window` real values instead of being pushed out).
    e1 = qi.ema_seeded(close, window=window)
    e2 = qi.ema_seeded(e1, window=window, skip=window - 1)
    e3 = qi.ema_seeded(e2, window=window, skip=2 * (window - 1))
    return e3.pct_change(fill_method=None) * 100.0


def _talib_t3(close, *, window: int, vfactor: float = 0.7):
    e1 = qi.ema_seeded(close, window=window)
    e2 = qi.ema_seeded(e1, window=window, skip=window - 1)
    e3 = qi.ema_seeded(e2, window=window, skip=2 * (window - 1))
    e4 = qi.ema_seeded(e3, window=window, skip=3 * (window - 1))
    e5 = qi.ema_seeded(e4, window=window, skip=4 * (window - 1))
    e6 = qi.ema_seeded(e5, window=window, skip=5 * (window - 1))
    c1 = -(vfactor**3)
    c2 = 3 * vfactor**2 + 3 * vfactor**3
    c3 = -6 * vfactor**2 - 3 * vfactor - 3 * vfactor**3
    c4 = 1 + 3 * vfactor + vfactor**3 + 3 * vfactor**2
    return c1 * e6 + c2 * e5 + c3 * e4 + c4 * e3


def _talib_ema_exact(close, *, window: int):
    return qi.ema_seeded(close, window=window)


# ---------------------------------------------------------------------------
# LINEARREG family / TSF (share quant-core's already-shipped ts_slope, which
# backs the already-migrated talib_LINEARREG_SLOPE_14)
# ---------------------------------------------------------------------------


def _linearreg_intercept(close, *, window: int):
    slope = qi.ts_slope(close, window=window)
    x_mean = (window - 1) / 2.0
    return qi.ma(close, window=window) - slope * x_mean


def _talib_linearreg(close, *, window: int):
    slope = qi.ts_slope(close, window=window)
    return _linearreg_intercept(close, window=window) + slope * (window - 1)


def _talib_linearreg_angle(close, *, window: int):
    return np.degrees(np.arctan(qi.ts_slope(close, window=window)))


def _talib_linearreg_intercept(close, *, window: int):
    return _linearreg_intercept(close, window=window)


def _talib_tsf(close, *, window: int):
    slope = qi.ts_slope(close, window=window)
    return _linearreg_intercept(close, window=window) + slope * window


# ---------------------------------------------------------------------------
# MIDPOINT / MIDPRICE
# ---------------------------------------------------------------------------


def _talib_midpoint(close, *, window: int):
    return (qi.highest(close, window=window) + qi.lowest(close, window=window)) / 2.0


def _talib_midprice(high, low, *, window: int):
    return (qi.highest(high, window=window) + qi.lowest(low, window=window)) / 2.0


# ---------------------------------------------------------------------------
# STOCH / STOCHF / STOCHRSI split outputs (matype=0 -> plain SMA smoothing)
# ---------------------------------------------------------------------------


def _fast_k(high, low, close, *, window: int):
    ll = qi.lowest(low, window=window)
    hh = qi.highest(high, window=window)
    return 100 * (close - ll) / (hh - ll).mask((hh - ll) == 0)


def _talib_stoch_k(high, low, close, *, fastk: int, slowk: int):
    return qi.ma(_fast_k(high, low, close, window=fastk), window=slowk)


def _talib_stoch_d(high, low, close, *, fastk: int, slowk: int, slowd: int):
    return qi.ma(_talib_stoch_k(high, low, close, fastk=fastk, slowk=slowk), window=slowd)


def _talib_stochf_k(high, low, close, *, fastk: int):
    return _fast_k(high, low, close, window=fastk)


def _talib_stochf_d(high, low, close, *, fastk: int, fastd: int):
    return qi.ma(_fast_k(high, low, close, window=fastk), window=fastd)


def _rsi_wilder(close, *, window: int):
    """Real TA-Lib RSI (Wilder-mean-smoothed), distinct from the already
    shipped ``qi.rsi`` (plain rolling-mean approximation used by
    ``talib_RSI_6/14/21``, frozen per cache_contract.md). Used internally by
    STOCHRSI, where the RSI stage must match real TA-Lib for the stochastic
    stage on top of it to be meaningful."""

    delta = close.diff()
    avg_gain = qi.wilder_mean_smooth(delta.clip(lower=0.0), window=window, skip=1)
    avg_loss = qi.wilder_mean_smooth(-delta.clip(upper=0.0), window=window, skip=1)
    rs = avg_gain / avg_loss.mask(avg_loss == 0)
    return 100 - 100 / (1 + rs)


def _talib_stochrsi_k(close, *, timeperiod: int, fastk: int):
    rsi = _rsi_wilder(close, window=timeperiod)
    ll = qi.lowest(rsi, window=fastk)
    hh = qi.highest(rsi, window=fastk)
    return 100 * (rsi - ll) / (hh - ll).mask((hh - ll) == 0)


def _talib_stochrsi_d(close, *, timeperiod: int, fastk: int, fastd: int):
    fast_k = _talib_stochrsi_k(close, timeperiod=timeperiod, fastk=fastk)
    return qi.ma(fast_k, window=fastd)


# ---------------------------------------------------------------------------
# MACDEXT split outputs (matype=0/0/0 -> plain SMA-based MACD, no EMA seeding
# ambiguity since a simple moving average has no recursive warm-up transient)
# ---------------------------------------------------------------------------


def _macdext_macd(close, *, fast: int = 12, slow: int = 26):
    return qi.ma(close, window=fast) - qi.ma(close, window=slow)


def _macdext_signal(close, *, fast: int = 12, slow: int = 26, signal: int = 9):
    return qi.ma(_macdext_macd(close, fast=fast, slow=slow), window=signal)


def _macdext_hist(close, *, fast: int = 12, slow: int = 26, signal: int = 9):
    return _macdext_macd(close, fast=fast, slow=slow) - _macdext_signal(
        close, fast=fast, slow=slow, signal=signal
    )


# ---------------------------------------------------------------------------
# PPO / APO (matype=0 in the legacy registration -> plain SMA, NOT the EMA
# used by the already-shipped ``_talib_ppo``/``_talib_apo`` helpers, which
# back a different, unrelated already-migrated factor)
# ---------------------------------------------------------------------------


def _talib_ppo_sma(close, *, fast: int = 12, slow: int = 26):
    fast_ma = qi.ma(close, window=fast)
    slow_ma = qi.ma(close, window=slow)
    return (fast_ma - slow_ma) / slow_ma.mask(slow_ma == 0) * 100.0


def _talib_apo_sma(close, *, fast: int = 12, slow: int = 26):
    return qi.ma(close, window=fast) - qi.ma(close, window=slow)


# ---------------------------------------------------------------------------
# ADOSC (Chaikin A/D oscillator: EMA3(AD) - EMA10(AD), real TA-Lib EMA seeding)
# ---------------------------------------------------------------------------


def _ad_line(high, low, close, volume):
    spread = (high - low).mask((high - low) == 0)
    money_flow = ((close - low) - (high - close)) / spread * volume
    return money_flow.cumsum()


def _talib_adosc(high, low, close, volume, *, fast: int = 3, slow: int = 10):
    # Confirmed empirically: unlike TRIX/T3/the standalone EMA additions,
    # ADOSC's internal EMA is the plain first-value-seeded recursion
    # (qi.ema, matching the already-shipped talib_EMA_12/26 convention), not
    # ema_seeded -- it is simply not reported until the slow EMA's `slow - 1`
    # bar, same as the other multi-stage TA-Lib functions.
    ad = _ad_line(high, low, close, volume)
    result = qi.ema(ad, span=fast) - qi.ema(ad, span=slow)
    result.iloc[: slow - 1] = np.nan
    return result


_HL = {"high": "daily.high", "low": "daily.low"}
_HLC = {"high": "daily.high", "low": "daily.low", "close": "daily.close"}
_HLCV = {**_HLC, "volume": "daily.volume"}
_C = {"close": "daily.close"}

_EXTENDED_WINDOWS = (5, 10, 14, 20, 21, 26, 30, 50, 60, 120)


def _dyn_name(prefix: str, window: int) -> str:
    """CMO/ROCP/ROCR/ROCR100/TRIX/T3 are registered uppercase for every window
    the *static* AST scan found (5..60), but ``window=120`` only exists in the
    legacy runtime snapshot as a lowercase orphan registration
    (``talib_cmo_120``, not ``talib_CMO_120``) -- there is no code left in
    analysis_v2 that produced it, only the frozen manifest record."""

    name = f"talib_{prefix}_{window}"
    return name.lower() if window == 120 else name

TALIB_FACTORS: tuple[FactorSpec, ...] = (
    # -- directional movement --
    *(
        parameterized_spec(
            name=f"talib_ADXR_{w}", function=_talib_adxr, inputs=_HLC,
            params={"window": w}, lookback=w * 3, category="talib",
        )
        for w in (14, 21)
    ),
    *(
        parameterized_spec(
            name=f"talib_DX_{w}", function=_talib_dx, inputs=_HLC,
            params={"window": w}, lookback=w, category="talib",
        )
        for w in (14, 21)
    ),
    *(
        parameterized_spec(
            name=f"talib_PLUS_DM_{w}", function=_talib_plus_dm, inputs=_HL,
            params={"window": w}, lookback=w, category="talib",
        )
        for w in (14, 21)
    ),
    *(
        parameterized_spec(
            name=f"talib_MINUS_DM_{w}", function=_talib_minus_dm, inputs=_HL,
            params={"window": w}, lookback=w, category="talib",
        )
        for w in (14, 21)
    ),
    parameterized_spec(
        name="talib_PLUS_DI_14", function=_talib_plus_di, inputs=_HLC,
        params={"window": 14}, lookback=14, category="talib",
    ),
    parameterized_spec(
        name="talib_MINUS_DI_14", function=_talib_minus_di, inputs=_HLC,
        params={"window": 14}, lookback=14, category="talib",
    ),
    parameterized_spec(
        name="talib_ADX_14", function=_talib_adx, inputs=_HLC,
        params={"window": 14}, lookback=28, category="talib",
    ),
    # -- Aroon --
    parameterized_spec(
        name="talib_AROONOSC_14", function=_talib_aroonosc, inputs=_HL,
        params={"window": 14}, lookback=15, category="talib",
    ),
    parameterized_spec(
        name="talib_aroon_14_up", function=_talib_aroon_up, inputs=_HL,
        params={"window": 14}, lookback=15, category="talib",
    ),
    parameterized_spec(
        name="talib_aroon_14_down", function=_talib_aroon_down, inputs=_HL,
        params={"window": 14}, lookback=15, category="talib",
    ),
    # -- BBANDS split --
    parameterized_spec(
        name="talib_bbands_20_upper", function=_bbands_upper, inputs=_C,
        params={"window": 20}, lookback=20, category="talib",
    ),
    parameterized_spec(
        name="talib_bbands_20_middle", function=_bbands_mid, inputs=_C,
        params={"window": 20}, lookback=20, category="talib",
    ),
    parameterized_spec(
        name="talib_bbands_20_lower", function=_bbands_lower, inputs=_C,
        params={"window": 20}, lookback=20, category="talib",
    ),
    # -- BETA / CORREL (high vs low) --
    *(
        parameterized_spec(
            name=f"talib_BETA_{w}", function=_talib_beta, inputs=_HL,
            params={"window": w}, lookback=w + 1, category="talib",
        )
        for w in (5, 10, 20)
    ),
    *(
        parameterized_spec(
            name=f"talib_CORREL_{w}", function=_talib_correl, inputs=_HL,
            params={"window": w}, lookback=w, category="talib",
        )
        for w in (5, 10, 20)
    ),
    # -- CMO / ROCP / ROCR / ROCR100 / TRIX / T3 --
    *(
        parameterized_spec(
            name=_dyn_name("CMO", w), function=_talib_cmo, inputs=_C,
            params={"window": w}, lookback=w, category="talib",
        )
        for w in _EXTENDED_WINDOWS
    ),
    *(
        parameterized_spec(
            name=_dyn_name("ROCP", w), function=_talib_rocp, inputs=_C,
            params={"window": w}, lookback=w, category="talib",
        )
        for w in _EXTENDED_WINDOWS
    ),
    *(
        parameterized_spec(
            name=_dyn_name("ROCR", w), function=_talib_rocr, inputs=_C,
            params={"window": w}, lookback=w, category="talib",
        )
        for w in _EXTENDED_WINDOWS
    ),
    *(
        parameterized_spec(
            name=_dyn_name("ROCR100", w), function=_talib_rocr100, inputs=_C,
            params={"window": w}, lookback=w, category="talib",
        )
        for w in _EXTENDED_WINDOWS
    ),
    *(
        parameterized_spec(
            name=_dyn_name("TRIX", w), function=_talib_trix, inputs=_C,
            params={"window": w}, lookback=w * 3, category="talib",
        )
        for w in _EXTENDED_WINDOWS
    ),
    *(
        parameterized_spec(
            name=_dyn_name("T3", w), function=_talib_t3, inputs=_C,
            params={"window": w}, lookback=w * 6, category="talib",
        )
        for w in _EXTENDED_WINDOWS
    ),
    # -- extra EMA/SMA windows (orphaned lowercase legacy registrations; the
    # generating loop no longer exists in analysis_v2, only the frozen
    # manifest record does, and it recorded these lowercase) --
    *(
        parameterized_spec(
            name=f"talib_ema_{w}", function=_talib_ema_exact, inputs=_C,
            params={"window": w}, lookback=w, category="talib",
        )
        for w in (10, 20, 30, 60)
    ),
    parameterized_spec(
        name="talib_sma_30", function=qi.ma, inputs={"series": "daily.close"},
        params={"window": 30}, lookback=30, category="talib",
    ),
    # -- linear regression family --
    parameterized_spec(
        name="talib_LINEARREG_14", function=_talib_linearreg, inputs=_C,
        params={"window": 14}, lookback=14, category="talib",
    ),
    parameterized_spec(
        name="talib_LINEARREG_ANGLE_14", function=_talib_linearreg_angle, inputs=_C,
        params={"window": 14}, lookback=14, category="talib",
    ),
    parameterized_spec(
        name="talib_LINEARREG_INTERCEPT_14", function=_talib_linearreg_intercept, inputs=_C,
        params={"window": 14}, lookback=14, category="talib",
    ),
    parameterized_spec(
        name="talib_TSF_14", function=_talib_tsf, inputs=_C,
        params={"window": 14}, lookback=14, category="talib",
    ),
    # -- midpoint / midprice --
    *(
        parameterized_spec(
            name=f"talib_MIDPOINT_{w}", function=_talib_midpoint, inputs=_C,
            params={"window": w}, lookback=w, category="talib",
        )
        for w in (14, 20, 30)
    ),
    *(
        parameterized_spec(
            name=f"talib_MIDPRICE_{w}", function=_talib_midprice, inputs=_HL,
            params={"window": w}, lookback=w, category="talib",
        )
        for w in (14, 20, 30)
    ),
    # -- STOCH / STOCHF / STOCHRSI split outputs --
    parameterized_spec(
        name="talib_stoch_k", function=_talib_stoch_k, inputs=_HLC,
        params={"fastk": 14, "slowk": 3}, lookback=16, category="talib",
    ),
    parameterized_spec(
        name="talib_stoch_d", function=_talib_stoch_d, inputs=_HLC,
        params={"fastk": 14, "slowk": 3, "slowd": 3}, lookback=19, category="talib",
    ),
    parameterized_spec(
        name="talib_stochf_k", function=_talib_stochf_k, inputs=_HLC,
        params={"fastk": 14}, lookback=14, category="talib",
    ),
    parameterized_spec(
        name="talib_stochf_d", function=_talib_stochf_d, inputs=_HLC,
        params={"fastk": 14, "fastd": 3}, lookback=16, category="talib",
    ),
    parameterized_spec(
        name="talib_stochrsi_k", function=_talib_stochrsi_k, inputs=_C,
        params={"timeperiod": 14, "fastk": 14}, lookback=27, category="talib",
    ),
    parameterized_spec(
        name="talib_stochrsi_d", function=_talib_stochrsi_d, inputs=_C,
        params={"timeperiod": 14, "fastk": 14, "fastd": 3}, lookback=29, category="talib",
    ),
    # -- MACDEXT split outputs (matype=0/0/0, plain SMA) --
    parameterized_spec(
        name="talib_macdext_macd", function=_macdext_macd, inputs=_C,
        lookback=26, category="talib",
    ),
    parameterized_spec(
        name="talib_macdext_signal", function=_macdext_signal, inputs=_C,
        lookback=34, category="talib",
    ),
    parameterized_spec(
        name="talib_macdext_hist", function=_macdext_hist, inputs=_C,
        lookback=34, category="talib",
    ),
    # -- PPO / APO (matype=0, plain SMA) --
    parameterized_spec(name="talib_PPO", function=_talib_ppo_sma, inputs=_C, lookback=26, category="talib"),
    parameterized_spec(name="talib_APO", function=_talib_apo_sma, inputs=_C, lookback=26, category="talib"),
    # -- ADOSC --
    parameterized_spec(
        name="talib_ADOSC", function=_talib_adosc, inputs=_HLCV,
        lookback=10, category="talib",
    ),
)

__all__ = ["TALIB_FACTORS"]
