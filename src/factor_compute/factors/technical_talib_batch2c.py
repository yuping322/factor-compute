"""Batch 2C pure Technical & TA-Lib factor specs (39 canonical factors).

Covers 14 canonical ``talib`` indicators (including strictly causal pure-NumPy
Ehlers Hilbert Transform ``HT_*`` and ``MAMA`` filters with zero dependency on
the external C ``talib`` binary) and 25 canonical ``technical`` indicators.

All 39 specs are strictly PIT-causal (100% truncation-invariant), vectorized
over 2D panels, bound exclusively to ``daily.*`` OHLCVA / ``pre_close`` inputs,
and contain zero pandas ``.rolling()`` / ``.ewm()`` calls.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import quant_core.indicators as qi

from ..model import FactorSpec, Panel
from ._panel_ops import causal_ema_2d, rolling_mean_2d

_C = {"close": "daily.close"}
_HL = {"high": "daily.high", "low": "daily.low"}
_HLC = {"high": "daily.high", "low": "daily.low", "close": "daily.close"}
_HLCV = {
    "high": "daily.high",
    "low": "daily.low",
    "close": "daily.close",
    "volume": "daily.volume",
}
_CP = {"close": "daily.close", "pre_close": "daily.pre_close"}
_CPA = {
    "close": "daily.close",
    "pre_close": "daily.pre_close",
    "amount": "daily.amount",
}


def _to_2d(panel: Panel) -> tuple[np.ndarray, bool]:
    """Convert Series or DataFrame to float64 2D array (T, N)."""

    if isinstance(panel, pd.Series):
        return panel.to_numpy(dtype=np.float64, copy=False)[:, None], True
    return panel.to_numpy(dtype=np.float64, copy=False), False


def _wrap_like(arr: np.ndarray, ref: Panel, was_series: bool) -> Panel:
    """Wrap 2D float64 array back to match ``ref`` type, index, and columns."""

    if was_series:
        return pd.Series(arr[:, 0], index=ref.index, name=getattr(ref, "name", None))
    return pd.DataFrame(arr, index=ref.index, columns=ref.columns)


def _causal_alpha_ema_2d(values: np.ndarray, alpha: float, warmup: int = 0) -> np.ndarray:
    """Strictly causal 2D exponential moving average with explicit smoothing ``alpha``."""

    arr = np.asarray(values, dtype=np.float64)
    n_rows, n_cols = arr.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    one_m = 1.0 - alpha
    state = np.full(n_cols, np.nan, dtype=np.float64)
    seen = np.zeros(n_cols, dtype=np.int64)
    for t in range(n_rows):
        row = arr[t]
        valid = np.isfinite(row)
        init = valid & ~np.isfinite(state)
        upd = valid & np.isfinite(state)
        state = np.where(init, row, np.where(upd, alpha * row + one_m * state, state))
        seen = seen + valid.astype(np.int64)
        ready = valid & (seen > warmup)
        out[t] = np.where(ready, state, np.nan)
    return out


# ---------------------------------------------------------------------------
# Strictly causal pure-NumPy Ehlers Hilbert Transform & MAMA engine
# ---------------------------------------------------------------------------


def _ehlers_hilbert_2d(
    close_2d: np.ndarray,
    *,
    fast_limit: float = 0.5,
    slow_limit: float = 0.05,
) -> dict[str, np.ndarray]:
    """Strictly causal 2D Ehlers Hilbert Transform (Homodyne Discriminator + MAMA).

    State at bar ``t`` depends exclusively on bars ``0..t`` (zero lookahead,
    100% truncation-invariant across arbitrary prefix cuts).
    """

    arr = np.asarray(close_2d, dtype=np.float64)
    n_rows, n_cols = arr.shape

    smooth = np.zeros((n_rows, n_cols), dtype=np.float64)
    detrender = np.zeros((n_rows, n_cols), dtype=np.float64)
    i1 = np.zeros((n_rows, n_cols), dtype=np.float64)
    q1 = np.zeros((n_rows, n_cols), dtype=np.float64)
    i2 = np.zeros((n_rows, n_cols), dtype=np.float64)
    q2 = np.zeros((n_rows, n_cols), dtype=np.float64)
    re = np.zeros((n_rows, n_cols), dtype=np.float64)
    im = np.zeros((n_rows, n_cols), dtype=np.float64)
    period = np.full((n_rows, n_cols), 15.0, dtype=np.float64)
    smooth_period = np.full((n_rows, n_cols), 15.0, dtype=np.float64)

    dcphase_out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    sine_out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    leadsine_out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    inphase_out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    quadrature_out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    dcperiod_out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    trendmode_out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    mama_out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)

    # Running causal state for MAMA & TrendMode
    price_clean = np.zeros((n_rows, n_cols), dtype=np.float64)
    last_valid = np.full(n_cols, np.nan, dtype=np.float64)
    valid_count = np.zeros(n_cols, dtype=np.int64)

    prev_phase_mama = np.zeros(n_cols, dtype=np.float64)
    mama_state = np.full(n_cols, np.nan, dtype=np.float64)

    itrend = np.zeros((n_rows, n_cols), dtype=np.float64)
    days_in_trend = np.zeros(n_cols, dtype=np.int64)
    prev_sine = np.zeros(n_cols, dtype=np.float64)
    prev_leadsine = np.zeros(n_cols, dtype=np.float64)

    c0 = 0.0962
    c2 = 0.5769
    rad2deg = 180.0 / np.pi
    deg2rad = np.pi / 180.0

    for t in range(n_rows):
        row = arr[t]
        is_valid = np.isfinite(row)
        last_valid = np.where(is_valid, row, last_valid)
        valid_count = valid_count + is_valid.astype(np.int64)
        p_t = np.where(np.isfinite(last_valid), last_valid, 0.0)
        price_clean[t] = p_t

        # 4-bar causal WMA
        if t >= 3:
            smooth[t] = (
                4.0 * price_clean[t]
                + 3.0 * price_clean[t - 1]
                + 2.0 * price_clean[t - 2]
                + price_clean[t - 3]
            ) / 10.0
        else:
            smooth[t] = p_t

        prev_per = period[t - 1] if t > 0 else period[0]
        adj = 0.075 * prev_per + 0.54

        if t >= 6:
            detrender[t] = (
                c0 * smooth[t]
                + c2 * smooth[t - 2]
                - c2 * smooth[t - 4]
                - c0 * smooth[t - 6]
            ) * adj
            q1[t] = (
                c0 * detrender[t]
                + c2 * detrender[t - 2]
                - c2 * detrender[t - 4]
                - c0 * detrender[t - 6]
            ) * adj
            i1[t] = detrender[t - 3]

            j_i = (
                c0 * i1[t]
                + c2 * i1[t - 2]
                - c2 * i1[t - 4]
                - c0 * i1[t - 6]
            ) * adj
            j_q = (
                c0 * q1[t]
                + c2 * q1[t - 2]
                - c2 * q1[t - 4]
                - c0 * q1[t - 6]
            ) * adj

            i2_raw = i1[t] - j_q
            q2_raw = q1[t] + j_i
            i2[t] = 0.2 * i2_raw + 0.8 * i2[t - 1]
            q2[t] = 0.2 * q2_raw + 0.8 * q2[t - 1]

            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                re_raw = i2[t] * i2[t - 1] + q2[t] * q2[t - 1]
                im_raw = i2[t] * q2[t - 1] - q2[t] * i2[t - 1]
                re[t] = 0.2 * re_raw + 0.8 * re[t - 1]
                im[t] = 0.2 * im_raw + 0.8 * im[t - 1]

            with np.errstate(divide="ignore", invalid="ignore"):
                ang = np.arctan2(np.abs(im[t]), np.abs(re[t]))
                raw_per = np.where(ang > 1e-6, (2.0 * np.pi) / ang, prev_per)
            raw_per = np.clip(raw_per, 0.67 * prev_per, 1.5 * prev_per)
            raw_per = np.clip(raw_per, 6.0, 50.0)
            period[t] = 0.2 * raw_per + 0.8 * prev_per
            smooth_period[t] = 0.33 * period[t] + 0.67 * smooth_period[t - 1]
        elif t > 0:
            period[t] = prev_per
            smooth_period[t] = smooth_period[t - 1]

        # MAMA adaptive EMA (strictly causal)
        phase_m = np.where(
            np.abs(i1[t]) > 1e-12,
            np.arctan2(q1[t], i1[t]) * rad2deg,
            prev_phase_mama,
        )
        delta_phase = np.maximum(prev_phase_mama - phase_m, 1.0)
        alpha_m = np.clip(fast_limit / delta_phase, slow_limit, fast_limit)
        prev_phase_mama = phase_m

        init_mama = is_valid & ~np.isfinite(mama_state)
        upd_mama = is_valid & np.isfinite(mama_state)
        mama_state = np.where(
            init_mama,
            row,
            np.where(upd_mama, alpha_m * row + (1.0 - alpha_m) * mama_state, mama_state),
        )

        # Dominant Cycle Phase (causal DFT projection over integer smooth_period)
        dc_len_vec = np.clip(np.rint(smooth_period[t]).astype(np.int64), 6, 50)
        real_part = np.zeros(n_cols, dtype=np.float64)
        imag_part = np.zeros(n_cols, dtype=np.float64)
        if t >= 50:
            max_dc = int(np.max(dc_len_vec))
            k_idx = np.arange(max_dc, dtype=np.float64)[:, None]  # (max_dc, 1)
            mask = k_idx < dc_len_vec[None, :]  # (max_dc, N)
            hist_smooth = smooth[t - max_dc + 1 : t + 1][::-1]  # (max_dc, N), k=0 is t
            angles = 2.0 * np.pi * k_idx / dc_len_vec[None, :]
            real_part = np.sum(np.where(mask, np.sin(angles) * hist_smooth, 0.0), axis=0)
            imag_part = np.sum(np.where(mask, np.cos(angles) * hist_smooth, 0.0), axis=0)

            with np.errstate(divide="ignore", invalid="ignore"):
                dcphase = np.where(
                    np.abs(imag_part) > 1e-12,
                    np.arctan(real_part / imag_part) * rad2deg,
                    90.0 * np.sign(real_part),
                )
            dcphase = dcphase + 90.0
            dcphase = dcphase + 360.0 / smooth_period[t]
            dcphase = np.where(imag_part < 0.0, dcphase + 180.0, dcphase)
            dcphase = np.where(dcphase > 315.0, dcphase - 360.0, dcphase)

            sine_t = np.sin(dcphase * deg2rad)
            leadsine_t = np.sin((dcphase + 45.0) * deg2rad)

            # Causal instantaneous trendline (average over dominant cycle)
            it_raw = np.sum(np.where(mask, hist_smooth, 0.0), axis=0) / dc_len_vec
            itrend[t] = it_raw
            smooth_it = (
                4.0 * itrend[t]
                + 3.0 * itrend[t - 1]
                + 2.0 * itrend[t - 2]
                + itrend[t - 3]
            ) / 10.0

            crossed = (
                ((sine_t > leadsine_t) & (prev_sine <= prev_leadsine))
                | ((sine_t < leadsine_t) & (prev_sine >= prev_leadsine))
            )
            days_in_trend = np.where(crossed, 0, days_in_trend + 1)
            prev_sine = sine_t
            prev_leadsine = leadsine_t

            with np.errstate(divide="ignore", invalid="ignore"):
                rel_dev = np.where(
                    np.abs(smooth_it) > 1e-12,
                    np.abs(smooth[t] - smooth_it) / np.abs(smooth_it),
                    0.0,
                )
            is_trend = (
                (days_in_trend >= 0.5 * smooth_period[t])
                | (rel_dev >= 0.015)
            ).astype(np.float64)
        else:
            itrend[t] = smooth[t]
            dcphase = np.full(n_cols, np.nan, dtype=np.float64)
            sine_t = np.full(n_cols, np.nan, dtype=np.float64)
            leadsine_t = np.full(n_cols, np.nan, dtype=np.float64)
            is_trend = np.full(n_cols, np.nan, dtype=np.float64)

        # Populate outputs after standard TA-Lib warmup periods
        ready_32 = is_valid & (t >= 32) & (valid_count > 32)
        ready_63 = is_valid & (t >= 63) & (valid_count > 63)

        dcperiod_out[t] = np.where(ready_32, smooth_period[t], np.nan)
        inphase_out[t] = np.where(ready_32, i1[t], np.nan)
        quadrature_out[t] = np.where(ready_32, q1[t], np.nan)
        mama_out[t] = np.where(ready_32, mama_state, np.nan)

        dcphase_out[t] = np.where(ready_63, dcphase, np.nan)
        sine_out[t] = np.where(ready_63, sine_t, np.nan)
        leadsine_out[t] = np.where(ready_63, leadsine_t, np.nan)
        trendmode_out[t] = np.where(ready_63, is_trend, np.nan)

    return {
        "dcperiod": dcperiod_out,
        "dcphase": dcphase_out,
        "inphase": inphase_out,
        "quadrature": quadrature_out,
        "sine": sine_out,
        "leadsine": leadsine_out,
        "trendmode": trendmode_out,
        "mama": mama_out,
    }


def _ht_extract(close: Panel, key: str) -> Panel:
    arr, was_series = _to_2d(close)
    out = _ehlers_hilbert_2d(arr)[key]
    return _wrap_like(out, close, was_series)


# ---------------------------------------------------------------------------
# TA-Lib indicator compute helpers
# ---------------------------------------------------------------------------


def _aroon_osc_14(high: Panel, low: Panel) -> Panel:
    window = 14
    up = 100.0 * qi.ts_argmax(high, window=window + 1) / float(window)
    down = 100.0 * qi.ts_argmin(low, window=window + 1) / float(window)
    out = up - down
    out.iloc[:window] = np.nan
    return out.where(high.notna() & low.notna())


def _bbands_20_pctb(close: Panel) -> Panel:
    mid = qi.ma(close, window=20)
    sd = qi.ts_std(close, window=20, ddof=0)
    upper = mid + 2.0 * sd
    lower = mid - 2.0 * sd
    band = upper - lower
    return (close - lower) / band.mask(band.abs() <= 1e-12)


def _macd_components(close: Panel) -> tuple[Panel, Panel, Panel]:
    fast = qi.ema_seeded(close, window=12)
    slow = qi.ema_seeded(close, window=26)
    dif = fast - slow
    dea = qi.ema_seeded(dif, window=9, skip=25)
    hist = dif - dea
    return dif, dea, hist


def _macd_dif(close: Panel) -> Panel:
    return _macd_components(close)[0]


def _macd_dea(close: Panel) -> Panel:
    return _macd_components(close)[1]


def _macd_hist(close: Panel) -> Panel:
    return _macd_components(close)[2]


def _macdext_macd(close: Panel) -> Panel:
    return qi.ma(close, window=12) - qi.ma(close, window=26)


def _macdfix_components(close: Panel) -> tuple[Panel, Panel, Panel]:
    arr, was_series = _to_2d(close)
    fast = _causal_alpha_ema_2d(arr, alpha=0.15, warmup=25)
    slow = _causal_alpha_ema_2d(arr, alpha=0.075, warmup=25)
    macd = fast - slow
    signal = causal_ema_2d(macd, span=9)
    # Mask first 33 bars (25 + 8) to align with TA-Lib MACDFIX lookback=33
    signal[:33] = np.nan
    hist = macd - signal
    return (
        _wrap_like(macd, close, was_series),
        _wrap_like(signal, close, was_series),
        _wrap_like(hist, close, was_series),
    )


def _macdfix_macd(close: Panel) -> Panel:
    return _macdfix_components(close)[0]


def _macdfix_signal(close: Panel) -> Panel:
    return _macdfix_components(close)[1]


def _macdfix_hist(close: Panel) -> Panel:
    return _macdfix_components(close)[2]


def _fast_k(high: Panel, low: Panel, close: Panel, *, window: int = 14) -> Panel:
    ll = qi.lowest(low, window=window)
    hh = qi.highest(high, window=window)
    span = hh - ll
    return 100.0 * (close - ll) / span.mask(span.abs() <= 1e-12)


def _stoch_slowk(high: Panel, low: Panel, close: Panel) -> Panel:
    return qi.ma(_fast_k(high, low, close, window=14), window=3)


def _stochf_fastk(high: Panel, low: Panel, close: Panel) -> Panel:
    return _fast_k(high, low, close, window=14)


def _stochrsi_fastk(close: Panel) -> Panel:
    delta = close.diff()
    avg_gain = qi.wilder_mean_smooth(delta.clip(lower=0.0), window=14, skip=1)
    avg_loss = qi.wilder_mean_smooth(-delta.clip(upper=0.0), window=14, skip=1)
    rs = avg_gain / avg_loss.mask(avg_loss.abs() <= 1e-12)
    rsi = 100.0 - 100.0 / (1.0 + rs)
    ll = qi.lowest(rsi, window=14)
    hh = qi.highest(rsi, window=14)
    span = hh - ll
    return 100.0 * (rsi - ll) / span.mask(span.abs() <= 1e-12)


# ---------------------------------------------------------------------------
# Technical indicator compute helpers
# ---------------------------------------------------------------------------


def _price_no_fq(close: Panel) -> Panel:
    return close.astype(np.float64)


def _neg_amount_ratio(close: Panel, pre_close: Panel, amount: Panel) -> Panel:
    c_arr, was_series = _to_2d(close)
    p_arr, _ = _to_2d(pre_close.reindex_like(close))
    a_arr, _ = _to_2d(amount.reindex_like(close))
    valid = np.isfinite(c_arr) & np.isfinite(p_arr) & np.isfinite(a_arr)
    neg_amt = np.where(valid, np.where(c_arr < p_arr, a_arr, 0.0), np.nan)
    tot_amt = np.where(valid, a_arr, np.nan)
    neg_mean = rolling_mean_2d(neg_amt, window=20)
    tot_mean = rolling_mean_2d(tot_amt, window=20)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(np.abs(tot_mean) > 1e-12, neg_mean / tot_mean, np.nan)
    return _wrap_like(ratio, close, was_series)


def _is_limit(close: Panel, pre_close: Panel) -> Panel:
    c_arr, was_series = _to_2d(close)
    p_arr, _ = _to_2d(pre_close.reindex_like(close))
    valid = np.isfinite(c_arr) & np.isfinite(p_arr) & (p_arr > 1e-12)
    with np.errstate(divide="ignore", invalid="ignore"):
        ret = np.where(valid, (c_arr - p_arr) / p_arr, np.nan)
    out = np.where(
        valid,
        np.where(ret >= 0.098, 1.0, np.where(ret <= -0.098, -1.0, 0.0)),
        np.nan,
    )
    return _wrap_like(out, close, was_series)


def _cci5(high: Panel, low: Panel, close: Panel) -> Panel:
    return qi.cci(high, low, close, window=5)


def _ema120(close: Panel) -> Panel:
    arr, was_series = _to_2d(close)
    return _wrap_like(causal_ema_2d(arr, span=120), close, was_series)


def _mfi14(high: Panel, low: Panel, close: Panel, volume: Panel) -> Panel:
    return qi.mfi(high, low, close, volume, window=14)


def _make_mom(window: int):
    def _compute(close: Panel) -> Panel:
        return qi.momentum(close, window=window)

    return _compute


def _make_trix(window: int):
    def _compute(close: Panel) -> Panel:
        e1 = qi.ema_seeded(close, window=window)
        e2 = qi.ema_seeded(e1, window=window, skip=window - 1)
        e3 = qi.ema_seeded(e2, window=window, skip=2 * (window - 1))
        return e3.pct_change(fill_method=None) * 100.0

    return _compute


def _willr14(high: Panel, low: Panel, close: Panel) -> Panel:
    return qi.wr(high, low, close, window=14)


def _talib_ema_5(close: Panel) -> Panel:
    return qi.ema_seeded(close, window=5)


# ---------------------------------------------------------------------------
# Exported Batch 2C FactorSpecs (exactly 39: 14 talib + 25 technical)
# ---------------------------------------------------------------------------

_TECHNICAL_TALIB_BATCH2C_FACTORS: tuple[FactorSpec, ...] = (
    # ---- talib (14 canonical) ----
    FactorSpec(
        name="talib_AROON_14",
        compute=_aroon_osc_14,
        inputs=_HL,
        lookback=15,
        category="talib",
        description="TA-Lib AROON(14) oscillator (AroonUp - AroonDown).",
    ),
    FactorSpec(
        name="talib_BBANDS_20",
        compute=_bbands_20_pctb,
        inputs=_C,
        lookback=20,
        category="talib",
        description="TA-Lib BBANDS(20, 2.0) normalized %B position within Bollinger Bands.",
    ),
    FactorSpec(
        name="talib_HT_DCPERIOD",
        compute=lambda close: _ht_extract(close, "dcperiod"),
        inputs=_C,
        lookback=32,
        category="talib",
        description="Causal Ehlers Hilbert Transform dominant cycle period.",
    ),
    FactorSpec(
        name="talib_HT_DCPHASE",
        compute=lambda close: _ht_extract(close, "dcphase"),
        inputs=_C,
        lookback=63,
        category="talib",
        description="Causal Ehlers Hilbert Transform dominant cycle phase (degrees).",
    ),
    FactorSpec(
        name="talib_HT_PHASOR",
        compute=lambda close: _ht_extract(close, "inphase"),
        inputs=_C,
        lookback=32,
        category="talib",
        description="Causal Ehlers Hilbert Transform phasor in-phase component.",
    ),
    FactorSpec(
        name="talib_HT_SINE",
        compute=lambda close: _ht_extract(close, "sine"),
        inputs=_C,
        lookback=63,
        category="talib",
        description="Causal Ehlers Hilbert Transform sine wave.",
    ),
    FactorSpec(
        name="talib_HT_TRENDMODE",
        compute=lambda close: _ht_extract(close, "trendmode"),
        inputs=_C,
        lookback=63,
        category="talib",
        description="Causal Ehlers Hilbert Transform trend vs. cycle mode (1=trend, 0=cycle).",
    ),
    FactorSpec(
        name="talib_MACD",
        compute=_macd_dif,
        inputs=_C,
        lookback=34,
        category="talib",
        description="TA-Lib MACD(12, 26, 9) primary MACD line (DIF).",
    ),
    FactorSpec(
        name="talib_MACDEXT",
        compute=_macdext_macd,
        inputs=_C,
        lookback=34,
        category="talib",
        description="TA-Lib MACDEXT(12, 26, 9, matype=0) SMA-based MACD line.",
    ),
    FactorSpec(
        name="talib_MACDFIX",
        compute=_macdfix_macd,
        inputs=_C,
        lookback=34,
        category="talib",
        description="TA-Lib MACDFIX(9) fixed-alpha (0.15/0.075) MACD line.",
    ),
    FactorSpec(
        name="talib_MAMA",
        compute=lambda close: _ht_extract(close, "mama"),
        inputs=_C,
        lookback=32,
        category="talib",
        description="Causal Ehlers MESA Adaptive Moving Average (fast=0.5, slow=0.05).",
    ),
    FactorSpec(
        name="talib_STOCH",
        compute=_stoch_slowk,
        inputs=_HLC,
        lookback=19,
        category="talib",
        description="TA-Lib STOCH(14, 3, 3) slow %K line.",
    ),
    FactorSpec(
        name="talib_STOCHF",
        compute=_stochf_fastk,
        inputs=_HLC,
        lookback=14,
        category="talib",
        description="TA-Lib STOCHF(14, 3) fast %K line.",
    ),
    FactorSpec(
        name="talib_STOCHRSI",
        compute=_stochrsi_fastk,
        inputs=_C,
        lookback=28,
        category="talib",
        description="TA-Lib STOCHRSI(14, 14, 3) fast %K line.",
    ),
    # ---- technical (25 canonical) ----
    FactorSpec(
        name="price_no_fq",
        compute=_price_no_fq,
        inputs=_C,
        lookback=1,
        category="technical",
        description="Close price series from governed daily.close panel.",
    ),
    FactorSpec(
        name="neg_amount_ratio",
        compute=_neg_amount_ratio,
        inputs=_CPA,
        lookback=20,
        category="technical",
        description="20-day rolling ratio of down-day trading amount to total trading amount.",
    ),
    FactorSpec(
        name="is_limit",
        compute=_is_limit,
        inputs=_CP,
        lookback=1,
        category="technical",
        description="Limit-up (+1) / limit-down (-1) / normal (0) flag from close vs. pre_close.",
    ),
    FactorSpec(
        name="CCI5",
        compute=_cci5,
        inputs=_HLC,
        lookback=5,
        category="technical",
        description="5-day Commodity Channel Index.",
    ),
    FactorSpec(
        name="EMA120",
        compute=_ema120,
        inputs=_C,
        lookback=120,
        category="technical",
        description="120-day causal Exponential Moving Average.",
    ),
    FactorSpec(
        name="MFI14",
        compute=_mfi14,
        inputs=_HLCV,
        lookback=15,
        category="technical",
        description="14-day Money Flow Index.",
    ),
    FactorSpec(
        name="MOM10",
        compute=_make_mom(10),
        inputs=_C,
        lookback=10,
        category="technical",
        description="10-day price momentum (close - close.shift(10)).",
    ),
    FactorSpec(
        name="MOM120",
        compute=_make_mom(120),
        inputs=_C,
        lookback=120,
        category="technical",
        description="120-day price momentum (close - close.shift(120)).",
    ),
    FactorSpec(
        name="MOM20",
        compute=_make_mom(20),
        inputs=_C,
        lookback=20,
        category="technical",
        description="20-day price momentum (close - close.shift(20)).",
    ),
    FactorSpec(
        name="MOM5",
        compute=_make_mom(5),
        inputs=_C,
        lookback=5,
        category="technical",
        description="5-day price momentum (close - close.shift(5)).",
    ),
    FactorSpec(
        name="MOM60",
        compute=_make_mom(60),
        inputs=_C,
        lookback=60,
        category="technical",
        description="60-day price momentum (close - close.shift(60)).",
    ),
    FactorSpec(
        name="TRIX15",
        compute=_make_trix(15),
        inputs=_C,
        lookback=45,
        category="technical",
        description="15-day triple-smoothed EMA rate of change (%).",
    ),
    FactorSpec(
        name="TRIX20",
        compute=_make_trix(20),
        inputs=_C,
        lookback=60,
        category="technical",
        description="20-day triple-smoothed EMA rate of change (%).",
    ),
    FactorSpec(
        name="WILLR14",
        compute=_willr14,
        inputs=_HLC,
        lookback=14,
        category="technical",
        description="14-day Williams %R oscillator.",
    ),
    FactorSpec(
        name="talib_ema_5",
        compute=_talib_ema_5,
        inputs=_C,
        lookback=5,
        category="technical",
        description="TA-Lib seeded 5-day Exponential Moving Average.",
    ),
    FactorSpec(
        name="talib_ht_phasor_inphase",
        compute=lambda close: _ht_extract(close, "inphase"),
        inputs=_C,
        lookback=32,
        category="technical",
        description="Causal Ehlers Hilbert Transform phasor in-phase component.",
    ),
    FactorSpec(
        name="talib_ht_phasor_quadrature",
        compute=lambda close: _ht_extract(close, "quadrature"),
        inputs=_C,
        lookback=32,
        category="technical",
        description="Causal Ehlers Hilbert Transform phasor quadrature component.",
    ),
    FactorSpec(
        name="talib_ht_sine_leadsine",
        compute=lambda close: _ht_extract(close, "leadsine"),
        inputs=_C,
        lookback=63,
        category="technical",
        description="Causal Ehlers Hilbert Transform lead sine wave (+45 deg).",
    ),
    FactorSpec(
        name="talib_ht_sine_sine",
        compute=lambda close: _ht_extract(close, "sine"),
        inputs=_C,
        lookback=63,
        category="technical",
        description="Causal Ehlers Hilbert Transform sine wave.",
    ),
    FactorSpec(
        name="talib_macdfix_hist",
        compute=_macdfix_hist,
        inputs=_C,
        lookback=34,
        category="technical",
        description="TA-Lib MACDFIX(9) histogram (macd - signal).",
    ),
    FactorSpec(
        name="talib_macdfix_macd",
        compute=_macdfix_macd,
        inputs=_C,
        lookback=34,
        category="technical",
        description="TA-Lib MACDFIX(9) MACD line.",
    ),
    FactorSpec(
        name="talib_macdfix_signal",
        compute=_macdfix_signal,
        inputs=_C,
        lookback=34,
        category="technical",
        description="TA-Lib MACDFIX(9) 9-day signal line.",
    ),
    FactorSpec(
        name="talib_macd_dea",
        compute=_macd_dea,
        inputs=_C,
        lookback=34,
        category="technical",
        description="TA-Lib MACD(12, 26, 9) signal line (DEA).",
    ),
    FactorSpec(
        name="talib_macd_dif",
        compute=_macd_dif,
        inputs=_C,
        lookback=26,
        category="technical",
        description="TA-Lib MACD(12, 26, 9) fast-slow EMA difference (DIF).",
    ),
    FactorSpec(
        name="talib_macd_hist",
        compute=_macd_hist,
        inputs=_C,
        lookback=34,
        category="technical",
        description="TA-Lib MACD(12, 26, 9) histogram (DIF - DEA).",
    ),
)

__all__ = ["_TECHNICAL_TALIB_BATCH2C_FACTORS"]
