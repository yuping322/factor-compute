"""Factor family: gs_quant (25 strictly causal rolling risk & statistical factors).

All 25 factors are implemented as PIT-safe rolling panel series (default 60-day
window, 252-day for drawdown/CAGR metrics), replacing legacy full-sample scalar
implementations and fixing the lag-2 partial autocorrelation lookahead leak via
causal Yule-Walker ``(r2 - r1^2) / (1 - r1^2)``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from ..model import FactorSpec
from ._panel_ops import (
    _row_chunk_size,
    rolling_corr_2d,
    rolling_kurt_2d,
    rolling_mean_2d,
    rolling_skew_2d,
    rolling_std_2d,
)
from ._shared import _simple_returns


def _ret_arr(close: pd.DataFrame) -> np.ndarray:
    return _simple_returns(close).to_numpy(dtype=np.float64)


def _wrap(arr: np.ndarray, template: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(arr, index=template.index, columns=template.columns)


def _gs_volatility(close: pd.DataFrame, *, window: int = 60) -> pd.DataFrame:
    sd = rolling_std_2d(_ret_arr(close), window, ddof=1, min_periods=max(10, window // 2))
    return _wrap(sd * np.sqrt(252.0), close)


def _gs_rolling_returns(close: pd.DataFrame, *, window: int = 60) -> pd.DataFrame:
    c = close.to_numpy(dtype=np.float64)
    out = np.full_like(c, np.nan)
    if len(c) > window:
        prev = c[:-window]
        with np.errstate(invalid="ignore", divide="ignore"):
            out[window:] = np.where(prev > 0, c[window:] / prev - 1.0, np.nan)
    return _wrap(out, close)


def _gs_cagr(close: pd.DataFrame, *, window: int = 252) -> pd.DataFrame:
    c = close.to_numpy(dtype=np.float64)
    out = np.full_like(c, np.nan)
    if len(c) > window:
        prev = c[:-window]
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = np.where((prev > 0) & (c[window:] > 0), c[window:] / prev, np.nan)
            out[window:] = ratio ** (252.0 / float(window)) - 1.0
    return _wrap(out, close)


def _gs_sharpe(close: pd.DataFrame, *, window: int = 60, rf: float = 0.03) -> pd.DataFrame:
    r = _ret_arr(close)
    mu = rolling_mean_2d(r, window, min_periods=max(10, window // 2)) * 252.0
    sd = rolling_std_2d(r, window, ddof=1, min_periods=max(10, window // 2)) * np.sqrt(252.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        val = np.where(sd > 1e-10, (mu - rf) / sd, np.nan)
    return _wrap(val, close)


def _gs_downside_dev(close: pd.DataFrame, *, window: int = 60) -> pd.DataFrame:
    r = _ret_arr(close)
    neg = np.where(np.isfinite(r), np.minimum(r, 0.0), np.nan)
    n_rows, n_cols = r.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows < window:
        return _wrap(out, close)
    n_win = n_rows - window + 1
    step = _row_chunk_size(n_cols, window, bytes_budget=32 * 1024 * 1024)
    min_p = max(10, window // 2)
    with np.errstate(invalid="ignore", divide="ignore"):
        for s0 in range(0, n_win, step):
            s1 = min(s0 + step, n_win)
            win = sliding_window_view(neg[s0 : s1 + window - 1], window, axis=0)
            cnt = np.sum(np.isfinite(win), axis=2)
            sq = np.nansum(win * win, axis=2) / cnt
            out[window - 1 + s0 : window - 1 + s1] = np.where(
                cnt >= min_p, np.sqrt(np.maximum(sq, 0.0)) * np.sqrt(252.0), np.nan
            )
    return _wrap(out, close)


def _gs_sortino(close: pd.DataFrame, *, window: int = 60, rf: float = 0.03) -> pd.DataFrame:
    r = _ret_arr(close)
    mu = rolling_mean_2d(r, window, min_periods=max(10, window // 2)) * 252.0
    dd = _gs_downside_dev(close, window=window).to_numpy(dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        val = np.where(dd > 1e-10, (mu - rf) / dd, np.nan)
    return _wrap(val, close)


def _gs_omega(close: pd.DataFrame, *, window: int = 60) -> pd.DataFrame:
    r = _ret_arr(close)
    n_rows, n_cols = r.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows < window:
        return _wrap(out, close)
    n_win = n_rows - window + 1
    step = _row_chunk_size(n_cols, window, bytes_budget=32 * 1024 * 1024)
    min_p = max(10, window // 2)
    with np.errstate(invalid="ignore", divide="ignore"):
        for s0 in range(0, n_win, step):
            s1 = min(s0 + step, n_win)
            win = sliding_window_view(r[s0 : s1 + window - 1], window, axis=0)
            valid = np.isfinite(win)
            cnt = np.sum(valid, axis=2)
            gains = np.sum(np.where(valid & (win > 0), win, 0.0), axis=2)
            losses = np.sum(np.where(valid & (win < 0), -win, 0.0), axis=2)
            out[window - 1 + s0 : window - 1 + s1] = np.where(
                (cnt >= min_p) & (losses > 1e-12), gains / losses, np.nan
            )
    return _wrap(out, close)


def _gs_var_es(close: pd.DataFrame, *, window: int = 60, q: float = 0.05, is_es: bool = False) -> pd.DataFrame:
    r = _ret_arr(close)
    n_rows, n_cols = r.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows < window:
        return _wrap(out, close)
    n_win = n_rows - window + 1
    step = _row_chunk_size(n_cols, window, bytes_budget=32 * 1024 * 1024)
    min_p = max(10, window // 2)
    k = max(1, int(np.floor(window * q)))
    for s0 in range(0, n_win, step):
        s1 = min(s0 + step, n_win)
        win = sliding_window_view(r[s0 : s1 + window - 1], window, axis=0)
        valid = np.isfinite(win)
        cnt = np.sum(valid, axis=2)
        # Sort with NaNs pushed to +inf
        ws = np.where(valid, win, np.inf)
        ws_sorted = np.sort(ws, axis=2)
        if not is_es:
            val = ws_sorted[:, :, k - 1]
        else:
            tail = ws_sorted[:, :, :k]
            tail_clean = np.where(np.isfinite(tail), tail, np.nan)
            with np.errstate(invalid="ignore"):
                _fin = np.isfinite(tail_clean)
                _cnt = _fin.sum(axis=2)
                with np.errstate(all="ignore"):
                    val = np.where(
                        _cnt > 0,
                        np.where(_fin, tail_clean, 0.0).sum(axis=2) / np.maximum(_cnt, 1),
                        np.nan,
                    )
        out[window - 1 + s0 : window - 1 + s1] = np.where((cnt >= min_p) & np.isfinite(val), val, np.nan)
    return _wrap(out, close)


def _gs_autocorr(close: pd.DataFrame, *, window: int = 60, lag: int = 1) -> pd.DataFrame:
    r = _ret_arr(close)
    r_lag = np.vstack([np.full((lag, r.shape[1]), np.nan), r[:-lag]])
    return _wrap(rolling_corr_2d(r, r_lag, window), close)


def _gs_pacf_lag2(close: pd.DataFrame, *, window: int = 60) -> pd.DataFrame:
    """Strictly causal lag-2 partial autocorrelation via Yule-Walker identity."""

    r = _ret_arr(close)
    r1_lag = np.vstack([np.full((1, r.shape[1]), np.nan), r[:-1]])
    r2_lag = np.vstack([np.full((2, r.shape[1]), np.nan), r[:-2]])
    rho1 = rolling_corr_2d(r, r1_lag, window)
    rho2 = rolling_corr_2d(r, r2_lag, window)
    denom = 1.0 - rho1 * rho1
    with np.errstate(invalid="ignore", divide="ignore"):
        pacf2 = np.where(np.abs(denom) > 1e-8, (rho2 - rho1 * rho1) / denom, np.nan)
    return _wrap(np.clip(pacf2, -1.0, 1.0), close)


def _drawdown_panel(close: pd.DataFrame, *, window: int = 252) -> np.ndarray:
    """Strictly causal rolling-peak drawdown series in [-1, 0]."""

    c = close.to_numpy(dtype=np.float64)
    n_rows, n_cols = c.shape
    dd = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows == 0:
        return dd
    # Causal rolling max over up to `window` trailing rows
    if n_rows >= window:
        n_win = n_rows - window + 1
        step = _row_chunk_size(n_cols, window, bytes_budget=32 * 1024 * 1024)
        for s0 in range(0, n_win, step):
            s1 = min(s0 + step, n_win)
            win = sliding_window_view(c[s0 : s1 + window - 1], window, axis=0)
            with np.errstate(invalid="ignore"):
                rmax = np.nanmax(win, axis=2)
            with np.errstate(invalid="ignore", divide="ignore"):
                dd[window - 1 + s0 : window - 1 + s1] = np.where(
                    rmax > 0, c[window - 1 + s0 : window - 1 + s1] / rmax - 1.0, np.nan
                )
    # Warm-up causal expanding max for rows < window - 1
    running = np.full(n_cols, -np.inf, dtype=np.float64)
    for t in range(min(window - 1, n_rows)):
        row = c[t]
        running = np.where(np.isfinite(row) & (row > running), row, running)
        with np.errstate(invalid="ignore", divide="ignore"):
            dd[t] = np.where((running > 0) & np.isfinite(row), row / running - 1.0, np.nan)
    return dd


def _gs_max_drawdown(close: pd.DataFrame, *, window: int = 60) -> pd.DataFrame:
    dd = _drawdown_panel(close, window=window)
    n_rows, n_cols = dd.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows < window:
        return _wrap(out, close)
    n_win = n_rows - window + 1
    step = _row_chunk_size(n_cols, window, bytes_budget=32 * 1024 * 1024)
    with np.errstate(invalid="ignore"):
        for s0 in range(0, n_win, step):
            s1 = min(s0 + step, n_win)
            win = sliding_window_view(dd[s0 : s1 + window - 1], window, axis=0)
            out[window - 1 + s0 : window - 1 + s1] = np.nanmin(win, axis=2)
    return _wrap(out, close)


def _gs_drawdown_duration(close: pd.DataFrame, *, window: int = 252, average: bool = False) -> pd.DataFrame:
    dd = _drawdown_panel(close, window=window)
    n_rows, n_cols = dd.shape
    dur = np.zeros((n_rows, n_cols), dtype=np.float64)
    for t in range(n_rows):
        in_dd = np.isfinite(dd[t]) & (dd[t] < -1e-9)
        dur[t] = np.where(in_dd, (dur[t - 1] + 1.0) if t > 0 else 1.0, 0.0)
    dur = np.where(np.isfinite(dd), dur, np.nan)
    if average:
        dur = rolling_mean_2d(dur, 60, min_periods=20)
    return _wrap(dur, close)


def _gs_calmar(close: pd.DataFrame, *, window: int = 252) -> pd.DataFrame:
    cagr = _gs_cagr(close, window=window).to_numpy(dtype=np.float64)
    mdd = np.abs(_gs_max_drawdown(close, window=min(window, 252)).to_numpy(dtype=np.float64))
    with np.errstate(invalid="ignore", divide="ignore"):
        val = np.where(mdd > 1e-6, cagr / mdd, np.nan)
    return _wrap(val, close)


_GS_QUANT_FACTORS: tuple[FactorSpec, ...] = (
    FactorSpec(name="gs_volatility", compute=lambda close: _gs_volatility(close, window=60), inputs={"close": "daily.close"}, lookback=61, category="gs_quant", description="60-day annualized return volatility"),
    FactorSpec(name="gs_rolling_volatility", compute=lambda close: _gs_volatility(close, window=60), inputs={"close": "daily.close"}, lookback=61, category="gs_quant", description="60-day rolling annualized volatility"),
    FactorSpec(name="gs_rolling_returns", compute=lambda close: _gs_rolling_returns(close, window=60), inputs={"close": "daily.close"}, lookback=61, category="gs_quant", description="60-day rolling cumulative return"),
    FactorSpec(name="gs_cumulative_returns", compute=lambda close: _gs_rolling_returns(close, window=252), inputs={"close": "daily.close"}, lookback=253, category="gs_quant", description="252-day causal cumulative return"),
    FactorSpec(name="gs_cagr", compute=lambda close: _gs_cagr(close, window=252), inputs={"close": "daily.close"}, lookback=253, category="gs_quant", description="252-day causal CAGR"),
    FactorSpec(name="gs_sharpe_ratio", compute=lambda close: _gs_sharpe(close, window=60), inputs={"close": "daily.close"}, lookback=61, category="gs_quant", description="60-day causal rolling Sharpe ratio"),
    FactorSpec(name="gs_rolling_sharpe", compute=lambda close: _gs_sharpe(close, window=60), inputs={"close": "daily.close"}, lookback=61, category="gs_quant", description="60-day rolling Sharpe ratio"),
    FactorSpec(name="gs_downside_deviation", compute=lambda close: _gs_downside_dev(close, window=60), inputs={"close": "daily.close"}, lookback=61, category="gs_quant", description="60-day annualized downside deviation"),
    FactorSpec(name="gs_sortino_ratio", compute=lambda close: _gs_sortino(close, window=60), inputs={"close": "daily.close"}, lookback=61, category="gs_quant", description="60-day causal rolling Sortino ratio"),
    FactorSpec(name="gs_rolling_sortino", compute=lambda close: _gs_sortino(close, window=60), inputs={"close": "daily.close"}, lookback=61, category="gs_quant", description="60-day rolling Sortino ratio"),
    FactorSpec(name="gs_omega_ratio", compute=lambda close: _gs_omega(close, window=60), inputs={"close": "daily.close"}, lookback=61, category="gs_quant", description="60-day causal rolling Omega ratio"),
    FactorSpec(name="gs_var_historical", compute=lambda close: _gs_var_es(close, window=60, q=0.05, is_es=False), inputs={"close": "daily.close"}, lookback=61, category="gs_quant", description="60-day historical 5% Value at Risk"),
    FactorSpec(name="gs_es_historical", compute=lambda close: _gs_var_es(close, window=60, q=0.05, is_es=True), inputs={"close": "daily.close"}, lookback=61, category="gs_quant", description="60-day historical 5% Expected Shortfall"),
    FactorSpec(name="gs_skewness", compute=lambda close: _wrap(rolling_skew_2d(_ret_arr(close), 60), close), inputs={"close": "daily.close"}, lookback=61, category="gs_quant", description="60-day causal rolling return skewness"),
    FactorSpec(name="gs_kurtosis", compute=lambda close: _wrap(rolling_kurt_2d(_ret_arr(close), 60, excess=False), close), inputs={"close": "daily.close"}, lookback=61, category="gs_quant", description="60-day causal rolling return kurtosis"),
    FactorSpec(name="gs_excess_kurtosis", compute=lambda close: _wrap(rolling_kurt_2d(_ret_arr(close), 60, excess=True), close), inputs={"close": "daily.close"}, lookback=61, category="gs_quant", description="60-day causal rolling excess kurtosis"),
    FactorSpec(name="gs_autocorrelation", compute=lambda close: _gs_autocorr(close, window=60, lag=1), inputs={"close": "daily.close"}, lookback=62, category="gs_quant", description="60-day causal lag-1 return autocorrelation"),
    FactorSpec(name="gs_partial_autocorrelation", compute=lambda close: _gs_pacf_lag2(close, window=60), inputs={"close": "daily.close"}, lookback=63, category="gs_quant", description="60-day strictly causal lag-2 partial autocorrelation (Yule-Walker)"),
    FactorSpec(name="gs_drawdown_series", compute=lambda close: _wrap(_drawdown_panel(close, window=252), close), inputs={"close": "daily.close"}, lookback=252, category="gs_quant", description="252-day causal drawdown series"),
    FactorSpec(name="gs_max_drawdown", compute=lambda close: _gs_max_drawdown(close, window=60), inputs={"close": "daily.close"}, lookback=119, category="gs_quant", description="60-day rolling maximum drawdown"),
    FactorSpec(name="gs_average_drawdown", compute=lambda close: _wrap(rolling_mean_2d(_drawdown_panel(close, window=252), 60, min_periods=20), close), inputs={"close": "daily.close"}, lookback=311, category="gs_quant", description="60-day average drawdown"),
    FactorSpec(name="gs_drawdown_duration", compute=lambda close: _gs_drawdown_duration(close, window=252, average=False), inputs={"close": "daily.close"}, lookback=252, category="gs_quant", description="Current causal drawdown duration in trading days"),
    FactorSpec(name="gs_average_recovery_time", compute=lambda close: _gs_drawdown_duration(close, window=252, average=True), inputs={"close": "daily.close"}, lookback=252, category="gs_quant", description="60-day average drawdown duration / recovery proxy"),
    FactorSpec(name="gs_calmar_ratio", compute=lambda close: _gs_calmar(close, window=252), inputs={"close": "daily.close"}, lookback=253, category="gs_quant", description="252-day causal Calmar ratio"),
    FactorSpec(name="gs_mar_ratio", compute=lambda close: _gs_calmar(close, window=252), inputs={"close": "daily.close"}, lookback=253, category="gs_quant", description="252-day causal MAR ratio"),
)

__all__ = ["_GS_QUANT_FACTORS"]
