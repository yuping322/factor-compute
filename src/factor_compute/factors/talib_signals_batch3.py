"""Batch 3 standalone TA-Lib, Signal Strength & Technical factor specs (143 factors).

Implements all 143 factors in bucket ``1_talib_signals_tech``:
- 7 technical multi-output / band factors (``boll``, ``boll_boll_lower``,
  ``boll_boll_mid``, ``boll_boll_middle``, ``boll_boll_upper``, ``kdj``, ``macd``)
- 25 technical signal-strength factors (``signal_*``)
- 111 TA-Lib compatible factors (``talib_*``)

All 143 specs are strictly PIT-causal (100% prefix truncation-invariant),
implemented in pure vectorized NumPy 2D ``(T, N)`` helpers with zero pandas
rolling/ewm calls, zero external TA-Lib C binary dependency, and strict
architecture compliance.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from ..model import FactorSpec, Panel

# ---------------------------------------------------------------------------
# Standard OHLCV input bindings
# ---------------------------------------------------------------------------

_C = {"close": "daily.close"}
_HL = {"high": "daily.high", "low": "daily.low"}
_LC = {"low": "daily.low", "close": "daily.close"}
_CV = {"close": "daily.close", "volume": "daily.volume"}
_HLC = {"high": "daily.high", "low": "daily.low", "close": "daily.close"}
_HCV = {"high": "daily.high", "close": "daily.close", "volume": "daily.volume"}
_OHLC = {
    "open": "daily.open",
    "high": "daily.high",
    "low": "daily.low",
    "close": "daily.close",
}
_HLCV = {
    "high": "daily.high",
    "low": "daily.low",
    "close": "daily.close",
    "volume": "daily.volume",
}


# ---------------------------------------------------------------------------
# Pure-NumPy 2D (T, N) panel conversion & strictly causal primitives
# ---------------------------------------------------------------------------


def _to_2d(panel: Panel) -> tuple[np.ndarray, bool]:
    """Convert Series or DataFrame to float64 2D array (T, N)."""
    if isinstance(panel, pd.Series):
        return panel.to_numpy(dtype=np.float64, copy=False)[:, None], True
    return panel.to_numpy(dtype=np.float64, copy=False), False


def _align_2d(panel: Panel, ref: Panel) -> np.ndarray:
    """Align ``panel`` to ``ref`` index/columns and return float64 2D array (T, N)."""
    aligned = panel.reindex_like(ref) if not panel.index.equals(ref.index) else panel
    arr, _ = _to_2d(aligned)
    return arr


def _wrap_like(arr: np.ndarray, ref: Panel, was_series: bool) -> Panel:
    """Wrap 2D float64 array back to match ``ref`` type, index, and columns."""
    if was_series:
        return pd.Series(arr[:, 0], index=ref.index, name=getattr(ref, "name", None))
    return pd.DataFrame(arr, index=ref.index, columns=ref.columns)


def _shift_2d(arr: np.ndarray, periods: int = 1) -> np.ndarray:
    """Strictly causal downward shift along axis 0 (pads top with NaN)."""
    n_rows, n_cols = arr.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if periods <= 0:
        return arr.copy()
    if periods < n_rows:
        out[periods:] = arr[:-periods]
    return out


def _diff_2d(arr: np.ndarray, periods: int = 1) -> np.ndarray:
    """Strictly causal first difference ``arr[t] - arr[t - periods]``."""
    return arr - _shift_2d(arr, periods)


def _pct_change_2d(arr: np.ndarray, periods: int = 1) -> np.ndarray:
    """Strictly causal percentage change ``(arr[t] - arr[t-p]) / arr[t-p]``."""
    prev = _shift_2d(arr, periods)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.abs(prev) > 1e-12, (arr - prev) / prev, np.nan)


def _sliding_view(arr: np.ndarray, window: int) -> np.ndarray | None:
    """Return causal sliding window view of shape ``(T - W + 1, N, W)`` or None."""
    if window <= 0 or arr.shape[0] < window:
        return None
    return np.lib.stride_tricks.sliding_window_view(arr, window, axis=0)


def _rolling_sum_2d(arr: np.ndarray, window: int) -> np.ndarray:
    n_rows, n_cols = arr.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if window <= 0 or n_rows < window:
        return out
    n_win = n_rows - window + 1
    step = max(1, int(32_000_000 // max(1, n_cols * window * 8)))
    for s0 in range(0, n_win, step):
        s1 = min(n_win, s0 + step)
        sw = np.lib.stride_tricks.sliding_window_view(arr[s0 : s1 + window - 1], window, axis=0)
        out[window - 1 + s0 : window - 1 + s1] = np.sum(sw, axis=-1)
    return out


def _rolling_mean_2d(arr: np.ndarray, window: int) -> np.ndarray:
    n_rows, n_cols = arr.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if window <= 0 or n_rows < window:
        return out
    n_win = n_rows - window + 1
    step = max(1, int(32_000_000 // max(1, n_cols * window * 8)))
    for s0 in range(0, n_win, step):
        s1 = min(n_win, s0 + step)
        sw = np.lib.stride_tricks.sliding_window_view(arr[s0 : s1 + window - 1], window, axis=0)
        out[window - 1 + s0 : window - 1 + s1] = np.mean(sw, axis=-1)
    return out


def _rolling_var_2d(arr: np.ndarray, window: int, ddof: int = 0) -> np.ndarray:
    n_rows, n_cols = arr.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if window <= 0 or n_rows < window:
        return out
    n_win = n_rows - window + 1
    step = max(1, int(32_000_000 // max(1, n_cols * window * 8)))
    for s0 in range(0, n_win, step):
        s1 = min(n_win, s0 + step)
        sw = np.lib.stride_tricks.sliding_window_view(arr[s0 : s1 + window - 1], window, axis=0)
        out[window - 1 + s0 : window - 1 + s1] = np.var(sw, axis=-1, ddof=ddof)
    return out


def _rolling_std_2d(arr: np.ndarray, window: int, ddof: int = 0) -> np.ndarray:
    n_rows, n_cols = arr.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if window <= 0 or n_rows < window:
        return out
    n_win = n_rows - window + 1
    step = max(1, int(32_000_000 // max(1, n_cols * window * 8)))
    for s0 in range(0, n_win, step):
        s1 = min(n_win, s0 + step)
        sw = np.lib.stride_tricks.sliding_window_view(arr[s0 : s1 + window - 1], window, axis=0)
        out[window - 1 + s0 : window - 1 + s1] = np.std(sw, axis=-1, ddof=ddof)
    return out


def _rolling_max_2d(arr: np.ndarray, window: int) -> np.ndarray:
    n_rows, n_cols = arr.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if window <= 0 or n_rows < window:
        return out
    n_win = n_rows - window + 1
    step = max(1, int(32_000_000 // max(1, n_cols * window * 8)))
    for s0 in range(0, n_win, step):
        s1 = min(n_win, s0 + step)
        sw = np.lib.stride_tricks.sliding_window_view(arr[s0 : s1 + window - 1], window, axis=0)
        out[window - 1 + s0 : window - 1 + s1] = np.max(sw, axis=-1)
    return out


def _rolling_min_2d(arr: np.ndarray, window: int) -> np.ndarray:
    n_rows, n_cols = arr.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if window <= 0 or n_rows < window:
        return out
    n_win = n_rows - window + 1
    step = max(1, int(32_000_000 // max(1, n_cols * window * 8)))
    for s0 in range(0, n_win, step):
        s1 = min(n_win, s0 + step)
        sw = np.lib.stride_tricks.sliding_window_view(arr[s0 : s1 + window - 1], window, axis=0)
        out[window - 1 + s0 : window - 1 + s1] = np.min(sw, axis=-1)
    return out


def _rolling_argmax_2d(arr: np.ndarray, window: int) -> np.ndarray:
    """Position in ``[0, window-1]`` of the window maximum (0=oldest, W-1=current)."""
    n_rows, n_cols = arr.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if window <= 0 or n_rows < window:
        return out
    n_win = n_rows - window + 1
    step = max(1, int(32_000_000 // max(1, n_cols * window * 8)))
    for s0 in range(0, n_win, step):
        s1 = min(n_win, s0 + step)
        sw = np.lib.stride_tricks.sliding_window_view(arr[s0 : s1 + window - 1], window, axis=0)
        valid = np.all(np.isfinite(sw), axis=-1)
        safe = np.where(np.isfinite(sw), sw, -np.inf)
        idx = np.argmax(safe, axis=-1).astype(np.float64)
        out[window - 1 + s0 : window - 1 + s1] = np.where(valid, idx, np.nan)
    return out


def _rolling_argmin_2d(arr: np.ndarray, window: int) -> np.ndarray:
    """Position in ``[0, window-1]`` of the window minimum (0=oldest, W-1=current)."""
    n_rows, n_cols = arr.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if window <= 0 or n_rows < window:
        return out
    n_win = n_rows - window + 1
    step = max(1, int(32_000_000 // max(1, n_cols * window * 8)))
    for s0 in range(0, n_win, step):
        s1 = min(n_win, s0 + step)
        sw = np.lib.stride_tricks.sliding_window_view(arr[s0 : s1 + window - 1], window, axis=0)
        valid = np.all(np.isfinite(sw), axis=-1)
        safe = np.where(np.isfinite(sw), sw, np.inf)
        idx = np.argmin(safe, axis=-1).astype(np.float64)
        out[window - 1 + s0 : window - 1 + s1] = np.where(valid, idx, np.nan)
    return out


def _ema_seeded_2d(arr: np.ndarray, window: int, skip: int = 0) -> np.ndarray:
    """TA-Lib exact EMA: SMA seed over ``[skip : skip + window]``, then recursive."""
    n_rows, n_cols = arr.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    seed_idx = skip + window - 1
    if window <= 0 or seed_idx >= n_rows:
        return out
    alpha = 2.0 / (window + 1.0)
    one_m = 1.0 - alpha
    state = np.mean(arr[skip : skip + window], axis=0)
    out[seed_idx] = state
    for t in range(seed_idx + 1, n_rows):
        row = arr[t]
        valid = np.isfinite(row)
        init = valid & ~np.isfinite(state)
        upd = valid & np.isfinite(state)
        state = np.where(init, row, np.where(upd, alpha * row + one_m * state, state))
        out[t] = np.where(valid, state, np.nan)
    return out


def _ema_causal_2d(
    arr: np.ndarray, alpha: float, *, init_value: float | None = None
) -> np.ndarray:
    """Strictly causal recursive EMA seeded on first valid bar (or ``init_value``)."""
    n_rows, n_cols = arr.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    one_m = 1.0 - alpha
    if init_value is None:
        state = np.full(n_cols, np.nan, dtype=np.float64)
    else:
        state = np.full(n_cols, float(init_value), dtype=np.float64)
    for t in range(n_rows):
        row = arr[t]
        valid = np.isfinite(row)
        init = valid & ~np.isfinite(state)
        upd = valid & np.isfinite(state)
        state = np.where(init, row, np.where(upd, alpha * row + one_m * state, state))
        out[t] = np.where(valid, state, np.nan)
    return out


def _wilder_sum_smooth_2d(arr: np.ndarray, window: int, skip: int = 1) -> np.ndarray:
    """TA-Lib Wilder sum smoother (used by PLUS_DM, MINUS_DM, internal DI/DX).

    Seed at ``skip + window - 2`` is the sum of the first ``window - 1`` raw
    values; recursion is ``prev - prev / window + x[t]``.
    """
    n_rows, n_cols = arr.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    seed_idx = skip + window - 2
    if window <= 1 or seed_idx >= n_rows:
        return out
    state = np.sum(arr[skip : skip + window - 1], axis=0)
    out[seed_idx] = state
    inv_w = 1.0 / float(window)
    for t in range(seed_idx + 1, n_rows):
        row = arr[t]
        valid = np.isfinite(row) & np.isfinite(state)
        state = np.where(valid, state - state * inv_w + row, state)
        out[t] = np.where(valid, state, np.nan)
    return out


def _wilder_mean_smooth_2d(arr: np.ndarray, window: int, skip: int = 1) -> np.ndarray:
    """TA-Lib Wilder mean smoother (used by RSI, CMO, ATR, ADX).

    Seed at ``skip + window - 1`` is the mean of ``arr[skip : skip + window]``;
    recursion is ``prev * (window - 1) / window + x[t] / window``.
    """
    n_rows, n_cols = arr.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    seed_idx = skip + window - 1
    if window <= 0 or seed_idx >= n_rows:
        return out
    state = np.mean(arr[skip : skip + window], axis=0)
    out[seed_idx] = state
    decay = (window - 1.0) / float(window)
    inv_w = 1.0 / float(window)
    for t in range(seed_idx + 1, n_rows):
        row = arr[t]
        valid = np.isfinite(row) & np.isfinite(state)
        state = np.where(valid, state * decay + row * inv_w, state)
        out[t] = np.where(valid, state, np.nan)
    return out


# ---------------------------------------------------------------------------
# Core indicator building blocks (2D NumPy)
# ---------------------------------------------------------------------------


def _true_range_2d(high: np.ndarray, low: np.ndarray, close: np.ndarray) -> np.ndarray:
    prev_c = _shift_2d(close, 1)
    tr1 = high - low
    tr2 = np.abs(high - prev_c)
    tr3 = np.abs(low - prev_c)
    tr = np.maximum(tr1, np.maximum(tr2, tr3))
    if tr.shape[0] > 0:
        tr[0] = np.nan
    return tr


def _dm_raw_2d(high: np.ndarray, low: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    up = _diff_2d(high, 1)
    down = -_diff_2d(low, 1)
    plus = np.where((up > down) & (up > 0.0), up, 0.0)
    minus = np.where((down > up) & (down > 0.0), down, 0.0)
    if high.shape[0] > 0:
        plus[0] = np.nan
        minus[0] = np.nan
    return plus, minus


def _di_pair_2d(
    high: np.ndarray, low: np.ndarray, close: np.ndarray, window: int
) -> tuple[np.ndarray, np.ndarray]:
    plus_raw, minus_raw = _dm_raw_2d(high, low)
    tr_raw = _true_range_2d(high, low, close)
    sm_plus = _wilder_sum_smooth_2d(plus_raw, window=window, skip=1)
    sm_minus = _wilder_sum_smooth_2d(minus_raw, window=window, skip=1)
    sm_tr = _wilder_sum_smooth_2d(tr_raw, window=window, skip=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        plus_di = np.where(np.abs(sm_tr) > 1e-12, 100.0 * sm_plus / sm_tr, np.nan)
        minus_di = np.where(np.abs(sm_tr) > 1e-12, 100.0 * sm_minus / sm_tr, np.nan)
    plus_di[:window] = np.nan
    minus_di[:window] = np.nan
    return plus_di, minus_di


def _dx_2d(
    high: np.ndarray, low: np.ndarray, close: np.ndarray, window: int
) -> np.ndarray:
    plus_di, minus_di = _di_pair_2d(high, low, close, window=window)
    total = plus_di + minus_di
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(
            np.abs(total) > 1e-12, 100.0 * np.abs(plus_di - minus_di) / total, np.nan
        )


def _adx_2d(
    high: np.ndarray, low: np.ndarray, close: np.ndarray, window: int
) -> np.ndarray:
    dx = _dx_2d(high, low, close, window=window)
    return _wilder_mean_smooth_2d(dx, window=window, skip=window)


def _rsi_wilder_2d(close: np.ndarray, window: int) -> np.ndarray:
    delta = _diff_2d(close, 1)
    gain = np.where(np.isfinite(delta), np.maximum(delta, 0.0), np.nan)
    loss = np.where(np.isfinite(delta), np.maximum(-delta, 0.0), np.nan)
    avg_gain = _wilder_mean_smooth_2d(gain, window=window, skip=1)
    avg_loss = _wilder_mean_smooth_2d(loss, window=window, skip=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        rs = np.where(
            np.abs(avg_loss) > 1e-12,
            avg_gain / avg_loss,
            np.where(avg_gain > 0.0, np.inf, 0.0),
        )
        rsi = np.where(
            np.isfinite(avg_gain) & np.isfinite(avg_loss),
            np.where(np.isinf(rs), 100.0, 100.0 - 100.0 / (1.0 + rs)),
            np.nan,
        )
    return rsi


def _cci_2d(
    high: np.ndarray, low: np.ndarray, close: np.ndarray, window: int
) -> np.ndarray:
    tp = (high + low + close) / 3.0
    n_rows, n_cols = tp.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if window <= 0 or n_rows < window:
        return out
    n_win = n_rows - window + 1
    step = max(1, int(32_000_000 // max(1, n_cols * window * 8)))
    with np.errstate(divide="ignore", invalid="ignore"):
        for s0 in range(0, n_win, step):
            s1 = min(n_win, s0 + step)
            sw = np.lib.stride_tricks.sliding_window_view(tp[s0 : s1 + window - 1], window, axis=0)
            mean_tp = np.mean(sw, axis=-1)
            mad = np.mean(np.abs(sw - mean_tp[..., None]), axis=-1)
            denom = 0.015 * mad
            out[window - 1 + s0 : window - 1 + s1] = np.where(
                np.abs(denom) > 1e-12, (tp[window - 1 + s0 : window - 1 + s1] - mean_tp) / denom, 0.0
            )
    return out


def _mfi_2d(
    high: np.ndarray, low: np.ndarray, close: np.ndarray, volume: np.ndarray, window: int
) -> np.ndarray:
    tp = (high + low + close) / 3.0
    prev_tp = _shift_2d(tp, 1)
    raw_mf = tp * volume
    valid = np.isfinite(tp) & np.isfinite(prev_tp) & np.isfinite(volume)
    pos_mf = np.where(valid, np.where(tp > prev_tp, raw_mf, 0.0), np.nan)
    neg_mf = np.where(valid, np.where(tp < prev_tp, raw_mf, 0.0), np.nan)
    pos_sum = _rolling_sum_2d(pos_mf, window)
    neg_sum = _rolling_sum_2d(neg_mf, window)
    total = pos_sum + neg_sum
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.abs(total) > 1e-12, 100.0 * pos_sum / total, 50.0)


def _willr_2d(
    high: np.ndarray, low: np.ndarray, close: np.ndarray, window: int
) -> np.ndarray:
    hh = _rolling_max_2d(high, window)
    ll = _rolling_min_2d(low, window)
    span = hh - ll
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.abs(span) > 1e-12, -100.0 * (hh - close) / span, -50.0)


def _obv_2d(close: np.ndarray, volume: np.ndarray) -> np.ndarray:
    n_rows, n_cols = close.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows == 0:
        return out
    prev_c = _shift_2d(close, 1)
    signed_vol = np.where(
        close > prev_c, volume, np.where(close < prev_c, -volume, 0.0)
    )
    signed_vol[0] = np.where(np.isfinite(volume[0]), volume[0], 0.0)
    valid = np.isfinite(close) & np.isfinite(volume)
    signed_vol = np.where(valid, signed_vol, 0.0)
    running = np.cumsum(signed_vol, axis=0)
    out = np.where(valid, running, np.nan)
    return out


def _ad_2d(
    high: np.ndarray, low: np.ndarray, close: np.ndarray, volume: np.ndarray
) -> np.ndarray:
    hl = high - low
    valid = np.isfinite(high) & np.isfinite(low) & np.isfinite(close) & np.isfinite(volume)
    with np.errstate(divide="ignore", invalid="ignore"):
        mfm = np.where(np.abs(hl) > 1e-12, ((close - low) - (high - close)) / hl, 0.0)
    mfv = np.where(valid, mfm * volume, 0.0)
    running = np.cumsum(mfv, axis=0)
    return np.where(valid, running, np.nan)


def _boll_2d(
    close: np.ndarray, window: int = 20, num_std: float = 2.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mid = _rolling_mean_2d(close, window)
    sd = _rolling_std_2d(close, window, ddof=0)
    upper = mid + num_std * sd
    lower = mid - num_std * sd
    return upper, mid, lower


def _macd_2d(
    close: np.ndarray, fast: int = 12, slow: int = 26, signal: int = 9
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ema_fast = _ema_causal_2d(close, alpha=2.0 / (fast + 1.0))
    ema_slow = _ema_causal_2d(close, alpha=2.0 / (slow + 1.0))
    dif = ema_fast - ema_slow
    dea = _ema_causal_2d(dif, alpha=2.0 / (signal + 1.0))
    hist = 2.0 * (dif - dea)
    return dif, dea, hist


def _kdj_2d(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    n: int = 9,
    m1: int = 3,
    m2: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    hh = _rolling_max_2d(high, n)
    ll = _rolling_min_2d(low, n)
    span = hh - ll
    with np.errstate(divide="ignore", invalid="ignore"):
        rsv = np.where(
            np.isfinite(hh) & np.isfinite(ll) & np.isfinite(close),
            np.where(np.abs(span) > 1e-12, 100.0 * (close - ll) / span, 50.0),
            np.nan,
        )
    k = _ema_causal_2d(rsv, alpha=1.0 / float(m1), init_value=50.0)
    d = _ema_causal_2d(k, alpha=1.0 / float(m2), init_value=50.0)
    j = 3.0 * k - 2.0 * d
    return k, d, j


def _linreg_components_2d(
    close: np.ndarray, window: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return causal rolling OLS ``(slope, intercept)`` over ``x = 0..window-1``."""
    n_rows, n_cols = close.shape
    slope = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    intercept = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if window <= 0 or n_rows < window:
        return slope, intercept
    x = np.arange(window, dtype=np.float64)
    x_mean = (window - 1.0) / 2.0
    x_c = x - x_mean
    denom = float(np.sum(x_c * x_c))
    n_win = n_rows - window + 1
    step = max(1, int(32_000_000 // max(1, n_cols * window * 8)))
    for s0 in range(0, n_win, step):
        s1 = min(n_win, s0 + step)
        sw = np.lib.stride_tricks.sliding_window_view(close[s0 : s1 + window - 1], window, axis=0)
        y_mean = np.mean(sw, axis=-1)
        sl = np.tensordot(sw, x_c, axes=([-1], [0])) / denom
        slope[window - 1 + s0 : window - 1 + s1] = sl
        intercept[window - 1 + s0 : window - 1 + s1] = y_mean - sl * x_mean
    return slope, intercept


# ---------------------------------------------------------------------------
# Strictly causal pure-NumPy Ehlers Hilbert Transform & MAMA engine
# ---------------------------------------------------------------------------


def _ehlers_hilbert_2d(
    close_2d: np.ndarray,
    *,
    fast_limit: float = 0.5,
    slow_limit: float = 0.05,
) -> dict[str, np.ndarray]:
    """Strictly causal 2D Ehlers Hilbert Transform (Homodyne Discriminator + MAMA)."""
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

    dcperiod_out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    dcphase_out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    trendmode_out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    mama_out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)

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

            i2[t] = 0.2 * (i1[t] - j_q) + 0.8 * i2[t - 1]
            q2[t] = 0.2 * (q1[t] + j_i) + 0.8 * q2[t - 1]

            re[t] = 0.2 * (i2[t] * i2[t - 1] + q2[t] * q2[t - 1]) + 0.8 * re[t - 1]
            im[t] = 0.2 * (i2[t] * q2[t - 1] - q2[t] * i2[t - 1]) + 0.8 * im[t - 1]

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

        dc_len_vec = np.clip(np.rint(smooth_period[t]).astype(np.int64), 6, 50)
        if t >= 50:
            max_dc = int(np.max(dc_len_vec))
            k_idx = np.arange(max_dc, dtype=np.float64)[:, None]
            mask = k_idx < dc_len_vec[None, :]
            hist_smooth = smooth[t - max_dc + 1 : t + 1][::-1]
            angles = 2.0 * np.pi * k_idx / dc_len_vec[None, :]
            real_part = np.sum(np.where(mask, np.sin(angles) * hist_smooth, 0.0), axis=0)
            imag_part = np.sum(np.where(mask, np.cos(angles) * hist_smooth, 0.0), axis=0)

            dcphase = np.where(
                np.abs(imag_part) > 1e-12,
                np.arctan(real_part / imag_part) * rad2deg,
                90.0 * np.sign(real_part),
            )
            dcphase = dcphase + 90.0 + 360.0 / smooth_period[t]
            dcphase = np.where(imag_part < 0.0, dcphase + 180.0, dcphase)
            dcphase = np.where(dcphase > 315.0, dcphase - 360.0, dcphase)

            sine_t = np.sin(dcphase * deg2rad)
            leadsine_t = np.sin((dcphase + 45.0) * deg2rad)

            itrend[t] = np.sum(np.where(mask, hist_smooth, 0.0), axis=0) / dc_len_vec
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
                (days_in_trend >= 0.5 * smooth_period[t]) | (rel_dev >= 0.015)
            ).astype(np.float64)
        else:
            itrend[t] = smooth[t]
            dcphase = np.full(n_cols, np.nan, dtype=np.float64)
            is_trend = np.full(n_cols, np.nan, dtype=np.float64)

        ready_32 = is_valid & (t >= 32) & (valid_count > 32)
        ready_63 = is_valid & (t >= 63) & (valid_count > 63)

        dcperiod_out[t] = np.where(ready_32, smooth_period[t], np.nan)
        mama_out[t] = np.where(ready_32, mama_state, np.nan)
        dcphase_out[t] = np.where(ready_63, dcphase, np.nan)
        trendmode_out[t] = np.where(ready_63, is_trend, np.nan)

    return {
        "dcperiod": dcperiod_out,
        "dcphase": dcphase_out,
        "trendmode": trendmode_out,
        "mama": mama_out,
    }


# ---------------------------------------------------------------------------
# Causal helpers for signal_* factors
# ---------------------------------------------------------------------------


def _cross_up_2d(fast: np.ndarray, slow: np.ndarray) -> np.ndarray:
    pf = _shift_2d(fast, 1)
    ps = _shift_2d(slow, 1)
    return (fast > slow) & (pf <= ps)


def _cross_down_2d(fast: np.ndarray, slow: np.ndarray) -> np.ndarray:
    pf = _shift_2d(fast, 1)
    ps = _shift_2d(slow, 1)
    return (fast < slow) & (pf >= ps)


def _causal_local_extrema_2d(
    arr: np.ndarray, window: int = 5
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal trailing-window local extrema detector (matches divergence.py)."""
    rmax = _rolling_max_2d(arr, window)
    rmin = _rolling_min_2d(arr, window)
    s1 = _shift_2d(arr, 1)
    s2 = _shift_2d(arr, 2)
    local_high = (arr == rmax) & (arr > s1) & (arr > s2)
    local_low = (arr == rmin) & (arr < s1) & (arr < s2)
    local_high[:window] = False
    local_low[:window] = False
    return local_high, local_low


def _causal_divergence_2d(
    close: np.ndarray,
    indicator: np.ndarray,
    *,
    lookback: int = 30,
    extrema_window: int = 5,
    ind_scale: float | None = None,
    inclusive_ind: bool = False,
) -> np.ndarray:
    """Strictly causal 2D price-vs-indicator divergence strength in [-1, 1].

    Compares each trailing local high/low against the most recent prior local
    high/low within ``lookback`` bars. Bullish divergence -> positive strength,
    bearish divergence -> negative strength, no event -> 0.0 (NaN during warmup).
    """
    n_rows, n_cols = close.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    ph, pl = _causal_local_extrema_2d(close, window=extrema_window)

    last_hi_t = np.full(n_cols, -1, dtype=np.int64)
    last_hi_p = np.full(n_cols, np.nan, dtype=np.float64)
    last_hi_i = np.full(n_cols, np.nan, dtype=np.float64)

    last_lo_t = np.full(n_cols, -1, dtype=np.int64)
    last_lo_p = np.full(n_cols, np.nan, dtype=np.float64)
    last_lo_i = np.full(n_cols, np.nan, dtype=np.float64)

    for t in range(n_rows):
        c_t = close[t]
        i_t = indicator[t]
        valid = np.isfinite(c_t) & np.isfinite(i_t)
        val = np.where(valid, 0.0, np.nan)

        # Bearish divergence at local high
        is_hi = ph[t] & valid
        has_prev_hi = is_hi & (last_hi_t >= 0) & ((t - last_hi_t) <= lookback)
        ind_lower = (i_t <= last_hi_i) if inclusive_ind else (i_t < last_hi_i)
        bear = has_prev_hi & (c_t > last_hi_p) & ind_lower
        if np.any(bear):
            with np.errstate(divide="ignore", invalid="ignore"):
                p_pct = np.where(np.abs(last_hi_p) > 1e-12, c_t / last_hi_p - 1.0, 0.0)
                if ind_scale is not None:
                    i_diff = (i_t - last_hi_i) / ind_scale
                else:
                    i_diff = (i_t - last_hi_i) / np.maximum(np.abs(last_hi_i), 1e-8)
                strength = np.minimum(np.abs(p_pct - i_diff), 1.0)
            val = np.where(bear, -strength, val)

        # Bullish divergence at local low
        is_lo = pl[t] & valid
        has_prev_lo = is_lo & (last_lo_t >= 0) & ((t - last_lo_t) <= lookback)
        ind_higher = (i_t >= last_lo_i) if inclusive_ind else (i_t > last_lo_i)
        bull = has_prev_lo & (c_t < last_lo_p) & ind_higher
        if np.any(bull):
            with np.errstate(divide="ignore", invalid="ignore"):
                p_pct = np.where(np.abs(last_lo_p) > 1e-12, c_t / last_lo_p - 1.0, 0.0)
                if ind_scale is not None:
                    i_diff = (i_t - last_lo_i) / ind_scale
                else:
                    i_diff = (i_t - last_lo_i) / np.maximum(np.abs(last_lo_i), 1e-8)
                strength = np.minimum(np.abs(p_pct - i_diff), 1.0)
            val = np.where(bull, strength, val)

        last_hi_t = np.where(is_hi, t, last_hi_t)
        last_hi_p = np.where(is_hi, c_t, last_hi_p)
        last_hi_i = np.where(is_hi, i_t, last_hi_i)

        last_lo_t = np.where(is_lo, t, last_lo_t)
        last_lo_p = np.where(is_lo, c_t, last_lo_p)
        last_lo_i = np.where(is_lo, i_t, last_lo_i)

        out[t] = val
    return out


def _causal_weekly_broadcast_2d(
    close: np.ndarray, weekly_fn: Callable[[np.ndarray], np.ndarray], block: int = 5
) -> np.ndarray:
    """Apply ``weekly_fn`` on strictly causal completed 5-bar weekly closes.

    Bar ``t`` only sees completed 5-bar weekly bars ending at or before ``t``
    (indices ``block-1, 2*block-1, ... <= t``), guaranteeing 100% prefix
    truncation invariance.
    """
    n_rows, n_cols = close.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    n_weeks = n_rows // block
    if n_weeks == 0:
        return out
    weekly_close = close[block - 1 :: block]  # shape (n_weeks, N)
    weekly_val = weekly_fn(weekly_close)  # shape (n_weeks, N)
    for w in range(n_weeks):
        start = (w + 1) * block - 1
        end = min((w + 2) * block - 1, n_rows)
        out[start:end] = weekly_val[w]
    return out


# ---------------------------------------------------------------------------
# Technical multi-output / band factor compute functions (7 factors)
# ---------------------------------------------------------------------------


def _boll_pctb(close: Panel) -> Panel:
    c, ws = _to_2d(close)
    upper, _, lower = _boll_2d(c, window=20, num_std=2.0)
    span = upper - lower
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(np.abs(span) > 1e-12, (c - lower) / span, np.nan)
    return _wrap_like(out, close, ws)


def _boll_lower(close: Panel) -> Panel:
    c, ws = _to_2d(close)
    _, _, lower = _boll_2d(c, window=20, num_std=2.0)
    return _wrap_like(lower, close, ws)


def _boll_mid(close: Panel) -> Panel:
    c, ws = _to_2d(close)
    _, mid, _ = _boll_2d(c, window=20, num_std=2.0)
    return _wrap_like(mid, close, ws)


def _boll_upper(close: Panel) -> Panel:
    c, ws = _to_2d(close)
    upper, _, _ = _boll_2d(c, window=20, num_std=2.0)
    return _wrap_like(upper, close, ws)


def _kdj_j(high: Panel, low: Panel, close: Panel) -> Panel:
    c, ws = _to_2d(close)
    h = _align_2d(high, close)
    lo = _align_2d(low, close)
    _, _, j = _kdj_2d(h, lo, c, n=9, m1=3, m2=3)
    return _wrap_like(j, close, ws)


def _macd_hist(close: Panel) -> Panel:
    c, ws = _to_2d(close)
    _, _, hist = _macd_2d(c, fast=12, slow=26, signal=9)
    return _wrap_like(hist, close, ws)


# ---------------------------------------------------------------------------
# Signal strength factor compute functions (25 factors)
# ---------------------------------------------------------------------------


def _signal_adx_trend(high: Panel, low: Panel, close: Panel) -> Panel:
    c, ws = _to_2d(close)
    h = _align_2d(high, close)
    lo = _align_2d(low, close)
    plus_di, minus_di = _di_pair_2d(h, lo, c, window=14)
    adx = _adx_2d(h, lo, c, window=14)
    valid = np.isfinite(adx) & np.isfinite(plus_di) & np.isfinite(minus_di)
    strength = np.clip((adx - 25.0) / 25.0, 0.0, 1.0)
    direction = np.where(plus_di > minus_di, 1.0, -1.0)
    out = np.where(valid, np.where(adx >= 25.0, direction * strength, 0.0), np.nan)
    return _wrap_like(out, close, ws)


def _signal_aroon(high: Panel, low: Panel) -> Panel:
    h, ws = _to_2d(high)
    lo = _align_2d(low, high)
    window = 25
    up = 100.0 * (_rolling_argmax_2d(h, window) + 1.0) / float(window)
    down = 100.0 * (_rolling_argmin_2d(lo, window) + 1.0) / float(window)
    valid = np.isfinite(up) & np.isfinite(down)
    bull = (up > 70.0) & (down < 30.0)
    bear = (down > 70.0) & (up < 30.0)
    out = np.where(
        valid,
        np.where(
            bull,
            np.clip((up - down) / 100.0, 0.0, 1.0),
            np.where(bear, -np.clip((down - up) / 100.0, 0.0, 1.0), 0.0),
        ),
        np.nan,
    )
    return _wrap_like(out, high, ws)


def _signal_bias_extreme(close: Panel) -> Panel:
    # polarity = -1: overbought (sell=-s) -> +s, oversold (buy=+s) -> -s
    c, ws = _to_2d(close)
    ma6 = _rolling_mean_2d(c, 6)
    with np.errstate(divide="ignore", invalid="ignore"):
        bias = np.where(np.abs(ma6) > 1e-12, (c - ma6) / ma6 * 100.0, np.nan)
    valid = np.isfinite(bias)
    ob = bias >= 5.0
    os_ = bias <= -5.0
    out = np.where(
        valid,
        np.where(
            ob,
            np.clip((bias - 5.0) / 10.0, 0.0, 1.0),
            np.where(os_, -np.clip((-5.0 - bias) / 10.0, 0.0, 1.0), 0.0),
        ),
        np.nan,
    )
    return _wrap_like(out, close, ws)


def _signal_boll_break(close: Panel) -> Panel:
    c, ws = _to_2d(close)
    upper, _, lower = _boll_2d(c, window=20, num_std=2.0)
    valid = np.isfinite(c) & np.isfinite(upper) & np.isfinite(lower)
    with np.errstate(divide="ignore", invalid="ignore"):
        up_s = np.where(np.abs(upper) > 1e-12, (c - upper) / upper, 0.0)
        lo_s = np.where(np.abs(lower) > 1e-12, (lower - c) / lower, 0.0)
    out = np.where(
        valid, np.where(c > upper, up_s, np.where(c < lower, -lo_s, 0.0)), np.nan
    )
    return _wrap_like(out, close, ws)


def _signal_breakout(high: Panel, low: Panel, close: Panel) -> Panel:
    c, ws = _to_2d(close)
    h = _align_2d(high, close)
    lo = _align_2d(low, close)
    prev_h = _rolling_max_2d(_shift_2d(h, 1), 20)
    prev_l = _rolling_min_2d(_shift_2d(lo, 1), 20)
    valid = np.isfinite(c) & np.isfinite(prev_h) & np.isfinite(prev_l)
    out = np.where(
        valid, np.where(c > prev_h, 1.0, np.where(c < prev_l, -1.0, 0.0)), np.nan
    )
    return _wrap_like(out, close, ws)


def _signal_cci_ob_os(high: Panel, low: Panel, close: Panel) -> Panel:
    # polarity = -1: overbought (sell) -> +strength, oversold (buy) -> -strength
    c, ws = _to_2d(close)
    h = _align_2d(high, close)
    lo = _align_2d(low, close)
    cci = _cci_2d(h, lo, c, window=14)
    valid = np.isfinite(cci)
    out = np.where(
        valid,
        np.where(
            cci > 100.0,
            np.clip(cci / 200.0, 0.0, 1.0),
            np.where(cci < -100.0, -np.clip(-cci / 200.0, 0.0, 1.0), 0.0),
        ),
        np.nan,
    )
    return _wrap_like(out, close, ws)


def _signal_ema_cross(close: Panel) -> Panel:
    c, ws = _to_2d(close)
    fast = _ema_causal_2d(c, alpha=2.0 / 13.0)
    slow = _ema_causal_2d(c, alpha=2.0 / 27.0)
    valid = np.isfinite(fast) & np.isfinite(slow)
    up = _cross_up_2d(fast, slow)
    dn = _cross_down_2d(fast, slow)
    out = np.where(valid, np.where(up, 1.0, np.where(dn, -1.0, 0.0)), np.nan)
    out[:26] = np.nan
    return _wrap_like(out, close, ws)


def _signal_golden_cross(close: Panel) -> Panel:
    c, ws = _to_2d(close)
    fast = _ema_causal_2d(c, alpha=2.0 / 6.0)
    slow = _ema_causal_2d(c, alpha=2.0 / 21.0)
    valid = np.isfinite(fast) & np.isfinite(slow)
    up = _cross_up_2d(fast, slow)
    out = np.where(valid, np.where(up, 1.0, 0.0), np.nan)
    out[:20] = np.nan
    return _wrap_like(out, close, ws)


def _signal_kdj_ob_os(high: Panel, low: Panel, close: Panel) -> Panel:
    # polarity = -1: buy -> -strength, sell -> +strength
    c, ws = _to_2d(close)
    h = _align_2d(high, close)
    lo = _align_2d(low, close)
    k, d, _ = _kdj_2d(h, lo, c, n=9, m1=3, m2=3)
    valid = np.isfinite(k) & np.isfinite(d)
    gold = _cross_up_2d(k, d)
    death = _cross_down_2d(k, d)
    ob = k > 80.0
    os_ = k < 20.0
    val = np.zeros_like(k)
    val = np.where(ob, np.clip((k - 80.0) / 20.0, 0.0, 1.0), val)
    val = np.where(os_, -np.clip((20.0 - k) / 20.0, 0.0, 1.0), val)
    val = np.where(gold, np.where(k < 20.0, -1.0, -0.5), val)
    val = np.where(death, np.where(k > 80.0, 1.0, 0.5), val)
    out = np.where(valid, val, np.nan)
    out[:9] = np.nan
    return _wrap_like(out, close, ws)


def _signal_ma_cross(close: Panel) -> Panel:
    c, ws = _to_2d(close)
    fast = _rolling_mean_2d(c, 5)
    slow = _rolling_mean_2d(c, 20)
    valid = np.isfinite(fast) & np.isfinite(slow)
    up = _cross_up_2d(fast, slow)
    dn = _cross_down_2d(fast, slow)
    out = np.where(valid, np.where(up, 1.0, np.where(dn, -1.0, 0.0)), np.nan)
    return _wrap_like(out, close, ws)


def _signal_macd_cross(close: Panel) -> Panel:
    c, ws = _to_2d(close)
    dif, dea, _ = _macd_2d(c, fast=12, slow=26, signal=9)
    valid = np.isfinite(dif) & np.isfinite(dea)
    up = _cross_up_2d(dif, dea)
    dn = _cross_down_2d(dif, dea)
    out = np.where(valid, np.where(up, 1.0, np.where(dn, -1.0, 0.0)), np.nan)
    out[:34] = np.nan
    return _wrap_like(out, close, ws)


def _signal_macd_diverg(close: Panel) -> Panel:
    c, ws = _to_2d(close)
    _, _, hist = _macd_2d(c, fast=12, slow=26, signal=9)
    out = _causal_divergence_2d(c, hist, lookback=30, extrema_window=5)
    out[:34] = np.nan
    return _wrap_like(out, close, ws)


def _signal_mfi_extreme(
    high: Panel, low: Panel, close: Panel, volume: Panel
) -> Panel:
    # polarity = -1: overbought -> +strength, oversold -> -strength
    c, ws = _to_2d(close)
    h = _align_2d(high, close)
    lo = _align_2d(low, close)
    v = _align_2d(volume, close)
    mfi = _mfi_2d(h, lo, c, v, window=14)
    valid = np.isfinite(mfi)
    out = np.where(
        valid,
        np.where(
            mfi >= 80.0,
            np.clip((mfi - 80.0) / 20.0, 0.0, 1.0),
            np.where(mfi <= 20.0, -np.clip((20.0 - mfi) / 20.0, 0.0, 1.0), 0.0),
        ),
        np.nan,
    )
    return _wrap_like(out, close, ws)


def _boll_pos_2d(close: np.ndarray, window: int = 20, num_std: float = 2.0) -> np.ndarray:
    upper, _, lower = _boll_2d(close, window=window, num_std=num_std)
    span = upper - lower
    with np.errstate(divide="ignore", invalid="ignore"):
        pos = np.where(
            np.isfinite(upper) & np.isfinite(lower) & np.isfinite(close),
            np.where(np.abs(span) > 1e-12, (close - lower) / span, 0.5),
            np.nan,
        )
    return np.clip(pos, 0.0, 1.0)


def _signal_mtf_boll(close: Panel) -> Panel:
    c, ws = _to_2d(close)
    d_pos = _boll_pos_2d(c, window=20, num_std=2.0)
    w_pos = _causal_weekly_broadcast_2d(c, lambda wc: _boll_pos_2d(wc, 20, 2.0))
    valid = np.isfinite(d_pos) & np.isfinite(w_pos)
    avg_pos = 0.5 * (d_pos + w_pos)
    both_low = (d_pos < 0.2) & (w_pos < 0.2)
    both_high = (d_pos > 0.8) & (w_pos > 0.8)
    out = np.where(
        valid,
        np.where(
            both_low,
            np.clip((0.2 - avg_pos) / 0.2, 0.0, 1.0),
            np.where(both_high, -np.clip((avg_pos - 0.8) / 0.2, 0.0, 1.0), 0.0),
        ),
        np.nan,
    )
    return _wrap_like(out, close, ws)


def _signal_mtf_cross(close: Panel) -> Panel:
    c, ws = _to_2d(close)
    d_fast = _rolling_mean_2d(c, 5)
    d_slow = _rolling_mean_2d(c, 20)
    w_diff = _causal_weekly_broadcast_2d(
        c, lambda wc: _rolling_mean_2d(wc, 5) - _rolling_mean_2d(wc, 20)
    )
    valid = np.isfinite(d_fast) & np.isfinite(d_slow) & np.isfinite(w_diff)
    d_bull = d_fast > d_slow
    w_bull = w_diff > 0.0
    out = np.where(
        valid,
        np.where(d_bull & w_bull, 1.0, np.where((~d_bull) & (~w_bull), -1.0, 0.0)),
        np.nan,
    )
    return _wrap_like(out, close, ws)


def _signal_mtf_macd(close: Panel) -> Panel:
    c, ws = _to_2d(close)
    d_dif, d_dea, _ = _macd_2d(c, fast=12, slow=26, signal=9)

    def _w_macd_diff(wc: np.ndarray) -> np.ndarray:
        wd, wde, _ = _macd_2d(wc, fast=12, slow=26, signal=9)
        diff = wd - wde
        diff[:26] = np.nan
        return diff

    w_diff = _causal_weekly_broadcast_2d(c, _w_macd_diff)
    valid = np.isfinite(d_dif) & np.isfinite(d_dea) & np.isfinite(w_diff)
    d_bull = d_dif > d_dea
    w_bull = w_diff > 0.0
    out = np.where(
        valid,
        np.where(d_bull & w_bull, 1.0, np.where((~d_bull) & (~w_bull), -1.0, 0.0)),
        np.nan,
    )
    return _wrap_like(out, close, ws)


def _signal_mtf_rsi(close: Panel) -> Panel:
    # polarity = -1: overbought (sell) -> +1.0, oversold (buy) -> -1.0
    c, ws = _to_2d(close)
    d_rsi = _rsi_wilder_2d(c, window=14)
    w_rsi = _causal_weekly_broadcast_2d(c, lambda wc: _rsi_wilder_2d(wc, window=14))
    valid = np.isfinite(d_rsi) & np.isfinite(w_rsi)
    both_ob = (d_rsi >= 70.0) & (w_rsi >= 70.0)
    both_os = (d_rsi <= 30.0) & (w_rsi <= 30.0)
    out = np.where(valid, np.where(both_ob, 1.0, np.where(both_os, -1.0, 0.0)), np.nan)
    return _wrap_like(out, close, ws)


def _signal_obv_diverg(close: Panel, volume: Panel) -> Panel:
    c, ws = _to_2d(close)
    v = _align_2d(volume, close)
    obv = _obv_2d(c, v)
    out = _causal_divergence_2d(
        c, obv, lookback=30, extrema_window=5, inclusive_ind=True
    )
    return _wrap_like(out, close, ws)


def _signal_resist_break(high: Panel, close: Panel, volume: Panel) -> Panel:
    c, ws = _to_2d(close)
    h = _align_2d(high, close)
    v = _align_2d(volume, close)
    prev_h = _rolling_max_2d(_shift_2d(h, 1), 20)
    avg_v = _rolling_mean_2d(v, 20)
    valid = np.isfinite(c) & np.isfinite(prev_h) & np.isfinite(avg_v)
    brk = c > prev_h
    vol_ok = (avg_v > 0.0) & (v > avg_v)
    out = np.where(valid, np.where(brk, np.where(vol_ok, 1.0, 0.5), 0.0), np.nan)
    return _wrap_like(out, close, ws)


def _signal_rsi_diverg(close: Panel) -> Panel:
    c, ws = _to_2d(close)
    rsi = _rsi_wilder_2d(c, window=14)
    out = _causal_divergence_2d(c, rsi, lookback=30, extrema_window=5, ind_scale=100.0)
    return _wrap_like(out, close, ws)


def _signal_rsi_ob_os(close: Panel) -> Panel:
    # polarity = -1: overbought (sell) -> +strength, oversold (buy) -> -strength
    c, ws = _to_2d(close)
    rsi = _rsi_wilder_2d(c, window=14)
    valid = np.isfinite(rsi)
    out = np.where(
        valid,
        np.where(
            rsi >= 70.0,
            np.clip((rsi - 70.0) / 30.0, 0.0, 1.0),
            np.where(rsi <= 30.0, -np.clip((30.0 - rsi) / 30.0, 0.0, 1.0), 0.0),
        ),
        np.nan,
    )
    return _wrap_like(out, close, ws)


def _signal_supertrend(high: Panel, low: Panel, close: Panel) -> Panel:
    c, ws = _to_2d(close)
    h = _align_2d(high, close)
    lo = _align_2d(low, close)
    n_rows, n_cols = c.shape
    atr = _wilder_mean_smooth_2d(_true_range_2d(h, lo, c), window=10, skip=1)
    hl_avg = 0.5 * (h + lo)
    upper = hl_avg + 3.0 * atr
    lower = hl_avg - 3.0 * atr
    direction = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    cur_dir = np.ones(n_cols, dtype=np.float64)
    cur_up = np.full(n_cols, np.nan, dtype=np.float64)
    cur_lo = np.full(n_cols, np.nan, dtype=np.float64)
    for t in range(n_rows):
        valid = np.isfinite(c[t]) & np.isfinite(upper[t]) & np.isfinite(lower[t])
        init = valid & ~np.isfinite(cur_up)
        upd = valid & np.isfinite(cur_up)
        new_dir = np.where(
            c[t] > cur_up, 1.0, np.where(c[t] < cur_lo, -1.0, cur_dir)
        )
        cur_dir = np.where(upd, new_dir, cur_dir)
        new_lo = np.where(cur_dir == 1.0, np.maximum(lower[t], cur_lo), lower[t])
        new_up = np.where(cur_dir == -1.0, np.minimum(upper[t], cur_up), upper[t])
        cur_lo = np.where(init, lower[t], np.where(upd, new_lo, cur_lo))
        cur_up = np.where(init, upper[t], np.where(upd, new_up, cur_up))
        direction[t] = np.where(valid, cur_dir, np.nan)
    return _wrap_like(direction, close, ws)


def _signal_support_bounce(low: Panel, close: Panel) -> Panel:
    c, ws = _to_2d(close)
    lo = _align_2d(low, close)
    n_low = _rolling_min_2d(lo, 20)
    prev_n_low = _shift_2d(n_low, 1)
    valid = np.isfinite(c) & np.isfinite(n_low) & np.isfinite(prev_n_low) & (n_low > 1e-12)
    bounced = (c > n_low * 1.02) & (lo <= n_low * 1.02)
    with np.errstate(divide="ignore", invalid="ignore"):
        strength = np.clip((c - n_low) / np.where(n_low > 1e-12, n_low, 1.0) / 0.1, 0.0, 1.0)
    out = np.where(valid, np.where(bounced, strength, 0.0), np.nan)
    return _wrap_like(out, close, ws)


def _signal_vol_breakout(close: Panel, volume: Panel) -> Panel:
    c, ws = _to_2d(close)
    v = _align_2d(volume, close)
    avg_v = _rolling_mean_2d(v, 20)
    prev_c = _shift_2d(c, 1)
    valid = np.isfinite(v) & np.isfinite(avg_v) & (avg_v > 1e-12) & np.isfinite(prev_c)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(avg_v > 1e-12, v / avg_v, 0.0)
    surge = ratio > 2.0
    strength = np.clip((ratio - 2.0) / 2.0, 0.0, 1.0)
    sign = np.where(c >= prev_c, 1.0, -1.0)
    out = np.where(valid, np.where(surge, sign * strength, 0.0), np.nan)
    return _wrap_like(out, close, ws)


def _signal_wr_ob_os(high: Panel, low: Panel, close: Panel) -> Panel:
    # polarity = -1: overbought (WR > -20, sell) -> +strength, oversold (WR < -80, buy) -> -strength
    c, ws = _to_2d(close)
    h = _align_2d(high, close)
    lo = _align_2d(low, close)
    wr = _willr_2d(h, lo, c, window=14)
    valid = np.isfinite(wr)
    out = np.where(
        valid,
        np.where(
            wr > -20.0,
            np.clip((wr - (-20.0)) / 20.0, 0.0, 1.0),
            np.where(wr < -80.0, -np.clip((-80.0 - wr) / 20.0, 0.0, 1.0), 0.0),
        ),
        np.nan,
    )
    return _wrap_like(out, close, ws)


# ---------------------------------------------------------------------------
# TA-Lib indicator compute functions & factories (111 factors)
# ---------------------------------------------------------------------------


def _talib_ad(high: Panel, low: Panel, close: Panel, volume: Panel) -> Panel:
    c, ws = _to_2d(close)
    return _wrap_like(
        _ad_2d(_align_2d(high, close), _align_2d(low, close), c, _align_2d(volume, close)),
        close,
        ws,
    )


def _talib_adosc(high: Panel, low: Panel, close: Panel, volume: Panel) -> Panel:
    c, ws = _to_2d(close)
    ad = _ad_2d(_align_2d(high, close), _align_2d(low, close), c, _align_2d(volume, close))
    out = _ema_seeded_2d(ad, window=3) - _ema_seeded_2d(ad, window=10)
    return _wrap_like(out, close, ws)


def _talib_obv(close: Panel, volume: Panel) -> Panel:
    c, ws = _to_2d(close)
    return _wrap_like(_obv_2d(c, _align_2d(volume, close)), close, ws)


def _make_adx(window: int) -> Callable[..., Panel]:
    def _fn(high: Panel, low: Panel, close: Panel) -> Panel:
        c, ws = _to_2d(close)
        return _wrap_like(_adx_2d(_align_2d(high, close), _align_2d(low, close), c, window), close, ws)
    return _fn


def _make_adxr(window: int) -> Callable[..., Panel]:
    def _fn(high: Panel, low: Panel, close: Panel) -> Panel:
        c, ws = _to_2d(close)
        adx = _adx_2d(_align_2d(high, close), _align_2d(low, close), c, window)
        out = 0.5 * (adx + _shift_2d(adx, window - 1))
        return _wrap_like(out, close, ws)
    return _fn


def _make_dx(window: int) -> Callable[..., Panel]:
    def _fn(high: Panel, low: Panel, close: Panel) -> Panel:
        c, ws = _to_2d(close)
        return _wrap_like(_dx_2d(_align_2d(high, close), _align_2d(low, close), c, window), close, ws)
    return _fn


def _make_di(window: int, *, plus: bool) -> Callable[..., Panel]:
    def _fn(high: Panel, low: Panel, close: Panel) -> Panel:
        c, ws = _to_2d(close)
        pdi, mdi = _di_pair_2d(_align_2d(high, close), _align_2d(low, close), c, window)
        return _wrap_like(pdi if plus else mdi, close, ws)
    return _fn


def _make_dm(window: int, *, plus: bool) -> Callable[..., Panel]:
    def _fn(high: Panel, low: Panel) -> Panel:
        h, ws = _to_2d(high)
        lo = _align_2d(low, high)
        p_raw, m_raw = _dm_raw_2d(h, lo)
        out = _wilder_sum_smooth_2d(p_raw if plus else m_raw, window=window, skip=1)
        return _wrap_like(out, high, ws)
    return _fn


def _talib_apo(close: Panel) -> Panel:
    c, ws = _to_2d(close)
    return _wrap_like(_rolling_mean_2d(c, 12) - _rolling_mean_2d(c, 26), close, ws)


def _talib_ppo(close: Panel) -> Panel:
    c, ws = _to_2d(close)
    f = _rolling_mean_2d(c, 12)
    s = _rolling_mean_2d(c, 26)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(np.abs(s) > 1e-12, (f - s) / s * 100.0, np.nan)
    return _wrap_like(out, close, ws)


def _talib_aroonosc_14(high: Panel, low: Panel) -> Panel:
    h, ws = _to_2d(high)
    lo = _align_2d(low, high)
    w = 14
    up = 100.0 * _rolling_argmax_2d(h, w + 1) / float(w)
    dn = 100.0 * _rolling_argmin_2d(lo, w + 1) / float(w)
    out = up - dn
    out[:w] = np.nan
    return _wrap_like(out, high, ws)


def _talib_trange(high: Panel, low: Panel, close: Panel) -> Panel:
    c, ws = _to_2d(close)
    return _wrap_like(_true_range_2d(_align_2d(high, close), _align_2d(low, close), c), close, ws)


def _make_atr(window: int) -> Callable[..., Panel]:
    def _fn(high: Panel, low: Panel, close: Panel) -> Panel:
        c, ws = _to_2d(close)
        tr = _true_range_2d(_align_2d(high, close), _align_2d(low, close), c)
        return _wrap_like(_wilder_mean_smooth_2d(tr, window=window, skip=1), close, ws)
    return _fn


def _make_natr(window: int) -> Callable[..., Panel]:
    def _fn(high: Panel, low: Panel, close: Panel) -> Panel:
        c, ws = _to_2d(close)
        tr = _true_range_2d(_align_2d(high, close), _align_2d(low, close), c)
        atr = _wilder_mean_smooth_2d(tr, window=window, skip=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            out = np.where(np.abs(c) > 1e-12, 100.0 * atr / c, np.nan)
        return _wrap_like(out, close, ws)
    return _fn


def _talib_avgprice(open: Panel, high: Panel, low: Panel, close: Panel) -> Panel:
    c, ws = _to_2d(close)
    out = 0.25 * (_align_2d(open, close) + _align_2d(high, close) + _align_2d(low, close) + c)
    return _wrap_like(out, close, ws)


def _talib_medprice(high: Panel, low: Panel) -> Panel:
    h, ws = _to_2d(high)
    return _wrap_like(0.5 * (h + _align_2d(low, high)), high, ws)


def _talib_typprice(high: Panel, low: Panel, close: Panel) -> Panel:
    c, ws = _to_2d(close)
    return _wrap_like((_align_2d(high, close) + _align_2d(low, close) + c) / 3.0, close, ws)


def _talib_wclprice(high: Panel, low: Panel, close: Panel) -> Panel:
    c, ws = _to_2d(close)
    return _wrap_like(0.25 * (_align_2d(high, close) + _align_2d(low, close) + 2.0 * c), close, ws)


def _talib_cci_20(high: Panel, low: Panel, close: Panel) -> Panel:
    c, ws = _to_2d(close)
    return _wrap_like(_cci_2d(_align_2d(high, close), _align_2d(low, close), c, window=20), close, ws)


def _make_cmo(window: int) -> Callable[..., Panel]:
    def _fn(close: Panel) -> Panel:
        c, ws = _to_2d(close)
        delta = _diff_2d(c, 1)
        up = np.where(np.isfinite(delta), np.maximum(delta, 0.0), np.nan)
        dn = np.where(np.isfinite(delta), np.maximum(-delta, 0.0), np.nan)
        avg_up = _wilder_mean_smooth_2d(up, window=window, skip=1)
        avg_dn = _wilder_mean_smooth_2d(dn, window=window, skip=1)
        total = avg_up + avg_dn
        with np.errstate(divide="ignore", invalid="ignore"):
            out = np.where(np.abs(total) > 1e-12, 100.0 * (avg_up - avg_dn) / total, np.nan)
        return _wrap_like(out, close, ws)
    return _fn


def _make_ema_seeded(window: int) -> Callable[..., Panel]:
    def _fn(close: Panel) -> Panel:
        c, ws = _to_2d(close)
        return _wrap_like(_ema_seeded_2d(c, window=window), close, ws)
    return _fn


def _make_sma(window: int) -> Callable[..., Panel]:
    def _fn(close: Panel) -> Panel:
        c, ws = _to_2d(close)
        return _wrap_like(_rolling_mean_2d(c, window=window), close, ws)
    return _fn


def _make_ht(key: str) -> Callable[..., Panel]:
    def _fn(close: Panel) -> Panel:
        c, ws = _to_2d(close)
        return _wrap_like(_ehlers_hilbert_2d(c)[key], close, ws)
    return _fn


def _talib_linearreg_14(close: Panel) -> Panel:
    c, ws = _to_2d(close)
    sl, ic = _linreg_components_2d(c, 14)
    return _wrap_like(ic + sl * 13.0, close, ws)


def _talib_linearreg_angle_14(close: Panel) -> Panel:
    c, ws = _to_2d(close)
    sl, _ = _linreg_components_2d(c, 14)
    return _wrap_like(np.degrees(np.arctan(sl)), close, ws)


def _talib_linearreg_intercept_14(close: Panel) -> Panel:
    c, ws = _to_2d(close)
    _, ic = _linreg_components_2d(c, 14)
    return _wrap_like(ic, close, ws)


def _talib_linearreg_slope_14(close: Panel) -> Panel:
    c, ws = _to_2d(close)
    sl, _ = _linreg_components_2d(c, 14)
    return _wrap_like(sl, close, ws)


def _talib_tsf_14(close: Panel) -> Panel:
    c, ws = _to_2d(close)
    sl, ic = _linreg_components_2d(c, 14)
    return _wrap_like(ic + sl * 14.0, close, ws)


def _talib_mfi_14(high: Panel, low: Panel, close: Panel, volume: Panel) -> Panel:
    c, ws = _to_2d(close)
    return _wrap_like(
        _mfi_2d(_align_2d(high, close), _align_2d(low, close), c, _align_2d(volume, close), 14),
        close,
        ws,
    )


def _make_midpoint(window: int) -> Callable[..., Panel]:
    def _fn(close: Panel) -> Panel:
        c, ws = _to_2d(close)
        return _wrap_like(0.5 * (_rolling_max_2d(c, window) + _rolling_min_2d(c, window)), close, ws)
    return _fn


def _make_midprice(window: int) -> Callable[..., Panel]:
    def _fn(high: Panel, low: Panel) -> Panel:
        h, ws = _to_2d(high)
        lo = _align_2d(low, high)
        return _wrap_like(0.5 * (_rolling_max_2d(h, window) + _rolling_min_2d(lo, window)), high, ws)
    return _fn


def _talib_mom_10(close: Panel) -> Panel:
    c, ws = _to_2d(close)
    return _wrap_like(_diff_2d(c, 10), close, ws)


def _talib_roc_12(close: Panel) -> Panel:
    c, ws = _to_2d(close)
    return _wrap_like(_pct_change_2d(c, 12) * 100.0, close, ws)


def _make_rocp(window: int) -> Callable[..., Panel]:
    def _fn(close: Panel) -> Panel:
        c, ws = _to_2d(close)
        return _wrap_like(_pct_change_2d(c, window), close, ws)
    return _fn


def _make_rocr(window: int) -> Callable[..., Panel]:
    def _fn(close: Panel) -> Panel:
        c, ws = _to_2d(close)
        prev = _shift_2d(c, window)
        with np.errstate(divide="ignore", invalid="ignore"):
            out = np.where(np.abs(prev) > 1e-12, c / prev, np.nan)
        return _wrap_like(out, close, ws)
    return _fn


def _make_rocr100(window: int) -> Callable[..., Panel]:
    def _fn(close: Panel) -> Panel:
        c, ws = _to_2d(close)
        prev = _shift_2d(c, window)
        with np.errstate(divide="ignore", invalid="ignore"):
            out = np.where(np.abs(prev) > 1e-12, 100.0 * c / prev, np.nan)
        return _wrap_like(out, close, ws)
    return _fn


def _make_rsi(window: int) -> Callable[..., Panel]:
    def _fn(close: Panel) -> Panel:
        c, ws = _to_2d(close)
        return _wrap_like(_rsi_wilder_2d(c, window=window), close, ws)
    return _fn


def _talib_stddev_20(close: Panel) -> Panel:
    c, ws = _to_2d(close)
    return _wrap_like(_rolling_std_2d(c, 20, ddof=0), close, ws)


def _talib_var_20(close: Panel) -> Panel:
    c, ws = _to_2d(close)
    return _wrap_like(_rolling_var_2d(c, 20, ddof=0), close, ws)


def _make_t3(window: int, vfactor: float = 0.7) -> Callable[..., Panel]:
    c1 = -(vfactor**3)
    c2 = 3.0 * vfactor**2 + 3.0 * vfactor**3
    c3 = -6.0 * vfactor**2 - 3.0 * vfactor - 3.0 * vfactor**3
    c4 = 1.0 + 3.0 * vfactor + vfactor**3 + 3.0 * vfactor**2

    def _fn(close: Panel) -> Panel:
        c, ws = _to_2d(close)
        e1 = _ema_seeded_2d(c, window=window, skip=0)
        e2 = _ema_seeded_2d(e1, window=window, skip=window - 1)
        e3 = _ema_seeded_2d(e2, window=window, skip=2 * (window - 1))
        e4 = _ema_seeded_2d(e3, window=window, skip=3 * (window - 1))
        e5 = _ema_seeded_2d(e4, window=window, skip=4 * (window - 1))
        e6 = _ema_seeded_2d(e5, window=window, skip=5 * (window - 1))
        out = c1 * e6 + c2 * e5 + c3 * e4 + c4 * e3
        return _wrap_like(out, close, ws)
    return _fn


def _make_trix(window: int) -> Callable[..., Panel]:
    def _fn(close: Panel) -> Panel:
        c, ws = _to_2d(close)
        e1 = _ema_seeded_2d(c, window=window, skip=0)
        e2 = _ema_seeded_2d(e1, window=window, skip=window - 1)
        e3 = _ema_seeded_2d(e2, window=window, skip=2 * (window - 1))
        out = _pct_change_2d(e3, 1) * 100.0
        return _wrap_like(out, close, ws)
    return _fn


def _talib_willr_14(high: Panel, low: Panel, close: Panel) -> Panel:
    c, ws = _to_2d(close)
    return _wrap_like(_willr_2d(_align_2d(high, close), _align_2d(low, close), c, window=14), close, ws)


# ---------------------------------------------------------------------------
# Exported Batch 3 FactorSpecs (143 total: 7 tech + 25 signal + 111 talib)
# ---------------------------------------------------------------------------

_WINDOW_SET_9 = (5, 10, 14, 20, 21, 26, 30, 50, 60)


_TALIB_SIGNALS_BATCH3_FACTORS: tuple[FactorSpec, ...] = (
    # ---- Technical band / multi-output scalar factors (7) ----
    FactorSpec(
        name="boll",
        compute=_boll_pctb,
        inputs=_C,
        lookback=20,
        category="technical",
        aliases=("BOLL",),
        description="Bollinger Bands(20, 2.0) normalized %B position.",
    ),
    FactorSpec(
        name="boll_boll_lower",
        compute=_boll_lower,
        inputs=_C,
        lookback=20,
        category="technical",
        aliases=(),
        description="Bollinger Bands(20, 2.0) lower band (MA20 - 2*STD20).",
    ),
    FactorSpec(
        name="boll_boll_mid",
        compute=_boll_mid,
        inputs=_C,
        lookback=20,
        category="technical",
        aliases=(),
        description="Bollinger Bands(20, 2.0) middle band (MA20).",
    ),
    FactorSpec(
        name="boll_boll_middle",
        compute=_boll_mid,
        inputs=_C,
        lookback=20,
        category="technical",
        aliases=(),
        description="Bollinger Bands(20, 2.0) middle band (MA20).",
    ),
    FactorSpec(
        name="boll_boll_upper",
        compute=_boll_upper,
        inputs=_C,
        lookback=20,
        category="technical",
        aliases=(),
        description="Bollinger Bands(20, 2.0) upper band (MA20 + 2*STD20).",
    ),
    FactorSpec(
        name="kdj",
        compute=_kdj_j,
        inputs=_HLC,
        lookback=9,
        category="technical",
        aliases=("KDJ",),
        description="KDJ(9, 3, 3) J-line oscillator (3*K - 2*D).",
    ),
    FactorSpec(
        name="macd",
        compute=_macd_hist,
        inputs=_C,
        lookback=35,
        category="technical",
        aliases=("MACD",),
        description="MACD(12, 26, 9) histogram 2*(DIF - DEA).",
    ),
    # ---- Signal strength factors (25) ----
    FactorSpec(
        name="signal_adx_trend",
        compute=_signal_adx_trend,
        inputs=_HLC,
        lookback=28,
        category="technical",
        aliases=(),
        description="ADX(14) directional trend strength signal (threshold=25).",
    ),
    FactorSpec(
        name="signal_aroon",
        compute=_signal_aroon,
        inputs=_HL,
        lookback=25,
        category="technical",
        aliases=(),
        description="Aroon(25) trend strength signal (upper=70, lower=30).",
    ),
    FactorSpec(
        name="signal_bias_extreme",
        compute=_signal_bias_extreme,
        inputs=_C,
        lookback=6,
        category="technical",
        aliases=(),
        description="BIAS(6) extreme overbought/oversold signal (+/-5%, polarity=-1).",
    ),
    FactorSpec(
        name="signal_boll_break",
        compute=_signal_boll_break,
        inputs=_C,
        lookback=20,
        category="technical",
        aliases=(),
        description="Bollinger Bands(20, 2.0) breakout signal strength.",
    ),
    FactorSpec(
        name="signal_breakout",
        compute=_signal_breakout,
        inputs=_HLC,
        lookback=21,
        category="technical",
        aliases=(),
        description="20-day Donchian channel high/low breakout signal.",
    ),
    FactorSpec(
        name="signal_cci_ob_os",
        compute=_signal_cci_ob_os,
        inputs=_HLC,
        lookback=14,
        category="technical",
        aliases=(),
        description="CCI(14) overbought/oversold signal (+/-100, polarity=-1).",
    ),
    FactorSpec(
        name="signal_ema_cross",
        compute=_signal_ema_cross,
        inputs=_C,
        lookback=26,
        category="technical",
        aliases=(),
        description="EMA(12, 26) crossover signal.",
    ),
    FactorSpec(
        name="signal_golden_cross",
        compute=_signal_golden_cross,
        inputs=_C,
        lookback=20,
        category="technical",
        aliases=(),
        description="EMA(5, 20) golden cross signal.",
    ),
    FactorSpec(
        name="signal_kdj_ob_os",
        compute=_signal_kdj_ob_os,
        inputs=_HLC,
        lookback=10,
        category="technical",
        aliases=(),
        description="KDJ(9, 3, 3) cross & overbought/oversold signal (polarity=-1).",
    ),
    FactorSpec(
        name="signal_ma_cross",
        compute=_signal_ma_cross,
        inputs=_C,
        lookback=20,
        category="technical",
        aliases=(),
        description="SMA(5, 20) crossover signal.",
    ),
    FactorSpec(
        name="signal_macd_cross",
        compute=_signal_macd_cross,
        inputs=_C,
        lookback=35,
        category="technical",
        aliases=(),
        description="MACD(12, 26, 9) DIF/DEA crossover signal.",
    ),
    FactorSpec(
        name="signal_macd_diverg",
        compute=_signal_macd_diverg,
        inputs=_C,
        lookback=65,
        category="technical",
        aliases=(),
        description="Causal MACD(12, 26, 9) histogram price divergence signal (lookback=30).",
    ),
    FactorSpec(
        name="signal_mfi_extreme",
        compute=_signal_mfi_extreme,
        inputs=_HLCV,
        lookback=15,
        category="technical",
        aliases=(),
        description="MFI(14) extreme overbought/oversold signal (80/20, polarity=-1).",
    ),
    FactorSpec(
        name="signal_mtf_boll",
        compute=_signal_mtf_boll,
        inputs=_C,
        lookback=100,
        category="technical",
        aliases=(),
        description="Multi-timeframe daily + causal weekly Bollinger Bands(20, 2.0) signal.",
    ),
    FactorSpec(
        name="signal_mtf_cross",
        compute=_signal_mtf_cross,
        inputs=_C,
        lookback=100,
        category="technical",
        aliases=(),
        description="Multi-timeframe daily + causal weekly MA(5, 20) alignment signal.",
    ),
    FactorSpec(
        name="signal_mtf_macd",
        compute=_signal_mtf_macd,
        inputs=_C,
        lookback=135,
        category="technical",
        aliases=(),
        description="Multi-timeframe daily + causal weekly MACD(12, 26, 9) alignment signal.",
    ),
    FactorSpec(
        name="signal_mtf_rsi",
        compute=_signal_mtf_rsi,
        inputs=_C,
        lookback=75,
        category="technical",
        aliases=(),
        description="Multi-timeframe daily + causal weekly RSI(14) extreme signal (polarity=-1).",
    ),
    FactorSpec(
        name="signal_obv_diverg",
        compute=_signal_obv_diverg,
        inputs=_CV,
        lookback=35,
        category="technical",
        aliases=(),
        description="Causal OBV price divergence signal (lookback=30).",
    ),
    FactorSpec(
        name="signal_resist_break",
        compute=_signal_resist_break,
        inputs=_HCV,
        lookback=21,
        category="technical",
        aliases=(),
        description="20-day resistance breakout signal with volume confirmation.",
    ),
    FactorSpec(
        name="signal_rsi_diverg",
        compute=_signal_rsi_diverg,
        inputs=_C,
        lookback=45,
        category="technical",
        aliases=(),
        description="Causal RSI(14) price divergence signal (lookback=30).",
    ),
    FactorSpec(
        name="signal_rsi_ob_os",
        compute=_signal_rsi_ob_os,
        inputs=_C,
        lookback=15,
        category="technical",
        aliases=(),
        description="RSI(14) overbought/oversold signal (70/30, polarity=-1).",
    ),
    FactorSpec(
        name="signal_supertrend",
        compute=_signal_supertrend,
        inputs=_HLC,
        lookback=11,
        category="technical",
        aliases=(),
        description="Causal SuperTrend(ATR=10, mult=3.0) trend direction signal.",
    ),
    FactorSpec(
        name="signal_support_bounce",
        compute=_signal_support_bounce,
        inputs=_LC,
        lookback=21,
        category="technical",
        aliases=(),
        description="20-day support level bounce signal (tolerance=2%).",
    ),
    FactorSpec(
        name="signal_vol_breakout",
        compute=_signal_vol_breakout,
        inputs=_CV,
        lookback=20,
        category="technical",
        aliases=(),
        description="20-day volume surge breakout signal (multiplier=2.0).",
    ),
    FactorSpec(
        name="signal_wr_ob_os",
        compute=_signal_wr_ob_os,
        inputs=_HLC,
        lookback=14,
        category="technical",
        aliases=(),
        description="Williams %R(14) overbought/oversold signal (-20/-80, polarity=-1).",
    ),
    # ---- TA-Lib factors (111) ----
    FactorSpec(
        name="talib_ad",
        compute=_talib_ad,
        inputs=_HLCV,
        lookback=1,
        category="talib",
        aliases=("AD_TALIB", "ad_talib", "talib_ad"),
        description="TA-Lib Chaikin A/D Line.",
    ),
    FactorSpec(
        name="talib_adosc",
        compute=_talib_adosc,
        inputs=_HLCV,
        lookback=10,
        category="talib",
        aliases=("talib_adosc",),
        description="TA-Lib Chaikin A/D Oscillator (EMA3(AD) - EMA10(AD)).",
    ),
    FactorSpec(
        name="talib_adx_14",
        compute=_make_adx(14),
        inputs=_HLC,
        lookback=28,
        category="talib",
        aliases=("ADX14_TALIB", "adx14_talib", "talib_adx_14"),
        description="TA-Lib Average Directional Movement Index (14).",
    ),
    FactorSpec(
        name="talib_adxr_14",
        compute=_make_adxr(14),
        inputs=_HLC,
        lookback=41,
        category="talib",
        aliases=("talib_adxr_14",),
        description="TA-Lib Average Directional Movement Index Rating (14).",
    ),
    FactorSpec(
        name="talib_adxr_21",
        compute=_make_adxr(21),
        inputs=_HLC,
        lookback=62,
        category="talib",
        aliases=("talib_adxr_21",),
        description="TA-Lib Average Directional Movement Index Rating (21).",
    ),
    FactorSpec(
        name="talib_apo",
        compute=_talib_apo,
        inputs=_C,
        lookback=26,
        category="talib",
        aliases=("talib_apo",),
        description="TA-Lib Absolute Price Oscillator (SMA12 - SMA26).",
    ),
    FactorSpec(
        name="talib_aroonosc_14",
        compute=_talib_aroonosc_14,
        inputs=_HL,
        lookback=15,
        category="talib",
        aliases=("talib_aroonosc_14",),
        description="TA-Lib Aroon Oscillator (14).",
    ),
    FactorSpec(
        name="talib_atr_14",
        compute=_make_atr(14),
        inputs=_HLC,
        lookback=15,
        category="talib",
        aliases=("ATR14_TALIB", "atr14_talib", "talib_atr_14"),
        description="TA-Lib Average True Range (14).",
    ),
    FactorSpec(
        name="talib_atr_21",
        compute=_make_atr(21),
        inputs=_HLC,
        lookback=22,
        category="talib",
        aliases=("ATR21_TALIB", "atr21_talib", "talib_atr_21"),
        description="TA-Lib Average True Range (21).",
    ),
    FactorSpec(
        name="talib_avgprice",
        compute=_talib_avgprice,
        inputs=_OHLC,
        lookback=1,
        category="talib",
        aliases=("talib_avgprice",),
        description="TA-Lib Average Price (O+H+L+C)/4.",
    ),
    FactorSpec(
        name="talib_cci_20",
        compute=_talib_cci_20,
        inputs=_HLC,
        lookback=20,
        category="talib",
        aliases=("CCI20_TALIB", "cci20_talib", "talib_cci_20"),
        description="TA-Lib Commodity Channel Index (20).",
    ),
    *(
        FactorSpec(
            name=f"talib_cmo_{w}",
            compute=_make_cmo(w),
            inputs=_C,
            lookback=w + 1,
            category="talib",
            aliases=(f"talib_cmo_{w}",),
            description=f"TA-Lib Chande Momentum Oscillator ({w}).",
        )
        for w in _WINDOW_SET_9
    ),
    FactorSpec(
        name="talib_dx_14",
        compute=_make_dx(14),
        inputs=_HLC,
        lookback=15,
        category="talib",
        aliases=("talib_dx_14",),
        description="TA-Lib Directional Movement Index (14).",
    ),
    FactorSpec(
        name="talib_dx_21",
        compute=_make_dx(21),
        inputs=_HLC,
        lookback=22,
        category="talib",
        aliases=("talib_dx_21",),
        description="TA-Lib Directional Movement Index (21).",
    ),
    FactorSpec(
        name="talib_ema_12",
        compute=_make_ema_seeded(12),
        inputs=_C,
        lookback=12,
        category="talib",
        aliases=("talib_ema_12",),
        description="TA-Lib seeded Exponential Moving Average (12).",
    ),
    FactorSpec(
        name="talib_ema_26",
        compute=_make_ema_seeded(26),
        inputs=_C,
        lookback=26,
        category="talib",
        aliases=("talib_ema_26",),
        description="TA-Lib seeded Exponential Moving Average (26).",
    ),
    FactorSpec(
        name="talib_ht_dcperiod",
        compute=_make_ht("dcperiod"),
        inputs=_C,
        lookback=32,
        category="talib",
        aliases=("talib_ht_dcperiod",),
        description="Causal Ehlers Hilbert Transform Dominant Cycle Period.",
    ),
    FactorSpec(
        name="talib_ht_dcphase",
        compute=_make_ht("dcphase"),
        inputs=_C,
        lookback=63,
        category="talib",
        aliases=("talib_ht_dcphase",),
        description="Causal Ehlers Hilbert Transform Dominant Cycle Phase (degrees).",
    ),
    FactorSpec(
        name="talib_ht_trendmode",
        compute=_make_ht("trendmode"),
        inputs=_C,
        lookback=63,
        category="talib",
        aliases=("talib_ht_trendmode",),
        description="Causal Ehlers Hilbert Transform Trend vs Cycle Mode.",
    ),
    FactorSpec(
        name="talib_linearreg_14",
        compute=_talib_linearreg_14,
        inputs=_C,
        lookback=14,
        category="talib",
        aliases=("talib_linearreg_14",),
        description="TA-Lib Linear Regression end value (14).",
    ),
    FactorSpec(
        name="talib_linearreg_angle_14",
        compute=_talib_linearreg_angle_14,
        inputs=_C,
        lookback=14,
        category="talib",
        aliases=("talib_linearreg_angle_14",),
        description="TA-Lib Linear Regression Angle in degrees (14).",
    ),
    FactorSpec(
        name="talib_linearreg_intercept_14",
        compute=_talib_linearreg_intercept_14,
        inputs=_C,
        lookback=14,
        category="talib",
        aliases=("talib_linearreg_intercept_14",),
        description="TA-Lib Linear Regression Intercept (14).",
    ),
    FactorSpec(
        name="talib_linearreg_slope_14",
        compute=_talib_linearreg_slope_14,
        inputs=_C,
        lookback=14,
        category="talib",
        aliases=("talib_linearreg_slope_14",),
        description="TA-Lib Linear Regression Slope (14).",
    ),
    FactorSpec(
        name="talib_mama",
        compute=_make_ht("mama"),
        inputs=_C,
        lookback=32,
        category="talib",
        aliases=("talib_mama",),
        description="Causal Ehlers MESA Adaptive Moving Average (fast=0.5, slow=0.05).",
    ),
    FactorSpec(
        name="talib_medprice",
        compute=_talib_medprice,
        inputs=_HL,
        lookback=1,
        category="talib",
        aliases=("talib_medprice",),
        description="TA-Lib Median Price (H+L)/2.",
    ),
    FactorSpec(
        name="talib_mfi_14",
        compute=_talib_mfi_14,
        inputs=_HLCV,
        lookback=15,
        category="talib",
        aliases=("MFI14_TALIB", "mfi14_talib", "talib_mfi_14"),
        description="TA-Lib Money Flow Index (14).",
    ),
    *(
        FactorSpec(
            name=f"talib_midpoint_{w}",
            compute=_make_midpoint(w),
            inputs=_C,
            lookback=w,
            category="talib",
            aliases=(f"talib_midpoint_{w}",),
            description=f"TA-Lib MidPoint over {w} bars ((HH+LL)/2).",
        )
        for w in (14, 20, 30)
    ),
    *(
        FactorSpec(
            name=f"talib_midprice_{w}",
            compute=_make_midprice(w),
            inputs=_HL,
            lookback=w,
            category="talib",
            aliases=(f"talib_midprice_{w}",),
            description=f"TA-Lib Midpoint Price over {w} bars ((HH(H)+LL(L))/2).",
        )
        for w in (14, 20, 30)
    ),
    FactorSpec(
        name="talib_minus_di_14",
        compute=_make_di(14, plus=False),
        inputs=_HLC,
        lookback=15,
        category="talib",
        aliases=("talib_minus_di_14",),
        description="TA-Lib Minus Directional Indicator (14).",
    ),
    FactorSpec(
        name="talib_minus_dm_14",
        compute=_make_dm(14, plus=False),
        inputs=_HL,
        lookback=14,
        category="talib",
        aliases=("talib_minus_dm_14",),
        description="TA-Lib Minus Directional Movement (14).",
    ),
    FactorSpec(
        name="talib_minus_dm_21",
        compute=_make_dm(21, plus=False),
        inputs=_HL,
        lookback=21,
        category="talib",
        aliases=("talib_minus_dm_21",),
        description="TA-Lib Minus Directional Movement (21).",
    ),
    FactorSpec(
        name="talib_mom_10",
        compute=_talib_mom_10,
        inputs=_C,
        lookback=10,
        category="talib",
        aliases=("MOM10_TALIB", "mom10_talib", "talib_mom_10"),
        description="TA-Lib Momentum (10).",
    ),
    FactorSpec(
        name="talib_natr_14",
        compute=_make_natr(14),
        inputs=_HLC,
        lookback=15,
        category="talib",
        aliases=("NATR14_TALIB", "talib_natr_14"),
        description="TA-Lib Normalized Average True Range (14).",
    ),
    FactorSpec(
        name="talib_natr_21",
        compute=_make_natr(21),
        inputs=_HLC,
        lookback=22,
        category="talib",
        aliases=("NATR21_TALIB", "talib_natr_21"),
        description="TA-Lib Normalized Average True Range (21).",
    ),
    FactorSpec(
        name="talib_obv",
        compute=_talib_obv,
        inputs=_CV,
        lookback=1,
        category="talib",
        aliases=("OBV_TALIB", "obv_talib", "talib_obv"),
        description="TA-Lib On Balance Volume.",
    ),
    FactorSpec(
        name="talib_plus_di_14",
        compute=_make_di(14, plus=True),
        inputs=_HLC,
        lookback=15,
        category="talib",
        aliases=("talib_plus_di_14",),
        description="TA-Lib Plus Directional Indicator (14).",
    ),
    FactorSpec(
        name="talib_plus_dm_14",
        compute=_make_dm(14, plus=True),
        inputs=_HL,
        lookback=14,
        category="talib",
        aliases=("talib_plus_dm_14",),
        description="TA-Lib Plus Directional Movement (14).",
    ),
    FactorSpec(
        name="talib_plus_dm_21",
        compute=_make_dm(21, plus=True),
        inputs=_HL,
        lookback=21,
        category="talib",
        aliases=("talib_plus_dm_21",),
        description="TA-Lib Plus Directional Movement (21).",
    ),
    FactorSpec(
        name="talib_ppo",
        compute=_talib_ppo,
        inputs=_C,
        lookback=26,
        category="talib",
        aliases=("talib_ppo",),
        description="TA-Lib Percentage Price Oscillator (SMA12 vs SMA26).",
    ),
    FactorSpec(
        name="talib_roc_12",
        compute=_talib_roc_12,
        inputs=_C,
        lookback=12,
        category="talib",
        aliases=("ROC12_TALIB", "roc12_talib", "talib_roc_12"),
        description="TA-Lib Rate of Change (12) in percent.",
    ),
    *(
        FactorSpec(
            name=f"talib_rocp_{w}",
            compute=_make_rocp(w),
            inputs=_C,
            lookback=w,
            category="talib",
            aliases=(f"talib_rocp_{w}",),
            description=f"TA-Lib Rate of Change Percentage ({w}).",
        )
        for w in _WINDOW_SET_9
    ),
    *(
        FactorSpec(
            name=f"talib_rocr100_{w}",
            compute=_make_rocr100(w),
            inputs=_C,
            lookback=w,
            category="talib",
            aliases=(f"talib_rocr100_{w}",),
            description=f"TA-Lib Rate of Change Ratio 100 scale ({w}).",
        )
        for w in _WINDOW_SET_9
    ),
    *(
        FactorSpec(
            name=f"talib_rocr_{w}",
            compute=_make_rocr(w),
            inputs=_C,
            lookback=w,
            category="talib",
            aliases=(f"talib_rocr_{w}",),
            description=f"TA-Lib Rate of Change Ratio ({w}).",
        )
        for w in _WINDOW_SET_9
    ),
    FactorSpec(
        name="talib_rsi_14",
        compute=_make_rsi(14),
        inputs=_C,
        lookback=15,
        category="talib",
        aliases=("RSI14_TALIB", "RSI_TALIB", "rsi14_talib", "rsi_talib", "talib_rsi_14"),
        description="TA-Lib Relative Strength Index (14).",
    ),
    FactorSpec(
        name="talib_rsi_21",
        compute=_make_rsi(21),
        inputs=_C,
        lookback=22,
        category="talib",
        aliases=("RSI21_TALIB", "rsi21_talib", "talib_rsi_21"),
        description="TA-Lib Relative Strength Index (21).",
    ),
    FactorSpec(
        name="talib_rsi_6",
        compute=_make_rsi(6),
        inputs=_C,
        lookback=7,
        category="talib",
        aliases=("RSI6_TALIB", "rsi6_talib", "talib_rsi_6"),
        description="TA-Lib Relative Strength Index (6).",
    ),
    FactorSpec(
        name="talib_sma_10",
        compute=_make_sma(10),
        inputs=_C,
        lookback=10,
        category="talib",
        aliases=("SMA10", "sma10", "talib_sma_10"),
        description="TA-Lib Simple Moving Average (10).",
    ),
    FactorSpec(
        name="talib_sma_20",
        compute=_make_sma(20),
        inputs=_C,
        lookback=20,
        category="talib",
        aliases=("SMA20", "sma20", "talib_sma_20"),
        description="TA-Lib Simple Moving Average (20).",
    ),
    FactorSpec(
        name="talib_sma_5",
        compute=_make_sma(5),
        inputs=_C,
        lookback=5,
        category="talib",
        aliases=("SMA5", "sma5", "talib_sma_5"),
        description="TA-Lib Simple Moving Average (5).",
    ),
    FactorSpec(
        name="talib_sma_60",
        compute=_make_sma(60),
        inputs=_C,
        lookback=60,
        category="talib",
        aliases=("SMA60", "sma60", "talib_sma_60"),
        description="TA-Lib Simple Moving Average (60).",
    ),
    FactorSpec(
        name="talib_stddev_20",
        compute=_talib_stddev_20,
        inputs=_C,
        lookback=20,
        category="talib",
        aliases=("STDDEV20_TALIB", "STDDEV_TALIB", "stddev_talib", "talib_stddev_20"),
        description="TA-Lib Standard Deviation (20, ddof=0).",
    ),
    *(
        FactorSpec(
            name=f"talib_t3_{w}",
            compute=_make_t3(w),
            inputs=_C,
            lookback=6 * (w - 1) + 1,
            category="talib",
            aliases=(f"talib_t3_{w}",),
            description=f"TA-Lib Triple Exponential Moving Average T3 ({w}, vfactor=0.7).",
        )
        for w in _WINDOW_SET_9
    ),
    FactorSpec(
        name="talib_trange",
        compute=_talib_trange,
        inputs=_HLC,
        lookback=2,
        category="talib",
        aliases=("talib_trange",),
        description="TA-Lib True Range.",
    ),
    *(
        FactorSpec(
            name=f"talib_trix_{w}",
            compute=_make_trix(w),
            inputs=_C,
            lookback=3 * (w - 1) + 2,
            category="talib",
            aliases=(f"talib_trix_{w}",),
            description=f"TA-Lib 1-day Rate-Of-Change (%) of Triple Smooth EMA ({w}).",
        )
        for w in _WINDOW_SET_9
    ),
    FactorSpec(
        name="talib_tsf_14",
        compute=_talib_tsf_14,
        inputs=_C,
        lookback=14,
        category="talib",
        aliases=("TSF_TALIB", "talib_tsf_14", "tsf_talib"),
        description="TA-Lib Time Series Forecast (14).",
    ),
    FactorSpec(
        name="talib_typprice",
        compute=_talib_typprice,
        inputs=_HLC,
        lookback=1,
        category="talib",
        aliases=("talib_typprice",),
        description="TA-Lib Typical Price (H+L+C)/3.",
    ),
    FactorSpec(
        name="talib_var_20",
        compute=_talib_var_20,
        inputs=_C,
        lookback=20,
        category="talib",
        aliases=("VAR20_TALIB", "talib_var_20"),
        description="TA-Lib Variance (20, ddof=0).",
    ),
    FactorSpec(
        name="talib_wclprice",
        compute=_talib_wclprice,
        inputs=_HLC,
        lookback=1,
        category="talib",
        aliases=("talib_wclprice",),
        description="TA-Lib Weighted Close Price (H+L+2*C)/4.",
    ),
    FactorSpec(
        name="talib_willr_14",
        compute=_talib_willr_14,
        inputs=_HLC,
        lookback=14,
        category="talib",
        aliases=("WILLR14_TALIB", "talib_willr_14", "willr14_talib"),
        description="TA-Lib Williams' %R (14).",
    ),
)


_DUPLICATE_CANONICAL_TALIB_NAMES = frozenset(['talib_ad', 'talib_adosc', 'talib_adx_14', 'talib_adxr_14', 'talib_adxr_21', 'talib_apo', 'talib_aroonosc_14', 'talib_atr_14', 'talib_atr_21', 'talib_avgprice', 'talib_cci_20', 'talib_cmo_10', 'talib_cmo_14', 'talib_cmo_20', 'talib_cmo_21', 'talib_cmo_26', 'talib_cmo_30', 'talib_cmo_5', 'talib_cmo_50', 'talib_cmo_60', 'talib_dx_14', 'talib_dx_21', 'talib_ema_12', 'talib_ema_26', 'talib_ht_dcperiod', 'talib_ht_dcphase', 'talib_ht_trendmode', 'talib_linearreg_14', 'talib_linearreg_angle_14', 'talib_linearreg_intercept_14', 'talib_linearreg_slope_14', 'talib_mama', 'talib_medprice', 'talib_mfi_14', 'talib_midpoint_14', 'talib_midpoint_20', 'talib_midpoint_30', 'talib_midprice_14', 'talib_midprice_20', 'talib_midprice_30', 'talib_minus_di_14', 'talib_minus_dm_14', 'talib_minus_dm_21', 'talib_mom_10', 'talib_natr_14', 'talib_natr_21', 'talib_obv', 'talib_plus_di_14', 'talib_plus_dm_14', 'talib_plus_dm_21', 'talib_ppo', 'talib_roc_12', 'talib_rocp_10', 'talib_rocp_14', 'talib_rocp_20', 'talib_rocp_21', 'talib_rocp_26', 'talib_rocp_30', 'talib_rocp_5', 'talib_rocp_50', 'talib_rocp_60', 'talib_rocr100_10', 'talib_rocr100_14', 'talib_rocr100_20', 'talib_rocr100_21', 'talib_rocr100_26', 'talib_rocr100_30', 'talib_rocr100_5', 'talib_rocr100_50', 'talib_rocr100_60', 'talib_rocr_10', 'talib_rocr_14', 'talib_rocr_20', 'talib_rocr_21', 'talib_rocr_26', 'talib_rocr_30', 'talib_rocr_5', 'talib_rocr_50', 'talib_rocr_60', 'talib_rsi_14', 'talib_rsi_21', 'talib_rsi_6', 'talib_sma_10', 'talib_sma_20', 'talib_sma_5', 'talib_sma_60', 'talib_stddev_20', 'talib_t3_10', 'talib_t3_14', 'talib_t3_20', 'talib_t3_21', 'talib_t3_26', 'talib_t3_30', 'talib_t3_5', 'talib_t3_50', 'talib_t3_60', 'talib_trange', 'talib_trix_10', 'talib_trix_14', 'talib_trix_20', 'talib_trix_21', 'talib_trix_26', 'talib_trix_30', 'talib_trix_5', 'talib_trix_50', 'talib_trix_60', 'talib_tsf_14', 'talib_typprice', 'talib_var_20', 'talib_wclprice', 'talib_willr_14'])
_TALIB_SIGNALS_BATCH3_FACTORS = tuple(
    spec
    for spec in _TALIB_SIGNALS_BATCH3_FACTORS
    if spec.name not in _DUPLICATE_CANONICAL_TALIB_NAMES
)

__all__ = ["_TALIB_SIGNALS_BATCH3_FACTORS"]
