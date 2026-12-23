"""Factor family: higher_moment (idiosyncratic skewness, downside beta, coskewness)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from ..model import FactorSpec
from ._panel_ops import _row_chunk_size
from ._shared import _simple_returns


def _market_proxy_returns(ret: np.ndarray) -> np.ndarray:
    """Equal-weight cross-sectional market return proxy, broadcast to (T, N)."""

    cnt = np.sum(np.isfinite(ret), axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mkt = np.where(cnt > 0, np.nansum(ret, axis=1) / np.maximum(cnt, 1), np.nan)
    return np.broadcast_to(mkt[:, None], ret.shape)


def _idiosyncratic_skewness_60(close: pd.DataFrame) -> pd.DataFrame:
    ret = _simple_returns(close).to_numpy(dtype=np.float64)
    mkt = _market_proxy_returns(ret)
    n_rows, n_cols = ret.shape
    window = 60
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows < window:
        return pd.DataFrame(out, index=close.index, columns=close.columns)

    n_win = n_rows - window + 1
    step = _row_chunk_size(n_cols, window, bytes_budget=32 * 1024 * 1024)
    with np.errstate(invalid="ignore", divide="ignore"):
        for s0 in range(0, n_win, step):
            s1 = min(s0 + step, n_win)
            wr = sliding_window_view(ret[s0 : s1 + window - 1], window, axis=0)
            wm = sliding_window_view(mkt[s0 : s1 + window - 1], window, axis=0)
            valid = np.isfinite(wr) & np.isfinite(wm)
            cnt = np.sum(valid, axis=2)
            mr = np.sum(np.where(valid, wr, 0.0), axis=2) / cnt
            mm = np.sum(np.where(valid, wm, 0.0), axis=2) / cnt
            dr = np.where(valid, wr - mr[:, :, None], 0.0)
            dm = np.where(valid, wm - mm[:, :, None], 0.0)
            var_m = np.sum(dm * dm, axis=2)
            beta = np.where(var_m > 1e-12, np.sum(dr * dm, axis=2) / var_m, 0.0)
            alpha = mr - beta * mm
            resid = np.where(valid, wr - (alpha[:, :, None] + beta[:, :, None] * wm), 0.0)
            r_mean = np.sum(resid, axis=2) / cnt
            rd = np.where(valid, resid - r_mean[:, :, None], 0.0)
            m2 = np.sum(rd * rd, axis=2) / cnt
            m3 = np.sum(rd * rd * rd, axis=2) / cnt
            std = np.sqrt(np.maximum(m2, 0.0))
            skew = np.where(std > 1e-12, m3 / (std ** 3), np.nan)
            out[window - 1 + s0 : window - 1 + s1] = np.where(cnt >= 30, skew, np.nan)

    return pd.DataFrame(out, index=close.index, columns=close.columns)


def _downside_beta_252(close: pd.DataFrame) -> pd.DataFrame:
    ret = _simple_returns(close).to_numpy(dtype=np.float64)
    mkt = _market_proxy_returns(ret)
    n_rows, n_cols = ret.shape
    window = 252
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows < window:
        return pd.DataFrame(out, index=close.index, columns=close.columns)

    n_win = n_rows - window + 1
    step = _row_chunk_size(n_cols, window, bytes_budget=32 * 1024 * 1024)
    with np.errstate(invalid="ignore", divide="ignore"):
        for s0 in range(0, n_win, step):
            s1 = min(s0 + step, n_win)
            wr = sliding_window_view(ret[s0 : s1 + window - 1], window, axis=0)
            wm = sliding_window_view(mkt[s0 : s1 + window - 1], window, axis=0)
            down = np.isfinite(wr) & np.isfinite(wm) & (wm < 0.0)
            cnt = np.sum(down, axis=2)
            mr = np.sum(np.where(down, wr, 0.0), axis=2) / cnt
            mm = np.sum(np.where(down, wm, 0.0), axis=2) / cnt
            dr = np.where(down, wr - mr[:, :, None], 0.0)
            dm = np.where(down, wm - mm[:, :, None], 0.0)
            var_m = np.sum(dm * dm, axis=2)
            beta = np.where(var_m > 1e-12, np.sum(dr * dm, axis=2) / var_m, np.nan)
            out[window - 1 + s0 : window - 1 + s1] = np.where(cnt >= 20, beta, np.nan)

    return pd.DataFrame(out, index=close.index, columns=close.columns)


def _coskewness_60(close: pd.DataFrame) -> pd.DataFrame:
    ret = _simple_returns(close).to_numpy(dtype=np.float64)
    mkt = _market_proxy_returns(ret)
    n_rows, n_cols = ret.shape
    window = 60
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows < window:
        return pd.DataFrame(out, index=close.index, columns=close.columns)

    n_win = n_rows - window + 1
    step = _row_chunk_size(n_cols, window, bytes_budget=32 * 1024 * 1024)
    with np.errstate(invalid="ignore", divide="ignore"):
        for s0 in range(0, n_win, step):
            s1 = min(s0 + step, n_win)
            wr = sliding_window_view(ret[s0 : s1 + window - 1], window, axis=0)
            wm = sliding_window_view(mkt[s0 : s1 + window - 1], window, axis=0)
            valid = np.isfinite(wr) & np.isfinite(wm)
            cnt = np.sum(valid, axis=2)
            mr = np.sum(np.where(valid, wr, 0.0), axis=2) / cnt
            mm = np.sum(np.where(valid, wm, 0.0), axis=2) / cnt
            dr = np.where(valid, wr - mr[:, :, None], 0.0)
            dm = np.where(valid, wm - mm[:, :, None], 0.0)
            num = np.sum(dr * dm * dm, axis=2) / cnt
            sr = np.sqrt(np.maximum(np.sum(dr * dr, axis=2) / cnt, 0.0))
            vm = np.sum(dm * dm, axis=2) / cnt
            den = sr * vm
            cs = np.where(den > 1e-12, num / den, np.nan)
            out[window - 1 + s0 : window - 1 + s1] = np.where(cnt >= 30, cs, np.nan)

    return pd.DataFrame(out, index=close.index, columns=close.columns)


_HIGHER_MOMENT_FACTORS: tuple[FactorSpec, ...] = (
    FactorSpec(
        name="idiosyncratic_skewness_60",
        compute=_idiosyncratic_skewness_60,
        inputs={"close": "daily.close"},
        lookback=60,
        category="higher_moment",
        aliases=("IDIOSYNCRATIC_SKEWNESS_60", "特质偏度", "idio_skewness"),
        description="60-day rolling idiosyncratic return skewness (2D panel vectorized)",
    ),
    FactorSpec(
        name="downside_beta_252",
        compute=_downside_beta_252,
        inputs={"close": "daily.close"},
        lookback=252,
        category="higher_moment",
        aliases=("DOWNSIDE_BETA_252", "下行beta", "downside_beta"),
        description="252-day rolling downside market beta (2D panel vectorized)",
    ),
    FactorSpec(
        name="coskewness_60",
        compute=_coskewness_60,
        inputs={"close": "daily.close"},
        lookback=60,
        category="higher_moment",
        aliases=("COSKEWNESS_60", "协偏度", "coskewness"),
        description="60-day rolling market coskewness (2D panel vectorized)",
    ),
)

__all__ = ["_HIGHER_MOMENT_FACTORS"]
