"""Factor family: microstructure (Roll spread, Smart Money, VPIN, Amihud, Turnover)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from ..model import FactorSpec
from ._panel_ops import (
    _row_chunk_size,
    cross_sectional_rank_pct,
    rolling_corr_2d,
    rolling_cov_2d,
    rolling_mean_2d,
)
from ._shared import _simple_returns


def _roll_spread(close: pd.DataFrame) -> pd.DataFrame:
    ret = _simple_returns(close).to_numpy(dtype=np.float64)
    ret_lag = np.vstack([np.full((1, ret.shape[1]), np.nan), ret[:-1]])
    cov = rolling_cov_2d(ret, ret_lag, 20)
    spread = np.where(np.isfinite(cov), 2.0 * np.sqrt(np.maximum(-cov, 0.0)), np.nan)
    return pd.DataFrame(spread, index=close.index, columns=close.columns)


def _smart_money_window(close: pd.DataFrame, volume: pd.DataFrame, *, window: int) -> pd.DataFrame:
    """Vectorized Smart Money Q factor: VWAP(top-20% S-score days) / VWAP(all) - 1."""

    c = close.to_numpy(dtype=np.float64)
    v = np.maximum(volume.reindex_like(close).to_numpy(dtype=np.float64), 0.0)
    ret = _simple_returns(close).to_numpy(dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        s_score = np.abs(ret) / np.sqrt(np.maximum(v, 1.0))

    n_rows, n_cols = c.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows < window:
        return pd.DataFrame(out, index=close.index, columns=close.columns)

    k = max(1, int(np.ceil(window * 0.2)))
    n_win = n_rows - window + 1
    step = _row_chunk_size(n_cols, window, bytes_budget=32 * 1024 * 1024)
    with np.errstate(invalid="ignore", divide="ignore"):
        for s0 in range(0, n_win, step):
            s1 = min(s0 + step, n_win)
            wc = sliding_window_view(c[s0 : s1 + window - 1], window, axis=0)
            wv = sliding_window_view(v[s0 : s1 + window - 1], window, axis=0)
            ws = sliding_window_view(s_score[s0 : s1 + window - 1], window, axis=0)
            ws_clean = np.where(np.isfinite(ws), ws, -np.inf)
            order = np.argsort(ws_clean, axis=2)[:, :, -k:]
            top_c = np.take_along_axis(wc, order, axis=2)
            top_v = np.take_along_axis(wv, order, axis=2)
            all_v = np.nansum(wv, axis=2)
            all_vwap = np.nansum(wc * wv, axis=2) / all_v
            smart_v = np.nansum(top_v, axis=2)
            smart_vwap = np.nansum(top_c * top_v, axis=2) / smart_v
            out[window - 1 + s0 : window - 1 + s1] = np.where(
                (all_vwap > 0) & (smart_v > 0), smart_vwap / all_vwap - 1.0, np.nan
            )

    return pd.DataFrame(out, index=close.index, columns=close.columns)


def _vpin_proxy(close: pd.DataFrame, volume: pd.DataFrame, *, window: int) -> pd.DataFrame:
    """Bulk-volume-classification daily VPIN proxy."""

    ret = _simple_returns(close).to_numpy(dtype=np.float64)
    vol = np.maximum(volume.reindex_like(close).to_numpy(dtype=np.float64), 0.0)
    signed_imb = np.abs(np.tanh(ret * 20.0)) * vol
    num = rolling_mean_2d(signed_imb, window, min_periods=max(2, window // 2))
    den = rolling_mean_2d(vol, window, min_periods=max(2, window // 2))
    with np.errstate(invalid="ignore", divide="ignore"):
        vpin = np.where(den > 1e-12, num / den, np.nan)
    return pd.DataFrame(vpin, index=close.index, columns=close.columns)


def _amihud_daily(close: pd.DataFrame, amount: pd.DataFrame) -> np.ndarray:
    ret = np.abs(_simple_returns(close).to_numpy(dtype=np.float64))
    amt = amount.reindex_like(close).to_numpy(dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where((amt > 1e-6) & np.isfinite(ret), ret / (amt / 1e8), np.nan)


def _amihud_window(close: pd.DataFrame, amount: pd.DataFrame, *, window: int) -> pd.DataFrame:
    raw = _amihud_daily(close, amount)
    val = rolling_mean_2d(raw, window, min_periods=max(5, window // 2))
    return pd.DataFrame(val, index=close.index, columns=close.columns)


def _price_impact_window(close: pd.DataFrame, amount: pd.DataFrame, *, window: int) -> pd.DataFrame:
    ret = np.abs(_simple_returns(close).to_numpy(dtype=np.float64))
    amt = amount.reindex_like(close).to_numpy(dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        daily = np.where((amt > 1e-6) & np.isfinite(ret), ret / np.sqrt(amt / 1e8), np.nan)
    val = rolling_mean_2d(daily, window, min_periods=max(5, window // 2))
    return pd.DataFrame(val, index=close.index, columns=close.columns)


def _liquidity_turnover(turnover: pd.DataFrame) -> pd.DataFrame:
    return turnover.astype(float)


def _liquidity_turnover_ma(turnover: pd.DataFrame, *, window: int) -> pd.DataFrame:
    arr = rolling_mean_2d(turnover.to_numpy(dtype=np.float64), window, min_periods=max(2, window // 2))
    return pd.DataFrame(arr, index=turnover.index, columns=turnover.columns)


def _liquidity_turnover_rank(turnover: pd.DataFrame) -> pd.DataFrame:
    return cross_sectional_rank_pct(turnover.astype(float))


def _liquidity_turnover_price_corr(close: pd.DataFrame, turnover: pd.DataFrame) -> pd.DataFrame:
    arr = rolling_corr_2d(
        close.to_numpy(dtype=np.float64),
        turnover.reindex_like(close).to_numpy(dtype=np.float64),
        20,
    )
    return pd.DataFrame(arr, index=close.index, columns=close.columns)


def _liquidity_amihud(close: pd.DataFrame, amount: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(_amihud_daily(close, amount), index=close.index, columns=close.columns)


def _liquidity_amihud_rank(close: pd.DataFrame, amount: pd.DataFrame) -> pd.DataFrame:
    ma20 = _amihud_window(close, amount, window=20)
    return cross_sectional_rank_pct(ma20)


_MICROSTRUCTURE_FACTORS: tuple[FactorSpec, ...] = (
    FactorSpec(
        name="roll_spread",
        compute=_roll_spread,
        inputs={"close": "daily.close"},
        lookback=22,
        category="microstructure",
        aliases=("ROLL_SPREAD", "Roll价差"),
        description="20-day Roll implied bid-ask spread (2D panel vectorized)",
    ),
    FactorSpec(
        name="smart_money_q",
        compute=lambda close, volume: _smart_money_window(close, volume, window=20),
        inputs={"close": "daily.close", "volume": "daily.volume"},
        lookback=21,
        category="smart_money",
        aliases=("SMART_MONEY_Q", "聪明钱Q因子", "smart_q"),
        description="20-day Smart Money Q factor (vectorized sliding window)",
    ),
    FactorSpec(
        name="smart_money_5d",
        compute=lambda close, volume: _smart_money_window(close, volume, window=5),
        inputs={"close": "daily.close", "volume": "daily.volume"},
        lookback=6,
        category="smart_money",
        aliases=("SMART_MONEY_5D", "聪明钱5日"),
        description="5-day Smart Money Q factor",
    ),
    FactorSpec(
        name="smart_money_20d",
        compute=lambda close, volume: _smart_money_window(close, volume, window=20),
        inputs={"close": "daily.close", "volume": "daily.volume"},
        lookback=21,
        category="smart_money",
        aliases=("SMART_MONEY_20D", "聪明钱20日"),
        description="20-day Smart Money Q factor",
    ),
    FactorSpec(
        name="smart_money_60d",
        compute=lambda close, volume: _smart_money_window(close, volume, window=60),
        inputs={"close": "daily.close", "volume": "daily.volume"},
        lookback=61,
        category="smart_money",
        aliases=("SMART_MONEY_60D", "聪明钱60日"),
        description="60-day Smart Money Q factor",
    ),
    FactorSpec(
        name="defense_vpin_5",
        compute=lambda close, volume: _vpin_proxy(close, volume, window=5),
        inputs={"close": "daily.close", "volume": "daily.volume"},
        lookback=6,
        category="defense_liquidity",
        aliases=("VPIN_5", "vpin_vpin_5"),
        description="5-day bulk-volume-classification VPIN proxy",
    ),
    FactorSpec(
        name="defense_vpin_10",
        compute=lambda close, volume: _vpin_proxy(close, volume, window=10),
        inputs={"close": "daily.close", "volume": "daily.volume"},
        lookback=11,
        category="defense_liquidity",
        aliases=("VPIN_10", "vpin_vpin_10"),
        description="10-day bulk-volume-classification VPIN proxy",
    ),
    FactorSpec(
        name="defense_vpin_20",
        compute=lambda close, volume: _vpin_proxy(close, volume, window=20),
        inputs={"close": "daily.close", "volume": "daily.volume"},
        lookback=21,
        category="defense_liquidity",
        aliases=("VPIN_20", "vpin_vpin_20"),
        description="20-day bulk-volume-classification VPIN proxy",
    ),
    FactorSpec(
        name="vpin_20",
        compute=lambda close, volume: _vpin_proxy(close, volume, window=20),
        inputs={"close": "daily.close", "volume": "daily.volume"},
        lookback=21,
        category="microstructure",
        aliases=(),
        description="20-day VPIN order-flow toxicity proxy",
    ),
    FactorSpec(
        name="defense_amihud_illiq_20",
        compute=lambda close, amount: _amihud_window(close, amount, window=20),
        inputs={"close": "daily.close", "amount": "daily.amount"},
        lookback=21,
        category="defense_liquidity",
        aliases=("AMIHUD_ILLIQ_20", "vpin_amihud_illiq_20"),
        description="20-day Amihud illiquidity ratio",
    ),
    FactorSpec(
        name="defense_amihud_illiq_60",
        compute=lambda close, amount: _amihud_window(close, amount, window=60),
        inputs={"close": "daily.close", "amount": "daily.amount"},
        lookback=61,
        category="defense_liquidity",
        aliases=("AMIHUD_ILLIQ_60", "vpin_amihud_illiq_60"),
        description="60-day Amihud illiquidity ratio",
    ),
    FactorSpec(
        name="defense_price_impact_20",
        compute=lambda close, amount: _price_impact_window(close, amount, window=20),
        inputs={"close": "daily.close", "amount": "daily.amount"},
        lookback=21,
        category="defense_liquidity",
        aliases=("PRICE_IMPACT_20", "vpin_price_impact_20"),
        description="20-day square-root price impact proxy",
    ),
    FactorSpec(
        name="defense_price_impact_60",
        compute=lambda close, amount: _price_impact_window(close, amount, window=60),
        inputs={"close": "daily.close", "amount": "daily.amount"},
        lookback=61,
        category="defense_liquidity",
        aliases=("PRICE_IMPACT_60", "vpin_price_impact_60"),
        description="60-day square-root price impact proxy",
    ),
    FactorSpec(
        name="liquidity_turnover",
        compute=_liquidity_turnover,
        inputs={"turnover": "daily.turnover_rate"},
        lookback=1,
        category="defense_liquidity",
        aliases=("LIQUIDITY_TURNOVER",),
        description="Daily turnover rate",
    ),
    FactorSpec(
        name="liquidity_turnover_ma5",
        compute=lambda turnover: _liquidity_turnover_ma(turnover, window=5),
        inputs={"turnover": "daily.turnover_rate"},
        lookback=5,
        category="defense_liquidity",
        aliases=("LIQUIDITY_TURNOVER_MA5",),
        description="5-day average turnover rate",
    ),
    FactorSpec(
        name="liquidity_turnover_ma20",
        compute=lambda turnover: _liquidity_turnover_ma(turnover, window=20),
        inputs={"turnover": "daily.turnover_rate"},
        lookback=20,
        category="defense_liquidity",
        aliases=("LIQUIDITY_TURNOVER_MA20",),
        description="20-day average turnover rate",
    ),
    FactorSpec(
        name="liquidity_turnover_rank",
        compute=_liquidity_turnover_rank,
        inputs={"turnover": "daily.turnover_rate"},
        lookback=1,
        category="defense_liquidity",
        aliases=("LIQUIDITY_TURNOVER_RANK",),
        description="Cross-sectional percentile rank of daily turnover",
    ),
    FactorSpec(
        name="liquidity_turnover_price_corr",
        compute=_liquidity_turnover_price_corr,
        inputs={"close": "daily.close", "turnover": "daily.turnover_rate"},
        lookback=20,
        category="defense_liquidity",
        aliases=("LIQUIDITY_TURNOVER_PRICE_CORR",),
        description="20-day rolling correlation between close and turnover rate",
    ),
    FactorSpec(
        name="liquidity_amihud",
        compute=_liquidity_amihud,
        inputs={"close": "daily.close", "amount": "daily.amount"},
        lookback=2,
        category="defense_liquidity",
        aliases=("LIQUIDITY_AMIHUD",),
        description="Daily Amihud illiquidity",
    ),
    FactorSpec(
        name="liquidity_amihud_ext",
        compute=lambda close, amount: _amihud_window(close, amount, window=20),
        inputs={"close": "daily.close", "amount": "daily.amount"},
        lookback=21,
        category="defense_liquidity",
        aliases=("LIQUIDITY_AMIHUD_EXT",),
        description="20-day extended Amihud illiquidity",
    ),
    FactorSpec(
        name="liquidity_amihud_ma20",
        compute=lambda close, amount: _amihud_window(close, amount, window=20),
        inputs={"close": "daily.close", "amount": "daily.amount"},
        lookback=21,
        category="defense_liquidity",
        aliases=("LIQUIDITY_AMIHUD_MA20",),
        description="20-day moving average of Amihud illiquidity",
    ),
    FactorSpec(
        name="liquidity_amihud_rank",
        compute=_liquidity_amihud_rank,
        inputs={"close": "daily.close", "amount": "daily.amount"},
        lookback=21,
        category="defense_liquidity",
        aliases=("LIQUIDITY_AMIHUD_RANK",),
        description="Cross-sectional percentile rank of 20-day Amihud illiquidity",
    ),
)

__all__ = ["_MICROSTRUCTURE_FACTORS"]
