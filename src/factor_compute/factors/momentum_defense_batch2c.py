"""Batch 2C pure PIT momentum, price-volume, defense, strategy-A, compound, custom & risk factor specs.

All 67 canonical specs are bound exclusively to the governed ``qdata_provider.py``
input contracts (``daily.*``, ``valuation.*``, ``fundamental.*``) with zero local I/O,
zero pandas ``.rolling()``/``.ewm()``, and strict PIT truncation invariance.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from ..model import FactorSpec
from ._panel_ops import (
    _row_chunk_size,
    causal_ema_2d,
    rolling_corr_2d,
    rolling_cov_2d,
    rolling_mean_2d,
    rolling_std_2d,
)

# ---------------------------------------------------------------------------
# Pure NumPy / strictly causal panel primitives (zero pandas .rolling / .ewm)
# ---------------------------------------------------------------------------


def safe_div(a, b) -> pd.DataFrame:
    if isinstance(b, pd.DataFrame):
        denom = b.where(b.abs() > 1e-12)
        return a / denom
    return a / b


def causal_ema(frame: pd.DataFrame, span: int) -> pd.DataFrame:
    arr = causal_ema_2d(frame.to_numpy(dtype=np.float64, copy=False), span=span)
    return pd.DataFrame(arr, index=frame.index, columns=frame.columns)


def panel_mean(
    frame: pd.DataFrame, window: int, min_periods: int | None = None
) -> pd.DataFrame:
    arr = rolling_mean_2d(
        frame.to_numpy(dtype=np.float64, copy=False),
        window=window,
        min_periods=min_periods,
    )
    return pd.DataFrame(arr, index=frame.index, columns=frame.columns)


def panel_sum(
    frame: pd.DataFrame, window: int, min_periods: int | None = None
) -> pd.DataFrame:
    arr = frame.to_numpy(dtype=np.float64, copy=False)
    n_rows, n_cols = arr.shape
    min_p = window if min_periods is None else min_periods
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows == 0 or window <= 0:
        return pd.DataFrame(out, index=frame.index, columns=frame.columns)
    if n_rows >= window:
        n_win = n_rows - window + 1
        step = _row_chunk_size(n_cols, window, bytes_budget=32 * 1024 * 1024)
        for s0 in range(0, n_win, step):
            s1 = min(s0 + step, n_win)
            win = sliding_window_view(arr[s0 : s1 + window - 1], window, axis=0)
            cnt = np.sum(np.isfinite(win), axis=2)
            s = np.nansum(win, axis=2)
            out[window - 1 + s0 : window - 1 + s1] = np.where(cnt >= min_p, s, np.nan)
    if min_p < window:
        for t in range(min(window - 1, n_rows)):
            sub = arr[: t + 1]
            cnt = np.sum(np.isfinite(sub), axis=0)
            s = np.nansum(sub, axis=0)
            out[t] = np.where(cnt >= min_p, s, np.nan)
    return pd.DataFrame(out, index=frame.index, columns=frame.columns)


def panel_std(
    frame: pd.DataFrame, window: int, *, ddof: int = 1, min_periods: int | None = None
) -> pd.DataFrame:
    arr = rolling_std_2d(
        frame.to_numpy(dtype=np.float64, copy=False),
        window=window,
        ddof=ddof,
        min_periods=min_periods,
    )
    return pd.DataFrame(arr, index=frame.index, columns=frame.columns)


def panel_max(frame: pd.DataFrame, window: int) -> pd.DataFrame:
    arr = frame.to_numpy(dtype=np.float64, copy=False)
    n_rows, n_cols = arr.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows >= window > 0:
        n_win = n_rows - window + 1
        step = _row_chunk_size(n_cols, window, bytes_budget=32 * 1024 * 1024)
        min_p = max(1, window // 2)
        for s0 in range(0, n_win, step):
            s1 = min(s0 + step, n_win)
            win = sliding_window_view(arr[s0 : s1 + window - 1], window, axis=0)
            cnt = np.sum(np.isfinite(win), axis=2)
            filled = np.where(np.isfinite(win), win, -np.inf)
            mx = np.max(filled, axis=2)
            out[window - 1 + s0 : window - 1 + s1] = np.where(cnt >= min_p, mx, np.nan)
    return pd.DataFrame(out, index=frame.index, columns=frame.columns)


def panel_min(frame: pd.DataFrame, window: int) -> pd.DataFrame:
    arr = frame.to_numpy(dtype=np.float64, copy=False)
    n_rows, n_cols = arr.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows >= window > 0:
        n_win = n_rows - window + 1
        step = _row_chunk_size(n_cols, window, bytes_budget=32 * 1024 * 1024)
        min_p = max(1, window // 2)
        for s0 in range(0, n_win, step):
            s1 = min(s0 + step, n_win)
            win = sliding_window_view(arr[s0 : s1 + window - 1], window, axis=0)
            cnt = np.sum(np.isfinite(win), axis=2)
            filled = np.where(np.isfinite(win), win, np.inf)
            mn = np.min(filled, axis=2)
            out[window - 1 + s0 : window - 1 + s1] = np.where(cnt >= min_p, mn, np.nan)
    return pd.DataFrame(out, index=frame.index, columns=frame.columns)


def panel_corr(x: pd.DataFrame, y: pd.DataFrame, window: int) -> pd.DataFrame:
    arr = rolling_corr_2d(
        x.to_numpy(dtype=np.float64, copy=False),
        y.to_numpy(dtype=np.float64, copy=False),
        window=window,
    )
    return pd.DataFrame(arr, index=x.index, columns=x.columns)


def panel_cov(x: pd.DataFrame, y: pd.DataFrame, window: int) -> pd.DataFrame:
    arr = rolling_cov_2d(
        x.to_numpy(dtype=np.float64, copy=False),
        y.to_numpy(dtype=np.float64, copy=False),
        window=window,
    )
    return pd.DataFrame(arr, index=x.index, columns=x.columns)


def _panel_ols_slope_r2(
    frame: pd.DataFrame, window: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Strictly causal trailing OLS slope and R^2 against time index 0..window-1."""
    arr = frame.to_numpy(dtype=np.float64, copy=False)
    n_rows, n_cols = arr.shape
    slope_out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    r2_out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows < window or window < 3:
        return (
            pd.DataFrame(slope_out, index=frame.index, columns=frame.columns),
            pd.DataFrame(r2_out, index=frame.index, columns=frame.columns),
        )
    n_win = n_rows - window + 1
    step = _row_chunk_size(n_cols, window, bytes_budget=32 * 1024 * 1024)
    min_p = max(3, window // 2)
    x = np.arange(window, dtype=np.float64)[None, None, :]
    with np.errstate(invalid="ignore", divide="ignore"):
        for s0 in range(0, n_win, step):
            s1 = min(s0 + step, n_win)
            win = sliding_window_view(arr[s0 : s1 + window - 1], window, axis=0)
            valid = np.isfinite(win)
            cnt = np.sum(valid, axis=2)
            x_sum = np.sum(np.where(valid, x, 0.0), axis=2)
            y_sum = np.sum(np.where(valid, win, 0.0), axis=2)
            mx = x_sum / cnt
            my = y_sum / cnt
            dx = np.where(valid, x - mx[:, :, None], 0.0)
            dy = np.where(valid, win - my[:, :, None], 0.0)
            sxx = np.sum(dx * dx, axis=2)
            syy = np.sum(dy * dy, axis=2)
            sxy = np.sum(dx * dy, axis=2)
            slope = np.where(sxx > 1e-12, sxy / sxx, np.nan)
            r2 = np.where((sxx > 1e-12) & (syy > 1e-12), (sxy * sxy) / (sxx * syy), 0.0)
            r2 = np.clip(r2, 0.0, 1.0)
            ok = cnt >= min_p
            slope_out[window - 1 + s0 : window - 1 + s1] = np.where(ok, slope, np.nan)
            r2_out[window - 1 + s0 : window - 1 + s1] = np.where(ok, r2, np.nan)
    return (
        pd.DataFrame(slope_out, index=frame.index, columns=frame.columns),
        pd.DataFrame(r2_out, index=frame.index, columns=frame.columns),
    )


def _cs_zscore(frame: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional z-score per date row; returns 0.0 when std <= 1e-12."""
    arr = frame.to_numpy(dtype=np.float64, copy=False)
    valid = np.isfinite(arr)
    cnt = valid.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(
            cnt > 0,
            np.nansum(np.where(valid, arr, np.nan), axis=1, keepdims=True) / cnt,
            np.nan,
        )
        diff = np.where(valid, arr - mean, np.nan)
        var = np.where(
            cnt > 1,
            np.nansum(diff * diff, axis=1, keepdims=True) / (cnt - 1.0),
            0.0,
        )
        std = np.sqrt(np.maximum(var, 0.0))
        z = np.where(valid, np.where(std > 1e-12, diff / std, 0.0), np.nan)
    return pd.DataFrame(z, index=frame.index, columns=frame.columns)


def _cs_rank(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.rank(axis=1, pct=True)


def _cs_mean(frame: pd.DataFrame) -> pd.DataFrame:
    arr = frame.to_numpy(dtype=np.float64, copy=False)
    valid = np.isfinite(arr)
    cnt = valid.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(
            cnt > 0,
            np.nansum(np.where(valid, arr, np.nan), axis=1, keepdims=True) / cnt,
            np.nan,
        )
    broadcast = np.broadcast_to(mean, arr.shape).copy()
    return pd.DataFrame(broadcast, index=frame.index, columns=frame.columns)


def _returns(close: pd.DataFrame) -> pd.DataFrame:
    prev = close.shift(1)
    return safe_div(close - prev, prev)


def _book_equity(market_cap: pd.DataFrame, pb_ratio: pd.DataFrame) -> pd.DataFrame:
    pb = pb_ratio.where(pb_ratio > 0)
    return safe_div(market_cap, pb)


def _spec(
    name: str,
    compute,
    inputs: dict[str, str],
    lookback: int,
    category: str,
    description: str = "",
) -> FactorSpec:
    compute.__name__ = name
    return FactorSpec(
        name=name,
        compute=compute,
        inputs=inputs,
        lookback=lookback,
        category=category,
        description=description or f"Pure PIT {category} factor: {name}",
    )


# ---------------------------------------------------------------------------
# 1. Momentum (17)
# ---------------------------------------------------------------------------


def _computed_rev5(close: pd.DataFrame) -> pd.DataFrame:
    return -safe_div(close - close.shift(5), close.shift(5))


def _momentum_decomposition(close: pd.DataFrame) -> pd.DataFrame:
    med = safe_div(close.shift(20) - close.shift(120), close.shift(120))
    short = safe_div(close - close.shift(20), close.shift(20))
    return med - short


def _factor_momentum(close: pd.DataFrame) -> pd.DataFrame:
    ret = _returns(close)
    rel_ret = ret - _cs_mean(ret)
    return panel_sum(rel_ret, 20)


def _info_discreteness_12_1(close: pd.DataFrame) -> pd.DataFrame:
    ret = _returns(close)
    pret = safe_div(close.shift(21) - close.shift(252), close.shift(252))
    pos = (ret > 0).astype(float).where(ret.notna())
    neg = (ret < 0).astype(float).where(ret.notna())
    pct_pos = panel_mean(pos, 231).shift(21)
    pct_neg = panel_mean(neg, 231).shift(21)
    sign_p = np.sign(pret)
    return sign_p * (pct_neg - pct_pos)


def _make_vpt_windowed(window: int):
    def _fn(close: pd.DataFrame, volume: pd.DataFrame) -> pd.DataFrame:
        ret = _returns(close)
        return safe_div(panel_sum(ret * volume, window), panel_sum(volume, window))

    return _fn


def _team_coin_cond_mom(close: pd.DataFrame, volume: pd.DataFrame) -> pd.DataFrame:
    ret_20 = safe_div(close - close.shift(20), close.shift(20))
    vol_ratio = safe_div(panel_mean(volume, 5), panel_mean(volume, 20))
    return ret_20 * vol_ratio


def _etf_vol_rank(close: pd.DataFrame) -> pd.DataFrame:
    ret = _returns(close)
    return _cs_rank(panel_std(ret, 20))


def _etf_r2_momentum(close: pd.DataFrame) -> pd.DataFrame:
    log_c = np.log(close.where(close > 0))
    slope, r2 = _panel_ols_slope_r2(log_c, 25)
    ann_slope = np.expm1(slope * 252.0)
    return ann_slope * r2


def _etf_trend_r2(close: pd.DataFrame) -> pd.DataFrame:
    log_c = np.log(close.where(close > 0))
    _, r2 = _panel_ols_slope_r2(log_c, 25)
    return r2


def _etf_vol_trnd_score(close: pd.DataFrame, volume: pd.DataFrame) -> pd.DataFrame:
    ret = _returns(close)
    sharpe_20 = safe_div(panel_mean(ret, 20), panel_std(ret, 20))
    vol_boost = 1.0 + np.tanh(
        safe_div(panel_mean(volume, 5), panel_mean(volume, 20)) - 1.0
    )
    return sharpe_20 * vol_boost


def _fifty_two_week_close_rank(close: pd.DataFrame) -> pd.DataFrame:
    hi = panel_max(close, 252)
    lo = panel_min(close, 252)
    rng = hi - lo
    rank = safe_div(close - lo, rng)
    return rank.where(rng.abs() > 1e-12, 0.5).where(hi.notna() & lo.notna())


def _residual_momentum_12_1(close: pd.DataFrame) -> pd.DataFrame:
    """Strictly causal 12-1 residual momentum (Blitz, Huij & Martens 2011)."""
    ret = _returns(close)
    mkt = _cs_mean(ret)
    r_arr = ret.to_numpy(dtype=np.float64, copy=False)
    m_arr = mkt.to_numpy(dtype=np.float64, copy=False)
    n_rows, n_cols = r_arr.shape
    win_len = 231
    skip = 21
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows >= win_len + skip:
        n_eff = n_rows - skip - (win_len - 1)
        step = _row_chunk_size(n_cols, win_len, bytes_budget=32 * 1024 * 1024)
        with np.errstate(invalid="ignore", divide="ignore"):
            for s0 in range(0, n_eff, step):
                s1 = min(s0 + step, n_eff)
                wr = sliding_window_view(r_arr[s0 : s1 + win_len - 1], win_len, axis=0)
                wm = sliding_window_view(m_arr[s0 : s1 + win_len - 1], win_len, axis=0)
                valid = np.isfinite(wr) & np.isfinite(wm)
                cnt = np.sum(valid, axis=2)
                mr = np.sum(np.where(valid, wr, 0.0), axis=2) / cnt
                mm = np.sum(np.where(valid, wm, 0.0), axis=2) / cnt
                dr = np.where(valid, wr - mr[:, :, None], 0.0)
                dm = np.where(valid, wm - mm[:, :, None], 0.0)
                var_m = np.sum(dm * dm, axis=2)
                cov_rm = np.sum(dr * dm, axis=2)
                beta = np.where(var_m > 1e-12, cov_rm / var_m, 0.0)
                resid = np.where(valid, wr - beta[:, :, None] * wm, np.nan)
                mean_res = np.sum(np.where(valid, resid, 0.0), axis=2) / cnt
                d_res = np.where(valid, resid - mean_res[:, :, None], 0.0)
                std_res = np.sqrt(
                    np.maximum(np.sum(d_res * d_res, axis=2) / np.maximum(cnt - 1, 1), 0.0)
                )
                rmom = np.where(std_res > 1e-12, mean_res / std_res, 0.0)
                out[win_len - 1 + skip + s0 : win_len - 1 + skip + s1] = np.where(
                    cnt >= win_len // 2, rmom, np.nan
                )
    return pd.DataFrame(out, index=close.index, columns=close.columns)


def _etf_alpha_score(close: pd.DataFrame) -> pd.DataFrame:
    r2_mom = _etf_r2_momentum(close)
    ret = _returns(close)
    sharpe_60 = safe_div(panel_mean(ret, 60), panel_std(ret, 60))
    return 0.5 * _cs_zscore(r2_mom) + 0.5 * _cs_zscore(sharpe_60)


_MOMENTUM_BATCH2C = (
    _spec("computed_rev5", _computed_rev5, {"close": "daily.close"}, 5, "momentum"),
    _spec(
        "momentum_decomposition",
        _momentum_decomposition,
        {"close": "daily.close"},
        120,
        "momentum",
    ),
    _spec(
        "factor_momentum", _factor_momentum, {"close": "daily.close"}, 20, "momentum"
    ),
    _spec(
        "info_discreteness_12_1",
        _info_discreteness_12_1,
        {"close": "daily.close"},
        252,
        "momentum",
    ),
    _spec(
        "vpt_windowed_10",
        _make_vpt_windowed(10),
        {"close": "daily.close", "volume": "daily.volume"},
        10,
        "momentum",
    ),
    _spec(
        "vpt_windowed_15",
        _make_vpt_windowed(15),
        {"close": "daily.close", "volume": "daily.volume"},
        15,
        "momentum",
    ),
    _spec(
        "vpt_windowed_20",
        _make_vpt_windowed(20),
        {"close": "daily.close", "volume": "daily.volume"},
        20,
        "momentum",
    ),
    _spec(
        "vpt_windowed_25",
        _make_vpt_windowed(25),
        {"close": "daily.close", "volume": "daily.volume"},
        25,
        "momentum",
    ),
    _spec(
        "vpt_windowed_60",
        _make_vpt_windowed(60),
        {"close": "daily.close", "volume": "daily.volume"},
        60,
        "momentum",
    ),
    _spec(
        "team_coin_cond_mom",
        _team_coin_cond_mom,
        {"close": "daily.close", "volume": "daily.volume"},
        20,
        "momentum",
    ),
    _spec("etf_vol_rank", _etf_vol_rank, {"close": "daily.close"}, 20, "momentum"),
    _spec(
        "etf_vol_trnd_score",
        _etf_vol_trnd_score,
        {"close": "daily.close", "volume": "daily.volume"},
        20,
        "momentum",
    ),
    _spec(
        "fifty_two_week_close_rank",
        _fifty_two_week_close_rank,
        {"close": "daily.close"},
        252,
        "momentum",
    ),
    _spec(
        "residual_momentum_12_1",
        _residual_momentum_12_1,
        {"close": "daily.close"},
        252,
        "momentum",
    ),
    _spec(
        "etf_r2_momentum", _etf_r2_momentum, {"close": "daily.close"}, 25, "momentum"
    ),
    _spec(
        "etf_alpha_score", _etf_alpha_score, {"close": "daily.close"}, 60, "momentum"
    ),
    _spec("etf_trend_r2", _etf_trend_r2, {"close": "daily.close"}, 25, "momentum"),
)


# ---------------------------------------------------------------------------
# 2. Price-Volume (6)
# ---------------------------------------------------------------------------


def _pv_corr_trend(close: pd.DataFrame, volume: pd.DataFrame) -> pd.DataFrame:
    return panel_corr(close, volume, 5) - panel_corr(close, volume, 20)


def _cpv_composite(close: pd.DataFrame, volume: pd.DataFrame) -> pd.DataFrame:
    c20 = panel_corr(close, volume, 20)
    cr20 = panel_corr(_returns(close), volume, 20)
    c5_std = panel_std(panel_corr(close, volume, 5), 20)
    return (_cs_zscore(-c20) + _cs_zscore(-cr20) + _cs_zscore(-c5_std)) / 3.0


_PRICE_VOLUME_BATCH2C = (
    _spec(
        "pv_corr_5d",
        lambda close, volume: panel_corr(close, volume, 5),
        {"close": "daily.close", "volume": "daily.volume"},
        5,
        "price_volume",
    ),
    _spec(
        "pv_corr_10d",
        lambda close, volume: panel_corr(close, volume, 10),
        {"close": "daily.close", "volume": "daily.volume"},
        10,
        "price_volume",
    ),
    _spec(
        "pv_corr_ret_20d",
        lambda close, volume: panel_corr(_returns(close), volume, 20),
        {"close": "daily.close", "volume": "daily.volume"},
        20,
        "price_volume",
    ),
    _spec(
        "cpv_pv_corr",
        lambda close, volume: panel_corr(close, volume, 20),
        {"close": "daily.close", "volume": "daily.volume"},
        20,
        "price_volume",
    ),
    _spec(
        "pv_corr_trend",
        _pv_corr_trend,
        {"close": "daily.close", "volume": "daily.volume"},
        20,
        "price_volume",
    ),
    _spec(
        "cpv_composite",
        _cpv_composite,
        {"close": "daily.close", "volume": "daily.volume"},
        25,
        "price_volume",
    ),
)


# ---------------------------------------------------------------------------
# 3. Defense (5) & 4. Defense Composite (2) & 5. Defense Sentiment (2)
# ---------------------------------------------------------------------------


def _order_imbalance(
    open_: pd.DataFrame,
    high: pd.DataFrame,
    low: pd.DataFrame,
    close: pd.DataFrame,
    volume: pd.DataFrame,
    window: int,
) -> pd.DataFrame:
    hl = high - low
    clv = safe_div(2.0 * close - high - low, hl).where(
        hl.abs() > 1e-12, np.sign(close - open_)
    )
    return safe_div(panel_sum(clv * volume, window), panel_sum(volume, window))


def _make_defense_oi(window: int):
    def _fn(
        open: pd.DataFrame,
        high: pd.DataFrame,
        low: pd.DataFrame,
        close: pd.DataFrame,
        volume: pd.DataFrame,
    ) -> pd.DataFrame:
        return _order_imbalance(open, high, low, close, volume, window)

    return _fn


def _downside_vol(close: pd.DataFrame, window: int) -> pd.DataFrame:
    ret = _returns(close)
    neg_sq = np.minimum(ret, 0.0) ** 2
    return np.sqrt(panel_mean(neg_sq, window))


def _defense_composite(
    open: pd.DataFrame,
    high: pd.DataFrame,
    low: pd.DataFrame,
    close: pd.DataFrame,
    volume: pd.DataFrame,
) -> pd.DataFrame:
    dvol60 = _downside_vol(close, 60)
    vol20 = panel_std(_returns(close), 20)
    oi20 = _order_imbalance(open, high, low, close, volume, 20)
    return (_cs_rank(-dvol60) + _cs_rank(-vol20) + _cs_rank(oi20)) / 3.0


def _defense_composite_z(
    open: pd.DataFrame,
    high: pd.DataFrame,
    low: pd.DataFrame,
    close: pd.DataFrame,
    volume: pd.DataFrame,
) -> pd.DataFrame:
    return _cs_zscore(_defense_composite(open, high, low, close, volume))


def _sent_limit_proximity(
    close: pd.DataFrame, pre_close: pd.DataFrame
) -> pd.DataFrame:
    raw = safe_div(close - pre_close, 0.10 * pre_close).clip(lower=-1.0, upper=1.0)
    return panel_mean(raw, 20)


def _sent_composite(
    open: pd.DataFrame,
    close: pd.DataFrame,
    pre_close: pd.DataFrame,
    turnover_rate: pd.DataFrame,
) -> pd.DataFrame:
    lim = _sent_limit_proximity(close, pre_close)
    ov = panel_mean(safe_div(open - pre_close, pre_close), 20)
    to = panel_mean(turnover_rate, 20)
    return (_cs_zscore(lim) + _cs_zscore(ov) + _cs_zscore(-to)) / 3.0


_DEFENSE_BATCH2C = (
    _spec(
        "defense_order_imbalance_5",
        _make_defense_oi(5),
        {
            "open": "daily.open",
            "high": "daily.high",
            "low": "daily.low",
            "close": "daily.close",
            "volume": "daily.volume",
        },
        5,
        "defense",
    ),
    _spec(
        "defense_order_imbalance_10",
        _make_defense_oi(10),
        {
            "open": "daily.open",
            "high": "daily.high",
            "low": "daily.low",
            "close": "daily.close",
            "volume": "daily.volume",
        },
        10,
        "defense",
    ),
    _spec(
        "defense_order_imbalance_20",
        _make_defense_oi(20),
        {
            "open": "daily.open",
            "high": "daily.high",
            "low": "daily.low",
            "close": "daily.close",
            "volume": "daily.volume",
        },
        20,
        "defense",
    ),
    _spec(
        "defense_dvol_20",
        lambda close: _downside_vol(close, 20),
        {"close": "daily.close"},
        20,
        "defense",
    ),
    _spec(
        "defense_dvol_60",
        lambda close: _downside_vol(close, 60),
        {"close": "daily.close"},
        60,
        "defense",
    ),
)

_DEFENSE_COMPOSITE_BATCH2C = (
    _spec(
        "defense_composite",
        _defense_composite,
        {
            "open": "daily.open",
            "high": "daily.high",
            "low": "daily.low",
            "close": "daily.close",
            "volume": "daily.volume",
        },
        60,
        "defense_composite",
    ),
    _spec(
        "defense_composite_z",
        _defense_composite_z,
        {
            "open": "daily.open",
            "high": "daily.high",
            "low": "daily.low",
            "close": "daily.close",
            "volume": "daily.volume",
        },
        60,
        "defense_composite",
    ),
)

_DEFENSE_SENTIMENT_BATCH2C = (
    _spec(
        "sent_composite",
        _sent_composite,
        {
            "open": "daily.open",
            "close": "daily.close",
            "pre_close": "daily.pre_close",
            "turnover_rate": "daily.turnover_rate",
        },
        20,
        "defense_sentiment",
    ),
    _spec(
        "sent_limit_proximity",
        _sent_limit_proximity,
        {"close": "daily.close", "pre_close": "daily.pre_close"},
        20,
        "defense_sentiment",
    ),
)


# ---------------------------------------------------------------------------
# 6. Strategy-A (5) & 7. Strategy-A Novel (4)
# ---------------------------------------------------------------------------


def _defense_price_stability(close: pd.DataFrame) -> pd.DataFrame:
    return -panel_std(_returns(close), 60)


def _defense_accrual_proxy(
    net_profit: pd.DataFrame,
    operating_cash_flow: pd.DataFrame,
    total_assets: pd.DataFrame,
) -> pd.DataFrame:
    return -safe_div(net_profit - operating_cash_flow, total_assets)


def _defense_profitability(
    operating_profit: pd.DataFrame, total_assets: pd.DataFrame
) -> pd.DataFrame:
    return safe_div(operating_profit, total_assets)


def _defense_quality_raw(
    close: pd.DataFrame,
    net_profit: pd.DataFrame,
    operating_cash_flow: pd.DataFrame,
    operating_profit: pd.DataFrame,
    total_assets: pd.DataFrame,
) -> pd.DataFrame:
    stab = _defense_price_stability(close)
    accr = _defense_accrual_proxy(net_profit, operating_cash_flow, total_assets)
    prof = _defense_profitability(operating_profit, total_assets)
    return (_cs_zscore(stab) + _cs_zscore(accr) + _cs_zscore(prof)) / 3.0


def _dim_quality(
    close: pd.DataFrame,
    net_profit: pd.DataFrame,
    operating_cash_flow: pd.DataFrame,
    operating_profit: pd.DataFrame,
    total_assets: pd.DataFrame,
) -> pd.DataFrame:
    return _cs_rank(
        _defense_quality_raw(
            close, net_profit, operating_cash_flow, operating_profit, total_assets
        )
    )


def _llr_low_corr_amt(
    close: pd.DataFrame, volume: pd.DataFrame, amount: pd.DataFrame
) -> pd.DataFrame:
    c10 = -panel_corr(close, volume, 10)
    log_amt = -np.log1p(panel_mean(amount.clip(lower=0.0), 20))
    return 0.5 * _cs_zscore(c10) + 0.5 * _cs_zscore(log_amt)


def _corr_c10_amt20(
    close: pd.DataFrame, volume: pd.DataFrame, amount: pd.DataFrame
) -> pd.DataFrame:
    c10 = -panel_corr(close, volume, 10)
    amt20 = -panel_mean(amount, 20)
    return 0.5 * _cs_zscore(c10) + 0.5 * _cs_zscore(amt20)


def _corr_c10_vol60(close: pd.DataFrame, volume: pd.DataFrame) -> pd.DataFrame:
    c10 = -panel_corr(close, volume, 10)
    vol60 = -panel_std(_returns(close), 60)
    return 0.5 * _cs_zscore(c10) + 0.5 * _cs_zscore(vol60)


_STRATEGY_A_BATCH2C = (
    _spec(
        "defense_quality_raw",
        _defense_quality_raw,
        {
            "close": "daily.close",
            "net_profit": "fundamental.net_profit",
            "operating_cash_flow": "fundamental.operating_cash_flow",
            "operating_profit": "fundamental.operating_profit",
            "total_assets": "fundamental.total_assets",
        },
        60,
        "strategy_a",
    ),
    _spec(
        "dim_quality",
        _dim_quality,
        {
            "close": "daily.close",
            "net_profit": "fundamental.net_profit",
            "operating_cash_flow": "fundamental.operating_cash_flow",
            "operating_profit": "fundamental.operating_profit",
            "total_assets": "fundamental.total_assets",
        },
        60,
        "strategy_a",
    ),
    _spec(
        "defense_price_stability",
        _defense_price_stability,
        {"close": "daily.close"},
        60,
        "strategy_a",
    ),
    _spec(
        "defense_accrual_proxy",
        _defense_accrual_proxy,
        {
            "net_profit": "fundamental.net_profit",
            "operating_cash_flow": "fundamental.operating_cash_flow",
            "total_assets": "fundamental.total_assets",
        },
        1,
        "strategy_a",
    ),
    _spec(
        "defense_profitability",
        _defense_profitability,
        {
            "operating_profit": "fundamental.operating_profit",
            "total_assets": "fundamental.total_assets",
        },
        1,
        "strategy_a",
    ),
)

_STRATEGY_A_NOVEL_BATCH2C = (
    _spec(
        "corr_c10_only",
        lambda close, volume: -panel_corr(close, volume, 10),
        {"close": "daily.close", "volume": "daily.volume"},
        10,
        "strategy_a_novel",
    ),
    _spec(
        "llr_low_corr_amt",
        _llr_low_corr_amt,
        {"close": "daily.close", "volume": "daily.volume", "amount": "daily.amount"},
        20,
        "strategy_a_novel",
    ),
    _spec(
        "corr_c10_amt20",
        _corr_c10_amt20,
        {"close": "daily.close", "volume": "daily.volume", "amount": "daily.amount"},
        20,
        "strategy_a_novel",
    ),
    _spec(
        "corr_c10_vol60",
        _corr_c10_vol60,
        {"close": "daily.close", "volume": "daily.volume"},
        60,
        "strategy_a_novel",
    ),
)


# ---------------------------------------------------------------------------
# 8. Compound (4) & 9. Custom (4)
# ---------------------------------------------------------------------------


def _g_per(pe_ratio: pd.DataFrame, net_profit: pd.DataFrame) -> pd.DataFrame:
    prev = net_profit.shift(252)
    growth = safe_div(net_profit - prev, prev.abs())
    pe = pe_ratio.where(pe_ratio > 0)
    return safe_div(growth, pe)


def _pb_roe(
    pb_ratio: pd.DataFrame, market_cap: pd.DataFrame, net_profit: pd.DataFrame
) -> pd.DataFrame:
    roe = safe_div(net_profit, _book_equity(market_cap, pb_ratio))
    return _cs_zscore(roe) - _cs_zscore(pb_ratio)


def _zscore_20(close: pd.DataFrame) -> pd.DataFrame:
    return safe_div(close - panel_mean(close, 20), panel_std(close, 20))


def _zscore_slope(close: pd.DataFrame) -> pd.DataFrame:
    z = _zscore_20(close)
    slope, _ = _panel_ols_slope_r2(z, 10)
    return slope


def _combined_factor(
    close: pd.DataFrame, volume: pd.DataFrame, pb_ratio: pd.DataFrame
) -> pd.DataFrame:
    mom20 = safe_div(close - close.shift(20), close.shift(20))
    vol60 = -panel_std(_returns(close), 60)
    pv20 = -panel_corr(close, volume, 20)
    val = -pb_ratio
    return (
        _cs_zscore(mom20) + _cs_zscore(vol60) + _cs_zscore(pv20) + _cs_zscore(val)
    ) / 4.0


def _score(
    close: pd.DataFrame, volume: pd.DataFrame, pb_ratio: pd.DataFrame
) -> pd.DataFrame:
    return _cs_rank(_combined_factor(close, volume, pb_ratio))


_COMPOUND_BATCH2C = (
    _spec(
        "G_PER",
        _g_per,
        {"pe_ratio": "valuation.pe_ratio", "net_profit": "fundamental.net_profit"},
        252,
        "compound",
    ),
    _spec(
        "PB_ROE",
        _pb_roe,
        {
            "pb_ratio": "valuation.pb_ratio",
            "market_cap": "valuation.market_cap",
            "net_profit": "fundamental.net_profit",
        },
        1,
        "compound",
    ),
    _spec(
        "Variance20",
        lambda close: (panel_std(_returns(close), 20) ** 2) * 252.0,
        {"close": "daily.close"},
        20,
        "compound",
    ),
    _spec(
        "Variance60",
        lambda close: (panel_std(_returns(close), 60) ** 2) * 252.0,
        {"close": "daily.close"},
        60,
        "compound",
    ),
)

_CUSTOM_BATCH2C = (
    _spec("zscore", _zscore_20, {"close": "daily.close"}, 20, "custom"),
    _spec("zscore_slope", _zscore_slope, {"close": "daily.close"}, 30, "custom"),
    _spec(
        "combined_factor",
        _combined_factor,
        {
            "close": "daily.close",
            "volume": "daily.volume",
            "pb_ratio": "valuation.pb_ratio",
        },
        60,
        "custom",
    ),
    _spec(
        "score",
        _score,
        {
            "close": "daily.close",
            "volume": "daily.volume",
            "pb_ratio": "valuation.pb_ratio",
        },
        60,
        "custom",
    ),
)


# ---------------------------------------------------------------------------
# 10. Salience (3)
# ---------------------------------------------------------------------------


def _salience_str(close: pd.DataFrame, window: int, delta: float = 0.7) -> pd.DataFrame:
    """Cosemans & Frehen (2021) Salience Theory Return over trailing `window` days."""
    ret = _returns(close)
    mkt = _cs_mean(ret)
    r_arr = ret.to_numpy(dtype=np.float64, copy=False)
    m_arr = mkt.to_numpy(dtype=np.float64, copy=False)
    sigma = np.abs(r_arr - m_arr) / (np.abs(r_arr) + np.abs(m_arr) + 0.1)
    n_rows, n_cols = r_arr.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows < window or window < 3:
        return pd.DataFrame(out, index=close.index, columns=close.columns)

    n_win = n_rows - window + 1
    step = _row_chunk_size(n_cols, window, bytes_budget=32 * 1024 * 1024)
    min_p = max(3, window // 2)
    rank_vals = np.arange(1, window + 1, dtype=np.float64)[None, None, :]
    idx_n = np.arange(n_cols)[None, :, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        for s0 in range(0, n_win, step):
            s1 = min(s0 + step, n_win)
            wr = sliding_window_view(r_arr[s0 : s1 + window - 1], window, axis=0)
            ws = sliding_window_view(sigma[s0 : s1 + window - 1], window, axis=0)
            valid = np.isfinite(wr) & np.isfinite(ws)
            cnt = np.sum(valid, axis=2)
            s_safe = np.where(valid, ws, -np.inf)
            order = np.argsort(-s_safe, axis=2)
            ranks = np.empty_like(order, dtype=np.float64)
            idx_t = np.arange(s1 - s0)[:, None, None]
            ranks[idx_t, idx_n, order] = rank_vals
            w_raw = np.where(valid, delta**ranks, 0.0)
            w_sum = np.sum(w_raw, axis=2, keepdims=True)
            w_norm = np.where(w_sum > 1e-12, w_raw / w_sum, 0.0)
            str_ret = np.sum(w_norm * np.where(valid, wr, 0.0), axis=2)
            ew_ret = np.sum(np.where(valid, wr, 0.0), axis=2) / cnt
            val = str_ret - ew_ret
            out[window - 1 + s0 : window - 1 + s1] = np.where(cnt >= min_p, val, np.nan)
    return pd.DataFrame(out, index=close.index, columns=close.columns)


_SALIENCE_BATCH2C = (
    _spec(
        "salience_str",
        lambda close: _salience_str(close, 20),
        {"close": "daily.close"},
        20,
        "salience",
    ),
    _spec(
        "salience_str_5d",
        lambda close: _salience_str(close, 5),
        {"close": "daily.close"},
        5,
        "salience",
    ),
    _spec(
        "salience_str_20d",
        lambda close: _salience_str(close, 20),
        {"close": "daily.close"},
        20,
        "salience",
    ),
)


# ---------------------------------------------------------------------------
# 11. Volatility (3) & 12. Volume (4)
# ---------------------------------------------------------------------------


def _consolidation_60(
    high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame
) -> pd.DataFrame:
    return safe_div(panel_max(high, 60) - panel_min(low, 60), panel_mean(close, 60))


def _downside_risk(close: pd.DataFrame) -> pd.DataFrame:
    return _downside_vol(close, 60) * np.sqrt(252.0)


def _atr_6_norm(
    high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame, pre_close: pd.DataFrame
) -> pd.DataFrame:
    tr = np.maximum(
        high - low,
        np.maximum((high - pre_close).abs(), (low - pre_close).abs()),
    )
    return safe_div(panel_mean(tr, 6), close)


def _computed_davol(turnover_rate: pd.DataFrame) -> pd.DataFrame:
    return safe_div(
        panel_mean(turnover_rate, 5) - panel_mean(turnover_rate, 20),
        panel_std(turnover_rate, 20),
    )


_VOLATILITY_BATCH2C = (
    _spec(
        "consolidation_60",
        _consolidation_60,
        {"high": "daily.high", "low": "daily.low", "close": "daily.close"},
        60,
        "volatility",
    ),
    _spec("downside_risk", _downside_risk, {"close": "daily.close"}, 60, "volatility"),
    _spec(
        "atr_6_norm",
        _atr_6_norm,
        {
            "high": "daily.high",
            "low": "daily.low",
            "close": "daily.close",
            "pre_close": "daily.pre_close",
        },
        6,
        "volatility",
    ),
)

_VOLUME_BATCH2C = (
    _spec(
        "volume_zscore_20",
        lambda volume: safe_div(
            volume - panel_mean(volume, 20), panel_std(volume, 20)
        ),
        {"volume": "daily.volume"},
        20,
        "volume",
    ),
    _spec(
        "volume_ma_ratio",
        lambda volume: safe_div(panel_mean(volume, 5), panel_mean(volume, 20)),
        {"volume": "daily.volume"},
        20,
        "volume",
    ),
    _spec(
        "volume_ratio_20",
        lambda volume: safe_div(volume, panel_mean(volume, 20)),
        {"volume": "daily.volume"},
        20,
        "volume",
    ),
    _spec(
        "computed_davol",
        _computed_davol,
        {"turnover_rate": "daily.turnover_rate"},
        20,
        "volume",
    ),
)


# ---------------------------------------------------------------------------
# 13. Risk Factors (2) & 14. Risk (1)
# ---------------------------------------------------------------------------


def _max_drawdown_20(close: pd.DataFrame) -> pd.DataFrame:
    arr = close.to_numpy(dtype=np.float64, copy=False)
    n_rows, n_cols = arr.shape
    window = 20
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows >= window:
        n_win = n_rows - window + 1
        step = _row_chunk_size(n_cols, window, bytes_budget=32 * 1024 * 1024)
        with np.errstate(invalid="ignore", divide="ignore"):
            for s0 in range(0, n_win, step):
                s1 = min(s0 + step, n_win)
                win = sliding_window_view(arr[s0 : s1 + window - 1], window, axis=0)
                valid = np.isfinite(win) & (win > 0)
                cnt = np.sum(valid, axis=2)
                filled = np.where(valid, win, -np.inf)
                cummax = np.maximum.accumulate(filled, axis=2)
                dd = np.where(valid & (cummax > 0), win / cummax - 1.0, np.inf)
                mdd = np.min(dd, axis=2)
                out[window - 1 + s0 : window - 1 + s1] = np.where(
                    (cnt >= window // 2) & np.isfinite(mdd), mdd, np.nan
                )
    return pd.DataFrame(out, index=close.index, columns=close.columns)


def _beta_raw_extra(close: pd.DataFrame) -> pd.DataFrame:
    ret = _returns(close)
    mkt = _cs_mean(ret)
    cov = panel_cov(ret, mkt, 60)
    var_m = panel_std(mkt, 60) ** 2
    return safe_div(cov, var_m)


def _bab(close: pd.DataFrame) -> pd.DataFrame:
    beta_raw = _beta_raw_extra(close)
    beta_shrunk = 0.6 * beta_raw + 0.4
    return -beta_shrunk


_RISK_FACTORS_BATCH2C = (
    _spec(
        "max_drawdown_20", _max_drawdown_20, {"close": "daily.close"}, 20, "risk_factors"
    ),
    _spec(
        "beta_raw_extra", _beta_raw_extra, {"close": "daily.close"}, 60, "risk_factors"
    ),
)

_RISK_BATCH2C = (_spec("bab", _bab, {"close": "daily.close"}, 60, "risk"),)


# ---------------------------------------------------------------------------
# 15. Behavioral (1), 16. Liquidity (1), 17. Seasonality (1),
# 18. Sentiment (1), 19. Statistical (1)
# ---------------------------------------------------------------------------


def _capital_gain_overhang(
    close: pd.DataFrame, turnover_rate: pd.DataFrame
) -> pd.DataFrame:
    """Strictly causal Grinblatt & Han (2005) turnover-weighted Capital Gain Overhang."""
    c_arr = close.to_numpy(dtype=np.float64, copy=False)
    t_arr = turnover_rate.reindex_like(close).to_numpy(dtype=np.float64, copy=False)
    n_rows, n_cols = c_arr.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    rp = np.full(n_cols, np.nan, dtype=np.float64)

    for t in range(n_rows):
        p = c_arr[t]
        tr = t_arr[t]
        # Elementwise causal normalization (never depends on future median)
        to = np.where(np.isfinite(tr) & (tr > 0.5), tr / 100.0, tr)
        to = np.where(np.isfinite(to) & (to > 0.0), np.clip(to, 1e-4, 0.99), 0.01)

        valid_p = np.isfinite(p) & (p > 0.0)
        init = valid_p & ~np.isfinite(rp)
        upd = valid_p & np.isfinite(rp)
        rp = np.where(init, p, np.where(upd, (1.0 - to) * rp + to * p, rp))
        with np.errstate(invalid="ignore", divide="ignore"):
            out[t] = np.where(valid_p & np.isfinite(rp), (p - rp) / p, np.nan)
    return pd.DataFrame(out, index=close.index, columns=close.columns)


def _corwin_schultz_spread(high: pd.DataFrame, low: pd.DataFrame) -> pd.DataFrame:
    """Corwin & Schultz (2012) high-low bid-ask spread estimator (20-day mean)."""
    h = high.where(high > 0)
    low_value = low.where(low > 0)
    hl_ratio = np.log(safe_div(h, low_value))
    beta = hl_ratio**2 + hl_ratio.shift(1) ** 2
    h2 = np.maximum(h, h.shift(1))
    l2 = np.minimum(low_value, low_value.shift(1))
    gamma = np.log(safe_div(h2, l2)) ** 2
    denom = 3.0 - 2.0 * np.sqrt(2.0)
    alpha = (np.sqrt(2.0 * beta) - np.sqrt(beta)) / denom - np.sqrt(gamma / denom)
    exp_a = np.exp(alpha.clip(lower=-10.0, upper=10.0))
    spread = (2.0 * (exp_a - 1.0) / (1.0 + exp_a)).clip(lower=0.0)
    return panel_mean(spread, 20)


def _return_seasonality(close: pd.DataFrame) -> pd.DataFrame:
    return safe_div(close.shift(232) - close.shift(252), close.shift(252))


def _overnight_return_20(
    open: pd.DataFrame, pre_close: pd.DataFrame
) -> pd.DataFrame:
    ov = safe_div(open - pre_close, pre_close)
    return panel_mean(ov, 20)


def _pc_1(close: pd.DataFrame) -> pd.DataFrame:
    """Strictly causal trailing 60-day PCA first principal component loading.

    Sign-anchored so the largest-magnitude component of the first eigenvector
    is positive, guaranteeing deterministic sign invariance under truncation.
    """
    ret = _returns(close)
    r_arr = ret.to_numpy(dtype=np.float64, copy=False)
    n_rows, n_cols = r_arr.shape
    window = 60
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows < window or n_cols == 0:
        return pd.DataFrame(out, index=close.index, columns=close.columns)

    for t in range(window - 1, n_rows):
        sub = r_arr[t - window + 1 : t + 1]  # (window, N)
        valid = np.isfinite(sub)
        col_cnt = valid.sum(axis=0)
        good_cols = col_cnt >= max(10, window // 2)
        if not np.any(good_cols):
            continue
        x = sub[:, good_cols].copy()
        v_mask = np.isfinite(x)
        means = np.sum(np.where(v_mask, x, 0.0), axis=0) / np.maximum(
            v_mask.sum(axis=0), 1
        )
        x = np.where(v_mask, x - means[None, :], 0.0)
        k = x.shape[1]
        if k == 1:
            v1 = np.array([1.0], dtype=np.float64)
        elif k <= window:
            cov = (x.T @ x) / float(window - 1)
            _, eigvecs = np.linalg.eigh(cov)
            v1 = eigvecs[:, -1]
        else:
            _, _, vt = np.linalg.svd(x, full_matrices=False)
            v1 = vt[0]
        # Deterministic sign anchor: largest-magnitude entry > 0 (tie-break by sum)
        max_idx = int(np.argmax(np.abs(v1)))
        if v1[max_idx] < 0.0 or (v1[max_idx] == 0.0 and float(np.sum(v1)) < 0.0):
            v1 = -v1
        out[t, good_cols] = v1
    return pd.DataFrame(out, index=close.index, columns=close.columns)


_MISC_BATCH2C = (
    _spec(
        "capital_gain_overhang",
        _capital_gain_overhang,
        {"close": "daily.close", "turnover_rate": "daily.turnover_rate"},
        60,
        "behavioral",
    ),
    _spec(
        "corwin_schultz_spread",
        _corwin_schultz_spread,
        {"high": "daily.high", "low": "daily.low"},
        20,
        "liquidity",
    ),
    _spec(
        "return_seasonality",
        _return_seasonality,
        {"close": "daily.close"},
        252,
        "seasonality",
    ),
    _spec(
        "overnight_return_20",
        _overnight_return_20,
        {"open": "daily.open", "pre_close": "daily.pre_close"},
        20,
        "sentiment",
    ),
    _spec("pc_1", _pc_1, {"close": "daily.close"}, 60, "statistical"),
)


_MOMENTUM_DEFENSE_BATCH2C_FACTORS: tuple[FactorSpec, ...] = (
    _MOMENTUM_BATCH2C
    + _PRICE_VOLUME_BATCH2C
    + _DEFENSE_BATCH2C
    + _DEFENSE_COMPOSITE_BATCH2C
    + _DEFENSE_SENTIMENT_BATCH2C
    + _STRATEGY_A_BATCH2C
    + _STRATEGY_A_NOVEL_BATCH2C
    + _COMPOUND_BATCH2C
    + _CUSTOM_BATCH2C
    + _SALIENCE_BATCH2C
    + _VOLATILITY_BATCH2C
    + _VOLUME_BATCH2C
    + _RISK_FACTORS_BATCH2C
    + _RISK_BATCH2C
    + _MISC_BATCH2C
)

__all__ = ["_MOMENTUM_DEFENSE_BATCH2C_FACTORS"]
