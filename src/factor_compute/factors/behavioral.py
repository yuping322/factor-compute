"""Factor family: behavioral & chip distribution (CGO + triangular-PDF chip factors)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from ..model import FactorSpec
from ._panel_ops import compute_chip_panels, rolling_mean_2d, rolling_std_2d


def _cgo_panel(
    price: pd.DataFrame, turnover: pd.DataFrame, *, window: int = 120
) -> pd.DataFrame:
    """Grinblatt-Han Capital Gain Overhang via vectorized sliding_window_view."""

    p = price.to_numpy(dtype=np.float64)
    tr = turnover.reindex_like(price).to_numpy(dtype=np.float64)
    finite_tr = tr[np.isfinite(tr) & (tr > 0)]
    if len(finite_tr) > 0 and float(np.median(finite_tr)) > 0.5:
        tr = tr / 100.0
    tr = np.clip(np.where(np.isfinite(tr) & (tr > 0), tr, 0.01), 0.0005, 0.95)

    n_rows, n_cols = p.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows < window:
        return pd.DataFrame(out, index=price.index, columns=price.columns)

    # Process in bounded time chunks so 9Y Full-A never allocates multi-GB 3D tensors
    n_win = n_rows - window + 1
    chunk = max(1, int(4_000_000 // max(1, n_cols * window)))
    for c0 in range(0, n_win, chunk):
        c1 = min(c0 + chunk, n_win)
        wp = sliding_window_view(p[c0 : c1 + window - 1], window, axis=0)
        wt = sliding_window_view(tr[c0 : c1 + window - 1], window, axis=0)
        one_m = 1.0 - wt
        rev_cum = np.cumprod(one_m[:, :, ::-1], axis=2)
        surv_rev = np.concatenate(
            [np.ones((rev_cum.shape[0], rev_cum.shape[1], 1), dtype=np.float64), rev_cum[:, :, :-1]],
            axis=2,
        )
        weights = wt * surv_rev[:, :, ::-1]
        valid = np.isfinite(wp) & (wp > 0)
        weights = np.where(valid, weights, 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            w_sum = np.sum(weights, axis=2)
            ref_price = np.sum(weights * np.where(valid, wp, 0.0), axis=2) / w_sum
            cur_p = p[c0 + window - 1 : c1 + window - 1]
            out[c0 + window - 1 : c1 + window - 1] = np.where(
                (cur_p > 0) & (ref_price > 0) & (w_sum > 1e-8),
                (cur_p - ref_price) / cur_p,
                np.nan,
            )

    return pd.DataFrame(out, index=price.index, columns=price.columns)


def _cgo_twap(
    close: pd.DataFrame, amount: pd.DataFrame, volume: pd.DataFrame, turnover: pd.DataFrame
) -> pd.DataFrame:
    amt = amount.reindex_like(close).to_numpy(dtype=np.float64)
    vol = volume.reindex_like(close).to_numpy(dtype=np.float64)
    c = close.to_numpy(dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        vwap = np.where((vol > 0) & (amt > 0), amt / vol, c)
    vwap_df = pd.DataFrame(vwap, index=close.index, columns=close.columns)
    return _cgo_panel(vwap_df, turnover, window=120)


def _chip_metric(
    close: pd.DataFrame,
    high: pd.DataFrame,
    low: pd.DataFrame,
    turnover: pd.DataFrame,
    *,
    key: str,
) -> pd.DataFrame:
    return compute_chip_panels(close, high, low, turnover)[key]


def _chip_vwap_gap(
    close: pd.DataFrame, amount: pd.DataFrame, volume: pd.DataFrame, *, window: int
) -> pd.DataFrame:
    c = close.to_numpy(dtype=np.float64)
    amt = amount.reindex_like(close).to_numpy(dtype=np.float64)
    vol = volume.reindex_like(close).to_numpy(dtype=np.float64)
    ma_amt = rolling_mean_2d(amt, window, min_periods=max(5, window // 2))
    ma_vol = rolling_mean_2d(vol, window, min_periods=max(5, window // 2))
    with np.errstate(invalid="ignore", divide="ignore"):
        vwap = np.where(ma_vol > 0, ma_amt / ma_vol, np.nan)
        gap = np.where(vwap > 0, (c - vwap) / vwap, np.nan)
    return pd.DataFrame(gap, index=close.index, columns=close.columns)


def _chip_turnover_z(turnover: pd.DataFrame) -> pd.DataFrame:
    arr = turnover.to_numpy(dtype=np.float64)
    mu = rolling_mean_2d(arr, 60, min_periods=20)
    sd = rolling_std_2d(arr, 60, min_periods=20)
    with np.errstate(invalid="ignore", divide="ignore"):
        z = np.where(sd > 1e-12, (arr - mu) / sd, np.nan)
    return pd.DataFrame(z, index=turnover.index, columns=turnover.columns)


def _chip_cost_depth(close: pd.DataFrame, high: pd.DataFrame, low: pd.DataFrame) -> pd.DataFrame:
    h = high.reindex_like(close).to_numpy(dtype=np.float64)
    low_value = low.reindex_like(close).to_numpy(dtype=np.float64)
    c = close.to_numpy(dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        hl = np.where(c > 0, (h - low_value) / c, np.nan)
    val = rolling_mean_2d(hl, 20, min_periods=10)
    return pd.DataFrame(val, index=close.index, columns=close.columns)


_BEHAVIORAL_FACTORS: tuple[FactorSpec, ...] = (
    FactorSpec(
        name="cgo_capital_gain_overhang",
        compute=lambda close, turnover: _cgo_panel(close, turnover, window=120),
        inputs={"close": "daily.close", "turnover": "daily.turnover_rate"},
        lookback=120,
        category="behavioral",
        aliases=("cgo", "资本利得突出量", "处置效应", "cgo_real", "cgo_panel", "真实CGO"),
        description="Grinblatt-Han 120-day Capital Gain Overhang (vectorized)",
    ),
    FactorSpec(
        name="cgo_120",
        compute=lambda close, turnover: _cgo_panel(close, turnover, window=120),
        inputs={"close": "daily.close", "turnover": "daily.turnover_rate"},
        lookback=120,
        category="behavioral",
        aliases=("CGO_120", "cgo_refprice_120", "处置效应120日"),
        description="120-day Capital Gain Overhang (vectorized)",
    ),
    FactorSpec(
        name="cgo_250",
        compute=lambda close, turnover: _cgo_panel(close, turnover, window=250),
        inputs={"close": "daily.close", "turnover": "daily.turnover_rate"},
        lookback=250,
        category="behavioral",
        aliases=("CGO_250", "cgo_refprice_250", "处置效应250日"),
        description="250-day Capital Gain Overhang (vectorized)",
    ),
    FactorSpec(
        name="cgo_twap",
        compute=_cgo_twap,
        inputs={
            "close": "daily.close",
            "amount": "daily.amount",
            "volume": "daily.volume",
            "turnover": "daily.turnover_rate",
        },
        lookback=120,
        category="behavioral",
        aliases=("CGO_TWAP", "cgo_refprice_twap", "处置效应TWAP"),
        description="120-day VWAP-based Capital Gain Overhang",
    ),
    FactorSpec(
        name="chip_asr",
        compute=lambda close, high, low, turnover: _chip_metric(close, high, low, turnover, key="chip_asr"),
        inputs={
            "close": "daily.close",
            "high": "daily.high",
            "low": "daily.low",
            "turnover": "daily.turnover_rate",
        },
        lookback=60,
        category="chip",
        aliases=("ASR",),
        description="Active Chip Ratio within +-10% of current price (shared triangular PDF)",
    ),
    FactorSpec(
        name="chip_cyqk_c",
        compute=lambda close, high, low, turnover: _chip_metric(close, high, low, turnover, key="chip_cyqk_c"),
        inputs={
            "close": "daily.close",
            "high": "daily.high",
            "low": "daily.low",
            "turnover": "daily.turnover_rate",
        },
        lookback=60,
        category="chip",
        aliases=("CYQK_C",),
        description="Profitable Chip Ratio below current close (shared triangular PDF)",
    ),
    FactorSpec(
        name="chip_ckdw",
        compute=lambda close, high, low, turnover: _chip_metric(close, high, low, turnover, key="chip_ckdw"),
        inputs={
            "close": "daily.close",
            "high": "daily.high",
            "low": "daily.low",
            "turnover": "daily.turnover_rate",
        },
        lookback=60,
        category="chip",
        aliases=("CKDW",),
        description="Chip cost deviation (close - avg_cost) / avg_cost (shared triangular PDF)",
    ),
    FactorSpec(
        name="chip_prp",
        compute=lambda close, high, low, turnover: _chip_metric(close, high, low, turnover, key="chip_prp"),
        inputs={
            "close": "daily.close",
            "high": "daily.high",
            "low": "daily.low",
            "turnover": "daily.turnover_rate",
        },
        lookback=60,
        category="chip",
        aliases=("PRP",),
        description="Chip concentration (Q90 - Q10) / avg_cost (shared triangular PDF)",
    ),
    FactorSpec(
        name="chip_vwap_gap_20d",
        compute=lambda close, amount, volume: _chip_vwap_gap(close, amount, volume, window=20),
        inputs={"close": "daily.close", "amount": "daily.amount", "volume": "daily.volume"},
        lookback=20,
        category="chip",
        aliases=("CHIP_VWAP_GAP_20D",),
        description="20-day close vs VWAP cost gap",
    ),
    FactorSpec(
        name="chip_vwap_gap_60d",
        compute=lambda close, amount, volume: _chip_vwap_gap(close, amount, volume, window=60),
        inputs={"close": "daily.close", "amount": "daily.amount", "volume": "daily.volume"},
        lookback=60,
        category="chip",
        aliases=("CHIP_VWAP_GAP_60D",),
        description="60-day close vs VWAP cost gap",
    ),
    FactorSpec(
        name="chip_turnover_z",
        compute=_chip_turnover_z,
        inputs={"turnover": "daily.turnover_rate"},
        lookback=60,
        category="chip",
        aliases=("CHIP_TURNOVER_Z",),
        description="60-day rolling z-score of daily turnover rate",
    ),
    FactorSpec(
        name="chip_cost_depth",
        compute=_chip_cost_depth,
        inputs={"close": "daily.close", "high": "daily.high", "low": "daily.low"},
        lookback=20,
        category="chip",
        aliases=("CHIP_COST_DEPTH",),
        description="20-day average intraday cost depth (high - low) / close",
    ),
)

__all__ = ["_BEHAVIORAL_FACTORS"]
