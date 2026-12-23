"""Chip structure & institutional game factors (Batch 5: 4 READY_IN_FC specs).

All computations are strictly causal pure-NumPy panel functions (zero .rolling/.ewm).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from factor_compute.factors._panel_ops import (
    cross_sectional_rank_pct,
    rolling_mean_2d,
)
from factor_compute.model import FactorSpec


def _arr(df: pd.DataFrame) -> np.ndarray:
    return df.to_numpy(dtype=np.float64, copy=False)


def _wrap(arr: np.ndarray, ref: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(arr, index=ref.index, columns=ref.columns)


def _shift_2d(a: np.ndarray, n: int) -> np.ndarray:
    out = np.full_like(a, np.nan, dtype=np.float64)
    if n <= 0:
        return a.copy()
    if n < a.shape[0]:
        out[n:] = a[:-n]
    return out


def _rolling_sum_2d(a: np.ndarray, window: int, min_periods: int = 1) -> np.ndarray:
    t, n = a.shape
    out = np.full((t, n), np.nan, dtype=np.float64)
    if t == 0 or window <= 0:
        return out
    finite = np.isfinite(a)
    clean = np.where(finite, a, 0.0)
    cs = np.cumsum(clean, axis=0)
    cnt = np.cumsum(finite.astype(np.int64), axis=0)
    s = cs.copy()
    c = cnt.copy()
    if t > window:
        s[window:] = cs[window:] - cs[:-window]
        c[window:] = cnt[window:] - cnt[:-window]
    valid = c >= min_periods
    out[valid] = s[valid]
    return out


def _chip_lhb_inst_vs_retail_20d(
    inst_net: pd.DataFrame,
    retail_net: pd.DataFrame,
    circ_mcap: pd.DataFrame,
) -> pd.DataFrame:
    """20d T+1 lagged LHB institutional net buy minus retail net buy / circulating mcap."""
    inst = np.nan_to_num(_arr(inst_net), nan=0.0)
    ret = np.nan_to_num(_arr(retail_net), nan=0.0)
    m = _arr(circ_mcap)
    spread_lag = _shift_2d(inst - ret, 1)
    s20 = _rolling_sum_2d(spread_lag, 20, min_periods=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where((m > 1e6) & np.isfinite(m), np.clip(s20 / m, -0.20, 0.20), np.nan)
    return _wrap(out, circ_mcap)


def _chip_inst_crowding_change_60d(
    inst_hold_ratio: pd.DataFrame,
    top10_hhi: pd.DataFrame,
) -> pd.DataFrame:
    """60d institutional holding ratio increase discounted by top-10 HHI crowding."""
    ihr = _arr(inst_hold_ratio)
    hhi = _arr(top10_hhi)
    d_ihr = ihr - _shift_2d(ihr, 60)
    r_chg = cross_sectional_rank_pct(_wrap(d_ihr, inst_hold_ratio)).to_numpy(dtype=np.float64)
    r_hhi = cross_sectional_rank_pct(_wrap(hhi, top10_hhi)).to_numpy(dtype=np.float64)
    # Penalize extreme top-10 concentration (crowded whale holdings)
    out = r_chg * (1.0 - 0.40 * np.nan_to_num(r_hhi, nan=0.5))
    out = np.where(np.isfinite(d_ihr), out, np.nan)
    return _wrap(out, inst_hold_ratio)


def _chip_inst_breadth_concentration_60d(
    inst_count: pd.DataFrame,
    top3_hold_ratio: pd.DataFrame,
) -> pd.DataFrame:
    """Broad institutional adoption (log1p inst_count growth) minus top-3 concentration rise."""
    ic = np.where(np.isfinite(_arr(inst_count)) & (_arr(inst_count) >= 0.0), np.log1p(_arr(inst_count)), np.nan)
    t3 = _arr(top3_hold_ratio)
    d_ic = ic - _shift_2d(ic, 60)
    d_t3 = t3 - _shift_2d(t3, 60)
    r_ic = cross_sectional_rank_pct(_wrap(d_ic, inst_count)).to_numpy(dtype=np.float64)
    r_t3 = cross_sectional_rank_pct(_wrap(d_t3, top3_hold_ratio)).to_numpy(dtype=np.float64)
    out = np.where(np.isfinite(r_ic) & np.isfinite(r_t3), r_ic - 0.50 * r_t3, r_ic)
    return _wrap(out, inst_count)


def _chip_lockup_overhang_ratio_60d(
    close: pd.DataFrame,
    amount: pd.DataFrame,
    volume: pd.DataFrame,
    turnover_rate: pd.DataFrame,
) -> pd.DataFrame:
    """Turnover-weighted 60d chip cost cushion scaled by low-turnover lockup stability."""
    c = _arr(close)
    amt = _arr(amount)
    vol = _arr(volume)
    turn = _arr(turnover_rate)
    with np.errstate(divide="ignore", invalid="ignore"):
        vwap = np.where((vol > 0.0) & np.isfinite(amt) & np.isfinite(vol), amt / vol, c)
        w = np.where(np.isfinite(turn) & (turn > 0.0), np.clip(turn, 1e-4, 1.0), 0.0)
        num = _rolling_sum_2d(vwap * w, 60, min_periods=20)
        den = _rolling_sum_2d(w, 60, min_periods=20)
        chip_cost = np.where(den > 1e-8, num / den, np.nan)
        cushion = np.clip(c / np.maximum(chip_cost, 1e-4) - 1.0, -0.5, 0.5)
        turn_ratio = rolling_mean_2d(turn, 5, min_periods=3) / np.maximum(
            rolling_mean_2d(turn, 60, min_periods=20), 1e-4
        )
        # Positive cushion with quiet recent turnover = locked-in profitable chips
        lockup = np.where(
            np.isfinite(cushion) & np.isfinite(turn_ratio),
            cushion / (1.0 + np.clip(turn_ratio, 0.0, 5.0)),
            np.nan,
        )
    return _wrap(lockup, close)


_CHIP_INST_BATCH5_FACTORS: tuple[FactorSpec, ...] = (
    FactorSpec(
        name="chip_lhb_inst_vs_retail_20d",
        compute=_chip_lhb_inst_vs_retail_20d,
        inputs={
            "inst_net": "lhb.inst_net_amount",
            "retail_net": "lhb.retail_net_amount",
            "circ_mcap": "valuation.circulating_market_cap",
        },
        lookback=21,
        category="behavioral",
        description="ENTRY_OVERLAY/MAIN_POOL: 20d T+1 LHB institutional minus retail net buy / circ_mcap.",
    ),
    FactorSpec(
        name="chip_inst_crowding_change_60d",
        compute=_chip_inst_crowding_change_60d,
        inputs={
            "inst_hold_ratio": "shareholder.inst_hold_ratio",
            "top10_hhi": "shareholder.top10_hhi",
        },
        lookback=60,
        category="behavioral",
        description="MAIN_POOL: 60d institutional holding increase discounted by top-10 HHI crowding.",
    ),
    FactorSpec(
        name="chip_inst_breadth_concentration_60d",
        compute=_chip_inst_breadth_concentration_60d,
        inputs={
            "inst_count": "shareholder.inst_count",
            "top3_hold_ratio": "shareholder.top3_hold_ratio",
        },
        lookback=60,
        category="behavioral",
        description="MAIN_POOL: Broad institutional count growth minus top-3 concentration rise.",
    ),
    FactorSpec(
        name="chip_lockup_overhang_ratio_60d",
        compute=_chip_lockup_overhang_ratio_60d,
        inputs={
            "close": "daily.close",
            "amount": "daily.amount",
            "volume": "daily.volume",
            "turnover_rate": "daily.turnover_rate",
        },
        lookback=60,
        category="behavioral",
        description="MAIN_POOL: 60d turnover-weighted chip profit cushion scaled by low-turnover lockup.",
    ),
)

__all__ = ["_CHIP_INST_BATCH5_FACTORS"]
