"""Factor family: market_breadth (ADR, A/D Line, TRIN, McClellan Oscillator/Summation)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..model import FactorSpec
from ._panel_ops import causal_ema_1d
from ._shared import _simple_returns


def _broadcast_series(series: np.ndarray, template: pd.DataFrame) -> pd.DataFrame:
    arr = np.broadcast_to(np.asarray(series, dtype=np.float64)[:, None], template.shape)
    return pd.DataFrame(arr.copy(), index=template.index, columns=template.columns)


def _breadth_counts(close: pd.DataFrame, volume: pd.DataFrame | None = None):
    ret = _simple_returns(close).to_numpy(dtype=np.float64)
    adv = np.sum(ret > 0.0, axis=1).astype(np.float64)
    dec = np.sum(ret < 0.0, axis=1).astype(np.float64)
    net = adv - dec
    # First row has no return
    if len(net) > 0:
        adv[0] = np.nan
        dec[0] = np.nan
        net[0] = np.nan
    if volume is None:
        return adv, dec, net, None, None
    vol = volume.reindex_like(close).to_numpy(dtype=np.float64)
    adv_vol = np.nansum(np.where(ret > 0.0, vol, 0.0), axis=1)
    dec_vol = np.nansum(np.where(ret < 0.0, vol, 0.0), axis=1)
    if len(adv_vol) > 0:
        adv_vol[0] = np.nan
        dec_vol[0] = np.nan
    return adv, dec, net, adv_vol, dec_vol


def _adv_decl_ratio(close: pd.DataFrame) -> pd.DataFrame:
    adv, dec, _, _, _ = _breadth_counts(close)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.where(dec > 0.0, adv / dec, np.nan)
    return _broadcast_series(ratio, close)


def _adv_decl_line(close: pd.DataFrame) -> pd.DataFrame:
    _, _, net, _, _ = _breadth_counts(close)
    out = np.nancumsum(np.where(np.isfinite(net), net, 0.0))
    if len(out) > 0:
        out[0] = np.nan
    return _broadcast_series(out, close)


def _trin(close: pd.DataFrame, volume: pd.DataFrame) -> pd.DataFrame:
    adv, dec, _, adv_vol, dec_vol = _breadth_counts(close, volume)
    with np.errstate(invalid="ignore", divide="ignore"):
        ad_ratio = np.where(dec > 0.0, adv / dec, np.nan)
        vol_ratio = np.where((dec_vol > 0.0) & (adv_vol > 0.0), adv_vol / dec_vol, np.nan)
        val = np.where(vol_ratio > 0.0, ad_ratio / vol_ratio, np.nan)
    return _broadcast_series(val, close)


def _mcclellan_osc(close: pd.DataFrame) -> pd.DataFrame:
    _, _, net, _, _ = _breadth_counts(close)
    osc = causal_ema_1d(net, 19) - causal_ema_1d(net, 39)
    return _broadcast_series(osc, close)


def _mcclellan_summ(close: pd.DataFrame) -> pd.DataFrame:
    _, _, net, _, _ = _breadth_counts(close)
    osc = causal_ema_1d(net, 19) - causal_ema_1d(net, 39)
    summ = np.nancumsum(np.where(np.isfinite(osc), osc, 0.0))
    summ = np.where(np.isfinite(osc), summ, np.nan)
    return _broadcast_series(summ, close)


_MARKET_BREADTH_FACTORS: tuple[FactorSpec, ...] = (
    FactorSpec(
        name="adv_decl_ratio",
        compute=_adv_decl_ratio,
        inputs={"close": "daily.close"},
        lookback=2,
        category="market_breadth",
        aliases=("ADV_DECL_RATIO", "ADR"),
        description="Market advance/decline count ratio (broadcast panel)",
    ),
    FactorSpec(
        name="adv_decl_line",
        compute=_adv_decl_line,
        inputs={"close": "daily.close"},
        lookback=2,
        category="market_breadth",
        aliases=("ADV_DECL_LINE", "AD_LINE"),
        description="Cumulative market advance-minus-decline line (broadcast panel)",
    ),
    FactorSpec(
        name="trin",
        compute=_trin,
        inputs={"close": "daily.close", "volume": "daily.volume"},
        lookback=2,
        category="market_breadth",
        aliases=("TRIN", "ARMS_INDEX"),
        description="Arms Index / TRIN breadth ratio (broadcast panel)",
    ),
    FactorSpec(
        name="mcclellan_osc",
        compute=_mcclellan_osc,
        inputs={"close": "daily.close"},
        lookback=40,
        category="market_breadth",
        aliases=("MCCLELLAN_OSC", "MCCLELLAN_OSCILLATOR"),
        description="McClellan Oscillator: EMA19(net advances) - EMA39(net advances)",
    ),
    FactorSpec(
        name="mcclellan_summ",
        compute=_mcclellan_summ,
        inputs={"close": "daily.close"},
        lookback=40,
        category="market_breadth",
        aliases=("MCCLELLAN_SUMM", "MCCLELLAN_SUMMATION"),
        description="McClellan Summation Index: cumulative McClellan Oscillator",
    ),
)

__all__ = ["_MARKET_BREADTH_FACTORS"]
