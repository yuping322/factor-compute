"""Run a legacy-vs-core differential check when analysis_v2 is on PYTHONPATH.

Example:
  PYTHONPATH=/path/to/analysis_v2:/path/to/factor-compute/src \
    python tools/differential_legacy.py

The old package is an oracle for this command only; it is not a dependency of the
new wheel or runtime API.
"""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import pandas as pd
from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.factors.base import FactorRegistry

from factor_compute import FactorCatalog, FactorRunner, get_factors
from factor_compute.migration import LegacyBatchAdapter, PanelDataSource


def main() -> None:
    dates = pd.date_range("2022-01-01", periods=180, freq="D")
    close = pd.DataFrame(
        {
            "AAA": np.linspace(10.0, 32.0, len(dates)),
            "BBB": np.linspace(32.0, 12.0, len(dates)),
        },
        index=dates,
    )
    high = close + 1.0
    low = close - 1.0
    open_ = close - 0.25
    cases = {
        "ma_5": {"daily.close": close},
        "ema_12": {"daily.close": close},
        "rsi_14": {"daily.close": close},
        "momentum_10": {"daily.close": close},
        "vol_5": {"daily.volume": close * 100.0},
        "cci_10": {
            "daily.high": high,
            "daily.low": low,
            "daily.close": close,
        },
        "atr_norm": {
            "daily.high": high,
            "daily.low": low,
            "daily.close": close,
        },
        "parkinson_vol_20": {"daily.high": high, "daily.low": low},
        "garman_klass_vol_20": {
            "daily.open": open_,
            "daily.high": high,
            "daily.low": low,
            "daily.close": close,
        },
        "talib_SMA_5": {"daily.close": close},
        "talib_SMA_10": {"daily.close": close},
        "talib_SMA_20": {"daily.close": close},
        "talib_SMA_60": {"daily.close": close},
        "talib_RSI_6": {"daily.close": close},
        "talib_RSI_14": {"daily.close": close},
        "talib_RSI_21": {"daily.close": close},
        "talib_MOM_10": {"daily.close": close},
        "talib_ROC_12": {"daily.close": close},
        "talib_CCI_20": {"daily.high": high, "daily.low": low, "daily.close": close},
        "talib_WILLR_14": {"daily.high": high, "daily.low": low, "daily.close": close},
        "talib_ATR_14": {"daily.high": high, "daily.low": low, "daily.close": close},
        "talib_ATR_21": {"daily.high": high, "daily.low": low, "daily.close": close},
        "talib_NATR_14": {"daily.high": high, "daily.low": low, "daily.close": close},
        "talib_NATR_21": {"daily.high": high, "daily.low": low, "daily.close": close},
        "talib_OBV": {"daily.close": close, "daily.volume": close * 100.0},
        "talib_MFI_14": {
            "daily.high": high,
            "daily.low": low,
            "daily.close": close,
            "daily.volume": close * 100.0,
        },
        "talib_AD": {
            "daily.high": high,
            "daily.low": low,
            "daily.close": close,
            "daily.volume": close * 100.0,
        },
        "talib_STDDEV_20": {"daily.close": close},
        "talib_VAR_20": {"daily.close": close},
        "talib_MEDPRICE": {"daily.high": high, "daily.low": low},
        "talib_TYPPRICE": {"daily.high": high, "daily.low": low, "daily.close": close},
        "talib_WCLPRICE": {"daily.high": high, "daily.low": low, "daily.close": close},
        "talib_AVGPRICE": {
            "daily.open": open_,
            "daily.high": high,
            "daily.low": low,
            "daily.close": close,
        },
        "talib_TRANGE": {"daily.high": high, "daily.low": low, "daily.close": close},
        "a_ema_5": {"daily.close": close},
        "aroon_down": {"daily.low": low},
        "average_share_turnover_annual": {"daily.turnover_rate": close / 100.0},
        "share_turnover_monthly": {"daily.turnover_rate": close / 100.0},
        "yang_zhang_vol_20": {
            "daily.open": open_,
            "daily.high": high,
            "daily.low": low,
            "daily.close": close,
        },
        "jump_risk_overnight_20": {
            "daily.open": open_,
            "daily.close": close,
        },
        "var_95_20": {"daily.close": close},
        "amt_1m_3m": {"daily.volume": close * 100.0},
        "ln_volume_mean_1m": {"daily.volume": close * 100.0},
        "return_max_1m": {"daily.close": close},
        "turnover_mean_1m": {"daily.turnover_rate": close / 100.0},
        "corr_close_turnover": {
            "daily.close": close,
            "daily.turnover_rate": close / 100.0,
        },
        "gs_ret_std_20": {"daily.close": close},
        "macdc": {"daily.close": close},
        "vwap": {"daily.close": close, "daily.volume": close * 100.0},
        "force_index": {"daily.close": close, "daily.volume": close * 100.0},
        "force_index_ma": {"daily.close": close, "daily.volume": close * 100.0},
        "price_vwma_ratio": {"daily.close": close, "daily.volume": close * 100.0},
        "obv_slope": {"daily.close": close, "daily.volume": close * 100.0},
        "davol_5": {"daily.volume": close * 100.0},
        "davol_10": {"daily.volume": close * 100.0},
        "davol_20": {"daily.volume": close * 100.0},
        "average_turnover_20d": {"daily.turnover_rate": close / 100.0},
        "average_turnover_60d": {"daily.turnover_rate": close / 100.0},
        "average_turnover_120d": {"daily.turnover_rate": close / 100.0},
        "turnover_volatility": {"daily.turnover_rate": close / 100.0},
        "psy": {"daily.close": close},
        "ar": {"daily.high": high, "daily.low": low, "daily.open": open_},
        "br": {"daily.high": high, "daily.low": low, "daily.close": close},
        "a_arbr": {
            "daily.high": high,
            "daily.low": low,
            "daily.open": open_,
            "daily.close": close,
        },
        "vr": {"daily.close": close, "daily.volume": close * 100.0},
        "wvad": {
            "daily.high": high,
            "daily.low": low,
            "daily.open": open_,
            "daily.close": close,
            "daily.volume": close * 100.0,
        },
        "mawvad": {
            "daily.high": high,
            "daily.low": low,
            "daily.open": open_,
            "daily.close": close,
            "daily.volume": close * 100.0,
        },
        "vdiff": {"daily.volume": close * 100.0},
        "vdea": {"daily.volume": close * 100.0},
        "vmacd": {"daily.volume": close * 100.0},
        "aroon_up_25": {"daily.high": high},
        "aroon_down_25": {"daily.low": low},
        "mass": {"daily.high": high, "daily.low": low},
        "bbic": {"daily.close": close},
        "bear_power": {"daily.low": low, "daily.close": close},
        "bull_power": {"daily.high": high, "daily.close": close},
        "price_1m": {"daily.close": close},
        "price_3m": {"daily.close": close},
        "price_1y": {"daily.close": close},
        "single_day_vpt": {"daily.close": close, "daily.volume": close * 100.0},
        "single_day_vpt_6": {"daily.close": close, "daily.volume": close * 100.0},
        "single_day_vpt_12": {"daily.close": close, "daily.volume": close * 100.0},
        "volume_1m": {"daily.close": close, "daily.volume": close * 100.0},
        "trix_5": {"daily.close": close},
        "trix_10": {"daily.close": close},
        "vol_expand_ratio": {"daily.close": close},
        "reverse_1m": {"daily.close": close},
        "alpha101_006": {"daily.open": open_, "daily.volume": close * 100.0},
        "alpha101_009": {"daily.close": close},
        "alpha101_034": {"daily.close": close},
        "alpha101_040": {"daily.open": open_, "daily.close": close},
        "alpha101_041": {"daily.open": open_, "daily.close": close},
        "alpha101_052": {"daily.high": high, "daily.low": low},
        "alpha101_053": {"daily.open": open_, "daily.close": close},
        "alpha101_038": {"daily.open": open_, "daily.close": close},
        "alpha101_039": {"daily.close": close, "daily.volume": close * 100.0},
        "alpha101_050": {"daily.close": close},
        "alpha101_051": {"daily.open": open_, "daily.close": close},
        "alpha101_055": {"daily.close": close},
        "alpha101_058": {"daily.close": close},
        "alpha101_060": {"daily.close": close, "daily.volume": close * 100.0},
        "alpha101_061": {"daily.open": open_, "daily.close": close},
        "alpha101_064": {"daily.close": close},
        "alpha101_063": {"daily.close": close},
    }
    defense_turnover = close / 100.0
    defense_amount = close * 1000.0
    cases.update(
        {
            "defense_vol_abnormality": {"daily.volume": close * 100.0},
            "defense_vol_deviation": {"daily.volume": close * 100.0},
            "defense_amount_abnormality": {"daily.amount": defense_amount},
            "defense_amount_trend": {"daily.amount": defense_amount},
            "defense_turnover_change": {"daily.turnover_rate": defense_turnover},
            "defense_turnover": {"daily.turnover_rate": defense_turnover},
            "defense_turnover_ma5": {"daily.turnover_rate": defense_turnover},
            "defense_turnover_ma20": {"daily.turnover_rate": defense_turnover},
            "defense_turnover_price_corr": {
                "daily.close": close,
                "daily.turnover_rate": defense_turnover,
            },
            "defense_amihud": {
                "daily.close": close,
                "daily.amount": defense_amount,
            },
            "defense_amihud_ma20": {
                "daily.close": close,
                "daily.amount": defense_amount,
            },
            "alpha101_016": {"daily.high": high, "daily.close": close},
            "alpha101_005": {"daily.close": close},
            "alpha101_002": {
                "daily.open": open_,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha101_003": {"daily.open": open_, "daily.volume": close * 100.0},
            "alpha101_004": {"daily.low": low},
            "alpha101_007": {"daily.open": open_, "daily.close": close},
            "alpha101_008": {
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha101_010": {"daily.close": close},
            "alpha101_011": {"daily.close": close, "daily.volume": close * 100.0},
            "alpha101_012": {
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
            },
            "alpha101_017": {"daily.close": close},
            "alpha101_018": {
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
            },
            "alpha101_020": {"daily.open": open_, "daily.close": close},
            "alpha101_022": {"daily.high": high, "daily.close": close},
            "alpha101_023": {"daily.close": close},
            "alpha101_013": {"daily.close": close, "daily.volume": close * 100.0},
            "alpha101_014": {"daily.high": high, "daily.volume": close * 100.0},
            "alpha101_015": {"daily.close": close},
            "alpha101_019": {"daily.close": close},
            "alpha101_033": {"daily.open": open_, "daily.close": close},
            "alpha101_035": {"daily.open": open_, "daily.close": close},
            "alpha101_049": {"daily.volume": close * 100.0},
            "alpha101_030": {"daily.close": close},
            "alpha101_044": {"daily.close": close, "daily.volume": close * 100.0},
            "alpha101_046": {"daily.close": close},
            "alpha101_083": {"daily.high": high, "daily.volume": close * 100.0},
            "alpha191_012": {
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
            },
            "alpha191_007": {
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha191_009": {
                "daily.high": high,
                "daily.low": low,
                "daily.volume": close * 100.0,
            },
            "alpha191_011": {
                "daily.open": open_,
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
            },
            "alpha191_015": {
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha191_016": {
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
            },
            "alpha191_021": {"daily.close": close},
            "alpha191_028": {
                "daily.open": open_,
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha191_030": {"daily.high": high, "daily.volume": close * 100.0},
            "alpha191_031": {"daily.high": high, "daily.volume": close * 100.0},
            "alpha191_037": {
                "daily.open": open_,
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha191_041": {
                "daily.open": open_,
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha191_042": {
                "daily.open": open_,
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha191_002": {
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
            },
            "alpha191_004": {"daily.close": close, "daily.volume": close * 100.0},
            "alpha191_005": {"daily.high": high, "daily.volume": close * 100.0},
            "alpha191_006": {"daily.open": open_, "daily.high": high},
            "alpha191_008": {
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
            },
            "alpha191_010": {"daily.close": close},
            "upper_shadow_ratio": {
                "daily.open": open_,
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
            },
            "lower_shadow_ratio": {
                "daily.open": open_,
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
            },
            "shadow_imbalance": {
                "daily.open": open_,
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
            },
            "buy_pressure_5d": {"daily.close": close, "daily.volume": close * 100.0},
            "buy_pressure_20d": {"daily.close": close, "daily.volume": close * 100.0},
            "apb_indicator": {"daily.close": close, "daily.volume": close * 100.0},
            "alpha191_022": {"daily.close": close},
            "alpha191_033": {"daily.close": close},
            "alpha191_039": {
                "daily.open": open_,
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha191_040": {
                "daily.open": open_,
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha191_045": {"daily.close": close},
            "alpha191_046": {
                "daily.open": open_,
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha191_047": {
                "daily.open": open_,
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha191_048": {
                "daily.open": open_,
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha191_049": {
                "daily.open": open_,
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha191_050": {
                "daily.open": open_,
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha191_051": {
                "daily.open": open_,
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha191_055": {
                "daily.open": open_,
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha191_056": {
                "daily.open": open_,
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha191_057": {
                "daily.open": open_,
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha191_059": {
                "daily.open": open_,
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha191_060": {
                "daily.open": open_,
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha191_062": {"daily.close": close},
            "alpha191_063": {"daily.close": close},
            "alpha191_064": {
                "daily.open": open_,
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha191_065": {
                "daily.open": open_,
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha191_066": {
                "daily.open": open_,
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha191_067": {
                "daily.open": open_,
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
                "daily.volume": close * 100.0,
                "daily.amount": close * close * 100.0,
            },
            "alpha191_068": {
                "daily.open": open_,
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha191_076": {
                "daily.open": open_,
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha191_077": {
                "daily.open": open_,
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha191_084": {
                "daily.open": open_,
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha191_085": {
                "daily.open": open_,
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha191_092": {
                "daily.open": open_,
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha191_094": {
                "daily.open": open_,
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha191_097": {
                "daily.open": open_,
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha191_069": {
                "daily.open": open_,
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha191_078": {
                "daily.open": open_,
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha191_079": {
                "daily.open": open_,
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha191_081": {
                "daily.open": open_,
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha191_086": {
                "daily.open": open_,
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha191_091": {
                "daily.open": open_,
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha191_093": {
                "daily.open": open_,
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha191_099": {
                "daily.open": open_,
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha191_100": {
                "daily.open": open_,
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha191_103": {
                "daily.open": open_,
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha191_115": {
                "daily.open": open_,
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha191_117": {
                "daily.open": open_,
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha191_123": {
                "daily.open": open_,
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha191_126": {
                "daily.open": open_,
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha191_129": {
                "daily.open": open_,
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha191_131": {
                "daily.open": open_,
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha191_136": {
                "daily.open": open_,
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha191_138": {
                "daily.open": open_,
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha191_142": {
                "daily.open": open_,
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha191_147": {
                "daily.open": open_,
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha191_148": {
                "daily.open": open_,
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha191_150": {
                "daily.open": open_,
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha191_152": {
                "daily.open": open_,
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha191_155": {
                "daily.open": open_,
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha191_158": {
                "daily.open": open_,
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha191_164": {
                "daily.open": open_,
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha191_165": {
                "daily.open": open_,
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha191_166": {
                "daily.open": open_,
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha191_173": {
                "daily.open": open_,
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha191_175": {
                "daily.open": open_,
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha191_176": {
                "daily.open": open_,
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha191_184": {
                "daily.open": open_,
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha191_186": {
                "daily.open": open_,
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha191_187": {
                "daily.open": open_,
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha191_188": {
                "daily.open": open_,
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha191_190": {
                "daily.open": open_,
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha191_191": {
                "daily.open": open_,
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha191_013": {"daily.close": close},
            "alpha191_014": {"daily.open": open_, "daily.close": close},
            "alpha191_017": {"daily.close": close},
            "alpha191_018": {"daily.close": close},
            "alpha191_019": {"daily.close": close},
            "alpha191_027": {"daily.close": close, "daily.volume": close * 100.0},
            "alpha191_029": {"daily.close": close},
        }
    )
    for direction in ("up", "down"):
        for window in (3, 5, 10):
            cases[f"defense_streak_{direction}_{window}"] = {"daily.close": close}
    for name in ("volatility_20", "volatility_60", "volatility_120", "volatility_250"):
        cases[name] = {"daily.close": close}
    for name in (
        "sharpe_ratio_20",
        "sharpe_ratio_60",
        "sharpe_ratio_120",
        "variance_20",
        "variance_60",
        "variance_120",
        "skewness_20",
        "skewness_60",
        "skewness_120",
        "kurtosis_20",
        "kurtosis_60",
        "kurtosis_120",
    ):
        cases[name] = {"daily.close": close}
    for number in tuple(range(68, 83)) + tuple(range(84, 102)):
        cases[f"alpha101_{number:03d}"] = {
            "daily.open": open_,
            "daily.close": close,
            "daily.volume": close * 100.0,
        }
    cases.update(
        {
            "alpha101_045": {"daily.open": open_, "daily.close": close},
            "alpha101_047": {"daily.open": open_, "daily.close": close},
            "alpha101_048": {"daily.close": close},
            "alpha101_062": {"daily.close": close, "daily.volume": close * 100.0},
            "alpha101_065": {"daily.close": close},
            "alpha101_066": {"daily.close": close, "daily.volume": close * 100.0},
            "alpha101_067": {
                "daily.open": open_,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha101_054": {"daily.close": close},
            "alpha101_056": {"daily.close": close},
            "alpha101_057": {"daily.close": close},
            "alpha101_059": {
                "daily.open": open_,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha101_024": {
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
            },
            "alpha101_026": {
                "daily.open": open_,
                "daily.volume": close * 100.0,
                "daily.close": close,
            },
            "alpha101_028": {
                "daily.open": open_,
                "daily.volume": close * 100.0,
            },
            "alpha101_031": {"daily.close": close},
            "alpha101_036": {"daily.close": close},
            "alpha101_043": {"daily.open": open_, "daily.close": close},
            "alpha101_025": {"daily.close": close},
            "alpha101_027": {
                "daily.high": high,
                "daily.low": low,
                "daily.volume": close * 100.0,
            },
            "alpha101_029": {
                "daily.open": open_,
                "daily.close": close,
                "daily.volume": close * 100.0,
            },
            "alpha101_032": {"daily.open": open_, "daily.close": close},
            "alpha101_037": {
                "daily.high": high,
                "daily.low": low,
                "daily.close": close,
            },
            "alpha101_042": {"daily.open": open_, "daily.close": close},
        }
    )
    for name, panels in cases.items():
        if name == "amt_1m_3m":
            panels = {key: value.tail(120) for key, value in panels.items()}
        elif name in {"ln_volume_mean_1m", "return_max_1m"}:
            panels = {key: value.tail(60) for key, value in panels.items()}
        elif name == "gs_ret_std_20":
            panels = {key: value.tail(40) for key, value in panels.items()}
        input_panels = {key.rsplit(".", 1)[-1]: value for key, value in panels.items()}
        if "daily.turnover_rate" in panels:
            input_panels["turn"] = panels["daily.turnover_rate"]
        legacy = FactorRegistry.get(name)
        DataSourceContext.set_data_source(PanelDataSource(input_panels))
        legacy_values = {}
        end_date = dates[-1].strftime("%Y-%m-%d")
        for symbol in close.columns:
            legacy_values[symbol] = legacy.compute(
                symbol, end_date=end_date, count=len(dates)
            )
        legacy_panel = pd.DataFrame(legacy_values)
        new_panel = get_factors(name, panels=panels)
        new_wide = new_panel[name].unstack("symbol").reindex_like(legacy_panel)
        if not np.allclose(
            legacy_panel.to_numpy(dtype=float),
            new_wide.to_numpy(dtype=float),
            equal_nan=True,
            rtol=1e-10,
            atol=1e-10,
        ):
            raise AssertionError(f"legacy differential failed for {name}")
        print(f"PASS {name}")

    @contextmanager
    def bind_data_source(data_source):
        old = DataSourceContext.get_data_source()
        DataSourceContext.set_data_source(data_source)
        try:
            yield
        finally:
            DataSourceContext.set_data_source(old)

    adapter_spec = LegacyBatchAdapter(
        FactorRegistry.get("ma_5"),
        name="ma_5",
        inputs={"close": "daily.close"},
        data_source_binder=bind_data_source,
    ).to_spec()
    bound = FactorCatalog((adapter_spec,)).freeze()
    bound_result = FactorRunner(bound).compute(["ma_5"], panels={"daily.close": close})
    assert bound_result["ma_5"].notna().any()
    print("PASS LegacyBatchAdapter")


if __name__ == "__main__":
    main()
