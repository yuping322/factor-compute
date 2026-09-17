"""Factor family: parameterized. Extracted from the former definitions.py."""

from __future__ import annotations

import quant_core.indicators as qi

from ..authoring.families import family_specs

_PARAMETERIZED_FACTORS = (
    *family_specs(
        prefix="roc",
        windows=(10, 60, 120),
        function=qi.roc,
        inputs={"close": "daily.close"},
        category="momentum",
        aliases_by_window={10: ("ROC_10",), 60: ("ROC60",), 120: ("ROC120",)},
    ),
    *family_specs(
        prefix="bias",
        windows=(6, 10, 12, 24, 60),
        function=qi.bias,
        inputs={"close": "daily.close"},
        category="momentum",
        aliases_by_window={
            6: ("BIAS6",),
            10: ("BIAS10",),
            12: ("BIAS12",),
            24: ("BIAS24",),
            60: ("BIAS60",),
        },
    ),
    *family_specs(
        prefix="atr",
        windows=(6,),
        function=qi.atr,
        inputs={"high": "daily.high", "low": "daily.low", "close": "daily.close"},
        category="volatility",
        alias_template="ATR{window}",
    ),
    *family_specs(
        prefix="vol",
        windows=(5, 10, 20, 60, 120, 240),
        function=qi.ma,
        inputs={"series": "daily.volume"},
        category="volume",
        aliases_by_window={
            5: ("VOL5", "vol5"),
            10: ("VOL10", "vol10"),
            20: ("VOL_MA20", "vol_ma20"),
            60: ("VOL_MA60", "vol_ma60"),
            120: ("VOL_MA120", "vol_ma120"),
            240: ("VOL240", "vol240"),
        },
    ),
    *family_specs(
        prefix="vema",
        windows=(5, 10, 12, 26),
        function=qi.ema,
        inputs={"series": "daily.volume"},
        category="volume",
        aliases_by_window={
            5: ("VEMA5", "vema5"),
            10: ("VEMA10", "vema10"),
            12: ("VEMA12", "vema12"),
            26: ("VEMA26", "vema26"),
        },
        parameter="span",
    ),
)
