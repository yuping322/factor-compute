"""Factor family: expression_factors. Extracted from the former definitions.py."""

from __future__ import annotations

from ..authoring.expressions import expression_spec

_EXPRESSION_FACTORS = (
    expression_spec(
        name="close_over_ma_20",
        expression="close / ma(close, window=20)",
        inputs={"close": "daily.close"},
        lookback=20,
        category="expression",
        aliases=("CLOSE_MA20",),
    ),
    expression_spec(
        name="close_cross_rank",
        expression="rank(close)",
        inputs={"close": "daily.close"},
        category="cross_sectional",
        aliases=("CLOSE_RANK",),
    ),
    expression_spec(
        name="close_cross_zscore",
        expression="zscore(close)",
        inputs={"close": "daily.close"},
        category="cross_sectional",
        aliases=("CLOSE_ZSCORE",),
    ),
    expression_spec(
        name="MAC5",
        expression="ma(close, window=5) / close",
        inputs={"close": "daily.close"},
        lookback=5,
        category="technical",
        aliases=("mac5",),
    ),
    expression_spec(
        name="MAC10",
        expression="ma(close, window=10) / close",
        inputs={"close": "daily.close"},
        lookback=10,
        category="technical",
        aliases=("mac10",),
    ),
    expression_spec(
        name="MAC20",
        expression="ma(close, window=20) / close",
        inputs={"close": "daily.close"},
        lookback=20,
        category="technical",
        aliases=("mac20",),
    ),
    expression_spec(
        name="MAC60",
        expression="ma(close, window=60) / close",
        inputs={"close": "daily.close"},
        lookback=60,
        category="technical",
        aliases=("mac60",),
    ),
    expression_spec(
        name="MAC120",
        expression="ma(close, window=120) / close",
        inputs={"close": "daily.close"},
        lookback=120,
        category="technical",
        aliases=("mac120",),
    ),
)
