"""Contract for the family/parametric spec-authoring primitives."""

from __future__ import annotations

import quant_core.indicators as qi

from factor_compute import FactorCatalog, parameterized_spec
from factor_compute.authoring import family_specs


def test_parameterized_family_is_data_not_a_class() -> None:
    spec = parameterized_spec(
        name="ma_7",
        function=qi.ma,
        inputs={"series": "daily.close"},
        params={"window": 7},
        lookback=7,
    )
    result = FactorCatalog((spec,))
    assert result.get("ma_7") is spec

    family = family_specs(
        prefix="roc",
        windows=[3, 6],
        function=qi.roc,
        inputs={"close": "daily.close"},
        alias_template="ROC{window}",
    )
    assert [item.name for item in family] == ["roc_3", "roc_6"]


def test_log_and_sqrt_return_nan_on_invalid_domain() -> None:
    import numpy as np
    import pandas as pd

    from factor_compute.authoring.expressions import _log, _sqrt, compile_expression

    df = pd.DataFrame({"a": [-4.0, 0.0, 4.0], "b": [-1.0, 1.0, np.nan]})

    log_df = _log(df)
    assert isinstance(log_df, pd.DataFrame)
    assert log_df.index.equals(df.index) and log_df.columns.equals(df.columns)
    assert np.isnan(log_df.loc[0, "a"])
    assert np.isnan(log_df.loc[1, "a"])
    assert np.isclose(log_df.loc[2, "a"], np.log(4.0))
    assert np.isnan(log_df.loc[0, "b"])
    assert np.isclose(log_df.loc[1, "b"], 0.0)
    assert np.isnan(log_df.loc[2, "b"])

    sqrt_df = _sqrt(df)
    assert isinstance(sqrt_df, pd.DataFrame)
    assert sqrt_df.index.equals(df.index) and sqrt_df.columns.equals(df.columns)
    assert np.isnan(sqrt_df.loc[0, "a"])
    assert sqrt_df.loc[1, "a"] == 0.0
    assert sqrt_df.loc[2, "a"] == 2.0
    assert np.isnan(sqrt_df.loc[0, "b"])
    assert sqrt_df.loc[1, "b"] == 1.0
    assert np.isnan(sqrt_df.loc[2, "b"])

    assert np.isnan(_log(-1.0))
    assert np.isnan(_log(0.0))
    assert np.isclose(_log(np.e), 1.0)
    assert np.isnan(_sqrt(-9.0))
    assert _sqrt(0.0) == 0.0
    assert _sqrt(9.0) == 3.0

    arr = np.array([-2.0, 0.0, 9.0])
    np.testing.assert_allclose(_log(arr), [np.nan, np.nan, np.log(9.0)], equal_nan=True)
    np.testing.assert_allclose(_sqrt(arr), [np.nan, 0.0, 3.0], equal_nan=True)

    log_fn = compile_expression("log(x)")
    sqrt_fn = compile_expression("sqrt(x)")
    assert np.isnan(log_fn(x=df).loc[0, "a"])
    assert np.isnan(sqrt_fn(x=df).loc[0, "a"])


def test_where_aligns_misaligned_dataframes() -> None:
    import numpy as np
    import pandas as pd

    from factor_compute.authoring.expressions import _where

    cond = pd.DataFrame(
        {"A": [True, False], "B": [False, True]},
        index=[1, 2],
    )
    a = pd.DataFrame(
        {"B": [20.0, 200.0], "A": [10.0, 100.0], "C": [99.0, 99.0]},
        index=[2, 1],
    )
    b = pd.DataFrame(
        {"B": [-2.0, -20.0], "A": [-1.0, -10.0]},
        index=[2, 1],
    )
    out = _where(cond, a, b)
    expected = pd.DataFrame(
        {"A": [100.0, -1.0], "B": [-20.0, 20.0]},
        index=[1, 2],
    )
    pd.testing.assert_frame_equal(out, expected)

    b_partial = pd.DataFrame({"A": [-1.0]}, index=[2])
    out_partial = _where(cond, a, b_partial)
    assert out_partial.loc[1, "A"] == 100.0
    assert out_partial.loc[2, "A"] == -1.0
    assert np.isnan(out_partial.loc[1, "B"])
    assert out_partial.loc[2, "B"] == 20.0


def test_highday_and_lowday_break_ties_to_most_recent() -> None:
    import numpy as np
    import pandas as pd

    from factor_compute.authoring.expressions import _highday, _lowday

    idx = pd.date_range("2025-01-01", periods=6, freq="D")
    # High ties at indices 1 & 3 (value 5.0), and indices 1, 3, 4 (value 5.0)
    highs = pd.DataFrame({"s": [1.0, 5.0, 3.0, 5.0, 5.0, 2.0]}, index=idx)
    hd = _highday(highs, 4)
    assert np.isnan(hd.iloc[0, 0])
    assert np.isnan(hd.iloc[1, 0])
    assert np.isnan(hd.iloc[2, 0])
    assert hd.iloc[3, 0] == 0.0  # [1, 5, 3, 5] -> today (idx 3)
    assert hd.iloc[4, 0] == 0.0  # [5, 3, 5, 5] -> today (idx 4)
    assert hd.iloc[5, 0] == 1.0  # [3, 5, 5, 2] -> 1 day ago (idx 4, not idx 3)

    lows = pd.DataFrame({"s": [9.0, 1.0, 4.0, 1.0, 1.0, 6.0]}, index=idx)
    ld = _lowday(lows, 4)
    assert ld.iloc[3, 0] == 0.0  # [9, 1, 4, 1] -> today (idx 3)
    assert ld.iloc[4, 0] == 0.0  # [1, 4, 1, 1] -> today (idx 4)
    assert ld.iloc[5, 0] == 1.0  # [4, 1, 1, 6] -> 1 day ago (idx 4, not idx 3)


def test_provider_specs_have_distinct_compute_names() -> None:
    from factor_compute.provider_specs import provider_specs

    specs = provider_specs()
    assert len(specs) >= 2
    for spec in specs:
        assert spec.compute.__name__ == spec.name
    assert len({spec.compute for spec in specs}) == len(specs)

