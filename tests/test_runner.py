import numpy as np
import pandas as pd
import pytest

from factor_compute import get_factors


def test_get_factors_returns_one_standard_frame():
    index = pd.date_range("2026-01-01", periods=25)
    close = pd.DataFrame(
        {"A": np.arange(1.0, 26.0), "B": np.arange(2.0, 27.0)}, index=index
    )
    result = get_factors(
        ["MA5", "momentum_20"], panels={"daily.close": close}
    )
    assert result.index.names == ["date", "symbol"]
    assert list(result.columns) == ["ma_5", "momentum_20"]
    assert result.loc[(index[-1], "A"), "ma_5"] == 23.0


def test_start_end_and_symbols_are_applied_after_compute():
    index = pd.date_range("2026-01-01", periods=10)
    close = pd.DataFrame({"A": np.arange(1.0, 11.0), "B": np.arange(2.0, 12.0)}, index=index)
    result = get_factors(
        ["ma_5"],
        panels={"daily.close": close},
        start="2026-01-06",
        end="2026-01-08",
        symbols=["B"],
    )
    assert result.index.get_level_values("symbol").unique().tolist() == ["B"]
    assert result.index.get_level_values("date").min() == pd.Timestamp("2026-01-06")
    assert result.index.get_level_values("date").max() == pd.Timestamp("2026-01-08")


def test_wide_output_skips_the_long_reshape_but_matches_it():
    index = pd.date_range("2026-01-01", periods=25)
    close = pd.DataFrame(
        {"A": np.arange(1.0, 26.0), "B": np.arange(2.0, 27.0)}, index=index
    )
    long = get_factors(["MA5", "momentum_20"], panels={"daily.close": close})
    wide = get_factors(["MA5", "momentum_20"], panels={"daily.close": close}, output="wide")

    assert wide.index.name is None
    assert wide.index.equals(close.index)
    assert wide.columns.names == ["factor", "symbol"]
    assert sorted(wide.columns.get_level_values("factor").unique()) == ["ma_5", "momentum_20"]

    restacked = wide.stack(level="symbol", future_stack=True)
    restacked.index.names = ["date", "symbol"]
    restacked = restacked.reindex(columns=["ma_5", "momentum_20"])
    restacked.columns.name = None
    pd.testing.assert_frame_equal(restacked, long)


def test_wide_output_applies_start_end_and_symbols():
    index = pd.date_range("2026-01-01", periods=10)
    close = pd.DataFrame({"A": np.arange(1.0, 11.0), "B": np.arange(2.0, 12.0)}, index=index)
    wide = get_factors(
        ["ma_5"],
        panels={"daily.close": close},
        start="2026-01-06",
        end="2026-01-08",
        symbols=["B"],
        output="wide",
    )
    assert wide.columns.get_level_values("symbol").unique().tolist() == ["B"]
    assert wide.index.min() == pd.Timestamp("2026-01-06")
    assert wide.index.max() == pd.Timestamp("2026-01-08")


def test_output_rejects_unknown_value():
    index = pd.date_range("2026-01-01", periods=10)
    close = pd.DataFrame({"A": np.arange(1.0, 11.0)}, index=index)
    with pytest.raises(ValueError):
        get_factors(["ma_5"], panels={"daily.close": close}, output="bogus")

