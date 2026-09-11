import numpy as np
import pandas as pd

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

