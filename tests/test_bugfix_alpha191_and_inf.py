"""Regression tests for Alpha191 #067/#068 numbering fix and +-inf -> NaN coercion."""

from __future__ import annotations

import numpy as np
import pandas as pd

from factor_compute import CATALOG
from factor_compute.execution.runner import FactorRunner
from factor_compute.execution.validation import coerce_output


def test_alpha191_067_and_068_match_gtja_specs_and_differ_from_070_071() -> None:
    cat = CATALOG
    s67 = cat.get("alpha191_067")
    s68 = cat.get("alpha191_068")
    s70 = cat.get("alpha191_070")
    s71 = cat.get("alpha191_071")

    assert s67.inputs == {"close": "daily.close"}
    assert s67.lookback == 24
    assert s68.inputs == {
        "high": "daily.high",
        "low": "daily.low",
        "volume": "daily.volume",
    }
    assert s68.lookback == 16
    assert s70.inputs == {"amount": "daily.amount"}
    assert s71.inputs == {"close": "daily.close"}

    idx = pd.date_range("2025-01-01", periods=60, freq="B")
    rng = np.random.default_rng(7)
    close = pd.DataFrame(10.0 + np.cumsum(rng.normal(0.05, 0.4, (60, 4)), axis=0), index=idx, columns=["A", "B", "C", "D"])
    high = close + rng.uniform(0.1, 0.5, (60, 4))
    low = close - rng.uniform(0.1, 0.5, (60, 4))
    volume = pd.DataFrame(rng.uniform(1e5, 5e5, (60, 4)), index=idx, columns=["A", "B", "C", "D"])
    amount = close * volume

    runner = FactorRunner(cat)
    wide = runner.compute(
        ["alpha191_067", "alpha191_068", "alpha191_070", "alpha191_071"],
        panels={
            "daily.close": close,
            "daily.high": high,
            "daily.low": low,
            "daily.volume": volume,
            "daily.amount": amount,
        },
        output="wide",
    )

    f67 = wide["alpha191_067"].dropna()
    assert ((f67 >= 0.0) & (f67 <= 100.0)).all().all()
    assert not np.allclose(wide["alpha191_067"].fillna(0), wide["alpha191_070"].fillna(0))
    assert not np.allclose(wide["alpha191_068"].fillna(0), wide["alpha191_071"].fillna(0))


def test_coerce_output_sanitizes_infinities_to_nan() -> None:
    idx = pd.date_range("2025-01-01", periods=5, freq="B")
    raw = pd.DataFrame(
        {"A": [1.0, np.inf, -np.inf, 2.0, np.nan], "B": [0.5, 0.6, 0.7, np.inf, 0.9]},
        index=idx,
    )
    cleaned = coerce_output("dummy_factor", raw, {"close": raw})
    assert not np.isinf(cleaned.to_numpy(dtype=float)).any()
    assert pd.isna(cleaned.loc[idx[1], "A"])
    assert pd.isna(cleaned.loc[idx[2], "A"])
    assert pd.isna(cleaned.loc[idx[3], "B"])
    assert cleaned.loc[idx[0], "A"] == 1.0
