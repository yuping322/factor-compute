"""Shared fixtures for the contract test suite."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def panel() -> pd.DataFrame:
    """A small, deterministic date x symbol close-price panel."""

    dates = pd.date_range("2024-01-01", periods=40, freq="D")
    return pd.DataFrame(
        {
            "AAA": np.linspace(10.0, 20.0, len(dates)),
            "BBB": np.linspace(20.0, 10.0, len(dates)),
        },
        index=dates,
    )
