"""Point-in-time validation contract."""

from __future__ import annotations

import pandas as pd
import pytest

from factor_compute import validate_point_in_time
from factor_compute.execution.validation import validate_panel


def test_validate_point_in_time_rejects_future_data(panel: pd.DataFrame) -> None:
    validate_point_in_time(panel.loc[:"2024-01-10"], as_of="2024-01-10")
    with pytest.raises(ValueError, match="after as_of"):
        validate_point_in_time(panel, as_of="2024-01-10")


def test_validate_panel_rejects_non_monotonic_index(panel: pd.DataFrame) -> None:
    validate_panel("close", panel)
    reversed_panel = panel.iloc[::-1]
    with pytest.raises(ValueError, match="monotonically increasing"):
        validate_panel("close", reversed_panel)
    shuffled = panel.iloc[[0, 2, 1, 3, 4]]
    with pytest.raises(ValueError, match="monotonically increasing"):
        validate_panel("close", shuffled)
