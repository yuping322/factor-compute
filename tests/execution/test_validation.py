"""Point-in-time validation contract."""

from __future__ import annotations

import pandas as pd
import pytest

from factor_compute import validate_point_in_time


def test_validate_point_in_time_rejects_future_data(panel: pd.DataFrame) -> None:
    validate_point_in_time(panel.loc[:"2024-01-10"], as_of="2024-01-10")
    with pytest.raises(ValueError, match="after as_of"):
        validate_point_in_time(panel, as_of="2024-01-10")
