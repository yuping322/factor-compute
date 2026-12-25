"""Regression tests for mixed datetime resolutions in qdata PIT alignment."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from factor_compute.qdata_provider import _as_of_panel


@pytest.mark.parametrize("date_unit", ["s", "us", "ms", "ns"])
@pytest.mark.parametrize("eval_unit", ["s", "us", "ns"])
def test_as_of_panel_handles_mixed_datetime_resolutions_without_lookahead(
    date_unit: str,
    eval_unit: str,
) -> None:
    frame = pd.DataFrame(
        {
            "symbol": ["000001.SZ", "000001.SZ"],
            "report_date": pd.to_datetime(["2024-12-31", "2025-03-31"]).astype(
                f"datetime64[{date_unit}]"
            ),
            "pub_date": pd.to_datetime(["2025-01-10", "2025-01-15"]).astype(
                f"datetime64[{date_unit}]"
            ),
            "operating_revenue": [100.0, 200.0],
        }
    )
    eval_dates = pd.DatetimeIndex(
        pd.to_datetime(
            ["2025-01-09", "2025-01-10", "2025-01-14", "2025-01-15", "2025-03-30", "2025-03-31"]
        ).astype(f"datetime64[{eval_unit}]")
    )

    panel = _as_of_panel(
        frame,
        value_field="operating_revenue",
        evaluation_dates=eval_dates,
        instruments=["000001.SZ"],
        date_field="report_date",
        require_published=True,
    )

    vals = panel["000001.SZ"].to_numpy(dtype=np.float64)
    # 2025-01-09: before pub_date 2025-01-10 -> NaN (no look-ahead)
    assert np.isnan(vals[0])
    # 2025-01-10 & 2025-01-14: first report visible
    assert vals[1] == 100.0
    assert vals[2] == 100.0
    # 2025-01-15 & 2025-03-30: second report has report_date 2025-03-31 > pub_date 2025-01-15
    assert vals[3] == 100.0
    assert vals[4] == 100.0
    # 2025-03-31: max(report_date, pub_date) reached -> second report visible
    assert vals[5] == 200.0


def test_as_of_panel_handles_tz_aware_and_mixed_columns() -> None:
    frame = pd.DataFrame(
        {
            "symbol": ["000001.SZ"],
            "report_date": pd.to_datetime(["2025-01-02"]).astype("datetime64[us]"),
            "pub_date": pd.to_datetime(["2025-01-05"], utc=True),
            "metric": [42.0],
        }
    )
    eval_dates = pd.DatetimeIndex(["2025-01-04", "2025-01-05"], tz="UTC")

    panel = _as_of_panel(
        frame,
        value_field="metric",
        evaluation_dates=eval_dates,
        instruments=["000001.SZ"],
        date_field="report_date",
        require_published=True,
    )

    vals = panel["000001.SZ"].to_numpy(dtype=np.float64)
    assert np.isnan(vals[0])
    assert vals[1] == 42.0
