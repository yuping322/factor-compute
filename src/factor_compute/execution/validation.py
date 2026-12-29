"""Input/output panel invariants and the point-in-time contract.

PIT note (deliberately unchanged by this refactor): ``end`` is the output's
cutoff date, not necessarily the data's as-of time. ``validate_point_in_time``
is available for a provider to call against its own panel before handing it
to a loader, but ``FactorRunner`` does not call it automatically and does not
reject data timestamped after ``end`` -- current callers (see
``tests/test_contract.py``) rely on supplying a full panel and letting the
runner crop it after computing. A real PIT gate (an explicit ``as_of``
distinct from ``end``) is future work, not part of this structural split.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def validate_panel(name: str, panel: pd.DataFrame) -> None:
    """Check an input panel's shape invariants before it reaches a factor function."""

    if not isinstance(panel, pd.DataFrame):
        raise TypeError(f"input {name!r} must be a pandas DataFrame")
    if not panel.index.is_unique or not panel.columns.is_unique:
        raise ValueError(f"input {name!r} must have unique date and symbol axes")
    if not isinstance(panel.index, pd.DatetimeIndex):
        raise TypeError(f"input {name!r} index must be DatetimeIndex")
    if not panel.index.is_monotonic_increasing:
        raise ValueError(f"input {name!r} index must be monotonically increasing")


def coerce_output(
    spec_name: str, value: object, inputs: dict[str, pd.DataFrame]
) -> pd.DataFrame:
    """Validate a factor's return value and normalize a single-symbol Series to a DataFrame."""

    if isinstance(value, pd.Series):
        if not inputs:
            raise TypeError(
                f"factor {spec_name!r} returned a Series without an input panel"
            )
        first = next(iter(inputs.values()))
        if first.shape[1] != 1:
            raise TypeError(
                f"factor {spec_name!r} returned a Series for a multi-symbol panel; "
                "return a date×symbol DataFrame instead"
            )
        value = value.to_frame(name=first.columns[0])
    if not isinstance(value, pd.DataFrame):
        raise TypeError(f"factor {spec_name!r} must return Series or DataFrame")
    validate_panel(spec_name, value)
    if not value.empty:
        num_cols = value.select_dtypes(include=[np.number]).columns
        if len(num_cols) > 0 and np.isinf(value[num_cols].to_numpy(dtype=float, na_value=np.nan)).any():
            value = value.replace([np.inf, -np.inf], np.nan)
    return value


def validate_point_in_time(
    panel: pd.DataFrame, *, as_of: str | pd.Timestamp
) -> pd.DataFrame:
    """Validate a provider result does not contain observations after ``as_of``."""

    cutoff = pd.Timestamp(as_of)
    if pd.isna(cutoff):
        raise ValueError("as_of must be a valid timestamp")
    if not isinstance(panel.index, pd.DatetimeIndex):
        raise TypeError("PIT panels must use a DatetimeIndex")
    if panel.index.tz is not None:
        cutoff = (
            cutoff.tz_localize(panel.index.tz)
            if cutoff.tzinfo is None
            else cutoff.tz_convert(panel.index.tz)
        )
    elif cutoff.tzinfo is not None:
        cutoff = cutoff.tz_localize(None)
    if (panel.index > cutoff).any():
        raise ValueError(f"PIT panel contains data after as_of={cutoff.date()}")
    return panel


__all__ = ["coerce_output", "validate_panel", "validate_point_in_time"]
