"""Full-catalog smoke test: every pure (non-provider) active factor must compute.

This is a regression net for the migration project: any batch that adds a
``FactorSpec`` whose ``compute`` blows up on a well-formed panel, or silently
returns an all-NaN result, is caught here without needing per-factor fixtures.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tools._synthetic_panels import (
    KNOWN_DEGENERATE,
    PERIODS,
    PanelRegistry,
    pure_specs,
    synthetic_panels,
)


@pytest.fixture(scope="module")
def panels() -> PanelRegistry:
    index = pd.date_range("2015-01-05", periods=PERIODS, freq="B")
    return PanelRegistry(synthetic_panels(), index)


@pytest.mark.parametrize("spec", pure_specs(), ids=lambda spec: spec.name)
def test_pure_spec_computes_on_synthetic_panel(spec, panels: PanelRegistry) -> None:
    inputs = {arg: panels.get(ref) for arg, ref in spec.inputs.items()}
    result = spec.compute(**inputs)
    assert isinstance(result, (pd.Series, pd.DataFrame)), (
        f"{spec.name} returned {type(result)!r}"
    )
    if spec.name in KNOWN_DEGENERATE:
        return
    values = (
        result.to_numpy(dtype=float, na_value=np.nan)
        if hasattr(result, "to_numpy")
        else np.asarray(result)
    )
    assert np.isfinite(values).any(), (
        f"{spec.name} produced an all-NaN/inf result on a well-formed panel"
    )
