"""Generate the frozen numeric snapshot used by test_numeric_snapshot.py.

Every active, non-provider ``FactorSpec`` is computed on the same fixed
synthetic panels ``tests/test_smoke.py`` already uses for its finite-output
check, and a content fingerprint of the result is stored. A changed formula
(not a code move) changes the fingerprint; ``tests/test_numeric_snapshot.py``
then fails and names the spec, so a differential re-run against the old code
can find exactly what moved.

Run after a change that is expected to alter factor output -- review why
before committing the regenerated file.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(_ROOT / "tests"))

from test_smoke import (
    _KNOWN_DEGENERATE,
    _PERIODS,
    _PanelRegistry,
    _pure_specs,
    _synthetic_panels,
)

_OUT = _ROOT / "tests" / "data" / "factor_values_snapshot.json"

# Non-finite (NaN/inf) cells collapse to this sentinel before hashing: NaN != NaN
# so raw bytes would never round-trip, and this snapshot only needs to detect
# "the finite values changed" or "which cells are finite changed", not
# distinguish NaN from +-inf.
_NON_FINITE_SENTINEL = np.float64(1e18)


def _fingerprint(result: pd.Series | pd.DataFrame) -> dict:
    frame = result.to_frame() if isinstance(result, pd.Series) else result
    values = frame.to_numpy(dtype=float, na_value=np.nan)
    rounded = np.round(values, 9)
    canon = np.where(np.isfinite(rounded), rounded, _NON_FINITE_SENTINEL)
    digest = hashlib.sha256(canon.tobytes()).hexdigest()
    return {
        "columns": [str(c) for c in frame.columns],
        "shape": list(frame.shape),
        "sha256": digest,
    }


def build_snapshot() -> dict:
    index = pd.date_range("2015-01-05", periods=_PERIODS, freq="B")
    panels = _PanelRegistry(_synthetic_panels(), index)
    snapshot: dict[str, dict] = {}
    for spec in _pure_specs():
        if spec.name in _KNOWN_DEGENERATE:
            continue
        inputs = {arg: panels.get(ref) for arg, ref in spec.inputs.items()}
        result = spec.compute(**inputs)
        snapshot[spec.name] = _fingerprint(result)
    return snapshot


def main() -> None:
    snapshot = build_snapshot()
    _OUT.write_text(json.dumps(snapshot, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {_OUT} ({len(snapshot)} specs)")


if __name__ == "__main__":
    main()
