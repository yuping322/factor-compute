"""Generate the frozen numeric snapshot used by test_numeric_snapshot.py.

Every active, non-provider ``FactorSpec`` is computed on the same fixed
synthetic panels ``tools/_synthetic_panels.py`` builds, and a content
fingerprint of the result is stored. A changed formula (not a code move)
changes the fingerprint; ``tests/test_numeric_snapshot.py`` then fails and
names the spec, so a differential re-run against the old code can find
exactly what moved.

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

sys.path.insert(0, str(Path(__file__).parent))
from _synthetic_panels import (
    KNOWN_DEGENERATE,
    PERIODS,
    PanelRegistry,
    pure_specs,
    synthetic_panels,
)

_OUT = Path(__file__).parents[1] / "tests" / "data" / "factor_values_snapshot.json"

# Non-finite (NaN/inf) cells collapse to this sentinel before hashing: NaN != NaN
# so raw bytes would never round-trip, and this snapshot only needs to detect
# "the finite values changed" or "which cells are finite changed", not
# distinguish NaN from +-inf.
_NON_FINITE_SENTINEL = np.float64(1e18)


# Decimal conversion gives one correctly rounded float per exponent. Vector
# np.power implementations can differ by an ULP (e.g. 10**-5 on AVX-512),
# which changes the bytes even when the six significant digits are identical.
_POWERS = np.array([float(f"1e{n}") for n in range(-308, 309)])


def _canonicalize_sigfigs(values: np.ndarray, *, sig: int = 6) -> np.ndarray:
    """Canonicalize finite values to ``sig`` significant digits (scale-invariant)."""
    out = np.full(values.shape, _NON_FINITE_SENTINEL, dtype=np.float64)
    finite = np.isfinite(values)
    if not np.any(finite):
        return out
    v_fin = values[finite]
    canon = np.zeros_like(v_fin, dtype=np.float64)
    nonzero = np.abs(v_fin) >= 1e-12
    if np.any(nonzero):
        v_nz = v_fin[nonzero]
        exp = np.floor(np.log10(np.abs(v_nz)))
        scale = _POWERS[308 + (sig - 1) - exp.astype(int)]
        rounded = np.round(v_nz * scale) / scale
        canon[nonzero] = np.where(rounded == 0.0, 0.0, rounded)
    out[finite] = np.where(canon == 0.0, 0.0, canon)
    return out


def _fingerprint(result: pd.Series | pd.DataFrame) -> dict:
    frame = result.to_frame() if isinstance(result, pd.Series) else result
    values = frame.to_numpy(dtype=float, na_value=np.nan)
    canon = _canonicalize_sigfigs(values, sig=6)
    digest = hashlib.sha256(canon.tobytes()).hexdigest()
    return {
        "columns": [str(c) for c in frame.columns],
        "shape": list(frame.shape),
        "sha256": digest,
    }


def build_snapshot() -> dict:
    index = pd.date_range("2015-01-05", periods=PERIODS, freq="B")
    panels = PanelRegistry(synthetic_panels(), index)
    snapshot: dict[str, dict] = {}
    for spec in pure_specs():
        if spec.name in KNOWN_DEGENERATE:
            continue
        inputs = {arg: panels.get(ref) for arg, ref in spec.inputs.items()}
        result = spec.compute(**inputs)
        snapshot[spec.name] = _fingerprint(result)
    return snapshot


def main() -> None:
    snapshot = build_snapshot()
    _OUT.write_text(
        json.dumps(snapshot, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"wrote {_OUT} ({len(snapshot)} specs)")


if __name__ == "__main__":
    main()
