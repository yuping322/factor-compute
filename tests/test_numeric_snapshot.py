"""Freeze pure-spec numeric output before the factors/ package split.

Companion to test_catalog_snapshot.py: that one guards names/aliases/order,
this one guards the actual formula results. Every active, non-provider spec
is computed on the same fixed synthetic panels as test_smoke.py and content-
fingerprinted; a formula change during the migration (never intended --
"only move code, never touch a formula") flips the fingerprint and this test
names exactly which spec.

Regenerate deliberately with ``python tools/dump_factor_values_snapshot.py``
and read *why* the diff changed before committing it.
"""

from __future__ import annotations

import importlib.util
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import quant_core.indicators as qi

from tools._synthetic_panels import (
    KNOWN_DEGENERATE,
    PERIODS,
    PanelRegistry,
    pure_specs,
    synthetic_panels,
)

_ROOT = Path(__file__).parents[1]
_SNAPSHOT_PATH = _ROOT / "tests" / "data" / "factor_values_snapshot.json"


def _load_dumper():
    spec = importlib.util.spec_from_file_location(
        "dump_factor_values_snapshot",
        _ROOT / "tools" / "dump_factor_values_snapshot.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_DUMPER = _load_dumper()


# v2.0 returns missing for an all-NaN extrema window. Retain every old
# platform fingerprint, and independently replay the only semantic change.
_EXTREMA_MIGRATION = {"alpha101_001", "alpha101_096", "alpha101_098"}


def _reference_extrema(panel, *, window, operation, legacy):
    values = panel.to_numpy(dtype=float)
    result = np.empty_like(values)
    for end in range(1, len(values) + 1):
        block = values[max(0, end - window):end]
        result[end - 1] = operation(block, axis=0)
        if not legacy:
            result[end - 1, np.isnan(block).all(axis=0)] = np.nan
    return pd.DataFrame(result, index=panel.index, columns=panel.columns)


def _reference_result(spec, inputs, *, legacy):
    from functools import partial

    from factor_compute.authoring.expressions import _FUNCTIONS

    with pytest.MonkeyPatch.context() as patch:
        for name, operation in (("ts_argmin", np.argmin), ("ts_argmax", np.argmax)):
            fn = partial(_reference_extrema, operation=operation, legacy=legacy)
            patch.setattr(qi, name, fn)
            # Compiled expression specs cache the operator on import.
            patch.setitem(_FUNCTIONS, name, fn)
        return spec.compute(**inputs)


def _historical_result(spec, inputs):
    if spec.name in _EXTREMA_MIGRATION:
        return _reference_result(spec, inputs, legacy=True)
    return spec.compute(**inputs)


@pytest.fixture(scope="module")
def frozen_snapshot(value_panels) -> dict:
    frozen = json.loads(_SNAPSHOT_PATH.read_text(encoding="utf-8"))
    # Floating-point reduction order in BLAS decay_linear and pandas rolling
    # statistics can break exact rank ties differently. Keep each backend's
    # entire known set together. Never mix individual hashes or use a tolerance.
    # References: 08d5b30 (original and Apple Silicon), Linux run of d9eec70
    # (same alpha.py, production.py, quant-core v1.0.2 and synthetic panels).
    profiles = json.loads(
        (_ROOT / "tests/data/rank_fingerprints.json").read_text(encoding="utf-8")
    )
    key = f"{platform.system().lower()}-{platform.machine().lower()}"
    if key in profiles:
        profile = profiles[key]
        observed = {}
        for spec in _snapshotted_specs():
            if spec.name in profile:
                inputs = {arg: value_panels.get(ref) for arg, ref in spec.inputs.items()}
                observed[spec.name] = _DUMPER._fingerprint(_historical_result(spec, inputs))["sha256"]
        if observed == profile:
            for name, digest in profile.items():
                frozen[name]["sha256"] = digest
    return frozen


@pytest.fixture(scope="module")
def value_panels() -> PanelRegistry:
    index = pd.date_range("2015-01-05", periods=PERIODS, freq="B")
    return PanelRegistry(synthetic_panels(), index)


def _snapshotted_specs():
    return [spec for spec in pure_specs() if spec.name not in KNOWN_DEGENERATE]


@pytest.mark.parametrize("spec", _snapshotted_specs(), ids=lambda spec: spec.name)
def test_pure_spec_output_matches_frozen_fingerprint(
    spec, value_panels, frozen_snapshot
) -> None:
    inputs = {arg: value_panels.get(ref) for arg, ref in spec.inputs.items()}
    result = spec.compute(**inputs)
    if spec.name in _EXTREMA_MIGRATION:
        expected = _reference_result(spec, inputs, legacy=False)
        pd.testing.assert_frame_equal(result, expected, check_exact=True)
        result = _historical_result(spec, inputs)
        assert not result.isna().equals(expected.isna())
    current = _DUMPER._fingerprint(result)
    assert spec.name in frozen_snapshot, (
        f"{spec.name} is missing from the frozen snapshot"
    )
    assert current == frozen_snapshot[spec.name]


def test_canonical_scale_is_independent_of_numpy_power(monkeypatch):
    import numpy as np

    def reject_power(*args, **kwargs):
        raise AssertionError("vector power has platform-dependent rounding")

    monkeypatch.setattr(np, "power", reject_power)
    values = np.array([1.23456789e10, -1.23456789e10, 0.0, 1e-13, np.nan])
    expected = np.array([123457 / 1e-5, -123457 / 1e-5, 0.0, 0.0, 1e18])
    np.testing.assert_array_equal(_DUMPER._canonicalize_sigfigs(values), expected)
