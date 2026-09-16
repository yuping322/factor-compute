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
from pathlib import Path

import pandas as pd
import pytest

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


@pytest.fixture(scope="module")
def frozen_snapshot() -> dict:
    return json.loads(_SNAPSHOT_PATH.read_text(encoding="utf-8"))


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
    current = _DUMPER._fingerprint(result)
    assert spec.name in frozen_snapshot, (
        f"{spec.name} is missing from the frozen snapshot"
    )
    assert current == frozen_snapshot[spec.name]
