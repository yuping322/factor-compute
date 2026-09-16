"""Freeze the current catalog's external contract before the module reshuffle.

This is the safety net for the catalog/execution/factors package split: canonical
names, alias resolution, status/category/lookback/inputs, ``list()`` order, and
the migration report must all come out byte-identical on the far side. If this
test goes red during the refactor, the diff against
``tests/data/catalog_snapshot.json`` says exactly what moved.

Regenerate deliberately (never to silence a failure without reading the diff)
with ``python tools/dump_catalog_snapshot.py``.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

_ROOT = Path(__file__).parents[1]
_SNAPSHOT_PATH = _ROOT / "tests" / "data" / "catalog_snapshot.json"


def _load_dumper():
    spec = importlib.util.spec_from_file_location(
        "dump_catalog_snapshot", _ROOT / "tools" / "dump_catalog_snapshot.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_catalog_matches_frozen_snapshot() -> None:
    dumper = _load_dumper()
    current = dumper.build_snapshot()
    frozen = json.loads(_SNAPSHOT_PATH.read_text(encoding="utf-8"))
    assert current == frozen
