"""Generate the frozen catalog structure snapshot used by test_catalog_snapshot.py.

Run after any change that is expected to affect canonical names, aliases,
status, category, lookback, inputs, list() order, or the migration report --
review the diff before committing the regenerated file.
"""

from __future__ import annotations

import json
from pathlib import Path

from factor_compute.catalog import CATALOG
from factor_compute.migration.report import migration_report, provider_breakdown

_OUT = Path(__file__).parents[1] / "tests" / "data" / "catalog_snapshot.json"


def build_snapshot() -> dict:
    ordered = CATALOG.list(status=None)
    specs = {
        spec.name: {
            "category": spec.category,
            "status": spec.status,
            "lookback": spec.lookback,
            "inputs": dict(sorted(spec.inputs.items())),
            "aliases": sorted(spec.aliases),
        }
        for spec in CATALOG.values()
    }
    # The resolved alias -> canonical table, read directly off the frozen
    # catalog: this is the ground truth the compiler must reproduce exactly,
    # including the post-hoc legacy_alias_targets overwrite in catalog.py
    # that a spec's own `.aliases` tuple does not capture.
    lookup = dict(sorted(CATALOG._aliases.items()))
    return {
        "list_order": ordered,
        "specs": specs,
        "lookup": lookup,
        "migration_report": migration_report(),
        "provider_breakdown": provider_breakdown(),
    }


def main() -> None:
    snapshot = build_snapshot()
    _OUT.write_text(
        json.dumps(snapshot, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"wrote {_OUT} ({len(snapshot['specs'])} specs, {len(snapshot['lookup'])} lookup keys)"
    )


if __name__ == "__main__":
    main()
