"""CI guardrails for the canonical factor layer.

Beyond the original FactorBase/compute_batch/rolling checks, this enforces the
package's dependency direction (see README.md's module map):

    api -> execution -> model
    catalog (default/compiler) -> factors, migration.pending, model
    factors/* -> model, authoring (never manifest/legacy_inventory/catalog/migration)
    authoring/* -> model only
    execution/* -> model only (never migration)
    model.py -> nothing in this package
    manifest.json is read only by legacy_inventory.py
    FactorCatalog._by_name/._aliases are touched only inside model.py
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1] / "src" / "factor_compute"


def _module_path(path: Path) -> str:
    rel = path.relative_to(ROOT).with_suffix("")
    return ".".join(rel.parts)


def _imported_modules(tree: ast.Module, *, package: str) -> set[str]:
    """Resolve every import in this file to a dotted factor_compute-relative name."""

    resolved: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.level == 0:
                if node.module and node.module.startswith("factor_compute"):
                    resolved.add(
                        node.module.removeprefix("factor_compute.").removeprefix(
                            "factor_compute"
                        )
                    )
                continue
            # Relative import: resolve against this module's own package.
            parts = package.split(".") if package else []
            up = node.level - 1
            base = parts[: len(parts) - up] if up else parts
            if node.module:
                base = base + node.module.split(".")
            resolved.add(".".join(base))
    return resolved


def main() -> int:
    violations: list[str] = []
    for path in sorted(ROOT.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        tree = ast.parse(text, filename=str(path))
        module_name = _module_path(path)
        package = module_name.rsplit(".", 1)[0] if "." in module_name else ""
        imported = _imported_modules(tree, package=package)

        if path.name not in {
            "adapters.py"
        }:  # migration/adapters.py: the one sanctioned shim
            for node in ast.walk(tree):
                if isinstance(node, ast.Name) and node.id in {
                    "FactorBase",
                    "VectorizedFactorBase",
                }:
                    violations.append(f"{path}: FactorBase reference")
                if (
                    isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and node.name == "compute_batch"
                ):
                    violations.append(
                        f"{path}:{node.lineno}: compute_batch is forbidden"
                    )
                if isinstance(node, ast.Attribute) and node.attr in {"rolling", "ewm"}:
                    violations.append(
                        f"{path}:{node.lineno}: local rolling algorithm; use quant-core"
                    )

        # model.py imports nothing from this package.
        if module_name == "model" and imported:
            violations.append(
                f"{path}: model.py must not import from factor_compute ({sorted(imported)})"
            )

        # execution/* never imports migration.
        if module_name.startswith("execution.") and any(
            m.startswith("migration") for m in imported
        ):
            violations.append(
                f"{path}: execution/ must not import migration ({sorted(imported)})"
            )

        # factors/* stays manifest-unaware.
        if module_name.startswith("factors."):
            forbidden = {
                m
                for m in imported
                if m in {"manifest", "legacy_inventory", "catalog", "catalog_compiler"}
                or m.startswith("migration")
            }
            if forbidden:
                violations.append(
                    f"{path}: factor module must not import {sorted(forbidden)}"
                )

        # authoring/* only ever needs the core model (plus its own siblings).
        if module_name.startswith("authoring."):
            outside = {
                m
                for m in imported
                if m != "model" and not m.startswith("authoring.")
            }
            if outside:
                violations.append(
                    f"{path}: authoring/ must import only model ({sorted(outside)})"
                )

        # manifest.json is read only through legacy_inventory.py.
        if path.name not in {"legacy_inventory.py"} and "legacy_manifest.json" in text:
            violations.append(
                f"{path}: only legacy_inventory.py may read legacy_manifest.json"
            )

        # FactorCatalog._by_name/._aliases are private to model.py.
        if path.name != "model.py":
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute) and node.attr in {
                    "_by_name",
                    "_aliases",
                }:
                    violations.append(
                        f"{path}:{node.lineno}: private FactorCatalog field accessed outside model.py"
                    )

    if violations:
        print("\n".join(violations), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
