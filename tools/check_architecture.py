"""CI guardrails for the canonical factor layer.

Beyond the original FactorBase/compute_batch/rolling checks, this enforces the
package's dependency direction (see README.md's module map):

    api -> execution -> catalog -> model
    catalog/default.py, catalog/compiler.py -> factors, migration.pending, model
    factors/* -> model, authoring (never catalog/migration)
    authoring/* -> model only
    execution/* -> model, catalog (never migration)
    model.py -> nothing in this package
    manifest.json (legacy_manifest.json) is read only by catalog/inventory.py
    FactorCatalog._by_name/._aliases are touched only inside catalog/catalog.py
"""

from __future__ import annotations

import ast
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).parents[1] / "src" / "factor_compute"

# Shrink-only allowlist: no new module may import/call sliding_window_view
# instead of reusing quant-core operators. Remove entries as files are migrated.
SLIDING_WINDOW_VIEW_ALLOWLIST: frozenset[str] = frozenset(
    {
        "authoring/expressions.py",
        "factors/_panel_ops.py",
        "factors/ag_legacy_sf_migrated.py",
        "factors/alpha.py",
        "factors/behavioral.py",
        "factors/conditional_regime_v11.py",
        "factors/gs_quant.py",
        "factors/high_attack_right_tail.py",
        "factors/higher_moment.py",
        "factors/intraday_composite_batch3.py",
        "factors/macro_cross_asset_batch3.py",
        "factors/microstructure.py",
        "factors/momentum_defense_batch2c.py",
        "factors/news_ai_llm_batch3.py",
        "factors/pit_fundamental_batch2.py",
        "factors/sector_flow_event_batch3.py",
        "factors/talib_signals_batch3.py",
        }
)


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


def _uses_sliding_window_view(tree: ast.Module) -> bool:
    """Return True if the AST imports or references sliding_window_view."""

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if any(alias.name == "sliding_window_view" for alias in node.names):
                return True
        elif isinstance(node, ast.Import):
            if any("sliding_window_view" in alias.name for alias in node.names):
                return True
        elif (isinstance(node, ast.Attribute) and node.attr == "sliding_window_view") or (
            isinstance(node, ast.Name) and node.id == "sliding_window_view"
        ):
            return True
    return False


def main() -> int:
    violations: list[str] = []
    sliding_window_found: set[str] = set()
    for path in sorted(ROOT.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        tree = ast.parse(text, filename=str(path))
        rel_path = path.relative_to(ROOT).as_posix()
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
                if (
                    module_name.startswith("factors.")
                    and isinstance(node, ast.Attribute)
                    and node.attr == "expanding"
                ):
                    violations.append(
                        f"{path}:{node.lineno}: .expanding() is forbidden in factors/; use quant-core"
                    )

        if _uses_sliding_window_view(tree):
            sliding_window_found.add(rel_path)
            if rel_path not in SLIDING_WINDOW_VIEW_ALLOWLIST:
                violations.append(
                    f"{path}: new sliding_window_view usage is forbidden; use quant-core"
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

        # factors/* stays manifest/catalog-unaware.
        if module_name.startswith("factors."):
            forbidden = {
                m
                for m in imported
                if m == "catalog" or m.startswith(("catalog.", "migration"))
            }
            if forbidden:
                violations.append(
                    f"{path}: factor module must not import {sorted(forbidden)}"
                )

        # authoring/* only ever needs the core model (plus its own siblings).
        if module_name.startswith("authoring."):
            outside = {
                m for m in imported if m != "model" and not m.startswith("authoring.")
            }
            if outside:
                violations.append(
                    f"{path}: authoring/ must import only model ({sorted(outside)})"
                )

        # manifest.json is read only through catalog/inventory.py.
        if module_name != "catalog.inventory" and "legacy_manifest.json" in text:
            violations.append(
                f"{path}: only catalog/inventory.py may read legacy_manifest.json"
            )

        # FactorCatalog._by_name/._aliases are private to catalog/catalog.py.
        if module_name != "catalog.catalog":
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute) and node.attr in {
                    "_by_name",
                    "_aliases",
                }:
                    violations.append(
                        f"{path}:{node.lineno}: private FactorCatalog field accessed outside catalog/catalog.py"
                    )

    stale_allowlist = sorted(SLIDING_WINDOW_VIEW_ALLOWLIST - sliding_window_found)
    for rel_path in stale_allowlist:
        violations.append(
            f"SLIDING_WINDOW_VIEW_ALLOWLIST: remove stale entry '{rel_path}'"
        )

    pyproject_path = Path(__file__).parents[1] / "pyproject.toml"
    if pyproject_path.exists():
        pyproject = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
        deps = pyproject.get("project", {}).get("dependencies", [])
        qc_deps = [d for d in deps if re.match(r"^quant-core\b", str(d).strip())]
        if not qc_deps:
            violations.append("pyproject.toml: missing quant-core dependency pin")
        for dep in qc_deps:
            dep_str = str(dep).strip()
            if "@" in dep_str:
                ref = dep_str.rsplit("@", 1)[-1].strip()
                if re.fullmatch(r"[0-9a-fA-F]{7,40}", ref):
                    violations.append(
                        f"pyproject.toml: quant-core must not be pinned to bare commit SHA '{ref}'"
                    )
                elif not re.fullmatch(r"v\d+\.\d+\.\d+(?:[.-][0-9A-Za-z.]+)?", ref):
                    violations.append(
                        f"pyproject.toml: quant-core git ref '{ref}' must be a release tag (vX.Y.Z)"
                    )

    # Guard 1: forbid .bfill()/.backfill()/fillna(method='bfill'|'backfill') and unguarded np.nanmax/np.nanmin
    for path in sorted((Path(__file__).parents[1] / "src" / "factor_compute").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        in_factors = "factors" in path.parts
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr in {"bfill", "backfill"}:
                    violations.append(f"{path}:{node.lineno}: lookahead .{node.func.attr}() is forbidden")
                elif node.func.attr == "fillna":
                    for kw in node.keywords:
                        if kw.arg == "method" and isinstance(kw.value, ast.Constant) and kw.value.value in {"bfill", "backfill"}:
                            violations.append(f"{path}:{node.lineno}: lookahead fillna(method={kw.value.value!r}) is forbidden")
                elif in_factors and node.func.attr in {"nanmax", "nanmin"}:
                    violations.append(f"{path}:{node.lineno}: use safe_{node.func.attr}() instead of unguarded np.{node.func.attr}()")

    # Guard 2: run_factors.py persistence must use atomic os.replace
    rf_path = Path(__file__).parents[1] / "run_factors.py"
    if rf_path.exists():
        rf_src = rf_path.read_text(encoding="utf-8")
        if (".to_parquet(" in rf_src or ".to_csv(" in rf_src) and "os.replace(" not in rf_src:
            violations.append(f"{rf_path}: persistence writes must be atomic via os.replace()")

    if violations:
        print("\n".join(violations), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
