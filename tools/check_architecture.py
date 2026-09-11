"""CI guardrails for the canonical factor layer."""

from __future__ import annotations

import ast
import sys
from pathlib import Path


def main() -> int:
    root = Path(__file__).parents[1] / "src" / "factor_compute"
    violations: list[str] = []
    for path in sorted(root.rglob("*.py")):
        if path.name in {"legacy.py"}:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id in {"FactorBase", "VectorizedFactorBase"}:
                violations.append(f"{path}: FactorBase reference")
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "compute_batch":
                violations.append(f"{path}:{node.lineno}: compute_batch is forbidden")
            if isinstance(node, ast.Attribute) and node.attr in {"rolling", "ewm"}:
                violations.append(f"{path}:{node.lineno}: local rolling algorithm; use quant-core")
    if violations:
        print("\n".join(violations), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
