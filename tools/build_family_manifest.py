"""Inventory parameterized legacy classes for the family migration batch."""

from __future__ import annotations

import argparse
import ast
import json
import re
from pathlib import Path

_PARAMETER_NAMES = {"window", "period", "lookback", "n", "span", "days"}


def _literal(node: ast.AST):
    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError):
        return None


def _registered_name(node: ast.ClassDef) -> tuple[str | None, tuple[str, ...]]:
    for decorator in node.decorator_list:
        if not isinstance(decorator, ast.Call) or not isinstance(decorator.func, ast.Attribute):
            continue
        if not isinstance(decorator.func.value, ast.Name) or decorator.func.value.id != "FactorRegistry":
            continue
        name = _literal(decorator.args[0]) if decorator.args else None
        aliases: list[str] = []
        for keyword in decorator.keywords:
            if keyword.arg == "aliases":
                value = _literal(keyword.value)
                if isinstance(value, (list, tuple)):
                    aliases = [item for item in value if isinstance(item, str)]
        return name if isinstance(name, str) else None, tuple(aliases)
    return None, ()


def build(source: Path) -> dict[str, object]:
    root = source / "analysis_v2" / "factors"
    records: list[dict[str, object]] = []
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            registered, aliases = _registered_name(node)
            class_text = ast.unparse(node)
            has_parameter = bool(
                re.search(r"(?:_|)(?:\d+)$", node.name)
                or any(
                    isinstance(item, ast.Assign)
                    and any(
                        isinstance(target, ast.Name) and target.id in _PARAMETER_NAMES
                        for target in item.targets
                    )
                    for item in node.body
                )
                or any(token in class_text for token in ("self.window", "self.period", "self.lookback"))
            )
            if not has_parameter:
                continue
            records.append(
                {
                    "class_name": node.name,
                    "canonical_name": registered,
                    "aliases": list(aliases),
                    "source_file": path.relative_to(source).as_posix(),
                    "source_line": node.lineno,
                    "status": "pending",
                }
            )
    return {
        "schema_version": 1,
        "source": "analysis_v2/analysis_v2/factors",
        "records": records,
        "summary": {"parameterized_classes": len(records)},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    payload = build(args.source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload["summary"], ensure_ascii=False))


if __name__ == "__main__":
    main()
