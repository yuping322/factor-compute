"""Small, safe expression compiler for expression-factor migration."""

from __future__ import annotations

import ast
import operator
from collections.abc import Mapping
from typing import Any

import numpy as np
import quant_core.factors as qf
import quant_core.indicators as qi

from ..model import FactorSpec, Panel

_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}
_UNARYOPS = {ast.USub: operator.neg, ast.UAdd: operator.pos}
_FUNCTIONS = {
    name: getattr(qi, name)
    for name in qi.__all__
    if callable(getattr(qi, name, None))
}
_FUNCTIONS.update(
    {
        name: getattr(qf, name)
        for name in qf.__all__
        if callable(getattr(qf, name, None))
    }
)
_FUNCTIONS.update({"abs": np.abs, "log": np.log, "sqrt": np.sqrt})
_FUNCTIONS.update({"rank": qf.cross_rank, "zscore": qf.cross_zscore})


def compile_expression(expression: str):
    """Compile arithmetic and allow-listed quant-core calls without ``eval``."""

    tree = ast.parse(expression, mode="eval")

    def visit(node: ast.AST, env: Mapping[str, Any]):
        if isinstance(node, ast.Expression):
            return visit(node.body, env)
        if isinstance(node, ast.Name):
            if node.id not in env:
                raise ValueError(f"unknown expression name: {node.id}")
            return env[node.id]
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
            return _BINOPS[type(node.op)](visit(node.left, env), visit(node.right, env))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARYOPS:
            return _UNARYOPS[type(node.op)](visit(node.operand, env))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fn = _FUNCTIONS.get(node.func.id)
            if fn is None:
                raise ValueError(f"expression function is not allowed: {node.func.id}")
            args = [visit(arg, env) for arg in node.args]
            kwargs = {kw.arg: visit(kw.value, env) for kw in node.keywords if kw.arg}
            return fn(*args, **kwargs)
        raise ValueError(f"expression syntax is not allowed: {ast.dump(node)}")

    def compute(**panels: Panel) -> Panel:
        return visit(tree, panels)

    return compute


def expression_spec(
    *,
    name: str,
    expression: str,
    inputs: Mapping[str, str],
    lookback: int = 0,
    category: str = "expression",
    aliases: tuple[str, ...] = (),
) -> FactorSpec:
    compute = compile_expression(expression)
    compute.__name__ = name
    return FactorSpec(
        name=name,
        compute=compute,
        inputs=inputs,
        lookback=lookback,
        category=category,
        aliases=aliases,
        description=f"Pure expression: {expression}",
    )


__all__ = ["compile_expression", "expression_spec"]
