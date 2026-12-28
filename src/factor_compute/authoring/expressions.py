"""Safe panel expression compiler for Alpha101/Alpha191/Qlib expression factors.

Strictly causal, zero ``eval`` and zero pandas ``.rolling``/``.ewm`` calls so
every compiled expression passes both ``tools/check_architecture.py`` and
PIT truncation invariance tests.
"""

from __future__ import annotations

import ast
import operator
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
import quant_core.factors as qf
import quant_core.indicators as qi
from numpy.lib.stride_tricks import sliding_window_view

from ..model import FactorSpec, Panel

_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}
_UNARYOPS: dict[type[ast.unaryop], Any] = {ast.USub: operator.neg, ast.UAdd: operator.pos}
_CMPOPS = {
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
}


def _to_df(x: Any, template: pd.DataFrame | None = None) -> pd.DataFrame:
    if isinstance(x, pd.DataFrame):
        return x
    if template is not None:
        return pd.DataFrame(x, index=template.index, columns=template.columns)
    return pd.DataFrame(x)


def _safe_div(a: Any, b: Any) -> Any:
    if isinstance(b, pd.DataFrame):
        res = a / b.replace(0.0, np.nan)
        return res.replace([np.inf, -np.inf], np.nan) if isinstance(res, pd.DataFrame) else res
    if isinstance(b, (int, float)):
        if b == 0:
            if isinstance(a, pd.DataFrame):
                return pd.DataFrame(np.nan, index=a.index, columns=a.columns)
            if isinstance(a, pd.Series):
                return pd.Series(np.nan, index=a.index, name=a.name, dtype=np.float64)
            return np.nan
        return a / b
    return a / np.where(b == 0, np.nan, b)


def _safe_pow(a: Any, b: Any) -> Any:
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        res = operator.pow(a, b)
    if isinstance(res, pd.DataFrame):
        return res.replace([np.inf, -np.inf], np.nan)
    if isinstance(res, pd.Series):
        return res.replace([np.inf, -np.inf], np.nan)
    if isinstance(res, np.ndarray):
        return np.where(np.isfinite(res), res, np.nan)
    if isinstance(res, (int, float, np.floating)):
        return float(res) if np.isfinite(res) else np.nan
    return res


def _where(cond: Any, a: Any, b: Any) -> Any:
    if isinstance(cond, pd.DataFrame):
        c_arr = cond.fillna(False).to_numpy(dtype=bool)
        a_arr = a.reindex_like(cond).to_numpy(dtype=np.float64) if isinstance(a, pd.DataFrame) else a
        b_arr = b.reindex_like(cond).to_numpy(dtype=np.float64) if isinstance(b, pd.DataFrame) else b
        return pd.DataFrame(np.where(c_arr, a_arr, b_arr), index=cond.index, columns=cond.columns)
    return np.where(cond, a, b)


def _max2(a: Any, b: Any) -> Any:
    if isinstance(a, pd.DataFrame):
        b_v = b.reindex_like(a) if isinstance(b, pd.DataFrame) else b
        return pd.DataFrame(
            np.fmax(a.to_numpy(dtype=np.float64), b_v.to_numpy(dtype=np.float64) if isinstance(b_v, pd.DataFrame) else b_v),
            index=a.index,
            columns=a.columns,
        )
    return np.fmax(a, b)


def _min2(a: Any, b: Any) -> Any:
    if isinstance(a, pd.DataFrame):
        b_v = b.reindex_like(a) if isinstance(b, pd.DataFrame) else b
        return pd.DataFrame(
            np.fmin(a.to_numpy(dtype=np.float64), b_v.to_numpy(dtype=np.float64) if isinstance(b_v, pd.DataFrame) else b_v),
            index=a.index,
            columns=a.columns,
        )
    return np.fmin(a, b)


def _delay(x: pd.DataFrame, d: int = 1) -> pd.DataFrame:
    lag = int(d)
    if lag < 0:
        raise ValueError(f"delay lag must be >= 0 for causal expressions, got {lag}")
    return qi.ref(x, periods=lag)


def _delta(x: pd.DataFrame, d: int = 1) -> pd.DataFrame:
    lag = int(d)
    if lag < 0:
        raise ValueError(f"delta lag must be >= 0 for causal expressions, got {lag}")
    return x - qi.ref(x, periods=lag)


def _ts_mean(x: pd.DataFrame, d: int) -> pd.DataFrame:
    w = max(1, int(d))
    return qi.ma(x, window=w)


def _ts_sum(x: pd.DataFrame, d: int) -> pd.DataFrame:
    w = max(1, int(d))
    return qi.ts_sum(x, window=w, min_periods=max(1, w // 2))


def _ts_std(x: pd.DataFrame, d: int) -> pd.DataFrame:
    w = max(2, int(d))
    return qi.ts_std(x, window=w, ddof=1)


def _ts_max(x: pd.DataFrame, d: int) -> pd.DataFrame:
    w = max(1, int(d))
    return qi.highest(x, window=w)


def _ts_min(x: pd.DataFrame, d: int) -> pd.DataFrame:
    w = max(1, int(d))
    return qi.lowest(x, window=w)


def _ts_rank(x: pd.DataFrame, d: int) -> pd.DataFrame:
    w = max(2, int(d))
    return qi.ts_rank(x, window=w)


def _ts_corr(x: pd.DataFrame, y: pd.DataFrame, d: int) -> pd.DataFrame:
    w = max(3, int(d))
    result = qi.ts_corr(x, y, window=w)
    return result.where(np.isfinite(result) & (result.abs() <= 1.0 + 1e-6), np.nan)


def _expr_chunk_size(n_cols: int, window: int, bytes_budget: int = 32 * 1024 * 1024) -> int:
    denom = max(1, int(n_cols) * int(window) * 8)
    return max(1, min(256, bytes_budget // denom))


def _ts_cov(x: pd.DataFrame, y: pd.DataFrame, d: int) -> pd.DataFrame:
    w = max(3, int(d))
    xa = x.to_numpy(dtype=np.float64)
    ya = y.reindex_like(x).to_numpy(dtype=np.float64)
    n_rows, n_cols = xa.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows < w:
        return pd.DataFrame(out, index=x.index, columns=x.columns)
    n_win = n_rows - w + 1
    step = _expr_chunk_size(n_cols, w)
    min_c = max(2, w // 2)
    with np.errstate(invalid="ignore", divide="ignore"):
        for s0 in range(0, n_win, step):
            s1 = min(s0 + step, n_win)
            wx = sliding_window_view(xa[s0 : s1 + w - 1], w, axis=0)
            wy = sliding_window_view(ya[s0 : s1 + w - 1], w, axis=0)
            valid = np.isfinite(wx) & np.isfinite(wy)
            cnt = np.sum(valid, axis=2)
            mx = np.sum(np.where(valid, wx, 0.0), axis=2) / cnt
            my = np.sum(np.where(valid, wy, 0.0), axis=2) / cnt
            dx = np.where(valid, wx - mx[:, :, None], 0.0)
            dy = np.where(valid, wy - my[:, :, None], 0.0)
            out[s0 + w - 1 : s1 + w - 1] = np.where(cnt >= min_c, np.sum(dx * dy, axis=2) / np.maximum(cnt - 1, 1), np.nan)
    return pd.DataFrame(out, index=x.index, columns=x.columns)


def _decay_linear(x: pd.DataFrame, d: int) -> pd.DataFrame:
    w = max(1, int(d))
    arr = x.to_numpy(dtype=np.float64)
    n_rows, n_cols = arr.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows < w:
        return pd.DataFrame(out, index=x.index, columns=x.columns)
    weights = np.arange(1, w + 1, dtype=np.float64)
    n_win = n_rows - w + 1
    step = _expr_chunk_size(n_cols, w)
    with np.errstate(invalid="ignore", divide="ignore"):
        for s0 in range(0, n_win, step):
            s1 = min(s0 + step, n_win)
            win = sliding_window_view(arr[s0 : s1 + w - 1], w, axis=0)
            valid = np.isfinite(win)
            w_eff = np.where(valid, weights[None, None, :], 0.0)
            w_sum = np.sum(w_eff, axis=2)
            out[s0 + w - 1 : s1 + w - 1] = np.where(w_sum > 0, np.sum(np.where(valid, win, 0.0) * w_eff, axis=2) / w_sum, np.nan)
    return pd.DataFrame(out, index=x.index, columns=x.columns)


def _sma_alpha(x: pd.DataFrame, n: int, m: int = 1) -> pd.DataFrame:
    """Strictly causal Wilder/GTJA SMA: y_t = (m * x_t + (n - m) * y_{t-1}) / n."""

    arr = x.to_numpy(dtype=np.float64)
    n_rows, n_cols = arr.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    alpha = float(m) / max(float(n), 1.0)
    one_m = 1.0 - alpha
    state = np.full(n_cols, np.nan, dtype=np.float64)
    for t in range(n_rows):
        row = arr[t]
        valid = np.isfinite(row)
        init = valid & ~np.isfinite(state)
        upd = valid & np.isfinite(state)
        state = np.where(init, row, np.where(upd, alpha * row + one_m * state, state))
        out[t] = np.where(valid, state, np.nan)
    return pd.DataFrame(out, index=x.index, columns=x.columns)


def _wma(x: pd.DataFrame, d: int) -> pd.DataFrame:
    """Strictly causal GTJA Alpha191 WMA: exponentially decaying weights 0.9^i (i=0..d-1).

    Per Guotai Junan Alpha191, WMA(A, n) weights the most recent bar by 0.9^0 = 1.0
    and the oldest bar by 0.9^(n-1). For a linearly weighted moving average, use
    ``_decay_linear`` instead.
    """

    w = max(1, int(d))
    arr = x.to_numpy(dtype=np.float64)
    n_rows, n_cols = arr.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows < w:
        return pd.DataFrame(out, index=x.index, columns=x.columns)
    # Alpha191 WMA(A, n) spec uses 0.9^i decay (oldest -> newest).
    weights = 0.9 ** np.arange(w - 1, -1, -1, dtype=np.float64)
    n_win = n_rows - w + 1
    step = _expr_chunk_size(n_cols, w)
    with np.errstate(invalid="ignore", divide="ignore"):
        for s0 in range(0, n_win, step):
            s1 = min(s0 + step, n_win)
            win = sliding_window_view(arr[s0 : s1 + w - 1], w, axis=0)
            valid = np.isfinite(win)
            w_eff = np.where(valid, weights[None, None, :], 0.0)
            w_sum = np.sum(w_eff, axis=2)
            out[s0 + w - 1 : s1 + w - 1] = np.where(w_sum > 0, np.sum(np.where(valid, win, 0.0) * w_eff, axis=2) / w_sum, np.nan)
    return pd.DataFrame(out, index=x.index, columns=x.columns)


def _highday(x: pd.DataFrame, d: int) -> pd.DataFrame:
    """Days since trailing d-day high (0 = today is high; ties pick most recent)."""

    w = max(1, int(d))
    arr = x.to_numpy(dtype=np.float64)
    n_rows, n_cols = arr.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows < w:
        return pd.DataFrame(out, index=x.index, columns=x.columns)
    n_win = n_rows - w + 1
    step = _expr_chunk_size(n_cols, w)
    for s0 in range(0, n_win, step):
        s1 = min(s0 + step, n_win)
        win = sliding_window_view(arr[s0 : s1 + w - 1], w, axis=0)
        has_val = np.any(np.isfinite(win), axis=2)
        idx = np.argmax(np.where(np.isfinite(win), win, -np.inf)[:, :, ::-1], axis=2)
        out[s0 + w - 1 : s1 + w - 1] = np.where(has_val, idx, np.nan)
    return pd.DataFrame(out, index=x.index, columns=x.columns)


def _lowday(x: pd.DataFrame, d: int) -> pd.DataFrame:
    """Days since trailing d-day low (0 = today is low; ties pick most recent)."""

    w = max(1, int(d))
    arr = x.to_numpy(dtype=np.float64)
    n_rows, n_cols = arr.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows < w:
        return pd.DataFrame(out, index=x.index, columns=x.columns)
    n_win = n_rows - w + 1
    step = _expr_chunk_size(n_cols, w)
    for s0 in range(0, n_win, step):
        s1 = min(s0 + step, n_win)
        win = sliding_window_view(arr[s0 : s1 + w - 1], w, axis=0)
        has_val = np.any(np.isfinite(win), axis=2)
        idx = np.argmin(np.where(np.isfinite(win), win, np.inf)[:, :, ::-1], axis=2)
        out[s0 + w - 1 : s1 + w - 1] = np.where(has_val, idx, np.nan)
    return pd.DataFrame(out, index=x.index, columns=x.columns)


def _count(cond: pd.DataFrame, d: int) -> pd.DataFrame:
    num = cond.fillna(False).astype(np.float64)
    return _ts_sum(num, d)


def _sumif(x: pd.DataFrame, d: int, cond: pd.DataFrame) -> pd.DataFrame:
    masked = _where(cond, x, 0.0)
    return _ts_sum(masked, d)


def _regbeta(y: pd.DataFrame, x: pd.DataFrame, d: int) -> pd.DataFrame:
    w = max(3, int(d))
    cov = _ts_cov(y, x, w)
    var = _ts_cov(x, x, w)
    return _safe_div(cov, var)


def _ts_skew(x: pd.DataFrame, d: int) -> pd.DataFrame:
    w = max(3, int(d))
    arr = x.to_numpy(dtype=np.float64)
    n_rows, n_cols = arr.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows < w:
        return pd.DataFrame(out, index=x.index, columns=x.columns)
    n_win = n_rows - w + 1
    step = _expr_chunk_size(n_cols, w)
    min_c = max(3, w // 2)
    with np.errstate(invalid="ignore", divide="ignore"):
        for s0 in range(0, n_win, step):
            s1 = min(s0 + step, n_win)
            win = sliding_window_view(arr[s0 : s1 + w - 1], w, axis=0)
            valid = np.isfinite(win)
            cnt = np.sum(valid, axis=2)
            mu = np.sum(np.where(valid, win, 0.0), axis=2) / cnt
            df = np.where(valid, win - mu[:, :, None], 0.0)
            m2 = np.sum(df * df, axis=2) / cnt
            m3 = np.sum(df * df * df, axis=2) / cnt
            sd = np.sqrt(np.maximum(m2, 0.0))
            out[s0 + w - 1 : s1 + w - 1] = np.where((cnt >= min_c) & (sd > 1e-12), m3 / (sd ** 3), np.nan)
    return pd.DataFrame(out, index=x.index, columns=x.columns)


def _ts_kurt(x: pd.DataFrame, d: int) -> pd.DataFrame:
    w = max(4, int(d))
    arr = x.to_numpy(dtype=np.float64)
    n_rows, n_cols = arr.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows < w:
        return pd.DataFrame(out, index=x.index, columns=x.columns)
    n_win = n_rows - w + 1
    step = _expr_chunk_size(n_cols, w)
    min_c = max(4, w // 2)
    with np.errstate(invalid="ignore", divide="ignore"):
        for s0 in range(0, n_win, step):
            s1 = min(s0 + step, n_win)
            win = sliding_window_view(arr[s0 : s1 + w - 1], w, axis=0)
            valid = np.isfinite(win)
            cnt = np.sum(valid, axis=2)
            mu = np.sum(np.where(valid, win, 0.0), axis=2) / cnt
            df = np.where(valid, win - mu[:, :, None], 0.0)
            m2 = np.sum(df * df, axis=2) / cnt
            m4 = np.sum((df * df) ** 2, axis=2) / cnt
            out[s0 + w - 1 : s1 + w - 1] = np.where((cnt >= min_c) & (m2 > 1e-24), m4 / (m2 * m2) - 3.0, np.nan)
    return pd.DataFrame(out, index=x.index, columns=x.columns)


def _scale(x: pd.DataFrame) -> pd.DataFrame:
    denom = x.abs().sum(axis=1).replace(0.0, np.nan)
    return x.div(denom, axis=0)


def _sign(x: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(np.sign(x.to_numpy(dtype=np.float64)), index=x.index, columns=x.columns)


def _log(x: Any) -> Any:
    with np.errstate(invalid="ignore", divide="ignore"):
        if isinstance(x, pd.DataFrame):
            arr = x.to_numpy(dtype=np.float64)
            out = np.where(arr > 0.0, np.log(arr), np.nan)
            return pd.DataFrame(out, index=x.index, columns=x.columns)
        arr = np.asarray(x, dtype=np.float64)
        out = np.where(arr > 0.0, np.log(arr), np.nan)
        return float(out) if arr.ndim == 0 else out


def _sqrt(x: Any) -> Any:
    with np.errstate(invalid="ignore", divide="ignore"):
        if isinstance(x, pd.DataFrame):
            arr = x.to_numpy(dtype=np.float64)
            out = np.where(arr >= 0.0, np.sqrt(arr), np.nan)
            return pd.DataFrame(out, index=x.index, columns=x.columns)
        arr = np.asarray(x, dtype=np.float64)
        out = np.where(arr >= 0.0, np.sqrt(arr), np.nan)
        return float(out) if arr.ndim == 0 else out


_FUNCTIONS: dict[str, Any] = {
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
_FUNCTIONS.update(
    {
        "abs": np.abs,
        "log": _log,
        "sqrt": _sqrt,
        "rank": qf.cross_rank,
        "zscore": qf.cross_zscore,
        "scale": _scale,
        "sign": _sign,
        "where": _where,
        "max2": _max2,
        "min2": _min2,
        "safe_div": _safe_div,
        "ref": _delay,
        "delay": _delay,
        "delta": _delta,
        "ts_mean": _ts_mean,
        "ts_sum": _ts_sum,
        "ts_std": _ts_std,
        "ts_max": _ts_max,
        "ts_min": _ts_min,
        "ts_rank": _ts_rank,
        "ts_corr": _ts_corr,
        "ts_cov": _ts_cov,
        "ts_skew": _ts_skew,
        "ts_kurt": _ts_kurt,
        "decay_linear": _decay_linear,
        "sma": _sma_alpha,
        "wma": _wma,
        "highday": _highday,
        "lowday": _lowday,
        "count": _count,
        "sumif": _sumif,
        "regbeta": _regbeta,
    }
)


def compile_expression(expression: str):
    """Compile arithmetic, comparisons, and allow-listed panel calls without ``eval``."""

    tree = ast.parse(expression, mode="eval")

    def visit(node: ast.AST, env: Mapping[str, Any]):
        if isinstance(node, ast.Expression):
            return visit(node.body, env)
        if isinstance(node, ast.Name):
            if node.id not in env:
                raise ValueError(f"unknown expression name: {node.id}")
            return env[node.id]
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float, bool)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
            left = visit(node.left, env)
            right = visit(node.right, env)
            if isinstance(node.op, ast.Div):
                return _safe_div(left, right)
            if isinstance(node.op, ast.Pow):
                return _safe_pow(left, right)
            return _BINOPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARYOPS:
            return _UNARYOPS[type(node.op)](visit(node.operand, env))
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _CMPOPS:
            left = visit(node.left, env)
            right = visit(node.comparators[0], env)
            return _CMPOPS[type(node.ops[0])](left, right)
        if isinstance(node, ast.IfExp):
            return _where(visit(node.test, env), visit(node.body, env), visit(node.orelse, env))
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
