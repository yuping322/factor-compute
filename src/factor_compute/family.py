"""Data-driven parameterized factor families."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from .model import FactorSpec, PanelFunction
from .parametric import parameterized_spec


def family_specs(
    *,
    prefix: str,
    windows: Iterable[int],
    function: PanelFunction,
    inputs: Mapping[str, str],
    category: str = "technical",
    alias_template: str | None = None,
    aliases_by_window: Mapping[int, tuple[str, ...]] | None = None,
    parameter: str = "window",
    extra_params: Mapping[str, Any] | None = None,
) -> tuple[FactorSpec, ...]:
    """Expand a window family into immutable specs without defining classes."""

    extra = dict(extra_params or {})
    result = []
    for window in windows:
        name = f"{prefix}_{window}"
        aliases = (
            tuple(aliases_by_window.get(window, ()))
            if aliases_by_window is not None
            else ((alias_template.format(window=window),) if alias_template else ())
        )
        params = {parameter: window, **extra}
        result.append(
            parameterized_spec(
                name=name,
                function=function,
                inputs=inputs,
                params=params,
                lookback=window,
                category=category,
                aliases=aliases,
            )
        )
    return tuple(result)


__all__ = ["family_specs"]
