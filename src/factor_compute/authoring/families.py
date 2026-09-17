"""Data-driven parameterized factor families.

Merges the former parametric.py (the single-spec primitive) and family.py
(the window-family expander built on top of it) into one file: the two were
always a single concept split across two files for no reason other than
line count, and family_specs's only dependency was parameterized_spec.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from ..model import FactorSpec, Panel, PanelFunction


def parameterized_spec(
    *,
    name: str,
    function: PanelFunction,
    inputs: Mapping[str, str],
    params: Mapping[str, Any] | None = None,
    lookback: int = 0,
    category: str = "",
    aliases: tuple[str, ...] = (),
    description: str = "",
) -> FactorSpec:
    """Create a fixed, serializable spec from a quant-core function and parameters.

    This is the migration primitive for the old parameterized classes: a family is
    represented by data (``params``) and one pure callable, not by another class.
    """

    frozen_params = dict(params or {})

    def compute(**panels: Panel) -> Panel:
        return function(**panels, **frozen_params)

    compute.__name__ = name
    return FactorSpec(
        name=name,
        compute=compute,
        inputs=inputs,
        lookback=lookback,
        category=category,
        aliases=aliases,
        description=description,
    )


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


__all__ = ["family_specs", "parameterized_spec"]
