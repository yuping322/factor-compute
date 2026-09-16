"""Helpers for replacing one-class-per-parameter factor families."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .model import FactorSpec, Panel, PanelFunction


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


__all__ = ["parameterized_spec"]
