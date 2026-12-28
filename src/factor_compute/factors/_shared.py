"""Support functions shared by more than one factor family module."""

from __future__ import annotations

import numpy as np
import quant_core.indicators as qi

from ..model import FactorSpec, PanelFunction


def _identity_panel(value):
    return value


def _simple_returns(close):
    """Simple close-to-close returns, expressed through quant-core primitives."""

    previous = qi.ref(close, periods=1)
    return close / previous.mask(previous == 0) - 1.0


def _strict_corr(x, y, *, window: int):
    """Legacy qlib alpha correlation uses a full rolling window."""

    result = qi.ts_corr(x, y, window=window).copy()
    result = result.where(result.abs() <= 1.0 + 1e-6, np.nan)
    result.iloc[: max(0, window - 1)] = np.nan
    return result


def _prod_mean(panel, window: int):
    total = qi.ts_sum(panel, window=window, min_periods=1)
    count = qi.ts_count(panel.notna(), window=window, min_periods=1)
    return total.div(count.replace(0, np.nan))


def pit_spec(
    name: str,
    compute: PanelFunction,
    inputs: dict[str, str],
    lookback: int,
    category: str,
    aliases: tuple[str, ...] = (),
    description: str = "",
) -> FactorSpec:
    compute.__name__ = name
    return FactorSpec(
        name=name,
        compute=compute,
        inputs=inputs,
        lookback=lookback,
        category=category,
        aliases=aliases,
        description=description or f"Pure PIT {category} factor: {name}",
    )
