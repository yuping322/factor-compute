"""Temporary bridge for incrementally migrating legacy factor objects.

The bridge intentionally accepts only an already-bound, panel-only callable.  It
does not import ``analysis_v2`` and cannot access a data source.  Legacy classes
that still perform I/O or implement ``compute_batch`` must be rewritten before
they can enter the new catalog.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
import warnings

from .spec import FactorSpec, Panel


@dataclass(frozen=True, slots=True)
class LegacyFactorAdapter:
    """Wrap a legacy object's panel-only ``compute`` method as a ``FactorSpec``."""

    legacy: Any
    name: str
    inputs: Mapping[str, str]
    lookback: int = 0
    aliases: tuple[str, ...] = ()
    category: str = "legacy"

    def to_spec(self) -> FactorSpec:
        method = getattr(self.legacy, "compute", None)
        if not callable(method):
            raise TypeError("legacy factor must expose a callable compute method")
        if hasattr(self.legacy, "compute_batch"):
            warnings.warn(
                f"{self.name}: compute_batch is ignored by the new runner; migrate to a panel function",
                DeprecationWarning,
                stacklevel=2,
            )

        def compute(**panels: Panel) -> Panel:
            # The adapter's only supported legacy contract is compute(**panels).
            # Calling it with named panels makes hidden data loading impossible.
            return method(**panels)

        compute.__name__ = self.name
        return FactorSpec(
            name=self.name,
            compute=compute,
            inputs=self.inputs,
            lookback=self.lookback,
            category=self.category,
            aliases=self.aliases,
            status="deprecated",
            description="Temporary legacy adapter; replace with a pure quant-core-backed function.",
        )


__all__ = ["LegacyFactorAdapter"]
