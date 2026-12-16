"""Execution layer: turn a spec + input panels into a business-facing frame."""

from __future__ import annotations

from .inputs import PanelLoader, PanelProvider, loader_from_provider
from .runner import FactorRunner
from .transforms import apply_causal_rank_ema
from .validation import validate_point_in_time

__all__ = [
    "FactorRunner",
    "PanelLoader",
    "PanelProvider",
    "apply_causal_rank_ema",
    "loader_from_provider",
    "validate_point_in_time",
]
