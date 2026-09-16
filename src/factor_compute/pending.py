"""Explicit placeholders for legacy factors not migrated yet."""

from __future__ import annotations

from typing import Any

from .model import FactorSpec


class PendingFactorError(NotImplementedError):
    """Raised when a legacy name has not passed the pure-factor migration gate."""


def pending_spec(name: str, *, aliases: tuple[str, ...] = (), source: str = "") -> FactorSpec:
    def compute(**_: Any):
        detail = f" (source: {source})" if source else ""
        raise PendingFactorError(
            f"factor {name!r} is inventoried but not migrated to quant-core{detail}"
        )

    compute.__name__ = name
    return FactorSpec(
        name=name,
        compute=compute,
        inputs={},
        status="pending",
        aliases=aliases,
        category="legacy",
        description="Inventory placeholder; migrate before production use.",
    )


__all__ = ["PendingFactorError", "pending_spec"]
