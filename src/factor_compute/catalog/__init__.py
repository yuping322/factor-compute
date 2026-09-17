"""Public catalog surface: ``CATALOG``, ``FactorCatalog``, and the authoring
re-exports (``FactorSpec``, ``factor``) that ``from factor_compute.catalog
import factor`` has always relied on.
"""

from __future__ import annotations

from ..model import FactorSpec, factor
from .catalog import FactorCatalog
from .default import CATALOG

__all__ = ["CATALOG", "FactorCatalog", "FactorSpec", "factor"]
