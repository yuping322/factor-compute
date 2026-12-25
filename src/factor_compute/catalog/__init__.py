"""Public catalog surface: ``CATALOG``, ``FactorCatalog``, and the authoring
re-exports (``FactorSpec``, ``factor``) that ``from factor_compute.catalog
import factor`` has always relied on.
"""

from __future__ import annotations

from ..model import FactorSpec, factor
from .catalog import FactorCatalog
from .default import CATALOG
from .taxonomy import (
    EVAL_DIMENSIONS,
    MACRO_FAMILIES,
    FactorTaxonomy,
    classify_category,
    classify_spec,
    summarize_catalog_taxonomy,
)

__all__ = [
    "CATALOG",
    "EVAL_DIMENSIONS",
    "MACRO_FAMILIES",
    "FactorCatalog",
    "FactorSpec",
    "FactorTaxonomy",
    "classify_category",
    "classify_spec",
    "factor",
    "summarize_catalog_taxonomy",
]
