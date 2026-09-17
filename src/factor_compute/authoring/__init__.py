"""Public surface for factor authors: declare a spec, a window family, or an
expression -- without needing to know the catalog, execution, or migration
layers exist.
"""

from __future__ import annotations

from ..model import FactorSpec, factor
from .expressions import compile_expression, expression_spec
from .families import family_specs, parameterized_spec

__all__ = [
    "FactorSpec",
    "compile_expression",
    "expression_spec",
    "factor",
    "family_specs",
    "parameterized_spec",
]
