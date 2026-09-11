"""Public catalog assembly and compatibility metadata."""

from .definitions import FACTORS
from .spec import FactorCatalog, FactorSpec, factor

CATALOG = FactorCatalog(FACTORS).freeze()

__all__ = ["CATALOG", "FactorCatalog", "FactorSpec", "factor"]
