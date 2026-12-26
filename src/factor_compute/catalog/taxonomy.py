"""Dual-taxonomy metadata for canonical factor specifications.

Maps each ``FactorSpec.category`` to:
1. ``macro_family``: 6 Chinese economic families for portfolio/research grouping.
2. ``eval_dimension``: 8 evaluation dimensions aligned with the ``analysis_v2``
   evaluation framework.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

from ..model import FactorSpec
from .catalog import FactorCatalog

MACRO_FAMILIES: Final[tuple[str, ...]] = (
    "基本面/财报质量",
    "机构/风控与研报因子",
    "微结构/流动性/筹码",
    "经典技术与动量波动",
    "量价公式/Alpha库",
    "其他/情绪行为",
)

EVAL_DIMENSIONS: Final[tuple[str, ...]] = (
    "Value",
    "Quality",
    "Growth",
    "Momentum",
    "Volatility",
    "Liquidity",
    "Sentiment",
    "Alpha",
)

DEFAULT_MACRO_FAMILY: Final[str] = "其他/情绪行为"
DEFAULT_EVAL_DIMENSION: Final[str] = "Alpha"

CATEGORY_TAXONOMY: Final[dict[str, tuple[str, str]]] = {
    # 基本面/财报质量
    "defense_dividend": ("基本面/财报质量", "Value"),
    "defense_value": ("基本面/财报质量", "Value"),
    "distress_valuation": ("基本面/财报质量", "Value"),
    "valuation": ("基本面/财报质量", "Value"),
    "value": ("基本面/财报质量", "Value"),
    "equity_issuance": ("基本面/财报质量", "Quality"),
    "financial": ("基本面/财报质量", "Quality"),
    "fundamental": ("基本面/财报质量", "Quality"),
    "quality": ("基本面/财报质量", "Quality"),
    "growth": ("基本面/财报质量", "Growth"),
    # 机构/风控与研报因子
    "barra": ("机构/风控与研报因子", "Volatility"),
    "macro_beta": ("机构/风控与研报因子", "Volatility"),
    "risk": ("机构/风控与研报因子", "Volatility"),
    "risk_factors": ("机构/风控与研报因子", "Volatility"),
    "conditional_risk_off": ("机构/风控与研报因子", "Quality"),
    "defense": ("机构/风控与研报因子", "Quality"),
    "defense_composite": ("机构/风控与研报因子", "Quality"),
    "risk_gate": ("机构/风控与研报因子", "Quality"),  # gate-only risk filter role
    "consensus": ("机构/风控与研报因子", "Growth"),
    "conditional_regime": ("机构/风控与研报因子", "Alpha"),
    "gs_quant": ("机构/风控与研报因子", "Alpha"),
    "guosheng": ("机构/风控与研报因子", "Alpha"),
    "production": ("机构/风控与研报因子", "Alpha"),
    "strategy_a": ("机构/风控与研报因子", "Alpha"),
    "strategy_a_novel": ("机构/风控与研报因子", "Alpha"),
    "conditional_risk_on": ("机构/风控与研报因子", "Momentum"),
    # 微结构/流动性/筹码
    "buy_pressure": ("微结构/流动性/筹码", "Liquidity"),
    "chip": ("微结构/流动性/筹码", "Liquidity"),
    "defense_liquidity": ("微结构/流动性/筹码", "Liquidity"),
    "liquidity": ("微结构/流动性/筹码", "Liquidity"),
    "margin": ("微结构/流动性/筹码", "Liquidity"),
    "microstructure": ("微结构/流动性/筹码", "Liquidity"),
    "smart_money": ("微结构/流动性/筹码", "Liquidity"),
    "volume": ("微结构/流动性/筹码", "Liquidity"),
    # 经典技术与动量波动
    "candlestick": ("经典技术与动量波动", "Momentum"),
    "momentum": ("经典技术与动量波动", "Momentum"),
    "return_derived": ("经典技术与动量波动", "Momentum"),
    "talib": ("经典技术与动量波动", "Momentum"),
    "technical": ("经典技术与动量波动", "Momentum"),
    "trend": ("经典技术与动量波动", "Momentum"),
    "higher_moment": ("经典技术与动量波动", "Volatility"),
    "statistical": ("经典技术与动量波动", "Volatility"),
    "volatility": ("经典技术与动量波动", "Volatility"),
    # 量价公式/Alpha库
    "alpha101": ("量价公式/Alpha库", "Alpha"),
    "alpha191": ("量价公式/Alpha库", "Alpha"),
    "cluster": ("量价公式/Alpha库", "Alpha"),
    "cluster_relative_alpha": ("量价公式/Alpha库", "Alpha"),
    "compound": ("量价公式/Alpha库", "Alpha"),
    "cross_sectional": ("量价公式/Alpha库", "Alpha"),
    "dynamic_cluster": ("量价公式/Alpha库", "Alpha"),
    "expression": ("量价公式/Alpha库", "Alpha"),
    "high_attack": ("量价公式/Alpha库", "Momentum"),
    "price_volume": ("量价公式/Alpha库", "Momentum"),
    "qlib": ("量价公式/Alpha库", "Alpha"),
    "qlib_alpha158": ("量价公式/Alpha库", "Alpha"),
    # 其他/情绪行为
    "behavioral": ("其他/情绪行为", "Sentiment"),
    "defense_sentiment": ("其他/情绪行为", "Sentiment"),
    "event": ("其他/情绪行为", "Sentiment"),
    "market_breadth": ("其他/情绪行为", "Sentiment"),
    "salience": ("其他/情绪行为", "Sentiment"),
    "seasonality": ("其他/情绪行为", "Sentiment"),
    "sentiment": ("其他/情绪行为", "Sentiment"),
    "custom": ("其他/情绪行为", "Alpha"),
    "provider": ("其他/情绪行为", "Alpha"),
    "raw": ("其他/情绪行为", "Alpha"),
}


@dataclass(frozen=True, slots=True)
class FactorTaxonomy:
    """Dual-taxonomy classification for a factor category or specification."""

    macro_family: str
    eval_dimension: str
    category: str


def classify_category(category: str) -> FactorTaxonomy:
    """Classify a factor category string into macro family and eval dimension."""

    key = category.strip().lower() if isinstance(category, str) else ""
    macro_family, eval_dimension = CATEGORY_TAXONOMY.get(
        key, (DEFAULT_MACRO_FAMILY, DEFAULT_EVAL_DIMENSION)
    )
    return FactorTaxonomy(
        macro_family=macro_family,
        eval_dimension=eval_dimension,
        category=category,
    )


def classify_spec(spec: FactorSpec) -> FactorTaxonomy:
    """Classify a canonical ``FactorSpec`` by its ``category``."""

    return classify_category(spec.category)


def summarize_catalog_taxonomy(catalog: FactorCatalog) -> dict[str, dict[str, int]]:
    """Aggregate factor counts across both taxonomy axes for ``catalog``."""

    macro_counts: dict[str, int] = {family: 0 for family in MACRO_FAMILIES}
    eval_counts: dict[str, int] = {dimension: 0 for dimension in EVAL_DIMENSIONS}

    for spec in catalog.values():
        tax = classify_spec(spec)
        macro_counts[tax.macro_family] += 1
        eval_counts[tax.eval_dimension] += 1

    return {
        "macro_family": macro_counts,
        "eval_dimension": eval_counts,
    }


__all__ = [
    "CATEGORY_TAXONOMY",
    "DEFAULT_EVAL_DIMENSION",
    "DEFAULT_MACRO_FAMILY",
    "EVAL_DIMENSIONS",
    "MACRO_FAMILIES",
    "FactorTaxonomy",
    "classify_category",
    "classify_spec",
    "summarize_catalog_taxonomy",
]
