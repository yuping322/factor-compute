"""Dual-taxonomy classification tests for the canonical factor catalog."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from factor_compute.catalog import CATALOG
from factor_compute.catalog.taxonomy import (
    DEFAULT_EVAL_DIMENSION,
    DEFAULT_MACRO_FAMILY,
    EVAL_DIMENSIONS,
    MACRO_FAMILIES,
    FactorTaxonomy,
    classify_category,
    classify_spec,
    summarize_catalog_taxonomy,
)


def test_classify_spec_covers_all_catalog_specs() -> None:
    specs = CATALOG.values()
    assert len(specs) > 0

    valid_macro = set(MACRO_FAMILIES)
    valid_eval = set(EVAL_DIMENSIONS)

    pure_specs = [
        spec for spec in specs if spec.category not in {"raw", "provider"}
    ]
    assert len(pure_specs) > 0

    for spec in pure_specs:
        tax = classify_spec(spec)
        assert isinstance(tax, FactorTaxonomy)
        assert tax.macro_family in valid_macro
        assert tax.eval_dimension in valid_eval
        assert tax.category == spec.category

    for spec in specs:
        tax = classify_spec(spec)
        assert tax.macro_family in valid_macro
        assert tax.eval_dimension in valid_eval


def test_summarize_catalog_taxonomy_sums_to_catalog_count() -> None:
    total = len(CATALOG.values())
    summary = summarize_catalog_taxonomy(CATALOG)

    assert set(summary.keys()) == {"macro_family", "eval_dimension"}
    assert set(summary["macro_family"].keys()) == set(MACRO_FAMILIES)
    assert set(summary["eval_dimension"].keys()) == set(EVAL_DIMENSIONS)
    assert sum(summary["macro_family"].values()) == total
    assert sum(summary["eval_dimension"].values()) == total
    assert all(count >= 0 for count in summary["macro_family"].values())
    assert all(count >= 0 for count in summary["eval_dimension"].values())


def test_batch_2c_and_fallback_categories() -> None:
    batch_2c_categories = [
        "talib",
        "technical",
        "momentum",
        "price_volume",
        "defense",
        "defense_composite",
        "defense_sentiment",
        "strategy_a",
        "strategy_a_novel",
        "compound",
        "custom",
        "salience",
        "volatility",
        "volume",
        "risk_factors",
        "risk",
        "behavioral",
        "liquidity",
        "seasonality",
        "sentiment",
        "statistical",
        "barra",
        "defense_dividend",
        "defense_value",
        "distress_valuation",
        "equity_issuance",
        "financial",
        "growth",
        "guosheng",
        "quality",
        "valuation",
        "value",
        "alpha101",
        "alpha191",
        "qlib",
        "expression",
        "gs_quant",
        "higher_moment",
        "microstructure",
        "market_breadth",
        "cross_sectional",
        "production",
        "provider",
    ]
    for cat in batch_2c_categories:
        tax = classify_category(cat)
        assert tax.macro_family in MACRO_FAMILIES
        assert tax.eval_dimension in EVAL_DIMENSIONS
        assert tax.category == cat

    # Case-insensitive and whitespace-tolerant lookup
    assert classify_category("  VALUATION ") == FactorTaxonomy(
        macro_family="基本面/财报质量",
        eval_dimension="Value",
        category="  VALUATION ",
    )

    # Safe fallback for unknown or empty categories
    unknown = classify_category("unrecognized_future_category")
    assert unknown == FactorTaxonomy(
        macro_family=DEFAULT_MACRO_FAMILY,
        eval_dimension=DEFAULT_EVAL_DIMENSION,
        category="unrecognized_future_category",
    )
    empty = classify_category("")
    assert empty.macro_family == DEFAULT_MACRO_FAMILY
    assert empty.eval_dimension == DEFAULT_EVAL_DIMENSION

    # Frozen dataclass immutability
    with pytest.raises(FrozenInstanceError):
        unknown.macro_family = "基本面/财报质量"  # type: ignore[misc]
