"""Contract for the family/parametric spec-authoring primitives."""

from __future__ import annotations

import quant_core.indicators as qi

from factor_compute import FactorCatalog, parameterized_spec
from factor_compute.authoring import family_specs


def test_parameterized_family_is_data_not_a_class() -> None:
    spec = parameterized_spec(
        name="ma_7",
        function=qi.ma,
        inputs={"series": "daily.close"},
        params={"window": 7},
        lookback=7,
    )
    result = FactorCatalog((spec,))
    assert result.get("ma_7") is spec

    family = family_specs(
        prefix="roc",
        windows=[3, 6],
        function=qi.roc,
        inputs={"close": "daily.close"},
        alias_template="ROC{window}",
    )
    assert [item.name for item in family] == ["roc_3", "roc_6"]
