"""Legacy adapter state-restoration contract."""

from __future__ import annotations

import pandas as pd

from factor_compute import (
    CATALOG,
    FactorCatalog,
    FactorRunner,
    bind_legacy_factors,
    get_factors,
)
from factor_compute.migration import LegacyBatchAdapter


def test_legacy_batch_adapter_is_panel_bound(panel: pd.DataFrame) -> None:
    class LegacyMean:
        def compute(self, symbol, end_date=None):
            return (
                self.data_source.get_stock_daily(symbol, end_date=end_date)["close"]
                .rolling(2)
                .mean()
            )

    spec = LegacyBatchAdapter(
        LegacyMean(),
        name="legacy_mean_2",
        inputs={"close": "daily.close"},
        lookback=2,
    ).to_spec()
    frame = FactorCatalog((spec,))
    output = FactorRunner(frame).compute(
        ["legacy_mean_2"], panels={"daily.close": panel}
    )
    assert output.index.names == ["date", "symbol"]
    assert output["legacy_mean_2"].notna().any()

    bound = bind_legacy_factors(
        CATALOG,
        {
            "pe_ratio": LegacyBatchAdapter(
                LegacyMean(),
                name="pe_ratio",
                inputs={"close": "daily.close"},
                lookback=2,
            )
        },
    )
    assert bound.get("pe_ratio").status == "deprecated"
    bound_output = FactorRunner(bound).compute(
        ["pe_ratio"], panels={"daily.close": panel}
    )
    assert bound_output["pe_ratio"].notna().any()
    api_output = get_factors(["pe_ratio"], catalog=bound, panels={"daily.close": panel})
    pd.testing.assert_frame_equal(bound_output, api_output)
