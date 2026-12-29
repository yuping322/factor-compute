# Provider and panel contracts

Use the registered references for each canonical factor. For example,
`alpha191_023` consumes adjusted close prices directly.

```python
from factor_compute import get_factors

result = get_factors("alpha191_023", panels={"daily.close": close_panel})
```

The external `provider.future_return_1d` input is a forward-looking evaluation
label. Keep it out of decision-time features. Pin the data version and
publication policy for every supplied panel.

## qdata adapter

When the data source is `quant-data-platform`, use the committed-snapshot
adapter instead of assembling panels in the caller:

```python
from factor_compute import get_factors_from_qdata

frame = get_factors_from_qdata(
    ["MA5", "PE"],
    "/data/qdata",
    start="2025-01-01",
    end="2025-03-31",
    universe=["000001.SZ", "000002.SZ"],
    symbols=["000001.SZ"],
)
```

`QDataPanelProvider` pins `latest` (or the requested snapshot) once, asks qdata
for canonical `stock_daily`, `stock_valuation`, and governed financial fields,
and returns date×symbol panels. Price inputs default to hfq through qdata's
`adj_factor` contract; financial inputs are selected only when both the report
period and publication date are no later than the evaluation date. Unsupported
references fail explicitly so a missing source mapping cannot become an
all-null factor.

Pure OHLCV, expression, cross-sectional, and financial formulas remain ordinary
`FactorSpec` functions backed by quant-core. This boundary prevents external
clients and optional dependencies from leaking into the canonical factor layer.


`universe` selects the calculation pool. Pass an empty sequence to compute on
all instruments before selecting `symbols`. Omitting `universe` preserves the
historical pushdown of `symbols`. The CLI equivalents are `--universe all` and
`--universe 000001.SZ,000002.SZ`. An explicit pool fixes the set of instruments.
Supply point-in-time eligibility separately.

See [periods, event windows and migration](factor-contract-review.md)
and [the compatibility inventory](factor-compatibility.csv).
