# analysis_v2 migration ledger

`legacy_manifest.json` is a syntax-only snapshot of every literal
`FactorRegistry.register(...)` call found in the source repository. It freezes the
legacy canonical names, aliases, source locations, and unresolved dynamic names
before implementation changes begin. The copy under
`src/factor_compute/data/` is shipped with the package so compatibility tooling does
not import or depend on `analysis_v2`.

`parameterized_families.json` is the separate family-batch inventory (303 classes
detected by numeric/window/period signatures). It is kept separate because one
family can have multiple registered names and aliases.

Migration status is tracked per record:

- `migrated`: implemented as a pure `FactorSpec` and backed by quant-core;
- `pending`: implementation still needs to move;
- `duplicate-registration`: the old registry registered the same name more than once;
- `unresolved`: the old name was constructed dynamically and needs an explicit review.

The executable cohort now covers `ma_*`, `ema_*`, `rsi_*`, momentum/reversal,
OHLC/volume, sentiment, historical-volatility, rolling-risk and advanced
volatility families (including Yang–Zhang, overnight jump risk and VaR), plus
verified Alpha101 expressions, realized volatility and value ratio. New code should call only
`factor_compute.get_factors(...)`; the provider/loader is the sole data and PIT
boundary. Parameterized families use `parameterized_spec(...)` so parameters are
data rather than one Python class per window.

For an unchanged legacy object during the compatibility period, use
`LegacyBatchAdapter`: it binds a read-only `PanelDataSource` to the object for one
call and restores the original data source afterward. This keeps legacy execution
out of the canonical factor layer and gives each object a direct replacement target.

## Required migration gates

1. Freeze names, aliases, cache column names, and golden values.
2. Pin quant-core and the NumPy/pandas compatibility range.
3. Add a pure `FactorSpec` and differential test for each migrated output.
4. Migrate parameterized families using data-driven specs.
5. Keep expression, cross-sectional, financial, and PIT semantics in explicit
   provider inputs; use `validate_point_in_time` at the provider boundary and no
   factor function may perform I/O.
6. Run `python tools/check_architecture.py` in CI to reject new `FactorBase` or
   `compute_batch` implementations.

For numerical baselines against the untouched source, run
`tools/differential_legacy.py` with the old repository on `PYTHONPATH`. The new
wheel itself does not import the old package.
