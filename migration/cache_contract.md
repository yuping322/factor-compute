# Cache and output compatibility contract

- A factor output is a wide `date × symbol` panel internally and a long
  `MultiIndex(date, symbol)` frame at the business API boundary.
- Canonical output column names are the frozen factor names in
  `legacy_manifest.json`; aliases affect lookup only and never rename stored
  columns.
- A corrected formula receives a new versioned name. Existing Parquet columns are
  never restated in place.
- Fundamental/PIT inputs must be disclosure-date filtered by the provider before
  reaching a factor function. Use `validate_point_in_time` for the final cutoff
  assertion.
- Financial names such as `eps_ttm` and `net_debt` are provider-owned PIT fields;
  the factor layer only exposes the frozen field/alias contract and does not
  recompute them from restated statements.
- Missing observations remain `NaN`; factors do not forward-fill or silently
  drop symbols.
