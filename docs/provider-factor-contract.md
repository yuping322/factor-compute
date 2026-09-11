# Provider-backed factor contract

Some legacy registrations depend on news, macro, minute bars, external research,
or optional TA-Lib/strategy services. They are active in the canonical catalog,
but their calculation is owned by an upstream provider rather than by the pure
quant-core factor layer.

The business API remains the same:

```python
get_factors(
    ["alpha191_023", "news_sentiment"],
    panels={
        "provider.alpha191_023": alpha_panel,
        "provider.news_sentiment": news_panel,
    },
)
```

`provider.<canonical_name>` must be a date×symbol `DataFrame`, already aligned to
the provider's point-in-time and publication-time rules. The runner performs no
I/O and only validates, crops, filters symbols, and returns the long business
frame. Providers must version their calculation and maintain a differential
fixture against the frozen legacy output before promotion.

Pure OHLCV, expression, cross-sectional, and financial formulas remain ordinary
`FactorSpec` functions backed by quant-core. This boundary prevents external
clients and optional dependencies from leaking into the canonical factor layer.
