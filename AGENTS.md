# AGENTS.md — factor-compute

## Repository Boundary

`factor-compute` is the **panel-native factor computation shell** backed by `quant-core` (math primitives) and `quant-data-platform` (`qdata`, default data provider via `QDATA_ROOT` / `QDATA_MARKET_DATA_DIR`).

- **Core shell is frozen (Bug-only)**: `execution/`, `catalog/`, `authoring/`, `model.py`, `api.py`, `qdata_provider.py`, and `parquet_tushare_provider.py` only accept bug fixes, OOM/performance fixes, and compatibility fixes.
- **Ongoing code additions**: strictly limited to depositing `factor-evaluation`-admitted factors under `src/factor_compute/factors/` and their corresponding unit tests.
- **No reverse/forbidden dependencies**: never import `analysis_v2`, `qsearch`, `strategy_builder`, `strategy_evaluation`, `factor_portfolio_engine`, or `short_alpha_admission`.
- **Use `quant-core` for rolling/ewm primitives**: do not add local `.rolling()` / `.ewm()` calls in `src/factor_compute/` (enforced by `tools/check_architecture.py`).

## Required Checks Before Push

```bash
python3 tools/check_architecture.py
ruff check src tests
pytest tests/execution/test_pit_truncation.py -v
pytest tests/ -q
```
