"""Tests for qdata default provider and switchable fallbacks in run_factors.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from factor_compute.parquet_tushare_provider import (
    CompositePanelProvider,
    ParquetStorePanelProvider,
    TusharePanelProvider,
)


def _load_run_factors():
    root = Path(__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location("run_factors_mod", root / "run_factors.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_default_provider_is_qdata_and_reads_env_vars(monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load_run_factors()
    monkeypatch.delenv("FACTOR_COMPUTE_PROVIDER", raising=False)
    monkeypatch.delenv("QDATA_ROOT", raising=False)
    monkeypatch.setenv("QDATA_MARKET_DATA_DIR", "/tmp/fake_qdata_dir")

    args = mod._build_parser().parse_args(["--start", "2025-01-01", "--end", "2025-01-10"])
    assert args.provider == "qdata"
    assert args.qdata_root == "/tmp/fake_qdata_dir"

    monkeypatch.setenv("QDATA_ROOT", "/tmp/primary_qdata_root")
    args2 = mod._build_parser().parse_args(["--start", "2025-01-01", "--end", "2025-01-10"])
    assert args2.qdata_root == "/tmp/primary_qdata_root"


def test_switchable_fallback_providers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load_run_factors()
    monkeypatch.delenv("FACTOR_COMPUTE_PROVIDER", raising=False)

    args_pq = mod._build_parser().parse_args(
        ["--provider", "parquet", "--parquet-root", str(tmp_path), "--start", "2025-01-01", "--end", "2025-01-10"]
    )
    prov_pq = mod._build_provider(args_pq, ())
    assert isinstance(prov_pq, ParquetStorePanelProvider)

    args_ts = mod._build_parser().parse_args(
        ["--provider", "tushare", "--tushare-token", "dummy-token", "--start", "2025-01-01", "--end", "2025-01-10"]
    )
    prov_ts = mod._build_provider(args_ts, ())
    assert isinstance(prov_ts, TusharePanelProvider)

    args_comp = mod._build_parser().parse_args(
        [
            "--provider", "composite",
            "--parquet-root", str(tmp_path),
            "--tushare-token", "dummy-token",
            "--start", "2025-01-01",
            "--end", "2025-01-10",
        ]
    )
    prov_comp = mod._build_provider(args_comp, ())
    assert isinstance(prov_comp, CompositePanelProvider)


def test_panel_cache_slices_per_factor_lookback() -> None:
    import pandas as pd

    mod = _load_run_factors()
    dates = pd.date_range("2025-01-01", periods=20)
    full = pd.DataFrame({"A": range(20)}, index=dates)
    load_calls: list[tuple[str, str, str, int]] = []

    class FakeProvider:
        def load(self, reference: str, start: str, end: str, lookback: int) -> pd.DataFrame:
            load_calls.append((reference, start, end, lookback))
            return full

    cache = mod._PanelCache(FakeProvider(), {"daily.close": 10}, "2025-01-11", "2025-01-15")
    # First call loads once at max lookback (10), returns 5 warmup bars + eval window.
    s5 = cache("daily.close", "2025-01-11", "2025-01-15", 5)
    assert s5.index[0] == pd.Timestamp("2025-01-06")
    assert s5.index[-1] == pd.Timestamp("2025-01-15")
    assert len(s5) == 10
    # Second call reuses cache and slices to 0 warmup bars.
    s0 = cache("daily.close", "2025-01-11", "2025-01-15", 0)
    assert s0.index[0] == pd.Timestamp("2025-01-11")
    assert s0.index[-1] == pd.Timestamp("2025-01-15")
    assert len(s0) == 5
    # Third call reuses cache and slices to 10 warmup bars.
    s10 = cache("daily.close", "2025-01-11", "2025-01-15", 10)
    assert s10.index[0] == pd.Timestamp("2025-01-01")
    assert s10.index[-1] == pd.Timestamp("2025-01-15")
    assert len(s10) == 15
    assert load_calls == [("daily.close", "2025-01-11", "2025-01-15", 10)]


def test_cli_all_and_all_supported_skip_unmapped(monkeypatch: pytest.MonkeyPatch) -> None:
    import pandas as pd

    mod = _load_run_factors()
    dates = pd.date_range("2025-01-01", periods=10)
    panel = pd.DataFrame({"000001.SZ": range(10)}, index=dates)

    class FakeProvider:
        supported_references = ("daily.close",)
        snapshot_id = "fake"

        def load(self, reference: str, start: str, end: str, lookback: int) -> pd.DataFrame:
            return panel

    monkeypatch.setattr(mod, "_build_provider", lambda args, symbols: FakeProvider())

    # --all-supported skips unmapped factors and exits 0.
    args_sup = mod._build_parser().parse_args(
        ["--start", "2025-01-06", "--end", "2025-01-10", "--all-supported"]
    )
    assert mod.run(args_sup) == 0

    # --all reports skipped unmapped factors and exits 1 without --allow-partial.
    args_all = mod._build_parser().parse_args(
        ["--start", "2025-01-06", "--end", "2025-01-10", "--all"]
    )
    assert mod.run(args_all) == 1

    # --all with --allow-partial exits 0.
    args_partial = mod._build_parser().parse_args(
        ["--start", "2025-01-06", "--end", "2025-01-10", "--all", "--allow-partial"]
    )
    assert mod.run(args_partial) == 0


def test_tushare_token_help_recommends_env_var() -> None:
    mod = _load_run_factors()
    help_text = mod._build_parser().format_help()
    assert "TUSHARE_TOKEN" in help_text
    assert "process lists" in help_text
