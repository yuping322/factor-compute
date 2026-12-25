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
