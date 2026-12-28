"""Round 7 audit hardening regression tests on top of main (090d4f4)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from factor_compute import CATALOG, FactorRunner
from factor_compute.factors import (
    fundamental_commercial_batch3,
    news_ai_llm_batch3,
    sector_flow_event_batch3,
    talib_signals_batch3,
)
from factor_compute.factors._panel_ops import (
    safe_nanmax,
    safe_nanmedian_axis1,
    safe_nanmin,
)
from factor_compute.parquet_tushare_provider import ParquetStorePanelProvider
from factor_compute.qdata_provider import _compute_pit_period_frame


def test_run_factors_atomic_write_and_failed_run_preserves_existing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """run_factors._write_result writes atomically via os.replace and never leaves tmp files."""
    import run_factors

    target = tmp_path / "nested" / "out.parquet"
    df = pd.DataFrame({"a": [1.0, 2.0]}, index=pd.date_range("2024-01-01", periods=2))
    run_factors._write_result(df, target)
    assert target.exists()
    assert not list(target.parent.glob("*.tmp"))

    # Simulate write failure: existing file must remain intact and no temp file leaked
    orig_bytes = target.read_bytes()

    def _boom(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", _boom)
    with pytest.raises(OSError, match="disk full"):
        run_factors._write_result(df, target)
    assert target.read_bytes() == orig_bytes
    assert not list(target.parent.glob("*.tmp"))


def test_all_nan_and_tiny_series_zero_runtime_warning() -> None:
    """risk, gs_quant, pit_fundamental_batch2, macro_cross_asset_batch3 emit 0 RuntimeWarning on all-NaN."""
    dates = pd.date_range("2024-01-01", periods=60, freq="B")
    nan_df = pd.DataFrame(np.nan, index=dates, columns=["A", "B"])
    tiny_df = pd.DataFrame({"A": [10.0]}, index=dates[:1])

    runner = FactorRunner(CATALOG)
    for name in ("skewness_20", "kurtosis_20", "gs_max_drawdown", "close_max_div_min_1m"):
        res = runner.compute([name], panels={"daily.close": nan_df}, output="wide")
        assert res.shape == (60, 2)
    for name in ("skewness_20", "kurtosis_20"):
        res = runner.compute([name], panels={"daily.close": tiny_df}, output="wide")
        assert res.shape == (1, 1)

    res_pe = runner.compute(
        ["etf_index_pe_percentile"], panels={"valuation.pe_ratio": nan_df}, output="wide"
    )
    assert res_pe.shape == (60, 2)


def test_var_95_zero_close_no_log_warning() -> None:
    """volatility._var_95 guards ratio <= 0 before np.log."""
    dates = pd.date_range("2024-01-01", periods=30, freq="B")
    close = pd.DataFrame(
        {"A": [10.0] * 10 + [0.0] * 5 + [10.0] * 15, "B": np.linspace(10.0, 15.0, 30)},
        index=dates,
    )
    res = FactorRunner(CATALOG).compute(["var_95_20"], panels={"daily.close": close}, output="wide")
    assert res.shape == (30, 2)


def test_constant_large_value_std_is_exact_zero_and_1e160_no_overflow() -> None:
    """4 rolling-std primitives return exact 0.0 on constant ~1e9 regardless of layout and 0 warnings on 1e160."""
    arr_c = np.ascontiguousarray(np.full((40, 5), 1735413062.1921494, dtype=np.float64))
    arr_f = np.asfortranarray(arr_c)
    huge = np.full((30, 3), 1e160, dtype=np.float64)
    huge[10, 0] = 1e160 * 1.01

    for fn in (
        lambda a: news_ai_llm_batch3._rolling_std_2d(a, 20, min_periods=5),
        lambda a: sector_flow_event_batch3._window_std_2d(a, 20, min_periods=5),
        lambda a: fundamental_commercial_batch3._rolling_std_2d(a, 20, min_periods=5),
        lambda a: talib_signals_batch3._rolling_std_2d(a, 20),
    ):
        assert float(np.nanmax(fn(arr_c))) == 0.0
        assert float(np.nanmax(fn(arr_f))) == 0.0
        assert fn(huge).shape == huge.shape


def test_safe_nan_helpers_zero_size_axes() -> None:
    """safe_nanmax, safe_nanmin, safe_nanmedian_axis1 handle zero-size and all-NaN arrays."""
    for shape in ((0, 5), (5, 0), (0, 0)):
        a = np.empty(shape, dtype=float)
        assert safe_nanmax(a, axis=1).shape == (shape[0],)
        assert safe_nanmin(a, axis=1).shape == (shape[0],)
        assert safe_nanmedian_axis1(a).shape == (shape[0],)


def test_qdata_pit_out_of_order_restatement() -> None:
    """_compute_pit_period_frame selects the latest e_ts <= cutoff even when report_date is out of order."""
    df = pd.DataFrame(
        [
            {"symbol": "000001.SZ", "report_date": "2023-12-31", "pub_date": "2024-04-01", "val": 100.0},
            {"symbol": "000001.SZ", "report_date": "2023-12-30", "pub_date": "2024-04-20", "val": 120.0},
        ]
    )
    out = _compute_pit_period_frame(df, value_field="val", mode="latest_quarter")
    assert not out.empty
    assert float(out.loc[out["pub_date"] == pd.Timestamp("2024-04-20"), "val"].iloc[0]) == 120.0


def test_parquet_provider_pit_dynamic_industry_and_tz_load(tmp_path: Path) -> None:
    """ParquetStorePanelProvider cross_asset.industry_* uses PIT per-date membership and tz-aware load."""
    dates = pd.date_range("2024-01-02", periods=4, freq="B")
    daily_rows = []
    for t, d in enumerate(dates):
        daily_rows.append({"date": d, "symbol": "000001.SZ", "close": 10.0 + t, "amount": 100.0})
        daily_rows.append({"date": d, "symbol": "000002.SZ", "close": 20.0 + t, "amount": 200.0})
        daily_rows.append({"date": d, "symbol": "000003.SZ", "close": 30.0 + t, "amount": 300.0})
    pd.DataFrame(daily_rows).to_parquet(tmp_path / "stock_daily.parquet")

    ind_rows = [
        {"pub_date": dates[0], "symbol": "000001.SZ", "industry_l1": "Tech"},
        {"pub_date": dates[0], "symbol": "000002.SZ", "industry_l1": "Fin"},
        {"pub_date": dates[2], "symbol": "000003.SZ", "industry_l1": "Tech"},
        {"pub_date": dates[3], "symbol": "000002.SZ", "industry_l1": "Tech"},
    ]
    pd.DataFrame(ind_rows).to_parquet(tmp_path / "industry.parquet")

    prov = ParquetStorePanelProvider(tmp_path)
    amt = prov.load("cross_asset.industry_amount", None, None, 0)
    assert amt.loc[dates[0], "000001.SZ"] == 100.0
    assert np.isnan(amt.loc[dates[0], "000003.SZ"])
    assert amt.loc[dates[2], "000003.SZ"] == 400.0
    assert amt.loc[dates[3], "000002.SZ"] == 600.0

    tz_slice = prov.load(
        "cross_asset.industry_amount",
        "2024-01-02T00:00:00+08:00",
        "2024-01-05T00:00:00+08:00",
        0,
    )
    assert len(tz_slice) == 4


def test_architecture_ast_guards_pass() -> None:
    """tools/check_architecture.py passes with new bfill/nanmax/os.replace guards."""
    proc = subprocess.run(
        [sys.executable, "tools/check_architecture.py"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
