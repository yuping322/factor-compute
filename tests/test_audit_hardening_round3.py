"""Regression tests for Round 3 infrastructure audit hardening.

Covers:
1. Constant-with-NaN rolling correlation ±Inf blowup & silent rank corruption
   across expression, legacy TA-Lib, production, and sentiment wrappers.
2. Zero-price division guard in defense sentiment / Amihud helpers.
3. Empty (0-row) panel IndexError guards across liquidity beta, OBV, TRANGE,
   and Wilder DM/DI/DX/ADX/ADXR factors.
4. Elimination of All-NaN slice RuntimeWarning in Barra cumulative_range.
5. Architecture guardrail enforcement of quant-core release-tag pin.
6. Rolling quantile boundary & chunked-vs-full equivalence in
   intraday_composite_batch3.
7. Non-slimming catalog count (2,913) and caller DataFrame immutability.
"""

from __future__ import annotations

import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from factor_compute import CATALOG, list_factors
from factor_compute.authoring import expressions as expr_mod
from factor_compute.factors import (
    intraday_composite_batch3 as icb3,
)
from factor_compute.factors import (
    legacy_talib,
    production,
    sentiment,
)


def _constant_with_nan_pair() -> tuple[pd.DataFrame, pd.DataFrame]:
    dates = pd.bdate_range("2024-01-02", periods=65)
    cols = ["A", "B", "C"]
    x_arr = np.full((65, 3), 0.6666666666666666, dtype=np.float64)
    x_arr[20, :] = np.nan
    x_arr[23, 0] = 1.0
    x_arr[24, 0] = 1.0
    y_arr = np.full((65, 3), 0.6666666666666666, dtype=np.float64)
    y_arr[20, :] = np.nan
    return (
        pd.DataFrame(x_arr, index=dates, columns=cols),
        pd.DataFrame(y_arr, index=dates, columns=cols),
    )


def test_ts_corr_wrappers_no_inf_or_rank_corruption_on_constant_with_nan() -> None:
    df_x, df_y = _constant_with_nan_pair()

    # Expression _ts_corr
    res_expr = expr_mod._ts_corr(df_x, df_y, 10)
    assert not np.isinf(res_expr.to_numpy(dtype=np.float64)).any()
    assert res_expr.iloc[23, 0] != res_expr.iloc[23, 0]  # NaN, not ±Inf

    # Legacy TA-Lib _talib_correl
    res_correl = legacy_talib._talib_correl(df_x, df_y, window=10)
    assert not np.isinf(res_correl.to_numpy(dtype=np.float64)).any()

    # Production correlation-ranked factors: undefined corr becomes NaN -> neutral 0.5 (not ±Inf extreme 0.0/1.0)
    res_pv = production._prod_pv_neg_corr(df_x, df_y)
    assert not np.isinf(res_pv.to_numpy(dtype=np.float64)).any()
    assert res_pv.iloc[23, 0] == pytest.approx(0.5)

    # Alpha191_001 and Alpha191_105 on zero-price/constant/suspended panel
    dates = pd.bdate_range("2024-01-02", periods=60)
    cols = ["ZERO_PV", "CONST_P", "SUSPENDED", "NORMAL"]
    rng = np.random.default_rng(42)
    open_arr = rng.uniform(5.0, 50.0, size=(60, 4))
    close_arr = rng.uniform(5.0, 50.0, size=(60, 4))
    vol_arr = rng.uniform(1e4, 1e8, size=(60, 4))
    open_arr[:, 0] = 0.0
    close_arr[:, 0] = 0.0
    vol_arr[:, 0] = 0.0
    open_arr[:, 1] = 10.0
    close_arr[:, 1] = 10.0
    vol_arr[:, 1] = 10.0
    open_arr[20:35, 2] = np.nan
    close_arr[20:35, 2] = np.nan
    vol_arr[20:35, 2] = np.nan
    for arr in (open_arr, close_arr, vol_arr):
        arr[[0, 30, -1], :] = np.nan

    o = pd.DataFrame(open_arr, index=dates, columns=cols)
    c = pd.DataFrame(close_arr, index=dates, columns=cols)
    v = pd.DataFrame(vol_arr, index=dates, columns=cols)

    r001 = CATALOG.get("alpha191_001").compute(open=o, close=c, volume=v)
    r105 = CATALOG.get("alpha191_105").compute(open=o, volume=v)
    assert not np.isinf(r001.to_numpy(dtype=np.float64)).any()
    assert not np.isinf(r105.to_numpy(dtype=np.float64)).any()


def test_defense_amihud_and_turnover_price_corr_zero_price_no_inf() -> None:
    dates = pd.bdate_range("2024-01-02", periods=35)
    cols = ["ZERO_PREV", "NORMAL"]
    close = pd.DataFrame(
        [[0.0 if i < 10 else 10.0, 10.0 + 0.1 * i] for i in range(35)],
        index=dates,
        columns=cols,
    )
    amount = pd.DataFrame(np.full((35, 2), 1e6), index=dates, columns=cols)
    turnover = pd.DataFrame(np.full((35, 2), 0.05), index=dates, columns=cols)

    amihud = sentiment._defense_amihud(close, amount)
    tpc = sentiment._defense_turnover_price_corr(close, turnover)
    assert not np.isinf(amihud.to_numpy(dtype=np.float64)).any()
    assert not np.isinf(tpc.to_numpy(dtype=np.float64)).any()


@pytest.mark.parametrize(
    "factor_name",
    [
        "liquidity_liq_beta_60",
        "liquidity_liq_beta_120",
        "obv",
        "obv_slope",
        "talib_OBV",
        "talib_TRANGE",
        "talib_PLUS_DM_14",
        "talib_MINUS_DM_14",
        "talib_PLUS_DI_14",
        "talib_MINUS_DI_14",
        "talib_DX_14",
        "talib_ADX_14",
        "talib_ADXR_14",
    ],
)
def test_empty_0row_panel_zero_crashes(factor_name: str) -> None:
    spec = CATALOG.get(factor_name)
    empty_idx = pd.DatetimeIndex([])
    cols = ["000001.SZ", "000002.SZ"]
    kwargs = {
        arg: pd.DataFrame(np.empty((0, 2), dtype=np.float64), index=empty_idx, columns=cols)
        for arg in spec.inputs
    }
    res = spec.compute(**kwargs)
    assert isinstance(res, pd.DataFrame)
    assert res.shape == (0, 2)


def test_cumulative_range_no_all_nan_runtime_warning() -> None:
    dates = pd.bdate_range("2024-01-02", periods=30)
    close = pd.DataFrame(np.nan, index=dates, columns=["A", "B"])
    spec = CATALOG.get("cumulative_range")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = spec.compute(close=close)
    assert not any("All-NaN slice" in str(w.message) for w in caught)
    assert out.isna().all().all()


def test_rolling_quantile_2d_and_chunked_equivalence(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(123)
    arr = rng.normal(10.0, 2.0, size=(35, 4))
    arr[6:12, 1] = np.nan
    arr[18, :] = np.nan
    df = pd.DataFrame(arr)

    for q in (0.05, 0.5, 0.95):
        got = icb3._rolling_quantile_arr(arr, window=20, q=q, min_periods=10)
        ref = df.rolling(20, min_periods=10).quantile(q).to_numpy(dtype=np.float64)
        np.testing.assert_allclose(got, ref, rtol=1e-10, atol=1e-10, equal_nan=True)

    monkeypatch.setattr(icb3, "_batch3_chunk_size", lambda *a, **kw: 1)
    r_chunked = icb3._rolling_mean_arr(arr, window=10, min_periods=5)
    monkeypatch.setattr(icb3, "_batch3_chunk_size", lambda *a, **kw: 100000)
    r_full = icb3._rolling_mean_arr(arr, window=10, min_periods=5)
    np.testing.assert_allclose(r_chunked, r_full, rtol=1e-12, atol=1e-12, equal_nan=True)


def test_check_architecture_script_passes_with_quant_core_pin() -> None:
    repo_root = Path(__file__).parents[1]
    proc = subprocess.run(
        [sys.executable, str(repo_root / "tools" / "check_architecture.py")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_non_slimming_catalog_count_and_no_input_mutation() -> None:
    assert len(list_factors()) == 2913
    dates = pd.bdate_range("2024-01-02", periods=30)
    cols = ["A", "B", "C"]
    rng = np.random.default_rng(7)
    close = pd.DataFrame(rng.uniform(10.0, 20.0, size=(30, 3)), index=dates, columns=cols)
    volume = pd.DataFrame(rng.uniform(1e5, 1e7, size=(30, 3)), index=dates, columns=cols)
    close_before = close.copy(deep=True)
    volume_before = volume.copy(deep=True)

    _ = CATALOG.get("alpha191_105").compute(open=close, volume=volume)
    pd.testing.assert_frame_equal(close, close_before)
    pd.testing.assert_frame_equal(volume, volume_before)
