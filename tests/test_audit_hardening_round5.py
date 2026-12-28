"""Round 5 deep adversarial audit regression tests (FC-R5-01 through FC-R5-04)."""

from __future__ import annotations

import gc
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from factor_compute.api import get_factors
from factor_compute.catalog import CATALOG
from factor_compute.execution.validation import coerce_output
from factor_compute.factors._panel_ops import compute_chip_panels


def _make_ohlcv_panel(
    n_rows: int = 160,
    n_cols: int = 4,
    *,
    seed: int = 2026,
    tz: str | None = None,
) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-02", periods=n_rows, freq="B", tz=tz)
    cols = [f"S{i:03d}" for i in range(n_cols)]
    close = pd.DataFrame(
        20.0 + np.cumsum(rng.normal(0.0, 0.35, (n_rows, n_cols)), axis=0),
        index=idx,
        columns=cols,
    ).clip(lower=1.0)
    high = close + rng.uniform(0.1, 0.7, (n_rows, n_cols))
    low = (close - rng.uniform(0.1, 0.7, (n_rows, n_cols))).clip(lower=0.1)
    open_ = close + rng.normal(0.0, 0.08, (n_rows, n_cols))
    volume = pd.DataFrame(rng.uniform(1e4, 1e6, (n_rows, n_cols)), index=idx, columns=cols)
    turnover = pd.DataFrame(rng.uniform(0.01, 0.08, (n_rows, n_cols)), index=idx, columns=cols)
    return {
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "volume": volume,
        "turnover": turnover,
    }


# ---------------------------------------------------------------------------
# FC-R5-01: PIT-causal turnover scale normalization & safe chip cache
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("factor_name", ["chip_asr", "chip_cyqk_c", "chip_ckdw", "chip_prp"])
def test_fc_r5_01_chip_factors_strictly_pit_causal_when_future_turnover_regime_shifts(
    factor_name: str,
) -> None:
    """Future turnover > 0.5 must never retroactively rescale historical chip factors."""
    panel = _make_ohlcv_panel(n_rows=80, n_cols=3, seed=101)
    # Early regime <= 0.5 (fractional), future regime jumps to 3.0 (would flip full-sample median > 0.5)
    tr = panel["turnover"].copy()
    tr.iloc[:30] = 0.04
    tr.iloc[30:] = 3.0
    panel["turnover"] = tr

    spec = CATALOG.get(factor_name)
    t_cut = 30
    full_out = spec.compute(
        close=panel["close"],
        high=panel["high"],
        low=panel["low"],
        turnover=panel["turnover"],
    )
    trunc_out = spec.compute(
        close=panel["close"].iloc[:t_cut],
        high=panel["high"].iloc[:t_cut],
        low=panel["low"].iloc[:t_cut],
        turnover=panel["turnover"].iloc[:t_cut],
    )
    np.testing.assert_allclose(
        full_out.iloc[t_cut - 1].to_numpy(dtype=float),
        trunc_out.iloc[-1].to_numpy(dtype=float),
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )


def test_fc_r5_01_cgo_strictly_pit_causal_when_future_turnover_regime_shifts() -> None:
    """Future turnover > 0.5 must never retroactively rescale historical CGO values."""
    panel = _make_ohlcv_panel(n_rows=200, n_cols=3, seed=102)
    tr = panel["turnover"].copy()
    tr.iloc[:130] = 0.03
    tr.iloc[130:] = 4.0
    panel["turnover"] = tr

    spec = CATALOG.get("cgo")
    t_cut = 130
    full_out = spec.compute(close=panel["close"], turnover_rate=panel["turnover"])
    trunc_out = spec.compute(
        close=panel["close"].iloc[:t_cut],
        turnover_rate=panel["turnover"].iloc[:t_cut],
    )
    np.testing.assert_allclose(
        full_out.iloc[t_cut - 1].to_numpy(dtype=float),
        trunc_out.iloc[-1].to_numpy(dtype=float),
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )


def test_fc_r5_01_chip_cache_defensive_copy_and_no_stale_id_reuse() -> None:
    """Mutating returned chip panels must not corrupt cache; distinct panels never collide."""
    p1 = _make_ohlcv_panel(n_rows=40, n_cols=2, seed=201)
    res1 = compute_chip_panels(p1["close"], p1["high"], p1["low"], p1["turnover"])
    expected_asr = res1["chip_asr"].copy()
    # Mutate returned DataFrame in place
    res1["chip_asr"].iloc[:, :] = -999.0

    res1_again = compute_chip_panels(p1["close"], p1["high"], p1["low"], p1["turnover"])
    pd.testing.assert_frame_equal(res1_again["chip_asr"], expected_asr)

    # Distinct data with identical shape and index must produce distinct outputs even after GC
    p2 = _make_ohlcv_panel(n_rows=40, n_cols=2, seed=999)
    del p1
    gc.collect()
    res2 = compute_chip_panels(p2["close"], p2["high"], p2["low"], p2["turnover"])
    assert not np.allclose(
        res2["chip_asr"].to_numpy(dtype=float),
        expected_asr.to_numpy(dtype=float),
        equal_nan=True,
    )


# ---------------------------------------------------------------------------
# FC-R5-02: Nullable Float64/Int64 & all-None object DataFrames + coerce_output
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "factor_name",
    ["alpha191_048", "alpha191_010", "kdj_k", "WILLR14", "raw_finance_indicators_bps", "MOM5"],
)
def test_fc_r5_02_nullable_float64_matches_numpy_float64(factor_name: str) -> None:
    """Pandas nullable Float64 inputs with pd.NA must not crash and must match float64."""
    panel = _make_ohlcv_panel(n_rows=50, n_cols=3, seed=303)
    spec = CATALOG.get(factor_name)

    def _build_inputs(nullable: bool) -> dict[str, pd.DataFrame]:
        out: dict[str, pd.DataFrame] = {}
        for arg, ref in spec.inputs.items():
            short = ref.split(".")[-1]
            df = panel.get(short, panel["close"]).copy()
            df.iloc[10:12, 1] = np.nan
            if nullable:
                df = df.astype("Float64")
            out[arg] = df
        return out

    out_f64 = spec.compute(**_build_inputs(nullable=False))
    out_ext = spec.compute(**_build_inputs(nullable=True))
    assert isinstance(out_f64, pd.DataFrame) and isinstance(out_ext, pd.DataFrame)
    np.testing.assert_allclose(
        out_f64.to_numpy(dtype=float, na_value=np.nan),
        out_ext.to_numpy(dtype=float, na_value=np.nan),
        rtol=1e-10,
        atol=1e-10,
        equal_nan=True,
    )


@pytest.mark.parametrize("factor_name", ["DSRI", "alpha101_002", "alpha101_024", "roc_10"])
def test_fc_r5_02_all_none_object_dataframe_does_not_crash(factor_name: str) -> None:
    """All-None object-dtype panels (empty Parquet/CSV columns) must return NaN without crashing."""
    idx = pd.date_range("2024-01-02", periods=30, freq="B")
    cols = ["S000", "S001", "S002"]
    spec = CATALOG.get(factor_name)
    inp = {arg: pd.DataFrame(None, index=idx, columns=cols, dtype=object) for arg in spec.inputs}
    out = spec.compute(**inp)
    assert isinstance(out, pd.DataFrame)
    arr = out.to_numpy(dtype=float, na_value=np.nan)
    assert not np.isinf(arr).any()


def test_fc_r5_02_coerce_output_handles_nullable_float64_with_na_and_inf() -> None:
    """coerce_output must sanitize Inf to NaN on nullable Float64 frames containing pd.NA."""
    idx = pd.date_range("2024-01-02", periods=3, freq="B")
    df = pd.DataFrame(
        {"A": pd.array([1.0, pd.NA, np.inf], dtype="Float64")},
        index=idx,
    )
    out = coerce_output("dummy_factor", df, {"close": df})
    arr = out.to_numpy(dtype=float, na_value=np.nan)
    assert np.isfinite(arr[0, 0]) and arr[0, 0] == 1.0
    assert np.isnan(arr[1, 0])
    assert np.isnan(arr[2, 0])


# ---------------------------------------------------------------------------
# FC-R5-03: Exact lookback warmup sufficiency for all 23 fixed factors
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "factor_name",
    [
        "alpha101_005",
        "alpha101_008",
        "alpha101_012",
        "alpha101_024",
        "alpha101_035",
        "alpha101_049",
        "alpha101_050",
        "alpha101_055",
        "alpha101_058",
        "alpha101_063",
        "alpha101_064",
        "alpha101_065",
        "alpha101_066",
        "alpha191_010",
        "alpha191_120",
        "alpha191_138",
        "high_vol_ret_divergence_20d",
        "low_vol_drift_20d",
        "plrc_6",
        "plrc_12",
        "plrc_24",
        "talib_ADXR_14",
        "talib_ADXR_21",
    ],
)
def test_fc_r5_03_lookback_warmup_produces_finite_value_on_start_date(factor_name: str) -> None:
    """Slicing exactly `spec.lookback` rows before start_date must yield finite values."""
    panel = _make_ohlcv_panel(n_rows=140, n_cols=10, seed=777)
    spec = CATALOG.get(factor_name)
    t_start = 110
    inp_win = {
        arg: panel.get(ref.split(".")[-1], panel["close"]).iloc[t_start - spec.lookback : t_start + 1]
        for arg, ref in spec.inputs.items()
    }
    out_win = spec.compute(**inp_win)
    assert isinstance(out_win, pd.DataFrame)
    last_row = out_win.iloc[-1].to_numpy(dtype=float, na_value=np.nan)
    assert np.isfinite(last_row).any(), f"{factor_name} (lookback={spec.lookback}) all-NaN at start_date"


# ---------------------------------------------------------------------------
# FC-R5-04: Timezone-aware _PanelCache in run_factors.py & api.get_factors as_of
# ---------------------------------------------------------------------------


def test_fc_r5_04_run_factors_panel_cache_supports_tz_aware_index() -> None:
    """run_factors._PanelCache must slice tz-aware DatetimeIndex panels without TypeError."""
    rf_path = Path(__file__).resolve().parents[1] / "run_factors.py"
    spec = importlib.util.spec_from_file_location("run_factors_r5_test", rf_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    panel = _make_ohlcv_panel(n_rows=20, n_cols=2, seed=606, tz="Asia/Shanghai")["close"]

    class _StubProvider:
        def load(self, reference: str, start: str | None, end: str | None, lookback: int) -> pd.DataFrame:
            return panel

    cache = mod._PanelCache(_StubProvider(), {"daily.close": 5}, "2024-01-15", "2024-01-25")
    sliced = cache("daily.close", "2024-01-15", "2024-01-25", 5)
    assert isinstance(sliced, pd.DataFrame)
    assert not sliced.empty
    assert sliced.index.max() <= pd.Timestamp("2024-01-25", tz="Asia/Shanghai")


def test_fc_r5_04_api_get_factors_forwards_as_of_pit_cutoff() -> None:
    """api.get_factors must enforce the optional as_of PIT cutoff via FactorRunner."""
    panel = _make_ohlcv_panel(n_rows=20, n_cols=2, seed=707)
    last_date = panel["close"].index[-1].strftime("%Y-%m-%d")
    earlier_date = panel["close"].index[10].strftime("%Y-%m-%d")

    ok = get_factors("MA5", panels={"daily.close": panel["close"]}, as_of=last_date)
    assert isinstance(ok, pd.DataFrame) and not ok.empty

    with pytest.raises(ValueError, match="after as_of"):
        get_factors("MA5", panels={"daily.close": panel["close"]}, as_of=earlier_date)
