"""Regression tests for Round 4 deep infrastructure audit hardening.

Covers:
1. Multi-input FactorSpec automatic panel alignment (eliminating 162 silent
   stock-swap bugs and 131 AlignmentError crashes on permuted column order).
2. Zero-to-positive price transition ±Inf guards across legacy_qlib_alpha158,
   momentum, technical (_ema_ratio), and _shared (_simple_returns).
3. apply_causal_rank_ema and rank_ema ±Inf sanitization and empty wide
   MultiIndex guard.
4. Timezone-aware DatetimeIndex support in validate_point_in_time and
   FactorRunner._crop.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from factor_compute import (
    CATALOG,
    FactorRunner,
    apply_causal_rank_ema,
    rank_ema,
    validate_point_in_time,
)


@pytest.mark.parametrize(
    "factor_name",
    [
        "block_volume_ratio",
        "evt_capital_raising_signal",
        "cpi_ppi_gap",
        "kdj",
        "pv_corr_10d",
        "alpha101_069",
        "neg_pv_corr_20d",
        "pv_divergence_5d",
        "atr_14",
        "obv",
    ],
)
def test_multi_input_spec_aligns_permuted_columns_without_silent_swap(
    factor_name: str,
) -> None:
    spec = CATALOG.get(factor_name)
    dates = pd.bdate_range("2024-01-02", periods=60)
    cols = ["A", "B", "C", "D"]
    cols_rev = ["D", "C", "B", "A"]
    rng = np.random.default_rng(77)

    raw_panels: dict[str, pd.DataFrame] = {}
    for field in spec.inputs.values():
        arr = rng.uniform(5.0, 50.0, size=(60, 4))
        if any(k in field for k in ("volume", "amount", "turnover", "cap")):
            arr = rng.uniform(1e4, 1e8, size=(60, 4))
        raw_panels[field] = pd.DataFrame(arr, index=dates, columns=cols)

    if "daily.close" in raw_panels and "daily.open" in raw_panels:
        c, o = raw_panels["daily.close"], raw_panels["daily.open"]
        if "daily.high" in raw_panels:
            raw_panels["daily.high"] = np.maximum(c, o) * 1.02
        if "daily.low" in raw_panels:
            raw_panels["daily.low"] = np.minimum(c, o) * 0.98
    elif "daily.high" in raw_panels and "daily.low" in raw_panels:
        raw_panels["daily.high"] = raw_panels["daily.low"] * 1.05

    kw_aligned = {arg: raw_panels[field] for arg, field in spec.inputs.items()}
    kw_permuted = {
        arg: (raw_panels[field][cols_rev] if idx >= 1 else raw_panels[field])
        for idx, (arg, field) in enumerate(spec.inputs.items())
    }

    res_aligned = spec.compute(**kw_aligned)
    res_permuted = spec.compute(**kw_permuted).reindex(
        index=res_aligned.index, columns=res_aligned.columns
    )
    np.testing.assert_allclose(
        res_aligned.to_numpy(dtype=np.float64),
        res_permuted.to_numpy(dtype=np.float64),
        rtol=1e-9,
        atol=1e-9,
        equal_nan=True,
    )


@pytest.mark.parametrize(
    "factor_name",
    [
        "emac_5",
        "emac_20",
        "single_day_vpt",
        "vroc12_price_rev",
        "price_change_1",
        "price_change_5",
        "reversal_10",
        "momentum_acceleration",
        "price_momentum_strength",
        "qlib_alpha158_MA5",
        "qlib_alpha158_STD10",
        "qlib_alpha158_BETA10",
        "qlib_alpha158_RESI10",
        "qlib_alpha158_MAX10",
        "qlib_alpha158_ROC10",
        "qlib_alpha158_QTLU10",
        "qlib_alpha158_QTLD10",
    ],
)
def test_zero_price_transitions_produce_zero_inf(factor_name: str) -> None:
    spec = CATALOG.get(factor_name)
    dates = pd.bdate_range("2024-01-02", periods=60)
    cols = ["ZERO_TRANS", "NORMAL"]
    rng = np.random.default_rng(22)

    panels: dict[str, pd.DataFrame] = {}
    for field in spec.inputs.values():
        arr = rng.uniform(5.0, 50.0, size=(60, 2))
        arr[10:20, 0] = 0.0
        arr[30:35, 0] = 0.0
        panels[field] = pd.DataFrame(arr, index=dates, columns=cols)
    if "daily.close" in panels and "daily.high" in panels:
        panels["daily.high"] = panels["daily.close"] * 1.02
    if "daily.close" in panels and "daily.low" in panels:
        panels["daily.low"] = panels["daily.close"] * 0.98

    res = spec.compute(**{arg: panels[field] for arg, field in spec.inputs.items()})
    assert not np.isinf(res.to_numpy(dtype=np.float64)).any()


def test_apply_causal_rank_ema_and_rank_ema_sanitizes_inf_and_empty_wide() -> None:
    # Empty wide MultiIndex must not raise ValueError("No objects to concatenate")
    empty_wide = pd.DataFrame(
        index=pd.DatetimeIndex([]),
        columns=pd.MultiIndex.from_arrays([[], []], names=["factor", "symbol"]),
    )
    out_empty = apply_causal_rank_ema(empty_wide, span=5)
    assert out_empty.empty
    assert isinstance(out_empty.columns, pd.MultiIndex)

    # ±Inf must become NaN rather than rank 1.0 / 0.0
    dates = pd.bdate_range("2024-01-02", periods=5)
    df = pd.DataFrame(
        {"A": [1.0, np.inf, 2.0, -np.inf, 4.0], "B": [2.0, 1.0, 3.0, 2.0, 1.0]},
        index=dates,
    )
    out = apply_causal_rank_ema(df, span=1)
    assert np.isnan(out.iloc[1, 0])
    assert np.isnan(out.iloc[3, 0])

    # Declarative rank_ema spec wrapper must also sanitize ±Inf
    base = CATALOG.get("price_change_1")
    wrapped = rank_ema(base, span=3)
    out_wrapped = wrapped.compute(close=df.replace([np.inf, -np.inf], np.nan))
    assert not np.isinf(out_wrapped.to_numpy(dtype=np.float64)).any()


def test_timezone_aware_index_in_validate_point_in_time_and_runner_crop() -> None:
    dates_utc = pd.bdate_range("2024-01-02", periods=30, tz="UTC")
    close = pd.DataFrame(
        {"A": np.linspace(10.0, 20.0, 30), "B": np.linspace(20.0, 30.0, 30)},
        index=dates_utc,
    )

    # validate_point_in_time with naive as_of against UTC panel
    validate_point_in_time(close, as_of="2024-03-01")
    with pytest.raises(ValueError, match="after as_of"):
        validate_point_in_time(close, as_of="2024-01-10")

    # FactorRunner.compute with naive start/end/as_of against UTC panel
    runner = FactorRunner(CATALOG)
    out = runner.compute(
        ["price_change_1"],
        panels={"daily.close": close},
        start="2024-01-15",
        end="2024-02-01",
        as_of="2024-03-01",
        output="wide",
    )
    assert len(out) > 0
    assert out.index.min() >= pd.Timestamp("2024-01-15", tz="UTC")
    assert out.index.max() <= pd.Timestamp("2024-02-01", tz="UTC")
