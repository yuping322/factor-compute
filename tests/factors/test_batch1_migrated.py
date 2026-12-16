"""Tests for Batch 1 pure panel factor migrations and causal rank EMA smoothing."""

from __future__ import annotations

import numpy as np
import pytest

from factor_compute import CATALOG, apply_causal_rank_ema, get_factors, migration_report
from tests.execution.test_pit_truncation import BATCH1_FACTORS
from tools._synthetic_panels import synthetic_panels


@pytest.fixture(scope="module")
def panels():
    return synthetic_panels()


def test_batch1_all_upgraded_from_provider_to_pure() -> None:
    for name in BATCH1_FACTORS:
        spec = CATALOG.get(name)
        assert spec.status == "active"
        assert spec.category != "provider", f"{name} is still a provider stub"

    rep = migration_report()
    assert rep["pending_specs"] == 0
    assert rep["pure_specs"] >= 1757


@pytest.mark.parametrize(
    ("alias", "canonical"),
    [
        ("IDIOSYNCRATIC_SKEWNESS_60", "idiosyncratic_skewness_60"),
        ("DOWNSIDE_BETA_252", "downside_beta_252"),
        ("ROLL_SPREAD", "roll_spread"),
        ("SMART_MONEY_Q", "smart_money_q"),
        ("CGO_120", "cgo_120"),
        ("ASR", "chip_asr"),
        ("CYQK_C", "chip_cyqk_c"),
        ("CKDW", "chip_ckdw"),
        ("PRP", "chip_prp"),
        ("ADR", "adv_decl_ratio"),
        ("TRIN", "trin"),
        ("MCCLELLAN_OSC", "mcclellan_osc"),
        ("VPIN_10", "defense_vpin_10"),
    ],
)
def test_batch1_legacy_aliases_preserved(alias: str, canonical: str) -> None:
    assert CATALOG.get(alias).name == canonical


def test_batch1_all_compute_finite_values(panels) -> None:
    wide = get_factors(list(BATCH1_FACTORS), panels=panels, output="wide")
    for name in BATCH1_FACTORS:
        sub = wide[name]
        finite_cnt = int(np.isfinite(sub.to_numpy(dtype=np.float64)).sum())
        assert finite_cnt > 50, f"{name} produced too few finite values ({finite_cnt})"


def test_causal_rank_ema_reduces_turnover_and_preserves_layouts(panels) -> None:
    wide = get_factors(["smart_money_5d", "defense_vpin_5"], panels=panels, output="wide")
    sm_wide = apply_causal_rank_ema(wide, span=20)
    assert list(sm_wide.columns) == list(wide.columns)
    assert len(sm_wide.index) == len(wide.index)

    # Check rank-change volatility drops substantially after EMA20
    raw_rank = wide["smart_money_5d"].rank(axis=1, pct=True)
    raw_step = float(np.nanmean(np.abs(raw_rank.diff().to_numpy(dtype=np.float64))))
    sm_step = float(np.nanmean(np.abs(sm_wide["smart_money_5d"].diff().to_numpy(dtype=np.float64))))
    assert sm_step < raw_step * 0.4, f"Expected strong smoothing: {sm_step:.4f} vs {raw_step:.4f}"

    # Verify long layout works and matches wide
    long_df = get_factors(["smart_money_5d"], panels=panels, output="long")
    sm_long = apply_causal_rank_ema(long_df, span=20)
    assert list(sm_long.columns) == ["smart_money_5d"]
    assert sm_long.index.equals(long_df.index)
