"""Unit and causality tests for dynamic correlation-cluster and microstructure factors."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from factor_compute import CATALOG

NEW_FACTOR_NAMES = [
    "cl_resid_low_turn_vol",
    "cl_resid_low_turn",
    "cl_resid_low_vol",
    "cl_resid_rev_20d",
    "cl_cohesion_rev_20d",
    "cl_centrality_inv",
    "turn_stability_20_60",
    "low_intraday_range_20d",
    "overnight_intraday_spread_20d",
    "vol_asymmetry_20d",
]


def _make_panel_inputs(
    n_days: int = 120, n_stocks: int = 24, seed: int = 42
) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-03", periods=n_days)
    cols = [f"S{i:02d}" for i in range(n_stocks)]

    # 4 correlated stock communities
    comm_factors = rng.normal(0.0, 0.015, size=(n_days, 4))
    rets = np.empty((n_days, n_stocks), dtype=np.float64)
    for j in range(n_stocks):
        rets[:, j] = comm_factors[:, j % 4] + rng.normal(0.0, 0.01, size=n_days)

    close = pd.DataFrame(10.0 * np.cumprod(1.0 + rets, axis=0), index=dates, columns=cols)
    pre_close = close.shift(1).bfill()
    open_ = pre_close * (1.0 + rng.normal(0.0, 0.005, size=(n_days, n_stocks)))
    high = np.maximum(open_, close) * (1.0 + rng.uniform(0.002, 0.02, size=(n_days, n_stocks)))
    low = np.minimum(open_, close) * (1.0 - rng.uniform(0.002, 0.02, size=(n_days, n_stocks)))
    turnover = pd.DataFrame(
        rng.lognormal(mean=0.5, sigma=0.6, size=(n_days, n_stocks)), index=dates, columns=cols
    )

    return {
        "daily.close": close,
        "daily.open": open_,
        "daily.high": high,
        "daily.low": low,
        "daily.pre_close": pre_close,
        "daily.turnover_rate": turnover,
    }


@pytest.mark.parametrize("name", NEW_FACTOR_NAMES)
def test_new_factor_registered_finite_and_informative(name: str) -> None:
    spec = CATALOG.get(name)
    assert spec.name == name
    inputs = _make_panel_inputs()
    kwargs = {arg: inputs[key] for arg, key in spec.inputs.items()}
    out = spec.compute(**kwargs)

    assert isinstance(out, pd.DataFrame)
    assert out.index.equals(inputs["daily.close"].index)
    assert out.columns.equals(inputs["daily.close"].columns)

    arr = out.to_numpy(dtype=np.float64)
    assert not np.isinf(arr).any(), f"{name} produced +/-inf values"
    tail = out.iloc[-20:].to_numpy(dtype=np.float64)
    finite_tail = tail[np.isfinite(tail)]
    assert finite_tail.size > 0
    assert float(np.std(finite_tail)) > 1e-6


@pytest.mark.parametrize("name", NEW_FACTOR_NAMES)
def test_new_factor_strictly_causal_zero_lookahead(name: str) -> None:
    spec = CATALOG.get(name)
    inputs_base = _make_panel_inputs(n_days=110, n_stocks=20, seed=7)
    inputs_pert = {k: v.copy() for k, v in inputs_base.items()}

    cutoff = 85
    # Heavily perturb all future rows strictly after cutoff
    for df in inputs_pert.values():
        df.iloc[cutoff + 1 :] = df.iloc[cutoff + 1 :] * 3.5 + 1.0

    out_base = spec.compute(**{a: inputs_base[k] for a, k in spec.inputs.items()})
    out_pert = spec.compute(**{a: inputs_pert[k] for a, k in spec.inputs.items()})

    pd.testing.assert_frame_equal(
        out_base.iloc[: cutoff + 1],
        out_pert.iloc[: cutoff + 1],
        check_exact=False,
        rtol=1e-12,
        atol=1e-12,
    )


def test_large_universe_fiedler_matches_exact_laplacian_eigh() -> None:
    """N > 256 path uses the same normalized-Laplacian Fiedler algorithm as small N."""
    from factor_compute.factors.dynamic_cluster import (
        _dynamic_cluster_state,
        _fiedler_lanczos_sym,
        _spectral_bipartition,
    )

    inputs = _make_panel_inputs(n_days=90, n_stocks=280, seed=123)
    close = inputs["daily.close"]

    labels, cohesion, centrality = _dynamic_cluster_state(close, window=60, rebalance_step=20)
    assert labels.shape == close.shape
    assert cohesion.shape == close.shape
    assert centrality.shape == close.shape
    assert int(labels[-1].max()) >= 2
    assert np.isfinite(cohesion[-1]).all()
    assert np.isfinite(centrality[-1]).all()
    assert not np.isinf(centrality).any()

    # Verify _fiedler_lanczos_sym (N=280) matches exact np.linalg.eigh(L_sym)[:, 1]
    rets = close.pct_change().iloc[-60:].to_numpy(dtype=np.float64)
    xc = rets - rets.mean(axis=0, keepdims=True)
    xn = xc / np.linalg.norm(xc, axis=0, keepdims=True)
    corr = np.clip(xn.T @ xn, -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)
    aff = np.maximum(corr, 0.0)
    np.fill_diagonal(aff, 0.0)
    deg = aff.sum(axis=1)
    inv_sqrt_d = 1.0 / np.sqrt(deg)
    lap = np.eye(corr.shape[0]) - (inv_sqrt_d[:, None] * aff) * inv_sqrt_d[None, :]
    _, vecs = np.linalg.eigh(lap)
    v_eigh = vecs[:, 1]
    v_lan = _fiedler_lanczos_sym(aff, deg)

    cos_sim = abs(float(np.dot(v_eigh, v_lan))) / (
        float(np.linalg.norm(v_eigh)) * float(np.linalg.norm(v_lan))
    )
    assert cos_sim > 0.999999, f"Lanczos Fiedler drifted from exact eigh: |cos|={cos_sim}"

    # Verify _spectral_bipartition agrees with exact eigh partition on N=280
    left_lan, right_lan = _spectral_bipartition(corr, np.arange(corr.shape[0], dtype=np.int64))
    max_pos = int(np.argmax(np.abs(v_eigh)))
    v_ref = -v_eigh if v_eigh[max_pos] < 0.0 else v_eigh
    med_ref = float(np.median(v_ref))
    left_ref = np.flatnonzero(v_ref >= med_ref)
    right_ref = np.flatnonzero(v_ref < med_ref)
    assert np.array_equal(np.sort(left_lan), np.sort(left_ref))
    assert np.array_equal(np.sort(right_lan), np.sort(right_ref))


def test_rebalance_schedule_invariant_to_start_date_shift() -> None:
    """Shifting panel start date by 1-5 trading days keeps monthly rebalance dates anchored."""
    from factor_compute.factors.dynamic_cluster import (
        _compute_rebalance_mask,
        _dynamic_cluster_state,
    )

    base = _make_panel_inputs(n_days=140, n_stocks=24, seed=19)
    close_base = base["daily.close"]
    min_obs = 30

    base_mask = _compute_rebalance_mask(close_base.index, min_obs=min_obs, rebalance_step=20)
    base_rebal_dates = set(close_base.index[base_mask])

    lbl_base, coh_base, cen_base = _dynamic_cluster_state(close_base, window=60, rebalance_step=20)
    lbl_base_df = pd.DataFrame(lbl_base, index=close_base.index, columns=close_base.columns)
    coh_base_df = pd.DataFrame(coh_base, index=close_base.index, columns=close_base.columns)
    cen_base_df = pd.DataFrame(cen_base, index=close_base.index, columns=close_base.columns)

    for shift in (1, 3, 5):
        close_shift = close_base.iloc[shift:]
        shift_mask = _compute_rebalance_mask(close_shift.index, min_obs=min_obs, rebalance_step=20)
        shift_rebal_dates = set(close_shift.index[shift_mask])

        # Exclude the warmup initializer date (index == min_obs)
        common_after_warmup = [d for d in close_shift.index[min_obs + 1 :]]
        assert {d for d in base_rebal_dates if d in common_after_warmup} == {
            d for d in shift_rebal_dates if d in common_after_warmup
        }

        # Once both panels share full 60-day history at a common monthly rebalance date,
        # cluster labels, cohesion, and centrality must match identically.
        lbl_s, coh_s, cen_s = _dynamic_cluster_state(close_shift, window=60, rebalance_step=20)
        full_win_rebal = sorted(
            d for d in shift_rebal_dates if close_shift.index.get_loc(d) >= 60
        )
        assert len(full_win_rebal) >= 1
        first_common = full_win_rebal[0]
        lbl_s_df = pd.DataFrame(lbl_s, index=close_shift.index, columns=close_shift.columns)
        coh_s_df = pd.DataFrame(coh_s, index=close_shift.index, columns=close_shift.columns)
        cen_s_df = pd.DataFrame(cen_s, index=close_shift.index, columns=close_shift.columns)

        pd.testing.assert_frame_equal(
            lbl_base_df.loc[first_common:], lbl_s_df.loc[first_common:]
        )
        pd.testing.assert_frame_equal(
            coh_base_df.loc[first_common:],
            coh_s_df.loc[first_common:],
            rtol=1e-12,
            atol=1e-12,
        )
        pd.testing.assert_frame_equal(
            cen_base_df.loc[first_common:],
            cen_s_df.loc[first_common:],
            rtol=1e-12,
            atol=1e-12,
        )


def test_zt_count_full_a_board_and_chinext_regime_rules() -> None:
    """Verify STAR/BSE exclusion and ChiNext 10% -> 20% limit-up regime on 2020-08-24."""
    spec = CATALOG.get("zt_count_full_a")
    dates = pd.DatetimeIndex(["2020-08-21", "2020-08-24"])
    cols = [
        "000001.SZ",  # Main board (10%)
        "600519.SH",  # Main board (10%)
        "300001.SZ",  # ChiNext (10% pre, 20% post)
        "301001.SZ",  # ChiNext (10% pre, 20% post)
        "688001.SH",  # STAR (excluded)
        "689009.SH",  # STAR CDR (excluded)
        "430047.BJ",  # BSE (excluded)
        "830799.BJ",  # BSE (excluded)
        "920001.BJ",  # BSE (excluded)
    ]
    pre_close = pd.DataFrame(10.0, index=dates, columns=cols)
    close = pd.DataFrame(
        [
            # 2020-08-21 (pre-reform):
            # 000001 +10% (ZT), 600519 +5% (no), 300001 +10% (ZT), 301001 +10% (ZT),
            # STAR/BSE all +25% (all excluded) => expected count = 3
            [11.0, 10.5, 11.0, 11.0, 12.5, 12.5, 12.5, 12.5, 12.5],
            # 2020-08-24 (reform effective):
            # 000001 +10% (ZT), 600519 +5% (no), 300001 +10% (NOT ZT under 20% rule),
            # 301001 +20% (ZT), STAR/BSE all +25% (all excluded) => expected count = 2
            [11.0, 10.5, 11.0, 12.0, 12.5, 12.5, 12.5, 12.5, 12.5],
        ],
        index=dates,
        columns=cols,
    )

    # Shuffle pre_close columns to verify reindex_like alignment
    out = spec.compute(close=close, pre_close=pre_close[list(reversed(cols))])
    assert out.loc[pd.Timestamp("2020-08-21"), "000001.SZ"] == pytest.approx(3.0)
    assert out.loc[pd.Timestamp("2020-08-24"), "000001.SZ"] == pytest.approx(2.0)

    # All-excluded universe returns 0.0 (never falls back to counting STAR/BSE)
    excl_cols = ["688001.SH", "689009.SH", "430047.BJ", "830799.BJ", "920001.BJ"]
    out_excl = spec.compute(close=close[excl_cols], pre_close=pre_close[excl_cols])
    assert (out_excl.to_numpy(dtype=np.float64) == 0.0).all()



def test_spectral_bipartition_large_n_with_isolated_node():
    """n > 256 with an isolated zero-positive-corr node stays in Lanczos and is deterministic."""
    from factor_compute.factors.dynamic_cluster import _spectral_bipartition

    rng = np.random.default_rng(7)
    n = 270
    x = rng.standard_normal((120, n))
    x[:, :135] += rng.standard_normal((120, 1)) * 1.5
    x[:, 135:269] += rng.standard_normal((120, 1)) * 1.5
    corr = np.corrcoef(x, rowvar=False)
    corr[269, :269] = -0.2
    corr[:269, 269] = -0.2
    corr[269, 269] = 1.0
    idx = np.arange(n, dtype=np.int64)
    left1, right1 = _spectral_bipartition(corr, idx)
    left2, right2 = _spectral_bipartition(corr, idx)
    assert np.array_equal(left1, left2) and np.array_equal(right1, right2)
    assert left1.size + right1.size == n
    assert left1.size >= 3 and right1.size >= 3
