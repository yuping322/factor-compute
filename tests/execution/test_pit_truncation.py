"""CI PIT Security Redline: full-catalog truncation invariance audit.

Replaces blind legacy differential alignment (which can copy lookahead bugs
from ``analysis_v2``) with a deterministic full-length vs. truncated-to-day-T
invariance audit across **every** pure ``FactorSpec`` in ``CATALOG``, plus
verification of declarative causal ``rank_ema(spec, span=20)``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from factor_compute import CATALOG, FactorRunner, rank_ema
from factor_compute.execution import apply_causal_rank_ema
from factor_compute.factors.behavioral import _BEHAVIORAL_FACTORS
from factor_compute.factors.gs_quant import _GS_QUANT_FACTORS
from factor_compute.factors.higher_moment import _HIGHER_MOMENT_FACTORS
from factor_compute.factors.market_breadth import _MARKET_BREADTH_FACTORS
from factor_compute.factors.microstructure import _MICROSTRUCTURE_FACTORS

BATCH1_FACTORS: tuple[str, ...] = tuple(
    spec.name
    for spec in (
        _HIGHER_MOMENT_FACTORS
        + _MICROSTRUCTURE_FACTORS
        + _BEHAVIORAL_FACTORS
        + _GS_QUANT_FACTORS
        + _MARKET_BREADTH_FACTORS
    )
)

# Minimal explicit allowlist for factors with lookback < cut (280) that still
# produce all-NaN on the synthetic PIT fixture. Any other factor with
# lookback < cut returning all-NaN fails the PIT truncation audit.
KNOWN_ALL_NAN_ON_PIT_FIXTURE: frozenset[str] = frozenset(
    {
        # Cluster factors requiring >=5 stocks per cluster.
        "cl_flow_diffusion_10d",
        "cl_lead_lag_cross_mom_5_20",
        "cl_rel_ep_divergence",
        "cl_rel_rev_growth_spread",
        # High-attack / risk / barra factors needing longer warm-up or specific
        # cross-asset / quarterly surprise conditions than the 280-bar cut.
        "bond_stock_ratio",
        "ha_forecast_high_surprise",
        "ha_roic_oplev_inflection",
        "residual_volatility",
        "residual_volatility_annualized",
    }
)


def _build_full_synthetic_panels(n_days: int = 320, n_stocks: int = 12) -> dict[str, pd.DataFrame]:
    """Generate strictly positive, realistic OHLCV + valuation + PIT fundamental panels
    covering every input key referenced by any pure spec in ``CATALOG``."""
    rng = np.random.default_rng(20261215)
    dates = pd.bdate_range("2024-01-02", periods=n_days)
    cols = [f"{i:06d}.SZ" for i in range(1, n_stocks + 1)]

    def df(arr: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(arr, index=dates, columns=cols)

    # Geometric random walk for prices
    log_rets = rng.normal(0.0004, 0.022, size=(n_days, n_stocks))
    close = 10.0 * np.exp(np.cumsum(log_rets, axis=0))
    pre_close = np.vstack([close[:1] * 0.995, close[:-1]])
    open_ = pre_close * (1.0 + rng.normal(0.0, 0.008, size=(n_days, n_stocks)))
    high = np.maximum(open_, close) * (1.0 + rng.uniform(0.002, 0.028, size=(n_days, n_stocks)))
    low = np.minimum(open_, close) * (1.0 - rng.uniform(0.002, 0.028, size=(n_days, n_stocks)))
    volume = rng.lognormal(mean=14.0, sigma=0.45, size=(n_days, n_stocks))
    amount = volume * close * rng.uniform(0.98, 1.02, size=(n_days, n_stocks))
    turnover_rate = rng.uniform(0.005, 0.08, size=(n_days, n_stocks))
    change = close - pre_close
    returns = change / pre_close
    change_pct = returns * 100.0

    panels: dict[str, pd.DataFrame] = {
        "daily.open": df(open_),
        "daily.high": df(high),
        "daily.low": df(low),
        "daily.close": df(close),
        "daily.pre_close": df(pre_close),
        "daily.volume": df(volume),
        "daily.amount": df(amount),
        "daily.turnover_rate": df(turnover_rate),
        "daily.change": df(change),
        "daily.returns": df(returns),
        "daily.change_pct": df(change_pct),
    }

    # Valuation panels (strictly positive & realistic)
    shares = rng.uniform(5e8, 2e9, size=(1, n_stocks))
    market_cap = close * shares
    circ_cap = market_cap * rng.uniform(0.65, 0.95, size=(1, n_stocks))
    pb = rng.uniform(1.2, 6.0, size=(n_days, n_stocks))
    pe = rng.uniform(8.0, 45.0, size=(n_days, n_stocks))
    ps = rng.uniform(1.0, 8.0, size=(n_days, n_stocks))
    pcf = rng.uniform(6.0, 35.0, size=(n_days, n_stocks))
    dv = rng.uniform(0.5, 5.0, size=(n_days, n_stocks))

    panels.update(
        {
            "valuation.market_cap": df(market_cap),
            "valuation.circulating_market_cap": df(circ_cap),
            "valuation.pb_ratio": df(pb),
            "valuation.pe_ratio": df(pe),
            "valuation.pe_ttm": df(pe * 1.02),
            "valuation.ps_ratio": df(ps),
            "valuation.pcf_ratio": df(pcf),
            "valuation.peg_ratio": df(pe / 15.0),
            "valuation.dv_ratio": df(dv),
            "valuation.dv_ttm": df(dv * 1.05),
        }
    )

    # Money flow panels
    panels.update(
        {
            "money_flow.net_inflow": df(rng.normal(0.0, 1e7, size=(n_days, n_stocks))),
            "money_flow.large_net_inflow": df(rng.normal(0.0, 6e6, size=(n_days, n_stocks))),
            "money_flow.super_large_net_inflow": df(rng.normal(0.0, 4e6, size=(n_days, n_stocks))),
        }
    )

    # Discrete industry code panels across 4 buckets (not continuous floats)
    sw_l1_codes = ["801010", "801020", "801030", "801040"]
    sw_l2_codes = ["801011", "801021", "801031", "801041"]
    citic_l1_codes = ["CI005001", "CI005002", "CI005003", "CI005004"]
    sw_l1_row = [sw_l1_codes[i % len(sw_l1_codes)] for i in range(n_stocks)]
    sw_l2_row = [sw_l2_codes[i % len(sw_l2_codes)] for i in range(n_stocks)]
    citic_l1_row = [citic_l1_codes[i % len(citic_l1_codes)] for i in range(n_stocks)]
    sw_l1_df = pd.DataFrame(np.tile(sw_l1_row, (n_days, 1)), index=dates, columns=cols)
    sw_l2_df = pd.DataFrame(np.tile(sw_l2_row, (n_days, 1)), index=dates, columns=cols)
    citic_l1_df = pd.DataFrame(np.tile(citic_l1_row, (n_days, 1)), index=dates, columns=cols)
    panels.update(
        {
            "industry.sw_l1": sw_l1_df,
            "industry.sw_l2": sw_l2_df,
            "industry.citic_l1": citic_l1_df,
            "industry.industry": sw_l1_df.copy(),
            "industry.industry_code": sw_l1_df.copy(),
        }
    )

    # Quarterly step-function PIT fundamental panels (deterministic per key)
    pure_specs = [s for s in CATALOG.values() if s.category != "provider"]
    all_keys = sorted({v for s in pure_specs for v in s.inputs.values()})
    quarter_idx = np.arange(n_days) // 63
    n_quarters = int(quarter_idx.max()) + 1

    for key in all_keys:
        if key in panels:
            continue
        if key == "fundamental.market_cap":
            panels[key] = panels["valuation.market_cap"]
            continue
        if key == "fundamental.pb_ratio":
            panels[key] = panels["valuation.pb_ratio"]
            continue
        if key == "fundamental.PEG":
            panels[key] = panels["valuation.peg_ratio"]
            continue
        # Quarterly step-wise positive accounting values
        scale = 1e9
        if any(tok in key for tok in ("per_share", "eps", "ratio", "pct", "rate")):
            scale = 2.0
        elif "total_assets" in key:
            scale = 2e10
        elif "revenue" in key or "operating_cost" in key:
            scale = 8e9
        q_vals = rng.uniform(0.6 * scale, 1.8 * scale, size=(n_quarters, n_stocks))
        panels[key] = df(q_vals[quarter_idx])

    return panels


def _assert_pit_invariant(
    full: pd.DataFrame,
    trunc: pd.DataFrame,
    cut: int,
    name: str,
    *,
    lookback: int = 0,
    allow_all_nan: bool = False,
) -> None:
    a = full.iloc[:cut].to_numpy(dtype=float, copy=False)
    b = trunc.to_numpy(dtype=float, copy=False)
    assert a.shape == b.shape, f"{name}: shape mismatch {a.shape} vs {b.shape}"

    fa = np.isfinite(a)
    fb = np.isfinite(b)
    assert np.array_equal(fa, fb), (
        f"{name}: finite mask diverged on truncation "
        f"(full finite={fa.sum()}, trunc finite={fb.sum()})"
    )
    if fa.sum() == 0:
        if allow_all_nan or lookback >= cut:
            return
        raise AssertionError(
            f"{name}: produced all-NaN on truncated window (cut={cut}, lookback={lookback})"
        )
    va = a[fa]
    vb = b[fb]
    max_diff = float(np.max(np.abs(va - vb)))
    scale = max(1.0, float(np.max(np.abs(va))))
    rel_diff = max_diff / scale
    assert rel_diff <= 1e-6, (
        f"{name}: PIT lookahead detected! max_abs_diff={max_diff:.3e}, rel_diff={rel_diff:.3e}"
    )
    if va.size >= 5 and np.std(va) > 1e-12 and np.std(vb) > 1e-12:
        corr = float(np.corrcoef(va, vb)[0, 1])
        assert corr >= 0.999, f"{name}: PIT correlation drop corr={corr:.6f} < 0.999"


def test_extended_pit_windows_have_observable_outputs() -> None:
    """Require real comparisons even for slow, sparse and cluster signals."""
    panels = _build_full_synthetic_panels(n_days=1200, n_stocks=24)
    cut = 1130
    # The short generic fixture represents many fields as quarterly CNY
    # amounts. These event/ratio inputs instead use percentage points.
    panels["macro.bond_yield_10y"] = 2.0 + panels["daily.turnover_rate"] * 10
    panels["cross_asset.hs300_pe"] = panels["valuation.pe_ttm"]
    panels["pit.ebit_margin_pct"] = panels["pit.ebit_margin"] / 1e8
    panels["pit.operating_revenue_yoy"] = panels["pit.operating_revenue_yoy"] / 4e8
    panels["pit.operating_profit_yoy_pct"] = panels["pit.operating_profit_yoy"] / 3e7
    forecast = panels["event.performance_forecast_change_ratio_lower"] * 40
    releases = forecast.where(
        np.broadcast_to((np.arange(len(forecast)) % 63 == 0)[:, None], forecast.shape)
    )
    panels["event.performance_forecast_change_ratio_lower"] = releases
    # Providers expose the release day and the following 45 trading days.
    panels["event.forecast_lower_45d"] = releases.ffill(limit=45)
    for spec in CATALOG.values():
        if spec.name not in KNOWN_ALL_NAN_ON_PIT_FIXTURE and spec.lookback < 280:
            continue
        if spec.category == "provider":
            continue
        inputs = {param: panels[ref] for param, ref in spec.inputs.items()}
        full = spec.compute(**inputs)
        truncated = spec.compute(**{k: v.iloc[:cut] for k, v in inputs.items()})
        assert np.isfinite(truncated.to_numpy(dtype=float)).any(), spec.name
        _assert_pit_invariant(full, truncated, cut=cut, name=spec.name, lookback=spec.lookback)


def test_all_pure_specs_pit_truncation_invariance() -> None:
    """Every single pure FactorSpec in CATALOG must be strictly PIT truncation-invariant."""
    panels_full = _build_full_synthetic_panels(n_days=320, n_stocks=12)
    cut = 280
    panels_trunc = {k: v.iloc[:cut] for k, v in panels_full.items()}

    pure_specs = [s for s in CATALOG.values() if s.category != "provider"]
    assert len(pure_specs) >= 2000, f"Expected >=2000 pure specs, got {len(pure_specs)}"

    checked = 0
    errors: list[str] = []
    leaks: list[str] = []

    for spec in pure_specs:
        try:
            kw_full = {param: panels_full[ref] for param, ref in spec.inputs.items()}
            kw_trunc = {param: panels_trunc[ref] for param, ref in spec.inputs.items()}
            res_full = spec.compute(**kw_full)
            res_trunc = spec.compute(**kw_trunc)
            checked += 1
        except Exception as exc:  # noqa: BLE001 - collect all failing factor specs in summary
            errors.append(f"{spec.name}: {type(exc).__name__}: {exc}")
            continue

        try:
            _assert_pit_invariant(
                res_full,
                res_trunc,
                cut=cut,
                name=spec.name,
                lookback=spec.lookback,
                allow_all_nan=spec.name in KNOWN_ALL_NAN_ON_PIT_FIXTURE,
            )
        except AssertionError as exc:
            leaks.append(str(exc))

    assert checked == len(pure_specs), f"Checked {checked}/{len(pure_specs)}"
    assert not errors, f"{len(errors)} pure specs errored:\n" + "\n".join(errors[:20])
    assert not leaks, f"{len(leaks)} pure specs failed PIT truncation:\n" + "\n".join(leaks[:20])


def test_declarative_rank_ema_pit_and_turnover_reduction() -> None:
    """Declarative rank_ema(spec, span=20) must be strictly causal and reduce daily rank turnover."""
    panels_full = _build_full_synthetic_panels(n_days=160, n_stocks=12)
    cut = 120
    panels_trunc = {k: v.iloc[:cut] for k, v in panels_full.items()}

    base_spec = CATALOG.get("alpha191_001")
    ema_spec = rank_ema(base_spec, span=20)
    assert ema_spec.name == "alpha191_001_rank_ema20"
    assert ema_spec.inputs == base_spec.inputs

    raw_full = base_spec.compute(**{p: panels_full[r] for p, r in base_spec.inputs.items()})
    ema_full = ema_spec.compute(**{p: panels_full[r] for p, r in ema_spec.inputs.items()})
    ema_trunc = ema_spec.compute(**{p: panels_trunc[r] for p, r in ema_spec.inputs.items()})

    # 1. Strict PIT invariance
    _assert_pit_invariant(
        ema_full, ema_trunc, cut=cut, name=ema_spec.name, lookback=ema_spec.lookback
    )

    # 2. Equivalence with execution-layer helper apply_causal_rank_ema
    direct = apply_causal_rank_ema(raw_full, span=20)
    np.testing.assert_allclose(
        ema_full.to_numpy(dtype=float),
        direct.to_numpy(dtype=float),
        equal_nan=True,
        rtol=0.0,
        atol=1e-12,
    )

    # 3. Bounds in [0, 1] and significant turnover smoothing vs raw rank
    valid = ema_full.to_numpy(dtype=float)
    finite = valid[np.isfinite(valid)]
    assert finite.size > 0
    assert finite.min() >= 0.0 - 1e-12 and finite.max() <= 1.0 + 1e-12

    raw_rank = raw_full.rank(axis=1, pct=True)
    raw_churn = float(np.nanmean(np.abs(np.diff(raw_rank.iloc[30:].to_numpy(dtype=float), axis=0))))
    ema_churn = float(np.nanmean(np.abs(np.diff(ema_full.iloc[30:].to_numpy(dtype=float), axis=0))))
    assert ema_churn < raw_churn * 0.5, f"Expected >50% churn reduction: raw={raw_churn:.4f}, ema={ema_churn:.4f}"


def test_factor_runner_pit_truncation_and_monotonic_dates() -> None:
    """End-to-end FactorRunner check with multi-panel inputs, discrete industries, and monotonic dates."""
    panels_full = _build_full_synthetic_panels(n_days=200, n_stocks=12)
    cut = 150
    cutoff_date = str(panels_full["daily.close"].index[cut - 1].date())
    panels_trunc = {k: v.iloc[:cut] for k, v in panels_full.items()}

    factor_names = [
        "vwap_deviation",
        "alpha191_001",
        "ind_neutral_rev3m_low_vol_60d",
    ]
    runner = FactorRunner(CATALOG)

    full_wide = runner.compute(factor_names, panels=panels_full, output="wide")
    trunc_wide = runner.compute(factor_names, panels=panels_trunc, output="wide")

    assert isinstance(full_wide.index, pd.DatetimeIndex)
    assert full_wide.index.is_monotonic_increasing and full_wide.index.is_unique
    assert trunc_wide.index.is_monotonic_increasing and trunc_wide.index.is_unique

    for name in factor_names:
        spec = CATALOG.get(name)
        _assert_pit_invariant(
            full_wide[name],
            trunc_wide[name],
            cut=cut,
            name=f"FactorRunner:{name}",
            lookback=spec.lookback,
        )

    full_long = runner.compute(
        factor_names, panels=panels_full, end=cutoff_date, output="long"
    )
    trunc_long = runner.compute(factor_names, panels=panels_trunc, output="long")
    assert full_long.index.names == ["date", "symbol"]
    full_dates = full_long.index.get_level_values("date")
    trunc_dates = trunc_long.index.get_level_values("date")
    assert full_dates.is_monotonic_increasing
    assert trunc_dates.is_monotonic_increasing
    assert full_dates.max() == pd.Timestamp(cutoff_date)
    pd.testing.assert_frame_equal(full_long, trunc_long, rtol=1e-6, atol=1e-12)
