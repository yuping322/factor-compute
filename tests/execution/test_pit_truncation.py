"""CI PIT Security Redline: full-catalog truncation invariance audit.

Replaces blind legacy differential alignment (which can copy lookahead bugs
from ``analysis_v2``) with a deterministic full-length vs. truncated-to-day-T
invariance audit across **every** pure ``FactorSpec`` in ``CATALOG``, plus
verification of declarative causal ``rank_ema(spec, span=20)``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from factor_compute import CATALOG, rank_ema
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


def _build_full_synthetic_panels(n_days: int = 320, n_stocks: int = 8) -> dict[str, pd.DataFrame]:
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


def _assert_pit_invariant(full: pd.DataFrame, trunc: pd.DataFrame, cut: int, name: str) -> None:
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
        return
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


def test_all_pure_specs_pit_truncation_invariance() -> None:
    """Every single pure FactorSpec in CATALOG must be strictly PIT truncation-invariant."""
    panels_full = _build_full_synthetic_panels(n_days=320, n_stocks=8)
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
            _assert_pit_invariant(res_full, res_trunc, cut=cut, name=spec.name)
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
    _assert_pit_invariant(ema_full, ema_trunc, cut=cut, name=ema_spec.name)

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
