"""Unit tests for Wave 1 (25 READY_IN_FC factors) and provider/unit bug fixes."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from factor_compute.factors import FACTORS
from factor_compute.factors.cluster_graph_batch4 import _CLUSTER_GRAPH_BATCH4_FACTORS
from factor_compute.factors.consensus_revision_batch4 import (
    _CONSENSUS_REVISION_BATCH4_FACTORS,
)
from factor_compute.factors.news_ai_llm_batch3 import _insider_sell_intensity
from factor_compute.factors.regime_extreme_batch4 import _REGIME_EXTREME_BATCH4_FACTORS
from factor_compute.factors.risk_gates_v12 import _RISK_GATES_V12_FACTORS
from factor_compute.parquet_tushare_provider import ParquetStorePanelProvider


def _make_panel(seed: int = 42, t: int = 300, n: int = 28) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=t)
    syms = [f"{i:06d}.SZ" for i in range(1, n + 1)]
    rets = rng.normal(0.0005, 0.02, size=(t, n))
    close = pd.DataFrame(10.0 * np.exp(np.cumsum(rets, axis=0)), index=dates, columns=syms)
    high = close * (1.0 + rng.uniform(0.005, 0.03, size=(t, n)))
    low = close * (1.0 - rng.uniform(0.005, 0.03, size=(t, n)))
    volume = pd.DataFrame(rng.uniform(1e6, 5e6, size=(t, n)), index=dates, columns=syms)
    amount = close * volume
    circ_mcap = pd.DataFrame(rng.uniform(2e9, 5e10, size=(t, n)), index=dates, columns=syms)
    market_cap = circ_mcap * 1.2
    pe_ttm = pd.DataFrame(rng.uniform(8.0, 60.0, size=(t, n)), index=dates, columns=syms)
    pe_ttm.iloc[:, 0] = -15.0  # loss-making stock edge case

    # Industry panel (first 2 stocks are financials)
    ind_cols = ["银行", "非银金融"] + ["电子", "计算机", "医药生物", "机械设备", "电力设备"] * 6
    industry = pd.DataFrame(
        np.tile(ind_cols[:n], (t, 1)), index=dates, columns=syms
    )

    eps1 = pd.DataFrame(1.0 + np.cumsum(rng.normal(0.001, 0.01, size=(t, n)), axis=0), index=dates, columns=syms)
    eps2 = eps1 * 1.15
    eps_max = eps1 * pd.DataFrame(rng.uniform(1.05, 1.25, size=(t, n)), index=dates, columns=syms)
    eps_min = eps1 * pd.DataFrame(rng.uniform(0.75, 0.95, size=(t, n)), index=dates, columns=syms)
    num_analysts = pd.DataFrame(np.full((t, n), 5.0), index=dates, columns=syms)
    num_analysts.iloc[:, -1] = 1.0  # low-coverage stock
    target_price = close * rng.uniform(1.05, 1.40, size=(t, n))
    report_count = pd.DataFrame(rng.poisson(0.4, size=(t, n)).astype(float), index=dates, columns=syms)

    rev = pd.DataFrame(np.linspace(1e8, 2e8, t)[:, None] * rng.uniform(0.8, 1.5, size=(1, n)), index=dates, columns=syms)
    ar = rev * 0.25
    inv = rev * 0.20
    ta = rev * 3.0
    liab = ta * 0.45
    cash = ta * 0.30
    st_loan = ta * 0.15
    lt_debt = ta * 0.12
    bonds = ta * 0.05
    int_inc = cash * 0.01  # low interest income -> triggers double-high for non-financials
    ocf = pd.DataFrame(rng.uniform(-5e7, 8e7, size=(t, n)), index=dates, columns=syms)
    ni = pd.DataFrame(rng.uniform(1e7, 5e7, size=(t, n)), index=dates, columns=syms)
    np_cut = pd.DataFrame(rng.uniform(-2e7, 3e7, size=(t, n)), index=dates, columns=syms)
    np_cut.iloc[:, 3] = -1e7  # chronic loss-maker
    gw = ta * 0.10
    eq = ta - liab
    eq.iloc[:, 4] = -1e7  # insolvent stock with positive goodwill -> sentinel 99.0

    pledge = pd.DataFrame(rng.uniform(0.0, 0.65, size=(t, n)), index=dates, columns=syms)
    pledge.iloc[:, 5] = np.nan  # missing coverage must stay NaN
    sell_sh = pd.DataFrame(rng.uniform(0.0, 1e5, size=(t, n)), index=dates, columns=syms)
    buy_sh = pd.DataFrame(rng.uniform(0.0, 2e4, size=(t, n)), index=dates, columns=syms)
    audit_op = pd.DataFrame(np.ones((t, n)), index=dates, columns=syms)
    audit_op.iloc[:, 6] = 0.0  # qualified opinion
    sl_flow = amount * rng.normal(0.01, 0.05, size=(t, n))
    lg_flow = amount * rng.normal(0.005, 0.03, size=(t, n))

    return {
        "daily.close": close,
        "daily.high": high,
        "daily.low": low,
        "daily.volume": volume,
        "daily.amount": amount,
        "valuation.circulating_market_cap": circ_mcap,
        "valuation.market_cap": market_cap,
        "valuation.pe_ttm": pe_ttm,
        "industry.sw_l1": industry,
        "analyst.eps_mean_fy1": eps1,
        "analyst.eps_mean_fy2": eps2,
        "analyst.eps_mean": eps1,
        "analyst.eps_max": eps_max,
        "analyst.eps_min": eps_min,
        "analyst.num_analysts": num_analysts,
        "analyst.target_price": target_price,
        "analyst.report_count": report_count,
        "pit.operating_revenue": rev,
        "pit.accounts_receivable": ar,
        "pit.inventory": inv,
        "pit.total_assets": ta,
        "fundamental.total_assets": ta,
        "fundamental.total_liabilities": liab,
        "pit.cash_equivalents": cash,
        "fundamental.cash_equivalents": cash,
        "pit.short_term_loan": st_loan,
        "fundamental.short_term_loan": st_loan,
        "pit.long_term_debt": lt_debt,
        "fundamental.long_term_debt": lt_debt,
        "pit.bonds_payable": bonds,
        "fundamental.bonds_payable": bonds,
        "pit.interest_income": int_inc,
        "pit.operating_cf": ocf,
        "fundamental.net_operate_cash_flow_ttm": ocf,
        "pit.net_profit": ni,
        "pit.net_profit_cut": np_cut,
        "pit.goodwill": gw,
        "pit.equity_parent": eq,
        "event.pledge_ratio": pledge,
        "event.insider_sell_amount": sell_sh,
        "event.insider_buy_amount": buy_sh,
        "event.audit_opinion_type": audit_op,
        "money_flow.super_large_net_inflow": sl_flow,
        "money_flow.large_net_inflow": lg_flow,
    }


ALL_WAVE1_SPECS = (
    _RISK_GATES_V12_FACTORS
    + _CONSENSUS_REVISION_BATCH4_FACTORS
    + _CLUSTER_GRAPH_BATCH4_FACTORS
    + _REGIME_EXTREME_BATCH4_FACTORS
)


def test_wave1_all_25_factors_registered_and_unique():
    assert len(ALL_WAVE1_SPECS) == 25
    all_names = [f.name for f in FACTORS]
    assert len(all_names) == len(set(all_names)), "Duplicate factor name detected in FACTORS"
    reg = set(all_names)
    for spec in ALL_WAVE1_SPECS:
        assert spec.name in reg


@pytest.mark.parametrize("spec", ALL_WAVE1_SPECS, ids=lambda s: s.name)
def test_wave1_factor_computes_and_strictly_causal(spec):
    panels = _make_panel(seed=7, t=300, n=28)
    kwargs = {arg: panels[ref] for arg, ref in spec.inputs.items()}
    out = spec.compute(**kwargs)
    assert isinstance(out, pd.DataFrame)
    assert out.shape == (300, 28)
    # Must produce at least some finite values in the tail
    assert np.isfinite(out.iloc[-1].to_numpy(dtype=np.float64)).any()

    # Strict causality check: perturbing the last 5 rows must NOT change row -6
    perturbed = {}
    for arg, ref in spec.inputs.items():
        df = panels[ref].copy()
        if df.dtypes.iloc[0] != object:
            df.iloc[-5:] = df.iloc[-5:] * 3.0 + 1.0
        perturbed[arg] = df
    out_p = spec.compute(**perturbed)
    np.testing.assert_allclose(
        out.iloc[-6].to_numpy(dtype=np.float64),
        out_p.iloc[-6].to_numpy(dtype=np.float64),
        equal_nan=True,
        rtol=1e-10,
        atol=1e-10,
    )


def test_risk_gate_edge_cases():
    panels = _make_panel(seed=11, t=300, n=28)
    specs = {s.name: s for s in _RISK_GATES_V12_FACTORS}

    # Goodwill / negative equity -> sentinel 99.0
    gw_out = specs["gate_goodwill_to_equity"].compute(
        goodwill=panels["pit.goodwill"], equity_parent=panels["pit.equity_parent"]
    )
    assert gw_out.iloc[-1, 4] == 99.0

    # Double-high cash & debt exempts financials (cols 0, 1) while flagging non-financials
    dh_out = specs["gate_double_high_cash_debt"].compute(
        cash=panels["pit.cash_equivalents"],
        st_loan=panels["pit.short_term_loan"],
        lt_debt=panels["pit.long_term_debt"],
        bonds_payable=panels["pit.bonds_payable"],
        total_assets=panels["pit.total_assets"],
        interest_income=panels["pit.interest_income"],
        industry=panels["industry.sw_l1"],
    )
    assert dh_out.iloc[-1, 0] == 0.0
    assert dh_out.iloc[-1, 1] == 0.0
    assert dh_out.iloc[-1, 2] == 1.0

    # Pledge NaN stays NaN (fail-open)
    pl_out = specs["gate_pledge_ratio_high"].compute(pledge_ratio=panels["event.pledge_ratio"])
    assert np.isnan(pl_out.iloc[-1, 5])

    # Non-standard audit opinion triggers strictly on col 6
    au_out = specs["gate_audit_opinion_nonstandard"].compute(
        audit_opinion=panels["event.audit_opinion_type"]
    )
    assert au_out.iloc[-1, 6] == 1.0
    assert au_out.iloc[-1, 0] == 0.0

    # Deducted loss streak triggers on col 3
    dl_out = specs["gate_deducted_loss_streak_2y"].compute(
        net_profit_cut=panels["pit.net_profit_cut"]
    )
    assert dl_out.iloc[-1, 3] == 1.0


def test_insider_sell_intensity_unit_fix():
    dates = pd.bdate_range("2025-01-02", periods=3)
    sell_shares = pd.DataFrame({"000001.SZ": [1000.0, 2000.0, 0.0]}, index=dates)
    circ_mcap = pd.DataFrame({"000001.SZ": [1_000_000.0] * 3}, index=dates)
    close = pd.DataFrame({"000001.SZ": [10.0, 20.0, 20.0]}, index=dates)
    res = _insider_sell_intensity(sell_shares, circ_mcap, close)
    assert np.isclose(res.iloc[0, 0], 1000.0 * 10.0 / 1_000_000.0)
    assert np.isclose(res.iloc[1, 0], 2000.0 * 20.0 / 1_000_000.0)


def test_provider_audit_ann_date_and_pledge_nan(tmp_path):
    # Build minimal parquet tables to verify provider bug fixes
    pd.DataFrame(
        {
            "symbol": ["000001.SZ"],
            "report_date": ["2024-12-31"],
            "announce_date": ["2025-02-15"],
            "opinion_type": ["保留意见"],
        }
    ).to_parquet(tmp_path / "audit_opinion.parquet", index=False)

    pd.DataFrame(
        {
            "symbol": ["000001.SZ"],
            "announce_date": ["2025-01-10"],
            "pledge_ratio": [0.42],
        }
    ).to_parquet(tmp_path / "equity_pledge.parquet", index=False)

    prov = ParquetStorePanelProvider(tmp_path)
    dates = pd.to_datetime(["2025-02-10", "2025-02-20"])
    syms = ["000001.SZ", "000002.SZ"]

    # Audit opinion visible on 2025-02-20 (after actual announce_date 2025-02-15), NOT delayed to +120d
    au = prov._load_event("event.audit_opinion_type", dates, syms)
    assert np.isnan(au.loc["2025-02-10", "000001.SZ"])
    assert np.isfinite(au.loc["2025-02-20", "000001.SZ"])

    # Pledge ratio preserves NaN for uncovered 000002.SZ (not coerced to 0.0)
    pl = prov._load_event("event.pledge_ratio", dates, syms)
    assert np.isclose(pl.loc["2025-02-20", "000001.SZ"], 0.42)
    assert np.isnan(pl.loc["2025-02-20", "000002.SZ"])
