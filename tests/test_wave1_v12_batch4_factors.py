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
        if not pd.api.types.is_object_dtype(df.dtypes.iloc[0]):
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


def test_double_high_cash_debt_ytd_annualization():
    specs = {s.name: s for s in _RISK_GATES_V12_FACTORS}
    dates = pd.bdate_range("2024-01-02", periods=250)
    syms = ["HEALTHY.SZ", "FRAUD.SZ", "BANK.SZ"]
    ta = pd.DataFrame(1000.0, index=dates, columns=syms)
    cash = pd.DataFrame(300.0, index=dates, columns=syms)
    st_loan = pd.DataFrame(200.0, index=dates, columns=syms)
    lt_debt = pd.DataFrame(100.0, index=dates, columns=syms)
    bonds = pd.DataFrame(0.0, index=dates, columns=syms)
    ind = pd.DataFrame(
        np.tile(["电子", "电子", "银行"], (250, 1)), index=dates, columns=syms
    )

    # YTD cumulative schedule:
    # 0..49: FY2023; 50..99: Q1; 100..149: H1; 150..199: Q3; 200..249: FY2024
    # HEALTHY: 2.0% annualized (FY=6.0, Q1=1.5, H1=3.0, Q3=4.5, FY=6.0)
    # FRAUD:   0.8% annualized (FY=2.4, Q1=0.6, H1=1.2, Q3=1.8, FY=2.4)
    int_inc = pd.DataFrame(index=dates, columns=syms, dtype=float)
    for col, fy in (("HEALTHY.SZ", 6.0), ("FRAUD.SZ", 2.4), ("BANK.SZ", 0.5)):
        vals = np.empty(250, dtype=float)
        vals[:50] = fy
        vals[50:100] = fy * 0.25
        vals[100:150] = fy * 0.50
        vals[150:200] = fy * 0.75
        vals[200:] = fy
        int_inc[col] = vals

    out = specs["gate_double_high_cash_debt"].compute(
        cash=cash,
        st_loan=st_loan,
        lt_debt=lt_debt,
        bonds_payable=bonds,
        total_assets=ta,
        interest_income=int_inc,
        industry=ind,
    )
    # HEALTHY must NOT false-trigger in Q1, H1, Q3, or FY
    for idx in (10, 60, 110, 160, 220):
        assert out.iloc[idx]["HEALTHY.SZ"] == 0.0
        assert out.iloc[idx]["FRAUD.SZ"] == 1.0
        assert out.iloc[idx]["BANK.SZ"] == 0.0


def test_ocf_ni_divergence_2q_ytd_period_steps():
    specs = {s.name: s for s in _RISK_GATES_V12_FACTORS}
    dates = pd.bdate_range("2024-01-02", periods=260)
    syms = ["RECOVER.SZ", "BANK.SZ"]
    ind = pd.DataFrame(np.tile(["电子", "银行"], (260, 1)), index=dates, columns=syms)

    # Sparse YTD cumulative reporting schedule (changes every 60 trading days):
    # 0..59   FY2023: NI=100, OCF=80  (base)
    # 60..119 Q1:     NI=20,  OCF=-10 -> single-Q Q1: NI=+20, OCF=-10 (div=1)
    # 120..179 H1:    NI=50,  OCF=-5  -> single-Q Q2: NI=+30, OCF=+5  (div=0! cumulative OCF still <0)
    # 180..239 Q3:    NI=80,  OCF=-20 -> single-Q Q3: NI=+30, OCF=-15 (div=1)
    # 240..259 FY24:  NI=110, OCF=-35 -> single-Q Q4: NI=+30, OCF=-15 (div=1 -> 2 consecutive Qs!)
    ni_vals = np.empty(260, dtype=float)
    ocf_vals = np.empty(260, dtype=float)
    ni_vals[:60], ocf_vals[:60] = 100.0, 80.0
    ni_vals[60:120], ocf_vals[60:120] = 20.0, -10.0
    ni_vals[120:180], ocf_vals[120:180] = 50.0, -5.0
    ni_vals[180:240], ocf_vals[180:240] = 80.0, -20.0
    ni_vals[240:], ocf_vals[240:] = 110.0, -35.0

    ni = pd.DataFrame({"RECOVER.SZ": ni_vals, "BANK.SZ": ni_vals}, index=dates)
    ocf = pd.DataFrame({"RECOVER.SZ": ocf_vals, "BANK.SZ": ocf_vals}, index=dates)
    out = specs["gate_ocf_ni_divergence_2q"].compute(
        operating_cf=ocf, net_profit=ni, industry=ind
    )
    assert out.iloc[70]["RECOVER.SZ"] == 0.0   # only 1st Q divergent
    assert out.iloc[130]["RECOVER.SZ"] == 0.0  # Q2 single-Q OCF recovered (+5)
    assert out.iloc[190]["RECOVER.SZ"] == 0.0  # Q3 is 1st divergent after recovery
    assert out.iloc[250]["RECOVER.SZ"] == 1.0  # Q3 + Q4 both divergent -> flag 1.0
    assert out.iloc[250]["BANK.SZ"] == 0.0     # financial exempt


def test_insider_net_sell_20d_alignment_and_units():
    specs = {s.name: s for s in _RISK_GATES_V12_FACTORS}
    dates = pd.bdate_range("2025-01-02", periods=5)
    close = pd.DataFrame({"A": [10.0] * 5, "B": [20.0] * 5}, index=dates)
    # Reversed columns + extra column to verify reindex_like alignment
    sell_sh = pd.DataFrame({"C": [999.0] * 5, "B": [100.0] * 5, "A": [1000.0] * 5}, index=dates)
    buy_sh = pd.DataFrame({"B": [40.0] * 5, "A": [200.0] * 5}, index=dates)
    circ_mcap = pd.DataFrame({"B": [1_000_000.0] * 5, "A": [2_000_000.0] * 5}, index=dates)
    out = specs["gate_insider_net_sell_20d"].compute(
        sell_shares=sell_sh, buy_shares=buy_sh, close=close, circ_mcap=circ_mcap
    )
    assert list(out.columns) == ["A", "B"]
    # T+1 lagged 1-day sum: A = (1000-200)*10 / 2_000_000 = 0.004; B = (100-40)*20 / 1_000_000 = 0.0012
    assert np.isclose(out.iloc[1, 0], 0.004)
    assert np.isclose(out.iloc[1, 1], 0.0012)


def test_margin_crowding_rev_60d_window_and_spec():
    from factor_compute.factors.ag_candidate_migrated import (
        _AG_CANDIDATE_MIGRATED_FACTORS,
    )

    assert len(_AG_CANDIDATE_MIGRATED_FACTORS) == 17
    specs = {s.name: s for s in _AG_CANDIDATE_MIGRATED_FACTORS}
    spec = specs["margin_crowding_rev_60d"]
    assert spec.lookback == 60
    assert spec.description == "Negative 60d mean financing balance to total market cap ratio"

    dates = pd.bdate_range("2025-01-02", periods=80)
    # Ramp from 0.01 to 0.80 so 20d mean != 60d mean
    ratio_vals = np.linspace(0.01, 0.80, 80)
    bal = pd.DataFrame({"000001.SZ": ratio_vals * 1e9}, index=dates)
    mcap = pd.DataFrame({"000001.SZ": np.full(80, 1e9)}, index=dates)
    out = spec.compute(margin_balance=bal, market_cap=mcap)
    # min_periods=20: rows 0..18 are NaN, row 19 is finite
    assert np.isnan(out.iloc[18, 0])
    assert np.isfinite(out.iloc[19, 0])
    # At row 79, must equal negative 60d mean (rows 20..79), NOT 20d mean
    expected_60d = -float(np.mean(ratio_vals[20:80]))
    assert np.isclose(out.iloc[79, 0], expected_60d, rtol=1e-10)
    assert not np.isclose(out.iloc[79, 0], -float(np.mean(ratio_vals[60:80])), rtol=1e-2)



def test_gate_ocf_ni_divergence_2q_strictly_causal_under_future_cadence_change():
    """Future restatements or cadence flips must NEVER alter historical outputs."""
    from factor_compute.factors.risk_gates_v12 import _detect_ocf_ni_divergence_2q

    t_full = 220
    cut = 140
    ocf = np.zeros((t_full, 1), dtype=np.float64)
    ni = np.zeros((t_full, 1), dtype=np.float64)
    fin = np.zeros((t_full, 1), dtype=bool)
    ocf[:60, 0] = -5.0
    ni[:60, 0] = 10.0
    ocf[60:cut, 0] = -12.0
    ni[60:cut, 0] = 22.0
    ocf[cut:, 0] = np.linspace(-12.0, -50.0, t_full - cut)
    ni[cut:, 0] = np.linspace(22.0, 80.0, t_full - cut)

    out_full = _detect_ocf_ni_divergence_2q(ocf, ni, fin)
    out_cut = _detect_ocf_ni_divergence_2q(ocf[:cut], ni[:cut], fin[:cut])
    assert np.allclose(out_full[:cut], out_cut, equal_nan=True)
    assert out_full[cut - 1, 0] == 1.0
