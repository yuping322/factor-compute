"""Shared synthetic-panel fixture for the smoke test and the numeric snapshot.

Both tests/test_smoke.py and tools/dump_factor_values_snapshot.py need the
exact same fixed panel to mean anything (the snapshot is a fingerprint of
what a spec computes *on this panel*); this used to live in test_smoke.py
with the snapshot dumper reaching back into tests/ via sys.path + import to
get it, which made tools/ depend on tests/ while tests/ also depend on
tools/ (to load the dumper for regeneration). Living here, only tests/
depends on tools/ -- the direction the "regenerate with tools/dump_*.py"
docstrings already assume.
"""

from __future__ import annotations

import zlib

import numpy as np
import pandas as pd

PERIODS = 520  # covers the longest active lookback (reversal_5y = 504)
SYMBOLS = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]
INDUSTRY_CODES_SW_L1 = ["801010", "801010", "801020", "801020", "801030", "801030"]
INDUSTRY_CODES_SW_L2 = ["801011", "801011", "801021", "801021", "801031", "801031"]
INDUSTRY_CODES_CITIC_L1 = ["CI005001", "CI005001", "CI005002", "CI005002", "CI005003", "CI005003"]

# Factors whose formula is legitimately all-NaN or requires more history than
# any reasonable synthetic fixture provides; listed explicitly so a future
# all-NaN regression in an unrelated factor still fails the test.
KNOWN_DEGENERATE = frozenset(
    {
        "reversal_5y",
        "reversal_2y",
        # T3's sextuple EMA cascade needs ~6x its window of history
        # (lookback=720 for window=120); the fixture's 520 bars legitimately
        # never produce a finite value for this one name.
        "talib_t3_120",
        # Cluster factors requiring >=5 stocks per cluster to form non-NaN output.
        "cl_lead_lag_cross_mom_5_20",
        "cl_rel_ep_divergence",
        "cl_rel_rev_growth_spread",
        "cl_flow_diffusion_10d",
        # Industry-group factors requiring specific multi-stock/event conditions.
        "ha_mainline_follower_revgrowth",
        "gate_ar_inv_surge_anomaly",
        # Wide-gap event factor on the smooth 0.3%-std synthetic open.
        "ha_unclosed_gap_solidbar",
        # PIT fundamental depth factors requiring non-degenerate quarterly ratios/columns.
        "fund_capex_to_dep_inflection_pit",
        "fund_contract_liab_to_rev_chg_pit",
        "fund_cash_sales_quality_pit",
    }
)


def synthetic_panels() -> dict[str, pd.DataFrame]:
    dates = pd.date_range("2015-01-05", periods=PERIODS, freq="B")
    rng = np.random.default_rng(20260916)
    n, k = len(dates), len(SYMBOLS)

    log_returns = rng.normal(0.0002, 0.02, size=(n, k))
    close = pd.DataFrame(
        np.round(100.0 * np.exp(np.cumsum(log_returns, axis=0)), 4),
        index=dates,
        columns=SYMBOLS,
    )
    open_ = close.shift(1).bfill() * (1 + rng.normal(0, 0.003, size=(n, k)))
    intraday_range = close.abs() * rng.uniform(0.005, 0.02, size=(n, k))
    high = pd.DataFrame(
        np.maximum(open_.to_numpy(), close.to_numpy()) + intraday_range.to_numpy(),
        index=dates,
        columns=SYMBOLS,
    )
    low = pd.DataFrame(
        np.minimum(open_.to_numpy(), close.to_numpy()) - intraday_range.to_numpy(),
        index=dates,
        columns=SYMBOLS,
    )
    volume = pd.DataFrame(
        np.round(rng.lognormal(14, 0.5, size=(n, k)), 2),
        index=dates,
        columns=SYMBOLS,
    )
    vwap = (high + low + close) / 3.0
    amount = volume * vwap
    turnover_rate = pd.DataFrame(
        rng.uniform(0.5, 8.0, size=(n, k)), index=dates, columns=SYMBOLS
    )
    returns = close.pct_change()
    pre_close = close.shift(1).bfill()
    change = close - pre_close
    change_pct = change / pre_close.mask(pre_close == 0)

    market_cap = close * rng.uniform(5e7, 5e9, size=(1, k))
    circulating_market_cap = market_cap * rng.uniform(0.4, 1.0, size=(1, k))
    pe_ratio = pd.DataFrame(
        rng.uniform(8.0, 45.0, size=(n, k)), index=dates, columns=SYMBOLS
    )
    pe_ttm = pe_ratio * pd.DataFrame(
        rng.uniform(0.92, 1.08, size=(n, k)), index=dates, columns=SYMBOLS
    )
    pb_ratio = pd.DataFrame(
        rng.uniform(0.8, 6.0, size=(n, k)), index=dates, columns=SYMBOLS
    )
    ps_ratio = pd.DataFrame(
        rng.uniform(0.5, 10.0, size=(n, k)), index=dates, columns=SYMBOLS
    )
    pcf_ratio = pd.DataFrame(
        rng.uniform(5.0, 40.0, size=(n, k)), index=dates, columns=SYMBOLS
    )
    dv_ratio = pd.DataFrame(
        rng.uniform(0.2, 6.0, size=(n, k)), index=dates, columns=SYMBOLS
    )
    dv_ttm = dv_ratio * pd.DataFrame(
        rng.uniform(0.90, 1.10, size=(n, k)), index=dates, columns=SYMBOLS
    )
    net_inflow = pd.DataFrame(
        rng.normal(0, 1e6, size=(n, k)), index=dates, columns=SYMBOLS
    )
    sw_l1 = pd.DataFrame(
        np.tile(INDUSTRY_CODES_SW_L1[:k], (n, 1)), index=dates, columns=SYMBOLS
    )
    sw_l2 = pd.DataFrame(
        np.tile(INDUSTRY_CODES_SW_L2[:k], (n, 1)), index=dates, columns=SYMBOLS
    )
    citic_l1 = pd.DataFrame(
        np.tile(INDUSTRY_CODES_CITIC_L1[:k], (n, 1)), index=dates, columns=SYMBOLS
    )

    panels: dict[str, pd.DataFrame] = {
        "daily.close": close,
        "daily.open": open_,
        "daily.high": high,
        "daily.low": low,
        "daily.volume": volume,
        "daily.amount": amount,
        "daily.turnover_rate": turnover_rate,
        "daily.returns": returns,
        "daily.pre_close": pre_close,
        "daily.change": change,
        "daily.change_pct": change_pct,
        "valuation.market_cap": market_cap,
        "valuation.circulating_market_cap": circulating_market_cap,
        "valuation.pe_ratio": pe_ratio,
        "valuation.pe_ttm": pe_ttm,
        "valuation.pb_ratio": pb_ratio,
        "valuation.ps_ratio": ps_ratio,
        "valuation.pcf_ratio": pcf_ratio,
        "valuation.dv_ratio": dv_ratio,
        "valuation.dv_ttm": dv_ttm,
        "money_flow.net_inflow": net_inflow,
        "money_flow.super_large_net_inflow": net_inflow * 0.5,
        "money_flow.large_net_inflow": net_inflow * 0.3,
        "industry.sw_l1": sw_l1,
        "industry.sw_l2": sw_l2,
        "industry.citic_l1": citic_l1,
        "industry.industry": sw_l1.copy(),
        "industry.industry_code": sw_l1.copy(),
    }
    return panels


def generic_panel(ref: str, *, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Deterministic positive panel for any ``fundamental.*``/``valuation.*``/
    ``provider.*`` ref not covered by a realistic OHLCV-derived fixture above.

    Most such refs are PIT financial fields or provider passthroughs whose
    exact scale does not matter for a "does it compute and produce finite
    values" smoke test; a stable per-ref seed keeps the fixture reproducible.
    """

    seed = zlib.crc32(ref.encode("utf-8"))
    rng = np.random.default_rng(seed)
    values = rng.uniform(1.0, 100.0, size=(len(index), len(SYMBOLS)))
    return pd.DataFrame(values, index=index, columns=SYMBOLS)


class PanelRegistry:
    """Wraps the realistic fixture panels with a lazily-synthesised fallback."""

    def __init__(
        self, panels: dict[str, pd.DataFrame], index: pd.DatetimeIndex
    ) -> None:
        self._panels = dict(panels)
        self._index = index

    def get(self, ref: str) -> pd.DataFrame:
        if ref not in self._panels:
            self._panels[ref] = generic_panel(ref, index=self._index)
        return self._panels[ref]


def pure_specs():
    """Every active, non-provider spec in the default CATALOG."""

    from factor_compute.catalog import CATALOG

    return [
        spec
        for spec in CATALOG.values()
        if spec.status == "active" and spec.category != "provider"
    ]
