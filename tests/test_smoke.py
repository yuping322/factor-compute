"""Full-catalog smoke test: every pure (non-provider) active factor must compute.

This is a regression net for the migration project: any batch that adds a
``FactorSpec`` whose ``compute`` blows up on a well-formed panel, or silently
returns an all-NaN result, is caught here without needing per-factor fixtures.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from factor_compute.catalog import CATALOG

_PERIODS = 520  # covers the longest active lookback (reversal_5y = 504)
_SYMBOLS = ["AAA", "BBB", "CCC"]

# Factors whose formula is legitimately all-NaN or requires more history than
# any reasonable synthetic fixture provides; listed explicitly so a future
# all-NaN regression in an unrelated factor still fails the test.
_KNOWN_DEGENERATE = frozenset(
    {
        "reversal_5y",
        "reversal_2y",
        # T3's sextuple EMA cascade needs ~6x its window of history
        # (lookback=720 for window=120); the fixture's 520 bars legitimately
        # never produce a finite value for this one name.
        "talib_t3_120",
        # non_linear_size is a genuine cross-sectional (same-date,
        # across-symbol) factor requiring at least 5 valid observations per
        # date (see legacy_barra.py); this fixture's universe is only 3
        # symbols wide, so it legitimately never has enough cross-section to
        # produce a finite value.
        "non_linear_size",
    }
)


def _synthetic_panels() -> dict[str, pd.DataFrame]:
    dates = pd.date_range("2015-01-05", periods=_PERIODS, freq="B")
    rng = np.random.default_rng(20260916)
    n, k = len(dates), len(_SYMBOLS)

    log_returns = rng.normal(0.0002, 0.02, size=(n, k))
    close = pd.DataFrame(100.0 * np.exp(np.cumsum(log_returns, axis=0)), index=dates, columns=_SYMBOLS)
    open_ = close.shift(1).bfill() * (1 + rng.normal(0, 0.003, size=(n, k)))
    intraday_range = close.abs() * rng.uniform(0.005, 0.02, size=(n, k))
    high = pd.DataFrame(
        np.maximum(open_.to_numpy(), close.to_numpy()) + intraday_range.to_numpy(),
        index=dates,
        columns=_SYMBOLS,
    )
    low = pd.DataFrame(
        np.minimum(open_.to_numpy(), close.to_numpy()) - intraday_range.to_numpy(),
        index=dates,
        columns=_SYMBOLS,
    )
    volume = pd.DataFrame(rng.lognormal(14, 0.5, size=(n, k)), index=dates, columns=_SYMBOLS)
    amount = volume * close
    turnover_rate = pd.DataFrame(rng.uniform(0.5, 8.0, size=(n, k)), index=dates, columns=_SYMBOLS)
    returns = close.pct_change()
    pre_close = close.shift(1).bfill()
    change = close - pre_close
    change_pct = change / pre_close.mask(pre_close == 0)

    market_cap = close * rng.uniform(5e7, 5e9, size=(1, k))
    circulating_market_cap = market_cap * rng.uniform(0.4, 1.0, size=(1, k))
    positive = pd.DataFrame(rng.uniform(1.0, 50.0, size=(n, k)), index=dates, columns=_SYMBOLS)
    net_inflow = pd.DataFrame(rng.normal(0, 1e6, size=(n, k)), index=dates, columns=_SYMBOLS)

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
        "money_flow.net_inflow": net_inflow,
        "money_flow.super_large_net_inflow": net_inflow * 0.5,
        "money_flow.large_net_inflow": net_inflow * 0.3,
    }
    for field in (
        "pe_ratio", "pe_ttm", "pb_ratio", "ps_ratio", "pcf_ratio", "dv_ratio", "dv_ttm",
    ):
        panels[f"valuation.{field}"] = positive.copy()
    return panels


def _generic_panel(ref: str, *, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Deterministic positive panel for any ``fundamental.*``/``valuation.*``/
    ``provider.*`` ref not covered by a realistic OHLCV-derived fixture above.

    Most such refs are PIT financial fields or provider passthroughs whose
    exact scale does not matter for a "does it compute and produce finite
    values" smoke test; a stable per-ref seed keeps the fixture reproducible.
    """

    seed = abs(hash(ref)) % (2**32)
    rng = np.random.default_rng(seed)
    values = rng.uniform(1.0, 100.0, size=(len(index), len(_SYMBOLS)))
    return pd.DataFrame(values, index=index, columns=_SYMBOLS)


class _PanelRegistry:
    """Wraps the realistic fixture panels with a lazily-synthesised fallback."""

    def __init__(self, panels: dict[str, pd.DataFrame], index: pd.DatetimeIndex) -> None:
        self._panels = dict(panels)
        self._index = index

    def get(self, ref: str) -> pd.DataFrame:
        if ref not in self._panels:
            self._panels[ref] = _generic_panel(ref, index=self._index)
        return self._panels[ref]


@pytest.fixture(scope="module")
def panels() -> _PanelRegistry:
    index = pd.date_range("2015-01-05", periods=_PERIODS, freq="B")
    return _PanelRegistry(_synthetic_panels(), index)


def _pure_specs():
    return [spec for spec in CATALOG.values() if spec.status == "active" and spec.category != "provider"]


@pytest.mark.parametrize("spec", _pure_specs(), ids=lambda spec: spec.name)
def test_pure_spec_computes_on_synthetic_panel(spec, panels: _PanelRegistry) -> None:
    inputs = {arg: panels.get(ref) for arg, ref in spec.inputs.items()}
    result = spec.compute(**inputs)
    assert isinstance(result, (pd.Series, pd.DataFrame)), f"{spec.name} returned {type(result)!r}"
    if spec.name in _KNOWN_DEGENERATE:
        return
    values = result.to_numpy(dtype=float, na_value=np.nan) if hasattr(result, "to_numpy") else np.asarray(result)
    assert np.isfinite(values).any(), f"{spec.name} produced an all-NaN/inf result on a well-formed panel"
