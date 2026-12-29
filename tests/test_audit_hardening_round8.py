"""Round 8 post-freeze factor computation correctness audit regression tests."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from factor_compute import CATALOG, FactorRunner
from factor_compute.catalog import FactorCatalog
from factor_compute.factors._panel_ops import compute_chip_panels
from factor_compute.model import FactorSpec
from factor_compute.qdata_provider import _as_of_panel
from run_factors import _PanelCache


def test_chip_panels_late_ipo_no_future_leak() -> None:
    """Late-IPO / suspended stock must not leak future validity into historical bars."""
    n_days = 60
    cut = 40
    dates = pd.bdate_range("2025-01-02", periods=n_days)
    rng = np.random.default_rng(20261228)

    close = pd.DataFrame(
        {
            "FULL": 10.0 * np.exp(np.cumsum(rng.normal(0.0, 0.02, n_days))),
            "LATE": 20.0 * np.exp(np.cumsum(rng.normal(0.0, 0.02, n_days))),
        },
        index=dates,
    )
    # LATE only starts trading on bar 25 -> 15 valid bars before cut (bar 40),
    # and 35 valid bars in total across the full 60-bar panel.
    close.loc[dates[:25], "LATE"] = np.nan
    high = close * 1.02
    low = close * 0.98
    turnover = pd.DataFrame(0.03, index=dates, columns=close.columns)

    full = compute_chip_panels(close, high, low, turnover)
    trunc = compute_chip_panels(
        close.iloc[:cut], high.iloc[:cut], low.iloc[:cut], turnover.iloc[:cut]
    )

    for key in ("chip_asr", "chip_cyqk_c", "chip_ckdw", "chip_prp"):
        # Historical overlap must be bit-for-bit identical (no future-data leak)
        pd.testing.assert_frame_equal(full[key].iloc[:cut], trunc[key])
        # LATE has only 15 valid bars before cut (< 20 min_days), so must be all-NaN before bar 44
        assert full[key].loc[dates[:44], "LATE"].isna().all()
        # Once LATE reaches 20 causal valid bars (bar 44 onward), it emits finite values
        assert full[key].loc[dates[44:], "LATE"].notna().all()


def test_chip_panel_cache_invalidates_on_in_place_mutation() -> None:
    """In-place mutation of input DataFrames must never return stale cached chip panels."""
    dates = pd.bdate_range("2025-01-02", periods=35)
    rng = np.random.default_rng(7)
    close = pd.DataFrame(
        {"A": 10.0 * np.exp(np.cumsum(rng.normal(0.0, 0.02, 35)))}, index=dates
    )
    high = close * 1.02
    low = close * 0.98
    turnover = pd.DataFrame({"A": 0.04}, index=dates)

    first = compute_chip_panels(close, high, low, turnover)["chip_ckdw"].copy()
    # Mutate close in-place (same object id, same shape, same index)
    close.iloc[-1, 0] = close.iloc[-1, 0] * 1.8
    high.iloc[-1, 0] = close.iloc[-1, 0] * 1.02
    low.iloc[-1, 0] = close.iloc[-1, 0] * 0.98

    second = compute_chip_panels(close, high, low, turnover)["chip_ckdw"]
    assert not np.isclose(first.iloc[-1, 0], second.iloc[-1, 0])


def test_runner_preserves_single_column_macro_panel_alignment() -> None:
    """FactorRunner._load_inputs must not corrupt 1-col macro panels or pollute stock columns."""
    captured: dict[str, pd.DataFrame] = {}

    def macro_ratio(close: pd.DataFrame, macro: pd.DataFrame) -> pd.DataFrame:
        captured["close"] = close
        captured["macro"] = macro
        return close.div(macro.iloc[:, 0], axis=0)

    cat = FactorCatalog()
    cat.add(
        FactorSpec(
            name="test_macro_ratio",
            compute=macro_ratio,
            inputs={"close": "daily.close", "macro": "macro.rate"},
            lookback=1,
            category="macro",
        )
    )
    idx = pd.bdate_range("2025-01-02", periods=5)
    close_df = pd.DataFrame({"000001.SZ": [10.0] * 5, "000002.SZ": [20.0] * 5}, index=idx)
    macro_df = pd.DataFrame({"CN10Y": [2.0] * 5}, index=idx)

    res = FactorRunner(cat).compute(
        ["test_macro_ratio"],
        panels={"daily.close": close_df, "macro.rate": macro_df},
        output="wide",
    )
    assert list(captured["close"].columns) == ["000001.SZ", "000002.SZ"]
    assert list(captured["macro"].columns) == ["CN10Y"]
    assert list(res.columns.get_level_values("symbol")) == ["000001.SZ", "000002.SZ"]
    assert np.allclose(res[("test_macro_ratio", "000001.SZ")].to_numpy(), 5.0)
    assert np.allclose(res[("test_macro_ratio", "000002.SZ")].to_numpy(), 10.0)


def test_run_factors_panel_cache_reloads_when_lookback_or_range_expands() -> None:
    """_PanelCache must reload from provider if requested lookback or date range exceeds cached coverage."""
    dates = pd.bdate_range("2025-01-02", periods=40)
    full_panel = pd.DataFrame({"A": np.arange(40.0)}, index=dates)
    calls: list[tuple[str, str | None, str | None, int]] = []

    class FakeProvider:
        def load(self, reference: str, start: str | None, end: str | None, lookback: int) -> pd.DataFrame:
            calls.append((reference, start, end, lookback))
            end_ts = pd.Timestamp(end) if end else dates[-1]
            start_ts = pd.Timestamp(start) if start else dates[0]
            prior = dates[dates < start_ts]
            s = prior[-lookback] if lookback > 0 and len(prior) >= lookback else dates[0]
            return full_panel.loc[(full_panel.index >= s) & (full_panel.index <= end_ts)]

    cache = _PanelCache(FakeProvider(), {"daily.close": 5}, "2025-02-03", "2025-02-14")
    p1 = cache("daily.close", "2025-02-03", "2025-02-14", 5)
    # Larger lookback than cached must trigger reload and match uncached
    p2 = cache("daily.close", "2025-02-03", "2025-02-14", 15)
    assert len(calls) == 2
    assert len(p2) > len(p1)
    # Later end date must trigger reload
    p3 = cache("daily.close", "2025-02-03", "2025-02-24", 15)
    assert len(calls) == 3
    assert p3.index[-1] > p2.index[-1]


def test_zero_and_negative_inputs_no_runtime_warnings() -> None:
    """Zero and negative edge-case panels must not trigger divide/log RuntimeWarnings."""
    dates = pd.bdate_range("2024-01-02", periods=40)
    cols = ["A", "B", "C", "D"]
    zero = pd.DataFrame(0.0, index=dates, columns=cols)
    neg = pd.DataFrame(-5.0, index=dates, columns=cols)
    ind = pd.DataFrame("801010", index=dates, columns=cols)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for name in ("ha_mainline_follower_revgrowth", "ha_inv_ar_quality_inflect"):
            spec = CATALOG.get(name)
            kw = {p: (ind if r.startswith("industry.") else zero) for p, r in spec.inputs.items()}
            res = spec.compute(**kw)
            assert res.shape == zero.shape

        for name in (
            "chip_inst_breadth_concentration_60d",
            "qlib_alpha158_CORR5",
            "qlib_alpha158_CORR10",
            "qlib_alpha158_CORR20",
        ):
            spec = CATALOG.get(name)
            kw = {p: neg for p in spec.inputs}
            res = spec.compute(**kw)
            assert res.shape == neg.shape


def test_all_nan_inputs_do_not_produce_bogus_finite_values() -> None:
    """All-NaN input panels must yield all-NaN outputs (never unconditional 0.0 / 4.0 / -2.999)."""
    dates = pd.bdate_range("2024-01-02", periods=40)
    cols = ["A", "B", "C", "D"]
    all_nan = pd.DataFrame(np.nan, index=dates, columns=cols, dtype=float)

    names = (
        "aroon_up_25",
        "aroon_down_25",
        "aroon_down",
        "talib_aroon_14_up",
        "talib_aroon_14_down",
        "talib_AROONOSC_14",
        "talib_AROON_14",
        "talib_PLUS_DM_14",
        "talib_MINUS_DM_14",
        "qlib_alpha158_CNTP10",
        "qlib_alpha158_CNTN10",
        "qlib_alpha158_CNTD10",
        "jump_risk_overnight_20",
        "M_SCORE",
    )
    for name in names:
        spec = CATALOG.get(name)
        res = spec.compute(**{p: all_nan for p in spec.inputs})
        assert res.isna().all().all(), f"{name} produced finite values on all-NaN input"


def test_as_of_panel_handles_pre_1970_dates_and_multiple_restatements() -> None:
    """_as_of_panel must preserve pre-1970 dates and handle multiple restatements strictly PIT."""
    # Pre-1970 dates (negative epoch ns) + same-period restatement + prior-period late restatement
    frame = pd.DataFrame(
        {
            "symbol": ["S1", "S1", "S1", "S1"],
            "report_date": ["1968-03-31", "1968-03-31", "1968-06-30", "1968-03-31"],
            "pub_date": ["1968-04-20", "1968-05-10", "1968-08-15", "1968-09-01"],
            "val": [100.0, 110.0, 200.0, 120.0],
        }
    )
    eval_dates = pd.DatetimeIndex(["1968-04-10", "1968-04-25", "1968-05-15", "1968-08-20", "1968-09-05"])
    panel = _as_of_panel(
        frame,
        value_field="val",
        evaluation_dates=eval_dates,
        instruments=["S1"],
        date_field="report_date",
        require_published=True,
    )
    assert np.isnan(panel.loc["1968-04-10", "S1"])
    assert panel.loc["1968-04-25", "S1"] == 100.0
    assert panel.loc["1968-05-15", "S1"] == 110.0
    assert panel.loc["1968-08-20", "S1"] == 200.0
    # Late restatement of older Q1 on 1968-09-01 must NOT overwrite newer Q2 (200.0)
    assert panel.loc["1968-09-05", "S1"] == 200.0


def test_independent_numerical_reference_core_families() -> None:
    """Independent first-principles NumPy/Pandas verification of core factor formulas."""
    rng = np.random.default_rng(123)
    dates = pd.bdate_range("2024-01-02", periods=60)
    cols = ["S0", "S1", "S2", "S3"]
    c = pd.DataFrame(50.0 * np.exp(np.cumsum(rng.normal(0.0, 0.02, (60, 4)), axis=0)), index=dates, columns=cols)
    o = c.shift(1).bfill() * (1.0 + rng.normal(0.0, 0.005, (60, 4)))
    h = np.maximum(o, c) * (1.0 + rng.uniform(0.005, 0.02, (60, 4)))
    low_panel = np.minimum(o, c) * (1.0 - rng.uniform(0.005, 0.02, (60, 4)))
    v = pd.DataFrame(rng.lognormal(12.0, 0.3, (60, 4)), index=dates, columns=cols)

    # Momentum 20
    got_mom20 = CATALOG.get("momentum_20").compute(close=c)
    ref_mom20 = c / c.shift(20) - 1.0
    np.testing.assert_allclose(got_mom20.iloc[20:].to_numpy(), ref_mom20.iloc[20:].to_numpy(), rtol=1e-9)

    # Realized volatility 20 (annualized ddof=1)
    got_vol20 = CATALOG.get("volatility_20").compute(close=c)
    ref_vol20 = c.pct_change().rolling(20).std(ddof=1) * np.sqrt(252.0)
    np.testing.assert_allclose(got_vol20.iloc[21:].to_numpy(), ref_vol20.iloc[21:].to_numpy(), rtol=1e-8)

    # Parkinson volatility 20
    got_pk20 = CATALOG.get("parkinson_vol_20").compute(high=h, low=low_panel)
    ref_pk20 = np.sqrt((np.log(h / low_panel) ** 2).rolling(20).mean() / (4.0 * np.log(2.0)) * 252.0)
    np.testing.assert_allclose(got_pk20.iloc[20:].to_numpy(), ref_pk20.iloc[20:].to_numpy(), rtol=1e-8)

    # Garman-Klass volatility 20
    got_gk20 = CATALOG.get("garman_klass_vol_20").compute(open_=o, high=h, low=low_panel, close=c)
    gk_bar = 0.5 * (np.log(h / low_panel) ** 2) - (2.0 * np.log(2.0) - 1.0) * (np.log(c / o) ** 2)
    ref_gk20 = np.sqrt(gk_bar.rolling(20).mean().clip(lower=0.0) * 252.0)
    np.testing.assert_allclose(got_gk20.iloc[20:].to_numpy(), ref_gk20.iloc[20:].to_numpy(), rtol=1e-8)

    # OBV
    got_obv = CATALOG.get("obv").compute(close=c, volume=v)
    ref_obv = (np.sign(c.diff()).fillna(0.0) * v).cumsum()
    np.testing.assert_allclose(got_obv.iloc[1:].to_numpy(), ref_obv.iloc[1:].to_numpy(), rtol=1e-7)

    # Alpha101_006 (-corr(open, volume, 10))
    got_a006 = CATALOG.get("alpha101_006").compute(open_=o, volume=v)
    ref_a006 = -1.0 * o.rolling(10).corr(v)
    np.testing.assert_allclose(got_a006.iloc[10:].to_numpy(), ref_a006.iloc[10:].to_numpy(), rtol=1e-7)


def test_chip_cache_uses_callers_timezone():
    close = pd.DataFrame({"A": np.arange(1., 31.)}, index=pd.date_range("2026-01-01 21:00", periods=30, tz="UTC"))
    for panel in (close, close.tz_convert("Asia/Shanghai")):
        result = compute_chip_panels(panel, panel * 1.05, panel * .95, panel * 0 + .01)
        assert result["chip_asr"].index.equals(panel.index)
