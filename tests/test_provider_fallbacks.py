"""Unit tests for strict-PIT fallback mappings in ParquetStorePanelProvider."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from factor_compute.parquet_tushare_provider import ParquetStorePanelProvider


def _write_parquet(root: Path, layer: str, table: str, df: pd.DataFrame) -> None:
    dst = root / layer / table
    dst.mkdir(parents=True, exist_ok=True)
    df.to_parquet(dst / "2024.parquet", index=False)


def _build_base_store(tmp_path: Path) -> Path:
    dates = pd.bdate_range("2024-01-02", periods=6)
    syms = ["000001.SZ", "000002.SZ", "600000.SH"]
    daily_rows = []
    val_rows = []
    for i, d in enumerate(dates):
        for j, s in enumerate(syms):
            daily_rows.append(
                {
                    "symbol": s,
                    "date": d,
                    "open": 10.0 + i + j,
                    "high": 11.0 + i + j,
                    "low": 9.5 + i + j,
                    "close": 10.5 + i + j,
                    "pre_close": 10.0 + i + j,
                    "volume": 1000.0 * (j + 1),
                    "amount": 10000.0 * (j + 1),
                    "turnover_rate": np.nan,
                    "adjust": "none",
                }
            )
            val_rows.append(
                {
                    "symbol": s,
                    "date": d,
                    "pub_date": d,
                    "market_cap": 1e9 * (j + 1),
                    "pcf_ratio": np.nan,
                    "turnover_ratio": 0.02 + 0.01 * j + 0.001 * i,
                }
            )
    _write_parquet(tmp_path, "daily", "stock_daily", pd.DataFrame(daily_rows))
    _write_parquet(tmp_path, "daily", "stock_valuation", pd.DataFrame(val_rows))
    return tmp_path


def test_turnover_rate_falls_back_to_stock_valuation_and_daily_basic(tmp_path: Path) -> None:
    store = _build_base_store(tmp_path / "store1")
    provider = ParquetStorePanelProvider(store, prefer_adjust="none")
    assert provider._SUPPORTS_FALLBACK_MAPPINGS is True
    tr = provider.load("daily.turnover_rate", "2024-01-02", "2024-01-09", 0)
    assert tr.notna().all().all()
    assert pytest.approx(tr.iloc[0, 0]) == 0.02
    assert pytest.approx(tr.iloc[0, 1]) == 0.03

    # If stock_valuation lacks turnover_ratio, fall back to daily_basic.turnover_rate
    store2 = _build_base_store(tmp_path / "store2")
    sv = pd.read_parquet(store2 / "daily" / "stock_valuation" / "2024.parquet").drop(columns=["turnover_ratio"])
    sv.to_parquet(store2 / "daily" / "stock_valuation" / "2024.parquet", index=False)
    db = sv[["symbol", "date"]].copy()
    db["turnover_rate"] = 0.05
    _write_parquet(store2, "daily", "daily_basic", db)
    p2 = ParquetStorePanelProvider(store2, prefer_adjust="none")
    tr2 = p2.load("daily.turnover_rate", "2024-01-02", "2024-01-09", 0)
    assert np.allclose(tr2.to_numpy(), 0.05)


def test_pcf_ratio_strict_pit_fallback_from_operating_cf(tmp_path: Path) -> None:
    store = _build_base_store(tmp_path)
    cf = pd.DataFrame(
        [
            {"symbol": "000001.SZ", "report_date": "2023-12-31", "pub_date": "2024-01-04", "operating_cf": 1e8},
            {"symbol": "000002.SZ", "report_date": "2023-12-31", "pub_date": "2024-01-04", "operating_cf": 0.0},
            {"symbol": "600000.SH", "report_date": "2023-12-31", "pub_date": "2024-01-08", "operating_cf": 5e8},
        ]
    )
    _write_parquet(store, "quarterly", "financial_cashflow", cf)
    provider = ParquetStorePanelProvider(store, prefer_adjust="none")
    pcf = provider.load("valuation.pcf_ratio", "2024-01-02", "2024-01-09", 0)
    # Before pub_date (2024-01-04) must remain NaN (zero lookahead)
    assert pd.isna(pcf.loc[pd.Timestamp("2024-01-03"), "000001.SZ"])
    assert pytest.approx(pcf.loc[pd.Timestamp("2024-01-04"), "000001.SZ"]) == 10.0
    # Zero operating_cf must stay NaN (no inf)
    assert pd.isna(pcf.loc[pd.Timestamp("2024-01-04"), "000002.SZ"])
    # Later pub_date stays masked until 2024-01-08
    assert pd.isna(pcf.loc[pd.Timestamp("2024-01-05"), "600000.SH"])
    assert pytest.approx(pcf.loc[pd.Timestamp("2024-01-08"), "600000.SH"]) == 6.0


def test_fina_indicator_yoy_strict_pit_fallbacks(tmp_path: Path) -> None:
    store = _build_base_store(tmp_path)
    inc = pd.DataFrame(
        [
            {
                "symbol": "000001.SZ",
                "report_date": "2023-12-31",
                "pub_date": "2024-01-04",
                "operating_revenue": 100.0,
                "net_profit": 20.0,
                "operating_revenue_yoy": np.nan,
                "net_profit_yoy": np.nan,
            }
        ]
    )
    fi = pd.DataFrame(
        [
            {
                "symbol": "000001.SZ",
                "report_date": "2023-12-31",
                "pub_date": "2024-01-04",
                "or_yoy": 15.0,
                "netprofit_yoy": 25.0,
                "netprofit_cut_yoy": -10.0,
            }
        ]
    )
    _write_parquet(store, "quarterly", "financial_income", inc)
    _write_parquet(store, "quarterly", "fina_indicator", fi)
    provider = ParquetStorePanelProvider(store, prefer_adjust="none")

    rev_yoy = provider.load("pit.operating_revenue_yoy", "2024-01-02", "2024-01-09", 0)
    np_yoy = provider.load("pit.net_profit_yoy", "2024-01-02", "2024-01-09", 0)
    cut_yoy = provider.load("pit.net_profit_cut_yoy", "2024-01-02", "2024-01-09", 0)
    cut_yoy_pct = provider.load("pit.net_profit_cut_yoy_pct", "2024-01-02", "2024-01-09", 0)

    # Strict PIT masking before pub_date
    for p in (rev_yoy, np_yoy, cut_yoy, cut_yoy_pct):
        assert pd.isna(p.loc[pd.Timestamp("2024-01-03"), "000001.SZ"])
    # operating_revenue_yoy & net_profit_yoy are percentage points (matching financial_income)
    assert pytest.approx(rev_yoy.loc[pd.Timestamp("2024-01-04"), "000001.SZ"]) == 15.0
    assert pytest.approx(np_yoy.loc[pd.Timestamp("2024-01-04"), "000001.SZ"]) == 25.0
    # net_profit_cut_yoy is a ratio (multiplied by 100 in _PERCENT_INPUTS for _pct)
    assert pytest.approx(cut_yoy.loc[pd.Timestamp("2024-01-04"), "000001.SZ"]) == -0.10
    assert pytest.approx(cut_yoy_pct.loc[pd.Timestamp("2024-01-04"), "000001.SZ"]) == -10.0


def test_block_trade_count_fallback_counts_rows(tmp_path: Path) -> None:
    store = _build_base_store(tmp_path)
    bt = pd.DataFrame(
        [
            {"symbol": "000001.SZ", "date": "2024-01-03", "price": 10.0, "volume": 1000.0, "amount": 10000.0},
            {"symbol": "000001.SZ", "date": "2024-01-03", "price": 10.1, "volume": 2000.0, "amount": 20200.0},
            {"symbol": "000002.SZ", "date": "2024-01-03", "price": 12.0, "volume": 500.0, "amount": 6000.0},
        ]
    )
    _write_parquet(store, "daily", "block_trade", bt)
    provider = ParquetStorePanelProvider(store, prefer_adjust="none")
    cnt = provider.load("block_trade.count", "2024-01-02", "2024-01-09", 0)
    assert cnt.loc[pd.Timestamp("2024-01-03"), "000001.SZ"] == 2.0
    assert cnt.loc[pd.Timestamp("2024-01-03"), "000002.SZ"] == 1.0
    assert cnt.loc[pd.Timestamp("2024-01-03"), "600000.SH"] == 0.0
    assert cnt.loc[pd.Timestamp("2024-01-02"), "000001.SZ"] == 0.0


def test_news_sentiment_zscore_cross_sectional_fallback(tmp_path: Path) -> None:
    store = _build_base_store(tmp_path)
    ns = pd.DataFrame(
        [
            {"symbol": "000001.SZ", "date": "2024-01-03", "sentiment_mean": 1.0, "sentiment_zscore": np.nan},
            {"symbol": "000002.SZ", "date": "2024-01-03", "sentiment_mean": 2.0, "sentiment_zscore": np.nan},
            {"symbol": "600000.SH", "date": "2024-01-03", "sentiment_mean": 3.0, "sentiment_zscore": np.nan},
            {"symbol": "000001.SZ", "date": "2024-01-04", "sentiment_mean": 100.0, "sentiment_zscore": np.nan},
            {"symbol": "000002.SZ", "date": "2024-01-04", "sentiment_mean": 200.0, "sentiment_zscore": np.nan},
            {"symbol": "600000.SH", "date": "2024-01-04", "sentiment_mean": 300.0, "sentiment_zscore": np.nan},
        ]
    )
    _write_parquet(store, "daily", "news_sentiment_daily", ns)
    provider = ParquetStorePanelProvider(store, prefer_adjust="none")
    z = provider.load("news.sentiment_zscore", "2024-01-02", "2024-01-09", 0)
    # Cross-sectional z-scores: mean 0, std 1, invariant to future date values
    assert pytest.approx(z.loc[pd.Timestamp("2024-01-03"), "000001.SZ"]) == -1.0
    assert pytest.approx(z.loc[pd.Timestamp("2024-01-03"), "000002.SZ"]) == 0.0
    assert pytest.approx(z.loc[pd.Timestamp("2024-01-03"), "600000.SH"]) == 1.0
    assert pytest.approx(z.loc[pd.Timestamp("2024-01-04"), "600000.SH"]) == 1.0
    assert pd.isna(z.loc[pd.Timestamp("2024-01-02"), "000001.SZ"])


def test_qdata_panel_provider_fallbacks_parity() -> None:
    import sys
    import types

    from factor_compute.qdata_provider import QDataPanelProvider

    if "qdata" not in sys.modules:
        fake_qdata = types.ModuleType("qdata")

        class _FakeDataQuery:
            def __init__(self, dataset: str, **kwargs) -> None:
                self.dataset = dataset
                self.columns = tuple(kwargs.get("columns", ()))
                self.start = kwargs.get("start")
                self.end = kwargs.get("end")

        fake_qdata.DataQuery = _FakeDataQuery  # type: ignore[attr-defined]
        sys.modules["qdata"] = fake_qdata

    dates = pd.bdate_range("2024-01-02", periods=6)
    syms = ["000001.SZ", "000002.SZ", "600000.SH"]
    daily_rows = [
        {
            "symbol": s,
            "date": d,
            "close": 10.0 + i + j,
            "turnover_rate": np.nan,
        }
        for i, d in enumerate(dates)
        for j, s in enumerate(syms)
    ]
    val_rows = [
        {
            "symbol": s,
            "date": d,
            "pub_date": d,
            "market_cap": 1e9 * (j + 1),
            "pcf_ratio": np.nan,
            "turnover_ratio": 0.02 + 0.01 * j,
        }
        for i, d in enumerate(dates)
        for j, s in enumerate(syms)
    ]
    datasets = {
        "trading_calendar": pd.DataFrame({"date": dates, "is_trading_day": True}),
        "stock_daily": pd.DataFrame(daily_rows),
        "stock_valuation": pd.DataFrame(val_rows),
        "financial_cashflow": pd.DataFrame(
            [
                {
                    "symbol": "000001.SZ",
                    "report_date": "2023-12-31",
                    "pub_date": "2024-01-04",
                    "report_type": "1",
                    "operating_cf": 1e8,
                },
                {
                    "symbol": "000002.SZ",
                    "report_date": "2023-12-31",
                    "pub_date": "2024-01-04",
                    "report_type": "1",
                    "operating_cf": 0.0,
                },
            ]
        ),
        "financial_income": pd.DataFrame(
            [
                {
                    "symbol": "000001.SZ",
                    "report_date": "2023-12-31",
                    "pub_date": "2024-01-04",
                    "report_type": "1",
                    "operating_revenue": 100.0,
                    "net_profit": 20.0,
                    "operating_revenue_yoy": np.nan,
                    "net_profit_yoy": np.nan,
                }
            ]
        ),
        "fina_indicator": pd.DataFrame(
            [
                {
                    "symbol": "000001.SZ",
                    "report_date": "2023-12-31",
                    "pub_date": "2024-01-04",
                    "report_type": "1",
                    "or_yoy": 15.0,
                    "netprofit_yoy": 25.0,
                    "netprofit_cut_yoy": -10.0,
                }
            ]
        ),
        "block_trade": pd.DataFrame(
            [
                {"symbol": "000001.SZ", "date": "2024-01-03", "amount": 100.0},
                {"symbol": "000001.SZ", "date": "2024-01-03", "amount": 200.0},
                {"symbol": "000002.SZ", "date": "2024-01-03", "amount": 50.0},
            ]
        ),
        "news_sentiment_daily": pd.DataFrame(
            [
                {"symbol": "000001.SZ", "date": "2024-01-03", "sentiment_mean": 1.0},
                {"symbol": "000002.SZ", "date": "2024-01-03", "sentiment_mean": 2.0},
                {"symbol": "600000.SH", "date": "2024-01-03", "sentiment_mean": 3.0},
            ]
        ),
    }

    class _FakeResult:
        def __init__(self, frame: pd.DataFrame) -> None:
            self._frame = frame
            self.warnings = ()
            self.status = "OK" if not frame.empty else "EMPTY"

        def raise_for_failure(self) -> None:
            return None

        def require_complete(self) -> None:
            return None

        def to_pandas(self) -> pd.DataFrame:
            return self._frame.copy()

    class _FakeClient:
        resolved_snapshot_id = "snap_test"

        def snapshot(self, snapshot_id: str):
            return self

        def query(self, q):
            df = datasets.get(q.dataset, pd.DataFrame())
            if q.columns and not df.empty:
                cols = [c for c in q.columns if c in df.columns]
                df = df[cols]
            return _FakeResult(df)

    provider = QDataPanelProvider(_FakeClient(), instruments=syms, strict=False)
    assert provider._SUPPORTS_FALLBACK_MAPPINGS is True

    tr = provider.load("daily.turnover_rate", "2024-01-02", "2024-01-09", 0)
    assert pytest.approx(tr.loc[pd.Timestamp("2024-01-02"), "000001.SZ"]) == 0.02
    assert pytest.approx(tr.loc[pd.Timestamp("2024-01-02"), "000002.SZ"]) == 0.03

    pcf = provider.load("valuation.pcf_ratio", "2024-01-02", "2024-01-09", 0)
    assert pd.isna(pcf.loc[pd.Timestamp("2024-01-03"), "000001.SZ"])
    assert pytest.approx(pcf.loc[pd.Timestamp("2024-01-04"), "000001.SZ"]) == 10.0
    assert pd.isna(pcf.loc[pd.Timestamp("2024-01-04"), "000002.SZ"])

    rev_yoy = provider.load("pit.operating_revenue_yoy", "2024-01-02", "2024-01-09", 0)
    np_yoy = provider.load("pit.net_profit_yoy", "2024-01-02", "2024-01-09", 0)
    cut_yoy = provider.load("pit.net_profit_cut_yoy", "2024-01-02", "2024-01-09", 0)
    cut_yoy_pct = provider.load("pit.net_profit_cut_yoy_pct", "2024-01-02", "2024-01-09", 0)
    assert pd.isna(rev_yoy.loc[pd.Timestamp("2024-01-03"), "000001.SZ"])
    assert pytest.approx(rev_yoy.loc[pd.Timestamp("2024-01-04"), "000001.SZ"]) == 15.0
    assert pytest.approx(np_yoy.loc[pd.Timestamp("2024-01-04"), "000001.SZ"]) == 25.0
    assert pytest.approx(cut_yoy.loc[pd.Timestamp("2024-01-04"), "000001.SZ"]) == -0.10
    assert pytest.approx(cut_yoy_pct.loc[pd.Timestamp("2024-01-04"), "000001.SZ"]) == -10.0

    cnt = provider.load("block_trade.count", "2024-01-02", "2024-01-09", 0)
    assert cnt.loc[pd.Timestamp("2024-01-03"), "000001.SZ"] == 2.0
    assert cnt.loc[pd.Timestamp("2024-01-03"), "000002.SZ"] == 1.0
    assert cnt.loc[pd.Timestamp("2024-01-03"), "600000.SH"] == 0.0

    z = provider.load("news.sentiment_zscore", "2024-01-02", "2024-01-09", 0)
    assert pytest.approx(z.loc[pd.Timestamp("2024-01-03"), "000001.SZ"]) == -1.0
    assert pytest.approx(z.loc[pd.Timestamp("2024-01-03"), "000002.SZ"]) == 0.0
    assert pytest.approx(z.loc[pd.Timestamp("2024-01-03"), "600000.SH"]) == 1.0

