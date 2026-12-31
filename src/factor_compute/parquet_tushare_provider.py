"""Parquet-store and Tushare Pro panel providers for factor-compute (v6).

Provides three composable, strict point-in-time (PIT) ``PanelProvider`` adapters:

* ``ParquetStorePanelProvider`` — reads coarse-parquet stores such as
  ``Shared_Quant_Market_Data_ZZ800`` (flat or nested ``daily/``, ``quarterly/``,
  ``meta/``, ``event/`` layout). Excludes ``_source == 'synthetic_fixture'`` rows,
  aligns all financial/event tables strictly by ``pub_date`` / ``announce_date``,
  and supports optional ``llm_scores.parquet`` & ``esg_ratings.parquet`` hooks.
* ``TusharePanelProvider`` — fetches live panels from Tushare Pro via
  ``token=...`` or ``os.environ['TUSHARE_TOKEN']`` (never persisted). Supports
  daily, daily_basic, moneyflow, index_daily, index_dailybasic, cn_pmi, sf_month,
  moneyflow_hsgt, report_rc, top_inst, cb_daily, fut_daily, forecast, repurchase,
  share_float, pledge_stat, fina_audit, and top10_holders.
* ``CompositePanelProvider`` — chains providers in priority order (local parquet
  store first, live Tushare Pro fallback on demand).
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pandas as pd
import quant_core.factors as qf

from .execution import PanelProvider
from .qdata_provider import (
    _ANALYST_FIELDS,
    _ATTENTION_FIELDS,
    _BLOCK_TRADE_FIELDS,
    _CB_FIELDS,
    _CROSS_ASSET_FIELDS,
    _DAILY_FIELDS,
    _DERIVED_DAILY_FIELDS,
    _DERIVED_PIT_SPECS,
    _ESG_FIELDS,
    _EVENT_FIELDS,
    _FINA_INDICATOR_YOY_FALLBACK,
    _FUNDAMENTAL_FIELDS,
    _FUNDAMENTAL_VALUATION_FIELDS,
    _FUTURES_FIELDS,
    _INDUSTRY_FIELDS,
    _LHB_FIELDS,
    _LLM_FIELDS,
    _MACRO_FIELDS,
    _MARGIN_FIELDS,
    _MONEY_FLOW_FIELDS,
    _NEWS_FIELDS,
    _NORTHBOUND_FIELDS,
    _PIT_FIELDS,
    _SHAREHOLDER_FIELDS,
    _VALUATION_FIELDS,
    QDataProviderError,
    UnsupportedReferenceError,
    _announcement_panel,
    _as_of_panel,
    _as_of_string_panel,
    _cross_sectional_zscore,
    _encode_audit_opinion,
    _financial_panel,
    _industry_aggregate,
    _limit_flags,
    _market_total,
    _PeriodMode,
    _provider_dates,
    _safe_div,
    compute_derived_financial_panel,
)


def _strip_synthetic(df: pd.DataFrame) -> pd.DataFrame:
    if "_source" in df.columns:
        return df.loc[df["_source"] != "synthetic_fixture"]
    return df


def _broadcast_series(
    s: pd.Series,
    dates: pd.DatetimeIndex,
    syms: list[str],
) -> pd.DataFrame:
    """Strictly causal forward-fill of a 1D date-indexed series across all symbols."""
    if s.empty:
        return pd.DataFrame(np.nan, index=dates, columns=syms, dtype=float)
    s = s.dropna().sort_index()
    s = s[~s.index.duplicated(keep="last")]
    aligned = s.reindex(dates.union(s.index)).sort_index().ffill().reindex(dates)
    arr = np.broadcast_to(aligned.to_numpy(dtype=float)[:, None], (len(dates), len(syms)))
    return pd.DataFrame(arr.copy(), index=dates, columns=syms, dtype=float)


def _resolve_pub_date(df: pd.DataFrame, table: str) -> pd.DataFrame:
    """Ensure ``pub_date`` is populated from a true announcement date column.

    Never falls back to ``report_date`` / ``end_date`` to prevent lookahead leaks.
    """
    if "pub_date" in df.columns and _provider_dates(df["pub_date"]).notna().any():
        return df
    for col in ("ann_date", "announce_date"):
        if col in df.columns and _provider_dates(df[col]).notna().any():
            out = df.copy()
            out["pub_date"] = df[col]
            return out
    raise QDataProviderError(
        f"Table {table!r} is missing publication date column "
        "('pub_date', 'ann_date', or 'announce_date'); refusing lookahead fallback"
    )


def _consecutive_streak(flag: pd.DataFrame) -> pd.DataFrame:
    """Compute consecutive True streak counts per column (0 when False)."""
    arr = flag.fillna(False).to_numpy(dtype=bool)
    out = np.zeros(arr.shape, dtype=np.float64)
    for t in range(arr.shape[0]):
        if t == 0:
            out[t] = arr[t].astype(np.float64)
        else:
            out[t] = np.where(arr[t], out[t - 1] + 1.0, 0.0)
    return pd.DataFrame(out, index=flag.index, columns=flag.columns, dtype=float)


class ParquetStorePanelProvider(PanelProvider):
    """Strict-PIT ``PanelProvider`` backed by a coarse-parquet directory store."""

    _SUPPORTS_FALLBACK_MAPPINGS: ClassVar[bool] = True

    def __init__(
        self,
        root: str | Path,
        *,
        instruments: Sequence[str] = (),
        exclude_synthetic: bool = True,
        prefer_adjust: str = "hfq",
        enable_optional_external_hooks: bool = False,
        allow_proxies: bool = False,
        allow_static_industry: bool = False,
    ) -> None:
        self.root = Path(root)
        if not self.root.exists():
            raise QDataProviderError(f"Parquet store directory does not exist: {self.root}")
        self.exclude_synthetic = exclude_synthetic
        self.prefer_adjust = prefer_adjust
        self.enable_optional_external_hooks = enable_optional_external_hooks
        self.allow_proxies = allow_proxies
        self.allow_static_industry = allow_static_industry
        self._table_cache: dict[str, pd.DataFrame] = {}
        self._panel_cache: dict[str, pd.DataFrame] = {}
        self._base_dates: pd.DatetimeIndex | None = None
        self._base_symbols: list[str] | None = None
        self.instruments = tuple(str(s) for s in instruments)

    @property
    def supported_references(self) -> tuple[str, ...]:
        base = (
            *_DAILY_FIELDS,
            *_DERIVED_DAILY_FIELDS,
            *_VALUATION_FIELDS,
            *_FUNDAMENTAL_VALUATION_FIELDS,
            *_FUNDAMENTAL_FIELDS,
            *_PIT_FIELDS,
            *_DERIVED_PIT_SPECS,
            *_MONEY_FLOW_FIELDS,
            *_INDUSTRY_FIELDS,
            *_MACRO_FIELDS,
            *_BLOCK_TRADE_FIELDS,
            *_LHB_FIELDS,
            *_MARGIN_FIELDS,
            *_NORTHBOUND_FIELDS,
            *_SHAREHOLDER_FIELDS,
            *_ANALYST_FIELDS,
            *_EVENT_FIELDS,
            *_CROSS_ASSET_FIELDS,
            *_CB_FIELDS,
            *_FUTURES_FIELDS,
            *_ATTENTION_FIELDS,
            *_NEWS_FIELDS,
            "limit.up_flag",
            "limit.down_flag",
            "limit.up_times",
            "limit.down_times",
        )
        if self.enable_optional_external_hooks:
            base = (*base, *_ESG_FIELDS, *_LLM_FIELDS)
        return tuple(dict.fromkeys(base))

    def _find_table_files(self, table: str) -> list[Path]:
        files: list[Path] = []
        for sub in ("daily", "quarterly", "meta", "event", "snapshot", ""):
            d = self.root / sub / table if sub else self.root / table
            if d.is_dir():
                files.extend(sorted(d.glob("*.parquet")))
        if not files:
            direct = self.root / f"{table}.parquet"
            if direct.is_file():
                files.append(direct)
            files.extend(sorted(self.root.glob(f"{table}_*.parquet")))
        return files

    def _has_table(self, table: str) -> bool:
        return bool(self._find_table_files(table))

    def _read_table(self, table: str) -> pd.DataFrame:
        if table in self._table_cache:
            return self._table_cache[table]
        files = self._find_table_files(table)
        if not files:
            raise QDataProviderError(f"Parquet table {table!r} not found under {self.root}")
        frames = [pd.read_parquet(p) for p in files]
        df = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]
        if self.exclude_synthetic:
            df = _strip_synthetic(df)
        if table == "stock_daily" and "adjust" in df.columns:
            sub = df.loc[df["adjust"] == self.prefer_adjust]
            if not sub.empty:
                df = sub
        self._table_cache[table] = df
        return df

    def _universe_index(self) -> tuple[pd.DatetimeIndex, list[str]]:
        if self._base_dates is not None and self._base_symbols is not None:
            return self._base_dates, self._base_symbols
        daily = self._read_table("stock_daily")
        dates = pd.DatetimeIndex(sorted(_provider_dates(daily["date"]).dropna().unique()))
        if self.instruments:
            syms = list(dict.fromkeys(self.instruments))
        else:
            try:
                val = self._read_table("stock_valuation")
                syms = sorted(val["symbol"].dropna().astype(str).unique().tolist())
            except QDataProviderError:
                syms = sorted(daily["symbol"].dropna().astype(str).unique().tolist())
        self._base_dates = dates
        self._base_symbols = syms
        return dates, syms

    def _pivot_daily_table(
        self,
        table: str,
        value_field: str,
        *,
        date_field: str = "date",
        agg: str = "last",
    ) -> pd.DataFrame:
        df = self._read_table(table)
        if value_field not in df.columns:
            raise QDataProviderError(f"Table {table!r} missing column {value_field!r}")
        dates, syms = self._universe_index()
        sub = df.loc[:, ["symbol", date_field, value_field]].copy()
        sub["symbol"] = sub["symbol"].astype(str)
        sub = sub.loc[sub["symbol"].isin(set(syms))]
        sub[date_field] = _provider_dates(sub[date_field])
        sub = sub.dropna(subset=[date_field])
        if agg == "sum":
            sub = sub.groupby([date_field, "symbol"], as_index=False)[value_field].sum()
        elif agg == "mean":
            sub = sub.groupby([date_field, "symbol"], as_index=False)[value_field].mean()
        elif agg == "count":
            sub = sub.groupby([date_field, "symbol"], as_index=False)[value_field].count()
        else:
            sub = sub.drop_duplicates(subset=[date_field, "symbol"], keep="last")
        panel = sub.pivot(index=date_field, columns="symbol", values=value_field)
        panel = panel.reindex(index=dates, columns=syms)
        panel.index.name = None
        panel.columns.name = None
        return panel.astype(float)

    def _load_full_panel(self, reference: str) -> pd.DataFrame:
        if reference in self._panel_cache:
            return self._panel_cache[reference]
        panel = self._compute_panel(reference)
        self._panel_cache[reference] = panel
        return panel

    def _compute_panel(self, reference: str) -> pd.DataFrame:
        dates, syms = self._universe_index()

        # T1: Daily OHLCV + derived returns / change / change_pct
        if reference == "daily.returns":
            return self._load_full_panel("daily.close").pct_change(fill_method=None)
        if reference == "daily.pre_close":
            close = self._load_full_panel("daily.close")
            daily = self._read_table("stock_daily")
            if "pre_close" in daily.columns and daily["pre_close"].notna().any():
                return self._pivot_daily_table("stock_daily", "pre_close").fillna(close.shift(1))
            return close.shift(1)
        if reference == "daily.change":
            close = self._load_full_panel("daily.close")
            pre = self._load_full_panel("daily.pre_close")
            derived = close - pre
            daily = self._read_table("stock_daily")
            if "change" in daily.columns and daily["change"].notna().any():
                return self._pivot_daily_table("stock_daily", "change").fillna(derived)
            return derived
        if reference == "daily.change_pct":
            close = self._load_full_panel("daily.close")
            pre = self._load_full_panel("daily.pre_close")
            derived = _safe_div(close - pre, pre) * 100.0
            daily = self._read_table("stock_daily")
            if "change_pct" in daily.columns and daily["change_pct"].notna().any():
                return self._pivot_daily_table("stock_daily", "change_pct").fillna(derived)
            return derived
        if reference == "daily.volume" and self.prefer_adjust != "none":
            vol = self._pivot_daily_table("stock_daily", "volume")
            daily = self._read_table("stock_daily")
            if "adj_factor" in daily.columns and self.prefer_adjust == "hfq":
                adj_f = self._pivot_daily_table("stock_daily", "adj_factor")
                return _safe_div(vol, adj_f)
            # If raw parquet contains both unadjusted ("none") and adjusted partitions,
            # scale volume by raw_close / adj_close so amount / volume == adj_vwap.
            files = self._find_table_files("stock_daily")
            if files:
                frames = [pd.read_parquet(fp) for fp in files]
                raw_all = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]
                if self.exclude_synthetic:
                    raw_all = _strip_synthetic(raw_all)
                if "adjust" in raw_all.columns and "close" in raw_all.columns:
                    raw_none = raw_all.loc[raw_all["adjust"] == "none"]
                    if not raw_none.empty:
                        raw_sub = raw_none.loc[:, ["date", "symbol", "close"]].copy()
                        raw_sub["date"] = _provider_dates(raw_sub["date"])
                        raw_sub["symbol"] = raw_sub["symbol"].astype(str)
                        raw_sub["close"] = pd.to_numeric(raw_sub["close"], errors="coerce")
                        raw_sub = raw_sub.dropna(subset=["date"]).drop_duplicates(
                            subset=["date", "symbol"], keep="last"
                        )
                        raw_close = raw_sub.pivot(index="date", columns="symbol", values="close").reindex(
                            index=dates, columns=syms
                        ).astype(float)
                        adj_close = self._load_full_panel("daily.close")
                        ratio = _safe_div(adj_close, raw_close)
                        scaled = _safe_div(vol, ratio)
                        return scaled.where(scaled.notna(), vol)
            return vol
        if reference == "daily.turnover_rate":
            daily = self._read_table("stock_daily")
            found_source = False
            if "turnover_rate" in daily.columns:
                panel = self._pivot_daily_table("stock_daily", "turnover_rate")
                found_source = True
            else:
                panel = pd.DataFrame(np.nan, index=dates, columns=syms, dtype=float)
            if panel.isna().any().any() and self._has_table("stock_valuation"):
                sv = self._read_table("stock_valuation")
                if "turnover_ratio" in sv.columns:
                    panel = panel.fillna(self._pivot_daily_table("stock_valuation", "turnover_ratio"))
                    found_source = True
            if panel.isna().any().any() and self._has_table("daily_basic"):
                db = self._read_table("daily_basic")
                if "turnover_rate" in db.columns:
                    panel = panel.fillna(self._pivot_daily_table("daily_basic", "turnover_rate"))
                    found_source = True
            if not found_source:
                raise QDataProviderError(
                    "Table 'stock_daily' missing column 'turnover_rate' and no fallback "
                    "('stock_valuation.turnover_ratio' or 'daily_basic.turnover_rate') available"
                )
            return panel
        if reference in _DAILY_FIELDS:
            return self._pivot_daily_table("stock_daily", _DAILY_FIELDS[reference])

        # T2: Valuation
        if reference in _VALUATION_FIELDS or reference in _FUNDAMENTAL_VALUATION_FIELDS:
            col = _VALUATION_FIELDS.get(reference) or _FUNDAMENTAL_VALUATION_FIELDS[reference]
            if reference in ("valuation.pcf_ratio", "fundamental.pcf_ratio"):
                sv = self._read_table("stock_valuation")
                found_source = False
                if col in sv.columns:
                    panel = self._pivot_daily_table("stock_valuation", col)
                    found_source = True
                else:
                    panel = pd.DataFrame(np.nan, index=dates, columns=syms, dtype=float)
                if panel.isna().any().any() and self._has_table("financial_cashflow"):
                    try:
                        fb = _safe_div(
                            self._load_full_panel("valuation.market_cap"),
                            self._load_full_panel("pit.operating_cf"),
                        )
                        panel = panel.fillna(fb)
                        found_source = True
                    except QDataProviderError:
                        pass
                if not found_source:
                    raise QDataProviderError(
                        f"Table 'stock_valuation' missing column {col!r} and no "
                        "'financial_cashflow.operating_cf' fallback available"
                    )
                return panel
            panel = self._pivot_daily_table("stock_valuation", col)
            if reference == "fundamental.total_shares":
                panel = panel.fillna(
                    _safe_div(self._load_full_panel("valuation.market_cap"), self._load_full_panel("daily.close"))
                )
            return panel

        # T3: Strict-PIT Financials
        if reference in _FUNDAMENTAL_FIELDS or reference in _PIT_FIELDS:
            dataset, col = _FUNDAMENTAL_FIELDS.get(reference) or _PIT_FIELDS[reference]
            df = self._read_table(dataset)
            if col in df.columns:
                panel = _financial_panel(_resolve_pub_date(df, dataset), col, None, dates, syms)
            elif reference in _FINA_INDICATOR_YOY_FALLBACK and self._has_table("fina_indicator"):
                panel = pd.DataFrame(np.nan, index=dates, columns=syms, dtype=float)
            else:
                raise QDataProviderError(f"Table {dataset!r} missing column {col!r}")
            if (
                reference in _FINA_INDICATOR_YOY_FALLBACK
                and panel.isna().any().any()
                and self._has_table("fina_indicator")
            ):
                fi_col, scale = _FINA_INDICATOR_YOY_FALLBACK[reference]
                fi = self._read_table("fina_indicator")
                if fi_col in fi.columns:
                    fb = _financial_panel(_resolve_pub_date(fi, "fina_indicator"), fi_col, None, dates, syms)
                    panel = panel.fillna(fb * scale)
            if reference == "pit.total_shares":
                panel = panel.fillna(
                    _safe_div(self._load_full_panel("valuation.market_cap"), self._load_full_panel("daily.close"))
                )
            # A missing disclosed growth rate must not silently become
            # a 252-session estimate on just one of the two backends.
            return panel
        if reference in _DERIVED_PIT_SPECS:
            def load_period(ref: str, mode: _PeriodMode) -> pd.DataFrame:
                table, field = _FUNDAMENTAL_FIELDS.get(ref) or _PIT_FIELDS[ref]
                raw = _resolve_pub_date(self._read_table(table), table)
                return _financial_panel(raw, field, mode, dates, syms)

            try:
                panel = compute_derived_financial_panel(
                    reference, self._load_full_panel, period_loader=load_period
                )
            except QDataProviderError:
                if reference != "pit.net_profit_cut_yoy" or not self._has_table("fina_indicator"):
                    raise
                panel = pd.DataFrame(np.nan, index=dates, columns=syms, dtype=float)
            if (
                reference == "pit.net_profit_cut_yoy"
                and panel.isna().any().any()
                and self._has_table("fina_indicator")
            ):
                fi = self._read_table("fina_indicator")
                if "netprofit_cut_yoy" in fi.columns:
                    fb = _financial_panel(
                        _resolve_pub_date(fi, "fina_indicator"), "netprofit_cut_yoy", None, dates, syms
                    )
                    panel = panel.fillna(fb / 100.0)
            return panel

        # T4: Money flow, Industry, Macro, Block trade, Limit, Margin, Northbound
        if reference in _MONEY_FLOW_FIELDS:
            return self._pivot_daily_table("money_flow", _MONEY_FLOW_FIELDS[reference])

        if reference in _INDUSTRY_FIELDS:
            ind = self._read_table("industry")
            col = _INDUSTRY_FIELDS[reference]
            date_col = next(
                (c for c in ("pub_date", "in_date", "date", "entry_date", "effective_date") if c in ind.columns),
                None,
            )
            if date_col is not None:
                return _as_of_string_panel(
                    ind,
                    value_field=col,
                    date_field=date_col,
                    evaluation_dates=dates,
                    instruments=syms,
                )
            if not self.allow_static_industry:
                raise QDataProviderError(
                    "Table 'industry' has no date/pub_date/in_date column and allow_static_industry=False"
                )
            mapping = (
                ind.dropna(subset=["symbol", col])
                .drop_duplicates("symbol", keep="last")
                .set_index("symbol")[col]
                .to_dict()
            )
            row = [mapping.get(s, np.nan) for s in syms]
            return pd.DataFrame([row] * len(dates), index=dates, columns=syms)

        if reference in _MACRO_FIELDS:
            dataset, col = _MACRO_FIELDS[reference]
            df = self._read_table(dataset)
            if dataset == "macro_series":
                sub = df.loc[df["indicator"] == col, ["date", "value"]].copy()
                if sub.empty:
                    raise QDataProviderError(f"macro_series has no indicator {col!r}")
                sub["date"] = pd.to_datetime(sub["date"], errors="coerce")
                s = sub.dropna().drop_duplicates("date", keep="last").set_index("date")["value"].astype(float)
            else:
                if col not in df.columns:
                    raise QDataProviderError(f"Table {dataset!r} missing column {col!r}")
                sub = df.loc[:, ["date", col]].copy()
                sub["date"] = pd.to_datetime(sub["date"], errors="coerce")
                s = sub.dropna().drop_duplicates("date", keep="last").set_index("date")[col].astype(float)
            return _broadcast_series(s, dates, syms)

        if reference in _BLOCK_TRADE_FIELDS:
            col = _BLOCK_TRADE_FIELDS[reference]
            if reference == "block_trade.count":
                df = self._read_table("block_trade")
                if col in df.columns and df[col].notna().any():
                    return self._pivot_daily_table("block_trade", col, agg="sum").fillna(0.0)
                sub = df.loc[:, ["symbol", "date"]].copy()
                sub["symbol"] = sub["symbol"].astype(str)
                sub = sub.loc[sub["symbol"].isin(set(syms))]
                sub["date"] = _provider_dates(sub["date"])
                sub = sub.dropna(subset=["date"])
                sub["_row_count"] = 1.0
                grouped = sub.groupby(["date", "symbol"], as_index=False)["_row_count"].sum()
                panel = grouped.pivot(index="date", columns="symbol", values="_row_count")
                panel = panel.reindex(index=dates, columns=syms).fillna(0.0)
                panel.index.name = None
                panel.columns.name = None
                return panel.astype(float)
            agg = "mean" if col == "premium_rate" else "sum"
            return self._pivot_daily_table("block_trade", col, agg=agg).fillna(0.0)

        if reference in ("limit.up_flag", "limit.down_flag", "limit.up_times", "limit.down_times"):
            close = self._load_full_panel("daily.close")
            pre = self._load_full_panel("daily.pre_close")
            flag = _limit_flags(close, pre, up="up" in reference)
            if reference in ("limit.up_times", "limit.down_times"):
                return _consecutive_streak(flag).where(flag.notna())
            return flag

        if reference in _MARGIN_FIELDS:
            return self._pivot_daily_table("margin_trading", _MARGIN_FIELDS[reference])

        if reference in _NORTHBOUND_FIELDS:
            if reference == "northbound.market_net_inflow":
                if self._has_table("moneyflow_hsgt"):
                    df = self._read_table("moneyflow_hsgt")
                    s = df.set_index(pd.to_datetime(df["date"]))["north_money"].astype(float)
                    return _broadcast_series(s, dates, syms)
                hold = self._load_full_panel("northbound.hold_amount")
                return _broadcast_series(hold.diff().sum(axis=1), dates, syms)
            return self._pivot_daily_table("north_holdings", _NORTHBOUND_FIELDS[reference])

        # T5: LHB (dragon_tiger + dragon_tiger_detail)
        if reference in _LHB_FIELDS:
            return self._load_lhb(reference, dates, syms)

        # T5: Events (strictly aligned by announce_date / release_date / report_date)
        if reference in _EVENT_FIELDS:
            return self._load_event(reference, dates, syms)

        # T5: Shareholder & Analyst
        if reference in _SHAREHOLDER_FIELDS:
            return self._load_shareholder(reference, dates, syms)
        if reference in _ANALYST_FIELDS:
            return self._load_analyst(reference, dates, syms)

        # T5: Cross-Asset, Convertible Bonds, Futures, Attention
        if reference in _CROSS_ASSET_FIELDS:
            return self._load_cross_asset(reference, dates, syms)
        if reference in _CB_FIELDS:
            return self._load_cb(reference, dates, syms)
        if reference in _FUTURES_FIELDS:
            return self._load_futures(reference, dates, syms)
        if reference in _ATTENTION_FIELDS:
            return self._load_attention(reference, dates, syms)

        # T5: News & optional external LLM / ESG parquet hooks
        if reference in _NEWS_FIELDS:
            col = _NEWS_FIELDS[reference]
            df = self._read_table("news_sentiment_daily")
            if col in df.columns:
                panel = self._pivot_daily_table("news_sentiment_daily", col)
            elif reference == "news.sentiment_zscore" and "sentiment_mean" in df.columns:
                panel = pd.DataFrame(np.nan, index=dates, columns=syms, dtype=float)
            else:
                raise QDataProviderError(f"news_sentiment_daily missing column {col!r}")
            if (
                reference == "news.sentiment_zscore"
                and panel.isna().any().any()
                and "sentiment_mean" in df.columns
            ):
                mean_panel = self._pivot_daily_table("news_sentiment_daily", "sentiment_mean")
                panel = panel.fillna(_cross_sectional_zscore(mean_panel))
            return panel

        if self.enable_optional_external_hooks and reference in _ESG_FIELDS:
            col = reference.split(".", 1)[1]
            return self._pivot_daily_table("esg_ratings", col)
        if self.enable_optional_external_hooks and reference in _LLM_FIELDS:
            col = reference.split(".", 1)[1]
            return self._pivot_daily_table("llm_scores", col)

        raise UnsupportedReferenceError(
            f"ParquetStorePanelProvider has no mapping for reference {reference!r}"
        )

    def _load_lhb(self, reference: str, dates: pd.DatetimeIndex, syms: list[str]) -> pd.DataFrame:
        if reference in ("lhb.buy_amount", "lhb.sell_amount", "lhb.net_amount"):
            return self._pivot_daily_table("dragon_tiger", _LHB_FIELDS[reference], agg="sum").fillna(0.0)
        if reference == "lhb.total_amount":
            return (
                self._load_full_panel("lhb.buy_amount").abs()
                + self._load_full_panel("lhb.sell_amount").abs()
            )
        if reference == "lhb.appearances":
            return (self._load_full_panel("lhb.total_amount") > 0).astype(float)
        # Institutional vs retail from dragon_tiger_detail
        df = self._read_table("dragon_tiger_detail").copy()
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df["symbol"] = df["symbol"].astype(str)
        df = df.loc[df["symbol"].isin(set(syms))].dropna(subset=["date"])
        is_inst = df["broker"].astype(str).str.contains("机构|沪股通|深股通", regex=True, na=False)
        if reference == "lhb.inst_net_amount":
            sub = df.loc[is_inst].groupby(["date", "symbol"], as_index=False)["net_amount"].sum()
            return sub.pivot(index="date", columns="symbol", values="net_amount").reindex(index=dates, columns=syms).fillna(0.0)
        if reference == "lhb.inst_buy_amount":
            sub = df.loc[is_inst].groupby(["date", "symbol"], as_index=False)["buy_amount"].sum()
            return sub.pivot(index="date", columns="symbol", values="buy_amount").reindex(index=dates, columns=syms).fillna(0.0)
        if reference == "lhb.inst_top3_buy_amount":
            sub = (
                df.loc[is_inst]
                .sort_values(["date", "symbol", "buy_amount"], ascending=[True, True, False])
                .groupby(["date", "symbol"])["buy_amount"]
                .apply(lambda s: s.head(3).sum())
                .unstack("symbol")
            )
            return sub.reindex(index=dates, columns=syms).fillna(0.0)
        if reference == "lhb.retail_net_amount":
            sub = df.loc[~is_inst].groupby(["date", "symbol"], as_index=False)["net_amount"].sum()
            return sub.pivot(index="date", columns="symbol", values="net_amount").reindex(index=dates, columns=syms).fillna(0.0)
        raise UnsupportedReferenceError(reference)

    def _load_event(self, reference: str, dates: pd.DatetimeIndex, syms: list[str]) -> pd.DataFrame:
        if reference in ("event.repurchase_flow", "event.forecast_lower_45d"):
            dataset = "repurchase" if reference == "event.repurchase_flow" else "performance_forecast"
            return _announcement_panel(self._read_table(dataset), _EVENT_FIELDS[reference], dates, syms)
        if reference in ("event.audit_opinion_type", "event.audit_opinion"):
            df = self._read_table("audit_opinion").copy()
            df = _resolve_pub_date(df, "audit_opinion")
            df["score"] = _encode_audit_opinion(df["opinion_type"])
            return _as_of_panel(df, value_field="score", evaluation_dates=dates, instruments=syms, date_field="report_date", require_published=True)

        if reference in (
            "event.performance_forecast_change_ratio_lower",
            "event.performance_forecast_change_ratio_upper",
            "event.forecast_change_lower",
            "event.forecast_change_upper",
            "event.performance_forecast_net_profit_lower",
            "event.performance_forecast_net_profit_upper",
        ):
            df = self._read_table("performance_forecast").copy()
            col = _EVENT_FIELDS[reference]
            df["pub_date"] = df["announce_date"]
            return _as_of_panel(df, value_field=col, evaluation_dates=dates, instruments=syms, date_field="announce_date", require_published=True)

        if reference in (
            "event.restricted_release_market_value",
            "event.restricted_release_mv",
            "event.restricted_release_ratio",
            "event.restricted_release_shares",
        ):
            df = self._read_table("restricted_release").copy()
            col = _EVENT_FIELDS[reference]
            df = _resolve_pub_date(df, "restricted_release")
            df["pub_date"] = _provider_dates(df["pub_date"])
            df["_eff_date"] = df["pub_date"]
            return _as_of_panel(
                df,
                value_field=col,
                evaluation_dates=dates,
                instruments=syms,
                date_field="_eff_date",
                require_published=True,
            ).fillna(0.0)

        if reference == "event.pledge_ratio":
            df = self._read_table("equity_pledge").copy()
            col = "total_pledge_ratio" if "total_pledge_ratio" in df.columns and df["total_pledge_ratio"].notna().any() else "pledge_ratio"
            df["pub_date"] = df["announce_date"]
            return _as_of_panel(df, value_field=col, evaluation_dates=dates, instruments=syms, date_field="announce_date", require_published=True)

        if reference == "event.repurchase_amount":
            df = self._read_table("repurchase").copy()
            df["pub_date"] = df["announce_date"]
            return _as_of_panel(df, value_field="repurchase_amount", evaluation_dates=dates, instruments=syms, date_field="announce_date", require_published=True).fillna(0.0)

        if reference in ("event.insider_buy_amount", "event.insider_sell_amount", "event.insider_net_amount"):
            df = self._read_table("shareholder_changes").copy()
            df["date"] = pd.to_datetime(df["announce_date"], errors="coerce")
            df["change_shares"] = pd.to_numeric(df["change_shares"], errors="coerce").fillna(0.0)
            if reference == "event.insider_buy_amount":
                df["val"] = df["change_shares"].clip(lower=0.0)
            elif reference == "event.insider_sell_amount":
                df["val"] = (-df["change_shares"]).clip(lower=0.0)
            else:
                df["val"] = df["change_shares"]
            sub = df.loc[df["symbol"].isin(set(syms))].groupby(["date", "symbol"], as_index=False)["val"].sum()
            return sub.pivot(index="date", columns="symbol", values="val").reindex(index=dates, columns=syms).fillna(0.0)

        if reference == "event.announcement_count":
            if self._has_table("institutional_research"):
                df = self._read_table("institutional_research").copy()
                df["date"] = pd.to_datetime(df["survey_date"], errors="coerce")
                sub = df.loc[df["symbol"].isin(set(syms))].groupby(["date", "symbol"], as_index=False)["institution"].count()
                return sub.pivot(index="date", columns="symbol", values="institution").reindex(index=dates, columns=syms).fillna(0.0)
            if self.allow_proxies:
                return pd.DataFrame(0.0, index=dates, columns=syms)
            raise QDataProviderError(
                "Table 'institutional_research' not found for 'event.announcement_count' and allow_proxies=False"
            )

        if reference == "event.contract_revenue_ratio":
            cl = self._load_full_panel("pit.contract_liabilities").fillna(0.0)
            rev = self._load_full_panel("pit.operating_revenue")
            return _safe_div(cl, rev)

        raise UnsupportedReferenceError(reference)

    def _load_shareholder(self, reference: str, dates: pd.DatetimeIndex, syms: list[str]) -> pd.DataFrame:
        if reference == "shareholder.total_shares":
            return self._load_full_panel("fundamental.total_shares")
        if reference == "shareholder.avg_hold_shares":
            return _safe_div(
                self._load_full_panel("shareholder.total_shares"),
                self._load_full_panel("shareholder.num_shareholders"),
            )
        if reference in (
            "shareholder.num_shareholders",
            "shareholder.num_shareholders_change",
            "shareholder.num_shareholders_change_pct",
            "shareholder.count_change_pct",
        ):
            df = _resolve_pub_date(self._read_table("shareholder"), "shareholder")
            return _as_of_panel(
                df,
                value_field=_SHAREHOLDER_FIELDS[reference],
                evaluation_dates=dates,
                instruments=syms,
                date_field="report_date",
                require_published=True,
            )
        # Concentration / institutional holders (from top10_holders parquet if present)
        if self._has_table("top10_holders"):
            df = self._read_table("top10_holders").copy()
            col = _SHAREHOLDER_FIELDS[reference]
            if col in df.columns:
                df = _resolve_pub_date(df, "top10_holders")
                return _as_of_panel(df, value_field=col, evaluation_dates=dates, instruments=syms, date_field="end_date", require_published=True)
        raise QDataProviderError(f"Table 'top10_holders' needed for {reference!r} not found in parquet store")

    def _load_analyst(self, reference: str, dates: pd.DatetimeIndex, syms: list[str]) -> pd.DataFrame:
        df = self._read_table("analyst_forecast").copy()
        col = _ANALYST_FIELDS[reference]
        if col in df.columns:
            df = _resolve_pub_date(df, "analyst_forecast")
            return _as_of_panel(df, value_field=col, evaluation_dates=dates, instruments=syms, date_field="report_date", require_published=True)
        raise QDataProviderError(f"analyst_forecast missing column {col!r} (can be served by TusharePanelProvider)")

    def _load_cross_asset(self, reference: str, dates: pd.DatetimeIndex, syms: list[str]) -> pd.DataFrame:
        if reference in ("cross_asset.gold_price", "cross_asset.gold_change_pct", "cross_asset.oil_price", "cross_asset.crude_oil_change_pct"):
            df = self._read_table("commodity_futures_daily").copy()
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
            pat = "AU|GOLD" if "gold" in reference else "SC|OIL|CL"
            sub = df.loc[df["symbol"].astype(str).str.upper().str.contains(pat, regex=True, na=False)]
            if sub.empty:
                raise QDataProviderError(f"commodity_futures_daily has no matching series for {reference!r}")
            s = sub.groupby("date")["close"].mean().sort_index()
            if "change_pct" in reference:
                s = s.pct_change(fill_method=None) * 100.0
            return _broadcast_series(s, dates, syms)

        if reference == "cross_asset.hs300_pe":
            df = self._read_table("index_daily_basic").copy()
            sub = df.loc[df["index_code"].astype(str).str.contains("000300", na=False)]
            s = sub.set_index(pd.to_datetime(sub["date"]))["pe"].astype(float)
            return _broadcast_series(s, dates, syms)

        if reference == "cross_asset.index_dividend_yield":
            dv = self._load_full_panel("valuation.dv_ttm")
            return _broadcast_series(dv.median(axis=1), dates, syms)

        if reference in ("cross_asset.hs300_close", "cross_asset.csi1000_close"):
            if self._has_table("index_daily"):
                df = self._read_table("index_daily").copy()
                code = "000300" if "hs300" in reference else "000852"
                sub = df.loc[df["symbol"].astype(str).str.contains(code, na=False)]
                if not sub.empty:
                    s = sub.set_index(pd.to_datetime(sub["date"]))["close"].astype(float)
                    return _broadcast_series(s, dates, syms)
            # Market-cap weighted large-cap / small-cap composite fallback from ZZ800
            close = self._load_full_panel("daily.close")
            mc = self._load_full_panel("valuation.market_cap")
            ret = close.pct_change(fill_method=None)
            if "hs300" in reference:
                w = mc.div(mc.sum(axis=1), axis=0)
                idx_ret = (ret * w).sum(axis=1)
            else:
                idx_ret = ret.mean(axis=1)
            idx_lvl = (1.0 + idx_ret.fillna(0.0)).cumprod() * 1000.0
            return _broadcast_series(idx_lvl, dates, syms)

        if reference in ("cross_asset.industry_close", "cross_asset.industry_change_pct", "cross_asset.industry_amount"):
            ind = self._load_full_panel("industry.sw_l1").reindex(index=dates, columns=syms)
            field = "daily.amount" if reference == "cross_asset.industry_amount" else "daily.returns"
            return _industry_aggregate(reference, ind, self._load_full_panel(field))

        if reference == "cross_asset.super_large_net_inflow":
            sl = self._load_full_panel("money_flow.super_large_net_inflow")
            return _market_total(sl)
        if reference == "cross_asset.margin_balance":
            mb = self._load_full_panel("margin.balance")
            return _market_total(mb)
        if reference == "cross_asset.dragon_tiger_count":
            app = self._load_full_panel("lhb.appearances")
            return _market_total(app)
        if reference == "cross_asset.limit_up_count":
            lu = self._load_full_panel("limit.up_flag")
            return _market_total(lu)
        if reference == "cross_asset.limit_down_count":
            ld = self._load_full_panel("limit.down_flag")
            return _market_total(ld)
        if reference == "cross_asset.qvix_300etf":
            for tbl in ("qvix_300etf", "option_qvix"):
                if self._has_table(tbl):
                    df = self._read_table(tbl).copy()
                    val_col = next((c for c in ("qvix", "close", "value") if c in df.columns), None)
                    if val_col is not None:
                        s = df.set_index(pd.to_datetime(df["date"], errors="coerce"))[val_col].astype(float)
                        return _broadcast_series(s, dates, syms)
            if self.allow_proxies:
                # Realized 20d annualized vol proxy of HS300 when option QVIX table is absent
                hs300 = self._load_full_panel("cross_asset.hs300_close").iloc[:, 0]
                rv20 = qf.realized_volatility(hs300.pct_change(fill_method=None), window=20, ddof=1, periods_per_year=252.0) * 100.0
                return _broadcast_series(rv20, dates, syms)
            raise QDataProviderError(
                "Table 'qvix_300etf' not found in parquet store and allow_proxies=False"
            )
        if reference == "cross_asset.ah_premium":
            if self._has_table("ah_premium"):
                df = self._read_table("ah_premium")
                s = df.set_index(pd.to_datetime(df["date"]))["ah_premium"].astype(float)
                return _broadcast_series(s, dates, syms)
            raise QDataProviderError("Table 'ah_premium' not found in parquet store")
        raise UnsupportedReferenceError(reference)

    def _load_cb(self, reference: str, dates: pd.DatetimeIndex, syms: list[str]) -> pd.DataFrame:
        df = self._read_table("convert_bond_hist").copy()
        col = _CB_FIELDS[reference]
        if col in df.columns:
            return self._pivot_daily_table("convert_bond_hist", col)
        raise QDataProviderError(f"convert_bond_hist missing column {col!r} (can be served by TusharePanelProvider)")

    def _load_futures(self, reference: str, dates: pd.DatetimeIndex, syms: list[str]) -> pd.DataFrame:
        df = self._read_table("commodity_futures_daily").copy()
        col = _FUTURES_FIELDS[reference]
        if col == "settle" and "settle" not in df.columns:
            col = "close"
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna(subset=["date", col]).sort_values("date")
        if col in ("open", "high", "low", "close", "settle") and "symbol" in df.columns and df["symbol"].nunique() > 1:
            # Normalize each contract to base 100 at its first valid date before aggregating
            # to avoid averaging raw prices across incompatible commodity units.
            first_vals = df.groupby("symbol")[col].transform("first").replace(0.0, np.nan)
            df["_norm_val"] = df[col] / first_vals * 100.0
            s = df.groupby("date")["_norm_val"].mean().sort_index()
        else:
            s = df.groupby("date")[col].mean().sort_index()
        return _broadcast_series(s, dates, syms)

    def _load_attention(self, reference: str, dates: pd.DatetimeIndex, syms: list[str]) -> pd.DataFrame:
        if reference == "attention.institution_participation":
            df = self._read_table("institutional_research").copy()
            df["date"] = pd.to_datetime(df["survey_date"], errors="coerce")
            sub = df.loc[df["symbol"].isin(set(syms))].groupby(["date", "symbol"], as_index=False)["num_participants"].sum()
            return sub.pivot(index="date", columns="symbol", values="num_participants").reindex(index=dates, columns=syms).fillna(0.0)
        if reference == "attention.stock_attention_index":
            for tbl in ("stock_attention_index", "attention_index"):
                if self._has_table(tbl):
                    df = self._read_table(tbl)
                    val_col = next((c for c in ("stock_attention_index", "attention_index", "value") if c in df.columns), None)
                    if val_col is not None:
                        return self._pivot_daily_table(tbl, val_col)
            if self.allow_proxies:
                # Cross-sectional turnover z-score proxy when Eastmoney search index is absent
                tr = self._load_full_panel("daily.turnover_rate")
                diff = qf.ts_av_diff(tr, window=20)
                sd = qf.realized_volatility(tr, window=20, ddof=1, periods_per_year=None).replace(0.0, np.nan)
                return diff.div(sd)
            raise QDataProviderError(
                "Table 'stock_attention_index' not found in parquet store and allow_proxies=False"
            )
        raise UnsupportedReferenceError(reference)

    def load(
        self,
        reference: str,
        start: str | None,
        end: str | None,
        lookback: int,
    ) -> pd.DataFrame:
        if reference in ("event.forecast_lower_45d", "event.repurchase_flow") and end:
            # A later ambiguous revision cannot invalidate a historical request.
            dates, syms = self._universe_index()
            cutoff = pd.Timestamp(end)
            if cutoff.tz is not None and dates.tz is None:
                cutoff = cutoff.tz_localize(None)
            elif cutoff.tz is None and dates.tz is not None:
                cutoff = cutoff.tz_localize(dates.tz)
            panel = self._load_event(reference, dates[dates <= cutoff], syms)
        else:
            panel = self._load_full_panel(reference)
        if start is None and end is None:
            return panel
        idx = panel.index
        idx_tz = getattr(idx, "tz", None)
        if start is not None:
            start_ts = pd.Timestamp(start)
            if idx_tz is not None:
                start_ts = start_ts.tz_localize(idx_tz) if start_ts.tzinfo is None else start_ts.tz_convert(idx_tz)
            elif start_ts.tzinfo is not None:
                start_ts = start_ts.tz_localize(None)
            if lookback > 0:
                prior = idx[idx < start_ts]
                if len(prior) > 0:
                    start_ts = prior[max(0, len(prior) - lookback)]
            panel = panel.loc[panel.index >= start_ts]
        if end is not None:
            end_ts = pd.Timestamp(end)
            if idx_tz is not None:
                end_ts = end_ts.tz_localize(idx_tz) if end_ts.tzinfo is None else end_ts.tz_convert(idx_tz)
            elif end_ts.tzinfo is not None:
                end_ts = end_ts.tz_localize(None)
            panel = panel.loc[panel.index <= end_ts]
        return panel


class TusharePanelProvider(PanelProvider):
    """Live Tushare Pro ``PanelProvider`` with strict ``ann_date`` PIT alignment."""

    API_URL = "https://api.tushare.pro"
    _TRANSIENT_HTTP_STATUS = frozenset({429, 500, 502, 503, 504})
    _VALUATION_TS_MAP: ClassVar[dict[str, str]] = {
        "market_cap": "total_mv",
        "circulating_market_cap": "circ_mv",
        "pe_ratio": "pe",
        "pe_ttm": "pe_ttm",
        "pb_ratio": "pb",
        "ps_ratio": "ps",
        "dv_ratio": "dv_ratio",
        "dv_ttm": "dv_ttm",
    }

    def __init__(
        self,
        token: str | None = None,
        *,
        instruments: Sequence[str] = (),
        timeout: int = 30,
        max_retries: int = 3,
        backoff_base: float = 0.5,
        price_adjustment: str = "hfq",
    ) -> None:
        resolved = token or os.environ.get("TUSHARE_TOKEN", "")
        if not resolved:
            raise QDataProviderError(
                "TusharePanelProvider requires token=... or TUSHARE_TOKEN env var"
            )
        self._token = resolved
        self.instruments = tuple(str(s) for s in instruments)
        self.timeout = timeout
        self.max_retries = max(0, int(max_retries))
        self.backoff_base = float(backoff_base)
        self.price_adjustment = price_adjustment
        self._cache: dict[tuple[str, str | None, str | None, int, str], pd.DataFrame] = {}

    @property
    def supported_references(self) -> tuple[str, ...]:
        refs: list[str] = [
            *_DAILY_FIELDS.keys(),
            "daily.returns",
            "daily.change",
            "daily.change_pct",
            *(
                ref
                for ref, field in _VALUATION_FIELDS.items()
                if field in self._VALUATION_TS_MAP
            ),
            *_MONEY_FLOW_FIELDS.keys(),
            "macro.pmi_manufacturing",
            "macro.pmi_non_manufacturing",
            "macro.social_financing_yoy",
            "northbound.market_net_inflow",
            "cross_asset.hs300_close",
            "cross_asset.csi1000_close",
            "cross_asset.hs300_pe",
            *_CB_FIELDS.keys(),
            "analyst.eps_mean",
            "analyst.forecast_eps_mean",
            "analyst.eps_mean_fy1",
            "analyst.eps_mean_fy2",
            "analyst.eps_next_year_mean",
            "analyst.eps_max",
            "analyst.eps_min",
            "analyst.target_price",
            "analyst.num_analysts",
            "analyst.forecast_num_analysts",
            "analyst.report_count",
            "analyst.rating_score",
        ]
        return tuple(dict.fromkeys(refs))

    def query_api(self, api_name: str, params: dict[str, Any], fields: str = "") -> pd.DataFrame:
        payload = json.dumps(
            {
                "api_name": api_name,
                "token": self._token,
                "params": params,
                "fields": fields,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            self.API_URL,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "User-Agent": "factor-compute/0.1",
            },
        )
        last_exc: Exception | None = None
        body: dict[str, Any] | None = None
        for attempt in range(self.max_retries + 1):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as exc:
                if exc.code not in self._TRANSIENT_HTTP_STATUS or attempt >= self.max_retries:
                    raise
                last_exc = exc
                time.sleep(self.backoff_base * (2 ** attempt))
            except (urllib.error.URLError, TimeoutError) as exc:
                if attempt >= self.max_retries:
                    raise
                last_exc = exc
                time.sleep(self.backoff_base * (2 ** attempt))
        if body is None:
            raise QDataProviderError(f"Tushare API {api_name!r} failed: {last_exc}")
        if body.get("code") != 0:
            raise QDataProviderError(f"Tushare API {api_name!r} error: {body.get('msg')}")
        data = body.get("data") or {}
        return pd.DataFrame(data.get("items") or [], columns=data.get("fields") or [])

    def fetch_by_trade_dates(
        self,
        api_name: str,
        trade_dates: Sequence[str],
        fields: str = "",
        extra_params: dict[str, Any] | None = None,
    ) -> pd.DataFrame:
        frames: list[pd.DataFrame] = []
        for dt in trade_dates:
            td = pd.Timestamp(dt).strftime("%Y%m%d")
            params = {"trade_date": td}
            if extra_params:
                params.update(extra_params)
            df = self.query_api(api_name, params, fields=fields)
            if not df.empty:
                frames.append(df)
        if not frames:
            return pd.DataFrame()
        out = pd.concat(frames, ignore_index=True)
        if "ts_code" in out.columns:
            out = out.rename(columns={"ts_code": "symbol"})
        if "trade_date" in out.columns:
            out["date"] = pd.to_datetime(out["trade_date"], format="%Y%m%d")
        elif "report_date" in out.columns:
            out["date"] = pd.to_datetime(out["report_date"], format="%Y%m%d")
        return out

    def load(
        self,
        reference: str,
        start: str | None,
        end: str | None,
        lookback: int,
    ) -> pd.DataFrame:
        key = (reference, start, end, lookback, self.price_adjustment)
        if key in self._cache:
            return self._cache[key]
        if start is None or end is None:
            raise QDataProviderError("TusharePanelProvider.load requires start and end dates")
        if reference == "daily.returns":
            return self.load("daily.close", start, end, lookback + 1).pct_change(fill_method=None)
        if reference == "daily.change":
            return self.load("daily.close", start, end, lookback) - self.load("daily.pre_close", start, end, lookback)
        if reference == "daily.change_pct":
            c = self.load("daily.close", start, end, lookback)
            p = self.load("daily.pre_close", start, end, lookback)
            return _safe_div(c - p, p) * 100.0

        start_ts = pd.Timestamp(start)
        end_ts = pd.Timestamp(end)
        s_ymd = start_ts.strftime("%Y%m%d")
        e_ymd = end_ts.strftime("%Y%m%d")
        cal_start_ymd = (
            (start_ts - pd.Timedelta(days=max(lookback * 2 + 10, 30))).strftime("%Y%m%d")
            if lookback > 0
            else s_ymd
        )
        cal = self.query_api(
            "trade_cal",
            {"exchange": "SSE", "start_date": cal_start_ymd, "end_date": e_ymd, "is_open": "1"},
            fields="cal_date",
        )
        all_trade_dates = sorted(cal["cal_date"].astype(str).tolist())
        if lookback > 0:
            prior = [d for d in all_trade_dates if d < s_ymd][-lookback:]
            in_range = [d for d in all_trade_dates if d >= s_ymd]
            trade_dates = prior + in_range
        else:
            trade_dates = [d for d in all_trade_dates if d >= s_ymd]
        eval_dates = pd.to_datetime(trade_dates, format="%Y%m%d")
        fetch_s_ymd = trade_dates[0] if trade_dates else s_ymd
        syms = list(self.instruments) if self.instruments else ["MARKET"]

        # Macro: PMI & Social Financing (with publication lag)
        if reference in ("macro.pmi_manufacturing", "macro.pmi_non_manufacturing"):
            pmi_start_m = (pd.Timestamp(fetch_s_ymd) - pd.DateOffset(months=2)).strftime("%Y%m")
            df = self.query_api("cn_pmi", {"start_m": pmi_start_m, "end_m": e_ymd[:6]})
            col = "pmi010000" if reference == "macro.pmi_manufacturing" else "pmi020100"
            if col not in df.columns:
                col = str(df.columns[1])
            pub_idx = pd.to_datetime(df["month"], format="%Y%m") + pd.offsets.MonthBegin(1)
            s = pd.Series(pd.to_numeric(df[col], errors="coerce").to_numpy(), index=pub_idx)
            panel = _broadcast_series(s, eval_dates, syms)
            self._cache[key] = panel
            return panel

        if reference == "macro.social_financing_yoy":
            sf_start_m = (pd.Timestamp(fetch_s_ymd) - pd.DateOffset(months=14)).strftime("%Y%m")
            df = self.query_api("sf_month", {"start_m": sf_start_m, "end_m": e_ymd[:6]})
            month_idx = pd.to_datetime(df["month"], format="%Y%m")
            base_col = "stk_endval" if "stk_endval" in df.columns and pd.to_numeric(df["stk_endval"], errors="coerce").notna().any() else "inc_month"
            raw_s = pd.Series(pd.to_numeric(df[base_col], errors="coerce").to_numpy(), index=month_idx).sort_index()
            raw_s = raw_s[~raw_s.index.duplicated(keep="last")]
            prev_year = raw_s.copy()
            prev_year.index = prev_year.index + pd.DateOffset(months=12)
            prev_aligned = prev_year.reindex(raw_s.index)
            yoy_s = _safe_div(raw_s - prev_aligned, prev_aligned) * 100.0
            yoy_s.index = yoy_s.index + pd.offsets.MonthBegin(1) + pd.Timedelta(days=14)
            panel = _broadcast_series(yoy_s, eval_dates, syms)
            self._cache[key] = panel
            return panel

        # Northbound market net inflow
        if reference == "northbound.market_net_inflow":
            df = self.query_api("moneyflow_hsgt", {"start_date": fetch_s_ymd, "end_date": e_ymd})
            s = pd.Series(pd.to_numeric(df["north_money"], errors="coerce").to_numpy(), index=pd.to_datetime(df["trade_date"], format="%Y%m%d"))
            panel = _broadcast_series(s, eval_dates, syms)
            self._cache[key] = panel
            return panel

        # Cross-asset index close / PE
        if reference in ("cross_asset.hs300_close", "cross_asset.csi1000_close"):
            code = "000300.SH" if "hs300" in reference else "000852.SH"
            df = self.query_api("index_daily", {"ts_code": code, "start_date": fetch_s_ymd, "end_date": e_ymd}, fields="trade_date,close")
            s = pd.Series(pd.to_numeric(df["close"], errors="coerce").to_numpy(), index=pd.to_datetime(df["trade_date"], format="%Y%m%d"))
            panel = _broadcast_series(s, eval_dates, syms)
            self._cache[key] = panel
            return panel

        if reference == "cross_asset.hs300_pe":
            df = self.query_api("index_dailybasic", {"ts_code": "000300.SH", "start_date": fetch_s_ymd, "end_date": e_ymd}, fields="trade_date,pe")
            s = pd.Series(pd.to_numeric(df["pe"], errors="coerce").to_numpy(), index=pd.to_datetime(df["trade_date"], format="%Y%m%d"))
            panel = _broadcast_series(s, eval_dates, syms)
            self._cache[key] = panel
            return panel

        # Daily & Valuation & MoneyFlow
        if reference in _DAILY_FIELDS:
            col_map = {"amount": "amount", "volume": "vol", "turnover_rate": "turnover_rate"}
            daily_col = col_map.get(_DAILY_FIELDS[reference], _DAILY_FIELDS[reference])
            api = "daily_basic" if daily_col == "turnover_rate" else "daily"
            raw = self.fetch_by_trade_dates(api, trade_dates, fields=f"ts_code,trade_date,{daily_col}")
            panel = self._pivot_ts(raw, daily_col)
            if self.price_adjustment == "hfq" and daily_col in ("open", "high", "low", "close", "pre_close", "vol"):
                adj_raw = self.fetch_by_trade_dates("adj_factor", trade_dates, fields="ts_code,trade_date,adj_factor")
                adj_panel = self._pivot_ts(adj_raw, "adj_factor").reindex(index=panel.index, columns=panel.columns)
                if daily_col == "vol":
                    panel = _safe_div(panel, adj_panel)
                else:
                    # Tushare daily.pre_close[t] is already the exchange ex-dividend reference
                    # close for day t, so it multiplies adj_factor[t] directly (never shift(1)).
                    panel = panel * adj_panel
            self._cache[key] = panel
            return panel

        if reference in _VALUATION_FIELDS:
            val_col: str | None = self._VALUATION_TS_MAP.get(_VALUATION_FIELDS[reference])
            if not val_col:
                raise UnsupportedReferenceError(f"Tushare daily_basic has no field for {reference!r}")
            raw = self.fetch_by_trade_dates("daily_basic", trade_dates, fields=f"ts_code,trade_date,{val_col}")
            panel = self._pivot_ts(raw, val_col)
            self._cache[key] = panel
            return panel

        if reference in _MONEY_FLOW_FIELDS:
            raw = self.fetch_by_trade_dates(
                "moneyflow",
                trade_dates,
                fields="ts_code,trade_date,buy_sm_amount,sell_sm_amount,buy_md_amount,sell_md_amount,buy_lg_amount,sell_lg_amount,buy_elg_amount,sell_elg_amount,net_mf_amount",
            )
            if raw.empty:
                raise QDataProviderError(f"Tushare moneyflow returned no data for {start}..{end}")
            if reference == "money_flow.net_inflow":
                raw["val"] = pd.to_numeric(raw["net_mf_amount"], errors="coerce")
            elif reference == "money_flow.super_large_net_inflow":
                raw["val"] = pd.to_numeric(raw["buy_elg_amount"], errors="coerce") - pd.to_numeric(raw["sell_elg_amount"], errors="coerce")
            elif reference == "money_flow.large_net_inflow":
                raw["val"] = pd.to_numeric(raw["buy_lg_amount"], errors="coerce") - pd.to_numeric(raw["sell_lg_amount"], errors="coerce")
            elif reference == "money_flow.small_net_inflow":
                raw["val"] = pd.to_numeric(raw["buy_sm_amount"], errors="coerce") - pd.to_numeric(raw["sell_sm_amount"], errors="coerce")
            else:
                mf_cols = [
                    "buy_sm_amount", "sell_sm_amount", "buy_md_amount", "sell_md_amount",
                    "buy_lg_amount", "sell_lg_amount", "buy_elg_amount", "sell_elg_amount",
                ]
                total = (
                    raw[mf_cols]
                    .apply(pd.to_numeric, errors="coerce")
                    .fillna(0.0)
                    .sum(axis=1)
                    .replace(0.0, np.nan)
                )
                raw["val"] = pd.to_numeric(raw["net_mf_amount"], errors="coerce") / total * 100.0
            panel = self._pivot_ts(raw, "val")
            self._cache[key] = panel
            return panel

        # Convertible bonds (cb_daily)
        if reference in _CB_FIELDS:
            cb_map = {
                "cb.close": "close",
                "cb.conversion_premium": "cb_over_rate",
                "cb.conversion_value": "cb_value",
                "cb.bond_value": "bond_value",
                "cb.bond_ytm": "ytm",
                "cb.balance": "remain_size",
                "cb.convert_price": "conv_price",
                "cb.underlying_close": "stk_close",
            }
            cb_col = cb_map[reference]
            raw = self.fetch_by_trade_dates("cb_daily", trade_dates, fields=f"ts_code,trade_date,{cb_col}")
            if cb_col not in raw.columns:
                raise QDataProviderError(f"cb_daily missing {cb_col!r}")
            panel = self._pivot_ts(raw, cb_col)
            self._cache[key] = panel
            return panel

        # Analyst consensus (report_rc)
        if reference in _ANALYST_FIELDS:
            raw = self.fetch_by_trade_dates("report_rc", trade_dates)
            if raw.empty:
                raise QDataProviderError(f"report_rc returned no rows for {start}..{end}")
            if "eps" in raw.columns:
                raw["eps"] = pd.to_numeric(raw["eps"], errors="coerce")
            if "max_price" in raw.columns:
                raw["max_price"] = pd.to_numeric(raw["max_price"], errors="coerce")
            if "min_price" in raw.columns:
                raw["min_price"] = pd.to_numeric(raw["min_price"], errors="coerce")
            if reference in ("analyst.eps_mean_fy1", "analyst.eps_mean_fy2", "analyst.eps_next_year_mean"):
                fy_src = "quarter" if "quarter" in raw.columns else ("year" if "year" in raw.columns else None)
                if fy_src is not None:
                    fyear = pd.to_numeric(raw[fy_src].astype(str).str.slice(0, 4), errors="coerce")
                    ryear = pd.to_datetime(raw["date"]).dt.year
                    target_offset = 0 if reference == "analyst.eps_mean_fy1" else 1
                    sub_raw = raw.loc[fyear == (ryear + target_offset)]
                    agg = sub_raw.groupby(["date", "symbol"], as_index=False)["eps"].mean().rename(columns={"eps": "val"})
                else:
                    agg = raw.groupby(["date", "symbol"], as_index=False)["eps"].mean().rename(columns={"eps": "val"})
            elif reference in ("analyst.eps_mean", "analyst.forecast_eps_mean"):
                agg = raw.groupby(["date", "symbol"], as_index=False)["eps"].mean().rename(columns={"eps": "val"})
            elif reference == "analyst.eps_max":
                agg = raw.groupby(["date", "symbol"], as_index=False)["eps"].max().rename(columns={"eps": "val"})
            elif reference == "analyst.eps_min":
                agg = raw.groupby(["date", "symbol"], as_index=False)["eps"].min().rename(columns={"eps": "val"})
            elif reference == "analyst.target_price":
                if "min_price" in raw.columns and "max_price" in raw.columns:
                    both = raw["min_price"].notna() & raw["max_price"].notna()
                    raw["tgt"] = np.where(
                        both,
                        (raw["min_price"] + raw["max_price"]) / 2.0,
                        raw["max_price"].fillna(raw["min_price"]),
                    )
                    agg = raw.groupby(["date", "symbol"], as_index=False)["tgt"].mean().rename(columns={"tgt": "val"})
                else:
                    agg = raw.groupby(["date", "symbol"], as_index=False)["max_price"].mean().rename(columns={"max_price": "val"})
            elif reference in ("analyst.num_analysts", "analyst.forecast_num_analysts", "analyst.report_count"):
                agg = raw.groupby(["date", "symbol"], as_index=False)["org_name"].count().rename(columns={"org_name": "val"})
            elif reference == "analyst.rating_score":
                rating_map = {"买入": 5.0, "强烈推荐": 5.0, "增持": 4.0, "推荐": 4.0, "中性": 3.0, "减持": 2.0, "卖出": 1.0}
                raw["rscore"] = raw.get("rating", pd.Series(dtype=object)).map(lambda x: rating_map.get(str(x), np.nan))
                agg = raw.groupby(["date", "symbol"], as_index=False)["rscore"].mean().rename(columns={"rscore": "val"})
            else:
                raise UnsupportedReferenceError(reference)
            panel = self._pivot_ts(agg, "val")
            self._cache[key] = panel
            return panel

        raise UnsupportedReferenceError(
            f"TusharePanelProvider has no direct handler for {reference!r}"
        )

    def _pivot_ts(self, frame: pd.DataFrame, value_col: str) -> pd.DataFrame:
        if frame.empty:
            return pd.DataFrame()
        df = frame.copy()
        if self.instruments:
            df = df.loc[df["symbol"].isin(set(self.instruments))]
        df[value_col] = pd.to_numeric(df[value_col], errors="coerce")
        panel = (
            df.drop_duplicates(["date", "symbol"], keep="last")
            .pivot(index="date", columns="symbol", values=value_col)
            .sort_index()
            .sort_index(axis=1)
        )
        panel.index.name = None
        panel.columns.name = None
        return panel


class CompositePanelProvider(PanelProvider):
    """Chains multiple ``PanelProvider`` instances in priority order."""

    def __init__(self, providers: Sequence[PanelProvider]) -> None:
        if not providers:
            raise ValueError("CompositePanelProvider requires at least one provider")
        self.providers = tuple(providers)

    @property
    def supported_references(self) -> tuple[str, ...]:
        refs: list[str] = []
        for p in self.providers:
            if hasattr(p, "supported_references"):
                refs.extend(p.supported_references)
        return tuple(dict.fromkeys(refs))

    def load(
        self,
        reference: str,
        start: str | None,
        end: str | None,
        lookback: int,
    ) -> pd.DataFrame:
        errors: list[str] = []
        for prov in self.providers:
            try:
                return prov.load(reference, start, end, lookback)
            except (UnsupportedReferenceError, QDataProviderError) as exc:
                errors.append(f"{type(prov).__name__}: {exc}")
        raise UnsupportedReferenceError(
            f"No provider could load {reference!r}: " + "; ".join(errors)
        )


__all__ = [
    "CompositePanelProvider",
    "ParquetStorePanelProvider",
    "TusharePanelProvider",
]
