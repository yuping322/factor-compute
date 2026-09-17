"""Optional ``qdata``-backed :data:`~factor_compute.provider.PanelLoader`.

This module is the imperative I/O boundary the ``provider.py`` protocol is
meant for: it is not a substitute for pure factor code, and never enters
``spec.py``/``definitions.py``. It has no hard dependency on the ``qdata``
package at import time — only a live ``qdata.DataClient`` instance handed to
the constructor is required at call time — so installing factor-compute alone
still works without qdata present.

Three namespaces are wired up, each with a different alignment discipline:

``daily.*``
    open/high/low/close/volume/amount/turnover_rate, plus ``returns`` derived
    from close. Daily-cadence, no PIT concern (a trading day's OHLCV is
    known as of that day).

``valuation.*``
    market_cap/circulating_market_cap/pe_ratio/pb_ratio/ps_ratio, sourced
    from ``daily_basic`` (also daily-cadence). ``pcf_ratio`` is not
    implemented — it needs a trailing-twelve-months operating cash flow,
    which is out of scope here (see fundamental.* below).

``fundamental.*``
    A deliberately narrow set of raw financial-statement line items
    (revenue, net_profit, total_assets, accounts_receivable, ...),
    forward-filled from quarterly report cadence onto the daily trading
    calendar using each report's ``pub_date`` (announcement date) — a value
    is never visible before the day it was actually announced. This is
    exactly the set of "raw statement passthrough" inputs that
    factor_compute.definitions consumes to compute ratios itself (ebit,
    gross margin, asset turnover, ...); the ~39 opaque legacy names
    factor-compute's own catalog marks as "Provider-owned point-in-time
    field; calculation stays outside the factor" (PEG, net_working_capital,
    every ``*_ttm``/``*_per_share``/``*_growth_rate`` name, etc.) have no
    verifiable public formula to source them from and are intentionally
    left unimplemented rather than guessed at — see _FUNDAMENTAL_RAW_FIELDS
    below for exactly what is and isn't wired.

``provider.*`` is out of scope by design (see docs/provider-factor-contract.md)
and always raises.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

_DAILY_QDATA_FIELDS = {"open", "high", "low", "close", "volume", "amount", "turnover_rate"}

# valuation.<key> -> (dataset, field). All daily_basic, all daily-cadence.
# pe_ratio/ps_ratio use the TTM variant (steadier than the single-period
# figure); pb_ratio has no TTM concept (book value, not a flow).
_VALUATION_FIELDS: dict[str, tuple[str, str]] = {
    "market_cap": ("daily_basic", "total_mv"),
    "circulating_market_cap": ("daily_basic", "circ_mv"),
    "pe_ratio": ("daily_basic", "pe_ttm"),
    "pb_ratio": ("daily_basic", "pb"),
    "ps_ratio": ("daily_basic", "ps_ttm"),
}

# fundamental.<key> -> (dataset, field). financial_income/balance/cashflow
# entries are quarterly-report-cadence and go through the PIT forward-fill
# in _pit_daily_panel; the daily_basic entries (market_cap/pb_ratio, also
# reachable as valuation.*) are already daily and go through _load_field.
_FUNDAMENTAL_RAW_FIELDS: dict[str, tuple[str, str]] = {
    "revenue": ("financial_income", "operating_revenue"),
    "operating_cost": ("financial_income", "operating_cost"),
    "operating_profit": ("financial_income", "operating_profit"),
    "net_profit": ("financial_income", "net_profit"),
    "income_tax_expense": ("financial_income", "income_tax_expense"),
    "interest_expense": ("financial_income", "interest_expense"),
    "total_assets": ("financial_balance", "total_assets"),
    "accounts_receivable": ("financial_balance", "accounts_receivable"),
    "inventory": ("financial_balance", "inventory"),
    "accounts_payable": ("financial_balance", "accounts_payable"),
    "operating_cash_flow": ("financial_cashflow", "operating_cf"),
    "market_cap": ("daily_basic", "total_mv"),
    "pb_ratio": ("daily_basic", "pb"),
}

_PIT_DATASETS = {"financial_income", "financial_balance", "financial_cashflow"}


def _slice(frame: pd.DataFrame, start: str | None, end: str | None) -> pd.DataFrame:
    out = frame
    if start is not None:
        out = out.loc[out.index >= pd.Timestamp(start)]
    if end is not None:
        out = out.loc[out.index <= pd.Timestamp(end)]
    return out


class QdataPanelLoader:
    """Adapts a ``qdata.DataClient`` to the factor_compute ``PanelLoader`` protocol.

    Caches each fetched ``daily.*``/``valuation.*`` field panel by its exact
    ``(dataset, field, start, end)`` window, so a batch of hundreds of
    factors that share the same lookback for ``daily.close`` (etc.) issues
    one query per field per distinct window rather than one per factor. The
    cache key is exact (never "a wider already-fetched window contains this
    one") because two fields fetched for the same window are guaranteed the
    same symbol (column) universe, while slicing a wider cached frame down
    would not be — see the comment on ``_load_field``.

    ``fundamental.*`` fields are cached differently: each is fetched once in
    full (quarterly report history is tiny — a few hundred thousand rows at
    most) and forward-filled onto the *entire* trading calendar, then sliced
    per request; there is no window-dependent fetch to get wrong. Combining
    fundamental fields from *different* underlying statements (e.g. a ratio
    of cashflow to revenue) can still legitimately raise
    ``quant_core.exceptions.AlignmentError`` if the two statements don't
    cover exactly the same symbols for the requested history — this loader
    does not paper over that by intersecting columns; a real coverage gap
    between two statement types should fail loud, not compute a silently
    narrower answer.

    ``instruments`` optionally restricts every fetched panel to a fixed
    symbol subset — useful to bound memory when computing many factors over
    a large universe, since ``FactorRunner.compute`` materializes a
    ``(factor, symbol)``-wide frame for every requested factor before
    reshaping it. Leave empty for the full available universe.
    """

    def __init__(
        self,
        client: Any,
        *,
        calendar_dataset: str = "trading_calendar",
        adjustment: str = "none",
        instruments: tuple[str, ...] = (),
    ) -> None:
        self._client = client
        self._calendar_dataset = calendar_dataset
        self._adjustment = adjustment
        self._instruments = tuple(instruments)
        self._field_cache: dict[tuple[str, str, str | None, str | None], pd.DataFrame] = {}
        self._pit_cache: dict[tuple[str, str], pd.DataFrame] = {}
        self._calendar_cache: pd.DatetimeIndex | None = None

    def _calendar(self) -> pd.DatetimeIndex:
        if self._calendar_cache is None:
            # Local import: qdata is optional and only needed at call time.
            from qdata import DataQuery

            result = self._client.query(DataQuery(dataset=self._calendar_dataset))
            if result.data.empty:
                self._calendar_cache = pd.DatetimeIndex([])
            else:
                days = pd.to_datetime(result.data["date"]).sort_values().unique()
                self._calendar_cache = pd.DatetimeIndex(days)
        return self._calendar_cache

    def _extend_start(self, start: str | None, lookback: int) -> str | None:
        """Push ``start`` back by ``lookback`` trading days so a factor's warmup
        window (e.g. a 120-day moving average) has data before its first
        reported date, instead of returning ``lookback`` leading NaN rows."""
        if start is None or lookback <= 0:
            return start
        cal = self._calendar()
        if cal.empty:
            return start
        cutoff = pd.Timestamp(start)
        prior = cal[cal < cutoff]
        if len(prior) < lookback:
            return str(cal.min().date())
        return str(prior[-lookback].date())

    def _load_field(
        self, dataset: str, field: str, start: str | None, end: str | None
    ) -> pd.DataFrame:
        # Cache key is the exact (dataset, field, start, end) window, not a
        # "wider window contains this one" match. Two fields fetched for the
        # *same* window are guaranteed the same symbol (column) universe,
        # because both pivots come from the same underlying (date, symbol)
        # row set. Slicing a wider cached frame down to a narrower window
        # would keep that wider fetch's full column set (e.g. a symbol only
        # listed/traded near the wider window's start) even though a fresh
        # fetch of the narrower window alone would never have included it —
        # breaking column alignment against a sibling field (e.g.
        # high/low/close for the same factor) fetched fresh for that
        # narrower window. See quant_core.exceptions.AlignmentError.
        cache_key = (dataset, field, start, end)
        cached = self._field_cache.get(cache_key)
        if cached is not None:
            return cached
        panels = self._client.panel(
            dataset, (field,), start=start, end=end, adjustment=self._adjustment,
            instruments=self._instruments,
        )
        frame = panels[field]
        self._field_cache[cache_key] = frame
        return frame

    def _pit_daily_panel(self, dataset: str, field: str) -> pd.DataFrame:
        """A quarterly-report-cadence field, forward-filled onto the trading
        calendar by ``pub_date`` (never by ``report_date``): a filing is only
        visible starting the first trading day on or after the day it was
        actually announced, and remains the latest known figure until a
        later filing supersedes it. Fetched once in full and cached — the
        history is small, and unlike daily.* there is no window-dependent
        query to get wrong.
        """
        cache_key = (dataset, field)
        cached = self._pit_cache.get(cache_key)
        if cached is not None:
            return cached

        # Local import: qdata is optional and only needed at call time.
        from qdata import DataQuery

        result = self._client.query(
            DataQuery(
                dataset=dataset, instruments=self._instruments,
                columns=("symbol", "report_date", "pub_date", field),
            )
        )
        cal = self._calendar()
        long = result.data.dropna(subset=["pub_date", field]).copy()
        if long.empty or cal.empty:
            frame = pd.DataFrame(index=pd.DatetimeIndex([], name="date"))
            self._pit_cache[cache_key] = frame
            return frame
        long["pub_date"] = pd.to_datetime(long["pub_date"])
        long["report_date"] = pd.to_datetime(long["report_date"])
        # A symbol can announce more than one report on the same calendar
        # day (a catch-up filing); the most recently-covered report_date is
        # the one actually reflected in that announcement.
        long = long.sort_values(["symbol", "pub_date", "report_date"]).drop_duplicates(
            ["symbol", "pub_date"], keep="last"
        )
        wide = long.pivot(index="pub_date", columns="symbol", values=field).sort_index()
        # Reindex onto (announcement dates ∪ trading calendar) before
        # forward-filling, then keep only the calendar rows: this makes a
        # weekend/holiday announcement visible on the next trading day
        # rather than needing pub_date to itself be a trading day.
        combined = wide.reindex(wide.index.union(cal)).ffill()
        frame = combined.reindex(cal)
        self._pit_cache[cache_key] = frame
        return frame

    def __call__(
        self, reference: str, start: str | None, end: str | None, lookback: int
    ) -> pd.DataFrame:
        namespace, _, field = reference.partition(".")

        if namespace == "daily":
            extended_start = self._extend_start(start, lookback)
            if field == "returns":
                # One extra warmup day: pct_change() turns the first row of
                # any window into NaN, so without it the oldest requested
                # date would be missing its return.
                close_start = (
                    self._extend_start(extended_start, 1) if extended_start else extended_start
                )
                close = self._load_field("stock_daily", "close", close_start, end)
                returns = close.pct_change()
                return _slice(returns, extended_start, end)
            if field not in _DAILY_QDATA_FIELDS:
                raise KeyError(f"unknown daily field: {field!r} (reference={reference!r})")
            return self._load_field("stock_daily", field, extended_start, end)

        if namespace == "valuation":
            target = _VALUATION_FIELDS.get(field)
            if target is None:
                raise NotImplementedError(
                    f"QdataPanelLoader does not implement valuation.{field} "
                    f"(reference={reference!r}); only {sorted(_VALUATION_FIELDS)} are wired up "
                    "— pcf_ratio needs a TTM operating cash flow, out of scope here"
                )
            dataset, source_field = target
            extended_start = self._extend_start(start, lookback)
            return self._load_field(dataset, source_field, extended_start, end)

        if namespace == "fundamental":
            target = _FUNDAMENTAL_RAW_FIELDS.get(field)
            if target is None:
                raise NotImplementedError(
                    f"QdataPanelLoader does not implement fundamental.{field} "
                    f"(reference={reference!r}). Only the raw statement line items "
                    f"{sorted(_FUNDAMENTAL_RAW_FIELDS)} are wired up (PIT forward-filled "
                    "from Tushare's income/balance/cashflow statements); the legacy "
                    "TTM/per-share/growth-rate/composite names factor-compute's own "
                    "catalog marks as \"Provider-owned point-in-time field; calculation "
                    "stays outside the factor\" have no verifiable public formula to "
                    "source them from and are intentionally left unimplemented."
                )
            dataset, source_field = target
            if dataset in _PIT_DATASETS:
                frame = self._pit_daily_panel(dataset, source_field)
                return _slice(frame, start, end)
            extended_start = self._extend_start(start, lookback)
            return self._load_field(dataset, source_field, extended_start, end)

        raise NotImplementedError(
            f"QdataPanelLoader does not implement {namespace!r} inputs "
            f"(reference={reference!r}); only daily.*/valuation.*/fundamental.* are wired up"
        )


__all__ = ["QdataPanelLoader"]
