"""Optional ``qdata``-backed :data:`~factor_compute.provider.PanelLoader`.

This module is the imperative I/O boundary the ``provider.py`` protocol is
meant for: it is not a substitute for pure factor code, and never enters
``spec.py``/``definitions.py``. It has no hard dependency on the ``qdata``
package at import time — only a live ``qdata.DataClient`` instance handed to
the constructor is required at call time — so installing factor-compute alone
still works without qdata present.

Only ``daily.*`` references are wired up (``open``/``high``/``low``/``close``/
``volume``/``amount``/``turnover_rate``, plus ``returns`` derived from
``close``). ``valuation.*``/``fundamental.*`` need point-in-time financial
statement alignment and are out of scope here; ``provider.*`` is out of scope
by design (see ``docs/provider-factor-contract.md``) and always raises.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

_DAILY_QDATA_FIELDS = {"open", "high", "low", "close", "volume", "amount", "turnover_rate"}


def _slice(frame: pd.DataFrame, start: str | None, end: str | None) -> pd.DataFrame:
    out = frame
    if start is not None:
        out = out.loc[out.index >= pd.Timestamp(start)]
    if end is not None:
        out = out.loc[out.index <= pd.Timestamp(end)]
    return out


class QdataPanelLoader:
    """Adapts a ``qdata.DataClient`` to the factor_compute ``PanelLoader`` protocol.

    Caches each fetched ``daily.*`` field panel by its exact ``(field, start,
    end)`` window, so a batch of hundreds of factors that share the same
    lookback for ``daily.close`` (etc.) issues one query per field per
    distinct window rather than one per factor. The cache key is exact
    (never "a wider already-fetched window contains this one") because two
    fields fetched for the same window are guaranteed the same symbol
    (column) universe, while slicing a wider cached frame down would not be
    — see the comment on ``_load_field``.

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
        self._field_cache: dict[tuple[str, str | None, str | None], pd.DataFrame] = {}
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

    def _load_field(self, field: str, start: str | None, end: str | None) -> pd.DataFrame:
        # Cache key is the exact (field, start, end) window, not a "wider window
        # contains this one" match. Two fields fetched for the *same* window are
        # guaranteed the same symbol (column) universe, because both pivots come
        # from the same underlying (date, symbol) row set. Slicing a wider cached
        # frame down to a narrower window would keep that wider fetch's full
        # column set (e.g. a symbol only listed/traded near the wider window's
        # start) even though a fresh fetch of the narrower window alone would
        # never have included it — breaking column alignment against a sibling
        # field (e.g. high/low/close for the same factor) fetched fresh for
        # that narrower window. See quant_core.exceptions.AlignmentError.
        cache_key = (field, start, end)
        cached = self._field_cache.get(cache_key)
        if cached is not None:
            return cached
        panels = self._client.panel(
            "stock_daily", (field,), start=start, end=end, adjustment=self._adjustment,
            instruments=self._instruments,
        )
        frame = panels[field]
        self._field_cache[cache_key] = frame
        return frame

    def __call__(
        self, reference: str, start: str | None, end: str | None, lookback: int
    ) -> pd.DataFrame:
        namespace, _, field = reference.partition(".")
        if namespace != "daily":
            raise NotImplementedError(
                f"QdataPanelLoader does not implement {namespace!r} inputs "
                f"(reference={reference!r}); only daily.* is wired up"
            )
        extended_start = self._extend_start(start, lookback)
        if field == "returns":
            # One extra warmup day: pct_change() turns the first row of any
            # window into NaN, so without it the oldest requested date would
            # be missing its return.
            close_start = self._extend_start(extended_start, 1) if extended_start else extended_start
            close = self._load_field("close", close_start, end)
            returns = close.pct_change()
            return _slice(returns, extended_start, end)
        if field not in _DAILY_QDATA_FIELDS:
            raise KeyError(f"unknown daily field: {field!r} (reference={reference!r})")
        return self._load_field(field, extended_start, end)


__all__ = ["QdataPanelLoader"]
