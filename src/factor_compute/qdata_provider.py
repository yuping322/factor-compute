"""qdata-backed panel provider for the factor-compute boundary.

The factor package deliberately keeps qdata optional at import time.  qdata is
imported only when a provider is constructed or a panel is loaded, so the pure
factor runtime remains usable with in-memory panels and other providers.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from .execution import PanelProvider


class QDataProviderError(RuntimeError):
    """Raised when a qdata result cannot satisfy a factor panel request."""


class UnsupportedReferenceError(QDataProviderError):
    """Raised when a factor input has no canonical qdata mapping yet."""


_DAILY_FIELDS = {
    "daily.open": "open",
    "daily.high": "high",
    "daily.low": "low",
    "daily.close": "close",
    "daily.pre_close": "pre_close",
    "daily.volume": "volume",
    "daily.amount": "amount",
    "daily.turnover_rate": "turnover_rate",
}

_VALUATION_FIELDS = {
    "valuation.market_cap": "market_cap",
    "valuation.circulating_market_cap": "circulating_market_cap",
    "valuation.pe_ratio": "pe_ratio",
    "valuation.pb_ratio": "pb_ratio",
    "valuation.ps_ratio": "ps_ratio",
    "valuation.pcf_ratio": "pcf_ratio",
    "valuation.peg_ratio": "peg_ratio",
}

_FUNDAMENTAL_VALUATION_FIELDS = {
    "fundamental.market_cap": "market_cap",
    "fundamental.pb_ratio": "pb_ratio",
    "fundamental.PEG": "peg_ratio",
}

# These are the financial fields currently present in qdata's governed
# contracts.  Other provider-backed factor names fail explicitly below until a
# source mapping and semantic conversion have been approved.
_FUNDAMENTAL_FIELDS = {
    "fundamental.accounts_payable": ("financial_balance", "accounts_payable"),
    "fundamental.accounts_receivable": ("financial_balance", "accounts_receivable"),
    "fundamental.adjusted_net_profit": ("financial_income", "adjusted_net_profit"),
    "fundamental.eps": ("financial_income", "eps"),
    "fundamental.income_tax_expense": ("financial_income", "income_tax_expense"),
    "fundamental.interest_expense": ("financial_income", "interest_expense"),
    "fundamental.inventory": ("financial_balance", "inventory"),
    "fundamental.net_profit": ("financial_income", "net_profit"),
    "fundamental.operating_cash_flow": ("financial_cashflow", "operating_cf"),
    "fundamental.operating_cost": ("financial_income", "operating_cost"),
    "fundamental.operating_profit": ("financial_income", "operating_profit"),
    "fundamental.revenue": ("financial_income", "operating_revenue"),
    "fundamental.total_assets": ("financial_balance", "total_assets"),
}


class QDataPanelProvider(PanelProvider):
    """Adapt one committed qdata snapshot to factor-compute panels.

    ``snapshot`` is resolved and pinned at construction.  Every subsequent
    panel therefore belongs to the same immutable data view, which prevents a
    multi-input factor from combining different qdata snapshots.
    """

    def __init__(
        self,
        client,
        *,
        instruments: Sequence[str] = (),
        strict: bool = True,
    ) -> None:
        snapshot_id = client.resolved_snapshot_id
        if not snapshot_id:
            raise QDataProviderError("qdata has no committed snapshot")
        self.snapshot_id = snapshot_id
        self.client = client.snapshot(snapshot_id)
        self.instruments = tuple(str(value) for value in instruments)
        self.strict = strict

    @classmethod
    def from_root(
        cls,
        root: str | Path,
        *,
        snapshot: str = "latest",
        instruments: Sequence[str] = (),
        strict: bool = True,
    ) -> QDataPanelProvider:
        """Open and pin a qdata root without importing qdata at module load."""

        from qdata import open_client

        return cls(
            open_client(root, snapshot=snapshot),
            instruments=instruments,
            strict=strict,
        )

    @property
    def supported_references(self) -> tuple[str, ...]:
        return tuple(
            (
                *_DAILY_FIELDS,
                *_VALUATION_FIELDS,
                *_FUNDAMENTAL_VALUATION_FIELDS,
                *_FUNDAMENTAL_FIELDS,
                "daily.returns",
            )
        )

    def load(
        self,
        reference: str,
        start: str | None,
        end: str | None,
        lookback: int,
    ) -> pd.DataFrame:
        if reference == "daily.returns":
            close = self.load("daily.close", start, end, lookback + 1)
            return close.pct_change()
        if reference in _DAILY_FIELDS:
            return self._load_daily(reference, start, end, lookback)
        if reference in _VALUATION_FIELDS:
            return self._load_valuation(reference, start, end)
        if reference in _FUNDAMENTAL_VALUATION_FIELDS:
            return self._load_valuation(
                reference,
                start,
                end,
                value_field=_FUNDAMENTAL_VALUATION_FIELDS[reference],
            )
        if reference in _FUNDAMENTAL_FIELDS:
            return self._load_fundamental(reference, start, end)
        raise UnsupportedReferenceError(
            f"No qdata mapping for factor input {reference!r}; add it to the governed mapping first"
        )

    def _load_daily(self, reference: str, start: str | None, end: str | None, lookback: int):
        dates = self._calendar_dates()
        query_start = self._warmup_start(start, dates, lookback)
        value_field = _DAILY_FIELDS[reference]
        frame = self._query_frame(
            "stock_daily",
            columns=("symbol", "date", value_field),
            start=query_start,
            end=end,
            adjustment="qfq" if value_field in {"open", "high", "low", "close", "pre_close"} else "none",
            require_complete=True,
        )
        return _pivot(frame, date_field="date", value_field=value_field, instruments=self.instruments)

    def _load_valuation(
        self,
        reference: str,
        start: str | None,
        end: str | None,
        *,
        value_field: str | None = None,
    ):
        value_field = value_field or _VALUATION_FIELDS[reference]
        frame = self._query_frame(
            "stock_valuation",
            columns=("symbol", "date", "pub_date", value_field),
            start=start,
            end=end,
            all_revisions=True,
            require_complete=True,
        )
        evaluation_dates = self._evaluation_dates(start, end, frame)
        return _as_of_panel(
            frame,
            value_field=value_field,
            evaluation_dates=evaluation_dates,
            instruments=self.instruments,
            require_published=True,
        )

    def _load_fundamental(self, reference: str, start: str | None, end: str | None):
        dataset, value_field = _FUNDAMENTAL_FIELDS[reference]
        if start is None or end is None:
            raise QDataProviderError(
                f"Point-in-time financial input {reference!r} requires both start and end"
            )
        history_start = (pd.Timestamp(start) - pd.Timedelta(days=365 * 5)).strftime("%Y-%m-%d")
        frame = self._query_frame(
            dataset,
            columns=("symbol", "report_date", "pub_date", "report_type", value_field),
            start=history_start,
            end=end,
            all_revisions=True,
            require_complete=False,
        )
        evaluation_dates = self._evaluation_dates(start, end, frame)
        return _as_of_panel(
            frame,
            value_field=value_field,
            evaluation_dates=evaluation_dates,
            instruments=self.instruments,
            date_field="report_date",
            require_published=True,
        )

    def _query_frame(
        self,
        dataset: str,
        *,
        columns: Sequence[str],
        start: str | None = None,
        end: str | None = None,
        adjustment: str = "none",
        all_revisions: bool = False,
        require_complete: bool,
    ) -> pd.DataFrame:
        from qdata import DataQuery

        result = self.client.query(
            DataQuery(
                dataset,
                instruments=self.instruments,
                start=start,
                end=end,
                columns=tuple(columns),
                snapshot_id=self.snapshot_id,
                adjustment=adjustment,
                all_revisions=all_revisions,
            )
        )
        result.raise_for_failure()
        if require_complete and self.strict:
            result.require_complete()
        frame = result.to_pandas()
        if frame.empty:
            raise QDataProviderError(
                f"qdata returned no rows for dataset={dataset!r}, range=({start!r}, {end!r})"
            )
        return frame

    def _calendar_dates(self) -> pd.DatetimeIndex:
        from qdata import DataQuery

        result = self.client.query(
            DataQuery(
                "trading_calendar",
                columns=("date", "is_trading_day", "fetch_date"),
                snapshot_id=self.snapshot_id,
            )
        )
        result.raise_for_failure()
        frame = result.to_pandas()
        if frame.empty:
            if self.strict:
                raise QDataProviderError("qdata snapshot has no trading calendar")
            return pd.DatetimeIndex([])
        if "fetch_date" in frame.columns:
            frame["fetch_date"] = pd.to_datetime(frame["fetch_date"], errors="coerce")
            frame = (
                frame.sort_values(["date", "fetch_date"], kind="mergesort")
                .drop_duplicates("date", keep="last")
            )
        else:
            frame = frame.drop_duplicates("date", keep="last")
        dates = pd.to_datetime(
            frame.loc[frame["is_trading_day"].astype("boolean").fillna(False), "date"],
            errors="coerce",
        ).dropna()
        return pd.DatetimeIndex(sorted(dates.unique()))

    def _evaluation_dates(
        self,
        start: str | None,
        end: str | None,
        frame: pd.DataFrame,
    ) -> pd.DatetimeIndex:
        dates = self._calendar_dates()
        if len(dates) == 0:
            date_field = "date" if "date" in frame.columns else "report_date"
            dates = pd.DatetimeIndex(pd.to_datetime(frame[date_field], errors="coerce").dropna().unique())
        if start is not None:
            dates = dates[dates >= pd.Timestamp(start)]
        if end is not None:
            dates = dates[dates <= pd.Timestamp(end)]
        if len(dates) == 0:
            raise QDataProviderError(f"qdata has no evaluation dates in range=({start!r}, {end!r})")
        return dates

    @staticmethod
    def _warmup_start(
        start: str | None,
        calendar_dates: pd.DatetimeIndex,
        lookback: int,
    ) -> str | None:
        if start is None or lookback <= 0 or len(calendar_dates) == 0:
            return start
        prior = calendar_dates[calendar_dates < pd.Timestamp(start)]
        if len(prior) == 0:
            return start
        return prior[max(0, len(prior) - lookback)].strftime("%Y-%m-%d")


def _pivot(
    frame: pd.DataFrame,
    *,
    date_field: str,
    value_field: str,
    instruments: Sequence[str],
) -> pd.DataFrame:
    required = {"symbol", date_field, value_field}
    missing = required - set(frame.columns)
    if missing:
        raise QDataProviderError(f"qdata panel is missing columns: {sorted(missing)}")
    data = frame.copy()
    data[date_field] = pd.to_datetime(data[date_field], errors="coerce")
    data = data.dropna(subset=["symbol", date_field])
    data["symbol"] = data["symbol"].astype(str)
    if instruments:
        data = data.loc[data["symbol"].isin({str(value) for value in instruments})]
    if data.duplicated([date_field, "symbol"]).any():
        raise QDataProviderError(
            f"qdata returned duplicate observations for {date_field!r}/{value_field!r}"
        )
    panel = data.pivot(index=date_field, columns="symbol", values=value_field)
    panel.index.name = None
    panel.columns.name = None
    return panel.sort_index().sort_index(axis=1)


def _as_of_panel(
    frame: pd.DataFrame,
    *,
    value_field: str,
    evaluation_dates: pd.DatetimeIndex,
    instruments: Sequence[str],
    date_field: str = "date",
    require_published: bool,
) -> pd.DataFrame:
    required = {"symbol", date_field, "pub_date", value_field}
    missing = required - set(frame.columns)
    if missing:
        raise QDataProviderError(f"qdata PIT panel is missing columns: {sorted(missing)}")
    data = frame.copy()
    data[date_field] = pd.to_datetime(data[date_field], errors="coerce")
    data["pub_date"] = pd.to_datetime(data["pub_date"], errors="coerce")
    data["symbol"] = data["symbol"].astype(str)
    if instruments:
        data = data.loc[data["symbol"].isin({str(value) for value in instruments})]
    if require_published and data["pub_date"].notna().sum() == 0:
        raise QDataProviderError(f"qdata PIT field {value_field!r} has no publication dates")

    symbols = list(dict.fromkeys(instruments)) if instruments else sorted(data["symbol"].dropna().unique())
    output = pd.DataFrame(index=evaluation_dates, columns=symbols, dtype=float)
    for symbol in symbols:
        rows = data.loc[data["symbol"] == str(symbol)].dropna(subset=[date_field, "pub_date"])
        if rows.empty:
            continue
        rows = rows.sort_values([date_field, "pub_date"], kind="mergesort")
        for evaluation_date in evaluation_dates:
            eligible = rows.loc[
                (rows[date_field] <= evaluation_date) & (rows["pub_date"] <= evaluation_date)
            ]
            if not eligible.empty:
                output.loc[evaluation_date, symbol] = eligible.iloc[-1][value_field]
    output.columns.name = None
    return output


__all__ = ["QDataPanelProvider", "QDataProviderError", "UnsupportedReferenceError"]
