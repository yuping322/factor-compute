"""Raw OHLCV/valuation/money-flow lag families.

These mirror ``analysis_v2/factors/batch_compute/raw_formatter.py`` and the
``flatten_fields``/``flatten_max_lag`` table declarations in
``analysis_v2/schemas/contracts/{market_data,valuation,money_flow}.py``: for each
flattened field the legacy runtime materialised ``raw_<table>_<field>_lag<N>`` as
the field's value ``N`` bars back (``lag0`` is the current bar). That is exactly
``quant_core.indicators.ref(panel, periods=N)``; there is no other computation.

Confirmed against ``analysis_v2`` (commit checked out at migration time):
  - ``scripts/compute_raw_daily_lags.py``: ``row[f"raw_daily_{field}_lag{lag}"] =
    window[n - 1 - lag]`` for ``field in {close, open, high, low, volume, amount}``.
  - ``analysis_v2/factors/batch_compute/raw_formatter.py::_extract_fields``: the
    same ``data[n - 1 - lag, j]`` indexing, generalised to every flattened table
    (daily, valuation, money_flow).
  - ``analysis_v2/schemas/contracts/market_data.py``: daily flatten fields are
    ``close, pre_close, change, change_pct, open, high, low, volume, amount``
    with ``flatten_max_lag=60`` (lag0..lag60, 61 values).
  - ``analysis_v2/schemas/contracts/valuation.py``: valuation flatten fields are
    ``pe_ratio, pe_ttm, pb_ratio, ps_ratio, pcf_ratio, market_cap,
    circulating_market_cap, dv_ratio, dv_ttm, turnover_ratio`` with
    ``flatten_max_lag=30`` (lag0..lag30, 31 values).
  - ``analysis_v2/schemas/contracts/money_flow.py``: money-flow flatten fields
    are ``net_inflow, super_large_net_inflow, large_net_inflow`` with
    ``flatten_max_lag=20`` (lag0..lag20, 21 values).

``turnover_ratio`` reuses the ``daily.turnover_rate`` panel ref, matching the
existing ``turnover_ratio`` factor in ``definitions.py`` (the valuation table's
``turnover_ratio`` and the daily table's ``turnover_rate`` are the same series).
All other valuation fields reuse the ``valuation.<field>`` refs already used by
the standalone ``pe_ratio``/``pb_ratio``/``ps_ratio``/``pcf_ratio``/``market_cap``/
``circulating_market_cap`` factors in ``definitions.py``, so a caller supplying
those panels for the plain factor also gets the lag family for free.
"""

from __future__ import annotations

import quant_core.indicators as qi

from ..authoring.families import parameterized_spec
from ..model import FactorSpec

_RAW_DAILY_FIELDS: dict[str, str] = {
    "close": "daily.close",
    "pre_close": "daily.pre_close",
    "change": "daily.change",
    "change_pct": "daily.change_pct",
    "open": "daily.open",
    "high": "daily.high",
    "low": "daily.low",
    "volume": "daily.volume",
    "amount": "daily.amount",
}
_RAW_DAILY_MAX_LAG = 60

_RAW_VALUATION_FIELDS: dict[str, str] = {
    "pe_ratio": "valuation.pe_ratio",
    "pe_ttm": "valuation.pe_ttm",
    "pb_ratio": "valuation.pb_ratio",
    "ps_ratio": "valuation.ps_ratio",
    "pcf_ratio": "valuation.pcf_ratio",
    "market_cap": "valuation.market_cap",
    "circulating_market_cap": "valuation.circulating_market_cap",
    "dv_ratio": "valuation.dv_ratio",
    "dv_ttm": "valuation.dv_ttm",
    "turnover_ratio": "daily.turnover_rate",
}
_RAW_VALUATION_MAX_LAG = 30

_RAW_MONEY_FLOW_FIELDS: dict[str, str] = {
    "net_inflow": "money_flow.net_inflow",
    "super_large_net_inflow": "money_flow.super_large_net_inflow",
    "large_net_inflow": "money_flow.large_net_inflow",
}
_RAW_MONEY_FLOW_MAX_LAG = 20


def _lag_family(*, prefix: str, fields: dict[str, str], max_lag: int) -> tuple[FactorSpec, ...]:
    specs = []
    for field, ref in fields.items():
        for lag in range(max_lag + 1):
            specs.append(
                parameterized_spec(
                    name=f"raw_{prefix}_{field}_lag{lag}",
                    function=qi.ref,
                    inputs={"series": ref},
                    params={"periods": lag},
                    lookback=lag,
                    category="raw",
                )
            )
    return tuple(specs)


_RAW_LAG_FACTORS: tuple[FactorSpec, ...] = (
    _lag_family(prefix="daily", fields=_RAW_DAILY_FIELDS, max_lag=_RAW_DAILY_MAX_LAG)
    + _lag_family(prefix="valuation", fields=_RAW_VALUATION_FIELDS, max_lag=_RAW_VALUATION_MAX_LAG)
    + _lag_family(prefix="money_flow", fields=_RAW_MONEY_FLOW_FIELDS, max_lag=_RAW_MONEY_FLOW_MAX_LAG)
)


def _identity(value):
    return value


# Bare field pass-throughs. These were previously synthesised as ``provider``
# identity stubs (``provider.<name>``); they are ordinary OHLCV panel values
# already available under the ``daily.*`` refs used everywhere else, so there
# is no reason to route them through a separate provider panel.
_RAW_BARE_FIELD_FACTORS: tuple[FactorSpec, ...] = tuple(
    parameterized_spec(
        name=field,
        function=_identity,
        inputs={"value": f"daily.{field}"},
        category="technical",
    )
    for field in ("close", "open", "high", "low", "volume", "amount")
)

RAW_FACTORS: tuple[FactorSpec, ...] = _RAW_LAG_FACTORS + _RAW_BARE_FIELD_FACTORS

__all__ = ["RAW_FACTORS"]
