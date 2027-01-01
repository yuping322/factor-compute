import pandas as pd
import pytest

from factor_compute import _rsi_pit as pit
from factor_compute.qdata_provider import QDataPanelProvider


def sample():
    days = pd.bdate_range("2025-01-01", periods=24)
    rows = pd.MultiIndex.from_product(
        [days, ["A", "B"]], names=["date", "symbol"]
    ).to_frame(index=False)
    rows["known_at"] = rows.date.dt.tz_localize("Asia/Shanghai") + pd.Timedelta(
        hours=18
    )
    return {
        "trading_calendar": pd.DataFrame({"date": days, "is_trading_day": True}),
        "index_weight": rows.iloc[:2].assign(
            index_code=["000300.SH", "000905.SH"], weight=100
        ),
        "stock_daily": rows.assign(is_st=False, close=10.0, amount=40e6, volume=4e6),
        "stock_suspend": rows.assign(suspend_type="N"),
        "daily_basic": rows.assign(pb=2.0, pe_ttm=10.0),
        "adj_factor": rows.assign(adj_factor=1.2),
        "money_flow": rows.assign(net_inflow=4e6),
        "performance_forecast": rows.tail(1).assign(
            announce_date=days[-1], change_ratio_lower=1.0, change_ratio_upper=3.0
        ),
    }


def test_pit_provider(monkeypatch):
    tables = sample()
    p = object.__new__(QDataPanelProvider)
    p._pit_root, p.snapshot_id, p.price_adjustment, p._pit_cache = True, "s", "hfq", {}
    monkeypatch.setattr(pit, "_tables", lambda *_: tables)
    values = {k: p.load(k, "2025-01-01", "2025-02-03", 0) for k in pit.REFERENCES}
    assert set(values) <= set(p.supported_references)
    assert not values["pit.eligible"].iloc[:20].any().any()
    assert values["pit.eligible"].iloc[20:].all().all()
    assert values["pit.event"].iloc[:-1].isna().all().all()
    assert values["pit.event"].iloc[-1, 1] == 2
    for name, expected in {
        "amount": 40e6, "close": 12.0, "flow": 0.1, "ep": 0.1, "quality": 0.2
    }.items():
        assert values["pit." + name].eq(expected).all().all()


@pytest.mark.parametrize("table", ["stock_daily", "index_weight", "stock_suspend"])
def test_late(table):
    tables = sample()
    tables[table]["known_at"] += pd.Timedelta(hours=4)
    with pytest.raises(ValueError):
        pit.project(tables, "2025-01-01", "2025-02-03")


def test_st_and_halt_are_ineligible_on_the_observed_day():
    tables = sample()
    tables["stock_daily"].loc[44, "is_st"] = True
    tables["stock_suspend"].loc[45, "suspend_type"] = "S"
    mask = pit.project(tables, "2025-01-01", "2025-02-03")["pit.eligible"]
    assert not mask.iloc[-2].any()
    assert mask.iloc[-1].all()
