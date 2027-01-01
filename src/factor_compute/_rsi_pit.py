"""CSI800 research fields from one pinned canonical QData snapshot.

The start of the research tape includes the warm-up. Never infer visibility
from the date of a partition or shrink the cross section to output symbols.
"""

import hashlib
import io
import json

import numpy as np
import pandas as pd

from .factors._panel_ops import rolling_mean_2d

REFERENCES = tuple(
    "pit." + k
    for k in ("close", "amount", "ep", "flow", "event", "quality", "eligible")
)


def _tables(root, snapshot):
    from qdata.api.publication import publication
    from qdata.storage.canonical import CanonicalStore

    store = CanonicalStore(root, read_only=True)
    meta = json.loads(publication(root, snapshot).read_bytes())
    names = (
        "stock_daily",
        "daily_basic",
        "money_flow",
        "adj_factor",
        "stock_suspend",
        "index_weight",
        "performance_forecast",
        "trading_calendar",
    )
    pieces = {k: [] for k in names}
    for p in meta["partitions"]:
        name = p["dataset"]
        if name not in pieces:
            continue
        rel = f"canonical/dataset={name}/partition={p['partition_value']}/version={p['version_id']}"
        folder = root / rel
        if (
            p["path"] != rel
            or folder.resolve() != folder
            or any(
                (folder / k).is_symlink()
                for k in ("_COMMITTED", "provenance.json", "data.parquet")
            )
        ):
            raise ValueError("invalid PIT partition path")
        store.verify(folder)
        raw = (folder / "data.parquet").read_bytes()
        if (
            hashlib.sha256(raw).hexdigest()
            != (folder / "_COMMITTED").read_text().strip()
        ):
            raise ValueError("changed PIT partition")
        pieces[name].append(pd.read_parquet(io.BytesIO(raw)))
    if not all(pieces.values()):
        raise ValueError("incomplete CSI800 PIT snapshot")
    return {k: pd.concat(v, ignore_index=True) for k, v in pieces.items()}


def _clock(df):
    if (
        "known_at" not in df
        or not df.known_at.astype(str).str.contains(r"(?:Z|[+-]\d\d:?\d\d)$").all()
    ):
        raise ValueError("explicit PIT known_at required")
    return pd.to_datetime(df.known_at, utc=True, format="ISO8601").dt.tz_convert(
        "Asia/Shanghai"
    )


def _dates(values):
    return pd.to_datetime(values.astype(str), format="mixed").dt.normalize()


def project(tables, start, end):
    cal = tables["trading_calendar"]
    days = _dates(cal.loc[cal.is_trading_day.eq(1), "date"])
    days = pd.DatetimeIndex(days[days.between(start, end)]).sort_values()
    if days.empty or not days.is_unique or days[-1] != pd.Timestamp(end):
        raise ValueError("invalid PIT calendar")
    tape = None
    for name, fields in (
        ("stock_daily", ["amount", "volume", "close", "is_st"]),
        ("daily_basic", ["pb", "pe_ttm"]),
        ("adj_factor", ["adj_factor"]),
        ("stock_suspend", ["suspend_type"]),
        ("money_flow", ["net_inflow"]),
    ):
        src = tables[name]
        d = _dates(src.date)
        df = src.loc[d.isin(days)].copy()
        df["date"] = d.loc[df.index]
        if (
            _clock(df)
            > df.date.dt.tz_localize("Asia/Shanghai") + pd.Timedelta(hours=20)
        ).any():
            raise ValueError("late PIT observation")
        df = df.set_index(["date", "symbol"], verify_integrity=True)[
            fields
        ].sort_index()
        if tape is None:
            tape = df
        else:
            tape = tape.join(df)
    if (
        tape.empty
        or tape.isna().any().any()
        or not tape.is_st.isin([True, False, 0, 1]).all()
        or not tape.suspend_type.isin(["N", "S", "R"]).all()
        or not np.isfinite(tape.drop(columns="suspend_type")).all().all()
        or (tape[["close", "adj_factor"]] <= 0).any().any()
        or (tape[["amount", "volume"]] < 0).any().any()
        or not tape.groupby(level=1).size().eq(len(days)).all()
    ):
        raise ValueError("incomplete PIT tape")
    w = tables["index_weight"]
    w = w[w.index_code.isin(["000300.SH", "000905.SH"])].copy()
    w["date"] = _dates(w.date)
    w["known_at"] = _clock(w)
    fc = tables["performance_forecast"].copy()
    fc["date"] = _dates(fc.announce_date)
    fc["known_at"] = _clock(fc)
    fc = fc.sort_values(["date", "known_at"])
    close = (tape.close * tape.adj_factor).unstack()
    amount = tape.amount.unstack()
    ep = (1 / tape.pe_ttm.where(tape.pe_ttm > 0)).unstack()
    member = pd.DataFrame(False, index=close.index, columns=close.columns)
    event = pd.DataFrame(np.nan, index=close.index, columns=close.columns)
    for day in days:
        cutoff = day.tz_localize("Asia/Shanghai") + pd.Timedelta(hours=20)
        for code in ("000300.SH", "000905.SH"):
            block = w[(w.index_code == code) & (w.date <= day)]
            block = block[block.date == block.date.max()]
            if (
                block.empty
                or (block.known_at > cutoff).any()
                or block.symbol.duplicated().any()
                or not block.symbol.isin(close.columns).all()
                or not (block.weight > 0).all()
                or not np.isclose(block.weight.sum(), 100, atol=0.1)
                or member.loc[day, block.symbol].any()
            ):
                raise ValueError("invalid PIT membership")
            member.loc[day, block.symbol] = True
        seen = fc[(fc.date <= day) & (fc.known_at <= cutoff)]
        if seen.duplicated(["symbol", "date", "known_at"]).any():
            raise ValueError("ambiguous PIT forecast")
        known = seen.drop_duplicates("symbol", keep="last").set_index("symbol")
        event.loc[day] = (
            (known.change_ratio_lower + known.change_ratio_upper) / 2
        ).reindex(close.columns)
    adv = rolling_mean_2d(amount.to_numpy(dtype=float), 20)
    eligible = (
        member
        & ~tape.is_st.astype(bool).unstack()
        & (adv >= 30_000_000)
        & (ep > 0)
        & (close <= close.shift(20) * 1.35)
        & ((tape.volume > 0) & (tape.amount > 0) & tape.suspend_type.ne("S")).unstack()
    )
    return {
        "pit.amount": amount,
        "pit.close": close,
        "pit.eligible": eligible,
        "pit.ep": ep,
        "pit.flow": (tape.net_inflow / tape.amount.where(tape.amount > 0)).unstack(),
        "pit.quality": tape.pb.where(tape.pb > 0).unstack() * ep,
        "pit.event": event,
    }
