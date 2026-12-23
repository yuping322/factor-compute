"""Batch 2B pure PIT financial, valuation, quality, Guosheng & Barra factor specs.

All 127 canonical specs (covering 132 roadmap factors including 5 existing
catalog aliases: ``grossprofit``, ``roa``, ``asset_turnover``, ``fina_exp_ratio``,
``roic``) are bound exclusively to the governed ``qdata_provider.py`` input
contracts (``daily.*``, ``valuation.*``, ``fundamental.*``) with zero local I/O,
zero pandas ``.rolling()``/``.ewm()``, and strict PIT causality.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..model import FactorSpec
from ._panel_ops import (
    causal_ema_2d,
    rolling_corr_2d,
    rolling_mean_2d,
    rolling_std_2d,
)


def safe_div(a, b) -> pd.DataFrame:
    if isinstance(a, pd.DataFrame) and isinstance(b, pd.DataFrame):
        denom = b.where(b.abs() > 1e-12)
        return a / denom
    if isinstance(b, pd.DataFrame):
        denom = b.where(b.abs() > 1e-12)
        return a / denom
    return a / b


def causal_ema(frame: pd.DataFrame, span: int) -> pd.DataFrame:
    arr = causal_ema_2d(frame.to_numpy(dtype=float, copy=False), span=span)
    return pd.DataFrame(arr, index=frame.index, columns=frame.columns)


def panel_mean(frame: pd.DataFrame, window: int) -> pd.DataFrame:
    arr = rolling_mean_2d(frame.to_numpy(dtype=float, copy=False), window=window)
    return pd.DataFrame(arr, index=frame.index, columns=frame.columns)


def panel_sum(frame: pd.DataFrame, window: int) -> pd.DataFrame:
    return panel_mean(frame, window=window) * float(window)


def panel_std(frame: pd.DataFrame, window: int) -> pd.DataFrame:
    arr = rolling_std_2d(frame.to_numpy(dtype=float, copy=False), window=window)
    return pd.DataFrame(arr, index=frame.index, columns=frame.columns)


def ts_corr_panel(x: pd.DataFrame, y: pd.DataFrame, window: int) -> pd.DataFrame:
    arr = rolling_corr_2d(x.to_numpy(dtype=float, copy=False), y.to_numpy(dtype=float, copy=False), window=window)
    return pd.DataFrame(arr, index=x.index, columns=x.columns)


def _cs_zscore(frame: pd.DataFrame) -> pd.DataFrame:
    arr = frame.to_numpy(dtype=float, copy=False)
    valid = np.isfinite(arr)
    cnt = valid.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(cnt > 0, np.nansum(np.where(valid, arr, np.nan), axis=1, keepdims=True) / cnt, np.nan)
        diff = np.where(valid, arr - mean, np.nan)
        var = np.where(cnt > 1, np.nansum(diff * diff, axis=1, keepdims=True) / (cnt - 1.0), np.nan)
        std = np.sqrt(var)
        z = np.where(valid, np.where(std > 1e-12, diff / std, 0.0), np.nan)
    return pd.DataFrame(z, index=frame.index, columns=frame.columns)


def _cs_rank(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.rank(axis=1, pct=True)


def _returns(close: pd.DataFrame) -> pd.DataFrame:
    prev = close.shift(1)
    return safe_div(close - prev, prev)


def _book_equity(market_cap: pd.DataFrame, pb_ratio: pd.DataFrame) -> pd.DataFrame:
    pb = pb_ratio.where(pb_ratio > 0)
    return safe_div(market_cap, pb)


def _liabilities(total_assets: pd.DataFrame, market_cap: pd.DataFrame, pb_ratio: pd.DataFrame) -> pd.DataFrame:
    eq = _book_equity(market_cap, pb_ratio)
    return (total_assets - eq).clip(lower=0.0)


def _yoy(x: pd.DataFrame, lag: int = 252) -> pd.DataFrame:
    prev = x.shift(lag)
    return safe_div(x - prev, prev.abs())


def _qoq_diff(x: pd.DataFrame, lag: int = 63) -> pd.DataFrame:
    return x - x.shift(lag)


def _yoy_diff(x: pd.DataFrame, lag: int = 252) -> pd.DataFrame:
    return x - x.shift(lag)


def _spec(
    name: str,
    compute,
    inputs: dict[str, str],
    lookback: int,
    category: str,
    description: str = "",
    aliases: tuple[str, ...] = (),
) -> FactorSpec:
    compute.__name__ = name
    return FactorSpec(
        name=name,
        compute=compute,
        inputs=inputs,
        lookback=lookback,
        category=category,
        aliases=aliases,
        description=description or f"Pure PIT {category} factor: {name}",
    )


# ---------------------------------------------------------------------------
# 1. Barra Style Risk Factors (18)
# ---------------------------------------------------------------------------
def _barra_beta_raw(close: pd.DataFrame, window: int = 252) -> pd.DataFrame:
    ret = _returns(close)
    ret_np = ret.to_numpy(dtype=float, copy=False)
    fin = np.isfinite(ret_np)
    cnt = fin.sum(axis=1, keepdims=True)
    with np.errstate(all="ignore"):
        mkt_arr = np.where(cnt > 0, np.where(fin, ret_np, 0.0).sum(axis=1, keepdims=True) / np.maximum(cnt, 1), np.nan)
    mkt = pd.DataFrame(np.repeat(mkt_arr, ret.shape[1], axis=1), index=ret.index, columns=ret.columns)
    corr = ts_corr_panel(ret, mkt, window=window)
    std_s = panel_std(ret, window=window)
    std_m = panel_std(mkt, window=window)
    return corr * safe_div(std_s, std_m)


def _barra_residual_vol(close: pd.DataFrame, window: int = 252) -> pd.DataFrame:
    ret = _returns(close)
    ret_np = ret.to_numpy(dtype=float, copy=False)
    fin = np.isfinite(ret_np)
    cnt = fin.sum(axis=1, keepdims=True)
    with np.errstate(all="ignore"):
        mkt_arr = np.where(cnt > 0, np.where(fin, ret_np, 0.0).sum(axis=1, keepdims=True) / np.maximum(cnt, 1), np.nan)
    mkt = pd.DataFrame(np.repeat(mkt_arr, ret.shape[1], axis=1), index=ret.index, columns=ret.columns)
    beta = _barra_beta_raw(close, window=window)
    resid = ret - beta * mkt
    return panel_std(resid, window=window)


def _barra_historical_sigma(close: pd.DataFrame) -> pd.DataFrame:
    return panel_std(_returns(close), window=252)


def _barra_historical_sigma_ann(close: pd.DataFrame) -> pd.DataFrame:
    return panel_std(_returns(close), window=252) * np.sqrt(252.0)


def _barra_beta(close: pd.DataFrame) -> pd.DataFrame:
    return _cs_zscore(_barra_beta_raw(close, window=252))


def _barra_beta_ann(close: pd.DataFrame) -> pd.DataFrame:
    return _barra_beta_raw(close, window=252)


def _barra_resid_vol_ann(close: pd.DataFrame) -> pd.DataFrame:
    return _barra_residual_vol(close, window=252) * np.sqrt(252.0)


def _barra_cumulative_range(close: pd.DataFrame) -> pd.DataFrame:
    # Strictly causal 252-day cumulative log-return range
    ret = _returns(close)
    cum = panel_sum(np.log1p(ret.clip(lower=-0.99)), window=21)
    # Approximate 12-month monthly cumulative range via 12 trailing 21d blocks
    blocks = [cum.shift(21 * k) for k in range(12)]
    stacked = np.stack([b.to_numpy(dtype=float, copy=False) for b in blocks], axis=0)
    with np.errstate(all="ignore"):
        rng = np.nanmax(stacked, axis=0) - np.nanmin(stacked, axis=0)
    return pd.DataFrame(rng, index=close.index, columns=close.columns)


def _barra_relative_strength(close: pd.DataFrame) -> pd.DataFrame:
    ret = np.log1p(_returns(close).clip(lower=-0.99))
    return causal_ema(ret.shift(21), span=126)


def _barra_momentum(close: pd.DataFrame) -> pd.DataFrame:
    return _cs_zscore(_barra_relative_strength(close))


def _barra_size(market_cap: pd.DataFrame) -> pd.DataFrame:
    return _cs_zscore(np.log(market_cap.where(market_cap > 0)))


def _barra_non_linear_size(market_cap: pd.DataFrame) -> pd.DataFrame:
    s = _barra_size(market_cap)
    cube = s ** 3
    # Orthogonalize cube against s cross-sectionally per date
    a = s.to_numpy(dtype=float, copy=False)
    b = cube.to_numpy(dtype=float, copy=False)
    out = np.full_like(a, np.nan)
    for t in range(a.shape[0]):
        m = np.isfinite(a[t]) & np.isfinite(b[t])
        if m.sum() >= 3:
            x = a[t, m]
            y = b[t, m]
            denom = np.dot(x, x)
            coef = np.dot(x, y) / denom if denom > 1e-12 else 0.0
            out[t, m] = y - coef * x
    return _cs_zscore(pd.DataFrame(out, index=market_cap.index, columns=market_cap.columns))


def _barra_liquidity(turnover_rate: pd.DataFrame) -> pd.DataFrame:
    st_1m = np.log(panel_sum(turnover_rate.clip(lower=0.0), window=21).clip(lower=1e-8))
    st_3m = np.log((panel_sum(turnover_rate.clip(lower=0.0), window=63) / 3.0).clip(lower=1e-8))
    st_12m = np.log((panel_sum(turnover_rate.clip(lower=0.0), window=252) / 12.0).clip(lower=1e-8))
    return _cs_zscore(0.35 * st_1m + 0.35 * st_3m + 0.30 * st_12m)


def _barra_book_to_price(pb_ratio: pd.DataFrame) -> pd.DataFrame:
    return _cs_zscore(safe_div(1.0, pb_ratio.where(pb_ratio > 0)))


def _barra_earnings_yield(pe_ratio: pd.DataFrame, pcf_ratio: pd.DataFrame) -> pd.DataFrame:
    ep = safe_div(1.0, pe_ratio)
    cfp = safe_div(1.0, pcf_ratio)
    return _cs_zscore(0.68 * _cs_zscore(ep) + 0.32 * _cs_zscore(cfp))


def _barra_growth(revenue: pd.DataFrame, net_profit: pd.DataFrame) -> pd.DataFrame:
    return _cs_zscore(0.5 * _cs_zscore(_yoy(revenue)) + 0.5 * _cs_zscore(_yoy(net_profit)))


def _barra_leverage(total_assets: pd.DataFrame, market_cap: pd.DataFrame, pb_ratio: pd.DataFrame) -> pd.DataFrame:
    liab = _liabilities(total_assets, market_cap, pb_ratio)
    eq = _book_equity(market_cap, pb_ratio)
    mlev = safe_div(market_cap + liab, market_cap)
    dtoa = safe_div(liab, total_assets)
    blev = safe_div(eq + liab, eq)
    return _cs_zscore((_cs_zscore(mlev) + _cs_zscore(dtoa) + _cs_zscore(blev)) / 3.0)


def _barra_profitability(
    revenue: pd.DataFrame,
    operating_cost: pd.DataFrame,
    net_profit: pd.DataFrame,
    total_assets: pd.DataFrame,
) -> pd.DataFrame:
    gpm = safe_div(revenue - operating_cost, revenue)
    roa = safe_div(net_profit, total_assets)
    at = safe_div(revenue, total_assets)
    return _cs_zscore((_cs_zscore(gpm) + _cs_zscore(roa) + _cs_zscore(at)) / 3.0)


_BARRA_BATCH2 = (
    _spec("historical_sigma", _barra_historical_sigma, {"close": "daily.close"}, 252, "barra"),
    _spec("historical_sigma_annualized", _barra_historical_sigma_ann, {"close": "daily.close"}, 252, "barra"),
    _spec("beta_raw", lambda close: _barra_beta_raw(close, 252), {"close": "daily.close"}, 252, "barra"),
    _spec("beta", _barra_beta, {"close": "daily.close"}, 252, "barra"),
    _spec("beta_annualized", _barra_beta_ann, {"close": "daily.close"}, 252, "barra"),
    _spec("residual_volatility", lambda close: _barra_residual_vol(close, 252), {"close": "daily.close"}, 252, "barra"),
    _spec("residual_volatility_annualized", _barra_resid_vol_ann, {"close": "daily.close"}, 252, "barra"),
    _spec("cumulative_range", _barra_cumulative_range, {"close": "daily.close"}, 252, "barra"),
    _spec("relative_strength", _barra_relative_strength, {"close": "daily.close"}, 252, "barra"),
    _spec("momentum", _barra_momentum, {"close": "daily.close"}, 252, "barra"),
    _spec("size", _barra_size, {"market_cap": "valuation.market_cap"}, 1, "barra"),
    _spec("non_linear_size", _barra_non_linear_size, {"market_cap": "valuation.market_cap"}, 1, "barra"),
    _spec("liquidity_barra", _barra_liquidity, {"turnover_rate": "daily.turnover_rate"}, 252, "barra"),
    _spec("book_to_price", _barra_book_to_price, {"pb_ratio": "valuation.pb_ratio"}, 1, "barra"),
    _spec("earnings_yield", _barra_earnings_yield, {"pe_ratio": "valuation.pe_ratio", "pcf_ratio": "valuation.pcf_ratio"}, 1, "barra"),
    _spec("growth", _barra_growth, {"revenue": "fundamental.revenue", "net_profit": "fundamental.net_profit"}, 252, "barra"),
    _spec("leverage", _barra_leverage, {"total_assets": "fundamental.total_assets", "market_cap": "valuation.market_cap", "pb_ratio": "valuation.pb_ratio"}, 1, "barra"),
    _spec("profitability", _barra_profitability, {"revenue": "fundamental.revenue", "operating_cost": "fundamental.operating_cost", "net_profit": "fundamental.net_profit", "total_assets": "fundamental.total_assets"}, 1, "barra"),
)


# ---------------------------------------------------------------------------
# 2. Defense Dividend (4), Defense Value (5), Distress (1), Equity Issuance (1),
#    Growth (2), Valuation (1), Value (1)
# ---------------------------------------------------------------------------
def _div_yield_proxy(operating_cash_flow: pd.DataFrame, net_profit: pd.DataFrame, market_cap: pd.DataFrame) -> pd.DataFrame:
    # Free cash payout proxy bounded by positive earnings & cashflow
    distributable = np.minimum(operating_cash_flow.clip(lower=0.0), net_profit.clip(lower=0.0))
    return safe_div(distributable, market_cap)


_DEFENSE_DIVIDEND_BATCH2 = (
    _spec(
        "dividend_yield_ttm",
        _div_yield_proxy,
        {"operating_cash_flow": "fundamental.operating_cash_flow", "net_profit": "fundamental.net_profit", "market_cap": "valuation.market_cap"},
        1,
        "defense_dividend",
    ),
    _spec(
        "dividend_growth_ttm",
        lambda operating_cash_flow, net_profit, market_cap: _yoy(_div_yield_proxy(operating_cash_flow, net_profit, market_cap)),
        {"operating_cash_flow": "fundamental.operating_cash_flow", "net_profit": "fundamental.net_profit", "market_cap": "valuation.market_cap"},
        252,
        "defense_dividend",
    ),
    _spec(
        "dividend_quality",
        lambda operating_cash_flow, net_profit: safe_div(operating_cash_flow, net_profit.where(net_profit > 0)),
        {"operating_cash_flow": "fundamental.operating_cash_flow", "net_profit": "fundamental.net_profit"},
        1,
        "defense_dividend",
    ),
    _spec(
        "dividend_score",
        lambda operating_cash_flow, net_profit, market_cap: 0.5 * _cs_rank(_div_yield_proxy(operating_cash_flow, net_profit, market_cap))
        + 0.5 * _cs_rank(safe_div(operating_cash_flow, net_profit.where(net_profit > 0))),
        {"operating_cash_flow": "fundamental.operating_cash_flow", "net_profit": "fundamental.net_profit", "market_cap": "valuation.market_cap"},
        1,
        "defense_dividend",
    ),
)

_DEFENSE_VALUE_BATCH2 = (
    _spec("value_book_to_price", lambda pb_ratio: safe_div(1.0, pb_ratio.where(pb_ratio > 0)), {"pb_ratio": "valuation.pb_ratio"}, 1, "defense_value"),
    _spec("value_pb_raw", lambda pb_ratio: pb_ratio.astype(float), {"pb_ratio": "valuation.pb_ratio"}, 1, "defense_value"),
    _spec("value_earnings_yield", lambda pe_ratio: safe_div(1.0, pe_ratio), {"pe_ratio": "valuation.pe_ratio"}, 1, "defense_value"),
    _spec("value_ps_inv", lambda ps_ratio: safe_div(1.0, ps_ratio.where(ps_ratio > 0)), {"ps_ratio": "valuation.ps_ratio"}, 1, "defense_value"),
    _spec(
        "value_composite",
        lambda pe_ratio, pb_ratio, ps_ratio, pcf_ratio: (
            _cs_zscore(safe_div(1.0, pe_ratio))
            + _cs_zscore(safe_div(1.0, pb_ratio.where(pb_ratio > 0)))
            + _cs_zscore(safe_div(1.0, ps_ratio.where(ps_ratio > 0)))
            + _cs_zscore(safe_div(1.0, pcf_ratio))
        ) / 4.0,
        {"pe_ratio": "valuation.pe_ratio", "pb_ratio": "valuation.pb_ratio", "ps_ratio": "valuation.ps_ratio", "pcf_ratio": "valuation.pcf_ratio"},
        1,
        "defense_value",
    ),
)

_MISC_VAL_GROWTH_BATCH2 = (
    _spec(
        "kz_index",
        lambda operating_cash_flow, total_assets, market_cap, pb_ratio: (
            -1.0019 * safe_div(operating_cash_flow, total_assets)
            + 0.2826 * safe_div(market_cap + _liabilities(total_assets, market_cap, pb_ratio), total_assets)
            + 3.1391 * safe_div(_liabilities(total_assets, market_cap, pb_ratio), total_assets)
        ),
        {"operating_cash_flow": "fundamental.operating_cash_flow", "total_assets": "fundamental.total_assets", "market_cap": "valuation.market_cap", "pb_ratio": "valuation.pb_ratio"},
        1,
        "distress_valuation",
    ),
    _spec(
        "investment_to_assets",
        lambda total_assets: _yoy(total_assets),
        {"total_assets": "fundamental.total_assets"},
        252,
        "equity_issuance",
    ),
    _spec(
        "np_parent_growth",
        lambda net_profit: _yoy(net_profit),
        {"net_profit": "fundamental.net_profit"},
        252,
        "growth",
    ),
    _spec(
        "earnings_growth",
        lambda eps: _yoy(eps),
        {"eps": "fundamental.eps"},
        252,
        "growth",
    ),
    _spec(
        "meta_value",
        lambda pe_ratio, pb_ratio, ps_ratio, pcf_ratio: (
            _cs_rank(safe_div(1.0, pe_ratio))
            + _cs_rank(safe_div(1.0, pb_ratio.where(pb_ratio > 0)))
            + _cs_rank(safe_div(1.0, ps_ratio.where(ps_ratio > 0)))
            + _cs_rank(safe_div(1.0, pcf_ratio))
        ) / 4.0,
        {"pe_ratio": "valuation.pe_ratio", "pb_ratio": "valuation.pb_ratio", "ps_ratio": "valuation.ps_ratio", "pcf_ratio": "valuation.pcf_ratio"},
        1,
        "valuation",
    ),
    _spec(
        "sales_to_ev",
        lambda revenue, total_assets, market_cap, pb_ratio: safe_div(revenue, market_cap + _liabilities(total_assets, market_cap, pb_ratio)),
        {"revenue": "fundamental.revenue", "total_assets": "fundamental.total_assets", "market_cap": "valuation.market_cap", "pb_ratio": "valuation.pb_ratio"},
        1,
        "value",
    ),
)


# ---------------------------------------------------------------------------
# 3. Financial Ratios (13 canonical; roa -> roa_ttm and roic -> roic_ttm are aliases)
# ---------------------------------------------------------------------------
_FINANCIAL_BATCH2 = (
    _spec("roa_ttm", lambda net_profit, total_assets: safe_div(net_profit, total_assets), {"net_profit": "fundamental.net_profit", "total_assets": "fundamental.total_assets"}, 1, "financial"),
    _spec("roa_pct", lambda net_profit, total_assets: 100.0 * safe_div(net_profit, total_assets), {"net_profit": "fundamental.net_profit", "total_assets": "fundamental.total_assets"}, 1, "financial"),
    _spec("roa_q", lambda net_profit, total_assets: safe_div(net_profit, total_assets) / 4.0, {"net_profit": "fundamental.net_profit", "total_assets": "fundamental.total_assets"}, 1, "financial"),
    _spec("roa_parent_ttm", lambda adjusted_net_profit, total_assets: safe_div(adjusted_net_profit, total_assets), {"adjusted_net_profit": "fundamental.adjusted_net_profit", "total_assets": "fundamental.total_assets"}, 1, "financial"),
    _spec("roa_ebit_ttm", lambda operating_profit, interest_expense, total_assets: safe_div(operating_profit + interest_expense, total_assets), {"operating_profit": "fundamental.operating_profit", "interest_expense": "fundamental.interest_expense", "total_assets": "fundamental.total_assets"}, 1, "financial"),
    _spec("roe_ttm", lambda net_profit, market_cap, pb_ratio: safe_div(net_profit, _book_equity(market_cap, pb_ratio)), {"net_profit": "fundamental.net_profit", "market_cap": "valuation.market_cap", "pb_ratio": "valuation.pb_ratio"}, 1, "financial"),
    _spec("roe_pct", lambda net_profit, market_cap, pb_ratio: 100.0 * safe_div(net_profit, _book_equity(market_cap, pb_ratio)), {"net_profit": "fundamental.net_profit", "market_cap": "valuation.market_cap", "pb_ratio": "valuation.pb_ratio"}, 1, "financial"),
    _spec("roe_q", lambda net_profit, market_cap, pb_ratio: safe_div(net_profit, _book_equity(market_cap, pb_ratio)) / 4.0, {"net_profit": "fundamental.net_profit", "market_cap": "valuation.market_cap", "pb_ratio": "valuation.pb_ratio"}, 1, "financial"),
    _spec("inc_return", lambda adjusted_net_profit, market_cap, pb_ratio: safe_div(adjusted_net_profit, _book_equity(market_cap, pb_ratio)), {"adjusted_net_profit": "fundamental.adjusted_net_profit", "market_cap": "valuation.market_cap", "pb_ratio": "valuation.pb_ratio"}, 1, "financial"),
    _spec("roic_ttm", lambda operating_profit, income_tax_expense, total_assets: safe_div(operating_profit - income_tax_expense, total_assets), {"operating_profit": "fundamental.operating_profit", "income_tax_expense": "fundamental.income_tax_expense", "total_assets": "fundamental.total_assets"}, 1, "financial"),
    _spec("roic_operating_ttm", lambda operating_profit, total_assets: safe_div(operating_profit, total_assets), {"operating_profit": "fundamental.operating_profit", "total_assets": "fundamental.total_assets"}, 1, "financial"),
    _spec("asset_turnover_ttm", lambda revenue, total_assets: safe_div(revenue, total_assets), {"revenue": "fundamental.revenue", "total_assets": "fundamental.total_assets"}, 1, "financial"),
    _spec("inventory_turnover_rate_q", lambda operating_cost, inventory: safe_div(operating_cost, inventory.where(inventory > 0)) / 4.0, {"operating_cost": "fundamental.operating_cost", "inventory": "fundamental.inventory"}, 1, "financial"),
)


# ---------------------------------------------------------------------------
# 4. Guosheng Research Factors (29)
# ---------------------------------------------------------------------------
def _gs_close_max_div_min_1m(close: pd.DataFrame) -> pd.DataFrame:
    arr = close.to_numpy(dtype=float, copy=False)
    t_len, n_cols = arr.shape
    out = np.full((t_len, n_cols), np.nan, dtype=float)
    w = 20
    if t_len >= w:
        n_win = t_len - w + 1
        step = max(1, int(32_000_000 // max(1, n_cols * w * 8)))
        with np.errstate(all="ignore"):
            for s0 in range(0, n_win, step):
                s1 = min(n_win, s0 + step)
                win = np.lib.stride_tricks.sliding_window_view(arr[s0 : s1 + w - 1], w, axis=0)
                mx = np.nanmax(win, axis=2)
                mn = np.nanmin(win, axis=2)
                out[w - 1 + s0 : w - 1 + s1] = np.where(mn > 0, mx / mn, np.nan)
    return pd.DataFrame(out, index=close.index, columns=close.columns)


_GUOSHENG_BATCH2 = (
    _spec("ep", lambda pe_ratio: safe_div(1.0, pe_ratio), {"pe_ratio": "valuation.pe_ratio"}, 1, "guosheng"),
    _spec("bp", lambda pb_ratio: safe_div(1.0, pb_ratio.where(pb_ratio > 0)), {"pb_ratio": "valuation.pb_ratio"}, 1, "guosheng"),
    _spec("sp", lambda ps_ratio: safe_div(1.0, ps_ratio.where(ps_ratio > 0)), {"ps_ratio": "valuation.ps_ratio"}, 1, "guosheng"),
    _spec("cfp", lambda pcf_ratio: safe_div(1.0, pcf_ratio), {"pcf_ratio": "valuation.pcf_ratio"}, 1, "guosheng"),
    _spec("ocfp", lambda operating_cash_flow, market_cap: safe_div(operating_cash_flow, market_cap), {"operating_cash_flow": "fundamental.operating_cash_flow", "market_cap": "valuation.market_cap"}, 1, "guosheng"),
    _spec("roe", lambda net_profit, market_cap, pb_ratio: safe_div(net_profit, _book_equity(market_cap, pb_ratio)), {"net_profit": "fundamental.net_profit", "market_cap": "valuation.market_cap", "pb_ratio": "valuation.pb_ratio"}, 1, "guosheng"),
    _spec("grossprofit_assets", lambda revenue, operating_cost, total_assets: safe_div(revenue - operating_cost, total_assets), {"revenue": "fundamental.revenue", "operating_cost": "fundamental.operating_cost", "total_assets": "fundamental.total_assets"}, 1, "guosheng"),
    _spec("grossmargin_ratio", lambda revenue, operating_cost: safe_div(revenue - operating_cost, revenue), {"revenue": "fundamental.revenue", "operating_cost": "fundamental.operating_cost"}, 1, "guosheng"),
    _spec("debt_asset_ratio", lambda total_assets, market_cap, pb_ratio: safe_div(_liabilities(total_assets, market_cap, pb_ratio), total_assets), {"total_assets": "fundamental.total_assets", "market_cap": "valuation.market_cap", "pb_ratio": "valuation.pb_ratio"}, 1, "guosheng"),
    _spec("inv_turnover", lambda operating_cost, inventory: safe_div(operating_cost, inventory.where(inventory > 0)), {"operating_cost": "fundamental.operating_cost", "inventory": "fundamental.inventory"}, 1, "guosheng"),
    _spec("fix_ratio", lambda total_assets, inventory, accounts_receivable: safe_div((total_assets - inventory - accounts_receivable).clip(lower=0.0), total_assets), {"total_assets": "fundamental.total_assets", "inventory": "fundamental.inventory", "accounts_receivable": "fundamental.accounts_receivable"}, 1, "guosheng"),
    _spec("adm_exp_ratio", lambda revenue, operating_cost, operating_profit: safe_div((revenue - operating_cost - operating_profit).clip(lower=0.0), revenue), {"revenue": "fundamental.revenue", "operating_cost": "fundamental.operating_cost", "operating_profit": "fundamental.operating_profit"}, 1, "guosheng"),
    _spec("safexp_operrev", lambda revenue, operating_cost, operating_profit, interest_expense: safe_div((revenue - operating_cost - operating_profit + interest_expense).clip(lower=0.0), revenue), {"revenue": "fundamental.revenue", "operating_cost": "fundamental.operating_cost", "operating_profit": "fundamental.operating_profit", "interest_expense": "fundamental.interest_expense"}, 1, "guosheng"),
    _spec("eps_adjust", lambda eps, adjusted_net_profit, net_profit: eps * safe_div(adjusted_net_profit, net_profit), {"eps": "fundamental.eps", "adjusted_net_profit": "fundamental.adjusted_net_profit", "net_profit": "fundamental.net_profit"}, 1, "guosheng"),
    _spec("yoy_or", lambda revenue: _yoy(revenue), {"revenue": "fundamental.revenue"}, 252, "guosheng"),
    _spec("yoy_or_q", lambda revenue: _yoy(revenue, 63), {"revenue": "fundamental.revenue"}, 63, "guosheng"),
    _spec("yoy_op", lambda operating_profit: _yoy(operating_profit), {"operating_profit": "fundamental.operating_profit"}, 252, "guosheng"),
    _spec("yoy_op_q", lambda operating_profit: _yoy(operating_profit, 63), {"operating_profit": "fundamental.operating_profit"}, 63, "guosheng"),
    _spec("yoy_np", lambda net_profit: _yoy(net_profit), {"net_profit": "fundamental.net_profit"}, 252, "guosheng"),
    _spec("yoy_np_q", lambda net_profit: _yoy(net_profit, 63), {"net_profit": "fundamental.net_profit"}, 63, "guosheng"),
    _spec("yoy_orps", lambda revenue, eps, net_profit: _yoy(safe_div(revenue * eps, net_profit)), {"revenue": "fundamental.revenue", "eps": "fundamental.eps", "net_profit": "fundamental.net_profit"}, 252, "guosheng"),
    _spec("yoy_orps_q", lambda revenue, eps, net_profit: _yoy(safe_div(revenue * eps, net_profit), 63), {"revenue": "fundamental.revenue", "eps": "fundamental.eps", "net_profit": "fundamental.net_profit"}, 63, "guosheng"),
    _spec("yoy_ocfps_q", lambda operating_cash_flow, eps, net_profit: _yoy(safe_div(operating_cash_flow * eps, net_profit), 63), {"operating_cash_flow": "fundamental.operating_cash_flow", "eps": "fundamental.eps", "net_profit": "fundamental.net_profit"}, 63, "guosheng"),
    _spec("yoy_tot_equity", lambda market_cap, pb_ratio: _yoy(_book_equity(market_cap, pb_ratio)), {"market_cap": "valuation.market_cap", "pb_ratio": "valuation.pb_ratio"}, 252, "guosheng"),
    _spec("yoy_total_assets", lambda total_assets: _yoy(total_assets), {"total_assets": "fundamental.total_assets"}, 252, "guosheng"),
    _spec("yoy_roe", lambda net_profit, market_cap, pb_ratio: _yoy_diff(safe_div(net_profit, _book_equity(market_cap, pb_ratio))), {"net_profit": "fundamental.net_profit", "market_cap": "valuation.market_cap", "pb_ratio": "valuation.pb_ratio"}, 252, "guosheng"),
    _spec("mom_1y", lambda close: safe_div(close, close.shift(250)) - 1.0, {"close": "daily.close"}, 251, "guosheng"),
    _spec("clo_5d_60d", lambda close: safe_div(panel_mean(close, 5), panel_mean(close, 60)), {"close": "daily.close"}, 60, "guosheng"),
    _spec("close_max_div_min_1m", _gs_close_max_div_min_1m, {"close": "daily.close"}, 20, "guosheng"),
)


# ---------------------------------------------------------------------------
# 5. Quality & Accounting Forensics Factors (52 canonical; 3 aliases preserved:
#    grossprofit -> gross_profitability, asset_turnover -> total_asset_turnover_rate,
#    fina_exp_ratio -> financial_expense_rate)
# ---------------------------------------------------------------------------
def _dsri(accounts_receivable: pd.DataFrame, revenue: pd.DataFrame) -> pd.DataFrame:
    ratio = safe_div(accounts_receivable, revenue)
    return safe_div(ratio, ratio.shift(252))


def _gmi(revenue: pd.DataFrame, operating_cost: pd.DataFrame) -> pd.DataFrame:
    gm = safe_div(revenue - operating_cost, revenue)
    return safe_div(gm.shift(252), gm)


def _sgi(revenue: pd.DataFrame) -> pd.DataFrame:
    return safe_div(revenue, revenue.shift(252))


def _sgai(revenue: pd.DataFrame, operating_cost: pd.DataFrame, operating_profit: pd.DataFrame) -> pd.DataFrame:
    sga = safe_div((revenue - operating_cost - operating_profit).clip(lower=0.0), revenue)
    return safe_div(sga, sga.shift(252))


def _lvgi(total_assets: pd.DataFrame, market_cap: pd.DataFrame, pb_ratio: pd.DataFrame) -> pd.DataFrame:
    lev = safe_div(_liabilities(total_assets, market_cap, pb_ratio), total_assets)
    prev = lev.shift(252)
    return safe_div(lev, prev).where(prev > 1e-12, 1.0).where(prev.notna())


def _tata(net_profit: pd.DataFrame, operating_cash_flow: pd.DataFrame, total_assets: pd.DataFrame) -> pd.DataFrame:
    return safe_div(net_profit - operating_cash_flow, total_assets)


def _m_score(
    accounts_receivable: pd.DataFrame,
    revenue: pd.DataFrame,
    operating_cost: pd.DataFrame,
    operating_profit: pd.DataFrame,
    net_profit: pd.DataFrame,
    operating_cash_flow: pd.DataFrame,
    total_assets: pd.DataFrame,
    market_cap: pd.DataFrame,
    pb_ratio: pd.DataFrame,
) -> pd.DataFrame:
    return (
        -4.84
        + 0.92 * _dsri(accounts_receivable, revenue).fillna(1.0)
        + 0.528 * _gmi(revenue, operating_cost).fillna(1.0)
        + 0.892 * _sgi(revenue).fillna(1.0)
        - 0.172 * _sgai(revenue, operating_cost, operating_profit).fillna(1.0)
        - 0.327 * _lvgi(total_assets, market_cap, pb_ratio).fillna(1.0)
        + 4.679 * _tata(net_profit, operating_cash_flow, total_assets).fillna(0.0)
    )


def _rfscore7(
    net_profit: pd.DataFrame,
    operating_cash_flow: pd.DataFrame,
    total_assets: pd.DataFrame,
    revenue: pd.DataFrame,
    operating_cost: pd.DataFrame,
    market_cap: pd.DataFrame,
    pb_ratio: pd.DataFrame,
) -> pd.DataFrame:
    roa = safe_div(net_profit, total_assets)
    cfo = safe_div(operating_cash_flow, total_assets)
    droa = _yoy_diff(roa)
    accrual = cfo - roa
    dlev = -_yoy_diff(safe_div(_liabilities(total_assets, market_cap, pb_ratio), total_assets))
    dgm = _yoy_diff(safe_div(revenue - operating_cost, revenue))
    dturn = _yoy_diff(safe_div(revenue, total_assets))
    score = (
        (roa > 0).astype(float)
        + (cfo > 0).astype(float)
        + (droa > 0).astype(float)
        + (accrual > 0).astype(float)
        + (dlev > 0).astype(float)
        + (dgm > 0).astype(float)
        + (dturn > 0).astype(float)
    )
    return score.where(roa.notna())


def _qmj(
    revenue: pd.DataFrame,
    operating_cost: pd.DataFrame,
    net_profit: pd.DataFrame,
    operating_cash_flow: pd.DataFrame,
    total_assets: pd.DataFrame,
    market_cap: pd.DataFrame,
    pb_ratio: pd.DataFrame,
) -> pd.DataFrame:
    prof = (
        _cs_zscore(safe_div(revenue - operating_cost, total_assets))
        + _cs_zscore(safe_div(net_profit, _book_equity(market_cap, pb_ratio)))
        + _cs_zscore(safe_div(net_profit, total_assets))
        + _cs_zscore(safe_div(operating_cash_flow, total_assets))
    ) / 4.0
    growth = (
        _cs_zscore(_yoy_diff(safe_div(revenue - operating_cost, total_assets)))
        + _cs_zscore(_yoy_diff(safe_div(net_profit, total_assets)))
    ) / 2.0
    safety = -_cs_zscore(safe_div(_liabilities(total_assets, market_cap, pb_ratio), total_assets))
    return _cs_zscore((prof + growth + safety) / 3.0)


def _altman_z(
    revenue: pd.DataFrame,
    operating_profit: pd.DataFrame,
    interest_expense: pd.DataFrame,
    net_profit: pd.DataFrame,
    total_assets: pd.DataFrame,
    market_cap: pd.DataFrame,
    pb_ratio: pd.DataFrame,
    accounts_receivable: pd.DataFrame,
    inventory: pd.DataFrame,
    accounts_payable: pd.DataFrame,
) -> pd.DataFrame:
    wc = accounts_receivable + inventory - accounts_payable
    liab = _liabilities(total_assets, market_cap, pb_ratio)
    ebit = operating_profit + interest_expense
    return (
        1.2 * safe_div(wc, total_assets)
        + 1.4 * safe_div(net_profit, total_assets)
        + 3.3 * safe_div(ebit, total_assets)
        + 0.6 * safe_div(market_cap, liab.where(liab > 1e-6, total_assets * 0.01))
        + 1.0 * safe_div(revenue, total_assets)
    )


_QUALITY_BATCH2 = (
    _spec("ROA1", lambda net_profit, total_assets: safe_div(net_profit, total_assets), {"net_profit": "fundamental.net_profit", "total_assets": "fundamental.total_assets"}, 1, "quality"),
    _spec("ROA2", lambda operating_profit, total_assets: safe_div(operating_profit, total_assets), {"operating_profit": "fundamental.operating_profit", "total_assets": "fundamental.total_assets"}, 1, "quality"),
    _spec("ROAEBITTTM", lambda operating_profit, interest_expense, total_assets: safe_div(operating_profit + interest_expense, total_assets), {"operating_profit": "fundamental.operating_profit", "interest_expense": "fundamental.interest_expense", "total_assets": "fundamental.total_assets"}, 1, "quality"),
    _spec("roa_ttm_eop", lambda net_profit, total_assets: safe_div(net_profit, total_assets), {"net_profit": "fundamental.net_profit", "total_assets": "fundamental.total_assets"}, 1, "quality"),
    _spec("roe_ttm_ni", lambda net_profit, market_cap, pb_ratio: safe_div(net_profit, _book_equity(market_cap, pb_ratio)), {"net_profit": "fundamental.net_profit", "market_cap": "valuation.market_cap", "pb_ratio": "valuation.pb_ratio"}, 1, "quality"),
    _spec("gross_profitability", lambda revenue, operating_cost, total_assets: safe_div(revenue - operating_cost, total_assets), {"revenue": "fundamental.revenue", "operating_cost": "fundamental.operating_cost", "total_assets": "fundamental.total_assets"}, 1, "quality"),
    _spec("gross_income_ratio_ttm", lambda revenue, operating_cost: safe_div(revenue - operating_cost, revenue), {"revenue": "fundamental.revenue", "operating_cost": "fundamental.operating_cost"}, 1, "quality"),
    _spec("net_profit_ratio", lambda net_profit, revenue: safe_div(net_profit, revenue), {"net_profit": "fundamental.net_profit", "revenue": "fundamental.revenue"}, 1, "quality"),
    _spec("profit_margin_ttm", lambda net_profit, revenue: safe_div(net_profit, revenue), {"net_profit": "fundamental.net_profit", "revenue": "fundamental.revenue"}, 1, "quality"),
    _spec("operating_profit_ratio", lambda operating_profit, revenue: safe_div(operating_profit, revenue), {"operating_profit": "fundamental.operating_profit", "revenue": "fundamental.revenue"}, 1, "quality"),
    _spec("adjusted_profit_to_total_profit", lambda adjusted_net_profit, net_profit: safe_div(adjusted_net_profit, net_profit), {"adjusted_net_profit": "fundamental.adjusted_net_profit", "net_profit": "fundamental.net_profit"}, 1, "quality"),
    _spec("net_operate_cash_flow_to_asset", lambda operating_cash_flow, total_assets: safe_div(operating_cash_flow, total_assets), {"operating_cash_flow": "fundamental.operating_cash_flow", "total_assets": "fundamental.total_assets"}, 1, "quality"),
    _spec("cash_rate_of_sales", lambda operating_cash_flow, revenue: safe_div(operating_cash_flow, revenue), {"operating_cash_flow": "fundamental.operating_cash_flow", "revenue": "fundamental.revenue"}, 1, "quality"),
    _spec("TATA", _tata, {"net_profit": "fundamental.net_profit", "operating_cash_flow": "fundamental.operating_cash_flow", "total_assets": "fundamental.total_assets"}, 1, "quality", aliases=("total_accruals_to_ta",)),
    _spec("ACCRUAL", _tata, {"net_profit": "fundamental.net_profit", "operating_cash_flow": "fundamental.operating_cash_flow", "total_assets": "fundamental.total_assets"}, 1, "quality"),
    _spec("ACCA", lambda operating_cash_flow, net_profit, total_assets: safe_div(operating_cash_flow - net_profit, total_assets), {"operating_cash_flow": "fundamental.operating_cash_flow", "net_profit": "fundamental.net_profit", "total_assets": "fundamental.total_assets"}, 1, "quality"),
    _spec("DSRI", _dsri, {"accounts_receivable": "fundamental.accounts_receivable", "revenue": "fundamental.revenue"}, 252, "quality"),
    _spec("GMI", _gmi, {"revenue": "fundamental.revenue", "operating_cost": "fundamental.operating_cost"}, 252, "quality"),
    _spec("SGI", _sgi, {"revenue": "fundamental.revenue"}, 252, "quality"),
    _spec("SGAI", _sgai, {"revenue": "fundamental.revenue", "operating_cost": "fundamental.operating_cost", "operating_profit": "fundamental.operating_profit"}, 252, "quality"),
    _spec("LVGI", _lvgi, {"total_assets": "fundamental.total_assets", "market_cap": "valuation.market_cap", "pb_ratio": "valuation.pb_ratio"}, 252, "quality"),
    _spec(
        "M_SCORE",
        _m_score,
        {
            "accounts_receivable": "fundamental.accounts_receivable",
            "revenue": "fundamental.revenue",
            "operating_cost": "fundamental.operating_cost",
            "operating_profit": "fundamental.operating_profit",
            "net_profit": "fundamental.net_profit",
            "operating_cash_flow": "fundamental.operating_cash_flow",
            "total_assets": "fundamental.total_assets",
            "market_cap": "valuation.market_cap",
            "pb_ratio": "valuation.pb_ratio",
        },
        252,
        "quality",
    ),
    _spec(
        "altman_z",
        _altman_z,
        {
            "revenue": "fundamental.revenue",
            "operating_profit": "fundamental.operating_profit",
            "interest_expense": "fundamental.interest_expense",
            "net_profit": "fundamental.net_profit",
            "total_assets": "fundamental.total_assets",
            "market_cap": "valuation.market_cap",
            "pb_ratio": "valuation.pb_ratio",
            "accounts_receivable": "fundamental.accounts_receivable",
            "inventory": "fundamental.inventory",
            "accounts_payable": "fundamental.accounts_payable",
        },
        1,
        "quality",
    ),
    _spec(
        "rfscore7",
        _rfscore7,
        {
            "net_profit": "fundamental.net_profit",
            "operating_cash_flow": "fundamental.operating_cash_flow",
            "total_assets": "fundamental.total_assets",
            "revenue": "fundamental.revenue",
            "operating_cost": "fundamental.operating_cost",
            "market_cap": "valuation.market_cap",
            "pb_ratio": "valuation.pb_ratio",
        },
        252,
        "quality",
    ),
    _spec(
        "qmj_quality_minus_junk",
        _qmj,
        {
            "revenue": "fundamental.revenue",
            "operating_cost": "fundamental.operating_cost",
            "net_profit": "fundamental.net_profit",
            "operating_cash_flow": "fundamental.operating_cash_flow",
            "total_assets": "fundamental.total_assets",
            "market_cap": "valuation.market_cap",
            "pb_ratio": "valuation.pb_ratio",
        },
        252,
        "quality",
    ),
    _spec("DELTA_ROA1", lambda net_profit, total_assets: _yoy_diff(safe_div(net_profit, total_assets)), {"net_profit": "fundamental.net_profit", "total_assets": "fundamental.total_assets"}, 252, "quality"),
    _spec("DELTA_ROA2", lambda operating_profit, total_assets: _yoy_diff(safe_div(operating_profit, total_assets)), {"operating_profit": "fundamental.operating_profit", "total_assets": "fundamental.total_assets"}, 252, "quality"),
    _spec("DELTA_ROE", lambda net_profit, market_cap, pb_ratio: _yoy_diff(safe_div(net_profit, _book_equity(market_cap, pb_ratio))), {"net_profit": "fundamental.net_profit", "market_cap": "valuation.market_cap", "pb_ratio": "valuation.pb_ratio"}, 252, "quality"),
    _spec("DELTA_MARGIN", lambda revenue, operating_cost: _yoy_diff(safe_div(revenue - operating_cost, revenue)), {"revenue": "fundamental.revenue", "operating_cost": "fundamental.operating_cost"}, 252, "quality"),
    _spec("DELTA_TURN", lambda revenue, total_assets: _yoy_diff(safe_div(revenue, total_assets)), {"revenue": "fundamental.revenue", "total_assets": "fundamental.total_assets"}, 252, "quality"),
    _spec("DELTA_LEVER", lambda total_assets, market_cap, pb_ratio: _yoy_diff(safe_div(_liabilities(total_assets, market_cap, pb_ratio), total_assets)), {"total_assets": "fundamental.total_assets", "market_cap": "valuation.market_cap", "pb_ratio": "valuation.pb_ratio"}, 252, "quality"),
    _spec("total_asset_turnover_rate", lambda revenue, total_assets: safe_div(revenue, total_assets), {"revenue": "fundamental.revenue", "total_assets": "fundamental.total_assets"}, 1, "quality"),
    _spec("equity_turnover_rate", lambda revenue, market_cap, pb_ratio: safe_div(revenue, _book_equity(market_cap, pb_ratio)), {"revenue": "fundamental.revenue", "market_cap": "valuation.market_cap", "pb_ratio": "valuation.pb_ratio"}, 1, "quality"),
    _spec("fixed_assets_turnover_rate", lambda revenue, total_assets, inventory, accounts_receivable: safe_div(revenue, (total_assets - inventory - accounts_receivable).clip(lower=1e-6)), {"revenue": "fundamental.revenue", "total_assets": "fundamental.total_assets", "inventory": "fundamental.inventory", "accounts_receivable": "fundamental.accounts_receivable"}, 1, "quality"),
    _spec("fixed_asset_ratio", lambda total_assets, inventory, accounts_receivable: safe_div((total_assets - inventory - accounts_receivable).clip(lower=0.0), total_assets), {"total_assets": "fundamental.total_assets", "inventory": "fundamental.inventory", "accounts_receivable": "fundamental.accounts_receivable"}, 1, "quality"),
    _spec("equity_to_fixed_asset_ratio", lambda total_assets, inventory, accounts_receivable, market_cap, pb_ratio: safe_div(_book_equity(market_cap, pb_ratio), (total_assets - inventory - accounts_receivable).clip(lower=1e-6)), {"total_assets": "fundamental.total_assets", "inventory": "fundamental.inventory", "accounts_receivable": "fundamental.accounts_receivable", "market_cap": "valuation.market_cap", "pb_ratio": "valuation.pb_ratio"}, 1, "quality"),
    _spec("inventory_turnover_rate", lambda operating_cost, inventory: safe_div(operating_cost, inventory.where(inventory > 0)), {"operating_cost": "fundamental.operating_cost", "inventory": "fundamental.inventory"}, 1, "quality"),
    _spec("inventory_turnover_days", lambda operating_cost, inventory: safe_div(365.0 * inventory, operating_cost.where(operating_cost > 0)), {"operating_cost": "fundamental.operating_cost", "inventory": "fundamental.inventory"}, 1, "quality"),
    _spec("account_receivable_turnover_days", lambda accounts_receivable, revenue: safe_div(365.0 * accounts_receivable, revenue.where(revenue > 0)), {"accounts_receivable": "fundamental.accounts_receivable", "revenue": "fundamental.revenue"}, 1, "quality"),
    _spec("accounts_payable_turnover_rate", lambda operating_cost, accounts_payable: safe_div(operating_cost, accounts_payable.where(accounts_payable > 0)), {"operating_cost": "fundamental.operating_cost", "accounts_payable": "fundamental.accounts_payable"}, 1, "quality"),
    _spec("quality_accounts_payable_turnover_days", lambda accounts_payable, operating_cost: safe_div(365.0 * accounts_payable, operating_cost.where(operating_cost > 0)), {"accounts_payable": "fundamental.accounts_payable", "operating_cost": "fundamental.operating_cost"}, 1, "quality"),
    _spec("OperatingCycle", lambda accounts_receivable, revenue, inventory, operating_cost: safe_div(365.0 * accounts_receivable, revenue.where(revenue > 0)) + safe_div(365.0 * inventory, operating_cost.where(operating_cost > 0)), {"accounts_receivable": "fundamental.accounts_receivable", "revenue": "fundamental.revenue", "inventory": "fundamental.inventory", "operating_cost": "fundamental.operating_cost"}, 1, "quality"),
    _spec("debt_to_asset_ratio", lambda total_assets, market_cap, pb_ratio: safe_div(_liabilities(total_assets, market_cap, pb_ratio), total_assets), {"total_assets": "fundamental.total_assets", "market_cap": "valuation.market_cap", "pb_ratio": "valuation.pb_ratio"}, 1, "quality"),
    _spec("debt_to_equity_ratio", lambda total_assets, market_cap, pb_ratio: safe_div(_liabilities(total_assets, market_cap, pb_ratio), _book_equity(market_cap, pb_ratio)), {"total_assets": "fundamental.total_assets", "market_cap": "valuation.market_cap", "pb_ratio": "valuation.pb_ratio"}, 1, "quality"),
    _spec("debt_to_tangible_equity_ratio", lambda total_assets, market_cap, pb_ratio: safe_div(_liabilities(total_assets, market_cap, pb_ratio), _book_equity(market_cap, pb_ratio)), {"total_assets": "fundamental.total_assets", "market_cap": "valuation.market_cap", "pb_ratio": "valuation.pb_ratio"}, 1, "quality"),
    _spec("equity_ratio", lambda total_assets, market_cap, pb_ratio: safe_div(_book_equity(market_cap, pb_ratio), total_assets), {"total_assets": "fundamental.total_assets", "market_cap": "valuation.market_cap", "pb_ratio": "valuation.pb_ratio"}, 1, "quality"),
    _spec("leverage_quality", lambda total_assets, market_cap, pb_ratio: -safe_div(_liabilities(total_assets, market_cap, pb_ratio), total_assets), {"total_assets": "fundamental.total_assets", "market_cap": "valuation.market_cap", "pb_ratio": "valuation.pb_ratio"}, 1, "quality"),
    _spec("financial_liability_ratio", lambda total_assets, accounts_payable, market_cap, pb_ratio: safe_div((_liabilities(total_assets, market_cap, pb_ratio) - accounts_payable).clip(lower=0.0), total_assets), {"total_assets": "fundamental.total_assets", "accounts_payable": "fundamental.accounts_payable", "market_cap": "valuation.market_cap", "pb_ratio": "valuation.pb_ratio"}, 1, "quality"),
    _spec("financial_expense_rate", lambda interest_expense, revenue: safe_div(interest_expense, revenue), {"interest_expense": "fundamental.interest_expense", "revenue": "fundamental.revenue"}, 1, "quality"),
    _spec("admin_expense_rate", lambda revenue, operating_cost, operating_profit: safe_div((revenue - operating_cost - operating_profit).clip(lower=0.0), revenue), {"revenue": "fundamental.revenue", "operating_cost": "fundamental.operating_cost", "operating_profit": "fundamental.operating_profit"}, 1, "quality"),
    _spec("PBRATIO", lambda pb_ratio: pb_ratio.astype(float), {"pb_ratio": "valuation.pb_ratio"}, 1, "quality"),
    _spec("degm_ttm", lambda revenue, operating_cost, operating_profit: safe_div((revenue - operating_cost) - operating_profit, revenue), {"revenue": "fundamental.revenue", "operating_cost": "fundamental.operating_cost", "operating_profit": "fundamental.operating_profit"}, 1, "quality"),
)


_PIT_FUNDAMENTAL_BATCH2_FACTORS = (
    _BARRA_BATCH2
    + _DEFENSE_DIVIDEND_BATCH2
    + _DEFENSE_VALUE_BATCH2
    + _MISC_VAL_GROWTH_BATCH2
    + _FINANCIAL_BATCH2
    + _GUOSHENG_BATCH2
    + _QUALITY_BATCH2
)

__all__ = ["_PIT_FUNDAMENTAL_BATCH2_FACTORS"]
