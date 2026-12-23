"""Batch 3 pure causal 2D NumPy panel specs for News, AI-Gen, LLM & Event factors.

Covers all 156 specs from bucket ``4_news_ai_llm_events`` across:
- ``news_v2_factors.py`` (42)
- ``ai_gen_factors.py`` (28)
- ``news_alpha_factors.py`` (28)
- ``news_structure_factors.py`` (17)
- ``news_event_factors.py`` (16)
- ``news_factors.py`` (13)
- ``sector_news_factors.py`` (5)
- ``llm_factors.py`` (5)
- ``news_sentiment_factor.py`` (2)

All functions are strictly PIT-causal, I/O-free, and import only from
``factor_compute.model``, ``numpy``, ``pandas``, and the Python stdlib.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from ..model import FactorSpec, Panel

# ---------------------------------------------------------------------------
# Pure causal 2D NumPy panel primitives (zero pandas .rolling / .ewm)
# ---------------------------------------------------------------------------


def _arr(frame: pd.DataFrame) -> np.ndarray:
    return np.asarray(frame.to_numpy(dtype=np.float64, copy=False), dtype=np.float64)


def _wrap(arr: np.ndarray, ref: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        np.asarray(arr, dtype=np.float64), index=ref.index, columns=ref.columns
    )


def _shift_2d(arr: np.ndarray, periods: int) -> np.ndarray:
    n_rows, n_cols = arr.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if periods <= 0:
        return arr.copy()
    if periods < n_rows:
        out[periods:] = arr[:-periods]
    return out


def _rolling_sum_2d(arr: np.ndarray, window: int, min_periods: int = 1) -> np.ndarray:
    n_rows, n_cols = arr.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows == 0 or window <= 0:
        return out
    min_p = max(1, min_periods)
    prefix_end = min(n_rows, window - 1)
    for t in range(prefix_end):
        seg = arr[: t + 1]
        valid = np.isfinite(seg)
        cnt = valid.sum(axis=0)
        s = np.where(valid, seg, 0.0).sum(axis=0)
        out[t] = np.where(cnt >= min_p, s, np.nan)
    if n_rows >= window:
        n_win = n_rows - window + 1
        step = max(1, int(32_000_000 // max(1, n_cols * window * 8)))
        for s0 in range(0, n_win, step):
            s1 = min(n_win, s0 + step)
            win = sliding_window_view(arr[s0 : s1 + window - 1], window, axis=0)
            valid = np.isfinite(win)
            cnt = valid.sum(axis=2)
            s = np.where(valid, win, 0.0).sum(axis=2)
            out[window - 1 + s0 : window - 1 + s1] = np.where(cnt >= min_p, s, np.nan)
    return out


def _rolling_mean_2d(arr: np.ndarray, window: int, min_periods: int = 1) -> np.ndarray:
    n_rows, n_cols = arr.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows == 0 or window <= 0:
        return out
    min_p = max(1, min_periods)
    prefix_end = min(n_rows, window - 1)
    for t in range(prefix_end):
        seg = arr[: t + 1]
        valid = np.isfinite(seg)
        cnt = valid.sum(axis=0)
        s = np.where(valid, seg, 0.0).sum(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            out[t] = np.where(cnt >= min_p, s / cnt, np.nan)
    if n_rows >= window:
        n_win = n_rows - window + 1
        step = max(1, int(32_000_000 // max(1, n_cols * window * 8)))
        with np.errstate(divide="ignore", invalid="ignore"):
            for s0 in range(0, n_win, step):
                s1 = min(n_win, s0 + step)
                win = sliding_window_view(arr[s0 : s1 + window - 1], window, axis=0)
                valid = np.isfinite(win)
                cnt = valid.sum(axis=2)
                s = np.where(valid, win, 0.0).sum(axis=2)
                out[window - 1 + s0 : window - 1 + s1] = np.where(cnt >= min_p, s / cnt, np.nan)
    return out


def _rolling_std_2d(arr: np.ndarray, window: int, min_periods: int = 2) -> np.ndarray:
    n_rows, n_cols = arr.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows == 0 or window <= 1:
        return out
    min_p = max(2, min_periods)
    prefix_end = min(n_rows, window - 1)
    for t in range(prefix_end):
        seg = arr[: t + 1]
        valid = np.isfinite(seg)
        cnt = valid.sum(axis=0)
        s = np.where(valid, seg, 0.0).sum(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            mean = np.where(cnt > 0, s / cnt, np.nan)
            diff = np.where(valid, seg - mean[None, :], 0.0)
            var = np.where(cnt >= min_p, (diff * diff).sum(axis=0) / (cnt - 1.0), np.nan)
            out[t] = np.sqrt(np.maximum(var, 0.0))
    if n_rows >= window:
        n_win = n_rows - window + 1
        step = max(1, int(32_000_000 // max(1, n_cols * window * 8)))
        with np.errstate(divide="ignore", invalid="ignore"):
            for s0 in range(0, n_win, step):
                s1 = min(n_win, s0 + step)
                win = sliding_window_view(arr[s0 : s1 + window - 1], window, axis=0)
                valid = np.isfinite(win)
                cnt = valid.sum(axis=2)
                s = np.where(valid, win, 0.0).sum(axis=2)
                mean = np.where(cnt > 0, s / cnt, np.nan)
                diff = np.where(valid, win - mean[:, :, None], 0.0)
                var = np.where(cnt >= min_p, (diff * diff).sum(axis=2) / (cnt - 1.0), np.nan)
                out[window - 1 + s0 : window - 1 + s1] = np.sqrt(np.maximum(var, 0.0))
    return out


def _rolling_zscore_2d(
    arr: np.ndarray, window: int, min_periods: int = 5, eps: float = 0.0
) -> np.ndarray:
    m = _rolling_mean_2d(arr, window, min_periods)
    s = _rolling_std_2d(arr, window, min_periods)
    with np.errstate(divide="ignore", invalid="ignore"):
        if eps > 0.0:
            z = np.where(s > 1e-8, (arr - m) / (s + eps), 0.0)
        else:
            z = np.where(s > 1e-12, (arr - m) / s, 0.0)
    return np.where(np.isfinite(z), z, 0.0)


def _cs_nanpercentile_2d(arr: np.ndarray, q: float) -> np.ndarray:
    n_rows = arr.shape[0]
    out = np.full((n_rows, 1), np.nan, dtype=np.float64)
    for t in range(n_rows):
        row = arr[t]
        finite = row[np.isfinite(row)]
        if finite.size > 0:
            out[t, 0] = float(np.percentile(finite, q))
    return out


def _safe_log1p(arr: np.ndarray) -> np.ndarray:
    return np.log1p(np.maximum(arr, 0.0))


def _ret_nd(close: np.ndarray, periods: int, fill_when_invalid: float = 0.0) -> np.ndarray:
    prev = _shift_2d(close, periods)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(prev > 0.0, close / prev - 1.0, fill_when_invalid)


def _burst_20d(vol: np.ndarray, eps: float = 0.0, default: float = 0.0) -> np.ndarray:
    v20 = _rolling_mean_2d(vol, 20, 5)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(v20 > 0.0, vol / (v20 + eps), default)


# ---------------------------------------------------------------------------
# Strictly causal row-by-row industry (sw_l1) aggregation
# ---------------------------------------------------------------------------


def _industry_group_mean(values: np.ndarray, industry: pd.DataFrame) -> np.ndarray:
    ind_arr = industry.to_numpy(copy=False)
    n_rows, n_cols = values.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    for t in range(n_rows):
        row_ind = ind_arr[t]
        row_val = values[t]
        groups: dict[object, list[int]] = {}
        for j in range(n_cols):
            g = row_ind[j]
            if pd.isna(g):
                continue
            groups.setdefault(g, []).append(j)
        for idxs in groups.values():
            sub = row_val[idxs]
            finite = sub[np.isfinite(sub)]
            if finite.size > 0:
                m = float(finite.mean())
                for j in idxs:
                    out[t, j] = m
    return out


def _industry_coverage(volume: np.ndarray, industry: pd.DataFrame) -> np.ndarray:
    ind_arr = industry.to_numpy(copy=False)
    n_rows, n_cols = volume.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    for t in range(n_rows):
        row_ind = ind_arr[t]
        row_vol = volume[t]
        groups: dict[object, list[int]] = {}
        for j in range(n_cols):
            g = row_ind[j]
            if pd.isna(g):
                continue
            groups.setdefault(g, []).append(j)
        for idxs in groups.values():
            sub = row_vol[idxs]
            valid = np.isfinite(sub)
            denom = int(valid.sum())
            if denom > 0:
                covered = int((valid & (sub > 0.0)).sum())
                cov = covered / float(denom)
                for j in idxs:
                    out[t, j] = cov
    return out


def _industry_breadth(
    sentiment_mean: np.ndarray, volume: np.ndarray, industry: pd.DataFrame
) -> np.ndarray:
    ind_arr = industry.to_numpy(copy=False)
    n_rows, n_cols = sentiment_mean.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    for t in range(n_rows):
        row_ind = ind_arr[t]
        row_sm = sentiment_mean[t]
        row_vol = volume[t]
        groups: dict[object, list[int]] = {}
        for j in range(n_cols):
            g = row_ind[j]
            if pd.isna(g):
                continue
            groups.setdefault(g, []).append(j)
        for idxs in groups.values():
            sm_sub = row_sm[idxs]
            vol_sub = row_vol[idxs]
            has_news = np.isfinite(sm_sub) & np.isfinite(vol_sub) & (vol_sub > 0.0)
            denom = int(has_news.sum())
            if denom > 0:
                pos = int((has_news & (sm_sub > 0.0)).sum())
                val = pos / float(denom)
            else:
                finite_sm = sm_sub[np.isfinite(sm_sub)]
                val = float((finite_sm > 0.0).mean()) if finite_sm.size > 0 else np.nan
            for j in idxs:
                out[t, j] = val
    return out


def _industry_rank_desc(
    sentiment_zscore: np.ndarray, industry: pd.DataFrame
) -> np.ndarray:
    ind_arr = industry.to_numpy(copy=False)
    n_rows, n_cols = sentiment_zscore.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    for t in range(n_rows):
        row_ind = ind_arr[t]
        row_z = sentiment_zscore[t]
        groups: dict[object, list[int]] = {}
        for j in range(n_cols):
            g = row_ind[j]
            if pd.isna(g):
                continue
            groups.setdefault(g, []).append(j)
        g_scores: dict[object, float] = {}
        for g, idxs in groups.items():
            sub = row_z[idxs]
            finite = sub[np.isfinite(sub)]
            if finite.size > 0:
                g_scores[g] = float(finite.mean())
        if not g_scores:
            continue
        sorted_vals = sorted(g_scores.values(), reverse=True)
        val_to_rank: dict[float, float] = {}
        for rank_idx, v in enumerate(sorted_vals, start=1):
            if v not in val_to_rank:
                val_to_rank[v] = float(rank_idx)
        for g, score in g_scores.items():
            rk = val_to_rank[score]
            for j in groups[g]:
                out[t, j] = rk
    return out


# ---------------------------------------------------------------------------
# Spec helper
# ---------------------------------------------------------------------------


def _spec(
    name: str,
    fn: Callable[..., Panel],
    inputs: Mapping[str, str],
    lookback: int = 0,
    category: str = "sentiment",
    aliases: tuple[str, ...] = (),
    description: str = "",
) -> FactorSpec:
    return FactorSpec(
        name=name,
        compute=fn,
        inputs=inputs,
        lookback=lookback,
        category=category,
        aliases=aliases,
        description=description,
    )


def _passthrough(value: pd.DataFrame) -> pd.DataFrame:
    return _wrap(_arr(value).copy(), value)


# ===========================================================================
# 1. news_sentiment_factor.py (2)
# ===========================================================================


def _news_sentiment_score(sentiment_mean: pd.DataFrame) -> pd.DataFrame:
    arr = _arr(sentiment_mean)
    z = _rolling_zscore_2d(arr, window=20, min_periods=5, eps=0.0)
    return _wrap(z, sentiment_mean)


_NEWS_SENTIMENT_SPECS = (
    _spec(
        "news_sentiment_raw",
        _passthrough,
        {"value": "news.sentiment_mean"},
        lookback=0,
        category="sentiment",
        aliases=("NEWS_SENTIMENT_RAW",),
        description="Raw daily mean news sentiment score.",
    ),
    _spec(
        "news_sentiment_score",
        _news_sentiment_score,
        {"sentiment_mean": "news.sentiment_mean"},
        lookback=20,
        category="sentiment",
        aliases=("NEWS_SENTIMENT",),
        description="20-day rolling z-score of daily news sentiment.",
    ),
)


# ===========================================================================
# 2. llm_factors.py (5)
# ===========================================================================


def _llm_news_sentiment_v2(news_sentiment: pd.DataFrame) -> pd.DataFrame:
    arr = _arr(news_sentiment)
    z = _rolling_zscore_2d(arr, window=20, min_periods=5, eps=0.0)
    return _wrap(z, news_sentiment)


_LLM_SPECS = (
    _spec(
        "llm_announcement_impact",
        _passthrough,
        {"value": "llm.announcement_impact"},
        lookback=0,
        category="sentiment",
        aliases=("LLM_ANN_IMPACT",),
        description="LLM-scored announcement price impact (-1 to 1).",
    ),
    _spec(
        "llm_forecast_impact",
        _passthrough,
        {"value": "llm.forecast_impact"},
        lookback=0,
        category="sentiment",
        aliases=("LLM_FCAST_IMP",),
        description="LLM-scored performance forecast surprise impact (-1 to 1).",
    ),
    _spec(
        "llm_news_sentiment_v2",
        _llm_news_sentiment_v2,
        {"news_sentiment": "llm.news_sentiment"},
        lookback=20,
        category="sentiment",
        aliases=("LLM_NEWS_SENT",),
        description="20-day rolling z-score of LLM semantic news sentiment.",
    ),
    _spec(
        "llm_qa_evasion",
        _passthrough,
        {"value": "llm.qa_evasion"},
        lookback=0,
        category="behavioral",
        aliases=("LLM_QA_EVADE",),
        description="LLM-scored management evasion rate in interactive Q&A (0 to 1).",
    ),
    _spec(
        "llm_qa_sentiment",
        _passthrough,
        {"value": "llm.qa_sentiment"},
        lookback=0,
        category="sentiment",
        aliases=("LLM_QA_SENT",),
        description="LLM-scored management sentiment in interactive Q&A (-1 to 1).",
    ),
)


# ===========================================================================
# 3. sector_news_factors.py (5)
# ===========================================================================


def _industry_news_coverage(
    volume: pd.DataFrame, industry: pd.DataFrame
) -> pd.DataFrame:
    return _wrap(_industry_coverage(_arr(volume), industry), volume)


def _industry_news_breadth(
    sentiment_mean: pd.DataFrame, volume: pd.DataFrame, industry: pd.DataFrame
) -> pd.DataFrame:
    return _wrap(
        _industry_breadth(_arr(sentiment_mean), _arr(volume), industry), sentiment_mean
    )


def _industry_news_momentum(
    sentiment_mean: pd.DataFrame, industry: pd.DataFrame
) -> pd.DataFrame:
    ind_sm = _industry_group_mean(_arr(sentiment_mean), industry)
    m5 = _rolling_mean_2d(ind_sm, 5, 2)
    m20 = _rolling_mean_2d(ind_sm, 20, 5)
    return _wrap(m5 - m20, sentiment_mean)


def _industry_composite_score(
    sentiment_mean: pd.DataFrame,
    sentiment_zscore: pd.DataFrame,
    volume: pd.DataFrame,
    industry: pd.DataFrame,
) -> pd.DataFrame:
    sm = _arr(sentiment_mean)
    zs = _arr(sentiment_zscore)
    vol = _arr(volume)
    ind_sm = np.nan_to_num(_industry_group_mean(sm, industry), nan=0.0)
    ind_zs = np.nan_to_num(_industry_group_mean(zs, industry), nan=0.0)
    ind_cov = np.nan_to_num(_industry_coverage(vol, industry), nan=0.0)
    ind_brd = np.nan_to_num(_industry_breadth(sm, vol, industry), nan=0.0)
    comp = ind_zs * 0.40 + ind_cov * 0.25 + ind_brd * 0.25 + ind_sm * 0.10
    return _wrap(comp, sentiment_mean)


def _industry_rank(
    sentiment_zscore: pd.DataFrame, industry: pd.DataFrame
) -> pd.DataFrame:
    return _wrap(_industry_rank_desc(_arr(sentiment_zscore), industry), sentiment_zscore)


_SECTOR_NEWS_SPECS = (
    _spec(
        "industry_composite_score",
        _industry_composite_score,
        {
            "sentiment_mean": "news.sentiment_mean",
            "sentiment_zscore": "news.sentiment_zscore",
            "volume": "news.volume",
            "industry": "industry.sw_l1",
        },
        lookback=0,
        category="sentiment",
        aliases=("IND_COMPOSITE",),
        description="SW-L1 industry composite news score (zscore 40% + coverage 25% + breadth 25% + mean 10%).",
    ),
    _spec(
        "industry_news_breadth",
        _industry_news_breadth,
        {
            "sentiment_mean": "news.sentiment_mean",
            "volume": "news.volume",
            "industry": "industry.sw_l1",
        },
        lookback=0,
        category="sentiment",
        aliases=("IND_BREADTH",),
        description="SW-L1 industry positive news breadth.",
    ),
    _spec(
        "industry_news_coverage",
        _industry_news_coverage,
        {"volume": "news.volume", "industry": "industry.sw_l1"},
        lookback=0,
        category="sentiment",
        aliases=("IND_COVERAGE",),
        description="SW-L1 industry news coverage ratio.",
    ),
    _spec(
        "industry_news_momentum",
        _industry_news_momentum,
        {"sentiment_mean": "news.sentiment_mean", "industry": "industry.sw_l1"},
        lookback=20,
        category="sentiment",
        aliases=("IND_MOMENTUM",),
        description="SW-L1 industry news sentiment momentum (5d - 20d mean).",
    ),
    _spec(
        "industry_rank",
        _industry_rank,
        {"sentiment_zscore": "news.sentiment_zscore", "industry": "industry.sw_l1"},
        lookback=0,
        category="sentiment",
        aliases=("IND_RANK",),
        description="Cross-sectional SW-L1 industry sentiment rank (1 = best).",
    ),
)


# ===========================================================================
# 4. news_factors.py (13)
# ===========================================================================


def _news_sentiment_trend(sentiment_mean: pd.DataFrame) -> pd.DataFrame:
    sm = _arr(sentiment_mean)
    return _wrap(
        _rolling_mean_2d(sm, 5, 3) - _rolling_mean_2d(sm, 20, 5), sentiment_mean
    )


def _news_burst_intensity(volume: pd.DataFrame) -> pd.DataFrame:
    vol = _arr(volume)
    ma20 = _rolling_mean_2d(vol, 20, 5)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(ma20 != 0.0, vol / ma20, 1.0)
    return _wrap(ratio, volume)


def _analyst_rating_change(rating_score: pd.DataFrame) -> pd.DataFrame:
    r = _arr(rating_score)
    return _wrap(r - _shift_2d(r, 1), rating_score)


def _analyst_attention(report_count: pd.DataFrame) -> pd.DataFrame:
    return _wrap(_rolling_sum_2d(_arr(report_count), 30, 1), report_count)


def _insider_buy_intensity(
    buy_amount: pd.DataFrame,
    circ_mcap: pd.DataFrame,
    close: pd.DataFrame | None = None,
) -> pd.DataFrame:
    b = _arr(buy_amount)
    m = _arr(circ_mcap)
    val = b * _arr(close) if close is not None else b
    with np.errstate(divide="ignore", invalid="ignore"):
        res = np.where(m != 0.0, val / m, np.nan)
    return _wrap(res, buy_amount)


def _insider_sell_intensity(
    sell_amount: pd.DataFrame,
    circ_mcap: pd.DataFrame,
    close: pd.DataFrame | None = None,
) -> pd.DataFrame:
    s = _arr(sell_amount)
    m = _arr(circ_mcap)
    val = s * _arr(close) if close is not None else s
    with np.errstate(divide="ignore", invalid="ignore"):
        res = np.where(m != 0.0, val / m, np.nan)
    return _wrap(res, sell_amount)


def _insider_net_ratio(net_amount: pd.DataFrame) -> pd.DataFrame:
    net = _arr(net_amount)
    buy = np.clip(net, 0.0, None)
    sell = np.abs(np.clip(net, None, 0.0))
    denom = buy + sell
    with np.errstate(divide="ignore", invalid="ignore"):
        res = np.where(denom != 0.0, (buy - sell) / denom, 0.0)
    return _wrap(res, net_amount)


def _contract_amount_impact(revenue_ratio: pd.DataFrame) -> pd.DataFrame:
    r = _arr(revenue_ratio)
    res = np.where(r > 1.0, r / 100.0, r)
    return _wrap(res, revenue_ratio)


def _announcement_count_30d(ann_count: pd.DataFrame) -> pd.DataFrame:
    return _wrap(_rolling_sum_2d(_arr(ann_count), 30, 1), ann_count)


def _policy_exposure(policy_keyword_hit: pd.DataFrame) -> pd.DataFrame:
    return _wrap(np.minimum(_arr(policy_keyword_hit), 1.0), policy_keyword_hit)


_NEWS_CORE_SPECS = (
    _spec(
        "analyst_attention",
        _analyst_attention,
        {"report_count": "analyst.report_count"},
        lookback=30,
        category="sentiment",
        aliases=("ANALYST_ATTENTION",),
        description="30-day rolling sum of analyst research report count.",
    ),
    _spec(
        "analyst_rating_change",
        _analyst_rating_change,
        {"rating_score": "analyst.rating_score"},
        lookback=1,
        category="sentiment",
        aliases=("ANALYST_RATING_CHG",),
        description="First difference of analyst consensus rating score.",
    ),
    _spec(
        "analyst_rating_score",
        _passthrough,
        {"value": "analyst.rating_score"},
        lookback=0,
        category="sentiment",
        aliases=("ANALYST_RATING",),
        description="Daily mean analyst rating score (-1 to 1).",
    ),
    _spec(
        "announcement_count",
        _announcement_count_30d,
        {"ann_count": "event.announcement_count"},
        lookback=30,
        category="sentiment",
        aliases=("ANNOUNCE_CNT",),
        description="30-day rolling sum of corporate announcements.",
    ),
    _spec(
        "contract_amount_impact",
        _contract_amount_impact,
        {"revenue_ratio": "event.contract_revenue_ratio"},
        lookback=0,
        category="sentiment",
        aliases=("CONTRACT_IMPACT",),
        description="Major contract value relative to annual revenue.",
    ),
    _spec(
        "insider_buy_intensity",
        _insider_buy_intensity,
        {
            "buy_amount": "event.insider_buy_amount",
            "circ_mcap": "valuation.circulating_market_cap",
            "close": "daily.close",
        },
        lookback=0,
        category="behavioral",
        aliases=("INSIDER_BUY",),
        description="Insider purchase amount divided by circulating market cap.",
    ),
    _spec(
        "insider_net_ratio",
        _insider_net_ratio,
        {"net_amount": "event.insider_net_amount"},
        lookback=0,
        category="behavioral",
        aliases=("INSIDER_NET",),
        description="Normalized insider net buy/sell ratio.",
    ),
    _spec(
        "insider_sell_intensity",
        _insider_sell_intensity,
        {
            "sell_amount": "event.insider_sell_amount",
            "circ_mcap": "valuation.circulating_market_cap",
            "close": "daily.close",
        },
        lookback=0,
        category="behavioral",
        aliases=("INSIDER_SELL",),
        description="Insider sale amount divided by circulating market cap.",
    ),
    _spec(
        "news_burst_intensity",
        _news_burst_intensity,
        {"volume": "news.volume"},
        lookback=20,
        category="sentiment",
        aliases=("NEWS_BURST",),
        description="Daily news volume divided by 20-day rolling mean volume.",
    ),
    _spec(
        "news_heat_rank",
        _passthrough,
        {"value": "news.hot_rank"},
        lookback=0,
        category="behavioral",
        aliases=("NEWS_HEAT",),
        description="Stock popularity / hot rank (1 = hottest).",
    ),
    _spec(
        "news_sentiment_trend",
        _news_sentiment_trend,
        {"sentiment_mean": "news.sentiment_mean"},
        lookback=20,
        category="sentiment",
        aliases=("NEWS_SENTIMENT_TREND",),
        description="News sentiment trend (5d mean - 20d mean).",
    ),
    _spec(
        "policy_exposure",
        _policy_exposure,
        {"policy_keyword_hit": "news.policy_keyword_hit"},
        lookback=0,
        category="sentiment",
        aliases=("POLICY_EXPOSE",),
        description="Policy keyword exposure capped at 1.0.",
    ),
    _spec(
        "qa_sentiment",
        _passthrough,
        {"value": "news.qa_sentiment"},
        lookback=0,
        category="sentiment",
        aliases=("QA_SENTIMENT",),
        description="Interactive Q&A sentiment score.",
    ),
)


# ===========================================================================
# 5. news_event_factors.py (16)
# ===========================================================================


def _industry_sentiment_mean(
    sentiment_mean: pd.DataFrame, industry: pd.DataFrame
) -> pd.DataFrame:
    return _wrap(_industry_group_mean(_arr(sentiment_mean), industry), sentiment_mean)


def _news_alert_count(volume: pd.DataFrame) -> pd.DataFrame:
    v = _arr(volume)
    return _wrap(np.where(v >= 0.0, _safe_log1p(v), 0.0), volume)


def _news_positive_strength(
    sentiment_mean: pd.DataFrame, positive_ratio: pd.DataFrame
) -> pd.DataFrame:
    sm = _arr(sentiment_mean)
    pr = _arr(positive_ratio)
    return _wrap(np.where((sm != 0.0) & (pr >= 0.0), sm * pr, 0.0), sentiment_mean)


def _news_negative_strength(
    sentiment_mean: pd.DataFrame, positive_ratio: pd.DataFrame
) -> pd.DataFrame:
    sm = _arr(sentiment_mean)
    neg = 1.0 - _arr(positive_ratio)
    return _wrap(
        np.where((sm < 0.0) & (neg >= 0.0), np.abs(sm) * neg, 0.0), sentiment_mean
    )


def _news_sentiment_volatility_extreme(sentiment_std: pd.DataFrame) -> pd.DataFrame:
    std = _arr(sentiment_std)
    m3 = _rolling_mean_2d(std, 3, 1)
    s3 = _rolling_std_2d(std, 3, 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(s3 > 1e-8, (std - m3) / s3, 0.0)
    return _wrap(z, sentiment_std)


def _news_volume_anomaly(volume: pd.DataFrame) -> pd.DataFrame:
    vol = _arr(volume)
    m20 = _rolling_mean_2d(vol, 20, 5)
    s20 = _rolling_std_2d(vol, 20, 5)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(s20 > 1e-8, (vol - m20) / (s20 + 1e-8), 0.0)
    return _wrap(z, volume)


def _news_source_diversity(
    source_count: pd.DataFrame, volume: pd.DataFrame
) -> pd.DataFrame:
    sc = _arr(source_count)
    nv = _arr(volume)
    with np.errstate(divide="ignore", invalid="ignore"):
        res = np.where(nv > 0.0, sc / _safe_log1p(nv), 0.0)
    return _wrap(res, source_count)


def _news_consensus_break(
    sentiment_std: pd.DataFrame, sentiment_mean: pd.DataFrame
) -> pd.DataFrame:
    std = _arr(sentiment_std)
    sm = _arr(sentiment_mean)
    std_diff = std - _rolling_mean_2d(std, 5, 2)
    sm_diff = sm - _rolling_mean_2d(sm, 5, 2)
    res = np.where(
        (std_diff > 0.0) & (sm_diff < 0.0), np.abs(std_diff) * np.abs(sm_diff), 0.0
    )
    return _wrap(res, sentiment_std)


def _news_regulatory_warning(
    sentiment_zscore: pd.DataFrame, source_count: pd.DataFrame
) -> pd.DataFrame:
    zs = _arr(sentiment_zscore)
    sc = _arr(source_count)
    res = np.where((zs < -1.5) & (sc <= 1.0), -1.0 * np.abs(zs), 0.0)
    return _wrap(res, sentiment_zscore)


def _news_positive_ratio_trend(positive_ratio: pd.DataFrame) -> pd.DataFrame:
    pr = _arr(positive_ratio)
    return _wrap(
        _rolling_mean_2d(pr, 10, 3) - _rolling_mean_2d(pr, 30, 5), positive_ratio
    )


def _news_volume_momentum(volume: pd.DataFrame) -> pd.DataFrame:
    vol = _arr(volume)
    return _wrap(_rolling_mean_2d(vol, 5, 2) - _rolling_mean_2d(vol, 20, 5), volume)


def _news_sentiment_reversal(sentiment_mean: pd.DataFrame) -> pd.DataFrame:
    sm = _arr(sentiment_mean)
    s1 = _shift_2d(sm, 1)
    s2 = _shift_2d(sm, 2)
    s3 = _shift_2d(sm, 3)
    pos_any = (s1 > 0.0) | (s2 > 0.0) | (s3 > 0.0)
    neg_any = (s1 < 0.0) | (s2 < 0.0) | (s3 < 0.0)
    res = np.where((neg_any & (sm > 0.0)) | (pos_any & (sm < 0.0)), np.abs(sm), 0.0)
    return _wrap(res, sentiment_mean)


def _news_composite_attention(
    volume: pd.DataFrame, source_count: pd.DataFrame, sentiment_mean: pd.DataFrame
) -> pd.DataFrame:
    nv = _arr(volume)
    sc = _arr(source_count)
    sm = _arr(sentiment_mean)
    res = _safe_log1p(nv) * (1.0 + sc) * (1.0 + np.abs(sm))
    return _wrap(res, volume)


def _news_sentiment_decay_accel(sentiment_mean: pd.DataFrame) -> pd.DataFrame:
    sm = _arr(sentiment_mean)
    m5 = _rolling_mean_2d(sm, 5, 2)
    m5_1 = _shift_2d(m5, 5)
    m5_2 = _shift_2d(m5, 10)
    return _wrap((m5 - m5_1) - (m5_1 - m5_2), sentiment_mean)


_NEWS_EVENT_SPECS = (
    _spec(
        "concept_heat",
        _passthrough,
        {"value": "news.concept_heat"},
        lookback=0,
        category="sentiment",
        aliases=("CONCEPT_HEAT",),
        description="Concept heat (daily mention count across linked concepts).",
    ),
    _spec(
        "concept_sentiment",
        _passthrough,
        {"value": "news.concept_sentiment"},
        lookback=0,
        category="sentiment",
        aliases=("CONCEPT_SENT",),
        description="Mean news sentiment across linked concepts.",
    ),
    _spec(
        "industry_sentiment_mean",
        _industry_sentiment_mean,
        {"sentiment_mean": "news.sentiment_mean", "industry": "industry.sw_l1"},
        lookback=0,
        category="sentiment",
        aliases=("IND_SENT_MEAN",),
        description="SW-L1 industry mean news sentiment.",
    ),
    _spec(
        "news_alert_count",
        _news_alert_count,
        {"volume": "news.volume"},
        lookback=0,
        category="sentiment",
        aliases=("NEWS_ALERT_CNT",),
        description="Log1p-transformed daily news alert count.",
    ),
    _spec(
        "news_composite_attention",
        _news_composite_attention,
        {
            "volume": "news.volume",
            "source_count": "news.source_count",
            "sentiment_mean": "news.sentiment_mean",
        },
        lookback=0,
        category="behavioral",
        aliases=("NEWS_COMP_ATTN",),
        description="Composite news attention: log1p(volume) * (1 + source_count) * (1 + |sentiment|).",
    ),
    _spec(
        "news_consensus_break",
        _news_consensus_break,
        {
            "sentiment_std": "news.sentiment_std",
            "sentiment_mean": "news.sentiment_mean",
        },
        lookback=5,
        category="sentiment",
        aliases=("NEWS_CONSENSUS_BREAK",),
        description="Consensus break: rising sentiment dispersion paired with falling mean sentiment.",
    ),
    _spec(
        "news_negative_strength",
        _news_negative_strength,
        {
            "sentiment_mean": "news.sentiment_mean",
            "positive_ratio": "news.positive_ratio",
        },
        lookback=0,
        category="sentiment",
        aliases=("NEWS_NEG_STR",),
        description="Negative news strength: |sentiment_mean| * (1 - positive_ratio) when negative.",
    ),
    _spec(
        "news_positive_ratio_trend",
        _news_positive_ratio_trend,
        {"positive_ratio": "news.positive_ratio"},
        lookback=30,
        category="sentiment",
        aliases=("NEWS_POS_RATIO_TREND",),
        description="Positive ratio trend (10d - 30d mean).",
    ),
    _spec(
        "news_positive_strength",
        _news_positive_strength,
        {
            "sentiment_mean": "news.sentiment_mean",
            "positive_ratio": "news.positive_ratio",
        },
        lookback=0,
        category="sentiment",
        aliases=("NEWS_POS_STR",),
        description="Positive news strength: sentiment_mean * positive_ratio.",
    ),
    _spec(
        "news_regulatory_warning",
        _news_regulatory_warning,
        {
            "sentiment_zscore": "news.sentiment_zscore",
            "source_count": "news.source_count",
        },
        lookback=0,
        category="sentiment",
        aliases=("NEWS_REG_WARN",),
        description="Single-source severe negative sentiment warning.",
    ),
    _spec(
        "news_sentiment_decay_accel",
        _news_sentiment_decay_accel,
        {"sentiment_mean": "news.sentiment_mean"},
        lookback=15,
        category="sentiment",
        aliases=("NEWS_DECAY_ACCEL",),
        description="Second difference of 5-day rolling news sentiment mean.",
    ),
    _spec(
        "news_sentiment_reversal",
        _news_sentiment_reversal,
        {"sentiment_mean": "news.sentiment_mean"},
        lookback=3,
        category="sentiment",
        aliases=("NEWS_SENT_REV",),
        description="3-day sign-flip news sentiment reversal magnitude.",
    ),
    _spec(
        "news_sentiment_volatility_extreme",
        _news_sentiment_volatility_extreme,
        {"sentiment_std": "news.sentiment_std"},
        lookback=3,
        category="sentiment",
        aliases=("NEWS_VOL_EXTREME",),
        description="3-day rolling z-score of news sentiment dispersion.",
    ),
    _spec(
        "news_source_diversity",
        _news_source_diversity,
        {"source_count": "news.source_count", "volume": "news.volume"},
        lookback=0,
        category="sentiment",
        aliases=("NEWS_SRC_DIV",),
        description="News source diversity: source_count / log1p(volume).",
    ),
    _spec(
        "news_volume_anomaly",
        _news_volume_anomaly,
        {"volume": "news.volume"},
        lookback=20,
        category="sentiment",
        aliases=("NEWS_VOL_ANOM",),
        description="20-day rolling z-score of daily news volume.",
    ),
    _spec(
        "news_volume_momentum",
        _news_volume_momentum,
        {"volume": "news.volume"},
        lookback=20,
        category="sentiment",
        aliases=("NEWS_VOL_MOM",),
        description="News volume momentum (5d - 20d mean).",
    ),
)


# ===========================================================================
# 6. news_structure_factors.py (17)
# ===========================================================================


def _policy_industry_beneficiary(
    sentiment_mean: pd.DataFrame, volume: pd.DataFrame, industry: pd.DataFrame
) -> pd.DataFrame:
    cov = _industry_coverage(_arr(volume), industry)
    zsm = _industry_group_mean(_arr(sentiment_mean), industry)
    res = np.where((cov > 0.0) & (zsm != 0.0), cov * zsm, 0.0)
    return _wrap(res, sentiment_mean)


def _policy_industry_momentum(
    sentiment_mean: pd.DataFrame, industry: pd.DataFrame
) -> pd.DataFrame:
    zsm = _industry_group_mean(_arr(sentiment_mean), industry)
    m20 = _rolling_mean_2d(zsm, 20, 5)
    return _wrap(m20 - _shift_2d(m20, 5), sentiment_mean)


def _policy_industry_first_mention(
    sentiment_mean: pd.DataFrame, volume: pd.DataFrame, industry: pd.DataFrame
) -> pd.DataFrame:
    zsm = _industry_group_mean(_arr(sentiment_mean), industry)
    cov = _industry_coverage(_arr(volume), industry)
    zsm_10 = _shift_2d(zsm, 10)
    res = np.where((zsm > 0.0) & (zsm_10 <= 0.05) & (cov < 0.3), zsm, 0.0)
    return _wrap(res, sentiment_mean)


def _policy_ind_breadth_momentum(
    sentiment_mean: pd.DataFrame, volume: pd.DataFrame, industry: pd.DataFrame
) -> pd.DataFrame:
    pr = _industry_breadth(_arr(sentiment_mean), _arr(volume), industry)
    return _wrap(_rolling_mean_2d(pr, 5, 2) - _rolling_mean_2d(pr, 20, 5), sentiment_mean)


def _concept_heat_trend(concept_heat: pd.DataFrame) -> pd.DataFrame:
    ch = _arr(concept_heat)
    return _wrap(_rolling_mean_2d(ch, 5, 2) - _rolling_mean_2d(ch, 20, 5), concept_heat)


def _concept_sentiment_trend(concept_sentiment: pd.DataFrame) -> pd.DataFrame:
    cs = _arr(concept_sentiment)
    return _wrap(
        _rolling_mean_2d(cs, 5, 2) - _rolling_mean_2d(cs, 20, 5), concept_sentiment
    )


def _analyst_target_upside(
    target_price: pd.DataFrame, close: pd.DataFrame
) -> pd.DataFrame:
    tp = _arr(target_price)
    c = _arr(close)
    with np.errstate(divide="ignore", invalid="ignore"):
        res = np.where((tp > 0.0) & (c > 0.0), tp / c - 1.0, 0.0)
    return _wrap(res, close)


def _analyst_target_dispersion(target_price: pd.DataFrame) -> pd.DataFrame:
    tp = _arr(target_price)
    m = _rolling_mean_2d(tp, 60, 5)
    s = _rolling_std_2d(tp, 60, 5)
    with np.errstate(divide="ignore", invalid="ignore"):
        res = np.where(m > 0.0, s / (m + 1e-8), 0.0)
    return _wrap(res, target_price)


def _analyst_target_revision(target_price: pd.DataFrame) -> pd.DataFrame:
    tp = _arr(target_price)
    m30 = _rolling_mean_2d(tp, 30, 5)
    m60 = _rolling_mean_2d(tp, 60, 5)
    with np.errstate(divide="ignore", invalid="ignore"):
        res = np.where(m60 > 0.0, m30 / (m60 + 1e-8) - 1.0, 0.0)
    return _wrap(res, target_price)


def _announcement_good_bad_ratio(positive_ratio: pd.DataFrame) -> pd.DataFrame:
    pr = _arr(positive_ratio)
    with np.errstate(divide="ignore", invalid="ignore"):
        res = np.where(pr > 0.0, pr / (1.0 - pr + 1e-6), 0.0)
    return _wrap(res, positive_ratio)


def _announcement_negative_burst(positive_ratio: pd.DataFrame) -> pd.DataFrame:
    neg = 1.0 - _arr(positive_ratio)
    m5 = _rolling_mean_2d(neg, 5, 2)
    s5 = _rolling_std_2d(neg, 5, 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(s5 > 1e-8, (neg - m5) / (s5 + 1e-8), 0.0)
    return _wrap(z, positive_ratio)


def _industry_event_density(
    sentiment_mean: pd.DataFrame, volume: pd.DataFrame, industry: pd.DataFrame
) -> pd.DataFrame:
    cov = _industry_coverage(_arr(volume), industry)
    sm = _industry_group_mean(_arr(sentiment_mean), industry)
    return _wrap(np.where(cov > 0.0, sm * cov, 0.0), sentiment_mean)


def _industry_leading_signal(
    sentiment_mean: pd.DataFrame, volume: pd.DataFrame, industry: pd.DataFrame
) -> pd.DataFrame:
    cov = _industry_coverage(_arr(volume), industry)
    sm = _industry_group_mean(_arr(sentiment_mean), industry)
    return _wrap(np.where((cov > 0.0) & (sm != 0.0), sm * cov, 0.0), sentiment_mean)


def _industry_heat_rank_change(
    volume: pd.DataFrame, industry: pd.DataFrame
) -> pd.DataFrame:
    cov = _industry_coverage(_arr(volume), industry)
    return _wrap(cov - _shift_2d(cov, 5), volume)


def _industry_concept_cross(
    volume: pd.DataFrame, concept_heat: pd.DataFrame, industry: pd.DataFrame
) -> pd.DataFrame:
    cov = _industry_coverage(_arr(volume), industry)
    ch = _arr(concept_heat)
    return _wrap(np.where((cov > 0.0) & (ch > 0.0), cov * _safe_log1p(ch), 0.0), volume)


def _industry_positive_heat(
    sentiment_mean: pd.DataFrame, volume: pd.DataFrame, industry: pd.DataFrame
) -> pd.DataFrame:
    pr = _industry_breadth(_arr(sentiment_mean), _arr(volume), industry)
    cov = _industry_coverage(_arr(volume), industry)
    return _wrap(np.where((pr > 0.0) & (cov > 0.0), pr * cov, 0.0), sentiment_mean)


_NEWS_STRUCTURE_SPECS = (
    _spec(
        "analyst_target_dispersion",
        _analyst_target_dispersion,
        {"target_price": "analyst.target_price"},
        lookback=60,
        category="sentiment",
        aliases=("ANALYST_TARGET_DISP",),
        description="60-day coefficient of variation (std/mean) of analyst target price.",
    ),
    _spec(
        "analyst_target_revision",
        _analyst_target_revision,
        {"target_price": "analyst.target_price"},
        lookback=60,
        category="sentiment",
        aliases=("ANALYST_TARGET_REV",),
        description="Analyst target price revision (30d mean / 60d mean - 1).",
    ),
    _spec(
        "analyst_target_upside",
        _analyst_target_upside,
        {"target_price": "analyst.target_price", "close": "daily.close"},
        lookback=0,
        category="sentiment",
        aliases=("ANALYST_TARGET_UP", "ANA_TGT_UP"),
        description="Analyst consensus target price upside (target_price / close - 1).",
    ),
    _spec(
        "announcement_good_bad_ratio",
        _announcement_good_bad_ratio,
        {"positive_ratio": "news.positive_ratio"},
        lookback=0,
        category="sentiment",
        aliases=("ANNOUNCE_GB_RATIO",),
        description="Announcement good-to-bad ratio: positive_ratio / (1 - positive_ratio).",
    ),
    _spec(
        "announcement_negative_burst",
        _announcement_negative_burst,
        {"positive_ratio": "news.positive_ratio"},
        lookback=5,
        category="sentiment",
        aliases=("ANNOUNCE_NEG_BURST",),
        description="5-day rolling z-score of negative announcement ratio.",
    ),
    _spec(
        "announcement_positive_ratio",
        _passthrough,
        {"value": "news.positive_ratio"},
        lookback=0,
        category="sentiment",
        aliases=("ANNOUNCE_POS",),
        description="Positive announcement/news ratio.",
    ),
    _spec(
        "concept_heat_trend",
        _concept_heat_trend,
        {"concept_heat": "news.concept_heat"},
        lookback=20,
        category="sentiment",
        aliases=("CONCEPT_HEAT_TREND",),
        description="Concept heat trend (5d - 20d mean).",
    ),
    _spec(
        "concept_sentiment_trend",
        _concept_sentiment_trend,
        {"concept_sentiment": "news.concept_sentiment"},
        lookback=20,
        category="sentiment",
        aliases=("CONCEPT_SENT_TREND",),
        description="Concept sentiment trend (5d - 20d mean).",
    ),
    _spec(
        "industry_concept_cross",
        _industry_concept_cross,
        {
            "volume": "news.volume",
            "concept_heat": "news.concept_heat",
            "industry": "industry.sw_l1",
        },
        lookback=0,
        category="sentiment",
        aliases=("IND_CONCEPT_CROSS",),
        description="Industry coverage crossed with log1p concept heat.",
    ),
    _spec(
        "industry_event_density",
        _industry_event_density,
        {
            "sentiment_mean": "news.sentiment_mean",
            "volume": "news.volume",
            "industry": "industry.sw_l1",
        },
        lookback=0,
        category="sentiment",
        aliases=("IND_EVENT_DENSITY",),
        description="SW-L1 industry event density (industry sentiment * coverage).",
    ),
    _spec(
        "industry_heat_rank_change",
        _industry_heat_rank_change,
        {"volume": "news.volume", "industry": "industry.sw_l1"},
        lookback=5,
        category="sentiment",
        aliases=("IND_HEAT_RANK_CHG",),
        description="5-day change in SW-L1 industry news coverage.",
    ),
    _spec(
        "industry_leading_signal",
        _industry_leading_signal,
        {
            "sentiment_mean": "news.sentiment_mean",
            "volume": "news.volume",
            "industry": "industry.sw_l1",
        },
        lookback=0,
        category="sentiment",
        aliases=("IND_LEADING",),
        description="SW-L1 industry leading signal (sentiment * coverage).",
    ),
    _spec(
        "industry_positive_heat",
        _industry_positive_heat,
        {
            "sentiment_mean": "news.sentiment_mean",
            "volume": "news.volume",
            "industry": "industry.sw_l1",
        },
        lookback=0,
        category="sentiment",
        aliases=("IND_POS_HEAT",),
        description="SW-L1 industry positive heat (breadth * coverage).",
    ),
    _spec(
        "policy_ind_breadth_momentum",
        _policy_ind_breadth_momentum,
        {
            "sentiment_mean": "news.sentiment_mean",
            "volume": "news.volume",
            "industry": "industry.sw_l1",
        },
        lookback=20,
        category="sentiment",
        aliases=("POLICY_IND_BREADTH",),
        description="SW-L1 industry breadth momentum (5d - 20d mean).",
    ),
    _spec(
        "policy_industry_beneficiary",
        _policy_industry_beneficiary,
        {
            "sentiment_mean": "news.sentiment_mean",
            "volume": "news.volume",
            "industry": "industry.sw_l1",
        },
        lookback=0,
        category="sentiment",
        aliases=("POLICY_IND_BENEFIT",),
        description="Policy beneficiary industry score (coverage * industry sentiment).",
    ),
    _spec(
        "policy_industry_first_mention",
        _policy_industry_first_mention,
        {
            "sentiment_mean": "news.sentiment_mean",
            "volume": "news.volume",
            "industry": "industry.sw_l1",
        },
        lookback=10,
        category="sentiment",
        aliases=("POLICY_FIRST_MENTION",),
        description="Early industry sentiment inflection under low coverage (<0.3).",
    ),
    _spec(
        "policy_industry_momentum",
        _policy_industry_momentum,
        {"sentiment_mean": "news.sentiment_mean", "industry": "industry.sw_l1"},
        lookback=25,
        category="sentiment",
        aliases=("POLICY_IND_MOM",),
        description="5-day change in 20-day rolling SW-L1 industry sentiment.",
    ),
)


# ===========================================================================
# 7. news_alpha_factors.py (28)
# ===========================================================================


def _news_sentiment_dispersion(
    sentiment_std: pd.DataFrame, sentiment_mean: pd.DataFrame
) -> pd.DataFrame:
    std = _arr(sentiment_std)
    sm = _arr(sentiment_mean)
    with np.errstate(divide="ignore", invalid="ignore"):
        res = np.where(std > 0.0, std / (np.abs(sm) + 1.0), 0.0)
    return _wrap(res, sentiment_std)


def _news_sentiment_consensus(
    sentiment_std: pd.DataFrame, sentiment_mean: pd.DataFrame
) -> pd.DataFrame:
    std = _arr(sentiment_std)
    sm = _arr(sentiment_mean)
    with np.errstate(divide="ignore", invalid="ignore"):
        res = np.where(std > 0.0, np.abs(sm) / (std + 1e-6), 0.0)
    return _wrap(res, sentiment_std)


def _news_sentiment_acceleration_10d(sentiment_mean: pd.DataFrame) -> pd.DataFrame:
    sm = _arr(sentiment_mean)
    return _wrap(
        _rolling_mean_2d(sm, 5, 2) - _rolling_mean_2d(sm, 10, 3), sentiment_mean
    )


def _news_sentiment_reversal_5d(sentiment_mean: pd.DataFrame) -> pd.DataFrame:
    sm = _arr(sentiment_mean)
    sm5 = _shift_2d(sm, 5)
    sm10 = _shift_2d(sm, 10)
    return _wrap((sm - sm5) - (sm5 - sm10), sentiment_mean)


def _news_sentiment_extreme(sentiment_zscore: pd.DataFrame) -> pd.DataFrame:
    z = _arr(sentiment_zscore)
    return _wrap(np.where(np.abs(z) > 2.0, z, 0.0), sentiment_zscore)


def _news_volume_decay(volume: pd.DataFrame) -> pd.DataFrame:
    vol = _arr(volume)
    m5 = _rolling_mean_2d(vol, 5, 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        res = np.where(m5 > 0.0, vol / (m5 + 1e-6), 0.0)
    return _wrap(res, volume)


def _news_volume_acceleration(volume: pd.DataFrame) -> pd.DataFrame:
    vol = _arr(volume)
    m5 = _rolling_mean_2d(vol, 5, 2)
    d1 = m5 - _shift_2d(m5, 5)
    return _wrap(d1 - _shift_2d(d1, 5), volume)


def _news_source_count_trend(source_count: pd.DataFrame) -> pd.DataFrame:
    sc = _arr(source_count)
    return _wrap(_rolling_mean_2d(sc, 5, 2) - _rolling_mean_2d(sc, 20, 5), source_count)


def _news_sentiment_skew_proxy(
    sentiment_mean: pd.DataFrame, sentiment_std: pd.DataFrame
) -> pd.DataFrame:
    sm = _arr(sentiment_mean)
    std = _arr(sentiment_std)
    with np.errstate(divide="ignore", invalid="ignore"):
        res = np.where(std > 1e-8, sm / (std + 1e-6), 0.0)
    return _wrap(res, sentiment_mean)


def _news_price_sent_divergence(
    sentiment_zscore: pd.DataFrame, close: pd.DataFrame
) -> pd.DataFrame:
    z = _arr(sentiment_zscore)
    r5 = _ret_nd(_arr(close), 5, 0.0)
    return _wrap(np.where((z > 1.0) & (r5 < 0.02), r5, 0.0), close)


def _news_price_vol_mismatch(volume: pd.DataFrame, close: pd.DataFrame) -> pd.DataFrame:
    vol = _arr(volume)
    r3 = _ret_nd(_arr(close), 3, 0.0)
    burst = _burst_20d(vol, eps=1e-6, default=1.0)
    return _wrap(np.where((burst > 2.0) & (r3 < 0.03), r3, 0.0), close)


def _news_price_heat_mismatch(volume: pd.DataFrame, close: pd.DataFrame) -> pd.DataFrame:
    vol = _arr(volume)
    r5 = _ret_nd(_arr(close), 5, 0.0)
    v5 = _rolling_mean_2d(vol, 5, 2)
    v20 = _rolling_mean_2d(vol, 20, 5)
    return _wrap(np.where((v5 > v20) & (r5 < -0.02), r5, 0.0), close)


def _news_analyst_up_lag(
    rating_score: pd.DataFrame, close: pd.DataFrame
) -> pd.DataFrame:
    rat = _arr(rating_score)
    r5 = _ret_nd(_arr(close), 5, 0.0)
    rat_prev = _shift_2d(rat, 5)
    return _wrap(np.where((rat > rat_prev) & (r5 < 0.02), r5, 0.0), close)


def _news_good_news_priced(
    positive_ratio: pd.DataFrame, close: pd.DataFrame
) -> pd.DataFrame:
    pr30 = _rolling_mean_2d(_arr(positive_ratio), 30, 5)
    r5 = _ret_nd(_arr(close), 5, 1.0)
    return _wrap(np.where((pr30 > 0.3) & (np.abs(r5) < 0.01), -1.0, 0.0), close)


def _news_bad_news_priced(
    positive_ratio: pd.DataFrame, close: pd.DataFrame
) -> pd.DataFrame:
    neg30 = 1.0 - _rolling_mean_2d(_arr(positive_ratio), 30, 5)
    r5 = _ret_nd(_arr(close), 5, -1.0)
    return _wrap(np.where((neg30 > 0.3) & (np.abs(r5) < 0.01), 1.0, 0.0), close)


def _event_drift_nd(
    sentiment_mean: pd.DataFrame, close: pd.DataFrame, window: int
) -> pd.DataFrame:
    sm_lag = _shift_2d(_arr(sentiment_mean), window)
    ret = _ret_nd(_arr(close), window, 0.0)
    drift = np.where(sm_lag > 0.5, ret, 0.0)
    drift = np.where(sm_lag < -0.5, -ret, drift)
    return _wrap(drift, close)


def _event_drift_5d(sentiment_mean: pd.DataFrame, close: pd.DataFrame) -> pd.DataFrame:
    return _event_drift_nd(sentiment_mean, close, 5)


def _event_drift_20d(sentiment_mean: pd.DataFrame, close: pd.DataFrame) -> pd.DataFrame:
    return _event_drift_nd(sentiment_mean, close, 20)


def _event_decay_factor(sentiment_mean: pd.DataFrame) -> pd.DataFrame:
    sm = _arr(sentiment_mean)
    s5 = _rolling_std_2d(sm, 5, 2)
    s20 = _rolling_std_2d(sm, 20, 5)
    with np.errstate(divide="ignore", invalid="ignore"):
        res = np.where(s20 > 1e-8, s5 / (s20 + 1e-8), 1.0)
    return _wrap(res, sentiment_mean)


def _trailing_event_composite(
    sentiment_mean: pd.DataFrame,
    volume: pd.DataFrame,
    positive_ratio: pd.DataFrame,
    window: int,
    min_periods: int,
) -> pd.DataFrame:
    raw = (
        _arr(sentiment_mean)
        * _safe_log1p(_arr(volume))
        * (1.0 + _arr(positive_ratio))
    )
    return _wrap(_rolling_mean_2d(raw, window, min_periods), sentiment_mean)


def _trailing_event_composite_30d(
    sentiment_mean: pd.DataFrame, volume: pd.DataFrame, positive_ratio: pd.DataFrame
) -> pd.DataFrame:
    return _trailing_event_composite(sentiment_mean, volume, positive_ratio, 30, 5)


def _trailing_event_composite_60d(
    sentiment_mean: pd.DataFrame, volume: pd.DataFrame, positive_ratio: pd.DataFrame
) -> pd.DataFrame:
    return _trailing_event_composite(sentiment_mean, volume, positive_ratio, 60, 10)


def _event_freshness_50d(
    sentiment_mean: pd.DataFrame, volume: pd.DataFrame
) -> pd.DataFrame:
    raw = _arr(sentiment_mean) * _safe_log1p(_arr(volume))
    return _wrap(_rolling_mean_2d(raw, 50, 10), sentiment_mean)


def _multi_event_signal_density(
    sentiment_mean: pd.DataFrame, volume: pd.DataFrame, rating_score: pd.DataFrame
) -> pd.DataFrame:
    sm = _arr(sentiment_mean)
    burst = _burst_20d(_arr(volume), eps=1e-6, default=0.0)
    rat = _arr(rating_score)
    density = (
        (sm > 0.5).astype(np.float64)
        + (burst > 2.0).astype(np.float64)
        + (rat > 0.3).astype(np.float64)
    )
    return _wrap(density, sentiment_mean)


def _multi_event_composite(
    sentiment_mean: pd.DataFrame,
    volume: pd.DataFrame,
    positive_ratio: pd.DataFrame,
    rating_score: pd.DataFrame,
) -> pd.DataFrame:
    sm = _arr(sentiment_mean)
    pr = _arr(positive_ratio)
    rat = _arr(rating_score)
    sm_norm = np.where(sm > 0.0, sm * pr, sm * (1.0 - pr))
    burst = _burst_20d(_arr(volume), eps=1e-6, default=0.0)
    burst_norm = np.clip(burst / 5.0, 0.0, 1.0)
    rat_norm = np.clip(rat + 1.0, 0.0, 2.0) / 2.0
    return _wrap(sm_norm * 0.4 + burst_norm * 0.3 + rat_norm * 0.3, sentiment_mean)


def _news_breakout_signal(
    sentiment_mean: pd.DataFrame, volume: pd.DataFrame, rating_score: pd.DataFrame
) -> pd.DataFrame:
    sm = _arr(sentiment_mean)
    burst = _burst_20d(_arr(volume), eps=1e-6, default=0.0)
    sm5 = _shift_2d(sm, 5)
    rat = _arr(rating_score)
    sig = np.where((burst > 2.0) & (sm > 0.5) & (sm5 <= 0.0) & (rat > 0.3), 1.0, 0.0)
    return _wrap(sig, sentiment_mean)


def _news_opportunity_score(
    sentiment_mean: pd.DataFrame,
    volume: pd.DataFrame,
    positive_ratio: pd.DataFrame,
    sentiment_zscore: pd.DataFrame,
    source_count: pd.DataFrame,
) -> pd.DataFrame:
    sm = _arr(sentiment_mean)
    vol = _arr(volume)
    pr = _arr(positive_ratio)
    z = _arr(sentiment_zscore)
    sc = _arr(source_count)
    burst = _burst_20d(vol, eps=1e-6, default=0.0)
    sm_std = _rolling_std_2d(sm, 20, 5)
    with np.errstate(divide="ignore", invalid="ignore"):
        freshness = np.where(sm_std > 1e-8, 1.0 / (sm_std + 1e-8), 0.0)
    score = (
        np.clip(z, -3.0, 3.0) * 0.30
        + np.clip(burst / 5.0, 0.0, 1.0) * 0.25
        + np.clip(freshness / 2.0, 0.0, 1.0) * 0.15
        + pr * 0.15
        + np.clip(_safe_log1p(sc) / 2.0, 0.0, 1.0) * 0.15
    )
    return _wrap(score, sentiment_mean)


def _news_risk_score(
    sentiment_mean: pd.DataFrame,
    sentiment_std: pd.DataFrame,
    positive_ratio: pd.DataFrame,
    sentiment_zscore: pd.DataFrame,
) -> pd.DataFrame:
    sm = _arr(sentiment_mean)
    std = _arr(sentiment_std)
    pr = _arr(positive_ratio)
    z = _arr(sentiment_zscore)
    neg_strength = np.where(sm < 0.0, np.abs(sm) * (1.0 - pr), 0.0)
    extreme_neg = np.where(z < -1.5, np.abs(z), 0.0)
    return _wrap(neg_strength * 0.4 + extreme_neg * 0.3 + std * 0.3, sentiment_mean)


def _news_quality_score(
    source_count: pd.DataFrame,
    sentiment_mean: pd.DataFrame,
    sentiment_std: pd.DataFrame,
    volume: pd.DataFrame,
) -> pd.DataFrame:
    sc = _arr(source_count)
    sm = _arr(sentiment_mean)
    std = _arr(sentiment_std)
    vol = _arr(volume)
    sm_std = _rolling_std_2d(sm, 20, 5)
    with np.errstate(divide="ignore", invalid="ignore"):
        src_div = np.where(vol > 0.0, sc / _safe_log1p(vol), 0.0)
        consensus = np.where(std > 1e-8, np.abs(sm) / (std + 1e-8), 0.0)
        freshness = np.where(sm_std > 1e-8, 1.0 / (sm_std + 1e-8), 0.0)
    quality = (
        np.clip(src_div, 0.0, 3.0) * 0.40
        + np.clip(consensus, 0.0, 5.0) * 0.35
        + np.clip(freshness, 0.0, 3.0) * 0.25
    )
    return _wrap(quality, sentiment_mean)


_NEWS_ALPHA_SPECS = (
    _spec(
        "event_decay_factor",
        _event_decay_factor,
        {"sentiment_mean": "news.sentiment_mean"},
        lookback=20,
        category="sentiment",
        aliases=("EVT_DECAY",),
        description="Event half-life proxy: 5d / 20d sentiment_mean volatility ratio.",
    ),
    _spec(
        "event_drift_20d",
        _event_drift_20d,
        {"sentiment_mean": "news.sentiment_mean", "close": "daily.close"},
        lookback=20,
        category="behavioral",
        aliases=("EVT_DRIFT_20D",),
        description="20-day post-sentiment-event return drift.",
    ),
    _spec(
        "event_drift_5d",
        _event_drift_5d,
        {"sentiment_mean": "news.sentiment_mean", "close": "daily.close"},
        lookback=5,
        category="behavioral",
        aliases=("EVT_DRIFT_5D",),
        description="5-day post-sentiment-event return drift.",
    ),
    _spec(
        "event_freshness_50d",
        _event_freshness_50d,
        {"sentiment_mean": "news.sentiment_mean", "volume": "news.volume"},
        lookback=50,
        category="sentiment",
        aliases=("EVT_FRESH",),
        description="50-day rolling mean of volume-weighted news sentiment.",
    ),
    _spec(
        "multi_event_composite",
        _multi_event_composite,
        {
            "sentiment_mean": "news.sentiment_mean",
            "volume": "news.volume",
            "positive_ratio": "news.positive_ratio",
            "rating_score": "analyst.rating_score",
        },
        lookback=20,
        category="sentiment",
        aliases=("MULTI_EVT_COMP",),
        description="Multi-event weighted composite (sentiment 40% + burst 30% + rating 30%).",
    ),
    _spec(
        "multi_event_signal_density",
        _multi_event_signal_density,
        {
            "sentiment_mean": "news.sentiment_mean",
            "volume": "news.volume",
            "rating_score": "analyst.rating_score",
        },
        lookback=20,
        category="sentiment",
        aliases=("MULTI_EVT_DENSITY",),
        description="Count of simultaneous positive sentiment, volume burst, and bullish rating signals.",
    ),
    _spec(
        "news_analyst_up_lag",
        _news_analyst_up_lag,
        {"rating_score": "analyst.rating_score", "close": "daily.close"},
        lookback=5,
        category="behavioral",
        aliases=("NP_ANALYST_LAG",),
        description="Under-reacted analyst rating upgrade (rating up, 5d return < 2%).",
    ),
    _spec(
        "news_bad_news_priced",
        _news_bad_news_priced,
        {"positive_ratio": "news.positive_ratio", "close": "daily.close"},
        lookback=30,
        category="behavioral",
        aliases=("NP_BAD_PRICED",),
        description="Bad-news-exhausted signal (30d negative ratio > 0.3, |5d ret| < 1%).",
    ),
    _spec(
        "news_breakout_signal",
        _news_breakout_signal,
        {
            "sentiment_mean": "news.sentiment_mean",
            "volume": "news.volume",
            "rating_score": "analyst.rating_score",
        },
        lookback=20,
        category="sentiment",
        aliases=("NEWS_BREAKOUT",),
        description="Triple news breakout: volume burst > 2x, sentiment flip > 0.5, rating > 0.3.",
    ),
    _spec(
        "news_good_news_priced",
        _news_good_news_priced,
        {"positive_ratio": "news.positive_ratio", "close": "daily.close"},
        lookback=30,
        category="behavioral",
        aliases=("NP_GOOD_PRICED",),
        description="Good-news-priced-in warning (30d positive ratio > 0.3, |5d ret| < 1%).",
    ),
    _spec(
        "news_opportunity_score",
        _news_opportunity_score,
        {
            "sentiment_mean": "news.sentiment_mean",
            "volume": "news.volume",
            "positive_ratio": "news.positive_ratio",
            "sentiment_zscore": "news.sentiment_zscore",
            "source_count": "news.source_count",
        },
        lookback=20,
        category="sentiment",
        aliases=("NEWS_OPP_SCORE",),
        description="Composite news opportunity score combining z-score, burst, freshness, positivity, and sources.",
    ),
    _spec(
        "news_price_heat_mismatch",
        _news_price_heat_mismatch,
        {"volume": "news.volume", "close": "daily.close"},
        lookback=20,
        category="behavioral",
        aliases=("NP_HEAT_MISMATCH",),
        description="News heat rising (5d > 20d volume) while 5d return < -2%.",
    ),
    _spec(
        "news_price_sent_divergence",
        _news_price_sent_divergence,
        {"sentiment_zscore": "news.sentiment_zscore", "close": "daily.close"},
        lookback=5,
        category="behavioral",
        aliases=("NP_SENT_DIV",),
        description="High sentiment z-score (> 1) paired with muted 5d return (< 2%).",
    ),
    _spec(
        "news_price_vol_mismatch",
        _news_price_vol_mismatch,
        {"volume": "news.volume", "close": "daily.close"},
        lookback=20,
        category="behavioral",
        aliases=("NP_VOL_MISMATCH",),
        description="News volume burst (> 2x) paired with muted 3d return (< 3%).",
    ),
    _spec(
        "news_quality_score",
        _news_quality_score,
        {
            "source_count": "news.source_count",
            "sentiment_mean": "news.sentiment_mean",
            "sentiment_std": "news.sentiment_std",
            "volume": "news.volume",
        },
        lookback=20,
        category="sentiment",
        aliases=("NEWS_QUALITY",),
        description="Composite news quality score (source diversity, consensus, freshness).",
    ),
    _spec(
        "news_risk_score",
        _news_risk_score,
        {
            "sentiment_mean": "news.sentiment_mean",
            "sentiment_std": "news.sentiment_std",
            "positive_ratio": "news.positive_ratio",
            "sentiment_zscore": "news.sentiment_zscore",
        },
        lookback=0,
        category="sentiment",
        aliases=("NEWS_RISK",),
        description="Composite news risk score (negative strength, extreme z-score, dispersion).",
    ),
    _spec(
        "news_sentiment_acceleration_10d",
        _news_sentiment_acceleration_10d,
        {"sentiment_mean": "news.sentiment_mean"},
        lookback=10,
        category="sentiment",
        aliases=("NEWS_SENT_ACCEL",),
        description="News sentiment acceleration (5d - 10d mean).",
    ),
    _spec(
        "news_sentiment_consensus",
        _news_sentiment_consensus,
        {
            "sentiment_std": "news.sentiment_std",
            "sentiment_mean": "news.sentiment_mean",
        },
        lookback=0,
        category="sentiment",
        aliases=("NEWS_SENT_CONSENSUS",),
        description="News sentiment consensus: |sentiment_mean| / (sentiment_std + 1e-6).",
    ),
    _spec(
        "news_sentiment_dispersion",
        _news_sentiment_dispersion,
        {
            "sentiment_std": "news.sentiment_std",
            "sentiment_mean": "news.sentiment_mean",
        },
        lookback=0,
        category="sentiment",
        aliases=("NEWS_SENT_DISP",),
        description="News sentiment dispersion: sentiment_std / (|sentiment_mean| + 1).",
    ),
    _spec(
        "news_sentiment_extreme",
        _news_sentiment_extreme,
        {"sentiment_zscore": "news.sentiment_zscore"},
        lookback=0,
        category="sentiment",
        aliases=("NEWS_SENT_EXTREME",),
        description="Extreme news sentiment z-score (|z| > 2).",
    ),
    _spec(
        "news_sentiment_reversal_5d",
        _news_sentiment_reversal_5d,
        {"sentiment_mean": "news.sentiment_mean"},
        lookback=10,
        category="sentiment",
        aliases=("NEWS_SENT_REV_5D",),
        description="5-day second-difference news sentiment reversal.",
    ),
    _spec(
        "news_sentiment_skew_proxy",
        _news_sentiment_skew_proxy,
        {
            "sentiment_mean": "news.sentiment_mean",
            "sentiment_std": "news.sentiment_std",
        },
        lookback=0,
        category="sentiment",
        aliases=("NEWS_SENT_SKEW",),
        description="News sentiment skew proxy: sentiment_mean / (sentiment_std + 1e-6).",
    ),
    _spec(
        "news_source_count_trend",
        _news_source_count_trend,
        {"source_count": "news.source_count"},
        lookback=20,
        category="sentiment",
        aliases=("NEWS_SRC_CNT_TREND",),
        description="News source count trend (5d - 20d mean).",
    ),
    _spec(
        "news_volume",
        _passthrough,
        {"value": "news.volume"},
        lookback=0,
        category="sentiment",
        aliases=("NEWS_VOLUME",),
        description="Daily stock news mention count.",
    ),
    _spec(
        "news_volume_acceleration",
        _news_volume_acceleration,
        {"volume": "news.volume"},
        lookback=15,
        category="sentiment",
        aliases=("NEWS_VOL_ACCEL",),
        description="Second difference of 5-day rolling news volume mean.",
    ),
    _spec(
        "news_volume_decay",
        _news_volume_decay,
        {"volume": "news.volume"},
        lookback=5,
        category="sentiment",
        aliases=("NEWS_VOL_DECAY",),
        description="News volume decay ratio: volume / (5d mean + 1e-6).",
    ),
    _spec(
        "trailing_event_composite_30d",
        _trailing_event_composite_30d,
        {
            "sentiment_mean": "news.sentiment_mean",
            "volume": "news.volume",
            "positive_ratio": "news.positive_ratio",
        },
        lookback=30,
        category="sentiment",
        aliases=("TRAIL_EVT_30D",),
        description="30-day rolling mean of volume- and positivity-weighted sentiment.",
    ),
    _spec(
        "trailing_event_composite_60d",
        _trailing_event_composite_60d,
        {
            "sentiment_mean": "news.sentiment_mean",
            "volume": "news.volume",
            "positive_ratio": "news.positive_ratio",
        },
        lookback=60,
        category="sentiment",
        aliases=("TRAIL_EVT_60D",),
        description="60-day rolling mean of volume- and positivity-weighted sentiment.",
    ),
)


# ===========================================================================
# 8. news_v2_factors.py (42)
# ===========================================================================


def _evt_earnings_signal(sentiment_zscore: pd.DataFrame) -> pd.DataFrame:
    z = _arr(sentiment_zscore)
    return _wrap(np.abs(z - _shift_2d(z, 5)), sentiment_zscore)


def _evt_restructuring_signal(
    volume: pd.DataFrame, sentiment_std: pd.DataFrame
) -> pd.DataFrame:
    burst = _burst_20d(_arr(volume), eps=0.0, default=0.0)
    std = _arr(sentiment_std)
    return _wrap(np.where((burst > 2.0) & (std > 0.5), burst * std, 0.0), volume)


def _evt_dividend_signal(positive_ratio: pd.DataFrame) -> pd.DataFrame:
    pr = _arr(positive_ratio)
    diff = _rolling_mean_2d(pr, 5, 2) - _rolling_mean_2d(pr, 20, 5)
    return _wrap(np.where(diff > 0.1, diff, 0.0), positive_ratio)


def _evt_contract_signal(
    sentiment_mean: pd.DataFrame, volume: pd.DataFrame
) -> pd.DataFrame:
    sm = _arr(sentiment_mean)
    sm5 = _shift_2d(sm, 5)
    burst = _burst_20d(_arr(volume), eps=0.0, default=0.0)
    res = np.where((burst > 1.5) & (burst < 3.0) & (sm > sm5), sm - sm5, 0.0)
    return _wrap(res, sentiment_mean)


def _evt_rating_signal(
    sentiment_zscore: pd.DataFrame, positive_ratio: pd.DataFrame
) -> pd.DataFrame:
    z = _arr(sentiment_zscore)
    pr = _arr(positive_ratio)
    z5 = _shift_2d(z, 5)
    pr5 = _shift_2d(pr, 5)
    res = np.where((z > z5) & (pr > pr5), (z - z5) + (pr - pr5), 0.0)
    return _wrap(res, sentiment_zscore)


def _evt_insider_signal(
    sentiment_mean: pd.DataFrame, volume: pd.DataFrame
) -> pd.DataFrame:
    sm = _arr(sentiment_mean)
    sm5 = _shift_2d(sm, 5)
    burst = _burst_20d(_arr(volume), eps=0.0, default=0.0)
    res = np.where((burst > 2.0) & (sm < sm5 - 0.5), (sm5 - sm) * burst, 0.0)
    return _wrap(res, sentiment_mean)


def _evt_regulatory_signal(
    positive_ratio: pd.DataFrame, sentiment_zscore: pd.DataFrame
) -> pd.DataFrame:
    pr = _arr(positive_ratio)
    z = _arr(sentiment_zscore)
    pr5 = _shift_2d(pr, 5)
    res = np.where((pr < pr5 - 0.2) & (z < -1.0), np.abs(z) * (pr5 - pr), 0.0)
    return _wrap(res, positive_ratio)


def _evt_policy_signal(
    positive_ratio: pd.DataFrame, volume: pd.DataFrame
) -> pd.DataFrame:
    pr = _arr(positive_ratio)
    pr20 = _rolling_mean_2d(pr, 20, 5)
    burst = _burst_20d(_arr(volume), eps=0.0, default=0.0)
    res = np.where((burst > 1.5) & (pr > pr20), burst * (pr - pr20), 0.0)
    return _wrap(res, positive_ratio)


def _evt_capital_raising_signal(
    volume: pd.DataFrame, sentiment_std: pd.DataFrame
) -> pd.DataFrame:
    burst = _burst_20d(_arr(volume), eps=0.0, default=0.0)
    std = _arr(sentiment_std)
    # Cross-sectional causal 75th percentile (replaces non-causal full-panel percentile)
    q75 = _cs_nanpercentile_2d(std, 75.0)
    res = np.where((burst > 1.5) & (std > q75), burst * std, 0.0)
    return _wrap(res, volume)


def _evt_negative_composite(
    sentiment_mean: pd.DataFrame,
    volume: pd.DataFrame,
    positive_ratio: pd.DataFrame,
    sentiment_zscore: pd.DataFrame,
) -> pd.DataFrame:
    sm = _arr(sentiment_mean)
    pr = _arr(positive_ratio)
    z = _arr(sentiment_zscore)
    burst = _burst_20d(_arr(volume), eps=0.0, default=0.0)
    pr5 = _shift_2d(pr, 5)
    res = (
        np.where((pr < pr5 - 0.2) & (z < -1.0), np.abs(z), 0.0) * 0.5
        + np.where((burst > 2.0) & (sm < 0.0), np.abs(sm), 0.0) * 0.3
        + np.where(z < -1.5, np.abs(z), 0.0) * 0.2
    )
    return _wrap(res, sentiment_mean)


def _announce_pos_trend(positive_ratio: pd.DataFrame) -> pd.DataFrame:
    return _wrap(_rolling_mean_2d(_arr(positive_ratio), 10, 3), positive_ratio)


def _announce_neg_burst(positive_ratio: pd.DataFrame) -> pd.DataFrame:
    neg = 1.0 - _arr(positive_ratio)
    m5 = _rolling_mean_2d(neg, 5, 2)
    s5 = _rolling_std_2d(neg, 5, 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(s5 > 1e-8, (neg - m5) / s5, 0.0)
    return _wrap(z, positive_ratio)


def _analyst_target_disp(target_price: pd.DataFrame) -> pd.DataFrame:
    tp = _arr(target_price)
    m = _rolling_mean_2d(tp, 60, 10)
    s = _rolling_std_2d(tp, 60, 10)
    with np.errstate(divide="ignore", invalid="ignore"):
        res = np.where(m > 0.0, s / (m + 1e-8), 0.0)
    return _wrap(res, target_price)


def _analyst_target_rev(target_price: pd.DataFrame) -> pd.DataFrame:
    tp = _arr(target_price)
    m30 = _rolling_mean_2d(tp, 30, 5)
    m60 = _rolling_mean_2d(tp, 60, 10)
    with np.errstate(divide="ignore", invalid="ignore"):
        res = np.where(m60 > 0.0, m30 / (m60 + 1e-8) - 1.0, 0.0)
    return _wrap(res, target_price)


def _policy_ind_benefit(
    volume: pd.DataFrame, positive_ratio: pd.DataFrame, sentiment_mean: pd.DataFrame
) -> pd.DataFrame:
    v = _arr(volume)
    pr = _arr(positive_ratio)
    sm = _arr(sentiment_mean)
    cov = np.where(v > 0.0, _safe_log1p(v) * pr, 0.0)
    res = np.where((cov > 0.0) & (sm != 0.0), cov * sm, 0.0)
    return _wrap(res, sentiment_mean)


def _policy_ind_momentum(sentiment_mean: pd.DataFrame) -> pd.DataFrame:
    m20 = _rolling_mean_2d(_arr(sentiment_mean), 20, 5)
    return _wrap(m20 - _shift_2d(m20, 10), sentiment_mean)


def _policy_first_mention(sentiment_zscore: pd.DataFrame) -> pd.DataFrame:
    z = _arr(sentiment_zscore)
    z10 = _shift_2d(z, 10)
    return _wrap(np.where((z > 0.5) & (z10 <= 0.05), z, 0.0), sentiment_zscore)


def _ind_leading(
    sentiment_zscore: pd.DataFrame, positive_ratio: pd.DataFrame
) -> pd.DataFrame:
    z = _arr(sentiment_zscore)
    pr = _arr(positive_ratio)
    return _wrap(np.where((pr > 0.0) & (z != 0.0), z * pr, 0.0), sentiment_zscore)


def _ind_concept_cross(
    volume: pd.DataFrame, positive_ratio: pd.DataFrame
) -> pd.DataFrame:
    v = _arr(volume)
    pr = _arr(positive_ratio)
    return _wrap(np.where((v > 0.0) & (pr > 0.0), _safe_log1p(v) * pr, 0.0), volume)


def _ind_pos_heat(positive_ratio: pd.DataFrame, volume: pd.DataFrame) -> pd.DataFrame:
    pr = _arr(positive_ratio)
    v = _arr(volume)
    return _wrap(np.where((pr > 0.0) & (v > 0.0), pr * _safe_log1p(v), 0.0), volume)


def _news_consensus_v2(
    sentiment_std: pd.DataFrame, sentiment_mean: pd.DataFrame
) -> pd.DataFrame:
    std = _arr(sentiment_std)
    sm = _arr(sentiment_mean)
    with np.errstate(divide="ignore", invalid="ignore"):
        res = np.where(std > 1e-8, np.abs(sm) / (std + 1e-6), 0.0)
    return _wrap(res, sentiment_std)


def _news_vol_decay_v2(volume: pd.DataFrame) -> pd.DataFrame:
    v = _arr(volume)
    m5 = _rolling_mean_2d(v, 5, 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        res = np.where(m5 > 0.0, v / m5, 0.0)
    return _wrap(res, volume)


def _np_vol_mismatch_v2(volume: pd.DataFrame, close: pd.DataFrame) -> pd.DataFrame:
    v = _arr(volume)
    r3 = _ret_nd(_arr(close), 3, 0.0)
    burst = _burst_20d(v, eps=0.0, default=1.0)
    return _wrap(np.where((burst > 2.0) & (r3 < 0.03), r3, 0.0), close)


def _np_good_priced_v2(
    positive_ratio: pd.DataFrame, close: pd.DataFrame
) -> pd.DataFrame:
    m30 = _rolling_mean_2d(_arr(positive_ratio), 30, 5)
    r5 = _ret_nd(_arr(close), 5, 0.0)
    return _wrap(np.where((m30 > 0.3) & (np.abs(r5) < 0.01), -1.0, 0.0), close)


def _np_bad_priced_v2(
    positive_ratio: pd.DataFrame, close: pd.DataFrame
) -> pd.DataFrame:
    n30 = 1.0 - _rolling_mean_2d(_arr(positive_ratio), 30, 5)
    r5 = _ret_nd(_arr(close), 5, 0.0)
    return _wrap(np.where((n30 > 0.3) & (r5 > -0.01), 1.0, 0.0), close)


def _evt_decay_v2(sentiment_mean: pd.DataFrame) -> pd.DataFrame:
    sm = _arr(sentiment_mean)
    s5 = _rolling_std_2d(sm, 5, 2)
    s20 = _rolling_std_2d(sm, 20, 5)
    with np.errstate(divide="ignore", invalid="ignore"):
        res = np.where(s20 > 1e-8, s5 / s20, 1.0)
    return _wrap(res, sentiment_mean)


def _mcomposite_score(
    sentiment_zscore: pd.DataFrame,
    volume: pd.DataFrame,
    positive_ratio: pd.DataFrame,
    source_count: pd.DataFrame,
    sentiment_mean: pd.DataFrame,
) -> pd.DataFrame:
    z = _arr(sentiment_zscore)
    v = _arr(volume)
    pr = _arr(positive_ratio)
    sc = _arr(source_count)
    sm = _arr(sentiment_mean)
    burst = _burst_20d(v, eps=0.0, default=0.0)
    sm_std = _rolling_std_2d(sm, 20, 5)
    with np.errstate(divide="ignore", invalid="ignore"):
        fresh = np.where(sm_std > 1e-8, 1.0 / (sm_std + 1e-8), 0.0)
    score = (
        np.clip(z, -3.0, 3.0) * 0.30
        + np.clip(burst / 5.0, 0.0, 1.0) * 0.25
        + np.clip(fresh / 2.0, 0.0, 1.0) * 0.15
        + pr * 0.15
        + np.clip(_safe_log1p(sc) / 2.0, 0.0, 1.0) * 0.15
    )
    return _wrap(score, sentiment_mean)


_NEWS_V2_SPECS = (
    _spec(
        "analyst_target_disp",
        _analyst_target_disp,
        {"target_price": "analyst.target_price"},
        lookback=60,
        category="sentiment",
        aliases=("ANALYST_TARGET_DISP",),
        description="60-day analyst target price dispersion (min_periods=10).",
    ),
    _spec(
        "analyst_target_rev",
        _analyst_target_rev,
        {"target_price": "analyst.target_price"},
        lookback=60,
        category="sentiment",
        aliases=("ANALYST_TARGET_REV",),
        description="Analyst target price revision (30d/60d mean - 1, min_periods=10).",
    ),
    _spec(
        "announce_good_bad_ratio",
        _announcement_good_bad_ratio,
        {"positive_ratio": "news.positive_ratio"},
        lookback=0,
        category="sentiment",
        aliases=("ANN_GB",),
        description="Announcement good/bad ratio proxy.",
    ),
    _spec(
        "announce_neg_burst",
        _announce_neg_burst,
        {"positive_ratio": "news.positive_ratio"},
        lookback=5,
        category="sentiment",
        aliases=("ANNOUNCE_NEG_BURST",),
        description="5-day rolling z-score of negative announcement ratio.",
    ),
    _spec(
        "announce_pos_trend",
        _announce_pos_trend,
        {"positive_ratio": "news.positive_ratio"},
        lookback=10,
        category="sentiment",
        aliases=("ANN_POS_TREND",),
        description="10-day rolling mean of positive announcement ratio.",
    ),
    _spec(
        "evt_capital_raising_signal",
        _evt_capital_raising_signal,
        {"volume": "news.volume", "sentiment_std": "news.sentiment_std"},
        lookback=20,
        category="sentiment",
        aliases=("EVT_CAP",),
        description="Capital raising event proxy: volume burst > 1.5x and top-quartile dispersion.",
    ),
    _spec(
        "evt_contract_signal",
        _evt_contract_signal,
        {"sentiment_mean": "news.sentiment_mean", "volume": "news.volume"},
        lookback=20,
        category="sentiment",
        aliases=("EVT_CONTRACT",),
        description="Contract event proxy: moderate burst (1.5-3x) with 5d sentiment jump.",
    ),
    _spec(
        "evt_decay",
        _evt_decay_v2,
        {"sentiment_mean": "news.sentiment_mean"},
        lookback=20,
        category="sentiment",
        aliases=("EVT_DECAY",),
        description="Event decay ratio: 5d / 20d sentiment volatility.",
    ),
    _spec(
        "evt_dividend_signal",
        _evt_dividend_signal,
        {"positive_ratio": "news.positive_ratio"},
        lookback=20,
        category="sentiment",
        aliases=("EVT_DIV",),
        description="Dividend event proxy: positive ratio 5d - 20d jump > 0.1.",
    ),
    _spec(
        "evt_drift_20d",
        _event_drift_20d,
        {"sentiment_mean": "news.sentiment_mean", "close": "daily.close"},
        lookback=20,
        category="behavioral",
        aliases=("EVT_DRIFT_20D",),
        description="20-day post-event return drift.",
    ),
    _spec(
        "evt_drift_5d",
        _event_drift_5d,
        {"sentiment_mean": "news.sentiment_mean", "close": "daily.close"},
        lookback=5,
        category="behavioral",
        aliases=("EVT_DRIFT_5D",),
        description="5-day post-event return drift.",
    ),
    _spec(
        "evt_earnings_signal",
        _evt_earnings_signal,
        {"sentiment_zscore": "news.sentiment_zscore"},
        lookback=5,
        category="sentiment",
        aliases=("EVT_EARN",),
        description="Earnings event proxy: 5-day absolute change in sentiment z-score.",
    ),
    _spec(
        "evt_insider_signal",
        _evt_insider_signal,
        {"sentiment_mean": "news.sentiment_mean", "volume": "news.volume"},
        lookback=20,
        category="behavioral",
        aliases=("EVT_INSIDER",),
        description="Insider event proxy: sharp sentiment drop paired with > 2x volume burst.",
    ),
    _spec(
        "evt_negative_composite",
        _evt_negative_composite,
        {
            "sentiment_mean": "news.sentiment_mean",
            "volume": "news.volume",
            "positive_ratio": "news.positive_ratio",
            "sentiment_zscore": "news.sentiment_zscore",
        },
        lookback=20,
        category="sentiment",
        aliases=("EVT_NEG",),
        description="Weighted negative event composite (regulatory, insider, extreme negative).",
    ),
    _spec(
        "evt_policy_signal",
        _evt_policy_signal,
        {"positive_ratio": "news.positive_ratio", "volume": "news.volume"},
        lookback=20,
        category="sentiment",
        aliases=("EVT_POLICY",),
        description="Policy event proxy: volume burst > 1.5x with above-20d positive ratio.",
    ),
    _spec(
        "evt_rating_signal",
        _evt_rating_signal,
        {
            "sentiment_zscore": "news.sentiment_zscore",
            "positive_ratio": "news.positive_ratio",
        },
        lookback=5,
        category="sentiment",
        aliases=("EVT_RATING",),
        description="Rating event proxy: simultaneous 5d rise in sentiment z-score and positive ratio.",
    ),
    _spec(
        "evt_regulatory_signal",
        _evt_regulatory_signal,
        {
            "positive_ratio": "news.positive_ratio",
            "sentiment_zscore": "news.sentiment_zscore",
        },
        lookback=5,
        category="sentiment",
        aliases=("EVT_REGU",),
        description="Regulatory penalty proxy: sharp 5d positive ratio drop with z-score < -1.",
    ),
    _spec(
        "evt_restructuring_signal",
        _evt_restructuring_signal,
        {"volume": "news.volume", "sentiment_std": "news.sentiment_std"},
        lookback=20,
        category="sentiment",
        aliases=("EVT_RESTR",),
        description="Restructuring event proxy: volume burst > 2x with high sentiment dispersion.",
    ),
    _spec(
        "ind_concept_cross",
        _ind_concept_cross,
        {"volume": "news.volume", "positive_ratio": "news.positive_ratio"},
        lookback=0,
        category="sentiment",
        aliases=("IND_CONCEPT_CROSS",),
        description="Industry/concept cross heat proxy: log1p(volume) * positive_ratio.",
    ),
    _spec(
        "ind_heat_rank_change",
        _news_volume_momentum,
        {"volume": "news.volume"},
        lookback=20,
        category="sentiment",
        aliases=("IND_HEAT_CHG",),
        description="News heat rank change proxy: 5d - 20d rolling volume mean.",
    ),
    _spec(
        "ind_leading",
        _ind_leading,
        {
            "sentiment_zscore": "news.sentiment_zscore",
            "positive_ratio": "news.positive_ratio",
        },
        lookback=0,
        category="sentiment",
        aliases=("IND_LEADING",),
        description="Leading sentiment proxy: sentiment_zscore * positive_ratio.",
    ),
    _spec(
        "ind_pos_heat",
        _ind_pos_heat,
        {"positive_ratio": "news.positive_ratio", "volume": "news.volume"},
        lookback=0,
        category="sentiment",
        aliases=("IND_POS_HEAT",),
        description="Positive heat proxy: positive_ratio * log1p(volume).",
    ),
    _spec(
        "mcomposite_score",
        _mcomposite_score,
        {
            "sentiment_zscore": "news.sentiment_zscore",
            "volume": "news.volume",
            "positive_ratio": "news.positive_ratio",
            "source_count": "news.source_count",
            "sentiment_mean": "news.sentiment_mean",
        },
        lookback=20,
        category="sentiment",
        aliases=("MCOMP",),
        description="Multi-factor composite news score.",
    ),
    _spec(
        "news_acceleration",
        _news_sentiment_acceleration_10d,
        {"sentiment_mean": "news.sentiment_mean"},
        lookback=10,
        category="sentiment",
        aliases=("ACCEL",),
        description="News sentiment acceleration (5d - 10d mean).",
    ),
    _spec(
        "news_consensus",
        _news_consensus_v2,
        {
            "sentiment_std": "news.sentiment_std",
            "sentiment_mean": "news.sentiment_mean",
        },
        lookback=0,
        category="sentiment",
        aliases=("CONS",),
        description="News sentiment consensus (v2).",
    ),
    _spec(
        "news_dispersion",
        _news_sentiment_dispersion,
        {
            "sentiment_std": "news.sentiment_std",
            "sentiment_mean": "news.sentiment_mean",
        },
        lookback=0,
        category="sentiment",
        aliases=("DISP",),
        description="News sentiment dispersion (v2).",
    ),
    _spec(
        "news_extreme",
        _news_sentiment_extreme,
        {"sentiment_zscore": "news.sentiment_zscore"},
        lookback=0,
        category="sentiment",
        aliases=("EXTREME",),
        description="Extreme news sentiment z-score (|z| > 2).",
    ),
    _spec(
        "news_reversal_5d",
        _news_sentiment_reversal_5d,
        {"sentiment_mean": "news.sentiment_mean"},
        lookback=10,
        category="sentiment",
        aliases=("REV5D",),
        description="5-day second-difference news sentiment reversal.",
    ),
    _spec(
        "news_skew_proxy",
        _news_sentiment_skew_proxy,
        {
            "sentiment_mean": "news.sentiment_mean",
            "sentiment_std": "news.sentiment_std",
        },
        lookback=0,
        category="sentiment",
        aliases=("SKEW",),
        description="News sentiment skew proxy (v2).",
    ),
    _spec(
        "news_src_cnt_trend",
        _news_source_count_trend,
        {"source_count": "news.source_count"},
        lookback=20,
        category="sentiment",
        aliases=("NEWS_SRC_CNT_TREND",),
        description="News source count trend (5d - 20d mean).",
    ),
    _spec(
        "news_vol_accel",
        _news_volume_acceleration,
        {"volume": "news.volume"},
        lookback=15,
        category="sentiment",
        aliases=("NEWS_VOL_ACCEL",),
        description="Second difference of 5-day rolling news volume mean.",
    ),
    _spec(
        "news_vol_decay",
        _news_vol_decay_v2,
        {"volume": "news.volume"},
        lookback=5,
        category="sentiment",
        aliases=("NEWS_VOL_DECAY",),
        description="News volume decay ratio: volume / 5d mean.",
    ),
    _spec(
        "np_bad_priced",
        _np_bad_priced_v2,
        {"positive_ratio": "news.positive_ratio", "close": "daily.close"},
        lookback=30,
        category="behavioral",
        aliases=("NP_BAD_PRICED",),
        description="Bad-news-exhausted signal (30d neg > 0.3, 5d return > -1%).",
    ),
    _spec(
        "np_good_priced",
        _np_good_priced_v2,
        {"positive_ratio": "news.positive_ratio", "close": "daily.close"},
        lookback=30,
        category="behavioral",
        aliases=("NP_GOOD_PRICED",),
        description="Good-news-priced-in warning (30d pos > 0.3, |5d ret| < 1%).",
    ),
    _spec(
        "np_heat_mismatch",
        _news_price_heat_mismatch,
        {"volume": "news.volume", "close": "daily.close"},
        lookback=20,
        category="behavioral",
        aliases=("NP_HEAT_MISMATCH",),
        description="News heat rising while 5d price drops > 2%.",
    ),
    _spec(
        "np_sent_divergence",
        _news_price_sent_divergence,
        {"sentiment_zscore": "news.sentiment_zscore", "close": "daily.close"},
        lookback=5,
        category="behavioral",
        aliases=("NP_SENT",),
        description="High sentiment z-score (> 1) with muted 5d return (< 2%).",
    ),
    _spec(
        "np_vol_mismatch",
        _np_vol_mismatch_v2,
        {"volume": "news.volume", "close": "daily.close"},
        lookback=20,
        category="behavioral",
        aliases=("NP_VOL_MISMATCH",),
        description="News volume burst (> 2x) with muted 3d return (< 3%).",
    ),
    _spec(
        "policy_first_mention",
        _policy_first_mention,
        {"sentiment_zscore": "news.sentiment_zscore"},
        lookback=10,
        category="sentiment",
        aliases=("POLICY_FIRST_MENTION",),
        description="Policy first-mention proxy: sentiment z-score inflecting from <= 0.05 to > 0.5.",
    ),
    _spec(
        "policy_ind_benefit",
        _policy_ind_benefit,
        {
            "volume": "news.volume",
            "positive_ratio": "news.positive_ratio",
            "sentiment_mean": "news.sentiment_mean",
        },
        lookback=0,
        category="sentiment",
        aliases=("POLICY_IND_BENEFIT",),
        description="Policy beneficiary proxy: log1p(volume) * positive_ratio * sentiment_mean.",
    ),
    _spec(
        "policy_ind_momentum",
        _policy_ind_momentum,
        {"sentiment_mean": "news.sentiment_mean"},
        lookback=30,
        category="sentiment",
        aliases=("POL_IND_MOM",),
        description="10-day change in 20-day rolling sentiment mean.",
    ),
    _spec(
        "trail_evt_30d",
        _trailing_event_composite_30d,
        {
            "sentiment_mean": "news.sentiment_mean",
            "volume": "news.volume",
            "positive_ratio": "news.positive_ratio",
        },
        lookback=30,
        category="sentiment",
        aliases=("TRAIL_EVT_30D",),
        description="30-day trailing event composite.",
    ),
    _spec(
        "trail_evt_60d",
        _trailing_event_composite_60d,
        {
            "sentiment_mean": "news.sentiment_mean",
            "volume": "news.volume",
            "positive_ratio": "news.positive_ratio",
        },
        lookback=60,
        category="sentiment",
        aliases=("TRAIL_EVT_60D",),
        description="60-day trailing event composite.",
    ),
)


# ===========================================================================
# 9. ai_gen_factors.py (28)
# ===========================================================================

_AI_GEN_TABLE: tuple[tuple[str, str, str, str], ...] = (
    # Earnings gap / surprise
    ("ai_earn_continuation", "llm.ai_earn_continuation", "custom", "AI earnings gap continuation probability score."),
    ("ai_earn_grade_id", "llm.ai_earn_grade_id", "custom", "AI earnings gap continuation grade ID."),
    ("ai_earn_surprise", "llm.ai_earn_surprise", "custom", "AI earnings FY0 surprise magnitude."),
    ("ai_earn_undertraded", "llm.ai_earn_undertraded", "custom", "AI earnings gap undertraded score."),
    # Flow microstructure
    ("ai_flow_crowding_risk", "llm.ai_flow_crowding_risk", "behavioral", "AI flow microstructure crowding risk (negative factor)."),
    ("ai_flow_fragility_risk", "llm.ai_flow_fragility_risk", "behavioral", "AI flow microstructure fragility risk (negative factor)."),
    ("ai_flow_quality", "llm.ai_flow_quality", "behavioral", "AI flow microstructure quality score."),
    ("ai_flow_regime_id", "llm.ai_flow_regime_id", "behavioral", "AI flow microstructure regime ID."),
    ("ai_flow_source_quality", "llm.ai_flow_source_quality", "behavioral", "AI flow source quality score."),
    ("ai_flow_stability", "llm.ai_flow_stability", "behavioral", "AI flow stability score."),
    ("ai_flow_structure_health", "llm.ai_flow_structure_health", "behavioral", "AI flow structure health score."),
    # Fundamental forensics
    ("ai_foren_band_id", "llm.ai_foren_band_id", "custom", "AI forensics fragility risk band ID (negative factor)."),
    ("ai_foren_fq", "llm.ai_foren_fq", "custom", "AI forensics financial quality sub-score."),
    ("ai_foren_fragility", "llm.ai_foren_fragility", "custom", "AI forensics overall fragility score (negative factor)."),
    ("ai_foren_goodwill_risk", "llm.ai_foren_goodwill_risk", "custom", "AI forensics goodwill impairment risk (negative factor)."),
    ("ai_foren_gv", "llm.ai_foren_gv", "custom", "AI forensics governance sub-score."),
    ("ai_foren_ocf_risk", "llm.ai_foren_ocf_risk", "custom", "AI forensics OCF-to-NI cash flow risk (negative factor)."),
    ("ai_foren_pledge_risk", "llm.ai_foren_pledge_risk", "custom", "AI forensics share pledge risk (negative factor)."),
    ("ai_foren_receivables_risk", "llm.ai_foren_receivables_risk", "custom", "AI forensics receivables risk (negative factor)."),
    # Market regime lab
    ("ai_reg_confidence", "llm.ai_reg_confidence", "custom", "AI market regime state confidence."),
    ("ai_reg_earnings_prob", "llm.ai_reg_earnings_prob", "custom", "AI earnings-driven market regime probability."),
    ("ai_reg_liquidity_prob", "llm.ai_reg_liquidity_prob", "custom", "AI liquidity-driven market regime probability."),
    ("ai_reg_policy_prob", "llm.ai_reg_policy_prob", "custom", "AI policy-driven market regime probability."),
    ("ai_reg_riskoff_prob", "llm.ai_reg_riskoff_prob", "custom", "AI risk-off market regime probability."),
    ("ai_reg_shock_prob", "llm.ai_reg_shock_prob", "custom", "AI shock-transition market regime probability."),
    ("ai_reg_state_id", "llm.ai_reg_state_id", "custom", "AI market regime state ID."),
    # AI valuation
    ("ai_val_confidence", "llm.ai_val_confidence", "custom", "AI intrinsic valuation confidence score."),
    ("ai_val_upside_pct", "llm.ai_val_upside_pct", "custom", "AI intrinsic valuation upside percentage."),
)

_AI_GEN_SPECS = tuple(
    _spec(
        name=name,
        fn=_passthrough,
        inputs={"value": input_key},
        lookback=0,
        category=cat,
        aliases=(),
        description=desc,
    )
    for name, input_key, cat, desc in _AI_GEN_TABLE
)


# ===========================================================================
# Module export
# ===========================================================================

_NEWS_AI_LLM_BATCH3_FACTORS: tuple[FactorSpec, ...] = (
    _NEWS_V2_SPECS
    + _AI_GEN_SPECS
    + _NEWS_ALPHA_SPECS
    + _NEWS_STRUCTURE_SPECS
    + _NEWS_EVENT_SPECS
    + _NEWS_CORE_SPECS
    + _SECTOR_NEWS_SPECS
    + _LLM_SPECS
    + _NEWS_SENTIMENT_SPECS
)

__all__ = ["_NEWS_AI_LLM_BATCH3_FACTORS"]
