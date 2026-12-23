"""Batch 3 pure PIT sector, fund-flow, event, dragon-tiger, ESG, shareholder & analyst factor specs.

Implements all 129 canonical FactorSpecs from bucket ``6a_sector_flow_event`` as pure,
strictly causal 2D NumPy panel functions with zero local I/O, zero pandas rolling/ewm
calls, and strict point-in-time (PIT) truncation invariance.
"""

from __future__ import annotations

from collections.abc import Callable
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import pandas as pd

from ..model import FactorSpec
from ._panel_ops import _row_chunk_size


# ---------------------------------------------------------------------------
# Pure 2D NumPy strictly causal panel primitives
# ---------------------------------------------------------------------------


def _to_f64(frame: pd.DataFrame) -> np.ndarray:
    return frame.to_numpy(dtype=np.float64, copy=False)


def _wrap(arr: np.ndarray, ref: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(arr, index=ref.index, columns=ref.columns)


def _safe_div_arr(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        valid = np.isfinite(a) & np.isfinite(b) & (np.abs(b) > eps)
        out = np.full(np.broadcast_shapes(a.shape, b.shape), np.nan, dtype=np.float64)
        np.divide(a, b, out=out, where=valid)
    return out


def _shift_2d(arr: np.ndarray, periods: int) -> np.ndarray:
    n_rows, n_cols = arr.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if periods == 0:
        out[:] = arr
    elif 0 < periods < n_rows:
        out[periods:] = arr[:-periods]
    return out


def _pct_change_2d(arr: np.ndarray, periods: int) -> np.ndarray:
    prev = _shift_2d(arr, periods)
    return _safe_div_arr(arr - prev, prev)


def _window_sum_2d(
    arr: np.ndarray, window: int, min_periods: int | None = None
) -> np.ndarray:
    n_rows, n_cols = arr.shape
    min_p = window if min_periods is None else min_periods
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows == 0 or window <= 0:
        return out
    if n_rows >= window:
        n_win = n_rows - window + 1
        step = _row_chunk_size(n_cols, window, bytes_budget=32 * 1024 * 1024)
        for s0 in range(0, n_win, step):
            s1 = min(s0 + step, n_win)
            win = sliding_window_view(arr[s0 : s1 + window - 1], window, axis=0)
            valid = np.isfinite(win)
            cnt = np.sum(valid, axis=2)
            s = np.sum(np.where(valid, win, 0.0), axis=2)
            out[window - 1 + s0 : window - 1 + s1] = np.where(cnt >= min_p, s, np.nan)
    if min_p < window:
        for t in range(min(window - 1, n_rows)):
            sub = arr[: t + 1]
            valid = np.isfinite(sub)
            cnt = np.sum(valid, axis=0)
            s = np.sum(np.where(valid, sub, 0.0), axis=0)
            out[t] = np.where(cnt >= min_p, s, np.nan)
    return out


def _window_mean_2d(
    arr: np.ndarray, window: int, min_periods: int | None = None
) -> np.ndarray:
    n_rows, n_cols = arr.shape
    min_p = window if min_periods is None else min_periods
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows == 0 or window <= 0:
        return out
    if n_rows >= window:
        n_win = n_rows - window + 1
        step = _row_chunk_size(n_cols, window, bytes_budget=32 * 1024 * 1024)
        with np.errstate(divide="ignore", invalid="ignore"):
            for s0 in range(0, n_win, step):
                s1 = min(s0 + step, n_win)
                win = sliding_window_view(arr[s0 : s1 + window - 1], window, axis=0)
                valid = np.isfinite(win)
                cnt = np.sum(valid, axis=2)
                s = np.sum(np.where(valid, win, 0.0), axis=2)
                out[window - 1 + s0 : window - 1 + s1] = np.where(cnt >= min_p, s / cnt, np.nan)
    if min_p < window:
        for t in range(min(window - 1, n_rows)):
            sub = arr[: t + 1]
            valid = np.isfinite(sub)
            cnt = np.sum(valid, axis=0)
            s = np.sum(np.where(valid, sub, 0.0), axis=0)
            with np.errstate(divide="ignore", invalid="ignore"):
                out[t] = np.where(cnt >= min_p, s / cnt, np.nan)
    return out


def _window_std_2d(
    arr: np.ndarray,
    window: int,
    *,
    ddof: int = 1,
    min_periods: int | None = None,
) -> np.ndarray:
    n_rows, n_cols = arr.shape
    min_p = max(ddof + 1, window if min_periods is None else min_periods)
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows == 0 or window <= ddof:
        return out
    if n_rows >= window:
        n_win = n_rows - window + 1
        step = _row_chunk_size(n_cols, window, bytes_budget=32 * 1024 * 1024)
        with np.errstate(divide="ignore", invalid="ignore"):
            for s0 in range(0, n_win, step):
                s1 = min(s0 + step, n_win)
                win = sliding_window_view(arr[s0 : s1 + window - 1], window, axis=0)
                valid = np.isfinite(win)
                cnt = np.sum(valid, axis=2)
                s = np.sum(np.where(valid, win, 0.0), axis=2)
                mean = np.where(cnt > 0, s / cnt, np.nan)
                diff = np.where(valid, win - mean[:, :, None], 0.0)
                ss = np.sum(diff * diff, axis=2)
                var = np.where(cnt >= min_p, ss / (cnt - ddof), np.nan)
                out[window - 1 + s0 : window - 1 + s1] = np.sqrt(np.maximum(var, 0.0))
    if min_p < window:
        for t in range(min(window - 1, n_rows)):
            sub = arr[: t + 1]
            valid = np.isfinite(sub)
            cnt = np.sum(valid, axis=0)
            s = np.sum(np.where(valid, sub, 0.0), axis=0)
            with np.errstate(divide="ignore", invalid="ignore"):
                mean = np.where(cnt > 0, s / cnt, np.nan)
                diff = np.where(valid, sub - mean[None, :], 0.0)
                ss = np.sum(diff * diff, axis=0)
                var = np.where(cnt >= min_p, ss / (cnt - ddof), np.nan)
                out[t] = np.sqrt(np.maximum(var, 0.0))
    return out


def _window_max_2d(
    arr: np.ndarray, window: int, min_periods: int | None = None
) -> np.ndarray:
    n_rows, n_cols = arr.shape
    min_p = window if min_periods is None else min_periods
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows == 0 or window <= 0:
        return out
    if n_rows >= window:
        n_win = n_rows - window + 1
        step = _row_chunk_size(n_cols, window, bytes_budget=32 * 1024 * 1024)
        for s0 in range(0, n_win, step):
            s1 = min(s0 + step, n_win)
            win = sliding_window_view(arr[s0 : s1 + window - 1], window, axis=0)
            valid = np.isfinite(win)
            cnt = np.sum(valid, axis=2)
            mx = np.max(np.where(valid, win, -np.inf), axis=2)
            out[window - 1 + s0 : window - 1 + s1] = np.where(cnt >= min_p, mx, np.nan)
    if min_p < window:
        for t in range(min(window - 1, n_rows)):
            sub = arr[: t + 1]
            valid = np.isfinite(sub)
            cnt = np.sum(valid, axis=0)
            mx = np.max(np.where(valid, sub, -np.inf), axis=0)
            out[t] = np.where(cnt >= min_p, mx, np.nan)
    return out


def _window_min_2d(
    arr: np.ndarray, window: int, min_periods: int | None = None
) -> np.ndarray:
    n_rows, n_cols = arr.shape
    min_p = window if min_periods is None else min_periods
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows == 0 or window <= 0:
        return out
    if n_rows >= window:
        n_win = n_rows - window + 1
        step = _row_chunk_size(n_cols, window, bytes_budget=32 * 1024 * 1024)
        for s0 in range(0, n_win, step):
            s1 = min(s0 + step, n_win)
            win = sliding_window_view(arr[s0 : s1 + window - 1], window, axis=0)
            valid = np.isfinite(win)
            cnt = np.sum(valid, axis=2)
            mn = np.min(np.where(valid, win, np.inf), axis=2)
            out[window - 1 + s0 : window - 1 + s1] = np.where(cnt >= min_p, mn, np.nan)
    if min_p < window:
        for t in range(min(window - 1, n_rows)):
            sub = arr[: t + 1]
            valid = np.isfinite(sub)
            cnt = np.sum(valid, axis=0)
            mn = np.min(np.where(valid, sub, np.inf), axis=0)
            out[t] = np.where(cnt >= min_p, mn, np.nan)
    return out


def _cs_zscore_2d(arr: np.ndarray) -> np.ndarray:
    valid = np.isfinite(arr)
    cnt = np.sum(valid, axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.sum(np.where(valid, arr, 0.0), axis=1, keepdims=True)
        mean = np.where(cnt > 0, s / cnt, np.nan)
        diff = np.where(valid, arr - mean, 0.0)
        var = np.where(cnt > 1, np.sum(diff * diff, axis=1, keepdims=True) / (cnt - 1.0), np.nan)
        std = np.sqrt(np.maximum(var, 0.0))
        z = np.where(valid, np.where(std > 1e-12, (arr - mean) / std, 0.0), np.nan)
    return z


def _cs_rank_pct_2d(arr: np.ndarray, *, zero_to_one: bool = False) -> np.ndarray:
    """Strictly row-wise cross-sectional average rank."""
    n_rows, n_cols = arr.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    for t in range(n_rows):
        row = arr[t]
        valid = np.isfinite(row)
        n_valid = int(np.sum(valid))
        if n_valid == 0:
            continue
        vals = row[valid]
        order = np.argsort(vals, kind="mergesort")
        sorted_vals = vals[order]
        ranks = np.empty(n_valid, dtype=np.float64)
        i = 0
        while i < n_valid:
            j = i + 1
            while j < n_valid and sorted_vals[j] == sorted_vals[i]:
                j += 1
            avg_rank = 0.5 * (i + 1 + j)
            ranks[order[i:j]] = avg_rank
            i = j
        if zero_to_one:
            if n_valid > 1:
                out[t, valid] = (ranks - 1.0) / (n_valid - 1.0)
            else:
                out[t, valid] = 0.5
        else:
            out[t, valid] = ranks / float(n_valid)
    return out


# ---------------------------------------------------------------------------
# Shenwan L1 industry normalization & strictly row-wise group IDs
# ---------------------------------------------------------------------------


_SHENWAN_L1_SPECS: tuple[tuple[str, str], ...] = (
    ("agriculture_forestry_fishery", "农林牧渔"),
    ("automobile", "汽车"),
    ("banking", "银行"),
    ("building_decoration", "建筑装饰"),
    ("building_materials", "建筑材料"),
    ("chemical", "化工"),
    ("communications", "通信"),
    ("computer", "计算机"),
    ("electronics", "电子"),
    ("environmental_protection", "环保"),
    ("food_beverage", "食品饮料"),
    ("household_appliances", "家用电器"),
    ("light_manufacturing", "轻工制造"),
    ("machinery", "机械设备"),
    ("media", "传媒"),
    ("mining", "采掘"),
    ("national_defense", "国防军工"),
    ("nonbank_finance", "非银金融"),
    ("nonferrous_metals", "有色金属"),
    ("pharmaceutical_biotech", "医药生物"),
    ("power_equipment", "电力设备"),
    ("real_estate", "房地产"),
    ("retail_trade", "商贸零售"),
    ("social_services", "社会服务"),
    ("steel", "钢铁"),
    ("textile_apparel", "纺织服装"),
    ("transportation", "交通运输"),
    ("utilities", "公用事业"),
)

_SHENWAN_CN_TO_IDX: dict[str, int] = {
    cn: idx for idx, (_, cn) in enumerate(_SHENWAN_L1_SPECS)
}
_SHENWAN_EN_TO_IDX: dict[str, int] = {
    en: idx for idx, (en, _) in enumerate(_SHENWAN_L1_SPECS)
}

_CSRC_TO_SHENWAN: dict[str, str] = {
    "货币金融服务": "银行",
    "资本市场服务": "非银金融",
    "其他金融业": "非银金融",
    "保险业": "非银金融",
    "房地产业": "房地产",
    "黑色金属冶炼和压延加工业": "钢铁",
    "有色金属冶炼和压延加工业": "有色金属",
    "化学原料和化学制品制造业": "化工",
    "非金属矿物制品业": "建筑材料",
    "石油、煤炭及其他燃料加工业": "化工",
    "化学纤维制造业": "化工",
    "计算机、通信和其他电子设备制造业": "电子",
    "电气机械和器材制造业": "电力设备",
    "通用设备制造业": "机械设备",
    "专用设备制造业": "机械设备",
    "仪器仪表制造业": "机械设备",
    "金属制品业": "机械设备",
    "铁路、船舶、航空航天和其他运输设备制造业": "国防军工",
    "汽车制造业": "汽车",
    "其他制造业": "机械设备",
    "医药制造业": "医药生物",
    "食品制造业": "食品饮料",
    "酒、饮料和精制茶制造业": "食品饮料",
    "农副食品加工业": "食品饮料",
    "纺织业": "纺织服装",
    "纺织服装、服饰业": "纺织服装",
    "家具制造业": "轻工制造",
    "造纸和纸制品业": "轻工制造",
    "印刷和记录媒介复制业": "轻工制造",
    "文教、工美、体育和娱乐用品制造业": "轻工制造",
    "皮革、毛皮、羽毛及其制品和制鞋业": "纺织服装",
    "橡胶和塑料制品业": "化工",
    "木材加工和木、竹、藤、棕、草制品业": "轻工制造",
    "电力、热力生产和供应业": "公用事业",
    "燃气生产和供应业": "公用事业",
    "水的生产和供应业": "公用事业",
    "废弃资源综合利用业": "环保",
    "金属制品、机械和设备修理业": "机械设备",
    "软件和信息技术服务业": "计算机",
    "互联网和相关服务": "计算机",
    "电信、广播电视和卫星传输服务": "通信",
    "航空运输业": "交通运输",
    "道路运输业": "交通运输",
    "水上运输业": "交通运输",
    "管道运输业": "交通运输",
    "装卸搬运和运输代理业": "交通运输",
    "仓储业": "交通运输",
    "邮政业": "交通运输",
    "批发业": "商贸零售",
    "零售业": "商贸零售",
    "住宿业": "社会服务",
    "餐饮业": "社会服务",
    "商务服务业": "社会服务",
    "研究和试验发展": "社会服务",
    "专业技术服务业": "社会服务",
    "科技推广和应用服务业": "社会服务",
    "水利管理业": "环保",
    "生态保护和环境治理业": "环保",
    "公共设施管理业": "环保",
    "新闻和出版业": "传媒",
    "广播、电视、电影和录音制作业": "传媒",
    "文化艺术业": "传媒",
    "体育": "社会服务",
    "娱乐业": "社会服务",
    "教育": "社会服务",
    "卫生": "社会服务",
    "社会工作": "社会服务",
    "居民服务业": "社会服务",
    "其他服务业": "社会服务",
    "农业": "农林牧渔",
    "林业": "农林牧渔",
    "畜牧业": "农林牧渔",
    "渔业": "农林牧渔",
    "农、林、牧、渔专业及辅助性活动": "农林牧渔",
    "煤炭开采和洗选业": "采掘",
    "石油和天然气开采业": "采掘",
    "黑色金属矿采选业": "采掘",
    "有色金属矿采选业": "采掘",
    "非金属矿采选业": "采掘",
    "开采专业及辅助性活动": "采掘",
    "房屋建筑业": "建筑装饰",
    "土木工程建筑业": "建筑装饰",
    "建筑安装业": "建筑装饰",
    "建筑装饰、装修和其他建筑业": "建筑装饰",
    "综合": "机械设备",
}

_AUDIT_OPINION_MAP: dict[str, float] = {
    "标准无保留意见": 1.0,
    "标准无保留": 1.0,
    "无保留意见": 1.0,
    "无保留": 1.0,
    "保留意见": 0.0,
    "保留": 0.0,
    "否定意见": -1.0,
    "否定": -1.0,
    "无法表示意见": -1.0,
    "无法表示": -1.0,
    "拒绝表示": -1.0,
}


def _normalize_sw_cell(val: object) -> int:
    """Map a single industry label/code to an integer group ID (-1 if missing)."""
    if val is None or (isinstance(val, float) and not np.isfinite(val)):
        return -1
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (float, np.floating)):
        return int(np.floor(abs(float(val)))) % 28
    s = str(val).strip()
    if not s or s.lower() in {"nan", "none", "unknown"}:
        return -1
    if s.endswith("I") and s[:-1] in _SHENWAN_CN_TO_IDX:
        s = s[:-1]
    if s in _SHENWAN_CN_TO_IDX:
        return _SHENWAN_CN_TO_IDX[s]
    mapped = _CSRC_TO_SHENWAN.get(s)
    if mapped is not None:
        return _SHENWAN_CN_TO_IDX[mapped]
    low = s.lower()
    if low in _SHENWAN_EN_TO_IDX:
        return _SHENWAN_EN_TO_IDX[low]
    return hash(s) & 0x7FFFFFFF


def _industry_group_ids(sw_l1: pd.DataFrame) -> np.ndarray:
    """Strictly row-wise mapping of ``industry.sw_l1`` panel to integer group IDs.

    Returns an int64 array of shape ``(T, N)`` where ``-1`` marks missing entries.
    Each row ``t`` depends exclusively on row ``t``, preserving strict PIT invariance.
    """
    raw = sw_l1.to_numpy(copy=False)
    n_rows, n_cols = raw.shape
    out = np.full((n_rows, n_cols), -1, dtype=np.int64)
    if np.issubdtype(raw.dtype, np.integer):
        out[:] = raw.astype(np.int64, copy=False)
        return out
    if np.issubdtype(raw.dtype, np.floating):
        for t in range(n_rows):
            row = raw[t]
            valid = np.isfinite(row)
            if not np.any(valid):
                continue
            vals = row[valid]
            if np.all(np.abs(vals - np.round(vals)) < 1e-9):
                out[t, valid] = np.round(vals).astype(np.int64)
            else:
                # Continuous synthetic float panel: bucket into 4 deterministic sectors
                out[t, valid] = np.floor(np.abs(vals)).astype(np.int64) % 4
        return out
    # String / object / categorical panel: map unique labels once
    flat = raw.ravel()
    codes, uniques = pd.factorize(flat, sort=False)
    lut = np.array([_normalize_sw_cell(u) for u in uniques], dtype=np.int64)
    valid_c = codes >= 0
    out_flat = np.full(flat.shape, -1, dtype=np.int64)
    if len(lut) > 0 and np.any(valid_c):
        out_flat[valid_c] = lut[codes[valid_c]]
    return out_flat.reshape(n_rows, n_cols)


def _group_stat_rowwise(
    values: np.ndarray,
    groups: np.ndarray,
    stat: str,
) -> tuple[np.ndarray, list[dict[int, float]]]:
    """Compute per-industry cross-sectional statistic at each row ``t``.

    Supported ``stat`` values: ``"median"``, ``"mean"``, ``"pos_ratio"``, ``"sum"``.
    Returns ``(stock_mapped_panel, per_row_group_dict_list)``.
    """
    n_rows, n_cols = values.shape
    mapped = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    row_dicts: list[dict[int, float]] = []
    for t in range(n_rows):
        v_row = values[t]
        g_row = groups[t]
        gdict: dict[int, float] = {}
        valid_g = g_row >= 0
        if not np.any(valid_g):
            row_dicts.append(gdict)
            continue
        uniq = np.unique(g_row[valid_g])
        for g in uniq:
            mask = (g_row == g) & np.isfinite(v_row)
            if not np.any(mask):
                continue
            sub = v_row[mask]
            if stat == "median":
                agg = float(np.median(sub))
            elif stat == "mean":
                agg = float(np.mean(sub))
            elif stat == "pos_ratio":
                agg = float(np.mean(sub > 0.0))
            elif stat == "sum":
                agg = float(np.sum(sub))
            else:
                agg = np.nan
            gdict[int(g)] = agg
            mapped[t, g_row == g] = agg
        row_dicts.append(gdict)
    return mapped, row_dicts


def _group_rank_pct_rowwise(
    values: np.ndarray, groups: np.ndarray
) -> np.ndarray:
    """Within-industry cross-sectional percentile rank in ``(0, 1]`` at each row ``t``."""
    n_rows, n_cols = values.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    for t in range(n_rows):
        v_row = values[t]
        g_row = groups[t]
        valid_g = g_row >= 0
        if not np.any(valid_g):
            continue
        for g in np.unique(g_row[valid_g]):
            idx = np.flatnonzero((g_row == g) & np.isfinite(v_row))
            n = idx.size
            if n == 0:
                continue
            vals = v_row[idx]
            order = np.argsort(vals, kind="mergesort")
            svals = vals[order]
            ranks = np.empty(n, dtype=np.float64)
            i = 0
            while i < n:
                j = i + 1
                while j < n and svals[j] == svals[i]:
                    j += 1
                ranks[order[i:j]] = 0.5 * (i + 1 + j)
                i = j
            out[t, idx] = ranks / float(n)
    return out


def _industry_return_rank_panel(
    close: pd.DataFrame, sw_l1: pd.DataFrame, window: int, stat: str = "mean"
) -> np.ndarray:
    """Rank each industry's ``window``-day return cross-sectionally in ``(0, 1]`` and map to stocks."""
    ret = _pct_change_2d(_to_f64(close), window)
    groups = _industry_group_ids(sw_l1)
    _, row_dicts = _group_stat_rowwise(ret, groups, stat=stat)
    n_rows, n_cols = ret.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    for t in range(n_rows):
        gd = row_dicts[t]
        if not gd:
            continue
        keys = list(gd.keys())
        vals = np.array([gd[k] for k in keys], dtype=np.float64)
        valid = np.isfinite(vals)
        n_valid = int(np.sum(valid))
        if n_valid == 0:
            continue
        v_ok = vals[valid]
        k_ok = [keys[i] for i in range(len(keys)) if valid[i]]
        order = np.argsort(v_ok, kind="mergesort")
        svals = v_ok[order]
        ranks = np.empty(n_valid, dtype=np.float64)
        i = 0
        while i < n_valid:
            j = i + 1
            while j < n_valid and svals[j] == svals[i]:
                j += 1
            ranks[order[i:j]] = 0.5 * (i + 1 + j) / float(n_valid)
            i = j
        rank_map = {k_ok[i]: ranks[i] for i in range(n_valid)}
        g_row = groups[t]
        for j_col in range(n_cols):
            g = int(g_row[j_col])
            if g in rank_map:
                out[t, j_col] = rank_map[g]
    return out


# ---------------------------------------------------------------------------
# Spec construction helper
# ---------------------------------------------------------------------------


def _make_spec(
    name: str,
    compute: Callable[..., pd.DataFrame],
    inputs: dict[str, str],
    lookback: int,
    category: str,
    aliases: tuple[str, ...] = (),
    description: str = "",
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
# 1. Industry SW L1 one-hot dummies (28 specs) — industry.py
# ---------------------------------------------------------------------------


def _build_industry_dummy_specs() -> list[FactorSpec]:
    specs: list[FactorSpec] = []
    for idx, (en_name, cn_name) in enumerate(_SHENWAN_L1_SPECS):
        def _compute_dummy(
            sw_l1: pd.DataFrame, _target_idx: int = idx
        ) -> pd.DataFrame:
            raw = sw_l1.to_numpy(copy=False)
            n_rows, n_cols = raw.shape
            if np.issubdtype(raw.dtype, np.integer):
                arr = np.where((raw % 28) == _target_idx, 1.0, 0.0)
                return _wrap(arr, sw_l1)
            if np.issubdtype(raw.dtype, np.floating):
                valid = np.isfinite(raw)
                code = np.where(
                    valid, np.floor(np.abs(np.where(valid, raw, 0.0))).astype(np.int64) % 28, -1
                )
                arr = np.where(code == _target_idx, 1.0, 0.0)
                return _wrap(arr, sw_l1)
            codes = _industry_group_ids(sw_l1)
            return _wrap(np.where(codes == _target_idx, 1.0, 0.0), sw_l1)

        specs.append(
            _make_spec(
                name=en_name,
                compute=_compute_dummy,
                inputs={"sw_l1": "industry.sw_l1"},
                lookback=0,
                category="custom",
                aliases=(cn_name,),
                description=f"SW L1 industry one-hot dummy: {cn_name} ({en_name})",
            )
        )
    return specs


# ---------------------------------------------------------------------------
# 2. Defense event factors (23 specs) — defense_event.py
# ---------------------------------------------------------------------------


def _passthrough(x: pd.DataFrame) -> pd.DataFrame:
    return _wrap(_to_f64(x).copy(), x)


def _block_signal(premium_rate: pd.DataFrame, block_count: pd.DataFrame) -> pd.DataFrame:
    pr = _to_f64(premium_rate)
    cnt = _to_f64(block_count)
    out = np.where(np.isfinite(cnt) & (cnt > 0.0) & np.isfinite(pr), -pr, np.nan)
    return _wrap(out, premium_rate)


def _block_volume_ratio(block_volume: pd.DataFrame, volume: pd.DataFrame) -> pd.DataFrame:
    bv = np.where(np.isfinite(_to_f64(block_volume)), _to_f64(block_volume), 0.0)
    return _wrap(_safe_div_arr(bv, _to_f64(volume)), volume)


def _dt_appearances_20d(appearances: pd.DataFrame) -> pd.DataFrame:
    return _wrap(_window_sum_2d(_to_f64(appearances), window=20, min_periods=5), appearances)


def _dt_buy_sell_ratio(buy_amount: pd.DataFrame, sell_amount: pd.DataFrame) -> pd.DataFrame:
    return _wrap(_safe_div_arr(_to_f64(buy_amount), _to_f64(sell_amount)), buy_amount)


def _dt_strength(net_amount: pd.DataFrame, buy_amount: pd.DataFrame) -> pd.DataFrame:
    return _wrap(_safe_div_arr(_to_f64(net_amount), _to_f64(buy_amount)), net_amount)


def _dt_net_amount_rank(net_amount: pd.DataFrame) -> pd.DataFrame:
    return _wrap(_cs_rank_pct_2d(_to_f64(net_amount), zero_to_one=True), net_amount)


def _limit_flag_clip(flag: pd.DataFrame) -> pd.DataFrame:
    arr = _to_f64(flag)
    return _wrap(np.where(np.isfinite(arr), np.clip(arr, 0.0, 1.0), np.nan), flag)


def _limit_20d_count(flag: pd.DataFrame) -> pd.DataFrame:
    arr = _to_f64(flag)
    clipped = np.where(np.isfinite(arr), np.clip(arr, 0.0, 1.0), np.nan)
    return _wrap(_window_sum_2d(clipped, window=20, min_periods=5), flag)


def _mt_balance_chg_1d(balance: pd.DataFrame) -> pd.DataFrame:
    return _wrap(_pct_change_2d(_to_f64(balance), 1), balance)


def _mt_buy_ratio(buy: pd.DataFrame, balance: pd.DataFrame) -> pd.DataFrame:
    prev_bal = _shift_2d(_to_f64(balance), 1)
    return _wrap(_safe_div_arr(_to_f64(buy), prev_bal), buy)


def _mt_net_buy_ratio(
    buy: pd.DataFrame, repay: pd.DataFrame, balance: pd.DataFrame
) -> pd.DataFrame:
    prev_bal = _shift_2d(_to_f64(balance), 1)
    return _wrap(_safe_div_arr(_to_f64(buy) - _to_f64(repay), prev_bal), buy)


def _build_defense_event_specs() -> list[FactorSpec]:
    return [
        _make_spec(
            "block_amount",
            _passthrough,
            {"x": "block_trade.amount"},
            0,
            "defense",
            ("BLOCK_AMOUNT",),
            "Block trade daily transaction amount.",
        ),
        _make_spec(
            "block_count",
            _passthrough,
            {"x": "block_trade.count"},
            0,
            "defense",
            ("BLOCK_COUNT",),
            "Block trade daily transaction count.",
        ),
        _make_spec(
            "block_premium_rate",
            _passthrough,
            {"x": "block_trade.premium_rate"},
            0,
            "defense",
            ("BLOCK_PREMIUM_RATE",),
            "Block trade average premium rate.",
        ),
        _make_spec(
            "block_signal",
            _block_signal,
            {"premium_rate": "block_trade.premium_rate", "block_count": "block_trade.count"},
            0,
            "defense",
            ("BLOCK_SIGNAL",),
            "Block trade discount signal (-premium_rate on active block trade days).",
        ),
        _make_spec(
            "block_volume",
            _passthrough,
            {"x": "block_trade.volume"},
            0,
            "defense",
            ("BLOCK_VOLUME",),
            "Block trade daily volume.",
        ),
        _make_spec(
            "block_volume_ratio",
            _block_volume_ratio,
            {"block_volume": "block_trade.volume", "volume": "daily.volume"},
            0,
            "defense",
            ("BLOCK_VOLUME_RATIO",),
            "Block trade volume as a fraction of daily volume.",
        ),
        _make_spec(
            "dt_appearances",
            _passthrough,
            {"x": "lhb.appearances"},
            0,
            "defense",
            ("DT_APPEARANCES",),
            "Dragon-tiger list daily appearance count.",
        ),
        _make_spec(
            "dt_appearances_20d",
            _dt_appearances_20d,
            {"appearances": "lhb.appearances"},
            20,
            "defense",
            ("DT_APPEARANCES_20D",),
            "20-day cumulative dragon-tiger list appearances.",
        ),
        _make_spec(
            "dt_buy_amount",
            _passthrough,
            {"x": "lhb.buy_amount"},
            0,
            "defense",
            ("DT_BUY_AMOUNT",),
            "Dragon-tiger list daily buy amount.",
        ),
        _make_spec(
            "dt_buy_sell_ratio",
            _dt_buy_sell_ratio,
            {"buy_amount": "lhb.buy_amount", "sell_amount": "lhb.sell_amount"},
            0,
            "defense",
            ("DT_BUY_SELL_RATIO",),
            "Dragon-tiger list buy-to-sell amount ratio.",
        ),
        _make_spec(
            "dt_net_amount",
            _passthrough,
            {"x": "lhb.net_amount"},
            0,
            "defense",
            ("DT_NET_AMOUNT",),
            "Dragon-tiger list daily net buy amount.",
        ),
        _make_spec(
            "dt_net_amount_rank",
            _dt_net_amount_rank,
            {"net_amount": "lhb.net_amount"},
            0,
            "defense",
            ("DT_NET_AMOUNT_RANK",),
            "Cross-sectional [0, 1] rank of dragon-tiger net amount.",
        ),
        _make_spec(
            "dt_sell_amount",
            _passthrough,
            {"x": "lhb.sell_amount"},
            0,
            "defense",
            ("DT_SELL_AMOUNT",),
            "Dragon-tiger list daily sell amount.",
        ),
        _make_spec(
            "dt_strength",
            _dt_strength,
            {"net_amount": "lhb.net_amount", "buy_amount": "lhb.buy_amount"},
            0,
            "defense",
            ("DT_STRENGTH",),
            "Dragon-tiger net amount divided by buy amount.",
        ),
        _make_spec(
            "limit_down_20d_count",
            _limit_20d_count,
            {"flag": "limit.down_flag"},
            20,
            "defense",
            ("LIMIT_DOWN_20D_COUNT",),
            "20-day cumulative limit-down count.",
        ),
        _make_spec(
            "limit_down_flag",
            _limit_flag_clip,
            {"flag": "limit.down_flag"},
            0,
            "defense",
            ("LIMIT_DOWN_FLAG",),
            "Daily limit-down indicator in [0, 1].",
        ),
        _make_spec(
            "limit_down_times",
            _passthrough,
            {"x": "limit.down_times"},
            0,
            "defense",
            ("LIMIT_DOWN_TIMES",),
            "Consecutive limit-down count.",
        ),
        _make_spec(
            "limit_up_20d_count",
            _limit_20d_count,
            {"flag": "limit.up_flag"},
            20,
            "defense",
            ("LIMIT_UP_20D_COUNT",),
            "20-day cumulative limit-up count.",
        ),
        _make_spec(
            "limit_up_flag",
            _limit_flag_clip,
            {"flag": "limit.up_flag"},
            0,
            "defense",
            ("LIMIT_UP_FLAG",),
            "Daily limit-up indicator in [0, 1].",
        ),
        _make_spec(
            "limit_up_times",
            _passthrough,
            {"x": "limit.up_times"},
            0,
            "defense",
            ("LIMIT_UP_TIMES",),
            "Consecutive limit-up count.",
        ),
        _make_spec(
            "mt_balance_chg_1d",
            _mt_balance_chg_1d,
            {"balance": "margin.balance"},
            1,
            "defense",
            ("MT_BALANCE_CHG_1D",),
            "1-day percentage change in margin financing balance.",
        ),
        _make_spec(
            "mt_buy_ratio",
            _mt_buy_ratio,
            {"buy": "margin.buy", "balance": "margin.balance"},
            1,
            "defense",
            ("MT_BUY_RATIO",),
            "Daily margin buy divided by prior-day margin balance.",
        ),
        _make_spec(
            "mt_net_buy_ratio",
            _mt_net_buy_ratio,
            {"buy": "margin.buy", "repay": "margin.repay", "balance": "margin.balance"},
            1,
            "defense",
            ("MT_NET_BUY_RATIO",),
            "Net margin buy (buy - repay) divided by prior-day margin balance.",
        ),
    ]


# ---------------------------------------------------------------------------
# 3. Defense sector rotation & industry panel factors (19 specs) — defense_sector.py
# ---------------------------------------------------------------------------


def _ind_momentum(close: pd.DataFrame, sw_l1: pd.DataFrame, window: int) -> pd.DataFrame:
    ret = _pct_change_2d(_to_f64(close), window)
    groups = _industry_group_ids(sw_l1)
    mapped, _ = _group_stat_rowwise(ret, groups, stat="median")
    return _wrap(mapped, close)


def _ind_adjusted_mom(close: pd.DataFrame, sw_l1: pd.DataFrame, window: int) -> pd.DataFrame:
    ret = _pct_change_2d(_to_f64(close), window)
    groups = _industry_group_ids(sw_l1)
    mapped, _ = _group_stat_rowwise(ret, groups, stat="median")
    return _wrap(ret - mapped, close)


def _ind_breadth(close: pd.DataFrame, sw_l1: pd.DataFrame, window: int) -> pd.DataFrame:
    ret = _pct_change_2d(_to_f64(close), window)
    groups = _industry_group_ids(sw_l1)
    mapped, _ = _group_stat_rowwise(ret, groups, stat="pos_ratio")
    return _wrap(mapped, close)


def _ind_rotation(close: pd.DataFrame, sw_l1: pd.DataFrame, window: int) -> pd.DataFrame:
    rank_panel = _industry_return_rank_panel(close, sw_l1, window=window, stat="median")
    return _wrap(rank_panel - _shift_2d(rank_panel, window), close)


def _sector_mom_spread(close: pd.DataFrame, sw_l1: pd.DataFrame, window: int) -> pd.DataFrame:
    ret = _pct_change_2d(_to_f64(close), window)
    groups = _industry_group_ids(sw_l1)
    _, row_dicts = _group_stat_rowwise(ret, groups, stat="median")
    n_rows, n_cols = ret.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    for t in range(n_rows):
        vals = np.array([v for v in row_dicts[t].values() if np.isfinite(v)], dtype=np.float64)
        if vals.size >= 2:
            out[t, :] = float(np.std(vals, ddof=1))
        elif vals.size == 1:
            out[t, :] = 0.0
    return _wrap(out, close)


def _sector_rotation_strength_arr(close: pd.DataFrame, sw_l1: pd.DataFrame) -> np.ndarray:
    ret1 = _pct_change_2d(_to_f64(close), 1)
    groups = _industry_group_ids(sw_l1)
    _, row_dicts = _group_stat_rowwise(ret1, groups, stat="median")
    n_rows, n_cols = ret1.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    for t in range(n_rows):
        vals = np.array([v for v in row_dicts[t].values() if np.isfinite(v)], dtype=np.float64)
        if vals.size >= 2:
            out[t, :] = float(np.std(vals, ddof=1))
        elif vals.size == 1:
            out[t, :] = 0.0
    return out


def _sector_rotation_strength(close: pd.DataFrame, sw_l1: pd.DataFrame) -> pd.DataFrame:
    return _wrap(_sector_rotation_strength_arr(close, sw_l1), close)


def _sector_rotation_ma20(close: pd.DataFrame, sw_l1: pd.DataFrame) -> pd.DataFrame:
    strength = _sector_rotation_strength_arr(close, sw_l1)
    return _wrap(_window_mean_2d(strength, window=20, min_periods=10), close)


def _sector_breadth(close: pd.DataFrame, sw_l1: pd.DataFrame, window: int) -> pd.DataFrame:
    ret = _pct_change_2d(_to_f64(close), window)
    groups = _industry_group_ids(sw_l1)
    _, row_dicts = _group_stat_rowwise(ret, groups, stat="median")
    n_rows, n_cols = ret.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    for t in range(n_rows):
        vals = np.array([v for v in row_dicts[t].values() if np.isfinite(v)], dtype=np.float64)
        if vals.size > 0:
            out[t, :] = float(np.mean(vals > 0.0))
    return _wrap(out, close)


def _sector_hhi(amount: pd.DataFrame, sw_l1: pd.DataFrame, window: int) -> pd.DataFrame:
    amt_w = _window_sum_2d(_to_f64(amount), window=window, min_periods=max(5, window // 2))
    groups = _industry_group_ids(sw_l1)
    _, row_dicts = _group_stat_rowwise(amt_w, groups, stat="sum")
    n_rows, n_cols = amt_w.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    for t in range(n_rows):
        vals = np.array(
            [max(v, 0.0) for v in row_dicts[t].values() if np.isfinite(v)],
            dtype=np.float64,
        )
        total = float(np.sum(vals))
        if total > 1e-12:
            shares = vals / total
            out[t, :] = float(np.sum(shares * shares))
    return _wrap(out, amount)


def _build_defense_sector_specs() -> list[FactorSpec]:
    specs: list[FactorSpec] = []
    for w in (5, 20, 60):
        specs.append(
            _make_spec(
                f"ind_momentum_{w}",
                lambda close, sw_l1, _w=w: _ind_momentum(close, sw_l1, _w),
                {"close": "daily.close", "sw_l1": "industry.sw_l1"},
                w,
                "defense",
                (f"IND_MOMENTUM_{w}",),
                f"{w}-day equal-weight industry median return.",
            )
        )
        specs.append(
            _make_spec(
                f"ind_adjusted_mom_{w}",
                lambda close, sw_l1, _w=w: _ind_adjusted_mom(close, sw_l1, _w),
                {"close": "daily.close", "sw_l1": "industry.sw_l1"},
                w,
                "defense",
                (f"IND_ADJUSTED_MOM_{w}",),
                f"{w}-day stock return minus industry median return.",
            )
        )
        specs.append(
            _make_spec(
                f"sector_mom_spread_{w}",
                lambda close, sw_l1, _w=w: _sector_mom_spread(close, sw_l1, _w),
                {"close": "daily.close", "sw_l1": "industry.sw_l1"},
                w,
                "defense",
                (f"SECTOR_MOM_SPREAD_{w}",),
                f"{w}-day cross-sectional std of industry median returns.",
            )
        )
    for w in (20, 60):
        specs.append(
            _make_spec(
                f"ind_breadth_{w}",
                lambda close, sw_l1, _w=w: _ind_breadth(close, sw_l1, _w),
                {"close": "daily.close", "sw_l1": "industry.sw_l1"},
                w,
                "defense",
                (f"IND_BREADTH_{w}",),
                f"{w}-day fraction of stocks in the same industry with positive returns.",
            )
        )
        specs.append(
            _make_spec(
                f"sector_breadth_{w}",
                lambda close, sw_l1, _w=w: _sector_breadth(close, sw_l1, _w),
                {"close": "daily.close", "sw_l1": "industry.sw_l1"},
                w,
                "defense",
                (f"SECTOR_BREADTH_{w}",),
                f"{w}-day fraction of industries with positive median returns.",
            )
        )
        specs.append(
            _make_spec(
                f"sector_hhi_{w}",
                lambda amount, sw_l1, _w=w: _sector_hhi(amount, sw_l1, _w),
                {"amount": "daily.amount", "sw_l1": "industry.sw_l1"},
                w,
                "defense",
                (f"SECTOR_HHI_{w}",),
                f"{w}-day Herfindahl-Hirschman concentration of industry turnover shares.",
            )
        )
    for w in (5, 20):
        specs.append(
            _make_spec(
                f"ind_rotation_{w}",
                lambda close, sw_l1, _w=w: _ind_rotation(close, sw_l1, _w),
                {"close": "daily.close", "sw_l1": "industry.sw_l1"},
                w * 2,
                "defense",
                (f"IND_ROTATION_{w}",),
                f"{w}-day change in cross-sectional industry momentum rank.",
            )
        )
    specs.append(
        _make_spec(
            "sector_rotation_strength",
            _sector_rotation_strength,
            {"close": "daily.close", "sw_l1": "industry.sw_l1"},
            1,
            "defense",
            ("SECTOR_ROTATION_STRENGTH",),
            "Cross-sectional std of daily industry median returns.",
        )
    )
    specs.append(
        _make_spec(
            "sector_rotation_ma20",
            _sector_rotation_ma20,
            {"close": "daily.close", "sw_l1": "industry.sw_l1"},
            21,
            "defense",
            ("SECTOR_ROTATION_MA20",),
            "20-day causal moving average of sector rotation strength.",
        )
    )
    return specs


# ---------------------------------------------------------------------------
# 4. Fund flow factors (10 specs) — defense_fund_flow.py
# ---------------------------------------------------------------------------


def _flow_net_mom_5(net_inflow: pd.DataFrame) -> pd.DataFrame:
    return _wrap(_window_mean_2d(_to_f64(net_inflow), window=5, min_periods=3), net_inflow)


def _flow_net_mom_20(net_inflow: pd.DataFrame) -> pd.DataFrame:
    arr = _to_f64(net_inflow)
    filled = np.where(np.isfinite(arr), arr, 0.0)
    return _wrap(_window_sum_2d(filled, window=20, min_periods=5), net_inflow)


def _flow_retail_dominance(
    small_net_inflow: pd.DataFrame, large_net_inflow: pd.DataFrame
) -> pd.DataFrame:
    return _wrap(_to_f64(small_net_inflow) - _to_f64(large_net_inflow), small_net_inflow)


def _flow_super_ratio(
    super_large_net_inflow: pd.DataFrame, large_net_inflow: pd.DataFrame
) -> pd.DataFrame:
    s_abs = np.abs(_to_f64(super_large_net_inflow))
    l_abs = np.abs(_to_f64(large_net_inflow))
    return _wrap(_safe_div_arr(s_abs, s_abs + l_abs), super_large_net_inflow)


def _flow_composite(
    net_inflow: pd.DataFrame,
    small_net_inflow: pd.DataFrame,
    large_net_inflow: pd.DataFrame,
) -> pd.DataFrame:
    arr = _to_f64(net_inflow)
    mom20 = _window_sum_2d(np.where(np.isfinite(arr), arr, 0.0), window=20, min_periods=5)
    retail_dom = _to_f64(small_net_inflow) - _to_f64(large_net_inflow)
    r_mom = _cs_rank_pct_2d(mom20)
    r_ret = _cs_rank_pct_2d(-retail_dom)
    return _wrap(0.5 * (r_mom + r_ret), net_inflow)


def _build_fund_flow_specs() -> list[FactorSpec]:
    return [
        _make_spec(
            "flow_net",
            _passthrough,
            {"x": "money_flow.net_inflow"},
            0,
            "smart_money",
            ("MONEY_FLOW_NET_INFLOW",),
            "Daily net capital inflow amount.",
        ),
        _make_spec(
            "flow_net_pct",
            _passthrough,
            {"x": "money_flow.net_inflow_pct"},
            0,
            "smart_money",
            ("MONEY_FLOW_NET_PCT",),
            "Daily net capital inflow percentage.",
        ),
        _make_spec(
            "flow_super",
            _passthrough,
            {"x": "money_flow.super_large_net_inflow"},
            0,
            "smart_money",
            ("MONEY_FLOW_SUPER_LARGE",),
            "Super-large order daily net inflow.",
        ),
        _make_spec(
            "flow_large",
            _passthrough,
            {"x": "money_flow.large_net_inflow"},
            0,
            "smart_money",
            ("MONEY_FLOW_LARGE",),
            "Large order daily net inflow.",
        ),
        _make_spec(
            "flow_small",
            _passthrough,
            {"x": "money_flow.small_net_inflow"},
            0,
            "smart_money",
            ("MONEY_FLOW_SMALL",),
            "Small order daily net inflow.",
        ),
        _make_spec(
            "flow_net_mom_5",
            _flow_net_mom_5,
            {"net_inflow": "money_flow.net_inflow"},
            5,
            "smart_money",
            ("MONEY_FLOW_NET_MOM_5",),
            "5-day causal mean of net capital inflow.",
        ),
        _make_spec(
            "flow_net_mom_20",
            _flow_net_mom_20,
            {"net_inflow": "money_flow.net_inflow"},
            20,
            "smart_money",
            ("FLOW_NET_MOM_20",),
            "20-day causal cumulative net capital inflow.",
        ),
        _make_spec(
            "flow_retail_dominance",
            _flow_retail_dominance,
            {
                "small_net_inflow": "money_flow.small_net_inflow",
                "large_net_inflow": "money_flow.large_net_inflow",
            },
            0,
            "smart_money",
            ("MONEY_FLOW_RETAIL_DOMINANCE",),
            "Retail dominance: small_net_inflow - large_net_inflow.",
        ),
        _make_spec(
            "flow_super_ratio",
            _flow_super_ratio,
            {
                "super_large_net_inflow": "money_flow.super_large_net_inflow",
                "large_net_inflow": "money_flow.large_net_inflow",
            },
            0,
            "smart_money",
            ("MONEY_FLOW_SUPER_RATIO",),
            "Super-large flow share: |super| / (|super| + |large|).",
        ),
        _make_spec(
            "flow_composite",
            _flow_composite,
            {
                "net_inflow": "money_flow.net_inflow",
                "small_net_inflow": "money_flow.small_net_inflow",
                "large_net_inflow": "money_flow.large_net_inflow",
            },
            20,
            "smart_money",
            ("MONEY_FLOW_COMPOSITE",),
            "Composite money flow score: 0.5 * (rank(flow_net_mom_20) + rank(-flow_retail_dominance)).",
        ),
    ]


# ---------------------------------------------------------------------------
# 5. Corporate event & SUE factors (7 specs) — events.py
# ---------------------------------------------------------------------------


def _audit_opinion_score(opinion: pd.DataFrame) -> pd.DataFrame:
    raw = opinion.to_numpy(copy=False)
    n_rows, n_cols = raw.shape
    if np.issubdtype(raw.dtype, np.number):
        arr = raw.astype(np.float64, copy=False)
        return _wrap(np.where(np.isfinite(arr), np.clip(arr, -1.0, 1.0), np.nan), opinion)
    flat = raw.ravel()
    codes, uniques = pd.factorize(flat, sort=False)
    lut = np.array(
        [
            np.nan
            if (u is None or (isinstance(u, float) and not np.isfinite(u)))
            else _AUDIT_OPINION_MAP.get(str(u).strip(), 0.0)
            for u in uniques
        ],
        dtype=np.float64,
    )
    out_flat = np.full(flat.shape, np.nan, dtype=np.float64)
    valid_c = codes >= 0
    if len(lut) > 0 and np.any(valid_c):
        out_flat[valid_c] = lut[codes[valid_c]]
    return _wrap(out_flat.reshape(n_rows, n_cols), opinion)


def _performance_surprise(
    change_upper: pd.DataFrame, change_lower: pd.DataFrame
) -> pd.DataFrame:
    return _wrap(0.5 * (_to_f64(change_upper) + _to_f64(change_lower)), change_upper)


def _pledge_risk_score(pledge_ratio: pd.DataFrame) -> pd.DataFrame:
    pr = _to_f64(pledge_ratio)
    out = np.where(np.isfinite(pr) & (pr >= 0.0), np.minimum(1.0, pr / 0.5), np.nan)
    return _wrap(out, pledge_ratio)


def _repurchase_intensity(
    repurchase_amount: pd.DataFrame, circulating_market_cap: pd.DataFrame
) -> pd.DataFrame:
    ra = _to_f64(repurchase_amount)
    filled = np.where(np.isfinite(ra), ra, 0.0)
    trailing = _window_sum_2d(filled, window=252, min_periods=252)
    cap = _to_f64(circulating_market_cap)
    cap_pos = np.where(cap > 0.0, cap, np.nan)
    return _wrap(_safe_div_arr(trailing, cap_pos), repurchase_amount)


def _restricted_unlock_impact(
    release_mv: pd.DataFrame, circulating_market_cap: pd.DataFrame
) -> pd.DataFrame:
    cap = _to_f64(circulating_market_cap)
    cap_pos = np.where(cap > 0.0, cap, np.nan)
    return _wrap(_safe_div_arr(_to_f64(release_mv), cap_pos), release_mv)


def _shareholder_count_change(count_change_pct: pd.DataFrame) -> pd.DataFrame:
    return _wrap(-_to_f64(count_change_pct) / 100.0, count_change_pct)


def _sue(eps: pd.DataFrame) -> pd.DataFrame:
    arr = _to_f64(eps)
    eps_lag = _shift_2d(arr, 252)
    seasonal_diff = arr - eps_lag
    drift = _window_mean_2d(seasonal_diff, window=126, min_periods=20)
    sigma = _window_std_2d(seasonal_diff, window=126, ddof=1, min_periods=20)
    expected = eps_lag + drift
    return _wrap(_safe_div_arr(arr - expected, sigma), eps)


def _build_event_specs() -> list[FactorSpec]:
    return [
        _make_spec(
            "audit_opinion_score",
            _audit_opinion_score,
            {"opinion": "event.audit_opinion"},
            0,
            "quality",
            ("AUDIT_OPINION",),
            "Audit opinion score: unqualified=1, qualified=0, adverse/disclaimer=-1.",
        ),
        _make_spec(
            "performance_surprise",
            _performance_surprise,
            {
                "change_upper": "event.forecast_change_upper",
                "change_lower": "event.forecast_change_lower",
            },
            0,
            "quality",
            ("PERF_SURPRISE",),
            "Performance forecast midpoint surprise: (upper + lower) / 2.",
        ),
        _make_spec(
            "pledge_risk_score",
            _pledge_risk_score,
            {"pledge_ratio": "event.pledge_ratio"},
            0,
            "quality",
            ("PLEDGE_RISK",),
            "Equity pledge risk score: min(1.0, pledge_ratio / 0.5).",
        ),
        _make_spec(
            "repurchase_intensity",
            _repurchase_intensity,
            {
                "repurchase_amount": "event.repurchase_amount",
                "circulating_market_cap": "valuation.circulating_market_cap",
            },
            252,
            "quality",
            ("REPO_INTENSITY",),
            "Trailing 252-day cumulative share repurchase divided by circulating market cap.",
        ),
        _make_spec(
            "restricted_unlock_impact",
            _restricted_unlock_impact,
            {
                "release_mv": "event.restricted_release_mv",
                "circulating_market_cap": "valuation.circulating_market_cap",
            },
            0,
            "liquidity",
            ("UNLOCK_IMPACT",),
            "Restricted share unlock market value divided by circulating market cap.",
        ),
        _make_spec(
            "shareholder_count_change",
            _shareholder_count_change,
            {"count_change_pct": "shareholder.count_change_pct"},
            0,
            "sentiment",
            ("shareholder_count_change", "股东人数变化"),
            "Negated shareholder count percentage change (-change_pct / 100).",
        ),
        _make_spec(
            "sue",
            _sue,
            {"eps": "fundamental.eps"},
            378,
            "quality",
            ("SUE", "standardized_unexpected_earnings"),
            "Standardized Unexpected Earnings via causal YoY seasonal random walk.",
        ),
    ]


# ---------------------------------------------------------------------------
# 6. Dragon-Tiger broker-level factors (5 specs) — dragon_tiger.py
# ---------------------------------------------------------------------------


def _dt_inst_net(inst_net: pd.DataFrame, total_amount: pd.DataFrame) -> pd.DataFrame:
    return _wrap(_safe_div_arr(_to_f64(inst_net), _to_f64(total_amount)), inst_net)


def _dt_inst_net_agg(inst_net: pd.DataFrame, retail_net: pd.DataFrame) -> pd.DataFrame:
    i_arr = _to_f64(inst_net)
    r_arr = _to_f64(retail_net)
    denom = np.abs(np.where(np.isfinite(i_arr), i_arr, 0.0)) + np.abs(
        np.where(np.isfinite(r_arr), r_arr, 0.0)
    )
    return _wrap(_safe_div_arr(i_arr, denom), inst_net)


def _dt_retail_net(inst_net: pd.DataFrame, retail_net: pd.DataFrame) -> pd.DataFrame:
    i_arr = _to_f64(inst_net)
    r_arr = _to_f64(retail_net)
    denom = np.abs(np.where(np.isfinite(i_arr), i_arr, 0.0)) + np.abs(
        np.where(np.isfinite(r_arr), r_arr, 0.0)
    )
    return _wrap(_safe_div_arr(r_arr, denom), retail_net)


def _dt_follow_inst(inst_net: pd.DataFrame) -> pd.DataFrame:
    arr = _to_f64(inst_net)
    filled = np.where(np.isfinite(arr), arr, 0.0)
    return _wrap(_window_sum_2d(filled, window=10, min_periods=1), inst_net)


def _dt_inst_concentration(
    inst_top3_buy: pd.DataFrame, inst_buy: pd.DataFrame
) -> pd.DataFrame:
    buy_pos = np.where(_to_f64(inst_buy) > 0.0, _to_f64(inst_buy), np.nan)
    return _wrap(_safe_div_arr(_to_f64(inst_top3_buy), buy_pos), inst_top3_buy)


def _build_dragon_tiger_specs() -> list[FactorSpec]:
    return [
        _make_spec(
            "dt_inst_net",
            _dt_inst_net,
            {"inst_net": "lhb.inst_net_amount", "total_amount": "lhb.total_amount"},
            0,
            "smart_money",
            ("DT_INST_NET", "dragon_tiger_inst_net", "龙虎榜机构净买入"),
            "Dragon-tiger institutional net buy divided by total LHB turnover.",
        ),
        _make_spec(
            "dt_inst_net_agg",
            _dt_inst_net_agg,
            {"inst_net": "lhb.inst_net_amount", "retail_net": "lhb.retail_net_amount"},
            0,
            "smart_money",
            ("DT_INST_NET_AGG",),
            "Dragon-tiger institutional net share: inst_net / (|inst_net| + |retail_net|).",
        ),
        _make_spec(
            "dt_retail_net",
            _dt_retail_net,
            {"inst_net": "lhb.inst_net_amount", "retail_net": "lhb.retail_net_amount"},
            0,
            "smart_money",
            ("DT_RETAIL_NET", "龙虎榜游资净买入"),
            "Dragon-tiger retail/hot-money net share: retail_net / (|inst_net| + |retail_net|).",
        ),
        _make_spec(
            "dt_follow_inst",
            _dt_follow_inst,
            {"inst_net": "lhb.inst_net_amount"},
            10,
            "smart_money",
            ("DT_FOLLOW_INST", "龙虎榜跟随机构"),
            "10-day causal cumulative institutional net buy on dragon-tiger list.",
        ),
        _make_spec(
            "dt_inst_concentration",
            _dt_inst_concentration,
            {"inst_top3_buy": "lhb.inst_top3_buy_amount", "inst_buy": "lhb.inst_buy_amount"},
            0,
            "smart_money",
            ("DT_INST_CONCENTRATION", "龙虎榜机构集中度"),
            "Top-3 institutional broker buy share of total institutional LHB buy.",
        ),
    ]


# ---------------------------------------------------------------------------
# 7. ESG factors (5 specs) — esg.py
# ---------------------------------------------------------------------------


def _esg_dispersion(
    sina: pd.DataFrame,
    msci: pd.DataFrame,
    rft: pd.DataFrame,
    zd: pd.DataFrame,
    hz: pd.DataFrame,
) -> pd.DataFrame:
    stack = np.stack(
        [_to_f64(sina), _to_f64(msci), _to_f64(rft), _to_f64(zd), _to_f64(hz)],
        axis=0,
    )
    valid = np.isfinite(stack)
    cnt = np.sum(valid, axis=0)
    s = np.sum(np.where(valid, stack, 0.0), axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = np.where(cnt > 0, s / cnt, np.nan)
        diff = np.where(valid, stack - mean[None, :, :], 0.0)
        var = np.where(cnt >= 2, np.sum(diff * diff, axis=0) / cnt, np.nan)
        std = np.sqrt(np.maximum(var, 0.0))
    return _wrap(std, sina)


def _build_esg_specs() -> list[FactorSpec]:
    return [
        _make_spec(
            "esg_score",
            _passthrough,
            {"x": "esg.score"},
            0,
            "quality",
            ("ESG_SCORE", "ESG综合评分"),
            "Composite ESG score.",
        ),
        _make_spec(
            "esg_env_score",
            _passthrough,
            {"x": "esg.env_score"},
            0,
            "quality",
            ("ESG_ENV_SCORE", "环境E评分"),
            "Environmental (E) pillar ESG score.",
        ),
        _make_spec(
            "esg_social_score",
            _passthrough,
            {"x": "esg.social_score"},
            0,
            "quality",
            ("ESG_SOCIAL_SCORE", "社会S评分"),
            "Social (S) pillar ESG score.",
        ),
        _make_spec(
            "esg_gov_score",
            _passthrough,
            {"x": "esg.gov_score"},
            0,
            "quality",
            ("ESG_GOV_SCORE", "治理G评分"),
            "Governance (G) pillar ESG score.",
        ),
        _make_spec(
            "esg_dispersion",
            _esg_dispersion,
            {
                "sina": "esg.sina_score",
                "msci": "esg.msci_score",
                "rft": "esg.rft_score",
                "zd": "esg.zd_score",
                "hz": "esg.hz_score",
            },
            0,
            "quality",
            ("ESG_DISPERSION", "ESG分歧度"),
            "Cross-agency ESG rating dispersion (std across rating providers).",
        ),
    ]


# ---------------------------------------------------------------------------
# 8. Shareholder structure factors (5 specs) — shareholder_structure.py
# ---------------------------------------------------------------------------


def _shareholder_avg_holding_ratio(
    avg_hold_shares: pd.DataFrame, total_shares: pd.DataFrame
) -> pd.DataFrame:
    ts = np.where(_to_f64(total_shares) > 0.0, _to_f64(total_shares), np.nan)
    return _wrap(_safe_div_arr(_to_f64(avg_hold_shares), ts), avg_hold_shares)


def _build_shareholder_structure_specs() -> list[FactorSpec]:
    return [
        _make_spec(
            "shareholder_avg_holding_ratio",
            _shareholder_avg_holding_ratio,
            {
                "avg_hold_shares": "shareholder.avg_hold_shares",
                "total_shares": "shareholder.total_shares",
            },
            0,
            "smart_money",
            ("SHAREHOLDER_AVG_HOLDING_RATIO", "户均持股比例"),
            "Average shares per shareholder divided by total shares.",
        ),
        _make_spec(
            "top3_shareholder_concentration",
            _passthrough,
            {"x": "shareholder.top3_hold_ratio"},
            0,
            "smart_money",
            ("TOP3_SHAREHOLDER_CONCENTRATION", "前三大股东集中度"),
            "Combined ownership ratio of top 3 shareholders.",
        ),
        _make_spec(
            "shareholder_herfindahl",
            _passthrough,
            {"x": "shareholder.top10_hhi"},
            0,
            "smart_money",
            ("SHAREHOLDER_HERFINDAHL", "股东集中度HHI"),
            "Herfindahl-Hirschman Index of top-10 shareholder ownership ratios.",
        ),
        _make_spec(
            "institution_ownership_ratio",
            _passthrough,
            {"x": "shareholder.inst_hold_ratio"},
            0,
            "smart_money",
            ("INSTITUTION_OWNERSHIP_RATIO", "机构持股比例"),
            "Institutional investor ownership ratio.",
        ),
        _make_spec(
            "institution_holder_count",
            _passthrough,
            {"x": "shareholder.inst_count"},
            0,
            "smart_money",
            ("INSTITUTION_HOLDER_COUNT", "机构持股家数"),
            "Number of institutional investors holding the stock.",
        ),
    ]


# ---------------------------------------------------------------------------
# 9. Analyst consensus revision factors (4 specs) — consensus_revision.py
# ---------------------------------------------------------------------------


def _consensus_eps_revision(eps_mean: pd.DataFrame, lag: int) -> pd.DataFrame:
    arr = _to_f64(eps_mean)
    prev = _shift_2d(arr, lag)
    return _wrap(_safe_div_arr(arr - prev, np.abs(prev)), eps_mean)


def _consensus_coverage_change_20d(num_analysts: pd.DataFrame) -> pd.DataFrame:
    arr = _to_f64(num_analysts)
    return _wrap(arr - _shift_2d(arr, 20), num_analysts)


def _consensus_dispersion_change_20d(
    eps_mean: pd.DataFrame, eps_max: pd.DataFrame, eps_min: pd.DataFrame
) -> pd.DataFrame:
    disp = _safe_div_arr(_to_f64(eps_max) - _to_f64(eps_min), np.abs(_to_f64(eps_mean)))
    return _wrap(disp - _shift_2d(disp, 20), eps_mean)


def _build_consensus_revision_specs() -> list[FactorSpec]:
    return [
        _make_spec(
            "consensus_eps_revision_5d",
            lambda eps_mean: _consensus_eps_revision(eps_mean, 5),
            {"eps_mean": "analyst.eps_mean"},
            5,
            "sentiment",
            (),
            "5-day consensus EPS mean revision ratio.",
        ),
        _make_spec(
            "consensus_eps_revision_20d",
            lambda eps_mean: _consensus_eps_revision(eps_mean, 20),
            {"eps_mean": "analyst.eps_mean"},
            20,
            "sentiment",
            (),
            "20-day consensus EPS mean revision ratio.",
        ),
        _make_spec(
            "consensus_coverage_change_20d",
            _consensus_coverage_change_20d,
            {"num_analysts": "analyst.num_analysts"},
            20,
            "sentiment",
            (),
            "20-day change in covering analyst count.",
        ),
        _make_spec(
            "consensus_dispersion_change_20d",
            _consensus_dispersion_change_20d,
            {
                "eps_mean": "analyst.eps_mean",
                "eps_max": "analyst.eps_max",
                "eps_min": "analyst.eps_min",
            },
            20,
            "sentiment",
            (),
            "20-day change in analyst EPS forecast dispersion.",
        ),
    ]


# ---------------------------------------------------------------------------
# 10. Theme synergy / coherence / resonance factors (4 specs) — synergy_factor.py
# ---------------------------------------------------------------------------


def _theme_resonance(close: pd.DataFrame, sw_l1: pd.DataFrame, window: int) -> pd.DataFrame:
    arr = _to_f64(close)
    prev_high = _window_max_2d(_shift_2d(arr, 1), window=window, min_periods=max(2, window // 2))
    breakout = np.where(np.isfinite(arr) & np.isfinite(prev_high), (arr >= prev_high).astype(np.float64), np.nan)
    groups = _industry_group_ids(sw_l1)
    mapped, _ = _group_stat_rowwise(breakout, groups, stat="mean")
    return _wrap(mapped, close)


def _theme_coherence(close: pd.DataFrame, sw_l1: pd.DataFrame) -> pd.DataFrame:
    ret = _pct_change_2d(_to_f64(close), 1)
    groups = _industry_group_ids(sw_l1)
    n_rows, n_cols = ret.shape
    window = 20
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows < window:
        return _wrap(out, close)
    for t in range(window - 1, n_rows):
        g_row = groups[t]
        valid_g = g_row >= 0
        if not np.any(valid_g):
            continue
        sub_ret = ret[t - window + 1 : t + 1]
        for g in np.unique(g_row[valid_g]):
            idx = np.flatnonzero(g_row == g)
            if idx.size < 2:
                continue
            mat = sub_ret[:, idx]
            # Keep columns with at least 10 finite points and non-zero std
            valid_mask = np.isfinite(mat)
            col_cnt = np.sum(valid_mask, axis=0)
            keep = col_cnt >= 10
            if int(np.sum(keep)) < 2:
                continue
            m = mat[:, keep]
            m_clean = np.where(np.isfinite(m), m, 0.0)
            # Center using finite means
            v_m = np.isfinite(m)
            cnt_m = np.sum(v_m, axis=0, keepdims=True)
            mu = np.sum(m_clean, axis=0, keepdims=True) / np.maximum(cnt_m, 1.0)
            centered = np.where(v_m, m - mu, 0.0)
            norms = np.sqrt(np.sum(centered * centered, axis=0))
            good = norms > 1e-12
            if int(np.sum(good)) < 2:
                continue
            c = centered[:, good] / norms[good][None, :]
            corr = c.T @ c
            k = corr.shape[0]
            triu_vals = corr[np.triu_indices(k, k=1)]
            if triu_vals.size > 0:
                out[t, idx] = float(np.mean(triu_vals))
    return _wrap(out, close)


def _theme_leader_score(close: pd.DataFrame, sw_l1: pd.DataFrame) -> pd.DataFrame:
    ret1 = _pct_change_2d(_to_f64(close), 1)
    cum_ret = _window_sum_2d(ret1, window=20, min_periods=10)
    groups = _industry_group_ids(sw_l1)
    n_rows, n_cols = cum_ret.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    for t in range(n_rows):
        g_row = groups[t]
        v_row = cum_ret[t]
        valid_g = g_row >= 0
        if not np.any(valid_g):
            continue
        for g in np.unique(g_row[valid_g]):
            idx = np.flatnonzero((g_row == g) & np.isfinite(v_row))
            n = idx.size
            if n < 2:
                if n == 1:
                    out[t, idx[0]] = 0.0
                continue
            vals = v_row[idx]
            # Higher cumulative return -> rank 0 -> score +1; lowest -> score -1
            order = np.argsort(-vals, kind="mergesort")
            scores = np.empty(n, dtype=np.float64)
            svals = vals[order]
            i = 0
            while i < n:
                j = i + 1
                while j < n and svals[j] == svals[i]:
                    j += 1
                avg_pos = 0.5 * (i + j - 1)
                scores[order[i:j]] = 1.0 - (2.0 * avg_pos / float(n - 1))
                i = j
            out[t, idx] = np.clip(scores, -1.0, 1.0)
    return _wrap(out, close)


def _build_synergy_specs() -> list[FactorSpec]:
    return [
        _make_spec(
            "theme_resonance_5d",
            lambda close, sw_l1: _theme_resonance(close, sw_l1, 5),
            {"close": "daily.close", "sw_l1": "industry.sw_l1"},
            6,
            "momentum",
            (),
            "5-day breakout resonance ratio within the stock's theme/industry basket.",
        ),
        _make_spec(
            "theme_resonance_20d",
            lambda close, sw_l1: _theme_resonance(close, sw_l1, 20),
            {"close": "daily.close", "sw_l1": "industry.sw_l1"},
            21,
            "momentum",
            (),
            "20-day breakout resonance ratio within the stock's theme/industry basket.",
        ),
        _make_spec(
            "theme_coherence",
            _theme_coherence,
            {"close": "daily.close", "sw_l1": "industry.sw_l1"},
            21,
            "momentum",
            (),
            "Mean pairwise 20-day return correlation within the stock's theme/industry basket.",
        ),
        _make_spec(
            "theme_leader_score",
            _theme_leader_score,
            {"close": "daily.close", "sw_l1": "industry.sw_l1"},
            21,
            "momentum",
            (),
            "Within-basket 20-day cumulative return leadership score normalized to [-1, 1].",
        ),
    ]


# ---------------------------------------------------------------------------
# 11. Northbound capital flow factors (3 specs) — northbound.py
# ---------------------------------------------------------------------------


def _north_flow_ratio(
    hold_shares: pd.DataFrame, hold_amount: pd.DataFrame, close: pd.DataFrame
) -> pd.DataFrame:
    hs = _to_f64(hold_shares)
    ha = _to_f64(hold_amount)
    c = _to_f64(close)
    net_buy_est = (hs - _shift_2d(hs, 1)) * c
    denom = np.abs(ha) + np.abs(net_buy_est)
    return _wrap(_safe_div_arr(net_buy_est, denom), hold_shares)


def _north_momentum(hold_shares: pd.DataFrame) -> pd.DataFrame:
    return _wrap(_pct_change_2d(_to_f64(hold_shares), 20), hold_shares)


def _north_stock_flow(hold_amount: pd.DataFrame) -> pd.DataFrame:
    ha = _to_f64(hold_amount)
    return _wrap(ha - _shift_2d(ha, 1), hold_amount)


def _build_northbound_specs() -> list[FactorSpec]:
    return [
        _make_spec(
            "north_flow_ratio",
            _north_flow_ratio,
            {
                "hold_shares": "northbound.hold_shares",
                "hold_amount": "northbound.hold_amount",
                "close": "daily.close",
            },
            1,
            "smart_money",
            ("NORTH_FLOW_RATIO",),
            "Northbound estimated net buy divided by (|hold_amount| + |net_buy|).",
        ),
        _make_spec(
            "north_momentum",
            _north_momentum,
            {"hold_shares": "northbound.hold_shares"},
            20,
            "smart_money",
            ("NORTH_MOMENTUM",),
            "20-day percentage change in northbound share holdings.",
        ),
        _make_spec(
            "north_stock_flow",
            _north_stock_flow,
            {"hold_amount": "northbound.hold_amount"},
            1,
            "smart_money",
            ("NORTH_STOCK_FLOW",),
            "1-day change in northbound holding market value.",
        ),
    ]


# ---------------------------------------------------------------------------
# 12. Portfolio industry momentum factors (3 specs) — portfolio_industry_momentum.py
# ---------------------------------------------------------------------------


def _industry_relative_momentum(
    close: pd.DataFrame, sw_l1: pd.DataFrame, window: int
) -> pd.DataFrame:
    ret = _pct_change_2d(_to_f64(close), window)
    groups = _industry_group_ids(sw_l1)
    ind_ret, _ = _group_stat_rowwise(ret, groups, stat="mean")
    return _wrap(ret - ind_ret, close)


def _industry_rotation_score(close: pd.DataFrame, sw_l1: pd.DataFrame) -> pd.DataFrame:
    return _wrap(_industry_return_rank_panel(close, sw_l1, window=20, stat="mean"), close)


def _build_portfolio_industry_momentum_specs() -> list[FactorSpec]:
    return [
        _make_spec(
            "industry_relative_momentum_20",
            lambda close, sw_l1: _industry_relative_momentum(close, sw_l1, 20),
            {"close": "daily.close", "sw_l1": "industry.sw_l1"},
            20,
            "momentum",
            ("行业相对动量20", "irm_20"),
            "20-day stock return minus equal-weight SW L1 industry 20-day return.",
        ),
        _make_spec(
            "industry_relative_momentum_60",
            lambda close, sw_l1: _industry_relative_momentum(close, sw_l1, 60),
            {"close": "daily.close", "sw_l1": "industry.sw_l1"},
            60,
            "momentum",
            ("行业相对动量60", "irm_60"),
            "60-day stock return minus equal-weight SW L1 industry 60-day return.",
        ),
        _make_spec(
            "industry_rotation_score",
            _industry_rotation_score,
            {"close": "daily.close", "sw_l1": "industry.sw_l1"},
            20,
            "momentum",
            ("行业轮动分位", "irs"),
            "Cross-sectional percentile rank of the stock's industry 20-day return.",
        ),
    ]


# ---------------------------------------------------------------------------
# 13. Portfolio theme & sentiment factors (3 specs) — portfolio_theme.py
# ---------------------------------------------------------------------------


def _theme_persistence_20_arr(amount: pd.DataFrame, sw_l1: pd.DataFrame) -> np.ndarray:
    amt = _to_f64(amount)
    groups = _industry_group_ids(sw_l1)
    ind_daily_sum, _ = _group_stat_rowwise(amt, groups, stat="sum")
    mkt_daily_sum = np.nansum(np.where(np.isfinite(amt), amt, 0.0), axis=1, keepdims=True)
    mkt_panel = np.broadcast_to(mkt_daily_sum, amt.shape).copy()
    ind_ma20 = _window_mean_2d(ind_daily_sum, window=20, min_periods=10)
    mkt_ma20 = _window_mean_2d(mkt_panel, window=20, min_periods=10)
    return _safe_div_arr(ind_ma20, mkt_ma20)


def _theme_persistence_20(amount: pd.DataFrame, sw_l1: pd.DataFrame) -> pd.DataFrame:
    return _wrap(_theme_persistence_20_arr(amount, sw_l1), amount)


def _sector_relative_strength_20(close: pd.DataFrame, sw_l1: pd.DataFrame) -> pd.DataFrame:
    return _wrap(_industry_return_rank_panel(close, sw_l1, window=20, stat="mean"), close)


def _baker_wurgler_sentiment(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    amount: pd.DataFrame,
    sw_l1: pd.DataFrame,
    limit_up: pd.DataFrame,
) -> pd.DataFrame:
    c = _to_f64(close)
    v = _to_f64(volume)
    groups = _industry_group_ids(sw_l1)

    # 1) Relative turnover cross-sectional percentile rank
    v_ma20 = _window_mean_2d(v, window=20, min_periods=10)
    turnover_pct = _cs_rank_pct_2d(_safe_div_arr(v, v_ma20))

    # 2) Industry 20-day amount share (theme_persistence_20)
    ind_conc = _theme_persistence_20_arr(amount, sw_l1)

    # 3) Industry 20-day new-highs minus new-lows ratio
    hh20 = _window_max_2d(c, window=20, min_periods=10)
    ll20 = _window_min_2d(c, window=20, min_periods=10)
    nh = np.where(np.isfinite(c) & np.isfinite(hh20), (c >= hh20).astype(np.float64), np.nan)
    nl = np.where(np.isfinite(c) & np.isfinite(ll20), (c <= ll20).astype(np.float64), np.nan)
    nh_ind, _ = _group_stat_rowwise(nh, groups, stat="mean")
    nl_ind, _ = _group_stat_rowwise(nl, groups, stat="mean")
    nh_nl = nh_ind - nl_ind

    # 4) Industry 5-day limit-up ratio
    lu = _to_f64(limit_up)
    lu_clip = np.where(np.isfinite(lu), np.clip(lu, 0.0, 1.0), 0.0)
    lu_5d = _window_sum_2d(lu_clip, window=5, min_periods=1)
    lu_ind, _ = _group_stat_rowwise(lu_5d, groups, stat="mean")

    # Equal-weight mean of strictly causal cross-sectional z-scores
    comps = np.stack(
        [
            _cs_zscore_2d(turnover_pct),
            _cs_zscore_2d(ind_conc),
            _cs_zscore_2d(nh_nl),
            _cs_zscore_2d(lu_ind),
        ],
        axis=0,
    )
    valid = np.isfinite(comps)
    cnt = np.sum(valid, axis=0)
    s = np.sum(np.where(valid, comps, 0.0), axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(cnt > 0, s / cnt, np.nan)
    return _wrap(out, close)


def _build_portfolio_theme_specs() -> list[FactorSpec]:
    return [
        _make_spec(
            "baker_wurgler_sentiment",
            _baker_wurgler_sentiment,
            {
                "close": "daily.close",
                "volume": "daily.volume",
                "amount": "daily.amount",
                "sw_l1": "industry.sw_l1",
                "limit_up": "limit.up_flag",
            },
            20,
            "sentiment",
            ("散户情绪综合", "bw_sent"),
            "Baker-Wurgler composite sentiment: equal-weight cross-sectional z-score of turnover, industry amount share, new-high/low diff, and limit-up ratio.",
        ),
        _make_spec(
            "sector_relative_strength_20",
            _sector_relative_strength_20,
            {"close": "daily.close", "sw_l1": "industry.sw_l1"},
            20,
            "momentum",
            ("板块相对强度20", "srs_20"),
            "Cross-sectional percentile rank of the stock's SW L1 industry 20-day return.",
        ),
        _make_spec(
            "theme_persistence_20",
            _theme_persistence_20,
            {"amount": "daily.amount", "sw_l1": "industry.sw_l1"},
            20,
            "momentum",
            ("题材持续性20", "tpers_20"),
            "20-day average industry turnover divided by 20-day average total market turnover.",
        ),
    ]


# ---------------------------------------------------------------------------
# 14 & 15. Analyst consensus & extended forecast factors (4 specs)
# ---------------------------------------------------------------------------


def _analyst_eps_growth(eps_fy1: pd.DataFrame, eps_fy2: pd.DataFrame) -> pd.DataFrame:
    e1 = _to_f64(eps_fy1)
    e2 = _to_f64(eps_fy2)
    denom = np.where(np.abs(e1) >= 1e-6, np.abs(e1), np.nan)
    return _wrap(_safe_div_arr(e2 - e1, denom), eps_fy1)


def _analyst_consensus_strength(
    eps_mean: pd.DataFrame, eps_max: pd.DataFrame, eps_min: pd.DataFrame
) -> pd.DataFrame:
    em = _to_f64(eps_mean)
    denom = np.where(np.abs(em) >= 1e-6, np.abs(em), np.nan)
    return _wrap(1.0 - _safe_div_arr(_to_f64(eps_max) - _to_f64(eps_min), denom), eps_mean)


def _analyst_eps_dispersion(
    eps_mean: pd.DataFrame, eps_max: pd.DataFrame, eps_min: pd.DataFrame
) -> pd.DataFrame:
    em = _to_f64(eps_mean)
    denom = np.where(np.abs(em) >= 1e-6, np.abs(em), np.nan)
    return _wrap(_safe_div_arr(_to_f64(eps_max) - _to_f64(eps_min), denom), eps_mean)


def _build_analyst_specs() -> list[FactorSpec]:
    return [
        _make_spec(
            "analyst_consensus_strength",
            _analyst_consensus_strength,
            {
                "eps_mean": "analyst.eps_mean",
                "eps_max": "analyst.eps_max",
                "eps_min": "analyst.eps_min",
            },
            0,
            "sentiment",
            ("analyst_consensus_strength", "预期一致度"),
            "Analyst consensus strength: 1 - (eps_max - eps_min) / |eps_mean|.",
        ),
        _make_spec(
            "analyst_eps_growth",
            _analyst_eps_growth,
            {"eps_fy1": "analyst.eps_mean", "eps_fy2": "analyst.eps_next_year_mean"},
            0,
            "sentiment",
            ("analyst_eps_growth", "预期EPS增长"),
            "Analyst consensus forward EPS growth: (eps_fy2 - eps_fy1) / |eps_fy1|.",
        ),
        _make_spec(
            "analyst_coverage_count",
            _passthrough,
            {"x": "analyst.num_analysts"},
            0,
            "sentiment",
            ("ANALYST_COVERAGE_COUNT", "分析师覆盖数", "覆盖机构数"),
            "Number of covering analyst institutions.",
        ),
        _make_spec(
            "analyst_eps_dispersion",
            _analyst_eps_dispersion,
            {
                "eps_mean": "analyst.eps_mean",
                "eps_max": "analyst.eps_max",
                "eps_min": "analyst.eps_min",
            },
            0,
            "sentiment",
            ("ANALYST_EPS_DISPERSION", "分析师预测分歧度", "预期分歧度EPS"),
            "Analyst EPS forecast dispersion: (eps_max - eps_min) / |eps_mean|.",
        ),
    ]


# ---------------------------------------------------------------------------
# 16. Industry relative valuation factors (2 specs) — industry_relative_valuation.py
# ---------------------------------------------------------------------------


def _industry_relative_pe(pe_ratio: pd.DataFrame, sw_l1: pd.DataFrame) -> pd.DataFrame:
    pe = _to_f64(pe_ratio)
    pe_pos = np.where(np.isfinite(pe) & (pe > 0.0), pe, np.nan)
    groups = _industry_group_ids(sw_l1)
    ind_med, _ = _group_stat_rowwise(pe_pos, groups, stat="median")
    ind_med_pos = np.where(np.isfinite(ind_med) & (ind_med > 0.0), ind_med, np.nan)
    return _wrap(_safe_div_arr(pe_pos, ind_med_pos), pe_ratio)


def _industry_pe_percentile(pe_ratio: pd.DataFrame, sw_l1: pd.DataFrame) -> pd.DataFrame:
    pe = _to_f64(pe_ratio)
    pe_pos = np.where(np.isfinite(pe) & (pe > 0.0), pe, np.nan)
    groups = _industry_group_ids(sw_l1)
    return _wrap(_group_rank_pct_rowwise(pe_pos, groups), pe_ratio)


def _build_industry_relative_valuation_specs() -> list[FactorSpec]:
    return [
        _make_spec(
            "industry_relative_pe",
            _industry_relative_pe,
            {"pe_ratio": "valuation.pe_ratio", "sw_l1": "industry.sw_l1"},
            0,
            "valuation",
            ("INDUSTRY_RELATIVE_PE", "行业相对PE"),
            "Stock PE ratio divided by SW L1 industry median positive PE.",
        ),
        _make_spec(
            "industry_pe_percentile",
            _industry_pe_percentile,
            {"pe_ratio": "valuation.pe_ratio", "sw_l1": "industry.sw_l1"},
            0,
            "valuation",
            ("INDUSTRY_PE_PERCENTILE", "行业PE分位"),
            "Cross-sectional percentile rank of positive PE within SW L1 industry.",
        ),
    ]


# ---------------------------------------------------------------------------
# 17. Industry reversal factors (2 specs) — industry_reversal.py
# ---------------------------------------------------------------------------


def _industry_reversal(close: pd.DataFrame, sw_l1: pd.DataFrame, window: int) -> pd.DataFrame:
    ret = _pct_change_2d(_to_f64(close), window)
    groups = _industry_group_ids(sw_l1)
    ind_ret, _ = _group_stat_rowwise(ret, groups, stat="mean")
    return _wrap(-ind_ret, close)


def _build_industry_reversal_specs() -> list[FactorSpec]:
    return [
        _make_spec(
            "industry_reversal_20d",
            lambda close, sw_l1: _industry_reversal(close, sw_l1, 20),
            {"close": "daily.close", "sw_l1": "industry.sw_l1"},
            20,
            "momentum",
            ("行业反转20日", "ind_rev_20", "INDUSTRY_REVERSAL_20"),
            "20-day industry reversal: negated SW L1 industry 20-day return.",
        ),
        _make_spec(
            "industry_reversal_60d",
            lambda close, sw_l1: _industry_reversal(close, sw_l1, 60),
            {"close": "daily.close", "sw_l1": "industry.sw_l1"},
            60,
            "momentum",
            ("行业反转60日", "ind_rev_60", "INDUSTRY_REVERSAL_60"),
            "60-day industry reversal: negated SW L1 industry 60-day return.",
        ),
    ]


# ---------------------------------------------------------------------------
# 18. Investor attention factors (2 specs) — investor_attention.py
# ---------------------------------------------------------------------------


def _build_investor_attention_specs() -> list[FactorSpec]:
    return [
        _make_spec(
            "institution_participation_degree",
            _passthrough,
            {"x": "attention.institution_participation"},
            0,
            "sentiment",
            ("INSTITUTION_PARTICIPATION_DEGREE", "机构参与度"),
            "Institutional participation degree from stock attention sentiment.",
        ),
        _make_spec(
            "stock_attention_index",
            _passthrough,
            {"x": "attention.stock_attention_index"},
            0,
            "sentiment",
            ("STOCK_ATTENTION_INDEX", "关注指数", "投资者关注指数"),
            "Investor attention index.",
        ),
    ]


# ---------------------------------------------------------------------------
# Public export
# ---------------------------------------------------------------------------


_SECTOR_FLOW_EVENT_BATCH3_FACTORS: tuple[FactorSpec, ...] = tuple(
    _build_industry_dummy_specs()
    + _build_defense_event_specs()
    + _build_defense_sector_specs()
    + _build_fund_flow_specs()
    + _build_event_specs()
    + _build_dragon_tiger_specs()
    + _build_esg_specs()
    + _build_shareholder_structure_specs()
    + _build_consensus_revision_specs()
    + _build_synergy_specs()
    + _build_northbound_specs()
    + _build_portfolio_industry_momentum_specs()
    + _build_portfolio_theme_specs()
    + _build_analyst_specs()
    + _build_industry_relative_valuation_specs()
    + _build_industry_reversal_specs()
    + _build_investor_attention_specs()
)

__all__ = ["_SECTOR_FLOW_EVENT_BATCH3_FACTORS"]
