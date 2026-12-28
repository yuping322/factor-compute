"""Factor family: production. Extracted from the former definitions.py."""

from __future__ import annotations

import numpy as np
import quant_core.factors as qf
import quant_core.indicators as qi

from ..authoring.families import parameterized_spec
from ._shared import _prod_mean


def _prod_rank(panel):
    return qf.cross_rank(panel).fillna(0.5)


def _prod_zscore(panel):
    return qf.cross_zscore(panel, zero_variance="zero")


def _prod_vwap(close, volume, amount):
    del close
    return amount.where(volume > 0).div(volume.where(volume > 0).replace(0, np.nan))


def _prod_amt_std(amount):
    return -_prod_rank(qi.ts_std(amount, window=10, min_periods=1))


def _prod_close_rank_std(close):
    return -_prod_rank(qi.ts_std(_prod_rank(close), window=15, min_periods=1))


def _prod_close_std(close):
    return -_prod_rank(qi.ts_std(close, window=15, min_periods=1))


def _prod_ret_amt_std(close, amount):
    return -_prod_rank(
        qi.ts_std(close.pct_change(fill_method=None) * amount, window=10, min_periods=1)
    )


def _safe_ts_corr(x, y, *, window: int):
    result = qi.ts_corr(x, y, window=window)
    return result.where(np.isfinite(result) & (result.abs() <= 1.0 + 1e-6), np.nan)


def _prod_pv_neg_corr(close, volume):
    return _prod_rank(-_safe_ts_corr(close, volume, window=10))


def _prod_delta_pv_neg_corr(close, volume):
    return _prod_rank(
        -_safe_ts_corr(
            qi.ts_diff(close, periods=5), qi.ts_diff(volume, periods=5), window=15
        )
    )


def _prod_price_momentum(close, *, positive: bool = False):
    value = qi.ts_diff(close, periods=20)
    return _prod_rank(value if positive else -value)


def _prod_ret_vol(close):
    return _prod_rank(
        -qi.ts_std(close.pct_change(fill_method=None), window=15, min_periods=1)
    )


def _prod_ret_vol_combo(close, volume):
    ret = close.pct_change(fill_method=None)
    return _prod_rank(-qi.ts_std(ret * volume, window=15, min_periods=1))


def _prod_reversal_5d(close):
    return -_prod_rank(
        qi.ts_sum(close.pct_change(fill_method=None), window=5, min_periods=1)
    )


def _prod_pv_anomaly_std(close):
    ret = close.pct_change(fill_method=None)
    return -_prod_rank(
        qi.ts_std(-(_prod_zscore(ret) + _prod_zscore(close)), window=15, min_periods=1)
    )


def _prod_vol_mean_decline(amount):
    adv60 = _prod_mean(amount, 60)
    return -_prod_rank(_prod_mean(adv60, 20) - _prod_mean(adv60, 40))


def _prod_amp_vol_std(close, volume):
    z = _prod_zscore(volume) + _prod_zscore(close)
    return -_prod_rank(qi.ts_std(-z, window=13, min_periods=1))


def _prod_intraday_ret_std(open_, close):
    return -_prod_rank(
        qi.ts_std(close.div(open_.replace(0, np.nan)) - 1, window=15, min_periods=1)
    )


def _prod_vwap_price_std(close, volume, amount):
    v = _prod_rank(_prod_vwap(close, volume, amount) * close)
    return -_prod_rank(qi.ts_std(v, window=15, min_periods=1))


def _prod_vwap_vol_combo(close, volume, amount):
    vwap = _prod_vwap(close, volume, amount)
    z = _prod_zscore(vwap) + _prod_zscore(volume)
    return -_prod_rank(qi.ts_std(-z, window=13, min_periods=1))


def _prod_rel_volume_momentum(amount, *, positive: bool = False):
    ratio = amount.div(_prod_mean(amount, 20).replace(0, np.nan))
    value = qi.ema(ratio, span=5)
    return _prod_rank(value if positive else -value)


def _prod_vwap_deviation_decay(close, volume, amount):
    ratio = close.div(_prod_vwap(close, volume, amount).replace(0, np.nan))
    return _prod_rank(-qi.ema(ratio, span=5))


def _prod_low_close_var(close):
    return -_prod_rank(qi.ts_std(close, window=20, min_periods=1) ** 2)


def _prod_low_volume_var(volume):
    return -_prod_rank(qi.ts_std(volume, window=20, min_periods=1) ** 2)


def _prod_volume_amplitude(close, amount):
    z = _prod_zscore(amount) + _prod_zscore(close)
    return -_prod_rank(qi.ts_std(-z, window=13, min_periods=1))


def _prod_vol_exchange_ratio(amount, volume):
    return _prod_rank(
        amount.div(qi.ts_std(volume, window=20, min_periods=1).replace(0, np.nan))
    )


def _prod_fund_flow_corr(close, amount, *, positive: bool = False):
    corr = _safe_ts_corr(close, amount, window=60)
    return _prod_rank(corr if positive else -corr)


def _prod_low_turnover_20d(amount, volume):
    adv20 = _prod_mean(amount, 20)
    ratio = volume.div(adv20.replace(0, np.nan))
    return -_prod_rank(_prod_mean(ratio, 20))


def _prod_market_cap_inv(market_cap):
    return _prod_rank(-market_cap)


def _prod_pb_inv(pb_ratio):
    return _prod_rank(-pb_ratio)


def _efficiency_ratio_20(close):
    change = close.diff(20).abs()
    movement = qi.ts_sum(close.diff().abs(), window=20)
    return change.div(movement + 1e-12)


def _kama_ratio_20(close):
    return close.div(qi.kama(close, window=20)) - 1.0


def _ma_multi_align(close):
    ma5, ma10 = qi.ma(close, window=5), qi.ma(close, window=10)
    ma20, ma60 = qi.ma(close, window=20), qi.ma(close, window=60)
    return (
        (ma5 > ma10).astype(float)
        + (ma10 > ma20).astype(float)
        + (ma20 > ma60).astype(float)
    ) / 3.0


def _zero_return_ratio(close):
    ret = close.pct_change(fill_method=None)
    valid = ret.notna()
    zeros = (ret.abs() < 1e-6).where(valid)
    return qi.ts_sum(zeros, window=20, min_periods=10).div(
        qi.ts_count(valid, window=20, min_periods=10)
    )


_MISC_COMPAT_FACTORS = (
    parameterized_spec(
        name="efficiency_ratio_20",
        function=_efficiency_ratio_20,
        inputs={"close": "daily.close"},
        lookback=20,
        category="technical",
        aliases=("ER_20",),
    ),
    parameterized_spec(
        name="kama_ratio_20",
        function=_kama_ratio_20,
        inputs={"close": "daily.close"},
        lookback=20,
        category="technical",
        aliases=("KAMA_RATIO_20",),
    ),
    parameterized_spec(
        name="ma_multi_align",
        function=_ma_multi_align,
        inputs={"close": "daily.close"},
        lookback=60,
        category="technical",
        aliases=("MA_MULTI_ALIGN",),
    ),
    parameterized_spec(
        name="zero_return_ratio",
        function=_zero_return_ratio,
        inputs={"close": "daily.close"},
        lookback=20,
        category="liquidity",
        aliases=("ZERO_RETURN_RATIO", "零收益比率", "lot_proxy"),
    ),
)


_PRODUCTION_FACTORS = (
    parameterized_spec(
        name="prod_amt_std",
        function=_prod_amt_std,
        inputs={"amount": "daily.amount"},
        lookback=10,
        category="production",
        aliases=("PROD_AMT_STD",),
    ),
    parameterized_spec(
        name="prod_close_rank_std",
        function=_prod_close_rank_std,
        inputs={"close": "daily.close"},
        lookback=15,
        category="production",
        aliases=("PROD_CLOSE_RANK_STD",),
    ),
    parameterized_spec(
        name="prod_close_std",
        function=_prod_close_std,
        inputs={"close": "daily.close"},
        lookback=15,
        category="production",
        aliases=("PROD_CLOSE_STD",),
    ),
    parameterized_spec(
        name="prod_ret_amt_std",
        function=_prod_ret_amt_std,
        inputs={"close": "daily.close", "amount": "daily.amount"},
        lookback=10,
        category="production",
        aliases=("PROD_RET_AMT_STD",),
    ),
    parameterized_spec(
        name="prod_pv_neg_corr_10d",
        function=_prod_pv_neg_corr,
        inputs={"close": "daily.close", "volume": "daily.volume"},
        lookback=10,
        category="production",
        aliases=("PROD_PV_NEG_CORR_10D",),
    ),
    parameterized_spec(
        name="prod_delta_pv_neg_corr",
        function=_prod_delta_pv_neg_corr,
        inputs={"close": "daily.close", "volume": "daily.volume"},
        lookback=20,
        category="production",
        aliases=("PROD_DELTA_PV_NEG_CORR",),
    ),
    parameterized_spec(
        name="prod_indneut_price_momentum",
        function=_prod_price_momentum,
        inputs={"close": "daily.close"},
        params={"positive": False},
        lookback=20,
        category="production",
        aliases=("PROD_INDNEUT_PRICE_MOMENTUM",),
    ),
    parameterized_spec(
        name="prod_indneut_price_momentum_pos",
        function=_prod_price_momentum,
        inputs={"close": "daily.close"},
        params={"positive": True},
        lookback=20,
        category="production",
        aliases=("PROD_INDNEUT_PRICE_MOMENTUM_POS",),
    ),
    parameterized_spec(
        name="prod_indneut_ret_vol",
        function=_prod_ret_vol,
        inputs={"close": "daily.close"},
        lookback=15,
        category="production",
        aliases=("PROD_INDNEUT_RET_VOL",),
    ),
    parameterized_spec(
        name="prod_ret_vol_combo",
        function=_prod_ret_vol_combo,
        inputs={"close": "daily.close", "volume": "daily.volume"},
        lookback=15,
        category="production",
        aliases=("PROD_RET_VOL_COMBO",),
    ),
    parameterized_spec(
        name="prod_reversal_5d",
        function=_prod_reversal_5d,
        inputs={"close": "daily.close"},
        lookback=5,
        category="production",
        aliases=("PROD_REVERSAL_5D",),
    ),
    parameterized_spec(
        name="prod_pv_anomaly_std",
        function=_prod_pv_anomaly_std,
        inputs={"close": "daily.close"},
        lookback=15,
        category="production",
        aliases=("PROD_PV_ANOMALY_STD",),
    ),
    parameterized_spec(
        name="prod_vol_mean_decline",
        function=_prod_vol_mean_decline,
        inputs={"amount": "daily.amount"},
        lookback=100,
        category="production",
        aliases=("PROD_VOL_MEAN_DECLINE",),
    ),
    parameterized_spec(
        name="prod_amp_vol_std",
        function=_prod_amp_vol_std,
        inputs={"close": "daily.close", "volume": "daily.volume"},
        lookback=13,
        category="production",
        aliases=("PROD_AMP_VOL_STD",),
    ),
    parameterized_spec(
        name="prod_indneut_ret_amt_std",
        function=_prod_ret_amt_std,
        inputs={"close": "daily.close", "amount": "daily.amount"},
        lookback=10,
        category="production",
        aliases=("PROD_INDNEUT_RET_AMT_STD",),
    ),
    parameterized_spec(
        name="prod_intraday_ret_std",
        function=_prod_intraday_ret_std,
        inputs={"open_": "daily.open", "close": "daily.close"},
        lookback=15,
        category="production",
        aliases=("PROD_INTRADAY_RET_STD",),
    ),
    parameterized_spec(
        name="prod_vwap_price_std",
        function=_prod_vwap_price_std,
        inputs={
            "close": "daily.close",
            "volume": "daily.volume",
            "amount": "daily.amount",
        },
        lookback=15,
        category="production",
        aliases=("PROD_VWAP_PRICE_STD",),
    ),
    parameterized_spec(
        name="prod_vwap_vol_combo",
        function=_prod_vwap_vol_combo,
        inputs={
            "close": "daily.close",
            "volume": "daily.volume",
            "amount": "daily.amount",
        },
        lookback=13,
        category="production",
        aliases=("PROD_VWAP_VOL_COMBO",),
    ),
    parameterized_spec(
        name="prod_indneut_pv_neg_corr",
        function=_prod_pv_neg_corr,
        inputs={"close": "daily.close", "volume": "daily.volume"},
        lookback=10,
        category="production",
        aliases=("PROD_INDNEUT_PV_NEG_CORR",),
    ),
    parameterized_spec(
        name="prod_rel_volume_momentum",
        function=_prod_rel_volume_momentum,
        inputs={"amount": "daily.amount"},
        params={"positive": False},
        lookback=25,
        category="production",
        aliases=("PROD_REL_VOLUME_MOMENTUM",),
    ),
    parameterized_spec(
        name="prod_rel_volume_momentum_pos",
        function=_prod_rel_volume_momentum,
        inputs={"amount": "daily.amount"},
        params={"positive": True},
        lookback=25,
        category="production",
        aliases=("PROD_REL_VOLUME_MOMENTUM_POS",),
    ),
    parameterized_spec(
        name="prod_vwap_deviation_decay",
        function=_prod_vwap_deviation_decay,
        inputs={
            "close": "daily.close",
            "volume": "daily.volume",
            "amount": "daily.amount",
        },
        lookback=5,
        category="production",
        aliases=("PROD_VWAP_DEVIATION_DECAY",),
    ),
    parameterized_spec(
        name="prod_low_close_var",
        function=_prod_low_close_var,
        inputs={"close": "daily.close"},
        lookback=20,
        category="production",
        aliases=("PROD_LOW_CLOSE_VAR",),
    ),
    parameterized_spec(
        name="prod_low_volume_var",
        function=_prod_low_volume_var,
        inputs={"volume": "daily.volume"},
        lookback=20,
        category="production",
        aliases=("PROD_LOW_VOLUME_VAR",),
    ),
    parameterized_spec(
        name="prod_volume_amplitude",
        function=_prod_volume_amplitude,
        inputs={"close": "daily.close", "amount": "daily.amount"},
        lookback=13,
        category="production",
        aliases=("PROD_VOLUME_AMPLITUDE",),
    ),
    parameterized_spec(
        name="prod_vol_exchange_ratio",
        function=_prod_vol_exchange_ratio,
        inputs={"amount": "daily.amount", "volume": "daily.volume"},
        lookback=20,
        category="production",
        aliases=("PROD_VOL_EXCHANGE_RATIO",),
    ),
    parameterized_spec(
        name="prod_fund_flow_corr",
        function=_prod_fund_flow_corr,
        inputs={"close": "daily.close", "amount": "daily.amount"},
        params={"positive": False},
        lookback=60,
        category="production",
        aliases=("PROD_FUND_FLOW_CORR",),
    ),
    parameterized_spec(
        name="prod_fund_flow_corr_pos",
        function=_prod_fund_flow_corr,
        inputs={"close": "daily.close", "amount": "daily.amount"},
        params={"positive": True},
        lookback=60,
        category="production",
        aliases=("PROD_FUND_FLOW_CORR_POS",),
    ),
    parameterized_spec(
        name="prod_low_turnover_20d",
        function=_prod_low_turnover_20d,
        inputs={"amount": "daily.amount", "volume": "daily.volume"},
        lookback=40,
        category="production",
        aliases=("PROD_LOW_TURNOVER_20D",),
    ),
    parameterized_spec(
        name="prod_market_cap_inv",
        function=_prod_market_cap_inv,
        inputs={"market_cap": "fundamental.market_cap"},
        category="production",
        aliases=("PROD_MARKET_CAP_INV",),
    ),
    parameterized_spec(
        name="prod_pb_inv",
        function=_prod_pb_inv,
        inputs={"pb_ratio": "fundamental.pb_ratio"},
        category="production",
        aliases=("PROD_PB_INV",),
    ),
)
