"""Batch 2A declarative panel expression factors: Alpha191 (99), Alpha101 (2), Qlib Alpha158 (17), Expression (5).

All 123 factors are compiled strictly through ``authoring.expressions.expression_spec``
using vectorized, strictly causal panel operators (zero Python loops, zero pandas
``.rolling()``/``.ewm()``, zero lookahead).
"""

from __future__ import annotations

from ..authoring.expressions import expression_spec

_C = {"close": "daily.close"}
_OC = {"open": "daily.open", "close": "daily.close"}
_HLC = {"high": "daily.high", "low": "daily.low", "close": "daily.close"}
_OHLC = {
    "open": "daily.open",
    "high": "daily.high",
    "low": "daily.low",
    "close": "daily.close",
}
_CV = {"close": "daily.close", "volume": "daily.volume"}
_OCV = {"open": "daily.open", "close": "daily.close", "volume": "daily.volume"}
_HLCV = {
    "high": "daily.high",
    "low": "daily.low",
    "close": "daily.close",
    "volume": "daily.volume",
}
_OHLCV = {
    "open": "daily.open",
    "high": "daily.high",
    "low": "daily.low",
    "close": "daily.close",
    "volume": "daily.volume",
}
_OHLCVA = {
    "open": "daily.open",
    "high": "daily.high",
    "low": "daily.low",
    "close": "daily.close",
    "volume": "daily.volume",
    "amount": "daily.amount",
}
_CVA = {"close": "daily.close", "volume": "daily.volume", "amount": "daily.amount"}
_HLCVA = {
    "high": "daily.high",
    "low": "daily.low",
    "close": "daily.close",
    "volume": "daily.volume",
    "amount": "daily.amount",
}
_OCVA = {
    "open": "daily.open",
    "close": "daily.close",
    "volume": "daily.volume",
    "amount": "daily.amount",
}


def _spec(name: str, expr: str, inputs: dict[str, str], lookback: int, category: str):
    return expression_spec(
        name=name,
        expression=expr,
        inputs=inputs,
        lookback=lookback,
        category=category,
    )


# ---------------------------------------------------------------------------
# Alpha101 remaining (2)
# ---------------------------------------------------------------------------
_ALPHA101_BATCH2 = (
    _spec(
        "alpha101_001",
        "rank(ts_argmax(where(delta(close, 1) / delay(close, 1) < 0, ts_std(delta(close, 1) / delay(close, 1), 20), close) ** 2, window=5)) - 0.5",
        _C,
        30,
        "alpha101",
    ),
    _spec(
        "alpha101_021",
        "where(ts_mean(close, 8) + ts_std(close, 8) < ts_mean(close, 2), -1.0, where(ts_mean(close, 2) < ts_mean(close, 8) - ts_std(close, 8), 1.0, where(volume / ts_mean(volume, 20) >= 1.0, 1.0, -1.0)))",
        _CV,
        25,
        "alpha101",
    ),
)

# ---------------------------------------------------------------------------
# Expression commercial compat (5)
# ---------------------------------------------------------------------------
_EXPRESSION_BATCH2 = (
    _spec("Price1M", "2.0 * close / ts_mean(close, 21) - 1.0", _C, 21, "expression"),
    _spec("Price3M", "2.0 * close / ts_mean(close, 63) - 1.0", _C, 63, "expression"),
    _spec("Price1Y", "2.0 * close / ts_mean(close, 250) - 1.0", _C, 250, "expression"),
    _spec("Volume1M", "2.0 * volume / ts_mean(volume, 21) - 1.0", {"volume": "daily.volume"}, 21, "expression"),
    _spec("SVMA", "ts_mean(volume, 5) / ts_mean(volume, 20)", {"volume": "daily.volume"}, 20, "expression"),
)

# ---------------------------------------------------------------------------
# Qlib Alpha158 remaining (17)
# ---------------------------------------------------------------------------
_QLIB_ALPHA158_BATCH2 = (
    _spec("qlib_alpha158_MOM5", "close / delay(close, 5) - 1.0", _C, 6, "qlib"),
    _spec("qlib_alpha158_MOM10", "close / delay(close, 10) - 1.0", _C, 11, "qlib"),
    _spec("qlib_alpha158_MOM20", "close / delay(close, 20) - 1.0", _C, 21, "qlib"),
    _spec("qlib_alpha158_MOM30", "close / delay(close, 30) - 1.0", _C, 31, "qlib"),
    _spec("qlib_alpha158_RSI10", "rsi(close, window=10)", _C, 15, "qlib"),
    _spec("qlib_alpha158_RSI14", "rsi(close, window=14)", _C, 20, "qlib"),
    _spec("qlib_alpha158_RSI20", "rsi(close, window=20)", _C, 25, "qlib"),
    _spec("qlib_alpha158_VOL10", "ts_std(delta(close, 1) / delay(close, 1), 10)", _C, 12, "qlib"),
    _spec("qlib_alpha158_VOL20", "ts_std(delta(close, 1) / delay(close, 1), 20)", _C, 22, "qlib"),
    _spec("qlib_alpha158_VOL30", "ts_std(delta(close, 1) / delay(close, 1), 30)", _C, 32, "qlib"),
    _spec("qlib_alpha158_SKEW10", "ts_skew(delta(close, 1) / delay(close, 1), 10)", _C, 12, "qlib"),
    _spec("qlib_alpha158_SKEW20", "ts_skew(delta(close, 1) / delay(close, 1), 20)", _C, 22, "qlib"),
    _spec("qlib_alpha158_KURT10", "ts_kurt(delta(close, 1) / delay(close, 1), 10)", _C, 12, "qlib"),
    _spec("qlib_alpha158_KURT20", "ts_kurt(delta(close, 1) / delay(close, 1), 20)", _C, 22, "qlib"),
    _spec("qlib_alpha158_VMEAN5", "ts_mean(volume, 5) / volume", {"volume": "daily.volume"}, 6, "qlib"),
    _spec("qlib_alpha158_VMEAN10", "ts_mean(volume, 10) / volume", {"volume": "daily.volume"}, 11, "qlib"),
    _spec("qlib_alpha158_VMEAN20", "ts_mean(volume, 20) / volume", {"volume": "daily.volume"}, 21, "qlib"),
)

# ---------------------------------------------------------------------------
# jk2bt Alpha191 variants (3)
# ---------------------------------------------------------------------------
_JK2BT_ALPHA191_BATCH2 = (
    _spec(
        "jk2bt_alpha191_006",
        "-1.0 * ((open - ts_mean(close, 5)) / close) * rank(volume)",
        _OCV,
        6,
        "alpha191",
    ),
    _spec(
        "jk2bt_alpha191_015",
        "(high / close - 1.0) * rank(volume)",
        _HLCV,
        2,
        "alpha191",
    ),
    _spec(
        "jk2bt_alpha191_026",
        "-1.0 * (ts_sum(close, 5) - delay(ts_sum(close, 5), 1)) * rank(ts_sum(volume, 20))",
        _CV,
        21,
        "alpha191",
    ),
)

# ---------------------------------------------------------------------------
# Guotai Junan Alpha191 remaining (96) — strictly causal declarative specs
# ---------------------------------------------------------------------------
_ALPHA191_BATCH2 = (
    _spec(
        "alpha191_001",
        "-1.0 * ts_corr(rank(delta(log(volume + 1.0), 1)), rank((close - open) / open), 6)",
        _OCV,
        10,
        "alpha191",
    ),
    _spec(
        "alpha191_003",
        "ts_sum(where(close == delay(close, 1), 0.0, close - where(close > delay(close, 1), min2(low, delay(close, 1)), max2(high, delay(close, 1)))), 6)",
        _HLC,
        8,
        "alpha191",
    ),
    _spec(
        "alpha191_023",
        "100.0 * sma(where(close > delay(close, 1), ts_std(close, 20), 0.0), 20, 1) / (sma(where(close > delay(close, 1), ts_std(close, 20), 0.0), 20, 1) + sma(where(close <= delay(close, 1), ts_std(close, 20), 0.0), 20, 1))",
        _C,
        40,
        "alpha191",
    ),
    _spec(
        "alpha191_024",
        "sma(close - delay(close, 5), 5, 1)",
        _C,
        15,
        "alpha191",
    ),
    _spec(
        "alpha191_025",
        "(-1.0 * rank(delta(close, 7) * (1.0 - rank(decay_linear(volume / ts_mean(volume, 20), 9))))) * (1.0 + rank(ts_sum(delta(close, 1) / delay(close, 1), 250)))",
        _CV,
        252,
        "alpha191",
    ),
    _spec(
        "alpha191_026",
        "(ts_sum(close, 7) / 7.0 - close) + ts_corr(amount / volume, delay(close, 5), 230)",
        _CVA,
        240,
        "alpha191",
    ),
    _spec(
        "alpha191_032",
        "-1.0 * ts_sum(rank(ts_corr(rank(high), rank(volume), 3)), 3)",
        {"high": "daily.high", "volume": "daily.volume"},
        8,
        "alpha191",
    ),
    _spec(
        "alpha191_034",
        "ts_mean(close, 12) / close",
        _C,
        12,
        "alpha191",
    ),
    _spec(
        "alpha191_035",
        "-1.0 * min2(rank(decay_linear(delta(open, 1), 15)), rank(decay_linear(ts_corr(volume, open * 0.65 + open * 0.35, 17), 7)))",
        {"open": "daily.open", "volume": "daily.volume"},
        30,
        "alpha191",
    ),
    _spec(
        "alpha191_036",
        "rank(ts_sum(ts_corr(rank(volume), rank(amount / volume), 6), 2))",
        {"volume": "daily.volume", "amount": "daily.amount"},
        10,
        "alpha191",
    ),
    _spec(
        "alpha191_038",
        "where(ts_sum(high, 20) / 20.0 < high, -1.0 * delta(high, 2), 0.0)",
        {"high": "daily.high"},
        22,
        "alpha191",
    ),
    _spec(
        "alpha191_043",
        "ts_sum(where(close > delay(close, 1), volume, where(close < delay(close, 1), -1.0 * volume, 0.0)), 6)",
        _CV,
        8,
        "alpha191",
    ),
    _spec(
        "alpha191_044",
        "ts_rank(decay_linear(ts_corr(low, ts_mean(volume, 10), 7), 6), 4) + ts_rank(decay_linear(delta(amount / volume, 3), 10), 15)",
        {"low": "daily.low", "volume": "daily.volume", "amount": "daily.amount"},
        35,
        "alpha191",
    ),
    _spec(
        "alpha191_052",
        "100.0 * ts_sum(max2(0.0, high - delay((high + low + close) / 3.0, 1)), 26) / ts_sum(max2(0.0, delay((high + low + close) / 3.0, 1) - low), 26)",
        _HLC,
        28,
        "alpha191",
    ),
    _spec(
        "alpha191_053",
        "100.0 * count(close > delay(close, 1), 12) / 12.0",
        _C,
        14,
        "alpha191",
    ),
    _spec(
        "alpha191_054",
        "-1.0 * rank(ts_std(abs(close - open), 10) + (close - open) + ts_corr(close, open, 10))",
        _OC,
        12,
        "alpha191",
    ),
    _spec(
        "alpha191_058",
        "100.0 * count(close > delay(close, 1), 20) / 20.0",
        _C,
        22,
        "alpha191",
    ),
    _spec(
        "alpha191_061",
        "-1.0 * max2(rank(decay_linear(delta(amount / volume, 1), 12)), rank(decay_linear(rank(ts_corr(low, ts_mean(volume, 80), 8)), 17)))",
        {"low": "daily.low", "volume": "daily.volume", "amount": "daily.amount"},
        105,
        "alpha191",
    ),
    _spec(
        "alpha191_070",
        "ts_std(amount, 6)",
        {"amount": "daily.amount"},
        6,
        "alpha191",
    ),
    _spec(
        "alpha191_071",
        "100.0 * (close - ts_mean(close, 24)) / ts_mean(close, 24)",
        _C,
        24,
        "alpha191",
    ),
    _spec(
        "alpha191_072",
        "sma(100.0 * (ts_max(high, 6) - close) / (ts_max(high, 6) - ts_min(low, 6)), 15, 1)",
        _HLC,
        25,
        "alpha191",
    ),
    _spec(
        "alpha191_073",
        "-1.0 * (ts_rank(decay_linear(decay_linear(ts_corr(close, volume, 10), 16), 4), 5) - rank(decay_linear(ts_corr(amount / volume, ts_mean(volume, 30), 4), 3)))",
        _CVA,
        40,
        "alpha191",
    ),
    _spec(
        "alpha191_074",
        "rank(ts_corr(ts_sum(low * 0.35 + (amount / volume) * 0.65, 20), ts_sum(ts_mean(volume, 40), 20), 7)) + rank(ts_corr(rank(amount / volume), rank(volume), 6))",
        {"low": "daily.low", "volume": "daily.volume", "amount": "daily.amount"},
        70,
        "alpha191",
    ),
    _spec(
        "alpha191_075",
        "count(close > open, 50) / 50.0",
        _OC,
        50,
        "alpha191",
    ),
    _spec(
        "alpha191_080",
        "100.0 * (volume - delay(volume, 5)) / delay(volume, 5)",
        {"volume": "daily.volume"},
        6,
        "alpha191",
    ),
    _spec(
        "alpha191_082",
        "sma(100.0 * (ts_max(high, 6) - close) / (ts_max(high, 6) - ts_min(low, 6)), 20, 1)",
        _HLC,
        30,
        "alpha191",
    ),
    _spec(
        "alpha191_083",
        "-1.0 * rank(ts_cov(rank(high), rank(volume), 5))",
        {"high": "daily.high", "volume": "daily.volume"},
        6,
        "alpha191",
    ),
    _spec(
        "alpha191_087",
        "-1.0 * (rank(decay_linear(delta(amount / volume, 4), 7)) + ts_rank(decay_linear((low - (amount / volume)) / (open - (high + low) / 2.0), 11), 7))",
        _OHLCVA,
        25,
        "alpha191",
    ),
    _spec(
        "alpha191_088",
        "100.0 * (close - delay(close, 20)) / delay(close, 20)",
        _C,
        21,
        "alpha191",
    ),
    _spec(
        "alpha191_089",
        "2.0 * (sma(close, 13, 2) - sma(close, 27, 2) - sma(sma(close, 13, 2) - sma(close, 27, 2), 10, 2))",
        _C,
        40,
        "alpha191",
    ),
    _spec(
        "alpha191_090",
        "-1.0 * rank(ts_corr(rank(amount / volume), rank(volume), 5))",
        {"volume": "daily.volume", "amount": "daily.amount"},
        6,
        "alpha191",
    ),
    _spec(
        "alpha191_095",
        "ts_std(amount, 20)",
        {"amount": "daily.amount"},
        20,
        "alpha191",
    ),
    _spec(
        "alpha191_096",
        "sma(sma(100.0 * (close - ts_min(low, 9)) / (ts_max(high, 9) - ts_min(low, 9)), 3, 1), 3, 1)",
        _HLC,
        20,
        "alpha191",
    ),
    _spec(
        "alpha191_098",
        "where(delta(ts_sum(close, 100) / 100.0, 100) / delay(close, 100) <= 0.05, -1.0 * (close - ts_min(close, 100)), -1.0 * delta(close, 3))",
        _C,
        205,
        "alpha191",
    ),
    _spec(
        "alpha191_101",
        "where(rank(ts_corr(close, ts_sum(ts_mean(volume, 30), 37), 15)) < rank(ts_corr(rank(high * 0.1 + (amount / volume) * 0.9), rank(volume), 11)), -1.0, 1.0)",
        _HLCVA,
        85,
        "alpha191",
    ),
    _spec(
        "alpha191_102",
        "100.0 * sma(max2(volume - delay(volume, 1), 0.0), 6, 1) / sma(abs(volume - delay(volume, 1)), 6, 1)",
        {"volume": "daily.volume"},
        15,
        "alpha191",
    ),
    _spec(
        "alpha191_104",
        "-1.0 * delta(ts_corr(high, volume, 5), 5) * rank(ts_std(close, 20))",
        _HLCV,
        22,
        "alpha191",
    ),
    _spec(
        "alpha191_105",
        "-1.0 * ts_corr(rank(open), rank(volume), 10)",
        {"open": "daily.open", "volume": "daily.volume"},
        10,
        "alpha191",
    ),
    _spec(
        "alpha191_106",
        "close - delay(close, 20)",
        _C,
        21,
        "alpha191",
    ),
    _spec(
        "alpha191_107",
        "-1.0 * rank(open - delay(high, 1)) * rank(open - delay(close, 1)) * rank(open - delay(low, 1))",
        _OHLC,
        3,
        "alpha191",
    ),
    _spec(
        "alpha191_108",
        "-1.0 * (rank(high - ts_min(high, 2)) ** rank(ts_corr(amount / volume, ts_mean(volume, 120), 6)))",
        {"high": "daily.high", "volume": "daily.volume", "amount": "daily.amount"},
        130,
        "alpha191",
    ),
    _spec(
        "alpha191_109",
        "sma(high - low, 10, 2) / sma(sma(high - low, 10, 2), 10, 2)",
        {"high": "daily.high", "low": "daily.low"},
        30,
        "alpha191",
    ),
    _spec(
        "alpha191_110",
        "100.0 * ts_sum(max2(0.0, high - delay(close, 1)), 20) / ts_sum(max2(0.0, delay(close, 1) - low), 20)",
        _HLC,
        22,
        "alpha191",
    ),
    _spec(
        "alpha191_111",
        "sma(volume * ((close - low) - (high - close)) / (high - low), 11, 2) - sma(volume * ((close - low) - (high - close)) / (high - low), 4, 2)",
        _HLCV,
        20,
        "alpha191",
    ),
    _spec(
        "alpha191_112",
        "100.0 * (ts_sum(where(close - delay(close, 1) > 0.0, close - delay(close, 1), 0.0), 12) - ts_sum(where(close - delay(close, 1) < 0.0, abs(close - delay(close, 1)), 0.0), 12)) / (ts_sum(where(close - delay(close, 1) > 0.0, close - delay(close, 1), 0.0), 12) + ts_sum(where(close - delay(close, 1) < 0.0, abs(close - delay(close, 1)), 0.0), 12))",
        _C,
        14,
        "alpha191",
    ),
    _spec(
        "alpha191_113",
        "-1.0 * rank(ts_sum(delay(close, 5), 20) / 20.0) * ts_corr(close, volume, 2) * rank(ts_corr(ts_sum(close, 5), ts_sum(close, 20), 2))",
        _CV,
        30,
        "alpha191",
    ),
    _spec(
        "alpha191_114",
        "rank(delay((high - low) / (ts_sum(close, 5) / 5.0), 2)) * rank(rank(volume)) / (((high - low) / (ts_sum(close, 5) / 5.0)) / ((amount / volume) - close))",
        _HLCVA,
        10,
        "alpha191",
    ),
    _spec(
        "alpha191_116",
        "ts_slope(close, window=20)",
        _C,
        20,
        "alpha191",
    ),
    _spec(
        "alpha191_118",
        "100.0 * ts_sum(high - open, 20) / ts_sum(open - low, 20)",
        {"open": "daily.open", "high": "daily.high", "low": "daily.low"},
        20,
        "alpha191",
    ),
    _spec(
        "alpha191_119",
        "rank(decay_linear(ts_corr(amount / volume, ts_sum(ts_mean(volume, 5), 26), 5), 7)) - rank(decay_linear(ts_rank(ts_min(ts_corr(rank(open), rank(ts_mean(volume, 15)), 21), 9), 7), 8))",
        _OCVA,
        55,
        "alpha191",
    ),
    _spec(
        "alpha191_121",
        "-1.0 * (rank((amount / volume) - ts_min(amount / volume, 12)) ** ts_rank(ts_corr(ts_rank(amount / volume, 20), ts_rank(ts_mean(volume, 60), 2), 18), 3))",
        {"volume": "daily.volume", "amount": "daily.amount"},
        85,
        "alpha191",
    ),
    _spec(
        "alpha191_122",
        "(sma(sma(sma(log(close), 13, 2), 13, 2), 13, 2) - delay(sma(sma(sma(log(close), 13, 2), 13, 2), 13, 2), 1)) / delay(sma(sma(sma(log(close), 13, 2), 13, 2), 13, 2), 1)",
        _C,
        45,
        "alpha191",
    ),
    _spec(
        "alpha191_124",
        "(close - (amount / volume)) / decay_linear(rank(ts_max(close, 30)), 2)",
        _CVA,
        35,
        "alpha191",
    ),
    _spec(
        "alpha191_125",
        "rank(decay_linear(ts_corr(amount / volume, ts_mean(volume, 80), 17), 20)) / rank(decay_linear(delta(close * 0.5 + (amount / volume) * 0.5, 3), 16))",
        _CVA,
        120,
        "alpha191",
    ),
    _spec(
        "alpha191_127",
        "sqrt(ts_mean((100.0 * (close - ts_max(close, 12)) / ts_max(close, 12)) ** 2, 12))",
        _C,
        25,
        "alpha191",
    ),
    _spec(
        "alpha191_128",
        "100.0 - 100.0 / (1.0 + ts_sum(where((high + low + close) / 3.0 > delay((high + low + close) / 3.0, 1), (high + low + close) / 3.0 * volume, 0.0), 14) / ts_sum(where((high + low + close) / 3.0 < delay((high + low + close) / 3.0, 1), (high + low + close) / 3.0 * volume, 0.0), 14))",
        _HLCV,
        16,
        "alpha191",
    ),
    _spec(
        "alpha191_130",
        "rank(decay_linear(ts_corr((high + low) / 2.0, ts_mean(volume, 40), 9), 10)) / rank(decay_linear(ts_corr(rank(amount / volume), rank(volume), 7), 3))",
        {"high": "daily.high", "low": "daily.low", "volume": "daily.volume", "amount": "daily.amount"},
        60,
        "alpha191",
    ),
    _spec(
        "alpha191_132",
        "ts_mean(amount, 20)",
        {"amount": "daily.amount"},
        20,
        "alpha191",
    ),
    _spec(
        "alpha191_133",
        "100.0 * (20.0 - highday(high, 20)) / 20.0 - 100.0 * (20.0 - lowday(low, 20)) / 20.0",
        {"high": "daily.high", "low": "daily.low"},
        22,
        "alpha191",
    ),
    _spec(
        "alpha191_134",
        "((close - delay(close, 12)) / delay(close, 12)) * volume",
        _CV,
        13,
        "alpha191",
    ),
    _spec(
        "alpha191_135",
        "sma(delay(close / delay(close, 20), 1), 20, 1)",
        _C,
        45,
        "alpha191",
    ),
    _spec(
        "alpha191_137",
        "16.0 * (close - delay(close, 1) + (close - open) / 2.0 + delay(close, 1) - delay(open, 1)) / max2(abs(high - delay(close, 1)), max2(abs(low - delay(close, 1)), abs(high - low))) * max2(abs(high - delay(close, 1)), abs(low - delay(close, 1)))",
        _OHLC,
        3,
        "alpha191",
    ),
    _spec(
        "alpha191_139",
        "-1.0 * ts_corr(open, volume, 10)",
        {"open": "daily.open", "volume": "daily.volume"},
        10,
        "alpha191",
    ),
    _spec(
        "alpha191_140",
        "min2(rank(decay_linear(rank(open) + rank(low) - rank(high) - rank(close), 8)), ts_rank(decay_linear(ts_corr(ts_rank(close, 8), ts_rank(ts_mean(volume, 60), 20), 8), 7), 3))",
        _OHLCV,
        95,
        "alpha191",
    ),
    _spec(
        "alpha191_141",
        "-1.0 * rank(ts_corr(rank(high), rank(ts_mean(volume, 15)), 9))",
        {"high": "daily.high", "volume": "daily.volume"},
        25,
        "alpha191",
    ),
    _spec(
        "alpha191_143",
        "(close - delay(close, 1)) / delay(close, 1)",
        _C,
        2,
        "alpha191",
    ),
    _spec(
        "alpha191_144",
        "sumif(abs(close / delay(close, 1) - 1.0) / amount, 20, close < delay(close, 1)) / count(close < delay(close, 1), 20)",
        {"close": "daily.close", "amount": "daily.amount"},
        22,
        "alpha191",
    ),
    _spec(
        "alpha191_145",
        "100.0 * (ts_mean(volume, 9) - ts_mean(volume, 26)) / ts_mean(volume, 12)",
        {"volume": "daily.volume"},
        26,
        "alpha191",
    ),
    _spec(
        "alpha191_146",
        "ts_mean((close - delay(close, 1)) / delay(close, 1) - sma((close - delay(close, 1)) / delay(close, 1), 61, 2), 20) * ((close - delay(close, 1)) / delay(close, 1) - sma((close - delay(close, 1)) / delay(close, 1), 61, 2)) / sma(((close - delay(close, 1)) / delay(close, 1) - ((close - delay(close, 1)) / delay(close, 1) - sma((close - delay(close, 1)) / delay(close, 1), 61, 2))) ** 2, 60, 2)",
        _C,
        85,
        "alpha191",
    ),
    _spec(
        "alpha191_149",
        "ts_slope(close, window=12)",
        _C,
        12,
        "alpha191",
    ),
    _spec(
        "alpha191_151",
        "sma(close - delay(close, 20), 20, 1)",
        _C,
        45,
        "alpha191",
    ),
    _spec(
        "alpha191_153",
        "(ts_mean(close, 3) + ts_mean(close, 6) + ts_mean(close, 12) + ts_mean(close, 24)) / 4.0",
        _C,
        24,
        "alpha191",
    ),
    _spec(
        "alpha191_154",
        "where((amount / volume) - ts_min(amount / volume, 16) < ts_corr(amount / volume, ts_mean(volume, 180), 18), 1.0, 0.0)",
        {"volume": "daily.volume", "amount": "daily.amount"},
        200,
        "alpha191",
    ),
    _spec(
        "alpha191_156",
        "-1.0 * max2(rank(decay_linear(delta(amount / volume, 5), 3)), rank(decay_linear(-1.0 * delta(open * 0.15 + low * 0.85, 2) / (open * 0.15 + low * 0.85), 3)))",
        {"open": "daily.open", "low": "daily.low", "volume": "daily.volume", "amount": "daily.amount"},
        12,
        "alpha191",
    ),
    _spec(
        "alpha191_157",
        "ts_min(ts_product(rank(rank(log(ts_sum(ts_min(rank(rank(-1.0 * rank(delta(close - 1.0, 5)))), 2), 1)))), window=1), 5) + ts_rank(delay(-1.0 * (delta(close, 1) / delay(close, 1)), 6), 5)",
        _C,
        15,
        "alpha191",
    ),
    _spec(
        "alpha191_159",
        "100.0 * (((close - ts_sum(min2(low, delay(close, 1)), 6)) / ts_sum(max2(high, delay(close, 1)) - min2(low, delay(close, 1)), 6)) * 12.0 * 24.0 + ((close - ts_sum(min2(low, delay(close, 1)), 12)) / ts_sum(max2(high, delay(close, 1)) - min2(low, delay(close, 1)), 12)) * 6.0 * 24.0 + ((close - ts_sum(min2(low, delay(close, 1)), 24)) / ts_sum(max2(high, delay(close, 1)) - min2(low, delay(close, 1)), 24)) * 6.0 * 12.0) / (6.0 * 12.0 + 6.0 * 24.0 + 12.0 * 24.0)",
        _HLC,
        26,
        "alpha191",
    ),
    _spec(
        "alpha191_160",
        "sma(where(close <= delay(close, 1), ts_std(close, 20), 0.0), 20, 1)",
        _C,
        45,
        "alpha191",
    ),
    _spec(
        "alpha191_161",
        "ts_mean(max2(max2(high - low, abs(delay(close, 1) - high)), abs(delay(close, 1) - low)), 12)",
        _HLC,
        14,
        "alpha191",
    ),
    _spec(
        "alpha191_162",
        "(sma(max2(close - delay(close, 1), 0.0), 12, 1) / sma(abs(close - delay(close, 1)), 12, 1) - ts_min(sma(max2(close - delay(close, 1), 0.0), 12, 1) / sma(abs(close - delay(close, 1)), 12, 1), 12)) / (ts_max(sma(max2(close - delay(close, 1), 0.0), 12, 1) / sma(abs(close - delay(close, 1)), 12, 1), 12) - ts_min(sma(max2(close - delay(close, 1), 0.0), 12, 1) / sma(abs(close - delay(close, 1)), 12, 1), 12))",
        _C,
        30,
        "alpha191",
    ),
    _spec(
        "alpha191_163",
        "rank((-1.0 * (delta(close, 1) / delay(close, 1))) * ts_mean(volume, 20) * (amount / volume) * (high - close))",
        _HLCVA,
        22,
        "alpha191",
    ),
    _spec(
        "alpha191_167",
        "ts_sum(where(close - delay(close, 1) > 0.0, close - delay(close, 1), 0.0), 12)",
        _C,
        14,
        "alpha191",
    ),
    _spec(
        "alpha191_168",
        "-1.0 * volume / ts_mean(volume, 20)",
        {"volume": "daily.volume"},
        20,
        "alpha191",
    ),
    _spec(
        "alpha191_169",
        "sma(ts_mean(delay(sma(close - delay(close, 1), 9, 1), 1), 12) - ts_mean(delay(sma(close - delay(close, 1), 9, 1), 1), 26), 10, 1)",
        _C,
        50,
        "alpha191",
    ),
    _spec(
        "alpha191_170",
        "((rank(1.0 / close) * volume) / ts_mean(volume, 20)) * ((high * rank(high - close)) / (ts_sum(high, 5) / 5.0)) - rank((amount / volume) - delay(amount / volume, 5))",
        _HLCVA,
        22,
        "alpha191",
    ),
    _spec(
        "alpha191_171",
        "-1.0 * ((low - close) * (open ** 5)) / ((close - high) * (close ** 5))",
        _OHLC,
        2,
        "alpha191",
    ),
    _spec(
        "alpha191_172",
        "ts_mean(abs(ts_sum(where((high - delay(high, 1) > 0.0) * (high - delay(high, 1) > delay(low, 1) - low) > 0.0, high - delay(high, 1), 0.0), 14) - ts_sum(where((delay(low, 1) - low > 0.0) * (delay(low, 1) - low > high - delay(high, 1)) > 0.0, delay(low, 1) - low, 0.0), 14)) / (ts_sum(where((high - delay(high, 1) > 0.0) * (high - delay(high, 1) > delay(low, 1) - low) > 0.0, high - delay(high, 1), 0.0), 14) + ts_sum(where((delay(low, 1) - low > 0.0) * (delay(low, 1) - low > high - delay(high, 1)) > 0.0, delay(low, 1) - low, 0.0), 14)), 6) * 100.0",
        _HLC,
        22,
        "alpha191",
    ),
    _spec(
        "alpha191_174",
        "sma(where(close > delay(close, 1), ts_std(close, 20), 0.0), 20, 1)",
        _C,
        45,
        "alpha191",
    ),
    _spec(
        "alpha191_177",
        "100.0 * (20.0 - highday(high, 20)) / 20.0",
        {"high": "daily.high"},
        22,
        "alpha191",
    ),
    _spec(
        "alpha191_178",
        "(close - delay(close, 1)) / delay(close, 1) * volume",
        _CV,
        2,
        "alpha191",
    ),
    _spec(
        "alpha191_179",
        "rank(ts_corr(amount / volume, volume, 4)) * rank(ts_corr(rank(low), rank(ts_mean(volume, 50)), 12))",
        {"low": "daily.low", "volume": "daily.volume", "amount": "daily.amount"},
        65,
        "alpha191",
    ),
    _spec(
        "alpha191_180",
        "where(ts_mean(volume, 20) < volume, -1.0 * ts_rank(abs(delta(close, 7)), 60) * sign(delta(close, 7)), -1.0 * volume)",
        _CV,
        70,
        "alpha191",
    ),
    _spec(
        "alpha191_181",
        "ts_sum((close / delay(close, 1) - 1.0 - ts_mean(close / delay(close, 1) - 1.0, 20)) ** 2, 20) / ts_sum(abs(close / delay(close, 1) - 1.0 - ts_mean(close / delay(close, 1) - 1.0, 20)) ** 3, 20)",
        _C,
        42,
        "alpha191",
    ),
    _spec(
        "alpha191_182",
        "count(close > open, 20) / 20.0",
        _OC,
        20,
        "alpha191",
    ),
    _spec(
        "alpha191_183",
        "(ts_max(ts_sum(close - ts_mean(close, 24), 24), 24) - ts_min(ts_sum(close - ts_mean(close, 24), 24), 24)) / ts_std(close, 24)",
        _C,
        72,
        "alpha191",
    ),
    _spec(
        "alpha191_185",
        "rank(-1.0 * ((1.0 - open / close) ** 2))",
        _OC,
        2,
        "alpha191",
    ),
    _spec(
        "alpha191_189",
        "ts_mean(abs(close - ts_mean(close, 6)), 6)",
        _C,
        12,
        "alpha191",
    ),
)

_ALPHA191_BATCH2_FACTORS = (
    _ALPHA101_BATCH2
    + _EXPRESSION_BATCH2
    + _QLIB_ALPHA158_BATCH2
    + _JK2BT_ALPHA191_BATCH2
    + _ALPHA191_BATCH2
)

__all__ = ["_ALPHA191_BATCH2_FACTORS"]
