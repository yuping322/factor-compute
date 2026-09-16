"""Style-quality factor family (batch 5 of the provider-stub reduction, part 1).

Formulas below are transcribed from ``analysis_v2/factors/style_quality.py``
(a ~7200-line module of one-class-per-factor quality/leverage/turnover/
Beneish-M-Score/Piotroski-F-Score factors). Two cadences of ``fundamental.*``
panel are used, matching the convention established in
``legacy_financial_ratios.py``:

* ``fundamental.<field>`` -- a same-day PIT-filled panel, for elementwise
  ratio combination (most turnover/margin/leverage/asset-structure factors
  below; the source computes these directly off the raw quarterly-report
  snapshot, which is what this daily panel already represents).
* ``fundamental.<field>_ttm`` -- a provider-owned, already-de-cumulated
  trailing-twelve-months panel (see ``_FINANCIAL_DIRECT_FIELD_MAP`` in
  ``definitions.py``): the source's own ``_calc_ttm`` helper de-cumulates
  China's within-fiscal-year cumulative quarterly reports before summing
  the trailing four quarters, and this repository's established convention
  is that de-cumulation happens upstream, not inside a factor. Several new
  ``_ttm`` field keys are introduced here (``operating_tax_ttm``) following
  that exact existing naming convention, for fields the source TTMs that no
  earlier batch happened to need.
* ``fundamental.<field>_quarterly`` -- a genuine one-row-per-quarter panel
  (see ``_FINANCIAL_FACTORS`` in ``definitions.py``), used wherever the
  source compares a value against itself four reporting periods earlier
  (``.shift(4)`` on a quarterly-indexed pandas Series in the source). A
  plain ``.shift(4)`` on a *daily* PIT-filled panel would shift by four
  calendar rows, not four reporting periods -- the source's own
  ``compute_batch`` implementations go out of their way to avoid exactly
  this bug via ``group_shift_n_periods`` on a report-period id, precisely
  because a naive day-indexed shift is wrong. This repository has no daily
  equivalent of ``group_shift_n_periods`` yet, so any factor needing
  "N reporting periods ago" is built from the quarterly-cadence panel with
  ``quant_core.indicators.ref(panel, periods=4)`` instead (matching the
  ``_quarterly`` + N-period-shift convention already established for the
  YoY growth factors in ``legacy_financial_ratios.py``). The resulting
  spec's output stays at quarterly cadence, exactly like those growth
  factors -- this is an accepted, precedented shape for a "financial"/
  "quality" category spec in this repository, not a limitation introduced
  here.

Deferred (left as provider stubs), with reasons:

* ``AvgQ``-based turnover/liquidity factors (``current_asset_turnover_rate``,
  ``fixed_assets_turnover_rate``, ``cash_to_current_liability``,
  ``accounts_payable_turnover_rate``, ``account_receivable_turnover_days``
  and its downstream ``quality_accounts_payable_turnover_days`` /
  ``OperatingCycle``, ``ROAEBITTTM``) divide by a rolling *4-quarter mean*
  of a balance-sheet field (source: ``_calc_avg_q`` /
  ``series.rolling(window=4, min_periods=4).mean()`` on the quarterly
  index). This is a distinct operation from "N periods ago" -- it needs a
  rolling mean *at quarterly cadence*, then that result recombined with a
  *daily* TTM panel for the numerator, and this repository has no
  established way to re-project a quarterly rolling aggregate back onto a
  daily PIT grid (the ``_ttm`` panels are delivered pre-computed, daily,
  by the provider; nothing analogous exists for "AvgQ"). Building one would
  mean inventing a new cross-cadence primitive under a frozen contract name
  without an existing precedent to check it against.
* ``roe_ttm_ni`` divides ``NetProfit_TTM`` by an average of *this* and the
  *immediately preceding* quarter's equity balance -- same cross-cadence
  problem (TTM is only available daily; "previous quarter's balance" is
  only available via the quarterly panel).
* ``degm_ttm`` / ``degm_ttm_8y`` / ``maximum_margin`` (which depends on the
  already-excluded ``margin_stability`` from ``legacy_financial_ratios.py``
  and on ``degm_ttm_8y``) need a TTM gross-margin ratio compared four
  reporting periods earlier -- again TTM (daily) vs. N-periods-ago
  (quarterly), the same cross-cadence gap.
* ``roa_ttm_8y`` / ``roe_ttm_8y`` / ``quality_roic_ttm`` divide by
  ``AvgQ`` of total assets/equity/invested capital (see above) *and* roll
  an 8-year CAGR on top -- doubly out of reach, and this repository already
  excludes the plain ``roa_ttm``/``roe_ttm``/``roic_ttm`` family for the
  same "no averaged-balance convention" reason (see
  ``legacy_financial_ratios.py``'s module docstring).
* ``ACCA`` calls the excluded ``roa_ttm`` (its own ``compute_batch``, in
  fact, does not even implement the documented ``CFO/A - ROA`` formula --
  it computes an unrelated accrual/binary indicator, a divergence between
  ``compute`` and ``compute_batch`` in the source itself -- one more reason
  not to trust a transcription of this one).
* ``ROA1`` / ``DELTA_ROE`` / ``DELTA_ROA1`` depend on the excluded
  ``roa_ttm``/``roe_ttm``; ``DELTA_ROA2`` needs ``net_operate_cash_flow_to_
  asset`` shifted by four reporting periods, the same TTM-vs-quarterly gap
  as above. Because 4 of the 13 Piotroski F-Score sub-factors are
  permanently out of reach, ``F_SCORE`` (``FScoreCompositeFactor``) itself
  is deferred too -- a partial sum under the frozen ``F_SCORE`` contract
  name would silently be a different, undocumented indicator.
* ``M_SCORE`` (``MScoreCompositeFactor``) is *not* deferred for lack of a
  formula -- all eight Beneish sub-factors below are computed genuinely --
  but for a different reason: seven of them (``DSRI``/``GMI``/``LVGI``/
  ``SGAI``/``SGI``/``AQI``/``DEPI``) are only computable at *quarterly*
  cadence (see above), while ``TATA`` is only computable from the *daily*
  TTM panels (it needs a genuine trailing-twelve-months net profit and
  operating cash flow, with no four-period shift). Element-wise-summing a
  quarterly-cadence panel with a daily-cadence one is not something this
  repository has a defined way to do, so the weighted-sum composite itself
  is left as a provider stub even though every one of its named inputs is
  now real.
* ``LongTermDebtToAssetRatioQualityFactor``'s own canonical name
  (``long_term_debt_to_asset_ratio``) is not implemented under its own
  formula: the legacy runtime's own alias table resolves that exact string
  to ``long_term_debt_ratio`` (a *different* class, source line 3541,
  registered earlier and never overridden), so in production this class's
  own formula was already unreachable under its own name. Implementing it
  here would ship a value nobody could ever have queried through the
  legacy registry. ``long_term_debt_ratio`` (with its
  ``LongTermDebt`` -> ``TotalLiabilities - CurrentLiabilities`` fallback)
  is implemented instead, and the manifest's own alias table (wired by
  ``catalog.py``) already redirects the shadowed name to it.
"""

from __future__ import annotations

import numpy as np
import quant_core.indicators as qi

from .parametric import parameterized_spec
from .spec import FactorSpec

_FR = "fundamental."
_VAL = "valuation."


def _ratio(numerator, denominator):
    return numerator.div(denominator.replace(0, np.nan))


def _identity(value):
    return value


def _sum3(a, b, c):
    return a.fillna(0.0) + b.fillna(0.0) + c.fillna(0.0)


# ---------------------------------------------------------------------------
# Instant (same-day) ratios
# ---------------------------------------------------------------------------


def _tangible_equity_ratio(total_liabilities, total_equity, intangible_assets, goodwill):
    tangible_equity = total_equity - intangible_assets.fillna(0.0) - goodwill.fillna(0.0)
    return _ratio(total_liabilities, tangible_equity)


def _fixed_asset_total(fixed_assets, engineering_materials, construction_in_progress):
    return _sum3(fixed_assets, engineering_materials, construction_in_progress)


def _equity_to_fixed_asset_ratio(total_equity, fixed_assets, engineering_materials, construction_in_progress):
    return _ratio(total_equity, _fixed_asset_total(fixed_assets, engineering_materials, construction_in_progress))


def _fixed_asset_ratio(total_assets, fixed_assets, engineering_materials, construction_in_progress):
    return _ratio(_fixed_asset_total(fixed_assets, engineering_materials, construction_in_progress), total_assets)


def _intangible_asset_ratio(total_assets, intangible_assets, goodwill, rd_expense):
    total = _sum3(intangible_assets, goodwill, rd_expense)
    return _ratio(total, total_assets)


def _financial_liability_ratio(total_liabilities, accounts_payable, total_assets):
    return _ratio(total_liabilities - accounts_payable.fillna(0.0), total_assets)


def _working_capital_ratio(non_current_liabilities, current_assets, current_liabilities):
    return _ratio(non_current_liabilities, current_assets - current_liabilities)


def _long_term_debt_ratio(long_term_debt, total_liabilities, current_liabilities, total_assets):
    fallback = total_liabilities - current_liabilities
    lt_debt = long_term_debt.fillna(fallback)
    return _ratio(lt_debt, total_assets)


def _net_non_operating_income_to_total_profit(non_operating_income, non_operating_expense, total_profit):
    net = non_operating_income.fillna(0.0) - non_operating_expense.fillna(0.0)
    return _ratio(net, total_profit)


def _quick_ratio(current_assets, inventory, current_liabilities):
    return _ratio(current_assets - inventory, current_liabilities)


def _mlev(non_current_liabilities, market_cap):
    return _ratio(non_current_liabilities, non_current_liabilities + market_cap)


# The legacy Piotroski/Beneish binary sub-factors use two different, and
# subtly different, NaN conventions -- verified by tracing the exact pandas
# operations in the source rather than assuming NaN propagates:
#
# 1. The "double .where()" idiom, e.g.
#    ``value.where(value > 0, 0).where(value <= 0, 1)``: both ``.where``
#    calls key off a comparison against the *original* value, and a
#    comparison against NaN is always False in pandas, so *both* else
#    branches fire for a NaN input and it surfaces as 1.0, not NaN. Used by
#    ROA2 and PBRATIO (and by the deferred ROA1/DELTA_ROE/DELTA_ROA1/
#    DELTA_ROA2). ``_binary_or_missing_true`` below replicates this via the
#    logically equivalent (and NaN-safe) ``~(value <= threshold)``.
# 2. The "zero-initialized Series, then boolean-index assignment" idiom,
#    e.g. ``result = pd.Series(0, ...); result[value <= 0] = 1.0``: a NaN
#    comparison is False, so it never matches the assignment mask and the
#    row keeps its 0 default. Used by ACCRUAL, DELTA_LEVER, DLTA_LIQUID,
#    EQ_OFFSER (and DELTA_MARGIN/DELTA_CATURN/DELTA_TURN, which actually
#    use idiom 1 in the source -- see their own functions below).


def _binary_or_missing_true(value, *, le_threshold):
    """1 unless ``value <= le_threshold`` is definitively true; NaN -> 1."""
    return (~(value <= le_threshold)).astype(float)


def _binary_default_false(condition):
    """0 unless ``condition`` is definitively true; NaN -> 0."""
    return condition.astype(float)


# ---------------------------------------------------------------------------
# TTM / instant combinations (no cross-cadence shift needed)
# ---------------------------------------------------------------------------


def _gross_margin(revenue, cost):
    return _ratio(revenue - cost, revenue)


def _inventory_turnover_days(cost_ttm, inventory):
    return _ratio(inventory * 365.0, cost_ttm)


def _gross_profitability(revenue_ttm, cost_ttm, total_assets):
    return _ratio(revenue_ttm - cost_ttm, total_assets)


def _roa2_binary(net_operate_cash_flow_ttm, total_assets):
    return _binary_or_missing_true(_ratio(net_operate_cash_flow_ttm, total_assets), le_threshold=0)


def _accrual_binary(net_profit_ttm, net_operate_cash_flow_ttm):
    return _binary_default_false((net_profit_ttm - net_operate_cash_flow_ttm) <= 0)


def _pbratio_binary(value):
    """1 unless ``value >= 1`` is definitively true; NaN -> 1 (same idiom-1
    quirk as ``_binary_or_missing_true``, but the source's threshold
    direction is flipped: ``pb_ratio.where(pb_ratio < 1, 0).where(pb_ratio
    >= 1, 1)``)."""
    return (~(value >= 1)).astype(float)


def _tata(net_profit_ttm, net_operate_cash_flow_ttm, total_assets):
    return _ratio(net_profit_ttm - net_operate_cash_flow_ttm, total_assets)


# ---------------------------------------------------------------------------
# Quarterly-cadence, "N=4 reporting periods ago" ratios (Beneish sub-factors
# and Piotroski delta sub-factors)
# ---------------------------------------------------------------------------

_LAG_PERIODS = 4


def _dsri(accounts_receivable_q, revenue_q):
    ratio = _ratio(accounts_receivable_q, revenue_q)
    return _ratio(ratio, qi.ref(ratio, periods=_LAG_PERIODS))


def _gmi(revenue_q, operating_cost_q):
    gm = _gross_margin(revenue_q, operating_cost_q)
    return _ratio(qi.ref(gm, periods=_LAG_PERIODS), gm)


def _lvgi(total_liabilities_q, total_assets_q):
    dar = _ratio(total_liabilities_q, total_assets_q)
    return _ratio(dar, qi.ref(dar, periods=_LAG_PERIODS))


def _sgai(sale_expense_q, admin_expense_q, revenue_q):
    sga = sale_expense_q.fillna(0.0) + admin_expense_q.fillna(0.0)
    ratio = _ratio(sga, revenue_q)
    return _ratio(ratio, qi.ref(ratio, periods=_LAG_PERIODS))


def _sgi(revenue_q):
    return _ratio(revenue_q, qi.ref(revenue_q, periods=_LAG_PERIODS))


def _aqi(current_assets_q, total_assets_q):
    non_current_ratio = 1 - _ratio(current_assets_q, total_assets_q)
    return _ratio(qi.ref(non_current_ratio, periods=_LAG_PERIODS), non_current_ratio)


def _depi(depreciation_q, current_assets_q, total_assets_q):
    non_current_assets = total_assets_q - current_assets_q
    dep_ratio = _ratio(depreciation_q, depreciation_q + non_current_assets)
    return _ratio(qi.ref(dep_ratio, periods=_LAG_PERIODS), dep_ratio)


def _delta_margin_binary(revenue_q, operating_cost_q):
    gm = _gross_margin(revenue_q, operating_cost_q)
    diff = gm - qi.ref(gm, periods=_LAG_PERIODS)
    return _binary_or_missing_true(diff, le_threshold=0)


def _delta_caturn_binary(revenue_q, current_assets_q):
    turnover = _ratio(revenue_q, current_assets_q)
    diff = turnover - qi.ref(turnover, periods=_LAG_PERIODS)
    return _binary_or_missing_true(diff, le_threshold=0)


def _delta_turn_binary(revenue_q, total_assets_q):
    turnover = _ratio(revenue_q, total_assets_q)
    diff = turnover - qi.ref(turnover, periods=_LAG_PERIODS)
    return _binary_or_missing_true(diff, le_threshold=0)


def _delta_lever_binary(total_liabilities_q, total_assets_q):
    dar = _ratio(total_liabilities_q, total_assets_q)
    delta = dar - qi.ref(dar, periods=_LAG_PERIODS)
    return _binary_default_false(delta < 0)


def _delta_liquid_binary(current_assets_q, current_liabilities_q):
    cr = _ratio(current_assets_q, current_liabilities_q)
    delta = cr - qi.ref(cr, periods=_LAG_PERIODS)
    return _binary_default_false(delta > 0)


def _eq_offser_binary(total_shares_q):
    delta = total_shares_q - qi.ref(total_shares_q, periods=_LAG_PERIODS)
    return _binary_default_false(delta <= 0)


_STYLE_QUALITY_INSTANT: tuple[FactorSpec, ...] = (
    parameterized_spec(
        name="current_ratio", function=_ratio,
        inputs={"numerator": f"{_FR}current_assets", "denominator": f"{_FR}current_liabilities"},
        category="quality",
    ),
    parameterized_spec(
        name="liquidity", function=_ratio,
        inputs={"numerator": f"{_FR}current_assets", "denominator": f"{_FR}current_liabilities"},
        category="quality",
    ),
    parameterized_spec(
        name="debt_to_asset_ratio", function=_ratio,
        inputs={"numerator": f"{_FR}total_liabilities", "denominator": f"{_FR}total_assets"},
        category="quality",
    ),
    parameterized_spec(
        name="debt_to_equity_ratio", function=_ratio,
        inputs={"numerator": f"{_FR}total_liabilities", "denominator": f"{_FR}total_equity"},
        category="quality",
    ),
    parameterized_spec(
        name="debt_to_tangible_equity_ratio", function=_tangible_equity_ratio,
        inputs={
            "total_liabilities": f"{_FR}total_liabilities", "total_equity": f"{_FR}total_equity",
            "intangible_assets": f"{_FR}intangible_assets", "goodwill": f"{_FR}goodwill",
        },
        category="quality",
    ),
    parameterized_spec(
        name="equity_ratio", function=_ratio,
        inputs={"numerator": f"{_FR}total_equity", "denominator": f"{_FR}total_assets"},
        category="quality",
    ),
    parameterized_spec(
        name="equity_to_fixed_asset_ratio", function=_equity_to_fixed_asset_ratio,
        inputs={
            "total_equity": f"{_FR}total_equity", "fixed_assets": f"{_FR}fixed_assets",
            "engineering_materials": f"{_FR}engineering_materials",
            "construction_in_progress": f"{_FR}construction_in_progress",
        },
        category="quality",
    ),
    parameterized_spec(
        name="fixed_asset_ratio", function=_fixed_asset_ratio,
        inputs={
            "total_assets": f"{_FR}total_assets", "fixed_assets": f"{_FR}fixed_assets",
            "engineering_materials": f"{_FR}engineering_materials",
            "construction_in_progress": f"{_FR}construction_in_progress",
        },
        category="quality",
    ),
    parameterized_spec(
        name="intangible_asset_ratio", function=_intangible_asset_ratio,
        inputs={
            "total_assets": f"{_FR}total_assets", "intangible_assets": f"{_FR}intangible_assets",
            "goodwill": f"{_FR}goodwill", "rd_expense": f"{_FR}rd_expense",
        },
        category="quality",
    ),
    parameterized_spec(
        name="leverage_quality", function=_ratio,
        inputs={"numerator": f"{_FR}total_assets", "denominator": f"{_FR}total_equity"},
        category="quality",
    ),
    parameterized_spec(
        name="long_debt_to_asset_ratio", function=_ratio,
        inputs={"numerator": f"{_FR}long_term_debt", "denominator": f"{_FR}total_assets"},
        category="quality",
    ),
    parameterized_spec(
        name="long_debt_to_working_capital_ratio", function=_working_capital_ratio,
        inputs={
            "non_current_liabilities": f"{_FR}non_current_liabilities",
            "current_assets": f"{_FR}current_assets", "current_liabilities": f"{_FR}current_liabilities",
        },
        category="quality",
    ),
    parameterized_spec(
        name="long_term_debt_ratio", function=_long_term_debt_ratio,
        inputs={
            "long_term_debt": f"{_FR}long_term_debt", "total_liabilities": f"{_FR}total_liabilities",
            "current_liabilities": f"{_FR}current_liabilities", "total_assets": f"{_FR}total_assets",
        },
        category="quality",
    ),
    parameterized_spec(
        name="financial_liability_ratio", function=_financial_liability_ratio,
        inputs={
            "total_liabilities": f"{_FR}total_liabilities", "accounts_payable": f"{_FR}accounts_payable",
            "total_assets": f"{_FR}total_assets",
        },
        category="quality",
    ),
    parameterized_spec(
        name="net_non_operating_income_to_total_profit", function=_net_non_operating_income_to_total_profit,
        inputs={
            "non_operating_income": f"{_FR}non_operating_income",
            "non_operating_expense": f"{_FR}non_operating_expense",
            "total_profit": f"{_FR}total_profit",
        },
        category="quality",
    ),
    parameterized_spec(
        name="net_operate_cash_flow_to_operate_income", function=_ratio,
        inputs={"numerator": f"{_FR}operating_cash_flow", "denominator": f"{_FR}net_operate_income"},
        category="quality",
    ),
    parameterized_spec(
        name="profit_margin_ttm", function=_ratio,
        inputs={"numerator": f"{_FR}operating_profit", "denominator": f"{_FR}revenue"},
        category="quality",
        description="Despite the 'ttm' suffix in its legacy name, this is a single-quarter (non-TTM) ratio -- verified against the source's own docstring and compute().",
    ),
    parameterized_spec(
        name="quick_ratio", function=_quick_ratio,
        inputs={
            "current_assets": f"{_FR}current_assets", "inventory": f"{_FR}inventory",
            "current_liabilities": f"{_FR}current_liabilities",
        },
        category="quality",
    ),
    parameterized_spec(
        name="adjusted_profit_to_total_profit", function=_ratio,
        inputs={"numerator": f"{_FR}adjusted_net_profit", "denominator": f"{_FR}total_profit"},
        category="quality",
    ),
    parameterized_spec(
        name="invest_income_associates_to_total_profit", function=_ratio,
        inputs={"numerator": f"{_FR}invest_income_associates", "denominator": f"{_FR}total_profit"},
        category="quality",
    ),
    parameterized_spec(
        name="MLEV", function=_mlev,
        inputs={"non_current_liabilities": f"{_FR}non_current_liabilities", "market_cap": f"{_VAL}market_cap"},
        category="quality",
    ),
)

_STYLE_QUALITY_TTM: tuple[FactorSpec, ...] = (
    parameterized_spec(
        name="net_profit_ratio", function=_ratio,
        inputs={"numerator": f"{_FR}net_profit_ttm", "denominator": f"{_FR}operating_revenue_ttm"},
        category="quality",
    ),
    parameterized_spec(
        name="operating_profit_ratio", function=_ratio,
        inputs={"numerator": f"{_FR}operating_profit_ttm", "denominator": f"{_FR}operating_revenue_ttm"},
        category="quality",
    ),
    parameterized_spec(
        name="operating_tax_to_operating_revenue_ratio_ttm", function=_ratio,
        inputs={"numerator": f"{_FR}operating_tax_ttm", "denominator": f"{_FR}operating_revenue_ttm"},
        category="quality",
    ),
    parameterized_spec(
        name="total_asset_turnover_rate", function=_ratio,
        inputs={"numerator": f"{_FR}operating_revenue_ttm", "denominator": f"{_FR}total_assets"},
        category="quality",
    ),
    parameterized_spec(
        name="roa_ttm_eop", function=_ratio,
        inputs={"numerator": f"{_FR}net_profit_ttm", "denominator": f"{_FR}total_assets"},
        category="quality",
    ),
    parameterized_spec(
        name="admin_expense_rate", function=_ratio,
        inputs={"numerator": f"{_FR}administration_expense_ttm", "denominator": f"{_FR}operating_revenue_ttm"},
        category="quality",
    ),
    parameterized_spec(
        name="cash_rate_of_sales", function=_ratio,
        inputs={"numerator": f"{_FR}net_operate_cash_flow_ttm", "denominator": f"{_FR}operating_revenue_ttm"},
        category="quality",
    ),
    parameterized_spec(
        name="financial_expense_rate", function=_ratio,
        inputs={"numerator": f"{_FR}financial_expense_ttm", "denominator": f"{_FR}operating_revenue_ttm"},
        category="quality",
    ),
    parameterized_spec(
        name="goods_service_cash_to_operating_revenue_ttm", function=_ratio,
        inputs={
            "numerator": f"{_FR}goods_sale_and_service_render_cash_ttm",
            "denominator": f"{_FR}operating_revenue_ttm",
        },
        category="quality",
    ),
    parameterized_spec(
        name="gross_income_ratio_ttm", function=_gross_margin,
        inputs={"revenue": f"{_FR}operating_revenue_ttm", "cost": f"{_FR}operating_cost_ttm"},
        category="quality",
    ),
    parameterized_spec(
        name="net_operate_cash_flow_to_asset", function=_ratio,
        inputs={"numerator": f"{_FR}net_operate_cash_flow_ttm", "denominator": f"{_FR}total_assets"},
        category="quality",
    ),
    parameterized_spec(
        name="equity_turnover_rate", function=_ratio,
        inputs={"numerator": f"{_FR}total_equity", "denominator": f"{_FR}operating_revenue_ttm"},
        category="quality",
    ),
    parameterized_spec(
        name="inventory_turnover_rate", function=_ratio,
        inputs={"numerator": f"{_FR}operating_cost_ttm", "denominator": f"{_FR}inventory"},
        category="quality",
    ),
    parameterized_spec(
        name="inventory_turnover_days", function=_inventory_turnover_days,
        inputs={"cost_ttm": f"{_FR}operating_cost_ttm", "inventory": f"{_FR}inventory"},
        category="quality",
    ),
    parameterized_spec(
        name="gross_profitability", function=_gross_profitability,
        inputs={
            "revenue_ttm": f"{_FR}operating_revenue_ttm", "cost_ttm": f"{_FR}operating_cost_ttm",
            "total_assets": f"{_FR}total_assets",
        },
        category="quality",
        description="Novy-Marx (2013) GP/A = (Revenue_TTM - Cost_TTM) / TotalAssets.",
    ),
    parameterized_spec(
        name="ROA2", function=_roa2_binary,
        inputs={"net_operate_cash_flow_ttm": f"{_FR}net_operate_cash_flow_ttm", "total_assets": f"{_FR}total_assets"},
        category="quality",
    ),
    parameterized_spec(
        name="ACCRUAL", function=_accrual_binary,
        inputs={"net_profit_ttm": f"{_FR}net_profit_ttm", "net_operate_cash_flow_ttm": f"{_FR}net_operate_cash_flow_ttm"},
        category="quality",
    ),
    parameterized_spec(
        name="PBRATIO", function=_pbratio_binary,
        inputs={"value": f"{_VAL}pb_ratio"},
        category="quality",
    ),
    parameterized_spec(
        name="TATA", function=_tata,
        inputs={
            "net_profit_ttm": f"{_FR}net_profit_ttm",
            "net_operate_cash_flow_ttm": f"{_FR}net_operate_cash_flow_ttm",
            "total_assets": f"{_FR}total_assets",
        },
        category="quality",
    ),
)

def _q(field: str) -> str:
    return f"{_FR}{field}_quarterly"


_STYLE_QUALITY_QUARTERLY: tuple[FactorSpec, ...] = (
    parameterized_spec(
        name="DSRI", function=_dsri,
        inputs={"accounts_receivable_q": _q("accounts_receivable"), "revenue_q": _q("revenue")},
        category="quality",
    ),
    parameterized_spec(
        name="GMI", function=_gmi,
        inputs={"revenue_q": _q("revenue"), "operating_cost_q": _q("operating_cost")},
        category="quality",
    ),
    parameterized_spec(
        name="LVGI", function=_lvgi,
        inputs={"total_liabilities_q": _q("total_liabilities"), "total_assets_q": _q("total_assets")},
        category="quality",
    ),
    parameterized_spec(
        name="SGAI", function=_sgai,
        inputs={
            "sale_expense_q": _q("sale_expense"), "admin_expense_q": _q("admin_expense"),
            "revenue_q": _q("revenue"),
        },
        category="quality",
    ),
    parameterized_spec(
        name="SGI", function=_sgi,
        inputs={"revenue_q": _q("revenue")},
        category="quality",
    ),
    parameterized_spec(
        name="AQI", function=_aqi,
        inputs={"current_assets_q": _q("current_assets"), "total_assets_q": _q("total_assets")},
        category="quality",
    ),
    parameterized_spec(
        name="DEPI", function=_depi,
        inputs={
            "depreciation_q": _q("depreciation_amortization"), "current_assets_q": _q("current_assets"),
            "total_assets_q": _q("total_assets"),
        },
        category="quality",
        description=(
            "Divergence from source: the legacy compute() returns a constant "
            "1.0 series when the whole depreciation column is absent from the "
            "data source (a data-availability fallback, not part of the "
            "formula); this pure function has no notion of 'column absent' "
            "versus 'value missing' and simply propagates NaN in that case."
        ),
    ),
    parameterized_spec(
        name="DELTA_MARGIN", function=_delta_margin_binary,
        inputs={"revenue_q": _q("revenue"), "operating_cost_q": _q("operating_cost")},
        category="quality",
    ),
    parameterized_spec(
        name="DELTA_CATURN", function=_delta_caturn_binary,
        inputs={"revenue_q": _q("revenue"), "current_assets_q": _q("current_assets")},
        category="quality",
    ),
    parameterized_spec(
        name="DELTA_TURN", function=_delta_turn_binary,
        inputs={"revenue_q": _q("revenue"), "total_assets_q": _q("total_assets")},
        category="quality",
    ),
    parameterized_spec(
        name="DELTA_LEVER", function=_delta_lever_binary,
        inputs={"total_liabilities_q": _q("total_liabilities"), "total_assets_q": _q("total_assets")},
        category="quality",
    ),
    parameterized_spec(
        name="DLTA_LIQUID", function=_delta_liquid_binary,
        inputs={"current_assets_q": _q("current_assets"), "current_liabilities_q": _q("current_liabilities")},
        category="quality",
    ),
    parameterized_spec(
        name="EQ_OFFSER", function=_eq_offser_binary,
        inputs={"total_shares_q": _q("total_shares")},
        category="quality",
    ),
)

STYLE_QUALITY_FACTORS: tuple[FactorSpec, ...] = (
    _STYLE_QUALITY_INSTANT + _STYLE_QUALITY_TTM + _STYLE_QUALITY_QUARTERLY
)

__all__ = ["STYLE_QUALITY_FACTORS"]
