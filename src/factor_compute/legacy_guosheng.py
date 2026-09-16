"""Guosheng factor-library family (batch 5 of the provider-stub reduction,
part 2).

Source: ``analysis_v2/factors/guosheng.py`` (国盛证券因子库, 59 factors in
9 categories per its own module docstring). Most of its factors are either
plain aliases of an already-registered factor (``_ProxyFactor``, which
forwards ``compute``/``compute_batch`` verbatim to another registered
factor) or small hand-written ratios; a handful build ``ExpressionFactor``
objects instead, and a few run Fama-French cross-sectional regressions.

Same two ``fundamental.*`` cadences as ``legacy_style_quality.py``: a daily
PIT panel for same-day/TTM ratios, and a ``_quarterly`` one-row-per-quarter
panel wherever the source shifts by four reporting periods (its own
``_calc_yoy_growth`` helper is exactly
``quant_core.factors.year_over_year(..., periods_per_year=4)``).

Two different kinds of ``_ProxyFactor`` target resolution are at play, and
they need different treatment:

* A few proxies (``bps`` -> ``net_assets_per_share``, ``asset_turnover`` ->
  ``total_asset_turnover_rate``, ``turnover_mean_1m`` ->
  ``average_turnover_20d``) have their target captured in the packaged
  manifest's ``legacy_alias_targets`` table (built from the legacy
  runtime's own resolved alias graph), so this repository's alias
  machinery (``catalog.py``'s manifest-driven alias attachment) already
  redirects the guosheng name to that real spec once it exists -- no
  action is needed for these, and reimplementing them here would just be
  unreachable dead code (confirmed by checking ``CATALOG.get(name).name``
  after this batch).
* Four proxies (``yoy_total_assets``, ``yoy_np``, ``yoy_or``, ``yoy_op``)
  resolve their target *programmatically* inside ``__init__``
  (``FactorRegistry.get(self.target_name)``) rather than through a
  statically-declared ``aliases=[...]`` argument, so the manifest has no
  captured alias target for them and they do **not** auto-resolve. Each
  is transcribed below as a fresh duplicate of its (already real) target's
  exact formula, verified by reading both the proxy's
  ``target_name=...`` and the target spec's own implementation.
* ``illiq`` (-> ``amihud_illiquidity``) is the one proxy whose target is
  still a provider stub belonging to a family out of this batch's scope;
  see the "deferred" list below.

Genuinely shadowed and NOT reimplemented under their own hand-written
formula, because the legacy runtime's own alias table resolves that exact
name to a *different* factor's registration (a real naming collision
between guosheng.py and another source file, confirmed via
``legacy_alias_targets`` in the packaged manifest, not a guess): ``roa``
(runtime alias -> ``roa_ttm``, not this file's ``_RoaProxy``, which is
itself only a further proxy to ``roa_ttm`` anyway -- no formula lost),
``roic`` (-> ``roic_ttm``, same situation), ``grossprofit`` (-> the
*different* concept ``gross_profitability``, i.e. Novy-Marx GP/A, migrated
in ``legacy_style_quality.py`` -- guosheng.py's own ``_GrossProfitProxy``
class, which forwards to ``gross_profit_margin_pct``, was already dead code
in production because of this collision), ``moneycap_assets`` (->
``cash_to_current_liability``, a *different* ratio, deferred as a
provider-quality AvgQ factor in ``legacy_style_quality.py``) and
``networkcap_assets`` (-> ``non_current_asset_ratio``, a *different* ratio,
already migrated in ``legacy_financial_ratios.py``), and ``fina_exp_ratio``
(-> ``financial_expense_rate``, migrated in this batch's
``legacy_style_quality.py`` -- unlike the other four this one *is* the same
formula, confirmed by reading both sources, but the alias still wins over a
same-named separate spec registered under ``fina_exp_ratio`` itself, so
that separate registration was removed rather than shipped as dead code).
Shipping this file's own hand-written formula under any of these six names
would either be literally unreachable (the alias always wins) or, if it
somehow became reachable, would silently diverge from the value the legacy
runtime actually served under that name.

Deferred (left as provider stubs), with reasons:

* ``bp`` / ``ep`` / ``roe`` / ``dividend_yield_ratio`` / ``mom_1y`` /
  ``illiq`` are pure ``_ProxyFactor`` wrappers whose target
  (``book_to_price``, ``earnings_yield``, ``roe_ttm``,
  ``dividend_yield_trailing``, ``momentum``/``Price1Y``,
  ``amihud_illiquidity``) is itself still a provider stub belonging to a
  family out of this batch's scope (style_value/momentum/dividend/
  liquidity families) -- there is no formula to transcribe, only a
  forwarding call to something not yet real.
* ``current_liab_ratio``, ``fix_ratio``, ``grossprofit_assets``, ``fcffp``,
  ``yoy_bps``, ``yoy_orps``, ``yoy_ocfps``, ``yoy_tot_equity``, ``yoy_roe``
  all call the source's ``_ttm()`` helper (``analysis_v2.core.utils.
  calc_ttm``, the same within-fiscal-year de-cumulation used throughout
  ``style_quality.py``) on a *balance-sheet stock* field (current
  liabilities, equity, total assets, inventory-like balances) rather than
  an income/cash-flow *flow*. De-cumulating a value that was never
  cumulative in the first place does not recover "the current balance" --
  it computes a rolling sum of quarter-over-quarter deltas, which is
  unlikely to be the economically meaningful quantity the factor name
  suggests. Transcribing this literally would require re-implementing
  ``calc_ttm``'s hardcoded "Q1 = month 3" de-cumulation as new quant-core
  infrastructure (something ADR-0006 and ``quant_core.factors.fundamental``
  both deliberately keep out of the pure layer, see
  ``legacy_style_quality.py``'s own docstring) purely to reproduce a value
  this batch cannot verify is the intended one; shipping it under a frozen
  contract name is worse than leaving it a stub.
* ``yoy_eps`` needs a TTM EPS series shifted by four reporting periods --
  the same TTM-panel-is-daily vs. shift-needs-quarterly-cadence gap
  documented at length in ``legacy_style_quality.py``.
* ``inv_turnover`` divides ``Cost_TTM`` (daily TTM panel) by the average of
  this quarter's and the four-quarters-ago inventory balance (quarterly
  cadence) -- the same cross-cadence gap again.
* ``value_residual`` is a cross-sectional OLS regression of
  log(market cap) on log(assets)/log(liabilities)/log(net profit) across
  the whole trading universe at each date, with a minimum-name-count guard;
  this repository has no cross-sectional regression primitive and building
  one to match this single factor's exact fit (intercept handling,
  ``LinearRegression`` semantics, minimum-count threshold) is exactly the
  kind of "multi-term model I can't verify against more than one read"
  case the standing verification requirement asks to leave alone.
* ``gs_ivol_60`` / ``gs_ivr_60`` are Fama-French three-factor (market,
  synthetic SMB, synthetic HML built from a same-date median split of the
  requested universe) rolling OLS regressions -- cross-sectional,
  universe-dependent, and not a pure per-symbol panel transform; same
  reasoning as ``value_residual``.
"""

from __future__ import annotations

import numpy as np
import quant_core.factors as qf

from .parametric import parameterized_spec
from .spec import FactorSpec

_FR = "fundamental."
_VAL = "valuation."


def _ratio(numerator, denominator):
    return numerator.div(denominator.replace(0, np.nan))


def _identity(value):
    return value


def _yoy_of_ratio(numerator_q, denominator_q, *, periods_per_year: int = 4):
    ratio = _ratio(numerator_q, denominator_q)
    return qf.year_over_year(ratio, periods_per_year=periods_per_year)


def _yoy_ocfps_q_ratio(operating_profit_q, interest_expense_q, total_equity_q, *, periods_per_year: int = 4):
    numerator = operating_profit_q.fillna(0.0) + interest_expense_q.fillna(0.0)
    ratio = _ratio(numerator, total_equity_q)
    return qf.year_over_year(ratio, periods_per_year=periods_per_year)


def _yoy_pct(values, *, periods_per_year: int = 4):
    return qf.year_over_year(values, periods_per_year=periods_per_year) * 100.0


def _sum_expenses_ttm(sale_expense_ttm, admin_expense_ttm, financial_expense_ttm):
    total = sale_expense_ttm.fillna(0.0) + admin_expense_ttm.fillna(0.0) + financial_expense_ttm.fillna(0.0)
    return total


def _safexp_operrev(sale_expense_ttm, admin_expense_ttm, financial_expense_ttm, revenue_ttm):
    return _ratio(_sum_expenses_ttm(sale_expense_ttm, admin_expense_ttm, financial_expense_ttm), revenue_ttm)


def _ocfp(operating_profit_ttm, interest_expense_ttm, market_cap):
    numerator = operating_profit_ttm.fillna(0.0) + interest_expense_ttm.fillna(0.0)
    return _ratio(numerator, market_cap)


def _grossmargin_pct(revenue, cost):
    return _ratio(revenue - cost, revenue) * 100.0


GUOSHENG_FACTORS: tuple[FactorSpec, ...] = (
    # -- Verified proxies of already-real formulas (identical computation,
    # transcribed fresh rather than aliased to avoid any cross-file alias
    # bookkeeping; see module docstring for the pure-forwarding ones that
    # need no new spec at all). --
    parameterized_spec(
        name="current_ratio_gs", function=_ratio,
        inputs={"numerator": f"{_FR}current_assets", "denominator": f"{_FR}current_liabilities"},
        category="guosheng",
        description="Guosheng proxy of current_ratio; verified identical via the source _ProxyFactor's compute() forwarding.",
    ),
    parameterized_spec(
        name="debt_asset_ratio", function=_ratio,
        inputs={"numerator": f"{_FR}total_liabilities", "denominator": f"{_FR}total_assets"},
        category="guosheng",
        description="Guosheng proxy of debt_to_asset_ratio; the source _ProxyFactor forwards verbatim (its docstring's '1/debt_to_asset_ratio' description does not match its own code).",
    ),
    parameterized_spec(
        name="cfp", function=_identity,
        inputs={"value": f"{_FR}cash_flow_to_price_ratio"},
        category="guosheng",
        description="Guosheng proxy of cash_flow_to_price_ratio (an already-real identity PIT field).",
    ),
    parameterized_spec(
        name="sp", function=_ratio,
        inputs={"numerator": f"{_FR}operating_revenue_ttm", "denominator": f"{_VAL}market_cap"},
        category="guosheng",
        description="Guosheng proxy of sales_to_price_ratio.",
    ),
    parameterized_spec(
        name="eps_adjust", function=_ratio,
        inputs={"numerator": f"{_FR}adjusted_net_profit", "denominator": f"{_FR}total_shares"},
        category="guosheng",
        description="Guosheng proxy of adjusted_profit_per_share.",
    ),
    parameterized_spec(
        name="grossmargin_ratio", function=_grossmargin_pct,
        inputs={"revenue": f"{_FR}revenue", "cost": f"{_FR}operating_cost"},
        category="guosheng",
        description="Guosheng proxy of gross_profit_margin_pct.",
    ),
    parameterized_spec(
        name="adm_exp_ratio", function=_ratio,
        inputs={"numerator": f"{_FR}administration_expense_ttm", "denominator": f"{_FR}operating_revenue_ttm"},
        category="guosheng",
        description="Guosheng proxy of admin_expense_rate.",
    ),
    # -- Dynamically-resolved _ProxyFactor targets: unlike the manifest's
    # statically-declared @FactorRegistry.register(..., aliases=[...])
    # aliases, these four resolve their target_name programmatically at
    # call time (FactorRegistry.get(self.target_name) inside __init__), so
    # the packaged manifest's legacy_alias_targets table has no entry for
    # them (confirmed: targets.get("yoy_np") etc. all return None) and they
    # do NOT auto-resolve through catalog.py's alias machinery the way
    # "bps" or "asset_turnover" do. Each target below is itself already a
    # real, active spec, so these are transcribed as fresh duplicates of
    # that target's exact formula (verified by reading both the proxy's
    # __init__(target_name=...) and the target's own real implementation).
    parameterized_spec(
        name="yoy_total_assets", function=qf.year_over_year,
        inputs={"values": f"{_FR}total_assets_quarterly"},
        params={"periods_per_year": 4, "zero_denominator": "nan"},
        category="guosheng",
        description="Guosheng proxy of total_asset_growth_rate.",
    ),
    parameterized_spec(
        name="yoy_op", function=qf.year_over_year,
        inputs={"values": f"{_FR}operating_profit_quarterly"},
        params={"periods_per_year": 4, "zero_denominator": "nan"},
        category="guosheng",
        description="Guosheng proxy of operating_profit_growth_rate.",
    ),
    parameterized_spec(
        name="yoy_or", function=_identity,
        inputs={"value": f"{_FR}inc_revenue_yoy"},
        category="guosheng",
        description="Guosheng proxy of inc_revenue_yoy (an already-real identity PIT field).",
    ),
    parameterized_spec(
        name="yoy_np", function=_yoy_pct,
        inputs={"values": f"{_FR}net_profit_quarterly"},
        category="guosheng",
        description="Guosheng proxy of inc_net_profit_yoy.",
    ),
    # -- Genuinely new guosheng-only formulas (instant/TTM, no cross-cadence
    # shift needed). --
    parameterized_spec(
        name="currency_ratio", function=_ratio,
        inputs={"numerator": f"{_FR}net_operate_cash_flow_ttm", "denominator": f"{_FR}net_profit_ttm"},
        category="guosheng",
    ),
    parameterized_spec(
        name="safexp_operrev", function=_safexp_operrev,
        inputs={
            "sale_expense_ttm": f"{_FR}sale_expense_ttm", "admin_expense_ttm": f"{_FR}administration_expense_ttm",
            "financial_expense_ttm": f"{_FR}financial_expense_ttm", "revenue_ttm": f"{_FR}operating_revenue_ttm",
        },
        category="guosheng",
    ),
    parameterized_spec(
        name="ocfp", function=_ocfp,
        inputs={
            "operating_profit_ttm": f"{_FR}operating_profit_ttm",
            "interest_expense_ttm": f"{_FR}interest_expense_ttm",
            "market_cap": f"{_VAL}market_cap",
        },
        category="guosheng",
    ),
    # -- Quarterly-cadence YoY factors (single-quarter, non-TTM inputs, so
    # the same _quarterly + quant_core.factors.year_over_year convention
    # used for the growth factors in legacy_financial_ratios.py applies
    # directly; the source's own _calc_yoy_growth is that exact formula). --
    parameterized_spec(
        name="yoy_np_q", function=qf.year_over_year,
        inputs={"values": f"{_FR}net_profit_quarterly"},
        params={"periods_per_year": 4, "zero_denominator": "nan"},
        category="guosheng",
    ),
    parameterized_spec(
        name="yoy_or_q", function=qf.year_over_year,
        inputs={"values": f"{_FR}revenue_quarterly"},
        params={"periods_per_year": 4, "zero_denominator": "nan"},
        category="guosheng",
    ),
    parameterized_spec(
        name="yoy_op_q", function=qf.year_over_year,
        inputs={"values": f"{_FR}operating_profit_quarterly"},
        params={"periods_per_year": 4, "zero_denominator": "nan"},
        category="guosheng",
    ),
    parameterized_spec(
        name="yoy_ocf", function=qf.year_over_year,
        inputs={"values": f"{_FR}operating_cash_flow_quarterly"},
        params={"periods_per_year": 4, "zero_denominator": "nan"},
        category="guosheng",
    ),
    parameterized_spec(
        name="yoy_ocf_q", function=qf.year_over_year,
        inputs={"values": f"{_FR}operating_cash_flow_quarterly"},
        params={"periods_per_year": 4, "zero_denominator": "nan"},
        category="guosheng",
        description="Identical formula to yoy_ocf -- the source's _YoYocfFactor and _YoYocfQFactor bodies are byte-identical (neither actually TTMs the cash-flow value), transcribed faithfully rather than assumed to differ.",
    ),
    parameterized_spec(
        name="yoy_eps_q", function=qf.year_over_year,
        inputs={"values": f"{_FR}eps_quarterly"},
        params={"periods_per_year": 4, "zero_denominator": "nan"},
        category="guosheng",
    ),
    parameterized_spec(
        name="yoy_orps_q", function=_yoy_of_ratio,
        inputs={"numerator_q": f"{_FR}revenue_quarterly", "denominator_q": f"{_FR}total_equity_quarterly"},
        params={"periods_per_year": 4},
        category="guosheng",
    ),
    parameterized_spec(
        name="yoy_ocfps_q", function=_yoy_ocfps_q_ratio,
        inputs={
            "operating_profit_q": f"{_FR}operating_profit_quarterly",
            "interest_expense_q": f"{_FR}interest_expense_quarterly",
            "total_equity_q": f"{_FR}total_equity_quarterly",
        },
        params={"periods_per_year": 4},
        category="guosheng",
        description="OCFPS = (operating_profit + interest_expense) / total_equity, single-quarter (not TTM); interest_expense is treated as 0 where missing, matching the source's fillna(0).",
    ),
)

__all__ = ["GUOSHENG_FACTORS"]
