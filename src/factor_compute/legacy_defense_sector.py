"""Sector-rotation / industry factor family (batch 7 of the provider-stub
reduction, part 4 of 4 for the "defense" families) -- entirely deferred.

Source: ``analysis_v2/factors/defense_sector.py`` (module docstring: "行业
轮动与板块因子"). Every registered class's own single-symbol ``compute()``
body in this source file is a literal no-op today -- each one fetches
``daily.close``, computes ``close.pct_change()`` purely to get a
correctly-shaped index, and returns an **all-NaN** ``pd.Series`` over that
index (several have an explicit ``logger.debug(... "requires
cross-sectional ... data; {symbol} returns NaN")`` comment saying so). That
confirms, rather than merely suggests, that none of these 19 names can be
computed per-symbol at all; the *real* formulas the names denote live one
layer up, in ``analysis_v2/evaluation/reporting/evaluate_defense_alpha_
theme.py``'s ``add_sector_rotation_factors`` and
``add_sector_industry_factors``, both read directly (not guessed) to
confirm every one of them needs data this project has no panel-key
convention for:

* ``sector_rotation_strength``, ``sector_rotation_ma20``,
  ``sector_mom_spread_5``/``20``/``60``, ``sector_breadth_20``/``60``,
  ``sector_hhi_20``/``60`` (``add_sector_rotation_factors``) all start from
  ``ind_close``, a **date x industry-index** close panel loaded from a
  dedicated ``industry_daily`` market-data table (``_load_industry_close``
  / ``defense_panel_base.load_industry_close_panel``) -- a symbol-independent
  reference series (one column per industry, not per stock) that every
  stock in that industry gets broadcast the same value from
  (``np.broadcast_to(series.values[:, None], (len(series),
  len(rets.columns)))``). This is not a per-symbol OHLCV/fundamental/
  valuation quantity at all; it is a different *kind* of panel (indexed by
  industry code, not by stock symbol) that would need its own loader
  contract and its own industry-index data source, neither of which exists
  anywhere in this project (confirmed: no ``industry.*``, ``sector.*`` or
  any similar prefix in ``definitions.py`` or any prior migrated batch).
* ``ind_momentum_5``/``20``/``60``, ``ind_adjusted_mom_5``/``20``/``60``,
  ``ind_breadth_20``/``60``, ``ind_rotation_5``/``20``
  (``add_sector_industry_factors``) instead need a **stock -> industry_l1
  classification map** (``FactorCache().load_meta_panel("industry")``,
  ``industry_l1`` per symbol) to group *every stock in the whole loaded
  universe* by industry, compute each industry's median momentum
  cross-sectionally per date, then broadcast that industry median back to
  each of its member stocks (and, for ``ind_rotation_*``, additionally rank
  industries against each other by that median and diff the rank
  day-over-day). Like the industry-index panel above, this is fundamentally
  a many-symbols-at-once, industry-grouped aggregate -- not a per-symbol
  time series and not a same-panel cross-sectional transform like
  ``legacy_barra.py``'s ``non_linear_size`` (which only needed
  ``quant_core.factors.cross_zscore`` over a plain per-symbol
  ``valuation.market_cap`` panel). A stock->industry classification map is
  a genuinely new *kind* of input (a categorical grouping key, not a
  numeric panel), with no established convention in this project.

Both of these are exactly the same category of dependency this task's
standing instructions say to leave deferred: a symbol-independent
reference dataset (an industry index, or a stock->industry classification)
broadcast/grouped across the whole universe, for which this project has no
loading convention, no panel-key prefix and no PIT semantics defined yet --
the same judgment already applied to ``legacy_barra.py``'s deferred
``beta``/``beta_raw``/``residual_volatility`` family (which needs a
benchmark-index panel this project likewise has no convention for) and to
``legacy_defense_liquidity_ext.py``'s deferred ``liquidity_liq_beta_60``/
``120`` (a whole-market volume aggregate). Inventing either an
industry-index panel convention or a stock->industry classification-map
convention unilaterally, for a single batch of 19 names, is out of scope
for this pass.

All 19 provider names in ``analysis_v2/factors/defense_sector.py`` are
therefore deferred; none are migrated in this batch. This module exists
(exporting an empty tuple) purely so the accounting above is discoverable
from the same place a future migration pass would look, matching this
project's convention of documenting every deferred name's specific reason
rather than leaving it silently unexplained.
"""

from __future__ import annotations

from .spec import FactorSpec

DEFENSE_SECTOR_FACTORS: tuple[FactorSpec, ...] = ()

__all__ = ["DEFENSE_SECTOR_FACTORS"]
