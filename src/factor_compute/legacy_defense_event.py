"""Event-driven "defense" factor family (batch 7 of the provider-stub
reduction, part 3 of 4 for the "defense" families) -- entirely deferred.

Source: ``analysis_v2/factors/defense_event.py`` (module docstring: "大宗交易、
龙虎榜、涨跌停、融资融券" -- block trade, dragon-tiger list, limit-up/down,
margin trading). All 23 registered names in this source file were read and
verified against their actual ``compute()``/``compute_batch()`` bodies (not
guessed from name or docstring); every one of them is built exclusively from
data this project has no panel-key convention for, and none can be derived
from ``daily.*``/``fundamental.*``/``valuation.*``:

* ``block_premium_rate``, ``block_amount``, ``block_volume``, ``block_count``,
  ``block_volume_ratio``, ``block_signal`` -- read from the ``block_trade``
  event table via ``analysis_v2.data.event_live.fetch()``, a per-day
  intraday/report data feed of actual reported block (negotiated) trades
  (price, volume, premium/discount rate versus the day's close). There is no
  OHLCV-derived proxy for "did a block trade happen today, and at what
  premium" -- it is reported transaction data, not a price/volume
  computation.
* ``dt_buy_amount``, ``dt_sell_amount``, ``dt_net_amount``, ``dt_appearances``,
  ``dt_buy_sell_ratio``, ``dt_strength``, ``dt_appearances_20d``,
  ``dt_net_amount_rank`` -- read from the ``dragon_tiger`` event table (the
  exchange's daily disclosed "top trading seats" list for stocks with
  unusual volume/price moves), a curated, symbol-specific inclusion list
  with each session's buy/sell amounts by seat. Not derivable from OHLCV.
* ``limit_up_flag``, ``limit_down_flag``, ``limit_up_times``,
  ``limit_down_times``, ``limit_up_20d_count``, ``limit_down_20d_count`` --
  read from the ``limit_up_pool``/``limit_down_pool`` event tables (the
  exchange's own daily "stocks currently at their price limit" list,
  including consecutive-limit counts), not a threshold computed from
  ``daily.close``/``daily.pre_close``. A computed proxy ("close within X% of
  the previous close") would need per-board limit-percentage rules (main
  board +-10%, ChiNext/STAR +-20%, ST stocks +-5%, newly-listed stocks
  unlimited on day one) that vary by listing venue/status and are not
  encoded in this project's daily panels at all -- guessing a single
  hard-coded threshold would silently misclassify a meaningful fraction of
  the universe, exactly the kind of unverifiable approximation the
  standing verification requirement says not to ship.
* ``mt_balance_chg_1d``, ``mt_buy_ratio``, ``mt_net_buy_ratio`` -- read from
  the ``margin_trading`` (融资融券) meta table via
  ``FactorCache.load_meta_panel()``: daily margin balance / margin buy /
  margin repay amounts, a distinct regulatory/broker data feed with no
  relationship to OHLCV.

None of ``block_trade``, ``dragon_tiger``, ``limit_up_pool``,
``limit_down_pool`` or ``margin_trading`` has an established panel-key
convention anywhere in this project (confirmed: no ``event.*`` prefix, no
``margin.*`` prefix, nothing resembling them in ``definitions.py`` or any
prior migrated batch) -- inventing one unilaterally in this batch, for four
distinct and mutually-unrelated external data feeds, at once, is exactly
the kind of new infrastructure this task's standing instructions say to
leave as a provider stub rather than build ad hoc (the same judgment
already applied to ``legacy_barra.py``'s deferred
``beta``/``residual_volatility`` family, which needs a benchmark-index
panel this project likewise has no convention for).

All 23 provider names in ``analysis_v2/factors/defense_event.py`` are
therefore deferred; none are migrated in this batch. This module exists
(exporting an empty tuple) purely so the accounting above is discoverable
from the same place a future migration pass would look, matching this
project's convention of documenting every deferred name's specific reason
rather than leaving it silently unexplained.
"""

from __future__ import annotations

from .spec import FactorSpec

DEFENSE_EVENT_FACTORS: tuple[FactorSpec, ...] = ()

__all__ = ["DEFENSE_EVENT_FACTORS"]
