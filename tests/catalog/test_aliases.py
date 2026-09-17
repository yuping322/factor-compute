"""Alias-resolution contract: the legacy runtime's resolved alias table must
be reproduced exactly, and a real spec's own canonical name must never be
shadowed by a legacy alias redirect.
"""

from __future__ import annotations

import pandas as pd
import quant_core.indicators as qi

from factor_compute import CATALOG, get_factors
from factor_compute.catalog.inventory import legacy_alias_targets


def test_legacy_alias_targets_resolve_correctly() -> None:
    for alias, target in legacy_alias_targets().items():
        resolved = CATALOG.get(alias).name
        # The legacy runtime's resolved alias table wins *except* when the
        # alias string is itself the canonical name of a real (non-provider)
        # spec independently authored in this repository -- direct-name
        # lookup takes precedence there (see catalog/compiler.py's tail-loop
        # guard and test_ema_5_is_not_shadowed_by_a_ema_5 for the concrete
        # case: "ema5" -> "a_ema_5" in the snapshot, but "ema_5" is its own
        # spec).
        assert resolved == target or resolved == alias


def test_no_active_non_provider_spec_is_shadowed_by_a_legacy_alias() -> None:
    """A FactorSpec registered under canonical name X must remain reachable
    as CATALOG.get(X).name == X. It is possible for a legacy alias in the
    runtime snapshot to target a *different* canonical name (often because
    two source files independently registered the same concept), and the
    catalog assembly's tail loop intentionally lets that alias redirect a
    manifest-derived *placeholder* (a ``provider`` identity stub) at that
    name -- but it must never redirect away from a real, independently
    authored spec's own name (catalog/compiler.py's own precedence rule:
    canonical names beat aliases).

    Caught twice: "sales_growth" (a different file's "revenue_growth"
    claims it as an alias) and, once fixed, "ema_5" (a different file's
    "a_ema_5" claims it) -- the second was a pre-existing bug in the
    catalog assembly's alias tail loop itself (it did not check whether the
    alias key it was about to redirect was already a real spec's own name),
    now fixed there rather than patched per-name.
    """

    for spec in CATALOG.values():
        if spec.status != "active" or spec.category == "provider":
            continue
        resolved = CATALOG.get(spec.name)
        assert resolved.name == spec.name, (
            f"{spec.name!r} is shadowed by legacy alias resolution -> "
            f"CATALOG.get({spec.name!r}) returns {resolved.name!r} instead"
        )


def test_ema_5_is_not_shadowed_by_a_ema_5(panel: pd.DataFrame) -> None:
    """Regression test for the exact bug: analysis_v2/factors/technical.py
    registers ``a_ema_5`` with ``ema_5`` as one of its own legacy aliases,
    so the runtime alias snapshot maps ``ema5`` -> ``a_ema_5``. That must
    never redirect a lookup of the *real*, independently authored ``ema_5``
    FactorSpec away from itself.
    """

    assert CATALOG.get("ema_5").name == "ema_5"
    assert CATALOG.get("a_ema_5").name == "a_ema_5"
    close = panel
    result = get_factors(["ema_5"], panels={"daily.close": close})
    expected = qi.ema(close, span=5).stack(future_stack=True)
    expected.index.names = ["date", "symbol"]
    pd.testing.assert_series_equal(result["ema_5"], expected, check_names=False)
