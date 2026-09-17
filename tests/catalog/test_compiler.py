"""Unit tests for CatalogCompiler's alias-ownership resolution.

The default CATALOG's structure/alias table is protected by
tests/test_catalog_snapshot.py, but that only proves "the compiler still
produces the same result on the real 2911-spec manifest" -- it can't tell you
*why* an alias went where it did, and a bug that happens not to change any of
the real manifest's outcomes would sail through it silently. These tests
exercise the compiler directly against small, controlled manifests so each
rule has one test that fails for exactly one reason.
"""

from __future__ import annotations

import pytest

from factor_compute.catalog.compiler import CatalogCompiler
from factor_compute.model import FactorSpec


def _spec(
    name: str, *, aliases: tuple[str, ...] = (), category: str = "technical"
) -> FactorSpec:
    return FactorSpec(
        name=name,
        compute=lambda **_: None,
        inputs={},
        category=category,
        aliases=aliases,
    )


@pytest.fixture
def no_manifest(monkeypatch: pytest.MonkeyPatch) -> None:
    """A compiler with an empty manifest: no redirects, no injected aliases."""

    monkeypatch.setattr(
        "factor_compute.catalog.compiler.inventory.legacy_alias_targets", dict
    )
    monkeypatch.setattr(
        "factor_compute.catalog.compiler.inventory.legacy_aliases_for", lambda name: ()
    )


def test_seed_is_last_declared_wins_not_first_claim(no_manifest: None) -> None:
    """Two specs in the same seeded group declare the same alias.

    seed() uses plain key assignment while walking the group in order, so the
    *later* spec's claim overwrites the earlier one in the seed table --
    resolve() then honors that seed when it re-walks the same specs. This is
    the exact behavior the CatalogCompiler docstring calls out as
    non-obvious: getting it backwards silently reassigns alias ownership.
    """

    early = _spec("early_name", aliases=("shared_alias",))
    late = _spec("late_name", aliases=("shared_alias",))

    compiler = CatalogCompiler()
    compiler.seed((early, late))
    resolved_early = compiler.resolve(early)
    resolved_late = compiler.resolve(late)

    assert resolved_early.aliases == ()
    assert resolved_late.aliases == ("shared_alias",)


def test_resolve_drops_alias_manifest_redirects_elsewhere(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A manifest redirect to a *different* canonical name beats the spec's own claim."""

    monkeypatch.setattr(
        "factor_compute.catalog.compiler.inventory.legacy_alias_targets",
        lambda: {"roa": "roa_ttm"},
    )
    monkeypatch.setattr(
        "factor_compute.catalog.compiler.inventory.legacy_aliases_for", lambda name: ()
    )

    spec = _spec("roa_annual", aliases=("roa",))
    compiler = CatalogCompiler()
    compiler.seed((spec,))
    resolved = compiler.resolve(spec)

    assert resolved.aliases == ()


def test_resolve_keeps_alias_when_manifest_target_is_self(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A manifest redirect that happens to point back at the same spec is a no-op, not a drop."""

    monkeypatch.setattr(
        "factor_compute.catalog.compiler.inventory.legacy_alias_targets",
        lambda: {"roa": "roa_ttm"},
    )
    monkeypatch.setattr(
        "factor_compute.catalog.compiler.inventory.legacy_aliases_for", lambda name: ()
    )

    spec = _spec("roa_ttm", aliases=("roa",))
    compiler = CatalogCompiler()
    compiler.seed((spec,))
    resolved = compiler.resolve(spec)

    assert resolved.aliases == ("roa",)


def test_resolve_injects_legacy_aliases_for_non_provider_spec(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A non-provider spec with no hand-declared aliases still gets manifest-sourced ones."""

    monkeypatch.setattr(
        "factor_compute.catalog.compiler.inventory.legacy_alias_targets", dict
    )
    monkeypatch.setattr(
        "factor_compute.catalog.compiler.inventory.legacy_aliases_for",
        lambda name: ("MA5", "ma5") if name == "ma_5" else (),
    )

    spec = _spec("ma_5", category="technical")
    compiler = CatalogCompiler()
    compiler.seed((spec,))
    resolved = compiler.resolve(spec)

    assert resolved.aliases == ("MA5", "ma5")


def test_resolve_never_injects_legacy_aliases_for_provider_spec(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Provider-backed specs are identity passthroughs; legacy_aliases_for is skipped for them."""

    monkeypatch.setattr(
        "factor_compute.catalog.compiler.inventory.legacy_alias_targets", dict
    )
    monkeypatch.setattr(
        "factor_compute.catalog.compiler.inventory.legacy_aliases_for",
        lambda name: ("SHOULD_NOT_APPEAR",),
    )

    spec = _spec("some_provider_name", category="provider")
    compiler = CatalogCompiler()
    compiler.seed((spec,))
    resolved = compiler.resolve(spec)

    assert resolved.aliases == ()


def test_resolve_alias_already_claimed_by_another_spec_is_dropped(
    no_manifest: None,
) -> None:
    """seed() claims an alias for spec A; spec B (not part of the seeded group) can't take it."""

    owner = _spec("owner_name", aliases=("taken",))
    other = _spec("other_name", aliases=("taken",))

    compiler = CatalogCompiler()
    compiler.seed((owner,))
    resolved_other = compiler.resolve(other)

    assert resolved_other.aliases == ()


def test_finalize_applies_redirect_when_shadowed_slot_is_a_placeholder(
    no_manifest: None,
) -> None:
    """An alias that collides with a *pending* placeholder's canonical name still redirects."""

    real_target = _spec("real_target", category="technical")
    placeholder = FactorSpec(
        name="old_name",
        compute=lambda **_: None,
        inputs={},
        category="legacy",
        status="pending",
    )

    compiler = CatalogCompiler()
    compiler._legacy_alias_targets = {"old_name": "real_target"}
    catalog = compiler.finalize((real_target, placeholder))

    assert catalog.get("old_name").name == "real_target"


def test_finalize_skips_redirect_when_shadowed_slot_is_a_real_active_spec(
    no_manifest: None,
) -> None:
    """Direct canonical-name lookup wins over a manifest redirect for a real, active spec."""

    ema_5 = _spec("ema_5", category="technical")  # real, hand-written, active
    a_ema_5 = _spec("a_ema_5", category="technical")

    compiler = CatalogCompiler()
    compiler._legacy_alias_targets = {"ema_5": "a_ema_5"}
    catalog = compiler.finalize((ema_5, a_ema_5))

    assert catalog.get("ema_5").name == "ema_5"


def test_finalize_freezes_the_catalog(no_manifest: None) -> None:
    spec = _spec("frozen_check")
    compiler = CatalogCompiler()
    compiler.seed((spec,))
    catalog = compiler.finalize((compiler.resolve(spec),))

    assert catalog.is_frozen
    with pytest.raises(RuntimeError):
        catalog.add(_spec("too_late"))
    with pytest.raises(RuntimeError):
        catalog.set_alias("too_late", "frozen_check")
