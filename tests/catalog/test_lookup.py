"""CATALOG name/alias lookup contract: every manifest name must resolve,
and list_factors() must surface known active names.
"""

from __future__ import annotations

from factor_compute import CATALOG, list_factors, load_legacy_manifest


def test_every_manifest_entry_resolves_in_catalog() -> None:
    entries = load_legacy_manifest()
    assert len(entries) > 1300
    for entry in entries:
        if entry.canonical_name is not None:
            assert CATALOG.get(entry.canonical_name)
        for alias in entry.aliases:
            assert CATALOG.get(alias)


def test_direct_alias_lookups_resolve_to_canonical_name() -> None:
    assert CATALOG.get("MA5").name == "ma_5"
    assert CATALOG.get("ma5").name == "ma_5"
    assert CATALOG.get("ROC_10").name == "roc_10"


def test_list_factors_includes_known_active_names() -> None:
    assert "ma_5" in list_factors()
    assert "pe_ratio" in list_factors()
