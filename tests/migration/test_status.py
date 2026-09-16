"""Migration status/report contract."""

from __future__ import annotations

from factor_compute import migration_report, migration_status
from factor_compute.migration.report import provider_breakdown


def test_migration_status_reflects_catalog_membership() -> None:
    assert migration_status("MA5") == "migrated"
    assert migration_status("pe_ratio") == "migrated"
    assert migration_status("definitely_not_a_factor") == "pending"


def test_migration_report_floors() -> None:
    report = migration_report()
    assert report["legacy_registration_records"] > 1300
    assert report["active_specs"] >= 45


def test_migration_report_and_provider_breakdown_are_consistent() -> None:
    report = migration_report()
    assert report["pure_specs"] + report["provider_specs"] == report["active_specs"]
    assert report["pure_specs"] >= 1476  # batch 1 (raw lag family) floor

    breakdown = provider_breakdown()
    assert sum(breakdown.values()) == report["provider_specs"]
