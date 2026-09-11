"""Provider-backed factor contracts for data-owned legacy families.

Some legacy families are not mathematical OHLCV transforms: news, macro, ETF,
Barra and defense signals depend on upstream datasets and publication timing.
The canonical repository keeps those values as explicit provider panels rather
than importing the old data clients.  This preserves names/aliases while keeping
the factor layer pure and I/O-free.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from importlib.resources import files

import pandas as pd

from .spec import FactorSpec

PROVIDER_BACKED_PREFIXES = (
    "analysis_v2/factors/news_",
    "analysis_v2/factors/sector_news_factors.py",
    "analysis_v2/factors/defense_",
    "analysis_v2/factors/etf_timing/",
    "analysis_v2/factors/gs_quant_factors.py",
    "analysis_v2/factors/barra.py",
    "analysis_v2/factors/macro.py",
    "analysis_v2/factors/intraday_",
    "analysis_v2/factors/cross_asset_",
    "analysis_v2/factors/market_breadth.py",
    "analysis_v2/factors/chip_distribution.py",
    "analysis_v2/factors/events.py",
    "analysis_v2/factors/northbound.py",
    "analysis_v2/factors/analyst",
    "analysis_v2/factors/consensus_revision.py",
    "analysis_v2/factors/shareholder_structure.py",
    "analysis_v2/factors/dragon_tiger.py",
    "analysis_v2/factors/esg.py",
    "analysis_v2/factors/capital_gain_overhang.py",
    "analysis_v2/factors/cb_factors.py",
    "analysis_v2/factors/macro_beta.py",
    "analysis_v2/factors/strategy_a.py",
    "analysis_v2/factors/strategy_a_novel.py",
    "analysis_v2/factors/llm_factors.py",
    "analysis_v2/factors/migrated_jq.py",
    "analysis_v2/factors/portfolio_",
    "analysis_v2/factors/etf_alpha_layer.py",
    "analysis_v2/factors/independent_alpha_eval.py",
    "analysis_v2/factors/investor_attention.py",
    "analysis_v2/factors/stock_network_centrality.py",
    "analysis_v2/factors/industry_relative_valuation.py",
    "analysis_v2/factors/industry_reversal.py",
)


def _identity(value: pd.DataFrame) -> pd.DataFrame:
    return value.copy()


def _is_provider_source(source_file: str) -> bool:
    return any(source_file.startswith(prefix) for prefix in PROVIDER_BACKED_PREFIXES)


def provider_specs(existing: Iterable[str] = ()) -> tuple[FactorSpec, ...]:
    """Build active specs for provider-owned legacy names not yet canonicalized."""

    payload = json.loads(
        files("factor_compute.data").joinpath("legacy_manifest.json").read_text(encoding="utf-8")
    )
    existing_names = set(existing)
    grouped: dict[str, dict[str, object]] = {}
    for record in payload["records"]:
        name = record.get("canonical_name")
        source = record.get("source_file", "")
        if not isinstance(name, str) or not isinstance(source, str) or not _is_provider_source(source):
            continue
        if record.get("status") != "migrated" or name in existing_names:
            continue
        item = grouped.setdefault(name, {"aliases": [], "source": source})
        item["aliases"].extend(alias for alias in record.get("aliases", ()) if isinstance(alias, str))

    result: list[FactorSpec] = []
    alias_claims: dict[str, str] = {}
    for name, item in sorted(grouped.items()):
        aliases_list: list[str] = []
        for alias in dict.fromkeys(item["aliases"]):
            key = alias.lower()
            if key not in alias_claims:
                alias_claims[key] = name
                aliases_list.append(alias)
        aliases = tuple(aliases_list)
        compute = _identity
        compute.__name__ = name
        result.append(
            FactorSpec(
                name=name,
                compute=compute,
                inputs={"value": f"provider.{name}"},
                category="provider",
                aliases=aliases,
                description=(
                    "Provider-backed factor contract. The upstream provider must supply "
                    "the point-in-time date×symbol panel under provider.<name>."
                ),
            )
        )
    return tuple(result)


__all__ = ["PROVIDER_BACKED_PREFIXES", "provider_specs"]
