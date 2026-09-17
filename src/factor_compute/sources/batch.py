"""Production-scale factor computation: batch over the symbol universe.

``FactorRunner.compute()`` materializes a ``(factor, symbol)``-wide frame for
*every* requested factor before reshaping it to the long ``(date, symbol)``
result. Requesting hundreds of factors against the full ~5500-symbol A-share
market in one call was observed, during live validation, to reach ~14GB RSS
and get OOM-killed at a 15GB memory limit — an inherent consequence of that
wide-concat-then-stack design at this scale, not something a smarter
``PanelLoader`` cache can fix.

``compute_factor_panel_batched`` works around it the straightforward way: it
splits the universe into fixed-size symbol batches, runs one independent
``get_factors`` call per batch (each with its own bounded-memory
``QdataPanelLoader``), and writes each batch straight to a parquet file
instead of concatenating results in memory — so peak memory is bounded by one
batch, not the whole universe, however large the universe or the requested
factor list.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from factor_compute.api import get_factors
from factor_compute.catalog import CATALOG
from factor_compute.spec import FactorCatalog

from .qdata_source import QdataPanelLoader

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BatchResult:
    """Outcome of one symbol batch."""

    batch_index: int
    symbols: tuple[str, ...]
    path: str | None
    rows: int
    columns: int
    error: str | None = None


@dataclass(frozen=True)
class BatchRunSummary:
    """Outcome of the whole run: never holds the computed data itself."""

    output_dir: str
    factor_names: tuple[str, ...]
    batches: tuple[BatchResult, ...] = field(default_factory=tuple)

    @property
    def total_rows(self) -> int:
        return sum(b.rows for b in self.batches)

    @property
    def failed(self) -> tuple[BatchResult, ...]:
        return tuple(b for b in self.batches if b.error is not None)

    def files(self) -> list[str]:
        return [b.path for b in self.batches if b.path]


def full_universe(client: Any, *, dataset: str = "stock_daily", as_of: str) -> tuple[str, ...]:
    """Every symbol with at least one row in ``dataset`` as of ``as_of``."""
    from qdata import DataQuery  # local import: qdata is optional at import time

    result = client.query(
        DataQuery(dataset=dataset, start=as_of, end=as_of, columns=("symbol",))
    )
    return tuple(sorted(result.data["symbol"].unique()))


def _batches(symbols: Sequence[str], batch_size: int) -> list[tuple[str, ...]]:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    return [tuple(symbols[i : i + batch_size]) for i in range(0, len(symbols), batch_size)]


def compute_factor_panel_batched(
    client: Any,
    names: Sequence[str],
    *,
    symbols: Sequence[str] | None = None,
    start: str | None = None,
    end: str | None = None,
    batch_size: int = 500,
    output_dir: str | Path,
    catalog: FactorCatalog | None = None,
    adjustment: str = "none",
    skip_existing: bool = True,
) -> BatchRunSummary:
    """Compute ``names`` for the whole universe (or ``symbols``) in batches,
    writing one parquet file per batch under ``output_dir`` instead of
    holding the concatenated result in memory.

    A batch whose factors all raise (e.g. every requested name needs a
    ``fundamental.*`` ref this loader doesn't implement) is recorded in the
    summary with its error rather than aborting the whole run — a partial,
    honestly-reported run is more useful than losing every other batch's
    already-computed output. ``skip_existing`` (default) skips a batch whose
    output file already exists, so a run interrupted partway through (rate
    limit, OOM, network) can simply be re-invoked to pick up where it left
    off.
    """
    names = tuple(dict.fromkeys(names))
    if not names:
        raise ValueError("at least one factor name is required")
    catalog = catalog or CATALOG
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if symbols is None:
        if end is None:
            raise ValueError("symbols=None requires end= to resolve the full universe as of")
        symbols = full_universe(client, as_of=end)
    batches = _batches(tuple(symbols), batch_size)
    logger.info(
        "computing %d factors over %d symbols in %d batches of <=%d",
        len(names), len(symbols), len(batches), batch_size,
    )

    results: list[BatchResult] = []
    for i, batch_symbols in enumerate(batches):
        path = out_dir / f"batch_{i:04d}.parquet"
        if skip_existing and path.exists():
            existing = pd.read_parquet(path)
            results.append(
                BatchResult(i, batch_symbols, str(path), len(existing), existing.shape[1])
            )
            logger.info("batch %d/%d: skipped (already exists)", i + 1, len(batches))
            continue
        loader = QdataPanelLoader(client, adjustment=adjustment, instruments=batch_symbols)
        try:
            frame = get_factors(names, loader=loader, start=start, end=end, catalog=catalog)
        except Exception as exc:  # noqa: BLE001 - report and keep going, see docstring
            logger.error("batch %d/%d failed: %s", i + 1, len(batches), exc)
            results.append(BatchResult(i, batch_symbols, None, 0, 0, error=str(exc)))
            continue
        frame.to_parquet(path, compression="zstd")
        results.append(BatchResult(i, batch_symbols, str(path), len(frame), frame.shape[1]))
        logger.info(
            "batch %d/%d: %d symbols -> %d rows -> %s",
            i + 1, len(batches), len(batch_symbols), len(frame), path,
        )

    return BatchRunSummary(output_dir=str(out_dir), factor_names=names, batches=tuple(results))


__all__ = ["BatchResult", "BatchRunSummary", "compute_factor_panel_batched", "full_universe"]
