"""Run factor-compute against one committed quant-data-platform snapshot.

Examples:
    python run_factors.py --qdata-root /data/qdata \
        --start 2025-01-01 --end 2025-03-31 \
        --symbols 000001.SZ --factors MA5,PE

    python run_factors.py --qdata-root /data/qdata \
        --start 2025-01-01 --end 2025-03-31 \
        --symbols 000001.SZ --all-supported --output wide --save factors.parquet
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

DEFAULT_FACTORS = ("MA5", "PE")


def _add_local_sources() -> None:
    """Make both sibling source trees importable from a checkout."""

    root = Path(__file__).resolve().parent
    candidates = (
        root / "src",
        Path(os.environ["QDATA_SRC"])
        if os.environ.get("QDATA_SRC")
        else root.parent / "quant-data-platform" / "src",
    )
    for candidate in reversed(candidates):
        if candidate.is_dir() and str(candidate) not in sys.path:
            sys.path.insert(0, str(candidate))


def _csv_values(value: str | None) -> tuple[str, ...]:
    if not value:
        return ()
    return tuple(dict.fromkeys(item.strip() for item in value.split(",") if item.strip()))


def _resolve_default_qdata_root() -> str | None:
    return os.environ.get("QDATA_ROOT") or os.environ.get("QDATA_MARKET_DATA_DIR")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--provider",
        choices=("qdata", "parquet", "tushare", "composite"),
        default=os.environ.get("FACTOR_COMPUTE_PROVIDER", "qdata"),
        help="data provider backend (default: qdata; fallbacks: parquet, tushare, composite)",
    )
    parser.add_argument(
        "--qdata-root",
        default=_resolve_default_qdata_root(),
        help="qdata root containing committed snapshots (or QDATA_ROOT / QDATA_MARKET_DATA_DIR)",
    )
    parser.add_argument(
        "--parquet-root",
        default=None,
        help="fallback Parquet store root when --provider is parquet or composite (defaults to --qdata-root)",
    )
    parser.add_argument(
        "--tushare-token",
        default=None,
        help=(
            "Tushare Pro token when --provider is tushare or composite "
            "(prefer TUSHARE_TOKEN env var; CLI flags are visible in process lists)"
        ),
    )
    parser.add_argument(
        "--snapshot", default="latest", help="snapshot id, default: latest"
    )
    parser.add_argument("--start", required=True, help="inclusive evaluation date")
    parser.add_argument("--end", required=True, help="inclusive evaluation date")
    parser.add_argument(
        "--symbols",
        help="comma-separated instrument ids; omit to query all instruments",
    )
    parser.add_argument(
        "--universe", help="calculation pool (CSV or all), defaults to --symbols",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--factors",
        default=",".join(DEFAULT_FACTORS),
        help="comma-separated factor names, default: MA5,PE",
    )
    group.add_argument(
        "--all-supported",
        action="store_true",
        help="run every active factor whose inputs have a qdata mapping",
    )
    group.add_argument(
        "--all",
        action="store_true",
        help="run every active factor and report unsupported inputs (exit 0 with --allow-partial)",
    )
    parser.add_argument(
        "--output",
        choices=("long", "wide"),
        default="long",
        help="result shape, default: long MultiIndex(date, symbol)",
    )
    parser.add_argument("--save", type=Path, help="optional .parquet or .csv output path")
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="continue and exit 0 when --all has failed factors",
    )
    parser.add_argument(
        "--no-strict",
        action="store_true",
        help="allow qdata partial coverage; missing cells remain NaN",
    )
    return parser


class _PanelCache:
    """Load each qdata input once at the largest required lookback."""

    def __init__(
        self,
        provider,
        lookbacks: dict[str, int],
        start: str,
        end: str,
    ) -> None:
        self.provider = provider
        self.lookbacks = lookbacks
        self.start = start
        self.end = end
        self._panels: dict[str, pd.DataFrame] = {}
        self._loaded_meta: dict[str, tuple[pd.Timestamp, pd.Timestamp, int]] = {}

    def short_history(self, reference: str, lookback: int) -> bool:
        panel = self._panels.get(reference)
        if panel is None or lookback <= 0:
            return False
        start = pd.Timestamp(self.start)
        if panel.index.tz is not None and start.tz is None:
            start = start.tz_localize(panel.index.tz)
        elif panel.index.tz is None and start.tz is not None:
            start = start.tz_localize(None)
        return int((panel.index < start).sum()) < lookback

    def __call__(
        self,
        reference: str,
        start: str | None,
        end: str | None,
        lookback: int,
    ) -> pd.DataFrame:
        req_start = start or self.start
        req_end = end or self.end
        req_start_ts = pd.Timestamp(req_start)
        req_end_ts = pd.Timestamp(req_end)
        meta = self._loaded_meta.get(reference)
        need_load = (
            reference not in self._panels
            or meta is None
            or req_start_ts < meta[0]
            or req_end_ts > meta[1]
            or lookback > meta[2]
        )
        if need_load:
            started = time.perf_counter()
            target_lb = max(self.lookbacks.get(reference, lookback), lookback)
            self._panels[reference] = self.provider.load(
                reference,
                req_start,
                req_end,
                target_lb,
            )
            self._loaded_meta[reference] = (req_start_ts, req_end_ts, target_lb)
            panel = self._panels[reference]
            print(
                f"loaded {reference}: {panel.shape[0]} dates x "
                f"{panel.shape[1]} symbols in {time.perf_counter() - started:.1f}s"
            )
        panel = self._panels[reference]
        if panel.empty:
            return panel
        idx_tz = panel.index.tz if isinstance(panel.index, pd.DatetimeIndex) else None

        def _align_ts(val: str) -> pd.Timestamp:
            ts = pd.Timestamp(val)
            if idx_tz is not None:
                return ts.tz_localize(idx_tz) if ts.tzinfo is None else ts.tz_convert(idx_tz)
            return ts.tz_localize(None) if ts.tzinfo is not None else ts

        start_ts = _align_ts(req_start)
        end_ts = _align_ts(req_end)
        bounded = panel.loc[panel.index <= end_ts]
        if bounded.empty:
            return bounded
        if lookback > 0:
            before = bounded.index[bounded.index < start_ts]
            warmup = before[-lookback:]
            slice_start = warmup[0] if len(warmup) > 0 else start_ts
        else:
            slice_start = start_ts
        return bounded.loc[bounded.index >= slice_start]


def _factor_names(args, catalog) -> tuple[str, ...]:
    if args.all or args.all_supported:
        names = tuple(catalog.list(status="active"))
    else:
        names = _csv_values(args.factors)
    if not names:
        raise ValueError("at least one factor is required")
    return names


def _select_names(names, catalog, supported: set[str], *, all_supported: bool):
    selected = []
    skipped: list[tuple[str, tuple[str, ...]]] = []
    for name in names:
        spec = catalog.get(name)
        missing = tuple(sorted(set(spec.inputs.values()) - supported))
        if missing and all_supported:
            skipped.append((name, missing))
        elif missing:
            raise ValueError(
                f"factor {name!r} needs unmapped qdata inputs: {', '.join(missing)}"
            )
        else:
            selected.append(name)
    return tuple(selected), skipped


def _write_result(frame: pd.DataFrame, path: Path) -> None:
    suffix = path.suffix.lower()
    if suffix not in {".csv", ".parquet", ".pq"}:
        raise ValueError("--save must end in .parquet, .pq, or .csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=f"{suffix}.tmp"
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        if suffix == ".csv":
            frame.to_csv(tmp_path)
        else:
            frame.to_parquet(tmp_path)
        os.replace(tmp_path, path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _build_provider(args: argparse.Namespace, symbols: tuple[str, ...]):
    from factor_compute import QDataPanelProvider
    from factor_compute.parquet_tushare_provider import (
        CompositePanelProvider,
        ParquetStorePanelProvider,
        TusharePanelProvider,
    )

    provider_name = getattr(args, "provider", "qdata") or "qdata"
    if provider_name == "qdata":
        qdata_root = args.qdata_root or _resolve_default_qdata_root()
        if not qdata_root:
            raise ValueError(
                "--qdata-root is required for default provider 'qdata' unless "
                "QDATA_ROOT or QDATA_MARKET_DATA_DIR is set (or switch with --provider)"
            )
        return QDataPanelProvider.from_root(
            qdata_root,
            snapshot=args.snapshot,
            instruments=symbols,
            strict=not args.no_strict,
        )
    if provider_name == "parquet":
        parquet_root = getattr(args, "parquet_root", None) or args.qdata_root or _resolve_default_qdata_root()
        if not parquet_root:
            raise ValueError("--parquet-root or --qdata-root is required for --provider parquet")
        return ParquetStorePanelProvider(parquet_root, instruments=symbols)
    if provider_name == "tushare":
        return TusharePanelProvider(token=getattr(args, "tushare_token", None), instruments=symbols)
    if provider_name == "composite":
        parquet_root = getattr(args, "parquet_root", None) or args.qdata_root or _resolve_default_qdata_root()
        if not parquet_root:
            raise ValueError("--parquet-root or --qdata-root is required for --provider composite")
        return CompositePanelProvider(
            [
                ParquetStorePanelProvider(parquet_root, instruments=symbols),
                TusharePanelProvider(token=getattr(args, "tushare_token", None), instruments=symbols),
            ]
        )
    raise ValueError(f"unsupported provider: {provider_name!r}")


def run(args: argparse.Namespace) -> int:
    if pd.Timestamp(args.start) > pd.Timestamp(args.end):
        raise ValueError("--start must be on or before --end")

    _add_local_sources()
    from factor_compute import CATALOG, get_factors

    symbols = _csv_values(args.symbols)
    pool = getattr(args, "universe", None)
    universe = symbols if pool is None else (() if pool == "all" else _csv_values(pool))
    provider = _build_provider(args, universe)
    # QData raises its own checked query exceptions for unknown fields etc.
    # Keep non-QData providers usable without the optional dependency.
    query_errors: tuple[type[Exception], ...] = ()
    if getattr(args, "provider", "qdata") == "qdata":
        try:
            from qdata.api.models import QDataError
        except ImportError:
            pass
        else:
            query_errors = (QDataError,)
    print(f"calculation universe: {','.join(universe) or 'all'}")
    names = _factor_names(args, CATALOG)
    selected, skipped = _select_names(
        names,
        CATALOG,
        set(provider.supported_references),
        all_supported=args.all_supported or args.all,
    )
    if not selected:
        raise ValueError("no requested factors have a qdata input mapping")

    lookbacks: dict[str, int] = {}
    for name in selected:
        spec = CATALOG.get(name)
        for reference in spec.inputs.values():
            lookbacks[reference] = max(lookbacks.get(reference, 0), spec.lookback)
    loader = _PanelCache(
        provider, lookbacks, args.start, args.end
    )

    print(f"provider: {getattr(args, 'provider', 'qdata')} (snapshot: {getattr(provider, 'snapshot_id', 'n/a')})")
    print(f"evaluation range: {args.start} -> {args.end}")
    print(f"symbols: {args.symbols or 'all'}")
    print(f"coverage: {'partial allowed' if args.no_strict else 'strict'}")
    print(f"factors: {len(selected)} selected, {len(skipped)} skipped")

    started = time.perf_counter()
    successes: list[str] = []
    failures: list[tuple[str, str]] = []
    frames: list[pd.DataFrame] = []
    for position, name in enumerate(selected, start=1):
        try:
            frame = get_factors(
                name,
                loader=loader,
                start=args.start,
                end=args.end,
                symbols=symbols or None,
                output=args.output,
            )
            valid = int(frame.count().sum())
            state = "ok" if valid else ("empty-window" if frame.empty else "all-null")
            spec = CATALOG.get(name)
            short = sorted({ref for ref in spec.inputs.values() if loader.short_history(ref, spec.lookback)})
            detail = f", short-history={','.join(short)}" if short else ""
            print(f"coverage {name}: {state}, {valid}/{frame.size} non-null{detail}")
            successes.append(name)
            frames.append(frame)
        except (
            ValueError,
            KeyError,
            TypeError,
            RuntimeError,
            LookupError,
            ArithmeticError,
            OSError,
            *query_errors,
        ) as exc:  # report one bad factor without hiding the rest
            reason = str(exc).lower()
            if "allow_proxies" in reason:
                kind = "disabled"
            elif type(exc).__name__ in {"UnknownDatasetError", "UnknownFieldError"} or any(
                term in reason for term in (
                    "column", "date", "timestamp", "plan_id", "publication",
                    "dataset_not_published", "no_snapshot",
                )
            ):
                kind = "missing-contract"
            else:
                kind = "error"
            failures.append((name, f"{type(exc).__name__}: {exc} [{kind}]"))
        if len(selected) >= 20 and position % 20 == 0:
            print(f"progress: {position}/{len(selected)} factors")

    should_fail = bool((failures or (skipped and args.all)) and not args.allow_partial)
    if frames:
        result = pd.concat(frames, axis=1, join="outer")
        if args.output == "long":
            result = result.loc[:, ~result.columns.duplicated()]
        if args.save and not should_fail:
            _write_result(result, args.save)
            print(f"saved: {args.save}")
        print(result.tail())
    elapsed = time.perf_counter() - started
    print(f"completed in {elapsed:.1f}s: {len(successes)} succeeded, {len(failures)} failed")
    if skipped:
        print("skipped unmapped inputs:")
        for name, missing in skipped[:20]:
            print(f"  {name}: {', '.join(missing)}")
        if len(skipped) > 20:
            print(f"  ... and {len(skipped) - 20} more")
    if failures:
        print("failures:")
        for name, error in failures[:20]:
            print(f"  {name}: {error}")
        if len(failures) > 20:
            print(f"  ... and {len(failures) - 20} more")
    if should_fail:
        return 1
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        return run(args)
    except (ValueError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
