"""Command-line interface for `biorigor` (`audit`, `placebo`, `citations`, `demo`)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import biorigor
from biorigor.io import DataLoadError, compute_overall_verdict, load_table
from biorigor.report import render_markdown, write_report
from biorigor.types import AuditReport, Severity


def _parse_csv_list(values: Sequence[str] | None) -> list[str] | None:
    if not values:
        return None
    out: list[str] = []
    for item in values:
        for part in str(item).split(","):
            cleaned = part.strip()
            if cleaned:
                out.append(cleaned)
    return out or None


def _emit_report(report: AuditReport, out_path: str | None, *, strict: bool) -> int:
    if out_path is not None:
        write_report(report, out_path)
    else:
        sys.stdout.write(render_markdown(report))

    if strict and report.overall_verdict == Severity.FAIL:
        return 2
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="biorigor",
        description="Deterministic experimental rigor, leakage, placebo, and citation auditor.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. biorigor audit
    p_audit = sub.add_parser("audit", help="Audit an .h5ad or tabular dataset (.csv/.tsv/.parquet).")
    p_audit.add_argument("path", help="Primary dataset path (.h5ad, .csv, .tsv, or .parquet).")
    p_audit.add_argument("--test-path", default=None, help="Optional separate test dataset path.")
    p_audit.add_argument("--split-col", default=None, help="Column defining train/test splits.")
    p_audit.add_argument("--id-col", default=None, help="Optional observation ID column (tables).")
    p_audit.add_argument(
        "--group-cols",
        action="append",
        default=None,
        help="Group/donor/slide column(s) (comma-separated or repeated).",
    )
    p_audit.add_argument(
        "--coord-cols",
        action="append",
        default=None,
        help="Spatial coordinate column(s) for tables (e.g. x,y).",
    )
    p_audit.add_argument(
        "--feature-cols",
        action="append",
        default=None,
        help="Explicit numeric feature column(s) for tables.",
    )
    p_audit.add_argument("--spatial-key", default="spatial", help="AnnData obsm key for coordinates.")
    p_audit.add_argument("--target-col", default=None, help="Ground-truth target column (tables).")
    p_audit.add_argument("--pred-col", default=None, help="Prediction column (tables).")
    p_audit.add_argument("--baseline-col", default=None, help="Baseline prediction column (tables).")
    p_audit.add_argument("--pred-layer", default=None, help="AnnData layers key for predictions.")
    p_audit.add_argument("--baseline-layer", default=None, help="AnnData layers key for baseline.")
    p_audit.add_argument("--true-layer", default=None, help="AnnData layers key for ground truth.")
    p_audit.add_argument("--pred-obsm", default=None, help="AnnData obsm key for predictions.")
    p_audit.add_argument("--baseline-obsm", default=None, help="AnnData obsm key for baseline.")
    p_audit.add_argument("--strata-col", default=None, help="Strata column for stratified placebos.")
    p_audit.add_argument("--draw-group-col", default=None, help="Grouping column for paired draws.")
    p_audit.add_argument("--metric", default="pearson_r", help="Evaluation metric name.")
    p_audit.add_argument("--axis", default=None, help="Metric axis override (gene, cell, distribution).")
    p_audit.add_argument("--title", default=None, help="Custom report title.")
    p_audit.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    p_audit.add_argument("--out", default=None, help="Output path (.html, .md, or .json).")
    p_audit.add_argument("--strict", action="store_true", help="Exit 2 when overall verdict is FAIL.")

    # 2. biorigor placebo
    p_placebo = sub.add_parser("placebo", help="Run paired matched-placebo gate on a predictions table.")
    p_placebo.add_argument("path", help="Predictions table path (.csv, .tsv, or .parquet).")
    p_placebo.add_argument("--true-col", required=True, help="Ground-truth target column.")
    p_placebo.add_argument("--pred-col", required=True, help="Candidate prediction column.")
    p_placebo.add_argument("--baseline-col", default=None, help="Optional baseline prediction column.")
    p_placebo.add_argument(
        "--coord-cols",
        action="append",
        default=None,
        help="Optional spatial coordinate columns (e.g. x,y).",
    )
    p_placebo.add_argument("--strata-col", default=None, help="Optional strata column.")
    p_placebo.add_argument("--draw-group-col", default=None, help="Optional paired draw-group column.")
    p_placebo.add_argument("--metric", default="pearson_r", help="Metric name.")
    p_placebo.add_argument("--axis", default=None, help="Metric axis override.")
    p_placebo.add_argument("--title", default="Matched Placebo Statistical Gate", help="Report title.")
    p_placebo.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    p_placebo.add_argument("--out", default=None, help="Output path (.html, .md, or .json).")
    p_placebo.add_argument("--strict", action="store_true", help="Exit 2 when overall verdict is FAIL.")

    # 3. biorigor citations
    p_cite = sub.add_parser("citations", help="Verify DOIs and PMIDs in a file or text string.")
    p_cite.add_argument("source", help="Path to Markdown/text file or raw citation text.")
    p_cite.add_argument("--offline", action="store_true", help="Skip network requests (cache only).")
    p_cite.add_argument("--cache", default=None, help="Optional JSON cache path.")
    p_cite.add_argument("--timeout", type=float, default=8.0, help="HTTP request timeout in seconds.")
    p_cite.add_argument("--title", default="Citation Verification Audit", help="Report title.")
    p_cite.add_argument("--out", default=None, help="Output path (.html, .md, or .json).")
    p_cite.add_argument("--strict", action="store_true", help="Exit 2 when overall verdict is FAIL.")

    # 4. biorigor demo
    p_demo = sub.add_parser("demo", help="Run a built-in deterministic open-biology demo preset.")
    p_demo.add_argument(
        "preset",
        nargs="?",
        default="PBMC Single-Cell Donor Leakage Trap",
        help="Preset name (use --list to inspect available presets).",
    )
    p_demo.add_argument("--list", action="store_true", help="List available demo presets and exit.")
    p_demo.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    p_demo.add_argument("--out", default=None, help="Output path (.html, .md, or .json).")
    p_demo.add_argument("--strict", action="store_true", help="Exit 2 when overall verdict is FAIL.")

    return parser


def _run_audit_cmd(args: argparse.Namespace) -> int:
    primary = Path(args.path)
    group_cols = _parse_csv_list(args.group_cols)
    coord_cols = _parse_csv_list(args.coord_cols)
    feature_cols = _parse_csv_list(args.feature_cols)

    if primary.suffix.lower() == ".h5ad":
        report = biorigor.audit_anndata(
            primary,
            adata_test=args.test_path,
            split_col=args.split_col,
            group_cols=group_cols,
            spatial_key=args.spatial_key,
            pred_layer=args.pred_layer,
            baseline_layer=args.baseline_layer,
            true_layer=args.true_layer,
            pred_obsm=args.pred_obsm,
            baseline_obsm=args.baseline_obsm,
            strata_col=args.strata_col,
            draw_group_col=args.draw_group_col,
            metric=args.metric,
            axis=args.axis,
            title=args.title or f"AnnData Audit: {primary.name}",
            seed=args.seed,
        )
    else:
        report = biorigor.audit_table(
            primary,
            df_test=args.test_path,
            split_col=args.split_col,
            id_col=args.id_col,
            group_cols=group_cols,
            coord_cols=coord_cols,
            feature_cols=feature_cols,
            target_col=args.target_col,
            pred_col=args.pred_col,
            baseline_col=args.baseline_col,
            strata_col=args.strata_col,
            draw_group_col=args.draw_group_col,
            metric=args.metric,
            title=args.title or f"Tabular Audit: {primary.name}",
            seed=args.seed,
        )
    return _emit_report(report, args.out, strict=args.strict)


def _run_placebo_cmd(args: argparse.Namespace) -> int:
    df = load_table(args.path)
    for col in (args.true_col, args.pred_col):
        if col not in df.columns:
            raise DataLoadError(f"Column '{col}' not found in {args.path}.")

    y_true = pd.to_numeric(df[args.true_col], errors="raise").to_numpy(dtype=float)
    y_pred = pd.to_numeric(df[args.pred_col], errors="raise").to_numpy(dtype=float)
    if not (np.all(np.isfinite(y_true)) and np.all(np.isfinite(y_pred))):
        raise DataLoadError("true_col and pred_col must contain finite numeric values (no NaN/Inf).")

    y_baseline = None
    if args.baseline_col is not None:
        if args.baseline_col not in df.columns:
            raise DataLoadError(f"baseline_col '{args.baseline_col}' not found in {args.path}.")
        y_baseline = pd.to_numeric(df[args.baseline_col], errors="raise").to_numpy(dtype=float)
        if not np.all(np.isfinite(y_baseline)):
            raise DataLoadError("baseline_col must contain finite numeric values (no NaN/Inf).")

    coord_cols = _parse_csv_list(args.coord_cols)
    coords = None
    if coord_cols is not None:
        missing = [c for c in coord_cols if c not in df.columns]
        if missing:
            raise DataLoadError(f"coord_cols missing from table: {missing}.")
        coords = df[coord_cols].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)

    strata = df[args.strata_col].to_numpy() if args.strata_col and args.strata_col in df.columns else None
    if args.strata_col and strata is None:
        raise DataLoadError(f"strata_col '{args.strata_col}' not found in {args.path}.")

    draw_groups = (
        df[args.draw_group_col].to_numpy()
        if args.draw_group_col and args.draw_group_col in df.columns
        else None
    )
    if args.draw_group_col and draw_groups is None:
        raise DataLoadError(f"draw_group_col '{args.draw_group_col}' not found in {args.path}.")

    gate = biorigor.audit_placebo(
        y_true,
        y_pred,
        y_baseline,
        coords=coords,
        strata=strata,
        draw_groups=draw_groups,
        metric=args.metric,
        axis=args.axis,
        seed=args.seed,
    )
    verdict = compute_overall_verdict([], gate, [])
    report = AuditReport(
        title=args.title,
        overall_verdict=verdict,
        leakage_checks=[],
        placebo_result=gate,
        citation_results=[],
        metadata={"modality": "placebo_table", "n_rows": int(len(df)), "seed": args.seed},
    )
    return _emit_report(report, args.out, strict=args.strict)


def _run_citations_cmd(args: argparse.Namespace) -> int:
    source_arg: str | Path = Path(args.source) if Path(args.source).is_file() else args.source
    cites = biorigor.audit_citations(
        source_arg,
        cache_path=args.cache,
        timeout_s=args.timeout,
        offline=args.offline,
    )
    verdict = compute_overall_verdict([], None, cites)
    report = AuditReport(
        title=args.title,
        overall_verdict=verdict,
        leakage_checks=[],
        placebo_result=None,
        citation_results=cites,
        metadata={
            "modality": "citations",
            "n_citations": len(cites),
            "offline": bool(args.offline),
        },
    )
    return _emit_report(report, args.out, strict=args.strict)


def _run_demo_cmd(args: argparse.Namespace) -> int:
    if args.list:
        for name, info in biorigor.demos.DEMO_PRESETS.items():
            sys.stdout.write(f"- {name} ({info['expected_verdict'].value}): {info['summary']}\n")
        return 0
    report = biorigor.demos.run_demo(args.preset, seed=args.seed)
    return _emit_report(report, args.out, strict=args.strict)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `biorigor`."""
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        if args.command == "audit":
            return _run_audit_cmd(args)
        if args.command == "placebo":
            return _run_placebo_cmd(args)
        if args.command == "citations":
            return _run_citations_cmd(args)
        if args.command == "demo":
            return _run_demo_cmd(args)
    except (DataLoadError, FileNotFoundError, ValueError, ImportError) as exc:
        sys.stderr.write(f"biorigor error: {exc}\n")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
