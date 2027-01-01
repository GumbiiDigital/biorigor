"""Quickstart: run a built-in biorigor demo or audit a real .h5ad AnnData file.

    pip install "biorigor[anndata]"
    python examples/quickstart_anndata.py
    python examples/quickstart_anndata.py --h5ad experiment.h5ad --split-col split --group-cols donor_id
"""

from __future__ import annotations

import argparse
from pathlib import Path

import biorigor
from biorigor.demos import run_demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Run biorigor on a demo preset or .h5ad file.")
    parser.add_argument("--h5ad", type=Path, default=None, help="Path to an AnnData .h5ad file.")
    parser.add_argument("--split-col", default="split", help="Column in adata.obs marking train/test.")
    parser.add_argument("--group-cols", nargs="*", default=["donor_id"], help="Group columns to check for overlap.")
    parser.add_argument("--pred-layer", default=None, help="Optional layer name in adata.layers with predictions.")
    parser.add_argument("--out-dir", type=Path, default=Path("biorigor_out"), help="Directory for HTML/JSON reports.")
    args = parser.parse_args()

    if args.h5ad is None:
        report = run_demo("PBMC Single-Cell Donor Leakage Trap")
    else:
        import anndata as ad

        adata = ad.read_h5ad(args.h5ad)
        report = biorigor.audit_anndata(
            adata,
            split_col=args.split_col,
            group_cols=args.group_cols,
            pred_layer=args.pred_layer,
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    html_path = args.out_dir / "rigor_report.html"
    json_path = args.out_dir / "rigor_report.json"
    html_path.write_text(report.to_html(), encoding="utf-8")
    json_path.write_text(report.to_json(), encoding="utf-8")
    print(f"Overall verdict: {report.overall_verdict}")
    print(f"Wrote {html_path} and {json_path}")


if __name__ == "__main__":
    main()
