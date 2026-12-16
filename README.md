# `biorigor`

Deterministic experimental rigor, data-leakage, matched-placebo, and citation auditor for single-cell, spatial, and tabular biology.

## Why `biorigor`?

`biorigor` runs directly on your real `.h5ad` (`AnnData`), `.csv`, `.tsv`, or `.parquet` datasets and manuscript references in seconds on CPU — catching common evaluation failures before paper submission or wet-lab follow-up:

1. **Train/test data leakage (`biorigor.leakage`):**
   - Overlapping cell/sample IDs, exact duplicate sparse/dense expression vectors, and near-duplicate vectors across splits.
   - Donor, patient, embryo, slide, FOV, or batch group overlap across splits.
   - Spatial proximity interleaving inside the same tissue slice (via `cKDTree` nearest-neighbor distance ratios).
   - Pre-split global z-score scaling (`sc.pp.scale` / `StandardScaler` fit on train+test combined) and target-proxy feature leakage.
   - Schema & matrix integrity checks (duplicate `var_names`, mismatched train/test gene order, `NaN`/`Inf`, prediction shape mismatch, all-zero rows/columns).
2. **Matched negative-control placebo gate (`biorigor.placebo`):**
   - Evaluates predictions against both your baseline and matched negative controls (`cell_row_shuffle`, `gene_col_shuffle`, `marginal_mean_baseline`, plus scale-pure `spatial_coord_shuffle` when coordinates are present).
   - Reports paired-draw deltas, 95% bootstrap confidence intervals, win rates, Wilcoxon signed-rank `p`-values, and a clear 4-way gate verdict (`PASS_GATE`, `FAIL_PLACEBO_TRAP`, `FAIL_UNDERPOWERED`, `FAIL_BELOW_BASELINE`).
3. **Primary-source citation verifier (`biorigor.citations`):**
   - Extracts DOIs and PMIDs from Markdown or plain text (preserving balanced parentheses in DOIs) and verifies existence, retraction status, and inline `(Author et al., YYYY)` consistency against Crossref and NCBI PubMed with polite rate limiting and local JSON caching.
4. **Self-contained reports (`biorigor.report`):**
   - Exports HTML (zero external CDN scripts/stylesheets, strictly HTML-escaped), pipe-escaped Markdown, and JSON.

## Installation

Core installation (tabular `.csv`/`.tsv`/`.parquet`, placebos, citations, CLI):

```bash
pip install biorigor
```

With single-cell / spatial `.h5ad` (`AnnData`) support:

```bash
pip install "biorigor[anndata]"
```

## 3-Line `scanpy` / `AnnData` Quickstart

```python
import scanpy as sc, biorigor

adata = sc.read_h5ad("experiment.h5ad")
report = biorigor.audit_anndata(adata, split_col="split", group_cols=["donor_id"], pred_layer="y_pred")
open("rigor_report.html", "w").write(report.to_html())
```

## Tabular, Placebo & Citation APIs

```python
import biorigor

# 1. Audit a CSV/TSV/Parquet dataset or DataFrame
table_report = biorigor.audit_table(
    "predictions.csv",
    split_col="split",
    id_col="cell_id",
    group_cols=["donor_id"],
    coord_cols=["x", "y"],
    target_col="y_true",
    pred_col="y_pred",
    baseline_col="y_baseline",
)

# 2. Standalone matched-placebo statistical gate
gate = biorigor.audit_placebo(y_true, y_pred, y_baseline, coords=coords, metric="pearson_r")

# 3. Verify DOIs and PMIDs in a manuscript section
citations = biorigor.audit_citations("methods.md", cache_path="~/.cache/biorigor/citations.json")
```

## CLI Usage

```bash
# Run built-in open-biology demos
biorigor demo --list
biorigor demo "PBMC Single-Cell Donor Leakage Trap" --out demo_report.html --strict

# Audit an AnnData .h5ad or tabular file
biorigor audit experiment.h5ad --split-col split --group-cols donor_id --pred-layer y_pred --out report.html --strict
biorigor audit study.csv --split-col split --group-cols donor_id --target-col y_true --pred-col y_pred --out report.md

# Run standalone matched-placebo gate or citation audit
biorigor placebo study.csv --true-col y_true --pred-col y_pred --baseline-col y_base --out placebo.json
biorigor citations methods.md --offline --out citations.json
```

With `--strict`, `biorigor` exits with code `2` when `overall_verdict == FAIL` and `0` on `PASS` or `WARN`.

## Built-In Demos

`biorigor.demos.DEMO_PRESETS` provides three deterministic synthetic presets covering common failure modes and a clean control:

- `"PBMC Single-Cell Donor Leakage Trap"` (`FAIL`: donor overlap + pre-split global scaling leak)
- `"MERFISH Spatial Interleaving + Coordinate Placebo Trap"` (`FAIL`: spatial proximity interleaving + cell-intrinsic prediction failing spatial coordinate-shuffle)
- `"Clean Held-Out Donor & Spatial Control"` (`PASS`: disjoint donors, separated spatial FOVs, and a spatially aligned predictor)

## Verified Planted-Flaw & CPU Scale Benchmark

Benchmarked on Apple M3 Ultra CPU (`arm64`, Python 3.12, zero GPU) against the 12-scenario suite (`tools/biorigor_bench/run_mac3_benchmark.py`, seed 42, backed by real public `pbmc3k_raw.h5ad` sparse counts for expression splits):

- **Planted-flaw detection:** `6/6` detected (`recall = 1.00`): donor overlap, spatial interleaving, pre-split global z-score scaling, cell/marginal placebo trap, spatial coordinate-shuffle placebo trap, and gene-panel mismatch + retracted/fake DOI.
- **Clean negative controls:** `6/6` passed (`0/6` false alarms, `false_alarm_rate = 0.00`): disjoint-donor PBMC3k counts, separated spatial FOVs, train-only z-score scaling, cell-aligned predictor clearing all placebos, sparse `.h5ad` disk roundtrip, and verified Crossref/PubMed citations.

| Sparse AnnData Scale (`64` genes, `~15%` non-zero) | Verdict | Wall-Clock CPU Time | Throughput | Peak RSS |
| --- | --- | ---: | ---: | ---: |
| `10,000` cells | `PASS` | `0.35 s` | `28,205 cells/s` | `308.6 MiB` |
| `50,000` cells | `PASS` | `1.38 s` | `36,111 cells/s` | `430.7 MiB` |
| `250,000` cells | `PASS` | `3.80 s` | `65,818 cells/s` | `1,064.0 MiB` (`1.04 GiB`) |

## Explicit Scientific Limits

- **Pre-split scaling heuristic:** The pre-split global z-score detector inspects column means and standard deviations only when negative values are present in the matrix. Non-negative raw or `log1p` count matrices are not flagged by this check, and scaling applied before splitting on perfectly balanced random subsets with near-zero split mean shift cannot be distinguished from train-only scaling from matrix moments alone.
- **Spatial proximity check:** `check_spatial_proximity_leakage` relies on Euclidean nearest-neighbor distances in the supplied coordinate columns (`obsm["spatial"]` or `coord_cols`). It assumes coordinates share consistent physical units across train and test.
- **Citation verification:** Live verification requires network access to `api.crossref.org` and `eutils.ncbi.nlm.nih.gov` for uncached identifiers. In `--offline` mode or when upstream APIs return transient errors (`HTTP 429`/`503`, timeouts), citations are marked `UNVERIFIED` (`WARN`) rather than falsely flagged as `NOT_FOUND`.
- **Default file/row bounds:** `load_table` and `load_anndata` enforce default safety caps (`max_bytes=50_000_000` and `max_rows`/`max_cells=100_000`) to protect interactive sessions; pass higher limits explicitly or load your `AnnData`/DataFrame in Python before calling `audit_anndata`/`audit_table` for larger cohorts.
- **Audit scope:** `biorigor` audits split integrity, negative-control calibration, and identifier provenance. Passing `biorigor` does not guarantee biological causality or substitute for domain experimental controls.
