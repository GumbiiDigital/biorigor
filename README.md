# `biorigor` — Open-Science Experimental Rigor Suite

[![PyPI](https://img.shields.io/pypi/v/biorigor.svg)](https://pypi.org/project/biorigor/)
[![CI](https://github.com/GumbiiDigital/biorigor/actions/workflows/ci.yml/badge.svg)](https://github.com/GumbiiDigital/biorigor/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Hugging Face Space](https://img.shields.io/badge/%F0%9F%A4%97%20Space-Open--Science%20Rigor%20Referee-yellow)](https://huggingface.co/spaces/GumbiiDigital/open-science-rigor-referee)
[![Hugging Face Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-4%2C834--Row%20Corpus-orange)](https://huggingface.co/datasets/GumbiiDigital/virtual-embryo-ai-scientist-corpus)
[![Hugging Face Collection](https://img.shields.io/badge/%F0%9F%A4%97%20Collection-6--Item%20Suite-green)](https://huggingface.co/collections/GumbiiDigital/open-science-experimental-rigor-referee-suite-6b216ec57c8233c10db6686e)

**Catch data leakage, matched-placebo traps, and bad or retracted DOIs in single-cell, spatial, and tabular biology ML before you spend compute or wet-lab follow-up.**

This repository is the flagship hub for the **Open-Science Experimental Rigor Suite**, pairing:
1. **`biorigor` (Python library, CLI & CPU browser app):** Deterministic, sparse-safe checks directly on your real `.h5ad` (`AnnData`), `.csv`, `.tsv`, or `.parquet` splits and manuscript citations — zero LLM guesswork, zero GPU required.
2. **The `4,834`-Row AI-Scientist Rigor Corpus & `4` LoRA Referee Models:** Multi-agent scientific reasoning traces (keeping failures, placebo rejections, and red-team audits alongside breakthroughs) plus fine-tuned `Qwen4-35B-A3B` and `Inkling-2-Mini` peer-review models.

---

## Pick Your Entry Point

| Goal | Where to Start | Requires GPU? |
| --- | --- | --- |
| **Try in your browser (no install, no login)** | [Open-Science Rigor Referee Space](https://huggingface.co/spaces/GumbiiDigital/open-science-rigor-referee) — **Tab 1** audits `.h5ad`/`.csv`/DOIs on CPU (3 one-click demos), **Tab 2** browses `299` Base-vs-Tuned audits, **Tab 3** runs live `ZeroGPU` LLM review | No (Tabs 1–2 CPU; Tab 3 ZeroGPU) |
| **Audit your own `.h5ad` / `.csv` / DOIs locally or in CI** | `pip install biorigor` (or `pip install "biorigor[anndata]"`) — see [Quickstart](#3-line-scanpy--anndata-quickstart) & [`examples/quickstart_anndata.py`](examples/quickstart_anndata.py) | No (CPU-only) |
| **Explore or train on the `4,834`-row open corpus** | [Virtual Embryo AI-Scientist Corpus](https://huggingface.co/datasets/GumbiiDigital/virtual-embryo-ai-scientist-corpus) — see [Corpus & Recipes](#part-2--open-science-ai-scientist-corpus-4834-rows) & [`examples/`](examples/) | Depends on recipe (Apple Silicon MLX or GPU) |
| **Run the 4 fine-tuned LoRA rigor referees** | [6-Item Hugging Face Collection](https://huggingface.co/collections/GumbiiDigital/open-science-experimental-rigor-referee-suite-6b216ec57c8233c10db6686e) — includes 1-click Google Colab (free T4 for `Inkling-2-Mini`, A100 for `Qwen4-35B-A3B`) | Colab T4 / A100 or local |

---

## Part 1 — `biorigor`: Deterministic Auditor for Real Matrices & DOIs

`biorigor` runs directly on your real `.h5ad` (`AnnData`), `.csv`, `.tsv`, or `.parquet` datasets and manuscript references in seconds on CPU:

1. **Train/test data leakage (`biorigor.leakage`):**
   - Overlapping cell/sample IDs, exact duplicate sparse/dense expression vectors, and near-duplicate vectors across splits.
   - Donor, patient, embryo, slide, FOV, or batch group overlap across splits.
   - Spatial proximity interleaving inside the same tissue slice (via `cKDTree` nearest-neighbor distance ratios).
   - Pre-split global z-score scaling (`sc.pp.scale` / `StandardScaler` fit on train+test combined) and target-proxy feature leakage.
   - Schema & matrix integrity checks (duplicate `var_names`, mismatched train/test gene order, `NaN`/`Inf`, prediction shape mismatch, all-zero rows/columns).
2. **Matched negative-control placebo gate (`biorigor.placebo`):**
   - Evaluates predictions across 8 vectorized bio metrics (`pearson_r`, `spearman_r`, `r2`, `mse`, `mae`, `cosine_sim`, `mmd_rbf`, `de_direction_acc`) against both your baseline and matched negative controls (`cell_row_shuffle`, `gene_col_shuffle`, `marginal_mean_baseline`, plus scale-pure `spatial_coord_shuffle` when coordinates are present).
   - Reports paired-draw deltas, 95% bootstrap confidence intervals, win rates, Wilcoxon signed-rank `p`-values, and a clear 4-way gate verdict (`PASS_GATE`, `FAIL_PLACEBO_TRAP`, `FAIL_UNDERPOWERED`, `FAIL_BELOW_BASELINE`).
3. **Primary-source citation verifier (`biorigor.citations`):**
   - Extracts DOIs and PMIDs from Markdown or plain text (preserving balanced parentheses in DOIs) and verifies existence, retraction status, and inline `(Author et al., YYYY)` consistency against Crossref and NCBI PubMed with polite rate limiting and local JSON caching.
4. **Self-contained reports (`biorigor.report`):**
   - Exports HTML (zero external CDN scripts/stylesheets, strictly HTML-escaped), pipe-escaped Markdown, and JSON.

### Installation

Core installation (`.csv`/`.tsv`, placebos, citations, CLI):

```bash
pip install biorigor
```

With `.parquet` support:

```bash
pip install biorigor pyarrow
```

With single-cell / spatial `.h5ad` (`AnnData`) support:

```bash
pip install "biorigor[anndata]"
```

### 3-Line `AnnData` Quickstart

```python
import anndata as ad, biorigor

adata = ad.read_h5ad("experiment.h5ad")
report = biorigor.audit_anndata(adata, split_col="split", group_cols=["donor_id"], pred_layer="y_pred")
open("rigor_report.html", "w").write(report.to_html())
```

### Tabular, Placebo & Citation APIs

```python
from pathlib import Path
import pandas as pd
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

# 2. Standalone matched-placebo statistical gate (held-out test arrays)
test_df = pd.read_csv("predictions.csv").query("split == 'test'")
y_true = test_df["y_true"].to_numpy()          # shape (n_cells,) or (n_cells, n_genes)
y_pred = test_df["y_pred"].to_numpy()
y_baseline = test_df["y_baseline"].to_numpy()
coords = test_df[["x", "y"]].to_numpy()        # shape (n_cells, 2)
gate = biorigor.audit_placebo(y_true, y_pred, y_baseline, coords=coords, metric="pearson_r")

# 3. Verify DOIs and PMIDs in a manuscript section
citations = biorigor.audit_citations(
    Path("methods.md"),
    cache_path=Path.home() / ".cache/biorigor/citations.json",
)
```

### CLI Usage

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

### Built-In Demos

`biorigor.demos.DEMO_PRESETS` provides three deterministic synthetic presets covering common failure modes and a clean control:

- `"PBMC Single-Cell Donor Leakage Trap"` (`FAIL`: donor overlap + pre-split global scaling leak)
- `"MERFISH Spatial Interleaving + Coordinate Placebo Trap"` (`FAIL`: spatial proximity interleaving + cell-intrinsic prediction failing spatial coordinate-shuffle)
- `"Clean Held-Out Donor & Spatial Control"` (`PASS`: disjoint donors, separated spatial FOVs, and a spatially aligned predictor)

### Verified Planted-Flaw & CPU Scale Benchmark

Benchmarked on Apple M3 Ultra CPU (`arm64`, Python 3.12, zero GPU) against the 12-scenario suite (seed 42, backed by real public `pbmc3k_raw.h5ad` sparse counts for expression splits; full JSON in [`benchmarks/mac3_benchmark_summary.json`](benchmarks/mac3_benchmark_summary.json)):

- **Planted-flaw detection:** `6/6` detected (`recall = 1.00`): donor overlap, spatial interleaving, pre-split global z-score scaling, cell/marginal placebo trap, spatial coordinate-shuffle placebo trap, and gene-panel mismatch + retracted/fake DOI.
- **Clean negative controls:** `6/6` passed (`0/6` false alarms, `false_alarm_rate = 0.00`): disjoint-donor PBMC3k counts, separated spatial FOVs, train-only z-score scaling, cell-aligned predictor clearing all placebos, sparse `.h5ad` disk roundtrip, and citation cases using deterministic mocked Crossref/PubMed responses.

| Synthetic In-Memory Sparse AnnData (`64` genes, `~15%` non-zero CSR; excludes file I/O) | Verdict | Wall-Clock CPU Time | Throughput | Peak RSS |
| --- | --- | ---: | ---: | ---: |
| `10,000` cells | `PASS` | `0.35 s` | `28,205 cells/s` | `308.6 MiB` |
| `50,000` cells | `PASS` | `1.38 s` | `36,111 cells/s` | `430.7 MiB` |
| `250,000` cells | `PASS` | `3.80 s` | `65,818 cells/s` | `1,064.0 MiB` (`1.04 GiB`) |

---

## Part 2 — Open-Science AI-Scientist Corpus (`4,834` Rows)

Dataset: [`GumbiiDigital/virtual-embryo-ai-scientist-corpus`](https://huggingface.co/datasets/GumbiiDigital/virtual-embryo-ai-scientist-corpus) (`CC-BY-4.0` text & metadata / `Apache-2.0` code snippets).

### How We Got the Data

We recorded our multi-agent AI scientist working a real developmental-biology modeling challenge (Virtual Embryo Challenge, Qiu Lab, Stanford University). Unlike most agent traces that only publish successes, this corpus deliberately keeps the failures a valid scientific process produces: pre-registered hypotheses that lost to gene- or coordinate-shuffled placebos, overfit catches, mis-keyed citations, red-team audit overturns, and schema/validator mismatches — alongside verified breakthroughs.

- **Strict score-domain separation:** Every local number is labeled `local_surrogate_not_on_board`; only `6` rows carry `score_domain == "live_challenge_server"`.
- **Leak-free splits & scrubbing:** Root-grouped 82/18 train/test separation (`0` train/test or benchmark leakage), scrubbed of workstation paths, PII, private IPs, and tokens, and verified by an automated 14-check gate ([`validation_report.json`](https://huggingface.co/datasets/GumbiiDigital/virtual-embryo-ai-scientist-corpus/blob/72e161cbb60a9514d4572759ecf38a9a9ec726e1/validation_report.json)).
- **Zero restricted experimental matrices:** Contains **zero** `.h5ad` files, raw gene count matrices, or single-cell spatial coordinates — only derived text, code snippets, and audit records.

### Corpus Configurations

| Configuration | Train | Test | Total | Contents |
| --- | ---: | ---: | ---: | --- |
| `literature_qa` | `328` | `61` | `389` | Grounded biology Q&A with resolved DOIs/PMIDs & verification status |
| `hypothesis_placebo_experiments` | `1,393` | `341` | `1,734` | Hypotheses, local surrogate scores, matched placebos & gate verdicts |
| `agent_scientist_trajectories` | `271` | `68` | `339` | Multi-agent red-team audit & resolution episodes |
| `sft_dpo_pairs` | `1,430` | `356` | `1,786` | `782` DPO preference pairs + `1,004` SFT rows |
| `rigor_benchmark` | `0` | `287` | `287` | Held-out evaluation suite (incl. `16` OOD non-embryo transfer cases) |
| `base_vs_tuned_showcase` | `0` | `299` | `299` | Side-by-side Stock Base vs. Fine-Tuned outputs (incl. `12` external open-biology cases) |
| **Total** | **`3,422`** | **`1,412`** | **`4,834`** | Parquet splits on Hugging Face |

```python
from datasets import load_dataset

pairs_train = load_dataset("GumbiiDigital/virtual-embryo-ai-scientist-corpus", "sft_dpo_pairs", split="train")
bench_test = load_dataset("GumbiiDigital/virtual-embryo-ai-scientist-corpus", "rigor_benchmark", split="test")
```

See [`examples/load_corpus.py`](examples/load_corpus.py), [`examples/train_dpo_trl.py`](examples/train_dpo_trl.py), and [`examples/train_lora_mlx.md`](examples/train_lora_mlx.md) for runnable loading and fine-tuning recipes.

---

## Part 3 — Fine-Tuned Experimental Rigor Referee Models

Four PEFT LoRA adapters trained on `sft_dpo_pairs` and evaluated against untouched stock base models (`max_new_tokens=768`, full side-by-side explorer in Tab 2 of the [Space](https://huggingface.co/spaces/GumbiiDigital/open-science-rigor-referee)):

| Model & Role | Eval Scope | Composite (Base -> Tuned) | Parse Rate | Placebo Rejection | Audit Flaw Recall | OOD Transfer | Citation Precision | 1-Click Colab |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| [`Qwen4-35B-A3B` (`rigor_critic`)](https://huggingface.co/GumbiiDigital/qwen4-35b-a3b-open-science-rigor-critic) | 225 non-citation rows | `89.40%` -> **`89.99%`** | **`100.00%`** | **`98.90%`** | **`66.85%`** | **`93.75%`** | — | [Colab](https://huggingface.co/GumbiiDigital/qwen4-35b-a3b-open-science-rigor-critic/colab) |
| [`Qwen4-35B-A3B` (`spatial_bio_scientist`)](https://huggingface.co/GumbiiDigital/qwen4-35b-a3b-spatial-bio-scientist) | 287 benchmark rows | `88.99%` -> `87.12%` | `97.56%` | `92.39%` | **`65.76%`** | **`93.75%`** | **`98.39%`** | [Colab](https://huggingface.co/GumbiiDigital/qwen4-35b-a3b-spatial-bio-scientist/colab) |
| [`Inkling-2-Mini` (`rigor_critic`)](https://huggingface.co/GumbiiDigital/inkling-2-mini-open-science-rigor-critic) | 225 non-citation rows | `87.40%` -> **`87.89%`** | **`100.00%`** | **`100.00%`** | **`56.35%`** | **`93.75%`** | — | [Colab](https://huggingface.co/GumbiiDigital/inkling-2-mini-open-science-rigor-critic/colab) |
| [`Inkling-2-Mini` (`spatial_bio_scientist`)](https://huggingface.co/GumbiiDigital/inkling-2-mini-spatial-bio-scientist) | 287 benchmark rows | `87.48%` -> **`87.89%`** | **`100.00%`** | **`100.00%`** | **`56.52%`** | **`93.75%`** | **`100.00%`** | [Colab](https://huggingface.co/GumbiiDigital/inkling-2-mini-spatial-bio-scientist/colab) |

- **External open-biology benchmark (`12` `MIT`/`CC-BY-4.0` scenarios):** Both fine-tuned families achieve **`12/12`** verdict accuracy across `Shaow/mousebrain_merfish_zhuang`, `cgeorgiaw/merfish`, `longevity-db/gene-expression-single-cell-mouse`, and `SiatBioInf/SingleCell-Unseen-Benchmark`.
- **Recommended pairing:** Use `biorigor` for exact matrix leakage, placebo math, and live DOI checks; use `rigor_critic` for written experimental gate audits.

---

## Repository Layout

```text
biorigor/
├── src/biorigor/          # Core CPU-only Python library & CLI (Apache-2.0)
├── tests/                 # Unit & end-to-end planted-flaw test suite
├── benchmarks/            # Apple M3 Ultra PBMC3k & 250k sparse-cell benchmark summary
├── examples/              # Quickstart scripts, corpus loader & TRL/MLX fine-tuning recipes
├── pyproject.toml         # Package metadata & optional [anndata] / [viz] / [dev] extras
└── LICENSE                # Apache-2.0
```

---

## Explicit Scientific Limits

- **`biorigor` pre-split scaling heuristic:** Inspects column means and standard deviations only when negative values are present in the matrix. Non-negative raw or `log1p` count matrices are not flagged by this check, and scaling applied before splitting on perfectly balanced random subsets with near-zero split mean shift cannot be distinguished from train-only scaling from matrix moments alone.
- **`biorigor` spatial proximity check:** `check_spatial_proximity_leakage` relies on Euclidean nearest-neighbor distances in the supplied coordinate columns (`obsm["spatial"]` or `coord_cols`) and assumes consistent physical units across train and test.
- **`biorigor` citation verification:** Live verification requires network access to `api.crossref.org` and `eutils.ncbi.nlm.nih.gov` for uncached identifiers. In `--offline` mode or when upstream APIs return transient errors (`HTTP 429`/`503`, timeouts), citations are marked `UNVERIFIED` (`WARN`) rather than falsely flagged as `NOT_FOUND`.
- **Default file/row bounds:** `load_table` and `load_anndata` enforce default safety caps (`max_bytes=50_000_000` and `max_rows`/`max_cells=100_000`) for interactive sessions; pass higher limits explicitly or load your `AnnData`/DataFrame in Python before calling `audit_anndata`/`audit_table` for larger cohorts.
- **LLM Referee models:** Audit text summaries only — they do **not** read raw `.h5ad`, FASTQ, or image count matrices, do **not** query live PubMed inside the prompt, do **not** compute exact `p`-values from raw arrays, and do **not** provide clinical or medical advice.
- **Audit scope:** `PASS` means the checks that ran found no flagged issue. It does not establish that omitted checks passed (for example, citations in an `AnnData`-only audit or placebos when predictions are not supplied), guarantee absence of leakage, or substitute for domain experimental controls.

---

## Attribution & Data Governance

- **Challenge organizers:** The task design (`T1` temporal extrapolation, `T2:heart` and `T2:embryo` spatial interpolation and extrapolation, `T3` perturbation prediction) and live evaluation server belong to the **Virtual Embryo Challenge, Qiu Lab, Stanford University**. This repository, the Hugging Face Space, the corpus, and the LoRA adapters are an independent open-science release — not an official release of the challenge.
- **Reference experimental data credit:** The reference measurements behind the challenge come from an unpublished 3D MERFISH mouse embryo dataset generated by **Dr. Qingquan Zhang and Dr. Neil Chi (UCSD)**. Zero `.h5ad` files, raw gene count matrices, or single-cell spatial coordinates from that dataset are included anywhere in this repository, the Space, or the corpus.

---

## Citation

```bibtex
@misc{gumbiidigital2026biorigor,
  title        = {biorigor and the Open-Science Experimental Rigor Suite},
  author       = {GumbiiDigital},
  year         = {2026},
  howpublished = {\url{https://github.com/GumbiiDigital/biorigor}},
  note         = {Python package (v0.1.0), Hugging Face Space (open-science-rigor-referee), and 4,834-row corpus (virtual-embryo-ai-scientist-corpus)}
}
```
