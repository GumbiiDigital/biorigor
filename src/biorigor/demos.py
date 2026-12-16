"""Deterministic built-in open-biology demo presets for CLI and Hugging Face Space."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

import biorigor
from biorigor.types import AuditReport, Severity

DEMO_CITATION_TEXT = (
    "We normalized single-cell profiles following Satija et al. (2015) "
    "(doi:10.1038/nbt.3192) and marker trajectories (PMID: 21536895). "
    "We also tested a mismatched citation Smith et al. (1999) "
    "(doi:10.1038/nmeth.3252) and a non-existent placeholder "
    "Doe et al. (2025) (doi:10.9999/biorigor.nonexistent.2025.001)."
)

DEMO_PRESETS: dict[str, dict[str, Any]] = {
    "PBMC Single-Cell Donor Leakage Trap": {
        "modality": "scRNA-seq (tabular export)",
        "expected_verdict": Severity.FAIL,
        "summary": (
            "Synthetic PBMC-like cohort with donor overlap across splits and pre-split "
            "global z-score scaling computed across train+test combined."
        ),
    },
    "MERFISH Spatial Interleaving + Coordinate Placebo Trap": {
        "modality": "Spatial transcriptomics",
        "expected_verdict": Severity.FAIL,
        "summary": (
            "Randomly interleaved spatial split inside one tissue slice paired with a "
            "spatially scrambled prediction that passes distribution metrics yet fails spatial coordinate-shuffle."
        ),
    },
    "Clean Held-Out Donor & Spatial Control": {
        "modality": "Held-out donor + spatial FOV",
        "expected_verdict": Severity.PASS,
        "summary": (
            "Disjoint donors, separated spatial FOVs, clean non-leaked features, and a "
            "spatially aligned predictor passing baseline and all matched placebos."
        ),
    },
}


def _build_pbmc_donor_leak_df(seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_per_donor = 40
    n_donors = 6
    n_genes = 30
    n_cells = n_per_donor * n_donors

    donor_ids: list[str] = []
    splits: list[str] = []
    X = np.empty((n_cells, n_genes), dtype=np.float64)

    for d in range(n_donors):
        start = d * n_per_donor
        end = start + n_per_donor
        donor_ids.extend([f"pbmc_donor_{d}"] * n_per_donor)
        # Imbalanced split across donors while keeping all donors present in both train and test
        n_tr = 32 if d < 3 else 8
        donor_splits = ["train"] * n_tr + ["test"] * (n_per_donor - n_tr)
        rng.shuffle(donor_splits)
        splits.extend(donor_splits)

        shift = 1.6 if d < 3 else -1.6
        X[start:end] = rng.normal(loc=shift, scale=1.0, size=(n_per_donor, n_genes))

    # Planted pre-split global scaling across train U test
    col_mean = X.mean(axis=0, keepdims=True)
    col_std = X.std(axis=0, keepdims=True)
    X_scaled = (X - col_mean) / np.where(col_std > 1e-12, col_std, 1.0)

    data: dict[str, Any] = {
        "cell_id": [f"pbmc_cell_{i:04d}" for i in range(n_cells)],
        "donor_id": donor_ids,
        "split": splits,
    }
    for g in range(n_genes):
        data[f"gene_{g:02d}"] = X_scaled[:, g]
    return pd.DataFrame(data)


def _build_merfish_trap_df(seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_cells = 300
    n_genes = 12

    x = rng.uniform(0.0, 100.0, size=n_cells)
    y = rng.uniform(0.0, 100.0, size=n_cells)
    # Random interleaved split inside the same tissue region -> spatial proximity FAIL
    perm = rng.permutation(n_cells)
    splits = np.array(["train"] * n_cells, dtype=object)
    splits[perm[: n_cells // 2]] = "test"

    spatial_field = 1.4 * np.sin(x / 10.0) * np.cos(y / 10.0)
    y_true = 2.0 + spatial_field + rng.normal(0.0, 0.15, size=n_cells)
    # Spatially scrambled prediction matching marginal distribution (passes vs baseline=0
    # on distribution metric, yet fails spatial_coord_shuffle -> FAIL_PLACEBO_TRAP)
    scramble_idx = rng.permutation(n_cells)
    y_pred = y_true[scramble_idx]
    y_baseline = np.zeros(n_cells, dtype=np.float64)

    data: dict[str, Any] = {
        "cell_id": [f"merfish_cell_{i:04d}" for i in range(n_cells)],
        "split": splits.tolist(),
        "x": x,
        "y": y,
        "target_expr": y_true,
        "pred_expr": y_pred,
        "baseline_expr": y_baseline,
    }
    for g in range(n_genes):
        data[f"panel_gene_{g:02d}"] = np.log1p(
            np.exp(0.3 * rng.normal(size=n_cells) + 0.5)
        )
    return pd.DataFrame(data)


def _build_clean_control_df(seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_train = 150
    n_test = 150
    n_total = n_train + n_test
    n_genes = 16

    x_tr = rng.uniform(0.0, 30.0, size=n_train)
    y_tr = rng.uniform(0.0, 30.0, size=n_train)
    x_te = rng.uniform(70.0, 100.0, size=n_test)
    y_te = rng.uniform(70.0, 100.0, size=n_test)

    x = np.concatenate([x_tr, x_te])
    y = np.concatenate([y_tr, y_te])

    donors = [f"donor_{i % 3}" for i in range(n_train)] + [
        f"donor_{3 + (i % 3)}" for i in range(n_test)
    ]
    splits = ["train"] * n_train + ["test"] * n_test

    spatial_signal = 1.5 * np.sin(x / 12.0) * np.cos(y / 12.0)
    y_true = spatial_signal + rng.normal(0.0, 0.35, size=n_total)
    y_pred = 0.92 * y_true + rng.normal(0.0, 0.12, size=n_total)
    y_baseline = rng.normal(0.0, 0.2, size=n_total)

    data: dict[str, Any] = {
        "cell_id": [f"clean_cell_{i:04d}" for i in range(n_total)],
        "donor_id": donors,
        "split": splits,
        "x": x,
        "y": y,
        "target_expr": y_true,
        "pred_expr": y_pred,
        "baseline_expr": y_baseline,
    }
    for g in range(n_genes):
        data[f"panel_gene_{g:02d}"] = np.log1p(rng.poisson(lam=3.0, size=n_total))
    return pd.DataFrame(data)


def run_demo(preset_name: str, *, seed: int = 42) -> AuditReport:
    """Run one of the built-in open-biology demo presets and return an `AuditReport`."""
    if preset_name not in DEMO_PRESETS:
        raise ValueError(
            f"Unknown demo preset {preset_name!r}. Available presets: {list(DEMO_PRESETS)}."
        )

    if preset_name == "PBMC Single-Cell Donor Leakage Trap":
        df = _build_pbmc_donor_leak_df(seed)
        return biorigor.audit_table(
            df,
            split_col="split",
            id_col="cell_id",
            group_cols=["donor_id"],
            title=preset_name,
            seed=seed,
        )

    if preset_name == "MERFISH Spatial Interleaving + Coordinate Placebo Trap":
        df = _build_merfish_trap_df(seed)
        return biorigor.audit_table(
            df,
            split_col="split",
            id_col="cell_id",
            coord_cols=["x", "y"],
            target_col="target_expr",
            pred_col="pred_expr",
            baseline_col="baseline_expr",
            metric="mmd_rbf",
            title=preset_name,
            seed=seed,
        )

    df = _build_clean_control_df(seed)
    return biorigor.audit_table(
        df,
        split_col="split",
        id_col="cell_id",
        group_cols=["donor_id"],
        coord_cols=["x", "y"],
        target_col="target_expr",
        pred_col="pred_expr",
        baseline_col="baseline_expr",
        title=preset_name,
        seed=seed,
    )
