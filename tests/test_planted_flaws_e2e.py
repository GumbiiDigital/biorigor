from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import biorigor
from biorigor import demos
from biorigor.types import GateVerdict, Severity


def test_all_demo_presets_end_to_end() -> None:
    expected_presets = {
        "PBMC Single-Cell Donor Leakage Trap",
        "MERFISH Spatial Interleaving + Coordinate Placebo Trap",
        "Clean Held-Out Donor & Spatial Control",
    }
    assert set(demos.DEMO_PRESETS.keys()) == expected_presets

    # 1. PBMC Single-Cell Donor Leakage Trap -> FAIL (donor overlap + pre-split scaling)
    rep1 = demos.run_demo("PBMC Single-Cell Donor Leakage Trap", seed=42)
    assert rep1.overall_verdict == Severity.FAIL
    checks1 = {c.id: c for c in rep1.leakage_checks}
    assert checks1["group_overlap_leakage"].severity == Severity.FAIL
    assert checks1["preprocessing_and_target_leakage"].severity == Severity.FAIL
    assert "PRESPLIT_SCALING_LEAKAGE" in checks1["preprocessing_and_target_leakage"].metrics["flags"]

    # 2. MERFISH Spatial Interleaving + Coordinate Placebo Trap -> FAIL
    rep2 = demos.run_demo("MERFISH Spatial Interleaving + Coordinate Placebo Trap", seed=42)
    assert rep2.overall_verdict == Severity.FAIL
    checks2 = {c.id: c for c in rep2.leakage_checks}
    assert checks2["spatial_proximity_leakage"].severity == Severity.FAIL
    assert rep2.placebo_result is not None
    assert rep2.placebo_result.verdict == GateVerdict.FAIL_PLACEBO_TRAP
    assert rep2.placebo_result.spatial_alignment_check is not None
    assert rep2.placebo_result.spatial_alignment_check.passed is False

    # 3. Clean Held-Out Donor & Spatial Control -> PASS
    rep3 = demos.run_demo("Clean Held-Out Donor & Spatial Control", seed=42)
    assert rep3.overall_verdict == Severity.PASS
    assert all(c.severity == Severity.PASS for c in rep3.leakage_checks)
    assert rep3.placebo_result is not None
    assert rep3.placebo_result.verdict == GateVerdict.PASS_GATE
    assert rep3.placebo_result.spatial_alignment_check is not None
    assert rep3.placebo_result.spatial_alignment_check.passed is True

    with pytest.raises(ValueError, match="Unknown demo preset"):
        demos.run_demo("Nonexistent Preset")


def test_audit_anndata_h5ad_roundtrip_single_and_split_files(tmp_path: Path) -> None:
    anndata = pytest.importorskip("anndata")

    rng = np.random.default_rng(123)
    n_train, n_test, n_genes = 80, 80, 16
    n_total = n_train + n_test

    coords_tr = rng.uniform(0.0, 20.0, size=(n_train, 2))
    coords_te = rng.uniform(70.0, 90.0, size=(n_test, 2))
    coords = np.vstack([coords_tr, coords_te])

    X_base = rng.poisson(lam=3.0, size=(n_total, n_genes)).astype(np.float32)
    # Zero out ~30% entries so CSR remains genuinely sparse
    mask = rng.random((n_total, n_genes)) < 0.30
    X_base[mask] = 0.0
    # Ensure no all-zero row/col
    X_base[:, 0] += 1.0
    X_base[0, :] += 1.0

    X_sparse = sp.csr_matrix(X_base)
    y_pred = X_base + rng.normal(0.0, 0.25, size=(n_total, n_genes)).astype(np.float32)
    y_baseline = np.tile(X_base[:n_train].mean(axis=0, keepdims=True), (n_total, 1)).astype(
        np.float32
    )

    obs = pd.DataFrame(
        {
            "split": ["train"] * n_train + ["test"] * n_test,
            "donor_id": [f"donor_{i % 3}" for i in range(n_train)]
            + [f"donor_{3 + (i % 3)}" for i in range(n_test)],
        },
        index=[f"cell_{i}" for i in range(n_total)],
    )
    var = pd.DataFrame(index=[f"Gene_{g}" for g in range(n_genes)])

    adata = anndata.AnnData(
        X=X_sparse,
        obs=obs,
        var=var,
        obsm={"spatial": coords},
        layers={"pred": y_pred, "baseline": y_baseline},
    )

    combined_path = tmp_path / "combined.h5ad"
    adata.write_h5ad(combined_path)

    # 1. Single combined .h5ad with split_col + pred_layer + sparse NoToArray guard
    loaded_combined = biorigor.load_anndata(combined_path)

    class NoToArrayCSR(sp.csr_matrix):
        def toarray(self, *args, **kwargs):
            raise AssertionError(".toarray() must never be called on sparse adata.X")

    loaded_combined.X = NoToArrayCSR(loaded_combined.X)
    report_single = biorigor.audit_anndata(
        loaded_combined,
        split_col="split",
        group_cols=["donor_id"],
        spatial_key="spatial",
        pred_layer="pred",
        baseline_layer="baseline",
        metric="pearson_r",
        seed=42,
    )
    assert report_single.overall_verdict == Severity.PASS
    assert report_single.placebo_result is not None
    assert report_single.placebo_result.verdict == GateVerdict.PASS_GATE
    assert all(c.severity == Severity.PASS for c in report_single.leakage_checks)

    # 2. Separate train.h5ad and test.h5ad files
    tr_path = tmp_path / "train.h5ad"
    te_path = tmp_path / "test.h5ad"
    adata[:n_train].copy().write_h5ad(tr_path)
    adata[n_train:].copy().write_h5ad(te_path)

    report_split = biorigor.audit_anndata(
        tr_path,
        adata_test=te_path,
        group_cols=["donor_id"],
        spatial_key="spatial",
        pred_layer="pred",
        baseline_layer="baseline",
        metric="pearson_r",
        seed=42,
    )
    assert report_split.overall_verdict == Severity.PASS
    assert report_split.placebo_result is not None
    assert report_split.placebo_result.verdict == GateVerdict.PASS_GATE

    # 3. CLI audit directly on combined .h5ad
    from biorigor import cli

    h5ad_json = tmp_path / "h5ad_report.json"
    rc_h5 = cli.main(
        [
            "audit",
            str(combined_path),
            "--split-col",
            "split",
            "--group-cols",
            "donor_id",
            "--pred-layer",
            "pred",
            "--baseline-layer",
            "baseline",
            "--strict",
            "--out",
            str(h5ad_json),
        ]
    )
    assert rc_h5 == 0
    assert h5ad_json.is_file()

    # 4. Shape-mismatched prediction obsm triggers clean schema FAIL without crashing placebo gate
    adata_bad = adata.copy()
    adata_bad.obsm["bad_pred"] = np.zeros((n_total, 4), dtype=np.float32)
    report_bad = biorigor.audit_anndata(
        adata_bad,
        split_col="split",
        group_cols=["donor_id"],
        pred_obsm="bad_pred",
    )
    assert report_bad.overall_verdict == Severity.FAIL
    assert report_bad.placebo_result is None
    assert "placebo_skipped_reason" in report_bad.metadata
    bad_checks = {c.id: c for c in report_bad.leakage_checks}
    assert bad_checks["placebo_input_integrity"].severity == Severity.FAIL


def test_placebo_input_integrity_nan_baseline_triggers_fail() -> None:
    anndata = pytest.importorskip("anndata")

    rng = np.random.default_rng(77)
    n_train, n_test, n_genes = 40, 40, 12
    n_total = n_train + n_test

    # 1. Clean tabular dataset EXCEPT NaN in baseline_col -> must FAIL, never silent PASS
    table_data = {
        "cell_id": [f"t_{i}" for i in range(n_total)],
        "donor_id": ["d_tr_0" if i < n_train else "d_te_0" for i in range(n_total)],
        "split": ["train"] * n_train + ["test"] * n_test,
        "y_true": rng.normal(0.0, 1.0, size=n_total),
    }
    for g in range(10):
        table_data[f"g{g}"] = rng.normal(1.0, 0.5, size=n_total)
    df = pd.DataFrame(table_data)
    df["y_pred"] = 0.9 * df["y_true"] + rng.normal(0.0, 0.1, size=n_total)
    df["y_base"] = rng.normal(0.0, 1.0, size=n_total)
    df.loc[n_train + 3, "y_base"] = np.nan

    tab_report = biorigor.audit_table(
        df,
        split_col="split",
        id_col="cell_id",
        group_cols=["donor_id"],
        target_col="y_true",
        pred_col="y_pred",
        baseline_col="y_base",
    )
    assert tab_report.overall_verdict == Severity.FAIL
    assert tab_report.placebo_result is None
    assert "placebo_skipped_reason" in tab_report.metadata
    tab_checks = {c.id: c for c in tab_report.leakage_checks}
    assert "placebo_input_integrity" in tab_checks
    assert tab_checks["placebo_input_integrity"].severity == Severity.FAIL
    assert "y_baseline" in tab_checks["placebo_input_integrity"].metrics["nonfinite_inputs"]

    # 2. Clean AnnData EXCEPT NaN in baseline_layer -> must FAIL, never silent PASS
    X = np.abs(rng.normal(2.0, 0.5, size=(n_total, n_genes))).astype(np.float32) + 0.5
    pred = X + rng.normal(0.0, 0.1, size=(n_total, n_genes)).astype(np.float32)
    baseline = np.ones_like(X, dtype=np.float32)
    baseline[n_train + 2, 0] = np.nan

    adata = anndata.AnnData(
        X=sp.csr_matrix(X),
        obs=pd.DataFrame(
            {
                "split": ["train"] * n_train + ["test"] * n_test,
                "donor_id": ["d_tr" if i < n_train else "d_te" for i in range(n_total)],
            },
            index=[f"c_{i}" for i in range(n_total)],
        ),
        var=pd.DataFrame(index=[f"G_{g}" for g in range(n_genes)]),
        layers={"pred": pred, "baseline": baseline},
    )
    ad_report = biorigor.audit_anndata(
        adata,
        split_col="split",
        group_cols=["donor_id"],
        pred_layer="pred",
        baseline_layer="baseline",
    )
    assert ad_report.overall_verdict == Severity.FAIL
    assert ad_report.placebo_result is None
    assert "placebo_skipped_reason" in ad_report.metadata
    ad_checks = {c.id: c for c in ad_report.leakage_checks}
    assert "placebo_input_integrity" in ad_checks
    assert ad_checks["placebo_input_integrity"].severity == Severity.FAIL
    assert "y_baseline" in ad_checks["placebo_input_integrity"].metrics["nonfinite_inputs"]
