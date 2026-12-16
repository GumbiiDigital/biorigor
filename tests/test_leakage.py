from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from biorigor.leakage import (
    AUTO_GROUP_CANDIDATES,
    check_duplicate_ids_and_vectors,
    check_group_overlap_leakage,
    check_preprocessing_and_target_leakage,
    check_schema_and_matrix_integrity,
    check_spatial_proximity_leakage,
    run_leakage_suite,
)
from biorigor.types import CheckResult, Severity


class NoToArrayCSR(sp.csr_matrix):
    """Sparse CSR subclass that fails immediately if densified via .toarray() or .todense()."""

    def toarray(self, *args, **kwargs):  # type: ignore[override]
        raise AssertionError(".toarray() must never be called on sparse matrices in biorigor.leakage")

    def todense(self, *args, **kwargs):  # type: ignore[override]
        raise AssertionError(".todense() must never be called on sparse matrices in biorigor.leakage")


def _make_disjoint_sparse(n_train: int = 40, n_test: int = 20, n_genes: int = 80, seed: int = 7) -> tuple[NoToArrayCSR, NoToArrayCSR]:
    rng = np.random.default_rng(seed)
    X_tr = sp.random(n_train, n_genes, density=0.35, format="csr", random_state=rng, dtype=np.float64)
    X_te = sp.random(n_test, n_genes, density=0.35, format="csr", random_state=rng, dtype=np.float64)
    # Ensure non-zero positive values and no accidental empty rows/cols on small fixtures
    X_tr_dense = np.abs(X_tr.toarray())
    X_te_dense = np.abs(X_te.toarray())
    X_tr_dense[X_tr_dense > 0] += 0.5
    X_te_dense[X_te_dense > 0] += 0.5
    for r in range(n_train):
        if not np.any(X_tr_dense[r]):
            X_tr_dense[r, r % n_genes] = 1.0 + 0.1 * (r + 1)
    for r in range(n_test):
        if not np.any(X_te_dense[r]):
            X_te_dense[r, (r + 1) % n_genes] = 2.0 + 0.1 * (r + 1)
    for c in range(n_genes):
        if not np.any(X_tr_dense[:, c]):
            X_tr_dense[c % n_train, c] = 1.5
        if not np.any(X_te_dense[:, c]):
            X_te_dense[c % n_test, c] = 2.5
    return NoToArrayCSR(sp.csr_matrix(X_tr_dense)), NoToArrayCSR(sp.csr_matrix(X_te_dense))


def test_auto_group_candidates_constant() -> None:
    assert AUTO_GROUP_CANDIDATES == (
        "donor",
        "donor_id",
        "patient",
        "patient_id",
        "subject",
        "subject_id",
        "embryo",
        "embryo_id",
        "sample",
        "sample_id",
        "slide",
        "slide_id",
        "fov",
        "fov_id",
        "batch",
    )


def test_duplicate_ids_and_vectors_sparse_safe_and_detectors() -> None:
    X_tr, X_te = _make_disjoint_sparse(n_train=30, n_test=15, n_genes=96, seed=11)
    tr_ids = [f"tr_{i}" for i in range(30)]
    te_ids = [f"te_{i}" for i in range(15)]

    # 1. Clean disjoint sparse CSR matrices — must pass without calling .toarray()
    clean_res = check_duplicate_ids_and_vectors(tr_ids, te_ids, X_tr, X_te, seed=42)
    assert isinstance(clean_res, CheckResult)
    assert clean_res.id == "duplicate_ids_and_vectors"
    assert clean_res.severity == Severity.PASS
    assert clean_res.metrics["id_overlap_count"] == 0
    assert clean_res.metrics["exact_vector_dup_count"] == 0
    assert clean_res.metrics["near_dup_count"] == 0

    # 2. Overlapping barcode IDs -> FAIL
    bad_ids = list(te_ids)
    bad_ids[0] = "tr_3"
    bad_ids[1] = "tr_7"
    id_res = check_duplicate_ids_and_vectors(tr_ids, bad_ids, X_tr, X_te, seed=42)
    assert id_res.severity == Severity.FAIL
    assert id_res.metrics["id_overlap_count"] == 2

    # 3. Exact duplicate sparse CSR rows with renamed IDs -> FAIL
    X_te_dup_dense = sp.vstack([X_tr[0], X_te[1:]], format="csr")
    X_te_dup = NoToArrayCSR(X_te_dup_dense)
    dup_res = check_duplicate_ids_and_vectors(tr_ids, te_ids, X_tr, X_te_dup, seed=42)
    assert dup_res.severity == Severity.FAIL
    assert dup_res.metrics["exact_vector_dup_count"] >= 1

    # 4. Near-duplicate rows (cosine >= 0.9999) with renamed IDs -> caught (FAIL when >=1%, WARN when <1%)
    # Use high-dimensional sparse row + tiny perturbation (cos > 0.99995)
    base_row = X_tr[2].copy()
    perturb = sp.csr_matrix(([1e-4], ([0], [0])), shape=(1, X_tr.shape[1]))
    near_row = base_row + perturb
    X_te_near = NoToArrayCSR(sp.vstack([near_row, X_te[1:]], format="csr"))
    near_res = check_duplicate_ids_and_vectors(tr_ids, te_ids, X_tr, X_te_near, near_dup_cosine=0.9999, seed=42)
    assert near_res.severity == Severity.FAIL  # 1/15 >= 1%
    assert near_res.metrics["near_dup_count"] >= 1

    # < 1% near-duplicate -> WARN (1 out of 120 test cells = 0.83%)
    X_tr_big, X_te_big = _make_disjoint_sparse(n_train=30, n_test=120, n_genes=48, seed=19)
    tr_ids_big = [f"tr_{i}" for i in range(30)]
    te_ids_big = [f"te_{i}" for i in range(120)]
    near_row_48 = X_tr_big[0] + sp.csr_matrix(([1e-4], ([0], [0])), shape=(1, 48))
    X_te_big_near = NoToArrayCSR(sp.vstack([near_row_48, X_te_big[1:]], format="csr"))
    warn_res = check_duplicate_ids_and_vectors(
        tr_ids_big, te_ids_big, X_tr_big, X_te_big_near, near_dup_cosine=0.9999, seed=42
    )
    assert warn_res.severity == Severity.WARN
    assert warn_res.metrics["near_dup_count"] == 1


def test_group_overlap_leakage_explicit_and_autodetect() -> None:
    tr_overlap = pd.DataFrame({"donor_id": ["D1", "D1", "D2", "D2"], "cell_type": ["A", "B", "A", "B"]})
    te_overlap = pd.DataFrame({"donor_id": ["D2", "D3", "D3", "D4"], "cell_type": ["A", "A", "B", "B"]})

    # Explicit group_cols overlap -> FAIL with exact count & % leaked test rows
    res_fail = check_group_overlap_leakage(tr_overlap, te_overlap, group_cols=["donor_id"])
    assert res_fail.id == "group_overlap_leakage"
    assert res_fail.severity == Severity.FAIL
    assert res_fail.metrics["overlap_groups_count"] == 1
    assert res_fail.metrics["test_rows_in_leaked_groups_pct"] == pytest.approx(25.0)
    assert "D2" in res_fail.metrics["sample_overlap_groups"]

    # Omitted group_cols auto-detects donor_id overlap as WARN
    res_auto_warn = check_group_overlap_leakage(tr_overlap, te_overlap)
    assert res_auto_warn.severity == Severity.WARN
    assert res_auto_warn.metrics["overlap_groups_count"] == 1
    assert res_auto_warn.metrics["test_rows_in_leaked_groups_pct"] == pytest.approx(25.0)

    # Disjoint donors -> PASS (both explicit and auto-detected)
    tr_clean = pd.DataFrame({"donor_id": ["D1", "D1", "D2", "D2"]})
    te_clean = pd.DataFrame({"donor_id": ["D3", "D3", "D4", "D4"]})
    assert check_group_overlap_leakage(tr_clean, te_clean, group_cols=["donor_id"]).severity == Severity.PASS
    assert check_group_overlap_leakage(tr_clean, te_clean).severity == Severity.PASS


def test_spatial_proximity_leakage_interleaved_heldout_and_zero_dtt() -> None:
    # 1. Spatially interleaved random split on a 2D grid -> FAIL
    xs, ys = np.meshgrid(np.arange(20, dtype=float), np.arange(20, dtype=float))
    grid = np.column_stack([xs.ravel(), ys.ravel()])
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(grid))
    tr_inter = grid[perm[:280]]
    te_inter = grid[perm[280:]]

    res_inter = check_spatial_proximity_leakage(tr_inter, te_inter, seed=42)
    assert res_inter.id == "spatial_proximity_leakage"
    assert res_inter.severity == Severity.FAIL
    assert 0.5 <= res_inter.metrics["interleaving_ratio"] <= 2.0
    assert res_inter.metrics["close_fraction"] > 0.8

    # 2. Spatially held-out quadrant/FOV -> PASS
    tr_held = grid[(grid[:, 0] < 10.0) & (grid[:, 1] < 10.0)]
    te_held = grid[(grid[:, 0] >= 15.0) & (grid[:, 1] >= 15.0)]

    res_held = check_spatial_proximity_leakage(tr_held, te_held, seed=42)
    assert res_held.severity == Severity.PASS
    assert res_held.metrics["interleaving_ratio"] > 3.0
    assert res_held.metrics["close_fraction"] < 0.05

    # 3. Review Focus #2: duplicate/stacked identical coordinates (d_tt == 0.0)
    # Coinciding test and train coordinates -> must NOT raise ZeroDivisionError, must FAIL
    stacked_tr = np.repeat(np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]), repeats=4, axis=0)
    stacked_te_overlap = np.array([[0.0, 0.0], [1.0, 1.0], [10.0, 10.0]])
    res_stacked_fail = check_spatial_proximity_leakage(stacked_tr, stacked_te_overlap, seed=42)
    assert res_stacked_fail.severity == Severity.FAIL
    assert res_stacked_fail.metrics["exact_coord_overlap"] == 2
    assert res_stacked_fail.metrics["exact_coord_overlap_frac"] == pytest.approx(2.0 / 3.0)
    assert np.isfinite(res_stacked_fail.metrics["interleaving_ratio"])

    # Stacked train coords with cleanly separated test coords -> no ZeroDivisionError, PASS
    stacked_te_clean = np.array([[20.0, 20.0], [21.0, 20.0], [20.0, 21.0], [21.0, 21.0]])
    res_stacked_pass = check_spatial_proximity_leakage(stacked_tr, stacked_te_clean, seed=42)
    assert res_stacked_pass.severity == Severity.PASS
    assert res_stacked_pass.metrics["exact_coord_overlap"] == 0
    assert res_stacked_pass.metrics["interleaving_ratio"] > 3.0


def test_preprocessing_and_target_leakage_scaling_and_proxies() -> None:
    rng = np.random.default_rng(123)
    raw_tr = rng.normal(loc=2.0, scale=1.5, size=(120, 40))
    raw_te = rng.normal(loc=-2.0, scale=0.8, size=(60, 40))

    # 1. Global z-score applied across train U test before splitting -> flags PRESPLIT_SCALING_LEAKAGE
    combined = np.vstack([raw_tr, raw_te])
    global_z = (combined - combined.mean(axis=0)) / combined.std(axis=0)
    res_global = check_preprocessing_and_target_leakage(global_z[:120], global_z[120:], seed=42)
    assert res_global.id == "preprocessing_and_target_leakage"
    assert res_global.severity in (Severity.WARN, Severity.FAIL)
    assert "PRESPLIT_SCALING_LEAKAGE" in res_global.summary or "PRESPLIT_SCALING_LEAKAGE" in res_global.metrics.get("flags", [])
    assert res_global.metrics["presplit_scaling_detected"] is True

    # Also verify sparse CSR pre-split scaling without .toarray()
    sp_global_tr = NoToArrayCSR(sp.csr_matrix(global_z[:120]))
    sp_global_te = NoToArrayCSR(sp.csr_matrix(global_z[120:]))
    res_sp_global = check_preprocessing_and_target_leakage(sp_global_tr, sp_global_te, seed=42)
    assert res_sp_global.metrics["presplit_scaling_detected"] is True
    assert res_sp_global.severity in (Severity.WARN, Severity.FAIL)

    # 2. Proper train-only z-score -> PASS
    mu_tr = raw_tr.mean(axis=0)
    sd_tr = raw_tr.std(axis=0)
    tr_only_z = (raw_tr - mu_tr) / sd_tr
    te_only_z = (raw_te - mu_tr) / sd_tr
    res_clean_z = check_preprocessing_and_target_leakage(tr_only_z, te_only_z, seed=42)
    assert res_clean_z.severity == Severity.PASS
    assert res_clean_z.metrics["presplit_scaling_detected"] is False

    # 3. Non-negative log1p counts -> PASS
    log1p_tr = NoToArrayCSR(sp.csr_matrix(np.log1p(np.abs(raw_tr))))
    log1p_te = NoToArrayCSR(sp.csr_matrix(np.log1p(np.abs(raw_te))))
    res_log1p = check_preprocessing_and_target_leakage(log1p_tr, log1p_te, seed=42)
    assert res_log1p.severity == Severity.PASS

    # 4. Tabular target_col exact/near copy in numeric feature (|r| >= 0.999) -> FAIL
    y = rng.normal(size=100)
    obs_tr = pd.DataFrame(
        {
            "target": y,
            "leaky_proxy": y * 2.0 + 1.0 + rng.normal(scale=1e-4, size=100),
            "clean_feat": rng.normal(size=100),
        }
    )
    obs_te = pd.DataFrame(
        {
            "target": rng.normal(size=40),
            "leaky_proxy": rng.normal(size=40),
            "clean_feat": rng.normal(size=40),
        }
    )
    X_tab_tr = obs_tr[["leaky_proxy", "clean_feat"]].to_numpy()
    X_tab_te = obs_te[["leaky_proxy", "clean_feat"]].to_numpy()
    res_proxy = check_preprocessing_and_target_leakage(
        X_tab_tr,
        X_tab_te,
        train_obs=obs_tr,
        test_obs=obs_te,
        target_col="target",
        feature_cols=["leaky_proxy", "clean_feat"],
        seed=42,
    )
    assert res_proxy.severity == Severity.FAIL
    assert res_proxy.metrics["target_proxy_cols"]

    # Clean tabular target_col -> PASS
    obs_tr_clean = obs_tr[["target", "clean_feat"]]
    obs_te_clean = obs_te[["target", "clean_feat"]]
    res_tab_clean = check_preprocessing_and_target_leakage(
        obs_tr_clean[["clean_feat"]].to_numpy(),
        obs_te_clean[["clean_feat"]].to_numpy(),
        train_obs=obs_tr_clean,
        test_obs=obs_te_clean,
        target_col="target",
        feature_cols=["clean_feat"],
        seed=42,
    )
    assert res_tab_clean.severity == Severity.PASS


def test_schema_and_matrix_integrity_all_conditions() -> None:
    X_tr, X_te = _make_disjoint_sparse(n_train=10, n_test=6, n_genes=4, seed=5)
    genes = ["A", "B", "C", "D"]
    y_true = np.ones((6, 4), dtype=float)
    y_pred = np.ones((6, 4), dtype=float)

    # Clean -> PASS
    clean = check_schema_and_matrix_integrity(
        X_tr, X_te, train_var_names=genes, test_var_names=genes, y_true=y_true, y_pred=y_pred
    )
    assert clean.id == "schema_and_matrix_integrity"
    assert clean.severity == Severity.PASS

    # 1. Duplicate var_names -> FAIL
    dup_vars = check_schema_and_matrix_integrity(
        X_tr, X_te, train_var_names=["A", "A", "C", "D"], test_var_names=["A", "A", "C", "D"]
    )
    assert dup_vars.severity == Severity.FAIL

    # 2. Mismatched train/test gene order -> FAIL
    order_mismatch = check_schema_and_matrix_integrity(
        X_tr, X_te, train_var_names=["A", "B", "C", "D"], test_var_names=["B", "A", "C", "D"]
    )
    assert order_mismatch.severity == Severity.FAIL

    # 3. NaN / Inf in sparse and dense matrix -> FAIL
    X_nan_sp = sp.csr_matrix([[1.0, np.nan], [0.0, 2.0]])
    X_ok_sp = sp.csr_matrix([[1.0, 2.0], [0.0, 2.0]])
    assert check_schema_and_matrix_integrity(NoToArrayCSR(X_nan_sp), NoToArrayCSR(X_ok_sp)).severity == Severity.FAIL

    X_inf_dense = np.array([[1.0, np.inf], [2.0, 3.0]])
    X_ok_dense = np.array([[1.0, 2.0], [2.0, 3.0]])
    assert check_schema_and_matrix_integrity(X_ok_dense, X_inf_dense).severity == Severity.FAIL

    # 4. Prediction shape mismatch -> FAIL
    shape_mismatch = check_schema_and_matrix_integrity(
        X_tr, X_te, train_var_names=genes, test_var_names=genes, y_true=y_true, y_pred=np.ones((6, 3))
    )
    assert shape_mismatch.severity == Severity.FAIL

    # 5. All-zero gene / all-zero cell -> WARN
    X_zero_sp = NoToArrayCSR(
        sp.csr_matrix(
            [
                [1.0, 2.0, 0.0],
                [0.0, 0.0, 0.0],  # all-zero cell
                [3.0, 1.0, 0.0],  # col 2 all-zero gene
            ]
        )
    )
    X_nonzero_sp = NoToArrayCSR(sp.csr_matrix([[1.0, 2.0, 1.0], [2.0, 1.0, 1.0]]))
    zero_warn = check_schema_and_matrix_integrity(X_zero_sp, X_nonzero_sp)
    assert zero_warn.severity == Severity.WARN
    assert zero_warn.metrics["all_zero_cells_count"] >= 1
    assert zero_warn.metrics["all_zero_genes_count"] >= 1


def test_run_leakage_suite_integrates_all_checks_deterministically() -> None:
    X_tr, X_te = _make_disjoint_sparse(n_train=20, n_test=10, n_genes=16, seed=99)
    tr_ids = [f"cell_tr_{i}" for i in range(20)]
    te_ids = [f"cell_te_{i}" for i in range(10)]
    var_names = [f"G{i}" for i in range(16)]
    tr_obs = pd.DataFrame({"donor_id": ["D1"] * 10 + ["D2"] * 10})
    te_obs = pd.DataFrame({"donor_id": ["D3"] * 10})
    tr_coords = np.column_stack([np.linspace(0, 5, 20), np.zeros(20)])
    te_coords = np.column_stack([np.linspace(50, 55, 10), np.zeros(10)])

    results = run_leakage_suite(
        X_train=X_tr,
        X_test=X_te,
        train_obs=tr_obs,
        test_obs=te_obs,
        train_ids=tr_ids,
        test_ids=te_ids,
        train_var_names=var_names,
        test_var_names=var_names,
        group_cols=["donor_id"],
        train_coords=tr_coords,
        test_coords=te_coords,
        seed=42,
    )
    assert len(results) == 5
    assert [r.id for r in results] == [
        "duplicate_ids_and_vectors",
        "group_overlap_leakage",
        "spatial_proximity_leakage",
        "preprocessing_and_target_leakage",
        "schema_and_matrix_integrity",
    ]
    assert all(r.severity == Severity.PASS for r in results)

    # Without spatial coordinates, runs the 4 non-spatial checks cleanly
    results_no_spatial = run_leakage_suite(
        X_train=X_tr,
        X_test=X_te,
        train_obs=tr_obs,
        test_obs=te_obs,
        train_ids=tr_ids,
        test_ids=te_ids,
        train_var_names=var_names,
        test_var_names=var_names,
        seed=42,
    )
    assert len(results_no_spatial) == 4


def test_leakage_edge_cases_3d_spatial_missing_group_and_int16_sparse() -> None:
    # Missing explicit group_cols -> FAIL cleanly
    tr_obs = pd.DataFrame({"donor_id": ["D1", "D2"]})
    te_obs = pd.DataFrame({"donor_id": ["D3", "D4"]})
    missing_group = check_group_overlap_leakage(tr_obs, te_obs, group_cols=["nonexistent_col"])
    assert missing_group.severity == Severity.FAIL
    assert "nonexistent_col" in missing_group.metrics["missing_group_cols"]

    # 3D spatial held-out section -> PASS
    rng = np.random.default_rng(7)
    tr_3d = rng.uniform(0.0, 10.0, size=(50, 3))
    te_3d = rng.uniform(50.0, 60.0, size=(20, 3))
    res_3d = check_spatial_proximity_leakage(tr_3d, te_3d, seed=42)
    assert res_3d.severity == Severity.PASS
    assert res_3d.metrics["interleaving_ratio"] > 3.0

    # int16 sparse counts (values > 256 would overflow int16 on .power(2) if not cast)
    X_tr_i16 = NoToArrayCSR(sp.csr_matrix(np.array([[500, 100, 10], [50, 600, 200]], dtype=np.int16)))
    X_te_i16 = NoToArrayCSR(sp.csr_matrix(np.array([[10, 200, 700], [800, 0, 400]], dtype=np.int16)))
    suite_i16 = run_leakage_suite(
        X_train=X_tr_i16,
        X_test=X_te_i16,
        train_obs=tr_obs,
        test_obs=te_obs,
        train_ids=["a1", "a2"],
        test_ids=["b1", "b2"],
        train_var_names=["G1", "G2", "G3"],
        test_var_names=["G1", "G2", "G3"],
        group_cols=["donor_id"],
        seed=42,
    )
    assert all(r.severity == Severity.PASS for r in suite_i16)


def test_near_dup_int16_and_bool_sparse_high_dim_no_overflow() -> None:
    # n_genes=80 > 64 forces use_projection=True -> exact verification via _pair_dot.
    # Unpromoted int16 dot product 500*500 + 400*400 + 300*300 = 500,000 overflows int16 (-24,288).
    n_genes = 80
    tr_dense = np.zeros((4, n_genes), dtype=np.int16)
    tr_dense[0, :3] = [500, 400, 300]
    tr_dense[1, 10:13] = [200, 300, 100]
    tr_dense[2, 20:23] = [150, 250, 350]
    tr_dense[3, 30:33] = [400, 100, 200]

    te_dense = np.zeros((2, n_genes), dtype=np.int16)
    te_dense[0, :4] = [500, 400, 300, 1]  # cos = 500000 / sqrt(500000 * 500001) ~= 0.999999
    te_dense[1, 50:53] = [300, 400, 500]  # disjoint

    X_tr_i16 = NoToArrayCSR(sp.csr_matrix(tr_dense))
    X_te_i16 = NoToArrayCSR(sp.csr_matrix(te_dense))
    res_i16 = check_duplicate_ids_and_vectors(
        [f"tr_{i}" for i in range(4)],
        ["te_0", "te_1"],
        X_tr_i16,
        X_te_i16,
        near_dup_cosine=0.9999,
        seed=42,
    )
    assert res_i16.severity == Severity.FAIL
    assert res_i16.metrics["exact_vector_dup_count"] == 0
    assert res_i16.metrics["near_dup_count"] == 1

    # Also verify bool sparse CSR (unpromoted bool matmul saturates at True=1 instead of sum)
    tr_bool = np.zeros((3, n_genes), dtype=bool)
    tr_bool[0, :20] = True
    tr_bool[1, 25:45] = True
    tr_bool[2, 50:70] = True
    te_bool = np.zeros((2, n_genes), dtype=bool)
    te_bool[0, :20] = True  # exact match in bool -> caught by exact hash
    te_bool[1, 60:80] = True
    res_bool = check_duplicate_ids_and_vectors(
        ["btr0", "btr1", "btr2"],
        ["bte0", "bte1"],
        NoToArrayCSR(sp.csr_matrix(tr_bool)),
        NoToArrayCSR(sp.csr_matrix(te_bool)),
        near_dup_cosine=0.9999,
        seed=42,
    )
    assert res_bool.severity == Severity.FAIL
    # Also test bool non-exact near-duplicate via lowered threshold (19/20 overlap -> cos = 19/sqrt(20*20) = 0.95)
    te_bool_near = np.zeros((2, n_genes), dtype=bool)
    te_bool_near[0, :19] = True  # 19/20 overlap -> cos = 0.974679 (exact) vs 1/sqrt(380)=0.051 if unpromoted bool
    te_bool_near[1, 60:80] = True
    res_bool_near = check_duplicate_ids_and_vectors(
        ["btr0", "btr1", "btr2"],
        ["bte0", "bte1"],
        NoToArrayCSR(sp.csr_matrix(tr_bool)),
        NoToArrayCSR(sp.csr_matrix(te_bool_near)),
        near_dup_cosine=0.97,
        seed=42,
    )
    assert res_bool_near.severity == Severity.FAIL
    assert res_bool_near.metrics["near_dup_count"] >= 1


def test_spatial_proximity_non_finite_coords_summary_and_remediation() -> None:
    # Spatially separated train/test splits with NaN rows -> FAIL mentioning non-finite count
    xs, ys = np.meshgrid(np.arange(10, dtype=float), np.arange(10, dtype=float))
    tr_clean = np.column_stack([xs.ravel(), ys.ravel()])
    te_clean = tr_clean + 50.0
    tr_with_nan = np.vstack([tr_clean, [[np.nan, 1.0]]])
    te_with_nan = np.vstack([te_clean, [[55.0, np.inf]]])

    res_sep_nan = check_spatial_proximity_leakage(tr_with_nan, te_with_nan, seed=42)
    assert res_sep_nan.severity == Severity.FAIL
    assert res_sep_nan.metrics["non_finite_coord_count"] == 2
    assert res_sep_nan.metrics["exact_coord_overlap"] == 0
    assert "non-finite" in res_sep_nan.summary.lower()
    assert "2 non-finite" in res_sep_nan.summary
    assert "SPATIAL_INTERLEAVING_LEAKAGE" not in res_sep_nan.summary
    assert "non-finite" in res_sep_nan.remediation.lower()

    # Interleaved + NaN rows -> FAIL mentioning both interleaving and exact non_finite_count
    rng = np.random.default_rng(7)
    perm = rng.permutation(len(tr_clean))
    tr_inter_nan = np.vstack([tr_clean[perm[:70]], [[np.nan, np.nan]]])
    te_inter_nan = tr_clean[perm[70:]]
    res_both = check_spatial_proximity_leakage(tr_inter_nan, te_inter_nan, seed=42)
    assert res_both.severity == Severity.FAIL
    assert res_both.metrics["non_finite_coord_count"] == 1
    assert "SPATIAL_INTERLEAVING_LEAKAGE" in res_both.summary
    assert "1 non-finite" in res_both.summary
    assert "non-finite" in res_both.remediation.lower()
