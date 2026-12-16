from __future__ import annotations

import warnings

import numpy as np
import pytest
import scipy.sparse as sp

from biorigor.metrics import (
    DEFAULT_METRIC_AXIS,
    METRIC_HIGHER_IS_BETTER,
    de_direction_acc,
    mmd_rbf,
    score_metric,
)
from biorigor.placebo import (
    _build_marginal_mean_prediction,
    _factorize_labels,
    _make_cell_chunks,
    _make_group_draws,
    _stratified_row_permutation,
    audit_placebo,
)
from biorigor.types import GateConfig, GateVerdict


def test_metric_registries_and_defaults() -> None:
    assert METRIC_HIGHER_IS_BETTER == {
        "pearson_r": True,
        "spearman_r": True,
        "r2": True,
        "cosine_sim": True,
        "de_direction_acc": True,
        "rmse": False,
        "mae": False,
        "mmd_rbf": False,
    }
    assert DEFAULT_METRIC_AXIS == {
        "pearson_r": "gene",
        "spearman_r": "gene",
        "r2": "gene",
        "rmse": "gene",
        "mae": "gene",
        "de_direction_acc": "gene",
        "cosine_sim": "cell",
        "mmd_rbf": "distribution",
    }


def test_analytical_built_in_metrics_and_axes() -> None:
    y_true = np.array(
        [
            [1.0, 2.0, 0.0],
            [2.0, 4.0, 1.0],
            [3.0, 6.0, 2.0],
            [4.0, 8.0, 3.0],
        ],
        dtype=np.float64,
    )
    y_pred = np.array(
        [
            [2.0, 8.0, 1.0],
            [4.0, 6.0, 2.0],
            [6.0, 4.0, 3.0],
            [8.0, 2.0, 4.0],
        ],
        dtype=np.float64,
    )

    # pearson_r default axis="gene": col0=+1.0, col1=-1.0, col2=+1.0 -> mean 1/3
    r_mean, r_vec = score_metric(y_true, y_pred, metric="pearson_r")
    assert r_vec.shape == (3,)
    np.testing.assert_allclose(r_vec, [1.0, -1.0, 1.0], atol=1e-12)
    assert r_mean == pytest.approx(1.0 / 3.0, abs=1e-12)

    # spearman_r default axis="gene": monotonic col0=+1, col1=-1, col2=+1
    sp_mean, sp_vec = score_metric(y_true, y_pred, metric="spearman_r")
    assert sp_vec.shape == (3,)
    np.testing.assert_allclose(sp_vec, [1.0, -1.0, 1.0], atol=1e-12)
    assert sp_mean == pytest.approx(1.0 / 3.0, abs=1e-12)

    # rmse and mae on exact shifted array
    y_shift = y_true + np.array([[1.0, -2.0, 0.5]])
    rmse_mean, rmse_vec = score_metric(y_true, y_shift, metric="rmse")
    assert rmse_vec.shape == (3,)
    np.testing.assert_allclose(rmse_vec, [1.0, 2.0, 0.5], atol=1e-12)
    assert rmse_mean == pytest.approx((1.0 + 2.0 + 0.5) / 3.0, abs=1e-12)

    mae_mean, mae_vec = score_metric(y_true, y_shift, metric="mae")
    assert mae_vec.shape == (3,)
    np.testing.assert_allclose(mae_vec, [1.0, 2.0, 0.5], atol=1e-12)
    assert mae_mean == pytest.approx((1.0 + 2.0 + 0.5) / 3.0, abs=1e-12)

    # r2: exact match -> 1.0, mean prediction -> 0.0
    r2_exact, r2_vec = score_metric(y_true, y_true, metric="r2")
    assert r2_vec.shape == (3,)
    np.testing.assert_allclose(r2_vec, [1.0, 1.0, 1.0], atol=1e-12)
    assert r2_exact == pytest.approx(1.0, abs=1e-12)

    y_col_mean = np.broadcast_to(y_true.mean(axis=0), y_true.shape)
    r2_zero, r2_zero_vec = score_metric(y_true, y_col_mean, metric="r2")
    np.testing.assert_allclose(r2_zero_vec, [0.0, 0.0, 0.0], atol=1e-12)
    assert r2_zero == pytest.approx(0.0, abs=1e-12)

    # cosine_sim defaults to axis="cell" (length N=4) and supports axis="gene" override (length G=3)
    cos_cell_mean, cos_cell_vec = score_metric(y_true, y_true * 2.0, metric="cosine_sim")
    assert cos_cell_vec.shape == (4,)
    np.testing.assert_allclose(cos_cell_vec, np.ones(4), atol=1e-12)
    assert cos_cell_mean == pytest.approx(1.0, abs=1e-12)

    cos_gene_mean, cos_gene_vec = score_metric(
        y_true, y_true * 2.0, metric="cosine_sim", axis="gene"
    )
    assert cos_gene_vec.shape == (3,)
    np.testing.assert_allclose(cos_gene_vec, np.ones(3), atol=1e-12)
    assert cos_gene_mean == pytest.approx(1.0, abs=1e-12)

    # Explicit axis="cell" override on pearson_r and rmse
    r_cell_mean, r_cell_vec = score_metric(y_true, y_true, metric="pearson_r", axis="cell")
    assert r_cell_vec.shape == (4,)
    np.testing.assert_allclose(r_cell_vec, np.ones(4), atol=1e-12)
    assert r_cell_mean == pytest.approx(1.0, abs=1e-12)

    rmse_cell_mean, rmse_cell_vec = score_metric(y_true, y_shift, metric="rmse", axis="cell")
    assert rmse_cell_vec.shape == (4,)
    expected_cell_rmse = np.sqrt((1.0**2 + 2.0**2 + 0.5**2) / 3.0)
    np.testing.assert_allclose(rmse_cell_vec, np.full(4, expected_cell_rmse), atol=1e-12)
    assert rmse_cell_mean == pytest.approx(expected_cell_rmse, abs=1e-12)

    # de_direction_acc with explicit ref
    de_true = np.array([[2.0, -2.0, 1.0, 0.0], [2.0, -2.0, 1.0, 0.0]])
    de_pred = np.array([[1.0, -1.0, -0.5, 3.0], [1.0, -1.0, -0.5, 3.0]])
    ref = np.zeros_like(de_true)
    # Active genes in de_true: 0 (+), 1 (-), 2 (+); gene 3 is inactive (0.0 <= eps)
    # Agreement: gene 0 -> 1.0, gene 1 -> 1.0, gene 2 -> 0.0 -> mean 2/3
    de_mean, de_vec = de_direction_acc(de_true, de_pred, ref=ref)
    assert de_vec.shape == (3,)
    np.testing.assert_allclose(de_vec, [1.0, 1.0, 0.0], atol=1e-12)
    assert de_mean == pytest.approx(2.0 / 3.0, abs=1e-12)

    # de_direction_acc via score_metric with strata
    strata = np.array(["A", "A", "B", "B"])
    yt_s = np.array(
        [
            [2.0, 0.0],
            [2.0, 0.0],
            [0.0, 2.0],
            [0.0, 2.0],
        ]
    )
    yp_s = np.array(
        [
            [1.5, 0.5],
            [1.5, 0.5],
            [0.5, 1.5],
            [0.5, 1.5],
        ]
    )
    de_s_mean, de_s_vec = score_metric(
        yt_s, yp_s, metric="de_direction_acc", strata=strata
    )
    assert de_s_vec.shape == (2,)
    assert de_s_mean == pytest.approx(1.0, abs=1e-12)

    # mmd_rbf: 0.0 for identical, > 0 for shifted
    assert mmd_rbf(y_true, y_true, seed=42) == pytest.approx(0.0, abs=1e-12)
    shifted = y_true + 10.0
    mmd_val = mmd_rbf(y_true, shifted, seed=42)
    assert mmd_val > 0.1
    mmd_score, mmd_vec = score_metric(y_true, shifted, metric="mmd_rbf")
    assert mmd_score == pytest.approx(mmd_val, abs=1e-12)
    assert mmd_vec.shape == (1,)

    # 1D input contract
    one_d_true = np.array([1.0, 2.0, 3.0, 4.0])
    one_d_pred = np.array([2.0, 4.0, 6.0, 8.0])
    s1, v1 = score_metric(one_d_true, one_d_pred, metric="pearson_r")
    assert s1 == pytest.approx(1.0, abs=1e-12)
    assert v1.shape == (1,)
    assert v1[0] == pytest.approx(1.0, abs=1e-12)


def test_constant_genes_and_identical_paired_draws_zero_warnings() -> None:
    """Review Focus #1: flat gene columns and y_pred == y_baseline produce zero warnings."""
    rng = np.random.default_rng(7)
    n_cells, n_genes = 80, 14
    y_true = rng.normal(size=(n_cells, n_genes))
    # Inject 3 flat (zero-variance) gene columns in y_true
    y_true[:, 0] = 0.0
    y_true[:, 5] = 3.25
    y_true[:, 11] = -1.5

    y_pred = y_true + 0.1 * rng.normal(size=(n_cells, n_genes))
    y_pred[:, 0] = 0.0
    y_pred[:, 5] = 3.25
    y_pred[:, 11] = -1.5

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        r_mean, r_valid = score_metric(y_true, y_pred, metric="pearson_r")
        sp_mean, sp_valid = score_metric(y_true, y_pred, metric="spearman_r")
        assert r_valid.shape == (11,)
        assert sp_valid.shape == (11,)
        assert np.all(np.isfinite(r_valid))
        assert np.all(np.isfinite(sp_valid))
        assert r_mean > 0.9
        assert sp_mean > 0.9

        # Constant y_pred column against varying y_true should return 0.0 cleanly (no NaN/warning)
        y_pred_const = np.zeros_like(y_true)
        c_mean, c_valid = score_metric(y_true, y_pred_const, metric="pearson_r")
        assert c_valid.shape == (11,)
        np.testing.assert_allclose(c_valid, np.zeros(11), atol=1e-12)
        assert c_mean == 0.0

        # Identical paired draws (y_pred == y_baseline)
        gate_res = audit_placebo(
            y_true,
            y_pred,
            y_baseline=y_pred.copy(),
            metric="pearson_r",
            seed=42,
        )
        assert gate_res.p_vs_baseline == pytest.approx(1.0, abs=1e-12)
        assert gate_res.delta_vs_baseline == pytest.approx(0.0, abs=1e-12)
        assert gate_res.win_rate_vs_baseline == pytest.approx(0.0, abs=1e-12)
        assert gate_res.verdict == GateVerdict.FAIL_BELOW_BASELINE

    assert caught == []


def test_audit_placebo_pass_gate_and_determinism() -> None:
    rng = np.random.default_rng(101)
    n_cells, n_genes = 300, 24
    latent = rng.normal(size=(n_cells, 6))
    loadings = rng.normal(size=(6, n_genes))
    y_true = latent @ loadings + 0.15 * rng.normal(size=(n_cells, n_genes))
    y_pred = latent @ loadings + 0.05 * rng.normal(size=(n_cells, n_genes))
    y_baseline = 0.2 * (latent @ loadings) + 0.8 * rng.normal(size=(n_cells, n_genes))

    res1 = audit_placebo(
        y_true,
        y_pred,
        y_baseline=y_baseline,
        metric="pearson_r",
        seed=42,
    )
    res2 = audit_placebo(
        y_true,
        y_pred,
        y_baseline=y_baseline,
        metric="pearson_r",
        seed=42,
    )

    assert res1 == res2
    assert res1.verdict == GateVerdict.PASS_GATE
    assert res1.n_draws == 24
    assert res1.delta_vs_baseline > 0.0
    assert res1.delta_vs_best_placebo > 0.0
    assert res1.win_rate_vs_baseline >= 0.75
    assert res1.win_rate_vs_placebo >= 0.75
    assert res1.p_vs_baseline < 0.05
    assert res1.p_vs_placebo < 0.05
    assert res1.ci95_vs_baseline[0] > 0.0
    assert res1.ci95_vs_placebo[0] > 0.0
    assert {p.name for p in res1.placebos} == {
        "cell_row_shuffle",
        "gene_col_shuffle",
        "marginal_mean_baseline",
    }


def test_audit_placebo_trap_loses_to_matched_placebo() -> None:
    """Candidate beats bad y_baseline=0 via constant/marginal shift, yet loses to placebo."""
    rng = np.random.default_rng(202)
    n_cells, n_genes = 240, 20
    gene_means = rng.uniform(2.0, 8.0, size=(1, n_genes))
    y_true = gene_means + rng.normal(scale=0.5, size=(n_cells, n_genes))

    # Candidate predicts a biased constant gene-mean shift: better than y_baseline=0 on RMSE,
    # yet strictly worse than marginal_mean_baseline!
    y_pred = np.broadcast_to(gene_means + 0.6, (n_cells, n_genes)).copy()
    y_baseline = np.zeros_like(y_true)

    res = audit_placebo(
        y_true,
        y_pred,
        y_baseline=y_baseline,
        metric="rmse",
        seed=42,
    )

    assert res.higher_is_better is False
    # Raw means reported faithfully: candidate RMSE (~0.78) < baseline RMSE (~5.0),
    # while marginal_mean_baseline RMSE (~0.50) < candidate RMSE (~0.78)
    assert res.candidate_mean < res.baseline_mean
    assert res.best_placebo_name == "marginal_mean_baseline"
    assert res.best_placebo_mean < res.candidate_mean
    # Signed deltas: positive when candidate improves, negative when beaten by placebo
    assert res.delta_vs_baseline > 0.0
    assert res.delta_vs_best_placebo < 0.0
    assert res.verdict == GateVerdict.FAIL_PLACEBO_TRAP


def test_audit_placebo_spatial_coordinate_shuffle_trap() -> None:
    rng = np.random.default_rng(303)
    n_cells, n_genes = 300, 16
    coords = rng.uniform(0.0, 10.0, size=(n_cells, 2))
    angles = np.linspace(0.5, 2.5, n_genes)[None, :]
    spatial_field = np.sin(coords[:, 0:1] * angles) + np.cos(coords[:, 1:2] * angles)
    y_true = spatial_field + 0.15 * rng.normal(size=(n_cells, n_genes))
    y_baseline = np.zeros_like(y_true)

    # 1) Spatially scrambled prediction matching marginal distribution (passes mmd_rbf vs y_baseline=0,
    #    yet has scrambled spatial alignment -> FAIL_PLACEBO_TRAP)
    scramble_idx = rng.permutation(n_cells)
    y_pred_scrambled = y_true[scramble_idx]
    res_scrambled = audit_placebo(
        y_true,
        y_pred_scrambled,
        y_baseline=y_baseline,
        coords=coords,
        metric="mmd_rbf",
        seed=42,
    )
    assert res_scrambled.spatial_alignment_check is not None
    assert res_scrambled.spatial_alignment_check.passed is False
    assert res_scrambled.verdict == GateVerdict.FAIL_PLACEBO_TRAP

    # 2) Spatially structured prediction -> passes spatial_alignment_check and PASS_GATE
    y_pred_good = spatial_field + 0.05 * rng.normal(size=(n_cells, n_genes))
    res_good = audit_placebo(
        y_true,
        y_pred_good,
        y_baseline=y_baseline,
        coords=coords,
        metric="pearson_r",
        seed=42,
    )
    assert res_good.spatial_alignment_check is not None
    assert res_good.spatial_alignment_check.passed is True
    assert res_good.spatial_alignment_check.delta > 0.0
    assert res_good.spatial_alignment_check.win_rate >= 0.75
    assert res_good.spatial_alignment_check.p_value < 0.05
    assert res_good.verdict == GateVerdict.PASS_GATE


def test_audit_placebo_underpowered_and_below_baseline() -> None:
    rng = np.random.default_rng(404)
    n_cells, n_genes = 200, 16
    latent = rng.normal(size=(n_cells, 4))
    weights = rng.normal(size=(4, n_genes))
    y_true = latent @ weights + 0.1 * rng.normal(size=(n_cells, n_genes))
    y_pred_strong = latent @ weights
    y_baseline = np.zeros_like(y_true)

    # 4 draw_groups < min_draws=10 -> FAIL_UNDERPOWERED even with strong signal
    draw_groups = np.repeat(["donor_0", "donor_1", "donor_2", "donor_3"], n_cells // 4)
    res_under = audit_placebo(
        y_true,
        y_pred_strong,
        y_baseline=y_baseline,
        draw_groups=draw_groups,
        metric="pearson_r",
        config=GateConfig(min_draws=10),
        seed=42,
    )
    assert res_under.n_draws == 4
    assert res_under.delta_vs_baseline > 0.0
    assert res_under.delta_vs_best_placebo > 0.0
    assert res_under.verdict == GateVerdict.FAIL_UNDERPOWERED

    # Weak noisy prediction worse than strong baseline -> FAIL_BELOW_BASELINE
    y_pred_weak = 0.05 * rng.normal(size=(n_cells, n_genes))
    y_baseline_strong = latent @ weights
    res_below = audit_placebo(
        y_true,
        y_pred_weak,
        y_baseline=y_baseline_strong,
        metric="pearson_r",
        seed=42,
    )
    assert res_below.delta_vs_baseline < 0.0
    assert res_below.verdict == GateVerdict.FAIL_BELOW_BASELINE


def test_stratified_cell_row_shuffle_preserves_strata_and_catches_celltype_only_model() -> None:
    rng = np.random.default_rng(505)
    strata = np.array(["T_cell"] * 60 + ["B_cell"] * 40 + ["Monocyte"] * 50)
    rng.shuffle(strata)

    perm = _stratified_row_permutation(len(strata), strata, rng)
    assert sorted(perm.tolist()) == list(range(len(strata)))
    # Exact stratum membership & counts preserved at every position
    assert np.array_equal(strata[perm], strata)
    for label in ("T_cell", "B_cell", "Monocyte"):
        orig_idx = set(np.flatnonzero(strata == label).tolist())
        perm_idx = set(perm[strata == label].tolist())
        assert orig_idx == perm_idx

    # Cell-type-mean predictor beats uninformative baseline yet loses to stratified cell_row_shuffle
    n_genes = 16
    centers = {
        "T_cell": rng.normal(loc=2.0, size=n_genes),
        "B_cell": rng.normal(loc=-2.0, size=n_genes),
        "Monocyte": rng.normal(loc=0.5, size=n_genes),
    }
    y_true = np.vstack([centers[s] for s in strata]) + 0.3 * rng.normal(
        size=(len(strata), n_genes)
    )
    y_pred_celltype_only = np.vstack([centers[s] for s in strata])
    y_baseline = np.zeros_like(y_true)

    res = audit_placebo(
        y_true,
        y_pred_celltype_only,
        y_baseline=y_baseline,
        strata=strata,
        metric="pearson_r",
        seed=42,
    )
    assert res.delta_vs_baseline > 0.0
    assert res.delta_vs_best_placebo <= 0.0
    assert res.verdict == GateVerdict.FAIL_PLACEBO_TRAP


def test_sparse_matrix_and_custom_callable_support() -> None:
    rng = np.random.default_rng(606)
    n_cells, n_genes = 120, 12
    dense_true = rng.uniform(0.0, 3.0, size=(n_cells, n_genes))
    dense_true[dense_true < 1.2] = 0.0
    dense_pred = dense_true + 0.1 * rng.normal(size=(n_cells, n_genes))

    sparse_true = sp.csr_matrix(dense_true)
    sparse_pred = sp.csr_matrix(dense_pred)

    s_sparse, v_sparse = score_metric(sparse_true, sparse_pred, metric="pearson_r")
    s_dense, v_dense = score_metric(dense_true, dense_pred, metric="pearson_r")
    assert s_sparse == pytest.approx(s_dense, abs=1e-12)
    np.testing.assert_allclose(v_sparse, v_dense, atol=1e-12)

    cos_s, cos_sv = score_metric(sparse_true, sparse_pred, metric="cosine_sim")
    cos_d, cos_dv = score_metric(dense_true, dense_pred, metric="cosine_sim")
    assert cos_s == pytest.approx(cos_d, abs=1e-12)
    np.testing.assert_allclose(cos_sv, cos_dv, atol=1e-12)

    # Custom callable metric returning per-gene array
    def neg_mse_per_gene(yt: np.ndarray, yp: np.ndarray) -> np.ndarray:
        return -np.mean((yt - yp) ** 2, axis=0)

    c_mean, c_vec = score_metric(dense_true, dense_pred, metric=neg_mse_per_gene)
    assert c_vec.shape == (n_genes,)
    assert c_mean == pytest.approx(float(np.mean(c_vec)), abs=1e-12)

    # Full sparse CSR audit_placebo pass
    sparse_base = sp.csr_matrix(np.zeros_like(dense_true))
    res_sparse = audit_placebo(
        sparse_true,
        sparse_pred,
        y_baseline=sparse_base,
        metric="pearson_r",
        seed=42,
    )
    res_dense = audit_placebo(
        dense_true,
        dense_pred,
        y_baseline=np.zeros_like(dense_true),
        metric="pearson_r",
        seed=42,
    )
    assert res_sparse.verdict == GateVerdict.PASS_GATE
    assert res_sparse.candidate_mean == pytest.approx(res_dense.candidate_mean, abs=1e-12)
    assert res_sparse.delta_vs_best_placebo == pytest.approx(
        res_dense.delta_vs_best_placebo, abs=1e-12
    )


def test_edge_cases_all_constant_1d_and_auto_baseline() -> None:
    # All-constant y_true + y_pred == y_baseline -> zero warnings, p=1.0, FAIL_BELOW_BASELINE
    const = np.ones((40, 12), dtype=np.float64)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res_const = audit_placebo(const, const, const, metric="pearson_r", seed=42)
    assert caught == []
    assert res_const.p_vs_baseline == pytest.approx(1.0, abs=1e-12)
    assert res_const.verdict == GateVerdict.FAIL_BELOW_BASELINE

    # Auto marginal baseline (y_baseline=None), cosine_sim, mae, de_direction_acc, and 1D input
    rng = np.random.default_rng(707)
    n_cells, n_genes = 160, 16
    x = rng.normal(size=(n_cells, n_genes))
    y_true = x + 0.1 * rng.normal(size=(n_cells, n_genes))
    y_pred = x + 0.05 * rng.normal(size=(n_cells, n_genes))

    res_cos = audit_placebo(y_true, y_pred, metric="cosine_sim", seed=42)
    assert res_cos.axis == "cell"
    assert res_cos.verdict == GateVerdict.PASS_GATE

    res_mae = audit_placebo(y_true, y_pred, metric="mae", seed=42)
    assert res_mae.higher_is_better is False
    assert res_mae.candidate_mean < res_mae.baseline_mean
    assert res_mae.delta_vs_baseline > 0.0
    assert res_mae.verdict == GateVerdict.PASS_GATE

    strata = np.repeat(["S0", "S1"], n_cells // 2)
    y_de = y_true + np.where(strata[:, None] == "S0", 1.5, -1.5)
    yp_de = y_pred + np.where(strata[:, None] == "S0", 1.4, -1.4)
    de_s, de_vec = score_metric(
        y_de, yp_de, metric="de_direction_acc", ref=np.zeros_like(y_de), strata=strata
    )
    assert de_s == pytest.approx(1.0, abs=1e-12)
    assert de_vec.shape == (n_genes,)
    # Because de_direction_acc depends only on per-stratum means, stratified
    # cell_row_shuffle & marginal_mean_baseline preserve it -> FAIL_PLACEBO_TRAP.
    res_de = audit_placebo(
        y_de,
        yp_de,
        y_baseline=np.zeros_like(y_de),
        strata=strata,
        metric="de_direction_acc",
        seed=42,
    )
    assert res_de.verdict == GateVerdict.FAIL_PLACEBO_TRAP

    # 1D input
    y1 = rng.normal(size=120)
    p1 = y1 + 0.1 * rng.normal(size=120)
    res_1d = audit_placebo(y1, p1, y_baseline=np.zeros_like(y1), metric="pearson_r", seed=42)
    assert res_1d.verdict == GateVerdict.PASS_GATE
    assert {p.name for p in res_1d.placebos} == {"cell_row_shuffle", "marginal_mean_baseline"}

    # mmd_rbf subsampling preserves 0.0 for identical arrays when N > max_samples
    big = rng.normal(size=(150, 8))
    assert mmd_rbf(big, big, max_samples=50, seed=42) == pytest.approx(0.0, abs=1e-12)

    # Spatial check with duplicate coordinates and 1D targets (block-based spatial test)
    dup_coords = np.vstack([np.zeros((10, 2)), rng.uniform(0.0, 5.0, size=(70, 2))])
    y_sp_1d = np.sin(dup_coords[:, 0]) + 0.05 * rng.normal(size=80)
    res_sp_1d = audit_placebo(
        y_sp_1d,
        np.sin(dup_coords[:, 0]),
        y_baseline=np.zeros_like(y_sp_1d),
        coords=dup_coords,
        metric="pearson_r",
        seed=42,
    )
    assert res_sp_1d.spatial_alignment_check is not None
    assert res_sp_1d.spatial_alignment_check.passed is True
    assert res_sp_1d.verdict == GateVerdict.PASS_GATE


def test_missing_none_and_nan_in_strata_and_draw_groups_no_sentinels_or_drops() -> None:
    """Missing values (None / np.nan) in strata or draw_groups never emit -1 or drop rows."""
    rng = np.random.default_rng(808)
    n_cells, n_genes = 120, 12

    # Mix valid labels with None and np.nan in both strata and draw_groups
    strata_raw = np.array(
        (["A"] * 40) + (["B"] * 40) + ([None] * 20) + ([np.nan] * 20),
        dtype=object,
    )
    draw_groups_raw = np.array(
        [f"grp_{i % 10}" if i % 6 != 0 else (None if i % 12 == 0 else np.nan) for i in range(n_cells)],
        dtype=object,
    )

    codes_s, n_s = _factorize_labels(strata_raw)
    codes_d, n_d = _factorize_labels(draw_groups_raw)
    assert np.all(codes_s >= 0)
    assert np.all(codes_d >= 0)
    assert n_s == 3  # "A", "B", and missing-value group
    assert n_d == 11  # 10 named groups + 1 missing-value group

    dense_true = rng.normal(loc=2.0, scale=0.8, size=(n_cells, n_genes))
    # Give missing strata distinct signal to verify exact group mean computation
    missing_mask = np.array([x is None or (isinstance(x, float) and np.isnan(x)) for x in strata_raw])
    dense_true[missing_mask] += 10.0
    dense_pred = dense_true + 0.1 * rng.normal(size=(n_cells, n_genes))
    dense_base = np.zeros_like(dense_true)

    sparse_true = sp.csr_matrix(dense_true)
    sparse_pred = sp.csr_matrix(dense_pred)
    sparse_base = sp.csr_matrix(dense_base)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        # 1) Marginal mean predictions (dense & sparse) must be 100% finite and exact on missing rows
        marg_dense = _build_marginal_mean_prediction(dense_true, strata_raw)
        marg_sparse = _build_marginal_mean_prediction(sparse_true, strata_raw)
        assert np.all(np.isfinite(marg_dense))
        assert np.all(np.isfinite(marg_sparse))
        expected_missing_mean = np.mean(dense_true[missing_mask], axis=0, keepdims=True)
        np.testing.assert_allclose(
            marg_dense[missing_mask],
            np.broadcast_to(expected_missing_mean, (int(np.sum(missing_mask)), n_genes)),
            atol=1e-12,
        )
        np.testing.assert_allclose(marg_sparse, marg_dense, atol=1e-12)

        # 2) Stratified chunks and draw groups must cover every row [0..N-1] with zero drops
        chunks = _make_cell_chunks(n_cells, strata_raw, 10, rng)
        chunk_indices = np.concatenate(chunks)
        assert chunk_indices.size == n_cells
        assert set(chunk_indices.tolist()) == set(range(n_cells))

        group_draws = _make_group_draws(draw_groups_raw)
        assert len(group_draws) == n_d
        group_indices = np.concatenate(group_draws)
        assert group_indices.size == n_cells
        assert set(group_indices.tolist()) == set(range(n_cells))

        # 3) Stratified row permutation preserves missing-label group membership
        perm = _stratified_row_permutation(n_cells, strata_raw, rng)
        assert set(perm[missing_mask].tolist()) == set(np.flatnonzero(missing_mask).tolist())

        # 4) End-to-end audit_placebo on dense and sparse with missing strata & draw_groups
        res_dense = audit_placebo(
            dense_true,
            dense_pred,
            y_baseline=dense_base,
            strata=strata_raw,
            draw_groups=draw_groups_raw,
            metric="pearson_r",
            seed=42,
        )
        res_sparse = audit_placebo(
            sparse_true,
            sparse_pred,
            y_baseline=sparse_base,
            strata=strata_raw,
            draw_groups=draw_groups_raw,
            metric="pearson_r",
            seed=42,
        )
        assert res_dense.n_draws == n_d
        assert res_sparse.n_draws == n_d
        assert res_dense.verdict == GateVerdict.PASS_GATE
        assert res_sparse.verdict == GateVerdict.PASS_GATE
        assert res_sparse.candidate_mean == pytest.approx(res_dense.candidate_mean, abs=1e-12)

        # 5) de_direction_acc with None/NaN in strata
        de_s, _ = de_direction_acc(dense_true, dense_pred, strata=strata_raw)
        assert np.isfinite(de_s)

    assert caught == []


