from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats
from scipy.spatial import cKDTree

from biorigor.metrics import DEFAULT_METRIC_AXIS, METRIC_HIGHER_IS_BETTER, score_metric
from biorigor.types import (
    GateConfig,
    GateVerdict,
    PairedGateResult,
    PlaceboSummary,
    SpatialPlaceboCheck,
)

_MAX_SPATIAL_CELLS = 20_000
_DEFAULT_CHUNKS = 20
_ZERO_TOL = 1e-15


def _factorize_labels(values: Any) -> tuple[np.ndarray, int]:
    """Factorize labels cleanly, assigning missing values (None/NaN) a valid >= 0 code."""
    arr = values if isinstance(values, np.ndarray) else np.asarray(values)
    codes, uniques = pd.factorize(arr, sort=False, use_na_sentinel=False)
    return codes, len(uniques)


def _stratified_row_permutation(
    n_rows: int, strata: np.ndarray | None, rng: np.random.Generator
) -> np.ndarray:
    """Return a row permutation preserving exact stratum membership and counts."""
    if strata is None:
        return rng.permutation(n_rows)
    codes, n_strata = _factorize_labels(strata)
    perm = np.arange(n_rows, dtype=np.int64)
    for code in range(n_strata):
        idx = np.flatnonzero(codes == code)
        if idx.size > 1:
            perm[idx] = rng.permutation(idx)
    return perm


def _normalize_input_matrix(x: Any, name: str) -> tuple[Any, bool]:
    """Normalize 1D/2D array, Series, DataFrame, or sparse matrix while preserving sparsity."""
    if sp.issparse(x):
        mat = x.tocsr() if getattr(x, "format", None) != "csr" else x
        if mat.dtype != np.float64:
            mat = mat.astype(np.float64)
        return mat, False
    if isinstance(x, pd.DataFrame):
        return x.to_numpy(dtype=np.float64, copy=False), False
    if isinstance(x, pd.Series):
        return x.to_numpy(dtype=np.float64, copy=False), True
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim not in (1, 2):
        raise ValueError(f"{name} must be 1D or 2D, got shape {arr.shape}.")
    return arr, arr.ndim == 1


def _build_marginal_mean_prediction(y_true: Any, strata: np.ndarray | None) -> Any:
    """Build per-gene (or per-stratum) marginal mean prediction matching y_true shape."""
    n_cells = y_true.shape[0]
    if y_true.ndim == 1 or not sp.issparse(y_true):
        arr = np.asarray(y_true, dtype=np.float64)
        if strata is None:
            mean_val = np.mean(arr, axis=0, keepdims=True)
            return np.broadcast_to(mean_val, arr.shape).copy()
        codes, n_strata = _factorize_labels(strata)
        out = np.empty_like(arr, dtype=np.float64)
        for code in range(n_strata):
            mask = codes == code
            out[mask] = np.mean(arr[mask], axis=0, keepdims=True)
        return out

    # Sparse input: keep memory bounded by building dense broadcast only for moderate shapes,
    # otherwise construct sparse CSR from non-zero gene means.
    n_genes = y_true.shape[1]
    if strata is None:
        col_means = np.asarray(y_true.mean(axis=0), dtype=np.float64).ravel()
        if n_cells * n_genes <= 25_000_000:
            return np.broadcast_to(col_means.reshape(1, n_genes), (n_cells, n_genes)).copy()
        nz_cols = np.flatnonzero(np.abs(col_means) > 1e-12)
        if nz_cols.size == 0:
            return sp.csr_matrix((n_cells, n_genes), dtype=np.float64)
        row_block = np.tile(nz_cols, n_cells)
        indptr = np.arange(0, (n_cells + 1) * nz_cols.size, nz_cols.size, dtype=np.int64)
        data = np.tile(col_means[nz_cols], n_cells)
        return sp.csr_matrix((data, row_block, indptr), shape=(n_cells, n_genes))

    codes, n_strata = _factorize_labels(strata)
    if n_cells * n_genes <= 25_000_000:
        out = np.empty((n_cells, n_genes), dtype=np.float64)
        for code in range(n_strata):
            mask = codes == code
            out[mask] = np.asarray(y_true[mask].mean(axis=0), dtype=np.float64).reshape(1, n_genes)
        return out

    stratum_means = np.zeros((n_strata, n_genes), dtype=np.float64)
    for code in range(n_strata):
        mask = codes == code
        stratum_means[code] = np.asarray(y_true[mask].mean(axis=0), dtype=np.float64).ravel()
    return sp.csr_matrix(stratum_means)[codes]


def _make_cell_chunks(
    n_cells: int, strata: np.ndarray | None, n_chunks: int, rng: np.random.Generator
) -> list[np.ndarray]:
    """Partition cell indices into deterministic disjoint chunks for paired draws."""
    k = min(n_chunks, max(1, n_cells // 2)) if n_cells >= 4 else 1
    if strata is None:
        perm = rng.permutation(n_cells)
        return [chunk for chunk in np.array_split(perm, k) if chunk.size > 0]

    codes, n_strata = _factorize_labels(strata)
    buckets: list[list[np.ndarray]] = [[] for _ in range(k)]
    for code in range(n_strata):
        idx = rng.permutation(np.flatnonzero(codes == code))
        for chunk_id, part in enumerate(np.array_split(idx, k)):
            if part.size > 0:
                buckets[chunk_id].append(part)
    chunks = [np.concatenate(b) for b in buckets if b]
    return chunks if chunks else [np.arange(n_cells, dtype=np.int64)]


def _make_group_draws(draw_groups: np.ndarray) -> list[np.ndarray]:
    """Build deterministic per-group row index arrays preserving first-appearance order."""
    codes, n_groups = _factorize_labels(draw_groups)
    return [np.flatnonzero(codes == code) for code in range(n_groups)]


def _evaluate_draws(
    y_true: Any,
    y_pred: Any,
    *,
    draw_slices: list[np.ndarray] | None,
    metric: str | Callable[..., float | np.ndarray],
    axis: str,
    ref: Any,
    strata: np.ndarray | None,
    seed: int,
) -> tuple[float, np.ndarray]:
    """Evaluate metric returning (overall_scalar, paired_draw_vector)."""
    if draw_slices is None:
        scalar, per_unit = score_metric(
            y_true, y_pred, metric=metric, axis=axis, ref=ref, strata=strata, seed=seed
        )
        return scalar, per_unit

    n_cells = y_true.shape[0]
    ref_is_matrix = ref is not None and (
        sp.issparse(ref) or (np.ndim(ref) >= 1 and np.shape(ref)[0] == n_cells)
    )
    draws = np.empty(len(draw_slices), dtype=np.float64)
    for idx_pos, row_idx in enumerate(draw_slices):
        yt_sub = y_true[row_idx]
        yp_sub = y_pred[row_idx]
        ref_sub = ref[row_idx] if ref_is_matrix else ref
        st_sub = strata[row_idx] if strata is not None else None
        score_d, _ = score_metric(
            yt_sub,
            yp_sub,
            metric=metric,
            axis=axis,
            ref=ref_sub,
            strata=st_sub,
            seed=seed + idx_pos,
        )
        draws[idx_pos] = score_d
    return float(np.mean(draws)), draws


def _wilcoxon_greater(diffs: np.ndarray) -> float:
    """One-sided paired Wilcoxon signed-rank test (H1: median > 0), zero warnings on ties/zeros."""
    if diffs.size < 2 or np.all(np.abs(diffs) <= _ZERO_TOL):
        return 1.0
    try:
        res = stats.wilcoxon(diffs, alternative="greater")
        pval = float(res.pvalue)
        return 1.0 if np.isnan(pval) else pval
    except ValueError:
        return 1.0


def _paired_stats(
    cand_draws: np.ndarray,
    ref_draws: np.ndarray,
    *,
    higher_is_better: bool,
    n_bootstrap: int,
    rng: np.random.Generator,
) -> tuple[float, tuple[float, float], float, float]:
    """Compute signed delta, bootstrap 95% CI, win rate, and paired Wilcoxon p-value."""
    n_draws = cand_draws.size
    if n_draws == 0:
        return 0.0, (0.0, 0.0), 0.0, 1.0

    diffs = (cand_draws - ref_draws) if higher_is_better else (ref_draws - cand_draws)
    delta = float(np.mean(diffs))
    win_rate = float(np.mean(diffs > 0.0))

    if n_draws == 1 or np.all(np.abs(diffs - diffs[0]) <= _ZERO_TOL):
        ci95 = (delta, delta)
    else:
        n_boot = max(1, int(n_bootstrap))
        boot_idx = rng.integers(0, n_draws, size=(n_boot, n_draws))
        boot_means = diffs[boot_idx].mean(axis=1)
        lo, hi = np.quantile(boot_means, [0.025, 0.975])
        ci95 = (float(lo), float(hi))

    p_value = _wilcoxon_greater(diffs)
    return delta, ci95, win_rate, p_value


def _build_knn_weight_matrix(coords: np.ndarray, k: int) -> sp.csr_matrix:
    """Build row-normalized k-NN sparse smoothing matrix excluding self-loops."""
    n_pts = coords.shape[0]
    tree = cKDTree(coords)
    _, raw_idx = tree.query(coords, k=k + 1)

    rows = np.repeat(np.arange(n_pts, dtype=np.int64), k)
    cols = np.empty((n_pts, k), dtype=np.int64)
    for i in range(n_pts):
        row_neighbors = raw_idx[i]
        self_hits = np.flatnonzero(row_neighbors == i)
        if self_hits.size > 0:
            cols[i] = np.delete(row_neighbors, self_hits[0])[:k]
        else:
            cols[i] = row_neighbors[:k]

    data = np.full(n_pts * k, 1.0 / float(k), dtype=np.float64)
    return sp.csr_matrix((data, (rows, cols.ravel())), shape=(n_pts, n_pts))


def _compute_spatial_alignment_check(
    y_true: Any,
    y_pred: Any,
    coords: np.ndarray,
    config: GateConfig,
    rng: np.random.Generator,
) -> SpatialPlaceboCheck:
    """Evaluate scale-pure spatial coordinate-shuffle alignment via kNN neighborhood smoothing."""
    coords_arr = np.asarray(coords, dtype=np.float64)
    if coords_arr.ndim != 2 or coords_arr.shape[0] != y_true.shape[0] or coords_arr.shape[1] < 1:
        raise ValueError(
            f"coords must have shape ({y_true.shape[0]}, D) with D >= 1, got {coords_arr.shape}."
        )

    finite_mask = np.all(np.isfinite(coords_arr), axis=1)
    finite_idx = np.flatnonzero(finite_mask)
    if finite_idx.size < 3:
        return SpatialPlaceboCheck(
            true_alignment=0.0,
            shuffled_mean=0.0,
            shuffled_std=0.0,
            delta=0.0,
            win_rate=0.0,
            p_value=1.0,
            n_replicates=config.n_placebo_replicates,
            passed=False,
        )

    if finite_idx.size > _MAX_SPATIAL_CELLS:
        chosen = np.sort(rng.choice(finite_idx.size, size=_MAX_SPATIAL_CELLS, replace=False))
        sub_idx = finite_idx[chosen]
    else:
        sub_idx = finite_idx

    coords_sub = coords_arr[sub_idx]
    yt_sub = y_true[sub_idx]
    yp_sub = y_pred[sub_idx]

    m_pts = coords_sub.shape[0]
    k = min(5, m_pts - 1)
    w_true = _build_knn_weight_matrix(coords_sub, k)

    # Exact exchangeable coordinate-shuffle permutation test: smooth both y_true and
    # y_pred (and permuted y_pred[perm]) with the SAME local spatial graph W_true so
    # true and null share identical spatial degrees of freedom (no Cliff-Ord bias)
    # while still passing accurate cell-level predictors on spatially varying or i.i.d. fields.
    true_smooth = w_true @ yt_sub
    pred_smooth = w_true @ yp_sub
    true_alignment, _ = score_metric(
        true_smooth, pred_smooth, metric="pearson_r", axis="gene"
    )

    min_reps_for_alpha = max(50, int(np.ceil(2.0 / max(float(config.alpha), 1e-3))))
    n_reps = max(1, int(config.n_placebo_replicates), min_reps_for_alpha)
    shuf_scores = np.empty(n_reps, dtype=np.float64)
    for rep in range(n_reps):
        perm = rng.permutation(m_pts)
        shuf_pred_smooth = w_true @ yp_sub[perm]
        shuf_r, _ = score_metric(
            true_smooth, shuf_pred_smooth, metric="pearson_r", axis="gene"
        )
        shuf_scores[rep] = shuf_r

    shuffled_mean = float(np.mean(shuf_scores))
    shuffled_std = float(np.std(shuf_scores))
    delta = true_alignment - shuffled_mean
    win_rate = float(np.mean(true_alignment > shuf_scores))
    p_value = float((1 + int(np.sum(shuf_scores >= true_alignment))) / float(n_reps + 1))
    passed = bool(
        true_alignment >= 0.10
        and delta > 0.0
        and delta >= 2.5 * shuffled_std
        and win_rate >= config.min_win_rate
        and p_value < config.alpha
    )

    return SpatialPlaceboCheck(
        true_alignment=true_alignment,
        shuffled_mean=shuffled_mean,
        shuffled_std=shuffled_std,
        delta=delta,
        win_rate=win_rate,
        p_value=p_value,
        n_replicates=n_reps,
        passed=passed,
    )


def _decide_verdict(
    *,
    n_draws: int,
    delta_vs_baseline: float,
    ci95_vs_baseline: tuple[float, float],
    win_rate_vs_baseline: float,
    p_vs_baseline: float,
    delta_vs_best_placebo: float,
    ci95_vs_placebo: tuple[float, float],
    win_rate_vs_placebo: float,
    p_vs_placebo: float,
    best_placebo_name: str,
    spatial_check: SpatialPlaceboCheck | None,
    config: GateConfig,
) -> tuple[GateVerdict, str]:
    """Apply the 4-way statistical gate decision tree in deterministic order."""
    if (
        n_draws == 0
        or delta_vs_baseline <= 0.0
        or win_rate_vs_baseline < config.min_win_rate
    ):
        return (
            GateVerdict.FAIL_BELOW_BASELINE,
            f"Candidate failed to beat baseline (delta={delta_vs_baseline:.4g}, "
            f"win_rate={win_rate_vs_baseline:.3f} < {config.min_win_rate:.3f}, "
            f"p={p_vs_baseline:.4g}).",
        )

    if delta_vs_best_placebo <= 0.0 or win_rate_vs_placebo < config.min_win_rate:
        return (
            GateVerdict.FAIL_PLACEBO_TRAP,
            f"Candidate beat baseline but failed to beat matched placebo '{best_placebo_name}' "
            f"(delta={delta_vs_best_placebo:.4g}, win_rate={win_rate_vs_placebo:.3f} "
            f"< {config.min_win_rate:.3f}, p={p_vs_placebo:.4g}).",
        )

    if spatial_check is not None and not spatial_check.passed:
        return (
            GateVerdict.FAIL_PLACEBO_TRAP,
            f"Candidate failed spatial_coord_shuffle alignment check "
            f"(true_alignment={spatial_check.true_alignment:.4f}, "
            f"shuffled_mean={spatial_check.shuffled_mean:.4f}, "
            f"win_rate={spatial_check.win_rate:.3f}, p={spatial_check.p_value:.4g}).",
        )

    if (
        n_draws < config.min_draws
        or p_vs_baseline >= config.alpha
        or p_vs_placebo >= config.alpha
        or ci95_vs_baseline[0] <= 0.0
        or ci95_vs_placebo[0] <= 0.0
    ):
        return (
            GateVerdict.FAIL_UNDERPOWERED,
            f"Candidate beat baseline and placebos on point estimate, but lacked statistical "
            f"power/significance (n_draws={n_draws} vs min_draws={config.min_draws}, "
            f"p_base={p_vs_baseline:.4g}, p_placebo={p_vs_placebo:.4g}, "
            f"ci95_base={ci95_vs_baseline}, ci95_placebo={ci95_vs_placebo}).",
        )

    return (
        GateVerdict.PASS_GATE,
        f"Candidate cleared baseline and all matched placebos "
        f"(n_draws={n_draws}, delta_base={delta_vs_baseline:.4g}, "
        f"delta_placebo={delta_vs_best_placebo:.4g}, p_placebo={p_vs_placebo:.4g}).",
    )


def _run_replicate_placebo(
    name: str,
    make_control: Callable[[int], Any],
    *,
    y_true: Any,
    draw_slices: list[np.ndarray] | None,
    metric: str | Callable[..., float | np.ndarray],
    axis: str,
    ref: Any,
    strata: np.ndarray | None,
    n_replicates: int,
    n_draws: int,
    seed_offset: int,
) -> tuple[PlaceboSummary, np.ndarray]:
    """Run a stochastic placebo across replicates and return its summary and mean draw vector."""
    rep_scalars = np.empty(n_replicates, dtype=np.float64)
    rep_draws = np.empty((n_replicates, n_draws), dtype=np.float64)
    for rep in range(n_replicates):
        y_ctrl = make_control(rep)
        sc_r, dr_r = _evaluate_draws(
            y_true,
            y_ctrl,
            draw_slices=draw_slices,
            metric=metric,
            axis=axis,
            ref=ref,
            strata=strata,
            seed=seed_offset + rep,
        )
        rep_scalars[rep] = sc_r
        if n_draws > 0:
            rep_draws[rep] = dr_r
    summary = PlaceboSummary(
        name=name,
        mean_score=float(np.mean(rep_scalars)),
        std_score=float(np.std(rep_scalars)),
        n_replicates=n_replicates,
    )
    mean_draws = np.mean(rep_draws, axis=0) if n_draws > 0 else np.zeros(0, dtype=np.float64)
    return summary, mean_draws


def audit_placebo(
    y_true: Any,
    y_pred: Any,
    y_baseline: Any = None,
    *,
    coords: np.ndarray | None = None,
    strata: Sequence[Any] | None = None,
    draw_groups: Sequence[Any] | None = None,
    metric: str | Callable[..., float | np.ndarray] = "pearson_r",
    axis: str | None = None,
    higher_is_better: bool | None = None,
    config: GateConfig | None = None,
    seed: int = 42,
) -> PairedGateResult:
    """Audit predictions against a baseline and matched negative-control placebos."""
    cfg = config or GateConfig()
    rng = np.random.default_rng(seed)

    yt, yt_1d = _normalize_input_matrix(y_true, "y_true")
    yp, yp_1d = _normalize_input_matrix(y_pred, "y_pred")
    if yt.shape != yp.shape or yt_1d != yp_1d:
        raise ValueError(
            f"y_true shape {yt.shape} does not match y_pred shape {yp.shape}."
        )
    n_cells = yt.shape[0]
    n_genes = 1 if yt_1d else yt.shape[1]
    if n_cells == 0 or n_genes == 0:
        raise ValueError("y_true and y_pred must be non-empty.")

    strata_arr: np.ndarray | None = None
    if strata is not None:
        strata_arr = np.asarray(strata)
        if strata_arr.shape != (n_cells,):
            raise ValueError(f"strata length {strata_arr.shape} must match N={n_cells}.")

    draw_groups_arr: np.ndarray | None = None
    if draw_groups is not None:
        draw_groups_arr = np.asarray(draw_groups)
        if draw_groups_arr.shape != (n_cells,):
            raise ValueError(f"draw_groups length {draw_groups_arr.shape} must match N={n_cells}.")

    metric_name = metric if isinstance(metric, str) else getattr(metric, "__name__", "custom")
    if isinstance(metric, str) and metric not in METRIC_HIGHER_IS_BETTER:
        raise ValueError(
            f"Unsupported metric {metric!r}. Available: {sorted(METRIC_HIGHER_IS_BETTER)}."
        )

    if axis is None:
        resolved_axis = DEFAULT_METRIC_AXIS[metric] if isinstance(metric, str) else "gene"
    else:
        resolved_axis = axis

    if higher_is_better is None:
        hib = METRIC_HIGHER_IS_BETTER[metric] if isinstance(metric, str) else True
    else:
        hib = bool(higher_is_better)

    marginal_pred = _build_marginal_mean_prediction(yt, strata_arr)
    baseline_supplied = y_baseline is not None
    if baseline_supplied:
        yb, yb_1d = _normalize_input_matrix(y_baseline, "y_baseline")
        if yb.shape != yt.shape or yb_1d != yt_1d:
            raise ValueError(
                f"y_baseline shape {yb.shape} does not match y_true shape {yt.shape}."
            )
    else:
        yb = marginal_pred

    de_ref = yb if (metric_name == "de_direction_acc" and baseline_supplied) else None

    if draw_groups_arr is not None:
        draw_slices: list[np.ndarray] | None = _make_group_draws(draw_groups_arr)
    elif resolved_axis == "gene" and (not yt_1d) and n_genes >= 10:
        draw_slices = None
    else:
        draw_slices = _make_cell_chunks(n_cells, strata_arr, _DEFAULT_CHUNKS, rng)

    cand_mean, cand_draws = _evaluate_draws(
        yt,
        yp,
        draw_slices=draw_slices,
        metric=metric,
        axis=resolved_axis,
        ref=de_ref,
        strata=strata_arr,
        seed=seed,
    )
    base_mean, base_draws = _evaluate_draws(
        yt,
        yb,
        draw_slices=draw_slices,
        metric=metric,
        axis=resolved_axis,
        ref=de_ref,
        strata=strata_arr,
        seed=seed,
    )

    n_draws = int(cand_draws.size)
    n_reps = max(1, int(cfg.n_placebo_replicates))

    placebo_summaries: list[PlaceboSummary] = []
    placebo_draws_map: dict[str, np.ndarray] = {}

    # 1. Matched cell_row_shuffle (stratified if strata provided)
    row_summary, row_draws = _run_replicate_placebo(
        "cell_row_shuffle",
        lambda _rep: yp[_stratified_row_permutation(n_cells, strata_arr, rng)],
        y_true=yt,
        draw_slices=draw_slices,
        metric=metric,
        axis=resolved_axis,
        ref=de_ref,
        strata=strata_arr,
        n_replicates=n_reps,
        n_draws=n_draws,
        seed_offset=seed + 1000,
    )
    placebo_summaries.append(row_summary)
    placebo_draws_map["cell_row_shuffle"] = row_draws

    # 2. Matched gene_col_shuffle (2D matrices with G >= 2, sparse-safe)
    if (not yt_1d) and n_genes >= 2:
        yp_col_src = yp.tocsc() if sp.issparse(yp) else yp
        col_summary, col_draws = _run_replicate_placebo(
            "gene_col_shuffle",
            lambda _rep: (
                yp_col_src[:, rng.permutation(n_genes)].tocsr()
                if sp.issparse(yp_col_src)
                else yp_col_src[:, rng.permutation(n_genes)]
            ),
            y_true=yt,
            draw_slices=draw_slices,
            metric=metric,
            axis=resolved_axis,
            ref=de_ref,
            strata=strata_arr,
            n_replicates=n_reps,
            n_draws=n_draws,
            seed_offset=seed + 2000,
        )
        placebo_summaries.append(col_summary)
        placebo_draws_map["gene_col_shuffle"] = col_draws

    # 3. Matched marginal_mean_baseline (per-stratum if strata provided)
    marg_scalar, marg_draws = _evaluate_draws(
        yt,
        marginal_pred,
        draw_slices=draw_slices,
        metric=metric,
        axis=resolved_axis,
        ref=de_ref,
        strata=strata_arr,
        seed=seed + 3000,
    )
    placebo_summaries.append(
        PlaceboSummary(
            name="marginal_mean_baseline",
            mean_score=marg_scalar,
            std_score=0.0,
            n_replicates=1,
        )
    )
    placebo_draws_map["marginal_mean_baseline"] = marg_draws

    # Select the strongest same-scale matched placebo
    best_placebo = (
        max(placebo_summaries, key=lambda p: p.mean_score)
        if hib
        else min(placebo_summaries, key=lambda p: p.mean_score)
    )
    best_placebo_draws = placebo_draws_map[best_placebo.name]

    delta_base, ci95_base, win_base, p_base = _paired_stats(
        cand_draws,
        base_draws,
        higher_is_better=hib,
        n_bootstrap=cfg.n_bootstrap,
        rng=rng,
    )
    delta_plac, ci95_plac, win_plac, p_plac = _paired_stats(
        cand_draws,
        best_placebo_draws,
        higher_is_better=hib,
        n_bootstrap=cfg.n_bootstrap,
        rng=rng,
    )

    spatial_check: SpatialPlaceboCheck | None = None
    if coords is not None:
        spatial_check = _compute_spatial_alignment_check(yt, yp, coords, cfg, rng)

    verdict, reason = _decide_verdict(
        n_draws=n_draws,
        delta_vs_baseline=delta_base,
        ci95_vs_baseline=ci95_base,
        win_rate_vs_baseline=win_base,
        p_vs_baseline=p_base,
        delta_vs_best_placebo=delta_plac,
        ci95_vs_placebo=ci95_plac,
        win_rate_vs_placebo=win_plac,
        p_vs_placebo=p_plac,
        best_placebo_name=best_placebo.name,
        spatial_check=spatial_check,
        config=cfg,
    )

    return PairedGateResult(
        metric=metric_name,
        axis=resolved_axis,
        higher_is_better=hib,
        verdict=verdict,
        reason=reason,
        n_draws=n_draws,
        candidate_mean=cand_mean,
        baseline_mean=base_mean,
        best_placebo_name=best_placebo.name,
        best_placebo_mean=best_placebo.mean_score,
        delta_vs_baseline=delta_base,
        ci95_vs_baseline=ci95_base,
        win_rate_vs_baseline=win_base,
        p_vs_baseline=p_base,
        delta_vs_best_placebo=delta_plac,
        ci95_vs_placebo=ci95_plac,
        win_rate_vs_placebo=win_plac,
        p_vs_placebo=p_plac,
        placebos=placebo_summaries,
        spatial_alignment_check=spatial_check,
    )
