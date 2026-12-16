from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats

METRIC_HIGHER_IS_BETTER: dict[str, bool] = {
    "pearson_r": True,
    "spearman_r": True,
    "r2": True,
    "cosine_sim": True,
    "de_direction_acc": True,
    "rmse": False,
    "mae": False,
    "mmd_rbf": False,
}

DEFAULT_METRIC_AXIS: dict[str, str] = {
    "pearson_r": "gene",
    "spearman_r": "gene",
    "r2": "gene",
    "rmse": "gene",
    "mae": "gene",
    "de_direction_acc": "gene",
    "cosine_sim": "cell",
    "mmd_rbf": "distribution",
}

_VALID_AXES = {"gene", "cell", "distribution"}
_CHUNK_SIZE = 512
_ZERO_TOL = 1e-12


def _to_array_or_sparse(x: Any) -> tuple[Any, bool]:
    """Normalize input to (2D array or CSR/CSC matrix, is_1d) without densifying sparse inputs."""
    if sp.issparse(x):
        mat = x if x.dtype == np.float64 else x.astype(np.float64)
        if mat.ndim != 2:
            raise ValueError(f"Expected 2D sparse matrix, got shape {mat.shape}.")
        return mat, False
    if isinstance(x, pd.DataFrame):
        arr = x.to_numpy(dtype=np.float64, copy=False)
        return arr, False
    if isinstance(x, pd.Series):
        arr = x.to_numpy(dtype=np.float64, copy=False)
        return arr.reshape(-1, 1), True
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 1:
        return arr.reshape(-1, 1), True
    if arr.ndim == 2:
        return arr, False
    raise ValueError(f"Expected 1D or 2D array, got shape {arr.shape}.")


def _normalize_pair(y_true: Any, y_pred: Any) -> tuple[Any, Any, bool]:
    yt, yt_1d = _to_array_or_sparse(y_true)
    yp, yp_1d = _to_array_or_sparse(y_pred)
    if yt.shape != yp.shape or yt_1d != yp_1d:
        raise ValueError(
            f"Shape mismatch between y_true {np.shape(y_true)} and y_pred {np.shape(y_pred)}."
        )
    if yt.shape[0] == 0 or yt.shape[1] == 0:
        raise ValueError(f"Empty input arrays are not supported: shape {yt.shape}.")
    return yt, yp, yt_1d


def _slice_dense_chunk(mat: Any, start: int, end: int, axis: int) -> np.ndarray:
    """Slice a chunk along columns (axis=0) or rows (axis=1) into dense float64."""
    if axis == 0:
        block = mat[:, start:end]
    else:
        block = mat[start:end, :]
    if sp.issparse(block):
        return np.asarray(block.toarray(), dtype=np.float64)
    return np.asarray(block, dtype=np.float64)


def _prepare_for_axis(mat: Any, axis: int) -> Any:
    if not sp.issparse(mat):
        return mat
    return mat.tocsc() if axis == 0 else mat.tocsr()


def _pearson_dense_block(
    yt: np.ndarray, yp: np.ndarray, axis: int
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized Pearson r along axis (0=per-column, 1=per-row) with zero warnings."""
    n_samples = yt.shape[axis]
    n_units = yt.shape[1 - axis]
    if n_samples < 2:
        return np.zeros(n_units, dtype=np.float64), np.zeros(n_units, dtype=bool)

    yt_c = yt - np.mean(yt, axis=axis, keepdims=True)
    yp_c = yp - np.mean(yp, axis=axis, keepdims=True)
    denom_t = np.sqrt(np.sum(yt_c * yt_c, axis=axis))
    denom_p = np.sqrt(np.sum(yp_c * yp_c, axis=axis))

    valid_true = denom_t > _ZERO_TOL
    both_valid = valid_true & (denom_p > _ZERO_TOL)

    scores = np.zeros(n_units, dtype=np.float64)
    if np.any(both_valid):
        num = np.sum(yt_c * yp_c, axis=axis)
        denom = np.where(both_valid, denom_t * denom_p, 1.0)
        raw = np.where(both_valid, num / denom, 0.0)
        scores = np.clip(raw, -1.0, 1.0)
    return scores, valid_true


def _corr_scores(
    yt: Any, yp: Any, axis: int, *, rank: bool, skip_flat_true: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-unit Pearson or Spearman correlation in bounded memory without warnings."""
    yt_p = _prepare_for_axis(yt, axis)
    yp_p = _prepare_for_axis(yp, axis)
    n_units = yt.shape[1 - axis]
    all_scores = np.zeros(n_units, dtype=np.float64)
    valid_true = np.ones(n_units, dtype=bool)

    for start in range(0, n_units, _CHUNK_SIZE):
        end = min(start + _CHUNK_SIZE, n_units)
        yt_blk = _slice_dense_chunk(yt_p, start, end, axis)
        yp_blk = _slice_dense_chunk(yp_p, start, end, axis)
        if rank:
            yt_blk = stats.rankdata(yt_blk, axis=axis, method="average")
            yp_blk = stats.rankdata(yp_blk, axis=axis, method="average")
        blk_scores, blk_valid = _pearson_dense_block(yt_blk, yp_blk, axis)
        all_scores[start:end] = blk_scores
        valid_true[start:end] = blk_valid

    if skip_flat_true:
        return all_scores[valid_true], valid_true
    return np.where(valid_true, all_scores, 0.0), valid_true


def _r2_scores(yt: Any, yp: Any, axis: int) -> np.ndarray:
    yt_p = _prepare_for_axis(yt, axis)
    yp_p = _prepare_for_axis(yp, axis)
    n_units = yt.shape[1 - axis]
    out = np.zeros(n_units, dtype=np.float64)
    for start in range(0, n_units, _CHUNK_SIZE):
        end = min(start + _CHUNK_SIZE, n_units)
        yt_blk = _slice_dense_chunk(yt_p, start, end, axis)
        yp_blk = _slice_dense_chunk(yp_p, start, end, axis)
        ss_res = np.sum((yt_blk - yp_blk) ** 2, axis=axis)
        yt_c = yt_blk - np.mean(yt_blk, axis=axis, keepdims=True)
        ss_tot = np.sum(yt_c * yt_c, axis=axis)
        safe_tot = np.where(ss_tot > _ZERO_TOL, ss_tot, 1.0)
        out[start:end] = np.where(
            ss_tot > _ZERO_TOL,
            1.0 - ss_res / safe_tot,
            np.where(ss_res <= _ZERO_TOL, 1.0, 0.0),
        )
    return out


def _error_scores(yt: Any, yp: Any, axis: int, kind: str) -> np.ndarray:
    yt_p = _prepare_for_axis(yt, axis)
    yp_p = _prepare_for_axis(yp, axis)
    n_units = yt.shape[1 - axis]
    out = np.zeros(n_units, dtype=np.float64)
    for start in range(0, n_units, _CHUNK_SIZE):
        end = min(start + _CHUNK_SIZE, n_units)
        yt_blk = _slice_dense_chunk(yt_p, start, end, axis)
        yp_blk = _slice_dense_chunk(yp_p, start, end, axis)
        diff = yt_blk - yp_blk
        if kind == "rmse":
            out[start:end] = np.sqrt(np.mean(diff * diff, axis=axis))
        else:
            out[start:end] = np.mean(np.abs(diff), axis=axis)
    return out


def _cosine_scores(yt: Any, yp: Any, axis: int) -> np.ndarray:
    if sp.issparse(yt) and sp.issparse(yp):
        dots = np.asarray(yt.multiply(yp).sum(axis=axis), dtype=np.float64).ravel()
        nt = np.sqrt(np.asarray(yt.power(2).sum(axis=axis), dtype=np.float64).ravel())
        np_ = np.sqrt(np.asarray(yp.power(2).sum(axis=axis), dtype=np.float64).ravel())
        valid = (nt > _ZERO_TOL) & (np_ > _ZERO_TOL)
        denom = np.where(valid, nt * np_, 1.0)
        return np.clip(np.where(valid, dots / denom, 0.0), -1.0, 1.0)

    yt_p = _prepare_for_axis(yt, axis)
    yp_p = _prepare_for_axis(yp, axis)
    n_units = yt.shape[1 - axis]
    out = np.zeros(n_units, dtype=np.float64)
    for start in range(0, n_units, _CHUNK_SIZE):
        end = min(start + _CHUNK_SIZE, n_units)
        yt_blk = _slice_dense_chunk(yt_p, start, end, axis)
        yp_blk = _slice_dense_chunk(yp_p, start, end, axis)
        dots = np.sum(yt_blk * yp_blk, axis=axis)
        nt = np.linalg.norm(yt_blk, axis=axis)
        np_ = np.linalg.norm(yp_blk, axis=axis)
        valid = (nt > _ZERO_TOL) & (np_ > _ZERO_TOL)
        denom = np.where(valid, nt * np_, 1.0)
        out[start:end] = np.clip(np.where(valid, dots / denom, 0.0), -1.0, 1.0)
    return out


def _normalize_ref_matrix(
    ref: Any, n_cells: int, n_genes: int
) -> tuple[Any, str]:
    """Normalize reference input as broadcastable ('zero', 'gene_vector', or 'matrix')."""
    if ref is None:
        return None, "zero"
    if sp.issparse(ref):
        if ref.shape != (n_cells, n_genes):
            raise ValueError(f"Expected ref shape {(n_cells, n_genes)}, got {ref.shape}.")
        return ref.astype(np.float64).tocsc(), "matrix"
    arr = np.asarray(ref, dtype=np.float64)
    if arr.ndim == 0:
        return np.full((1, n_genes), float(arr), dtype=np.float64), "gene_vector"
    if arr.ndim == 1:
        if arr.shape[0] == n_genes:
            return arr.reshape(1, n_genes), "gene_vector"
        if arr.shape[0] == n_cells and n_genes == 1:
            return arr.reshape(n_cells, 1), "matrix"
        raise ValueError(f"Incompatible 1D ref shape {arr.shape} for {(n_cells, n_genes)}.")
    if arr.ndim == 2:
        if arr.shape == (1, n_genes):
            return arr, "gene_vector"
        if arr.shape == (n_cells, n_genes):
            return arr, "matrix"
    raise ValueError(f"Incompatible ref shape {arr.shape} for {(n_cells, n_genes)}.")


def de_direction_acc(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    ref: np.ndarray | None = None,
    strata: np.ndarray | None = None,
    eps: float = 1e-6,
) -> tuple[float, np.ndarray]:
    """Compute sign-agreement accuracy of mean expression shifts across active genes."""
    yt, yp, is_1d = _normalize_pair(y_true, y_pred)
    n_cells, n_genes = yt.shape

    strata_codes: np.ndarray | None = None
    n_strata = 0
    if strata is not None:
        strata_arr = np.asarray(strata)
        if strata_arr.shape != (n_cells,):
            raise ValueError(f"strata length {strata_arr.shape} does not match N={n_cells}.")
        strata_codes, uniques = pd.factorize(strata_arr, sort=False, use_na_sentinel=False)
        n_strata = len(uniques)

    use_strata = strata_codes is not None and n_strata >= 2
    if ref is None and use_strata:
        # Global per-gene mean so each stratum measures differential expression vs global pool.
        if sp.issparse(yt):
            global_mean = np.asarray(yt.mean(axis=0), dtype=np.float64).reshape(1, n_genes)
        else:
            global_mean = np.mean(yt, axis=0, keepdims=True)
        ref_norm, ref_kind = global_mean, "gene_vector"
    else:
        ref_norm, ref_kind = _normalize_ref_matrix(ref, n_cells, n_genes)

    yt_csc = _prepare_for_axis(yt, 0)
    yp_csc = _prepare_for_axis(yp, 0)

    active_sum = np.zeros(n_genes, dtype=np.float64)
    active_cnt = np.zeros(n_genes, dtype=np.int64)

    groups: list[np.ndarray | slice]
    if use_strata and strata_codes is not None:
        groups = [np.flatnonzero(strata_codes == code) for code in range(n_strata)]
    else:
        groups = [slice(None)]

    for start in range(0, n_genes, _CHUNK_SIZE):
        end = min(start + _CHUNK_SIZE, n_genes)
        yt_blk = _slice_dense_chunk(yt_csc, start, end, 0)
        yp_blk = _slice_dense_chunk(yp_csc, start, end, 0)

        if ref_kind == "zero":
            ref_blk = None
        elif ref_kind == "gene_vector":
            ref_blk = ref_norm[:, start:end]
        else:
            ref_blk = _slice_dense_chunk(ref_norm, start, end, 0)

        for grp in groups:
            yt_g = yt_blk[grp]
            yp_g = yp_blk[grp]
            if ref_blk is None:
                dt = np.mean(yt_g, axis=0)
                dp = np.mean(yp_g, axis=0)
            elif ref_kind == "gene_vector":
                dt = np.mean(yt_g - ref_blk, axis=0)
                dp = np.mean(yp_g - ref_blk, axis=0)
            else:
                r_g = ref_blk[grp]
                dt = np.mean(yt_g - r_g, axis=0)
                dp = np.mean(yp_g - r_g, axis=0)

            active = np.abs(dt) > eps
            if np.any(active):
                matched = (np.sign(dp[active]) == np.sign(dt[active])).astype(np.float64)
                active_sum[start:end][active] += matched
                active_cnt[start:end][active] += 1

    valid = active_cnt > 0
    if not np.any(valid):
        if is_1d:
            return 0.0, np.array([0.0], dtype=np.float64)
        return 0.0, np.zeros(0, dtype=np.float64)

    per_gene = active_sum[valid] / active_cnt[valid]
    scalar = float(np.mean(per_gene))
    if is_1d:
        return scalar, np.array([scalar], dtype=np.float64)
    return scalar, per_gene


def _subsample_dense_rows(mat: Any, max_samples: int, idx: np.ndarray | None) -> np.ndarray:
    sub = mat[idx] if idx is not None else mat
    if sp.issparse(sub):
        return np.asarray(sub.toarray(), dtype=np.float64)
    return np.asarray(sub, dtype=np.float64)


def mmd_rbf(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    max_samples: int = 2000,
    seed: int = 42,
) -> float:
    """Compute bounded V-statistic squared RBF Maximum Mean Discrepancy with median heuristic."""
    yt, yp, _ = _normalize_pair(y_true, y_pred)
    n_true = yt.shape[0]
    n_pred = yp.shape[0]
    if n_true < 2 or n_pred < 2:
        return 0.0

    rng = np.random.default_rng(seed)
    if n_true == n_pred and n_true > max_samples:
        idx = np.sort(rng.choice(n_true, size=max_samples, replace=False))
        x = _subsample_dense_rows(yt, max_samples, idx)
        y = _subsample_dense_rows(yp, max_samples, idx)
    else:
        idx_x = (
            np.sort(rng.choice(n_true, size=max_samples, replace=False))
            if n_true > max_samples
            else None
        )
        idx_y = (
            np.sort(rng.choice(n_pred, size=max_samples, replace=False))
            if n_pred > max_samples
            else None
        )
        x = _subsample_dense_rows(yt, max_samples, idx_x)
        y = _subsample_dense_rows(yp, max_samples, idx_y)

    # Median heuristic bandwidth on pooled subset (capped at 500 points for O(B^2) speed)
    pooled = np.vstack([x, y])
    if pooled.shape[0] > 500:
        b_idx = np.sort(rng.choice(pooled.shape[0], size=500, replace=False))
        pooled = pooled[b_idx]
    p_norms = np.sum(pooled * pooled, axis=1, keepdims=True)
    p_sq = np.maximum(p_norms + p_norms.T - 2.0 * (pooled @ pooled.T), 0.0)
    triu = p_sq[np.triu_indices_from(p_sq, k=1)]
    pos = triu[triu > _ZERO_TOL]
    med_sq = float(np.median(pos)) if pos.size > 0 else 1.0
    gamma = 1.0 / max(2.0 * med_sq, _ZERO_TOL)

    x_sq = np.sum(x * x, axis=1, keepdims=True)
    y_sq = np.sum(y * y, axis=1, keepdims=True)
    d_xx = np.maximum(x_sq + x_sq.T - 2.0 * (x @ x.T), 0.0)
    d_yy = np.maximum(y_sq + y_sq.T - 2.0 * (y @ y.T), 0.0)
    d_xy = np.maximum(x_sq + y_sq.T - 2.0 * (x @ y.T), 0.0)

    k_xx = np.exp(-gamma * d_xx)
    k_yy = np.exp(-gamma * d_yy)
    k_xy = np.exp(-gamma * d_xy)
    mmd2 = float(np.mean(k_xx) + np.mean(k_yy) - 2.0 * np.mean(k_xy))
    return max(0.0, mmd2)


def score_metric(
    y_true: Any,
    y_pred: Any,
    *,
    metric: str | Callable[..., float | np.ndarray] = "pearson_r",
    axis: str | None = None,
    ref: Any = None,
    strata: np.ndarray | None = None,
    seed: int = 42,
) -> tuple[float, np.ndarray]:
    """Evaluate a built-in or custom biological metric returning (scalar_mean, per_unit_scores)."""
    yt, yp, is_1d = _normalize_pair(y_true, y_pred)

    if callable(metric):
        yt_arg = yt.ravel() if is_1d else (yt.toarray() if sp.issparse(yt) else yt)
        yp_arg = yp.ravel() if is_1d else (yp.toarray() if sp.issparse(yp) else yp)
        raw = metric(yt_arg, yp_arg)
        if np.ndim(raw) == 0:
            val = float(raw)
            return val, np.array([val], dtype=np.float64)
        arr = np.asarray(raw, dtype=np.float64).ravel()
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            return 0.0, np.zeros(0, dtype=np.float64)
        return float(np.mean(arr)), arr

    if metric not in METRIC_HIGHER_IS_BETTER:
        raise ValueError(
            f"Unsupported metric {metric!r}. Available metrics: {sorted(METRIC_HIGHER_IS_BETTER)}."
        )

    resolved_axis = DEFAULT_METRIC_AXIS[metric] if axis is None else axis
    if resolved_axis not in _VALID_AXES:
        raise ValueError(f"Unsupported axis {resolved_axis!r}. Expected one of {sorted(_VALID_AXES)}.")

    if metric == "mmd_rbf":
        if resolved_axis == "gene":
            raise ValueError("mmd_rbf is a cell-distribution metric and does not support axis='gene'.")
        val = mmd_rbf(yt, yp, seed=seed)
        return val, np.array([val], dtype=np.float64)

    if metric == "de_direction_acc":
        if resolved_axis != "gene":
            raise ValueError("de_direction_acc only supports axis='gene'.")
        return de_direction_acc(yt, yp, ref=ref, strata=strata)

    if resolved_axis == "distribution":
        raise ValueError(f"Metric {metric!r} does not support axis='distribution'.")

    # 1D inputs always collapse to a single scalar along the sample axis (axis=0)
    along_axis = 0 if (is_1d or resolved_axis == "gene") else 1
    skip_flat_true = (not is_1d) and (resolved_axis == "gene")

    if metric in {"pearson_r", "spearman_r"}:
        scores, valid_true = _corr_scores(
            yt,
            yp,
            along_axis,
            rank=(metric == "spearman_r"),
            skip_flat_true=skip_flat_true,
        )
        if is_1d:
            val = float(scores[0]) if valid_true[0] else 0.0
            return val, np.array([val], dtype=np.float64)
        scalar = float(np.mean(scores)) if scores.size > 0 else 0.0
        return scalar, scores

    if metric == "r2":
        scores = _r2_scores(yt, yp, along_axis)
    elif metric in {"rmse", "mae"}:
        scores = _error_scores(yt, yp, along_axis, metric)
    elif metric == "cosine_sim":
        scores = _cosine_scores(yt, yp, along_axis)
    else:  # pragma: no cover - guarded above
        raise ValueError(f"Unhandled metric {metric!r}.")

    if is_1d:
        val = float(scores[0])
        return val, np.array([val], dtype=np.float64)
    return float(np.mean(scores)), scores
