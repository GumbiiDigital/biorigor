from __future__ import annotations

from collections.abc import Sequence
import hashlib
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.spatial import cKDTree

from biorigor.types import CheckResult, Severity

AUTO_GROUP_CANDIDATES: tuple[str, ...] = (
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

_NEAR_DUP_PROJ_DIMS = 64
_PROBE_CHUNK_SIZE = 512


def _as_matrix(X: Any) -> Any:
    """Normalize input matrix to CSR (if sparse) or 2D NumPy ndarray without densifying sparse inputs."""
    if sp.issparse(X):
        if getattr(X, "format", None) != "csr":
            return X.tocsr()
        return X
    if isinstance(X, pd.DataFrame):
        numeric = X.select_dtypes(include=[np.number, "bool"])
        arr = numeric.to_numpy(dtype=np.float64, copy=False)
        return arr if arr.ndim == 2 else arr.reshape(-1, 1)
    arr = np.asarray(X)
    if arr.ndim == 1:
        return arr.reshape(-1, 1)
    return arr


def _is_sparse_matrix(X: Any) -> bool:
    return bool(sp.issparse(X))


def _row_l2_norms(X: Any) -> np.ndarray:
    """Compute per-row L2 norms without densifying sparse matrices."""
    if _is_sparse_matrix(X):
        X_f = X if np.issubdtype(X.dtype, np.floating) else X.astype(np.float64)
        sq_sums = np.asarray(X_f.power(2).sum(axis=1), dtype=np.float64).ravel()
        sq_sums = np.where(np.isfinite(sq_sums) & (sq_sums >= 0.0), sq_sums, 0.0)
        return np.sqrt(sq_sums)
    arr = np.asarray(X, dtype=np.float64)
    finite_mask = np.all(np.isfinite(arr), axis=1)
    norms = np.zeros(arr.shape[0], dtype=np.float64)
    if np.any(finite_mask):
        norms[finite_mask] = np.linalg.norm(arr[finite_mask], axis=1)
    return norms


def _hash_rows(X: Any) -> list[bytes | None]:
    """Deterministically hash non-zero finite rows (rounded to 1e-6) without densifying sparse CSR."""
    n_rows = int(X.shape[0])
    hashes: list[bytes | None] = [None] * n_rows

    if _is_sparse_matrix(X):
        indptr = X.indptr
        indices = X.indices
        data = X.data
        for i in range(n_rows):
            start = int(indptr[i])
            end = int(indptr[i + 1])
            if start == end:
                continue
            row_dat = data[start:end]
            if not np.all(np.isfinite(row_dat)):
                continue
            rounded = np.round(row_dat.astype(np.float64, copy=False), 6)
            nz = rounded != 0.0
            if not np.any(nz):
                continue
            row_idx = indices[start:end][nz]
            vals = rounded[nz] + 0.0  # Canonicalize -0.0 to +0.0
            if row_idx.size > 1 and not np.all(row_idx[:-1] < row_idx[1:]):
                order = np.argsort(row_idx, kind="mergesort")
                row_idx = row_idx[order]
                vals = vals[order]
            h = hashlib.blake2b(digest_size=16)
            h.update(row_idx.astype(np.int64, copy=False).tobytes())
            h.update(b"|")
            h.update(vals.astype(np.float64, copy=False).tobytes())
            hashes[i] = h.digest()
        return hashes

    arr = np.asarray(X, dtype=np.float64)
    for i in range(n_rows):
        row = arr[i]
        if not np.all(np.isfinite(row)):
            continue
        rounded = np.round(row, 6)
        nz = np.flatnonzero(rounded != 0.0)
        if nz.size == 0:
            continue
        vals = rounded[nz] + 0.0
        h = hashlib.blake2b(digest_size=16)
        h.update(nz.astype(np.int64, copy=False).tobytes())
        h.update(b"|")
        h.update(vals.astype(np.float64, copy=False).tobytes())
        hashes[i] = h.digest()
    return hashes


def _project_for_near_dup(
    X: Any,
    n_features: int,
    proj_matrix: np.ndarray | None,
) -> np.ndarray:
    """Project sparse or dense matrix onto <= 64 dims without calling .toarray()."""
    if proj_matrix is not None:
        projected = np.asarray(X @ proj_matrix, dtype=np.float64)
    elif _is_sparse_matrix(X):
        # n_features <= 64: matmul with identity produces a compact (n_probe, <=64) array safely.
        projected = np.asarray(X @ np.eye(n_features, dtype=np.float64), dtype=np.float64)
    else:
        projected = np.asarray(X, dtype=np.float64).copy()

    bad_rows = ~np.all(np.isfinite(projected), axis=1)
    if np.any(bad_rows):
        projected[bad_rows] = 0.0
    norms = np.linalg.norm(projected, axis=1)
    valid = norms > 1e-12
    out = np.zeros_like(projected, dtype=np.float64)
    if np.any(valid):
        out[valid] = projected[valid] / norms[valid, np.newaxis]
    return out


def _as_float64_row(row: Any) -> Any:
    """Promote a 1-row sparse or dense slice to float64 without densifying sparse inputs."""
    if _is_sparse_matrix(row):
        return row if row.dtype == np.float64 else row.astype(np.float64)
    return np.asarray(row, dtype=np.float64)


def _pair_dot(row_a: Any, row_b: Any) -> float:
    """Compute exact inner product between two 1-row sparse or dense slices without .toarray()."""
    if _is_sparse_matrix(row_a) or _is_sparse_matrix(row_b):
        prod = _as_float64_row(row_a) @ _as_float64_row(row_b).T
        return float(prod.sum())
    return float(np.dot(np.asarray(row_a, dtype=np.float64).ravel(), np.asarray(row_b, dtype=np.float64).ravel()))


def check_duplicate_ids_and_vectors(
    train_ids: Sequence[str],
    test_ids: Sequence[str],
    X_train: Any,
    X_test: Any,
    *,
    max_probe_cells: int = 5000,
    near_dup_cosine: float = 0.9999,
    seed: int = 42,
) -> CheckResult:
    """Detect overlapping observation IDs, exact duplicate rows, and near-duplicate vectors across splits."""
    train_id_set = {str(item) for item in train_ids}
    test_id_set = {str(item) for item in test_ids}
    overlap_ids = sorted(train_id_set & test_id_set)
    id_overlap_count = len(overlap_ids)

    X_tr = _as_matrix(X_train)
    X_te = _as_matrix(X_test)
    n_train, n_features_tr = int(X_tr.shape[0]), int(X_tr.shape[1])
    n_test, n_features_te = int(X_te.shape[0]), int(X_te.shape[1])

    exact_dup_indices: set[int] = set()
    near_dup_count = 0
    probed_train = 0
    probed_test = 0

    if n_train > 0 and n_test > 0 and n_features_tr > 0 and n_features_tr == n_features_te:
        tr_hashes = _hash_rows(X_tr)
        te_hashes = _hash_rows(X_te)
        train_hash_set = {h for h in tr_hashes if h is not None}
        for i, h in enumerate(te_hashes):
            if h is not None and h in train_hash_set:
                exact_dup_indices.add(i)

        rng = np.random.default_rng(seed)
        if n_train > max_probe_cells:
            tr_idx = np.sort(rng.choice(n_train, size=max_probe_cells, replace=False))
            X_tr_probe = X_tr[tr_idx]
        else:
            X_tr_probe = X_tr
        if n_test > max_probe_cells:
            te_idx = np.sort(rng.choice(n_test, size=max_probe_cells, replace=False))
            X_te_probe = X_te[te_idx]
        else:
            te_idx = np.arange(n_test, dtype=np.int64)
            X_te_probe = X_te

        probed_train = int(X_tr_probe.shape[0])
        probed_test = int(X_te_probe.shape[0])

        use_projection = n_features_tr > _NEAR_DUP_PROJ_DIMS
        proj_matrix: np.ndarray | None = None
        if use_projection:
            proj_matrix = rng.normal(
                loc=0.0,
                scale=1.0 / np.sqrt(_NEAR_DUP_PROJ_DIMS),
                size=(n_features_tr, _NEAR_DUP_PROJ_DIMS),
            )

        P_tr = _project_for_near_dup(X_tr_probe, n_features_tr, proj_matrix)
        P_te = _project_for_near_dup(X_te_probe, n_features_tr, proj_matrix)

        tr_norms = _row_l2_norms(X_tr_probe) if use_projection else None
        te_norms = _row_l2_norms(X_te_probe) if use_projection else None
        margin = max(0.02, 0.5 * (1.0 - near_dup_cosine))
        screen_thresh = (near_dup_cosine - margin) if use_projection else near_dup_cosine

        for start in range(0, probed_test, _PROBE_CHUNK_SIZE):
            end = min(start + _PROBE_CHUNK_SIZE, probed_test)
            sim_block = P_te[start:end] @ P_tr.T
            for local_i in range(end - start):
                probe_i = start + local_i
                orig_te_i = int(te_idx[probe_i])
                if orig_te_i in exact_dup_indices:
                    continue
                row_sims = sim_block[local_i]
                cand_cols = np.flatnonzero(row_sims >= screen_thresh)
                if cand_cols.size == 0:
                    continue
                if not use_projection:
                    near_dup_count += 1
                    continue
                assert tr_norms is not None and te_norms is not None
                te_norm = float(te_norms[probe_i])
                if te_norm <= 1e-12:
                    continue
                row_te_slice = X_te_probe[probe_i : probe_i + 1]
                for cand_j in cand_cols:
                    tr_norm = float(tr_norms[cand_j])
                    if tr_norm <= 1e-12:
                        continue
                    exact_cos = _pair_dot(row_te_slice, X_tr_probe[cand_j : cand_j + 1]) / (te_norm * tr_norm)
                    if exact_cos >= near_dup_cosine:
                        near_dup_count += 1
                        break

    exact_vector_dup_count = len(exact_dup_indices)
    near_dup_pct = (100.0 * near_dup_count / probed_test) if probed_test > 0 else 0.0

    if id_overlap_count > 0 or exact_vector_dup_count > 0:
        severity = Severity.FAIL
    elif near_dup_count > 0:
        severity = Severity.FAIL if near_dup_pct >= 1.0 else Severity.WARN
    else:
        severity = Severity.PASS

    if severity == Severity.PASS:
        summary = (
            f"No duplicate IDs, exact row vectors, or near-duplicates "
            f"(cos >= {near_dup_cosine}) found across {n_train} train and {n_test} test cells."
        )
        remediation = "None required."
    else:
        summary = (
            f"Detected {id_overlap_count} overlapping IDs, {exact_vector_dup_count} exact duplicate "
            f"feature rows, and {near_dup_count} near-duplicate rows ({near_dup_pct:.2f}% of probed test cells, "
            f"cos >= {near_dup_cosine})."
        )
        remediation = (
            "Deduplicate barcodes/cells before splitting and ensure train/test indices are strictly disjoint."
        )

    return CheckResult(
        id="duplicate_ids_and_vectors",
        title="Duplicate IDs & Expression Vectors",
        severity=severity,
        summary=summary,
        metrics={
            "id_overlap_count": id_overlap_count,
            "sample_overlap_ids": overlap_ids[:10],
            "exact_vector_dup_count": exact_vector_dup_count,
            "near_dup_count": near_dup_count,
            "near_dup_pct": round(near_dup_pct, 4),
            "near_dup_threshold": near_dup_cosine,
            "probed_train_cells": probed_train,
            "probed_test_cells": probed_test,
            "n_train_cells": n_train,
            "n_test_cells": n_test,
        },
        remediation=remediation,
    )


def check_group_overlap_leakage(
    train_obs: pd.DataFrame,
    test_obs: pd.DataFrame,
    *,
    group_cols: Sequence[str] | None = None,
) -> CheckResult:
    """Detect donor, patient, embryo, slide, FOV, or batch group leakage between train and test splits."""
    explicit = group_cols is not None
    if explicit:
        requested = [str(col) for col in group_cols]
        missing = [
            col for col in requested if col not in train_obs.columns or col not in test_obs.columns
        ]
        if missing:
            return CheckResult(
                id="group_overlap_leakage",
                title="Group / Donor Overlap Leakage",
                severity=Severity.FAIL,
                summary=f"Requested group column(s) missing from train/test metadata: {missing}.",
                metrics={
                    "mode": "explicit",
                    "checked_cols": requested,
                    "missing_group_cols": missing,
                    "overlap_groups_count": 0,
                    "test_rows_in_leaked_groups_pct": 0.0,
                    "sample_overlap_groups": [],
                },
                remediation="Verify `group_cols` names match columns present in both train and test metadata.",
            )
        cols_to_check = requested
    else:
        tr_lower = {str(col).lower(): str(col) for col in train_obs.columns}
        te_lower = {str(col).lower(): str(col) for col in test_obs.columns}
        cols_to_check = []
        for candidate in AUTO_GROUP_CANDIDATES:
            if candidate in tr_lower and candidate in te_lower:
                col_name = tr_lower[candidate]
                if col_name not in cols_to_check and te_lower[candidate] == col_name:
                    cols_to_check.append(col_name)
                elif col_name not in cols_to_check:
                    # Case-insensitive column match where casing differs across files
                    cols_to_check.append(col_name)

    if not cols_to_check:
        return CheckResult(
            id="group_overlap_leakage",
            title="Group / Donor Overlap Leakage",
            severity=Severity.PASS,
            summary="No donor/sample/batch group columns specified or auto-detected for overlap checks.",
            metrics={
                "mode": "explicit" if explicit else "auto_detected",
                "checked_cols": [],
                "overlap_groups_count": 0,
                "test_rows_in_leaked_groups_pct": 0.0,
                "sample_overlap_groups": [],
                "per_column": {},
            },
            remediation="Specify `group_cols` explicitly if biological replicate identifiers use custom names.",
        )

    n_test = len(test_obs)
    leaked_any_mask = np.zeros(n_test, dtype=bool)
    total_overlap_groups = 0
    sample_overlaps: list[str] = []
    per_column: dict[str, dict[str, Any]] = {}

    te_lower_map = {str(col).lower(): str(col) for col in test_obs.columns}

    for col in cols_to_check:
        te_col = col if col in test_obs.columns else te_lower_map[col.lower()]
        tr_vals = set(train_obs[col].dropna().astype(str))
        te_series = test_obs[te_col]
        te_vals = set(te_series.dropna().astype(str))
        overlap = sorted(tr_vals & te_vals)

        if overlap:
            col_mask = (te_series.notna() & te_series.astype(str).isin(overlap)).to_numpy(dtype=bool)
            leaked_any_mask |= col_mask
            leaked_rows = int(col_mask.sum())
            leaked_pct = (100.0 * leaked_rows / n_test) if n_test > 0 else 0.0
            total_overlap_groups += len(overlap)
            for item in overlap:
                if item not in sample_overlaps and len(sample_overlaps) < 10:
                    sample_overlaps.append(item)
        else:
            leaked_rows = 0
            leaked_pct = 0.0

        per_column[col] = {
            "overlap_groups_count": len(overlap),
            "test_rows_in_leaked_groups": leaked_rows,
            "test_rows_in_leaked_groups_pct": round(leaked_pct, 4),
            "sample_overlap_groups": overlap[:10],
        }

    overall_leaked_pct = (100.0 * int(leaked_any_mask.sum()) / n_test) if n_test > 0 else 0.0

    if total_overlap_groups > 0:
        severity = Severity.FAIL if explicit else Severity.WARN
        mode_desc = "explicit group column(s)" if explicit else "auto-detected group column(s)"
        summary = (
            f"Found {total_overlap_groups} overlapping group value(s) across {mode_desc} "
            f"{cols_to_check}, affecting {overall_leaked_pct:.2f}% of test rows "
            f"(examples: {sample_overlaps[:5]})."
        )
        remediation = (
            f"Split strictly by group ({', '.join(cols_to_check)}) using GroupKFold or GroupShuffleSplit "
            "so no donor, sample, slide, or embryo spans train and test."
        )
    else:
        severity = Severity.PASS
        summary = f"Zero group overlap across {cols_to_check} ({n_test} test rows cleanly held out)."
        remediation = "None required."

    return CheckResult(
        id="group_overlap_leakage",
        title="Group / Donor Overlap Leakage",
        severity=severity,
        summary=summary,
        metrics={
            "mode": "explicit" if explicit else "auto_detected",
            "checked_cols": cols_to_check,
            "overlap_groups_count": total_overlap_groups,
            "test_rows_in_leaked_groups": int(leaked_any_mask.sum()),
            "test_rows_in_leaked_groups_pct": round(overall_leaked_pct, 4),
            "sample_overlap_groups": sample_overlaps,
            "per_column": per_column,
        },
        remediation=remediation,
    )


def check_spatial_proximity_leakage(
    train_coords: np.ndarray,
    test_coords: np.ndarray,
    *,
    max_spatial_cells: int = 50000,
    seed: int = 42,
) -> CheckResult:
    """Detect spatial interleaving or coordinate coincidence via deterministic cKDTree distances."""
    tr = np.asarray(train_coords, dtype=np.float64)
    te = np.asarray(test_coords, dtype=np.float64)

    if tr.ndim != 2 or te.ndim != 2 or tr.shape[1] != te.shape[1] or tr.shape[1] == 0:
        return CheckResult(
            id="spatial_proximity_leakage",
            title="Spatial Proximity Interleaving Leakage",
            severity=Severity.FAIL,
            summary=(
                f"Invalid spatial coordinate shapes: train={tr.shape}, test={te.shape}."
            ),
            metrics={"train_shape": list(tr.shape), "test_shape": list(te.shape)},
            remediation="Provide matching 2D (N, D) spatial coordinate arrays for train and test.",
        )

    tr_finite = tr[np.all(np.isfinite(tr), axis=1)]
    te_finite = te[np.all(np.isfinite(te), axis=1)]
    non_finite_count = (tr.shape[0] - tr_finite.shape[0]) + (te.shape[0] - te_finite.shape[0])

    if tr_finite.shape[0] < 2 or te_finite.shape[0] < 1:
        return CheckResult(
            id="spatial_proximity_leakage",
            title="Spatial Proximity Interleaving Leakage",
            severity=Severity.WARN,
            summary=(
                f"Insufficient finite spatial coordinates (train={tr_finite.shape[0]}, "
                f"test={te_finite.shape[0]}) for kNN spatial proximity test."
            ),
            metrics={
                "n_train_spatial": int(tr_finite.shape[0]),
                "n_test_spatial": int(te_finite.shape[0]),
                "non_finite_coord_count": int(non_finite_count),
            },
            remediation="Ensure at least 2 finite train coordinates and 1 finite test coordinate.",
        )

    rng = np.random.default_rng(seed)
    if tr_finite.shape[0] > max_spatial_cells:
        tr_idx = np.sort(rng.choice(tr_finite.shape[0], size=max_spatial_cells, replace=False))
        tr_sub = tr_finite[tr_idx]
    else:
        tr_sub = tr_finite

    if te_finite.shape[0] > max_spatial_cells:
        te_idx = np.sort(rng.choice(te_finite.shape[0], size=max_spatial_cells, replace=False))
        te_sub = te_finite[te_idx]
    else:
        te_sub = te_finite

    tree = cKDTree(tr_sub)
    tt_dists, _ = tree.query(tr_sub, k=2, workers=1)
    nn_tt = np.asarray(tt_dists[:, 1], dtype=np.float64)
    d_tt_raw = float(np.median(nn_tt))

    te_dists, _ = tree.query(te_sub, k=1, workers=1)
    nn_te = np.asarray(te_dists, dtype=np.float64)
    d_te_tr = float(np.median(nn_te))

    exact_coord_overlap = int(np.sum(nn_te <= 1e-12))
    exact_coord_overlap_frac = float(exact_coord_overlap / len(nn_te))

    # Guard against d_tt == 0.0 when stacked or rounded duplicate coordinates exist.
    if d_tt_raw > 1e-12:
        d_tt = d_tt_raw
    else:
        pos_tt = nn_tt[nn_tt > 1e-12]
        if pos_tt.size > 0:
            d_tt = float(np.min(pos_tt))
        else:
            unique_tr = np.unique(tr_sub, axis=0)
            if unique_tr.shape[0] >= 2:
                u_dists, _ = cKDTree(unique_tr).query(unique_tr, k=2, workers=1)
                u_pos = u_dists[:, 1][u_dists[:, 1] > 1e-12]
                d_tt = float(np.min(u_pos)) if u_pos.size > 0 else 0.0
            else:
                d_tt = 0.0

    interleaving_ratio = float(d_te_tr / max(d_tt, 1e-12))
    close_fraction = float(np.mean(nn_te <= 2.0 * d_tt))

    has_spatial_leakage = exact_coord_overlap > 0 or close_fraction >= 0.05

    if exact_coord_overlap > 0 or close_fraction >= 0.25 or non_finite_count > 0:
        severity = Severity.FAIL
    elif close_fraction >= 0.05:
        severity = Severity.WARN
    else:
        severity = Severity.PASS

    if severity == Severity.PASS:
        summary = (
            f"Spatial split is cleanly held out: interleaving_ratio={interleaving_ratio:.2f}, "
            f"close_fraction={close_fraction:.3f}, exact_coord_overlap=0."
        )
        remediation = "None required."
    elif non_finite_count > 0 and not has_spatial_leakage:
        summary = (
            f"NON_FINITE_SPATIAL_COORDS: detected {non_finite_count} non-finite spatial coordinate row(s) "
            f"(finite subset interleaving_ratio={interleaving_ratio:.2f}, close_fraction={close_fraction:.3f}, "
            f"exact_coord_overlap=0/{len(nn_te)})."
        )
        remediation = (
            "Remove or impute non-finite (NaN/Inf) spatial coordinates before splitting and auditing spatial proximity."
        )
    else:
        summary = (
            f"SPATIAL_INTERLEAVING_LEAKAGE: test cells lie within local training tissue spacing "
            f"(interleaving_ratio={interleaving_ratio:.2f}, close_fraction={close_fraction:.3f}, "
            f"exact_coord_overlap={exact_coord_overlap}/{len(nn_te)})."
        )
        remediation = (
            "Hold out contiguous spatial regions, FOVs, or tissue sections (plus a spatial buffer) "
            "instead of random cell splits inside the same slice."
        )
        if non_finite_count > 0:
            summary = (
                f"{summary[:-1]}; additionally detected {non_finite_count} "
                "non-finite spatial coordinate row(s)."
            )
            remediation = (
                f"{remediation[:-1]}, and remove or impute non-finite (NaN/Inf) spatial coordinates."
            )

    return CheckResult(
        id="spatial_proximity_leakage",
        title="Spatial Proximity Interleaving Leakage",
        severity=severity,
        summary=summary,
        metrics={
            "d_tt": d_tt,
            "d_tt_raw": d_tt_raw,
            "d_te_tr": d_te_tr,
            "interleaving_ratio": interleaving_ratio,
            "close_fraction": close_fraction,
            "exact_coord_overlap": exact_coord_overlap,
            "exact_coord_overlap_frac": exact_coord_overlap_frac,
            "non_finite_coord_count": int(non_finite_count),
            "n_train_spatial": int(tr_sub.shape[0]),
            "n_test_spatial": int(te_sub.shape[0]),
        },
        remediation=remediation,
    )


def _sparse_or_dense_col_moments(X: Any) -> tuple[np.ndarray, np.ndarray, bool]:
    """Return (col_mean, col_mean_sq, has_negative) without densifying sparse matrices."""
    if _is_sparse_matrix(X):
        X_f = X if np.issubdtype(X.dtype, np.floating) else X.astype(np.float64)
        has_neg = bool(np.any(X_f.data < 0.0)) if X_f.nnz > 0 else False
        col_mean = np.asarray(X_f.mean(axis=0), dtype=np.float64).ravel()
        col_mean_sq = np.asarray(X_f.power(2).mean(axis=0), dtype=np.float64).ravel()
        return col_mean, col_mean_sq, has_neg

    arr = np.asarray(X, dtype=np.float64)
    has_neg = bool(np.any(arr[np.isfinite(arr)] < 0.0)) if arr.size > 0 else False
    if np.all(np.isfinite(arr)):
        col_mean = np.mean(arr, axis=0)
        col_mean_sq = np.mean(arr ** 2, axis=0)
    else:
        n_cols = arr.shape[1]
        col_mean = np.zeros(n_cols, dtype=np.float64)
        col_mean_sq = np.zeros(n_cols, dtype=np.float64)
        for j in range(n_cols):
            col = arr[:, j]
            fin = col[np.isfinite(col)]
            if fin.size > 0:
                col_mean[j] = float(np.mean(fin))
                col_mean_sq[j] = float(np.mean(fin ** 2))
    return col_mean, col_mean_sq, has_neg


def _pearson_safe(x: np.ndarray, y: np.ndarray) -> float | None:
    """Compute Pearson correlation safely on finite entries without RuntimeWarnings."""
    valid = np.isfinite(x) & np.isfinite(y)
    if int(np.sum(valid)) < 2:
        return None
    xv = x[valid]
    yv = y[valid]
    xc = xv - np.mean(xv)
    yc = yv - np.mean(yv)
    norm_x = float(np.sqrt(np.sum(xc * xc)))
    norm_y = float(np.sqrt(np.sum(yc * yc)))
    if norm_x <= 1e-12 or norm_y <= 1e-12:
        if np.allclose(xv, yv, atol=1e-12, rtol=1e-12):
            return 1.0
        return None
    return float(np.sum(xc * yc) / (norm_x * norm_y))


def _check_presplit_scaling(
    X_tr: Any,
    X_te: Any,
    *,
    max_scale_features: int,
) -> dict[str, Any]:
    n_tr, n_cols_tr = int(X_tr.shape[0]), int(X_tr.shape[1])
    n_te, n_cols_te = int(X_te.shape[0]), int(X_te.shape[1])

    result: dict[str, Any] = {
        "has_negative_values": False,
        "presplit_scaling_detected": False,
        "severity": Severity.PASS,
        "global_z_fraction": 0.0,
        "median_abs_mean_train": None,
        "median_abs_mean_all": None,
        "median_std_err_train": None,
        "median_std_err_all": None,
    }

    if n_tr < 2 or n_te < 2 or n_cols_tr == 0 or n_cols_tr != n_cols_te:
        return result

    mean_tr, mean_sq_tr, neg_tr = _sparse_or_dense_col_moments(X_tr)
    mean_te, mean_sq_te, neg_te = _sparse_or_dense_col_moments(X_te)
    has_neg = neg_tr or neg_te
    result["has_negative_values"] = has_neg
    if not has_neg:
        return result

    n_all = n_tr + n_te
    mean_all = (n_tr * mean_tr + n_te * mean_te) / n_all
    mean_sq_all = (n_tr * mean_sq_tr + n_te * mean_sq_te) / n_all
    var_all = np.maximum(0.0, mean_sq_all - mean_all ** 2)
    var_tr = np.maximum(0.0, mean_sq_tr - mean_tr ** 2)

    finite_cols = np.isfinite(mean_all) & np.isfinite(var_all) & np.isfinite(mean_tr) & np.isfinite(var_tr)
    active_idx = np.flatnonzero(finite_cols & (var_all > 1e-12))
    if active_idx.size == 0:
        return result

    if active_idx.size > max_scale_features:
        # Deterministically pick highest-variance features up to max_scale_features
        order = np.argsort(-var_all[active_idx], kind="mergesort")
        active_idx = active_idx[order[:max_scale_features]]

    m_tr = mean_tr[active_idx]
    m_all = mean_all[active_idx]
    std_tr_0 = np.sqrt(var_tr[active_idx])
    std_all_0 = np.sqrt(var_all[active_idx])
    std_tr_1 = std_tr_0 * np.sqrt(n_tr / max(1, n_tr - 1))
    std_all_1 = std_all_0 * np.sqrt(n_all / max(1, n_all - 1))

    # Pick whichever ddof convention (0 for StandardScaler, 1 for scanpy.pp.scale) is closer to 1.0 on union
    err_all_0 = float(np.median(np.abs(std_all_0 - 1.0)))
    err_all_1 = float(np.median(np.abs(std_all_1 - 1.0)))
    if err_all_1 < err_all_0:
        std_all = std_all_1
        std_tr = std_tr_1
    else:
        std_all = std_all_0
        std_tr = std_tr_0

    global_z_mask = (np.abs(m_all) < 0.02) & (np.abs(std_all - 1.0) < 0.02)
    frac_global_z = float(np.mean(global_z_mask))

    med_abs_mean_tr = float(np.median(np.abs(m_tr)))
    med_abs_mean_all = float(np.median(np.abs(m_all)))
    med_std_err_tr = float(np.median(np.abs(std_tr - 1.0)))
    med_std_err_all = float(np.median(np.abs(std_all - 1.0)))

    mean_deviates = med_abs_mean_tr > max(1e-4, 2.0 * med_abs_mean_all)
    std_deviates = med_std_err_tr > max(1e-4, 2.0 * med_std_err_all)

    detected = frac_global_z >= 0.80 and (mean_deviates or std_deviates)
    severity = Severity.PASS
    if detected:
        severity = Severity.FAIL if (med_abs_mean_tr > 0.02 or med_std_err_tr > 0.02) else Severity.WARN

    result.update(
        {
            "presplit_scaling_detected": detected,
            "severity": severity,
            "global_z_fraction": round(frac_global_z, 4),
            "median_abs_mean_train": round(med_abs_mean_tr, 6),
            "median_abs_mean_all": round(med_abs_mean_all, 6),
            "median_std_err_train": round(med_std_err_tr, 6),
            "median_std_err_all": round(med_std_err_all, 6),
        }
    )
    return result


def _check_target_proxies(
    X_tr: Any,
    *,
    train_obs: pd.DataFrame | None,
    target_col: str | None,
    feature_cols: Sequence[str] | None,
) -> list[dict[str, Any]]:
    if target_col is None or train_obs is None or target_col not in train_obs.columns:
        return []

    target_series = train_obs[target_col]
    y_num = pd.to_numeric(target_series, errors="coerce").to_numpy(dtype=np.float64)
    y_is_numeric = int(np.sum(np.isfinite(y_num))) >= 2

    proxies: list[dict[str, Any]] = []
    seen_names: set[str] = set()

    # 1. Inspect columns inside train_obs
    candidate_obs_cols = (
        [str(c) for c in feature_cols if str(c) != target_col and str(c) in train_obs.columns]
        if feature_cols is not None
        else [str(c) for c in train_obs.columns if str(c) != target_col]
    )
    for col in candidate_obs_cols:
        if y_is_numeric and pd.api.types.is_numeric_dtype(train_obs[col]):
            x_num = pd.to_numeric(train_obs[col], errors="coerce").to_numpy(dtype=np.float64)
            r = _pearson_safe(x_num, y_num)
            if r is not None and abs(r) >= 0.999:
                proxies.append({"column": col, "source": "obs", "abs_pearson_r": round(abs(r), 6)})
                seen_names.add(col)
        elif not y_is_numeric:
            if train_obs[col].astype(str).equals(target_series.astype(str)):
                proxies.append({"column": col, "source": "obs", "abs_pearson_r": 1.0})
                seen_names.add(col)

    # 2. Inspect matrix columns of X_tr when aligned with train_obs rows
    if y_is_numeric and int(X_tr.shape[0]) == len(train_obs) and int(X_tr.shape[1]) > 0:
        n_cols = int(X_tr.shape[1])
        col_names = (
            [str(c) for c in feature_cols]
            if feature_cols is not None and len(feature_cols) == n_cols
            else [f"feature_{j}" for j in range(n_cols)]
        )
        if _is_sparse_matrix(X_tr):
            valid_rows = np.isfinite(y_num)
            y_v = y_num[valid_rows]
            if y_v.size >= 2:
                X_v = X_tr[valid_rows] if not np.all(valid_rows) else X_tr
                X_v_f = X_v if np.issubdtype(X_v.dtype, np.floating) else X_v.astype(np.float64)
                n_v = int(X_v_f.shape[0])
                mean_x = np.asarray(X_v_f.mean(axis=0), dtype=np.float64).ravel()
                mean_sq_x = np.asarray(X_v_f.power(2).mean(axis=0), dtype=np.float64).ravel()
                std_x = np.sqrt(np.maximum(0.0, mean_sq_x - mean_x ** 2))
                y_c = y_v - np.mean(y_v)
                y_norm = float(np.sqrt(np.sum(y_c * y_c)))
                if y_norm > 1e-12:
                    cov = np.asarray(X_v_f.T @ y_c, dtype=np.float64).ravel()
                    denom = np.sqrt(float(n_v)) * std_x * y_norm
                    valid_cols = np.isfinite(cov) & np.isfinite(denom) & (denom > 1e-12)
                    r_vals = np.zeros(n_cols, dtype=np.float64)
                    r_vals[valid_cols] = cov[valid_cols] / denom[valid_cols]
                    for j in np.flatnonzero(np.abs(r_vals) >= 0.999):
                        name = col_names[int(j)]
                        if name not in seen_names:
                            proxies.append(
                                {"column": name, "source": "X_matrix", "abs_pearson_r": round(float(abs(r_vals[j])), 6)}
                            )
                            seen_names.add(name)
        else:
            arr = np.asarray(X_tr, dtype=np.float64)
            for j in range(n_cols):
                name = col_names[j]
                if name in seen_names:
                    continue
                r = _pearson_safe(arr[:, j], y_num)
                if r is not None and abs(r) >= 0.999:
                    proxies.append({"column": name, "source": "X_matrix", "abs_pearson_r": round(abs(r), 6)})
                    seen_names.add(name)

    return proxies


def check_preprocessing_and_target_leakage(
    X_train: Any,
    X_test: Any,
    *,
    train_obs: pd.DataFrame | None = None,
    test_obs: pd.DataFrame | None = None,
    target_col: str | None = None,
    feature_cols: Sequence[str] | None = None,
    max_scale_features: int = 1000,
    seed: int = 42,
) -> CheckResult:
    """Detect pre-split global z-score scaling and high-correlation target-proxy feature columns."""
    del test_obs, seed  # Reserved for signature parity across suite checks.
    X_tr = _as_matrix(X_train)
    X_te = _as_matrix(X_test)

    scale_info = _check_presplit_scaling(X_tr, X_te, max_scale_features=max_scale_features)
    proxies = _check_target_proxies(
        X_tr,
        train_obs=train_obs,
        target_col=target_col,
        feature_cols=feature_cols,
    )

    flags: list[str] = []
    if scale_info["presplit_scaling_detected"]:
        flags.append("PRESPLIT_SCALING_LEAKAGE")
    if proxies:
        flags.append("TARGET_PROXY_LEAKAGE")

    scale_sev = scale_info["severity"]
    if proxies or scale_sev == Severity.FAIL:
        severity = Severity.FAIL
    elif scale_sev == Severity.WARN:
        severity = Severity.WARN
    else:
        severity = Severity.PASS

    parts: list[str] = []
    remediation_parts: list[str] = []
    if scale_info["presplit_scaling_detected"]:
        parts.append(
            f"PRESPLIT_SCALING_LEAKAGE: {100.0 * scale_info['global_z_fraction']:.1f}% of features have "
            f"union mean≈0 & std≈1 (|mean_all|_med={scale_info['median_abs_mean_all']:.4f}) while train "
            f"deviates (|mean_train|_med={scale_info['median_abs_mean_train']:.4f}, "
            f"|std_train-1|_med={scale_info['median_std_err_train']:.4f})."
        )
        remediation_parts.append(
            "Fit scaling/standardization (e.g. StandardScaler or sc.pp.scale) on X_train only, then transform X_test."
        )
    if proxies:
        proxy_desc = ", ".join(f"{p['column']} (|r|={p['abs_pearson_r']})" for p in proxies[:5])
        parts.append(f"TARGET_PROXY_LEAKAGE: feature(s) tightly track '{target_col}': {proxy_desc}.")
        remediation_parts.append(f"Remove target proxy column(s) derived from '{target_col}' from input features.")

    if not parts:
        summary = "No pre-split global z-scoring or target-proxy leakage detected."
        remediation = "None required."
    else:
        summary = " ".join(parts)
        remediation = " ".join(remediation_parts)

    return CheckResult(
        id="preprocessing_and_target_leakage",
        title="Preprocessing & Target Proxy Leakage",
        severity=severity,
        summary=summary,
        metrics={
            "flags": flags,
            "presplit_scaling_detected": scale_info["presplit_scaling_detected"],
            "has_negative_values": scale_info["has_negative_values"],
            "global_z_fraction": scale_info["global_z_fraction"],
            "median_abs_mean_train": scale_info["median_abs_mean_train"],
            "median_abs_mean_all": scale_info["median_abs_mean_all"],
            "median_std_err_train": scale_info["median_std_err_train"],
            "median_std_err_all": scale_info["median_std_err_all"],
            "target_col": target_col,
            "target_proxy_cols": proxies,
        },
        remediation=remediation,
    )


def _count_nonfinite(arr_or_sparse: Any) -> tuple[int, int]:
    """Count (nan_count, inf_count) without densifying sparse matrices."""
    if _is_sparse_matrix(arr_or_sparse):
        data = arr_or_sparse.data
        return int(np.isnan(data).sum()), int(np.isinf(data).sum())
    arr = np.asarray(arr_or_sparse)
    if not np.issubdtype(arr.dtype, np.number):
        return 0, 0
    return int(np.isnan(arr).sum()), int(np.isinf(arr).sum())


def _count_all_zero_axes(X: Any) -> tuple[int, int]:
    """Return (all_zero_rows, all_zero_cols) without densifying sparse matrices."""
    if int(X.shape[0]) == 0 or int(X.shape[1]) == 0:
        return int(X.shape[0]), int(X.shape[1])
    if _is_sparse_matrix(X):
        X_f = X if np.issubdtype(X.dtype, np.floating) else X.astype(np.float64)
        row_abs = np.asarray(abs(X_f).sum(axis=1), dtype=np.float64).ravel()
        col_abs = np.asarray(abs(X_f).sum(axis=0), dtype=np.float64).ravel()
        return int(np.sum(row_abs == 0.0)), int(np.sum(col_abs == 0.0))
    arr = np.asarray(X, dtype=np.float64)
    row_abs = np.sum(np.abs(np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)), axis=1)
    col_abs = np.sum(np.abs(np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)), axis=0)
    return int(np.sum(row_abs == 0.0)), int(np.sum(col_abs == 0.0))


def check_schema_and_matrix_integrity(
    X_train: Any,
    X_test: Any,
    *,
    train_var_names: Sequence[str] | None = None,
    test_var_names: Sequence[str] | None = None,
    y_true: Any = None,
    y_pred: Any = None,
) -> CheckResult:
    """Verify feature-panel order, var_names uniqueness, finite values, prediction shape, and zero rows/cols."""
    X_tr = _as_matrix(X_train)
    X_te = _as_matrix(X_test)

    fail_reasons: list[str] = []
    warn_reasons: list[str] = []

    if int(X_tr.shape[0]) == 0 or int(X_te.shape[0]) == 0 or int(X_tr.shape[1]) == 0 or int(X_te.shape[1]) == 0:
        fail_reasons.append(f"Empty matrix dimension(s): train={X_tr.shape}, test={X_te.shape}.")
    if int(X_tr.shape[1]) != int(X_te.shape[1]):
        fail_reasons.append(
            f"Train/test feature dimension mismatch: {X_tr.shape[1]} vs {X_te.shape[1]}."
        )

    dup_tr_vars = 0
    dup_te_vars = 0
    var_order_mismatch = False
    if train_var_names is not None:
        tr_vars = [str(v) for v in train_var_names]
        dup_tr_vars = len(tr_vars) - len(set(tr_vars))
        if dup_tr_vars > 0:
            fail_reasons.append(f"train_var_names contains {dup_tr_vars} duplicate name(s).")
        if len(tr_vars) != int(X_tr.shape[1]):
            fail_reasons.append(
                f"train_var_names length ({len(tr_vars)}) != X_train columns ({X_tr.shape[1]})."
            )
    else:
        tr_vars = None

    if test_var_names is not None:
        te_vars = [str(v) for v in test_var_names]
        dup_te_vars = len(te_vars) - len(set(te_vars))
        if dup_te_vars > 0:
            fail_reasons.append(f"test_var_names contains {dup_te_vars} duplicate name(s).")
        if len(te_vars) != int(X_te.shape[1]):
            fail_reasons.append(
                f"test_var_names length ({len(te_vars)}) != X_test columns ({X_te.shape[1]})."
            )
    else:
        te_vars = None

    if tr_vars is not None and te_vars is not None and tr_vars != te_vars:
        var_order_mismatch = True
        fail_reasons.append("Train and test feature/gene names or ordering do not match.")

    tr_nan, tr_inf = _count_nonfinite(X_tr)
    te_nan, te_inf = _count_nonfinite(X_te)
    y_nan = 0
    y_inf = 0
    if y_true is not None:
        n1, i1 = _count_nonfinite(y_true)
        y_nan += n1
        y_inf += i1
    if y_pred is not None:
        n2, i2 = _count_nonfinite(y_pred)
        y_nan += n2
        y_inf += i2

    total_nan = tr_nan + te_nan + y_nan
    total_inf = tr_inf + te_inf + y_inf
    if total_nan > 0 or total_inf > 0:
        fail_reasons.append(f"Non-finite values detected: NaN={total_nan}, Inf={total_inf}.")

    pred_shape_mismatch = False
    yt_shape = tuple(y_true.shape) if hasattr(y_true, "shape") else (tuple(np.shape(y_true)) if y_true is not None else ())
    yp_shape = tuple(y_pred.shape) if hasattr(y_pred, "shape") else (tuple(np.shape(y_pred)) if y_pred is not None else ())
    if y_true is not None and y_pred is not None:
        if yt_shape != yp_shape:
            pred_shape_mismatch = True
            fail_reasons.append(f"Prediction shape mismatch: y_true={yt_shape} vs y_pred={yp_shape}.")
    if y_true is not None and (not yt_shape or int(yt_shape[0]) != int(X_te.shape[0])):
        pred_shape_mismatch = True
        fail_reasons.append(
            f"y_true row count ({yt_shape[0] if yt_shape else 0}) != X_test row count ({X_te.shape[0]})."
        )
    if y_pred is not None and (not yp_shape or int(yp_shape[0]) != int(X_te.shape[0])):
        pred_shape_mismatch = True
        fail_reasons.append(
            f"y_pred row count ({yp_shape[0] if yp_shape else 0}) != X_test row count ({X_te.shape[0]})."
        )

    zero_tr_cells, zero_tr_genes = _count_all_zero_axes(X_tr)
    zero_te_cells, zero_te_genes = _count_all_zero_axes(X_te)
    all_zero_cells_count = zero_tr_cells + zero_te_cells
    all_zero_genes_count = zero_tr_genes + zero_te_genes
    if all_zero_cells_count > 0 or all_zero_genes_count > 0:
        warn_reasons.append(
            f"All-zero entries detected: cells={all_zero_cells_count}, genes/features={all_zero_genes_count}."
        )

    if fail_reasons:
        severity = Severity.FAIL
        summary = " ".join(fail_reasons + warn_reasons)
        remediation = (
            "Align gene/feature panels across splits, deduplicate var_names, impute or drop NaN/Inf values, "
            "and verify prediction array shapes."
        )
    elif warn_reasons:
        severity = Severity.WARN
        summary = " ".join(warn_reasons)
        remediation = "Consider filtering empty all-zero cells and unexpressed genes before modeling."
    else:
        severity = Severity.PASS
        summary = (
            f"Schema and matrices valid: train={X_tr.shape}, test={X_te.shape}, "
            "finite values, aligned features, and zero empty cells/genes."
        )
        remediation = "None required."

    return CheckResult(
        id="schema_and_matrix_integrity",
        title="Schema & Matrix Integrity",
        severity=severity,
        summary=summary,
        metrics={
            "train_shape": list(X_tr.shape),
            "test_shape": list(X_te.shape),
            "duplicate_train_var_names": dup_tr_vars,
            "duplicate_test_var_names": dup_te_vars,
            "var_names_mismatch": var_order_mismatch,
            "nan_count": total_nan,
            "inf_count": total_inf,
            "prediction_shape_mismatch": pred_shape_mismatch,
            "all_zero_cells_count": all_zero_cells_count,
            "all_zero_genes_count": all_zero_genes_count,
        },
        remediation=remediation,
    )


def run_leakage_suite(
    *,
    X_train: Any,
    X_test: Any,
    train_obs: pd.DataFrame,
    test_obs: pd.DataFrame,
    train_ids: Sequence[str],
    test_ids: Sequence[str],
    train_var_names: Sequence[str] | None = None,
    test_var_names: Sequence[str] | None = None,
    group_cols: Sequence[str] | None = None,
    train_coords: np.ndarray | None = None,
    test_coords: np.ndarray | None = None,
    target_col: str | None = None,
    feature_cols: Sequence[str] | None = None,
    y_true: Any = None,
    y_pred: Any = None,
    seed: int = 42,
) -> list[CheckResult]:
    """Run all deterministic leakage and schema integrity detectors across train and test splits."""
    checks: list[CheckResult] = [
        check_duplicate_ids_and_vectors(
            train_ids,
            test_ids,
            X_train,
            X_test,
            seed=seed,
        ),
        check_group_overlap_leakage(
            train_obs,
            test_obs,
            group_cols=group_cols,
        ),
    ]

    if train_coords is not None and test_coords is not None:
        checks.append(
            check_spatial_proximity_leakage(
                train_coords,
                test_coords,
                seed=seed,
            )
        )
    elif train_coords is not None or test_coords is not None:
        checks.append(
            CheckResult(
                id="spatial_proximity_leakage",
                title="Spatial Proximity Interleaving Leakage",
                severity=Severity.WARN,
                summary="Spatial coordinates provided for only one split; spatial leakage check skipped.",
                metrics={"train_coords_present": train_coords is not None, "test_coords_present": test_coords is not None},
                remediation="Provide spatial coordinates for both train and test splits to verify spatial separation.",
            )
        )

    checks.append(
        check_preprocessing_and_target_leakage(
            X_train,
            X_test,
            train_obs=train_obs,
            test_obs=test_obs,
            target_col=target_col,
            feature_cols=feature_cols,
            seed=seed,
        )
    )
    checks.append(
        check_schema_and_matrix_integrity(
            X_train,
            X_test,
            train_var_names=train_var_names,
            test_var_names=test_var_names,
            y_true=y_true,
            y_pred=y_pred,
        )
    )
    return checks
