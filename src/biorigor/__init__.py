"""biorigor: deterministic experimental rigor, leakage, placebo, and citation auditor."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp

from biorigor.citations import audit_citations
from biorigor.io import (
    DataLoadError,
    compute_overall_verdict,
    load_anndata,
    load_table,
    split_anndata,
    split_dataframe,
)
from biorigor.leakage import run_leakage_suite
from biorigor.placebo import audit_placebo
from biorigor.types import (
    AuditReport,
    CheckResult,
    CitationCheck,
    GateConfig,
    GateVerdict,
    PairedGateResult,
    PlaceboSummary,
    Severity,
    SpatialPlaceboCheck,
)

__version__ = "0.1.0"


def _is_finite_matrix(mat: Any) -> bool:
    """Check matrix finiteness without densifying sparse matrices."""
    if sp.issparse(mat):
        return bool(np.all(np.isfinite(mat.data)))
    arr = np.asarray(mat)
    if not np.issubdtype(arr.dtype, np.number):
        return False
    return bool(np.all(np.isfinite(arr)))


def _shape_of(x: Any) -> tuple[int, ...]:
    return tuple(x.shape) if hasattr(x, "shape") else tuple(np.shape(x))


def _same_shape(a: Any, b: Any) -> bool:
    return _shape_of(a) == _shape_of(b)


def _evaluate_placebo_with_guard(
    y_true: Any,
    y_pred: Any,
    y_baseline: Any,
    *,
    leakage_checks: list[CheckResult],
    coords: np.ndarray | None,
    strata: np.ndarray | None,
    draw_groups: np.ndarray | None,
    metric: str | Callable[..., Any],
    axis: str | None,
    config: GateConfig | None,
    seed: int,
) -> tuple[PairedGateResult | None, str | None]:
    """Validate placebo input shapes/finiteness, appending a FAIL CheckResult if skipped."""
    if y_pred is None or y_true is None:
        return None, None

    shape_issues: list[str] = []
    if not _same_shape(y_true, y_pred):
        shape_issues.append(f"y_true {_shape_of(y_true)} != y_pred {_shape_of(y_pred)}")
    if y_baseline is not None and not _same_shape(y_true, y_baseline):
        shape_issues.append(f"y_true {_shape_of(y_true)} != y_baseline {_shape_of(y_baseline)}")

    nonfinite_inputs: list[str] = []
    if not _is_finite_matrix(y_true):
        nonfinite_inputs.append("y_true")
    if not _is_finite_matrix(y_pred):
        nonfinite_inputs.append("y_pred")
    if y_baseline is not None and not _is_finite_matrix(y_baseline):
        nonfinite_inputs.append("y_baseline")

    if shape_issues or nonfinite_inputs:
        reasons: list[str] = []
        if shape_issues:
            reasons.append("shape mismatch (" + "; ".join(shape_issues) + ")")
        if nonfinite_inputs:
            reasons.append("non-finite (NaN/Inf) values in " + ", ".join(nonfinite_inputs))
        reason_str = "Skipped placebo gate due to " + " and ".join(reasons) + "."
        leakage_checks.append(
            CheckResult(
                id="placebo_input_integrity",
                title="Placebo Input Matrix Integrity",
                severity=Severity.FAIL,
                summary=reason_str,
                metrics={
                    "shape_issues": shape_issues,
                    "nonfinite_inputs": nonfinite_inputs,
                },
                remediation=(
                    "Ensure y_true, y_pred, and y_baseline (if provided) have identical shapes "
                    "and contain only finite numeric values (no NaN or Inf)."
                ),
            )
        )
        return None, reason_str

    result = audit_placebo(
        y_true,
        y_pred,
        y_baseline,
        coords=coords,
        strata=strata,
        draw_groups=draw_groups,
        metric=metric,
        axis=axis,
        config=config,
        seed=seed,
    )
    return result, None


def _extract_anndata_layer_or_obsm(
    adata: Any,
    *,
    layer_name: str | None,
    obsm_name: str | None,
    role: str,
) -> Any:
    if layer_name is not None and obsm_name is not None:
        raise DataLoadError(f"Specify at most one of {role}_layer or {role}_obsm.")
    if layer_name is not None:
        if layer_name not in adata.layers:
            raise DataLoadError(
                f"{role}_layer '{layer_name}' not found in adata.layers: {list(adata.layers.keys())}."
            )
        return adata.layers[layer_name]
    if obsm_name is not None:
        if obsm_name not in adata.obsm:
            raise DataLoadError(
                f"{role}_obsm '{obsm_name}' not found in adata.obsm: {list(adata.obsm.keys())}."
            )
        return adata.obsm[obsm_name]
    return None


def audit_anndata(
    adata: Any,
    *,
    adata_test: Any | None = None,
    split_col: str | None = None,
    group_cols: Sequence[str] | None = None,
    spatial_key: str | None = "spatial",
    pred_layer: str | None = None,
    baseline_layer: str | None = None,
    true_layer: str | None = None,
    pred_obsm: str | None = None,
    baseline_obsm: str | None = None,
    strata_col: str | None = None,
    draw_group_col: str | None = None,
    metric: str | Callable[..., Any] = "pearson_r",
    axis: str | None = None,
    config: GateConfig | None = None,
    title: str = "AnnData Experimental Rigor Audit",
    seed: int = 42,
) -> AuditReport:
    """Audit an AnnData object (or `.h5ad` path) for leakage, schema, and placebo rigor."""
    loaded_primary = load_anndata(adata) if isinstance(adata, (str, Path)) else adata
    loaded_test = load_anndata(adata_test) if isinstance(adata_test, (str, Path)) else adata_test

    adata_tr, adata_te = split_anndata(
        loaded_primary,
        adata_test=loaded_test,
        split_col=split_col,
    )

    train_coords: np.ndarray | None = None
    test_coords: np.ndarray | None = None
    if spatial_key is not None:
        has_tr = spatial_key in adata_tr.obsm
        has_te = spatial_key in adata_te.obsm
        if spatial_key != "spatial" and not has_tr and not has_te:
            raise DataLoadError(
                f"spatial_key '{spatial_key}' not found in adata.obsm: {list(adata_tr.obsm.keys())}."
            )
        if has_tr:
            train_coords = np.asarray(adata_tr.obsm[spatial_key], dtype=np.float64)
        if has_te:
            test_coords = np.asarray(adata_te.obsm[spatial_key], dtype=np.float64)

    y_pred = _extract_anndata_layer_or_obsm(
        adata_te, layer_name=pred_layer, obsm_name=pred_obsm, role="pred"
    )
    y_baseline = _extract_anndata_layer_or_obsm(
        adata_te, layer_name=baseline_layer, obsm_name=baseline_obsm, role="baseline"
    )

    y_true: Any = None
    if y_pred is not None:
        if true_layer is not None:
            if true_layer not in adata_te.layers:
                raise DataLoadError(
                    f"true_layer '{true_layer}' not found in test adata.layers: {list(adata_te.layers.keys())}."
                )
            y_true = adata_te.layers[true_layer]
        else:
            y_true = adata_te.X

    strata: np.ndarray | None = None
    if strata_col is not None:
        if strata_col not in adata_te.obs.columns:
            raise DataLoadError(
                f"strata_col '{strata_col}' not found in test adata.obs columns."
            )
        strata = adata_te.obs[strata_col].to_numpy()

    draw_groups: np.ndarray | None = None
    if draw_group_col is not None:
        if draw_group_col not in adata_te.obs.columns:
            raise DataLoadError(
                f"draw_group_col '{draw_group_col}' not found in test adata.obs columns."
            )
        draw_groups = adata_te.obs[draw_group_col].to_numpy()

    leakage_checks = run_leakage_suite(
        X_train=adata_tr.X,
        X_test=adata_te.X,
        train_obs=adata_tr.obs,
        test_obs=adata_te.obs,
        train_ids=[str(x) for x in adata_tr.obs_names],
        test_ids=[str(x) for x in adata_te.obs_names],
        train_var_names=[str(x) for x in adata_tr.var_names],
        test_var_names=[str(x) for x in adata_te.var_names],
        group_cols=group_cols,
        train_coords=train_coords,
        test_coords=test_coords,
        y_true=y_true,
        y_pred=y_pred,
        seed=seed,
    )

    placebo_result, placebo_skipped_reason = _evaluate_placebo_with_guard(
        y_true,
        y_pred,
        y_baseline,
        leakage_checks=leakage_checks,
        coords=test_coords,
        strata=strata,
        draw_groups=draw_groups,
        metric=metric,
        axis=axis,
        config=config,
        seed=seed,
    )

    overall_verdict = compute_overall_verdict(leakage_checks, placebo_result, [])
    metadata: dict[str, Any] = {
        "modality": "anndata",
        "n_train_cells": int(adata_tr.n_obs),
        "n_test_cells": int(adata_te.n_obs),
        "n_features_train": int(adata_tr.n_vars),
        "n_features_test": int(adata_te.n_vars),
        "sparse_train_X": bool(sp.issparse(adata_tr.X)),
        "sparse_test_X": bool(sp.issparse(adata_te.X)),
        "split_col": split_col,
        "group_cols": list(group_cols) if group_cols is not None else None,
        "spatial_key": spatial_key if (train_coords is not None or test_coords is not None) else None,
        "seed": seed,
    }
    if placebo_skipped_reason is not None:
        metadata["placebo_skipped_reason"] = placebo_skipped_reason

    return AuditReport(
        title=title,
        overall_verdict=overall_verdict,
        leakage_checks=leakage_checks,
        placebo_result=placebo_result,
        citation_results=[],
        metadata=metadata,
    )


def _extract_table_ids(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    id_col: str | None,
    explicit_split: bool,
) -> tuple[list[str], list[str]]:
    if id_col is not None:
        if id_col not in train_df.columns or id_col not in test_df.columns:
            raise DataLoadError(
                f"id_col '{id_col}' must exist in both train and test DataFrames."
            )
        return train_df[id_col].astype(str).tolist(), test_df[id_col].astype(str).tolist()

    if not explicit_split and not isinstance(train_df.index, pd.RangeIndex):
        return train_df.index.astype(str).tolist(), test_df.index.astype(str).tolist()

    return (
        [f"train_row_{i}" for i in range(len(train_df))],
        [f"test_row_{i}" for i in range(len(test_df))],
    )


def _extract_table_coords(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    coord_cols: Sequence[str] | None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    if coord_cols is None:
        return None, None
    cols = [str(c) for c in coord_cols]
    if not cols:
        raise DataLoadError("coord_cols cannot be empty when specified.")
    missing_tr = [c for c in cols if c not in train_df.columns]
    missing_te = [c for c in cols if c not in test_df.columns]
    if missing_tr or missing_te:
        raise DataLoadError(
            f"coord_cols missing from DataFrame(s): train={missing_tr}, test={missing_te}."
        )
    try:
        tr_coords = train_df[cols].apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float64)
        te_coords = test_df[cols].apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise DataLoadError(f"coord_cols {cols} must contain numeric values: {exc}") from exc
    return tr_coords, te_coords


def audit_table(
    df: pd.DataFrame | str | Path,
    *,
    df_test: pd.DataFrame | str | Path | None = None,
    split_col: str | None = None,
    id_col: str | None = None,
    group_cols: Sequence[str] | None = None,
    coord_cols: Sequence[str] | None = None,
    feature_cols: Sequence[str] | None = None,
    target_col: str | None = None,
    pred_col: str | None = None,
    baseline_col: str | None = None,
    strata_col: str | None = None,
    draw_group_col: str | None = None,
    metric: str | Callable[..., Any] = "pearson_r",
    config: GateConfig | None = None,
    title: str = "Tabular Experimental Rigor Audit",
    seed: int = 42,
) -> AuditReport:
    """Audit a tabular dataset (DataFrame or CSV/TSV/Parquet path) for leakage and placebo rigor."""
    loaded_primary = load_table(df) if isinstance(df, (str, Path)) else df
    if not isinstance(loaded_primary, pd.DataFrame):
        raise DataLoadError(
            f"Expected pandas DataFrame or table path, got {type(loaded_primary).__name__}."
        )
    loaded_test: pd.DataFrame | None = None
    if df_test is not None:
        loaded_test = load_table(df_test) if isinstance(df_test, (str, Path)) else df_test
        if not isinstance(loaded_test, pd.DataFrame):
            raise DataLoadError(
                f"Expected pandas DataFrame or table path for df_test, got {type(loaded_test).__name__}."
            )

    train_df, test_df = split_dataframe(
        loaded_primary,
        df_test=loaded_test,
        split_col=split_col,
    )

    train_ids, test_ids = _extract_table_ids(
        train_df,
        test_df,
        id_col=id_col,
        explicit_split=(df_test is not None),
    )
    train_coords, test_coords = _extract_table_coords(train_df, test_df, coord_cols)

    if feature_cols is not None:
        req_feats = [str(c) for c in feature_cols]
        if not req_feats:
            raise DataLoadError("feature_cols cannot be empty when specified.")
        missing_tr = [c for c in req_feats if c not in train_df.columns]
        missing_te = [c for c in req_feats if c not in test_df.columns]
        if missing_tr or missing_te:
            raise DataLoadError(
                f"feature_cols missing from DataFrame(s): train={missing_tr}, test={missing_te}."
            )
        tr_cols = req_feats
        te_cols = req_feats
    else:
        exclude = {
            c
            for c in (
                split_col,
                id_col,
                target_col,
                pred_col,
                baseline_col,
                strata_col,
                draw_group_col,
            )
            if c is not None
        }
        if group_cols is not None:
            exclude.update(str(c) for c in group_cols)
        if coord_cols is not None:
            exclude.update(str(c) for c in coord_cols)
        tr_cols = [
            str(c)
            for c in train_df.select_dtypes(include=[np.number, "bool"]).columns
            if str(c) not in exclude
        ]
        te_cols = [
            str(c)
            for c in test_df.select_dtypes(include=[np.number, "bool"]).columns
            if str(c) not in exclude
        ]
        if not tr_cols or not te_cols:
            raise DataLoadError(
                "No numeric feature columns found in table. Provide numeric feature_cols or check input schema."
            )

    try:
        X_train = train_df[tr_cols].apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float64)
        X_test = test_df[te_cols].apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise DataLoadError(f"Feature columns must contain numeric values: {exc}") from exc

    y_true: np.ndarray | None = None
    y_pred: np.ndarray | None = None
    y_baseline: np.ndarray | None = None
    if pred_col is not None:
        if target_col is None:
            raise DataLoadError("target_col must be provided when pred_col is specified.")
        if target_col not in test_df.columns:
            raise DataLoadError(f"target_col '{target_col}' not found in test DataFrame.")
        if pred_col not in test_df.columns:
            raise DataLoadError(f"pred_col '{pred_col}' not found in test DataFrame.")
        try:
            y_true = pd.to_numeric(test_df[target_col], errors="raise").to_numpy(dtype=np.float64)
            y_pred = pd.to_numeric(test_df[pred_col], errors="raise").to_numpy(dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise DataLoadError(f"target_col/pred_col must contain numeric values: {exc}") from exc
        if baseline_col is not None:
            if baseline_col not in test_df.columns:
                raise DataLoadError(f"baseline_col '{baseline_col}' not found in test DataFrame.")
            try:
                y_baseline = pd.to_numeric(test_df[baseline_col], errors="raise").to_numpy(
                    dtype=np.float64
                )
            except (TypeError, ValueError) as exc:
                raise DataLoadError(f"baseline_col must contain numeric values: {exc}") from exc

    strata: np.ndarray | None = None
    if strata_col is not None:
        if strata_col not in test_df.columns:
            raise DataLoadError(f"strata_col '{strata_col}' not found in test DataFrame.")
        strata = test_df[strata_col].to_numpy()

    draw_groups: np.ndarray | None = None
    if draw_group_col is not None:
        if draw_group_col not in test_df.columns:
            raise DataLoadError(f"draw_group_col '{draw_group_col}' not found in test DataFrame.")
        draw_groups = test_df[draw_group_col].to_numpy()

    leakage_checks = run_leakage_suite(
        X_train=X_train,
        X_test=X_test,
        train_obs=train_df,
        test_obs=test_df,
        train_ids=train_ids,
        test_ids=test_ids,
        train_var_names=tr_cols,
        test_var_names=te_cols,
        group_cols=group_cols,
        train_coords=train_coords,
        test_coords=test_coords,
        target_col=target_col,
        feature_cols=tr_cols if tr_cols == te_cols else None,
        y_true=y_true,
        y_pred=y_pred,
        seed=seed,
    )

    placebo_result, placebo_skipped_reason = _evaluate_placebo_with_guard(
        y_true,
        y_pred,
        y_baseline,
        leakage_checks=leakage_checks,
        coords=test_coords,
        strata=strata,
        draw_groups=draw_groups,
        metric=metric,
        axis=None,
        config=config,
        seed=seed,
    )

    overall_verdict = compute_overall_verdict(leakage_checks, placebo_result, [])
    metadata: dict[str, Any] = {
        "modality": "table",
        "n_train_rows": int(len(train_df)),
        "n_test_rows": int(len(test_df)),
        "n_features_train": int(len(tr_cols)),
        "n_features_test": int(len(te_cols)),
        "split_col": split_col,
        "group_cols": list(group_cols) if group_cols is not None else None,
        "coord_cols": list(coord_cols) if coord_cols is not None else None,
        "seed": seed,
    }
    if placebo_skipped_reason is not None:
        metadata["placebo_skipped_reason"] = placebo_skipped_reason

    return AuditReport(
        title=title,
        overall_verdict=overall_verdict,
        leakage_checks=leakage_checks,
        placebo_result=placebo_result,
        citation_results=[],
        metadata=metadata,
    )


from biorigor import cli, demos, report  # noqa: E402

__all__ = [
    "AuditReport",
    "CheckResult",
    "CitationCheck",
    "DataLoadError",
    "GateConfig",
    "GateVerdict",
    "PairedGateResult",
    "PlaceboSummary",
    "Severity",
    "SpatialPlaceboCheck",
    "__version__",
    "audit_anndata",
    "audit_citations",
    "audit_placebo",
    "audit_table",
    "cli",
    "compute_overall_verdict",
    "demos",
    "load_anndata",
    "load_table",
    "report",
    "split_anndata",
    "split_dataframe",
]
