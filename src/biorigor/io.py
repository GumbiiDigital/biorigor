from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from biorigor.types import (
    CheckResult,
    CitationCheck,
    GateVerdict,
    PairedGateResult,
    Severity,
)

_TABLE_EXTENSIONS = {".csv", ".tsv", ".parquet"}


class DataLoadError(ValueError):
    """Raised when an input dataset fails safety, schema, or split guards."""


def _validate_existing_file(path: str | Path, max_bytes: int) -> Path:
    file_path = Path(path)
    if not file_path.exists() or not file_path.is_file():
        raise DataLoadError(f"File not found: {file_path}")
    size_bytes = file_path.stat().st_size
    if size_bytes > max_bytes:
        raise DataLoadError(
            f"File '{file_path.name}' is {size_bytes:,} bytes, exceeding max_bytes={max_bytes:,}."
        )
    return file_path


def load_table(
    path: str | Path,
    *,
    max_bytes: int = 50_000_000,
    max_rows: int = 100_000,
) -> pd.DataFrame:
    """Load a bounded CSV, TSV, or Parquet file into a DataFrame safely."""
    file_path = _validate_existing_file(path, max_bytes)
    ext = file_path.suffix.lower()
    if ext not in _TABLE_EXTENSIONS:
        raise DataLoadError(
            f"Unsupported table extension '{file_path.suffix}'. "
            f"Supported extensions: {', '.join(sorted(_TABLE_EXTENSIONS))}."
        )

    try:
        if ext in {".csv", ".tsv"}:
            sep = "," if ext == ".csv" else "\t"
            df = pd.read_csv(file_path, sep=sep, nrows=max_rows + 1)
            if len(df) > max_rows:
                raise DataLoadError(
                    f"Table '{file_path.name}' exceeds max_rows={max_rows:,}."
                )
            return df

        try:
            import pyarrow.parquet as pq
        except ImportError:
            pq = None

        if pq is not None:
            num_rows = pq.ParquetFile(file_path).metadata.num_rows
            if num_rows > max_rows:
                raise DataLoadError(
                    f"Table '{file_path.name}' has {num_rows:,} rows, exceeding max_rows={max_rows:,}."
                )

        df = pd.read_parquet(file_path)
        if len(df) > max_rows:
            raise DataLoadError(
                f"Table '{file_path.name}' has {len(df):,} rows, exceeding max_rows={max_rows:,}."
            )
        return df
    except DataLoadError:
        raise
    except (OSError, ValueError, pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
        raise DataLoadError(f"Failed to load table '{file_path.name}': {exc}") from exc


def load_anndata(
    path: str | Path,
    *,
    max_bytes: int = 50_000_000,
    max_cells: int = 100_000,
) -> Any:
    """Load a bounded `.h5ad` file while preserving sparse `adata.X` matrices."""
    try:
        import anndata as ad
    except ImportError as exc:
        raise ImportError(
            "anndata is required to load .h5ad files. Install it with: pip install biorigor[anndata]"
        ) from exc

    file_path = _validate_existing_file(path, max_bytes)
    if file_path.suffix.lower() != ".h5ad":
        raise DataLoadError(
            f"Unsupported AnnData extension '{file_path.suffix}'. Expected '.h5ad'."
        )

    try:
        # Inspect cell count in backed mode before reading X into memory.
        backed = ad.read_h5ad(file_path, backed="r")
        try:
            n_obs = int(backed.n_obs)
        finally:
            backed.file.close()

        if n_obs > max_cells:
            raise DataLoadError(
                f"AnnData '{file_path.name}' has {n_obs:,} cells, exceeding max_cells={max_cells:,}."
            )
        return ad.read_h5ad(file_path)
    except DataLoadError:
        raise
    except (OSError, KeyError, ValueError, RuntimeError) as exc:
        raise DataLoadError(f"Failed to load AnnData '{file_path.name}': {exc}") from exc


def _build_split_masks(
    series: pd.Series,
    *,
    split_col: str,
    train_values: tuple[str, ...],
    test_values: tuple[str, ...],
) -> tuple[np.ndarray, np.ndarray]:
    normalized = series.astype("string").fillna("").str.strip().str.lower()
    train_set = {v.strip().lower() for v in train_values}
    test_set = {v.strip().lower() for v in test_values}

    train_mask = normalized.isin(train_set).to_numpy(dtype=bool)
    test_mask = normalized.isin(test_set).to_numpy(dtype=bool)

    if not train_mask.any() or not test_mask.any():
        seen = sorted({val for val in normalized.tolist() if val})[:10]
        raise DataLoadError(
            f"Split column '{split_col}' produced {int(train_mask.sum())} train rows and "
            f"{int(test_mask.sum())} test rows (both must be non-empty). Observed values: {seen}."
        )
    return train_mask, test_mask


def split_dataframe(
    df: pd.DataFrame,
    *,
    df_test: pd.DataFrame | None = None,
    split_col: str | None = None,
    train_values: tuple[str, ...] = ("train", "tr", "fit"),
    test_values: tuple[str, ...] = ("test", "val", "validation", "holdout", "eval"),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a DataFrame by `split_col` or validate an explicit `(df, df_test)` pair."""
    if df_test is not None:
        if df.empty or df_test.empty:
            raise DataLoadError("Both train and test DataFrames must be non-empty.")
        return df.copy(), df_test.copy()

    if split_col is None:
        raise DataLoadError(
            "Either df_test or split_col must be provided to split the DataFrame."
        )
    if split_col not in df.columns:
        raise DataLoadError(
            f"split_col '{split_col}' not found in DataFrame columns: {list(df.columns)}."
        )

    train_mask, test_mask = _build_split_masks(
        df[split_col],
        split_col=split_col,
        train_values=train_values,
        test_values=test_values,
    )
    return df.loc[train_mask].copy(), df.loc[test_mask].copy()


def split_anndata(
    adata: Any,
    *,
    adata_test: Any | None = None,
    split_col: str | None = None,
    train_values: tuple[str, ...] = ("train", "tr", "fit"),
    test_values: tuple[str, ...] = ("test", "val", "validation", "holdout", "eval"),
) -> tuple[Any, Any]:
    """Split an AnnData by `obs[split_col]` or validate `(adata, adata_test)` without densifying."""
    if adata_test is not None:
        if int(adata.n_obs) == 0 or int(adata_test.n_obs) == 0:
            raise DataLoadError("Both train and test AnnData objects must be non-empty.")
        return adata, adata_test

    if split_col is None:
        raise DataLoadError(
            "Either adata_test or split_col must be provided to split AnnData."
        )
    if split_col not in adata.obs.columns:
        raise DataLoadError(
            f"split_col '{split_col}' not found in adata.obs columns: {list(adata.obs.columns)}."
        )

    train_mask, test_mask = _build_split_masks(
        adata.obs[split_col],
        split_col=split_col,
        train_values=train_values,
        test_values=test_values,
    )
    return adata[train_mask].copy(), adata[test_mask].copy()


def compute_overall_verdict(
    leakage_checks: Sequence[CheckResult],
    placebo_result: PairedGateResult | None,
    citation_results: Sequence[CitationCheck],
) -> Severity:
    """Aggregate leakage, placebo gate, and citation severities into a single verdict."""
    has_fail = (
        any(check.severity == Severity.FAIL for check in leakage_checks)
        or (placebo_result is not None and placebo_result.verdict != GateVerdict.PASS_GATE)
        or any(cite.severity == Severity.FAIL for cite in citation_results)
    )
    if has_fail:
        return Severity.FAIL

    has_warn = any(check.severity == Severity.WARN for check in leakage_checks) or any(
        cite.severity == Severity.WARN for cite in citation_results
    )
    if has_warn:
        return Severity.WARN

    return Severity.PASS
