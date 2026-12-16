from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from biorigor.io import (
    DataLoadError,
    compute_overall_verdict,
    load_anndata,
    load_table,
    split_anndata,
    split_dataframe,
)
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


def _make_check(severity: Severity, check_id: str = "chk_1") -> CheckResult:
    return CheckResult(
        id=check_id,
        title="Sample Check",
        severity=severity,
        summary="summary",
        metrics={"count": 1},
        remediation="none",
    )


def _make_citation(severity: Severity, identifier: str = "10.1000/test") -> CitationCheck:
    return CitationCheck(
        identifier=identifier,
        id_type="doi",
        status="VERIFIED" if severity == Severity.PASS else "NOT_FOUND",
        severity=severity,
        title="A Paper",
        authors=["Doe J"],
        year=2024,
        retracted=False,
        context_author="Doe",
        context_year=2024,
        note="ok",
    )


def _make_placebo_result(verdict: GateVerdict) -> PairedGateResult:
    return PairedGateResult(
        metric="pearson_r",
        axis="gene",
        higher_is_better=True,
        verdict=verdict,
        reason="test reason",
        n_draws=20,
        candidate_mean=0.8,
        baseline_mean=0.2,
        best_placebo_name="cell_row_shuffle",
        best_placebo_mean=0.1,
        delta_vs_baseline=0.6,
        ci95_vs_baseline=(0.4, 0.8),
        win_rate_vs_baseline=0.95,
        p_vs_baseline=1e-4,
        delta_vs_best_placebo=0.7,
        ci95_vs_placebo=(0.5, 0.9),
        win_rate_vs_placebo=1.0,
        p_vs_placebo=1e-4,
        placebos=[
            PlaceboSummary(
                name="cell_row_shuffle",
                mean_score=0.1,
                std_score=0.05,
                n_replicates=20,
            )
        ],
        spatial_alignment_check=SpatialPlaceboCheck(
            true_alignment=0.75,
            shuffled_mean=0.02,
            shuffled_std=0.03,
            delta=0.73,
            win_rate=1.0,
            p_value=1e-4,
            n_replicates=20,
            passed=True,
        ),
    )


def test_enums_and_gate_config_defaults() -> None:
    assert Severity.PASS == "PASS"
    assert Severity.WARN == "WARN"
    assert Severity.FAIL == "FAIL"

    assert GateVerdict.PASS_GATE == "PASS_GATE"
    assert GateVerdict.FAIL_PLACEBO_TRAP == "FAIL_PLACEBO_TRAP"
    assert GateVerdict.FAIL_UNDERPOWERED == "FAIL_UNDERPOWERED"
    assert GateVerdict.FAIL_BELOW_BASELINE == "FAIL_BELOW_BASELINE"

    cfg = GateConfig()
    assert cfg.min_draws == 10
    assert cfg.min_win_rate == 0.75
    assert cfg.alpha == 0.05
    assert cfg.n_placebo_replicates == 20
    assert cfg.n_bootstrap == 200


def test_audit_report_serialization_and_lazy_report_methods() -> None:
    report = AuditReport(
        title="Test Audit",
        overall_verdict=Severity.PASS,
        leakage_checks=[_make_check(Severity.PASS)],
        placebo_result=_make_placebo_result(GateVerdict.PASS_GATE),
        citation_results=[_make_citation(Severity.PASS)],
        metadata={"n_cells": np.int64(42), "sparsity": np.float64(0.9)},
    )

    as_dict = report.to_dict()
    assert as_dict["title"] == "Test Audit"
    assert as_dict["overall_verdict"] == "PASS"
    assert as_dict["placebo_result"]["verdict"] == "PASS_GATE"
    assert as_dict["metadata"] == {"n_cells": 42, "sparsity": 0.9}

    parsed = json.loads(report.to_json())
    assert parsed == as_dict

    md_out = report.to_markdown()
    assert "# Test Audit" in md_out
    assert "PASS_GATE" in md_out

    html_out = report.to_html()
    assert "<!DOCTYPE html>" in html_out
    assert "Test Audit" in html_out


def test_load_table_formats_and_guards(tmp_path: Path) -> None:
    df = pd.DataFrame(
        {
            "id": [f"c{i}" for i in range(10)],
            "f1": np.arange(10, dtype=float),
            "split": ["train"] * 6 + ["test"] * 4,
        }
    )

    csv_path = tmp_path / "data.csv"
    tsv_path = tmp_path / "data.tsv"
    pq_path = tmp_path / "data.parquet"
    bad_ext = tmp_path / "data.json"

    df.to_csv(csv_path, index=False)
    df.to_csv(tsv_path, sep="\t", index=False)
    df.to_parquet(pq_path, index=False)
    bad_ext.write_text('{"a": 1}', encoding="utf-8")

    pd.testing.assert_frame_equal(load_table(csv_path), df)
    pd.testing.assert_frame_equal(load_table(tsv_path), df)
    pd.testing.assert_frame_equal(load_table(pq_path), df)

    with pytest.raises(DataLoadError, match="max_bytes"):
        load_table(csv_path, max_bytes=10)

    with pytest.raises(DataLoadError, match="max_rows"):
        load_table(csv_path, max_rows=5)

    with pytest.raises(DataLoadError, match="max_rows"):
        load_table(pq_path, max_rows=5)

    with pytest.raises(DataLoadError, match="Unsupported"):
        load_table(bad_ext)

    with pytest.raises(DataLoadError, match="not found"):
        load_table(tmp_path / "missing.csv")


def test_split_dataframe_via_split_col_and_explicit_test() -> None:
    df = pd.DataFrame(
        {
            "x": [1.0, 2.0, 3.0, 4.0, 5.0],
            "split": ["Train", "tr", "TEST", "val", "holdout"],
        }
    )
    tr, te = split_dataframe(df, split_col="split")
    assert len(tr) == 2
    assert len(te) == 3
    assert list(tr["x"]) == [1.0, 2.0]
    assert list(te["x"]) == [3.0, 4.0, 5.0]

    df_tr_in = df.iloc[:2].copy()
    df_te_in = df.iloc[2:].copy()
    tr2, te2 = split_dataframe(df_tr_in, df_test=df_te_in)
    assert len(tr2) == 2
    assert len(te2) == 3

    with pytest.raises(DataLoadError):
        split_dataframe(df)

    with pytest.raises(DataLoadError):
        split_dataframe(df, split_col="missing_col")

    only_train = pd.DataFrame({"x": [1.0, 2.0], "split": ["train", "train"]})
    with pytest.raises(DataLoadError):
        split_dataframe(only_train, split_col="split")

    with pytest.raises(DataLoadError):
        split_dataframe(df_tr_in, df_test=df_te_in.iloc[0:0])


def test_load_anndata_missing_dependency(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    h5_path = tmp_path / "tiny.h5ad"
    h5_path.write_bytes(b"placeholder")
    monkeypatch.setitem(sys.modules, "anndata", None)

    with pytest.raises(ImportError, match="pip install biorigor\\[anndata\\]"):
        load_anndata(h5_path)


def test_load_and_split_anndata_preserves_sparse_csr_and_enforces_guards(
    tmp_path: Path,
) -> None:
    anndata = pytest.importorskip("anndata")

    X = sp.csr_matrix(
        np.array(
            [
                [1.0, 0.0, 2.0],
                [0.0, 3.0, 0.0],
                [4.0, 0.0, 0.0],
                [0.0, 0.0, 5.0],
                [1.5, 2.5, 0.0],
                [0.0, 0.5, 1.5],
            ],
            dtype=np.float32,
        )
    )
    obs = pd.DataFrame(
        {"split": pd.Categorical(["Train", "fit", "Test", "val", "eval", "tr"])},
        index=[f"cell_{i}" for i in range(6)],
    )
    var = pd.DataFrame(index=["G1", "G2", "G3"])
    adata = anndata.AnnData(X=X, obs=obs, var=var)
    h5_path = tmp_path / "tiny.h5ad"
    adata.write_h5ad(h5_path)

    loaded = load_anndata(h5_path)
    assert sp.isspmatrix_csr(loaded.X)
    assert loaded.n_obs == 6

    with pytest.raises(DataLoadError, match="max_bytes"):
        load_anndata(h5_path, max_bytes=16)

    with pytest.raises(DataLoadError, match="max_cells"):
        load_anndata(h5_path, max_cells=4)

    wrong_path = tmp_path / "wrong.csv"
    wrong_path.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(DataLoadError, match="Unsupported"):
        load_anndata(wrong_path)

    class NoToArrayCSR(sp.csr_matrix):
        def toarray(self, *args, **kwargs):
            raise AssertionError(".toarray() must never be called on sparse adata.X")

    loaded.X = NoToArrayCSR(loaded.X)
    tr, te = split_anndata(loaded, split_col="split")
    assert tr.n_obs == 3
    assert te.n_obs == 3
    assert sp.isspmatrix_csr(tr.X)
    assert sp.isspmatrix_csr(te.X)

    tr2, te2 = split_anndata(tr, adata_test=te)
    assert tr2.n_obs == 3
    assert te2.n_obs == 3

    with pytest.raises(DataLoadError):
        split_anndata(loaded, split_col="nonexistent")

    with pytest.raises(DataLoadError):
        split_anndata(loaded)

    with pytest.raises(DataLoadError):
        split_anndata(tr, adata_test=tr[0:0].copy())


def test_compute_overall_verdict() -> None:
    p_pass = _make_placebo_result(GateVerdict.PASS_GATE)
    p_trap = _make_placebo_result(GateVerdict.FAIL_PLACEBO_TRAP)
    p_under = _make_placebo_result(GateVerdict.FAIL_UNDERPOWERED)
    p_below = _make_placebo_result(GateVerdict.FAIL_BELOW_BASELINE)

    assert (
        compute_overall_verdict([_make_check(Severity.PASS)], p_pass, [_make_citation(Severity.PASS)])
        == Severity.PASS
    )
    assert compute_overall_verdict([_make_check(Severity.PASS)], None, []) == Severity.PASS

    assert (
        compute_overall_verdict([_make_check(Severity.WARN)], p_pass, [_make_citation(Severity.PASS)])
        == Severity.WARN
    )
    assert (
        compute_overall_verdict([_make_check(Severity.PASS)], None, [_make_citation(Severity.WARN)])
        == Severity.WARN
    )

    assert (
        compute_overall_verdict(
            [_make_check(Severity.FAIL), _make_check(Severity.WARN)],
            p_pass,
            [_make_citation(Severity.PASS)],
        )
        == Severity.FAIL
    )
    for bad_placebo in (p_trap, p_under, p_below):
        assert (
            compute_overall_verdict([_make_check(Severity.PASS)], bad_placebo, [])
            == Severity.FAIL
        )
    assert (
        compute_overall_verdict(
            [_make_check(Severity.PASS)], p_pass, [_make_citation(Severity.FAIL)]
        )
        == Severity.FAIL
    )
