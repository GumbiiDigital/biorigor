from __future__ import annotations

import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
import pytest

import biorigor
from biorigor import cli, demos
from biorigor.types import (
    AuditReport,
    CheckResult,
    CitationCheck,
    GateVerdict,
    PairedGateResult,
    PlaceboSummary,
    Severity,
    SpatialPlaceboCheck,
)


def _sample_report_with_untrusted_strings() -> AuditReport:
    xss = '<script>alert(1)</script><img src=x onerror="alert(2)">'
    pipe_nl = "donor|pipe\nnewline\r\nbreak"
    return AuditReport(
        title=f"Audit <script>bad()</script> | {pipe_nl}",
        overall_verdict=Severity.FAIL,
        leakage_checks=[
            CheckResult(
                id="group_overlap_leakage",
                title="Group | Overlap <script>x</script>",
                severity=Severity.FAIL,
                summary=f"Overlap on {xss} and {pipe_nl}",
                metrics={"sample_overlap_groups": [xss, pipe_nl]},
                remediation=f"Split by {xss} | clean",
            )
        ],
        placebo_result=PairedGateResult(
            metric="pearson_r",
            axis="gene",
            higher_is_better=True,
            verdict=GateVerdict.FAIL_PLACEBO_TRAP,
            reason=f"Trap reason {xss} | {pipe_nl}",
            n_draws=12,
            candidate_mean=0.4,
            baseline_mean=0.1,
            best_placebo_name=f"placebo|{xss}",
            best_placebo_mean=0.45,
            delta_vs_baseline=0.3,
            ci95_vs_baseline=(0.1, 0.5),
            win_rate_vs_baseline=0.9,
            p_vs_baseline=0.01,
            delta_vs_best_placebo=-0.05,
            ci95_vs_placebo=(-0.1, 0.01),
            win_rate_vs_placebo=0.3,
            p_vs_placebo=0.8,
            placebos=[
                PlaceboSummary(
                    name=f"cell_row_shuffle|{xss}",
                    mean_score=0.45,
                    std_score=0.02,
                    n_replicates=20,
                )
            ],
            spatial_alignment_check=SpatialPlaceboCheck(
                true_alignment=0.02,
                shuffled_mean=0.03,
                shuffled_std=0.04,
                delta=-0.01,
                win_rate=0.4,
                p_value=0.7,
                n_replicates=20,
                passed=False,
            ),
        ),
        citation_results=[
            CitationCheck(
                identifier="10.1000/test|xss",
                id_type="doi",
                status="METADATA_MISMATCH",
                severity=Severity.WARN,
                title=f"Paper Title {xss} | {pipe_nl}",
                authors=[f"Author {xss}"],
                year=2024,
                retracted=False,
                context_author="Doe",
                context_year=2020,
                note=f"Note {xss} | {pipe_nl}",
            )
        ],
        metadata={"filename": f"bad_{xss}_{pipe_nl}.csv"},
    )


def test_html_and_markdown_escaping_review_focus_5() -> None:
    xss = "<script>alert(1)</script>"
    pipe_nl = "a|b\nc"
    df = pd.DataFrame(
        {
            "sample_id": [f"s_{i}" for i in range(12)],
            "donor_id": [xss, pipe_nl, "d_clean_1", "d_clean_2", "d_clean_3", "d_clean_4"]
            + [xss, pipe_nl, "d_clean_5", "d_clean_6", "d_clean_7", "d_clean_8"],
            "split": ["train"] * 6 + ["test"] * 6,
            "feat_1": np.linspace(0.0, 1.0, 12),
            "feat_2": np.linspace(1.0, 2.0, 12),
        }
    )

    report = biorigor.audit_table(
        df,
        split_col="split",
        id_col="sample_id",
        group_cols=["donor_id"],
        title=f"Report {xss} | {pipe_nl}",
    )
    assert report.overall_verdict == Severity.FAIL

    html_out = report.to_html()
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_out
    assert "<script" not in html_out.lower()
    assert not re.search(r"<(?:script|link)\b[^>]*https?://", html_out, flags=re.IGNORECASE)

    md_out = report.to_markdown()
    assert "\\|" in md_out
    for line in md_out.splitlines():
        if line.startswith("|"):
            # Strip escaped pipes before counting Markdown table column separators
            unescaped = line.replace("\\|", "")
            assert unescaped.count("|") >= 3

    # Also verify full escaping when placebo, citations, and metadata contain untrusted strings
    full_report = _sample_report_with_untrusted_strings()
    full_html = full_report.to_html()
    assert "&lt;script&gt;" in full_html
    assert "<script" not in full_html.lower()
    assert "onerror=" not in full_html or "&quot;alert(2)&quot;" in full_html
    assert not re.search(r"<(?:script|link)\b[^>]*https?://", full_html, flags=re.IGNORECASE)

    full_md = full_report.to_markdown()
    table_lines = [ln for ln in full_md.splitlines() if ln.startswith("|")]
    assert len(table_lines) >= 4
    for ln in table_lines:
        unescaped = ln.replace("\\|", "")
        assert unescaped.startswith("|") and unescaped.endswith("|")

    parsed_json = json.loads(full_report.to_json())
    assert parsed_json["overall_verdict"] == "FAIL"


def test_cli_demo_writes_html_md_json_and_strict_exit_codes(tmp_path: Path) -> None:
    fail_preset = "PBMC Single-Cell Donor Leakage Trap"
    pass_preset = "Clean Held-Out Donor & Spatial Control"

    html_out = tmp_path / "demo.html"
    md_out = tmp_path / "demo.md"
    json_out = tmp_path / "demo.json"

    assert cli.main(["demo", fail_preset, "--out", str(html_out)]) == 0
    assert html_out.is_file() and "<html" in html_out.read_text(encoding="utf-8").lower()

    assert cli.main(["demo", fail_preset, "--strict", "--out", str(md_out)]) == 2
    assert md_out.is_file() and "PBMC Single-Cell Donor Leakage Trap" in md_out.read_text(
        encoding="utf-8"
    )

    assert cli.main(["demo", pass_preset, "--strict", "--out", str(json_out)]) == 0
    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert payload["overall_verdict"] == "PASS"


def test_cli_audit_placebo_and_citations_offline(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    n = 120
    data = {
        "cell_id": [f"c_{i}" for i in range(n)],
        "donor_id": ["d1"] * 30 + ["d2"] * 30 + ["d3"] * 30 + ["d4"] * 30,
        "split": ["train"] * 60 + ["test"] * 60,
        "y_true": rng.normal(0.0, 1.0, size=n),
    }
    for j in range(10):
        data[f"g{j}"] = rng.normal(1.0, 0.5, size=n)
    df = pd.DataFrame(data)
    df["y_pred"] = 0.9 * df["y_true"] + rng.normal(0.0, 0.1, size=n)
    df["y_base"] = rng.normal(0.0, 1.0, size=n)

    csv_path = tmp_path / "study.csv"
    df.to_csv(csv_path, index=False)

    audit_json = tmp_path / "audit.json"
    rc_audit = cli.main(
        [
            "audit",
            str(csv_path),
            "--split-col",
            "split",
            "--id-col",
            "cell_id",
            "--group-cols",
            "donor_id",
            "--target-col",
            "y_true",
            "--pred-col",
            "y_pred",
            "--baseline-col",
            "y_base",
            "--strict",
            "--out",
            str(audit_json),
        ]
    )
    assert rc_audit == 0
    audit_data = json.loads(audit_json.read_text(encoding="utf-8"))
    assert audit_data["overall_verdict"] == "PASS"
    assert audit_data["placebo_result"]["verdict"] == "PASS_GATE"

    placebo_md = tmp_path / "placebo.md"
    rc_placebo = cli.main(
        [
            "placebo",
            str(csv_path),
            "--true-col",
            "y_true",
            "--pred-col",
            "y_pred",
            "--baseline-col",
            "y_base",
            "--strict",
            "--out",
            str(placebo_md),
        ]
    )
    assert rc_placebo == 0
    assert "PASS_GATE" in placebo_md.read_text(encoding="utf-8")

    cite_file = tmp_path / "methods.md"
    cite_file.write_text(demos.DEMO_CITATION_TEXT, encoding="utf-8")
    cite_json = tmp_path / "citations.json"
    rc_cite = cli.main(
        [
            "citations",
            str(cite_file),
            "--offline",
            "--out",
            str(cite_json),
        ]
    )
    assert rc_cite == 0
    cite_data = json.loads(cite_json.read_text(encoding="utf-8"))
    assert cite_data["overall_verdict"] == "WARN"
    assert len(cite_data["citation_results"]) >= 3
    assert all(c["status"] == "UNVERIFIED" for c in cite_data["citation_results"])


def test_cli_list_and_error_handling(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["demo", "--list"]) == 0
    listed = capsys.readouterr().out
    assert "PBMC Single-Cell Donor Leakage Trap" in listed
    assert "Clean Held-Out Donor & Spatial Control" in listed

    assert cli.main(["audit", str(tmp_path / "missing.csv")]) == 1
    err = capsys.readouterr().err
    assert "biorigor error:" in err

    # Non-numeric table without feature columns raises DataLoadError cleanly
    bad_df = pd.DataFrame(
        {
            "split": ["train", "train", "test", "test"],
            "note": ["a", "b", "c", "d"],
        }
    )
    with pytest.raises(biorigor.DataLoadError, match="No numeric feature columns"):
        biorigor.audit_table(bad_df, split_col="split")
