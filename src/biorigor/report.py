"""Self-contained HTML, Markdown, and JSON report renderers for `AuditReport`."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from biorigor.types import (
    AuditReport,
    CheckResult,
    CitationCheck,
    PairedGateResult,
    Severity,
    _to_jsonable,
)

_HTML_CSS = """
:root {
  --bg: #f8fafc;
  --surface: #ffffff;
  --border: #e2e8f0;
  --text: #0f172a;
  --muted: #475569;
  --pass-bg: #dcfce7;
  --pass-fg: #166534;
  --warn-bg: #fef3c7;
  --warn-fg: #92400e;
  --fail-bg: #fee2e2;
  --fail-fg: #991b1b;
}
* { box-sizing: border-box; }
body {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  background: var(--bg);
  color: var(--text);
  margin: 0;
  padding: 24px;
  line-height: 1.5;
}
.container {
  max-width: 1080px;
  margin: 0 auto;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 24px 28px;
}
header {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
  border-bottom: 1px solid var(--border);
  padding-bottom: 16px;
  margin-bottom: 20px;
}
h1 { font-size: 1.4rem; margin: 0; }
h2 { font-size: 1.1rem; margin: 24px 0 10px; }
.badge {
  display: inline-block;
  padding: 4px 10px;
  border-radius: 999px;
  font-size: 0.8rem;
  font-weight: 700;
  letter-spacing: 0.03em;
}
.badge-PASS { background: var(--pass-bg); color: var(--pass-fg); }
.badge-WARN { background: var(--warn-bg); color: var(--warn-fg); }
.badge-FAIL { background: var(--fail-bg); color: var(--fail-fg); }
table {
  width: 100%;
  border-collapse: collapse;
  margin: 8px 0 16px;
  font-size: 0.9rem;
}
th, td {
  border: 1px solid var(--border);
  padding: 8px 10px;
  text-align: left;
  vertical-align: top;
}
th { background: #f1f5f9; font-weight: 600; }
code, pre {
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 0.82rem;
}
.muted { color: var(--muted); font-size: 0.88rem; }
.metrics-inline { color: var(--muted); font-size: 0.8rem; margin-top: 4px; word-break: break-word; }
@media print {
  body { background: #ffffff; padding: 0; }
  .container { border: none; padding: 0; }
}
""".strip()


def _esc_html(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _esc_md_cell(value: Any) -> str:
    text = str(value).replace("\r\n", " ").replace("\n", " ").replace("\r", " ")
    return text.replace("|", "\\|")


def _esc_md_line(value: Any) -> str:
    return str(value).replace("\r\n", " ").replace("\n", " ").replace("\r", " ")


def _format_num(value: float, digits: int = 4) -> str:
    return f"{float(value):.{digits}g}"


def _verdict_badge_class(severity: Severity | str) -> str:
    val = severity.value if isinstance(severity, Severity) else str(severity)
    if val in {"PASS", "WARN", "FAIL"}:
        return f"badge-{val}"
    if val == "PASS_GATE":
        return "badge-PASS"
    return "badge-FAIL"


def _render_leakage_md(checks: list[CheckResult]) -> list[str]:
    if not checks:
        return []
    lines = [
        "## Leakage & Schema Checks",
        "",
        "| Check | Severity | Summary | Remediation |",
        "| --- | --- | --- | --- |",
    ]
    for chk in checks:
        lines.append(
            f"| {_esc_md_cell(chk.title)} (`{_esc_md_cell(chk.id)}`) "
            f"| {_esc_md_cell(chk.severity.value)} "
            f"| {_esc_md_cell(chk.summary)} "
            f"| {_esc_md_cell(chk.remediation)} |"
        )
    lines.append("")
    return lines


def _render_placebo_md(placebo: PairedGateResult | None) -> list[str]:
    if placebo is None:
        return []
    lines = [
        "## Matched Placebo Statistical Gate",
        "",
        f"- **Gate Verdict:** `{_esc_md_cell(placebo.verdict.value)}`",
        f"- **Metric / Axis:** `{_esc_md_cell(placebo.metric)}` (`{_esc_md_cell(placebo.axis)}`, higher_is_better=`{placebo.higher_is_better}`)",
        f"- **Paired Draws:** `{placebo.n_draws}`",
        f"- **Reason:** {_esc_md_line(placebo.reason)}",
        "",
        "| Comparison | Mean Score | Delta | 95% CI | Win Rate | p-value |",
        "| --- | --- | --- | --- | --- | --- |",
        f"| Candidate | {_format_num(placebo.candidate_mean)} | — | — | — | — |",
        f"| Baseline | {_format_num(placebo.baseline_mean)} "
        f"| {_format_num(placebo.delta_vs_baseline)} "
        f"| [{_format_num(placebo.ci95_vs_baseline[0])}, {_format_num(placebo.ci95_vs_baseline[1])}] "
        f"| {_format_num(placebo.win_rate_vs_baseline, 3)} "
        f"| {_format_num(placebo.p_vs_baseline)} |",
        f"| Best Placebo (`{_esc_md_cell(placebo.best_placebo_name)}`) "
        f"| {_format_num(placebo.best_placebo_mean)} "
        f"| {_format_num(placebo.delta_vs_best_placebo)} "
        f"| [{_format_num(placebo.ci95_vs_placebo[0])}, {_format_num(placebo.ci95_vs_placebo[1])}] "
        f"| {_format_num(placebo.win_rate_vs_placebo, 3)} "
        f"| {_format_num(placebo.p_vs_placebo)} |",
    ]
    for p in placebo.placebos:
        lines.append(
            f"| Placebo: `{_esc_md_cell(p.name)}` (n={p.n_replicates}) "
            f"| {_format_num(p.mean_score)} (sd={_format_num(p.std_score)}) | — | — | — | — |"
        )
    lines.append("")

    if placebo.spatial_alignment_check is not None:
        sp_chk = placebo.spatial_alignment_check
        lines.extend(
            [
                "### Spatial Coordinate-Shuffle Alignment",
                "",
                "| True Alignment | Shuffled Mean | Delta | Win Rate | p-value | Passed |",
                "| --- | --- | --- | --- | --- | --- |",
                f"| {_format_num(sp_chk.true_alignment)} "
                f"| {_format_num(sp_chk.shuffled_mean)} (sd={_format_num(sp_chk.shuffled_std)}) "
                f"| {_format_num(sp_chk.delta)} "
                f"| {_format_num(sp_chk.win_rate, 3)} "
                f"| {_format_num(sp_chk.p_value)} "
                f"| `{sp_chk.passed}` |",
                "",
            ]
        )
    return lines


def _render_citations_md(citations: list[CitationCheck]) -> list[str]:
    if not citations:
        return []
    lines = [
        "## Citation Verification",
        "",
        "| Identifier | Type | Status | Severity | Year | Title | Note |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for cite in citations:
        year_str = str(cite.year) if cite.year is not None else "—"
        title_str = cite.title if cite.title else "—"
        lines.append(
            f"| `{_esc_md_cell(cite.identifier)}` "
            f"| {_esc_md_cell(cite.id_type)} "
            f"| {_esc_md_cell(cite.status)} "
            f"| {_esc_md_cell(cite.severity.value)} "
            f"| {_esc_md_cell(year_str)} "
            f"| {_esc_md_cell(title_str)} "
            f"| {_esc_md_cell(cite.note)} |"
        )
    lines.append("")
    return lines


def render_json(report: AuditReport, *, indent: int = 2) -> str:
    """Render an `AuditReport` as formatted JSON."""
    return json.dumps(report.to_dict(), indent=indent)


def render_markdown(report: AuditReport) -> str:
    """Render an `AuditReport` as pipe-escaped GitHub-flavored Markdown."""
    lines = [
        f"# {_esc_md_line(report.title)}",
        "",
        f"**Overall Verdict:** `{_esc_md_cell(report.overall_verdict.value)}`",
        "",
    ]

    if report.metadata:
        lines.extend(["## Audit Metadata", "", "| Field | Value |", "| --- | --- |"])
        for key, val in report.metadata.items():
            val_repr = json.dumps(_to_jsonable(val)) if isinstance(val, (dict, list)) else str(val)
            lines.append(f"| `{_esc_md_cell(key)}` | {_esc_md_cell(val_repr)} |")
        lines.append("")

    lines.extend(_render_leakage_md(report.leakage_checks))
    lines.extend(_render_placebo_md(report.placebo_result))
    lines.extend(_render_citations_md(report.citation_results))
    return "\n".join(lines).rstrip() + "\n"


def _render_leakage_html(checks: list[CheckResult]) -> str:
    if not checks:
        return ""
    rows: list[str] = []
    for chk in checks:
        metrics_json = json.dumps(_to_jsonable(chk.metrics), sort_keys=True)
        rows.append(
            "<tr>"
            f"<td><strong>{_esc_html(chk.title)}</strong><br><code>{_esc_html(chk.id)}</code></td>"
            f"<td><span class=\"badge {_verdict_badge_class(chk.severity)}\">{_esc_html(chk.severity.value)}</span></td>"
            f"<td>{_esc_html(chk.summary)}"
            f"<div class=\"metrics-inline\"><code>{_esc_html(metrics_json)}</code></div></td>"
            f"<td>{_esc_html(chk.remediation)}</td>"
            "</tr>"
        )
    return (
        "<section>"
        "<h2>Leakage &amp; Schema Checks</h2>"
        "<table>"
        "<thead><tr><th>Check</th><th>Severity</th><th>Summary &amp; Evidence</th><th>Remediation</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody>"
        "</table>"
        "</section>"
    )


def _render_placebo_html(placebo: PairedGateResult | None) -> str:
    if placebo is None:
        return ""
    verdict_cls = _verdict_badge_class(placebo.verdict.value)
    rows = [
        "<tr>"
        "<td>Candidate</td>"
        f"<td>{_esc_html(_format_num(placebo.candidate_mean))}</td>"
        "<td>—</td><td>—</td><td>—</td><td>—</td>"
        "</tr>",
        "<tr>"
        "<td>Baseline</td>"
        f"<td>{_esc_html(_format_num(placebo.baseline_mean))}</td>"
        f"<td>{_esc_html(_format_num(placebo.delta_vs_baseline))}</td>"
        f"<td>[{_esc_html(_format_num(placebo.ci95_vs_baseline[0]))}, {_esc_html(_format_num(placebo.ci95_vs_baseline[1]))}]</td>"
        f"<td>{_esc_html(_format_num(placebo.win_rate_vs_baseline, 3))}</td>"
        f"<td>{_esc_html(_format_num(placebo.p_vs_baseline))}</td>"
        "</tr>",
        "<tr>"
        f"<td>Best Placebo (<code>{_esc_html(placebo.best_placebo_name)}</code>)</td>"
        f"<td>{_esc_html(_format_num(placebo.best_placebo_mean))}</td>"
        f"<td>{_esc_html(_format_num(placebo.delta_vs_best_placebo))}</td>"
        f"<td>[{_esc_html(_format_num(placebo.ci95_vs_placebo[0]))}, {_esc_html(_format_num(placebo.ci95_vs_placebo[1]))}]</td>"
        f"<td>{_esc_html(_format_num(placebo.win_rate_vs_placebo, 3))}</td>"
        f"<td>{_esc_html(_format_num(placebo.p_vs_placebo))}</td>"
        "</tr>",
    ]
    for p in placebo.placebos:
        rows.append(
            "<tr>"
            f"<td>Placebo: <code>{_esc_html(p.name)}</code> (n={_esc_html(p.n_replicates)})</td>"
            f"<td>{_esc_html(_format_num(p.mean_score))} (sd={_esc_html(_format_num(p.std_score))})</td>"
            "<td>—</td><td>—</td><td>—</td><td>—</td>"
            "</tr>"
        )

    spatial_html = ""
    if placebo.spatial_alignment_check is not None:
        sp_chk = placebo.spatial_alignment_check
        spatial_badge = "badge-PASS" if sp_chk.passed else "badge-FAIL"
        spatial_html = (
            "<h3>Spatial Coordinate-Shuffle Alignment</h3>"
            "<table>"
            "<thead><tr><th>True Alignment</th><th>Shuffled Mean</th><th>Delta</th><th>Win Rate</th><th>p-value</th><th>Status</th></tr></thead>"
            "<tbody><tr>"
            f"<td>{_esc_html(_format_num(sp_chk.true_alignment))}</td>"
            f"<td>{_esc_html(_format_num(sp_chk.shuffled_mean))} (sd={_esc_html(_format_num(sp_chk.shuffled_std))})</td>"
            f"<td>{_esc_html(_format_num(sp_chk.delta))}</td>"
            f"<td>{_esc_html(_format_num(sp_chk.win_rate, 3))}</td>"
            f"<td>{_esc_html(_format_num(sp_chk.p_value))}</td>"
            f"<td><span class=\"badge {spatial_badge}\">{'PASS' if sp_chk.passed else 'FAIL'}</span></td>"
            "</tr></tbody></table>"
        )

    return (
        "<section>"
        "<h2>Matched Placebo Statistical Gate</h2>"
        f"<p><span class=\"badge {verdict_cls}\">{_esc_html(placebo.verdict.value)}</span> "
        f"<span class=\"muted\">metric=<code>{_esc_html(placebo.metric)}</code>, "
        f"axis=<code>{_esc_html(placebo.axis)}</code>, draws={_esc_html(placebo.n_draws)}</span></p>"
        f"<p>{_esc_html(placebo.reason)}</p>"
        "<table>"
        "<thead><tr><th>Comparator</th><th>Mean Score</th><th>Delta</th><th>95% CI</th><th>Win Rate</th><th>p-value</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody>"
        "</table>"
        f"{spatial_html}"
        "</section>"
    )


def _render_citations_html(citations: list[CitationCheck]) -> str:
    if not citations:
        return ""
    rows: list[str] = []
    for cite in citations:
        year_str = str(cite.year) if cite.year is not None else "—"
        title_str = cite.title if cite.title else "—"
        authors_str = ", ".join(cite.authors[:5]) if cite.authors else "—"
        rows.append(
            "<tr>"
            f"<td><code>{_esc_html(cite.identifier)}</code></td>"
            f"<td>{_esc_html(cite.id_type)}</td>"
            f"<td>{_esc_html(cite.status)}</td>"
            f"<td><span class=\"badge {_verdict_badge_class(cite.severity)}\">{_esc_html(cite.severity.value)}</span></td>"
            f"<td>{_esc_html(year_str)}</td>"
            f"<td>{_esc_html(title_str)}<div class=\"muted\">{_esc_html(authors_str)}</div></td>"
            f"<td>{_esc_html(cite.note)}</td>"
            "</tr>"
        )
    return (
        "<section>"
        "<h2>Citation Verification</h2>"
        "<table>"
        "<thead><tr><th>Identifier</th><th>Type</th><th>Status</th><th>Severity</th><th>Year</th><th>Title &amp; Authors</th><th>Note</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody>"
        "</table>"
        "</section>"
    )


def render_html(report: AuditReport) -> str:
    """Render an `AuditReport` as self-contained, strictly escaped HTML with zero external CDNs."""
    verdict_cls = _verdict_badge_class(report.overall_verdict)
    meta_html = ""
    if report.metadata:
        meta_rows = []
        for key, val in report.metadata.items():
            val_repr = json.dumps(_to_jsonable(val)) if isinstance(val, (dict, list)) else str(val)
            meta_rows.append(
                f"<tr><td><code>{_esc_html(key)}</code></td><td>{_esc_html(val_repr)}</td></tr>"
            )
        meta_html = (
            "<section>"
            "<h2>Audit Metadata</h2>"
            "<table><thead><tr><th>Field</th><th>Value</th></tr></thead>"
            f"<tbody>{''.join(meta_rows)}</tbody></table>"
            "</section>"
        )

    body = (
        "<div class=\"container\">"
        "<header>"
        f"<h1>{_esc_html(report.title)}</h1>"
        f"<span class=\"badge {verdict_cls}\">{_esc_html(report.overall_verdict.value)}</span>"
        "</header>"
        f"{meta_html}"
        f"{_render_leakage_html(report.leakage_checks)}"
        f"{_render_placebo_html(report.placebo_result)}"
        f"{_render_citations_html(report.citation_results)}"
        "</div>"
    )

    return (
        "<!DOCTYPE html>\n"
        "<html lang=\"en\">\n"
        "<head>\n"
        "<meta charset=\"utf-8\">\n"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
        f"<title>{_esc_html(report.title)}</title>\n"
        f"<style>\n{_HTML_CSS}\n</style>\n"
        "</head>\n"
        f"<body>\n{body}\n</body>\n"
        "</html>\n"
    )


def write_report(report: AuditReport, out_path: str | Path) -> Path:
    """Write a rendered `AuditReport` to `.html`, `.md`, or `.json` based on suffix."""
    dest = Path(out_path)
    ext = dest.suffix.lower()
    if ext in {".html", ".htm"}:
        content = render_html(report)
    elif ext in {".md", ".markdown"}:
        content = render_markdown(report)
    elif ext == ".json":
        content = render_json(report)
    else:
        raise ValueError(
            f"Unsupported report extension '{dest.suffix}'. Expected .html, .md, or .json."
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(content, encoding="utf-8")
    return dest
