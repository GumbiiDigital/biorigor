from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass
from enum import Enum
import json
from pathlib import Path
from typing import Any

import numpy as np


class Severity(str, Enum):
    """Severity level for an individual audit check or overall report."""

    PASS = "PASS"
    WARN = "WARN"
    FAIL = "FAIL"


class GateVerdict(str, Enum):
    """Statistical gate verdict comparing a candidate against baseline and placebos."""

    PASS_GATE = "PASS_GATE"
    FAIL_PLACEBO_TRAP = "FAIL_PLACEBO_TRAP"
    FAIL_UNDERPOWERED = "FAIL_UNDERPOWERED"
    FAIL_BELOW_BASELINE = "FAIL_BELOW_BASELINE"


@dataclass(frozen=True)
class CheckResult:
    """Result of a single deterministic leakage or schema integrity check."""

    id: str
    title: str
    severity: Severity
    summary: str
    metrics: dict[str, Any]
    remediation: str


@dataclass(frozen=True)
class PlaceboSummary:
    """Summary statistics across replicates of a matched negative-control placebo."""

    name: str
    mean_score: float
    std_score: float
    n_replicates: int


@dataclass(frozen=True)
class SpatialPlaceboCheck:
    """Scale-pure spatial coordinate-shuffle alignment check."""

    true_alignment: float
    shuffled_mean: float
    shuffled_std: float
    delta: float
    win_rate: float
    p_value: float
    n_replicates: int
    passed: bool


@dataclass(frozen=True)
class GateConfig:
    """Thresholds controlling the paired-draw placebo statistical gate."""

    min_draws: int = 10
    min_win_rate: float = 0.75
    alpha: float = 0.05
    n_placebo_replicates: int = 20
    n_bootstrap: int = 200


@dataclass(frozen=True)
class PairedGateResult:
    """Paired statistical comparison of candidate vs. baseline and matched placebos."""

    metric: str
    axis: str
    higher_is_better: bool
    verdict: GateVerdict
    reason: str
    n_draws: int
    candidate_mean: float
    baseline_mean: float
    best_placebo_name: str
    best_placebo_mean: float
    delta_vs_baseline: float
    ci95_vs_baseline: tuple[float, float]
    win_rate_vs_baseline: float
    p_vs_baseline: float
    delta_vs_best_placebo: float
    ci95_vs_placebo: tuple[float, float]
    win_rate_vs_placebo: float
    p_vs_placebo: float
    placebos: list[PlaceboSummary]
    spatial_alignment_check: SpatialPlaceboCheck | None = None


@dataclass(frozen=True)
class CitationCheck:
    """Verification outcome for an extracted DOI or PubMed identifier."""

    identifier: str
    id_type: str
    status: str
    severity: Severity
    title: str | None
    authors: list[str]
    year: int | None
    retracted: bool
    context_author: str | None
    context_year: int | None
    note: str


def _to_jsonable(value: Any) -> Any:
    """Recursively convert dataclasses, enums, paths, and NumPy objects to JSON primitives."""
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: _to_jsonable(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, dict):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return [_to_jsonable(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    return value


@dataclass(frozen=True)
class AuditReport:
    """Unified experimental rigor audit report covering leakage, placebos, and citations."""

    title: str
    overall_verdict: Severity
    leakage_checks: list[CheckResult]
    placebo_result: PairedGateResult | None
    citation_results: list[CitationCheck]
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Serialize the audit report into a plain JSON-compatible dictionary."""
        return _to_jsonable(self)

    def to_json(self, indent: int = 2) -> str:
        """Serialize the audit report as formatted JSON."""
        return json.dumps(self.to_dict(), indent=indent)

    def to_markdown(self) -> str:
        """Render the audit report as Markdown via `biorigor.report`."""
        from biorigor import report as _report

        return _report.render_markdown(self)

    def to_html(self) -> str:
        """Render the audit report as self-contained HTML via `biorigor.report`."""
        from biorigor import report as _report

        return _report.render_html(self)
