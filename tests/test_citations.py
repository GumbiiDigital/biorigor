from __future__ import annotations

import http.client
import json
import urllib.error
from pathlib import Path
from typing import Any

import pytest

from biorigor.citations import audit_citations, extract_citations_with_context
from biorigor.types import CitationCheck, Severity


def _crossref_payload(
    *,
    title: str = "Single-cell landscape of early mouse embryogenesis",
    authors: list[dict[str, str]] | None = None,
    year: int | None = 2011,
    date_key: str = "published",
    update_to: list[dict[str, Any]] | None = None,
    relation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    message: dict[str, Any] = {"title": [title]}
    if authors is not None:
        message["author"] = authors
    if year is not None:
        message[date_key] = {"date-parts": [[year, 5, 1]]}
    if update_to is not None:
        message["update-to"] = update_to
    if relation is not None:
        message["relation"] = relation
    return {"status": "ok", "message": message}


def _pubmed_payload(
    pmid: str,
    *,
    title: str = "Primary mouse developmental atlas.",
    authors: list[dict[str, str]] | None = None,
    pubdate: str | None = "2011 May 15",
    pubtype: list[str] | None = None,
    error: str | None = None,
    empty_uids: bool = False,
) -> dict[str, Any]:
    if empty_uids:
        return {"result": {"uids": []}}
    if error is not None:
        return {"result": {"uids": [pmid], pmid: {"uid": pmid, "error": error}}}
    record: dict[str, Any] = {"uid": pmid, "title": title}
    if authors is not None:
        record["authors"] = authors
    if pubdate is not None:
        record["pubdate"] = pubdate
    if pubtype is not None:
        record["pubtype"] = pubtype
    return {"result": {"uids": [pmid], pmid: record}}


def test_extract_citations_markdown_elsevier_pmid_and_context() -> None:
    text = (
        "Early gastrulation mapping (He et al., 2011) used **10.1016/S1534-5807(02)00206-X** "
        "and also (10.1016/S1534-5807(02)00206-X): "
        "and follow-up work by Smith & Doe (2018) cited `https://doi.org/10.1038/s41586-019-0969-x`_; "
        "see also (PMID: 21536895): and trailing dot 10.1126/science.1234567. "
        "Another reference far away " + ("x " * 80) + "10.1093/nar/gkab001."
    )
    items = extract_citations_with_context(text)
    assert [(item["id_type"], item["identifier"]) for item in items] == [
        ("doi", "10.1016/s1534-5807(02)00206-x"),
        ("doi", "10.1038/s41586-019-0969-x"),
        ("pmid", "21536895"),
        ("doi", "10.1126/science.1234567"),
        ("doi", "10.1093/nar/gkab001"),
    ]

    elsevier = items[0]
    assert elsevier["context_author"] == "He"
    assert elsevier["context_year"] == 2011

    nature = items[1]
    assert nature["context_author"] == "Smith"
    assert nature["context_year"] == 2018

    far_away = items[4]
    assert far_away["context_author"] is None
    assert far_away["context_year"] is None


def test_extract_citations_disambiguates_nearest_inline_context() -> None:
    text = (
        "Earlier work (Alpha et al., 2012; 10.1000/first): "
        "contrast with He et al. (2011) at 10.1000/second."
    )
    items = extract_citations_with_context(text)
    assert len(items) == 2
    assert items[0]["identifier"] == "10.1000/first"
    assert items[0]["context_author"] == "Alpha"
    assert items[0]["context_year"] == 2012
    assert items[1]["identifier"] == "10.1000/second"
    assert items[1]["context_author"] == "He"
    assert items[1]["context_year"] == 2011


def test_audit_citations_verified_crossref_and_pubmed() -> None:
    text = (
        "As shown in (He et al., 2011) [DOI: 10.1016/S1534-5807(02)00206-X], "
        "and confirmed by Doe (2020) (PMID: 21536895)."
    )

    def fetcher(url: str) -> tuple[int, dict[str, Any] | None]:
        if "api.crossref.org/works/10.1016/s1534-5807(02)00206-x" in url:
            return (
                200,
                _crossref_payload(
                    title="Gastrulation Atlas",
                    authors=[{"family": "He", "given": "Xiaojie"}],
                    year=2011,
                ),
            )
        if "eutils.ncbi.nlm.nih.gov" in url and "id=21536895" in url:
            return (
                200,
                _pubmed_payload(
                    "21536895",
                    title="Embryo Validation",
                    authors=[{"name": "Doe J"}],
                    pubdate="2021 Jan 10",  # ±1 year tolerance
                    pubtype=["Journal Article"],
                ),
            )
        raise AssertionError(f"Unexpected URL: {url}")

    results = audit_citations(text, rate_limit_rps=0.0, fetcher=fetcher)
    assert len(results) == 2
    assert all(isinstance(r, CitationCheck) for r in results)

    assert results[0].identifier == "10.1016/s1534-5807(02)00206-x"
    assert results[0].id_type == "doi"
    assert results[0].status == "VERIFIED"
    assert results[0].severity == Severity.PASS
    assert results[0].retracted is False
    assert results[0].year == 2011
    assert results[0].context_author == "He"
    assert results[0].context_year == 2011

    assert results[1].identifier == "21536895"
    assert results[1].id_type == "pmid"
    assert results[1].status == "VERIFIED"
    assert results[1].severity == Severity.PASS
    assert results[1].retracted is False
    assert results[1].year == 2021


def test_audit_citations_not_found_404_and_pubmed_missing() -> None:
    def fetcher(url: str) -> tuple[int, dict[str, Any] | None]:
        if "api.crossref.org" in url:
            return (404, None)
        return (200, _pubmed_payload("99999999", empty_uids=True))

    results = audit_citations(
        ["10.1126/science.abc1234", "PMID: 99999999"],
        rate_limit_rps=0.0,
        fetcher=fetcher,
    )
    assert [r.status for r in results] == ["NOT_FOUND", "NOT_FOUND"]
    assert [r.severity for r in results] == [Severity.FAIL, Severity.FAIL]
    assert [r.retracted for r in results] == [False, False]


def test_audit_citations_retracted_variants() -> None:
    def fetcher(url: str) -> tuple[int, dict[str, Any] | None]:
        if "10.1000/retracted-update" in url:
            return (
                200,
                _crossref_payload(
                    title="Fabricated stem cell paper",
                    authors=[{"family": "Bad", "given": "A"}],
                    year=2014,
                    update_to=[{"type": "retraction", "DOI": "10.1000/notice"}],
                ),
            )
        if "10.1000/retracted-title" in url:
            return (
                200,
                _crossref_payload(
                    title="Retracted: Duplicate blot analysis",
                    authors=[{"family": "AlsoBad", "given": "B"}],
                    year=2016,
                ),
            )
        if "id=12345678" in url:
            return (
                200,
                _pubmed_payload(
                    "12345678",
                    title="Withdrawn dataset",
                    authors=[{"name": "Wrong A"}],
                    pubdate="2015 Mar",
                    pubtype=["Journal Article", "Retracted Publication"],
                ),
            )
        raise AssertionError(f"Unexpected URL: {url}")

    results = audit_citations(
        [
            "10.1000/retracted-update",
            "10.1000/retracted-title",
            "PMID: 12345678",
        ],
        rate_limit_rps=0.0,
        fetcher=fetcher,
    )
    assert [r.status for r in results] == ["RETRACTED", "RETRACTED", "RETRACTED"]
    assert [r.severity for r in results] == [Severity.FAIL, Severity.FAIL, Severity.FAIL]
    assert [r.retracted for r in results] == [True, True, True]


def test_audit_citations_metadata_mismatch() -> None:
    text = (
        "He et al. (2011) 10.1000/both-mismatch; "
        "Chen et al. (2011) 10.1000/surname-boundary; "
        "He et al. (2011) 10.1000/year-mismatch."
    )

    def fetcher(url: str) -> tuple[int, dict[str, Any] | None]:
        if "10.1000/both-mismatch" in url:
            return (
                200,
                _crossref_payload(
                    authors=[{"family": "Smith", "given": "John"}],
                    year=2019,
                ),
            )
        if "10.1000/surname-boundary" in url:
            # Ensure "He" is not confused with "Chen" and vice versa.
            return (
                200,
                _crossref_payload(
                    authors=[{"family": "He", "given": "X"}],
                    year=2011,
                ),
            )
        if "10.1000/year-mismatch" in url:
            return (
                200,
                _crossref_payload(
                    authors=[{"family": "He", "given": "X"}],
                    year=2019,
                ),
            )
        raise AssertionError(f"Unexpected URL: {url}")

    results = audit_citations(text, rate_limit_rps=0.0, fetcher=fetcher)
    assert [r.status for r in results] == [
        "METADATA_MISMATCH",
        "METADATA_MISMATCH",
        "METADATA_MISMATCH",
    ]
    assert [r.severity for r in results] == [Severity.WARN, Severity.WARN, Severity.WARN]
    assert all(r.retracted is False for r in results)


def test_audit_citations_network_and_malformed_yield_unverified() -> None:
    def fetcher(url: str) -> tuple[int, dict[str, Any] | None]:
        if "10.1000/urlerr" in url:
            raise urllib.error.URLError("DNS lookup failed")
        if "10.1000/ratelimit" in url:
            return (429, None)
        if "10.1000/unavailable" in url:
            return (503, None)
        if "10.1000/bad-json" in url:
            return (200, None)
        if "10.1000/incomplete" in url:
            # Missing author and published keys -> must yield UNVERIFIED, never NOT_FOUND.
            return (200, {"message": {"title": ["Incomplete Metadata Only"]}})
        if "id=87654321" in url:
            return (200, {"unexpected": "shape"})
        raise AssertionError(f"Unexpected URL: {url}")

    results = audit_citations(
        [
            "10.1000/urlerr",
            "10.1000/ratelimit",
            "10.1000/unavailable",
            "10.1000/bad-json",
            "10.1000/incomplete",
            "PMID: 87654321",
        ],
        rate_limit_rps=0.0,
        fetcher=fetcher,
    )
    assert len(results) == 6
    assert all(r.status == "UNVERIFIED" for r in results)
    assert all(r.severity == Severity.WARN for r in results)
    assert all(r.retracted is False for r in results)


def test_audit_citations_offline_skips_fetcher() -> None:
    calls: list[str] = []

    def fetcher(url: str) -> tuple[int, dict[str, Any] | None]:
        calls.append(url)
        return (200, {})

    results = audit_citations(
        "Ref (He et al., 2011) 10.1000/offline-doi and PMID: 21536895",
        offline=True,
        fetcher=fetcher,
    )
    assert calls == []
    assert [r.status for r in results] == ["UNVERIFIED", "UNVERIFIED"]
    assert [r.severity for r in results] == [Severity.WARN, Severity.WARN]


def test_audit_citations_local_json_cache_zero_repeat_calls(tmp_path: Path) -> None:
    cache_file = tmp_path / "nested" / "citations.json"
    calls: list[str] = []

    def fetcher(url: str) -> tuple[int, dict[str, Any] | None]:
        calls.append(url)
        if "10.1038/s41586-019-0969-x" in url:
            return (
                200,
                _crossref_payload(
                    title="Organogenesis Atlas",
                    authors=[{"family": "Cao", "given": "J"}],
                    year=2019,
                ),
            )
        if "id=21536895" in url:
            return (
                200,
                _pubmed_payload(
                    "21536895",
                    title="PubMed Atlas",
                    authors=[{"name": "He X"}],
                    pubdate="2011 Apr",
                ),
            )
        if "10.1000/transient" in url:
            return (429, None)
        raise AssertionError(f"Unexpected URL: {url}")

    text = "Cao et al. (2019) 10.1038/s41586-019-0969-x; He et al. (2011) PMID: 21536895."
    first = audit_citations(text, cache_path=cache_file, rate_limit_rps=0.0, fetcher=fetcher)
    assert len(calls) == 2
    assert cache_file.is_file()

    # Second call makes 0 fetcher calls and returns identical results.
    calls.clear()
    second = audit_citations(text, cache_path=cache_file, rate_limit_rps=0.0, fetcher=fetcher)
    assert calls == []
    assert second == first

    # Reusing cache with different inline context re-evaluates mismatch with 0 fetcher calls.
    mismatch = audit_citations(
        "WrongAuthor et al. (1999) 10.1038/s41586-019-0969-x",
        cache_path=cache_file,
        rate_limit_rps=0.0,
        fetcher=fetcher,
    )
    assert calls == []
    assert mismatch[0].status == "METADATA_MISMATCH"
    assert mismatch[0].severity == Severity.WARN

    # Transient 429 error must not be persisted to cache.
    transient = audit_citations(
        ["10.1000/transient"],
        cache_path=cache_file,
        rate_limit_rps=0.0,
        fetcher=fetcher,
    )
    assert transient[0].status == "UNVERIFIED"
    assert len(calls) == 1
    calls.clear()
    audit_citations(
        ["10.1000/transient"],
        cache_path=cache_file,
        rate_limit_rps=0.0,
        fetcher=fetcher,
    )
    assert len(calls) == 1


def test_audit_citations_accepts_file_paths_and_bare_sequences(tmp_path: Path) -> None:
    md_file = tmp_path / "methods.md"
    md_file.write_text("Methods cited (He et al., 2011) 10.1000/from-file.", encoding="utf-8")

    def fetcher(url: str) -> tuple[int, dict[str, Any] | None]:
        if "10.1000/from-file" in url:
            return (
                200,
                _crossref_payload(authors=[{"family": "He", "given": "X"}], year=2011),
            )
        if "id=21536895" in url:
            return (
                200,
                _pubmed_payload("21536895", authors=[{"name": "Doe J"}], pubdate="2011"),
            )
        return (404, None)

    from_path = audit_citations(md_file, rate_limit_rps=0.0, fetcher=fetcher)
    from_str_path = audit_citations(str(md_file), rate_limit_rps=0.0, fetcher=fetcher)
    assert from_path == from_str_path
    assert from_path[0].status == "VERIFIED"

    from_seq = audit_citations(
        ["https://doi.org/10.1000/from-file", "21536895"],
        rate_limit_rps=0.0,
        fetcher=fetcher,
    )
    assert [(r.id_type, r.identifier, r.status) for r in from_seq] == [
        ("doi", "10.1000/from-file", "VERIFIED"),
        ("pmid", "21536895", "VERIFIED"),
    ]


def test_default_urllib_fetcher_user_agent_and_rate_limiter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import urllib.request

    observed_headers: list[tuple[str, str | None]] = []
    sleep_calls: list[float] = []

    class _FakeResponse:
        def __init__(self, payload: dict[str, Any], status: int = 200) -> None:
            self._body = json.dumps(payload).encode("utf-8")
            self.status = status

        def __enter__(self) -> "_FakeResponse":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def read(self) -> bytes:
            return self._body

    def fake_urlopen(req: urllib.request.Request, timeout: float = 8.0) -> _FakeResponse:
        observed_headers.append((req.full_url, req.get_header("User-agent")))
        return _FakeResponse(
            _crossref_payload(authors=[{"family": "He", "given": "X"}], year=2011)
        )

    monotonic_ticks = iter([100.0, 100.05, 100.2])
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr("biorigor.citations.time.monotonic", lambda: next(monotonic_ticks))
    monkeypatch.setattr("biorigor.citations.time.sleep", lambda dt: sleep_calls.append(dt))

    results = audit_citations(
        ["10.1000/a", "10.1000/b"],
        rate_limit_rps=5.0,
    )
    assert [r.status for r in results] == ["VERIFIED", "VERIFIED"]
    expected_ua = (
        "biorigor/0.1.0 "
        "(https://huggingface.co/GumbiiDigital; mailto:open-science@gumbiidigital.com)"
    )
    assert len(observed_headers) == 2
    assert all(ua == expected_ua for _, ua in observed_headers)
    assert len(sleep_calls) == 1
    assert pytest.approx(sleep_calls[0], abs=1e-6) == 0.15


def test_default_urllib_fetcher_http_and_json_errors(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import io
    import urllib.request
    from email.message import Message

    def fake_urlopen(req: urllib.request.Request, timeout: float = 8.0) -> Any:
        if "10.1000/404" in req.full_url:
            raise urllib.error.HTTPError(
                req.full_url, 404, "Not Found", Message(), io.BytesIO(b"")
            )
        if "10.1000/429" in req.full_url:
            raise urllib.error.HTTPError(
                req.full_url, 429, "Too Many Requests", Message(), io.BytesIO(b"")
            )
        if "10.1000/urlerr" in req.full_url:
            raise urllib.error.URLError("timed out")
        if "10.1000/badjson" in req.full_url:
            class _BadJsonResp:
                status = 200
                def __enter__(self) -> "_BadJsonResp":
                    return self
                def __exit__(self, *args: Any) -> None:
                    return None
                def read(self) -> bytes:
                    return b"{not-json"
            return _BadJsonResp()
        raise AssertionError(f"Unexpected URL: {req.full_url}")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    results = audit_citations(
        ["10.1000/404", "10.1000/429", "10.1000/urlerr", "10.1000/badjson"],
        rate_limit_rps=0.0,
    )
    assert [r.status for r in results] == [
        "NOT_FOUND",
        "UNVERIFIED",
        "UNVERIFIED",
        "UNVERIFIED",
    ]
    assert [r.severity for r in results] == [
        Severity.FAIL,
        Severity.WARN,
        Severity.WARN,
        Severity.WARN,
    ]

    assert audit_citations("No citations present here.", rate_limit_rps=0.0) == []
    with pytest.raises(FileNotFoundError):
        audit_citations(tmp_path / "does_not_exist.md", rate_limit_rps=0.0)


def test_audit_citations_http_exception_remote_disconnected_yields_unverified(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import urllib.request

    def raising_fetcher(url: str) -> tuple[int, dict[str, Any] | None]:
        raise http.client.RemoteDisconnected("Remote end closed connection")

    results = audit_citations(
        ["10.1000/remote-drop"],
        rate_limit_rps=0.0,
        fetcher=raising_fetcher,
    )
    assert len(results) == 1
    assert results[0].status == "UNVERIFIED"
    assert results[0].severity == Severity.WARN
    assert results[0].retracted is False

    # Also verify _default_urllib_fetcher catches http.client.HTTPException cleanly
    def fake_urlopen(req: urllib.request.Request, timeout: float = 8.0) -> Any:
        raise http.client.RemoteDisconnected("Remote end closed connection")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    default_results = audit_citations(["10.1000/remote-drop-default"], rate_limit_rps=0.0)
    assert len(default_results) == 1
    assert default_results[0].status == "UNVERIFIED"
    assert default_results[0].severity == Severity.WARN

