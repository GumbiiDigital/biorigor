"""Markdown-safe DOI/PMID extraction and cached Crossref/PubMed citation verification."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import http.client
import json
import os
from pathlib import Path
import re
import time
from typing import Any
import unicodedata
import urllib.error
import urllib.parse
import urllib.request

from biorigor.types import CitationCheck, Severity

USER_AGENT = (
    "biorigor/0.1.0 "
    "(https://huggingface.co/GumbiiDigital; mailto:open-science@gumbiidigital.com)"
)
CROSSREF_API_URL = "https://api.crossref.org/works/{doi}"
PUBMED_ESUMMARY_URL = (
    "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
    "?db=pubmed&id={pmid}&retmode=json"
)

_CONTEXT_WINDOW_CHARS = 120
_DOI_STRIP_CHARS = ".:`|*_,;\"'?!]"

_DOI_RE = re.compile(
    r"(?<![0-9.])10\.\d{4,9}/(?:[^\s,;()\]>\"'|`*]+|\([^\s,;()\]>\"'|`*]+\))+"
)
_PMID_RE = re.compile(r"\bPMID\s*[:#]?\s*(\d{5,9})\b", re.IGNORECASE)
_PUBMED_URL_RE = re.compile(
    r"https?://pubmed\.ncbi\.nlm\.nih\.gov/(\d{5,9})(?:/|\b)", re.IGNORECASE
)
_YEAR_RE = re.compile(r"\b((?:18|19|20)\d{2})\b")

_PARTICLE_PREFIX = r"(?:(?:van|von|der|den|de|del|della|la|le|da|dos|di)\s+){0,2}"
_SURNAME_PART = rf"{_PARTICLE_PREFIX}[A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÖØ-öø-ÿ'\-]{{1,40}}"
_MULTI_AUTHOR_YEAR_RE = re.compile(
    rf"(?P<surname>{_SURNAME_PART})"
    rf"(?:\s+et\s+al\.?|\s+(?:&|and)\s+{_SURNAME_PART})"
    r"(?:,\s*|\s*\(\s*|\s+)"
    r"(?P<year>19\d{2}|20\d{2})\b"
)
_SINGLE_AUTHOR_YEAR_RE = re.compile(
    rf"(?P<surname>{_SURNAME_PART})"
    r"(?:,\s*[A-Z](?:\.[A-Z]\.?|\.)?)?"
    r"(?:,\s*|\s*\(\s*)"
    r"(?P<year>19\d{2}|20\d{2})\b"
)

_NON_AUTHOR_WORDS = frozenset(
    {
        "accessed",
        "and",
        "april",
        "arxiv",
        "august",
        "bioinformatics",
        "biorxiv",
        "cell",
        "copyright",
        "december",
        "development",
        "doi",
        "february",
        "fig",
        "figure",
        "for",
        "from",
        "http",
        "https",
        "in",
        "jan",
        "january",
        "jul",
        "july",
        "jun",
        "june",
        "mar",
        "march",
        "may",
        "medrxiv",
        "nature",
        "nov",
        "november",
        "oct",
        "october",
        "on",
        "pmc",
        "pmcid",
        "pmid",
        "preprint",
        "published",
        "retrieved",
        "science",
        "section",
        "sep",
        "sept",
        "september",
        "table",
        "the",
        "url",
        "version",
        "with",
    }
)


def _normalize_doi(raw: str) -> str:
    """Normalize a raw DOI or DOI URL while preserving balanced parentheses."""
    cleaned = raw.strip()
    cleaned = re.sub(r"^doi:\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.rstrip(_DOI_STRIP_CHARS)
    while cleaned.endswith(")") and cleaned.count(")") > cleaned.count("("):
        cleaned = cleaned[:-1].rstrip(_DOI_STRIP_CHARS)
    return cleaned.lower()


def _fold_ascii(text: str) -> str:
    """Fold Unicode accents to lowercase ASCII for resilient surname matching."""
    decomposed = unicodedata.normalize("NFKD", text)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", stripped).strip().lower()


def _extract_inline_context(
    text: str, id_start: int, id_end: int
) -> tuple[str | None, int | None]:
    """Find the closest inline author surname and year within ±120 chars of an ID."""
    win_start = max(0, id_start - _CONTEXT_WINDOW_CHARS)
    win_end = min(len(text), id_end + _CONTEXT_WINDOW_CHARS)
    window = text[win_start:win_end]
    rel_start = id_start - win_start
    rel_end = id_end - win_start

    candidates: list[tuple[int, int, int, str, int]] = []
    for priority, pattern in ((0, _MULTI_AUTHOR_YEAR_RE), (1, _SINGLE_AUTHOR_YEAR_RE)):
        for match in pattern.finditer(window):
            m_start, m_end = match.span()
            if not (m_end <= rel_start or m_start >= rel_end):
                continue
            surname = re.sub(r"\s+", " ", match.group("surname")).strip()
            if _fold_ascii(surname) in _NON_AUTHOR_WORDS:
                continue
            year = int(match.group("year"))
            if m_end <= rel_start:
                dist = rel_start - m_end
                order_bias = 0
            else:
                dist = m_start - rel_end
                order_bias = 1
            candidates.append((dist, priority, order_bias, surname, year))

    if not candidates:
        return None, None
    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    _, _, _, best_author, best_year = candidates[0]
    return best_author, best_year


def _append_unique_entry(
    entries: list[dict[str, Any]],
    index_by_key: dict[tuple[str, str], int],
    *,
    identifier: str,
    id_type: str,
    context_author: str | None,
    context_year: int | None,
) -> None:
    """Insert a normalized citation or backfill missing context on repeat mentions."""
    key = (id_type, identifier)
    if key in index_by_key:
        existing = entries[index_by_key[key]]
        if existing["context_author"] is None and context_author is not None:
            existing["context_author"] = context_author
        if existing["context_year"] is None and context_year is not None:
            existing["context_year"] = context_year
        return
    index_by_key[key] = len(entries)
    entries.append(
        {
            "identifier": identifier,
            "id_type": id_type,
            "context_author": context_author,
            "context_year": context_year,
        }
    )


def extract_citations_with_context(text: str) -> list[dict[str, Any]]:
    """Extract normalized DOIs and PMIDs with optional ±120-char author/year context."""
    if not text:
        return []

    raw_hits: list[tuple[int, int, str, str]] = []
    for match in _DOI_RE.finditer(text):
        cleaned = _normalize_doi(match.group(0))
        if "/" in cleaned and not cleaned.endswith("/"):
            raw_hits.append((match.start(), match.end(), "doi", cleaned))

    for pattern in (_PMID_RE, _PUBMED_URL_RE):
        for match in pattern.finditer(text):
            raw_hits.append((match.start(), match.end(), "pmid", match.group(1)))

    raw_hits.sort(key=lambda item: item[0])

    entries: list[dict[str, Any]] = []
    index_by_key: dict[tuple[str, str], int] = {}
    for start, end, id_type, identifier in raw_hits:
        ctx_author, ctx_year = _extract_inline_context(text, start, end)
        _append_unique_entry(
            entries,
            index_by_key,
            identifier=identifier,
            id_type=id_type,
            context_author=ctx_author,
            context_year=ctx_year,
        )
    return entries


class _RateLimiter:
    """Monotonic interval limiter enforcing `rate_limit_rps` between live calls."""

    def __init__(self, rate_limit_rps: float) -> None:
        self._min_interval = 1.0 / rate_limit_rps if rate_limit_rps > 0 else 0.0
        self._last_ts: float | None = None

    def wait(self) -> None:
        if self._min_interval <= 0:
            return
        if self._last_ts is not None:
            elapsed = time.monotonic() - self._last_ts
            if elapsed < self._min_interval:
                time.sleep(self._min_interval - elapsed)
        self._last_ts = time.monotonic()


def _default_urllib_fetcher(
    url: str, timeout_s: float
) -> tuple[int, dict[str, Any] | None]:
    """Fetch JSON via stdlib urllib.request with polite User-Agent and clean closing."""
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            status = int(getattr(resp, "status", None) or resp.getcode() or 200)
            body = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        try:
            return int(exc.code), None
        finally:
            exc.close()
    except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError, ValueError):
        return 0, None

    try:
        parsed = json.loads(body)
    except json.JSONDecodeError:
        return status, None
    if not isinstance(parsed, dict):
        return status, None
    return status, parsed


def _build_lookup_url(id_type: str, identifier: str) -> str:
    """Build Crossref or NCBI E-utilities esummary URL for an identifier."""
    if id_type == "doi":
        encoded = urllib.parse.quote(identifier, safe="/()")
        return CROSSREF_API_URL.format(doi=encoded)
    encoded = urllib.parse.quote(identifier, safe="")
    return PUBMED_ESUMMARY_URL.format(pmid=encoded)


def _extract_crossref_year(message: dict[str, Any]) -> int | None:
    """Extract publication year from Crossref date-parts or fallback year field."""
    for key in (
        "published",
        "published-print",
        "published-online",
        "issued",
        "published-other",
        "created",
    ):
        block = message.get(key)
        if not isinstance(block, dict):
            continue
        date_parts = block.get("date-parts")
        if (
            isinstance(date_parts, list)
            and date_parts
            and isinstance(date_parts[0], list)
            and date_parts[0]
        ):
            raw_year = date_parts[0][0]
            try:
                year_int = int(raw_year)
            except (TypeError, ValueError):
                continue
            if 1800 <= year_int <= 2100:
                return year_int
    raw_year = message.get("year")
    if raw_year is not None:
        try:
            year_int = int(raw_year)
            if 1800 <= year_int <= 2100:
                return year_int
        except (TypeError, ValueError):
            pass
    return None


def _extract_crossref_authors(
    raw_authors: Any,
) -> tuple[list[str], list[str]]:
    """Extract formatted author strings and explicit surnames from Crossref JSON."""
    if not isinstance(raw_authors, list):
        return [], []
    authors: list[str] = []
    surnames: list[str] = []
    for item in raw_authors:
        if isinstance(item, dict):
            family = str(item.get("family", "")).strip()
            given = str(item.get("given", "")).strip()
            name = str(item.get("name", "")).strip()
            if family:
                surnames.append(family)
                authors.append(f"{family} {given}".strip())
            elif name:
                surnames.append(name)
                authors.append(name)
        elif isinstance(item, str) and item.strip():
            authors.append(item.strip())
            surnames.append(item.strip().split()[0])
    return authors, surnames


def _title_is_retracted(title: str | None) -> bool:
    if not title:
        return False
    lowered = title.strip().lower()
    return lowered.startswith(("retracted:", "[retracted]"))


def _parse_crossref_response(
    status_code: int, payload: dict[str, Any] | None
) -> dict[str, Any] | None:
    """Parse Crossref response into a normalized record, or None if transient/malformed."""
    if status_code == 404:
        return {
            "outcome": "NOT_FOUND",
            "title": None,
            "authors": [],
            "surnames": [],
            "year": None,
            "retracted": False,
            "note": "DOI not found in Crossref (HTTP 404).",
        }
    if status_code != 200 or not isinstance(payload, dict):
        return None
    message = payload.get("message")
    if not isinstance(message, dict):
        return None

    raw_title = message.get("title")
    title: str | None = None
    if isinstance(raw_title, list):
        for part in raw_title:
            if isinstance(part, str) and part.strip():
                title = part.strip()
                break
    elif isinstance(raw_title, str) and raw_title.strip():
        title = raw_title.strip()

    retracted = _title_is_retracted(title)
    update_to = message.get("update-to")
    if isinstance(update_to, list):
        for upd in update_to:
            if isinstance(upd, dict):
                upd_type = str(upd.get("type", "")).strip().lower()
                if upd_type in {"retraction", "retracted"}:
                    retracted = True
                    break
    relation = message.get("relation")
    if isinstance(relation, dict) and relation.get("is-retracted-by"):
        retracted = True

    authors, surnames = _extract_crossref_authors(message.get("author"))
    year = _extract_crossref_year(message)

    if retracted:
        return {
            "outcome": "RETRACTED",
            "title": title,
            "authors": authors,
            "surnames": surnames,
            "year": year,
            "retracted": True,
            "note": "Retracted publication flagged by Crossref.",
        }

    if not authors or year is None:
        return None

    return {
        "outcome": "FOUND",
        "title": title,
        "authors": authors,
        "surnames": surnames,
        "year": year,
        "retracted": False,
        "note": "Verified via Crossref.",
    }


def _extract_pubmed_surname(author_name: str) -> str:
    """Extract likely surname from PubMed author string like 'He X' or 'van der Maaten L'."""
    tokens = author_name.strip().split()
    if len(tokens) >= 2 and re.fullmatch(r"[A-Z]{1,4}\.?", tokens[-1]):
        return " ".join(tokens[:-1])
    return tokens[0] if tokens else author_name.strip()


def _parse_pubmed_response(
    pmid: str, status_code: int, payload: dict[str, Any] | None
) -> dict[str, Any] | None:
    """Parse NCBI esummary JSON into a normalized record, or None if transient/malformed."""
    if status_code == 404:
        return {
            "outcome": "NOT_FOUND",
            "title": None,
            "authors": [],
            "surnames": [],
            "year": None,
            "retracted": False,
            "note": "PMID not found in PubMed (HTTP 404).",
        }
    if status_code != 200 or not isinstance(payload, dict):
        return None
    result = payload.get("result")
    if not isinstance(result, dict):
        return None

    record = result.get(pmid)
    if isinstance(record, dict) and record.get("error"):
        return {
            "outcome": "NOT_FOUND",
            "title": None,
            "authors": [],
            "surnames": [],
            "year": None,
            "retracted": False,
            "note": "PMID not found in PubMed.",
        }
    if record is None:
        uids = result.get("uids")
        if isinstance(uids, list) and pmid not in uids and len(uids) == 0:
            return {
                "outcome": "NOT_FOUND",
                "title": None,
                "authors": [],
                "surnames": [],
                "year": None,
                "retracted": False,
                "note": "PMID not found in PubMed.",
            }
        return None
    if not isinstance(record, dict):
        return None

    raw_title = record.get("title")
    title = raw_title.strip() if isinstance(raw_title, str) and raw_title.strip() else None

    retracted = _title_is_retracted(title)
    pubtype = record.get("pubtype")
    if isinstance(pubtype, list):
        for pt in pubtype:
            if "retracted publication" in str(pt).strip().lower():
                retracted = True
                break

    authors: list[str] = []
    surnames: list[str] = []
    raw_authors = record.get("authors")
    if isinstance(raw_authors, list):
        for item in raw_authors:
            if isinstance(item, dict):
                name = str(item.get("name", "")).strip()
            elif isinstance(item, str):
                name = item.strip()
            else:
                name = ""
            if name:
                authors.append(name)
                surnames.append(_extract_pubmed_surname(name))

    year: int | None = None
    for date_key in ("pubdate", "epubdate", "year"):
        raw_date = record.get(date_key)
        if raw_date is not None:
            year_match = _YEAR_RE.search(str(raw_date))
            if year_match:
                year = int(year_match.group(1))
                break

    if retracted:
        return {
            "outcome": "RETRACTED",
            "title": title,
            "authors": authors,
            "surnames": surnames,
            "year": year,
            "retracted": True,
            "note": "Retracted publication flagged by PubMed.",
        }

    if not authors or year is None:
        return None

    return {
        "outcome": "FOUND",
        "title": title,
        "authors": authors,
        "surnames": surnames,
        "year": year,
        "retracted": False,
        "note": "Verified via PubMed.",
    }


def _author_matches(
    context_author: str, surnames: Sequence[str], authors: Sequence[str]
) -> bool:
    """Return True if inline context surname matches any resolved author cleanly."""
    target = _fold_ascii(context_author)
    if not target:
        return True
    target_tokens = target.split()
    target_last = target_tokens[-1]

    for candidate in surnames:
        norm = _fold_ascii(candidate)
        if norm == target or norm == target_last:
            return True
    pattern = re.compile(rf"\b{re.escape(target)}\b")
    for author in authors:
        if pattern.search(_fold_ascii(author)):
            return True
    return False


def _evaluate_record(
    entry: dict[str, Any], resolved: dict[str, Any] | None, *, unverified_note: str
) -> CitationCheck:
    """Build a CitationCheck by comparing a resolved record against inline context."""
    identifier = entry["identifier"]
    id_type = entry["id_type"]
    ctx_author = entry["context_author"]
    ctx_year = entry["context_year"]

    if resolved is None:
        return CitationCheck(
            identifier=identifier,
            id_type=id_type,
            status="UNVERIFIED",
            severity=Severity.WARN,
            title=None,
            authors=[],
            year=None,
            retracted=False,
            context_author=ctx_author,
            context_year=ctx_year,
            note=unverified_note,
        )

    outcome = resolved["outcome"]
    title = resolved.get("title")
    authors = list(resolved.get("authors", []))
    surnames = list(resolved.get("surnames", []))
    year = resolved.get("year")
    base_note = str(resolved.get("note", ""))

    if outcome == "NOT_FOUND":
        return CitationCheck(
            identifier=identifier,
            id_type=id_type,
            status="NOT_FOUND",
            severity=Severity.FAIL,
            title=None,
            authors=[],
            year=None,
            retracted=False,
            context_author=ctx_author,
            context_year=ctx_year,
            note=base_note,
        )

    if outcome == "RETRACTED":
        return CitationCheck(
            identifier=identifier,
            id_type=id_type,
            status="RETRACTED",
            severity=Severity.FAIL,
            title=title,
            authors=authors,
            year=year,
            retracted=True,
            context_author=ctx_author,
            context_year=ctx_year,
            note=base_note,
        )

    mismatches: list[str] = []
    if ctx_author is not None and authors and not _author_matches(ctx_author, surnames, authors):
        mismatches.append(f"inline author '{ctx_author}' not found in metadata authors")
    if ctx_year is not None and year is not None and abs(ctx_year - year) > 1:
        mismatches.append(f"inline year {ctx_year} differs from published year {year}")

    if mismatches:
        return CitationCheck(
            identifier=identifier,
            id_type=id_type,
            status="METADATA_MISMATCH",
            severity=Severity.WARN,
            title=title,
            authors=authors,
            year=year,
            retracted=False,
            context_author=ctx_author,
            context_year=ctx_year,
            note="Metadata mismatch: " + "; ".join(mismatches) + ".",
        )

    return CitationCheck(
        identifier=identifier,
        id_type=id_type,
        status="VERIFIED",
        severity=Severity.PASS,
        title=title,
        authors=authors,
        year=year,
        retracted=False,
        context_author=ctx_author,
        context_year=ctx_year,
        note=base_note,
    )


def _load_cache(cache_file: Path | None) -> dict[str, dict[str, Any]]:
    if cache_file is None or not cache_file.is_file():
        return {}
    try:
        raw = json.loads(cache_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(raw, dict):
        return {}
    return {str(k): v for k, v in raw.items() if isinstance(v, dict)}


def _save_cache(cache_file: Path | None, cache: dict[str, dict[str, Any]]) -> None:
    if cache_file is None:
        return
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_file = cache_file.with_name(f".{cache_file.name}.{os.getpid()}.tmp")
    tmp_file.write_text(json.dumps(cache, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp_file, cache_file)


def _resolve_source_entries(source: str | Path | Sequence[str]) -> list[dict[str, Any]]:
    """Load citations from a file path, raw text, or sequence of DOI/PMID strings."""
    if isinstance(source, Path):
        if not source.is_file():
            raise FileNotFoundError(f"Citation source file not found: {source}")
        return extract_citations_with_context(source.read_text(encoding="utf-8"))

    if isinstance(source, str):
        if "\n" not in source and len(source) <= 1024:
            candidate = Path(source)
            try:
                if candidate.is_file():
                    return extract_citations_with_context(candidate.read_text(encoding="utf-8"))
            except OSError:
                pass
        return extract_citations_with_context(source)

    if isinstance(source, Sequence) and not isinstance(source, (bytes, bytearray)):
        entries: list[dict[str, Any]] = []
        index_by_key: dict[tuple[str, str], int] = {}
        for item in source:
            text = str(item).strip()
            if not text:
                continue
            if re.fullmatch(r"\d{5,9}", text):
                _append_unique_entry(
                    entries,
                    index_by_key,
                    identifier=text,
                    id_type="pmid",
                    context_author=None,
                    context_year=None,
                )
            else:
                for parsed in extract_citations_with_context(text):
                    _append_unique_entry(
                        entries,
                        index_by_key,
                        identifier=parsed["identifier"],
                        id_type=parsed["id_type"],
                        context_author=parsed["context_author"],
                        context_year=parsed["context_year"],
                    )
        return entries

    raise TypeError(
        f"Unsupported source type {type(source).__name__!r}; expected str, Path, or Sequence[str]."
    )


def audit_citations(
    source: str | Path | Sequence[str],
    *,
    cache_path: str | Path | None = None,
    timeout_s: float = 8.0,
    rate_limit_rps: float = 5.0,
    offline: bool = False,
    fetcher: Callable[[str], tuple[int, dict[str, Any] | None]] | None = None,
) -> list[CitationCheck]:
    """Extract DOIs/PMIDs from `source` and verify them against Crossref/PubMed."""
    entries = _resolve_source_entries(source)
    if not entries:
        return []

    cache_file = Path(cache_path) if cache_path is not None else None
    cache = _load_cache(cache_file)
    cache_dirty = False
    limiter = _RateLimiter(rate_limit_rps)
    active_fetcher = (
        fetcher if fetcher is not None else lambda url: _default_urllib_fetcher(url, timeout_s)
    )

    results: list[CitationCheck] = []
    for entry in entries:
        id_type = entry["id_type"]
        identifier = entry["identifier"]
        cache_key = f"{id_type}:{identifier}"

        if cache_key in cache:
            results.append(
                _evaluate_record(
                    entry,
                    cache[cache_key],
                    unverified_note="Unverified cached entry.",
                )
            )
            continue

        if offline:
            results.append(
                _evaluate_record(
                    entry,
                    None,
                    unverified_note="Offline mode: live lookup skipped (cache miss).",
                )
            )
            continue

        url = _build_lookup_url(id_type, identifier)
        limiter.wait()
        try:
            status_code, payload = active_fetcher(url)
        except (
            urllib.error.URLError,
            http.client.HTTPException,
            TimeoutError,
            OSError,
            json.JSONDecodeError,
            ValueError,
        ) as exc:
            results.append(
                _evaluate_record(
                    entry,
                    None,
                    unverified_note=f"Network error during lookup: {exc}",
                )
            )
            continue

        if id_type == "doi":
            resolved = _parse_crossref_response(status_code, payload)
        else:
            resolved = _parse_pubmed_response(identifier, status_code, payload)

        if resolved is None:
            if status_code not in (0, 200):
                note = f"Upstream lookup returned HTTP {status_code}; marked UNVERIFIED."
            elif status_code == 0:
                note = "Network error during lookup; marked UNVERIFIED."
            else:
                note = "Malformed or incomplete metadata payload; marked UNVERIFIED."
            results.append(_evaluate_record(entry, None, unverified_note=note))
            continue

        cache[cache_key] = resolved
        cache_dirty = True
        results.append(_evaluate_record(entry, resolved, unverified_note=""))

    if cache_dirty:
        _save_cache(cache_file, cache)

    return results
