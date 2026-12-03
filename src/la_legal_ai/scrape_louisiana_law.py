"""Collect, normalize, validate, and publish Louisiana legal source corpora."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import sys
import time
import zipfile
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable
from urllib.parse import urljoin, urlparse, urlunparse
from xml.etree import ElementTree

import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


LEGIS_BASE = "https://legis.la.gov/legis/"
CONSTITUTION_TOC = "https://legis.la.gov/legis/Laws_Toc.aspx?folder=72"
REVISED_STATUTES_TOC = "https://legis.la.gov/legis/Laws_Toc.aspx?folder=75&level=Parent"
LAC_INDEX = "https://www.doa.la.gov/doa/osr/louisiana-administrative-code/"

# Louisiana uses ordinary decimals, deeper decimal suffixes, and Title 10
# UCC-style hyphens. One official citation currently contains a double period.
RS_SECTION_PATTERN = r"\d+(?:(?:\.{1,2}|-)\d+)*(?:[A-Za-z])?"
LAC_SECTION_MARKER = "[[LAC_SECTION]] "
LAC_TABLE_START_MARKER = "[TABLE START]"
LAC_TABLE_END_MARKER = "[TABLE END]"

DEFAULT_HEADERS = {
    "User-Agent": (
        "LouisianaLegalCorpusScraper/0.1 "
        "(research RAG corpus; contact: local-user-script)"
    )
}


@dataclass(frozen=True)
class Source:
    """A discovered official source document and its navigation context."""

    corpus: str
    url: str
    title: str = ""
    parent_url: str = ""
    last_amended: str = ""
    postback_target: str = ""
    postback_argument: str = ""


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def normalize_url(url: str) -> str:
    parsed = urlparse(url)
    parsed = parsed._replace(fragment="")
    return urlunparse(parsed)


def source_key(source: Source) -> str:
    if not source.postback_target:
        return hashlib.sha256(normalize_url(source.url).encode("utf-8")).hexdigest()[:24]
    postback_url = re.sub(r"&level=Parent\b", "", normalize_url(source.url), flags=re.I)
    key = "|".join(
        [
            postback_url,
            source.postback_target,
            source.postback_argument,
            source.title,
        ]
    )
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]


def ensure_dirs(out_dir: Path) -> dict[str, Path]:
    paths = {
        "out": out_dir,
        "raw": out_dir / "raw",
        "manifest": out_dir / "manifests",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def write_json_atomic(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def write_jsonl_atomic(path: Path, records: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as output:
        for record in records:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
    temporary.replace(path)


def normalized_record_text(value: object) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def validate_records(
    corpus: str,
    records: list[dict[str, object]],
    expected_source_urls: Iterable[str],
    source_errors: list[dict[str, str]],
    full_run: bool,
    discovered_top_level: int | None = None,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Enforce corpus identity, completeness, duplication, and content checks."""
    errors: list[str] = []
    warnings: list[str] = []
    deduplicated: list[dict[str, object]] = []
    by_identity: dict[str, dict[str, dict[str, object]]] = {}
    identical_duplicates = 0

    for record in records:
        text = normalized_record_text(record.get("text"))
        citation = normalized_record_text(record.get("citation"))
        source_url = normalized_record_text(record.get("source_url"))
        unit_type = str(record.get("unit_type") or "")
        if not text:
            errors.append(f"Empty record text from {source_url or 'unknown source'}")
            continue
        if not source_url:
            errors.append(f"Record has no source URL: {citation or 'unknown citation'}")
        if unit_type == "section" and not citation:
            errors.append(f"Section has no citation: {source_url or 'unknown source'}")

        text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if unit_type == "section":
            identity = f"{corpus}|section|{citation.casefold()}"
        else:
            identity = f"{corpus}|{unit_type}|{normalize_url(source_url)}|{text_hash}"
        record["text_hash"] = text_hash

        variants = by_identity.setdefault(identity, {})
        if text_hash in variants:
            identical_duplicates += 1
            continue

        if variants and corpus != "administrative_code":
            errors.append(f"Conflicting text for duplicate citation {citation!r}")
            continue

        if variants:
            for existing_record in variants.values():
                existing_record["citation_ambiguous"] = True
                existing_identity = administrative_variant_identity(identity, existing_record)
                existing_record["record_id"] = hashlib.sha256(existing_identity.encode("utf-8")).hexdigest()[:24]
            record["citation_ambiguous"] = True
            variant_identity = administrative_variant_identity(identity, record)
            record["record_id"] = hashlib.sha256(variant_identity.encode("utf-8")).hexdigest()[:24]
        else:
            record["record_id"] = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:24]

        variants[text_hash] = record
        deduplicated.append(record)

    expected = {normalize_url(url) for url in expected_source_urls}
    represented = {
        normalize_url(str(record.get("source_url") or ""))
        for record in deduplicated
        if record.get("source_url")
    }
    missing_sources = sorted(expected - represented)
    if missing_sources:
        errors.append(f"{len(missing_sources)} source(s) produced no records")
    if source_errors:
        errors.append(f"{len(source_errors)} source request(s) failed")
    if not deduplicated:
        errors.append("No records were extracted")

    if full_run and corpus == "constitution" and (discovered_top_level or 0) < 14:
        errors.append(f"Expected at least 14 constitutional articles; found {discovered_top_level or 0}")
    if full_run and corpus == "revised_statutes" and (discovered_top_level or 0) < 45:
        errors.append(f"Expected at least 45 Revised Statutes title links; found {discovered_top_level or 0}")
    if full_run and corpus == "administrative_code" and len(expected) < 100:
        errors.append(f"Expected at least 100 Administrative Code compilations; found {len(expected)}")
    section_count = sum(record.get("unit_type") == "section" for record in deduplicated)
    if full_run and corpus in {"constitution", "revised_statutes"}:
        section_ratio = section_count / len(deduplicated) if deduplicated else 0
        if section_ratio < 0.9:
            errors.append(f"Only {section_ratio:.1%} of legislative records were recognized as sections")
    if identical_duplicates:
        warnings.append(f"Removed {identical_duplicates} identical duplicate record(s)")

    ambiguous_citations: list[dict[str, object]] = []
    if corpus == "administrative_code":
        for variants in by_identity.values():
            if len(variants) < 2:
                continue
            records_for_citation = list(variants.values())
            if records_for_citation[0].get("unit_type") != "section":
                continue
            ambiguous_citations.append(
                {
                    "citation": records_for_citation[0].get("citation", ""),
                    "variant_count": len(records_for_citation),
                    "variants": [
                        {
                            "record_id": record.get("record_id", ""),
                            "source_url": record.get("source_url", ""),
                            "part": record.get("part", ""),
                            "chapter": record.get("chapter", ""),
                            "section_heading": record.get("section_heading", ""),
                            "text_hash": record.get("text_hash", ""),
                        }
                        for record in records_for_citation
                    ],
                }
            )
        if ambiguous_citations:
            ambiguous_record_count = sum(item["variant_count"] for item in ambiguous_citations)
            warnings.append(
                f"Preserved {ambiguous_record_count} records across "
                f"{len(ambiguous_citations)} ambiguous official citation(s)"
            )

    report: dict[str, object] = {
        "corpus": corpus,
        "status": "failed" if errors else "passed",
        "run_scope": "full" if full_run else "limited_by_max_pages",
        "validated_at": now_utc(),
        "records_before_deduplication": len(records),
        "records_published": len(deduplicated) if not errors else 0,
        "section_records": section_count,
        "front_matter_records": sum(record.get("unit_type") != "section" for record in deduplicated),
        "expected_sources": len(expected),
        "represented_sources": len(represented & expected),
        "missing_sources": missing_sources,
        "identical_duplicates_removed": identical_duplicates,
        "source_errors": source_errors,
        "ambiguous_citation_count": len(ambiguous_citations),
        "ambiguous_citations": ambiguous_citations,
        "errors": errors,
        "warnings": warnings,
    }
    if discovered_top_level is not None:
        report["discovered_top_level_links"] = discovered_top_level
    return deduplicated, report


def administrative_variant_identity(base_identity: str, record: dict[str, object]) -> str:
    locator_fields = (
        "source_url",
        "title_number",
        "part",
        "chapter",
        "subchapter",
        "section_heading",
        "text_hash",
    )
    locator = "|".join(normalized_record_text(record.get(field)) for field in locator_fields)
    return f"{base_identity}|variant|{locator}"


def url_key(url: str) -> str:
    return hashlib.sha256(normalize_url(url).encode("utf-8")).hexdigest()[:24]


def cache_extension(url: str) -> str:
    parsed = urlparse(url)
    ext = Path(parsed.path).suffix.lower()
    if ext not in {".html", ".htm", ".pdf", ".docx"}:
        ext = ".html"
    return ext


def fetch(session: requests.Session, url: str, raw_dir: Path, delay: float) -> bytes:
    """Return cached source bytes or download and persist them with polite delay."""
    cache_path = raw_dir / f"{url_key(url)}{cache_extension(url)}"
    if cache_path.exists():
        return cache_path.read_bytes()

    time.sleep(delay)
    response = session.get(url, timeout=60)
    response.raise_for_status()
    cache_path.write_bytes(response.content)
    return response.content


def fetch_source(session: requests.Session, source: Source, raw_dir: Path, delay: float) -> bytes:
    if not source.postback_target:
        return fetch(session, source.url, raw_dir, delay)

    cache_path = raw_dir / f"{source_key(source)}.html"
    if cache_path.exists():
        return cache_path.read_bytes()

    base_html = fetch(session, source.url, raw_dir, delay)
    soup = soup_from_html(base_html)
    form = soup.find("form")
    if not form:
        raise RuntimeError(f"No ASP.NET form found for postback: {source.url}")

    data = {}
    for field in form.find_all(["input", "select", "textarea"]):
        name = field.get("name")
        if not name:
            continue
        data[name] = field.get("value", "")
    data["__EVENTTARGET"] = source.postback_target
    data["__EVENTARGUMENT"] = source.postback_argument

    action = form.get("action") or source.url
    post_url = urljoin(source.url, action)
    time.sleep(delay)
    response = session.post(post_url, data=data, timeout=60)
    response.raise_for_status()
    cache_path.write_bytes(response.content)
    return response.content


def build_session() -> requests.Session:
    session = requests.Session()
    session.headers.update(DEFAULT_HEADERS)
    retry = Retry(
        total=3,
        connect=3,
        read=3,
        backoff_factor=0.3,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET", "POST"),
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=16, pool_maxsize=16)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def soup_from_html(content: bytes) -> BeautifulSoup:
    # Passing bytes lets BeautifulSoup honor legacy encodings declared by the site.
    return BeautifulSoup(content, "html.parser")


def compact_text(text: str) -> str:
    text = repair_text(text)
    lines = []
    for line in text.replace("\xa0", " ").splitlines():
        clean = re.sub(r"\s+", " ", line).strip()
        if clean:
            lines.append(clean)
    return "\n".join(lines)


def repair_text(text: str) -> str:
    text = html.unescape(text)
    if "\u00c2" in text or "\u00e2" in text or "\u00c3" in text:
        try:
            text = text.encode("latin-1").decode("utf-8")
        except UnicodeError:
            pass
    replacements = {
        "\u00c2\u00a7": "\u00a7",
        "\u00c2\u00b6": "\u00b6",
        "\u00e2\u20ac\u2122": "'",
        "\u00e2\u20ac\u02dc": "'",
        "\u00e2\u20ac\u0153": '"',
        "\u00e2\u20ac\u009d": '"',
        "\u00e2\u20ac\u201c": "-",
        "\u00e2\u20ac\u201d": "-",
        "\u00e2\u20ac\u00a2": "*",
        "\u00e2\u20ac\u00a6": "...",
    }
    for bad, good in replacements.items():
        text = text.replace(bad, good)
    return text


def visible_text(soup: BeautifulSoup) -> str:
    for tag in soup(["script", "style", "noscript", "img", "input", "button"]):
        tag.decompose()
    return compact_text(soup.get_text("\n"))


def main_content_text(soup: BeautifulSoup) -> str:
    candidates = [
        soup.find("main"),
        soup.find("article"),
        soup.find(id=re.compile(r"(lawdoc|divlaw|pagecontent|content|main)", re.I)),
    ]
    for candidate in candidates:
        if candidate:
            text = visible_text(BeautifulSoup(str(candidate), "html.parser"))
            if len(text) > 200:
                return text
    return visible_text(soup)


def allowed_legis_folder(corpus: str) -> str:
    return "72" if corpus == "constitution" else "75"


def legis_links(soup: BeautifulSoup, page_url: str, corpus: str) -> list[Source]:
    links: list[Source] = []
    for a in soup.find_all("a", href=True):
        href = a["href"]
        label = compact_text(a.get_text(" "))
        if not label:
            continue

        postback = re.search(r"__doPostBack\('([^']*)','([^']*)'\)", href)
        if postback and re.search(r"(ARTICLE|TITLE|\b§|RS|R\.S\.|Section|\d+)", label, re.I):
            links.append(
                Source(
                    corpus=corpus,
                    url=page_url,
                    title=label,
                    parent_url=page_url,
                    postback_target=postback.group(1),
                    postback_argument=postback.group(2),
                )
            )
            continue

        absolute = normalize_url(urljoin(page_url, href))
        if not absolute.startswith(LEGIS_BASE):
            continue
        if not re.search(r"/legis/(Law|Laws_Toc)\.aspx", absolute, re.I):
            continue
        if label.lower() in {"home", "laws", "table of contents"}:
            continue
        if "Laws_Toc.aspx" in absolute and f"folder={allowed_legis_folder(corpus)}" not in absolute:
            continue
        links.append(Source(corpus=corpus, url=absolute, title=label, parent_url=page_url))
    return links


def is_legis_document_url(url: str) -> bool:
    return bool(re.search(r"/legis/Law\.aspx\?", url, re.I))


def looks_like_legis_document(text: str, link_count: int) -> bool:
    if link_count:
        return False
    return bool(
        re.search(r"\b(Art\.|Article|§|RS|R\.S\.)\s*[A-Z0-9]", text)
        and len(text) > 250
    )


def crawl_legis(
    session: requests.Session,
    corpus: str,
    start_url: str,
    out_path: Path,
    raw_dir: Path,
    manifest_path: Path,
    delay: float,
    max_pages: int | None,
) -> None:
    """Traverse a Legislature corpus, normalize legal units, and validate output."""
    start_source = Source(corpus=corpus, url=start_url, title=corpus)
    queue: deque[Source] = deque([start_source])
    seen: set[str] = set()
    queued: set[str] = {source_key(start_source)}
    records: list[dict[str, object]] = []
    manifest_rows: list[dict[str, object]] = []
    expected_sources: list[str] = []
    discovered_document_urls: set[str] = set()
    source_errors: list[dict[str, str]] = []
    discovered_top_level = 0

    while queue:
        source = queue.popleft()
        url = normalize_url(source.url)
        seen_key = source_key(source)
        if seen_key in seen:
            continue
        if max_pages is not None and len(seen) >= max_pages:
            break
        seen.add(seen_key)

        try:
            content = fetch_source(session, source, raw_dir, delay)
            soup = soup_from_html(content)
            title = source.title or page_title(soup) or url

            child_links = legis_links(soup, url, corpus)
            for link in child_links:
                if is_legis_document_url(link.url):
                    discovered_document_urls.add(normalize_url(link.url))
                link_key = source_key(link)
                if link_key not in seen and link_key not in queued:
                    queue.append(link)
                    queued.add(link_key)

            pattern = r"^ARTICLE\s+(?:[IVXLCDM]+|\d+)\b" if corpus == "constitution" else r"^TITLE\s+\d+\b"
            discovered_top_level = max(
                discovered_top_level,
                sum(bool(re.search(pattern, link.title, re.I)) for link in child_links),
            )

            should_extract_text = is_legis_document_url(url) or not child_links
            text = extract_legis_document_text(soup) if should_extract_text else ""
            is_document_url = is_legis_document_url(url)
            is_record = bool(text) and (
                is_document_url or looks_like_legis_document(text, len(child_links))
            )
            if is_document_url or is_record:
                expected_sources.append(url)
            if is_record:
                record = build_legis_record(corpus, url, source.parent_url, title, text)
                records.append(record)

            manifest_rows.append({"url": url, "title": title, "is_document": is_legis_document_url(url)})
            print(f"[{corpus}] visited={len(seen)} records={len(records)} {title}", file=sys.stderr)
        except Exception as exc:
            source_errors.append({"url": url, "title": source.title, "error": str(exc)})
            manifest_rows.append({"url": url, "title": source.title, "error": str(exc)})
            print(f"[{corpus}] ERROR {url}: {exc}", file=sys.stderr)

    validation_sources: Iterable[str]
    if max_pages is None:
        validation_sources = discovered_document_urls
    else:
        validation_sources = expected_sources
    validated, report = validate_records(
        corpus,
        records,
        validation_sources,
        source_errors,
        full_run=max_pages is None,
        discovered_top_level=discovered_top_level,
    )
    write_json_atomic(manifest_path, manifest_rows)
    write_json_atomic(manifest_path.with_name(f"{corpus}_validation.json"), report)
    if report["status"] != "passed":
        out_path.unlink(missing_ok=True)
        raise RuntimeError(f"{corpus} validation failed; see {corpus}_validation.json")
    write_jsonl_atomic(out_path, validated)


def build_legis_record(corpus: str, url: str, parent_url: str, title: str, text: str) -> dict[str, object]:
    """Build one stable normalized Constitution or Revised Statutes record."""
    citation = detect_citation(title, text)
    if corpus == "revised_statutes":
        citation = normalize_revised_statute_citation(citation)
    metadata = parse_legis_metadata(corpus, citation, title, text)
    return {
        "corpus": corpus,
        "unit_type": "section" if metadata["section"] else "front_matter",
        "source_url": url,
        "parent_url": parent_url,
        "title": title,
        "title_number": metadata["title_number"],
        "article": metadata["article"],
        "part": metadata["part"],
        "chapter": metadata["chapter"],
        "subchapter": metadata["subchapter"],
        "section": metadata["section"],
        "section_heading": metadata["section_heading"],
        "citation": citation,
        "last_amended": "",
        "text": text,
        "scraped_at": now_utc(),
    }


def parse_legis_metadata(corpus: str, citation: str, title: str, text: str) -> dict[str, str]:
    """Derive hierarchy and heading metadata from a legislative document."""
    metadata = {
        "title_number": "",
        "article": "",
        "part": "",
        "chapter": "",
        "subchapter": "",
        "section": "",
        "section_heading": "",
    }
    lines = [line.strip() for line in text.splitlines() if line.strip()]

    if corpus == "constitution":
        match = re.search(
            r"\bCONST\s+(\d+)\s+(\d+(?:\.\d+)*(?:-[A-Za-z0-9]+)?)\b",
            citation,
            re.I,
        )
        if match:
            metadata["article"] = match.group(1)
            metadata["section"] = match.group(2)
        for line in lines:
            article_match = re.match(r"^(ARTICLE\s+[IVXLCDM]+\.?\s+.+)$", line, re.I)
            if article_match:
                metadata["article"] = metadata["article"] or article_match.group(1)
            if line.lower().startswith("section ") or line.startswith("\u00a7"):
                section_match = re.match(r"^(?:\u00a7\s*\d+(?:\.\d+)?\.?\s*)?(.+)$", line)
                if section_match:
                    metadata["section_heading"] = clean_legis_heading(section_match.group(1))
                break
        return metadata

    match = re.search(
        rf"\bR\.?S\.?\s+(\d+):\s*({RS_SECTION_PATTERN})(?=\b|$)",
        citation,
        re.I,
    )
    if match:
        metadata["title_number"] = match.group(1)
        metadata["section"] = match.group(2)

    for index, line in enumerate(lines):
        if not metadata["chapter"] and re.match(r"^Chapter\s+\d+", line, re.I):
            metadata["chapter"] = line
            continue
        if not metadata["part"] and re.match(r"^Part\s+[IVXLCDM\d]+", line, re.I):
            metadata["part"] = line
            continue
        if not metadata["subchapter"] and re.match(r"^(Subpart|Subchapter)", line, re.I):
            metadata["subchapter"] = line
            continue
        heading = revised_statute_heading_from_line(line, citation)
        if heading:
            metadata["section_heading"] = heading
            break
        if is_revised_statute_marker(line) and index + 1 < len(lines):
            candidate = lines[index + 1]
            if not is_revised_statute_marker(candidate) and not is_legis_hierarchy_heading(candidate):
                metadata["section_heading"] = clean_legis_heading(candidate)
                break

    if not metadata["section_heading"]:
        metadata["section_heading"] = infer_heading_after_citation(lines, citation)
    return metadata


def revised_statute_heading_from_line(line: str, citation: str) -> str:
    del citation
    match = revised_statute_marker_match(line)
    if match:
        return clean_legis_heading(match.group("heading"))
    return ""


def revised_statute_marker_match(line: str) -> re.Match[str] | None:
    return re.match(
        rf"^(?:\u00a7\s*|R\.?S\.?\s*\d+:\s*)"
        rf"(?P<section>{RS_SECTION_PATTERN})"
        rf"(?P<delimiter>\.(?=\s|$)|\s+|$)"
        rf"(?P<heading>.*)$",
        line,
        re.I,
    )


def is_revised_statute_marker(line: str) -> bool:
    return revised_statute_marker_match(line) is not None


def is_legis_hierarchy_heading(line: str) -> bool:
    return bool(re.match(r"^(?:TITLE|CHAPTER|PART|SUBPART|SUBCHAPTER)\b", line, re.I))


def infer_heading_after_citation(lines: list[str], citation: str) -> str:
    for index, line in enumerate(lines):
        if citation.lower() in line.lower() and index + 1 < len(lines):
            for candidate in lines[index + 1 :]:
                heading = revised_statute_heading_from_line(candidate, citation)
                if heading:
                    return heading
                if is_revised_statute_marker(candidate) or is_legis_hierarchy_heading(candidate):
                    continue
                return clean_legis_heading(candidate)
    return ""


def clean_legis_heading(heading: str) -> str:
    heading = re.sub(rf"^Section\s+{RS_SECTION_PATTERN}\.?\s*", "", heading, flags=re.I)
    return heading.strip(" .;-")


def extract_legis_document_text(soup: BeautifulSoup) -> str:
    return clean_legis_document_text(main_content_text(soup))


def clean_legis_document_text(text: str) -> str:
    skip_prefixes = (
        "Login",
        "Home",
        "Laws",
        "Bills",
        "Sessions",
        "House",
        "Senate",
        "Committees",
        "Legislators",
        "My Legis",
        "Sign-Up",
        "Other Sessions",
        "Miscellaneous Committees",
        "Scheduled Meetings",
        "Representatives",
        "Senators",
        "Caucuses and Delegations",
        "contact the webmaster",
        "If you experience any technical difficulties",
        "P.O. Box",
    )
    exact_boilerplate = (
        re.compile(r"Louisiana Laws\s*-\s*Louisiana State Legislature", re.I),
        re.compile(
            r"\d{4}\s+(?:(?:First|Second|Third)\s+)?(?:Regular|Extraordinary)\s+Session",
            re.I,
        ),
    )
    lines = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith(skip_prefixes):
            continue
        if any(pattern.fullmatch(line) for pattern in exact_boilerplate):
            continue
        lines.append(line)
    return "\n".join(lines).strip()


def page_title(soup: BeautifulSoup) -> str:
    if soup.title and soup.title.string:
        return compact_text(soup.title.string)
    heading = soup.find(["h1", "h2", "h3"])
    return compact_text(heading.get_text(" ")) if heading else ""


def detect_citation(title: str, text: str) -> str:
    haystack = f"{title}\n{text[:500]}"
    patterns = [
        r"\bCONST\s+\d+\s+\d+(?:\.\d+)*(?:-[A-Za-z0-9]+)?\b",
        rf"\bRS\s*\d+:\s*{RS_SECTION_PATTERN}(?=\b|$)",
        rf"\bR\.S\.\s*\d+:\s*{RS_SECTION_PATTERN}(?=\b|$)",
        r"\bArt(?:icle)?\.?\s+[IVXLCDM\d]+(?:,\s*§\s*\d+)?\b",
        rf"\b§\s*{RS_SECTION_PATTERN}(?=\b|$)",
    ]
    for pattern in patterns:
        match = re.search(pattern, haystack, re.I)
        if match:
            return match.group(0)
    return title


def normalize_revised_statute_citation(citation: str) -> str:
    return re.sub(r":\s+", ":", citation).strip()


def lac_docx_sources(session: requests.Session, raw_dir: Path, delay: float) -> list[Source]:
    html = fetch(session, LAC_INDEX, raw_dir, delay)
    soup = soup_from_html(html)
    sources: list[Source] = []

    for a in soup.find_all("a", href=True):
        href = a["href"]
        absolute = normalize_url(urljoin(LAC_INDEX, href))
        if not urlparse(absolute).path.lower().endswith(".docx"):
            continue
        title = compact_text(a.get_text(" "))
        if "title" not in title.lower():
            continue
        row = a.find_parent("tr")
        row_text = compact_text(row.get_text(" ")) if row else title
        last_amended = detect_lac_date(row_text)
        sources.append(
            Source(
                corpus="administrative_code",
                url=absolute,
                title=title,
                parent_url=LAC_INDEX,
                last_amended=last_amended,
            )
        )
    return dedupe_sources(sources)


def detect_lac_date(text: str) -> str:
    match = re.search(
        r"\b(January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}\b",
        text,
    )
    return match.group(0) if match else ""


def dedupe_sources(sources: Iterable[Source]) -> list[Source]:
    by_url: dict[str, Source] = {}
    for source in sources:
        by_url.setdefault(normalize_url(source.url), source)
    return list(by_url.values())


def scrape_lac(
    session: requests.Session,
    out_path: Path,
    raw_dir: Path,
    manifest_path: Path,
    delay: float,
    max_pages: int | None,
    workers: int,
) -> None:
    """Download Administrative Code DOCX files and publish section-level records."""
    sources = lac_docx_sources(session, raw_dir, delay)
    if max_pages is not None:
        sources = sources[:max_pages]

    def process_source(index_source: tuple[int, Source]) -> dict[str, object]:
        index, source = index_source
        try:
            local_session = build_session()
            docx_bytes = fetch(local_session, source.url, raw_dir, delay)
            paragraphs = extract_docx_paragraphs(docx_bytes)
            records = split_lac_records(source, paragraphs)
            return {"index": index, "source": source, "bytes": len(docx_bytes), "records": records}
        except Exception as exc:
            return {"index": index, "source": source, "error": str(exc), "records": []}

    source_items = list(enumerate(sources, start=1))
    worker_count = max(1, min(workers, len(source_items) or 1))
    if worker_count == 1:
        processed = list(map(process_source, source_items))
    else:
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            processed = list(executor.map(process_source, source_items))

    records: list[dict[str, object]] = []
    manifest_rows: list[dict[str, object]] = []
    source_errors: list[dict[str, str]] = []
    for result in processed:
        source = result["source"]
        assert isinstance(source, Source)
        source_records = result["records"]
        assert isinstance(source_records, list)
        records.extend(source_records)
        row = {
            "url": source.url,
            "title": source.title,
            "last_amended": source.last_amended,
            "bytes": result.get("bytes", 0),
            "records": len(source_records),
        }
        if "error" in result:
            row["error"] = result["error"]
            source_errors.append({"url": source.url, "title": source.title, "error": str(result["error"])})
        manifest_rows.append(row)
        print(
            f"[administrative_code] docx={result['index']}/{len(sources)} records={len(source_records)} {source.title}",
            file=sys.stderr,
        )

    validated, report = validate_records(
        "administrative_code",
        records,
        (source.url for source in sources),
        source_errors,
        full_run=max_pages is None,
    )
    write_json_atomic(manifest_path, manifest_rows)
    write_json_atomic(manifest_path.with_name("administrative_code_validation.json"), report)
    if report["status"] != "passed":
        out_path.unlink(missing_ok=True)
        raise RuntimeError("administrative_code validation failed; see administrative_code_validation.json")
    write_jsonl_atomic(out_path, validated)


def extract_docx_paragraphs(docx_bytes: bytes) -> list[str]:
    from io import BytesIO

    paragraphs: list[str] = []
    namespace = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    with zipfile.ZipFile(BytesIO(docx_bytes)) as archive:
        xml = archive.read("word/document.xml")
    root = ElementTree.fromstring(xml)
    body = root.find("./w:body", namespace)
    if body is None:
        return paragraphs
    for block_type, element in iter_docx_blocks(body, namespace):
        if block_type == "paragraph":
            line, style_name = docx_paragraph_text(element, namespace)
            if not line or re.fullmatch(r"TOC\d+", style_name, re.I):
                continue
            if style_name.casefold() == "section":
                line = f"{LAC_SECTION_MARKER}{line}"
            paragraphs.append(line)
        else:
            paragraphs.extend(docx_table_lines(element, namespace))
    return paragraphs


def iter_docx_blocks(
    parent: ElementTree.Element, namespace: dict[str, str]
) -> Iterable[tuple[str, ElementTree.Element]]:
    paragraph_tag = f"{{{namespace['w']}}}p"
    table_tag = f"{{{namespace['w']}}}tbl"
    for child in parent:
        if child.tag == paragraph_tag:
            yield "paragraph", child
        elif child.tag == table_tag:
            yield "table", child
        else:
            yield from iter_docx_blocks(child, namespace)


def docx_paragraph_text(
    paragraph: ElementTree.Element, namespace: dict[str, str]
) -> tuple[str, str]:
    style = paragraph.find("./w:pPr/w:pStyle", namespace)
    style_name = ""
    if style is not None:
        style_name = style.get(f"{{{namespace['w']}}}val", "")
    parts = [node.text or "" for node in paragraph.findall(".//w:t", namespace)]
    return clean_docx_text("".join(parts)), style_name


def clean_docx_text(text: str) -> str:
    text = re.sub(r"Error!\s*Bookmark not defined\.", "", text, flags=re.I)
    return compact_text(text)


def docx_table_lines(
    table: ElementTree.Element, namespace: dict[str, str]
) -> list[str]:
    lines = [LAC_TABLE_START_MARKER]
    value_attribute = f"{{{namespace['w']}}}val"
    for row_number, row in enumerate(table.findall("./w:tr", namespace), start=1):
        is_header = row.find("./w:trPr/w:tblHeader", namespace) is not None
        cells: list[str] = []
        column_number = 1
        for cell in row.findall("./w:tc", namespace):
            cell_paragraphs: list[str] = []
            for paragraph in cell.findall("./w:p", namespace):
                text, style_name = docx_paragraph_text(paragraph, namespace)
                if text and not re.fullmatch(r"TOC\d+", style_name, re.I):
                    cell_paragraphs.append(text)
            cell_text = " / ".join(cell_paragraphs) or "(blank)"
            span_element = cell.find("./w:tcPr/w:gridSpan", namespace)
            span = 1
            if span_element is not None:
                try:
                    span = max(1, int(span_element.get(value_attribute, "1")))
                except ValueError:
                    span = 1
            end_column = column_number + span - 1
            column_label = (
                f"Columns {column_number}-{end_column}" if span > 1 else f"Column {column_number}"
            )
            merge_element = cell.find("./w:tcPr/w:vMerge", namespace)
            if merge_element is not None:
                merge_value = merge_element.get(value_attribute, "continue") or "continue"
                column_label += f" ({'merged start' if merge_value == 'restart' else 'merged continuation'})"
            cells.append(f"{column_label}: {cell_text}")
            column_number = end_column + 1
        row_label = f"[TABLE {'HEADER ' if is_header else ''}ROW {row_number}]"
        lines.append(f"{row_label} {' | '.join(cells)}")
    lines.append(LAC_TABLE_END_MARKER)
    return lines


def extract_docx_text(docx_bytes: bytes) -> str:
    """Linearize DOCX paragraphs and tables into retrieval-preserving text."""
    return "\n".join(extract_docx_paragraphs(docx_bytes))


def split_lac_records(source: Source, paragraphs: list[str]) -> list[dict[str, object]]:
    """Reconstruct Administrative Code hierarchy and section records from DOCX blocks."""
    body = drop_lac_front_toc(paragraphs)
    has_section_markers = any(line.startswith(LAC_SECTION_MARKER) for line in body)
    title_number = detect_lac_title_number(source.title, body)
    title_heading = source.title
    current_part = ""
    current_chapter = ""
    current_subchapter = ""
    current_section = ""
    current_section_heading = ""
    current_lines: list[str] = []
    records: list[dict[str, object]] = []

    def flush_section() -> None:
        nonlocal current_lines
        text = "\n".join(current_lines).strip()
        if not text:
            return
        citation = lac_citation(title_number, current_part, current_section, source.title)
        records.append(
            {
                "corpus": "administrative_code",
                "unit_type": "section" if current_section else "front_matter",
                "source_url": source.url,
                "parent_url": source.parent_url,
                "title": title_heading,
                "title_number": title_number,
                "article": "",
                "part": current_part,
                "chapter": current_chapter,
                "subchapter": current_subchapter,
                "section": current_section,
                "section_heading": current_section_heading,
                "citation": citation,
                "last_amended": source.last_amended,
                "text": text,
                "scraped_at": now_utc(),
            }
        )
        current_lines = []

    for raw_line in body:
        is_styled_section = raw_line.startswith(LAC_SECTION_MARKER)
        line = normalize_lac_line(raw_line)
        if not line:
            continue

        if is_lac_title_heading(line):
            flush_section()
            title_heading = line
            heading_match = re.match(r"^Title\s+(\d+[A-Za-z]?)", line, re.I)
            if heading_match:
                title_number = heading_match.group(1)
            current_part = ""
            current_chapter = ""
            current_subchapter = ""
            current_section = ""
            current_section_heading = ""
            continue

        if is_lac_part_heading(line):
            flush_section()
            current_part = line
            current_chapter = ""
            current_subchapter = ""
            current_section = ""
            current_section_heading = ""
            continue

        if is_lac_chapter_heading(line):
            flush_section()
            current_chapter = line
            current_subchapter = ""
            current_section = ""
            current_section_heading = ""
            continue

        if is_lac_subchapter_heading(line):
            flush_section()
            current_subchapter = line
            current_section = ""
            current_section_heading = ""
            continue

        section_match = None
        if is_styled_section or not has_section_markers:
            section_match = re.match(
                r"^§+\s*(\d+(?:\.\d+)*(?:[A-Za-z](?=[.\s]|$))?"
                r"(?:-\d+(?:\.\d+)*(?:[A-Za-z](?=[.\s]|$))?)?)\.?\s*(.*)$",
                line,
            )
        if section_match:
            flush_section()
            current_section = section_match.group(1)
            current_section_heading = section_match.group(2).strip()
            current_lines = [line]
            continue

        if not current_lines and records:
            # Preserve non-section text that appears between structural headings.
            current_section = ""
            current_section_heading = ""
        current_lines.append(line)

    flush_section()
    return records


def drop_lac_front_toc(paragraphs: list[str]) -> list[str]:
    for index, line in enumerate(paragraphs):
        if re.fullmatch(r"Title\s+\d+[A-Za-z]?", line, re.I):
            return paragraphs[index:]
    return paragraphs


def detect_lac_title_number(source_title: str, body: list[str]) -> str:
    match = re.search(r"\bTitle\s+(\d+[A-Za-z]?)\b", source_title, re.I)
    if match:
        return match.group(1)
    for line in body[:20]:
        match = re.search(r"\bTitle\s+(\d+[A-Za-z]?)\b", line, re.I)
        if match:
            return match.group(1)
    return ""


def normalize_lac_line(line: str) -> str:
    if line.startswith(LAC_SECTION_MARKER):
        line = line[len(LAC_SECTION_MARKER) :]
    line = compact_text(line)
    line = re.sub(r"^§\s*§", "§§", line)
    # Some official DOCX headings omit the separator between the chapter
    # number and its name, for example "Chapter 12Local Educational Agency".
    line = re.sub(r"^(Chapter\s+\d+)(?=[A-Z][a-z])", r"\1 ", line)
    return line


def is_lac_title_heading(line: str) -> bool:
    return bool(re.fullmatch(r"Title\s+\d+[A-Za-z]?", line, re.I))


def is_lac_part_heading(line: str) -> bool:
    return bool(re.match(r"^Part\s+(?:[IVXLCDM]+|\d+)[A-Za-z]?(?:\.|\s|$)", line, re.I))


def is_lac_chapter_heading(line: str) -> bool:
    return bool(re.match(r"^Chapter\s+\d+[A-Za-z]?(?:\.|\s|$)", line, re.I))


def is_lac_subchapter_heading(line: str) -> bool:
    return bool(re.match(r"^Subchapter\s+(?:[A-Z]|[IVXLCDM]+|\d+)(?:\.|\s|$)", line, re.I))


def lac_citation(title_number: str, part: str, section: str, fallback: str) -> str:
    if not title_number or not section:
        return fallback
    part_match = re.match(r"^Part\s+((?:[IVXLCDM]+|\d+)[A-Za-z]?)", part, re.I)
    if part_match:
        return f"LAC {title_number}:{part_match.group(1).upper()}.{section}"
    return f"LAC {title_number}:{section}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Scrape official Louisiana legal sources for RAG.")
    parser.add_argument(
        "--corpus",
        choices=["all", "constitution", "revised_statutes", "administrative_code"],
        default="all",
        help="Corpus to scrape.",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("data"), help="Output directory.")
    parser.add_argument("--out", type=Path, help="Single JSONL output path for one-corpus runs.")
    parser.add_argument(
        "--delay",
        type=float,
        default=0.1,
        help="Delay between uncached HTTP requests. Cached files are never delayed.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Parallel workers for Administrative Code DOCX downloads/extraction.",
    )
    parser.add_argument("--max-pages", type=int, help="Limit visited pages/DOCX files for smoke testing.")
    return parser.parse_args()


def main() -> int:
    """Parse scraper options and run the selected Louisiana legal corpora."""
    args = parse_args()
    paths = ensure_dirs(args.out_dir)

    session = build_session()

    jobs: list[tuple[str, str]] = []
    if args.corpus in {"all", "constitution"}:
        jobs.append(("constitution", CONSTITUTION_TOC))
    if args.corpus in {"all", "revised_statutes"}:
        jobs.append(("revised_statutes", REVISED_STATUTES_TOC))

    if args.out and args.corpus in {"all"}:
        print("--out can only be used with a single corpus", file=sys.stderr)
        return 2

    for corpus, start_url in jobs:
        out_path = args.out if args.out else paths["out"] / f"{corpus}.jsonl"
        crawl_legis(
            session=session,
            corpus=corpus,
            start_url=start_url,
            out_path=out_path,
            raw_dir=paths["raw"],
            manifest_path=paths["manifest"] / f"{corpus}.json",
            delay=args.delay,
            max_pages=args.max_pages,
        )

    if args.corpus in {"all", "administrative_code"}:
        out_path = args.out if args.out else paths["out"] / "administrative_code.jsonl"
        scrape_lac(
            session=session,
            out_path=out_path,
            raw_dir=paths["raw"],
            manifest_path=paths["manifest"] / "administrative_code.json",
            delay=args.delay,
            max_pages=args.max_pages,
            workers=args.workers,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
