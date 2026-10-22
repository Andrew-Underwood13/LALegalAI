from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from .paths import DATA_DIR, REPORTS_DIR
from typing import Iterable
from urllib.parse import urlparse


CORPUS_FILES = {
    "constitution": "constitution.jsonl",
    "revised_statutes": "revised_statutes.jsonl",
    "administrative_code": "administrative_code.jsonl",
}

EXPECTED_HOSTS = {
    "constitution": {"legis.la.gov"},
    "revised_statutes": {"legis.la.gov"},
    "administrative_code": {"www.doa.la.gov", "doa.la.gov"},
}

REQUIRED_FIELDS = {
    "corpus",
    "unit_type",
    "source_url",
    "citation",
    "text",
    "record_id",
    "text_hash",
}

BOILERPLATE_PATTERNS = {
    "legislature_page_header": re.compile(
        r"Louisiana Laws\s*-\s*Louisiana State Legislature", re.IGNORECASE
    ),
    "session_banner": re.compile(r"\b\d{4} Regular Session\b", re.IGNORECASE),
    "word_toc_marker": re.compile(r"\bTOC[123]\b"),
    "internal_section_marker": re.compile(r"LAC_SECTION_MARKER|__LAC_SECTION__"),
    "html_markup": re.compile(r"</?(?:html|body|div|span|table|tr|td|script)\b", re.IGNORECASE),
    "replacement_character": re.compile("\ufffd"),
}

SHORT_DISPOSITION_PATTERN = re.compile(
    r"\b(?:Blank|Omitted|Repealed|Redesignated|Reserved|Terminated)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Finding:
    severity: str
    code: str
    corpus: str
    line_number: int
    record_id: str
    citation: str
    source_url: str
    message: str

    def as_dict(self) -> dict[str, object]:
        return {
            "severity": self.severity,
            "code": self.code,
            "corpus": self.corpus,
            "line_number": self.line_number,
            "record_id": self.record_id,
            "citation": self.citation,
            "source_url": self.source_url,
            "message": self.message,
        }


def normalized_text(value: object) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def percentile(values: list[int], fraction: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    index = round((len(ordered) - 1) * fraction)
    return ordered[index]


def make_finding(
    severity: str,
    code: str,
    corpus: str,
    line_number: int,
    record: dict[str, object],
    message: str,
) -> Finding:
    return Finding(
        severity=severity,
        code=code,
        corpus=corpus,
        line_number=line_number,
        record_id=str(record.get("record_id") or ""),
        citation=str(record.get("citation") or ""),
        source_url=str(record.get("source_url") or ""),
        message=message,
    )


def audit_record(
    record: dict[str, object], corpus: str, line_number: int
) -> tuple[list[Finding], Counter[str]]:
    findings: list[Finding] = []
    markers: Counter[str] = Counter()
    raw_text = str(record.get("text") or "")
    text = normalized_text(raw_text)
    citation = normalized_text(record.get("citation"))
    unit_type = normalized_text(record.get("unit_type"))
    source_url = normalized_text(record.get("source_url"))

    for field in sorted(REQUIRED_FIELDS):
        if not normalized_text(record.get(field)):
            findings.append(
                make_finding(
                    "error",
                    "missing_required_field",
                    corpus,
                    line_number,
                    record,
                    f"Required field is empty: {field}",
                )
            )

    if normalized_text(record.get("corpus")) != corpus:
        findings.append(
            make_finding(
                "error",
                "corpus_mismatch",
                corpus,
                line_number,
                record,
                f"Record corpus is {record.get('corpus')!r}",
            )
        )

    parsed_url = urlparse(source_url)
    if parsed_url.scheme != "https" or parsed_url.hostname not in EXPECTED_HOSTS[corpus]:
        findings.append(
            make_finding(
                "error",
                "unexpected_source_url",
                corpus,
                line_number,
                record,
                f"Unexpected official-source URL: {source_url or '(empty)'}",
            )
        )

    calculated_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if record.get("text_hash") != calculated_hash:
        findings.append(
            make_finding(
                "error",
                "text_hash_mismatch",
                corpus,
                line_number,
                record,
                "Stored text_hash does not match normalized text",
            )
        )

    if unit_type == "section":
        section = normalized_text(record.get("section"))
        if not section:
            findings.append(
                make_finding(
                    "warning",
                    "section_number_missing",
                    corpus,
                    line_number,
                    record,
                    "Section record has no section metadata",
                )
            )
        if corpus == "revised_statutes" and ":" in section:
            findings.append(
                make_finding(
                    "error",
                    "revised_statute_section_contains_title",
                    corpus,
                    line_number,
                    record,
                    "Revised Statutes section metadata must contain only the value after the colon",
                )
            )
        if corpus == "revised_statutes" and re.search(r":\s+", citation):
            findings.append(
                make_finding(
                    "error",
                    "revised_statute_citation_spacing",
                    corpus,
                    line_number,
                    record,
                    "Revised Statutes citation contains whitespace after the title colon",
                )
            )
        if len(text) < 80:
            section_heading = normalized_text(record.get("section_heading"))
            if text.casefold() == citation.casefold():
                findings.append(
                    make_finding(
                        "warning",
                        "citation_only_section",
                        corpus,
                        line_number,
                        record,
                        "Official source record contains a citation but no provision text",
                    )
                )
            elif SHORT_DISPOSITION_PATTERN.search(f"{text} {section_heading}"):
                markers["short_disposition_sections"] += 1
            else:
                markers["short_complete_sections"] += 1
        if corpus == "administrative_code" and "\u00a7" not in text:
            findings.append(
                make_finding(
                    "warning",
                    "section_marker_missing",
                    corpus,
                    line_number,
                    record,
                    "Administrative Code section text has no section symbol",
                )
            )
        if corpus == "constitution" and not re.search(r"(?:\u00a7|Section\s+)\s*" + re.escape(str(record.get("section") or "")), text, re.IGNORECASE):
            findings.append(
                make_finding(
                    "warning",
                    "section_marker_missing",
                    corpus,
                    line_number,
                    record,
                    "Constitution section number was not found in its text",
                )
            )

    if unit_type not in {"section", "front_matter"}:
        findings.append(
            make_finding(
                "warning",
                "unexpected_unit_type",
                corpus,
                line_number,
                record,
                f"Unexpected unit_type: {unit_type or '(empty)'}",
            )
        )

    lines = [line.strip() for line in str(record.get("text") or "").splitlines() if line.strip()]
    adjacent_repeats = sum(left == right for left, right in zip(lines, lines[1:]))
    if adjacent_repeats:
        markers["adjacent_repeated_lines"] += 1

    for marker_name, pattern in BOILERPLATE_PATTERNS.items():
        if pattern.search(str(record.get("text") or "")):
            markers[marker_name] += 1
            if marker_name in {
                "word_toc_marker",
                "internal_section_marker",
                "html_markup",
                "replacement_character",
            }:
                findings.append(
                    make_finding(
                        "warning",
                        marker_name,
                        corpus,
                        line_number,
                        record,
                        f"Text contains suspicious marker: {marker_name}",
                    )
                )

    table_starts = raw_text.count("[TABLE START]")
    table_ends = raw_text.count("[TABLE END]")
    if table_starts:
        markers["structured_tables"] += table_starts
    if table_starts != table_ends:
        findings.append(
            make_finding(
                "error",
                "unbalanced_table_markers",
                corpus,
                line_number,
                record,
                f"Found {table_starts} table starts and {table_ends} table ends",
            )
        )

    return findings, markers


def audit_file(path: Path, corpus: str) -> tuple[list[dict[str, object]], list[Finding], dict[str, object]]:
    records: list[dict[str, object]] = []
    findings: list[Finding] = []
    marker_counts: Counter[str] = Counter()
    unit_counts: Counter[str] = Counter()
    text_lengths: list[int] = []
    seen_record_ids: dict[str, int] = {}

    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                findings.append(
                    Finding(
                        "error",
                        "invalid_json",
                        corpus,
                        line_number,
                        "",
                        "",
                        "",
                        str(exc),
                    )
                )
                continue
            if not isinstance(record, dict):
                findings.append(
                    Finding(
                        "error",
                        "non_object_record",
                        corpus,
                        line_number,
                        "",
                        "",
                        "",
                        "JSONL line is not an object",
                    )
                )
                continue

            records.append(record)
            text_lengths.append(len(normalized_text(record.get("text"))))
            unit_counts[normalized_text(record.get("unit_type")) or "(empty)"] += 1
            record_findings, record_markers = audit_record(record, corpus, line_number)
            findings.extend(record_findings)
            marker_counts.update(record_markers)

            record_id = normalized_text(record.get("record_id"))
            if record_id and record_id in seen_record_ids:
                findings.append(
                    make_finding(
                        "error",
                        "duplicate_record_id",
                        corpus,
                        line_number,
                        record,
                        f"record_id also appears on line {seen_record_ids[record_id]}",
                    )
                )
            elif record_id:
                seen_record_ids[record_id] = line_number

    statistics = {
        "path": str(path),
        "file_size_bytes": path.stat().st_size,
        "file_sha256": sha256_file(path),
        "record_count": len(records),
        "unit_type_counts": dict(sorted(unit_counts.items())),
        "text_length_characters": {
            "minimum": min(text_lengths, default=0),
            "p10": percentile(text_lengths, 0.10),
            "median": percentile(text_lengths, 0.50),
            "p90": percentile(text_lengths, 0.90),
            "maximum": max(text_lengths, default=0),
        },
        "text_marker_counts": dict(sorted(marker_counts.items())),
    }
    return records, findings, statistics


def group_key(record: dict[str, object], corpus: str) -> str:
    if corpus == "constitution":
        return normalized_text(record.get("article")) or "unknown"
    if corpus == "administrative_code":
        return normalized_text(record.get("title_number")) or "unknown"
    match = re.match(r"RS\s+(\d+)", normalized_text(record.get("citation")), re.IGNORECASE)
    return match.group(1) if match else "unknown"


def stratified_sample(
    records: Iterable[dict[str, object]], corpus: str, sample_size: int
) -> list[dict[str, object]]:
    groups: dict[str, list[dict[str, object]]] = defaultdict(list)
    for record in records:
        if record.get("unit_type") == "section":
            groups[group_key(record, corpus)].append(record)
    for grouped_records in groups.values():
        grouped_records.sort(key=lambda item: (str(item.get("citation")), str(item.get("record_id"))))

    def natural_group_key(value: str) -> tuple[int, object]:
        return (0, int(value)) if value.isdigit() else (1, value)

    selected: list[dict[str, object]] = []
    ordered_groups = sorted(groups, key=natural_group_key)
    if sample_size > 0 and len(ordered_groups) > sample_size:
        if sample_size == 1:
            ordered_groups = [ordered_groups[len(ordered_groups) // 2]]
        else:
            ordered_groups = [
                ordered_groups[round(index * (len(ordered_groups) - 1) / (sample_size - 1))]
                for index in range(sample_size)
            ]
    round_number = 0
    while len(selected) < sample_size and ordered_groups:
        remaining_groups: list[str] = []
        for key in ordered_groups:
            group = groups[key]
            if round_number < len(group):
                index = (len(group) // 2 + round_number) % len(group)
                candidate = group[index]
                if candidate not in selected:
                    selected.append(candidate)
                    if len(selected) == sample_size:
                        break
            if round_number + 1 < len(group):
                remaining_groups.append(key)
        ordered_groups = remaining_groups
        round_number += 1
    return selected


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_findings(path: Path, findings: Iterable[Finding]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for finding in findings:
            handle.write(json.dumps(finding.as_dict(), ensure_ascii=False) + "\n")


def write_review_sample(path: Path, samples: Iterable[tuple[str, dict[str, object]]]) -> None:
    columns = [
        "corpus",
        "record_id",
        "citation",
        "title_number",
        "article",
        "part",
        "chapter",
        "subchapter",
        "section",
        "section_heading",
        "source_url",
        "text_preview",
        "full_text",
        "citation_matches_source",
        "heading_matches_source",
        "text_matches_source",
        "hierarchy_matches_source",
        "review_status",
        "review_notes",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for corpus, record in samples:
            row = {column: "" for column in columns}
            row.update({column: record.get(column, "") for column in columns if column in record})
            row["corpus"] = corpus
            row["text_preview"] = normalized_text(record.get("text"))[:500]
            row["full_text"] = record.get("text", "")
            writer.writerow(row)


def write_review_html(path: Path, samples: Iterable[tuple[str, dict[str, object]]]) -> None:
    records = []
    for corpus, record in samples:
        records.append(
            {
                "corpus": corpus,
                "record_id": record.get("record_id", ""),
                "citation": record.get("citation", ""),
                "title_number": record.get("title_number", ""),
                "article": record.get("article", ""),
                "part": record.get("part", ""),
                "chapter": record.get("chapter", ""),
                "subchapter": record.get("subchapter", ""),
                "section": record.get("section", ""),
                "section_heading": record.get("section_heading", ""),
                "source_url": record.get("source_url", ""),
                "full_text": record.get("text", ""),
            }
        )
    embedded_records = json.dumps(records, ensure_ascii=True).replace("</", "<\\/")
    review_version = hashlib.sha256(embedded_records.encode("utf-8")).hexdigest()[:12]
    title = html.escape("Louisiana Legal Corpus Manual Review")
    document = r'''<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>__TITLE__</title>
  <style>
    :root {
      color-scheme: light;
      --ink: #17212b;
      --muted: #5e6b76;
      --line: #cbd3d9;
      --soft: #f3f6f7;
      --paper: #ffffff;
      --navy: #16324f;
      --teal: #087f73;
      --green: #217346;
      --red: #ad2e24;
      --amber: #9a6700;
      --focus: #0b70c9;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      min-width: 320px;
      background: var(--paper);
      color: var(--ink);
      font: 15px/1.5 "Segoe UI", Arial, sans-serif;
      letter-spacing: 0;
    }
    button, input, select, textarea { font: inherit; letter-spacing: 0; }
    button, a { -webkit-tap-highlight-color: transparent; }
    button:focus-visible, a:focus-visible, input:focus-visible, select:focus-visible, textarea:focus-visible {
      outline: 3px solid rgba(11, 112, 201, .28);
      outline-offset: 2px;
    }
    .topbar {
      min-height: 68px;
      display: flex;
      align-items: center;
      gap: 18px;
      padding: 10px 18px;
      border-bottom: 1px solid var(--line);
      background: var(--navy);
      color: white;
    }
    .brand { min-width: 230px; }
    .brand strong { display: block; font-size: 17px; }
    .brand span { color: #cbd9e5; font-size: 13px; }
    .progress-wrap { flex: 1; min-width: 150px; }
    .progress-label { display: flex; justify-content: space-between; margin-bottom: 5px; font-size: 13px; }
    .progress-track { height: 7px; overflow: hidden; background: #425a70; border-radius: 3px; }
    .progress-fill { height: 100%; width: 0; background: #5ed0b8; transition: width .2s ease; }
    .export-button {
      border: 1px solid #8fa5b8;
      border-radius: 5px;
      padding: 8px 12px;
      background: white;
      color: var(--navy);
      cursor: pointer;
      font-weight: 650;
      white-space: nowrap;
    }
    .workspace { height: calc(100vh - 68px); display: grid; grid-template-columns: 310px minmax(0, 1fr); }
    .sidebar { min-height: 0; display: flex; flex-direction: column; border-right: 1px solid var(--line); background: var(--soft); }
    .filters { padding: 12px; display: grid; gap: 8px; border-bottom: 1px solid var(--line); }
    .filter-row { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
    .filters input, .filters select {
      width: 100%; min-width: 0; height: 36px; border: 1px solid #aeb9c1; border-radius: 4px; background: white; padding: 6px 9px;
    }
    .record-list { margin: 0; padding: 8px; list-style: none; overflow: auto; }
    .record-button {
      width: 100%; min-height: 58px; display: grid; grid-template-columns: 8px 1fr; gap: 9px; align-items: stretch;
      border: 1px solid transparent; border-radius: 5px; padding: 8px; background: transparent; color: var(--ink); text-align: left; cursor: pointer;
    }
    .record-button:hover { background: white; border-color: var(--line); }
    .record-button.active { background: white; border-color: #8798a6; box-shadow: 0 1px 3px rgba(0, 0, 0, .08); }
    .status-strip { width: 6px; border-radius: 2px; background: #aeb9c1; }
    .status-strip.pass { background: var(--green); }
    .status-strip.needs_review { background: var(--red); }
    .record-citation { display: block; font-weight: 700; overflow-wrap: anywhere; }
    .record-meta { display: block; color: var(--muted); font-size: 12px; margin-top: 2px; }
    .empty-list { padding: 24px 12px; color: var(--muted); text-align: center; }
    .main { min-width: 0; min-height: 0; display: grid; grid-template-rows: auto auto minmax(0, 1fr) auto; }
    .record-header { padding: 18px 24px 12px; border-bottom: 1px solid var(--line); }
    .record-header h1 { margin: 0; font-size: 24px; line-height: 1.25; overflow-wrap: anywhere; }
    .heading { margin: 4px 0 0; color: var(--muted); font-size: 16px; }
    .header-actions { margin-top: 12px; display: flex; flex-wrap: wrap; gap: 8px; }
    .command {
      display: inline-flex; align-items: center; min-height: 36px; border: 1px solid #9aa8b3; border-radius: 5px;
      padding: 7px 11px; background: white; color: var(--navy); text-decoration: none; cursor: pointer; font-weight: 650;
    }
    .command.primary { border-color: var(--teal); background: var(--teal); color: white; }
    .hierarchy { padding: 10px 24px; display: flex; flex-wrap: wrap; gap: 6px 16px; border-bottom: 1px solid var(--line); background: #f8fafb; }
    .hierarchy-item { min-width: 130px; }
    .hierarchy-label { display: block; color: var(--muted); font-size: 11px; text-transform: uppercase; font-weight: 700; }
    .hierarchy-value { display: block; overflow-wrap: anywhere; }
    .content-grid { min-height: 0; display: grid; grid-template-columns: minmax(0, 1.45fr) minmax(310px, .55fr); }
    .text-pane { min-width: 0; min-height: 0; display: flex; flex-direction: column; border-right: 1px solid var(--line); }
    .pane-title { margin: 0; padding: 10px 18px; border-bottom: 1px solid var(--line); font-size: 14px; }
    .legal-text {
      margin: 0; padding: 18px; overflow: auto; white-space: pre-wrap; overflow-wrap: anywhere;
      font: 15px/1.65 Georgia, "Times New Roman", serif; background: #fff;
    }
    .review-pane { min-height: 0; overflow: auto; padding: 16px; background: var(--soft); }
    .review-pane h2 { margin: 0 0 12px; font-size: 17px; }
    .criterion { padding: 12px 0; border-bottom: 1px solid var(--line); }
    .criterion-label { display: block; margin-bottom: 7px; font-weight: 650; }
    .segmented { display: grid; grid-template-columns: 1fr 1fr; gap: 0; }
    .choice {
      min-height: 35px; border: 1px solid #9eabb4; background: white; color: var(--ink); cursor: pointer;
    }
    .choice:first-child { border-radius: 4px 0 0 4px; }
    .choice:last-child { margin-left: -1px; border-radius: 0 4px 4px 0; }
    .choice.selected.yes { position: relative; border-color: var(--green); background: #e7f4ec; color: #115b33; font-weight: 700; }
    .choice.selected.no { position: relative; border-color: var(--red); background: #fbecea; color: #8c211a; font-weight: 700; }
    .notes-label { display: block; margin-top: 14px; font-weight: 650; }
    .notes { width: 100%; min-height: 105px; margin-top: 7px; resize: vertical; border: 1px solid #9eabb4; border-radius: 4px; padding: 9px; background: white; }
    .review-actions { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-top: 12px; }
    .review-actions button { min-height: 39px; border-radius: 5px; cursor: pointer; font-weight: 700; }
    .pass-button { border: 1px solid var(--green); background: var(--green); color: white; }
    .flag-button { border: 1px solid var(--red); background: white; color: var(--red); }
    .clear-button { width: 100%; min-height: 34px; margin-top: 8px; border: 0; background: transparent; color: var(--muted); cursor: pointer; }
    .navigator { min-height: 58px; display: flex; align-items: center; justify-content: space-between; gap: 12px; padding: 9px 18px; border-top: 1px solid var(--line); }
    .nav-button { min-width: 100px; min-height: 38px; border: 1px solid #9eabb4; border-radius: 5px; background: white; color: var(--navy); cursor: pointer; font-weight: 650; }
    .nav-button:disabled { opacity: .45; cursor: default; }
    .position { color: var(--muted); font-size: 13px; text-align: center; }
    .toast {
      position: fixed; right: 18px; bottom: 18px; max-width: 360px; padding: 10px 14px; border-radius: 5px;
      background: var(--ink); color: white; opacity: 0; pointer-events: none; transform: translateY(8px); transition: .2s ease;
    }
    .toast.show { opacity: 1; transform: translateY(0); }
    @media (max-width: 900px) {
      .topbar { align-items: stretch; flex-wrap: wrap; }
      .brand { min-width: 0; flex: 1; }
      .progress-wrap { order: 3; flex-basis: 100%; }
      .workspace { height: auto; min-height: calc(100vh - 100px); grid-template-columns: 1fr; }
      .sidebar { max-height: 280px; border-right: 0; border-bottom: 1px solid var(--line); }
      .main { min-height: 850px; }
      .content-grid { grid-template-columns: 1fr; }
      .text-pane { min-height: 420px; border-right: 0; border-bottom: 1px solid var(--line); }
      .review-pane { overflow: visible; }
    }
    @media (max-width: 520px) {
      .topbar, .record-header, .hierarchy { padding-left: 12px; padding-right: 12px; }
      .record-header h1 { font-size: 20px; }
      .filter-row, .review-actions { grid-template-columns: 1fr; }
      .navigator { padding-left: 10px; padding-right: 10px; }
      .nav-button { min-width: 82px; }
    }
  </style>
</head>
<body>
  <header class="topbar">
    <div class="brand"><strong>Louisiana Legal Corpus</strong><span>Manual source review</span></div>
    <div class="progress-wrap">
      <div class="progress-label"><span id="progressText">0 of 0 reviewed</span><span id="passText">0 passed</span></div>
      <div class="progress-track"><div class="progress-fill" id="progressFill"></div></div>
    </div>
    <button class="export-button" id="exportButton" type="button">Export review CSV</button>
  </header>
  <div class="workspace">
    <aside class="sidebar">
      <div class="filters">
        <input id="searchInput" type="search" placeholder="Search citation or heading" aria-label="Search records">
        <div class="filter-row">
          <select id="corpusFilter" aria-label="Filter by corpus">
            <option value="all">All corpora</option>
            <option value="constitution">Constitution</option>
            <option value="revised_statutes">Revised Statutes</option>
            <option value="administrative_code">Administrative Code</option>
          </select>
          <select id="statusFilter" aria-label="Filter by review status">
            <option value="all">All statuses</option>
            <option value="unreviewed">Unreviewed</option>
            <option value="pass">Passed</option>
            <option value="needs_review">Needs review</option>
          </select>
        </div>
      </div>
      <ul class="record-list" id="recordList"></ul>
    </aside>
    <main class="main">
      <section class="record-header">
        <h1 id="citation"></h1>
        <p class="heading" id="heading"></p>
        <div class="header-actions">
          <a class="command primary" id="sourceLink" target="_blank" rel="noopener noreferrer">Open official source</a>
          <button class="command" id="copyCitation" type="button">Copy citation</button>
        </div>
      </section>
      <section class="hierarchy" id="hierarchy"></section>
      <div class="content-grid">
        <section class="text-pane">
          <h2 class="pane-title">Extracted text</h2>
          <pre class="legal-text" id="legalText"></pre>
        </section>
        <section class="review-pane">
          <h2>Source comparison</h2>
          <div id="criteria"></div>
          <label class="notes-label" for="notes">Review notes</label>
          <textarea class="notes" id="notes" placeholder="Record any mismatch or source ambiguity"></textarea>
          <div class="review-actions">
            <button class="pass-button" id="passButton" type="button">Mark all matched</button>
            <button class="flag-button" id="flagButton" type="button">Needs review</button>
          </div>
          <button class="clear-button" id="clearButton" type="button">Clear this review</button>
        </section>
      </div>
      <nav class="navigator" aria-label="Record navigation">
        <button class="nav-button" id="previousButton" type="button">&larr; Previous</button>
        <div class="position" id="position"></div>
        <button class="nav-button" id="nextButton" type="button">Next &rarr;</button>
      </nav>
    </main>
  </div>
  <div class="toast" id="toast" role="status"></div>
  <script>
    const records = __RECORDS__;
    const storageKey = "la-legal-corpus-manual-review-__REVIEW_VERSION__";
    const criteria = [
      ["citation", "Citation matches"],
      ["heading", "Heading matches"],
      ["text", "Complete text matches"],
      ["hierarchy", "Hierarchy matches"]
    ];
    let saved = {};
    try { saved = JSON.parse(localStorage.getItem(storageKey) || "{}"); } catch (_) { saved = {}; }
    let visibleIndexes = records.map((_, index) => index);
    let currentIndex = visibleIndexes[0] || 0;

    const byId = (id) => document.getElementById(id);
    const reviewFor = (record) => saved[record.record_id] || { status: "unreviewed", checks: {}, notes: "" };
    const corpusName = (value) => ({
      constitution: "Constitution",
      revised_statutes: "Revised Statutes",
      administrative_code: "Administrative Code"
    }[value] || value);

    function persist() {
      localStorage.setItem(storageKey, JSON.stringify(saved));
      updateProgress();
      renderList();
    }

    function updateProgress() {
      const reviews = records.map(reviewFor);
      const reviewed = reviews.filter((review) => review.status !== "unreviewed").length;
      const passed = reviews.filter((review) => review.status === "pass").length;
      byId("progressText").textContent = `${reviewed} of ${records.length} reviewed`;
      byId("passText").textContent = `${passed} passed`;
      byId("progressFill").style.width = records.length ? `${reviewed / records.length * 100}%` : "0%";
    }

    function filterRecords() {
      const query = byId("searchInput").value.trim().toLowerCase();
      const corpus = byId("corpusFilter").value;
      const status = byId("statusFilter").value;
      visibleIndexes = records.map((_, index) => index).filter((index) => {
        const record = records[index];
        const review = reviewFor(record);
        const haystack = `${record.citation} ${record.section_heading} ${record.chapter} ${record.part}`.toLowerCase();
        return (!query || haystack.includes(query)) &&
          (corpus === "all" || record.corpus === corpus) &&
          (status === "all" || review.status === status);
      });
      if (!visibleIndexes.includes(currentIndex) && visibleIndexes.length) currentIndex = visibleIndexes[0];
      renderList();
      renderCurrent();
    }

    function renderList() {
      const list = byId("recordList");
      list.replaceChildren();
      if (!visibleIndexes.length) {
        const empty = document.createElement("li");
        empty.className = "empty-list";
        empty.textContent = "No records match the current filters.";
        list.appendChild(empty);
        return;
      }
      for (const index of visibleIndexes) {
        const record = records[index];
        const review = reviewFor(record);
        const item = document.createElement("li");
        const button = document.createElement("button");
        button.type = "button";
        button.className = `record-button${index === currentIndex ? " active" : ""}`;
        const strip = document.createElement("span");
        strip.className = `status-strip ${review.status}`;
        const text = document.createElement("span");
        const citation = document.createElement("span");
        citation.className = "record-citation";
        citation.textContent = record.citation;
        const meta = document.createElement("span");
        meta.className = "record-meta";
        meta.textContent = `${corpusName(record.corpus)} | ${review.status.replace("_", " ")}`;
        text.append(citation, meta);
        button.append(strip, text);
        button.addEventListener("click", () => { currentIndex = index; renderList(); renderCurrent(); });
        item.appendChild(button);
        list.appendChild(item);
      }
    }

    function renderCurrent() {
      const record = records[currentIndex];
      if (!record || !visibleIndexes.length) return;
      const review = reviewFor(record);
      byId("citation").textContent = record.citation;
      byId("heading").textContent = record.section_heading || "No separate section heading";
      byId("sourceLink").href = record.source_url;
      byId("legalText").textContent = record.full_text;
      byId("notes").value = review.notes || "";

      const hierarchy = byId("hierarchy");
      hierarchy.replaceChildren();
      const fields = [
        ["Corpus", corpusName(record.corpus)], ["Title", record.title_number], ["Article", record.article],
        ["Part", record.part], ["Chapter", record.chapter], ["Subchapter", record.subchapter], ["Section", record.section]
      ].filter(([, value]) => value);
      for (const [label, value] of fields) {
        const item = document.createElement("div"); item.className = "hierarchy-item";
        const name = document.createElement("span"); name.className = "hierarchy-label"; name.textContent = label;
        const content = document.createElement("span"); content.className = "hierarchy-value"; content.textContent = value;
        item.append(name, content); hierarchy.appendChild(item);
      }

      const criteriaRoot = byId("criteria");
      criteriaRoot.replaceChildren();
      for (const [key, label] of criteria) {
        const wrapper = document.createElement("div"); wrapper.className = "criterion";
        const name = document.createElement("span"); name.className = "criterion-label"; name.textContent = label;
        const segmented = document.createElement("div"); segmented.className = "segmented";
        for (const value of ["yes", "no"]) {
          const button = document.createElement("button"); button.type = "button";
          button.className = `choice ${value}${review.checks[key] === value ? " selected" : ""}`;
          button.textContent = value === "yes" ? "Yes" : "No";
          button.addEventListener("click", () => {
            const updated = reviewFor(record); updated.checks[key] = value;
            if (value === "no") updated.status = "needs_review";
            saved[record.record_id] = updated; persist(); renderCurrent();
          });
          segmented.appendChild(button);
        }
        wrapper.append(name, segmented); criteriaRoot.appendChild(wrapper);
      }

      const position = visibleIndexes.indexOf(currentIndex);
      byId("position").textContent = `${position + 1} of ${visibleIndexes.length} shown | ${records.length} total`;
      byId("previousButton").disabled = position <= 0;
      byId("nextButton").disabled = position < 0 || position >= visibleIndexes.length - 1;
    }

    function move(direction) {
      const position = visibleIndexes.indexOf(currentIndex);
      const nextPosition = position + direction;
      if (nextPosition >= 0 && nextPosition < visibleIndexes.length) {
        currentIndex = visibleIndexes[nextPosition]; renderList(); renderCurrent();
      }
    }

    function showToast(message) {
      const toast = byId("toast"); toast.textContent = message; toast.classList.add("show");
      window.setTimeout(() => toast.classList.remove("show"), 1800);
    }

    function csvCell(value) { return `"${String(value ?? "").replaceAll('"', '""')}"`; }
    function exportCsv() {
      const headers = ["corpus", "record_id", "citation", "source_url", "citation_matches_source", "heading_matches_source", "text_matches_source", "hierarchy_matches_source", "review_status", "review_notes", "full_text"];
      const rows = records.map((record) => {
        const review = reviewFor(record);
        return [record.corpus, record.record_id, record.citation, record.source_url, review.checks.citation || "", review.checks.heading || "", review.checks.text || "", review.checks.hierarchy || "", review.status, review.notes || "", record.full_text];
      });
      const content = "\ufeff" + [headers, ...rows].map((row) => row.map(csvCell).join(",")).join("\r\n");
      const blob = new Blob([content], { type: "text/csv;charset=utf-8" });
      const link = document.createElement("a"); link.href = URL.createObjectURL(blob); link.download = "manual_review_completed.csv"; link.click();
      URL.revokeObjectURL(link.href); showToast("Review CSV exported");
    }

    byId("searchInput").addEventListener("input", filterRecords);
    byId("corpusFilter").addEventListener("change", filterRecords);
    byId("statusFilter").addEventListener("change", filterRecords);
    byId("notes").addEventListener("input", (event) => {
      const record = records[currentIndex]; const review = reviewFor(record);
      review.notes = event.target.value; saved[record.record_id] = review; localStorage.setItem(storageKey, JSON.stringify(saved));
    });
    byId("passButton").addEventListener("click", () => {
      const record = records[currentIndex]; const review = reviewFor(record);
      for (const [key] of criteria) review.checks[key] = "yes";
      review.status = "pass"; saved[record.record_id] = review; persist(); renderCurrent(); showToast("Record marked as passed");
    });
    byId("flagButton").addEventListener("click", () => {
      const record = records[currentIndex]; const review = reviewFor(record);
      review.status = "needs_review"; saved[record.record_id] = review; persist(); renderCurrent(); showToast("Record flagged for review");
    });
    byId("clearButton").addEventListener("click", () => {
      delete saved[records[currentIndex].record_id]; persist(); renderCurrent(); showToast("Current review cleared");
    });
    byId("copyCitation").addEventListener("click", async () => {
      await navigator.clipboard.writeText(records[currentIndex].citation); showToast("Citation copied");
    });
    byId("previousButton").addEventListener("click", () => move(-1));
    byId("nextButton").addEventListener("click", () => move(1));
    byId("exportButton").addEventListener("click", exportCsv);

    updateProgress(); renderList(); renderCurrent();
  </script>
</body>
</html>
'''
    document = (
        document.replace("__TITLE__", title)
        .replace("__RECORDS__", embedded_records)
        .replace("__REVIEW_VERSION__", review_version)
    )
    path.write_text(document, encoding="utf-8", newline="\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit scraped Louisiana legal JSONL content.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=REPORTS_DIR / "corpus-audit")
    parser.add_argument("--sample-per-corpus", type=int, default=15)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_findings: list[Finding] = []
    corpus_statistics: dict[str, object] = {}
    review_samples: list[tuple[str, dict[str, object]]] = []

    for corpus, filename in CORPUS_FILES.items():
        path = args.data_dir / filename
        if not path.exists():
            all_findings.append(
                Finding("error", "missing_corpus_file", corpus, 0, "", "", "", str(path))
            )
            continue
        records, findings, statistics = audit_file(path, corpus)
        all_findings.extend(findings)
        corpus_statistics[corpus] = statistics
        review_samples.extend(
            (corpus, record)
            for record in stratified_sample(records, corpus, args.sample_per_corpus)
        )

    severity_counts = Counter(finding.severity for finding in all_findings)
    finding_code_counts = Counter(finding.code for finding in all_findings)
    summary = {
        "status": "failed" if severity_counts["error"] else (
            "passed_with_warnings" if severity_counts["warning"] else "passed"
        ),
        "total_records": sum(
            int(stats["record_count"]) for stats in corpus_statistics.values()  # type: ignore[index]
        ),
        "severity_counts": dict(sorted(severity_counts.items())),
        "finding_code_counts": dict(sorted(finding_code_counts.items())),
        "corpora": corpus_statistics,
        "manual_review_sample_count": len(review_samples),
        "manual_review_instructions": (
            "Open each source_url and compare citation, heading, full provision text, and hierarchy. "
            "Enter yes/no in the four comparison columns, set review_status to pass or fail, "
            "and explain every failure in review_notes."
        ),
    }

    write_json(args.output_dir / "audit_summary.json", summary)
    write_findings(args.output_dir / "audit_findings.jsonl", all_findings)
    write_review_html(args.output_dir / "manual_review.html", review_samples)
    review_csv_path = args.output_dir / "manual_review_sample.csv"
    try:
        write_review_sample(review_csv_path, review_samples)
    except PermissionError:
        updated_path = review_csv_path.with_name("manual_review_sample_updated.csv")
        write_review_sample(updated_path, review_samples)
        print(f"CSV was open; wrote updated sample to {updated_path}")

    print(f"Status: {summary['status']}")
    print(f"Records audited: {summary['total_records']}")
    print(f"Errors: {severity_counts['error']}; warnings: {severity_counts['warning']}")
    print(f"Manual review sample: {len(review_samples)} records")
    print(f"Reports: {args.output_dir.resolve()}")
    return 1 if severity_counts["error"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
