"""Transform reviewed CSV questions into leakage-resistant training splits."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import shutil
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from .evidence_contract import make_evidence_id, validate_answer
from .legal_references import extract_references, roman_to_int


CSV_COLUMNS = {
    "question_id": 0,
    "question": 1,
    "original_answer": 2,
    "reviewed": 3,
    "tags": 4,
    "corpus_difficulty_split": 5,
    "answerability": 6,
    "required_citations": 7,
    "supporting_passages": 8,
    "source_provenance": 9,
    "required_facts": 10,
    "disallowed_claims": 11,
    "corrected_answer": 12,
    "verification_metadata": 13,
    "second_pass_status": 15,
    "official_source": 16,
    "qa_action": 17,
}

CORPUS_PREFIX = {
    "constitution": "CONST ",
    "revised_statutes": "RS ",
    "administrative_code": "LAC ",
}

TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
CONSTITUTION_LIST_PATTERN = re.compile(
    r"(?:Article|Art\.?)\s+(?P<article>[IVXLCDM]+|\d+)\s*,?\s*"
    r"(?:Section|Sec\.?|\u00a7)\s*(?P<sections>\d+[0-9A-Za-z.-]*(?:\s*,\s*\d+[0-9A-Za-z.-]*)+)",
    re.IGNORECASE,
)
CONSTITUTION_ARTICLE_PATTERN = re.compile(
    r"(?:Article|Art\.?)\s+(?P<article>[IVXLCDM]+|\d+)\b", re.IGNORECASE
)


def decode_mixed_windows_utf8(data: bytes) -> str:
    """Decode UTF-8 CSV exports that contain occasional Windows-1252 bytes."""
    decoded = data.decode("utf-8", errors="surrogateescape")
    repaired: list[str] = []
    for character in decoded:
        codepoint = ord(character)
        if 0xDC80 <= codepoint <= 0xDCFF:
            repaired.append(bytes([codepoint - 0xDC00]).decode("cp1252"))
        else:
            repaired.append(character)
    return "".join(repaired)


def normalized_space(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def read_source_rows(path: Path, corpus: str) -> list[dict[str, str]]:
    """Read and normalize one reviewed question CSV for a named corpus."""
    text = decode_mixed_windows_utf8(path.read_bytes())
    reader = csv.reader(io.StringIO(text, newline=""))
    header = next(reader, [])
    if len(header) < 18:
        raise ValueError(f"{path} has {len(header)} columns; expected at least 18")
    records: list[dict[str, str]] = []
    for row_number, row in enumerate(reader, 2):
        if len(row) != len(header):
            raise ValueError(
                f"{path}:{row_number} has {len(row)} columns; expected {len(header)}"
            )
        question_id = row[CSV_COLUMNS["question_id"]].strip()
        if not question_id or question_id == "Stable unique identifier":
            continue
        record = {
            name: normalized_space(row[index])
            for name, index in CSV_COLUMNS.items()
        }
        record["corpus"] = corpus
        record["source_file"] = path.name
        record["source_row"] = str(row_number)
        if not record["question"] or not record["corrected_answer"]:
            raise ValueError(f"{path}:{row_number} has an empty question or corrected answer")
        records.append(record)
    return records


def answerability_class(value: str) -> str:
    lowered = value.lower()
    if "unanswerable" in lowered or "not answerable" in lowered:
        return "unanswerable"
    if "partial" in lowered:
        return "partial"
    return "answerable"


def source_split(value: str) -> str:
    upper = value.upper()
    if "VALIDATION" in upper:
        return "validation"
    if "TEST" in upper or "EVALUATION" in upper:
        return "evaluation"
    return "training"


def corpus_references(text: str, corpus: str) -> list[str]:
    prefix = CORPUS_PREFIX[corpus]
    citations = [
        reference.citation
        for reference in extract_references(text)
        if reference.citation.startswith(prefix)
    ]
    if corpus == "constitution":
        for match in CONSTITUTION_LIST_PATTERN.finditer(text):
            article = roman_to_int(match.group("article"))
            for section in re.split(r"\s*,\s*", match.group("sections")):
                citations.append(f"CONST {article} {section}")
        if not citations:
            match = CONSTITUTION_ARTICLE_PATTERN.search(text)
            if match:
                citations.append(f"CONST {roman_to_int(match.group('article'))}")
    return list(dict.fromkeys(citations))


def controlling_citations(record: dict[str, str]) -> list[str]:
    # The second-pass answer corrects several stale citations in the earlier columns.
    citations = corpus_references(record["corrected_answer"], record["corpus"])
    if not citations:
        citations = corpus_references(record["required_citations"], record["corpus"])
    return citations


def meaningful_tokens(*values: str) -> set[str]:
    stopwords = {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
        "how", "in", "is", "it", "of", "on", "or", "that", "the", "to",
        "under", "what", "when", "which", "who", "with",
    }
    return {
        token
        for value in values
        for token in TOKEN_PATTERN.findall(value.lower())
        if len(token) > 2 and token not in stopwords
    }


def citation_rows(connection: sqlite3.Connection, citation: str) -> list[sqlite3.Row]:
    if re.fullmatch(r"CONST \d+", citation):
        article = citation.split()[1]
        return connection.execute(
            "SELECT * FROM chunks WHERE corpus = 'constitution' AND article = ? "
            "ORDER BY citation, chunk_index",
            (article,),
        ).fetchall()
    return connection.execute(
        "SELECT * FROM chunks WHERE citation = ? ORDER BY chunk_index", (citation,)
    ).fetchall()


def select_evidence(
    connection: sqlite3.Connection,
    citations: list[str],
    question: str,
    answer: str,
    maximum_items: int = 8,
    token_budget: int = 3000,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Match controlling citations and supporting indexed chunks to one question."""
    query_tokens = meaningful_tokens(question, answer)
    chosen: list[sqlite3.Row] = []
    missing: list[str] = []
    for citation in citations:
        candidates = citation_rows(connection, citation)
        if not candidates:
            missing.append(citation)
            continue
        scored = sorted(
            candidates,
            key=lambda row: (
                len(query_tokens & meaningful_tokens(row["section_heading"], row["text"])),
                -int(row["chunk_index"]),
            ),
            reverse=True,
        )
        chosen.extend(scored[:2])

    deduplicated: list[sqlite3.Row] = []
    seen: set[str] = set()
    used_tokens = 0
    for row in chosen:
        if row["chunk_id"] in seen:
            continue
        row_tokens = int(row["estimated_tokens"])
        if deduplicated and (len(deduplicated) >= maximum_items or used_tokens + row_tokens > token_budget):
            continue
        seen.add(row["chunk_id"])
        deduplicated.append(row)
        used_tokens += row_tokens

    evidence = []
    for row in deduplicated:
        evidence.append(
            {
                "evidence_id": make_evidence_id(row["chunk_id"]),
                "chunk_id": row["chunk_id"],
                "citation": row["citation"],
                "heading": row["section_heading"],
                "corpus": row["corpus"],
                "source_url": row["source_url"],
                "text": row["text"],
                "text_hash": row["text_hash"],
                "retrieval_origin": "training_citation_binding",
            }
        )
    return evidence, missing


def family_key(record: dict[str, Any]) -> str:
    citations = record["resolved_citations"]
    if citations:
        return f"{record['corpus']}|{'|'.join(sorted(citations))}"
    question_id = record["question_id"]
    patterns = (
        (r"LA-RS-[UP]-(\d+)", "revised_statutes|behavioral-{}"),
        (r"LAC-(?:PART|UNANS)-(\d+)", "administrative_code|behavioral-{}"),
    )
    for pattern, template in patterns:
        match = re.fullmatch(pattern, question_id)
        if match:
            return template.format(match.group(1))
    return f"{record['corpus']}|{question_id}"


def assign_grouped_splits(records: list[dict[str, Any]], seed: int = 42) -> None:
    """Keep citation families together so related provisions cannot leak across splits."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        groups[family_key(record)].append(record)
    for key, grouped_records in groups.items():
        bucket = int(hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()[:8], 16) % 100
        split = "training" if bucket < 80 else "validation" if bucket < 90 else "evaluation"
        for record in grouped_records:
            record["split"] = split
            record["split_group"] = key


def make_training_record(record: dict[str, Any]) -> dict[str, Any]:
    """Convert one reviewed example into the grounded chat contract used by QLoRA."""
    evidence = record["evidence"]
    evidence_ids = [item["evidence_id"] for item in evidence]
    category = record["answerability_class"]
    abstain = category != "answerable"
    answer_text = record["corrected_answer"]
    if evidence_ids and category != "unanswerable":
        answer_text += " " + " ".join(f"[{evidence_id}]" for evidence_id in evidence_ids)
    claims = []
    if category != "unanswerable":
        claims.append({"claim": record["corrected_answer"], "evidence_ids": evidence_ids})
    limitations = []
    if abstain:
        limitation = record["qa_action"] or record["required_facts"] or record["disallowed_claims"]
        if limitation:
            limitations.append(limitation)
    evidence_package = {
        "schema_version": 1,
        "query": record["question"],
        "evidence": evidence,
        "answer_contract": {
            "claims": [{"claim": "A source-bounded legal statement.", "evidence_ids": ["E-id"]}],
            "answer": "Plain-language synthesis with [E-id] citations.",
            "abstain": False,
            "limitations": [],
        },
    }
    answer = {
        "claims": claims,
        "answer": answer_text,
        "abstain": abstain,
        "limitations": limitations,
    }
    validation = validate_answer(answer, evidence_package)
    if not validation["valid"]:
        raise ValueError("; ".join(validation["errors"]))
    return {
        "question_id": record["question_id"],
        "question": record["question"],
        "evidence_package": evidence_package,
        "answer": answer,
        "metadata": {
            "corpus": record["corpus"],
            "answerability": record["answerability_class"],
            "difficulty_and_source_split": record["corpus_difficulty_split"],
            "source_split": record["source_split"],
            "assigned_split": record["split"],
            "split_group": record["split_group"],
            "required_citations": record["required_citations"],
            "resolved_citations": record["resolved_citations"],
            "required_facts": record["required_facts"],
            "disallowed_claims": record["disallowed_claims"],
            "verification_metadata": record["verification_metadata"],
            "second_pass_status": record["second_pass_status"],
            "qa_action": record["qa_action"],
            "source_file": record["source_file"],
            "source_row": int(record["source_row"]),
            "answer_changed_by_second_pass": record["original_answer"] != record["corrected_answer"],
        },
    }


def write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> int:
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


def write_review_csv(path: Path, rows: list[dict[str, str]]) -> None:
    fields = ["question_id", "corpus", "reason", "required_citations", "question", "qa_action"]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: row.get(field, "") for field in fields} for row in rows)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare(
    sources: dict[str, Path], index_path: Path, output_dir: Path, seed: int = 42
) -> dict[str, Any]:
    """Attach evidence, split citation families, and publish datasets and manifests."""
    output_dir.mkdir(parents=True, exist_ok=True)
    source_dir = output_dir / "source"
    source_dir.mkdir(parents=True, exist_ok=True)
    source_copies: dict[str, dict[str, Any]] = {}
    all_rows: list[dict[str, str]] = []
    for corpus, source in sources.items():
        if not source.is_file():
            raise FileNotFoundError(source)
        destination = source_dir / f"{corpus}.csv"
        if source.resolve() != destination.resolve():
            shutil.copyfile(source, destination)
        source_copies[corpus] = {
            "source_name": source.name,
            "preserved_path": str(destination),
            "sha256": file_sha256(destination),
        }
        all_rows.extend(read_source_rows(source, corpus))

    connection = sqlite3.connect(index_path)
    connection.row_factory = sqlite3.Row
    prepared: list[dict[str, Any]] = []
    review: list[dict[str, str]] = []
    try:
        for row in all_rows:
            row["answerability_class"] = answerability_class(row["answerability"])
            row["source_split"] = source_split(row["corpus_difficulty_split"])
            citations = controlling_citations(row)
            evidence, missing = select_evidence(
                connection, citations, row["question"], row["corrected_answer"]
            )
            row["resolved_citations"] = [item["citation"] for item in evidence]
            row["evidence"] = evidence
            reasons = []
            if missing:
                reasons.append("Citations absent from frozen index: " + ", ".join(missing))
            if row["answerability_class"] != "unanswerable" and not evidence:
                reasons.append("Answerable or partial record has no grounded evidence")
            if reasons:
                review.append(
                    {
                        "question_id": row["question_id"],
                        "corpus": row["corpus"],
                        "reason": "; ".join(reasons),
                        "required_citations": row["required_citations"],
                        "question": row["question"],
                        "qa_action": row["qa_action"],
                    }
                )
            if row["answerability_class"] == "unanswerable" or evidence:
                prepared.append(row)
    finally:
        connection.close()

    assign_grouped_splits(prepared, seed=seed)
    converted: dict[str, list[dict[str, Any]]] = defaultdict(list)
    conversion_review: list[dict[str, str]] = []
    for row in prepared:
        try:
            converted[row["split"]].append(make_training_record(row))
        except ValueError as error:
            conversion_review.append(
                {
                    "question_id": row["question_id"],
                    "corpus": row["corpus"],
                    "reason": f"Evidence-contract validation failed: {error}",
                    "required_citations": row["required_citations"],
                    "question": row["question"],
                    "qa_action": row["qa_action"],
                }
            )
    review.extend(conversion_review)

    output_paths = {
        "training": output_dir / "training.jsonl",
        "validation": output_dir / "validation.jsonl",
        "evaluation": output_dir / "evaluation.jsonl",
    }
    counts = {
        split: write_jsonl(output_paths[split], converted.get(split, []))
        for split in output_paths
    }
    review_path = output_dir / "review_required.csv"
    write_review_csv(review_path, review)
    corpus_counts = Counter(record["metadata"]["corpus"] for rows in converted.values() for record in rows)
    answerability_counts = Counter(
        record["metadata"]["answerability"] for rows in converted.values() for record in rows
    )
    split_groups = {
        split: len({record["metadata"]["split_group"] for record in rows})
        for split, rows in converted.items()
    }
    group_sets = {
        split: {record["metadata"]["split_group"] for record in rows}
        for split, rows in converted.items()
    }
    leakage = sorted(
        (group_sets.get("training", set()) & group_sets.get("validation", set()))
        | (group_sets.get("training", set()) & group_sets.get("evaluation", set()))
        | (group_sets.get("validation", set()) & group_sets.get("evaluation", set()))
    )
    manifest = {
        "schema_version": 1,
        "status": "prepared_with_review_items" if review else "ready",
        "seed": seed,
        "input_records": len(all_rows),
        "converted_records": sum(counts.values()),
        "review_required_records": len({row["question_id"] for row in review}),
        "counts_by_split": counts,
        "groups_by_split": split_groups,
        "split_group_leakage": leakage,
        "counts_by_corpus": dict(sorted(corpus_counts.items())),
        "counts_by_answerability": dict(sorted(answerability_counts.items())),
        "second_pass_answer_changes": sum(
            row["original_answer"] != row["corrected_answer"] for row in all_rows
        ),
        "source_files": source_copies,
        "outputs": {
            split: {"path": str(path), "sha256": file_sha256(path), "records": counts[split]}
            for split, path in output_paths.items()
        },
        "review_report": str(review_path),
        "notes": [
            "The corrected second Reference Answer column is used for model targets.",
            "Evidence text and hashes come from the frozen local retrieval index.",
            "Split groups are citation-based so one provision cannot occur in multiple splits.",
            "The source sheets state that attorney review and/or current-law verification remain pending.",
        ],
    }
    manifest_path = output_dir / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert reviewed Louisiana legal QA CSVs into grounded training datasets."
    )
    parser.add_argument("--constitution", type=Path, required=True)
    parser.add_argument("--revised-statutes", type=Path, required=True)
    parser.add_argument("--administrative-code", type=Path, required=True)
    parser.add_argument("--index", type=Path, default=Path("indexes/retrieval.sqlite3"))
    parser.add_argument("--output-dir", type=Path, default=Path("datasets"))
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest = prepare(
        {
            "constitution": args.constitution,
            "revised_statutes": args.revised_statutes,
            "administrative_code": args.administrative_code,
        },
        args.index,
        args.output_dir,
        seed=args.seed,
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
