"""Evidence packaging and deterministic validation for grounded legal answers."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any
from urllib.parse import urlparse


OFFICIAL_SOURCE_HOSTS = {"legis.la.gov", "www.doa.la.gov", "doa.la.gov"}


@dataclass(frozen=True)
class EvidenceItem:
    """Immutable, provenance-preserving evidence supplied to the generator."""

    evidence_id: str
    chunk_id: str
    citation: str
    heading: str
    corpus: str
    source_url: str
    text: str
    text_hash: str
    retrieval_origin: str


def make_evidence_id(chunk_id: str) -> str:
    """Derive a stable, display-safe evidence identifier from a chunk identifier."""
    return "E-" + hashlib.sha256(chunk_id.encode("utf-8")).hexdigest()[:12]


def package_evidence(
    query: str, results: list[dict[str, Any]], maximum_items: int = 20
) -> dict[str, Any]:
    """Deduplicate and hash-check retrieved chunks before exposing them to the model."""
    if maximum_items < 1:
        raise ValueError("maximum_items must be at least 1")
    items: list[EvidenceItem] = []
    seen: set[str] = set()
    for result in results:
        chunk_id = str(result["chunk_id"])
        if chunk_id in seen:
            continue
        seen.add(chunk_id)
        text = str(result["text"])
        actual_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        stored_hash = str(result.get("text_hash") or actual_hash)
        if stored_hash != actual_hash:
            raise ValueError(f"Evidence chunk {chunk_id} has an invalid text hash")
        items.append(
            EvidenceItem(
                evidence_id=make_evidence_id(chunk_id),
                chunk_id=chunk_id,
                citation=str(result.get("citation") or ""),
                heading=str(result.get("section_heading") or ""),
                corpus=str(result.get("corpus") or ""),
                source_url=str(result.get("source_url") or ""),
                text=text,
                text_hash=stored_hash,
                retrieval_origin=str(result.get("retrieval_origin") or "retrieved"),
            )
        )
        if len(items) == maximum_items:
            break
    return {
        "schema_version": 1,
        "query": query,
        "evidence": [asdict(item) for item in items],
        "answer_contract": {
            "claims": [
                {
                    "claim": "One independently verifiable legal statement.",
                    "evidence_ids": ["E-example"],
                }
            ],
            "answer": "Plain-language synthesis with [E-id] citations.",
            "abstain": False,
            "limitations": [],
        },
    }


def validate_answer(
    answer: dict[str, Any], evidence_package: dict[str, Any]
) -> dict[str, Any]:
    """Validate answer structure, citation IDs, source provenance, and evidence hashes.

    This check deliberately does not determine whether cited text logically entails
    a claim; that substantive legal judgment remains part of manual evaluation.
    """
    errors: list[str] = []
    warnings: list[str] = []
    evidence = evidence_package.get("evidence")
    if not isinstance(evidence, list):
        return {"valid": False, "errors": ["Evidence package has no evidence list"], "warnings": []}
    known = {item.get("evidence_id"): item for item in evidence}
    if not known:
        warnings.append("No evidence was retrieved")

    abstain = answer.get("abstain") is True
    claims = answer.get("claims")
    if not isinstance(claims, list):
        errors.append("claims must be a list")
        claims = []
    if not abstain and not claims:
        errors.append("A non-abstaining answer must contain at least one cited claim")

    cited_ids: set[str] = set()
    for index, claim in enumerate(claims, 1):
        if not isinstance(claim, dict) or not str(claim.get("claim") or "").strip():
            errors.append(f"Claim {index} has no claim text")
            continue
        ids = claim.get("evidence_ids")
        if not isinstance(ids, list) or not ids:
            errors.append(f"Claim {index} has no evidence IDs")
            continue
        for evidence_id in ids:
            if evidence_id not in known:
                errors.append(f"Claim {index} cites unknown evidence ID {evidence_id!r}")
            else:
                cited_ids.add(str(evidence_id))

    answer_text = str(answer.get("answer") or "")
    if not abstain and not answer_text.strip():
        errors.append("A non-abstaining answer must contain answer text")
    for evidence_id in cited_ids:
        if f"[{evidence_id}]" not in answer_text:
            errors.append(f"Answer text does not display citation [{evidence_id}]")

    for evidence_id, item in known.items():
        source_url = str(item.get("source_url") or "")
        if urlparse(source_url).hostname not in OFFICIAL_SOURCE_HOSTS:
            errors.append(f"Evidence {evidence_id} does not use an approved official source")
        text = str(item.get("text") or "")
        expected_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if item.get("text_hash") != expected_hash:
            errors.append(f"Evidence {evidence_id} failed its text hash check")

    if claims and not cited_ids:
        errors.append("No claim is grounded in known evidence")
    if not abstain and len(cited_ids) < len(known):
        warnings.append("Some retrieved evidence was not used; this is allowed")
    warnings.append(
        "This validator checks citation provenance and output structure, not whether "
        "the cited law logically entails each claim."
    )
    return {"valid": not errors, "errors": errors, "warnings": warnings}


def grounded_system_prompt() -> str:
    """Return the behavioral rules that require grounded claims and abstention."""
    return (
        "You are a Louisiana legal research assistant, not a lawyer. Use only the supplied "
        "evidence. Return JSON matching the answer contract. Split the response into "
        "independently verifiable claims and attach evidence_ids to every legal claim. "
        "Display each used evidence ID in square brackets in the answer. Never invent, "
        "repair, or infer a citation. If the evidence is missing, conflicting, outdated, "
        "or insufficient for the requested conclusion, set abstain to true and explain the "
        "gap in limitations. Distinguish quoted law from your synthesis and do not present "
        "the result as legal advice."
    )


def write_evidence_package(path: Any, package: dict[str, Any]) -> None:
    """Write an evidence package as deterministic, human-readable JSON."""
    path.write_text(json.dumps(package, indent=2) + "\n", encoding="utf-8")
