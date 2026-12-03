"""Run resumable held-out inference and compute automatic grounding metrics."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Iterable

from .legal_assistant import load_assistant
from .runtime_config import load_runtime_config, project_path


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from error
            if not isinstance(record, dict) or not str(record.get("question_id") or "").strip():
                raise ValueError(f"Evaluation record {path}:{line_number} has no question_id")
            if not str(record.get("question") or "").strip():
                raise ValueError(f"Evaluation record {path}:{line_number} has no question")
            records.append(record)
    if not records:
        raise ValueError(f"Evaluation file is empty: {path}")
    return records


def completed_question_ids(path: Path) -> set[str]:
    """Read successful IDs from an existing output file for resumable evaluation."""
    if not path.is_file():
        return set()
    completed: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            question_id = str(record.get("question_id") or "")
            if question_id and record.get("status") == "completed":
                completed.add(question_id)
    return completed


def citation_recall(
    expected_citations: Iterable[str], retrieved_evidence: Iterable[dict[str, Any]]
) -> dict[str, Any]:
    """Measure whether expected citations appear in retrieved evidence."""
    expected = {str(value).strip() for value in expected_citations if str(value).strip()}
    retrieved = {
        str(item.get("citation") or "").strip()
        for item in retrieved_evidence
        if str(item.get("citation") or "").strip()
    }
    matched = expected & retrieved
    return {
        "expected": sorted(expected),
        "retrieved": sorted(retrieved),
        "matched": sorted(matched),
        "recall": len(matched) / len(expected) if expected else None,
    }


def score_record(source: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    """Attach contract, abstention, and retrieval metrics to one model result."""
    reference = source.get("answer") if isinstance(source.get("answer"), dict) else {}
    answer = result.get("answer") if isinstance(result.get("answer"), dict) else {}
    metadata = source.get("metadata") if isinstance(source.get("metadata"), dict) else {}
    validation = result.get("validation") if isinstance(result.get("validation"), dict) else {}
    retrieval = citation_recall(
        metadata.get("resolved_citations") or [],
        (result.get("evidence_package") or {}).get("evidence") or [],
    )
    return {
        "contract_valid": validation.get("valid") is True,
        "expected_abstain": reference.get("abstain") is True,
        "actual_abstain": answer.get("abstain") is True,
        "abstention_correct": (reference.get("abstain") is True)
        == (answer.get("abstain") is True),
        "retrieval": retrieval,
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate completed and attempted-question metrics for one run."""
    completed = [record for record in records if record.get("status") == "completed"]
    failed = [record for record in records if record.get("status") == "failed"]
    scored = [record["metrics"] for record in completed]
    recalls = [
        float(metric["retrieval"]["recall"])
        for metric in scored
        if metric["retrieval"]["recall"] is not None
    ]

    def rate(key: str) -> float | None:
        return (
            sum(bool(metric.get(key)) for metric in scored) / len(scored)
            if scored
            else None
        )

    attempted = len(records)

    def attempted_rate(key: str) -> float | None:
        return (
            sum(bool(metric.get(key)) for metric in scored) / attempted
            if attempted
            else None
        )

    return {
        "attempted": attempted,
        "completed": len(completed),
        "failed": len(failed),
        "completion_rate": len(completed) / attempted if attempted else None,
        # Preserve the original completed-answer rates while publishing the
        # attempted-question denominators used for fair model comparison.
        "contract_valid_rate": rate("contract_valid"),
        "abstention_accuracy": rate("abstention_correct"),
        "contract_valid_rate_completed": rate("contract_valid"),
        "contract_valid_rate_attempted": attempted_rate("contract_valid"),
        "abstention_accuracy_completed": rate("abstention_correct"),
        "abstention_accuracy_attempted": attempted_rate("abstention_correct"),
        "mean_retrieval_citation_recall": sum(recalls) / len(recalls) if recalls else None,
        "warning": (
            "These automatic metrics test retrieval coverage, abstention behavior, citation "
            "provenance, and answer structure. They do not prove that cited law entails a claim; "
            "substantive legal correctness still requires manual review."
        ),
    }


def load_output_records(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    records: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict) and value.get("question_id"):
                records[str(value["question_id"])] = value
    return list(records.values())


def evaluate(
    config_path: Path | None,
    evaluation_path: Path | None,
    output_path: Path,
    *,
    device: str,
    use_adapter: bool,
    limit: int | None,
    resume: bool,
) -> dict[str, Any]:
    """Run pending held-out questions, append durable results, and return a summary."""
    config = load_runtime_config(config_path)
    source_path = evaluation_path or project_path(config, "evaluation.dataset")
    source_records = read_jsonl(source_path)
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be at least 1")
        source_records = source_records[:limit]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path = output_path.with_suffix(".summary.json")
    if output_path.exists() and not resume:
        raise FileExistsError(f"Output already exists; use --resume or a new path: {output_path}")
    completed = completed_question_ids(output_path) if resume else set()
    pending = [
        record for record in source_records if str(record["question_id"]) not in completed
    ]
    if pending:
        assistant = load_assistant(config_path, device=device, use_adapter=use_adapter)
        with output_path.open("a", encoding="utf-8") as handle:
            for index, source in enumerate(pending, 1):
                question_id = str(source["question_id"])
                started = time.perf_counter()
                try:
                    result = assistant.ask(str(source["question"]))
                    record = {
                        "question_id": question_id,
                        "question": source["question"],
                        "status": "completed",
                        "model_variant": "tuned" if use_adapter else "base",
                        "elapsed_ms": round((time.perf_counter() - started) * 1000),
                        "reference": source.get("answer"),
                        "metadata": source.get("metadata"),
                        "metrics": score_record(source, result),
                        "result": result,
                    }
                except Exception as error:
                    record = {
                        "question_id": question_id,
                        "question": source["question"],
                        "status": "failed",
                        "model_variant": "tuned" if use_adapter else "base",
                        "elapsed_ms": round((time.perf_counter() - started) * 1000),
                        "error_type": type(error).__name__,
                        "error": str(error),
                    }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                print(
                    json.dumps(
                        {
                            "progress": f"{index}/{len(pending)}",
                            "question_id": question_id,
                            "status": record["status"],
                            "elapsed_ms": record["elapsed_ms"],
                        }
                    ),
                    flush=True,
                )
    output_records = load_output_records(output_path)
    summary = {
        "model_variant": "tuned" if use_adapter else "base",
        "model": config["models"]["generator"],
        "generation_backend": (config.get("generation") or {}).get("backend", "transformers"),
        "evaluation_dataset": str(source_path),
        "evaluation_dataset_sha256": sha256_file(source_path),
        "output": str(output_path),
        **summarize(output_records),
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate one loaded Louisiana legal assistant against the held-out set."
    )
    parser.add_argument("--config", type=Path)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cuda")
    parser.add_argument("--base-model", action="store_true", help="Evaluate without the adapter.")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    summary = evaluate(
        args.config,
        args.dataset,
        args.output,
        device=args.device,
        use_adapter=not args.base_model,
        limit=args.limit,
        resume=args.resume,
    )
    print(json.dumps(summary, indent=2))
    return 0 if summary["failed"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
