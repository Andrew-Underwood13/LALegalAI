from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path
from typing import Any

from .paths import MIGRATIONS_DIR, REPORTS_DIR
from .retrieval_index import DEFAULT_CHUNKS, DEFAULT_INDEX, file_sha256


BASE = Path(__file__).parent
AUDIT_REPORT = REPORTS_DIR / "corpus-audit" / "audit_summary.json"
CHUNK_REPORT = REPORTS_DIR / "chunk-audit" / "chunking_manifest.json"
REFERENCE_REPORT = REPORTS_DIR / "reference-graph" / "reference_graph_manifest.json"
POSTGRES_ASSETS = (
    BASE / "postgres_store.py",
    BASE / "manage_postgres.py",
    BASE / "embed_postgres.py",
    MIGRATIONS_DIR / "001_postgres_pgvector.sql",
    MIGRATIONS_DIR / "002_postgres_vector_index.sql",
)


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def inspect_project(deep_hash_check: bool = False) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    def check(name: str, passed: bool, detail: Any) -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    audit = read_json(AUDIT_REPORT)
    check(
        "validated corpus audit",
        audit.get("status") in {"passed", "passed_with_warnings"}
        and audit.get("severity_counts", {}).get("error", 0) == 0,
        {
            "status": audit.get("status"),
            "records": audit.get("total_records"),
            "warnings": audit.get("severity_counts", {}).get("warning", 0),
        },
    )

    chunk = read_json(CHUNK_REPORT)
    check(
        "validated hierarchy-aware chunks",
        chunk.get("status") == "passed" and DEFAULT_CHUNKS.is_file(),
        {
            "chunks": chunk.get("chunks"),
            "retrieval_eligible_chunks": chunk.get("retrieval_eligible_chunks"),
            "sha256": chunk.get("output", {}).get("sha256"),
        },
    )
    if deep_hash_check and DEFAULT_CHUNKS.is_file():
        actual_hash = file_sha256(DEFAULT_CHUNKS)
        expected_hash = chunk.get("output", {}).get("sha256")
        check("chunk file hash", actual_hash == expected_hash, actual_hash)

    if DEFAULT_INDEX.is_file():
        with sqlite3.connect(f"file:{DEFAULT_INDEX.resolve()}?mode=ro", uri=True) as connection:
            metadata = {
                row[0]: json.loads(row[1])
                for row in connection.execute("SELECT key, value FROM index_metadata")
            }
            chunk_count = int(connection.execute("SELECT count(*) FROM chunks").fetchone()[0])
            reference_count = int(
                connection.execute("SELECT count(*) FROM cross_references").fetchone()[0]
            )
        index_ok = (
            chunk_count == chunk.get("retrieval_eligible_chunks")
            and metadata.get("chunks_sha256") == chunk.get("output", {}).get("sha256")
        )
        check(
            "SQLite BM25 and reference index",
            index_ok,
            {"chunks": chunk_count, "cross_references": reference_count},
        )
    else:
        check("SQLite BM25 and reference index", False, "index file missing")

    reference = read_json(REFERENCE_REPORT)
    check(
        "legal cross-reference graph",
        reference.get("status") == "passed"
        and int(reference.get("resolved_references", 0)) > 0,
        {
            "stored": reference.get("stored_references"),
            "resolved": reference.get("resolved_references"),
            "unresolved": reference.get("unresolved_references"),
        },
    )

    missing_postgres = [str(path) for path in POSTGRES_ASSETS if not path.is_file()]
    check(
        "PostgreSQL/pgvector migration path",
        not missing_postgres,
        "ready" if not missing_postgres else {"missing": missing_postgres},
    )

    return {
        "status": "ready_for_pc" if all(item["passed"] for item in checks) else "attention_needed",
        "checks": checks,
        "intentionally_deferred": [
            "full Qwen embedding generation",
            "reviewed training, evaluation, and validation datasets",
            "QLoRA execution and model evaluation on DGX Spark",
        ],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check laptop-to-PC project readiness.")
    parser.add_argument("--deep", action="store_true", help="Recalculate the 291 MB chunk hash.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = inspect_project(args.deep)
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "ready_for_pc" else 1


if __name__ == "__main__":
    raise SystemExit(main())
