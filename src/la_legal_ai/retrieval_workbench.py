from __future__ import annotations

import argparse
import json
import sqlite3
import time
import webbrowser
from contextlib import closing
from datetime import UTC, datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .evidence_contract import grounded_system_prompt, package_evidence
from .legal_references import expand_results_with_references
from .paths import WEB_DIR, WORK_DIR
from .retrieval_index import DEFAULT_INDEX, lexical_search


DEFAULT_HTML = WEB_DIR / "retrieval_workbench.html"
DEFAULT_LOG = WORK_DIR / "retrieval_queries.jsonl"


def search_index(
    index_path: Path,
    query: str,
    limit: int = 10,
    expand_references: bool = True,
    reference_limit: int = 10,
) -> dict[str, object]:
    query = query.strip()
    if not query:
        raise ValueError("Enter a legal question, phrase, or citation")
    started = time.perf_counter()
    with closing(sqlite3.connect(f"file:{index_path.resolve()}?mode=ro", uri=True)) as connection:
        results = lexical_search(connection, query, limit)
        for result in results:
            result["retrieval_origin"] = "lexical"
            result["relevance"] = -float(result.pop("bm25_score"))
        if expand_references:
            results.extend(
                expand_results_with_references(
                    connection,
                    results,
                    max_expanded_results=reference_limit,
                )
            )
    elapsed_ms = round((time.perf_counter() - started) * 1000)
    evidence = package_evidence(query, results, maximum_items=len(results) or 1)
    return {
        "query": query,
        "elapsed_ms": elapsed_ms,
        "result_count": len(results),
        "results": results,
        "evidence_package": evidence,
        "grounded_system_prompt": grounded_system_prompt(),
    }


def append_query_log(path: Path, response: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "searched_at": datetime.now(UTC).isoformat(),
        "query": response["query"],
        "elapsed_ms": response["elapsed_ms"],
        "result_count": response["result_count"],
        "result_chunk_ids": [item["chunk_id"] for item in response["results"]],
    }
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(entry, ensure_ascii=True) + "\n")


def make_handler(index_path: Path, html_path: Path, log_path: Path) -> type[BaseHTTPRequestHandler]:
    class WorkbenchHandler(BaseHTTPRequestHandler):
        def send_bytes(self, body: bytes, content_type: str, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, value: object, status: int = 200) -> None:
            self.send_bytes(
                json.dumps(value, ensure_ascii=True).encode("utf-8"),
                "application/json; charset=utf-8",
                status,
            )

        def do_GET(self) -> None:  # noqa: N802 - required by BaseHTTPRequestHandler
            parsed = urlparse(self.path)
            if parsed.path == "/":
                self.send_bytes(html_path.read_bytes(), "text/html; charset=utf-8")
                return
            if parsed.path == "/api/health":
                self.send_json({"status": "ok", "index": str(index_path)})
                return
            if parsed.path == "/api/search":
                params = parse_qs(parsed.query)
                try:
                    response = search_index(
                        index_path,
                        params.get("q", [""])[0],
                        min(max(int(params.get("limit", ["10"])[0]), 1), 30),
                        params.get("references", ["true"])[0].lower() == "true",
                        min(max(int(params.get("reference_limit", ["10"])[0]), 0), 30),
                    )
                    append_query_log(log_path, response)
                    self.send_json(response)
                except (ValueError, sqlite3.Error) as error:
                    self.send_json({"error": str(error)}, HTTPStatus.BAD_REQUEST)
                return
            self.send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

        def log_message(self, format: str, *args: object) -> None:
            return

    return WorkbenchHandler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the local legal retrieval workbench.")
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--html", type=Path, default=DEFAULT_HTML)
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true", help="Open the workbench in a browser.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.index.is_file():
        raise FileNotFoundError(f"Retrieval index not found: {args.index}")
    if not args.html.is_file():
        raise FileNotFoundError(f"Workbench page not found: {args.html}")
    server = ThreadingHTTPServer(
        (args.host, args.port), make_handler(args.index, args.html, args.log)
    )
    url = f"http://{args.host}:{args.port}"
    print(f"Louisiana Legal Research Workbench: {url}", flush=True)
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
