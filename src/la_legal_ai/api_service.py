"""FastAPI entry point for the browser application and legal-assistant API."""

from __future__ import annotations

import argparse
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from .evidence_contract import package_evidence
from .legal_assistant import LegalAssistant
from .runtime_config import config_value, load_runtime_config
from .paths import WEB_DIR


def create_app(config_path: Path | str | None = None, use_adapter: bool = True) -> Any:
    """Create the API, load shared model resources at startup, and register routes."""
    try:
        from fastapi import FastAPI, HTTPException, Query
        from fastapi.responses import FileResponse
    except ImportError as error:
        raise RuntimeError("Install requirements/serving.txt before starting the API") from error

    assistant = LegalAssistant(load_runtime_config(config_path))

    @asynccontextmanager
    async def lifespan(_: Any):
        """Load heavyweight retrieval and generation resources once per process."""
        assistant.load(device="cuda", use_adapter=use_adapter)
        yield

    app = FastAPI(title="Louisiana Legal AI", version="0.1.0", lifespan=lifespan)

    def question_from(request: dict[str, Any]) -> str:
        """Extract and validate the question field from a JSON request body."""
        question = str(request.get("question") or "").strip()
        if len(question) < 2 or len(question) > 4000:
            raise HTTPException(status_code=422, detail="Question must contain 2 to 4,000 characters")
        return question

    @app.get("/")
    def index() -> Any:
        """Serve the dependency-free browser workbench."""
        return FileResponse(WEB_DIR / "retrieval_workbench.html")

    @app.get("/api/health")
    def health() -> dict[str, str]:
        """Report that startup completed and identify the active configuration profile."""
        return {"status": "ok", "profile": str(assistant.config.get("profile", "unknown"))}

    @app.get("/api/search")
    def search(
        q: str = Query(min_length=2, max_length=4000),
        limit: int = Query(12, ge=1, le=30),
        references: bool = Query(True),
        reference_limit: int = Query(8, ge=0, le=30),
    ) -> dict[str, Any]:
        """Run retrieval only and return ranked chunks plus packaged evidence."""
        try:
            started = time.perf_counter()
            results = assistant.retriever.retrieve(
                q,
                result_limit=limit,
                expand_references=references,
                reference_limit=reference_limit,
            )
            evidence = package_evidence(
                q,
                results,
                maximum_items=int(
                    config_value(assistant.config, "retrieval.maximum_evidence_items", 20)
                ),
            )
            return {
                "query": q,
                "elapsed_ms": round((time.perf_counter() - started) * 1000),
                "result_count": len(results),
                "results": results,
                "evidence_package": evidence,
            }
        except (ValueError, RuntimeError) as error:
            raise HTTPException(status_code=400, detail=str(error)) from error

    @app.post("/api/retrieve")
    def retrieve(request: dict[str, Any]) -> dict[str, Any]:
        """Build an evidence package for a validated natural-language question."""
        try:
            return assistant.retrieve(question_from(request))
        except (ValueError, RuntimeError) as error:
            raise HTTPException(status_code=400, detail=str(error)) from error

    @app.post("/api/answer")
    def answer(request: dict[str, Any]) -> dict[str, Any]:
        """Retrieve evidence, generate an answer, and return validation details."""
        try:
            return assistant.ask(question_from(request))
        except (ValueError, RuntimeError) as error:
            raise HTTPException(status_code=400, detail=str(error)) from error

    return app


def main() -> int:
    """Parse server options and run the application with Uvicorn."""
    parser = argparse.ArgumentParser(description="Serve Louisiana Legal AI over HTTP.")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--base-model", action="store_true")
    args = parser.parse_args()
    try:
        import uvicorn
    except ImportError as error:
        raise RuntimeError("Install requirements/serving.txt before starting the API") from error
    app = create_app(args.config, use_adapter=not args.base_model)
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
