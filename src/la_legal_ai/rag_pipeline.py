"""Runtime hybrid retrieval with index-consistency and reference expansion checks."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

from .evidence_contract import package_evidence
from .hybrid_search import hybrid_search
from .legal_references import expand_results_with_references
from .runtime_config import config_value, load_runtime_config, project_path
from .vector_index import DEFAULT_MODEL, load_dependencies, load_model


class LocalHybridRetriever:
    """Search synchronized BM25 and FAISS indexes over the Louisiana legal corpus."""

    def __init__(self, config: dict[str, Any]) -> None:
        """Resolve index paths while deferring expensive model and FAISS loading."""
        self.config = config
        self.lexical_index = project_path(config, "paths.lexical_index")
        self.vector_path = project_path(config, "paths.vector_index")
        self.manifest_path = project_path(config, "paths.vector_manifest")
        self.model: Any | None = None
        self.vector_index: Any | None = None

    def load(self, device: str | None = None) -> None:
        """Load retrieval resources and reject incomplete or mismatched indexes."""
        for path in (self.lexical_index, self.vector_path, self.manifest_path):
            if not path.is_file():
                raise FileNotFoundError(path)
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        if manifest.get("limited_smoke_index"):
            raise ValueError("The configured vector index is only a smoke-test index")
        faiss, _, _ = load_dependencies()
        self.vector_index = faiss.read_index(str(self.vector_path.resolve()))
        model_name = str(manifest.get("model") or config_value(self.config, "models.embedding", DEFAULT_MODEL))
        max_length = int(manifest.get("max_sequence_length", 1536))
        self.model = load_model(model_name, max_length, device)
        with closing(sqlite3.connect(f"file:{self.lexical_index.resolve()}?mode=ro", uri=True)) as connection:
            metadata = {
                row[0]: json.loads(row[1])
                for row in connection.execute("SELECT key, value FROM index_metadata")
            }
            chunk_count = int(connection.execute("SELECT count(*) FROM chunks").fetchone()[0])
        if manifest.get("source_chunks_sha256") != metadata.get("chunks_sha256"):
            raise ValueError("The vector and lexical indexes were built from different chunks")
        if self.vector_index.ntotal != chunk_count:
            raise ValueError("The vector and lexical indexes contain different chunk counts")

    def retrieve(
        self,
        query: str,
        *,
        candidate_limit: int | None = None,
        result_limit: int | None = None,
        expand_references: bool | None = None,
        reference_limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Fuse lexical and dense candidates, then optionally add linked provisions."""
        if self.model is None or self.vector_index is None:
            raise RuntimeError("Retriever is not loaded")
        candidate_limit = candidate_limit or int(
            config_value(self.config, "retrieval.candidate_limit", 50)
        )
        result_limit = result_limit or int(
            config_value(self.config, "retrieval.result_limit", 12)
        )
        if expand_references is None:
            expand_references = bool(
                config_value(self.config, "retrieval.expand_references", True)
            )
        reference_limit = reference_limit if reference_limit is not None else int(
            config_value(self.config, "retrieval.reference_limit", 8)
        )
        with closing(sqlite3.connect(f"file:{self.lexical_index.resolve()}?mode=ro", uri=True)) as connection:
            results = hybrid_search(
                connection,
                self.model,
                self.vector_index,
                query,
                candidate_limit,
                result_limit,
            )
            for result in results:
                result["retrieval_origin"] = "hybrid"
            if expand_references and reference_limit > 0:
                results.extend(
                    expand_results_with_references(
                        connection,
                        results,
                        max_expanded_results=reference_limit,
                    )
                )
        return results

    def evidence(self, query: str) -> dict[str, Any]:
        """Retrieve results and convert them into the model-facing evidence contract."""
        return package_evidence(
            query,
            self.retrieve(query),
            maximum_items=int(config_value(self.config, "retrieval.maximum_evidence_items", 20)),
        )


def load_retriever(config_path: Path | str | None = None, device: str | None = None) -> LocalHybridRetriever:
    """Load a ready-to-query retriever from a runtime configuration file."""
    retriever = LocalHybridRetriever(load_runtime_config(config_path))
    retriever.load(device)
    return retriever
