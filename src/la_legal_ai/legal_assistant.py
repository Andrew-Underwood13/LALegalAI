from __future__ import annotations

from pathlib import Path
import time
from typing import Any

from .evidence_contract import package_evidence
from .model_runtime import QwenRuntime
from .rag_pipeline import LocalHybridRetriever
from .runtime_config import config_value, load_runtime_config


class LegalAssistant:
    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.retriever = LocalHybridRetriever(config)
        self.runtime = QwenRuntime(config)

    def load(self, device: str | None = "cuda", use_adapter: bool = True) -> None:
        self.retriever.load(device)
        self.runtime.load(use_adapter=use_adapter)

    def retrieve(self, question: str) -> dict[str, Any]:
        return self.retriever.evidence(question)

    def ask(self, question: str) -> dict[str, Any]:
        started = time.perf_counter()
        results = self.retriever.retrieve(question)
        evidence = package_evidence(
            question,
            results,
            maximum_items=int(config_value(self.config, "retrieval.maximum_evidence_items", 20)),
        )
        result = self.runtime.generate(evidence)
        return {
            "query": question,
            "elapsed_ms": round((time.perf_counter() - started) * 1000),
            "result_count": len(results),
            "results": results,
            "evidence_package": evidence,
            **result,
        }


def load_assistant(
    config_path: Path | str | None = None,
    device: str | None = "cuda",
    use_adapter: bool = True,
) -> LegalAssistant:
    assistant = LegalAssistant(load_runtime_config(config_path))
    assistant.load(device=device, use_adapter=use_adapter)
    return assistant
