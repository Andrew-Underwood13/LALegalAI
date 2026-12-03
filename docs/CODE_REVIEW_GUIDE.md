# Code Review and Demonstration Guide

## Project in one minute

Louisiana Legal AI is a local, source-grounded research assistant for the Louisiana
Constitution, Revised Statutes, and Administrative Code. It validates and chunks official
sources, retrieves relevant passages with BM25 and semantic search, expands legal
cross-references, asks a Qwen3 30B MoE model to answer only from the supplied evidence, and
rejects structurally unsupported citations. A QLoRA adapter teaches conservative citation and
abstention behavior; paired held-out evaluation compares the same base model with and without
that adapter while keeping RAG constant.

## Trace one question

1. `web/retrieval_workbench.html` sends the question to `POST /api/answer`.
2. `api_service.py:create_app` validates the request and calls `LegalAssistant.ask`.
3. `legal_assistant.py:LegalAssistant.ask` invokes `LocalHybridRetriever.retrieve`.
4. `rag_pipeline.py` combines BM25 and FAISS dense retrieval, then optionally expands cited laws.
5. `evidence_contract.py:package_evidence` gives every retrieved chunk a stable evidence ID.
6. `model_runtime.py:QwenRuntime.generate` applies the grounded prompt and Unsloth model runtime.
7. `evidence_contract.py:validate_answer` rejects unknown evidence IDs, missing displayed
   citations, altered evidence text, and unofficial source hosts.
8. The API returns the answer, validation result, retrieved passages, and official source URLs.

## Critical components

- `scrape_louisiana_law.py`: source-specific crawling, parsing, normalization, and structural
  validation for the three Louisiana corpora.
- `audit_corpus.py`: automated corpus-quality checks and the stratified manual source-review UI.
- `chunk_corpus.py`: hierarchy-aware splitting with exact source spans and coverage checks.
- `retrieval_index.py`: reproducible SQLite FTS5/BM25 metadata index.
- `vector_index.py`: Qwen embedding generation and FAISS index publication.
- `hybrid_search.py`: reciprocal-rank fusion of lexical and semantic candidates.
- `legal_references.py`: extraction and resolution of legal cross-references.
- `evidence_contract.py`: evidence packaging and deterministic citation/provenance validation.
- `train_qlora.py`: Unsloth QLoRA training, smoke mode, checkpointing, and dataset validation.
- `model_runtime.py`: memory-safe base or adapter inference on DGX Spark.
- `evaluate_model.py`: resumable held-out execution that loads each 30B condition only once.
- `evaluation_report.py`: paired metrics and manual claim-to-evidence review artifacts.

## Demonstration sequence

Before the meeting, connect to the LSU VPN and Spark, then run inside `tmux`:

```bash
cd ~/Louisiana-Legal-AI
bash scripts/start_demo.sh
```

On the laptop, open a second terminal and create the tunnel:

```bash
ssh -L 8765:127.0.0.1:8765 aunderwood@SPARK_HOST
```

Open `http://127.0.0.1:8765`. Demonstrate:

1. A direct citation lookup that should retrieve one known provision.
2. A semantic question whose wording differs from the statute.
3. An insufficient-evidence question that should produce a cautious limitation or abstention.

For each example, show the answer, cited evidence, official source link, and Research view.

## Current automatic result

- Base plus RAG: 18/40 citation-contract-valid attempts (45.0%).
- Fine-tuned plus RAG: 37/40 citation-contract-valid attempts (92.5%).
- Paired changes: 20 improvements and one regression.
- Abstention accuracy: 33/40 (82.5%) in both conditions.
- One base response failed to produce any JSON object; the failure is retained rather than rerun.

Describe this as an improvement in citation-contract behavior until manual review establishes
whether unsupported legal claims also decreased.

## Claims to make carefully

- The deterministic validator proves citation IDs and source provenance are internally valid;
  it does not prove that a passage logically entails a generated claim.
- Retrieval recall and answer groundedness are separate measurements.
- Fine-tuning changes model behavior, not the legal corpus or retrieval index.
- The 40-question held-out set supports a pilot comparison, not a production safety claim.
- The system is a research assistant and does not provide legal advice.

## Command-line entry points

- `python -m la_legal_ai.scrape_louisiana_law`: scrape one or more legal corpora.
- `python -m la_legal_ai.vector_index`: build or audit the semantic index.
- `python -m la_legal_ai.hybrid_search QUERY`: inspect retrieval without generation.
- `python -m la_legal_ai.train_qlora --smoke-test`: one-step training integration test.
- `python -m la_legal_ai.assistant_cli QUESTION`: grounded terminal answer.
- `python -m la_legal_ai.evaluate_model`: resumable held-out model evaluation.
- `python -m la_legal_ai.evaluation_report`: compare base and tuned results.
- `python -m la_legal_ai.release_manifest --include-large`: hash final research artifacts.
- `python -m la_legal_ai.api_service`: serve the browser application and API.
