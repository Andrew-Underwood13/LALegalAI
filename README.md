# Louisiana Legal RAG Assistant

This repository contains a research project evaluating whether retrieval-augmented generation (RAG) and behavioral QLoRA fine-tuning can reduce unsupported claims in a Louisiana legal research assistant.

## Planned System

The project covers:

- Collection and validation of the Louisiana Constitution, Revised Statutes, and Administrative Code
- Hierarchy-aware legal-text chunking
- Keyword and semantic retrieval with reranking
- Citation and groundedness validation
- Behavioral fine-tuning for conservative answers, citations, and abstention
- Evaluation of one base SLM in four configurations: base, base with RAG, fine-tuned, and fine-tuned with RAG

## Repository Layout

- `src/la_legal_ai/`: scraper, validation, chunking, retrieval, and database code
- `tests/`: automated regression tests
- `data/`: generated corpora, raw source cache, and chunks; ignored by Git
- `reports/`: compact validation evidence and manual-review results
- `database/migrations/`: PostgreSQL and pgvector schema migrations
- `web/`: local retrieval workbench interface
- `requirements/`: dependency files grouped by runtime purpose
- `docs/`: detailed workflow and technical decisions
- `indexes/` and `work/`: generated local artifacts; ignored by Git

DGX Spark configuration, Linux bootstrap scripts, model acquisition, QLoRA training, grounded inference, and API-serving entry points are included. Reviewed training and evaluation records remain project deliverables rather than generated placeholders.

## Reproducibility

Generated corpora, source caches, vector indexes, virtual environments, and model weights are intentionally excluded from ordinary Git history because they are large and reproducible. Source code, dependency files, evaluation datasets, training-data construction logic, configuration files, tests, documentation, and summary results should be committed.

See [the pipeline guide](docs/PIPELINE_GUIDE.md) for setup and execution instructions.

See [the technical decision map](docs/TECHNICAL_DECISION_MAP.md) for the choices, validation evidence, known source limitations, and remaining decision gates through the current retrieval-index milestone.

See [the DGX Spark runbook](docs/DGX_SPARK_RUNBOOK.md) for transfer, installation, embedding, QLoRA, inference, and SSH-tunneling commands.

See [the code review guide](docs/CODE_REVIEW_GUIDE.md) for the end-to-end question trace, critical components, command-line entry points, demonstration sequence, and limitations.

## Status

Corpus scraping, validation, manual review, parser repair, hierarchy-aware chunking, BM25 indexing, tokenizer verification, cross-reference expansion, evidence validation, corpus change reporting, and the PostgreSQL/pgvector path are implemented. The full 116,064-vector FAISS index was generated with Qwen3-Embedding-0.6B. A 266/41/40 training, validation, and held-out split was prepared, and a Qwen3 30B MoE behavioral QLoRA adapter completed three epochs on DGX Spark. In paired 40-question RAG evaluation, attempted-question citation-contract validity increased from 45.0% for the base model to 92.5% for the tuned model; abstention accuracy was 82.5% for both. Manual claim-to-evidence review remains before reporting substantive unsupported-claim or hallucination rates.
