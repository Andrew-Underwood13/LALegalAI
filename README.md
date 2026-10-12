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

- `outputs/la-legal-scraper/`: scraper source, tests, requirements, and scraper documentation
- `work/`: generated smoke-test artifacts; ignored by Git
- `outputs/la-legal-scraper/data/`: generated full corpora and raw source cache; ignored by Git

Additional directories for retrieval, evaluation, training, and the application will be added as those components are implemented.

## Reproducibility

Generated corpora, source caches, vector indexes, virtual environments, and model weights are intentionally excluded from ordinary Git history because they are large and reproducible. Source code, dependency files, evaluation datasets, training-data construction logic, configuration files, tests, documentation, and summary results should be committed.

See [the scraper documentation](outputs/la-legal-scraper/README.md) for setup and execution instructions.

See [the technical decision map](TECHNICAL_DECISION_MAP.md) for the choices, validation evidence, known source limitations, and remaining decision gates through the current chunking milestone.

## Status

Corpus scraping, validation, manual review, parser repair, and hierarchy-aware chunking are implemented. The current corpus audit reports zero errors and eight documented official-source warnings, and the chunker has produced 102,403 validated chunks from 73,852 source records. Retrieval, evaluation, fine-tuning, and application components are planned work.
