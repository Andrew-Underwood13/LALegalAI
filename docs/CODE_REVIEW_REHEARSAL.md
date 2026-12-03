# Code Review Rehearsal

This is the short route through the project for the in-person review. It is not a list of
every file. The goal is to explain one complete question, then show the components that make
the result reproducible and testable.

## Opening statement (about 90 seconds)

Louisiana Legal AI is a local research assistant for the Louisiana Constitution, Revised
Statutes, and Administrative Code. I built source-specific scrapers because the official
sources use different HTML and DOCX structures, normalized the results into one legal-record
schema, and created hierarchy-aware chunks. At query time, the system combines BM25 keyword
search with Qwen semantic embeddings, fuses the rankings, and expands legal cross-references.

The retrieved passages are packaged as numbered evidence and supplied to a Qwen3 30B A3B
model. A deterministic validator rejects unknown evidence IDs, altered citations, and
unofficial source links. I then trained a small QLoRA adapter to improve citation discipline,
abstention, and response structure without trying to store Louisiana law in the model weights.
On 40 held-out questions, citation-contract validity improved from 45.0% for the base model
with RAG to 92.5% for the tuned model with the same RAG system. That is a behavioral result;
manual legal review is still required before claiming a lower substantive hallucination rate.

## Repository map

Show these folders in this order:

1. `src/la_legal_ai/`: the Python application and pipeline components.
2. `tests/`: regression tests for parsing, chunking, retrieval, validation, and evaluation.
3. `configs/`: laptop and DGX Spark runtime settings.
4. `data/` and `indexes/`: generated corpus, chunks, BM25 metadata, and FAISS vectors.
5. `datasets/`: training, validation, and held-out evaluation records.
6. `reports/`: corpus audits, training logs, and paired evaluation evidence.
7. `web/`: the browser interface.
8. `scripts/` and `containers/`: reproducible launch, training, and remote-compute setup.

## Trace one question through the code

Use this as the main code walkthrough:

1. `web/retrieval_workbench.html` sends a question to `POST /api/answer`.
2. `api_service.py:create_app` owns the HTTP endpoints and loads one assistant instance.
3. `legal_assistant.py:LegalAssistant.ask` coordinates retrieval, evidence packaging,
   generation, and validation.
4. `rag_pipeline.py:LocalHybridRetriever.retrieve` runs lexical search, dense search,
   reciprocal-rank fusion, and reference expansion.
5. `evidence_contract.py:package_evidence` assigns stable evidence IDs and preserves the
   official citation and source URL.
6. `model_runtime.py:QwenRuntime.generate` renders the grounded prompt and runs either the
   base model or the QLoRA adapter.
7. `evidence_contract.py:validate_answer` checks the response structure, evidence IDs,
   displayed citations, quoted evidence, and source provenance.
8. The API returns the answer, validation details, retrieved passages, and official links.

## Critical functions to know

### Collection and normalization

- `scrape_louisiana_law.py:crawl_legis` traverses the Constitution and Revised Statutes.
- `scrape_louisiana_law.py:scrape_lac` downloads and processes Administrative Code DOCX files.
- `scrape_louisiana_law.py:split_lac_records` reconstructs title, part, chapter, subchapter,
  and section hierarchy.
- `scrape_louisiana_law.py:docx_table_lines` converts table cells into labeled text that can
  be retrieved without losing row structure.
- `scrape_louisiana_law.py:validate_records` catches duplicates, missing citations, weak text,
  and structural gaps before publishing a corpus.

### Chunking and retrieval

- `chunk_corpus.py:semantic_units` finds legal boundaries before splitting text.
- `chunk_corpus.py:chunk_record` builds chunks with overlap, parent context, exact source spans,
  and stable IDs.
- `retrieval_index.py:lexical_search` searches the SQLite FTS5/BM25 index.
- `vector_index.py:encode_query` produces the dense query vector.
- `hybrid_search.py:reciprocal_rank_fusion` combines lexical and semantic ranks without mixing
  their incompatible raw scores.
- `legal_references.py` extracts and resolves citations so retrieval can follow related law.

### Generation and safeguards

- `evidence_contract.py:grounded_system_prompt` defines the answer contract.
- `evidence_contract.py:validate_answer` is the deterministic safety boundary.
- `model_runtime.py:QwenRuntime.load` loads the quantized base model and optional adapter.
- `legal_assistant.py:LegalAssistant.ask` is the simplest place to explain the full request.

### Training and evaluation

- `prepare_training_data.py:prepare` converts reviewed CSV examples into deterministic splits.
- `train_qlora.py:_train_unsloth` configures the QLoRA adapter and trainer.
- `evaluate_model.py:evaluate` runs resumable held-out inference and records failures.
- `evaluation_report.py:comparison_summary` calculates paired changes, confidence intervals,
  and the exact paired significance test.

## CLI options worth knowing

### Start the application

```bash
bash scripts/start_demo.sh
```

The script performs readiness checks, starts the containerized API, loads the tuned adapter,
and serves the interface on port 8765.

### Serve directly

```bash
python -m la_legal_ai.api_service --config configs/dgx_spark.json --host 127.0.0.1 --port 8765
```

- `--config`: runtime paths, models, retrieval limits, and generation settings.
- `--host`: network interface to bind. Keep `127.0.0.1` when using an SSH tunnel.
- `--port`: HTTP port for the UI and API.
- `--base-model`: disables the adapter for comparison.

### Inspect retrieval without generation

```bash
python -m la_legal_ai.hybrid_search "R.S. 14:93.12" --device cuda --limit 5
```

- `--limit`: number of fused results returned.
- `--candidates`: lexical and dense candidates considered before fusion.
- `--device`: CPU, CUDA, or MPS for query embedding.

### Evaluate a model condition

```bash
python -m la_legal_ai.evaluate_model --config configs/dgx_spark.json \
  --output reports/evaluation/tuned_rag.jsonl --resume
```

- `--base-model`: evaluates the base model instead of the adapter.
- `--limit`: runs a small smoke test.
- `--resume`: skips question IDs already written successfully.

## Live demonstration

Before the meeting:

1. Connect to the LSU VPN.
2. SSH to the Spark and attach to a `tmux` session.
3. Run `bash scripts/start_demo.sh` from `~/Louisiana-Legal-AI`.
4. On the laptop, open a second terminal and run:

```bash
ssh -L 8765:127.0.0.1:8765 aunderwood@SPARK_HOST
```

5. Open `http://127.0.0.1:8765` and confirm `/api/health` before the review.

Demonstrate these three behaviors:

1. Direct citation: `What does R.S. 14:93.12 prohibit, and what exceptions apply?`
2. Semantic retrieval: `When may a person under twenty-one possess alcohol in Louisiana?`
3. Corpus boundary: `What does the Baton Rouge municipal code require for this issue?`

For each answer, show the retrieved evidence, official source link, displayed citation, and
validation state. For the third question, explain that municipal ordinances are outside the
three-corpus scope, so a cautious limitation is preferable to an invented answer.

## Likely questions and short answers

**Why use both BM25 and embeddings?**

BM25 is excellent for exact citations and legal phrases. Dense embeddings help when the user
describes a concept using different words. Rank fusion benefits from both without pretending
their raw scores are comparable.

**Why not fine-tune the law directly into the model?**

Weights are difficult to update and cannot provide reliable provenance. The corpus holds the
law; the adapter teaches the model how to use retrieved evidence conservatively.

**What does the validator prove?**

It proves that the response follows the required structure and refers only to evidence and
official sources supplied for that question. It does not prove legal entailment.

**Why is the tuned result meaningful if retrieval recall barely changed?**

That separation is useful. The evidence supplied to each condition was almost the same, while
contract-valid answers increased by 47.5 points. The measured change is therefore consistent
with improved answer behavior rather than a better index.

**Why only 40 evaluation questions?**

They provide a paired semester-project pilot across several question types. The confidence
intervals and exact paired test are reported, but the set is not presented as production
certification.

**What was the hardest technical problem?**

The non-uniform legal sources required more engineering than the model call: HTML navigation,
DOCX hierarchy, tables, citation cleanup, and source-level validation all needed different
logic while producing one consistent record format.

**What would you do next?**

Complete blinded claim-to-evidence review, expand difficult and adversarial questions, add
automatic legal-source change detection, and monitor retrieval and abstention in deployment.

## Fallback plan

- If the browser cannot connect, show `curl http://127.0.0.1:8765/api/health` and run
  `python -m la_legal_ai.assistant_cli` inside the Spark session.
- If generation cannot start, demonstrate `hybrid_search` and open the saved paired evaluation
  records in `reports/evaluation/`.
- Keep the presentation and `reports/evaluation/automatic_results.md` available locally.
- Do not spend the review debugging infrastructure. Explain the failure boundary and continue
  with saved, reproducible evidence.

## Final pre-review checklist

- Repository link opens without authentication.
- Spark access, VPN, Docker, model cache, adapter, indexes, and port tunnel are confirmed.
- Three demo questions have been run once after the latest code update.
- Working tree status is understood; no accidental large model or cache files are staged.
- Presentation degree and major are filled in.
- Automatic results are described as citation-contract behavior, not attorney-verified legal
  accuracy.
