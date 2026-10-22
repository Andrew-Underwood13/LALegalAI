# Louisiana Legal Corpus Scraper

This scraper collects text for a Louisiana legal RAG corpus from official public sources:

- Louisiana Constitution: `https://legis.la.gov/legis/Laws_Toc.aspx?folder=72`
- Louisiana Revised Statutes: `https://legis.la.gov/legis/Laws_Toc.aspx?folder=75&level=Parent`
- Louisiana Administrative Code: `https://www.doa.la.gov/doa/osr/louisiana-administrative-code/`

The output is newline-delimited JSON (`.jsonl`) with metadata attached to every record, including source URL, corpus name, crawl timestamp, document title, and citation-like labels when detected. Constitution, Revised Statutes, and Administrative Code records all use the same general shape with `record_id`, `text_hash`, `unit_type`, `title_number`, `article`, `part`, `chapter`, `subchapter`, `section`, `section_heading`, `citation`, `source_url`, and `text`.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements\scraper.txt
.\.venv\Scripts\python -m pip install -e .
```

## Quick smoke test

```powershell
.\.venv\Scripts\python -m la_legal_ai.scrape_louisiana_law --corpus constitution --max-pages 5 --out data\sample_constitution.jsonl
```

## Full scrape

```powershell
.\.venv\Scripts\python -m la_legal_ai.scrape_louisiana_law --corpus all --out-dir data
```

This creates:

- `data\constitution.jsonl`
- `data\revised_statutes.jsonl`
- `data\administrative_code.jsonl`
- `data\raw\...` cached HTML/DOCX source files
- `data\manifests\...` crawl manifests
- `data\manifests\*_validation.json` completeness and duplicate-check reports

## Notes

- The Legislature site itself says its law pages are updated through the 2025 First Extraordinary Session and includes a non-authoritative disclaimer. Preserve `source_url` in your RAG system so users can verify.
- Administrative Code titles are currently published as Word `.docx` files. The scraper downloads every linked title file from the index page, extracts the document XML directly, drops the front table of contents, and writes one JSONL record per detected section with hierarchy metadata. Word tables are serialized with explicit table, row, and column labels so their relationships remain available to retrieval and model reasoning; table cells cannot be mistaken for hierarchy headings.
- Combined Administrative Code compilations are split by the title headings inside the document, including the combined Title 35 and Title 46:XLI file.
- Constitution and Revised Statutes records are written at the Legislature `Law.aspx` base unit, usually one constitutional section or revised statute section per record.
- Outputs are published atomically only after validation passes. A failed source request, source with no records, conflicting duplicate citation, unexpectedly small source index, or badly degraded section recognition fails the run and removes that corpus's final JSONL rather than leaving a partial file.
- Identical duplicate records are removed. Conflicting records with the same citation cause validation to fail for manual inspection.
- `record_id` is stable for a legal unit and `text_hash` changes when its normalized text changes; these support later session-to-session change reports.
- Use `--delay 1.0` or higher if you are doing repeated full crawls.
- The default delay is now `0.1` seconds for uncached requests. Use `--delay 0` for the fastest run, or `--delay 0.25` to be gentler.
- Administrative Code downloads can run in parallel with `--workers`; the default is `4`. Increase cautiously, for example `--workers 8`, if your connection and the source site tolerate it.
- Re-running the script is resumable because raw downloads are cached by URL hash.

## Faster runs

For faster full runs, use:

```powershell
.\.venv\Scripts\python -m la_legal_ai.scrape_louisiana_law --corpus constitution --out-dir data --delay 0
.\.venv\Scripts\python -m la_legal_ai.scrape_louisiana_law --corpus revised_statutes --out-dir data --delay 0
.\.venv\Scripts\python -m la_legal_ai.scrape_louisiana_law --corpus administrative_code --out-dir data --delay 0 --workers 8
```

If a source starts timing out or returning errors, rerun with `--delay 0.25` or fewer workers. Cached files are reused, so a rerun is usually much faster.

## Content audit

After all three corpora pass scraper validation, run the offline text audit:

```powershell
.\.venv\Scripts\python -m la_legal_ai.audit_corpus --data-dir data --output-dir reports\corpus-audit
```

The audit verifies JSON structure, official source domains, stored text hashes, stable record IDs, section metadata, suspicious extraction markers, and text-length outliers. It does not alter the corpus. It creates:

- `reports\corpus-audit\audit_summary.json`: counts, corpus hashes, text-length statistics, and audit status.
- `reports\corpus-audit\audit_findings.jsonl`: individual errors and warnings requiring investigation.
- `reports\corpus-audit\manual_review_sample.csv`: a 45-record, hierarchy-stratified sample for comparison with the official source pages.
- `reports\corpus-audit\manual_review.html`: an interactive local review page that saves progress in the browser and exports the completed review as CSV.

Open `manual_review.html` in a browser. For every record, follow the official source link, compare the citation, heading, complete provision text, and hierarchy, and record the result. Export the completed review to CSV when finished. Automated checks can identify likely extraction problems, but this source comparison is what verifies that legally meaningful text was not silently omitted.

When only deterministic legislative parsing or text-cleaning rules change, existing validated Constitution and Revised Statutes JSONL files can be reprocessed without revisiting tens of thousands of cached pages:

```powershell
.\.venv\Scripts\python -m la_legal_ai.reprocess_legislative_corpus --corpus all --data-dir data
```

The reprocessor requires unchanged record and source coverage, reruns full validation, and publishes atomically. Administrative Code table or hierarchy changes must still be rebuilt from the cached DOCX files.

## RAG chunking

Create retrieval-ready chunks only after the corpus audit passes:

```powershell
.\.venv\Scripts\python -m la_legal_ai.chunk_corpus --data-dir data
```

The chunker keeps short legal provisions intact and splits long provisions at subsection or table-row boundaries. Only an oversized individual legal paragraph falls back to a token window. Every chunk retains its citation, hierarchy, official source URL, parent record ID, exact source character span, and a compact context prefix for later BM25 and vector indexing. Front matter and official citation-only pages remain in the output for coverage accounting but are marked `retrieval_eligible: false`.

Defaults are an estimated 500-token target, 750-token maximum, and 75-token overlap. They are command-line settings rather than fixed corpus assumptions. The conservative estimator accounts for ordinary legal prose, dense numeric tables, and mixed letter-number codes. The selected embedding model's tokenizer is still audited separately so estimation can never silently become truncation.

The command writes:

- `data\chunks\legal_chunks.jsonl`: chunk records.
- `reports\chunk-audit\chunking_manifest.json`: input hashes, configuration, coverage counts, corpus counts, output hash, and token-size distribution suitable for committing with the project.

Chunking fails instead of publishing output if any source record has a gap, a span does not reproduce the exact source text, a chunk exceeds the configured maximum, or duplicate chunk IDs are found.

## Local retrieval indexes

Build the dependency-free SQLite metadata and BM25 index with the scraper environment:

```powershell
.\.venv\Scripts\python -m la_legal_ai.retrieval_index
.\.venv\Scripts\python -m la_legal_ai.search_legal_index "minimum drinking age purchase alcohol" --limit 10
```

The index is written to the repository-level `indexes\retrieval.sqlite3`. It contains only the 116,064 retrieval-eligible chunks, preserves the stable chunk-to-vector row mapping, weights citations and hierarchy context above body text, validates the source chunk hash, and publishes atomically. The generated database is ignored by Git because it is reproducible and about 430 MB.

Semantic retrieval uses a separate environment so PyTorch and FAISS cannot disturb the lightweight scraper:

On the NVIDIA PC, install the current CUDA-enabled PyTorch build from the official PyTorch installer before installing this requirements file. The requirements command will keep that compatible build rather than replacing it with a CPU-only setup.

```powershell
py -3.12 -m venv .venv-rag
.\.venv-rag\Scripts\python -m pip install -r requirements\retrieval.txt
.\.venv-rag\Scripts\python -m pip install -e .
.\.venv-rag\Scripts\python -m la_legal_ai.vector_index --audit-only --device cuda
.\.venv-rag\Scripts\python -m la_legal_ai.vector_index --device cuda --batch-size 16
.\.venv-rag\Scripts\python -m la_legal_ai.hybrid_search "What laws control the minimum drinking age?"
```

The selected embedding model is `Qwen/Qwen3-Embedding-0.6B`. The committed tokenizer audit covers every eligible chunk: median 431 tokens, 99th percentile 826, maximum 1,227, and zero chunks above the configured 1,536-token ceiling. Documents are embedded with hierarchy context, normalized, and stored in an exact FAISS `IndexFlatIP`; query embeddings use Qwen's retrieval instruction. Hybrid search combines the top BM25 and dense candidates with reciprocal-rank fusion.

`--limit N` may be used with `vector_index.py` for a small pipeline smoke test, but the resulting manifest is marked as limited and `hybrid_search.py` refuses to treat it as a production index. The full vector build should be run on the NVIDIA project PC. A CPU smoke test succeeded on this laptop, but CPU throughput is not practical for all 116,064 chunks.

## PostgreSQL and pgvector deployment path

PostgreSQL with the `pgvector` extension is the planned durable store for chunks, embeddings, cross-references, and retrieval logs. The local SQLite FTS5 index remains useful as a reproducible BM25 baseline. PostgreSQL's built-in `ts_rank` ranking is full-text ranking, not BM25, so the two should not be described as equivalent in the evaluation.

The schema uses Qwen3-Embedding-0.6B's full 1,024-dimensional output and cosine distance. It supports exact vector search immediately. An HNSW cosine index is included for the production-sized corpus; because HNSW is approximate, exact search should remain available for recall checks.

On the PC or database host, install PostgreSQL and pgvector, create an empty database, then:

```powershell
.\.venv-rag\Scripts\python -m pip install -r requirements\postgres.txt
$env:LA_LEGAL_DATABASE_URL = "postgresql://USER:PASSWORD@HOST:5432/la_legal_ai"
.\.venv-rag\Scripts\python -m la_legal_ai.manage_postgres migrate
.\.venv-rag\Scripts\python -m la_legal_ai.manage_postgres load
.\.venv-rag\Scripts\python -m la_legal_ai.manage_postgres status
.\.venv-rag\Scripts\python -m la_legal_ai.embed_postgres --device cuda --batch-size 16
```

Keep the real connection URL in an uncommitted `.env`; `.env.example` documents the variable without containing credentials. The loader validates chunk hashes and counts, removes chunks no longer present, rebuilds legal cross-references, and preserves an existing embedding only when that chunk's text hash is unchanged. This makes a later corpus refresh incremental instead of requiring every unchanged provision to be embedded again.

`postgres_store.py` provides the vector batch writer and cosine-search operation that the GPU embedding job and application will use. The database itself does not calculate embeddings: the Qwen embedding model runs on the PC, then writes each completed batch into PostgreSQL. The chunk ID is the durable key, so moving from this laptop to the PC does not depend on SQLite row numbers or a particular filesystem path.

`embed_postgres.py` queries only chunks that have no embedding or were embedded with a different model. It commits each completed batch and records run progress in `embedding_runs`, so an interrupted job resumes from the remaining chunks. Use `--maximum-batches 1` for a database/GPU smoke test before starting the full run.

## Corpus update comparison

Keep the last validated corpus snapshot before scraping an update, then compare it with the newly validated snapshot:

```powershell
.\.venv\Scripts\python -m la_legal_ai.corpus_change_report `
  --before snapshots\previous `
  --after data `
  --output-dir reports\corpus-changes
```

The JSON report is machine-readable and the Markdown report is intended for review. They list additions, removals, text amendments, and hierarchy or citation changes for every corpus. Run auditing and chunking on the new corpus before loading it into PostgreSQL; the PostgreSQL loader retains vectors for unchanged chunk text and clears vectors only where the text changed.

## Grounded answer contract and project preflight

`evidence_contract.py` turns retrieval results into stable evidence IDs and defines the JSON answer shape expected from the SLM. Its validator rejects unknown evidence IDs, uncited legal claims, altered evidence text, missing displayed citations, and non-official source hosts. It deliberately does not claim that these structural checks prove a citation logically supports a claim; that question belongs in the evaluation set and manual failure review.

Before moving to the project PC, run:

```powershell
.\.venv\Scripts\python -m la_legal_ai.project_preflight --deep
```

The preflight checks the corpus audit, chunk manifest and hash, SQLite BM25/reference index, full reference-graph report, and PostgreSQL migration assets. A passing status is `ready_for_pc`; the report separately lists embedding generation, evaluation-question authoring, and SLM fine-tuning as intentionally deferred work.

## Local retrieval workbench

The laptop can run a BM25-backed research interface without embeddings or an SLM:

```powershell
.\.venv\Scripts\python -m la_legal_ai.retrieval_workbench --open
```

The workbench searches the validated local corpus, optionally follows cited provisions, opens official source documents, and downloads the current results as a hash-checked evidence package. Search metadata is appended to the ignored `work\retrieval_queries.jsonl` file; full legal text is not duplicated in the log. This interface is a retrieval inspection tool, not the final legal assistant and not legal advice.
