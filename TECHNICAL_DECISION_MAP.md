# Louisiana Legal AI: Technical Decision Map

## Current stopping point

The project has completed source collection, normalization, automated validation, manual corpus review, parser repair, and hierarchy-aware chunking. Retrieval indexes, embeddings, model integration, fine-tuning, evaluation, and the application are intentionally deferred.

```mermaid
flowchart TD
    A[Official Louisiana legal sources] --> B[Download with local cache]
    B --> C{Source format}
    C -->|Legislature HTML| D[Constitution and Revised Statutes parser]
    C -->|Office of State Register DOCX| E[Administrative Code parser]
    D --> F[Common JSONL record shape]
    E --> F
    F --> G{Structural validation passes?}
    G -->|No| H[Do not publish final corpus]
    H --> B
    G -->|Yes| I[Automated content audit]
    I --> J[45-record stratified manual review]
    J --> K{Parser issue or source limitation?}
    K -->|Parser issue| L[Repair parser and add regression test]
    L --> M[Reprocess or rebuild affected corpus]
    M --> G
    K -->|Official source limitation| N[Preserve and report warning]
    N --> O[Validated corpus]
    J --> O
    O --> P[Hierarchy-aware adaptive chunking]
    P --> Q{Provision size}
    Q -->|Short| R[Keep provision intact]
    Q -->|Long| S[Split at legal subsection or table-row boundary]
    Q -->|Single unit still too large| T[Sentence or token fallback]
    R --> U[Exact-span chunk validation]
    S --> U
    T --> U
    U --> V[Current stopping point]
    V --> W[Next: BM25 and vector retrieval]
```

## 1. Scope decisions

| Decision | Choice | Reason and effect |
|---|---|---|
| Initial legal corpus | Louisiana Constitution, Revised Statutes, and Administrative Code | These are the three sources named in the project scope and they cover different source formats and legal hierarchies. |
| Source authority | Use official Louisiana government sites only | Every record retains an official `source_url` so a retrieved claim can be checked against its origin. |
| Civil Code | Not added to the current corpus | It remains a possible expansion, but adding another source before validating the initial scope would increase risk and workload. |
| Generated data in Git | Exclude raw downloads, full JSONL corpora, chunks, indexes, environments, and model files | These files are large and reproducible. Code, tests, reports, configurations, and summary evidence belong in Git. |

## 2. Collection and parsing decisions

| Decision point | Choice | Why |
|---|---|---|
| Network behavior | Cache every downloaded source by a stable URL-derived key | Interrupted runs can resume without downloading tens of thousands of pages again. |
| Request pacing | Configurable delay; cached runs may use delay `0` | This makes development faster while retaining a gentler option for uncached requests. |
| Administrative Code concurrency | Configurable worker pool, tested with eight workers | DOCX files are independent and can be processed in parallel. |
| Base legal unit | One official Constitution section, Revised Statute section, or LAC section per source record when detectable | This preserves the source's natural citation boundary before any RAG-specific chunking. |
| Output format | Newline-delimited JSON (`JSONL`) | Records can be streamed, audited, regenerated, and indexed without loading the entire corpus into memory. |
| Shared schema | Common citation, hierarchy, source, text, hash, and record ID fields | Constitution, statute, and administrative records can enter one retrieval pipeline while retaining source-specific hierarchy. |
| Record identity | Stable `record_id` plus content-sensitive `text_hash` | Later update runs can distinguish an unchanged legal unit from changed text. |
| Publication behavior | Atomic output only after validation passes | A failed or interrupted scrape cannot masquerade as a complete final corpus. |

## 3. Completeness and duplicate decisions

The scraper does not define completeness as "a file was produced." It compares discovered sources with represented sources and applies corpus-level expectations.

| Corpus | Coverage rule | Current validated result |
|---|---|---:|
| Constitution | All discovered official law pages represented; at least 14 top-level articles | 337 records, 337 sections, 14 top-level links |
| Revised Statutes | All discovered official law pages represented; at least 45 top-level titles | 46,416 records, 46,356 sections, 60 front-matter records, 56 title links |
| Administrative Code | Every linked official DOCX represented; at least 100 compilations | 27,099 records, 26,674 sections, 425 front-matter records, 154 DOCX sources |

Duplicate policy:

- Identical duplicates are removed.
- Conflicting Constitution or Revised Statute records with the same legal identity fail validation.
- Conflicting LAC text under the same printed citation is preserved as an ambiguous official citation because the source itself can publish the same citation in multiple contexts.
- The current LAC build removed 369 identical duplicates and preserved 35 records across 16 ambiguous citations.

## 4. Administrative Code structure decisions

The LAC source is published as Word documents rather than one web page per section. The parser therefore reads WordprocessingML directly.

- Word table-of-contents styles are excluded so index entries do not become legal provisions.
- Internal title changes are honored in combined compilations.
- Title, part, chapter, subchapter, and section metadata are stored separately.
- Word tables are serialized with explicit table, row, column, merged-cell, and header markers.
- Table cells cannot update legal hierarchy. This prevents a cell such as `Part 1` from replacing the actual document part.
- Literal Word errors such as `Error! Bookmark not defined.` are removed as source-format artifacts.
- Structured table markers must balance; the final corpus contains 2,478 starts and 2,478 ends.

## 5. Content-quality decisions

Automated structure checks are necessary but cannot prove that visible legal text matches the source. The project therefore uses two layers:

1. `audit_corpus.py` checks JSON validity, official domains, hashes, duplicate IDs, metadata shape, extraction markers, table balance, and suspicious content.
2. A 45-record hierarchy-stratified sample is compared manually with official pages for citation, heading, text, and hierarchy.

The initial manual review found 19 records requiring attention. The completed review was preserved before repairs, and every reported parser issue received a code fix and regression test.

| Observed problem | Repair decision | Guard against recurrence |
|---|---|---|
| Legislature banner and session text included in provisions | Remove only exact page boilerplate, not legal sentences that mention a session | Cleaning regression test plus corpus audit |
| Revised Statute `section` repeated the title before the colon | Store only the post-colon section identifier | Schema audit treats a colon in RS section metadata as an error |
| RS heading became the last digit of its section number | Parse complete section markers and the following heading line | Heading tests include ordinary, bare-marker, and redesignated provisions |
| Letter-suffix and spaced citations were treated as front matter | Accept suffixes and normalize spaces after the title colon | Citation-shape tests and audit errors for unnormalized spacing |
| LAC tables lost row/column relationships | Serialize each table structurally | DOCX table regression test and marker-balance audit |
| LAC table text changed hierarchy | Ignore hierarchy-like text while inside table cells | Regression fixture containing a false `Part 1` cell |
| Run-together LAC headings or reserved sections parsed incorrectly | Recognize source formatting without absorbing legal text into identifiers | Dedicated chapter and reserved-section tests |

Final content audit result:

- 73,852 records audited.
- 0 errors.
- 8 warnings.
- All eight warnings are official Revised Statute pages that contain a citation but no provision text: RS 13:2589.1; RS 40:1042, 1043, 1044, 1045, and 1049; and RS 46:2598 and 2599.
- These records are preserved for source accounting but should not be retrieved as legal authority.

## 6. Reprocessing decisions

Revisiting 46,000 cached Legislature pages is unnecessary when a deterministic parsing rule changes. `reprocess_legislative_corpus.py` reapplies cleaning and metadata rules to the existing Constitution and Revised Statutes JSONL, requires unchanged record and source coverage, reruns validation, and publishes atomically.

Administrative Code hierarchy and table changes still rebuild from cached DOCX files because those fixes operate on document structure that is not present in the old flattened JSONL.

## 7. Chunking decisions

The corpus varies from one-line repeal notices to a 1.96-million-character reimbursement table. A single fixed character size would either fragment short laws or create enormous retrieval units.

| Decision | Current choice | Reason |
|---|---|---|
| Size policy | Adaptive, not fixed-size-only | Short provisions stay intact; long provisions are divided only when necessary. |
| Target size | 500 estimated tokens | Provides a useful amount of legal context without forcing short provisions to merge. |
| Maximum size | 750 estimated tokens | Places a hard ceiling on current output while allowing large legal subsections some room. |
| Overlap | Up to 75 estimated tokens | Preserves context across adjacent chunks without exceeding the configured maximum. |
| Preferred split | Legal subsection or structured table-row boundary | Retrieval results remain interpretable as legal units. |
| Fallback split | Sentence boundary, then token boundary | Used only when one unsplittable legal unit itself exceeds the maximum. |
| Metadata context | Store a compact corpus, citation, and hierarchy prefix separately from legal text | Embedding and BM25 code can add context without duplicating the full text in JSONL. |
| Non-substantive records | Preserve chunks but set `retrieval_eligible: false` | Coverage remains auditable while front matter and citation-only pages stay out of search results. |
| Coverage proof | Store exact source character spans and validate contiguous primary spans | Every source character is represented exactly once before intentional overlap is added. |

Current chunking result:

- 102,403 chunks from 73,852 source records.
- 101,908 retrieval-eligible chunks and 495 excluded chunks.
- Estimated token distribution: minimum 1, median 318, 90th percentile 635, 99th percentile 750, maximum 750.
- 27,877 continuation chunks begin at an explicit legal or table boundary.
- 674 continuation chunks require sentence/token fallback.
- 28,497 chunks contain overlap, and none exceeds the 75-token overlap setting.

The token count is deliberately model-independent at this stage. The selected embedding model's real tokenizer must be checked before embeddings are generated. Chunking is deterministic and can be rerun with different limits without scraping again.

## 8. Verification state

- All three scraper validation reports pass.
- The final corpus audit has zero errors and eight documented source warnings.
- All 37 automated scraper, audit, and chunking tests pass.
- Chunk generation fails on coverage gaps, text/span mismatches, duplicate chunk IDs, or chunks above the configured maximum.
- Generated corpora and chunks are ignored by Git; compact audit and chunk manifests are retained for reproducibility evidence.

## 9. Decisions deliberately left for the next phase

```mermaid
flowchart LR
    A[Validated chunks] --> B{Choose embedding model}
    B --> C[Verify actual tokenizer limits]
    C --> D{Current chunk settings fit?}
    D -->|No| E[Rerun chunker with adjusted limits]
    D -->|Yes| F[Build vector index]
    E --> F
    A --> G[Build BM25 index]
    F --> H[Hybrid retrieval]
    G --> H
    H --> I[Reranking and cross-reference expansion]
    I --> J[Retrieval evaluation set]
    J --> K[Base SLM plus RAG]
    K --> L[Behavioral QLoRA fine-tuning]
    L --> M[Four-configuration hallucination evaluation]
    M --> N[Pilot application]
```

Still undecided or unimplemented:

- Embedding model and its tokenizer-specific chunk limit.
- Vector database or local vector-index library.
- BM25 implementation and hybrid score-combination method.
- Reranker model and top-k settings.
- Cross-reference graph construction.
- Retrieval and answer evaluation datasets.
- Base SLM size, final QLoRA configuration, and training hardware.
- Citation validator, answer abstention policy, and user interface.
- Automated post-session source updates and change reports.

## 10. Main implementation evidence

- `outputs/la-legal-scraper/scrape_louisiana_law.py`: collection, parsing, normalization, and structural validation.
- `outputs/la-legal-scraper/audit_corpus.py`: automated content audit and manual-review interface.
- `outputs/la-legal-scraper/reprocess_legislative_corpus.py`: safe offline legislative reprocessing.
- `outputs/la-legal-scraper/chunk_corpus.py`: adaptive hierarchy-aware chunking and exact-span validation.
- `outputs/la-legal-scraper/test_scrape_louisiana_law.py`: scraper and parser regression tests.
- `outputs/la-legal-scraper/test_audit_corpus.py`: audit regression tests.
- `outputs/la-legal-scraper/test_chunk_corpus.py`: chunking regression tests.
- `outputs/la-legal-scraper/reports/`: compact validation evidence and preserved manual-review results.
