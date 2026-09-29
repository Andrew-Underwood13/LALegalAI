# Louisiana Legal Corpus Scraper

This scraper collects text for a Louisiana legal RAG corpus from official public sources:

- Louisiana Constitution: `https://legis.la.gov/legis/Laws_Toc.aspx?folder=72`
- Louisiana Revised Statutes: `https://legis.la.gov/legis/Laws_Toc.aspx?folder=75&level=Parent`
- Louisiana Administrative Code: `https://www.doa.la.gov/doa/osr/louisiana-administrative-code/`

The output is newline-delimited JSON (`.jsonl`) with metadata attached to every record, including source URL, corpus name, crawl timestamp, document title, and citation-like labels when detected. Constitution, Revised Statutes, and Administrative Code records all use the same general shape with `record_id`, `text_hash`, `unit_type`, `title_number`, `article`, `part`, `chapter`, `subchapter`, `section`, `section_heading`, `citation`, `source_url`, and `text`.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
```

## Quick smoke test

```powershell
.\.venv\Scripts\python scrape_louisiana_law.py --corpus constitution --max-pages 5 --out data\sample_constitution.jsonl
```

## Full scrape

```powershell
.\.venv\Scripts\python scrape_louisiana_law.py --corpus all --out-dir data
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
- Administrative Code titles are currently published as Word `.docx` files. The scraper downloads every linked title file from the index page, extracts the document XML directly, drops the front table of contents, and writes one JSONL record per detected section with hierarchy metadata.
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
.\.venv\Scripts\python scrape_louisiana_law.py --corpus constitution --out-dir data --delay 0
.\.venv\Scripts\python scrape_louisiana_law.py --corpus revised_statutes --out-dir data --delay 0
.\.venv\Scripts\python scrape_louisiana_law.py --corpus administrative_code --out-dir data --delay 0 --workers 8
```

If a source starts timing out or returning errors, rerun with `--delay 0.25` or fewer workers. Cached files are reused, so a rerun is usually much faster.
