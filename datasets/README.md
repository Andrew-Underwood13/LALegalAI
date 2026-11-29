# Behavioral training data

The QLoRA entry point accepts newline-delimited JSON in either of these forms:

1. A `messages` array containing `system`, `user`, and `assistant` chat messages.
2. A grounded record containing `question`, `evidence_package`, and `answer`.

Grounded records are validated with the same evidence contract used at inference time. A training answer with an unknown evidence ID, an uncited claim, altered evidence text, or an unofficial source URL is rejected before GPU training begins.

Expected files are configured in `configs/dgx_spark.json`:

- `datasets/training.jsonl`
- `datasets/validation.jsonl`

These files are intentionally not fabricated by the runtime setup. They should contain manually reviewed or programmatically generated and subsequently reviewed examples.

## Preparing reviewed CSV exports

Use `la_legal_ai.prepare_training_data` to preserve the source CSVs, select the corrected
second-pass answers, bind questions to exact frozen corpus chunks, and create citation-grouped
training, validation, and evaluation splits. Records that cannot be grounded are listed in
`datasets/review_required.csv` instead of being silently accepted.

The generated `dataset_manifest.json` records source and output hashes, split counts, evidence
coverage, and remaining review limitations.

After the source files have been preserved, the preparation is reproducible from the project root:

```bash
python -m la_legal_ai.prepare_training_data \
  --constitution datasets/source/constitution.csv \
  --revised-statutes datasets/source/revised_statutes.csv \
  --administrative-code datasets/source/administrative_code.csv
```
