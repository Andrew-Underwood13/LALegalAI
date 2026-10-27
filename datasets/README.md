# Behavioral training data

The QLoRA entry point accepts newline-delimited JSON in either of these forms:

1. A `messages` array containing `system`, `user`, and `assistant` chat messages.
2. A grounded record containing `question`, `evidence_package`, and `answer`.

Grounded records are validated with the same evidence contract used at inference time. A training answer with an unknown evidence ID, an uncited claim, altered evidence text, or an unofficial source URL is rejected before GPU training begins.

Expected files are configured in `configs/dgx_spark.json`:

- `datasets/training.jsonl`
- `datasets/validation.jsonl`

These files are intentionally not fabricated by the runtime setup. They should contain manually reviewed or programmatically generated and subsequently reviewed examples.
