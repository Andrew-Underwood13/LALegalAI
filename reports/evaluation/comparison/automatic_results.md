# Automatic Evaluation Results

## Experimental Conditions

The same 40 held-out questions and RAG pipeline were evaluated with the same
`Qwen/Qwen3-30B-A3B-Instruct-2507` base model. The tuned condition additionally loaded the
three-epoch behavioral QLoRA adapter. Generation was deterministic. One base response failed
to produce a JSON object and is retained as an attempted-question failure.

## Results

| Metric | Base + RAG | Fine-tuned + RAG | Difference |
|---|---:|---:|---:|
| Completion | 97.5% | 100.0% | +2.5 pp |
| Citation-contract validity | 18/40 (45.0%) | 37/40 (92.5%) | +47.5 pp |
| Abstention accuracy | 33/40 (82.5%) | 33/40 (82.5%) | +0.0 pp |

Wilson 95% confidence intervals for contract validity were 30.7% to 60.2% for the
base condition and 80.1% to 97.4% for the tuned condition. The exact paired
two-sided p-value for the 20 contract improvements versus one regression was
`2.09808e-05`. Abstention had one improvement and one
regression (`p = 1`).

## Interpretation Boundary

The automatic contract metric verifies required output structure, known evidence identifiers,
displayed citations, evidence hashes, and official source provenance. It does not establish
that cited law logically entails each generated claim. Unsupported-claim and hallucination
rates remain pending the paired manual claim-to-evidence review.

The small retrieval-recall difference is not attributed to fine-tuning: retrieval is shared by
both conditions, and the base generation failure removed one completed record from its reported
mean.

## Reproducibility

- Base output SHA-256: `b6ced6e21d42bebcc26a15feba69c7973c6e42f8f61723ab02d2fd231be2c835`
- Tuned output SHA-256: `9daa8be735bd42a48f45e34649d5c43ea08b1d91ebf8bf681b8df6521fdf2ab4`
- Paired questions: 40
