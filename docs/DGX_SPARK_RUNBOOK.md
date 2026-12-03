# DGX Spark Runbook

This is the no-code-edit path from the validated laptop corpus to embedding, QLoRA training, and grounded inference on an NVIDIA DGX Spark.

DGX Spark uses an ARM64 Ubuntu-based DGX OS and 128 GB of unified system memory. The project supports either a campus-provided CUDA-enabled PyTorch environment or an NVIDIA NGC PyTorch container. Operational choices live in `configs/dgx_spark.json`; change that file locally rather than editing Python over SSH.

## 1. Prepare and transfer

Git excludes the generated corpus and indexes. Create the minimum transfer directory in PowerShell:

```powershell
.\scripts\prepare_remote_bundle.ps1
```

It contains the validated chunks, SQLite BM25 index, and SHA-256 manifest. Transfer it from local WSL:

```bash
git clone https://github.com/Andrew-Underwood13/LALegalAI.git
rsync -av --progress /path/to/remote-transfer/ USER@SPARK_HOST:~/LALegalAI/
ssh USER@SPARK_HOST
cd ~/LALegalAI
```

## 2. Select storage and install

```bash
export HF_HOME="${SCRATCH:-$HOME}/huggingface"
export LA_LEGAL_CONFIG="$HOME/LALegalAI/configs/dgx_spark.json"
chmod +x scripts/*.sh
./scripts/bootstrap_dgx_spark.sh
source .venv-dgx/bin/activate
```

Reserve at least 120 GB free; 200 GB is preferred with checkpoints. The bootstrap retains the CUDA-enabled PyTorch supplied by NVIDIA or the campus.

If Docker is permitted:

```bash
./scripts/run_dgx_container.sh
./scripts/bootstrap_dgx_spark.sh
```

Set `NGC_PYTORCH_IMAGE` to the campus-approved current image tag without editing the script.

## 3. Verify and download

```bash
python -m la_legal_ai.remote_preflight --stage setup --deep
python -m la_legal_ai.download_models --only all
```

The preflight checks ARM64, unified memory, storage, NVIDIA visibility, CUDA PyTorch, and corpus hashes. Model downloads resume through the Hugging Face cache.

## 4. Build embeddings

```bash
./scripts/build_embeddings.sh
```

This embeds all 116,064 eligible chunks and atomically verifies the FAISS index against the SQLite chunk hash.

PostgreSQL is optional. On an approved persistent PostgreSQL/pgvector host:

```bash
export LA_LEGAL_DATABASE_URL='postgresql://USER:PASSWORD@HOST:5432/la_legal_ai'
python -m la_legal_ai.manage_postgres migrate
python -m la_legal_ai.manage_postgres load
python -m la_legal_ai.embed_postgres --device cuda --batch-size 16
```

Do not start a persistent database on an ephemeral or shared login node.

## 5. Train the adapter

After the reviewed files described in `datasets/README.md` exist:

```bash
python -m la_legal_ai.train_qlora --validate-only
python -m la_legal_ai.train_qlora --config configs/dgx_spark.json --smoke-test
./scripts/train_qlora.sh
```

The Spark profile uses Unsloth's MoE-aware QLoRA loader. The smoke test writes to separate
checkpoint and adapter directories and must complete before the full run. This avoids repeating
an expensive full launch when the container or model-loading path is incompatible.

Training resumes from the latest checkpoint and publishes the final adapter under `adapters/`.

## 6. Run grounded inference

Evidence-only smoke test:

```bash
python -m la_legal_ai.assistant_cli --evidence-only \
  'What Louisiana laws regulate alcohol purchases by persons under twenty-one?'
```

Full response:

```bash
python -m la_legal_ai.assistant_cli \
  'What Louisiana laws regulate alcohol purchases by persons under twenty-one?'
```

The Spark profile loads the 30B MoE model through Unsloth. When the adapter is enabled,
Unsloth reads `adapters/qwen3-30b-a3b-legal/adapter_config.json` and loads the matching base
model plus the trained LoRA weights. `--base-model` loads the same base model without the
adapter. Do not run both variants in parallel on the same Spark.

## 7. Evaluate the held-out set

First run one tuned question end to end. The output is checkpointed after every question:

```bash
mkdir -p reports/evaluation
python -m la_legal_ai.evaluate_model \
  --config configs/dgx_spark.json \
  --output reports/evaluation/tuned_smoke.jsonl \
  --limit 1
```

If that succeeds, run the full tuned and base evaluations as separate processes so only one
30B model is loaded at a time:

```bash
python -m la_legal_ai.evaluate_model \
  --config configs/dgx_spark.json \
  --output reports/evaluation/tuned_rag.jsonl \
  --resume

python -m la_legal_ai.evaluate_model \
  --config configs/dgx_spark.json \
  --output reports/evaluation/base_rag.jsonl \
  --base-model \
  --resume
```

Run long evaluations inside `tmux`. Each JSONL row is flushed immediately, so reconnect and
repeat the same command with `--resume` after an SSH interruption. A matching
`.summary.json` reports completion, answer-contract validity, abstention accuracy, and mean
retrieval citation recall. These automated measures do not establish substantive legal
correctness; manually review the claims and their cited passages before reporting a
hallucination rate.

Build the paired automatic report and manual-review interface after both runs:

```bash
PYTHONPATH=src python3 -m la_legal_ai.evaluation_report \
  --base reports/evaluation/base_rag.jsonl \
  --tuned reports/evaluation/tuned_rag.jsonl \
  --output-dir reports/evaluation/comparison
```

After the final comparison, hash the research artifacts on the Spark:

```bash
PYTHONPATH=src python3 -m la_legal_ai.release_manifest --include-large
```

Run the API and create the SSH tunnel:

```bash
bash scripts/start_demo.sh
ssh -L 8765:127.0.0.1:8765 USER@SPARK_HOST
```

The API exposes `GET /api/health`, `POST /api/retrieve`, and `POST /api/answer`.

## Operational rules

- Do not commit model weights, corpus JSONL, vector indexes, credentials, adapters, or checkpoints.
- Keep models and checkpoints on the Spark's native Linux filesystem.
- Prefer FAISS for the first run because it requires no persistent service.
- Use PostgreSQL only on a host that remains available after SSH disconnects.
- Retain transfer manifests, vector manifests, adapter configuration, training logs, and
  evaluation JSONL/summary files.
