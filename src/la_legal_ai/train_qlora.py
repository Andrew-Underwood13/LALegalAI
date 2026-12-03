"""Validate datasets and train the behavioral QLoRA adapter."""

from __future__ import annotations

import argparse
import inspect
import json
import os
from pathlib import Path
from typing import Any

from .evidence_contract import grounded_system_prompt, validate_answer
from .runtime_config import config_value, load_runtime_config, project_path, with_overrides


def normalize_training_record(record: dict[str, Any]) -> list[dict[str, str]]:
    """Validate one dataset record and return its system-user-assistant messages."""
    messages = record.get("messages")
    if isinstance(messages, list) and messages:
        normalized = []
        for message in messages:
            if not isinstance(message, dict) or message.get("role") not in {"system", "user", "assistant"}:
                raise ValueError("Each training message requires a valid role")
            content = str(message.get("content") or "").strip()
            if not content:
                raise ValueError("Training messages cannot be empty")
            normalized.append({"role": str(message["role"]), "content": content})
        return normalized

    evidence = record.get("evidence_package")
    answer = record.get("answer")
    question = str(record.get("question") or "").strip()
    if not question or not isinstance(evidence, dict) or not isinstance(answer, dict):
        raise ValueError("Training records require messages or question/evidence_package/answer")
    validation = validate_answer(answer, evidence)
    if not validation["valid"]:
        raise ValueError("Training answer violates the evidence contract: " + "; ".join(validation["errors"]))
    user_payload = json.dumps(
        {
            "question": question,
            "evidence": evidence.get("evidence", []),
            "required_answer_contract": evidence.get("answer_contract", {}),
        },
        ensure_ascii=False,
    )
    return [
        {"role": "system", "content": grounded_system_prompt()},
        {"role": "user", "content": user_payload},
        {"role": "assistant", "content": json.dumps(answer, ensure_ascii=False)},
    ]


def validate_training_file(path: Path) -> int:
    """Reject malformed training JSONL before allocating model memory."""
    if not path.is_file():
        raise FileNotFoundError(path)
    count = 0
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                normalize_training_record(json.loads(line))
            except (json.JSONDecodeError, ValueError) as error:
                raise ValueError(f"Invalid training record at {path}:{line_number}: {error}") from error
            count += 1
    if count == 0:
        raise ValueError(f"Training file is empty: {path}")
    return count


def _supported_kwargs(callable_object: Any, values: dict[str, Any]) -> dict[str, Any]:
    parameters = inspect.signature(callable_object).parameters
    return {key: value for key, value in values.items() if key in parameters}


def _sft_values(config: dict[str, Any], output_dir: Path, has_validation: bool) -> dict[str, Any]:
    max_sequence_length = int(config_value(config, "training.max_sequence_length", 4096))
    values = {
        "output_dir": str(output_dir),
        "num_train_epochs": float(config_value(config, "training.epochs", 3)),
        "learning_rate": float(config_value(config, "training.learning_rate", 1e-4)),
        "per_device_train_batch_size": int(config_value(config, "training.per_device_train_batch_size", 1)),
        "per_device_eval_batch_size": int(config_value(config, "training.per_device_eval_batch_size", 1)),
        "gradient_accumulation_steps": int(config_value(config, "training.gradient_accumulation_steps", 16)),
        "gradient_checkpointing": bool(config_value(config, "training.gradient_checkpointing", True)),
        "bf16": True,
        "fp16": False,
        "logging_steps": int(config_value(config, "training.logging_steps", 5)),
        "save_steps": int(config_value(config, "training.save_steps", 50)),
        "eval_steps": int(config_value(config, "training.eval_steps", 50)),
        "save_total_limit": int(config_value(config, "training.save_total_limit", 3)),
        "seed": int(config_value(config, "training.seed", 42)),
        "dataset_text_field": "text",
        "max_length": max_sequence_length,
        "max_seq_length": max_sequence_length,
        "eval_strategy": "steps" if has_validation else "no",
        "evaluation_strategy": "steps" if has_validation else "no",
        "report_to": "none",
        "packing": False,
        "optim": str(config_value(config, "training.optim", "adamw_8bit")),
    }
    max_steps = int(config_value(config, "training.max_steps", -1))
    if max_steps > 0:
        values["max_steps"] = max_steps
    return values


def _formatted_datasets(load_dataset: Any, tokenizer: Any, train_path: Path, validation_path: Path) -> Any:
    files = {"train": str(train_path)}
    if validation_path.is_file():
        files["validation"] = str(validation_path)
    datasets = load_dataset("json", data_files=files)

    def format_record(record: dict[str, Any]) -> dict[str, str]:
        return {
            "text": tokenizer.apply_chat_template(
                normalize_training_record(record), tokenize=False, add_generation_prompt=False
            )
        }

    return datasets.map(format_record, remove_columns=datasets["train"].column_names)


def _train_transformers(config: dict[str, Any]) -> dict[str, Any]:
    """Train with the portable Transformers, PEFT, and TRL backend."""
    try:
        import torch
        from datasets import load_dataset
        from peft import LoraConfig, prepare_model_for_kbit_training
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from trl import SFTConfig, SFTTrainer
    except ImportError as error:
        raise RuntimeError("Install requirements/training.txt before running QLoRA") from error

    train_path = project_path(config, "training.train_file")
    validation_path = project_path(config, "training.validation_file")
    train_count = validate_training_file(train_path)
    validation_count = validate_training_file(validation_path) if validation_path.is_file() else 0
    model_name = str(config_value(config, "models.generator"))
    cache_dir = project_path(config, "paths.model_cache")
    output_dir = project_path(config, "training.output_dir")
    adapter_dir = project_path(config, "paths.adapter_dir")
    output_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=str(cache_dir))
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        cache_dir=str(cache_dir),
        quantization_config=quantization,
        dtype=torch.bfloat16,
        device_map={"": 0},
        low_cpu_mem_usage=True,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=bool(config_value(config, "training.gradient_checkpointing", True)),
    )
    lora = LoraConfig(
        r=int(config_value(config, "training.lora_rank", 32)),
        lora_alpha=int(config_value(config, "training.lora_alpha", 64)),
        lora_dropout=float(config_value(config, "training.lora_dropout", 0.05)),
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=list(config_value(config, "training.target_modules", [])),
    )

    datasets = _formatted_datasets(load_dataset, tokenizer, train_path, validation_path)
    has_validation = "validation" in datasets
    sft_values = _sft_values(config, output_dir, has_validation)
    training_args = SFTConfig(**_supported_kwargs(SFTConfig, sft_values))
    trainer_values = {
        "model": model,
        "args": training_args,
        "train_dataset": datasets["train"],
        "eval_dataset": datasets.get("validation"),
        "processing_class": tokenizer,
        "tokenizer": tokenizer,
        "peft_config": lora,
    }
    trainer = SFTTrainer(**_supported_kwargs(SFTTrainer, trainer_values))
    trainer.train(resume_from_checkpoint=True if list(output_dir.glob("checkpoint-*")) else None)
    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    return {
        "backend": "transformers",
        "model": model_name,
        "adapter_dir": str(adapter_dir),
        "training_records": train_count,
        "validation_records": validation_count,
    }


def _train_unsloth(config: dict[str, Any]) -> dict[str, Any]:
    """Train with the DGX Spark optimized Unsloth backend."""
    try:
        from unsloth import FastModel
        from datasets import load_dataset
        from trl import SFTConfig, SFTTrainer
    except ImportError as error:
        raise RuntimeError(
            "The Unsloth backend requires the DGX Spark Unsloth training image"
        ) from error

    train_path = project_path(config, "training.train_file")
    validation_path = project_path(config, "training.validation_file")
    train_count = validate_training_file(train_path)
    validation_count = validate_training_file(validation_path) if validation_path.is_file() else 0
    model_name = str(config_value(config, "models.generator"))
    cache_dir = project_path(config, "paths.model_cache")
    output_dir = project_path(config, "training.output_dir")
    adapter_dir = project_path(config, "paths.adapter_dir")
    output_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(cache_dir)

    max_sequence_length = int(config_value(config, "training.max_sequence_length", 3072))
    model, tokenizer = FastModel.from_pretrained(
        model_name=model_name,
        max_seq_length=max_sequence_length,
        load_in_4bit=True,
        load_in_8bit=False,
        full_finetuning=False,
    )
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    model = FastModel.get_peft_model(
        model,
        r=int(config_value(config, "training.lora_rank", 32)),
        target_modules=list(config_value(config, "training.target_modules", [])),
        lora_alpha=int(config_value(config, "training.lora_alpha", 64)),
        lora_dropout=float(config_value(config, "training.lora_dropout", 0.0)),
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=int(config_value(config, "training.seed", 42)),
        use_rslora=False,
        loftq_config=None,
    )

    datasets = _formatted_datasets(load_dataset, tokenizer, train_path, validation_path)
    has_validation = "validation" in datasets
    training_args = SFTConfig(
        **_supported_kwargs(SFTConfig, _sft_values(config, output_dir, has_validation))
    )
    trainer_values = {
        "model": model,
        "args": training_args,
        "train_dataset": datasets["train"],
        "eval_dataset": datasets.get("validation"),
        "processing_class": tokenizer,
        "tokenizer": tokenizer,
    }
    trainer = SFTTrainer(**_supported_kwargs(SFTTrainer, trainer_values))
    trainer.train(resume_from_checkpoint=True if list(output_dir.glob("checkpoint-*")) else None)
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    return {
        "backend": "unsloth",
        "model": model_name,
        "adapter_dir": str(adapter_dir),
        "training_records": train_count,
        "validation_records": validation_count,
    }


def train(config: dict[str, Any]) -> dict[str, Any]:
    """Validate datasets and dispatch training to the configured backend."""
    backend = str(config_value(config, "training.backend", "transformers")).lower()
    if backend == "unsloth":
        return _train_unsloth(config)
    if backend == "transformers":
        return _train_transformers(config)
    raise ValueError(f"Unsupported training backend: {backend}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Behaviorally fine-tune Qwen with resumable QLoRA.")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--backend", choices=("transformers", "unsloth"))
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    config = load_runtime_config(args.config)
    overrides: dict[str, Any] = {}
    if args.backend:
        overrides["training.backend"] = args.backend
    if args.smoke_test:
        overrides.update(
            {
                "training.max_steps": 1,
                "training.output_dir": "checkpoints/qwen3-30b-a3b-legal-smoke",
                "paths.adapter_dir": "adapters/qwen3-30b-a3b-legal-smoke",
            }
        )
    if overrides:
        config = with_overrides(config, overrides)
    if args.validate_only:
        result = {"training_records": validate_training_file(project_path(config, "training.train_file"))}
    else:
        result = train(config)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
