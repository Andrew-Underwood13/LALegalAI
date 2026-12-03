"""Qwen loading and deterministic, evidence-constrained answer generation."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from .evidence_contract import grounded_system_prompt, validate_answer
from .runtime_config import config_value, project_path


def extract_json_object(text: str) -> dict[str, Any]:
    """Return the first decodable JSON object in model output or raise ValueError."""
    decoder = json.JSONDecoder()
    for offset, character in enumerate(text):
        if character != "{":
            continue
        try:
            value, _ = decoder.raw_decode(text[offset:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    raise ValueError("Model output did not contain a JSON object")


def evidence_prompt(evidence_package: dict[str, Any]) -> str:
    """Serialize a bounded evidence package into the user side of the model prompt."""
    payload = {
        "question": evidence_package["query"],
        "evidence": evidence_package["evidence"],
        "required_answer_contract": evidence_package["answer_contract"],
    }
    return (
        "Answer the question using only this evidence package. Return only one JSON object.\n\n"
        + json.dumps(payload, ensure_ascii=False)
    )


class QwenRuntime:
    """Load Qwen through Unsloth or Transformers and enforce the answer contract."""

    def __init__(self, config: dict[str, Any]) -> None:
        """Store generation configuration without allocating model memory."""
        self.config = config
        self.model: Any | None = None
        self.tokenizer: Any | None = None

    def load(self, use_adapter: bool = True) -> None:
        """Select the configured backend and load base or QLoRA-adapted weights."""
        backend = str(config_value(self.config, "generation.backend", "transformers")).lower()
        if backend == "unsloth":
            self._load_unsloth(use_adapter=use_adapter)
            return
        if backend != "transformers":
            raise ValueError(f"Unsupported generation backend: {backend}")
        self._load_transformers(use_adapter=use_adapter)

    def _load_unsloth(self, use_adapter: bool) -> None:
        """Load the DGX-optimized Unsloth runtime with configured quantization."""
        try:
            import torch
            from unsloth import FastModel
        except ImportError as error:
            raise RuntimeError(
                "The Unsloth generation backend requires the DGX Spark Unsloth image"
            ) from error

        if not torch.cuda.is_available():
            raise RuntimeError("The Unsloth generation backend requires a CUDA device")
        model_name = str(config_value(self.config, "models.generator"))
        cache_dir = project_path(self.config, "paths.model_cache")
        cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ["HF_HOME"] = str(cache_dir)
        adapter_path = project_path(self.config, "paths.adapter_dir")
        load_path = str(adapter_path) if use_adapter else model_name
        if use_adapter and not (adapter_path / "adapter_config.json").is_file():
            raise FileNotFoundError(
                f"Configured adapter is missing adapter_config.json: {adapter_path}"
            )
        quantization = str(config_value(self.config, "generation.quantization", "4bit"))
        if quantization not in {"4bit", "8bit", "none"}:
            raise ValueError(f"Unsupported Unsloth quantization: {quantization}")
        max_sequence_length = int(
            config_value(self.config, "generation.max_input_tokens", 8192)
        ) + int(config_value(self.config, "generation.max_new_tokens", 1024))
        self.model, self.tokenizer = FastModel.from_pretrained(
            model_name=load_path,
            max_seq_length=max_sequence_length,
            load_in_4bit=quantization == "4bit",
            load_in_8bit=quantization == "8bit",
            full_finetuning=False,
            trust_remote_code=bool(
                config_value(self.config, "generation.trust_remote_code", False)
            ),
        )
        FastModel.for_inference(self.model)
        self.model.eval()

    def _load_transformers(self, use_adapter: bool) -> None:
        """Load the portable Transformers runtime and optionally attach a PEFT adapter."""
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        except ImportError as error:
            raise RuntimeError("Install requirements/training.txt before loading Qwen") from error

        model_name = str(config_value(self.config, "models.generator"))
        cache_dir = project_path(self.config, "paths.model_cache")
        cache_dir.mkdir(parents=True, exist_ok=True)
        trust_remote_code = bool(config_value(self.config, "generation.trust_remote_code", False))
        dtype_name = str(config_value(self.config, "generation.compute_dtype", "bfloat16"))
        dtype = getattr(torch, dtype_name)
        quantization = str(config_value(self.config, "generation.quantization", "4bit"))
        model_kwargs: dict[str, Any] = {
            "cache_dir": str(cache_dir),
            # Accelerate cannot reliably infer DGX Spark unified memory. Keep the
            # quantized model together on its single GPU instead of offloading layers.
            "device_map": {"": 0} if quantization == "4bit" else "auto",
            "dtype": dtype,
            "low_cpu_mem_usage": True,
            "trust_remote_code": trust_remote_code,
        }
        if quantization == "4bit":
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype,
            )
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, cache_dir=str(cache_dir), trust_remote_code=trust_remote_code
        )
        self.model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
        adapter_path = project_path(self.config, "paths.adapter_dir")
        if use_adapter and (adapter_path / "adapter_config.json").is_file():
            try:
                from peft import PeftModel
            except ImportError as error:
                raise RuntimeError("PEFT is required to load the configured adapter") from error
            self.model = PeftModel.from_pretrained(self.model, str(adapter_path))
        self.model.eval()

    def generate(self, evidence_package: dict[str, Any]) -> dict[str, Any]:
        """Generate deterministic JSON and validate it against supplied evidence."""
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Qwen runtime is not loaded")
        messages = [
            {"role": "system", "content": grounded_system_prompt()},
            {"role": "user", "content": evidence_prompt(evidence_package)},
        ]
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=int(config_value(self.config, "generation.max_input_tokens", 24576)),
        )
        device = next(self.model.parameters()).device
        inputs = {key: value.to(device) for key, value in inputs.items()}
        generation = {
            "max_new_tokens": int(config_value(self.config, "generation.max_new_tokens", 1536)),
            "do_sample": bool(config_value(self.config, "generation.do_sample", False)),
            "temperature": float(config_value(self.config, "generation.temperature", 0.0)),
            "pad_token_id": self.tokenizer.eos_token_id,
        }
        if not generation["do_sample"]:
            generation.pop("temperature")
        try:
            import torch
        except ImportError as error:
            raise RuntimeError("PyTorch is required to generate an answer") from error
        with torch.inference_mode():
            output = self.model.generate(**inputs, **generation)
        new_tokens = output[0, inputs["input_ids"].shape[1] :]
        raw = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        answer = extract_json_object(raw)
        return {
            "answer": answer,
            "validation": validate_answer(answer, evidence_package),
            "raw_output": raw,
        }
