from __future__ import annotations

import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from la_legal_ai.evidence_contract import package_evidence
from la_legal_ai.model_runtime import extract_json_object
from la_legal_ai.runtime_config import config_value, load_runtime_config, with_overrides
from la_legal_ai.train_qlora import _sft_values, normalize_training_record, validate_training_file


def evidence_package() -> dict:
    text = "No person under twenty-one shall purchase alcoholic beverages."
    return package_evidence(
        "What is the minimum age?",
        [
            {
                "chunk_id": "chunk-one",
                "citation": "RS 14:93.12",
                "section_heading": "Purchase of alcoholic beverages",
                "corpus": "revised_statutes",
                "source_url": "https://legis.la.gov/legis/Law.aspx?d=1",
                "text": text,
                "text_hash": hashlib.sha256(text.encode()).hexdigest(),
                "retrieval_origin": "hybrid",
            }
        ],
    )


class RuntimeConfigTests(unittest.TestCase):
    def test_expands_environment_fallbacks_and_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "config.json"
            path.write_text(
                json.dumps({"paths": {"cache": "${TEST_CACHE:-fallback}"}, "value": 1}),
                encoding="utf-8",
            )
            with patch.dict(os.environ, {"TEST_CACHE": "/scratch/models"}):
                config = load_runtime_config(path)
            self.assertEqual(config["paths"]["cache"], "/scratch/models")
            changed = with_overrides(config, {"training.batch_size": 2})
            self.assertEqual(config_value(changed, "training.batch_size"), 2)
            self.assertIsNone(config_value(config, "training.batch_size"))


class ModelRuntimeTests(unittest.TestCase):
    def test_smoke_max_steps_is_forwarded_to_training_arguments(self) -> None:
        values = _sft_values(
            {"training": {"max_steps": 1, "max_sequence_length": 3072}},
            Path("checkpoints/smoke"),
            has_validation=True,
        )
        self.assertEqual(values["max_steps"], 1)
        self.assertEqual(values["max_length"], 3072)

    def test_extracts_json_from_wrapped_model_output(self) -> None:
        value = extract_json_object("Result follows:\n{\"answer\": \"grounded\"}\nDone")
        self.assertEqual(value["answer"], "grounded")

    def test_dgx_config_uses_memory_safe_unsloth_generation(self) -> None:
        config = load_runtime_config()
        self.assertEqual(config_value(config, "generation.backend"), "unsloth")
        self.assertLessEqual(config_value(config, "generation.max_input_tokens"), 8192)
        self.assertEqual(config_value(config, "evaluation.dataset"), "datasets/evaluation.jsonl")

    def test_normalizes_and_validates_grounded_training_record(self) -> None:
        package = evidence_package()
        evidence_id = package["evidence"][0]["evidence_id"]
        answer = {
            "answer": f"The provision uses twenty-one. [{evidence_id}]",
            "abstain": False,
            "claims": [{"claim": "The provision uses twenty-one.", "evidence_ids": [evidence_id]}],
            "limitations": [],
        }
        messages = normalize_training_record(
            {"question": package["query"], "evidence_package": package, "answer": answer}
        )
        self.assertEqual([message["role"] for message in messages], ["system", "user", "assistant"])

    def test_training_file_rejects_unknown_evidence(self) -> None:
        package = evidence_package()
        invalid = {
            "question": package["query"],
            "evidence_package": package,
            "answer": {
                "answer": "Unsupported [E-missing]",
                "abstain": False,
                "claims": [{"claim": "Unsupported", "evidence_ids": ["E-missing"]}],
            },
        }
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "training.jsonl"
            path.write_text(json.dumps(invalid) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "evidence contract"):
                validate_training_file(path)


if __name__ == "__main__":
    unittest.main()
