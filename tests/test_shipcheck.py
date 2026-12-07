from __future__ import annotations

import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from llm_shipcheck.audit import audit_artifact, diff_artifacts
from llm_shipcheck.manifest import build_manifest
from llm_shipcheck.report import render_sarif


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def write_safetensors(path: Path, tensor_name: str = "model.weight") -> None:
    header = {
        tensor_name: {
            "dtype": "F32",
            "shape": [1],
            "data_offsets": [0, 4],
        }
    }
    raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    padding = (-len(raw)) % 8
    raw += b" " * padding
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\x00\x00\x00\x00")


def write_good_model(root: Path, eos_token_id: int = 2) -> None:
    root.mkdir(parents=True, exist_ok=True)
    write_json(
        root / "config.json",
        {
            "_name_or_path": "example/instruct-model",
            "model_type": "llama",
            "architectures": ["LlamaForCausalLM"],
            "torch_dtype": "bfloat16",
            "max_position_embeddings": 4096,
            "bos_token_id": 1,
            "eos_token_id": eos_token_id,
            "pad_token_id": 0,
        },
    )
    write_json(
        root / "generation_config.json",
        {
            "bos_token_id": 1,
            "eos_token_id": eos_token_id,
            "pad_token_id": 0,
            "do_sample": False,
        },
    )
    write_json(
        root / "tokenizer_config.json",
        {
            "tokenizer_class": "LlamaTokenizerFast",
            "model_max_length": 4096,
            "bos_token": "<s>",
            "eos_token": "<|eot_id|>",
            "pad_token": "<pad>",
            "chat_template": "{% for message in messages %}{{ message['role'] }}: {{ message['content'] }}<|eot_id|>{% endfor %}",
        },
    )
    write_safetensors(root / "model.safetensors")


class AuditTests(unittest.TestCase):
    def test_good_model_has_no_issues(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_good_model(root)
            result = audit_artifact(root)
            self.assertEqual(result.artifact_kind, "model")
            self.assertEqual(result.error_count, 0)
            self.assertEqual(result.warning_count, 0)
            self.assertEqual(result.info_count, 0)

    def test_broken_shard_token_and_rope_are_reported(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_json(
                root / "config.json",
                {
                    "model_type": "llama",
                    "max_position_embeddings": 2048,
                    "eos_token_id": 2,
                    "rope_scaling": {"rope_type": "linear", "factor": -1},
                },
            )
            write_json(root / "generation_config.json", {"eos_token_id": 3})
            write_json(root / "tokenizer_config.json", {"model_max_length": 4096})
            write_json(
                root / "model.safetensors.index.json",
                {
                    "metadata": {"total_size": 1024},
                    "weight_map": {"model.weight": "model-00001-of-00001.safetensors"},
                },
            )
            result = audit_artifact(root, target="vllm")
            rule_ids = {issue.rule_id for issue in result.issues}
            self.assertTrue({"WGT001", "IDX002", "TOK001", "CTX002", "TPL001"}.issubset(rule_ids))

    def test_adapter_contract_and_runtime_risks(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_json(
                root / "adapter_config.json",
                {
                    "peft_type": "LORA",
                    "r": 0,
                    "lora_alpha": 16,
                    "target_modules": [],
                    "use_rslora": True,
                    "modules_to_save": ["lm_head"],
                },
            )
            write_safetensors(root / "adapter_model.safetensors", "base_model.layer.lora_A.weight")
            result = audit_artifact(root, target="sglang")
            rule_ids = {issue.rule_id for issue in result.issues}
            self.assertTrue({"ADP001", "ADP002", "ADP003", "ADP004", "ADP005"}.issubset(rule_ids))

    def test_corrupt_safetensors_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_json(root / "config.json", {"model_type": "llama"})
            write_json(root / "tokenizer_config.json", {})
            (root / "model.safetensors").write_bytes(b"broken")
            result = audit_artifact(root)
            self.assertIn("WGT002", {issue.rule_id for issue in result.issues})

    def test_gguf_magic_is_checked(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            gguf = Path(directory) / "model.gguf"
            gguf.write_bytes(b"NOPE" + struct.pack("<I", 3))
            result = audit_artifact(gguf, target="llama.cpp")
            self.assertIn("GGUF001", {issue.rule_id for issue in result.issues})
            self.assertNotIn("TPL001", {issue.rule_id for issue in result.issues})


class DiffAndReportTests(unittest.TestCase):
    def test_diff_detects_eos_and_weight_change(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            before = Path(directory) / "before"
            after = Path(directory) / "after"
            write_good_model(before, eos_token_id=2)
            write_good_model(after, eos_token_id=3)
            with (after / "model.safetensors").open("ab") as handle:
                handle.write(b"more")
            result = diff_artifacts(before, after)
            rule_ids = {issue.rule_id for issue in result.issues}
            self.assertIn("DIF001", rule_ids)
            self.assertIn("DIF002", rule_ids)
            self.assertGreater(result.error_count, 0)

    def test_sarif_contains_rule_and_location(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_json(root / "config.json", {"model_type": "llama"})
            write_json(root / "tokenizer_config.json", {})
            result = audit_artifact(root)
            payload = json.loads(render_sarif(result))
            sarif_results = payload["runs"][0]["results"]
            self.assertTrue(any(item["ruleId"] == "WGT001" for item in sarif_results))
            self.assertIn("artifactLocation", sarif_results[0]["locations"][0]["physicalLocation"])

    def test_manifest_is_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_good_model(root)
            first = build_manifest(root)
            second = build_manifest(root)
            self.assertEqual(first.structure_digest, second.structure_digest)
            modes = {record.path: record.digest_mode for record in first.files}
            self.assertEqual(modes["model.safetensors"], "safetensors-header")

    def test_manifest_rejects_missing_path(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "missing"
            with self.assertRaises(FileNotFoundError):
                build_manifest(missing)

    def test_manifest_samples_large_non_weight_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_good_model(root)
            with (root / "training.log").open("wb") as handle:
                handle.truncate(16 * 1024 * 1024 + 1)
            manifest = build_manifest(root)
            modes = {record.path: record.digest_mode for record in manifest.files}
            self.assertEqual(modes["training.log"], "prefix-64k")

    def test_cli_json_exit_code_and_payload(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_good_model(root)
            completed = subprocess.run(
                [sys.executable, "-m", "llm_shipcheck", "audit", str(root), "--format", "json"],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            payload = json.loads(completed.stdout)
            self.assertEqual(payload["summary"]["errors"], 0)
            self.assertEqual(payload["artifact_kind"], "model")


if __name__ == "__main__":
    unittest.main()
