from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

from .model import ArtifactManifest, FileRecord


CONFIG_FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "adapter_config.json",
    "preprocessor_config.json",
    "processor_config.json",
)

WEIGHT_SUFFIXES = {".safetensors", ".bin", ".pt", ".pth", ".gguf"}
IGNORED_PARTS = {".git", "__pycache__", ".pytest_cache", ".mypy_cache"}
FULL_HASH_LIMIT = 16 * 1024 * 1024


def load_json(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        return None, str(error)
    if not isinstance(value, dict):
        return None, "top-level JSON value must be an object"
    return value, None


def detect_artifact_kind(root: Path) -> str:
    if root.is_file() and root.suffix.lower() == ".gguf":
        return "gguf"
    if not root.is_dir():
        return "unknown"
    if (root / "adapter_config.json").exists():
        return "adapter"
    if (root / "config.json").exists():
        return "model"
    if any(root.glob("*.gguf")):
        return "gguf-directory"
    if (root / "trainer_state.json").exists() or (root / "optimizer.pt").exists():
        return "training-checkpoint"
    return "unknown"


def iter_artifact_files(root: Path) -> Iterable[Path]:
    if root.is_file():
        yield root
        return
    for path in sorted(root.rglob("*")):
        if any(part in IGNORED_PARTS for part in path.parts):
            continue
        if path.is_file() or path.is_symlink():
            yield path


def sha256_file(path: Path, limit: int | None = None) -> str:
    digest = hashlib.sha256()
    remaining = limit
    with path.open("rb") as handle:
        while True:
            read_size = 1024 * 1024 if remaining is None else min(1024 * 1024, remaining)
            if read_size <= 0:
                break
            chunk = handle.read(read_size)
            if not chunk:
                break
            digest.update(chunk)
            if remaining is not None:
                remaining -= len(chunk)
    return digest.hexdigest()


def fingerprint_file(path: Path, deep: bool) -> tuple[str | None, str]:
    suffix = path.suffix.lower()
    size = path.stat().st_size
    if deep or (suffix not in WEIGHT_SUFFIXES and size <= FULL_HASH_LIMIT):
        return sha256_file(path), "full"
    if suffix == ".safetensors" and size >= 8:
        with path.open("rb") as handle:
            header_length = int.from_bytes(handle.read(8), "little")
            if 0 < header_length <= min(size - 8, 100 * 1024 * 1024):
                header = handle.read(header_length)
                return hashlib.sha256(header).hexdigest(), "safetensors-header"
    sample_size = min(size, 64 * 1024)
    return sha256_file(path, sample_size), "prefix-64k"


def _relative_path(root: Path, path: Path) -> str:
    if root.is_file():
        return root.name
    return path.relative_to(root).as_posix()


def _get(mapping: dict[str, Any], *keys: str) -> Any:
    current: Any = mapping
    for key in keys:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return current


def load_contract(root: Path) -> dict[str, Any]:
    configs: dict[str, dict[str, Any]] = {}
    if root.is_dir():
        for name in CONFIG_FILES:
            path = root / name
            if path.exists():
                data, error = load_json(path)
                if data is not None and error is None:
                    configs[name] = data

    config = configs.get("config.json", {})
    generation = configs.get("generation_config.json", {})
    tokenizer = configs.get("tokenizer_config.json", {})
    adapter = configs.get("adapter_config.json", {})

    return {
        "model": {
            "model_type": config.get("model_type"),
            "architectures": config.get("architectures"),
            "torch_dtype": config.get("torch_dtype"),
            "max_position_embeddings": config.get("max_position_embeddings"),
            "rope_scaling": config.get("rope_scaling"),
            "quantization_config": config.get("quantization_config"),
            "auto_map": config.get("auto_map"),
            "bos_token_id": config.get("bos_token_id"),
            "eos_token_id": config.get("eos_token_id"),
            "pad_token_id": config.get("pad_token_id"),
        },
        "generation": {
            key: generation.get(key)
            for key in (
                "bos_token_id",
                "eos_token_id",
                "pad_token_id",
                "do_sample",
                "temperature",
                "top_p",
                "top_k",
                "max_length",
                "max_new_tokens",
            )
            if key in generation
        },
        "tokenizer": {
            key: tokenizer.get(key)
            for key in (
                "tokenizer_class",
                "model_max_length",
                "bos_token",
                "eos_token",
                "pad_token",
                "chat_template",
            )
            if key in tokenizer
        },
        "adapter": {
            key: adapter.get(key)
            for key in (
                "base_model_name_or_path",
                "revision",
                "peft_type",
                "task_type",
                "r",
                "lora_alpha",
                "target_modules",
                "modules_to_save",
                "use_rslora",
                "use_dora",
            )
            if key in adapter
        },
        "processor": {
            "processor_class": _get(configs.get("processor_config.json", {}), "processor_class"),
            "image_processor_type": _get(
                configs.get("preprocessor_config.json", {}), "image_processor_type"
            ),
        },
    }


def build_manifest(root: Path, deep: bool = False) -> ArtifactManifest:
    root = root.resolve()
    if not root.exists():
        raise FileNotFoundError(f"artifact path does not exist: {root}")
    records: list[FileRecord] = []
    for path in iter_artifact_files(root):
        relative = _relative_path(root, path)
        if path.is_symlink() and not path.exists():
            records.append(FileRecord(relative, 0, None, "broken-symlink"))
            continue
        size = path.stat().st_size
        digest, mode = fingerprint_file(path, deep)
        records.append(FileRecord(relative, size, digest, mode))

    digest_input = [
        {
            "path": record.path,
            "size": record.size,
            "digest": record.digest,
            "digest_mode": record.digest_mode,
        }
        for record in records
    ]
    serialized = json.dumps(digest_input, sort_keys=True, separators=(",", ":")).encode("utf-8")
    structure_digest = hashlib.sha256(serialized).hexdigest()
    return ArtifactManifest(
        root=str(root),
        artifact_kind=detect_artifact_kind(root),
        structure_digest=structure_digest,
        files=records,
        contract=load_contract(root),
    )
