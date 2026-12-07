from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from .manifest import CONFIG_FILES, WEIGHT_SUFFIXES, build_manifest, detect_artifact_kind, load_json
from .model import AuditResult, DiffResult, Issue, Severity


TARGETS = ("generic", "transformers", "vllm", "sglang", "llama.cpp")

TRAINING_STATE_FILES = {
    "optimizer.pt",
    "optimizer.bin",
    "scheduler.pt",
    "scaler.pt",
    "trainer_state.json",
    "rng_state.pth",
    "training_args.bin",
}

TEMP_SUFFIXES = {".tmp", ".partial", ".incomplete", ".lock"}


def _issue(
    rule_id: str,
    severity: Severity,
    message: str,
    path: str = ".",
    suggestion: str | None = None,
    evidence: dict[str, Any] | None = None,
) -> Issue:
    return Issue(rule_id, severity, message, path, suggestion, evidence)


def _normalize_token_id(value: Any) -> tuple[int, ...] | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return (value,)
    if isinstance(value, list) and all(isinstance(item, int) and not isinstance(item, bool) for item in value):
        return tuple(sorted(set(value)))
    return None


def _token_text(value: Any) -> set[str]:
    if isinstance(value, str):
        return {value}
    if isinstance(value, dict) and isinstance(value.get("content"), str):
        return {value["content"]}
    if isinstance(value, list):
        result: set[str] = set()
        for item in value:
            result.update(_token_text(item))
        return result
    return set()


def _template_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, (dict, list)):
        return json.dumps(value, sort_keys=True, ensure_ascii=False)
    return ""


def _read_configs(root: Path, issues: list[Issue]) -> dict[str, dict[str, Any]]:
    configs: dict[str, dict[str, Any]] = {}
    if not root.is_dir():
        return configs
    for name in CONFIG_FILES:
        path = root / name
        if not path.exists():
            continue
        data, error = load_json(path)
        if error is not None:
            issues.append(
                _issue(
                    "JSON001",
                    Severity.ERROR,
                    f"{name} is not a valid JSON object: {error}",
                    name,
                    "Rewrite the file as a UTF-8 JSON object and rerun the audit.",
                )
            )
            continue
        if data is not None:
            configs[name] = data
    return configs


def _artifact_files(root: Path) -> list[Path]:
    if root.is_file():
        return [root]
    return sorted(
        path
        for path in root.rglob("*")
        if (path.is_file() or path.is_symlink()) and ".git" not in path.parts
    )


def _relative(root: Path, path: Path) -> str:
    return path.name if root.is_file() else path.relative_to(root).as_posix()


def _check_filesystem(root: Path, files: list[Path], issues: list[Issue]) -> None:
    for path in files:
        relative = _relative(root, path)
        if path.is_symlink() and not path.exists():
            issues.append(
                _issue(
                    "FS001",
                    Severity.ERROR,
                    "Artifact contains a broken symbolic link.",
                    relative,
                    "Replace the link with the referenced file or recreate the link with a valid target.",
                )
            )
            continue
        lower_name = path.name.lower()
        if path.suffix.lower() in TEMP_SUFFIXES or lower_name.endswith(".tmp"):
            issues.append(
                _issue(
                    "FS002",
                    Severity.WARNING,
                    "Temporary or incomplete-looking file is present in the artifact.",
                    relative,
                    "Finish the export and remove temporary files before publishing the artifact.",
                )
            )


def _read_safetensors_header(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    try:
        size = path.stat().st_size
        if size < 8:
            return None, "file is shorter than the 8-byte header length"
        with path.open("rb") as handle:
            header_length = int.from_bytes(handle.read(8), "little")
            if header_length <= 0:
                return None, "header length is zero"
            if header_length > 100 * 1024 * 1024:
                return None, f"header length {header_length} exceeds the 100 MiB safety limit"
            if 8 + header_length > size:
                return None, "declared header extends past the end of the file"
            raw_header = handle.read(header_length)
        header = json.loads(raw_header.decode("utf-8"))
        if not isinstance(header, dict):
            return None, "header JSON is not an object"
        data_size = size - 8 - header_length
        ranges: list[tuple[int, int, str]] = []
        for tensor_name, metadata in header.items():
            if tensor_name == "__metadata__":
                continue
            if not isinstance(metadata, dict):
                return None, f"tensor {tensor_name!r} metadata is not an object"
            offsets = metadata.get("data_offsets")
            if (
                not isinstance(offsets, list)
                or len(offsets) != 2
                or not all(isinstance(value, int) for value in offsets)
            ):
                return None, f"tensor {tensor_name!r} has invalid data_offsets"
            start, end = offsets
            if start < 0 or end < start or end > data_size:
                return None, f"tensor {tensor_name!r} points outside the tensor data region"
            ranges.append((start, end, tensor_name))
        ranges.sort()
        for previous, current in zip(ranges, ranges[1:]):
            if previous[1] > current[0]:
                return None, f"tensor data ranges overlap for {previous[2]!r} and {current[2]!r}"
        return header, None
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        return None, str(error)


def _check_safetensors(root: Path, files: list[Path], issues: list[Issue]) -> None:
    for path in files:
        if path.suffix.lower() != ".safetensors" or not path.exists():
            continue
        relative = _relative(root, path)
        header, error = _read_safetensors_header(path)
        if error is not None:
            issues.append(
                _issue(
                    "WGT002",
                    Severity.ERROR,
                    f"Safetensors structure is invalid: {error}",
                    relative,
                    "Re-export the weights and verify the copy completed before deployment.",
                )
            )
            continue
        tensor_names = [name for name in (header or {}) if name != "__metadata__"]
        if not tensor_names:
            issues.append(
                _issue(
                    "WGT003",
                    Severity.ERROR,
                    "Safetensors file contains no tensors.",
                    relative,
                    "Export the actual model or adapter weights instead of an empty container.",
                )
            )


def _check_weight_index(root: Path, files: list[Path], issues: list[Issue]) -> None:
    if not root.is_dir():
        return
    index_files = [
        path
        for path in files
        if path.name.endswith(".index.json") and ("safetensors" in path.name or "pytorch_model" in path.name)
    ]
    for index_path in index_files:
        relative_index = _relative(root, index_path)
        data, error = load_json(index_path)
        if error is not None or data is None:
            issues.append(
                _issue(
                    "IDX001",
                    Severity.ERROR,
                    f"Weight index is invalid: {error}",
                    relative_index,
                    "Regenerate the sharded export and its index together.",
                )
            )
            continue
        weight_map = data.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            issues.append(
                _issue(
                    "IDX001",
                    Severity.ERROR,
                    "Weight index has no non-empty weight_map object.",
                    relative_index,
                    "Regenerate the index from the exported shards.",
                )
            )
            continue
        referenced: set[Path] = set()
        for shard_name in weight_map.values():
            if not isinstance(shard_name, str) or not shard_name:
                issues.append(
                    _issue(
                        "IDX001",
                        Severity.ERROR,
                        "Weight index contains a non-string or empty shard name.",
                        relative_index,
                    )
                )
                continue
            shard_path = (index_path.parent / shard_name).resolve()
            if not shard_path.is_relative_to(root.resolve()):
                issues.append(
                    _issue(
                        "IDX003",
                        Severity.ERROR,
                        "Weight index references a path outside the artifact root.",
                        relative_index,
                        "Use shard paths relative to the model directory.",
                        {"shard": shard_name},
                    )
                )
                continue
            referenced.add(shard_path)
            if not shard_path.is_file():
                issues.append(
                    _issue(
                        "IDX002",
                        Severity.ERROR,
                        f"Weight index references missing shard {shard_name!r}.",
                        relative_index,
                        "Copy every referenced shard and keep the index from the same export.",
                    )
                )

        existing_referenced = [path for path in referenced if path.is_file()]
        total_size = (data.get("metadata") or {}).get("total_size") if isinstance(data.get("metadata"), dict) else None
        if isinstance(total_size, int) and existing_referenced:
            actual_size = sum(path.stat().st_size for path in existing_referenced)
            if total_size > actual_size:
                issues.append(
                    _issue(
                        "IDX004",
                        Severity.ERROR,
                        "Weight index declares more tensor bytes than the referenced shard files contain.",
                        relative_index,
                        "Regenerate or recopy the index and shards from one completed export.",
                        {"declared_total_size": total_size, "referenced_file_bytes": actual_size},
                    )
                )


def _weight_files(files: Iterable[Path]) -> list[Path]:
    return [
        path
        for path in files
        if path.suffix.lower() in WEIGHT_SUFFIXES
        and not path.name.endswith(".index.json")
        and path.exists()
    ]


def _check_required_files(
    root: Path,
    kind: str,
    files: list[Path],
    issues: list[Issue],
) -> None:
    weights = _weight_files(files)
    if kind in {"model", "adapter"} and not weights:
        expected = "adapter_model.safetensors" if kind == "adapter" else "model.safetensors or sharded weights"
        issues.append(
            _issue(
                "WGT001",
                Severity.ERROR,
                f"{kind.capitalize()} artifact contains no weight file.",
                ".",
                f"Include {expected} from the completed export.",
            )
        )
    if kind == "model" and not (root / "tokenizer_config.json").exists():
        issues.append(
            _issue(
                "TOK000",
                Severity.WARNING,
                "Model artifact has no tokenizer_config.json.",
                "tokenizer_config.json",
                "Publish the tokenizer files used during training with the model weights.",
            )
        )
    if kind == "unknown":
        issues.append(
            _issue(
                "ART002",
                Severity.ERROR,
                "Directory is not recognizable as a model, adapter, GGUF export, or training checkpoint.",
                ".",
                "Point Shipcheck at the artifact root containing config.json, adapter_config.json, or a GGUF file.",
            )
        )


def _check_token_ids(configs: dict[str, dict[str, Any]], issues: list[Issue]) -> None:
    model = configs.get("config.json", {})
    generation = configs.get("generation_config.json", {})
    for key, severity, rule_id in (
        ("eos_token_id", Severity.ERROR, "TOK001"),
        ("bos_token_id", Severity.WARNING, "TOK002"),
        ("pad_token_id", Severity.WARNING, "TOK003"),
    ):
        model_value = _normalize_token_id(model.get(key))
        generation_value = _normalize_token_id(generation.get(key))
        if model_value is not None and generation_value is not None and model_value != generation_value:
            issues.append(
                _issue(
                    rule_id,
                    severity,
                    f"{key} differs between config.json and generation_config.json.",
                    "generation_config.json",
                    "Export generation_config.json from the same tokenizer and training revision as config.json.",
                    {"config.json": model.get(key), "generation_config.json": generation.get(key)},
                )
            )


def _check_context(configs: dict[str, dict[str, Any]], issues: list[Issue]) -> None:
    config = configs.get("config.json", {})
    tokenizer = configs.get("tokenizer_config.json", {})
    model_length = config.get("max_position_embeddings")
    tokenizer_length = tokenizer.get("model_max_length")
    if (
        isinstance(model_length, int)
        and model_length > 0
        and isinstance(tokenizer_length, int)
        and 0 < tokenizer_length < 10**12
        and tokenizer_length > model_length
        and not config.get("rope_scaling")
    ):
        issues.append(
            _issue(
                "CTX001",
                Severity.WARNING,
                "Tokenizer advertises a longer context than the model configuration without RoPE scaling.",
                "tokenizer_config.json",
                "Align model_max_length with the trained context or include the verified RoPE scaling configuration.",
                {"model_max_length": tokenizer_length, "max_position_embeddings": model_length},
            )
        )

    rope = config.get("rope_scaling")
    if rope is not None:
        valid = isinstance(rope, dict)
        factor = rope.get("factor") if isinstance(rope, dict) else None
        rope_type = None
        if isinstance(rope, dict):
            rope_type = rope.get("rope_type", rope.get("type"))
        if not valid or not isinstance(factor, (int, float)) or factor <= 0 or not isinstance(rope_type, str):
            issues.append(
                _issue(
                    "CTX002",
                    Severity.ERROR,
                    "RoPE scaling configuration lacks a valid type and positive factor.",
                    "config.json",
                    "Export rope_scaling with a runtime-supported rope_type and positive factor.",
                    {"rope_scaling": rope},
                )
            )


def _check_chat_template(
    kind: str,
    configs: dict[str, dict[str, Any]],
    target: str,
    issues: list[Issue],
) -> None:
    if kind in {"gguf", "gguf-directory"}:
        return
    config = configs.get("config.json", {})
    tokenizer = configs.get("tokenizer_config.json", {})
    template = _template_text(tokenizer.get("chat_template"))
    model_hint = str(config.get("_name_or_path", "")).lower()
    likely_chat_model = any(word in model_hint for word in ("instruct", "chat", "assistant"))
    if not template:
        severity = Severity.WARNING if likely_chat_model or target in {"vllm", "sglang", "llama.cpp"} else Severity.INFO
        issues.append(
            _issue(
                "TPL001",
                severity,
                "Tokenizer has no chat template, so clients may frame the same messages differently.",
                "tokenizer_config.json",
                "Publish the exact chat_template used for training and evaluation, or document that the model is completion-only.",
            )
        )
        return

    if "messages" not in template:
        issues.append(
            _issue(
                "TPL002",
                Severity.WARNING,
                "Chat template does not reference the messages input.",
                "tokenizer_config.json",
                "Verify the template accepts the standard messages list expected by serving runtimes.",
            )
        )
    if "strftime_now" in template or "now(" in template or "current_date" in template:
        issues.append(
            _issue(
                "TPL003",
                Severity.WARNING,
                "Chat template appears to inject the current date, which makes prompts change across runs.",
                "tokenizer_config.json",
                "Pass the date explicitly or record the rendered prompt in evaluations and caches.",
            )
        )

    eos_tokens = _token_text(tokenizer.get("eos_token"))
    known_terminators = {"<|eot_id|>", "<|im_end|>", "<|end_of_turn|>", "<|end|>"}
    used_terminators = {token for token in known_terminators if token in template}
    if used_terminators and eos_tokens and used_terminators.isdisjoint(eos_tokens):
        issues.append(
            _issue(
                "TPL004",
                Severity.WARNING,
                "Chat template uses an end-of-turn token different from tokenizer eos_token.",
                "tokenizer_config.json",
                "Confirm the runtime stops on every end-of-turn token used by the template.",
                {"template_terminators": sorted(used_terminators), "eos_token": sorted(eos_tokens)},
            )
        )


def _check_generation(configs: dict[str, dict[str, Any]], issues: list[Issue]) -> None:
    generation = configs.get("generation_config.json", {})
    if generation.get("do_sample") is False:
        ignored = {
            key: generation[key]
            for key in ("temperature", "top_p", "top_k", "typical_p")
            if key in generation and generation[key] is not None
        }
        if ignored:
            issues.append(
                _issue(
                    "GEN001",
                    Severity.WARNING,
                    "Sampling controls are set while do_sample is false, so runtimes may ignore them or warn.",
                    "generation_config.json",
                    "Remove inactive sampling fields or enable sampling deliberately.",
                    {"inactive_sampling_fields": ignored},
                )
            )


def _check_adapter(
    kind: str,
    configs: dict[str, dict[str, Any]],
    target: str,
    issues: list[Issue],
) -> None:
    if kind != "adapter":
        return
    adapter = configs.get("adapter_config.json", {})
    if not adapter.get("base_model_name_or_path"):
        issues.append(
            _issue(
                "ADP001",
                Severity.ERROR,
                "Adapter does not identify its base model.",
                "adapter_config.json",
                "Set base_model_name_or_path and pin the base revision used for training.",
            )
        )
    rank = adapter.get("r")
    if not isinstance(rank, int) or rank <= 0:
        issues.append(
            _issue(
                "ADP002",
                Severity.ERROR,
                "LoRA rank r must be a positive integer.",
                "adapter_config.json",
                "Export the adapter with the rank from the training configuration.",
                {"r": rank},
            )
        )
    target_modules = adapter.get("target_modules")
    if not isinstance(target_modules, (list, str)) or not target_modules:
        issues.append(
            _issue(
                "ADP003",
                Severity.ERROR,
                "Adapter has no target_modules declaration.",
                "adapter_config.json",
                "Export the exact target module list used during training.",
            )
        )
    if target in {"vllm", "sglang"} and adapter.get("use_rslora") is True:
        issues.append(
            _issue(
                "ADP004",
                Severity.WARNING,
                f"{target} deployment of rank-stabilized LoRA needs an output comparison against PEFT.",
                "adapter_config.json",
                "Run a fixed golden prompt in PEFT and the serving runtime, then compare token IDs or logits before rollout.",
            )
        )
    if target in {"vllm", "sglang", "llama.cpp"} and adapter.get("modules_to_save"):
        issues.append(
            _issue(
                "ADP005",
                Severity.WARNING,
                "Adapter includes modules_to_save, which some serving paths do not apply with LoRA weights.",
                "adapter_config.json",
                "Verify the target runtime loads these full modules or merge and validate the adapter before serving.",
            )
        )


def _quant_method(config: dict[str, Any]) -> str | None:
    quant = config.get("quantization_config")
    if not isinstance(quant, dict):
        return None
    method = quant.get("quant_method", quant.get("quantization_method"))
    return str(method).lower() if method is not None else None


def _check_runtime(
    root: Path,
    kind: str,
    configs: dict[str, dict[str, Any]],
    target: str,
    issues: list[Issue],
) -> None:
    if target == "generic":
        return
    config = configs.get("config.json", {})
    if config.get("auto_map") and target in {"vllm", "sglang", "llama.cpp"}:
        issues.append(
            _issue(
                "RMT001",
                Severity.WARNING,
                "Model declares custom Python code through auto_map, which reduces runtime portability.",
                "config.json",
                "Confirm the target runtime supports this architecture without trust_remote_code, or pin and review the code revision.",
            )
        )

    method = _quant_method(configs.get("config.json", {}))
    known_methods = {
        "transformers": {"bitsandbytes", "gptq", "awq", "hqq", "quanto", "compressed-tensors", "fp8"},
        "vllm": {"bitsandbytes", "gptq", "awq", "compressed-tensors", "fp8", "gguf", "mxfp4", "nvfp4"},
        "sglang": {"bitsandbytes", "gptq", "awq", "compressed-tensors", "fp8", "gguf", "mxfp4", "nvfp4"},
        "llama.cpp": {"gguf"},
    }
    if method and method not in known_methods.get(target, set()):
        issues.append(
            _issue(
                "QNT001",
                Severity.WARNING,
                f"Quantization method {method!r} is not in Shipcheck's known {target} compatibility set.",
                "config.json",
                "Check the target runtime release notes and run a small load-and-generate smoke test.",
                {"quant_method": method, "target": target},
            )
        )
    if target == "llama.cpp" and kind not in {"gguf", "gguf-directory"}:
        issues.append(
            _issue(
                "QNT002",
                Severity.ERROR,
                "llama.cpp target requires a GGUF artifact, but this path contains a Hugging Face-style export.",
                ".",
                "Convert the final model and tokenizer metadata to GGUF, then audit the converted file.",
            )
        )


def _check_training_residue(
    root: Path,
    files: list[Path],
    target: str,
    issues: list[Issue],
) -> None:
    if target == "generic":
        return
    residue = sorted(
        _relative(root, path)
        for path in files
        if path.name in TRAINING_STATE_FILES and path.exists()
    )
    if residue:
        issues.append(
            _issue(
                "DEP001",
                Severity.WARNING,
                "Deployment artifact still contains optimizer, scheduler, or trainer state.",
                ".",
                "Publish a separate inference export so serving images do not copy training-only state.",
                {"training_state_files": residue},
            )
        )


def _check_gguf(root: Path, files: list[Path], issues: list[Issue]) -> None:
    gguf_files = [path for path in files if path.suffix.lower() == ".gguf" and path.exists()]
    for path in gguf_files:
        relative = _relative(root, path)
        try:
            with path.open("rb") as handle:
                header = handle.read(8)
            if len(header) < 8 or header[:4] != b"GGUF":
                raise ValueError("missing GGUF magic or version")
            version = int.from_bytes(header[4:8], "little")
            if version not in {2, 3}:
                issues.append(
                    _issue(
                        "GGUF002",
                        Severity.WARNING,
                        f"GGUF version {version} is outside the versions recognized by this Shipcheck release.",
                        relative,
                        "Confirm the target llama.cpp version supports this GGUF version.",
                    )
                )
        except (OSError, ValueError) as error:
            issues.append(
                _issue(
                    "GGUF001",
                    Severity.ERROR,
                    f"GGUF header is invalid: {error}",
                    relative,
                    "Repeat the conversion and verify the output file was copied completely.",
                )
            )


def audit_artifact(path: str | Path, target: str = "generic", deep: bool = False) -> AuditResult:
    root = Path(path).expanduser()
    if target not in TARGETS:
        raise ValueError(f"unknown target {target!r}; choose from {', '.join(TARGETS)}")
    if not root.exists():
        raise FileNotFoundError(f"artifact path does not exist: {root}")
    root = root.resolve()
    kind = detect_artifact_kind(root)
    issues: list[Issue] = []
    files = _artifact_files(root)
    configs = _read_configs(root, issues)

    _check_filesystem(root, files, issues)
    _check_required_files(root, kind, files, issues)
    _check_safetensors(root, files, issues)
    _check_weight_index(root, files, issues)
    _check_token_ids(configs, issues)
    _check_context(configs, issues)
    _check_chat_template(kind, configs, target, issues)
    _check_generation(configs, issues)
    _check_adapter(kind, configs, target, issues)
    _check_runtime(root, kind, configs, target, issues)
    _check_training_residue(root, files, target, issues)
    _check_gguf(root, files, issues)

    severity_order = {Severity.ERROR: 0, Severity.WARNING: 1, Severity.INFO: 2}
    issues.sort(key=lambda issue: (severity_order[issue.severity], issue.rule_id, issue.path))
    return AuditResult(
        root=root,
        artifact_kind=kind,
        target=target,
        issues=issues,
        manifest=build_manifest(root, deep=deep),
    )


def _flatten_contract(value: Any, prefix: str = "") -> dict[str, Any]:
    if not isinstance(value, dict):
        return {prefix: value}
    flattened: dict[str, Any] = {}
    for key in sorted(value):
        child_prefix = f"{prefix}.{key}" if prefix else key
        flattened.update(_flatten_contract(value[key], child_prefix))
    return flattened


def _contract_file(field: str) -> str:
    if field.startswith("model."):
        return "config.json"
    if field.startswith("generation."):
        return "generation_config.json"
    if field.startswith("tokenizer."):
        return "tokenizer_config.json"
    if field.startswith("adapter."):
        return "adapter_config.json"
    return "."


def _diff_severity(field: str) -> Severity:
    critical_suffixes = (
        "eos_token_id",
        "bos_token_id",
        "pad_token_id",
        "chat_template",
        "rope_scaling",
        "quantization_config",
        "base_model_name_or_path",
        "tokenizer_class",
    )
    return Severity.ERROR if field.endswith(critical_suffixes) else Severity.WARNING


def diff_artifacts(
    before: str | Path,
    after: str | Path,
    deep: bool = False,
) -> DiffResult:
    before_path = Path(before).expanduser()
    after_path = Path(after).expanduser()
    if not before_path.exists():
        raise FileNotFoundError(f"before path does not exist: {before_path}")
    if not after_path.exists():
        raise FileNotFoundError(f"after path does not exist: {after_path}")
    before_manifest = build_manifest(before_path.resolve(), deep=deep)
    after_manifest = build_manifest(after_path.resolve(), deep=deep)
    before_contract = _flatten_contract(before_manifest.contract)
    after_contract = _flatten_contract(after_manifest.contract)
    issues: list[Issue] = []

    for field in sorted(set(before_contract) | set(after_contract)):
        before_value = before_contract.get(field)
        after_value = after_contract.get(field)
        if before_value == after_value:
            continue
        issues.append(
            _issue(
                "DIF001",
                _diff_severity(field),
                f"Behavioral contract field {field!r} changed between artifacts.",
                _contract_file(field),
                "Confirm the change is intentional and rerun a fixed prompt through training and serving code.",
                {"field": field, "before": before_value, "after": after_value},
            )
        )

    def weight_summary(manifest: Any) -> dict[str, int]:
        return {
            record.path: record.size
            for record in manifest.files
            if Path(record.path).suffix.lower() in WEIGHT_SUFFIXES
        }

    before_weights = weight_summary(before_manifest)
    after_weights = weight_summary(after_manifest)
    if before_weights != after_weights:
        issues.append(
            _issue(
                "DIF002",
                Severity.WARNING,
                "Weight file names or sizes changed between artifacts.",
                ".",
                "Record the export or merge step that produced the new weight layout and run an output equivalence test.",
                {"before": before_weights, "after": after_weights},
            )
        )
    if not issues and before_manifest.structure_digest != after_manifest.structure_digest:
        issues.append(
            _issue(
                "DIF003",
                Severity.INFO,
                "Non-contract files changed while the tracked model behavior fields stayed the same.",
                ".",
                "Review the manifests if the additional files are expected in the release artifact.",
            )
        )
    issues.sort(key=lambda issue: (issue.severity.value, issue.rule_id, issue.path))
    return DiffResult(
        before=before_path.resolve(),
        after=after_path.resolve(),
        issues=issues,
        before_manifest=before_manifest,
        after_manifest=after_manifest,
    )
