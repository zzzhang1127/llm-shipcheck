# LLM Shipcheck

LLM Shipcheck catches broken or behavior-changing model artifacts before they reach an
inference server. It scans a local Hugging Face model, PEFT adapter, training checkpoint,
or GGUF file without loading the model or using a GPU.

Training can finish successfully while the exported artifact is still unsafe to serve. A
missing shard, changed end token, stale chat template, invalid RoPE setting, or incorrectly
merged adapter often appears only when a deployment starts or when its answers differ from
evaluation. Shipcheck moves those failures into a fast command that can run on a laptop or
in continuous integration.

```text
training output ──► shipcheck audit ──► actionable findings ──► inference release
       │                                       │
       └──────── shipcheck diff ◄──────────────┘
              compare behavior contracts
```

## Quick start

```bash
python -m pip install .

shipcheck audit /models/my-export
shipcheck audit /models/my-adapter --target vllm --strict
shipcheck diff /checkpoints/final /releases/merged-model
shipcheck manifest /releases/merged-model --output manifest.json
```

Try the intentionally broken fixture in this repository.

```bash
shipcheck audit examples/broken-export --target vllm
```

The report identifies the missing shard, mismatched end token, invalid RoPE factor,
missing chat template, inactive sampling settings, and custom-code portability risk. Every
finding includes the affected file and a concrete next step.

## What it checks

| Area | Checks performed without loading weights |
| --- | --- |
| Files | Missing model or adapter weights, broken links, partial files, invalid JSON |
| Shards | Missing files referenced by an index, path escapes, impossible declared sizes |
| Safetensors | Header bounds, JSON structure, tensor offsets, overlapping ranges, empty containers |
| Token behavior | Conflicting beginning, end, and padding token IDs across model and generation configs |
| Chat templates | Missing templates, templates that ignore `messages`, date-dependent prompts, end-token drift |
| Context | Tokenizer and model length disagreement, invalid RoPE scaling type or factor |
| Generation | Sampling settings that are inactive because sampling is disabled |
| Adapters | Missing base model, invalid rank, empty target modules, runtime-sensitive rsLoRA and saved modules |
| Runtime handoff | Quantization compatibility hints, custom-code portability, GGUF requirements |
| Release hygiene | Training-only optimizer and scheduler state inside a serving artifact |

Shipcheck currently recognizes `transformers`, `vllm`, `sglang`, and `llama.cpp` as target
profiles. Runtime support changes quickly, so compatibility findings are warnings when a
small load-and-generate test is still needed.

## Compare training and release artifacts

`shipcheck diff` extracts a compact behavior contract from each directory and reports
changes that can alter generated tokens.

```bash
shipcheck diff ./checkpoint-final ./merged-release --format json
```

The contract covers model architecture, context length, RoPE scaling, quantization,
generation defaults, tokenizer class, special tokens, chat template, adapter base, rank,
and target modules. Weight names and sizes are compared separately. This makes a LoRA merge,
quantization job, or file copy reviewable without hashing hundreds of gigabytes by default.

## Reports and CI

Text is intended for people. JSON is intended for build scripts. SARIF can be uploaded to
GitHub code scanning.

```bash
shipcheck audit ./release --target sglang --format json --output shipcheck-report.json
shipcheck audit ./release --target sglang --format sarif --output shipcheck-report.sarif
```

Exit codes are stable.

| Code | Meaning |
| --- | --- |
| `0` | No errors. Warnings are allowed unless `--strict` is used. |
| `1` | One or more errors, or a warning under `--strict`. |
| `2` | Invalid command, missing path, unsupported target, or output failure. |

The default manifest fully hashes configuration and small files. Large weights use a
Safetensors header hash or a 64 KiB prefix hash, together with file names and sizes. Use
`--deep` when a full content digest is worth the additional I/O.

## Why this project exists

The first rules come from recurring public failures observed across active projects on
December 7, 2026.

- vLLM users still encounter startup out-of-memory failures when cache budgets omit runtime
  allocations, and its documentation tracker asks for clearer guidance around memory
  utilization and maximum context. [vLLM #60350](https://github.com/vllm-project/vllm/issues/60350)
  [vLLM #72062](https://github.com/vllm-project/vllm/issues/72062)
- Transformers has open work on inconsistent tool-calling templates and on declaring the
  end-of-turn tokens shared by trainers and generation. [Transformers #45419](https://github.com/huggingface/transformers/issues/45419)
  [Transformers #51378](https://github.com/huggingface/transformers/issues/51378)
- PEFT reports show adapter merges that silently drop weights or apply embedding deltas
  twice after reload. [PEFT #4148](https://github.com/huggingface/peft/issues/4148)
  [PEFT #4215](https://github.com/huggingface/peft/issues/4215)
- SGLang has tracked incorrect rsLoRA scaling and memory pools that are not included in the
  configured serving budget. [SGLang #40835](https://github.com/sgl-project/sglang/issues/40835)
  [SGLang #44106](https://github.com/sgl-project/sglang/issues/44106)
- llama.cpp issues show missing GGUF chat templates causing repetition loops after
  conversion. [llama.cpp #31298](https://github.com/ggml-org/llama.cpp/issues/31298)
- Axolotl users report failed checkpoint resumes and a need for a documented LoRA-to-GGUF
  export path. [Axolotl #2634](https://github.com/axolotl-ai-cloud/axolotl/issues/2634)
  [Axolotl #3998](https://github.com/axolotl-ai-cloud/axolotl/issues/3998)

These links explain the failure classes behind the rules. Shipcheck does not claim to
reproduce or replace the fixes in those projects.

The [design evidence](docs/design-evidence.md) maps additional public failures to each rule
and separates checks that work on static files from those that still require a runtime probe.

## Current limits

- Shipcheck validates artifact structure and configuration. It does not prove model quality,
  numerical equivalence, or that a runtime kernel is correct.
- The fast manifest does not provide a full cryptographic digest for large weights unless
  `--deep` is set.
- GGUF validation currently checks the file signature and version. Tokenizer and metadata
  parsing will be expanded in a later release.
- A serving smoke test is still required for throughput, memory capacity, and output
  equivalence.

## Contributing

Rules should describe a failure that can be detected from an artifact and should include a
valid counterexample. Open an issue with the smallest safe metadata fixture that reproduces
the problem. Do not upload private model weights or access tokens.

LLM Shipcheck is licensed under the MIT License.
