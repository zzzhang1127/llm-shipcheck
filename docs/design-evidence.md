# Design evidence

This note records why the first Shipcheck rules exist and where the boundary of static
artifact inspection lies. Links were reviewed on December 7, 2026.

## Problems that can be caught before a runtime starts

| Repeated failure class | Public evidence | Shipcheck response |
| --- | --- | --- |
| A sharded export is copied without every file referenced by its index. | vLLM and SGLang reports often surface only after model loading consumes most of the startup time. | Parse every local weight index, reject missing shards and paths that escape the artifact root, and compare declared bytes with present files. |
| The trainer, tokenizer, and generation config disagree on stop behavior. | Transformers is discussing a way for templates to declare end-of-turn tokens so training and generation share one contract. [Transformers #51378](https://github.com/huggingface/transformers/issues/51378) | Compare beginning, end, and padding IDs. Inspect common end-of-turn strings in the template and report drift from the tokenizer end token. |
| A chat template changes the prompt across tools or across time. | Tool-calling templates remain inconsistent, and templates can inject the current date. [Transformers #45419](https://github.com/huggingface/transformers/issues/45419) [Transformers #51362](https://github.com/huggingface/transformers/issues/51362) | Require the standard messages input, flag date-dependent rendering, and include the complete template in the behavior contract used by `shipcheck diff`. |
| A LoRA export looks valid but cannot be reconstructed or served equivalently. | PEFT has reports of dropped adapters, repeated embedding deltas, non-reloadable combined adapters, and variants converted to a non-equivalent LoRA. [PEFT #4148](https://github.com/huggingface/peft/issues/4148) [PEFT #4215](https://github.com/huggingface/peft/issues/4215) [PEFT #3737](https://github.com/huggingface/peft/issues/3737) [PEFT #4170](https://github.com/huggingface/peft/issues/4170) | Validate base identity, rank, target modules, adapter weight presence, and runtime-sensitive fields. Compare adapter contracts before and after merge. |
| A format conversion drops prompt metadata. | A llama.cpp report shows a GGUF export without a chat template producing repetition loops. [llama.cpp #31298](https://github.com/ggml-org/llama.cpp/issues/31298) | Treat GGUF as a separate artifact kind, verify its signature and version, and keep embedded metadata parsing as a visible implementation gap. |
| A release still contains incomplete or training-only state. | Axolotl reports failed saves and checkpoint resumes after long jobs. [Axolotl #2744](https://github.com/axolotl-ai-cloud/axolotl/issues/2744) [Axolotl #2634](https://github.com/axolotl-ai-cloud/axolotl/issues/2634) | Flag partial file suffixes, broken links, empty Safetensors containers, and optimizer or scheduler files inside an inference-targeted export. |

## Problems that need a runtime probe

Static metadata cannot predict every memory allocation or kernel path. vLLM reports include
CUDA graph memory omitted from a cache budget and backends selected with materially different
cache capacity. SGLang reports include communication buffers excluded from the configured
memory fraction and rsLoRA scaling that changes served outputs. These failures motivate a
future probe command that starts a runtime with a bounded context and compares a golden prompt.
They do not justify a static pass result today. [vLLM #60350](https://github.com/vllm-project/vllm/issues/60350)
[vLLM #68192](https://github.com/vllm-project/vllm/issues/68192)
[SGLang #44106](https://github.com/sgl-project/sglang/issues/44106)
[SGLang #40835](https://github.com/sgl-project/sglang/issues/40835)

The initial target profiles therefore use warnings for version-dependent compatibility and
recommend a small load-and-generate test. Hard errors are reserved for locally demonstrable
conditions such as missing files, invalid headers, conflicting token IDs, and an incompatible
artifact family such as a Hugging Face directory passed directly to a llama.cpp release step.

## Planned extensions

- Parse GGUF metadata so template, tokenizer, architecture, and context fields can join the
  same behavior contract used for Hugging Face directories.
- Add an opt-in endpoint probe that renders a fixed conversation and compares token IDs,
  stop reasons, and deterministic output across Transformers, vLLM, and SGLang.
- Add a memory-plan record that captures runtime version, GPU model, weight bytes, KV cache
  settings, context, concurrency, and observed startup headroom. It should report measured
  values separately from estimates.
- Fetch the small metadata files of a Hugging Face repository without downloading weights,
  while preserving commit revision and file hashes in the manifest.
