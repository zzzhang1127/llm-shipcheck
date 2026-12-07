# LLM Shipcheck development guide

This project follows `/home/tiger/DEV_ENVIRONMENT.md`. The canonical checkout is
`/home/tiger/llm-shipcheck` on `merlin-current`.

## Scope

- Keep the core scanner usable without a GPU, model download, or runtime dependency.
- Do not commit model weights, private checkpoints, access tokens, or generated reports.
- Treat runtime support as version-dependent. Compatibility rules should provide evidence
  and a smoke-test recommendation when certainty depends on a specific runtime release.
- Every new rule needs a fixture that demonstrates the failure and a fixture or assertion
  that avoids a false positive on a valid artifact.

## Verification

```bash
python -m unittest discover -s tests -v
python -m pip wheel . --no-deps --wheel-dir dist
llm-shipcheck audit examples/broken-export --target vllm
```

The example audit is expected to return exit code 1 because the fixture is intentionally
broken. Use JSON or SARIF output in automation.

