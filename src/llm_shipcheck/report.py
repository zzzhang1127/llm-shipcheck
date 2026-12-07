from __future__ import annotations

import json
from typing import Any

from .model import AuditResult, DiffResult, Issue, Severity


Result = AuditResult | DiffResult


def _summary(result: Result) -> tuple[int, int, int]:
    return result.error_count, result.warning_count, result.info_count


def render_text(result: Result) -> str:
    errors, warnings, info = _summary(result)
    if isinstance(result, AuditResult):
        lines = [
            f"LLM Shipcheck audit: {result.root}",
            f"Artifact: {result.artifact_kind} | Target: {result.target}",
        ]
    else:
        lines = [
            f"LLM Shipcheck diff: {result.before} -> {result.after}",
        ]
    lines.append(f"Result: {errors} error(s), {warnings} warning(s), {info} info")

    if not result.issues:
        lines.append("PASS: no tracked problems found")
        return "\n".join(lines)

    label = {
        Severity.ERROR: "ERROR",
        Severity.WARNING: "WARN",
        Severity.INFO: "INFO",
    }
    for issue in result.issues:
        lines.append("")
        lines.append(f"[{label[issue.severity]}] {issue.rule_id} {issue.path}")
        lines.append(f"  {issue.message}")
        if issue.suggestion:
            lines.append(f"  Fix: {issue.suggestion}")
        if issue.evidence:
            evidence = json.dumps(issue.evidence, sort_keys=True, ensure_ascii=False)
            lines.append(f"  Evidence: {evidence}")
    return "\n".join(lines)


def render_json(result: Result) -> str:
    return json.dumps(result.to_dict(), indent=2, sort_keys=True, ensure_ascii=False)


def _sarif_rule(issue: Issue) -> dict[str, Any]:
    return {
        "id": issue.rule_id,
        "name": issue.rule_id,
        "shortDescription": {"text": issue.message},
        "help": {"text": issue.suggestion or issue.message},
    }


def render_sarif(result: Result) -> str:
    level = {
        Severity.ERROR: "error",
        Severity.WARNING: "warning",
        Severity.INFO: "note",
    }
    rules: dict[str, dict[str, Any]] = {}
    sarif_results: list[dict[str, Any]] = []
    for issue in result.issues:
        rules.setdefault(issue.rule_id, _sarif_rule(issue))
        entry: dict[str, Any] = {
            "ruleId": issue.rule_id,
            "level": level[issue.severity],
            "message": {"text": issue.message},
            "locations": [
                {
                    "physicalLocation": {
                        "artifactLocation": {"uri": issue.path},
                    }
                }
            ],
        }
        if issue.evidence:
            entry["properties"] = {"evidence": issue.evidence}
        sarif_results.append(entry)

    payload = {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "LLM Shipcheck",
                        "informationUri": "https://github.com/zzzhang1127/llm-shipcheck",
                        "rules": list(rules.values()),
                    }
                },
                "results": sarif_results,
            }
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False)


def render(result: Result, output_format: str) -> str:
    if output_format == "text":
        return render_text(result)
    if output_format == "json":
        return render_json(result)
    if output_format == "sarif":
        return render_sarif(result)
    raise ValueError(f"unknown output format: {output_format}")

