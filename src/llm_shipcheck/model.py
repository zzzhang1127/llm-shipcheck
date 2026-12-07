from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any


class Severity(str, Enum):
    ERROR = "error"
    WARNING = "warning"
    INFO = "info"


@dataclass(frozen=True)
class Issue:
    rule_id: str
    severity: Severity
    message: str
    path: str = "."
    suggestion: str | None = None
    evidence: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["severity"] = self.severity.value
        return {key: value for key, value in data.items() if value is not None}


@dataclass(frozen=True)
class FileRecord:
    path: str
    size: int
    digest: str | None
    digest_mode: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ArtifactManifest:
    root: str
    artifact_kind: str
    structure_digest: str
    files: list[FileRecord]
    contract: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "root": self.root,
            "artifact_kind": self.artifact_kind,
            "structure_digest": self.structure_digest,
            "files": [record.to_dict() for record in self.files],
            "contract": self.contract,
        }


@dataclass
class AuditResult:
    root: Path
    artifact_kind: str
    target: str
    issues: list[Issue] = field(default_factory=list)
    manifest: ArtifactManifest | None = None

    @property
    def error_count(self) -> int:
        return sum(issue.severity is Severity.ERROR for issue in self.issues)

    @property
    def warning_count(self) -> int:
        return sum(issue.severity is Severity.WARNING for issue in self.issues)

    @property
    def info_count(self) -> int:
        return sum(issue.severity is Severity.INFO for issue in self.issues)

    def failed(self, strict: bool = False) -> bool:
        return self.error_count > 0 or (strict and self.warning_count > 0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "root": str(self.root),
            "artifact_kind": self.artifact_kind,
            "target": self.target,
            "summary": {
                "errors": self.error_count,
                "warnings": self.warning_count,
                "info": self.info_count,
            },
            "issues": [issue.to_dict() for issue in self.issues],
            "manifest": self.manifest.to_dict() if self.manifest else None,
        }


@dataclass
class DiffResult:
    before: Path
    after: Path
    issues: list[Issue]
    before_manifest: ArtifactManifest
    after_manifest: ArtifactManifest

    @property
    def error_count(self) -> int:
        return sum(issue.severity is Severity.ERROR for issue in self.issues)

    @property
    def warning_count(self) -> int:
        return sum(issue.severity is Severity.WARNING for issue in self.issues)

    @property
    def info_count(self) -> int:
        return sum(issue.severity is Severity.INFO for issue in self.issues)

    def failed(self, strict: bool = False) -> bool:
        return self.error_count > 0 or (strict and self.warning_count > 0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "before": str(self.before),
            "after": str(self.after),
            "summary": {
                "errors": self.error_count,
                "warnings": self.warning_count,
                "info": self.info_count,
            },
            "issues": [issue.to_dict() for issue in self.issues],
            "before_manifest": self.before_manifest.to_dict(),
            "after_manifest": self.after_manifest.to_dict(),
        }

