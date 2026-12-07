"""LLM Shipcheck public package interface."""

from .audit import audit_artifact, diff_artifacts

__all__ = ["audit_artifact", "diff_artifacts"]
__version__ = "0.1.0"

