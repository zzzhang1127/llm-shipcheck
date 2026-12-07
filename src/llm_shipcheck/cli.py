from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .audit import TARGETS, audit_artifact, diff_artifacts
from .manifest import build_manifest
from .report import render


def _add_output_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--format",
        choices=("text", "json", "sarif"),
        default="text",
        help="report format (default: text)",
    )
    parser.add_argument("--output", type=Path, help="write the report to this file")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="return exit code 1 when warnings are present",
    )
    parser.add_argument(
        "--deep",
        action="store_true",
        help="hash complete weight files instead of their structural headers or prefixes",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llm-shipcheck",
        description="Catch broken or behavior-changing LLM artifacts before inference deployment.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    audit_parser = subparsers.add_parser("audit", help="audit one model, adapter, or GGUF artifact")
    audit_parser.add_argument("path", type=Path)
    audit_parser.add_argument(
        "--target",
        choices=TARGETS,
        default="generic",
        help="inference runtime to check (default: generic)",
    )
    _add_output_options(audit_parser)

    diff_parser = subparsers.add_parser(
        "diff",
        help="compare behavior-relevant fields between training and release artifacts",
    )
    diff_parser.add_argument("before", type=Path)
    diff_parser.add_argument("after", type=Path)
    _add_output_options(diff_parser)

    manifest_parser = subparsers.add_parser(
        "manifest",
        help="write a lightweight, reproducible artifact manifest",
    )
    manifest_parser.add_argument("path", type=Path)
    manifest_parser.add_argument("--output", type=Path, help="write JSON to this file")
    manifest_parser.add_argument(
        "--deep",
        action="store_true",
        help="hash complete weight files instead of their structural headers or prefixes",
    )
    return parser


def _write_output(text: str, destination: Path | None) -> None:
    if destination is None:
        print(text)
        return
    if not destination.parent.exists():
        raise FileNotFoundError(f"output directory does not exist: {destination.parent}")
    destination.write_text(text + ("" if text.endswith("\n") else "\n"), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "audit":
            result = audit_artifact(args.path, target=args.target, deep=args.deep)
            _write_output(render(result, args.format), args.output)
            return 1 if result.failed(strict=args.strict) else 0
        if args.command == "diff":
            result = diff_artifacts(args.before, args.after, deep=args.deep)
            _write_output(render(result, args.format), args.output)
            return 1 if result.failed(strict=args.strict) else 0
        if args.command == "manifest":
            manifest = build_manifest(args.path.expanduser().resolve(), deep=args.deep)
            payload = json.dumps(manifest.to_dict(), indent=2, sort_keys=True, ensure_ascii=False)
            _write_output(payload, args.output)
            return 0
    except (FileNotFoundError, OSError, ValueError) as error:
        print(f"llm-shipcheck: {error}", file=sys.stderr)
        return 2
    parser.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
