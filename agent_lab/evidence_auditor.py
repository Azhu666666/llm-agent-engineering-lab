"""Read-only experiment evidence auditor for LLM agent runs.

Validates JSON integrity, computes SHA-256 checksums for reproducibility tracking,
and scans text artifacts for accidental API key / token leaks. Exposes an
OpenAI-compatible TOOL_DEFINITION for direct agent tool registration.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


SECRET_PATTERNS = {
    "api_key_assignment": re.compile(
        r"(?i)(?:api[_-]?key|secret|token)\s*[:=]\s*['\"]?[A-Za-z0-9_\-]{16,}"
    ),
    "openai_style_key": re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"),
}
TEXT_SUFFIXES = {".md", ".txt", ".json", ".csv", ".log", ".py", ".yaml", ".yml"}


@dataclass
class EvidenceAudit:
    root: str
    file_count: int
    total_bytes: int
    valid_json: int
    invalid_json: list[str]
    secret_hits: list[dict[str, Any]]
    extension_counts: dict[str, int]
    sha256: dict[str, str]

    @property
    def passed(self) -> bool:
        return not self.invalid_json and not self.secret_hits and self.file_count > 0


TOOL_DEFINITION = {
    "name": "audit_evidence_dir",
    "description": "Audit an experiment evidence directory for JSON validity, accidental API secrets, and SHA-256 checksums.",
    "parameters": {
        "type": "object",
        "properties": {
            "root": {"type": "string", "description": "Directory path to audit (read-only)."},
        },
        "required": ["root"],
    },
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit_evidence_dir(root: str | Path) -> dict[str, Any]:
    """Return a JSON-serializable read-only audit report for *root*."""
    base = Path(root).resolve()
    if not base.is_dir():
        raise ValueError(f"Evidence directory does not exist: {base}")

    files = sorted(path for path in base.rglob("*") if path.is_file())
    invalid_json: list[str] = []
    secret_hits: list[dict[str, Any]] = []
    extension_counts: dict[str, int] = {}
    hashes: dict[str, str] = {}
    valid_json = 0

    for path in files:
        relative = path.relative_to(base).as_posix()
        suffix = path.suffix.lower() or "<none>"
        extension_counts[suffix] = extension_counts.get(suffix, 0) + 1
        hashes[relative] = _sha256(path)

        if suffix == ".json":
            try:
                json.loads(path.read_text(encoding="utf-8-sig"))
                valid_json += 1
            except (OSError, UnicodeError, json.JSONDecodeError):
                invalid_json.append(relative)

        if suffix in TEXT_SUFFIXES:
            try:
                text = path.read_text(encoding="utf-8-sig", errors="replace")
            except OSError:
                continue
            for name, pattern in SECRET_PATTERNS.items():
                matches = list(pattern.finditer(text))
                if matches:
                    secret_hits.append({"file": relative, "pattern": name, "count": len(matches)})

    audit = EvidenceAudit(
        root=str(base),
        file_count=len(files),
        total_bytes=sum(path.stat().st_size for path in files),
        valid_json=valid_json,
        invalid_json=invalid_json,
        secret_hits=secret_hits,
        extension_counts=dict(sorted(extension_counts.items())),
        sha256=hashes,
    )
    result = asdict(audit)
    result["passed"] = audit.passed
    return result


def to_markdown(result: dict[str, Any]) -> str:
    """Format an audit result dict into a concise Markdown report."""
    status = "PASSED" if result["passed"] else "FAILED"
    lines = [
        f"# Evidence Audit Report ({status})",
        "",
        f"- **Files**: `{result['file_count']}` (`{result['total_bytes']}` bytes)",
        f"- **Valid JSON**: `{result['valid_json']}` | **Invalid JSON**: `{len(result['invalid_json'])}`",
        f"- **Secret Hits**: `{len(result['secret_hits'])}`",
    ]
    return "\n".join(lines) + "\n"
