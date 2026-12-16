"""Recursive file discovery, AGE C1 block inference, and source_type classification."""

from __future__ import annotations

import re
from pathlib import Path

from boe_study_agent.schemas import DiscoveredFile, SourceType

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".markdown"}
_SKIP_FILENAMES = {"readme.md", "readme.txt"}
_BLOCK_CODE_RE = re.compile(r"\b(B[1-9]\d?)\b", flags=re.IGNORECASE)


def infer_blocks_from_path(
    file_path: Path,
    explicit_block: str | None = None,
) -> tuple[str | None, str | None, list[str]]:
    """Extract AGE C1 block code (e.g. 'B3') and folder label from path or explicit override."""
    if explicit_block and explicit_block.strip():
        label = explicit_block.strip()
        match = _BLOCK_CODE_RE.search(label)
        code = match.group(1).upper() if match else None
        blocks = [b for b in dict.fromkeys([code, label]) if b]
        return code, label, blocks

    for parent in file_path.parents:
        name = parent.name.strip()
        if not name:
            continue
        match = _BLOCK_CODE_RE.search(name)
        if match:
            code = match.group(1).upper()
            label = name
            blocks = [b for b in dict.fromkeys([code, label]) if b]
            return code, label, blocks

    return None, None, []


def classify_source_type(
    file_path: Path,
    *,
    user_docs_dir: Path | None = None,
    explicit_source_type: SourceType | None = None,
) -> SourceType:
    """Classify a document into `boe_official`, `syllabus_scope`, or `private_notes`."""
    if explicit_source_type is not None:
        return explicit_source_type

    name_lower = file_path.name.lower()
    suffix = file_path.suffix.lower()
    if suffix in {".txt", ".md", ".markdown"} and "alcance" in name_lower:
        return "syllabus_scope"

    resolved_file = file_path.resolve()
    if user_docs_dir is not None:
        try:
            resolved_file.relative_to(user_docs_dir.resolve())
            return "private_notes"
        except ValueError:
            pass

    if any(part.lower() == "user_docs" for part in file_path.parts):
        return "private_notes"

    return "boe_official"


def discover_files(
    target_path: Path,
    *,
    user_docs_dir: Path | None = None,
    explicit_source_type: SourceType | None = None,
    explicit_block: str | None = None,
) -> list[DiscoveredFile]:
    """Discover supported `.pdf`, `.txt`, and `.md` files from a file or directory."""
    if not target_path.exists():
        raise FileNotFoundError(f"Ingestion target does not exist: {target_path}")

    if target_path.is_file():
        candidates = [target_path]
    else:
        candidates = sorted(
            p
            for p in target_path.rglob("*")
            if p.is_file()
            and p.suffix.lower() in SUPPORTED_EXTENSIONS
            and p.name.lower() not in _SKIP_FILENAMES
            and not p.name.startswith(".")
        )

    discovered: list[DiscoveredFile] = []
    for path in candidates:
        block_code, block_label, blocks = infer_blocks_from_path(path, explicit_block)
        source_type = classify_source_type(
            path,
            user_docs_dir=user_docs_dir,
            explicit_source_type=explicit_source_type,
        )
        discovered.append(
            DiscoveredFile(
                path=str(path),
                source_type=source_type,
                block_code=block_code,
                block_label=block_label,
                blocks=blocks,
            )
        )
    return discovered
