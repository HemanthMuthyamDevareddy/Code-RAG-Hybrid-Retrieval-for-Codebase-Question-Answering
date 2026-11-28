"""Chunk builder — converts extracted AST nodes into CodeChunk objects.

Implements §4 of the spec: CodeChunk dataclass, build_embedding_text(),
artifact type detection, and chunk sizing (soft ceiling, per-method split
for oversized classes).
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

from src.parsing import ExtractedFunction, ExtractedClass, ExtractedVariable


# ---------------------------------------------------------------------------
# CodeChunk dataclass (§4)
# ---------------------------------------------------------------------------

@dataclass
class CodeChunk:
    chunk_id: str                  # hash(file_path + start_line + end_line)
    text: str                       # contextual embedding text, built by build_embedding_text()
    raw_code: str                     # exact source, unmodified
    node_type: str                     # "function" | "method" | "class"
    name: str                          # simple name
    qualified_name: str                 # e.g. "auth.UserService.validate"
    file_path: str
    start_line: int
    end_line: int
    parent_name: str | None            # containing class, if any
    docstring: str | None
    signature: str | None               # e.g. "validate_token(token: str) -> User"
    decorators: list[str]                # e.g. ["@app.route('/upload')", "@requires_auth"]
    artifact_type: str                    # "source" | "test" | "config" | "docs"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_chunk_id(file_path: str, start_line: int, end_line: int) -> str:
    """Deterministic chunk ID: hash of file_path + line range."""
    key = f"{file_path}:{start_line}:{end_line}"
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def detect_artifact_type(file_path: str) -> str:
    """Detect artifact type from file path patterns (§4).

    test_*.py, *_test.py, tests/** → test
    *.yaml/*.toml/*.cfg/*.ini → config
    *.md/*.rst → docs
    everything else → source
    """
    path = Path(file_path)
    name = path.name.lower()
    parts = path.parts

    # Test detection
    if (name.startswith("test_") and name.endswith(".py")) or \
       (name.endswith("_test.py")) or \
       ("tests" in parts) or \
       (name == "conftest.py"):
        return "test"

    # Config detection
    if path.suffix.lower() in (".yaml", ".yml", ".toml", ".cfg", ".ini"):
        return "config"

    # Docs detection
    if path.suffix.lower() in (".md", ".rst"):
        return "docs"

    return "source"


def _compute_qualified_name(file_path: str, name: str, parent_class: str | None) -> str:
    """Build qualified name: module.Class.method or module.function."""
    # Derive module name from file path
    path = Path(file_path)
    # Remove .py extension and convert path separators to dots
    module = path.stem
    # Use parent directories as module prefix (up to a reasonable depth)
    parts = list(path.parts)
    # Find the "src" or root and take from there
    module_parts = []
    for p in parts:
        if p.endswith(".py"):
            module_parts.append(p[:-3])
        elif p not in (".", "..", "src"):
            module_parts.append(p)

    # Keep only the last 3 parts to avoid overly long qualified names
    if len(module_parts) > 3:
        module_parts = module_parts[-3:]

    module_prefix = ".".join(module_parts)

    if parent_class:
        return f"{module_prefix}.{parent_class}.{name}"
    return f"{module_prefix}.{name}"


def build_embedding_text(chunk: CodeChunk) -> str:
    """Build contextual embedding text (§4).

    Every chunk is embedded with this fixed header, never raw code alone.
    """
    if chunk.node_type in ("variable", "constant"):
        val = chunk.signature.split("=", 1)[-1].strip() if (chunk.signature and "=" in chunk.signature) else "N/A"
        return (
            f"FILE: {chunk.file_path}\n"
            f"CLASS: {chunk.parent_name or 'N/A'}\n"
            f"VARIABLE: {chunk.name} ({chunk.node_type})\n"
            f"SIGNATURE: {chunk.signature or 'N/A'}\n"
            f"VALUE: {val}\n\n"
            f"CODE:\n{chunk.raw_code}"
        )
    if chunk.node_type == "config":
        return (
            f"FILE: {chunk.file_path}\n"
            f"CONFIG SECTION: {chunk.name}\n\n"
            f"CONTENT:\n{chunk.raw_code}"
        )
    return (
        f"FILE: {chunk.file_path}\n"
        f"CLASS: {chunk.parent_name or 'N/A'}\n"
        f"FUNCTION: {chunk.name}\n"
        f"DECORATORS: {', '.join(chunk.decorators) or 'none'}\n"
        f"SIGNATURE: {chunk.signature}\n"
        f"DOCSTRING: {chunk.docstring or ''}\n\n"
        f"CODE:\n{chunk.raw_code}"
    )


def _estimate_tokens(text: str) -> int:
    """Rough token estimate: ~4 chars per token."""
    return len(text) // 4


# ---------------------------------------------------------------------------
# Chunk construction
# ---------------------------------------------------------------------------

def variable_to_chunk(
    var: ExtractedVariable,
    file_path: str,
    artifact_type: str,
) -> CodeChunk:
    """Convert an ExtractedVariable to a CodeChunk."""
    qualified = _compute_qualified_name(file_path, var.name, var.parent_class)
    chunk = CodeChunk(
        chunk_id=_make_chunk_id(file_path, var.start_line, var.end_line),
        text="",
        raw_code=var.raw_code,
        node_type=var.node_type,
        name=var.name,
        qualified_name=qualified,
        file_path=file_path,
        start_line=var.start_line,
        end_line=var.end_line,
        parent_name=var.parent_class,
        docstring=None,
        signature=f"{var.name} = {var.value_preview}" if var.value_preview else var.name,
        decorators=[],
        artifact_type=artifact_type,
    )
    chunk.text = build_embedding_text(chunk)
    return chunk


def config_to_chunks(
    file_path: str,
    content: str,
    max_chunk_tokens: int = 512,
) -> list[CodeChunk]:
    """Convert a configuration file (.yaml, .json, .toml, .ini, .env) into CodeChunks."""
    lines = content.splitlines()
    if not lines:
        return []

    chunks: list[CodeChunk] = []
    path = Path(file_path)
    suffix = path.suffix.lower()
    stem = path.stem

    parsed_sections: dict[str, str] = {}
    if suffix in (".yaml", ".yml"):
        try:
            import yaml
            data = yaml.safe_load(content)
            if isinstance(data, dict):
                for k, v in data.items():
                    parsed_sections[str(k)] = yaml.dump({k: v}, sort_keys=False)
        except Exception:
            pass
    elif suffix == ".json":
        try:
            import json
            data = json.loads(content)
            if isinstance(data, dict):
                for k, v in data.items():
                    parsed_sections[str(k)] = json.dumps({k: v}, indent=2)
        except Exception:
            pass

    if parsed_sections:
        start = 1
        for sec_name, sec_text in parsed_sections.items():
            line_count = len(sec_text.splitlines())
            end = start + max(line_count - 1, 0)
            chunk = CodeChunk(
                chunk_id=_make_chunk_id(file_path, start, end),
                text="",
                raw_code=sec_text,
                node_type="config",
                name=sec_name,
                qualified_name=f"{stem}.{sec_name}",
                file_path=file_path,
                start_line=start,
                end_line=end,
                parent_name=None,
                docstring=f"Configuration section '{sec_name}' in {path.name}",
                signature=f"[{sec_name}]",
                decorators=[],
                artifact_type="config",
            )
            chunk.text = build_embedding_text(chunk)
            chunks.append(chunk)
            start = end + 1
        return chunks

    total_lines = len(lines)
    chunk = CodeChunk(
        chunk_id=_make_chunk_id(file_path, 1, total_lines),
        text="",
        raw_code=content,
        node_type="config",
        name=path.name,
        qualified_name=f"{stem}.config",
        file_path=file_path,
        start_line=1,
        end_line=total_lines,
        parent_name=None,
        docstring=f"Configuration file {path.name}",
        signature=path.name,
        decorators=[],
        artifact_type="config",
    )
    chunk.text = build_embedding_text(chunk)
    return [chunk]


def function_to_chunk(
    func: ExtractedFunction,
    file_path: str,
    artifact_type: str,
) -> CodeChunk:
    """Convert an ExtractedFunction to a CodeChunk."""
    qualified = _compute_qualified_name(file_path, func.name, func.parent_class)
    chunk = CodeChunk(
        chunk_id=_make_chunk_id(file_path, func.start_line, func.end_line),
        text="",  # filled below
        raw_code=func.raw_code,
        node_type=func.node_type,
        name=func.name,
        qualified_name=qualified,
        file_path=file_path,
        start_line=func.start_line,
        end_line=func.end_line,
        parent_name=func.parent_class,
        docstring=func.docstring,
        signature=func.signature,
        decorators=func.decorators,
        artifact_type=artifact_type,
    )
    chunk.text = build_embedding_text(chunk)
    return chunk


def class_to_chunks(
    cls: ExtractedClass,
    file_path: str,
    artifact_type: str,
    max_chunk_tokens: int = 512,
) -> list[CodeChunk]:
    """Convert an ExtractedClass to CodeChunk(s).

    Chunk sizing (§4): max_chunk_tokens is a soft ceiling.
    A function/method is never split. Only an oversized class node gets
    split into per-method chunks — each carrying the class name as parent_name.

    If the class fits within the token budget, it becomes a single chunk.
    If not, each method becomes its own chunk with parent_name set.
    """
    # Always create method-level chunks
    method_chunks = [
        function_to_chunk(m, file_path, artifact_type)
        for m in cls.methods
    ]

    # Check if the whole class fits
    class_qualified = _compute_qualified_name(file_path, cls.name, None)
    class_chunk = CodeChunk(
        chunk_id=_make_chunk_id(file_path, cls.start_line, cls.end_line),
        text="",
        raw_code=cls.raw_code,
        node_type="class",
        name=cls.name,
        qualified_name=class_qualified,
        file_path=file_path,
        start_line=cls.start_line,
        end_line=cls.end_line,
        parent_name=None,
        docstring=cls.docstring,
        signature=None,
        decorators=cls.decorators,
        artifact_type=artifact_type,
    )
    class_chunk.text = build_embedding_text(class_chunk)

    if _estimate_tokens(class_chunk.text) <= max_chunk_tokens:
        # Class fits — return it as a single chunk
        return [class_chunk]
    else:
        # Oversized — split into per-method chunks
        # Each method chunk already has parent_name = cls.name
        if not method_chunks:
            # No methods, return the class chunk even if oversized
            return [class_chunk]
        return method_chunks


def extract_chunks(
    functions: list[ExtractedFunction],
    classes: list[ExtractedClass],
    file_path: str,
    max_chunk_tokens: int = 512,
    variables: list[ExtractedVariable] | None = None,
) -> list[CodeChunk]:
    """Build CodeChunk objects from extracted AST nodes.

    Handles top-level functions, class decomposition, and variables/constants.
    """
    artifact_type = detect_artifact_type(file_path)
    chunks: list[CodeChunk] = []

    # Variables & Constants
    if variables:
        for var in variables:
            chunks.append(variable_to_chunk(var, file_path, artifact_type))

    # Top-level functions
    for func in functions:
        chunks.append(function_to_chunk(func, file_path, artifact_type))

    # Classes (may split into per-method chunks)
    for cls in classes:
        chunks.extend(class_to_chunks(cls, file_path, artifact_type, max_chunk_tokens))

    return chunks

