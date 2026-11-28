"""Lexical retrieval — direct symbol table lookup (§11).

No embedding involved. Uses symbol_table.resolve() for fast exact matching.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.symbol_table import SymbolTable
from src.chunker import CodeChunk


@dataclass
class ChunkResult:
    """A retrieval result with chunk data and score."""
    chunk_id: str
    text: str
    score: float = 0.0
    source: str = ""  # "lexical" | "semantic" | "structural"

    # Metadata for context assembly
    name: str = ""
    qualified_name: str = ""
    file_path: str = ""
    node_type: str = ""
    artifact_type: str = ""
    start_line: int = 0
    end_line: int = 0
    parent_name: str | None = None


def chunk_to_result(chunk: CodeChunk, score: float, source: str) -> ChunkResult:
    """Convert a CodeChunk to a ChunkResult."""
    return ChunkResult(
        chunk_id=chunk.chunk_id,
        text=chunk.text,
        score=score,
        source=source,
        name=chunk.name,
        qualified_name=chunk.qualified_name,
        file_path=chunk.file_path,
        node_type=chunk.node_type,
        artifact_type=chunk.artifact_type,
        start_line=chunk.start_line,
        end_line=chunk.end_line,
        parent_name=chunk.parent_name,
    )


import re

def lexical_search(
    symbol_hits: list[str],
    symbol_table: SymbolTable,
    query: str | None = None,
) -> list[ChunkResult]:
    """Direct symbol table lookup + exact substring fallback for lexical retrieval (§11).

    Looks up each symbol hit in the symbol table and returns matching chunks.
    If no symbols match or if query contains quoted strings, falls back to
    exact substring search across code chunks.
    """
    results: list[ChunkResult] = []
    seen: set[str] = set()

    # 1. Symbol table lookup
    for symbol in symbol_hits:
        resolution = symbol_table.resolve(symbol)
        if resolution is None:
            continue

        if resolution.confidence in ("exact", "ambiguous"):
            for chunk_id in resolution.chunk_ids:
                if chunk_id in seen:
                    continue
                seen.add(chunk_id)
                chunk = symbol_table.get_chunk(chunk_id)
                if chunk is not None:
                    # Score: exact gets 1.0, ambiguous gets 0.7
                    score = 1.0 if resolution.confidence == "exact" else 0.7
                    results.append(chunk_to_result(chunk, score, "lexical"))

    # 2. Substring fallback for quoted strings or when no symbol matches
    if query:
        # Check for quoted phrases: "..." or '...'
        quoted_phrases = re.findall(r'["\']([^"\']{2,})["\']', query)
        all_chunks = symbol_table.get_all_chunks()

        if quoted_phrases:
            for phrase in quoted_phrases:
                phrase_lower = phrase.lower()
                for chunk in all_chunks:
                    if chunk.chunk_id in seen:
                        continue
                    code_lower = (chunk.raw_code or "").lower()
                    doc_lower = (chunk.docstring or "").lower()
                    if phrase_lower in code_lower or phrase_lower in doc_lower:
                        seen.add(chunk.chunk_id)
                        results.append(chunk_to_result(chunk, 0.9, "lexical"))

        elif not results:
            # If still no hits, search for distinctive alphanumeric tokens (>3 chars)
            tokens = [t.lower() for t in re.findall(r'\b[a-zA-Z_][a-zA-Z0-9_]{3,}\b', query)]
            # Filter out common stop words
            stopwords = {"what", "where", "when", "does", "this", "that", "from", "with", "have", "call", "func"}
            candidates = [t for t in tokens if t not in stopwords]

            for cand in candidates:
                for chunk in all_chunks:
                    if chunk.chunk_id in seen:
                        continue
                    if cand in (chunk.raw_code or "").lower():
                        seen.add(chunk.chunk_id)
                        results.append(chunk_to_result(chunk, 0.6, "lexical"))

    return results
