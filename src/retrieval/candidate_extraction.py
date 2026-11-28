"""Candidate extraction — query-time, before routing (§9).

No heavy regex. Uses symbol table for structured lookup and simple
tokenization for file path detection.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.symbol_table import SymbolTable


@dataclass
class Candidates:
    """Extracted candidates from a user query."""
    symbol_hits: list[str] = field(default_factory=list)
    path_scope: str | None = None  # file path if detected


def tokenize(query: str) -> list[str]:
    """Tokenization: split on whitespace/punctuation and extract code identifiers.

    Keeps dots (for qualified names) and underscores (for snake_case),
    and uses regex to extract identifiers from expressions like func(arg).
    """
    seen = set()
    tokens = []

    # 1. Whitespace + surrounding punctuation strip
    raw_tokens = query.split()
    for t in raw_tokens:
        clean = t.strip("?!,;:'\"()[]{}|")
        if clean and clean not in seen:
            seen.add(clean)
            tokens.append(clean)

    # 2. Regex identifier extraction (for expressions like validate_user(user_id))
    idents = re.findall(r'\b[a-zA-Z_][a-zA-Z0-9_]*(?:\.[a-zA-Z_][a-zA-Z0-9_]*)*\b', query)
    for ident in idents:
        if ident not in seen:
            seen.add(ident)
            tokens.append(ident)
        if "." in ident:
            simple = ident.split(".")[-1]
            if simple not in seen:
                seen.add(simple)
                tokens.append(simple)

    return tokens


def detect_file_path(query: str, file_index: dict[str, list[str]]) -> str | None:
    """Detect if any token in the query matches an indexed file path.

    A token matches if it contains "/" or "\" or has a valid code/config extension
    and matches an indexed file path.
    """
    tokens = tokenize(query)
    config_exts = (".py", ".yaml", ".yml", ".json", ".toml", ".ini", ".env")
    for raw_token in tokens:
        token = raw_token.replace("\\", "/")
        # Direct match
        if token in file_index:
            return token
        # Check if token has code/config extension or contains /
        if any(token.endswith(ext) for ext in config_exts) or "/" in token:
            # Fuzzy match: check if any file path ends with this token
            for path in file_index:
                norm_path = path.replace("\\", "/")
                if norm_path.endswith(token) or norm_path == token:
                    return path
    return None


def extract_candidates(
    query: str,
    symbol_table: SymbolTable,
    file_index: dict[str, list[str]],
) -> Candidates:
    """Extract symbol hits and path scope from the query (§9).

    No heavy regex — tree-sitter already gave structured symbol names
    at ingestion. This just looks up query tokens against the symbol table.
    """
    tokens = tokenize(query)

    # Find symbol hits
    symbol_hits = []
    for t in tokens:
        result = symbol_table.resolve(t)
        if result is not None:
            symbol_hits.append(t)

    # Detect file path scope
    path_scope = detect_file_path(query, file_index)

    return Candidates(
        symbol_hits=symbol_hits,
        path_scope=path_scope,
    )
