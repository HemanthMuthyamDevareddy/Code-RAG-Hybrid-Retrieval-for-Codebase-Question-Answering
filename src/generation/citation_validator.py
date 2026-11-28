"""Citation validator — programmatic checking of generated evidence (§16).

Every check is a concrete boolean against real data:
  - file_ok: file exists in repo
  - symbol_ok: symbol exists in symbol table
  - lines_ok: line range is valid within the chunk
  - retrieved_ok: cited chunk was actually retrieved (not hallucinated)
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class EvidenceCheck:
    """Result of checking a single evidence citation."""
    file_ok: bool
    symbol_ok: bool
    lines_ok: bool
    retrieved_ok: bool

    @property
    def all_ok(self) -> bool:
        return self.file_ok and self.symbol_ok and self.lines_ok and self.retrieved_ok


@dataclass
class CitationCheck:
    """Result of checking all citations in a response."""
    items: list[EvidenceCheck]
    all_valid: bool

    def to_dict(self) -> dict:
        return {
            "items": [
                {
                    "file_ok": item.file_ok,
                    "symbol_ok": item.symbol_ok,
                    "lines_ok": item.lines_ok,
                    "retrieved_ok": item.retrieved_ok,
                    "all_ok": item.all_ok,
                }
                for item in self.items
            ],
            "all_valid": self.all_valid,
            "total": len(self.items),
            "valid_count": sum(1 for item in self.items if item.all_ok),
        }


def _find_chunk_by_file_and_symbol(
    file_path: str,
    symbol_name: str,
    symbol_table,
) -> object | None:
    """Find a chunk matching file and symbol name."""
    from src.symbol_table import SymbolTable

    if not isinstance(symbol_table, SymbolTable):
        return None

    # Try qualified name first
    result = symbol_table.resolve(symbol_name)
    if result is not None:
        for chunk_id in result.chunk_ids:
            chunk = symbol_table.get_chunk(chunk_id)
            if chunk and chunk.file_path == file_path:
                return chunk

    # Try simple name and tail match in the specific file
    simple_name = symbol_name.split(".")[-1] if "." in symbol_name else symbol_name
    file_chunks = symbol_table.get_file_chunks(file_path)
    for chunk in file_chunks:
        if (
            chunk.name == symbol_name
            or chunk.name == simple_name
            or chunk.qualified_name == symbol_name
            or chunk.qualified_name.endswith(f".{symbol_name}")
        ):
            return chunk

    return None


def validate_citations(
    response: dict,
    retrieved_chunk_ids: set[str],
    symbol_table,
    repo_files: set[str],
) -> CitationCheck:
    """Validate all citations in a generation response (§16).

    Checks each evidence item against real data:
      - file exists in repo
      - symbol exists in symbol table
      - line range is valid
      - chunk was actually retrieved (not hallucinated)
    """
    results: list[EvidenceCheck] = []

    evidence_list = response.get("evidence", [])
    if not evidence_list:
        return CitationCheck(items=[], all_valid=True)

    for ev in evidence_list:
        file_path = ev.get("file", "")
        symbol_name = ev.get("symbol", "")
        lines = ev.get("lines", [0, 0])

        # Check 1: File exists in repo
        file_ok = file_path in repo_files

        # Check 2: Symbol exists in symbol table
        simple_name = symbol_name.split(".")[-1] if "." in symbol_name else symbol_name
        symbol_ok = (
            symbol_table.resolve(symbol_name) is not None
            or symbol_table.resolve(simple_name) is not None
        ) if hasattr(symbol_table, 'resolve') else False

        # Check 3: Line range is valid within the chunk
        lines_ok = False
        retrieved_ok = False

        chunk = _find_chunk_by_file_and_symbol(file_path, symbol_name, symbol_table)
        if chunk is not None:
            if len(lines) >= 2:
                lines_ok = (
                    chunk.start_line <= lines[0] and
                    lines[1] <= chunk.end_line
                )
            # Check 4: Chunk was actually retrieved
            retrieved_ok = chunk.chunk_id in retrieved_chunk_ids

        results.append(EvidenceCheck(
            file_ok=file_ok,
            symbol_ok=symbol_ok,
            lines_ok=lines_ok,
            retrieved_ok=retrieved_ok,
        ))

    return CitationCheck(
        items=results,
        all_valid=all(r.all_ok for r in results),
    )
