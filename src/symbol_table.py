"""Symbol Table — in-memory index for fast lexical lookup (§5, §7).

Provides resolve() with confidence levels:
  1. exact qualified match → confidence: exact, 1 result
  2. exact simple-name match, unique → confidence: exact, 1 result
  3. exact simple-name match, 2-3 candidates → confidence: ambiguous, N results
  4. exact simple-name match, >3 candidates → confidence: noisy, treat as no match
  5. no match → None
"""

from __future__ import annotations

from dataclasses import dataclass, field

from src.chunker import CodeChunk


@dataclass
class ResolutionResult:
    """Result of a symbol table lookup."""
    confidence: str  # "exact" | "ambiguous" | "noisy"
    chunk_ids: list[str]


class SymbolTable:
    """In-memory symbol lookup table.

    Three indices:
      - simple_names: name → [chunk_id, ...]
      - qualified_names: qualified_name → chunk_id
      - file_index: file_path → [chunk_id, ...]
    """

    def __init__(self) -> None:
        self.simple_names: dict[str, list[str]] = {}
        self.qualified_names: dict[str, str] = {}
        self.file_index: dict[str, list[str]] = {}
        self._chunks: dict[str, CodeChunk] = {}

    def register(self, chunks: list[CodeChunk]) -> None:
        """Register a batch of chunks into all three indices."""
        for chunk in chunks:
            self._chunks[chunk.chunk_id] = chunk

            # Simple name index
            if chunk.name not in self.simple_names:
                self.simple_names[chunk.name] = []
            if chunk.chunk_id not in self.simple_names[chunk.name]:
                self.simple_names[chunk.name].append(chunk.chunk_id)

            # Qualified name index
            self.qualified_names[chunk.qualified_name] = chunk.chunk_id

            # File index
            if chunk.file_path not in self.file_index:
                self.file_index[chunk.file_path] = []
            if chunk.chunk_id not in self.file_index[chunk.file_path]:
                self.file_index[chunk.file_path].append(chunk.chunk_id)

    def resolve(self, name: str) -> ResolutionResult | None:
        """Resolve a symbol name to chunk IDs with confidence.

        Resolution order (§5):
          1. Exact qualified match (module.Class.method) → exact, 1 result
          2. Exact simple-name match, unique in repo → exact, 1 result
          3. Exact simple-name match, 2-3 candidates → ambiguous, N results
          4. Exact simple-name match, >3 candidates → noisy, treat as no match
          5. No match → None
        """
        # 1. Exact qualified match
        if name in self.qualified_names:
            return ResolutionResult(
                confidence="exact",
                chunk_ids=[self.qualified_names[name]],
            )

        # 1b. Partial qualified match (e.g. Class.method matching module.Class.method)
        if "." in name:
            matches = [cid for qname, cid in self.qualified_names.items() if qname.endswith(f".{name}")]
            if len(matches) == 1:
                return ResolutionResult(confidence="exact", chunk_ids=matches)
            elif 1 < len(matches) <= 3:
                return ResolutionResult(confidence="ambiguous", chunk_ids=matches)
            elif len(matches) > 3:
                return ResolutionResult(confidence="noisy", chunk_ids=matches)

        # 2-4. Simple name match
        if name in self.simple_names:
            ids = self.simple_names[name]
            if len(ids) == 1:
                # Unique match
                return ResolutionResult(confidence="exact", chunk_ids=ids)
            elif len(ids) <= 3:
                # Ambiguous — 2-3 candidates
                return ResolutionResult(confidence="ambiguous", chunk_ids=list(ids))
            else:
                # Noisy — too many candidates, treat as no match for lexical
                return ResolutionResult(confidence="noisy", chunk_ids=list(ids))

        # 5. No match
        return None

    def get_chunk(self, chunk_id: str) -> CodeChunk | None:
        """Retrieve a chunk by its ID."""
        return self._chunks.get(chunk_id)

    def get_all_chunks(self) -> list[CodeChunk]:
        """Return all registered chunks."""
        return list(self._chunks.values())

    def get_file_chunks(self, file_path: str) -> list[CodeChunk]:
        """Return all chunks in a specific file."""
        ids = self.file_index.get(file_path, [])
        return [self._chunks[cid] for cid in ids if cid in self._chunks]

    def get_all_files(self) -> set[str]:
        """Return the set of all indexed file paths."""
        return set(self.file_index.keys())

    def remove_file(self, file_path: str) -> list[str]:
        """Remove all chunks associated with a file path. Returns list of removed chunk_ids."""
        chunk_ids = self.file_index.pop(file_path, [])
        removed_ids = []
        for cid in chunk_ids:
            chunk = self._chunks.pop(cid, None)
            if chunk:
                removed_ids.append(cid)
                if chunk.name in self.simple_names:
                    self.simple_names[chunk.name] = [
                        x for x in self.simple_names[chunk.name] if x != cid
                    ]
                    if not self.simple_names[chunk.name]:
                        del self.simple_names[chunk.name]
                self.qualified_names.pop(chunk.qualified_name, None)
        return removed_ids

    def clear(self) -> None:
        """Clear all indices."""
        self.simple_names.clear()
        self.qualified_names.clear()
        self.file_index.clear()
        self._chunks.clear()


def pick_best_guess(
    caller_file: str,
    caller_class: str | None,
    candidate_ids: list[str],
    symbol_table: SymbolTable,
) -> str:
    """Pick the best candidate among 2-3 ambiguous matches (§7).

    Preference order: same class as caller, then same file, then same module.
    """
    best_id = candidate_ids[0]
    best_score = 0

    for cid in candidate_ids:
        chunk = symbol_table.get_chunk(cid)
        if chunk is None:
            continue
        score = 0
        # Same class
        if caller_class and chunk.parent_name == caller_class:
            score = 3
        # Same file
        elif chunk.file_path == caller_file:
            score = 2
        # Same module (first part of qualified name)
        elif chunk.qualified_name.split(".")[0] == caller_file.split("/")[-1].replace(".py", ""):
            score = 1

        if score > best_score:
            best_score = score
            best_id = cid

    return best_id


def confidence_score(
    caller_file: str,
    caller_class: str | None,
    best_chunk: CodeChunk,
) -> float:
    """Compute confidence for an inferred resolution (§7).

    same class=0.8, same file=0.6, same module=0.4
    """
    if caller_class and best_chunk.parent_name == caller_class:
        return 0.8
    if best_chunk.file_path == caller_file:
        return 0.6
    return 0.4
