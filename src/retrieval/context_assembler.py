"""Context assembler — hierarchy-aware (§14).

Groups chunks using CONTAINS hierarchy from Neo4j:
file → class → function. Enforces token budget, never truncates
mid-function.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass, field

from src.config import ContextAssemblyConfig
from src.graph_store import GraphStore
from src.retrieval.lexical import ChunkResult

logger = logging.getLogger(__name__)


@dataclass
class AssembledContext:
    """The assembled context ready for generation."""
    chunks: list[ChunkResult]
    chunk_ids: set[str]
    rendered_text: str
    total_tokens: int


def _estimate_tokens(text: str) -> int:
    """Rough token estimate: ~4 chars per token."""
    return len(text) // 4


def _render_chunk(chunk: ChunkResult) -> str:
    """Render a chunk for the generation prompt."""
    lines = [
        f"--- {chunk.file_path} :: {chunk.qualified_name} "
        f"(L{chunk.start_line}-{chunk.end_line}) [{chunk.artifact_type}] ---",
    ]
    if chunk.text:
        lines.append(chunk.text)
    lines.append("")
    return "\n".join(lines)


def assemble_context(
    ranked_chunks: list[ChunkResult],
    graph_store: GraphStore | None,
    cfg: ContextAssemblyConfig,
    target_symbol_chunk_id: str | None = None,
) -> AssembledContext:
    """Assemble context from ranked chunks (§14).

    Priority ordering:
      a. Target symbol's own chunk (if router resolved one) — first
      b. Its direct CONTAINS parent/siblings (class context)
      c. Direct graph neighbors (callers/callees, from structural results)
      d. Other ranked chunks (source, weighted by artifact_type)
      e. Related tests (artifact_type=test) — after source code
      f. Remaining background, only if budget allows

    Rules:
      - Deduplicate by chunk_id
      - Group by file → class → function if hierarchy_aware
      - Never truncate a chunk mid-function — drop the whole chunk
      - Enforce token_budget greedily
    """
    # 1. Deduplicate
    seen: set[str] = set()
    unique_chunks: list[ChunkResult] = []
    for c in ranked_chunks:
        if c.chunk_id not in seen:
            seen.add(c.chunk_id)
            unique_chunks.append(c)

    # 2. Bucket by priority
    target_chunks: list[ChunkResult] = []
    context_chunks: list[ChunkResult] = []
    source_chunks: list[ChunkResult] = []
    test_chunks: list[ChunkResult] = []

    for c in unique_chunks:
        if target_symbol_chunk_id and c.chunk_id == target_symbol_chunk_id:
            target_chunks.append(c)
        elif c.artifact_type == "test":
            test_chunks.append(c)
        elif c.source == "structural":
            context_chunks.append(c)
        else:
            source_chunks.append(c)

    # 3. Group by hierarchy if enabled
    if cfg.hierarchy_aware:
        source_chunks = _group_by_hierarchy(source_chunks)

    # 4. Build ordered list
    ordered: list[ChunkResult] = []
    ordered.extend(target_chunks)         # a. target symbol first
    ordered.extend(context_chunks)        # b+c. structural/class context
    ordered.extend(source_chunks)         # d. other source chunks

    # e. tests after source
    if cfg.include_tests:
        if cfg.test_priority == "after_source":
            ordered.extend(test_chunks)
        else:
            ordered.extend(test_chunks)

    # 5. Enforce token budget — drop whole chunks, never truncate
    budget = cfg.token_budget
    used = 0
    final_chunks: list[ChunkResult] = []

    for c in ordered:
        chunk_text = _render_chunk(c)
        chunk_tokens = _estimate_tokens(chunk_text)
        if used + chunk_tokens <= budget:
            final_chunks.append(c)
            used += chunk_tokens
        else:
            # Budget exceeded — stop adding
            break

    # 6. Render the final context
    rendered_parts = [_render_chunk(c) for c in final_chunks]
    rendered_text = "\n".join(rendered_parts)

    return AssembledContext(
        chunks=final_chunks,
        chunk_ids={c.chunk_id for c in final_chunks},
        rendered_text=rendered_text,
        total_tokens=_estimate_tokens(rendered_text),
    )


def _group_by_hierarchy(chunks: list[ChunkResult]) -> list[ChunkResult]:
    """Group chunks by file → class → function.

    Chunks from the same class are kept adjacent, not scattered by score.
    """
    # Group by file, then by parent class
    file_groups: dict[str, dict[str | None, list[ChunkResult]]] = defaultdict(
        lambda: defaultdict(list)
    )

    for c in chunks:
        file_groups[c.file_path][c.parent_name].append(c)

    # Rebuild: for each file, emit class-grouped chunks
    result: list[ChunkResult] = []
    for file_path in sorted(file_groups.keys()):
        class_groups = file_groups[file_path]
        # Functions with no parent class first
        if None in class_groups:
            result.extend(class_groups[None])
        # Then each class group (only non-None keys)
        for class_name in sorted(k for k in class_groups if k is not None):
            result.extend(class_groups[class_name])

    return result
