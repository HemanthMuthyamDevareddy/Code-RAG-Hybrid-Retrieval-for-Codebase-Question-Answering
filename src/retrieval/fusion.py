"""Reciprocal Rank Fusion — always on, free (§12).

Combines however many ranked lists came back (1, 2, or 3) into one ranking.
Pure math, no model call, no extra cost.
"""

from __future__ import annotations

from src.retrieval.lexical import ChunkResult


def reciprocal_rank_fusion(
    result_lists: list[list[ChunkResult]],
    k: int = 60,
) -> list[ChunkResult]:
    """Combine ranked lists using RRF (§12).

    Args:
        result_lists: List of ranked result lists from active strategies.
        k: RRF parameter (default 60).

    Returns:
        Single ranked list of ChunkResults, sorted by fused score descending.
    """
    scores: dict[str, float] = {}
    chunk_map: dict[str, ChunkResult] = {}

    for results in result_lists:
        for rank, r in enumerate(results):
            scores[r.chunk_id] = scores.get(r.chunk_id, 0.0) + 1.0 / (k + rank + 1)
            # Keep the first (highest-quality) version of each chunk
            if r.chunk_id not in chunk_map:
                chunk_map[r.chunk_id] = r

    # Sort by fused score descending
    sorted_ids = sorted(scores.keys(), key=lambda cid: -scores[cid])

    # Build result list with updated scores
    fused = []
    for cid in sorted_ids:
        result = chunk_map[cid]
        # Update score to the fused score
        fused.append(ChunkResult(
            chunk_id=result.chunk_id,
            text=result.text,
            score=scores[cid],
            source=result.source,
            name=result.name,
            qualified_name=result.qualified_name,
            file_path=result.file_path,
            node_type=result.node_type,
            artifact_type=result.artifact_type,
            start_line=result.start_line,
            end_line=result.end_line,
            parent_name=result.parent_name,
        ))

    return fused
