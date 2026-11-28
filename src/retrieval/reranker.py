"""Optional cross-encoder reranker — local, CPU, config-toggled (§13).

Uses sentence-transformers cross-encoder for pairwise scoring.
Only runs if retrieval.reranker.enabled is true in config.
"""

from __future__ import annotations

import logging

from src.config import RerankerConfig
from src.retrieval.lexical import ChunkResult

logger = logging.getLogger(__name__)

# Module-level cache for the cross-encoder model
_cross_encoder = None


def _load_cross_encoder(model_name: str):
    """Load and cache the cross-encoder model."""
    global _cross_encoder
    if _cross_encoder is None:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Loading cross-encoder: {model_name} on {device}")
        from sentence_transformers import CrossEncoder
        try:
            _cross_encoder = CrossEncoder(model_name, device=device, local_files_only=True)
        except Exception:
            _cross_encoder = CrossEncoder(model_name, device=device)
    return _cross_encoder


def rerank(
    query: str,
    fused_results: list[ChunkResult],
    cfg: RerankerConfig,
) -> list[ChunkResult]:
    """Rerank fused results using a cross-encoder (§13).

    If reranker is disabled, returns the top_n_out results without reranking.
    If enabled, scores all top_n_in candidates and returns top_n_out.
    """
    if not cfg.enabled:
        return fused_results[:cfg.top_n_out]

    # Take top_n_in candidates
    candidates = fused_results[:cfg.top_n_in]
    if not candidates:
        return []

    try:
        model = _load_cross_encoder(cfg.model)
        pairs = [(query, c.text) for c in candidates]
        scores = model.predict(pairs)

        # Sort by reranker score descending
        reranked = sorted(
            zip(candidates, scores),
            key=lambda x: -x[1],
        )

        results = []
        for chunk, score in reranked[:cfg.top_n_out]:
            results.append(ChunkResult(
                chunk_id=chunk.chunk_id,
                text=chunk.text,
                score=float(score),
                source=chunk.source,
                name=chunk.name,
                qualified_name=chunk.qualified_name,
                file_path=chunk.file_path,
                node_type=chunk.node_type,
                artifact_type=chunk.artifact_type,
                start_line=chunk.start_line,
                end_line=chunk.end_line,
                parent_name=chunk.parent_name,
            ))
        return results

    except Exception as e:
        logger.warning(f"Reranker failed: {e}. Returning top results without reranking.")
        return fused_results[:cfg.top_n_out]
