"""Semantic retrieval — embed query live, Qdrant top-k search (§11).

Embeds only the user query at query time (one small embedding call).
The repo's chunks were embedded once at ingestion.
"""

from __future__ import annotations

from src.embedders import Embedder
from src.vector_store import VectorStore
from src.symbol_table import SymbolTable
from src.retrieval.lexical import ChunkResult, chunk_to_result


def semantic_search(
    query: str,
    embedder: Embedder,
    vector_store: VectorStore,
    symbol_table: SymbolTable,
    top_k: int = 10,
    file_path_filter: str | None = None,
) -> list[ChunkResult]:
    """Embed query live and search Qdrant for top-k similar chunks (§11).

    Only the user's query text is embedded live — one small embedding call.
    """
    # Embed the query
    query_vector = embedder.embed_query(query)

    # Search Qdrant
    search_results = vector_store.search(
        query_vector=query_vector,
        top_k=top_k,
        file_path_filter=file_path_filter,
    )

    # Convert to ChunkResults
    results: list[ChunkResult] = []
    for sr in search_results:
        chunk = symbol_table.get_chunk(sr.chunk_id)
        if chunk is not None:
            results.append(chunk_to_result(chunk, sr.score, "semantic"))
        else:
            # Chunk not in symbol table — build from payload
            results.append(ChunkResult(
                chunk_id=sr.chunk_id,
                text=sr.payload.get("text", ""),
                score=sr.score,
                source="semantic",
                name=sr.payload.get("name", ""),
                qualified_name=sr.payload.get("qualified_name", ""),
                file_path=sr.payload.get("file_path", ""),
                node_type=sr.payload.get("node_type", ""),
                artifact_type=sr.payload.get("artifact_type", ""),
                start_line=sr.payload.get("start_line", 0),
                end_line=sr.payload.get("end_line", 0),
            ))

    return results
