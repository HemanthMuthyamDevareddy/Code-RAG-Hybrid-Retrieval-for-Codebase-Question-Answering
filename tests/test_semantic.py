"""Tests for src/retrieval/semantic.py — embed query live, vector search."""

import pytest
from unittest.mock import MagicMock

from src.chunker import CodeChunk
from src.symbol_table import SymbolTable
from src.vector_store import VectorSearchResult
from src.retrieval.semantic import semantic_search
from src.retrieval.lexical import ChunkResult


def _make_chunk(
    chunk_id: str,
    name: str,
    qualified_name: str,
    file_path: str = "src/module.py",
) -> CodeChunk:
    return CodeChunk(
        chunk_id=chunk_id,
        text=f"def {name}(): pass",
        raw_code=f"def {name}(): pass",
        node_type="function",
        name=name,
        qualified_name=qualified_name,
        file_path=file_path,
        start_line=1,
        end_line=5,
        parent_name=None,
        docstring=None,
        signature=f"{name}()",
        decorators=[],
        artifact_type="source",
    )


@pytest.fixture
def symbol_table():
    st = SymbolTable()
    st.register([
        _make_chunk("c1", "validate", "auth.validate", "src/auth.py"),
        _make_chunk("c2", "process", "api.process", "src/api.py"),
    ])
    return st


class TestSemanticSearch:
    def test_embeds_query_and_searches(self, symbol_table):
        """Query text should be embedded and used for vector search."""
        mock_embedder = MagicMock()
        mock_embedder.embed_query.return_value = [0.1, 0.2, 0.3]

        mock_vector_store = MagicMock()
        mock_vector_store.search.return_value = [
            VectorSearchResult(chunk_id="c1", score=0.95, payload={"name": "validate"}),
        ]

        results = semantic_search("how does validation work?", mock_embedder, mock_vector_store, symbol_table)

        mock_embedder.embed_query.assert_called_once_with("how does validation work?")
        mock_vector_store.search.assert_called_once()
        assert len(results) == 1
        assert results[0].chunk_id == "c1"
        assert results[0].score == 0.95
        assert results[0].source == "semantic"

    def test_top_k_passed_to_search(self, symbol_table):
        mock_embedder = MagicMock()
        mock_embedder.embed_query.return_value = [0.1]

        mock_vector_store = MagicMock()
        mock_vector_store.search.return_value = []

        semantic_search("query", mock_embedder, mock_vector_store, symbol_table, top_k=5)

        call_kwargs = mock_vector_store.search.call_args
        assert call_kwargs.kwargs["top_k"] == 5

    def test_file_path_filter_passed(self, symbol_table):
        mock_embedder = MagicMock()
        mock_embedder.embed_query.return_value = [0.1]

        mock_vector_store = MagicMock()
        mock_vector_store.search.return_value = []

        semantic_search(
            "query", mock_embedder, mock_vector_store, symbol_table,
            file_path_filter="src/auth.py",
        )

        call_kwargs = mock_vector_store.search.call_args
        assert call_kwargs.kwargs["file_path_filter"] == "src/auth.py"

    def test_chunk_resolved_via_symbol_table(self, symbol_table):
        """Results should be enriched from symbol table data."""
        mock_embedder = MagicMock()
        mock_embedder.embed_query.return_value = [0.1]

        mock_vector_store = MagicMock()
        mock_vector_store.search.return_value = [
            VectorSearchResult(chunk_id="c2", score=0.8, payload={}),
        ]

        results = semantic_search("query", mock_embedder, mock_vector_store, symbol_table)
        assert results[0].name == "process"
        assert results[0].qualified_name == "api.process"
        assert results[0].file_path == "src/api.py"

    def test_fallback_when_chunk_not_in_symbol_table(self, symbol_table):
        """Chunks not in symbol table should use payload data as fallback."""
        mock_embedder = MagicMock()
        mock_embedder.embed_query.return_value = [0.1]

        mock_vector_store = MagicMock()
        mock_vector_store.search.return_value = [
            VectorSearchResult(
                chunk_id="unknown_chunk",
                score=0.7,
                payload={
                    "name": "mystery_func",
                    "qualified_name": "mod.mystery_func",
                    "file_path": "src/mystery.py",
                    "node_type": "function",
                    "artifact_type": "source",
                    "start_line": 10,
                    "end_line": 20,
                },
            ),
        ]

        results = semantic_search("query", mock_embedder, mock_vector_store, symbol_table)
        assert len(results) == 1
        assert results[0].chunk_id == "unknown_chunk"
        assert results[0].name == "mystery_func"
        assert results[0].file_path == "src/mystery.py"
        assert results[0].text == ""  # Not available from symbol table

    def test_empty_search_results(self, symbol_table):
        mock_embedder = MagicMock()
        mock_embedder.embed_query.return_value = [0.1]

        mock_vector_store = MagicMock()
        mock_vector_store.search.return_value = []

        results = semantic_search("query", mock_embedder, mock_vector_store, symbol_table)
        assert results == []

    def test_multiple_results_ordering(self, symbol_table):
        """Results should preserve the order from vector search."""
        mock_embedder = MagicMock()
        mock_embedder.embed_query.return_value = [0.1]

        mock_vector_store = MagicMock()
        mock_vector_store.search.return_value = [
            VectorSearchResult(chunk_id="c1", score=0.95, payload={}),
            VectorSearchResult(chunk_id="c2", score=0.80, payload={}),
        ]

        results = semantic_search("query", mock_embedder, mock_vector_store, symbol_table)
        assert len(results) == 2
        assert results[0].chunk_id == "c1"
        assert results[1].chunk_id == "c2"
        assert results[0].score > results[1].score

    def test_no_file_filter_default(self, symbol_table):
        """Without file_path_filter, None should be passed to vector store."""
        mock_embedder = MagicMock()
        mock_embedder.embed_query.return_value = [0.1]

        mock_vector_store = MagicMock()
        mock_vector_store.search.return_value = []

        semantic_search("query", mock_embedder, mock_vector_store, symbol_table)

        call_kwargs = mock_vector_store.search.call_args
        assert call_kwargs.kwargs["file_path_filter"] is None
