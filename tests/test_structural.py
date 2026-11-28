"""Tests for src/retrieval/structural.py — Neo4j graph traversal retrieval."""

import pytest
from unittest.mock import MagicMock

from src.chunker import CodeChunk
from src.symbol_table import SymbolTable
from src.retrieval.structural import structural_search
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
        _make_chunk("c3", "helper", "utils.helper", "src/utils.py"),
    ])
    return st


class TestStructuralSearchNoTarget:
    def test_no_target_symbol(self, symbol_table):
        """No target symbol → empty results."""
        mock_graph = MagicMock()
        results = structural_search(None, "both", mock_graph, symbol_table)
        assert results == []

    def test_empty_target_symbol(self, symbol_table):
        mock_graph = MagicMock()
        results = structural_search("", "both", mock_graph, symbol_table)
        assert results == []

    def test_unresolvable_target(self, symbol_table):
        """Symbol not in table → empty results."""
        mock_graph = MagicMock()
        results = structural_search("nonexistent_func", "both", mock_graph, symbol_table)
        assert results == []


class TestStructuralSearchTarget:
    def test_target_included_with_score_1(self, symbol_table):
        """The target symbol itself should always be included with score 1.0."""
        mock_graph = MagicMock()
        mock_graph.get_callers.return_value = []
        mock_graph.get_callees.return_value = []

        results = structural_search("validate", "both", mock_graph, symbol_table)
        assert len(results) == 1
        assert results[0].chunk_id == "c1"
        assert results[0].score == 1.0
        assert results[0].source == "structural"


class TestStructuralSearchDirection:
    def test_incoming_fetches_callers(self, symbol_table):
        mock_graph = MagicMock()
        mock_graph.get_callers.return_value = [
            {"id": "c2", "name": "process", "qualified_name": "api.process", "file_path": "src/api.py"},
        ]
        mock_graph.get_callees.return_value = []

        results = structural_search("validate", "incoming", mock_graph, symbol_table)
        assert len(results) == 2  # target + caller
        ids = {r.chunk_id for r in results}
        assert "c1" in ids  # target
        assert "c2" in ids  # caller
        # Callers should have score 0.8
        caller = next(r for r in results if r.chunk_id == "c2")
        assert caller.score == 0.8

        mock_graph.get_callers.assert_called_once()
        mock_graph.get_callees.assert_not_called()

    def test_outgoing_fetches_callees(self, symbol_table):
        mock_graph = MagicMock()
        mock_graph.get_callers.return_value = []
        mock_graph.get_callees.return_value = [
            {"id": "c3", "name": "helper", "qualified_name": "utils.helper", "file_path": "src/utils.py"},
        ]

        results = structural_search("validate", "outgoing", mock_graph, symbol_table)
        ids = {r.chunk_id for r in results}
        assert "c1" in ids  # target
        assert "c3" in ids  # callee
        # Callees should have score 0.7
        callee = next(r for r in results if r.chunk_id == "c3")
        assert callee.score == 0.7

        mock_graph.get_callers.assert_not_called()
        mock_graph.get_callees.assert_called_once()

    def test_both_fetches_callers_and_callees(self, symbol_table):
        mock_graph = MagicMock()
        mock_graph.get_callers.return_value = [
            {"id": "c2", "name": "process"},
        ]
        mock_graph.get_callees.return_value = [
            {"id": "c3", "name": "helper"},
        ]

        results = structural_search("validate", "both", mock_graph, symbol_table)
        ids = {r.chunk_id for r in results}
        assert "c1" in ids  # target
        assert "c2" in ids  # caller
        assert "c3" in ids  # callee
        assert len(results) == 3

    def test_none_direction_defaults_to_both(self, symbol_table):
        """None direction should default to 'both'."""
        mock_graph = MagicMock()
        mock_graph.get_callers.return_value = [{"id": "c2"}]
        mock_graph.get_callees.return_value = [{"id": "c3"}]

        results = structural_search("validate", None, mock_graph, symbol_table)
        ids = {r.chunk_id for r in results}
        assert "c2" in ids
        assert "c3" in ids


class TestStructuralSearchDedup:
    def test_dedup_across_callers_and_callees(self, symbol_table):
        """If same chunk appears as both caller and callee, include only once."""
        mock_graph = MagicMock()
        mock_graph.get_callers.return_value = [{"id": "c2"}]
        mock_graph.get_callees.return_value = [{"id": "c2"}]  # Same chunk

        results = structural_search("validate", "both", mock_graph, symbol_table)
        ids = [r.chunk_id for r in results]
        assert ids.count("c2") == 1

    def test_target_not_duplicated_in_callers(self, symbol_table):
        """If target appears in callers list, it should not be added twice."""
        mock_graph = MagicMock()
        mock_graph.get_callers.return_value = [
            {"id": "c1"},  # target appears as its own caller
            {"id": "c2"},
        ]
        mock_graph.get_callees.return_value = []

        results = structural_search("validate", "incoming", mock_graph, symbol_table)
        ids = [r.chunk_id for r in results]
        assert ids.count("c1") == 1


class TestStructuralSearchMaxHops:
    def test_max_hops_passed(self, symbol_table):
        mock_graph = MagicMock()
        mock_graph.get_callers.return_value = []
        mock_graph.get_callees.return_value = []

        structural_search("validate", "both", mock_graph, symbol_table, max_hops=1)
        mock_graph.get_callers.assert_called_with("auth.validate", max_hops=1)
        mock_graph.get_callees.assert_called_with("auth.validate", max_hops=1)

    def test_graph_neighbor_not_in_symbol_table(self, symbol_table):
        """Graph returns a chunk ID not in symbol table — should be skipped."""
        mock_graph = MagicMock()
        mock_graph.get_callers.return_value = [
            {"id": "unknown_chunk"},
        ]
        mock_graph.get_callees.return_value = []

        results = structural_search("validate", "incoming", mock_graph, symbol_table)
        # Only the target itself should be in results
        assert len(results) == 1
        assert results[0].chunk_id == "c1"

    def test_graph_returns_no_id(self, symbol_table):
        """Graph returns a record without 'id' key — should be skipped."""
        mock_graph = MagicMock()
        mock_graph.get_callers.return_value = [
            {"name": "process", "qualified_name": "api.process"},  # no "id" key
        ]
        mock_graph.get_callees.return_value = []

        results = structural_search("validate", "incoming", mock_graph, symbol_table)
        assert len(results) == 1  # only target
