"""Tests for src/retrieval/lexical.py — direct symbol table lookup retrieval."""

import pytest

from src.chunker import CodeChunk
from src.symbol_table import SymbolTable
from src.retrieval.lexical import lexical_search, chunk_to_result, ChunkResult


def _make_chunk(
    chunk_id: str,
    name: str,
    qualified_name: str,
    file_path: str = "src/module.py",
    parent_name: str | None = None,
) -> CodeChunk:
    return CodeChunk(
        chunk_id=chunk_id,
        text=f"def {name}(): pass",
        raw_code=f"def {name}(): pass",
        node_type="method" if parent_name else "function",
        name=name,
        qualified_name=qualified_name,
        file_path=file_path,
        start_line=1,
        end_line=5,
        parent_name=parent_name,
        docstring=f"Docstring for {name}",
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
        _make_chunk("c3", "process", "worker.process", "src/worker.py"),
        _make_chunk("c4", "get", "a.get", "src/a.py"),
        _make_chunk("c5", "get", "b.get", "src/b.py"),
        _make_chunk("c6", "get", "c.get", "src/c.py"),
        _make_chunk("c7", "get", "d.get", "src/d.py"),
    ])
    return st


class TestLexicalSearch:
    def test_exact_match_score_1_0(self, symbol_table):
        """Unique symbol name → exact match → score 1.0."""
        results = lexical_search(["validate"], symbol_table)
        assert len(results) == 1
        assert results[0].chunk_id == "c1"
        assert results[0].score == 1.0
        assert results[0].source == "lexical"

    def test_ambiguous_match_score_0_7(self, symbol_table):
        """2-3 candidates → ambiguous → score 0.7."""
        results = lexical_search(["process"], symbol_table)
        assert len(results) == 2
        assert all(r.score == 0.7 for r in results)
        assert {r.chunk_id for r in results} == {"c2", "c3"}

    def test_noisy_match_excluded(self, symbol_table):
        """4+ candidates (noisy) → excluded from lexical results."""
        results = lexical_search(["get"], symbol_table)
        assert len(results) == 0

    def test_no_match_returns_empty(self, symbol_table):
        results = lexical_search(["nonexistent_func"], symbol_table)
        assert results == []

    def test_multiple_symbol_hits(self, symbol_table):
        """Multiple symbol names in a single query."""
        results = lexical_search(["validate", "process"], symbol_table)
        assert len(results) == 3  # 1 validate + 2 process
        ids = {r.chunk_id for r in results}
        assert "c1" in ids  # validate
        assert "c2" in ids  # process (api)
        assert "c3" in ids  # process (worker)

    def test_deduplication_across_hits(self, symbol_table):
        """Same symbol mentioned twice should not duplicate results."""
        results = lexical_search(["validate", "validate"], symbol_table)
        assert len(results) == 1

    def test_empty_symbol_hits(self, symbol_table):
        results = lexical_search([], symbol_table)
        assert results == []

    def test_qualified_name_match(self, symbol_table):
        """Qualified name should resolve via symbol table."""
        results = lexical_search(["auth.validate"], symbol_table)
        assert len(results) == 1
        assert results[0].chunk_id == "c1"
        assert results[0].score == 1.0


class TestChunkToResult:
    def test_field_mapping(self):
        chunk = _make_chunk("c1", "foo", "mod.foo", "src/mod.py", parent_name="MyClass")
        result = chunk_to_result(chunk, 0.85, "lexical")

        assert isinstance(result, ChunkResult)
        assert result.chunk_id == "c1"
        assert result.text == chunk.text
        assert result.score == 0.85
        assert result.source == "lexical"
        assert result.name == "foo"
        assert result.qualified_name == "mod.foo"
        assert result.file_path == "src/mod.py"
        assert result.node_type == "method"
        assert result.artifact_type == "source"
        assert result.start_line == 1
        assert result.end_line == 5
        assert result.parent_name == "MyClass"

    def test_function_without_parent(self):
        chunk = _make_chunk("c1", "bar", "mod.bar", "src/mod.py")
        result = chunk_to_result(chunk, 1.0, "semantic")
        assert result.parent_name is None
        assert result.node_type == "function"
        assert result.source == "semantic"
