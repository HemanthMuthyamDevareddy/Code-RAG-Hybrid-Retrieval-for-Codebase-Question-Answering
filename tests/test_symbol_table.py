"""Tests for src/symbol_table.py — symbol resolution with confidence levels."""

import pytest

from src.chunker import CodeChunk
from src.symbol_table import (
    SymbolTable,
    ResolutionResult,
    pick_best_guess,
    confidence_score,
)


def _make_chunk(
    chunk_id: str,
    name: str,
    qualified_name: str,
    file_path: str = "src/module.py",
    parent_name: str | None = None,
) -> CodeChunk:
    return CodeChunk(
        chunk_id=chunk_id,
        text="",
        raw_code=f"def {name}(): pass",
        node_type="method" if parent_name else "function",
        name=name,
        qualified_name=qualified_name,
        file_path=file_path,
        start_line=1,
        end_line=1,
        parent_name=parent_name,
        docstring=None,
        signature=f"{name}()",
        decorators=[],
        artifact_type="source",
    )


@pytest.fixture
def symbol_table():
    st = SymbolTable()
    chunks = [
        _make_chunk("c1", "validate_input", "auth.validate_input", "src/auth.py"),
        _make_chunk("c2", "validate_output", "api.validate_output", "src/api.py"),
        _make_chunk("c3", "process", "auth.UserService.process", "src/auth.py", "UserService"),
        _make_chunk("c4", "process", "api.Handler.process", "src/api.py", "Handler"),
        _make_chunk("c5", "get", "utils.get", "src/utils.py"),
        _make_chunk("c6", "get", "db.get", "src/db.py"),
        _make_chunk("c7", "get", "cache.get", "src/cache.py"),
        _make_chunk("c8", "get", "api.get", "src/api.py"),
    ]
    st.register(chunks)
    return st


class TestResolve:
    def test_exact_qualified(self, symbol_table):
        """§5 rule 1: exact qualified match → exact, 1 result."""
        result = symbol_table.resolve("auth.validate_input")
        assert result is not None
        assert result.confidence == "exact"
        assert result.chunk_ids == ["c1"]

    def test_exact_simple_unique(self, symbol_table):
        """§5 rule 2: exact simple-name match, unique → exact, 1 result."""
        result = symbol_table.resolve("validate_input")
        assert result is not None
        assert result.confidence == "exact"
        assert result.chunk_ids == ["c1"]

    def test_ambiguous(self, symbol_table):
        """§5 rule 3: exact simple-name, 2-3 candidates → ambiguous."""
        result = symbol_table.resolve("process")
        assert result is not None
        assert result.confidence == "ambiguous"
        assert len(result.chunk_ids) == 2
        assert set(result.chunk_ids) == {"c3", "c4"}

    def test_noisy(self, symbol_table):
        """§5 rule 4: exact simple-name, >3 candidates → noisy."""
        result = symbol_table.resolve("get")
        assert result is not None
        assert result.confidence == "noisy"
        assert len(result.chunk_ids) == 4

    def test_no_match(self, symbol_table):
        """§5 rule 5: no match → None."""
        result = symbol_table.resolve("nonexistent_function")
        assert result is None


class TestRegistration:
    def test_file_index(self, symbol_table):
        file_chunks = symbol_table.get_file_chunks("src/auth.py")
        assert len(file_chunks) == 2

    def test_get_all_files(self, symbol_table):
        files = symbol_table.get_all_files()
        assert "src/auth.py" in files
        assert "src/api.py" in files

    def test_get_chunk(self, symbol_table):
        chunk = symbol_table.get_chunk("c1")
        assert chunk is not None
        assert chunk.name == "validate_input"

    def test_get_nonexistent_chunk(self, symbol_table):
        assert symbol_table.get_chunk("nonexistent") is None


class TestClear:
    def test_clear(self, symbol_table):
        symbol_table.clear()
        assert symbol_table.resolve("validate_input") is None
        assert len(symbol_table.simple_names) == 0
        assert len(symbol_table.qualified_names) == 0


class TestPickBestGuess:
    def test_same_class_preferred(self, symbol_table):
        best = pick_best_guess("src/auth.py", "UserService", ["c3", "c4"], symbol_table)
        assert best == "c3"  # Same class: UserService

    def test_same_file_preferred(self, symbol_table):
        best = pick_best_guess("src/api.py", None, ["c3", "c4"], symbol_table)
        assert best == "c4"  # Same file: api.py


class TestConfidenceScore:
    def test_same_class(self, symbol_table):
        chunk = symbol_table.get_chunk("c3")
        score = confidence_score("src/auth.py", "UserService", chunk)
        assert score == 0.8

    def test_same_file(self, symbol_table):
        chunk = symbol_table.get_chunk("c3")
        score = confidence_score("src/auth.py", None, chunk)
        assert score == 0.6

    def test_different_file(self, symbol_table):
        chunk = symbol_table.get_chunk("c3")
        score = confidence_score("src/other.py", None, chunk)
        assert score == 0.4
