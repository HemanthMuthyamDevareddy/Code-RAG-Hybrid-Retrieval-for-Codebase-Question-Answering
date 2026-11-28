"""Tests for src/retrieval/candidate_extraction.py — query-time candidate extraction."""

import pytest

from src.symbol_table import SymbolTable
from src.chunker import CodeChunk
from src.retrieval.candidate_extraction import (
    tokenize,
    detect_file_path,
    extract_candidates,
    Candidates,
)


def _make_chunk(
    chunk_id: str,
    name: str,
    qualified_name: str,
    file_path: str,
) -> CodeChunk:
    return CodeChunk(
        chunk_id=chunk_id,
        text="",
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
        _make_chunk("c1", "validate_input", "auth.validate_input", "src/auth.py"),
        _make_chunk("c2", "process_request", "api.process_request", "src/api.py"),
        _make_chunk("c3", "connect_db", "db.connect_db", "src/db/connection.py"),
    ])
    return st


class TestTokenize:
    def test_basic_split(self):
        tokens = tokenize("what does validate_input do?")
        assert "what" in tokens
        assert "does" in tokens
        assert "validate_input" in tokens
        assert "do" in tokens

    def test_strips_punctuation(self):
        tokens = tokenize("'hello', (world)")
        assert "hello" in tokens
        assert "world" in tokens

    def test_preserves_dots(self):
        """Dots should be preserved for qualified names."""
        tokens = tokenize("find auth.validate_input")
        assert "auth.validate_input" in tokens

    def test_preserves_underscores(self):
        tokens = tokenize("find my_function_name")
        assert "my_function_name" in tokens

    def test_empty_string(self):
        tokens = tokenize("")
        assert tokens == []

    def test_only_punctuation(self):
        tokens = tokenize("??? !!! ,,, ;")
        assert tokens == []

    def test_file_path_token(self):
        tokens = tokenize("show me src/auth.py")
        assert "src/auth.py" in tokens

    def test_multiple_spaces(self):
        tokens = tokenize("  hello   world  ")
        assert tokens == ["hello", "world"]


class TestDetectFilePath:
    def test_direct_match(self):
        file_index = {"src/auth.py": ["c1"]}
        assert detect_file_path("show src/auth.py", file_index) == "src/auth.py"

    def test_suffix_match(self):
        """Token ending with .py should fuzzy-match against file index."""
        file_index = {"src/package/auth.py": ["c1"]}
        assert detect_file_path("show auth.py", file_index) == "src/package/auth.py"

    def test_no_match(self):
        file_index = {"src/auth.py": ["c1"]}
        assert detect_file_path("how does auth work?", file_index) is None

    def test_slash_in_token(self):
        file_index = {"src/auth.py": ["c1"]}
        assert detect_file_path("look at src/auth.py", file_index) == "src/auth.py"

    def test_empty_file_index(self):
        assert detect_file_path("src/auth.py", {}) is None

    def test_empty_query(self):
        file_index = {"src/auth.py": ["c1"]}
        assert detect_file_path("", file_index) is None

    def test_multiple_files_first_match(self):
        file_index = {"src/auth.py": ["c1"], "src/api.py": ["c2"]}
        result = detect_file_path("show src/auth.py", file_index)
        assert result == "src/auth.py"


class TestExtractCandidates:
    def test_finds_symbol_hits(self, symbol_table):
        result = extract_candidates(
            "what does validate_input do?",
            symbol_table,
            symbol_table.file_index,
        )
        assert isinstance(result, Candidates)
        assert "validate_input" in result.symbol_hits

    def test_no_symbol_hits(self, symbol_table):
        result = extract_candidates(
            "how does the authentication flow work?",
            symbol_table,
            symbol_table.file_index,
        )
        assert result.symbol_hits == []

    def test_multiple_symbol_hits(self, symbol_table):
        result = extract_candidates(
            "validate_input and process_request",
            symbol_table,
            symbol_table.file_index,
        )
        assert "validate_input" in result.symbol_hits
        assert "process_request" in result.symbol_hits

    def test_path_scope_detected(self, symbol_table):
        result = extract_candidates(
            "show me src/auth.py",
            symbol_table,
            symbol_table.file_index,
        )
        assert result.path_scope == "src/auth.py"

    def test_path_scope_none_when_no_path(self, symbol_table):
        result = extract_candidates(
            "what does validate_input do?",
            symbol_table,
            symbol_table.file_index,
        )
        assert result.path_scope is None

    def test_both_symbol_and_path(self, symbol_table):
        result = extract_candidates(
            "validate_input in src/auth.py",
            symbol_table,
            symbol_table.file_index,
        )
        assert "validate_input" in result.symbol_hits
        assert result.path_scope == "src/auth.py"

    def test_empty_query(self, symbol_table):
        result = extract_candidates("", symbol_table, symbol_table.file_index)
        assert result.symbol_hits == []
        assert result.path_scope is None

    def test_punctuation_around_symbol(self, symbol_table):
        """Symbols surrounded by punctuation should still be detected."""
        result = extract_candidates(
            "what does 'validate_input' do?",
            symbol_table,
            symbol_table.file_index,
        )
        assert "validate_input" in result.symbol_hits
