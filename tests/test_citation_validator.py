"""Tests for src/generation/citation_validator.py — programmatic citation checking."""

import pytest

from src.chunker import CodeChunk
from src.symbol_table import SymbolTable
from src.generation.citation_validator import validate_citations, CitationCheck


def _make_chunk(
    chunk_id: str,
    name: str,
    qualified_name: str,
    file_path: str,
    start_line: int = 1,
    end_line: int = 10,
) -> CodeChunk:
    return CodeChunk(
        chunk_id=chunk_id,
        text="",
        raw_code=f"def {name}(): pass",
        node_type="function",
        name=name,
        qualified_name=qualified_name,
        file_path=file_path,
        start_line=start_line,
        end_line=end_line,
        parent_name=None,
        docstring=None,
        signature=f"{name}()",
        decorators=[],
        artifact_type="source",
    )


@pytest.fixture
def setup():
    st = SymbolTable()
    chunks = [
        _make_chunk("c1", "validate", "auth.validate", "src/auth.py", 10, 25),
        _make_chunk("c2", "process", "api.process", "src/api.py", 5, 15),
    ]
    st.register(chunks)
    repo_files = {"src/auth.py", "src/api.py", "src/utils.py"}
    retrieved = {"c1", "c2"}
    return st, repo_files, retrieved


class TestValidateCitations:
    def test_all_valid(self, setup):
        st, repo_files, retrieved = setup
        response = {
            "answer": "test answer",
            "evidence": [
                {"file": "src/auth.py", "symbol": "validate", "lines": [10, 25]},
            ],
        }
        check = validate_citations(response, retrieved, st, repo_files)
        assert check.all_valid is True
        assert len(check.items) == 1
        assert check.items[0].file_ok is True
        assert check.items[0].symbol_ok is True
        assert check.items[0].lines_ok is True
        assert check.items[0].retrieved_ok is True

    def test_file_not_found(self, setup):
        st, repo_files, retrieved = setup
        response = {
            "answer": "test",
            "evidence": [
                {"file": "src/nonexistent.py", "symbol": "validate", "lines": [10, 25]},
            ],
        }
        check = validate_citations(response, retrieved, st, repo_files)
        assert check.all_valid is False
        assert check.items[0].file_ok is False

    def test_symbol_not_found(self, setup):
        st, repo_files, retrieved = setup
        response = {
            "answer": "test",
            "evidence": [
                {"file": "src/auth.py", "symbol": "nonexistent_func", "lines": [10, 25]},
            ],
        }
        check = validate_citations(response, retrieved, st, repo_files)
        assert check.items[0].symbol_ok is False

    def test_lines_out_of_range(self, setup):
        st, repo_files, retrieved = setup
        response = {
            "answer": "test",
            "evidence": [
                {"file": "src/auth.py", "symbol": "validate", "lines": [1, 50]},
            ],
        }
        check = validate_citations(response, retrieved, st, repo_files)
        assert check.items[0].lines_ok is False

    def test_not_retrieved(self, setup):
        st, repo_files, retrieved = setup
        response = {
            "answer": "test",
            "evidence": [
                {"file": "src/auth.py", "symbol": "validate", "lines": [10, 25]},
            ],
        }
        # Empty retrieved set — the citation is hallucinated
        check = validate_citations(response, set(), st, repo_files)
        assert check.items[0].retrieved_ok is False

    def test_no_evidence(self, setup):
        st, repo_files, retrieved = setup
        response = {"answer": "test", "evidence": []}
        check = validate_citations(response, retrieved, st, repo_files)
        assert check.all_valid is True
        assert len(check.items) == 0

    def test_multiple_evidence(self, setup):
        st, repo_files, retrieved = setup
        response = {
            "answer": "test",
            "evidence": [
                {"file": "src/auth.py", "symbol": "validate", "lines": [10, 25]},
                {"file": "src/api.py", "symbol": "process", "lines": [5, 15]},
            ],
        }
        check = validate_citations(response, retrieved, st, repo_files)
        assert check.all_valid is True
        assert len(check.items) == 2

    def test_to_dict(self, setup):
        st, repo_files, retrieved = setup
        response = {
            "answer": "test",
            "evidence": [
                {"file": "src/auth.py", "symbol": "validate", "lines": [10, 25]},
            ],
        }
        check = validate_citations(response, retrieved, st, repo_files)
        d = check.to_dict()
        assert "items" in d
        assert "all_valid" in d
        assert "total" in d
        assert "valid_count" in d
        assert d["total"] == 1
        assert d["valid_count"] == 1
