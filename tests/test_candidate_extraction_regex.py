"""Tests for regex-based identifier extraction in candidate_extraction.py."""

from src.retrieval.candidate_extraction import tokenize, extract_candidates
from src.symbol_table import SymbolTable
from src.chunker import CodeChunk


def _make_chunk(cid: str, name: str, qualified_name: str) -> CodeChunk:
    return CodeChunk(
        chunk_id=cid,
        text="",
        raw_code=f"def {name}(): pass",
        node_type="function",
        name=name,
        qualified_name=qualified_name,
        file_path="src/app.py",
        start_line=1,
        end_line=5,
        parent_name=None,
        docstring=None,
        signature=f"{name}()",
        decorators=[],
        artifact_type="source",
    )


def test_tokenize_extracts_function_and_arguments():
    query = "What does validate_user(user_id) do?"
    tokens = tokenize(query)

    assert "validate_user" in tokens
    assert "user_id" in tokens


def test_tokenize_extracts_dotted_attributes():
    query = "Where is auth.service.UserService used?"
    tokens = tokenize(query)

    assert "auth.service.UserService" in tokens
    assert "UserService" in tokens


def test_extract_candidates_with_parenthesized_function():
    st = SymbolTable()
    st.register([
        _make_chunk("c1", "calculate_tax", "finance.calculate_tax"),
        _make_chunk("c2", "order_id", "finance.order_id"),
    ])

    candidates = extract_candidates("How does calculate_tax(order_id) work?", st, {})
    assert "calculate_tax" in candidates.symbol_hits
    assert "order_id" in candidates.symbol_hits
