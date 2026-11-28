"""Tests for exact-string and keyword fallback in lexical search."""

from src.retrieval.lexical import lexical_search
from src.symbol_table import SymbolTable
from src.chunker import CodeChunk


def _make_chunk(cid: str, name: str, code: str, docstring: str = "") -> CodeChunk:
    return CodeChunk(
        chunk_id=cid,
        text="",
        raw_code=code,
        node_type="function",
        name=name,
        qualified_name=f"mod.{name}",
        file_path="src/mod.py",
        start_line=1,
        end_line=10,
        parent_name=None,
        docstring=docstring,
        signature=f"{name}()",
        decorators=[],
        artifact_type="source",
    )


def test_lexical_search_quoted_exact_match():
    st = SymbolTable()
    st.register([
        _make_chunk("c1", "handle_conn", 'logger.error("Connection broken: timeout")'),
        _make_chunk("c2", "handle_other", 'print("success")'),
    ])

    results = lexical_search(
        symbol_hits=[],
        symbol_table=st,
        query='Where is "Connection broken" logged?',
    )

    assert len(results) == 1
    assert results[0].chunk_id == "c1"
    assert results[0].score >= 0.9


def test_lexical_search_keyword_fallback_when_no_symbol():
    st = SymbolTable()
    st.register([
        _make_chunk("c1", "process_payment", 'if status_code == 404: raise NotFound()'),
        _make_chunk("c2", "other_fn", 'return True'),
    ])

    results = lexical_search(
        symbol_hits=[],
        symbol_table=st,
        query='Where is NotFound raised?',
    )

    assert any(r.chunk_id == "c1" for r in results)
