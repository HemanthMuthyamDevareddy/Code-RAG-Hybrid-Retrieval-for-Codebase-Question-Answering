"""Tests for src/retrieval/context_assembler.py — hierarchy-aware assembly."""

import pytest

from src.config import ContextAssemblyConfig
from src.retrieval.lexical import ChunkResult
from src.retrieval.context_assembler import assemble_context, _group_by_hierarchy


def _result(
    chunk_id: str,
    artifact_type: str = "source",
    source: str = "semantic",
    file_path: str = "src/module.py",
    parent_name: str | None = None,
    text_size: int = 100,
) -> ChunkResult:
    return ChunkResult(
        chunk_id=chunk_id,
        text="x" * text_size,
        score=0.5,
        source=source,
        name=chunk_id,
        qualified_name=f"mod.{chunk_id}",
        file_path=file_path,
        node_type="function",
        artifact_type=artifact_type,
        start_line=1,
        end_line=10,
        parent_name=parent_name,
    )


@pytest.fixture
def default_cfg():
    return ContextAssemblyConfig(
        token_budget=6000,
        hierarchy_aware=True,
        include_tests=True,
        test_priority="after_source",
    )


class TestAssembleContext:
    def test_basic_assembly(self, default_cfg):
        chunks = [_result("c1"), _result("c2"), _result("c3")]
        ctx = assemble_context(chunks, None, default_cfg)
        assert len(ctx.chunks) == 3
        assert len(ctx.chunk_ids) == 3
        assert ctx.rendered_text

    def test_deduplication(self, default_cfg):
        chunks = [_result("c1"), _result("c1"), _result("c2")]
        ctx = assemble_context(chunks, None, default_cfg)
        assert len(ctx.chunks) == 2  # c1 appears only once

    def test_target_symbol_first(self, default_cfg):
        chunks = [_result("c1"), _result("target"), _result("c3")]
        ctx = assemble_context(chunks, None, default_cfg, target_symbol_chunk_id="target")
        assert ctx.chunks[0].chunk_id == "target"

    def test_tests_after_source(self, default_cfg):
        chunks = [
            _result("test1", artifact_type="test"),
            _result("src1", artifact_type="source"),
            _result("src2", artifact_type="source"),
        ]
        ctx = assemble_context(chunks, None, default_cfg)
        # Source should come before tests
        source_indices = [i for i, c in enumerate(ctx.chunks) if c.artifact_type == "source"]
        test_indices = [i for i, c in enumerate(ctx.chunks) if c.artifact_type == "test"]
        if source_indices and test_indices:
            assert max(source_indices) < min(test_indices)

    def test_token_budget_enforcement(self):
        cfg = ContextAssemblyConfig(
            token_budget=50,  # Very small budget
            hierarchy_aware=False,
            include_tests=True,
            test_priority="after_source",
        )
        # Each chunk has 100 chars of text ≈ 25 tokens, plus header
        chunks = [_result(f"c{i}", text_size=200) for i in range(10)]
        ctx = assemble_context(chunks, None, cfg)
        # Should not include all 10 chunks
        assert len(ctx.chunks) < 10

    def test_no_mid_function_truncation(self, default_cfg):
        """Chunks should be whole — never truncated mid-function."""
        chunks = [_result("c1", text_size=500)]
        ctx = assemble_context(chunks, None, default_cfg)
        # Either the chunk is fully included or dropped
        if ctx.chunks:
            assert ctx.chunks[0].text == "x" * 500

    def test_empty_input(self, default_cfg):
        ctx = assemble_context([], None, default_cfg)
        assert len(ctx.chunks) == 0
        assert len(ctx.chunk_ids) == 0


class TestGroupByHierarchy:
    def test_groups_by_class(self):
        chunks = [
            _result("m1", parent_name="MyClass", file_path="a.py"),
            _result("f1", parent_name=None, file_path="a.py"),
            _result("m2", parent_name="MyClass", file_path="a.py"),
        ]
        grouped = _group_by_hierarchy(chunks)
        # Methods of same class should be adjacent
        ids = [c.chunk_id for c in grouped]
        m1_idx = ids.index("m1")
        m2_idx = ids.index("m2")
        assert abs(m1_idx - m2_idx) == 1

    def test_groups_by_file(self):
        chunks = [
            _result("c1", file_path="b.py"),
            _result("c2", file_path="a.py"),
            _result("c3", file_path="b.py"),
        ]
        grouped = _group_by_hierarchy(chunks)
        ids = [c.chunk_id for c in grouped]
        # Same-file chunks should be adjacent
        c1_idx = ids.index("c1")
        c3_idx = ids.index("c3")
        assert abs(c1_idx - c3_idx) == 1
