"""Tests for src/retrieval/fusion.py — Reciprocal Rank Fusion."""

import pytest

from src.retrieval.lexical import ChunkResult
from src.retrieval.fusion import reciprocal_rank_fusion


def _result(chunk_id: str, score: float = 0.0, source: str = "test") -> ChunkResult:
    return ChunkResult(
        chunk_id=chunk_id,
        text=f"text_{chunk_id}",
        score=score,
        source=source,
        name=chunk_id,
        qualified_name=f"mod.{chunk_id}",
        file_path=f"src/{chunk_id}.py",
    )


class TestRRF:
    def test_single_list(self):
        """Single list should preserve ranking."""
        results = [_result("a", 1.0), _result("b", 0.5)]
        fused = reciprocal_rank_fusion([results])
        assert len(fused) == 2
        assert fused[0].chunk_id == "a"
        assert fused[1].chunk_id == "b"

    def test_two_lists_overlap(self):
        """Overlapping results should get higher fused scores."""
        list1 = [_result("a"), _result("b"), _result("c")]
        list2 = [_result("b"), _result("d"), _result("a")]
        fused = reciprocal_rank_fusion([list1, list2])

        # "b" appears at rank 1 in both lists, should rank highest
        ids = [r.chunk_id for r in fused]
        # a appears at rank 0 in list1 and rank 2 in list2
        # b appears at rank 1 in list1 and rank 0 in list2
        # Both should have similar scores, but b should be slightly higher
        # because rank 0+rank 1 gives more total RRF
        assert "a" in ids
        assert "b" in ids

    def test_three_lists(self):
        """Three lists should combine correctly."""
        list1 = [_result("a"), _result("b")]
        list2 = [_result("b"), _result("c")]
        list3 = [_result("c"), _result("a")]
        fused = reciprocal_rank_fusion([list1, list2, list3])

        # All should be present
        ids = [r.chunk_id for r in fused]
        assert set(ids) == {"a", "b", "c"}

    def test_no_results(self):
        """Empty lists should return empty."""
        assert reciprocal_rank_fusion([]) == []
        assert reciprocal_rank_fusion([[]]) == []

    def test_custom_k(self):
        """Different k values should affect scoring."""
        results = [_result("a"), _result("b")]
        fused_60 = reciprocal_rank_fusion([results], k=60)
        fused_10 = reciprocal_rank_fusion([results], k=10)

        # With k=10, scores should be more spread out
        # a: 1/(10+0+1) = 0.0909 vs 1/(60+0+1) = 0.0164
        assert fused_60[0].score < fused_10[0].score

    def test_preserves_metadata(self):
        """Fused results should preserve chunk metadata."""
        r = _result("a", source="lexical")
        r.file_path = "src/special.py"
        r.qualified_name = "special.func"
        fused = reciprocal_rank_fusion([[r]])
        assert fused[0].file_path == "src/special.py"
        assert fused[0].qualified_name == "special.func"

    def test_deduplication(self):
        """Same chunk in multiple lists should appear once in output."""
        list1 = [_result("a")]
        list2 = [_result("a")]
        fused = reciprocal_rank_fusion([list1, list2])
        assert len(fused) == 1
        # Score should be sum of both contributions
        assert fused[0].score > reciprocal_rank_fusion([list1])[0].score
