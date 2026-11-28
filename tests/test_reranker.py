"""Tests for src/retrieval/reranker.py — optional cross-encoder reranker."""

import pytest
from unittest.mock import patch, MagicMock

from src.config import RerankerConfig
from src.retrieval.lexical import ChunkResult
from src.retrieval.reranker import rerank
import src.retrieval.reranker as reranker_module


def _result(chunk_id: str, score: float = 0.5) -> ChunkResult:
    return ChunkResult(
        chunk_id=chunk_id,
        text=f"code for {chunk_id}",
        score=score,
        source="test",
        name=chunk_id,
        qualified_name=f"mod.{chunk_id}",
        file_path=f"src/{chunk_id}.py",
    )


@pytest.fixture
def reranker_cfg_disabled():
    return RerankerConfig(
        enabled=False,
        model="cross-encoder/ms-marco-MiniLM-L-6-v2",
        top_n_in=20,
        top_n_out=5,
    )


@pytest.fixture
def reranker_cfg_enabled():
    return RerankerConfig(
        enabled=True,
        model="cross-encoder/ms-marco-MiniLM-L-6-v2",
        top_n_in=20,
        top_n_out=3,
    )


class TestRerankerDisabled:
    def test_disabled_returns_top_n(self, reranker_cfg_disabled):
        results = [_result(f"c{i}") for i in range(10)]
        output = rerank("test query", results, reranker_cfg_disabled)
        assert len(output) == 5  # top_n_out
        assert output[0].chunk_id == "c0"

    def test_disabled_fewer_than_top_n(self, reranker_cfg_disabled):
        results = [_result("c0"), _result("c1")]
        output = rerank("test query", results, reranker_cfg_disabled)
        assert len(output) == 2

    def test_disabled_empty(self, reranker_cfg_disabled):
        output = rerank("test query", [], reranker_cfg_disabled)
        assert output == []


class TestRerankerEnabled:
    def test_enabled_reranks(self, reranker_cfg_enabled):
        # Reset the module-level cache
        reranker_module._cross_encoder = None

        results = [_result(f"c{i}") for i in range(5)]

        mock_model = MagicMock()
        # Return scores that reverse the order
        mock_model.predict.return_value = [0.1, 0.2, 0.9, 0.5, 0.3]

        with patch("src.retrieval.reranker._load_cross_encoder", return_value=mock_model):
            output = rerank("test query", results, reranker_cfg_enabled)

        assert len(output) == 3  # top_n_out
        # c2 had highest score (0.9), should be first
        assert output[0].chunk_id == "c2"

    def test_enabled_fallback_on_error(self, reranker_cfg_enabled):
        reranker_module._cross_encoder = None
        results = [_result(f"c{i}") for i in range(5)]

        with patch("src.retrieval.reranker._load_cross_encoder", side_effect=Exception("Model not found")):
            output = rerank("test query", results, reranker_cfg_enabled)

        # Should fall back to top_n_out without reranking
        assert len(output) == 3
        assert output[0].chunk_id == "c0"
