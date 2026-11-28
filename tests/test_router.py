"""Tests for src/retrieval/router.py — weighted routing logic."""

import pytest
from unittest.mock import MagicMock

from src.retrieval.candidate_extraction import Candidates
from src.retrieval.router import (
    heuristic_weights,
    route_query,
    RetrievalWeights,
    RetrievalPlan,
)


def _mock_cfg(strategy="heuristic"):
    """Create a minimal mock config for routing tests."""
    cfg = MagicMock()
    cfg.llm.router.strategy = strategy
    cfg.retrieval.lexical.enabled = True
    cfg.retrieval.semantic.enabled = True
    cfg.retrieval.structural.enabled = True
    cfg.retrieval.router.min_confidence_threshold = 0.3
    return cfg


class TestHeuristicWeights:
    def test_no_symbols_semantic(self):
        """No symbol hits → semantic weight 1.0."""
        candidates = Candidates(symbol_hits=[], path_scope=None)
        weights = heuristic_weights("how does the auth work?", candidates)
        assert weights.semantic == 1.0
        assert weights.lexical == 0.0
        assert weights.structural == 0.0

    def test_symbol_hit_structural_incoming(self):
        """Symbol + 'who calls' → high structural weight."""
        candidates = Candidates(symbol_hits=["validate_input"], path_scope=None)
        weights = heuristic_weights("who calls validate_input?", candidates)
        assert weights.structural >= 0.8
        assert weights.structural_direction == "incoming"

    def test_symbol_hit_structural_outgoing(self):
        """Symbol + 'calls to' → outgoing structural."""
        candidates = Candidates(symbol_hits=["process"], path_scope=None)
        weights = heuristic_weights("what functions does process call? dependencies of process", candidates)
        assert weights.structural >= 0.7
        assert weights.structural_direction == "outgoing"

    def test_symbol_hit_lexical(self):
        """Symbol + 'what does' → high lexical weight."""
        candidates = Candidates(symbol_hits=["validate_input"], path_scope=None)
        weights = heuristic_weights("what does validate_input do?", candidates)
        assert weights.lexical >= 0.8

    def test_symbol_hit_generic(self):
        """Symbol without specific phrasing → moderate weights."""
        candidates = Candidates(symbol_hits=["foo"], path_scope=None)
        weights = heuristic_weights("tell me about foo", candidates)
        assert weights.lexical > 0
        assert weights.semantic > 0

    def test_target_symbol_set(self):
        """Target symbol should be the first symbol hit."""
        candidates = Candidates(symbol_hits=["validate_input", "process"], path_scope=None)
        weights = heuristic_weights("validate_input and process", candidates)
        assert weights.target_symbol == "validate_input"

    def test_blast_radius_query(self):
        """Blast radius query → structural incoming."""
        candidates = Candidates(symbol_hits=["connect"], path_scope=None)
        weights = heuristic_weights("what would break if I change connect?", candidates)
        assert weights.structural >= 0.8
        assert weights.structural_direction == "incoming"


class TestRetrievalPlan:
    def test_should_run_enabled_and_weighted(self):
        cfg = _mock_cfg()
        weights = RetrievalWeights(lexical=0.8, semantic=0.5, structural=0.1)
        plan = RetrievalPlan(weights=weights, candidates=Candidates())

        assert plan.should_run("lexical", cfg) is True
        assert plan.should_run("semantic", cfg) is True
        assert plan.should_run("structural", cfg) is False  # 0.1 < 0.3 threshold

    def test_should_run_disabled(self):
        cfg = _mock_cfg()
        cfg.retrieval.semantic.enabled = False
        weights = RetrievalWeights(lexical=0.8, semantic=0.9, structural=0.5)
        plan = RetrievalPlan(weights=weights, candidates=Candidates())

        assert plan.should_run("semantic", cfg) is False  # disabled in config

    def test_mark_ran(self):
        plan = RetrievalPlan(
            weights=RetrievalWeights(),
            candidates=Candidates(),
        )
        assert plan.ran("lexical") is False
        plan.mark_ran("lexical")
        assert plan.ran("lexical") is True


class TestRouteQuery:
    def test_heuristic_mode(self):
        cfg = _mock_cfg("heuristic")
        candidates = Candidates(symbol_hits=["foo"])
        plan = route_query("what does foo do?", candidates, cfg)
        assert plan.weights.lexical > 0

    def test_llm_mode_fallback(self):
        """LLM mode without a client should fall back to heuristic."""
        cfg = _mock_cfg("llm")
        candidates = Candidates(symbol_hits=[])
        plan = route_query("how does auth work?", candidates, cfg, router_llm=None)
        assert plan.weights.semantic > 0

    def test_llm_mode_with_mock(self):
        """LLM mode with a mock client returning valid JSON."""
        cfg = _mock_cfg("llm")
        mock_llm = MagicMock()
        mock_llm.generate.return_value = '{"lexical": 0.9, "semantic": 0.3, "structural": 0.1, "structural_direction": null, "target_symbol": null}'

        candidates = Candidates(symbol_hits=["validate"])
        plan = route_query("what does validate do?", candidates, cfg, router_llm=mock_llm)
        assert plan.weights.lexical == 0.9
        assert plan.weights.semantic == 0.3

    def test_llm_mode_invalid_json(self):
        """LLM returns invalid JSON → should fall back to heuristic."""
        cfg = _mock_cfg("llm")
        mock_llm = MagicMock()
        mock_llm.generate.return_value = "not valid json"

        candidates = Candidates(symbol_hits=["foo"])
        plan = route_query("what does foo do?", candidates, cfg, router_llm=mock_llm)
        # Should have used heuristic fallback, not crash
        assert plan.weights is not None
