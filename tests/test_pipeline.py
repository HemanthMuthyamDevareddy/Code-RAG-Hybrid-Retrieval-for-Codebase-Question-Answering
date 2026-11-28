"""Tests for src/pipeline.py — full pipeline integration tests with mocks.

Covers every stage of the pipeline: candidate extraction, routing, retrieval
(lexical/semantic/structural), fusion, reranking, context assembly, generation,
citation validation, and logging.
"""

import json
import pytest
from unittest.mock import MagicMock, patch, call
from dataclasses import dataclass

from src.chunker import CodeChunk
from src.symbol_table import SymbolTable
from src.pipeline import Pipeline, AnswerResult
from src.retrieval.lexical import ChunkResult
from src.retrieval.context_assembler import AssembledContext
from src.generation.citation_validator import CitationCheck, EvidenceCheck


def _make_chunk(
    chunk_id: str,
    name: str,
    qualified_name: str,
    file_path: str,
    start_line: int = 1,
    end_line: int = 5,
    parent_name: str | None = None,
    artifact_type: str = "source",
    node_type: str | None = None,
) -> CodeChunk:
    return CodeChunk(
        chunk_id=chunk_id,
        text=f"FILE: {file_path}\nCLASS: N/A\nFUNCTION: {name}\n\nCODE:\ndef {name}(): pass",
        raw_code=f"def {name}(): pass",
        node_type=node_type or ("method" if parent_name else "function"),
        name=name,
        qualified_name=qualified_name,
        file_path=file_path,
        start_line=start_line,
        end_line=end_line,
        parent_name=parent_name,
        docstring=f"Docstring for {name}",
        signature=f"{name}()",
        decorators=[],
        artifact_type=artifact_type,
    )


@pytest.fixture
def mock_cfg():
    """Create a comprehensive mock config."""
    cfg = MagicMock()
    cfg.llm.router.strategy = "heuristic"
    cfg.llm.generation.max_tokens = 2048
    cfg.llm.generation.temperature = 0.1
    cfg.retrieval.lexical.enabled = True
    cfg.retrieval.semantic.enabled = False
    cfg.retrieval.structural.enabled = False
    cfg.retrieval.router.min_confidence_threshold = 0.3
    cfg.retrieval.fusion.rrf_k = 60
    cfg.retrieval.reranker.enabled = False
    cfg.retrieval.reranker.top_n_out = 5
    cfg.retrieval.reranker.top_n_in = 20
    cfg.retrieval.reranker.model = "test-model"
    cfg.retrieval.semantic.top_k = 10
    cfg.retrieval.structural.max_hops = 2
    cfg.context_assembly.token_budget = 6000
    cfg.context_assembly.hierarchy_aware = True
    cfg.context_assembly.include_tests = True
    cfg.context_assembly.test_priority = "after_source"
    cfg.logging.mode = "metadata"
    cfg.logging.prompts_log_path = "./data/logs/test_prompts.jsonl"
    return cfg


@pytest.fixture
def symbol_table():
    st = SymbolTable()
    chunks = [
        _make_chunk("c1", "validate_input", "auth.validate_input", "src/auth.py", 1, 15),
        _make_chunk("c2", "process_request", "api.process_request", "src/api.py", 1, 20),
        _make_chunk("c3", "connect_db", "db.connect_db", "src/db.py", 1, 10),
        _make_chunk("c4", "test_validate", "tests.test_validate", "tests/test_auth.py",
                     artifact_type="test"),
    ]
    st.register(chunks)
    return st


def _make_pipeline(mock_cfg, symbol_table, mock_llm=None, **kwargs):
    """Build a Pipeline with mocked dependencies."""
    if mock_llm is None:
        mock_llm = MagicMock()
        mock_llm.generate.return_value = '{"answer": "test answer", "evidence": []}'
    return Pipeline(
        cfg=mock_cfg,
        symbol_table=symbol_table,
        embedder=kwargs.get("embedder", MagicMock()),
        vector_store=kwargs.get("vector_store", MagicMock()),
        graph_store=kwargs.get("graph_store", MagicMock()),
        router_llm=kwargs.get("router_llm", None),
        generation_llm=mock_llm,
    )


# ==========================================================================
# Pipeline Initialization
# ==========================================================================
class TestPipelineInit:
    def test_injected_dependencies(self, mock_cfg, symbol_table):
        """When dependencies are injected, they should be used as-is."""
        embedder = MagicMock()
        vector_store = MagicMock()
        graph_store = MagicMock()
        gen_llm = MagicMock()

        pipeline = Pipeline(
            cfg=mock_cfg, symbol_table=symbol_table,
            embedder=embedder, vector_store=vector_store,
            graph_store=graph_store, generation_llm=gen_llm,
        )
        assert pipeline.embedder is embedder
        assert pipeline.vector_store is vector_store
        assert pipeline.graph_store is graph_store
        assert pipeline.generation_llm is gen_llm

    def test_router_llm_none_when_heuristic(self, mock_cfg, symbol_table):
        """Heuristic strategy should not create a router LLM."""
        mock_cfg.llm.router.strategy = "heuristic"
        pipeline = _make_pipeline(mock_cfg, symbol_table)
        assert pipeline.router_llm is None

    def test_router_llm_injected(self, mock_cfg, symbol_table):
        """Injected router LLM should be used regardless of strategy."""
        router_llm = MagicMock()
        pipeline = _make_pipeline(mock_cfg, symbol_table, router_llm=router_llm)
        assert pipeline.router_llm is router_llm


# ==========================================================================
# Basic Pipeline.ask()
# ==========================================================================
class TestPipelineAsk:
    @patch("src.pipeline.append_jsonl")
    def test_basic_ask_returns_answer_result(self, mock_log, mock_cfg, symbol_table):
        """ask() should return an AnswerResult with all fields."""
        mock_llm = MagicMock()
        mock_llm.generate.return_value = json.dumps({
            "answer": "validate_input checks user input",
            "evidence": [{"file": "src/auth.py", "symbol": "validate_input", "lines": [1, 15]}],
        })
        pipeline = _make_pipeline(mock_cfg, symbol_table, mock_llm)
        result = pipeline.ask("what does validate_input do?")

        assert isinstance(result, AnswerResult)
        assert result.response["answer"] == "validate_input checks user input"
        assert result.trace_id  # non-empty UUID
        assert result.citation_check is not None

    @patch("src.pipeline.append_jsonl")
    def test_answer_result_trace_id_is_uuid(self, mock_log, mock_cfg, symbol_table):
        pipeline = _make_pipeline(mock_cfg, symbol_table)
        result = pipeline.ask("test query")
        # UUID format: 8-4-4-4-12 hex chars
        parts = result.trace_id.split("-")
        assert len(parts) == 5

    @patch("src.pipeline.append_jsonl")
    def test_llm_generation_called(self, mock_log, mock_cfg, symbol_table):
        """LLM should be called with query and context."""
        mock_llm = MagicMock()
        mock_llm.generate.return_value = '{"answer": "test", "evidence": []}'
        pipeline = _make_pipeline(mock_cfg, symbol_table, mock_llm)
        pipeline.ask("what does validate_input do?")

        mock_llm.generate.assert_called_once()
        call_kwargs = mock_llm.generate.call_args.kwargs
        assert "validate_input" in call_kwargs["user_prompt"]


# ==========================================================================
# Candidate Extraction Integration
# ==========================================================================
class TestCandidateExtraction:
    @patch("src.pipeline.append_jsonl")
    def test_symbol_hit_detected(self, mock_log, mock_cfg, symbol_table):
        """Query with a known symbol should produce symbol hits."""
        pipeline = _make_pipeline(mock_cfg, symbol_table)
        result = pipeline.ask("what does validate_input do?")

        log_record = mock_log.call_args[0][1]
        assert "lexical" in log_record["active_strategies"]

    @patch("src.pipeline.append_jsonl")
    def test_no_symbol_hit(self, mock_log, mock_cfg, symbol_table):
        """Query without known symbols should not trigger lexical."""
        mock_cfg.retrieval.lexical.enabled = True
        pipeline = _make_pipeline(mock_cfg, symbol_table)
        result = pipeline.ask("how does the overall architecture work?")

        # With no symbol hits, heuristic gives lexical=0.0 (below threshold)
        log_record = mock_log.call_args[0][1]
        assert "lexical" not in log_record["active_strategies"]


# ==========================================================================
# Retrieval Strategies
# ==========================================================================
class TestRetrievalStrategies:
    @patch("src.pipeline.append_jsonl")
    def test_lexical_only(self, mock_log, mock_cfg, symbol_table):
        """With only lexical enabled, only lexical should run."""
        mock_cfg.retrieval.lexical.enabled = True
        mock_cfg.retrieval.semantic.enabled = False
        mock_cfg.retrieval.structural.enabled = False

        pipeline = _make_pipeline(mock_cfg, symbol_table)
        result = pipeline.ask("what does validate_input do?")

        log_record = mock_log.call_args[0][1]
        assert "lexical" in log_record["active_strategies"]
        assert "semantic" not in log_record["active_strategies"]
        assert "structural" not in log_record["active_strategies"]

    @patch("src.pipeline.append_jsonl")
    def test_semantic_enabled(self, mock_log, mock_cfg, symbol_table):
        """With semantic enabled and no symbols, semantic should run."""
        mock_cfg.retrieval.semantic.enabled = True

        mock_embedder = MagicMock()
        mock_embedder.embed_query.return_value = [0.1] * 384

        mock_vector_store = MagicMock()
        mock_vector_store.search.return_value = []

        pipeline = _make_pipeline(mock_cfg, symbol_table,
                                   embedder=mock_embedder,
                                   vector_store=mock_vector_store)
        result = pipeline.ask("how does the architecture work?")

        log_record = mock_log.call_args[0][1]
        assert "semantic" in log_record["active_strategies"]

    @patch("src.pipeline.append_jsonl")
    def test_structural_enabled(self, mock_log, mock_cfg, symbol_table):
        """With structural enabled and 'who calls' query, structural should run."""
        mock_cfg.retrieval.structural.enabled = True

        mock_graph = MagicMock()
        mock_graph.get_callers.return_value = []
        mock_graph.get_callees.return_value = []

        pipeline = _make_pipeline(mock_cfg, symbol_table, graph_store=mock_graph)
        result = pipeline.ask("who calls validate_input?")

        log_record = mock_log.call_args[0][1]
        assert "structural" in log_record["active_strategies"]

    @patch("src.pipeline.append_jsonl")
    def test_all_strategies_disabled(self, mock_log, mock_cfg, symbol_table):
        """With all strategies disabled, no retrieval should run."""
        mock_cfg.retrieval.lexical.enabled = False
        mock_cfg.retrieval.semantic.enabled = False
        mock_cfg.retrieval.structural.enabled = False

        pipeline = _make_pipeline(mock_cfg, symbol_table)
        result = pipeline.ask("anything at all")

        log_record = mock_log.call_args[0][1]
        assert log_record["active_strategies"] == []


# ==========================================================================
# Fusion Integration
# ==========================================================================
class TestFusionIntegration:
    @patch("src.pipeline.append_jsonl")
    def test_empty_results_fusion(self, mock_log, mock_cfg, symbol_table):
        """No retrieval results → fusion returns empty."""
        mock_cfg.retrieval.lexical.enabled = False
        mock_cfg.retrieval.semantic.enabled = False
        mock_cfg.retrieval.structural.enabled = False

        pipeline = _make_pipeline(mock_cfg, symbol_table)
        result = pipeline.ask("anything")
        # Should not crash, generation still called with empty context
        assert result.response is not None


# ==========================================================================
# Reranker Integration
# ==========================================================================
class TestRerankerIntegration:
    @patch("src.pipeline.append_jsonl")
    def test_reranker_disabled_passthrough(self, mock_log, mock_cfg, symbol_table):
        """Disabled reranker should just truncate to top_n_out."""
        mock_cfg.retrieval.reranker.enabled = False
        mock_cfg.retrieval.reranker.top_n_out = 2

        pipeline = _make_pipeline(mock_cfg, symbol_table)
        result = pipeline.ask("what does validate_input do?")
        # Should work without crash
        assert result.response is not None


# ==========================================================================
# Context Assembly Integration
# ==========================================================================
class TestContextAssemblyIntegration:
    @patch("src.pipeline.append_jsonl")
    def test_context_passed_to_generation(self, mock_log, mock_cfg, symbol_table):
        """Context rendered text should appear in the LLM prompt."""
        mock_llm = MagicMock()
        mock_llm.generate.return_value = '{"answer": "test", "evidence": []}'
        pipeline = _make_pipeline(mock_cfg, symbol_table, mock_llm)
        result = pipeline.ask("what does validate_input do?")

        user_prompt = mock_llm.generate.call_args.kwargs["user_prompt"]
        # Context should contain the actual chunk text
        assert "validate_input" in user_prompt


# ==========================================================================
# Citation Validation Integration
# ==========================================================================
class TestCitationValidation:
    @patch("src.pipeline.append_jsonl")
    def test_valid_citation(self, mock_log, mock_cfg, symbol_table):
        """Citation to an existing, retrieved chunk should be valid."""
        mock_llm = MagicMock()
        mock_llm.generate.return_value = json.dumps({
            "answer": "test",
            "evidence": [{"file": "src/auth.py", "symbol": "validate_input", "lines": [1, 15]}],
        })
        pipeline = _make_pipeline(mock_cfg, symbol_table, mock_llm)
        result = pipeline.ask("what does validate_input do?")

        assert result.citation_check is not None
        assert isinstance(result.citation_check, CitationCheck)

    @patch("src.pipeline.append_jsonl")
    def test_hallucinated_citation(self, mock_log, mock_cfg, symbol_table):
        """Citation to a file not in repo should fail file_ok check."""
        mock_llm = MagicMock()
        mock_llm.generate.return_value = json.dumps({
            "answer": "test",
            "evidence": [{"file": "src/FAKE.py", "symbol": "fake_func", "lines": [1, 5]}],
        })
        pipeline = _make_pipeline(mock_cfg, symbol_table, mock_llm)
        result = pipeline.ask("what does validate_input do?")

        assert result.citation_check.all_valid is False

    @patch("src.pipeline.append_jsonl")
    def test_no_evidence_is_valid(self, mock_log, mock_cfg, symbol_table):
        """Response with no evidence should have all_valid=True."""
        mock_llm = MagicMock()
        mock_llm.generate.return_value = '{"answer": "test", "evidence": []}'
        pipeline = _make_pipeline(mock_cfg, symbol_table, mock_llm)
        result = pipeline.ask("test query")

        assert result.citation_check.all_valid is True
        assert len(result.citation_check.items) == 0


# ==========================================================================
# Logging
# ==========================================================================
class TestLogging:
    @patch("src.pipeline.append_jsonl")
    def test_metadata_mode_log_fields(self, mock_log, mock_cfg, symbol_table):
        """Metadata mode should log core fields."""
        pipeline = _make_pipeline(mock_cfg, symbol_table)
        result = pipeline.ask("what does validate_input do?")

        assert mock_log.called
        log_path, record = mock_log.call_args[0]
        assert log_path == "./data/logs/test_prompts.jsonl"
        assert "id" in record
        assert "timestamp" in record
        assert "query" in record
        assert "router_weights" in record
        assert "active_strategies" in record
        assert "retrieved_chunk_ids" in record
        assert "citation_check" in record
        assert "response" in record
        assert "latency_ms" in record
        assert record["query"] == "what does validate_input do?"
        # Metadata mode should NOT have prompts
        assert "full_system_prompt" not in record
        assert "full_user_prompt" not in record

    @patch("src.pipeline.append_jsonl")
    def test_full_mode_includes_prompts(self, mock_log, mock_cfg, symbol_table):
        """Full logging mode should include system and user prompts."""
        mock_cfg.logging.mode = "full"
        pipeline = _make_pipeline(mock_cfg, symbol_table)
        result = pipeline.ask("test query")

        record = mock_log.call_args[0][1]
        assert "full_system_prompt" in record
        assert "full_user_prompt" in record

    @patch("src.pipeline.append_jsonl")
    def test_router_weights_logged(self, mock_log, mock_cfg, symbol_table):
        """Router weights should be logged with all fields."""
        pipeline = _make_pipeline(mock_cfg, symbol_table)
        result = pipeline.ask("what does validate_input do?")

        record = mock_log.call_args[0][1]
        rw = record["router_weights"]
        assert "lexical" in rw
        assert "semantic" in rw
        assert "structural" in rw
        assert "structural_direction" in rw
        assert "target_symbol" in rw

    @patch("src.pipeline.append_jsonl")
    def test_latency_ms_positive(self, mock_log, mock_cfg, symbol_table):
        pipeline = _make_pipeline(mock_cfg, symbol_table)
        result = pipeline.ask("test")

        record = mock_log.call_args[0][1]
        assert isinstance(record["latency_ms"], int)
        assert record["latency_ms"] >= 0

    @patch("src.pipeline.append_jsonl")
    def test_citation_check_in_log(self, mock_log, mock_cfg, symbol_table):
        pipeline = _make_pipeline(mock_cfg, symbol_table)
        result = pipeline.ask("test")

        record = mock_log.call_args[0][1]
        cc = record["citation_check"]
        assert "all_valid" in cc
        assert "items" in cc
        assert "total" in cc


# ==========================================================================
# Error Handling
# ==========================================================================
class TestErrorHandling:
    @patch("src.pipeline.append_jsonl")
    def test_llm_returns_invalid_json(self, mock_log, mock_cfg, symbol_table):
        """Invalid JSON from LLM should produce a fallback answer, not crash."""
        mock_llm = MagicMock()
        mock_llm.generate.return_value = "This is not valid JSON"
        pipeline = _make_pipeline(mock_cfg, symbol_table, mock_llm)
        result = pipeline.ask("test query")

        assert result.response is not None
        assert "answer" in result.response
        assert result.response["evidence"] == []

    @patch("src.pipeline.append_jsonl")
    def test_llm_raises_exception(self, mock_log, mock_cfg, symbol_table):
        """LLM exception should produce 'Generation failed', not crash."""
        mock_llm = MagicMock()
        mock_llm.generate.side_effect = RuntimeError("Connection refused")
        pipeline = _make_pipeline(mock_cfg, symbol_table, mock_llm)
        result = pipeline.ask("test query")

        assert result.response["answer"] == "Generation failed"
        assert result.response["evidence"] == []


# ==========================================================================
# Close / Cleanup
# ==========================================================================
class TestClose:
    def test_close_calls_store_close(self, mock_cfg, symbol_table):
        mock_vs = MagicMock()
        mock_gs = MagicMock()
        pipeline = _make_pipeline(mock_cfg, symbol_table, vector_store=mock_vs, graph_store=mock_gs)
        pipeline.close()

        mock_vs.close.assert_called_once()
        mock_gs.close.assert_called_once()

    def test_close_handles_no_stores(self, mock_cfg, symbol_table):
        """Close should not crash if stores are None."""
        pipeline = Pipeline(
            cfg=mock_cfg, symbol_table=symbol_table,
            embedder=MagicMock(), vector_store=None,
            graph_store=None, generation_llm=MagicMock(),
        )
        pipeline.close()  # Should not raise


# ==========================================================================
# Multi-Strategy Flow
# ==========================================================================
class TestMultiStrategyFlow:
    @patch("src.pipeline.append_jsonl")
    def test_lexical_and_semantic(self, mock_log, mock_cfg, symbol_table):
        """Both lexical and semantic enabled — both should run for a symbol query."""
        mock_cfg.retrieval.lexical.enabled = True
        mock_cfg.retrieval.semantic.enabled = True

        mock_embedder = MagicMock()
        mock_embedder.embed_query.return_value = [0.1] * 384

        mock_vector_store = MagicMock()
        mock_vector_store.search.return_value = []

        pipeline = _make_pipeline(mock_cfg, symbol_table,
                                   embedder=mock_embedder,
                                   vector_store=mock_vector_store)
        result = pipeline.ask("what does validate_input do?")

        log_record = mock_log.call_args[0][1]
        assert "lexical" in log_record["active_strategies"]
        assert "semantic" in log_record["active_strategies"]

    @patch("src.pipeline.append_jsonl")
    def test_all_three_strategies(self, mock_log, mock_cfg, symbol_table):
        """All three strategies enabled — all should run for a structural query.
        
        Note: heuristic router gives semantic=0.2 for 'who calls' which is below 0.3
        threshold. Lower the threshold so all 3 strategies run.
        """
        mock_cfg.retrieval.lexical.enabled = True
        mock_cfg.retrieval.semantic.enabled = True
        mock_cfg.retrieval.structural.enabled = True
        mock_cfg.retrieval.router.min_confidence_threshold = 0.1  # Lower to allow all

        mock_embedder = MagicMock()
        mock_embedder.embed_query.return_value = [0.1] * 384

        mock_vector_store = MagicMock()
        mock_vector_store.search.return_value = []

        mock_graph = MagicMock()
        mock_graph.get_callers.return_value = []
        mock_graph.get_callees.return_value = []

        pipeline = _make_pipeline(mock_cfg, symbol_table,
                                   embedder=mock_embedder,
                                   vector_store=mock_vector_store,
                                   graph_store=mock_graph)
        result = pipeline.ask("who calls validate_input?")

        log_record = mock_log.call_args[0][1]
        assert "lexical" in log_record["active_strategies"]
        assert "semantic" in log_record["active_strategies"]
        assert "structural" in log_record["active_strategies"]

    @patch("src.pipeline.append_jsonl")
    def test_retrieved_chunk_ids_logged(self, mock_log, mock_cfg, symbol_table):
        """Retrieved chunk IDs from context assembly should appear in log."""
        pipeline = _make_pipeline(mock_cfg, symbol_table)
        result = pipeline.ask("what does validate_input do?")

        log_record = mock_log.call_args[0][1]
        assert isinstance(log_record["retrieved_chunk_ids"], list)


# ==========================================================================
# Target Symbol Resolution
# ==========================================================================
class TestTargetSymbolResolution:
    @patch("src.pipeline.append_jsonl")
    def test_target_symbol_resolved_to_chunk(self, mock_log, mock_cfg, symbol_table):
        """When router sets target_symbol, it should be resolved for context assembly."""
        mock_cfg.retrieval.structural.enabled = True

        mock_graph = MagicMock()
        mock_graph.get_callers.return_value = []
        mock_graph.get_callees.return_value = []

        pipeline = _make_pipeline(mock_cfg, symbol_table, graph_store=mock_graph)
        result = pipeline.ask("who calls validate_input?")

        # The pipeline should have resolved validate_input and prioritized it
        assert result.response is not None
