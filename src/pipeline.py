"""Main pipeline — ask(query) -> answer (§17).

Ties together: candidate extraction, routing, retrieval (lexical/semantic/
structural), fusion, reranker, context assembly, generation, citation
validation, and logging.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from uuid import uuid4

from src.config import AppConfig
from src.symbol_table import SymbolTable
from src.embedders import Embedder, create_embedder
from src.vector_store import VectorStore
from src.graph_store import GraphStore
from src.llm import LLMClient, create_router_llm, create_generation_llm
from src.retrieval.candidate_extraction import extract_candidates
from src.retrieval.router import route_query
from src.retrieval.lexical import lexical_search, ChunkResult
from src.retrieval.semantic import semantic_search
from src.retrieval.structural import structural_search
from src.retrieval.fusion import reciprocal_rank_fusion
from src.retrieval.reranker import rerank
from src.retrieval.context_assembler import assemble_context
from src.generation.generate import generate, GENERATION_SYSTEM_PROMPT
from src.generation.citation_validator import validate_citations, CitationCheck
from src.logging_utils import now_iso, append_jsonl

logger = logging.getLogger(__name__)


@dataclass
class AnswerResult:
    """The final answer returned by the pipeline."""
    response: dict
    citation_check: CitationCheck
    trace_id: str


class Pipeline:
    """The full RAG pipeline."""

    def __init__(
        self,
        cfg: AppConfig,
        symbol_table: SymbolTable,
        embedder: Embedder | None = None,
        vector_store: VectorStore | None = None,
        graph_store: GraphStore | None = None,
        router_llm: LLMClient | None = None,
        generation_llm: LLMClient | None = None,
    ) -> None:
        self.cfg = cfg
        self.symbol_table = symbol_table

        # Initialize components (lazy or injected)
        self.embedder = embedder or create_embedder(cfg.embedding)
        self.vector_store = vector_store or VectorStore(cfg.vector_store, self.embedder.dimensions)
        self.graph_store = graph_store or GraphStore(cfg.graph_db)

        # LLM clients
        if router_llm is not None:
            self.router_llm = router_llm
        elif cfg.llm.router.strategy == "llm":
            self.router_llm = create_router_llm(cfg.llm.router)
        else:
            self.router_llm = None

        self.generation_llm = generation_llm or create_generation_llm(cfg.llm.generation)

    def ask(self, query: str) -> AnswerResult:
        """Run the full pipeline: query -> answer (§17)."""
        start_time = time.time()

        # 1. Candidate extraction (§9)
        candidates = extract_candidates(
            query, self.symbol_table, self.symbol_table.file_index,
        )
        logger.info(f"Candidates: symbols={candidates.symbol_hits}, path={candidates.path_scope}")

        # 2. Route query (§10)
        plan = route_query(query, candidates, self.cfg, self.router_llm)

        # 3. Run enabled retrievers (§11)
        raw_results: list[list[ChunkResult]] = []

        # Determine file path scope
        file_filter = candidates.path_scope

        if plan.should_run("lexical", self.cfg):
            lexical_results = lexical_search(
                candidates.symbol_hits, self.symbol_table, query=query,
            )
            raw_results.append(lexical_results)
            plan.mark_ran("lexical")
            logger.info(f"Lexical: {len(lexical_results)} results")

        if plan.should_run("semantic", self.cfg):
            semantic_results = semantic_search(
                query, self.embedder, self.vector_store, self.symbol_table,
                top_k=self.cfg.retrieval.semantic.top_k,
                file_path_filter=file_filter,
            )
            raw_results.append(semantic_results)
            plan.mark_ran("semantic")
            logger.info(f"Semantic: {len(semantic_results)} results")

        if plan.should_run("structural", self.cfg):
            if hasattr(self.graph_store, "is_available") and not self.graph_store.is_available():
                logger.warning("Graph store is not available, skipping structural search")
            else:
                structural_results = structural_search(
                    target_symbol=plan.weights.target_symbol,
                    direction=plan.weights.structural_direction,
                    graph_store=self.graph_store,
                    symbol_table=self.symbol_table,
                    max_hops=self.cfg.retrieval.structural.max_hops,
                )
                raw_results.append(structural_results)
                plan.mark_ran("structural")
                logger.info(f"Structural: {len(structural_results)} results")

        # 4. Fusion (§12) — always on
        if raw_results:
            fused = reciprocal_rank_fusion(
                raw_results, k=self.cfg.retrieval.fusion.rrf_k,
            )
        else:
            fused = []
        logger.info(f"Fused: {len(fused)} results")

        # 5. Reranker (§13) — optional
        reranked = rerank(query, fused, self.cfg.retrieval.reranker)
        logger.info(f"After reranker: {len(reranked)} results")

        # 6. Context assembly (§14)
        target_chunk_id = None
        if plan.weights.target_symbol:
            result = self.symbol_table.resolve(plan.weights.target_symbol)
            if result and result.chunk_ids:
                target_chunk_id = result.chunk_ids[0]

        context = assemble_context(
            reranked, self.graph_store, self.cfg.context_assembly,
            target_symbol_chunk_id=target_chunk_id,
        )
        logger.info(f"Context: {len(context.chunks)} chunks, ~{context.total_tokens} tokens")
        for i, chunk in enumerate(context.chunks):
            logger.info(f"  Chunk {i+1}: {chunk.file_path}:{chunk.start_line}-{chunk.end_line} ({chunk.name})")

        # 7. Generation (§15)
        response = generate(
            query, context, self.generation_llm,
            max_tokens=self.cfg.llm.generation.max_tokens,
            temperature=self.cfg.llm.generation.temperature,
        )

        # 8. Citation validation (§16)
        repo_files = self.symbol_table.get_all_files()
        citation_check = validate_citations(
            response, context.chunk_ids,
            self.symbol_table, repo_files,
        )

        # 9. Log (§17)
        latency_ms = int((time.time() - start_time) * 1000)
        active_strategies = [
            s for s in ("lexical", "semantic", "structural") if plan.ran(s)
        ]

        record = {
            "id": str(uuid4()),
            "timestamp": now_iso(),
            "query": query,
            "router_weights": {
                "lexical": plan.weights.lexical,
                "semantic": plan.weights.semantic,
                "structural": plan.weights.structural,
                "structural_direction": plan.weights.structural_direction,
                "target_symbol": plan.weights.target_symbol,
            },
            "active_strategies": active_strategies,
            "retrieved_chunk_ids": list(context.chunk_ids),
            "citation_check": citation_check.to_dict(),
            "response": response,
            "latency_ms": latency_ms,
        }

        if self.cfg.logging.mode == "full":
            record["full_system_prompt"] = GENERATION_SYSTEM_PROMPT
            record["full_user_prompt"] = context.rendered_text

        append_jsonl(self.cfg.logging.prompts_log_path, record)

        logger.info(
            f"Answer generated in {latency_ms}ms | "
            f"strategies={active_strategies} | "
            f"citations_valid={citation_check.all_valid}"
        )

        return AnswerResult(
            response=response,
            citation_check=citation_check,
            trace_id=record["id"],
        )

    def close(self) -> None:
        """Clean up resources."""
        if hasattr(self, 'vector_store') and self.vector_store:
            self.vector_store.close()
        if hasattr(self, 'graph_store') and self.graph_store:
            self.graph_store.close()
