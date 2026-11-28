"""Router — weighted, not single-strategy (§10).

Outputs confidence weights (0.0-1.0) for each retrieval strategy.
Supports LLM-based routing (with heuristic fallback) and pure heuristic mode.
A strategy only runs if BOTH enabled in config AND weight >= threshold.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field

from src.config import AppConfig
from src.llm import LLMClient
from src.retrieval.candidate_extraction import Candidates

logger = logging.getLogger(__name__)


ROUTER_PROMPT = """You are an intelligent query classifier for a Code-Aware RAG system.
Your task is to analyze a user's question about a codebase and determine the best retrieval strategies to find the answer.
You need to do this so the system can fetch the exact code chunks the user needs before generating an answer.

You have three retrieval strategies at your disposal. You must output a confidence weight (0.0 to 1.0) for each:
1. "lexical": Keyword-based search. High weight for specific variable names, exact strings, or distinct function names.
2. "semantic": Vector-based search. High weight for conceptual questions, general descriptions, or when looking for features/logic without knowing exact names.
3. "structural": Graph-based call tree search. High weight for questions about dependencies, callers, callees, or impact ("who calls this?", "what does this call?").

Note: If the user asks about an "llm call", "database connection", or similar actions, they are asking about how those things happen *within the codebase being queried*, so you should infer they want code related to those concepts and score semantic/lexical highly.

Respond ONLY with valid JSON matching this exact schema:
{{"lexical": <0.0-1.0>, "semantic": <0.0-1.0>, "structural": <0.0-1.0>,
  "structural_direction": "incoming" | "outgoing" | "both" | null,
  "target_symbol": "<one of the candidates, or null>"}}

Question: "{query}"
Candidates: {candidates}
"""


@dataclass
class RetrievalWeights:
    """Weights for each retrieval strategy."""
    lexical: float = 0.0
    semantic: float = 0.0
    structural: float = 0.0
    structural_direction: str | None = None  # "incoming" | "outgoing" | "both"
    target_symbol: str | None = None


@dataclass
class RetrievalPlan:
    """Plan for which retrieval strategies to run with what weights."""
    weights: RetrievalWeights
    candidates: Candidates
    _ran: set = field(default_factory=set)

    def should_run(self, strategy: str, cfg: AppConfig) -> bool:
        """Check if a strategy should run: enabled in config AND weight >= threshold."""
        enabled_map = {
            "lexical": cfg.retrieval.lexical.enabled,
            "semantic": cfg.retrieval.semantic.enabled,
            "structural": cfg.retrieval.structural.enabled,
        }
        weight_map = {
            "lexical": self.weights.lexical,
            "semantic": self.weights.semantic,
            "structural": self.weights.structural,
        }
        enabled = enabled_map.get(strategy, False)
        weight = weight_map.get(strategy, 0.0)
        threshold = cfg.retrieval.router.min_confidence_threshold
        return enabled and weight >= threshold

    def mark_ran(self, strategy: str) -> None:
        self._ran.add(strategy)

    def ran(self, strategy: str) -> bool:
        return strategy in self._ran


def heuristic_weights(query: str, candidates: Candidates) -> RetrievalWeights:
    """Heuristic fallback for routing (§10).

    Rules:
    - symbol hit + "who calls"/"where is" → high structural weight
    - symbol hit + "what does" → high lexical weight
    - no symbol hit → semantic weight 1.0, others 0
    """
    query_lower = query.lower()

    has_symbols = len(candidates.symbol_hits) > 0
    target = candidates.symbol_hits[0] if candidates.symbol_hits else None

    # Structural indicators
    structural_incoming = any(p in query_lower for p in [
        "who calls", "where is", "what calls", "what would break",
        "callers of", "used by", "called by", "blast radius",
        "what depends on", "impact of changing",
    ])
    structural_outgoing = any(p in query_lower for p in [
        "calls to", "dependencies of", "what functions does",
        "what does it call", "what does it depend",
    ])

    # Lexical indicators
    lexical_indicators = any(p in query_lower for p in [
        "what does", "how does", "explain", "show me", "find",
        "what is", "where is", "definition of",
    ])

    if has_symbols and structural_incoming:
        return RetrievalWeights(
            lexical=0.6, semantic=0.2, structural=0.9,
            structural_direction="incoming", target_symbol=target,
        )
    elif has_symbols and structural_outgoing:
        return RetrievalWeights(
            lexical=0.6, semantic=0.3, structural=0.8,
            structural_direction="outgoing", target_symbol=target,
        )
    elif has_symbols and lexical_indicators:
        return RetrievalWeights(
            lexical=0.9, semantic=0.5, structural=0.3,
            target_symbol=target,
        )
    elif has_symbols:
        return RetrievalWeights(
            lexical=0.8, semantic=0.5, structural=0.4,
            target_symbol=target,
        )
    else:
        # Check if query has quoted phrases (e.g. error message, exact code snippet)
        has_quotes = bool(re.findall(r'["\']([^"\']{2,})["\']', query))
        if has_quotes:
            return RetrievalWeights(
                lexical=0.9, semantic=0.6, structural=0.0,
            )
        # No symbol hit → semantic search
        return RetrievalWeights(
            lexical=0.0, semantic=1.0, structural=0.0,
        )


def route_query(
    query: str,
    candidates: Candidates,
    cfg: AppConfig,
    router_llm: LLMClient | None = None,
) -> RetrievalPlan:
    """Route a query to retrieval strategies (§10).

    Uses LLM routing with heuristic fallback, or pure heuristic mode.
    """
    if cfg.llm.router.strategy == "llm" and router_llm is not None:
        try:
            raw = router_llm.generate(
                system_prompt="Respond with valid JSON only.",
                user_prompt=ROUTER_PROMPT.format(
                    query=query,
                    candidates=candidates.symbol_hits,
                ),
                max_tokens=150,
                temperature=0.0,
            )

            # Try to parse JSON from the response
            raw = raw.strip()
            if "```json" in raw:
                raw = raw.split("```json", 1)[1].split("```", 1)[0].strip()
            elif "```" in raw:
                raw = raw.split("```", 1)[1].split("```", 1)[0].strip()
            elif not raw.startswith("{") and "{" in raw and "}" in raw:
                start = raw.find("{")
                end = raw.rfind("}") + 1
                raw = raw[start:end].strip()

            parsed = json.loads(raw)
            weights = RetrievalWeights(
                lexical=float(parsed.get("lexical", 0.0)),
                semantic=float(parsed.get("semantic", 0.0)),
                structural=float(parsed.get("structural", 0.0)),
                structural_direction=parsed.get("structural_direction"),
                target_symbol=parsed.get("target_symbol"),
            )
            
            if weights.lexical == 0.0 and weights.semantic == 0.0 and weights.structural == 0.0:
                logger.warning("LLM router returned all 0s, falling back to heuristic")
                weights = heuristic_weights(query, candidates)
                
            logger.info(f"LLM router weights: L={weights.lexical} S={weights.semantic} St={weights.structural}")
            return RetrievalPlan(weights=weights, candidates=candidates)

        except (json.JSONDecodeError, KeyError, TypeError, TimeoutError) as e:
            logger.warning(f"LLM router failed ({e}), falling back to heuristic")
            weights = heuristic_weights(query, candidates)
    else:
        weights = heuristic_weights(query, candidates)

    logger.info(f"Heuristic router weights: L={weights.lexical} S={weights.semantic} St={weights.structural}")
    return RetrievalPlan(weights=weights, candidates=candidates)
