"""Structural retrieval — Neo4j graph traversal, bounded 1-2 hops (§11).

Direction (incoming/outgoing/both) comes from the router.
Always bounded — never unbounded traversal.
"""

from __future__ import annotations

from src.graph_store import GraphStore
from src.symbol_table import SymbolTable
from src.retrieval.lexical import ChunkResult, chunk_to_result


def structural_search(
    target_symbol: str | None,
    direction: str | None,
    graph_store: GraphStore,
    symbol_table: SymbolTable,
    max_hops: int = 2,
) -> list[ChunkResult]:
    """Neo4j traversal for structural retrieval (§11).

    Uses CALLS edges to find callers/callees of the target symbol.
    Also traverses variable dependencies if target is a variable/constant.
    Direction: "incoming" (who calls X), "outgoing" (what X calls), "both".
    Always bounded to max_hops.
    """
    if not target_symbol:
        return []

    # Check if graph store is available
    if hasattr(graph_store, "is_available") and not graph_store.is_available():
        return []

    # Resolve symbol to get its qualified name
    result = symbol_table.resolve(target_symbol)
    if result is None:
        return []

    # Get the chunk to find its qualified name and node type
    chunk = symbol_table.get_chunk(result.chunk_ids[0])
    if chunk is None:
        return []

    qualified_name = chunk.qualified_name
    results: list[ChunkResult] = []
    seen: set[str] = set()

    # Also include the target itself
    if chunk.chunk_id not in seen:
        seen.add(chunk.chunk_id)
        results.append(chunk_to_result(chunk, 1.0, "structural"))

    # If the target is a variable or constant, retrieve its dependent readers/writers
    if chunk.node_type in ("variable", "constant") and hasattr(graph_store, "get_variable_dependents"):
        dependents = graph_store.get_variable_dependents(chunk.name)
        for dep in dependents:
            cid = dep.get("id")
            if cid and cid not in seen:
                seen.add(cid)
                c = symbol_table.get_chunk(cid)
                if c is not None:
                    results.append(chunk_to_result(c, 0.85, "structural"))
        return results

    direction = direction or "both"

    if direction in ("incoming", "both"):
        # Who calls this? (incoming CALLS edges)
        callers = graph_store.get_callers(qualified_name, max_hops=max_hops)
        for caller in callers:
            cid = caller.get("id")
            if cid and cid not in seen:
                seen.add(cid)
                c = symbol_table.get_chunk(cid)
                if c is not None:
                    results.append(chunk_to_result(c, 0.8, "structural"))

    if direction in ("outgoing", "both"):
        # What does this call? (outgoing CALLS edges)
        callees = graph_store.get_callees(qualified_name, max_hops=max_hops)
        for callee in callees:
            cid = callee.get("id")
            if cid and cid not in seen:
                seen.add(cid)
                c = symbol_table.get_chunk(cid)
                if c is not None:
                    results.append(chunk_to_result(c, 0.7, "structural"))

    return results
