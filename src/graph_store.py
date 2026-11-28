"""Neo4j graph store wrapper — schema per §8.

Node labels: File, Module, Class, Function, Method, External
Edges: CONTAINS, INHERITS, IMPORTS, CALLS (with resolution/confidence/line)

All traversals bounded to 1-2 hops — never unbounded.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from neo4j import GraphDatabase

from src.config import GraphDBConfig
from src.chunker import CodeChunk

logger = logging.getLogger(__name__)


@dataclass
class GraphNode:
    """A node retrieved from the graph."""
    id: str
    name: str
    qualified_name: str
    file_path: str
    start_line: int
    end_line: int
    labels: list[str]


@dataclass
class CallEdge:
    """A CALLS edge from the graph."""
    caller_id: str
    callee_id: str
    resolution: str  # "exact" | "inferred" | "unresolved"
    confidence: float | None
    line: int


class GraphStore:
    """Neo4j graph store for code structure."""

    def __init__(self, cfg: GraphDBConfig) -> None:
        self._cfg = cfg
        self._driver = None
        self._available: bool | None = None

    def _get_driver(self):
        if self._driver is None:
            logger.info(f"Connecting to Neo4j at {self._cfg.uri}")
            self._driver = GraphDatabase.driver(
                self._cfg.uri,
                auth=(self._cfg.user, self._cfg.password),
                connection_timeout=2.0,
            )
        return self._driver

    def is_available(self) -> bool:
        """Check if Neo4j is reachable without raising unhandled exceptions."""
        if self._available is not None:
            return self._available
        try:
            driver = self._get_driver()
            with driver.session() as session:
                session.run("RETURN 1")
            self._available = True
            return True
        except Exception as e:
            logger.warning(f"Neo4j is not available ({e}); graph operations will be bypassed.")
            self._available = False
            return False

    def _run(self, query: str, **params) -> list[dict]:
        """Execute a Cypher query and return results as dicts."""
        try:
            driver = self._get_driver()
            with driver.session() as session:
                result = session.run(query, **params)
                return [record.data() for record in result]
        except Exception as e:
            logger.warning(f"Neo4j query failed: {e}")
            return []

    def _batch_run(self, query: str, items: list[dict], batch_size: int = 500) -> None:
        """Execute a batch Cypher query using UNWIND $batch."""
        if not items:
            return
        try:
            driver = self._get_driver()
            with driver.session() as session:
                for i in range(0, len(items), batch_size):
                    batch = items[i:i + batch_size]
                    session.run(query, batch=batch)
        except Exception as e:
            logger.warning(f"Neo4j batch query failed: {e}")

    # ------------------------------------------------------------------
    # Schema setup
    # ------------------------------------------------------------------

    def setup_schema(self) -> None:
        """Create indexes and constraints for the graph schema."""
        queries = [
            "CREATE INDEX IF NOT EXISTS FOR (f:File) ON (f.file_path)",
            "CREATE INDEX IF NOT EXISTS FOR (m:Module) ON (m.name)",
            "CREATE INDEX IF NOT EXISTS FOR (c:Class) ON (c.qualified_name)",
            "CREATE INDEX IF NOT EXISTS FOR (fn:Function) ON (fn.qualified_name)",
            "CREATE INDEX IF NOT EXISTS FOR (mt:Method) ON (mt.qualified_name)",
            "CREATE INDEX IF NOT EXISTS FOR (v:Variable) ON (v.name)",
            "CREATE INDEX IF NOT EXISTS FOR (v:Variable) ON (v.qualified_name)",
            "CREATE INDEX IF NOT EXISTS FOR (cfg:ConfigFile) ON (cfg.file_path)",
            "CREATE INDEX IF NOT EXISTS FOR (e:External) ON (e.name)",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (fn:Function) REQUIRE fn.id IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (mt:Method) REQUIRE mt.id IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (c:Class) REQUIRE c.id IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (v:Variable) REQUIRE v.id IS UNIQUE",
        ]
        for q in queries:
            try:
                self._run(q)
            except Exception as e:
                logger.warning(f"Schema setup query failed (may already exist): {e}")

    def clear_all(self) -> None:
        """Delete all nodes and edges — for re-ingestion."""
        self._run("MATCH (n) DETACH DELETE n")
        logger.info("Cleared all graph data")

    def delete_file_subgraph(self, file_path: str) -> None:
        """Atomically detach and delete a file and all its contained nodes."""
        self._run(
            "MATCH (f:File {file_path: $path}) "
            "OPTIONAL MATCH (f)-[:CONTAINS*1..3]->(child) "
            "DETACH DELETE child, f",
            path=file_path,
        )
        logger.info(f"Deleted subgraph for file: {file_path}")

    # ------------------------------------------------------------------
    # Pass 1: Hierarchy edges (CONTAINS, INHERITS, IMPORTS)
    # ------------------------------------------------------------------

    def add_file_node(self, file_path: str) -> None:
        """Create a File node."""
        self._run(
            "MERGE (f:File {file_path: $path}) "
            "SET f.name = $name",
            path=file_path,
            name=file_path.split("/")[-1],
        )

    def add_module_node(self, name: str, file_path: str) -> None:
        """Create a Module node."""
        self._run(
            "MERGE (m:Module {name: $name}) "
            "SET m.file_path = $path",
            name=name,
            path=file_path,
        )

    def add_chunk_node(self, chunk: CodeChunk) -> None:
        """Create a Function/Method/Class node from a chunk."""
        label = {
            "function": "Function",
            "method": "Method",
            "class": "Class",
        }.get(chunk.node_type, "Function")

        self._run(
            f"MERGE (n:{label} {{id: $id}}) "
            f"SET n.name = $name, n.qualified_name = $qname, "
            f"n.file_path = $path, n.start_line = $start, n.end_line = $end",
            id=chunk.chunk_id,
            name=chunk.name,
            qname=chunk.qualified_name,
            path=chunk.file_path,
            start=chunk.start_line,
            end=chunk.end_line,
        )

    def add_hierarchy_edges(self, chunks: list[CodeChunk], file_path: str) -> None:
        """Add CONTAINS edges: File → Class, File → Function, Class → Method.

        Built in Pass 1 — direct from AST, no resolution needed.
        """
        self.add_file_node(file_path)

        for chunk in chunks:
            self.add_chunk_node(chunk)

            if chunk.node_type == "class":
                # File → Class
                self._run(
                    "MATCH (f:File {file_path: $path}) "
                    "MATCH (c:Class {id: $id}) "
                    "MERGE (f)-[:CONTAINS]->(c)",
                    path=file_path,
                    id=chunk.chunk_id,
                )
            elif chunk.node_type == "function":
                # File → Function
                self._run(
                    "MATCH (f:File {file_path: $path}) "
                    "MATCH (fn:Function {id: $id}) "
                    "MERGE (f)-[:CONTAINS]->(fn)",
                    path=file_path,
                    id=chunk.chunk_id,
                )
            elif chunk.node_type == "method":
                # Class → Method (find parent class by name in same file)
                if chunk.parent_name:
                    self._run(
                        "MATCH (c:Class {file_path: $path}) "
                        "WHERE c.name = $class_name "
                        "MATCH (m:Method {id: $id}) "
                        "MERGE (c)-[:CONTAINS]->(m)",
                        path=file_path,
                        class_name=chunk.parent_name,
                        id=chunk.chunk_id,
                    )

    def add_inherits_edge(self, child_class_name: str, parent_class_name: str,
                          file_path: str) -> None:
        """Add INHERITS edge: ChildClass → ParentClass.

        Built in Pass 1 — direct from AST base-class list.
        """
        # Try to find the parent class in the graph
        self._run(
            "MATCH (child:Class) WHERE child.name = $child AND child.file_path = $path "
            "OPTIONAL MATCH (parent:Class) WHERE parent.name = $parent "
            "WITH child, parent WHERE parent IS NOT NULL "
            "MERGE (child)-[:INHERITS]->(parent)",
            child=child_class_name,
            parent=parent_class_name,
            path=file_path,
        )

    def add_imports_edge(self, from_module: str, to_module: str) -> None:
        """Add IMPORTS edge: Module → Module.

        Built in Pass 1.
        """
        self._run(
            "MERGE (a:Module {name: $from_mod}) "
            "MERGE (b:Module {name: $to_mod}) "
            "MERGE (a)-[:IMPORTS]->(b)",
            from_mod=from_module,
            to_mod=to_module,
        )

    # ------------------------------------------------------------------
    # Pass 2: Call edges
    # ------------------------------------------------------------------

    def add_call_edge(
        self,
        caller: str,
        callee: str,
        resolution: str,
        confidence: float | None,
        line: int,
    ) -> None:
        """Add a CALLS edge with resolution metadata.

        For unresolved calls, callee is "external::name" and we create
        an External marker node.
        """
        conf_val = confidence if confidence is not None else -1.0
        if resolution == "unresolved":
            # Create External marker node
            ext_name = callee.replace("external::", "")
            self._run(
                "MATCH (caller) WHERE caller.id = $caller_id "
                "MERGE (ext:External {name: $ext_name}) "
                "MERGE (caller)-[:CALLS {resolution: $res, line: $line}]->(ext)",
                caller_id=caller,
                ext_name=ext_name,
                res=resolution,
                line=line,
            )
        else:
            self._run(
                "MATCH (caller) WHERE caller.id = $caller_id "
                "MATCH (callee) WHERE callee.id = $callee_id "
                "MERGE (caller)-[:CALLS {resolution: $res, confidence: $conf, line: $line}]->(callee)",
                caller_id=caller,
                callee_id=callee,
                res=resolution,
                conf=conf_val,
                line=line,
            )

    # ------------------------------------------------------------------
    # Batch insertion methods (UNWIND $batch)
    # ------------------------------------------------------------------

    def add_chunk_nodes_batch(self, chunks: list[CodeChunk]) -> None:
        """Batch insert Function, Method, Class, Variable, and Config nodes."""
        by_label = defaultdict(list)
        for c in chunks:
            label = {
                "function": "Function",
                "method": "Method",
                "class": "Class",
                "variable": "Variable",
                "constant": "Variable",
                "config": "ConfigFile",
            }.get(c.node_type, "Function")
            by_label[label].append({
                "id": c.chunk_id,
                "name": c.name,
                "qname": c.qualified_name,
                "path": c.file_path,
                "start": c.start_line,
                "end": c.end_line,
            })

        for label, rows in by_label.items():
            self._batch_run(
                f"UNWIND $batch AS row "
                f"MERGE (n:{label} {{id: row.id}}) "
                f"SET n.name = row.name, n.qualified_name = row.qname, "
                f"n.file_path = row.path, n.start_line = row.start, n.end_line = row.end",
                rows,
            )

    def add_file_nodes_batch(self, file_paths: list[str]) -> None:
        """Batch insert File nodes."""
        rows = [{"path": p, "name": p.split("/")[-1]} for p in file_paths]
        self._batch_run(
            "UNWIND $batch AS row "
            "MERGE (f:File {file_path: row.path}) "
            "SET f.name = row.name",
            rows,
        )

    def add_module_nodes_batch(self, modules: list[dict]) -> None:
        """Batch insert Module nodes."""
        self._batch_run(
            "UNWIND $batch AS row "
            "MERGE (m:Module {name: row.name}) "
            "SET m.file_path = row.path",
            modules,
        )

    def add_hierarchy_edges_batch(self, edges: list[dict]) -> None:
        """Batch insert CONTAINS edges."""
        file_edges = [e for e in edges if e.get("type") == "file"]
        class_edges = [e for e in edges if e.get("type") == "class"]

        if file_edges:
            self._batch_run(
                "UNWIND $batch AS row "
                "MATCH (f:File {file_path: row.file_path}) "
                "MATCH (c {id: row.child_id}) "
                "MERGE (f)-[:CONTAINS]->(c)",
                file_edges,
            )
        if class_edges:
            self._batch_run(
                "UNWIND $batch AS row "
                "MATCH (c:Class {file_path: row.file_path}) WHERE c.name = row.class_name "
                "MATCH (m {id: row.child_id}) "
                "MERGE (c)-[:CONTAINS]->(m)",
                class_edges,
            )

    def add_inherits_edges_batch(self, items: list[dict]) -> None:
        """Batch insert INHERITS edges."""
        self._batch_run(
            "UNWIND $batch AS row "
            "MATCH (child:Class) WHERE child.name = row.child AND child.file_path = row.path "
            "MATCH (parent:Class) WHERE parent.name = row.parent "
            "MERGE (child)-[:INHERITS]->(parent)",
            items,
        )

    def add_imports_edges_batch(self, items: list[dict]) -> None:
        """Batch insert IMPORTS edges."""
        self._batch_run(
            "UNWIND $batch AS row "
            "MERGE (a:Module {name: row.from_mod}) "
            "MERGE (b:Module {name: row.to_mod}) "
            "MERGE (a)-[:IMPORTS]->(b)",
            items,
        )

    def add_call_edges_batch(self, calls: list[dict]) -> None:
        """Batch insert CALLS edges."""
        resolved = [c for c in calls if c.get("resolution") != "unresolved"]
        unresolved = [c for c in calls if c.get("resolution") == "unresolved"]

        if resolved:
            self._batch_run(
                "UNWIND $batch AS row "
                "MATCH (caller {id: row.caller}) "
                "MATCH (callee {id: row.callee}) "
                "MERGE (caller)-[r:CALLS {resolution: row.resolution, line: row.line}]->(callee) "
                "SET r.confidence = row.confidence",
                resolved,
            )
        if unresolved:
            self._batch_run(
                "UNWIND $batch AS row "
                "MATCH (caller {id: row.caller}) "
                "MERGE (ext:External {name: row.ext_name}) "
                "MERGE (caller)-[:CALLS {resolution: row.resolution, line: row.line}]->(ext)",
                unresolved,
            )

    def add_variable_edges_batch(self, usages: list[dict]) -> None:
        """Batch insert READS and WRITES variable edges."""
        reads = [u for u in usages if u.get("usage_type") == "read"]
        writes = [u for u in usages if u.get("usage_type") == "write"]

        if reads:
            self._batch_run(
                "UNWIND $batch AS row "
                "MATCH (caller {id: row.caller_id}) "
                "MATCH (v:Variable) WHERE v.name = row.var_name AND (row.file_path IS NULL OR v.file_path = row.file_path) "
                "MERGE (caller)-[:READS]->(v)",
                reads,
            )
        if writes:
            self._batch_run(
                "UNWIND $batch AS row "
                "MATCH (caller {id: row.caller_id}) "
                "MATCH (v:Variable) WHERE v.name = row.var_name AND (row.file_path IS NULL OR v.file_path = row.file_path) "
                "MERGE (caller)-[:WRITES]->(v)",
                writes,
            )

    def get_variable_dependents(self, var_name: str) -> list[dict]:
        """Find functions/methods that read or write a specific variable."""
        return self._run(
            "MATCH (v:Variable) WHERE v.name = $name OR v.qualified_name = $name "
            "MATCH (caller)-[:READS|WRITES]->(v) "
            "RETURN DISTINCT caller.name AS name, caller.qualified_name AS qualified_name, "
            "caller.file_path AS file_path, caller.id AS id "
            "LIMIT 50",
            name=var_name,
        )

    # ------------------------------------------------------------------
    # Query-time traversals (bounded, with confidence gating)
    # ------------------------------------------------------------------

    def get_callers(self, qualified_name: str, max_hops: int = 2) -> list[dict]:
        """'Where is X called?' — incoming CALLS edges, bounded with confidence gating."""
        max_hops = min(max_hops, 4)
        results = self._run(
            f"MATCH (target) WHERE target.qualified_name = $name "
            f"MATCH path = (target)<-[c:CALLS*1..{max_hops}]-(caller) "
            f"WHERE ALL(r IN relationships(path) WHERE r.resolution = 'exact' OR coalesce(r.confidence, 1.0) >= 0.7) "
            f"RETURN DISTINCT caller.name AS name, caller.qualified_name AS qualified_name, "
            f"caller.file_path AS file_path, caller.id AS id, length(path) AS depth "
            f"ORDER BY depth ASC, caller.file_path "
            f"LIMIT 50",
            name=qualified_name,
        )
        return results

    def get_callees(self, qualified_name: str, max_hops: int = 2) -> list[dict]:
        """'What does X call?' — outgoing CALLS edges, bounded with confidence gating."""
        max_hops = min(max_hops, 4)
        results = self._run(
            f"MATCH (source) WHERE source.qualified_name = $name "
            f"MATCH path = (source)-[c:CALLS*1..{max_hops}]->(target) "
            f"WHERE ALL(r IN relationships(path) WHERE r.resolution = 'exact' OR coalesce(r.confidence, 1.0) >= 0.7) "
            f"RETURN DISTINCT target.name AS name, target.qualified_name AS qualified_name, "
            f"target.file_path AS file_path, target.id AS id, length(path) AS depth "
            f"ORDER BY depth ASC, target.file_path "
            f"LIMIT 50",
            name=qualified_name,
        )
        return results

    def get_blast_radius(self, qualified_name: str, max_hops: int = 2) -> list[dict]:
        """'What would break if I change X?' — incoming callers, bounded."""
        return self.get_callers(qualified_name, max_hops=max_hops)

    def get_file_children(self, file_path: str) -> list[dict]:
        """Hierarchy browse: File → children (used by context assembler)."""
        return self._run(
            "MATCH (f:File {file_path: $path})-[:CONTAINS]->(child) "
            "RETURN child.name AS name, child.qualified_name AS qualified_name, "
            "child.id AS id, labels(child) AS labels",
            path=file_path,
        )

    def get_class_methods(self, class_id: str) -> list[dict]:
        """Get methods of a class via CONTAINS edges."""
        return self._run(
            "MATCH (c {id: $id})-[:CONTAINS]->(m) "
            "RETURN m.name AS name, m.qualified_name AS qualified_name, "
            "m.id AS id, m.start_line AS start_line, m.end_line AS end_line",
            id=class_id,
        )

    def get_neighbors(self, chunk_id: str, max_hops: int = 1) -> list[dict]:
        """Get direct graph neighbors (any edge type), bounded."""
        max_hops = min(max_hops, 2)
        return self._run(
            f"MATCH (n {{id: $id}})-[*1..{max_hops}]-(neighbor) "
            f"WHERE neighbor.id IS NOT NULL "
            f"RETURN DISTINCT neighbor.name AS name, neighbor.qualified_name AS qualified_name, "
            f"neighbor.file_path AS file_path, neighbor.id AS id "
            f"LIMIT 50",
            id=chunk_id,
        )

    def close(self) -> None:
        """Close the driver."""
        if self._driver is not None:
            try:
                self._driver.close()
            except Exception:
                pass
            self._driver = None
            self._available = None
