"""Tests for GraphStore batching methods and resilience."""

from unittest.mock import MagicMock
from src.chunker import CodeChunk
from src.config import GraphDBConfig
from src.graph_store import GraphStore


def _make_chunk(cid: str, name: str, node_type: str = "function") -> CodeChunk:
    return CodeChunk(
        chunk_id=cid,
        text="",
        raw_code=f"def {name}(): pass",
        node_type=node_type,
        name=name,
        qualified_name=f"mod.{name}",
        file_path="src/mod.py",
        start_line=1,
        end_line=5,
        parent_name=None,
        docstring=None,
        signature=f"{name}()",
        decorators=[],
        artifact_type="source",
    )


def test_batch_run_executes_in_chunks():
    cfg = GraphDBConfig(provider="neo4j", uri="bolt://localhost:7687", user_env="u", password_env="p")
    store = GraphStore(cfg)
    store._get_driver = MagicMock()
    mock_session = MagicMock()
    store._get_driver.return_value.session.return_value.__enter__.return_value = mock_session

    items = [{"id": i} for i in range(1200)]
    store._batch_run("UNWIND $batch AS row MERGE (n {id: row.id})", items, batch_size=500)

    # 1200 items with batch size 500 -> 3 batches (500, 500, 200)
    assert mock_session.run.call_count == 3


def test_add_chunk_nodes_batch():
    cfg = GraphDBConfig(provider="neo4j", uri="bolt://localhost:7687", user_env="u", password_env="p")
    store = GraphStore(cfg)
    store._batch_run = MagicMock()

    chunks = [
        _make_chunk("c1", "fn1", "function"),
        _make_chunk("c2", "MyClass", "class"),
        _make_chunk("c3", "MAX_LIMIT", "constant"),
    ]
    store.add_chunk_nodes_batch(chunks)

    # Should call _batch_run for each node label group
    assert store._batch_run.call_count >= 3


def test_is_available_resilience():
    cfg = GraphDBConfig(provider="neo4j", uri="bolt://localhost:7687", user_env="u", password_env="p")
    store = GraphStore(cfg)
    store._get_driver = MagicMock(side_effect=Exception("Connection refused"))

    assert store.is_available() is False
