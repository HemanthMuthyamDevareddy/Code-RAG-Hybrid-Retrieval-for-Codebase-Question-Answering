"""Tests for incremental indexing, hashing, and vector deletion."""

import tempfile
from pathlib import Path
from unittest.mock import MagicMock
from src.ingest import compute_file_hash
from src.vector_store import VectorStore
from src.config import VectorStoreConfig


def test_compute_file_hash(tmp_path):
    f1 = tmp_path / "a.py"
    f1.write_text("x = 1")
    h1 = compute_file_hash(str(f1))

    f2 = tmp_path / "b.py"
    f2.write_text("x = 1")
    h2 = compute_file_hash(str(f2))

    # Identical content -> identical hash
    assert h1 == h2

    # Modified content -> different hash
    f1.write_text("x = 2")
    h3 = compute_file_hash(str(f1))
    assert h1 != h3


def test_vector_store_delete_by_file():
    cfg = VectorStoreConfig(provider="qdrant_local", path="./data/qdrant", collection_name="test_col")
    store = VectorStore(cfg, dimensions=128)
    mock_client = MagicMock()
    store._get_client = MagicMock(return_value=mock_client)

    store.delete_by_file("src/foo.py")

    mock_client.delete.assert_called_once()
    call_kwargs = mock_client.delete.call_args[1]
    assert call_kwargs["collection_name"] == "test_col"


def test_vector_store_delete_by_chunk_ids():
    cfg = VectorStoreConfig(provider="qdrant_local", path="./data/qdrant", collection_name="test_col")
    store = VectorStore(cfg, dimensions=128)
    mock_client = MagicMock()
    store._get_client = MagicMock(return_value=mock_client)

    store.delete_by_chunk_ids(["chunk_1", "chunk_2"])

    mock_client.delete.assert_called_once()
