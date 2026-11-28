"""Tests for configuration file chunking and symbol indexing."""

import pytest
from src.chunker import config_to_chunks
from src.symbol_table import SymbolTable


def test_chunk_yaml_config():
    yaml_content = """
project:
  name: "code-rag"
  version: "1.0.0"

chunking:
  max_tokens: 512
  include_docstring: true

retrieval:
  semantic:
    top_k: 20
"""
    chunks = config_to_chunks("config.yaml", yaml_content)
    assert len(chunks) == 3
    names = {c.name for c in chunks}
    assert "project" in names
    assert "chunking" in names
    assert "retrieval" in names

    for c in chunks:
        assert c.artifact_type == "config"
        assert c.node_type == "config"


def test_chunk_json_config():
    json_content = """{
  "database": {
    "host": "localhost",
    "port": 5432
  },
  "auth": {
    "jwt_secret": "xyz"
  }
}"""
    chunks = config_to_chunks("settings.json", json_content)
    assert len(chunks) == 2
    names = {c.name for c in chunks}
    assert "database" in names
    assert "auth" in names


def test_chunk_env_config():
    env_content = """# App settings
PORT=8000
HOST=127.0.0.1
DEBUG=True
"""
    chunks = config_to_chunks(".env", env_content)
    assert len(chunks) == 1
    assert chunks[0].artifact_type == "config"
    assert "PORT=8000" in chunks[0].raw_code


def test_symbol_table_registers_config():
    yaml_content = """
llm:
  model: "qwen2.5-coder"
"""
    chunks = config_to_chunks("config.yaml", yaml_content)
    st = SymbolTable()
    st.register(chunks)

    res = st.resolve("llm")
    assert res is not None
    assert res.confidence == "exact"
