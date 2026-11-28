"""Tests for src/config.py — config loading and validation."""

import os
import tempfile
from pathlib import Path

import pytest
import yaml

from src.config import load_config, AppConfig


@pytest.fixture
def config_dir(tmp_path):
    """Create a temporary config directory with config.yaml and .env."""
    config = {
        "project": {
            "target_repo_path": "./repos/target",
            "language": "python",
            "ignore_patterns": ["**/venv/**"],
        },
        "chunking": {
            "include_docstring": True,
            "include_signature": True,
            "include_decorators": True,
            "include_parent_context": True,
            "max_chunk_tokens": 512,
            "artifact_types": {
                "source": {"retrieval_weight": 1.0},
                "test": {"retrieval_weight": 0.6},
                "config": {"retrieval_weight": 0.4},
                "docs": {"retrieval_weight": 0.4},
            },
        },
        "embedding": {
            "provider": "jina_local",
            "jina_local": {
                "model": "test-model",
                "device": "cpu",
                "dimensions": 384,
            },
            "voyage": {
                "model": "voyage-code-3",
                "api_key_env": "VOYAGE_API_KEY",
                "dimensions": 1024,
            },
        },
        "vector_store": {
            "provider": "qdrant_local",
            "path": "./data/qdrant",
            "collection_name": "code_chunks",
        },
        "graph_db": {
            "provider": "neo4j",
            "uri": "bolt://localhost:7687",
            "user_env": "NEO4J_USER",
            "password_env": "NEO4J_PASSWORD",
        },
        "llm": {
            "router": {
                "strategy": "heuristic",
                "provider": "ollama",
                "model": "qwen2.5-coder:1.5b",
                "base_url": "http://localhost:11434",
            },
            "generation": {
                "provider": "ollama",
                "model": "qwen2.5-coder:7b",
                "base_url": "http://localhost:11434",
                "max_tokens": 2048,
                "temperature": 0.1,
            },
        },
        "retrieval": {
            "lexical": {"enabled": True},
            "semantic": {"enabled": True, "top_k": 10},
            "structural": {"enabled": True, "max_hops": 2},
            "router": {"min_confidence_threshold": 0.3},
            "fusion": {"method": "rrf", "rrf_k": 60},
            "reranker": {
                "enabled": False,
                "model": "cross-encoder/ms-marco-MiniLM-L-6-v2",
                "top_n_in": 20,
                "top_n_out": 5,
            },
        },
        "context_assembly": {
            "token_budget": 6000,
            "hierarchy_aware": True,
            "include_tests": True,
            "test_priority": "after_source",
        },
        "generation": {"require_structured_evidence": True},
        "logging": {
            "mode": "metadata",
            "prompts_log_path": "./data/logs/prompts.jsonl",
            "log_level": "INFO",
        },
        "eval": {
            "golden_set_path": "./eval/golden_set.jsonl",
            "ablation_combos": [
                {"lexical": True, "semantic": False, "structural": False, "reranker": False},
            ],
        },
    }

    config_path = tmp_path / "config.yaml"
    with open(config_path, "w") as f:
        yaml.dump(config, f)

    return str(config_path)


class TestLoadConfig:
    def test_loads_valid_config(self, config_dir):
        cfg = load_config(config_dir)
        assert isinstance(cfg, AppConfig)
        assert cfg.project.language == "python"
        assert cfg.project.target_repo_path == "./repos/target"

    def test_embedding_config(self, config_dir):
        cfg = load_config(config_dir)
        assert cfg.embedding.provider == "jina_local"
        assert cfg.embedding.jina_local.dimensions == 384

    def test_retrieval_config(self, config_dir):
        cfg = load_config(config_dir)
        assert cfg.retrieval.lexical.enabled is True
        assert cfg.retrieval.semantic.top_k == 10
        assert cfg.retrieval.structural.max_hops == 2
        assert cfg.retrieval.reranker.enabled is False

    def test_chunking_artifact_types(self, config_dir):
        cfg = load_config(config_dir)
        assert "source" in cfg.chunking.artifact_types
        assert cfg.chunking.artifact_types["source"].retrieval_weight == 1.0
        assert cfg.chunking.artifact_types["test"].retrieval_weight == 0.6

    def test_ablation_combos(self, config_dir):
        cfg = load_config(config_dir)
        assert len(cfg.eval.ablation_combos) == 1
        combo = cfg.eval.ablation_combos[0]
        assert combo.lexical is True
        assert combo.semantic is False

    def test_graph_db_env_defaults(self, config_dir):
        cfg = load_config(config_dir)
        # Without env vars set, should use defaults
        assert cfg.graph_db.user_env == "NEO4J_USER"
        assert cfg.graph_db.password_env == "NEO4J_PASSWORD"

    def test_llm_config(self, config_dir):
        cfg = load_config(config_dir)
        assert cfg.llm.router.strategy == "heuristic"
        assert cfg.llm.generation.provider == "ollama"
        assert cfg.llm.generation.temperature == 0.1

    def test_logging_config(self, config_dir):
        cfg = load_config(config_dir)
        assert cfg.logging.mode == "metadata"
        assert cfg.logging.log_level == "INFO"
