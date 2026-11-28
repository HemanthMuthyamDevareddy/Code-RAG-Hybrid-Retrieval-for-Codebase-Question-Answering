"""Configuration loader and validator for code-rag.

Loads config.yaml, validates all required fields, and provides typed access
to every toggle in the system (§3 of the spec).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv


# ---------------------------------------------------------------------------
# Dataclasses — typed mirrors of config.yaml
# ---------------------------------------------------------------------------

@dataclass
class ProjectConfig:
    target_repo_path: str
    language: str
    ignore_patterns: list[str]


@dataclass
class ArtifactTypeConfig:
    retrieval_weight: float


@dataclass
class ChunkingConfig:
    include_docstring: bool
    include_signature: bool
    include_decorators: bool
    include_parent_context: bool
    max_chunk_tokens: int
    artifact_types: dict[str, ArtifactTypeConfig]


@dataclass
class ColbertLocalConfig:
    model: str
    dimensions: int


@dataclass
class JinaLocalConfig:
    model: str
    device: str
    dimensions: int


@dataclass
class VoyageConfig:
    model: str
    api_key_env: str
    dimensions: int


@dataclass
class EmbeddingConfig:
    provider: str  # "jina_local" | "voyage" | "colbert_local"
    colbert_local: ColbertLocalConfig
    jina_local: JinaLocalConfig
    voyage: VoyageConfig


@dataclass
class VectorStoreConfig:
    provider: str
    path: str
    collection_name: str


@dataclass
class GraphDBConfig:
    provider: str
    uri: str
    user_env: str
    password_env: str

    @property
    def user(self) -> str:
        return os.environ.get(self.user_env, "neo4j")

    @property
    def password(self) -> str:
        return os.environ.get(self.password_env, "changeme")


@dataclass
class RouterLLMConfig:
    strategy: str  # "llm" | "heuristic"
    provider: str
    model: str
    base_url: str


@dataclass
class GenerationLLMConfig:
    provider: str  # "ollama" | "gemini" | "groq" | "openrouter"
    model: str
    base_url: str
    max_tokens: int
    temperature: float


@dataclass
class LLMConfig:
    router: RouterLLMConfig
    generation: GenerationLLMConfig


@dataclass
class LexicalConfig:
    enabled: bool


@dataclass
class SemanticConfig:
    enabled: bool
    top_k: int


@dataclass
class StructuralConfig:
    enabled: bool
    max_hops: int


@dataclass
class RouterConfig:
    min_confidence_threshold: float


@dataclass
class FusionConfig:
    method: str
    rrf_k: int


@dataclass
class RerankerConfig:
    enabled: bool
    model: str
    top_n_in: int
    top_n_out: int


@dataclass
class RetrievalConfig:
    lexical: LexicalConfig
    semantic: SemanticConfig
    structural: StructuralConfig
    router: RouterConfig
    fusion: FusionConfig
    reranker: RerankerConfig


@dataclass
class ContextAssemblyConfig:
    token_budget: int
    hierarchy_aware: bool
    include_tests: bool
    test_priority: str


@dataclass
class GenerationConfig:
    require_structured_evidence: bool


@dataclass
class LoggingConfig:
    mode: str  # "metadata" | "full"
    prompts_log_path: str
    log_level: str


@dataclass
class AblationCombo:
    lexical: bool
    semantic: bool
    structural: bool
    reranker: bool


@dataclass
class EvalConfig:
    golden_set_path: str
    ablation_combos: list[AblationCombo]


@dataclass
class AppConfig:
    project: ProjectConfig
    chunking: ChunkingConfig
    embedding: EmbeddingConfig
    vector_store: VectorStoreConfig
    graph_db: GraphDBConfig
    llm: LLMConfig
    retrieval: RetrievalConfig
    context_assembly: ContextAssemblyConfig
    generation: GenerationConfig
    logging: LoggingConfig
    eval: EvalConfig


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------

def _build_artifact_types(raw: dict[str, Any]) -> dict[str, ArtifactTypeConfig]:
    return {k: ArtifactTypeConfig(**v) for k, v in raw.items()}


def _build_ablation_combos(raw: list[dict]) -> list[AblationCombo]:
    return [AblationCombo(**c) for c in raw]


def load_config(config_path: str = "config.yaml") -> AppConfig:
    """Load config.yaml and .env, return a fully typed AppConfig."""
    # Load .env from the same directory as config.yaml
    config_dir = Path(config_path).resolve().parent
    env_path = config_dir / ".env"
    if env_path.exists():
        load_dotenv(str(env_path))

    with open(config_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    return AppConfig(
        project=ProjectConfig(
            target_repo_path=raw["project"]["target_repo_path"],
            language=raw["project"]["language"],
            ignore_patterns=raw["project"].get("ignore_patterns", []),
        ),
        chunking=ChunkingConfig(
            include_docstring=raw["chunking"]["include_docstring"],
            include_signature=raw["chunking"]["include_signature"],
            include_decorators=raw["chunking"]["include_decorators"],
            include_parent_context=raw["chunking"]["include_parent_context"],
            max_chunk_tokens=raw["chunking"]["max_chunk_tokens"],
            artifact_types=_build_artifact_types(raw["chunking"]["artifact_types"]),
        ),
        embedding=EmbeddingConfig(
            provider=raw["embedding"]["provider"],
            colbert_local=ColbertLocalConfig(**raw["embedding"].get("colbert_local", {"model": "colbert-ir/colbertv2.0", "dimensions": 128})),
            jina_local=JinaLocalConfig(**raw["embedding"]["jina_local"]),
            voyage=VoyageConfig(**raw["embedding"]["voyage"]),
        ),
        vector_store=VectorStoreConfig(**raw["vector_store"]),
        graph_db=GraphDBConfig(**raw["graph_db"]),
        llm=LLMConfig(
            router=RouterLLMConfig(**raw["llm"]["router"]),
            generation=GenerationLLMConfig(**raw["llm"]["generation"]),
        ),
        retrieval=RetrievalConfig(
            lexical=LexicalConfig(**raw["retrieval"]["lexical"]),
            semantic=SemanticConfig(**raw["retrieval"]["semantic"]),
            structural=StructuralConfig(**raw["retrieval"]["structural"]),
            router=RouterConfig(**raw["retrieval"]["router"]),
            fusion=FusionConfig(**raw["retrieval"]["fusion"]),
            reranker=RerankerConfig(**raw["retrieval"]["reranker"]),
        ),
        context_assembly=ContextAssemblyConfig(**raw["context_assembly"]),
        generation=GenerationConfig(**raw["generation"]),
        logging=LoggingConfig(**raw["logging"]),
        eval=EvalConfig(
            golden_set_path=raw["eval"]["golden_set_path"],
            ablation_combos=_build_ablation_combos(raw["eval"]["ablation_combos"]),
        ),
    )
