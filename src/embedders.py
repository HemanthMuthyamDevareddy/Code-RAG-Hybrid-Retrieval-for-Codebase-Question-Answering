"""Embedding providers — JinaLocalEmbedder and VoyageEmbedder behind one interface.

Swappable via config.embedding.provider (§1, §3).
Both implement embed_texts(texts) -> list[list[float]] and
embed_query(text) -> list[float].
"""

from __future__ import annotations

import os
import logging
from abc import ABC, abstractmethod

from src.config import EmbeddingConfig, AppConfig

logger = logging.getLogger(__name__)


class Embedder(ABC):
    """Base embedder interface."""

    @abstractmethod
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts (used at ingestion)."""
        ...

    @abstractmethod
    def embed_query(self, text: str) -> list[float]:
        """Embed a single query (used at query time)."""
        ...

    def embed_text(self, text: str) -> list[float]:
        """Convenience alias for embed_query."""
        return self.embed_query(text)

    @property
    @abstractmethod
    def dimensions(self) -> int:
        """Return the embedding dimensionality."""
        ...


class ColBERTLocalEmbedder(Embedder):
    """Local ColBERT Late-Interaction via fastembed.
    
    Generates multi-vectors (a vector for each token) rather than a single dense vector.
    """

    def __init__(self, cfg: EmbeddingConfig) -> None:
        self._cfg = cfg.colbert_local
        self._model = None

    def _load_model(self):
        if self._model is None:
            from fastembed import LateInteractionTextEmbedding
            logger.info(f"Loading ColBERT local model: {self._cfg.model}")
            self._model = LateInteractionTextEmbedding(self._cfg.model)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        # For ColBERT, this returns list[list[list[float]]] conceptually, but the type signature is float.
        # Wait, the Embedder interface assumes list[list[float]] for dense vectors.
        # We will change the type signature in vector_store.py to handle it, but here we just return it as a list of lists.
        # Actually fastembed returns a generator of np.ndarray
        self._load_model()
        embeddings = list(self._model.embed(texts, batch_size=32))
        return [emb.tolist() for emb in embeddings] # list of list of list

    def embed_query(self, text: str) -> list[float]:
        self._load_model()
        embedding = list(self._model.query_embed([text]))[0]
        return embedding.tolist()

    @property
    def dimensions(self) -> int:
        return self._cfg.dimensions


class JinaLocalEmbedder(Embedder):
    """Local Jina embeddings via sentence-transformers.

    Uses jinaai/jina-embeddings-v4-text-code-GGUF or compatible model.
    Falls back to a simpler sentence-transformers model if the specific
    GGUF model isn't available.
    """

    def __init__(self, cfg: EmbeddingConfig) -> None:
        self._cfg = cfg.jina_local
        self._model = None

    def _load_model(self):
        if self._model is None:
            import torch
            device = "cuda" if (self._cfg.device == "cuda" and torch.cuda.is_available()) else "cpu"
            try:
                from sentence_transformers import SentenceTransformer
                logger.info(f"Loading Jina local model: {self._cfg.model} on {device}")
                self._model = SentenceTransformer(
                    self._cfg.model,
                    device=device,
                    trust_remote_code=True,
                )
                self._model.max_seq_length = 512
            except Exception as e:
                logger.warning(
                    f"Failed to load {self._cfg.model}: {e}. "
                    f"Falling back to all-MiniLM-L6-v2"
                )
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(
                    "all-MiniLM-L6-v2",
                    device=device,
                )
                self._model.max_seq_length = 512

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        self._load_model()
        embeddings = self._model.encode(texts, show_progress_bar=True, batch_size=32)
        return [emb.tolist() for emb in embeddings]

    def embed_query(self, text: str) -> list[float]:
        self._load_model()
        embedding = self._model.encode([text], show_progress_bar=False)
        return embedding[0].tolist()

    @property
    def dimensions(self) -> int:
        return self._cfg.dimensions


class VoyageEmbedder(Embedder):
    """Voyage-code-3 API embedder.

    Uses the Voyage AI API (free tier: 200M tokens).
    """

    API_URL = "https://api.voyageai.com/v1/embeddings"

    def __init__(self, cfg: EmbeddingConfig) -> None:
        self._cfg = cfg.voyage
        self._api_key = os.environ.get(self._cfg.api_key_env, "")

    def _call_api(self, texts: list[str], input_type: str = "document") -> list[list[float]]:
        import httpx

        response = httpx.post(
            self.API_URL,
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
            json={
                "input": texts,
                "model": self._cfg.model,
                "input_type": input_type,
            },
            timeout=120.0,
        )
        response.raise_for_status()
        data = response.json()
        return [item["embedding"] for item in data["data"]]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        # Voyage API has a batch limit, process in chunks
        all_embeddings: list[list[float]] = []
        batch_size = 128
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            logger.info(f"Embedding batch {i // batch_size + 1}/{(len(texts) - 1) // batch_size + 1}")
            embeddings = self._call_api(batch, input_type="document")
            all_embeddings.extend(embeddings)
        return all_embeddings

    def embed_query(self, text: str) -> list[float]:
        embeddings = self._call_api([text], input_type="query")
        return embeddings[0]

    @property
    def dimensions(self) -> int:
        return self._cfg.dimensions


def create_embedder(cfg: EmbeddingConfig | AppConfig) -> Embedder:
    """Factory: create the configured embedder."""
    if hasattr(cfg, "embedding"):
        cfg = cfg.embedding
    if cfg.provider == "colbert_local":
        return ColBERTLocalEmbedder(cfg)
    elif cfg.provider == "jina_local":
        return JinaLocalEmbedder(cfg)
    elif cfg.provider == "voyage":
        return VoyageEmbedder(cfg)
    else:
        raise ValueError(f"Unknown embedding provider: {cfg.provider}")
