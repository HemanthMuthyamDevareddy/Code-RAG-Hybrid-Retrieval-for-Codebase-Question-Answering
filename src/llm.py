"""LLM interface — Ollama/Gemini/Groq/OpenRouter behind one interface (§1).

Used by both the router (small/fast model) and generation (larger model).
Default is Ollama (local models).
"""

from __future__ import annotations

import json
import logging
import os
from abc import ABC, abstractmethod

import httpx

from src.config import GenerationLLMConfig, RouterLLMConfig

logger = logging.getLogger(__name__)


class LLMClient(ABC):
    """Base LLM client interface."""

    @abstractmethod
    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 2048,
        temperature: float = 0.1,
    ) -> str:
        """Generate a completion. Returns the text response."""
        ...


class OllamaClient(LLMClient):
    """Ollama local LLM client."""

    def __init__(self, model: str, base_url: str = "http://localhost:11434") -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 2048,
        temperature: float = 0.1,
    ) -> str:
        url = f"{self.base_url}/api/chat"
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "format": "json",
            "options": {
                "num_predict": max_tokens,
                "temperature": temperature,
                "num_ctx": 4096,
            },
        }

        try:
            response = httpx.post(url, json=payload, timeout=300.0)
            response.raise_for_status()
            data = response.json()
            return data.get("message", {}).get("content", "")
        except httpx.ConnectError:
            logger.error(f"Cannot connect to Ollama at {self.base_url}. Is Ollama running?")
            raise
        except Exception as e:
            logger.error(f"Ollama error: {e}")
            raise


class GeminiClient(LLMClient):
    """Google Gemini API client."""

    API_URL = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(self, model: str = "gemini-2.5-flash", api_key_env: str = "GEMINI_API_KEY") -> None:
        self.model = model
        self.api_key = os.environ.get(api_key_env, "")

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 2048,
        temperature: float = 0.1,
    ) -> str:
        url = f"{self.API_URL}/{self.model}:generateContent?key={self.api_key}"
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "maxOutputTokens": max_tokens,
                "temperature": temperature,
            },
        }

        response = httpx.post(url, json=payload, timeout=120.0)
        response.raise_for_status()
        data = response.json()
        candidates = data.get("candidates", [])
        if candidates:
            parts = candidates[0].get("content", {}).get("parts", [])
            if parts:
                return parts[0].get("text", "")
        return ""


class GroqClient(LLMClient):
    """Groq API client (OpenAI-compatible)."""

    API_URL = "https://api.groq.com/openai/v1/chat/completions"

    def __init__(self, model: str = "llama-3.3-70b-versatile",
                 api_key_env: str = "GROQ_API_KEY") -> None:
        self.model = model
        self.api_key = os.environ.get(api_key_env, "")

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 2048,
        temperature: float = 0.1,
    ) -> str:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }

        response = httpx.post(
            self.API_URL,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=120.0,
        )
        response.raise_for_status()
        data = response.json()
        return data["choices"][0]["message"]["content"]


class OpenRouterClient(LLMClient):
    """OpenRouter API client (OpenAI-compatible)."""

    API_URL = "https://openrouter.ai/api/v1/chat/completions"

    def __init__(self, model: str = "qwen/qwen3-coder:free",
                 api_key_env: str = "OPENROUTER_API_KEY") -> None:
        self.model = model
        self.api_key = os.environ.get(api_key_env, "")

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 2048,
        temperature: float = 0.1,
    ) -> str:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }

        response = httpx.post(
            self.API_URL,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=120.0,
        )
        response.raise_for_status()
        data = response.json()
        return data["choices"][0]["message"]["content"]


def create_router_llm(cfg: RouterLLMConfig) -> LLMClient:
    """Create the router LLM client based on config."""
    if cfg.provider == "ollama":
        return OllamaClient(model=cfg.model, base_url=cfg.base_url)
    else:
        raise ValueError(f"Unknown router LLM provider: {cfg.provider}")


def create_generation_llm(cfg: GenerationLLMConfig) -> LLMClient:
    """Create the generation LLM client based on config."""
    if cfg.provider == "ollama":
        return OllamaClient(model=cfg.model, base_url=cfg.base_url)
    elif cfg.provider == "gemini":
        return GeminiClient()
    elif cfg.provider == "groq":
        return GroqClient()
    elif cfg.provider == "openrouter":
        return OpenRouterClient()
    else:
        raise ValueError(f"Unknown generation LLM provider: {cfg.provider}")
