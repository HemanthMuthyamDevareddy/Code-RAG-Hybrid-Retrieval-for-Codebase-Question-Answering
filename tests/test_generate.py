"""Tests for src/generation/generate.py — structured evidence generation."""

import json
import pytest
from unittest.mock import MagicMock

from src.generation.generate import generate, GENERATION_SYSTEM_PROMPT
from src.retrieval.context_assembler import AssembledContext
from src.retrieval.lexical import ChunkResult


def _make_context(rendered_text: str = "some context") -> AssembledContext:
    """Build a minimal AssembledContext for testing."""
    return AssembledContext(
        chunks=[],
        chunk_ids=set(),
        rendered_text=rendered_text,
        total_tokens=len(rendered_text) // 4,
    )


class TestGenerateValidJSON:
    """Tests for successful JSON parsing from LLM response."""

    def test_valid_response(self):
        llm = MagicMock()
        llm.generate.return_value = json.dumps({
            "answer": "The function validates user input.",
            "evidence": [
                {"file": "src/auth.py", "symbol": "validate", "lines": [10, 25]}
            ],
        })
        ctx = _make_context()
        result = generate("what does validate do?", ctx, llm)

        assert result["answer"] == "The function validates user input."
        assert len(result["evidence"]) == 1
        assert result["evidence"][0]["file"] == "src/auth.py"
        assert result["evidence"][0]["symbol"] == "validate"
        assert result["evidence"][0]["lines"] == [10, 25]

    def test_multiple_evidence(self):
        llm = MagicMock()
        llm.generate.return_value = json.dumps({
            "answer": "It processes data.",
            "evidence": [
                {"file": "src/a.py", "symbol": "foo", "lines": [1, 5]},
                {"file": "src/b.py", "symbol": "bar", "lines": [10, 20]},
            ],
        })
        result = generate("test query", _make_context(), llm)
        assert len(result["evidence"]) == 2

    def test_empty_evidence(self):
        llm = MagicMock()
        llm.generate.return_value = json.dumps({
            "answer": "Not found in the indexed codebase",
            "evidence": [],
        })
        result = generate("unknown thing", _make_context(), llm)
        assert result["answer"] == "Not found in the indexed codebase"
        assert result["evidence"] == []


class TestMarkdownCodeBlockStripping:
    """Tests for handling LLM responses wrapped in markdown code blocks."""

    def test_strips_json_code_block(self):
        llm = MagicMock()
        llm.generate.return_value = '```json\n{"answer": "test", "evidence": []}\n```'
        result = generate("query", _make_context(), llm)
        assert result["answer"] == "test"

    def test_strips_plain_code_block(self):
        llm = MagicMock()
        llm.generate.return_value = '```\n{"answer": "test", "evidence": []}\n```'
        result = generate("query", _make_context(), llm)
        assert result["answer"] == "test"

    def test_strips_code_block_without_closing(self):
        """Code block without closing ``` — should still handle gracefully."""
        llm = MagicMock()
        llm.generate.return_value = '```json\n{"answer": "test", "evidence": []}'
        result = generate("query", _make_context(), llm)
        assert result["answer"] == "test"

    def test_no_code_block(self):
        llm = MagicMock()
        llm.generate.return_value = '{"answer": "plain", "evidence": []}'
        result = generate("query", _make_context(), llm)
        assert result["answer"] == "plain"


class TestResponseValidation:
    """Tests for missing/invalid fields in LLM response JSON."""

    def test_missing_answer_field(self):
        llm = MagicMock()
        llm.generate.return_value = '{"evidence": [{"file": "a.py", "symbol": "x", "lines": [1, 2]}]}'
        result = generate("query", _make_context(), llm)
        # Should use the raw string as answer
        assert "answer" in result
        assert result["answer"] is not None

    def test_missing_evidence_field(self):
        llm = MagicMock()
        llm.generate.return_value = '{"answer": "some answer"}'
        result = generate("query", _make_context(), llm)
        assert result["evidence"] == []

    def test_invalid_evidence_items_filtered(self):
        """Evidence items missing required fields should be filtered out."""
        llm = MagicMock()
        llm.generate.return_value = json.dumps({
            "answer": "test",
            "evidence": [
                {"file": "a.py", "symbol": "x", "lines": [1, 2]},  # valid
                {"file": "b.py", "symbol": "y"},  # missing "lines"
                {"file": "c.py"},  # missing "symbol" and "lines"
                "not a dict",  # not a dict at all
                {"file": "d.py", "symbol": "z", "lines": [3, 4]},  # valid
            ],
        })
        result = generate("query", _make_context(), llm)
        assert len(result["evidence"]) == 2
        assert result["evidence"][0]["symbol"] == "x"
        assert result["evidence"][1]["symbol"] == "z"

    def test_evidence_with_extra_fields_preserved(self):
        """Evidence items with extra fields beyond required should still pass."""
        llm = MagicMock()
        llm.generate.return_value = json.dumps({
            "answer": "test",
            "evidence": [
                {"file": "a.py", "symbol": "x", "lines": [1, 2], "extra": "data"},
            ],
        })
        result = generate("query", _make_context(), llm)
        assert len(result["evidence"]) == 1


class TestErrorHandling:
    """Tests for error handling — JSON parse failures and LLM exceptions."""

    def test_json_decode_error_returns_raw(self):
        """Invalid JSON should return the raw text as the answer."""
        llm = MagicMock()
        llm.generate.return_value = "This is not valid JSON at all"
        result = generate("query", _make_context(), llm)
        assert result["answer"] == "This is not valid JSON at all"
        assert result["evidence"] == []

    def test_llm_exception_returns_fallback(self):
        """LLM raising an exception should return 'Generation failed'."""
        llm = MagicMock()
        llm.generate.side_effect = RuntimeError("Connection refused")
        result = generate("query", _make_context(), llm)
        assert result["answer"] == "Generation failed"
        assert result["evidence"] == []

    def test_llm_timeout_returns_fallback(self):
        llm = MagicMock()
        llm.generate.side_effect = TimeoutError("Request timed out")
        result = generate("query", _make_context(), llm)
        assert result["answer"] == "Generation failed"
        assert result["evidence"] == []

    def test_partial_json_returns_raw(self):
        """Truncated JSON should fall back to raw string."""
        llm = MagicMock()
        llm.generate.return_value = '{"answer": "test", "evid'
        result = generate("query", _make_context(), llm)
        assert "evidence" in result
        assert result["evidence"] == []


class TestPromptConstruction:
    """Tests for correct prompt construction and system prompt."""

    def test_system_prompt_contains_schema(self):
        assert "answer" in GENERATION_SYSTEM_PROMPT
        assert "evidence" in GENERATION_SYSTEM_PROMPT
        assert "file" in GENERATION_SYSTEM_PROMPT
        assert "symbol" in GENERATION_SYSTEM_PROMPT
        assert "lines" in GENERATION_SYSTEM_PROMPT

    def test_llm_called_with_context(self):
        llm = MagicMock()
        llm.generate.return_value = '{"answer": "test", "evidence": []}'
        ctx = _make_context("MY SPECIAL CONTEXT")
        generate("my question", ctx, llm)

        call_args = llm.generate.call_args
        assert call_args.kwargs["system_prompt"] == GENERATION_SYSTEM_PROMPT
        assert "MY SPECIAL CONTEXT" in call_args.kwargs["user_prompt"]
        assert "my question" in call_args.kwargs["user_prompt"]

    def test_custom_max_tokens_and_temperature(self):
        llm = MagicMock()
        llm.generate.return_value = '{"answer": "test", "evidence": []}'
        generate("query", _make_context(), llm, max_tokens=512, temperature=0.5)

        call_args = llm.generate.call_args
        assert call_args.kwargs["max_tokens"] == 512
        assert call_args.kwargs["temperature"] == 0.5

    def test_default_max_tokens_and_temperature(self):
        llm = MagicMock()
        llm.generate.return_value = '{"answer": "test", "evidence": []}'
        generate("query", _make_context(), llm)

        call_args = llm.generate.call_args
        assert call_args.kwargs["max_tokens"] == 2048
        assert call_args.kwargs["temperature"] == 0.1
