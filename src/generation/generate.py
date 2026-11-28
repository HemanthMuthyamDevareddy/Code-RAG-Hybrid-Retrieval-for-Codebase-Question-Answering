"""Structured evidence generation (§15).

Mandatory JSON evidence format — no free-text citations.
Forces the LLM to respond with {answer, evidence: [{file, symbol, lines}]}.
"""

from __future__ import annotations

import json
import logging

from src.llm import LLMClient
from src.retrieval.context_assembler import AssembledContext

logger = logging.getLogger(__name__)


GENERATION_SYSTEM_PROMPT = """You are an expert developer assistant answering questions about a codebase.
Your task is to answer the user's question accurately using ONLY the provided code snippets (Context).
You need to do this so the user can understand how their codebase works, where specific logic is located, or how to fix a bug.

If the user asks about general actions like "how does an llm call occur", they are asking about how the provided codebase implements it. Infer their intent based on the context snippets.

Respond ONLY with valid JSON matching this exact schema:
{
  "answer": "<your detailed and helpful answer text explaining the code>",
  "evidence": [
    {"file": "<file_path>", "symbol": "<exact_string_after_the_::>", "lines": [<start>, <end>]}
  ]
}

Rules:
1. Only cite locations present in the provided context in the "evidence" array.
2. If the context does not contain enough information to answer the question, set "answer" to "Not found in the indexed codebase" and "evidence" to an empty list. Do not guess or hallucinate code.
3. Be descriptive and helpful in your answer, explaining how the code works. Write the full comprehensive answer inside the "answer" field without stopping midway.
"""


def generate(
    query: str,
    context: AssembledContext,
    llm: LLMClient,
    max_tokens: int = 2048,
    temperature: float = 0.1,
) -> dict:
    """Generate an answer with structured evidence (§15).

    Returns a dict with "answer" and "evidence" keys.
    Falls back to a structured error response if JSON parsing fails.
    """
    user_prompt = (
        f"Context:\n{context.rendered_text}\n\n"
        f"Question: {query}"
    )

    raw = None  # Pre-initialize so fallback handler can always check it

    try:
        raw = llm.generate(
            system_prompt=GENERATION_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            max_tokens=max_tokens,
            temperature=temperature,
        )

        # Extract JSON from code blocks or surrounding text
        raw = raw.strip()
        if "```json" in raw:
            raw = raw.split("```json", 1)[1].split("```", 1)[0].strip()
        elif "```" in raw:
            raw = raw.split("```", 1)[1].split("```", 1)[0].strip()
        elif not raw.startswith("{") and "{" in raw and "}" in raw:
            start = raw.find("{")
            end = raw.rfind("}") + 1
            raw = raw[start:end].strip()

        response = json.loads(raw)

        # Validate structure
        if "answer" not in response:
            response["answer"] = raw
        if "evidence" not in response:
            response["evidence"] = []

        # Ensure evidence items have required fields
        valid_evidence = []
        for ev in response["evidence"]:
            if isinstance(ev, dict) and "file" in ev and "symbol" in ev and "lines" in ev:
                valid_evidence.append(ev)
        response["evidence"] = valid_evidence

        return response

    except json.JSONDecodeError as e:
        logger.warning(f"Failed to parse LLM response as JSON: {e}")
        return {
            "answer": raw if raw is not None else "Generation failed",
            "evidence": [],
        }
    except Exception as e:
        logger.error(f"LLM generation failed: {e}")
        return {
            "answer": raw if raw is not None else "Generation failed",
            "evidence": [],
        }
