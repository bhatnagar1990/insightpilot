"""Provider-agnostic LLM interface.

Agents depend only on ``LLMClient``; swapping OpenAI, Anthropic or the offline FakeLLM
is a configuration change. ``complete_structured`` enforces JSON output against a
Pydantic schema and retries once with the validation error fed back to the model
(a self-correction loop at the LLM-call level).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Protocol, TypeVar

from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)


@dataclass
class LLMResponse:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    model: str = ""

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


class LLMError(RuntimeError):
    pass


class LLMClient(Protocol):
    name: str

    def complete(self, system: str, user: str, *, task: str) -> LLMResponse:
        """Return a completion. ``task`` names the calling agent (used by tracing and FakeLLM)."""
        ...


_JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)


def extract_json(text: str) -> dict:
    """Pull the first JSON object out of a model reply (tolerates ```json fences)."""
    match = _JSON_BLOCK.search(text)
    if not match:
        raise ValueError("no JSON object in model output")
    return json.loads(match.group(0))


def complete_structured(
    llm: LLMClient, system: str, user: str, schema: type[T], *, task: str
) -> tuple[T, int]:
    """Ask for JSON matching ``schema``; on failure, retry once with the error message."""
    schema_hint = json.dumps(schema.model_json_schema())
    sys_prompt = f"{system}\n\nRespond ONLY with a JSON object matching this JSON schema:\n{schema_hint}"
    tokens = 0
    prompt = user
    last_error = ""
    for _ in range(2):
        resp = llm.complete(sys_prompt, prompt, task=task)
        tokens += resp.total_tokens
        try:
            return schema.model_validate(extract_json(resp.text)), tokens
        except (ValueError, ValidationError) as exc:  # retry with feedback
            last_error = str(exc)[:500]
            prompt = f"{user}\n\nYour previous reply was invalid: {last_error}\nReturn corrected JSON only."
    raise LLMError(f"{task}: could not get valid {schema.__name__}: {last_error}")


def tag(name: str, content: object) -> str:
    """Wrap prompt context in XML-style tags (clear delimiters reduce prompt confusion)."""
    return f"<{name}>\n{content}\n</{name}>"


def get_tag(text: str, name: str) -> str:
    m = re.search(rf"<{name}>\n?(.*?)\n?</{name}>", text, re.DOTALL)
    return m.group(1).strip() if m else ""


def estimate_tokens(text: str) -> int:
    """Rough token estimate (~4 characters per token) used when a provider gives no usage."""
    return max(1, len(text) // 4)
