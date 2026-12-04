"""Real LLM providers (OpenAI, Anthropic) plus a resilient wrapper with retries and fallback.

The SDKs are imported lazily so the project runs offline without them installed.
"""
from __future__ import annotations

import time

from ..config import Settings
from .base import LLMClient, LLMError, LLMResponse
from .fake import FakeLLM


class OpenAILLM:
    def __init__(self, model: str):
        from openai import OpenAI  # lazy import

        self.client = OpenAI()
        self.model = model
        self.name = f"openai:{model}"

    def complete(self, system: str, user: str, *, task: str) -> LLMResponse:
        resp = self.client.chat.completions.create(
            model=self.model,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        )
        usage = resp.usage
        return LLMResponse(
            text=resp.choices[0].message.content or "",
            input_tokens=getattr(usage, "prompt_tokens", 0),
            output_tokens=getattr(usage, "completion_tokens", 0),
            model=self.model,
        )


class AnthropicLLM:
    def __init__(self, model: str):
        import anthropic  # lazy import

        self.client = anthropic.Anthropic()
        self.model = model
        self.name = f"anthropic:{model}"

    def complete(self, system: str, user: str, *, task: str) -> LLMResponse:
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=1024,
            temperature=0,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        text = "".join(block.text for block in resp.content if getattr(block, "type", "") == "text")
        return LLMResponse(text=text, input_tokens=resp.usage.input_tokens,
                           output_tokens=resp.usage.output_tokens, model=self.model)


def build_provider(provider: str, model: str) -> LLMClient:
    if provider == "openai":
        return OpenAILLM(model)
    if provider == "anthropic":
        return AnthropicLLM(model)
    return FakeLLM()


class ResilientLLM:
    """Retries transient failures with exponential backoff, then falls back to a second model.

    This is the production pattern for model routing: a strong primary model with a
    cheaper or different-vendor fallback so one provider outage does not take the agent down.
    """

    def __init__(self, primary: LLMClient, fallback: LLMClient | None = None, retries: int = 2,
                 backoff: float = 0.5):
        self.primary, self.fallback = primary, fallback
        self.retries, self.backoff = retries, backoff
        self.name = f"resilient({primary.name}->{fallback.name if fallback else 'none'})"
        self.fallback_count = 0

    def complete(self, system: str, user: str, *, task: str) -> LLMResponse:
        last: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                return self.primary.complete(system, user, task=task)
            except Exception as exc:  # noqa: BLE001 - provider SDKs raise many types
                last = exc
                time.sleep(self.backoff * (2 ** attempt))
        if self.fallback is not None:
            self.fallback_count += 1
            return self.fallback.complete(system, user, task=task)
        raise LLMError(f"{task}: primary model failed and no fallback configured: {last}")


def get_llm(settings: Settings) -> LLMClient:
    primary = build_provider(settings.llm_provider, settings.primary_model)
    if settings.llm_provider == "fake":
        return primary
    fallback = build_provider(settings.fallback_provider, settings.fallback_model)
    return ResilientLLM(primary, fallback)
