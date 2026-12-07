"""Provider-agnostic LLM client with timeout, retry-on-fallback, and usage accounting."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import httpx

from documind.config import Settings, get_settings

log = logging.getLogger(__name__)


@dataclass
class LLMResult:
    text: str
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: float


class LLMClient:
    def __init__(self, settings: Settings | None = None):
        self.s = settings or get_settings()

    def _anthropic(self, system: str, user: str, max_tokens: int) -> LLMResult:
        import anthropic

        client = anthropic.Anthropic(api_key=self.s.anthropic_api_key, timeout=self.s.llm_timeout_s, max_retries=2)
        t0 = time.perf_counter()
        r = client.messages.create(
            model=self.s.llm_model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        text = "".join(b.text for b in r.content if b.type == "text")
        return LLMResult(
            text,
            "anthropic",
            self.s.llm_model,
            r.usage.input_tokens,
            r.usage.output_tokens,
            (time.perf_counter() - t0) * 1000,
        )

    def _ollama(self, system: str, user: str, max_tokens: int) -> LLMResult:
        t0 = time.perf_counter()
        r = httpx.post(
            f"{self.s.ollama_url}/api/chat",
            json={
                "model": self.s.ollama_model,
                "stream": False,
                "options": {"temperature": 0, "num_predict": max_tokens},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            },
            timeout=self.s.llm_timeout_s * 3,
        )
        r.raise_for_status()
        d = r.json()
        return LLMResult(
            d["message"]["content"],
            "ollama",
            self.s.ollama_model,
            d.get("prompt_eval_count", 0),
            d.get("eval_count", 0),
            (time.perf_counter() - t0) * 1000,
        )

    def generate(self, system: str, user: str, max_tokens: int = 800) -> LLMResult:
        primary = self.s.llm_provider
        order = [primary, "ollama" if primary == "anthropic" else "anthropic"]
        last: Exception | None = None
        for provider in order:
            try:
                fn = self._anthropic if provider == "anthropic" else self._ollama
                return fn(system, user, max_tokens)
            except Exception as e:  # noqa: BLE001 - fall back on any provider failure
                log.warning("LLM provider %s failed: %s", provider, e)
                last = e
        raise RuntimeError("All LLM providers failed") from last
