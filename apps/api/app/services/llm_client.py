"""Thin client for an OpenAI-compatible hosted LLM + Embedding API (default: Zhipu BigModel
GLM-5.3 + embedding-3). One provider, one key, injected only via environment variables."""
from __future__ import annotations

import json
import time
from typing import Any

import httpx

from app.config import Settings, get_settings

class LLMUnavailable(RuntimeError):
    """Raised when no API key is configured or the provider cannot be reached."""

class HostedLLMClient:
    EMBED_BATCH = 32

    def __init__(self, settings: Settings | None = None):
        self.s = settings or get_settings()

    # Helpers
    def _headers(self) -> dict[str, str]:
        if not self.s.llm_enabled:
            raise LLMUnavailable("LLM_API_KEY is not configured")
        return {"Authorization": f"Bearer {self.s.llm_api_key}", "Content-Type": "application/json"}

    def _post(self, path: str, payload: dict[str, Any], retries: int = 3) -> dict[str, Any]:
        url = self.s.llm_base_url.rstrip("/") + path
        last: Exception | None = None
        for attempt in range(retries):
            try:
                r = httpx.post(url, json=payload, headers=self._headers(), timeout=self.s.llm_timeout_s)
                if r.status_code in (429, 500, 502, 503, 504):
                    raise httpx.HTTPStatusError(f"{r.status_code}: {r.text[:200]}", request=r.request, response=r)
                if r.status_code >= 400:  # non-retryable client error: surface provider message
                    raise LLMUnavailable(f"LLM provider returned {r.status_code}: {r.text[:300]}")
                return r.json()
            except LLMUnavailable:
                raise
            except Exception as exc:
                last = exc
                time.sleep(1.5 * (attempt + 1))
        raise LLMUnavailable(f"LLM provider call failed: {last}")

    def _chat_payload(self, messages: list[dict[str, Any]], model: str | None, temperature: float,
                      max_tokens: int) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model or self.s.llm_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if self.s.llm_reasoning_effort:  # GLM-5.x always reasons; effort = low | high | max
            payload["reasoning_effort"] = self.s.llm_reasoning_effort
        return payload

    # Public API
    def chat(self, messages: list[dict[str, str]], *, model: str | None = None, temperature: float = 0.1,
             max_tokens: int = 1500, json_mode: bool = False) -> str:
        payload = self._chat_payload(messages, model, temperature, max_tokens)
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        data = self._post("/chat/completions", payload)
        return (data["choices"][0]["message"].get("content") or "").strip()

    def chat_with_tools(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], *,
                        model: str | None = None, temperature: float = 0.1, max_tokens: int = 2000) -> dict[str, Any]:
        """One step of OpenAI-style function calling. The model decides whether to call tools.

        Returns ``{"content": str, "tool_calls": [{"id", "name", "arguments": dict}], "message": dict}``
        where ``message`` is the assistant turn ready to be appended to the conversation (reasoning text dropped).
        Arguments that are not valid JSON are surfaced as ``{"__invalid_json__": raw}`` so the caller can report
        the error back to the model instead of crashing."""
        payload = self._chat_payload(messages, model, temperature, max_tokens)
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        msg = self._post("/chat/completions", payload)["choices"][0]["message"]
        calls = []
        for i, tc in enumerate(msg.get("tool_calls") or []):
            fn = tc.get("function") or {}
            raw = fn.get("arguments") or "{}"
            try:
                args = json.loads(raw) if isinstance(raw, str) else dict(raw)
            except (json.JSONDecodeError, TypeError, ValueError):
                args = {"__invalid_json__": str(raw)[:500]}
            calls.append({"id": tc.get("id") or f"call_{i}", "name": fn.get("name", ""), "arguments": args})
        content = (msg.get("content") or "").strip()
        assistant: dict[str, Any] = {"role": "assistant", "content": content}
        if calls:
            assistant["tool_calls"] = [{"id": c["id"], "type": "function",
                                        "function": {"name": c["name"], "arguments": json.dumps(
                                            c["arguments"], ensure_ascii=False)}} for c in calls]
        return {"content": content, "tool_calls": calls, "message": assistant}

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self.EMBED_BATCH):
            batch = [t[:6000] for t in texts[i:i + self.EMBED_BATCH]]
            data = self._post("/embeddings", {"model": self.s.embedding_model, "input": batch,
                                              "dimensions": self.s.embedding_dimensions})
            rows = sorted(data["data"], key=lambda d: d["index"])
            out.extend(r["embedding"] for r in rows)
        return out
