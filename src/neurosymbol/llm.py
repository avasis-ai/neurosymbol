"""
LLM Client — inference against local Ollama models.

Provides a thin async wrapper around the Ollama /api/chat endpoint
for neural generation within the neurosymbolic pipeline.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import httpx


@dataclass
class LLMConfig:
    base_url: str = "http://localhost:11434"
    model: str = "gemma4:e4b"
    temperature: float = 0.3
    num_predict: int = 4096
    timeout: float = 120.0
    system_prompt: str = ""


@dataclass
class LLMResponse:
    content: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    done: bool = True
    raw: dict[str, Any] = field(default_factory=dict)


class LLMClient:
    """Client for local Ollama inference."""

    def __init__(self, config: LLMConfig | None = None):
        self.config = config or LLMConfig()
        self._client = httpx.Client(
            base_url=self.config.base_url,
            timeout=httpx.Timeout(self.config.timeout, connect=10.0),
        )

    def generate(self, prompt: str, system: str | None = None) -> LLMResponse:
        messages = []
        sys_text = system or self.config.system_prompt
        if sys_text:
            messages.append({"role": "system", "content": sys_text})
        messages.append({"role": "user", "content": prompt})

        resp = self._client.post(
            "/api/chat",
            json={
                "model": self.config.model,
                "messages": messages,
                "stream": False,
                "options": {
                    "temperature": self.config.temperature,
                    "num_predict": self.config.num_predict,
                },
            },
        )
        resp.raise_for_status()
        data = resp.json()

        return LLMResponse(
            content=data.get("message", {}).get("content", ""),
            model=data.get("model", self.config.model),
            prompt_tokens=data.get("prompt_eval_count", 0),
            completion_tokens=data.get("eval_count", 0),
            done=data.get("done", True),
            raw=data,
        )

    def list_models(self) -> list[dict[str, Any]]:
        resp = self._client.get("/api/tags")
        resp.raise_for_status()
        return resp.json().get("models", [])

    def model_info(self, model: str | None = None) -> dict[str, Any]:
        name = model or self.config.model
        resp = self._client.post("/api/show", json={"name": name})
        resp.raise_for_status()
        return resp.json()

    def is_available(self) -> bool:
        try:
            resp = self._client.get("/api/tags", timeout=5.0)
            return resp.status_code == 200
        except Exception:
            return False

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> LLMClient:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()
