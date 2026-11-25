"""LLM transports and deterministic scripted replay models."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Protocol

import httpx


@dataclass
class Reply:
    message: dict
    tokens: int = 0
    usage: dict = field(default_factory=dict)


class Model(Protocol):
    def complete(self, messages: list[dict], tools: list[dict], max_tokens: int, timeout: float) -> Reply: ...


class HTTPModel:
    """OpenAI-compatible chat completion client with explicit step-level budgeting."""

    def __init__(self, base_url: str, key: str, model: str):
        if not key:
            raise ValueError("Missing CHATBI_API_KEY; configure in local .env for CLI runs.")
        self.url = base_url.rstrip("/")
        self.key = key
        self.model = model

    @classmethod
    def from_env(cls) -> HTTPModel:
        return cls(
            base_url=os.getenv("CHATBI_API_BASE", "https://api.openai.com/v1"),
            key=os.getenv("CHATBI_API_KEY", ""),
            model=os.getenv("CHATBI_MODEL", "deepseek-chat"),
        )

    def complete(self, messages: list[dict], tools: list[dict], max_tokens: int, timeout: float) -> Reply:
        payload: dict = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": max_tokens,
        }
        if tools:
            payload.update(tools=tools, tool_choice="required", parallel_tool_calls=False)
        if "deepseek" in self.model.lower():
            payload["thinking"] = {"type": "disabled"}
        with httpx.Client(timeout=timeout, trust_env=False) as client:
            response = client.post(
                f"{self.url}/chat/completions",
                headers={"Authorization": f"Bearer {self.key}"},
                json=payload,
            )
            response.raise_for_status()
            obj = response.json()
        usage = obj.get("usage", {})
        message = obj["choices"][0]["message"]
        message.pop("reasoning_content", None)
        return Reply(message=message, tokens=int(usage.get("total_tokens", 0)), usage=usage)


class ScriptedModel:
    """Deterministic offline replay model for unit/integration tests (never claimed as LLM accuracy)."""

    def __init__(self, actions: list[tuple[str, dict]], tokens: int = 10):
        self.actions = actions
        self.index = 0
        self.tokens = tokens

    def complete(self, messages: list[dict], tools: list[dict], max_tokens: int, timeout: float) -> Reply:
        if self.index >= len(self.actions):
            raise RuntimeError("ScriptedModel actions exhausted")
        name, args = self.actions[self.index]
        resolved = dict(args)
        if resolved.get("artifact") == "$last":
            for msg in reversed(messages):
                if msg.get("role") == "tool":
                    obs = json.loads(msg["content"])
                    if "artifact" in obs:
                        resolved["artifact"] = obs["artifact"]
                        break
        if resolved.get("evidence_artifacts") == ["$last"]:
            for msg in reversed(messages):
                if msg.get("role") == "tool":
                    obs = json.loads(msg["content"])
                    if "artifact" in obs:
                        resolved["evidence_artifacts"] = [obs["artifact"]]
                        break
        self.index += 1
        return Reply(
            message={
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": f"replay_{self.index}",
                        "type": "function",
                        "function": {"name": name, "arguments": json.dumps(resolved, ensure_ascii=False)},
                    }
                ],
            },
            tokens=self.tokens,
            usage={"prompt_tokens": self.tokens // 2, "completion_tokens": self.tokens - self.tokens // 2, "total_tokens": self.tokens, "replay": True},
        )
