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

    def __init__(
        self,
        base_url: str,
        key: str,
        model: str,
        *,
        enable_thinking: bool = False,
        thinking_budget: int | None = None,
    ):
        if not key:
            raise ValueError("Missing CHATBI_API_KEY; configure in local .env for CLI runs.")
        self.url = base_url.rstrip("/")
        self.key = key
        self.model = model
        self.enable_thinking = enable_thinking
        self.thinking_budget = thinking_budget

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
        lowered = self.model.lower()
        if "deepseek" in lowered:
            payload["thinking"] = {"type": "enabled" if self.enable_thinking else "disabled"}
        elif "qwen" in lowered:
            payload["enable_thinking"] = self.enable_thinking
            if self.enable_thinking and self.thinking_budget is not None:
                payload["thinking_budget"] = self.thinking_budget
            if self.enable_thinking and tools:
                # Bailian Qwen thinking mode works cleanly with tool_choice='auto'
                payload["tool_choice"] = "auto"
        if self.enable_thinking:
            payload["stream"] = True
            payload["stream_options"] = {"include_usage": True}
            return self._complete_streaming(payload, timeout)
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

    def _complete_streaming(self, payload: dict, timeout: float) -> Reply:
        """Stream SSE chunks when thinking mode is enabled so long reasoning never hits non-streaming ReadTimeout."""
        content_parts: list[str] = []
        tool_calls_map: dict[int, dict] = {}
        usage: dict = {}
        stream_timeout = httpx.Timeout(connect=15.0, read=max(timeout, 90.0), write=30.0, pool=15.0)
        with httpx.Client(timeout=stream_timeout, trust_env=False) as client:
            with client.stream(
                "POST",
                f"{self.url}/chat/completions",
                headers={"Authorization": f"Bearer {self.key}"},
                json=payload,
            ) as response:
                response.raise_for_status()
                for raw_line in response.iter_lines():
                    line = raw_line.strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    if chunk.get("usage"):
                        usage = chunk["usage"]
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    if delta.get("content"):
                        content_parts.append(str(delta["content"]))
                    for tc in delta.get("tool_calls") or []:
                        idx = int(tc.get("index", 0))
                        entry = tool_calls_map.setdefault(
                            idx,
                            {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                        )
                        if tc.get("id"):
                            entry["id"] = str(tc["id"])
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            entry["function"]["name"] += str(fn["name"])
                        if fn.get("arguments"):
                            entry["function"]["arguments"] += str(fn["arguments"])
        message: dict = {"role": "assistant", "content": "".join(content_parts) or None}
        if tool_calls_map:
            message["tool_calls"] = [tool_calls_map[i] for i in sorted(tool_calls_map)]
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
