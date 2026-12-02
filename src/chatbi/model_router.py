"""Versioned ModelCapabilityCatalog, Pydantic Discriminated Union request validation, and tiered ModelRouter."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

from chatbi.guardrails.semantics import ASSETS_ROOT
from chatbi.models import Model, Reply
from chatbi.observability import METRICS

DEFAULT_MODEL_CATALOG_PATH = ASSETS_ROOT / "semantics" / "model_catalog.yaml"


class ModelCapability(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    provider: Literal["deepseek", "qwen", "openai"]
    tier: Literal["fast", "strong"]
    context_window: int = Field(ge=4096)
    max_output_tokens: int = Field(ge=256)
    supports_tools: bool = True
    supports_required_tool_choice: bool = True
    supports_prompt_cache: bool = False
    input_cost_per_1m: float = Field(ge=0.0)
    output_cost_per_1m: float = Field(ge=0.0)
    avg_latency_ms: int = Field(ge=1)
    default_disable_thinking: bool = False


class DeepSeekRequestSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: Literal["deepseek"] = "deepseek"
    model: str
    messages: list[dict[str, Any]]
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(ge=1, le=8192)
    tools: list[dict[str, Any]] | None = None
    tool_choice: Literal["auto", "required", "none"] | None = None
    parallel_tool_calls: bool = False
    disable_thinking: bool = True

    @model_validator(mode="after")
    def _check_reasoner_constraints(self) -> DeepSeekRequestSpec:
        if "reasoner" in self.model.lower() and self.tool_choice == "required":
            raise ValueError("deepseek-reasoner does not support tool_choice='required'; use 'auto'.")
        return self

    def to_http_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": self.messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if self.tools:
            payload["tools"] = self.tools
            payload["tool_choice"] = self.tool_choice or "required"
            payload["parallel_tool_calls"] = self.parallel_tool_calls
        if self.disable_thinking:
            payload["thinking"] = {"type": "disabled"}
        return payload


class QwenRequestSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: Literal["qwen"] = "qwen"
    model: str
    messages: list[dict[str, Any]]
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(ge=1, le=8192)
    tools: list[dict[str, Any]] | None = None
    tool_choice: Literal["auto", "required", "none"] | None = None
    parallel_tool_calls: bool = False
    enable_thinking: bool = False

    def to_http_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": self.messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "enable_thinking": self.enable_thinking,
        }
        if self.tools:
            payload["tools"] = self.tools
            payload["tool_choice"] = self.tool_choice or "required"
            payload["parallel_tool_calls"] = self.parallel_tool_calls
        return payload


class OpenAIRequestSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: Literal["openai"] = "openai"
    model: str
    messages: list[dict[str, Any]]
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(ge=1, le=16384)
    tools: list[dict[str, Any]] | None = None
    tool_choice: Literal["auto", "required", "none"] | None = None
    parallel_tool_calls: bool = False

    def to_http_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": self.messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if self.tools:
            payload["tools"] = self.tools
            payload["tool_choice"] = self.tool_choice or "required"
            payload["parallel_tool_calls"] = self.parallel_tool_calls
        return payload


ProviderRequestSpec = Annotated[
    DeepSeekRequestSpec | QwenRequestSpec | OpenAIRequestSpec,
    Field(discriminator="provider"),
]
_REQUEST_ADAPTER: TypeAdapter[ProviderRequestSpec] = TypeAdapter(ProviderRequestSpec)


def build_validated_payload(
    *,
    provider: str,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    max_tokens: int,
    temperature: float = 0.0,
    tool_choice: str | None = None,
    disable_thinking: bool = True,
) -> dict[str, Any]:
    """Validate provider-specific parameters locally via Pydantic Discriminated Union before network I/O."""
    raw: dict[str, Any] = {
        "provider": provider,
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "tools": tools or None,
        "tool_choice": tool_choice if tools else None,
        "parallel_tool_calls": False,
    }
    if provider == "deepseek":
        raw["disable_thinking"] = disable_thinking
    elif provider == "qwen":
        raw["enable_thinking"] = not disable_thinking
    spec = _REQUEST_ADAPTER.validate_python(raw)
    return spec.to_http_payload()


class ModelCapabilityCatalog:
    """Versioned model metadata registry supporting deterministic constraint filtering and scoring."""

    def __init__(self, path: Path | None = None):
        src = path or DEFAULT_MODEL_CATALOG_PATH
        data = yaml.safe_load(src.read_text(encoding="utf-8"))
        self.version: str = str(data.get("version", "1.0"))
        self.models: dict[str, ModelCapability] = {
            m["id"]: ModelCapability.model_validate(m) for m in data.get("models", [])
        }

    def get(self, model_id: str) -> ModelCapability | None:
        return self.models.get(model_id)

    def select(
        self,
        *,
        tier: Literal["fast", "strong"] = "fast",
        min_context: int = 8192,
        require_tools: bool = True,
        require_cache: bool = False,
        prefer_low_cost: bool = True,
    ) -> list[ModelCapability]:
        candidates = [
            m
            for m in self.models.values()
            if m.tier == tier
            and m.context_window >= min_context
            and (not require_tools or m.supports_tools)
            and (not require_cache or m.supports_prompt_cache)
        ]
        if prefer_low_cost:
            candidates.sort(key=lambda m: (m.input_cost_per_1m + m.output_cost_per_1m, m.avg_latency_ms))
        else:
            candidates.sort(key=lambda m: (m.avg_latency_ms, m.input_cost_per_1m))
        return candidates


class CircuitBreaker:
    """Per-model failure circuit breaker preventing cascading timeouts."""

    def __init__(self, failure_threshold: int = 2, cooldown_seconds: float = 60.0):
        self.failure_threshold = failure_threshold
        self.cooldown_seconds = cooldown_seconds
        self._failures: dict[str, int] = {}
        self._opened_until: dict[str, float] = {}

    def is_open(self, model_name: str) -> bool:
        until = self._opened_until.get(model_name, 0.0)
        if until <= 0.0:
            return False
        if time.monotonic() >= until:
            self._opened_until.pop(model_name, None)
            self._failures[model_name] = 0
            return False
        return True

    def record_success(self, model_name: str) -> None:
        self._failures[model_name] = 0
        self._opened_until.pop(model_name, None)

    def record_failure(self, model_name: str) -> None:
        cnt = self._failures.get(model_name, 0) + 1
        self._failures[model_name] = cnt
        if cnt >= self.failure_threshold:
            self._opened_until[model_name] = time.monotonic() + self.cooldown_seconds


class RoutedModel:
    """Tiered ModelRouter implementing the Model Protocol with complexity escalation and circuit-breaker fallback."""

    def __init__(
        self,
        *,
        fast_model: Model,
        strong_model: Model | None = None,
        fallback_models: list[Model] | None = None,
        fast_name: str = "fast",
        strong_name: str = "strong",
        escalate_after_steps: int = 4,
        breaker: CircuitBreaker | None = None,
    ):
        self.fast_model = fast_model
        self.strong_model = strong_model or fast_model
        self.fallback_models = list(fallback_models or [])
        self.fast_name = fast_name
        self.strong_name = strong_name
        self.escalate_after_steps = escalate_after_steps
        self.breaker = breaker or CircuitBreaker()
        self.routing_log: list[dict[str, Any]] = []

    def _should_escalate(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> tuple[bool, str]:
        tool_turns = sum(1 for m in messages if m.get("role") == "tool")
        if tool_turns >= self.escalate_after_steps:
            return True, f"high_step_count({tool_turns})"
        # Escalate immediately if the previous tool call returned an AST/SQL error requiring self-repair
        for msg in reversed(messages):
            if msg.get("role") == "tool":
                try:
                    obs = json.loads(msg.get("content") or "{}")
                    if isinstance(obs, dict) and obs.get("error"):
                        return True, "tool_error_repair"
                except Exception:
                    pass
                break
        # Escalate for multi-step root-cause investigation action space
        tool_names = {t.get("function", {}).get("name") for t in tools}
        if "register_hypothesis" in tool_names or "test_hypothesis" in tool_names:
            return True, "deep_investigation_tier"
        return False, "standard_fast_tier"

    def complete(self, messages: list[dict], tools: list[dict], max_tokens: int, timeout: float) -> Reply:
        escalate, reason = self._should_escalate(messages, tools)
        ordered: list[tuple[str, Model]] = []
        if escalate:
            ordered.append((self.strong_name, self.strong_model))
            if self.fast_model is not self.strong_model:
                ordered.append((self.fast_name, self.fast_model))
        else:
            ordered.append((self.fast_name, self.fast_model))
            if self.strong_model is not self.fast_model:
                ordered.append((self.strong_name, self.strong_model))
        for idx, fb in enumerate(self.fallback_models):
            ordered.append((f"fallback_{idx}", fb))

        last_exc: Exception | None = None
        attempted_first: str | None = None
        for name, candidate in ordered:
            if self.breaker.is_open(name):
                continue
            if attempted_first is None:
                attempted_first = name
            try:
                reply = candidate.complete(messages, tools, max_tokens, timeout)
                self.breaker.record_success(name)
                if attempted_first != name:
                    METRICS.inc("chatbi_model_fallback_total", from_model=attempted_first, to_model=name)
                self.routing_log.append(
                    {"selected": name, "reason": reason, "escalated": escalate, "fallback": attempted_first != name}
                )
                return reply
            except Exception as exc:
                self.breaker.record_failure(name)
                last_exc = exc
                continue
        if last_exc is not None:
            raise last_exc
        raise RuntimeError("No available models in RoutedModel (all circuits open)")
