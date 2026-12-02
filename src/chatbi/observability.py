"""Zero-dependency OpenTelemetry-compatible tracing and Prometheus metrics registry."""
from __future__ import annotations

import contextlib
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Iterator

from chatbi.contracts import uid

try:
    from opentelemetry import trace as _otel_trace  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - optional dependency
    _otel_trace = None


def _escape_label(val: Any) -> str:
    return str(val).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


class MetricsRegistry:
    """Thread-safe in-process Prometheus exposition metrics store."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: dict[tuple[str, tuple[tuple[str, str], ...]], float] = defaultdict(float)
        self._summaries: dict[tuple[str, tuple[tuple[str, str], ...]], list[float]] = defaultdict(list)
        self._help: dict[str, tuple[str, str]] = {
            "chatbi_runs_total": ("counter", "Total ChatBI agent runs by final status and runner."),
            "chatbi_tool_calls_total": ("counter", "Total tool invocations by tool name and outcome."),
            "chatbi_guardrail_rejections_total": ("counter", "Total AST/security guardrail rejections by reason."),
            "chatbi_guardrail_warnings_total": ("counter", "Total AST semantic guardrail warnings emitted in observe/standard modes."),
            "chatbi_guardrail_repairs_total": ("counter", "Total queries that succeeded after an earlier AST guardrail rejection in the same run."),
            "chatbi_sanity_warnings_total": ("counter", "Total post-execution sanity warnings by kind."),
            "chatbi_checkpoint_resumed_total": ("counter", "Total runs resumed from persisted checkpoints."),
            "chatbi_run_cancelled_total": ("counter", "Total runs cancelled due to client disconnect or cancel token."),
            "chatbi_idempotency_hits_total": ("counter", "Total tool calls served from idempotency store."),
            "chatbi_model_fallback_total": ("counter", "Total model router fallback switches."),
            "chatbi_llm_latency_seconds": ("summary", "Observed LLM completion latency in seconds."),
            "chatbi_tool_duration_seconds": ("summary", "Observed tool execution duration in seconds."),
            "chatbi_prompt_cache_hit_ratio": ("summary", "Observed prompt prefix cache hit ratio (0-1)."),
        }

    def inc(self, name: str, amount: float = 1.0, **labels: Any) -> None:
        key = (name, tuple(sorted((k, str(v)) for k, v in labels.items())))
        with self._lock:
            self._counters[key] += amount

    def observe(self, name: str, value: float, **labels: Any) -> None:
        key = (name, tuple(sorted((k, str(v)) for k, v in labels.items())))
        with self._lock:
            buf = self._summaries[key]
            buf.append(float(value))
            if len(buf) > 5000:
                del buf[: len(buf) - 5000]

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            counters = {
                f"{name}{dict(lbls)}": val for (name, lbls), val in self._counters.items()
            }
            summaries = {}
            for (name, lbls), vals in self._summaries.items():
                if not vals:
                    continue
                s = sorted(vals)
                p95_idx = min(len(s) - 1, int(0.95 * (len(s) - 1)))
                summaries[f"{name}{dict(lbls)}"] = {
                    "count": len(s),
                    "sum": round(sum(s), 6),
                    "avg": round(sum(s) / len(s), 6),
                    "p95": round(s[p95_idx], 6),
                }
            return {"counters": counters, "summaries": summaries}

    def render_prometheus(self) -> str:
        lines: list[str] = []
        emitted_headers: set[str] = set()
        with self._lock:
            for (name, lbls), val in sorted(self._counters.items()):
                if name not in emitted_headers and name in self._help:
                    mtype, help_text = self._help[name]
                    lines.append(f"# HELP {name} {help_text}")
                    lines.append(f"# TYPE {name} {mtype}")
                    emitted_headers.add(name)
                label_str = ""
                if lbls:
                    parts = [f'{k}="{_escape_label(v)}"' for k, v in lbls]
                    label_str = "{" + ",".join(parts) + "}"
                lines.append(f"{name}{label_str} {val:g}")

            for (name, lbls), vals in sorted(self._summaries.items()):
                if not vals:
                    continue
                if name not in emitted_headers and name in self._help:
                    mtype, help_text = self._help[name]
                    lines.append(f"# HELP {name} {help_text}")
                    lines.append(f"# TYPE {name} {mtype}")
                    emitted_headers.add(name)
                label_str = ""
                if lbls:
                    parts = [f'{k}="{_escape_label(v)}"' for k, v in lbls]
                    label_str = "{" + ",".join(parts) + "}"
                lines.append(f"{name}_sum{label_str} {sum(vals):.6f}")
                lines.append(f"{name}_count{label_str} {len(vals)}")
        return "\n".join(lines) + ("\n" if lines else "")

    def reset(self) -> None:
        with self._lock:
            self._counters.clear()
            self._summaries.clear()


METRICS = MetricsRegistry()


@dataclass
class SpanRecord:
    span_id: str
    trace_id: str
    parent_span_id: str | None
    session_id: str
    run_id: str
    name: str
    status: str = "ok"
    duration_ms: float = 0.0
    attributes: dict[str, Any] = field(default_factory=dict)
    created: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "span_id": self.span_id,
            "trace_id": self.trace_id,
            "parent_span_id": self.parent_span_id,
            "session_id": self.session_id,
            "run_id": self.run_id,
            "name": self.name,
            "status": self.status,
            "duration_ms": round(self.duration_ms, 3),
            "attributes": self.attributes,
            "created": self.created,
        }


@contextlib.contextmanager
def trace_span(
    store: Any | None,
    *,
    name: str,
    trace_id: str,
    session_id: str,
    run_id: str,
    parent_span_id: str | None = None,
    attributes: dict[str, Any] | None = None,
) -> Iterator[SpanRecord]:
    """Record a structured span into SQLite WAL store and optional OpenTelemetry tracer."""
    record = SpanRecord(
        span_id=uid("span"),
        trace_id=trace_id,
        parent_span_id=parent_span_id,
        session_id=session_id,
        run_id=run_id,
        name=name,
        attributes=dict(attributes or {}),
    )
    otel_cm = (
        _otel_trace.get_tracer("chatbi").start_as_current_span(name)
        if _otel_trace is not None
        else contextlib.nullcontext()
    )
    t0 = time.monotonic()
    with otel_cm as otel_span:
        try:
            yield record
        except Exception as exc:
            record.status = "error"
            record.attributes["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
            raise
        finally:
            record.duration_ms = (time.monotonic() - t0) * 1000.0
            if otel_span is not None and hasattr(otel_span, "set_attribute"):
                for k, v in record.attributes.items():
                    if isinstance(v, (str, int, float, bool)):
                        otel_span.set_attribute(f"chatbi.{k}", v)
            if store is not None and hasattr(store, "record_span"):
                try:
                    store.record_span(record.to_dict())
                except Exception:
                    pass
