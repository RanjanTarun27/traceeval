"""OpenTelemetry GenAI-compatible tracer with context propagation and OTLP-JSON export."""

from __future__ import annotations

import contextvars
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any
from uuid import uuid4

from traceeval.models import Span, SpanKind, SpanStatus
from traceeval.pricing import calculate_cost_usd

_current_trace_id: contextvars.ContextVar[str | None] = contextvars.ContextVar("traceeval_trace_id", default=None)
_current_span_id: contextvars.ContextVar[str | None] = contextvars.ContextVar("traceeval_span_id", default=None)


def make_traceparent(trace_id: str, span_id: str, sampled: bool = True) -> str:
    """Format a W3C traceparent header value."""
    flags = "01" if sampled else "00"
    return f"00-{trace_id.ljust(32, '0')[:32]}-{span_id.ljust(16, '0')[:16]}-{flags}"


def parse_traceparent(header: str) -> tuple[str, str] | None:
    parts = header.strip().split("-")
    if len(parts) != 4 or len(parts[1]) != 32 or len(parts[2]) != 16:
        return None
    return parts[1], parts[2]


class ActiveSpan:
    """Mutable handle passed into `with tracer.span(...) as s:` blocks."""

    def __init__(
        self,
        *,
        trace_id: str,
        parent_span_id: str | None,
        name: str,
        kind: SpanKind,
        service_name: str,
        model: str | None,
        attributes: dict[str, Any],
    ) -> None:
        self.trace_id = trace_id
        self.span_id = uuid4().hex[:16]
        self.parent_span_id = parent_span_id
        self.name = name
        self.kind = kind
        self.service_name = service_name
        self.model = model
        self.attributes = dict(attributes)
        self.events: list[dict[str, Any]] = []
        self.start_time_ns = time.time_ns()
        self.end_time_ns = self.start_time_ns
        self.status = SpanStatus.OK
        self.error_message: str | None = None
        self.input_tokens = 0
        self.output_tokens = 0
        self.cached_tokens = 0
        self.cost_usd: float | None = None

    @property
    def traceparent(self) -> str:
        return make_traceparent(self.trace_id, self.span_id)

    def set_attribute(self, key: str, value: Any) -> None:
        self.attributes[key] = value

    def set_usage(
        self,
        *,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cached_tokens: int = 0,
        model: str | None = None,
        cost_usd: float | None = None,
    ) -> None:
        if model:
            self.model = model
            self.attributes["gen_ai.request.model"] = model
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.cached_tokens = cached_tokens
        self.attributes["gen_ai.usage.input_tokens"] = input_tokens
        self.attributes["gen_ai.usage.output_tokens"] = output_tokens
        if cached_tokens:
            self.attributes["gen_ai.usage.cached_tokens"] = cached_tokens
        self.cost_usd = cost_usd

    def add_event(self, name: str, attributes: dict[str, Any] | None = None) -> None:
        self.events.append({"name": name, "time_ns": time.time_ns(), "attributes": attributes or {}})

    def finalize(self) -> Span:
        self.end_time_ns = time.time_ns()
        duration_ms = max(0.0, (self.end_time_ns - self.start_time_ns) / 1_000_000.0)
        computed_cost = (
            self.cost_usd
            if self.cost_usd is not None
            else calculate_cost_usd(self.model, self.input_tokens, self.output_tokens, self.cached_tokens)
        )
        self.attributes.setdefault("gen_ai.operation.name", self.kind.value)
        if self.model:
            self.attributes.setdefault("gen_ai.request.model", self.model)
        self.attributes["gen_ai.usage.cost_usd"] = computed_cost
        return Span(
            trace_id=self.trace_id,
            span_id=self.span_id,
            parent_span_id=self.parent_span_id,
            name=self.name,
            kind=self.kind,
            service_name=self.service_name,
            start_time_ns=self.start_time_ns,
            end_time_ns=self.end_time_ns,
            duration_ms=round(duration_ms, 3),
            status=self.status,
            error_message=self.error_message,
            model=self.model,
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            cached_tokens=self.cached_tokens,
            cost_usd=computed_cost,
            attributes=self.attributes,
            events=self.events,
        )


class Tracer:
    """Lightweight async-safe tracer with automatic context propagation and span sink."""

    def __init__(
        self,
        *,
        service_name: str = "agent-service",
        sink: Callable[[Span], None] | None = None,
    ) -> None:
        self.service_name = service_name
        self.sink = sink
        self.spans: list[Span] = []

    @contextmanager
    def span(
        self,
        name: str,
        *,
        kind: SpanKind = SpanKind.AGENT,
        model: str | None = None,
        attributes: dict[str, Any] | None = None,
        trace_id: str | None = None,
        parent_span_id: str | None = None,
        traceparent: str | None = None,
    ) -> Iterator[ActiveSpan]:
        if traceparent:
            parsed = parse_traceparent(traceparent)
            if parsed:
                trace_id, parent_span_id = parsed

        active_trace_id = trace_id or _current_trace_id.get() or uuid4().hex
        active_parent_id = parent_span_id if parent_span_id is not None else _current_span_id.get()

        handle = ActiveSpan(
            trace_id=active_trace_id,
            parent_span_id=active_parent_id,
            name=name,
            kind=kind,
            service_name=self.service_name,
            model=model,
            attributes=attributes or {},
        )
        tok_trace = _current_trace_id.set(handle.trace_id)
        tok_span = _current_span_id.set(handle.span_id)
        try:
            yield handle
        except Exception as exc:
            handle.status = SpanStatus.ERROR
            handle.error_message = f"{type(exc).__name__}: {exc}"
            handle.add_event("exception", {"exception.type": type(exc).__name__, "exception.message": str(exc)})
            raise
        finally:
            _current_trace_id.reset(tok_trace)
            _current_span_id.reset(tok_span)
            finished = handle.finalize()
            self.spans.append(finished)
            if self.sink:
                self.sink(finished)


def _to_otlp_attr(value: Any) -> dict[str, Any]:
    if isinstance(value, bool):
        return {"boolValue": value}
    if isinstance(value, int):
        return {"intValue": str(value)}
    if isinstance(value, float):
        return {"doubleValue": value}
    return {"stringValue": str(value)}


def export_otlp_json(spans: list[Span], *, service_name: str = "agent-service") -> dict[str, Any]:
    """Serialize spans to OpenTelemetry OTLP/JSON `resourceSpans` format."""
    otlp_spans = []
    for sp in spans:
        attrs = [{"key": k, "value": _to_otlp_attr(v)} for k, v in sp.attributes.items()]
        otlp_spans.append(
            {
                "traceId": sp.trace_id,
                "spanId": sp.span_id,
                "parentSpanId": sp.parent_span_id or "",
                "name": sp.name,
                "kind": 1,  # INTERNAL
                "startTimeUnixNano": str(sp.start_time_ns),
                "endTimeUnixNano": str(sp.end_time_ns),
                "attributes": attrs,
                "status": {
                    "code": 2 if sp.status == SpanStatus.ERROR else 1,
                    "message": sp.error_message or "",
                },
            }
        )
    return {
        "resourceSpans": [
            {
                "resource": {
                    "attributes": [
                        {"key": "service.name", "value": {"stringValue": service_name}},
                    ]
                },
                "scopeSpans": [
                    {
                        "scope": {"name": "traceeval.tracer", "version": "1.0.0"},
                        "spans": otlp_spans,
                    }
                ],
            }
        ]
    }
