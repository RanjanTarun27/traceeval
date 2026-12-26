"""Pydantic v2 models for OpenTelemetry-aligned tracing, evals, regression gating, and drift."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class SpanKind(str, Enum):
    AGENT = "agent"
    LLM = "llm"
    TOOL = "tool"
    RETRIEVAL = "retrieval"
    GUARDRAIL = "guardrail"
    EVAL = "eval"


class SpanStatus(str, Enum):
    OK = "ok"
    ERROR = "error"


class Span(BaseModel):
    trace_id: str
    span_id: str = Field(default_factory=lambda: uuid4().hex[:16])
    parent_span_id: str | None = None
    name: str
    kind: SpanKind = SpanKind.AGENT
    service_name: str = "agent-service"
    start_time_ns: int
    end_time_ns: int
    duration_ms: float
    status: SpanStatus = SpanStatus.OK
    error_message: str | None = None
    model: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    cost_usd: float = 0.0
    attributes: dict[str, Any] = Field(default_factory=dict)
    events: list[dict[str, Any]] = Field(default_factory=list)
    created_at: str = Field(default_factory=utc_now_iso)


class TraceSummary(BaseModel):
    trace_id: str
    root_name: str
    service_name: str
    span_count: int
    duration_ms: float
    total_input_tokens: int
    total_output_tokens: int
    total_cost_usd: float
    has_error: bool
    started_at: str


class MetricScore(BaseModel):
    metric: str
    score: float = Field(ge=0.0, le=1.0)
    passed: bool
    reason: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvalCase(BaseModel):
    case_id: str
    input_query: str
    expected_output: str = ""
    expected_tools: list[str] = Field(default_factory=list)
    contexts: list[str] = Field(default_factory=list)
    required_citations: int = 0
    max_latency_ms: float = 10_000.0
    max_cost_usd: float = 0.50
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class AgentExecutionOutput(BaseModel):
    output_text: str
    tools_called: list[str] = Field(default_factory=list)
    contexts_used: list[str] = Field(default_factory=list)
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    trace_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvalCaseResult(BaseModel):
    case_id: str
    passed: bool
    composite_score: float
    latency_ms: float
    cost_usd: float
    trace_id: str | None = None
    scores: list[MetricScore] = Field(default_factory=list)
    output_preview: str = ""
    tags: list[str] = Field(default_factory=list)


class EvalSuiteReport(BaseModel):
    run_id: str = Field(default_factory=lambda: f"eval_{uuid4().hex[:10]}")
    suite_name: str
    label: str = "candidate"
    total_cases: int
    passed_cases: int
    pass_rate: float
    mean_score: float
    ci95_low: float
    ci95_high: float
    p50_latency_ms: float
    p95_latency_ms: float
    total_cost_usd: float
    avg_cost_usd: float
    metric_averages: dict[str, float] = Field(default_factory=dict)
    results: list[EvalCaseResult] = Field(default_factory=list)
    created_at: str = Field(default_factory=utc_now_iso)


class RegressionReport(BaseModel):
    baseline_run_id: str
    candidate_run_id: str
    passed_gate: bool
    pass_rate_delta: float
    mean_score_delta: float
    p95_latency_delta_ms: float
    avg_cost_delta_usd: float
    metric_deltas: dict[str, float] = Field(default_factory=dict)
    regressed_cases: list[str] = Field(default_factory=list)
    improved_cases: list[str] = Field(default_factory=list)
    gate_failures: list[str] = Field(default_factory=list)


class DriftMetricResult(BaseModel):
    metric: str
    psi: float
    status: str  # stable | warning | drift
    baseline_mean: float
    current_mean: float
    shift_pct: float


class DriftReport(BaseModel):
    overall_status: str  # stable | warning | drift
    baseline_count: int
    current_count: int
    metrics: list[DriftMetricResult] = Field(default_factory=list)
    slo_alerts: list[str] = Field(default_factory=list)
    generated_at: str = Field(default_factory=utc_now_iso)
