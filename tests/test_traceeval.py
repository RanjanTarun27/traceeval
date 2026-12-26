"""Comprehensive tests for TraceEval observability, evals, regression gating, drift, and dashboard."""

from __future__ import annotations

from pathlib import Path

import pytest

from traceeval.drift import DriftDetector, compute_psi
from traceeval.evaluators import (
    CitationValidityEvaluator,
    FaithfulnessEvaluator,
    JSONSchemaEvaluator,
    NoSecretLeakEvaluator,
    ToolTrajectoryEvaluator,
)
from traceeval.models import AgentExecutionOutput, EvalCase, SpanKind
from traceeval.pricing import calculate_cost_usd
from traceeval.runner import EvalRunner, compare_eval_reports, load_dataset
from traceeval.store import TraceStore
from traceeval.tracer import Tracer, export_otlp_json, make_traceparent, parse_traceparent


def test_tracer_context_propagation_cost_and_otlp(tmp_path):
    store = TraceStore(tmp_path / "obs.db")
    tracer = Tracer(service_name="atlas-test", sink=store.record_span)

    with tracer.span("workflow.root", kind=SpanKind.AGENT) as root:
        tp = root.traceparent
        parsed = parse_traceparent(tp)
        assert parsed is not None
        with tracer.span("llm.plan", kind=SpanKind.LLM, model="gpt-4o-mini") as llm:
            llm.set_usage(input_tokens=1000, output_tokens=500)
        with tracer.span("tool.search", kind=SpanKind.TOOL):
            pass

    spans = store.get_trace(root.trace_id)
    assert len(spans) == 3
    llm_span = next(s for s in spans if s.name == "llm.plan")
    assert llm_span.parent_span_id == root.span_id
    assert llm_span.cost_usd == calculate_cost_usd("gpt-4o-mini", 1000, 500)
    assert llm_span.cost_usd > 0

    otlp = export_otlp_json(spans, service_name="atlas-test")
    assert len(otlp["resourceSpans"][0]["scopeSpans"][0]["spans"]) == 3

    overview = store.get_metrics_overview()
    assert overview["total_traces"] == 1
    assert overview["total_tokens"] == 1500
    assert make_traceparent(root.trace_id, root.span_id).startswith("00-")
    store.close()


def test_evaluators_deterministic_and_groundedness():
    case = EvalCase(
        case_id="c1",
        input_query="Summarize OTel tracing",
        expected_output="OpenTelemetry tracks span latency and token cost.",
        expected_tools=["search", "synthesize"],
        contexts=["OpenTelemetry tracks span latency, token usage, and per-trace cost for LLM agents."],
        required_citations=1,
    )
    good = AgentExecutionOutput(
        output_text="OpenTelemetry tracks span latency and per-trace token cost for agents [1].",
        tools_called=["search", "synthesize"],
        contexts_used=case.contexts,
        latency_ms=120.0,
        cost_usd=0.001,
    )
    assert ToolTrajectoryEvaluator(strict_order=True).evaluate(case, good).passed
    assert FaithfulnessEvaluator().evaluate(case, good).passed
    assert CitationValidityEvaluator().evaluate(case, good).passed
    assert NoSecretLeakEvaluator().evaluate(case, good).passed

    bad_secret = AgentExecutionOutput(output_text="Key: sk-proj-AbCdEf1234567890GhIjKlMnOpQrStUv")
    assert not NoSecretLeakEvaluator().evaluate(case, bad_secret).passed

    schema_ev = JSONSchemaEvaluator(required_keys=["plan", "risk"])
    assert schema_ev.evaluate(case, AgentExecutionOutput(output_text='{"plan": "ok", "risk": "low"}')).passed
    assert not schema_ev.evaluate(case, AgentExecutionOutput(output_text='{"plan": "ok"}')).passed


def test_eval_runner_and_regression_gating(tmp_path):
    ds_path = Path(__file__).resolve().parents[1] / "datasets" / "agent_golden_dataset.yaml"
    suite_name, cases = load_dataset(ds_path)
    store = TraceStore(tmp_path / "evals.db")
    runner = EvalRunner(store=store)

    def good_agent(c: EvalCase) -> AgentExecutionOutput:
        return AgentExecutionOutput(
            output_text=f"{c.expected_output} {' '.join(c.contexts)} [1]",
            tools_called=list(c.expected_tools),
            contexts_used=list(c.contexts),
            latency_ms=80.0,
            cost_usd=0.001,
        )

    def regressed_agent(c: EvalCase) -> AgentExecutionOutput:
        return AgentExecutionOutput(
            output_text="Unrelated short answer with no citation.",
            tools_called=[],
            contexts_used=list(c.contexts),
            latency_ms=950.0,
            cost_usd=0.09,
        )

    base = runner.run(cases, good_agent, suite_name=suite_name, label="baseline")
    cand = runner.run(cases, regressed_agent, suite_name=suite_name, label="candidate")

    assert base.pass_rate == 1.0
    assert base.ci95_low <= base.mean_score <= base.ci95_high
    reg = compare_eval_reports(base, cand)
    assert reg.passed_gate is False
    assert len(reg.gate_failures) >= 2
    assert len(reg.regressed_cases) == len(cases)
    store.close()


def test_drift_detector_psi_and_slo():
    base_lat = [100, 105, 110, 98, 102, 108, 112, 99, 104, 107]
    stable_lat = [101, 106, 109, 97, 103, 107, 111, 100, 105, 108]
    shifted_lat = [800, 950, 1200, 1500, 2900, 3100, 2800, 1900, 2600, 3000]

    assert compute_psi(base_lat, stable_lat) < 0.15
    assert compute_psi(base_lat, shifted_lat) > 0.25

    report = DriftDetector(max_error_rate_slo=0.02, max_p95_latency_slo_ms=2000.0).analyze(
        baseline_latencies=base_lat,
        current_latencies=shifted_lat,
        current_error_rate=0.08,
    )
    assert report.overall_status == "drift"
    assert len(report.slo_alerts) == 2


def test_dashboard_api_and_otlp_ingest(tmp_path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from traceeval.dashboard import create_app

    store = TraceStore(tmp_path / "dash.db")
    tracer = Tracer(service_name="svc", sink=store.record_span)
    with tracer.span("agent.run", kind=SpanKind.AGENT, model="gpt-4o-mini") as sp:
        sp.set_usage(input_tokens=200, output_tokens=100)

    client = TestClient(create_app(store=store))
    assert client.get("/").status_code == 200
    assert "TraceEval" in client.get("/").text
    assert client.get("/api/overview").json()["total_traces"] == 1
    traces = client.get("/api/traces").json()
    assert len(traces) == 1
    assert client.get(f"/api/traces/{traces[0]['trace_id']}").status_code == 200

    # Round-trip OTLP ingest
    otlp = export_otlp_json(store.get_trace(traces[0]["trace_id"]), service_name="otlp-ingest-test")
    ingest = client.post("/api/otlp/v1/traces", json=otlp)
    assert ingest.status_code == 200
    assert ingest.json()["ingested_spans"] == 1
    store.close()
