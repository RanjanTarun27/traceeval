"""Command-line interface for TraceEval."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from traceeval.models import AgentExecutionOutput, EvalCase, SpanKind
from traceeval.runner import EvalRunner, compare_eval_reports, load_dataset
from traceeval.store import TraceStore
from traceeval.tracer import Tracer, export_otlp_json


def _demo_agent(case: EvalCase) -> AgentExecutionOutput:
    """Offline deterministic demo agent producing grounded answers."""
    time.sleep(0.01)
    ctx = " ".join(case.contexts)
    cites = " ".join(f"[{i}]" for i in range(1, case.required_citations + 1))
    text = f"{case.expected_output} {ctx[:180]} {cites}".strip()
    return AgentExecutionOutput(
        output_text=text,
        tools_called=list(case.expected_tools),
        contexts_used=list(case.contexts),
        latency_ms=42.5,
        cost_usd=0.0004,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="traceeval",
        description="OpenTelemetry GenAI observability & automated agent eval harness.",
    )
    parser.add_argument("--db", default="traceeval.db", help="SQLite store path.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_eval = sub.add_parser("eval", help="Run golden dataset evaluation.")
    p_eval.add_argument("dataset", help="Path to YAML/JSON dataset.")
    p_eval.add_argument("--label", default="candidate")
    p_eval.add_argument("--json", default=None)

    p_cmp = sub.add_parser("compare", help="Compare baseline vs candidate eval runs.")
    p_cmp.add_argument("baseline_id")
    p_cmp.add_argument("candidate_id")

    sub.add_parser("stats", help="Show trace & cost observability overview.")

    p_otlp = sub.add_parser("export-otlp", help="Export trace spans to OTLP/JSON.")
    p_otlp.add_argument("trace_id")
    p_otlp.add_argument("--output", default=None)

    p_demo = sub.add_parser("demo", help="Seed sample traces and eval runs.")
    p_demo.add_argument("--dataset", default=None)

    p_srv = sub.add_parser("serve", help="Start FastAPI observability dashboard.")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8082)

    args = parser.parse_args(argv)
    store = TraceStore(args.db)
    try:
        if args.command == "eval":
            suite_name, cases = load_dataset(args.dataset)
            report = EvalRunner(store=store).run(cases, _demo_agent, suite_name=suite_name, label=args.label)
            if args.json:
                Path(args.json).write_text(report.model_dump_json(indent=2), encoding="utf-8")
            print(
                f"Run {report.run_id} ({report.suite_name}/{report.label}) | "
                f"PassRate={report.pass_rate:.1%} | Mean={report.mean_score:.3f} "
                f"CI95=[{report.ci95_low:.3f}, {report.ci95_high:.3f}] | p95={report.p95_latency_ms:.1f}ms"
            )
            return 0 if report.pass_rate >= 0.80 else 1

        if args.command == "compare":
            reg = compare_eval_reports(store.get_eval_run(args.baseline_id), store.get_eval_run(args.candidate_id))
            print(json.dumps(reg.model_dump(), indent=2))
            return 0 if reg.passed_gate else 1

        if args.command == "stats":
            print(json.dumps(store.get_metrics_overview(), indent=2))
            return 0

        if args.command == "export-otlp":
            otlp = export_otlp_json(store.get_trace(args.trace_id))
            text = json.dumps(otlp, indent=2)
            if args.output:
                Path(args.output).write_text(text, encoding="utf-8")
                print(f"Wrote OTLP JSON to {args.output}")
            else:
                print(text)
            return 0

        if args.command == "demo":
            tracer = Tracer(service_name="atlasgraph-demo", sink=store.record_span)
            for idx in range(6):
                with tracer.span(f"research.workflow.{idx + 1}", kind=SpanKind.AGENT):
                    with tracer.span("guardrail.input", kind=SpanKind.GUARDRAIL):
                        time.sleep(0.002)
                    with tracer.span("llm.plan", kind=SpanKind.LLM, model="gpt-4o-mini") as llm_sp:
                        time.sleep(0.008 + idx * 0.001)
                        llm_sp.set_usage(input_tokens=420, output_tokens=160)
                    with tracer.span("tool.web_search", kind=SpanKind.TOOL):
                        time.sleep(0.012)
                    with tracer.span("llm.synthesize", kind=SpanKind.LLM, model="claude-3-5-sonnet-latest") as syn_sp:
                        time.sleep(0.015)
                        syn_sp.set_usage(input_tokens=980, output_tokens=410)
            ds = args.dataset or str(Path(__file__).resolve().parents[2] / "datasets" / "agent_golden_dataset.yaml")
            if Path(ds).exists():
                suite_name, cases = load_dataset(ds)
                EvalRunner(store=store).run(cases, _demo_agent, suite_name=suite_name, label="baseline")
            print(json.dumps(store.get_metrics_overview(), indent=2))
            return 0

        if args.command == "serve":
            import uvicorn

            os.environ["TRACEEVAL_DB"] = str(args.db)
            uvicorn.run("traceeval.dashboard:app", host=args.host, port=args.port, reload=False)
            return 0
        return 1
    finally:
        store.close()


if __name__ == "__main__":
    raise SystemExit(main())
