# TraceEval — OpenTelemetry GenAI Observability & Automated Eval Platform

**TraceEval** is an industry-grade observability, cost-accounting, drift-monitoring, and CI/CD evaluation harness for LLM and agentic AI systems, aligned with **OpenTelemetry GenAI Semantic Conventions** (`gen_ai.*`).

## Architecture

```mermaid
flowchart LR
    A["Agent / LLM Workflow"] --> T["OpenTelemetry-Compatible Tracer\n(contextvars + W3C traceparent)"]
    T --> S["SQLite WAL Trace Store\n(p50/p95/p99 + Cost Rollups)"]
    T --> O["OTLP/JSON Exporter"]
    S --> D["FastAPI + Dark-Mode\nSpan Waterfall Dashboard"]
    S --> M["Drift Detector\n(PSI + SLO Burn Alerts)"]
    G["Golden Dataset (YAML/JSON)"] --> R["Eval Runner\n(Deterministic + Groundedness + Judge)"]
    R --> C["CI/CD Regression Gate\n(Bootstrap 95% CI + Diff)"]
    R --> S
```

## Capabilities

- **OTel-Compatible Tracer & Context Propagation** (`tracer.py`): Async-safe `contextvars` parent-child span trees, W3C `traceparent` headers, automatic exception events, per-span token/cost calculation, and **OTLP/JSON** export & ingest.
- **Versioned Token Pricing Engine** (`pricing.py`): Input, output, and cached-token cost accounting across OpenAI, Anthropic, Gemini, and local models.
- **SQLite WAL Store & Percentile Analytics** (`store.py`): Indexed trace/span storage with `p50`/`p95`/`p99` latency, error rate, token rollups, and per-model cost breakdowns.
- **Composable Evaluator Suite** (`evaluators.py`):
  - *Deterministic*: `ExactMatchEvaluator`, `RegexEvaluator`, `JSONSchemaEvaluator`, `ToolTrajectoryEvaluator`, `CitationValidityEvaluator`, `LatencyBudgetEvaluator`, `CostBudgetEvaluator`, `NoSecretLeakEvaluator`.
  - *Groundedness*: `FaithfulnessEvaluator` (claim/number-to-context consistency), `AnswerRelevanceEvaluator`.
  - *Rubric*: `LLMJudgeEvaluator` with pluggable frontier judge callback and deterministic offline fallback.
- **CI/CD Regression Gating** (`runner.py`): Runs YAML/JSON golden datasets, computes **bootstrap 95% confidence intervals**, diffs baseline vs. candidate runs, and exits non-zero on quality, pass-rate, latency, or cost regressions.
- **Production Drift & SLO Monitor** (`drift.py`): Computes **Population Stability Index (PSI)** across latency, token, and cost distributions and triggers SLO breach alerts.
- **Interactive Web Dashboard** (`dashboard.py`): Self-contained FastAPI + dark-mode span waterfall timeline UI at `/` with `/api/overview`, `/api/traces`, `/api/evals`, `/api/evals/compare`, `/api/drift`, and `/api/otlp/v1/traces`.

## Quickstart

```bash
pip install -e ".[dashboard,dev]"

# Seed realistic multi-agent traces and baseline eval run
traceeval demo --db traceeval.db

# Run golden dataset evaluation
traceeval eval datasets/agent_golden_dataset.yaml --label candidate

# Compare baseline vs candidate in CI/CD
traceeval compare <baseline_run_id> <candidate_run_id>

# Launch dark-mode span waterfall dashboard
traceeval serve --port 8082

# Run tests
pytest -v
```

## License

MIT
