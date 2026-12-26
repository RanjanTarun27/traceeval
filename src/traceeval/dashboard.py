"""FastAPI observability API & self-contained dark-mode span waterfall web dashboard."""

from __future__ import annotations

import os
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

from traceeval.drift import DriftDetector
from traceeval.models import Span, SpanKind, SpanStatus
from traceeval.runner import compare_eval_reports
from traceeval.store import TraceStore

_DB_PATH = os.getenv("TRACEEVAL_DB", "traceeval.db")
_store: TraceStore | None = None


def get_store() -> TraceStore:
    global _store
    if _store is None:
        _store = TraceStore(_DB_PATH)
    return _store


def create_app(store: TraceStore | None = None) -> FastAPI:
    app = FastAPI(title="TraceEval Observability Platform", version="1.0.0")
    local_store = store

    def _s() -> TraceStore:
        return local_store if local_store is not None else get_store()

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "db": _s().db_path}

    @app.get("/api/overview")
    def overview() -> dict[str, Any]:
        return _s().get_metrics_overview()

    @app.get("/api/traces")
    def list_traces(limit: int = 50, error_only: bool = False) -> list[dict[str, Any]]:
        return [t.model_dump() for t in _s().list_traces(limit=limit, error_only=error_only)]

    @app.get("/api/traces/{trace_id}")
    def get_trace(trace_id: str) -> dict[str, Any]:
        spans = _s().get_trace(trace_id)
        if not spans:
            raise HTTPException(status_code=404, detail="Trace not found.")
        return {"trace_id": trace_id, "spans": [sp.model_dump() for sp in spans]}

    @app.get("/api/evals")
    def list_evals(limit: int = 20) -> list[dict[str, Any]]:
        return _s().list_eval_runs(limit=limit)

    @app.get("/api/evals/compare")
    def compare_evals(baseline_id: str, candidate_id: str) -> dict[str, Any]:
        base = _s().get_eval_run(baseline_id)
        cand = _s().get_eval_run(candidate_id)
        return compare_eval_reports(base, cand).model_dump()

    @app.get("/api/drift")
    def drift_status() -> dict[str, Any]:
        traces = _s().list_traces(limit=200)
        if len(traces) < 4:
            return {"overall_status": "stable", "note": "Need >=4 traces for PSI drift analysis."}
        mid = len(traces) // 2
        recent = traces[:mid]
        baseline = traces[mid:]
        err_rate = sum(1 for t in recent if t.has_error) / len(recent)
        report = DriftDetector().analyze(
            baseline_latencies=[t.duration_ms for t in baseline],
            current_latencies=[t.duration_ms for t in recent],
            baseline_tokens=[float(t.total_input_tokens + t.total_output_tokens) for t in baseline],
            current_tokens=[float(t.total_input_tokens + t.total_output_tokens) for t in recent],
            baseline_costs=[t.total_cost_usd for t in baseline],
            current_costs=[t.total_cost_usd for t in recent],
            current_error_rate=err_rate,
        )
        return report.model_dump()

    @app.post("/api/otlp/v1/traces")
    def ingest_otlp(payload: dict[str, Any]) -> dict[str, Any]:
        ingested = 0
        for rs in payload.get("resourceSpans", []):
            service = "otlp-service"
            for attr in rs.get("resource", {}).get("attributes", []):
                if attr.get("key") == "service.name":
                    service = attr.get("value", {}).get("stringValue", service)
            for ss in rs.get("scopeSpans", []):
                for sp in ss.get("spans", []):
                    start_ns = int(sp.get("startTimeUnixNano", 0))
                    end_ns = int(sp.get("endTimeUnixNano", start_ns))
                    attrs = {}
                    for a in sp.get("attributes", []):
                        val_obj = a.get("value", {})
                        attrs[a["key"]] = next(iter(val_obj.values()), "") if val_obj else ""
                    kind_raw = str(attrs.get("gen_ai.operation.name", "agent"))
                    kind = kind_raw if kind_raw in SpanKind._value2member_map_ else "agent"
                    code = sp.get("status", {}).get("code", 1)
                    _s().record_span(
                        Span(
                            trace_id=sp["traceId"],
                            span_id=sp["spanId"],
                            parent_span_id=sp.get("parentSpanId") or None,
                            name=sp.get("name", "span"),
                            kind=SpanKind(kind),
                            service_name=service,
                            start_time_ns=start_ns,
                            end_time_ns=end_ns,
                            duration_ms=round(max(0.0, (end_ns - start_ns) / 1_000_000.0), 3),
                            status=SpanStatus.ERROR if code == 2 else SpanStatus.OK,
                            error_message=sp.get("status", {}).get("message") or None,
                            model=attrs.get("gen_ai.request.model") or None,
                            input_tokens=int(attrs.get("gen_ai.usage.input_tokens", 0) or 0),
                            output_tokens=int(attrs.get("gen_ai.usage.output_tokens", 0) or 0),
                            cost_usd=float(attrs.get("gen_ai.usage.cost_usd", 0.0) or 0.0),
                            attributes=attrs,
                        )
                    )
                    ingested += 1
        return {"ingested_spans": ingested}

    @app.get("/", response_class=HTMLResponse)
    def dashboard() -> str:
        return _DASHBOARD_HTML

    return app


_DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>TraceEval — Agent Observability &amp; Evals</title>
<style>
  :root { --bg: #0b0f17; --card: #131a26; --border: #222c3f; --text: #e6edf7; --muted: #8b9bb4; --accent: #58a6ff; --ok: #3fb950; --err: #f85149; --warn: #d29922; }
  * { box-sizing: border-box; font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; }
  body { margin: 0; background: var(--bg); color: var(--text); padding: 24px; }
  header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 20px; }
  h1 { margin: 0; font-size: 20px; }
  .badge { background: #1c2738; border: 1px solid var(--border); padding: 4px 10px; border-radius: 999px; font-size: 12px; color: var(--muted); }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 14px; margin-bottom: 20px; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 16px; }
  .kpi-label { color: var(--muted); font-size: 12px; text-transform: uppercase; letter-spacing: 0.05em; }
  .kpi-val { font-size: 24px; font-weight: 700; margin-top: 6px; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { text-align: left; padding: 10px 8px; border-bottom: 1px solid var(--border); }
  th { color: var(--muted); font-weight: 600; }
  tr.trace-row { cursor: pointer; }
  tr.trace-row:hover { background: #1a2333; }
  .pill { padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; }
  .ok { background: rgba(63,185,80,.15); color: var(--ok); }
  .err { background: rgba(248,81,73,.15); color: var(--err); }
  .warn { background: rgba(210,153,34,.15); color: var(--warn); }
  .waterfall-bar { height: 14px; background: var(--accent); border-radius: 3px; min-width: 4px; }
  .waterfall-row { display: grid; grid-template-columns: 220px 1fr 90px; gap: 12px; align-items: center; margin: 6px 0; font-size: 12px; }
  .track { background: #0f1520; border-radius: 4px; padding: 2px; position: relative; height: 18px; }
  .cols { display: grid; grid-template-columns: 1.4fr 1fr; gap: 16px; }
  @media (max-width: 960px) { .cols { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<header>
  <h1>TraceEval &middot; GenAI Observability &amp; Evals</h1>
  <span class="badge" id="drift-badge">Drift: checking...</span>
</header>
<div class="grid" id="kpis"></div>
<div class="cols">
  <div class="card">
    <h3 style="margin-top:0">Recent Traces</h3>
    <table><thead><tr><th>Trace</th><th>Root Span</th><th>Spans</th><th>Latency</th><th>Cost</th><th>Status</th></tr></thead><tbody id="traces-body"></tbody></table>
  </div>
  <div class="card">
    <h3 style="margin-top:0">Span Waterfall</h3>
    <div id="waterfall" style="color:var(--muted);font-size:13px">Select a trace row to inspect its span tree.</div>
  </div>
</div>
<div class="card" style="margin-top:16px">
  <h3 style="margin-top:0">Evaluation Runs</h3>
  <table><thead><tr><th>Run ID</th><th>Suite</th><th>Label</th><th>Pass Rate</th><th>Mean Score</th><th>p95 Latency</th><th>Cost</th></tr></thead><tbody id="evals-body"></tbody></table>
</div>
<script>
async function load() {
  const ov = await (await fetch('/api/overview')).json();
  const kpis = [
    ['Total Traces', ov.total_traces],
    ['p95 Latency', ov.p95_latency_ms.toFixed(1) + ' ms'],
    ['Total Cost', '$' + ov.total_cost_usd.toFixed(4)],
    ['Error Rate', (ov.error_rate * 100).toFixed(1) + '%'],
    ['Total Tokens', ov.total_tokens.toLocaleString()],
    ['Latest Eval Pass', ov.latest_eval_pass_rate !== null ? (ov.latest_eval_pass_rate * 100).toFixed(1) + '%' : '—'],
  ];
  document.getElementById('kpis').innerHTML = kpis.map(([l,v]) => `<div class="card"><div class="kpi-label">${l}</div><div class="kpi-val">${v}</div></div>`).join('');

  const drift = await (await fetch('/api/drift')).json();
  document.getElementById('drift-badge').textContent = 'Drift: ' + (drift.overall_status || 'stable').toUpperCase();

  const traces = await (await fetch('/api/traces?limit=25')).json();
  document.getElementById('traces-body').innerHTML = traces.map(t =>
    `<tr class="trace-row" onclick="loadTrace('${t.trace_id}')">
      <td><code>${t.trace_id.slice(0,10)}</code></td><td>${t.root_name}</td><td>${t.span_count}</td>
      <td>${t.duration_ms.toFixed(1)} ms</td><td>$${t.total_cost_usd.toFixed(5)}</td>
      <td><span class="pill ${t.has_error ? 'err' : 'ok'}">${t.has_error ? 'ERROR' : 'OK'}</span></td>
    </tr>`
  ).join('') || '<tr><td colspan="6" style="color:var(--muted)">No traces yet.</td></tr>';
  if (traces.length) loadTrace(traces[0].trace_id);

  const evals = await (await fetch('/api/evals')).json();
  document.getElementById('evals-body').innerHTML = evals.map(e =>
    `<tr><td><code>${e.run_id}</code></td><td>${e.suite_name}</td><td>${e.label}</td>
     <td>${(e.pass_rate*100).toFixed(1)}%</td><td>${e.mean_score.toFixed(3)}</td>
     <td>${e.p95_latency_ms.toFixed(1)} ms</td><td>$${e.total_cost_usd.toFixed(5)}</td></tr>`
  ).join('') || '<tr><td colspan="7" style="color:var(--muted)">No eval runs yet.</td></tr>';
}
async function loadTrace(id) {
  const data = await (await fetch('/api/traces/' + id)).json();
  const spans = data.spans;
  const minT = Math.min(...spans.map(s => s.start_time_ns));
  const maxT = Math.max(...spans.map(s => s.end_time_ns));
  const total = Math.max(1, maxT - minT);
  document.getElementById('waterfall').innerHTML = spans.map(s => {
    const left = ((s.start_time_ns - minT) / total) * 100;
    const width = Math.max(2, ((s.end_time_ns - s.start_time_ns) / total) * 100);
    const color = s.status === 'error' ? 'var(--err)' : (s.kind === 'llm' ? '#a371f7' : (s.kind === 'guardrail' ? 'var(--warn)' : 'var(--accent)'));
    return `<div class="waterfall-row">
      <div><strong>${s.name}</strong><br><span style="color:var(--muted)">${s.kind}${s.model ? ' · ' + s.model : ''}</span></div>
      <div class="track"><div class="waterfall-bar" style="margin-left:${left}%;width:${width}%;background:${color}"></div></div>
      <div style="text-align:right">${s.duration_ms.toFixed(1)} ms</div>
    </div>`;
  }).join('');
}
load();
</script>
</body>
</html>
"""

app = create_app()
