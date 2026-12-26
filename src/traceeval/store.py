"""WAL-backed SQLite observability & evaluation store with percentile rollups."""

from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path
from typing import Any

from traceeval.models import EvalSuiteReport, Span, SpanKind, SpanStatus, TraceSummary


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (len(ordered) - 1) * (pct / 100.0)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return round(ordered[low], 3)
    weight = rank - low
    return round(ordered[low] * (1.0 - weight) + ordered[high] * weight, 3)


class TraceStore:
    """Persistent trace, span, cost, and evaluation history store."""

    def __init__(self, db_path: str | Path = "traceeval.db") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS spans (
                    span_id TEXT PRIMARY KEY,
                    trace_id TEXT NOT NULL,
                    parent_span_id TEXT,
                    name TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    service_name TEXT NOT NULL,
                    start_time_ns INTEGER NOT NULL,
                    end_time_ns INTEGER NOT NULL,
                    duration_ms REAL NOT NULL,
                    status TEXT NOT NULL,
                    error_message TEXT,
                    model TEXT,
                    input_tokens INTEGER NOT NULL,
                    output_tokens INTEGER NOT NULL,
                    cached_tokens INTEGER NOT NULL,
                    cost_usd REAL NOT NULL,
                    attributes_json TEXT NOT NULL,
                    events_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute("CREATE INDEX IF NOT EXISTS idx_spans_trace ON spans(trace_id, start_time_ns);")
            self._conn.execute("CREATE INDEX IF NOT EXISTS idx_spans_created ON spans(created_at);")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS eval_runs (
                    run_id TEXT PRIMARY KEY,
                    suite_name TEXT NOT NULL,
                    label TEXT NOT NULL,
                    pass_rate REAL NOT NULL,
                    mean_score REAL NOT NULL,
                    p95_latency_ms REAL NOT NULL,
                    total_cost_usd REAL NOT NULL,
                    report_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )

    def record_span(self, span: Span) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO spans (
                    span_id, trace_id, parent_span_id, name, kind, service_name,
                    start_time_ns, end_time_ns, duration_ms, status, error_message,
                    model, input_tokens, output_tokens, cached_tokens, cost_usd,
                    attributes_json, events_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    span.span_id,
                    span.trace_id,
                    span.parent_span_id,
                    span.name,
                    span.kind.value,
                    span.service_name,
                    span.start_time_ns,
                    span.end_time_ns,
                    span.duration_ms,
                    span.status.value,
                    span.error_message,
                    span.model,
                    span.input_tokens,
                    span.output_tokens,
                    span.cached_tokens,
                    span.cost_usd,
                    json.dumps(span.attributes),
                    json.dumps(span.events),
                    span.created_at,
                ),
            )

    def _row_to_span(self, row: sqlite3.Row) -> Span:
        return Span(
            trace_id=row["trace_id"],
            span_id=row["span_id"],
            parent_span_id=row["parent_span_id"],
            name=row["name"],
            kind=SpanKind(row["kind"]),
            service_name=row["service_name"],
            start_time_ns=row["start_time_ns"],
            end_time_ns=row["end_time_ns"],
            duration_ms=row["duration_ms"],
            status=SpanStatus(row["status"]),
            error_message=row["error_message"],
            model=row["model"],
            input_tokens=row["input_tokens"],
            output_tokens=row["output_tokens"],
            cached_tokens=row["cached_tokens"],
            cost_usd=row["cost_usd"],
            attributes=json.loads(row["attributes_json"]),
            events=json.loads(row["events_json"]),
            created_at=row["created_at"],
        )

    def get_trace(self, trace_id: str) -> list[Span]:
        rows = self._conn.execute(
            "SELECT * FROM spans WHERE trace_id = ? ORDER BY start_time_ns ASC",
            (trace_id,),
        ).fetchall()
        return [self._row_to_span(r) for r in rows]

    def list_traces(self, limit: int = 50, *, error_only: bool = False) -> list[TraceSummary]:
        rows = self._conn.execute(
            """
            SELECT
                trace_id,
                MIN(start_time_ns) AS min_start,
                MAX(end_time_ns) AS max_end,
                COUNT(*) AS span_count,
                SUM(input_tokens) AS in_tok,
                SUM(output_tokens) AS out_tok,
                SUM(cost_usd) AS cost,
                MAX(CASE WHEN status = 'error' THEN 1 ELSE 0 END) AS has_error,
                MIN(created_at) AS started_at
            FROM spans
            GROUP BY trace_id
            ORDER BY min_start DESC
            LIMIT ?
            """,
            (limit * 2 if error_only else limit,),
        ).fetchall()
        summaries: list[TraceSummary] = []
        for r in rows:
            has_err = bool(r["has_error"])
            if error_only and not has_err:
                continue
            root = self._conn.execute(
                "SELECT name, service_name FROM spans WHERE trace_id = ? ORDER BY (parent_span_id IS NOT NULL), start_time_ns ASC LIMIT 1",
                (r["trace_id"],),
            ).fetchone()
            dur_ms = max(0.0, (r["max_end"] - r["min_start"]) / 1_000_000.0)
            summaries.append(
                TraceSummary(
                    trace_id=r["trace_id"],
                    root_name=root["name"] if root else "unknown",
                    service_name=root["service_name"] if root else "unknown",
                    span_count=int(r["span_count"]),
                    duration_ms=round(dur_ms, 3),
                    total_input_tokens=int(r["in_tok"] or 0),
                    total_output_tokens=int(r["out_tok"] or 0),
                    total_cost_usd=round(float(r["cost"] or 0.0), 6),
                    has_error=has_err,
                    started_at=r["started_at"],
                )
            )
            if len(summaries) >= limit:
                break
        return summaries

    def get_metrics_overview(self) -> dict[str, Any]:
        traces = self.list_traces(limit=1000)
        durations = [t.duration_ms for t in traces]
        costs = [t.total_cost_usd for t in traces]
        errors = sum(1 for t in traces if t.has_error)
        by_model_rows = self._conn.execute(
            """
            SELECT COALESCE(model, 'non-llm') AS model,
                   COUNT(*) AS calls,
                   SUM(input_tokens + output_tokens) AS tokens,
                   SUM(cost_usd) AS cost,
                   AVG(duration_ms) AS avg_latency_ms
            FROM spans
            GROUP BY COALESCE(model, 'non-llm')
            ORDER BY cost DESC, calls DESC
            """
        ).fetchall()
        eval_runs = self.list_eval_runs(limit=10)
        return {
            "total_traces": len(traces),
            "error_rate": round(errors / len(traces), 4) if traces else 0.0,
            "p50_latency_ms": percentile(durations, 50),
            "p95_latency_ms": percentile(durations, 95),
            "p99_latency_ms": percentile(durations, 99),
            "total_cost_usd": round(sum(costs), 6),
            "avg_cost_usd": round(sum(costs) / len(costs), 6) if costs else 0.0,
            "total_tokens": sum(t.total_input_tokens + t.total_output_tokens for t in traces),
            "by_model": [
                {
                    "model": r["model"],
                    "calls": int(r["calls"]),
                    "tokens": int(r["tokens"] or 0),
                    "cost_usd": round(float(r["cost"] or 0.0), 6),
                    "avg_latency_ms": round(float(r["avg_latency_ms"] or 0.0), 2),
                }
                for r in by_model_rows
            ],
            "latest_eval_pass_rate": eval_runs[0]["pass_rate"] if eval_runs else None,
        }

    def save_eval_run(self, report: EvalSuiteReport) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO eval_runs
                    (run_id, suite_name, label, pass_rate, mean_score, p95_latency_ms, total_cost_usd, report_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    report.run_id,
                    report.suite_name,
                    report.label,
                    report.pass_rate,
                    report.mean_score,
                    report.p95_latency_ms,
                    report.total_cost_usd,
                    report.model_dump_json(),
                    report.created_at,
                ),
            )

    def get_eval_run(self, run_id: str) -> EvalSuiteReport:
        row = self._conn.execute("SELECT report_json FROM eval_runs WHERE run_id = ?", (run_id,)).fetchone()
        if row is None:
            raise KeyError(f"Eval run '{run_id}' not found.")
        return EvalSuiteReport.model_validate_json(row["report_json"])

    def list_eval_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            """
            SELECT run_id, suite_name, label, pass_rate, mean_score, p95_latency_ms, total_cost_usd, created_at
            FROM eval_runs
            ORDER BY created_at DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]

    def close(self) -> None:
        self._conn.close()
