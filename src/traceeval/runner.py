"""Golden-dataset eval runner with bootstrap 95% confidence intervals and CI/CD regression gates."""

from __future__ import annotations

import json
import random
import time
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

import yaml

from traceeval.evaluators import (
    AnswerRelevanceEvaluator,
    CitationValidityEvaluator,
    CostBudgetEvaluator,
    Evaluator,
    FaithfulnessEvaluator,
    LatencyBudgetEvaluator,
    LLMJudgeEvaluator,
    NoSecretLeakEvaluator,
    ToolTrajectoryEvaluator,
)
from traceeval.models import (
    AgentExecutionOutput,
    EvalCase,
    EvalCaseResult,
    EvalSuiteReport,
    RegressionReport,
    SpanKind,
)
from traceeval.store import TraceStore, percentile
from traceeval.tracer import Tracer


def load_dataset(path: str | Path) -> tuple[str, list[EvalCase]]:
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    data = yaml.safe_load(text) if p.suffix.lower() in (".yaml", ".yml") else json.loads(text)
    if isinstance(data, list):
        return p.stem, [EvalCase(**item) for item in data]
    suite_name = str(data.get("suite_name", p.stem))
    cases = [EvalCase(**item) for item in data.get("cases", [])]
    return suite_name, cases


def bootstrap_ci95(values: list[float], *, iterations: int = 400, seed: int = 42) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    if len(values) == 1:
        v = round(values[0], 4)
        return v, v
    rng = random.Random(seed)
    n = len(values)
    means: list[float] = []
    for _ in range(iterations):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    low = means[int(0.025 * (len(means) - 1))]
    high = means[int(0.975 * (len(means) - 1))]
    return round(low, 4), round(high, 4)


def default_evaluators() -> list[Evaluator]:
    return [
        ToolTrajectoryEvaluator(),
        FaithfulnessEvaluator(),
        AnswerRelevanceEvaluator(),
        CitationValidityEvaluator(),
        LatencyBudgetEvaluator(),
        CostBudgetEvaluator(),
        NoSecretLeakEvaluator(),
        LLMJudgeEvaluator(),
    ]


class EvalRunner:
    """Executes golden datasets against an agent callable and persists traced eval reports."""

    def __init__(
        self,
        *,
        evaluators: list[Evaluator] | None = None,
        store: TraceStore | None = None,
        tracer: Tracer | None = None,
    ) -> None:
        self.evaluators = evaluators if evaluators is not None else default_evaluators()
        self.store = store
        self.tracer = tracer or Tracer(
            service_name="traceeval-runner",
            sink=(store.record_span if store else None),
        )

    def run(
        self,
        cases: list[EvalCase],
        agent_fn: Callable[[EvalCase], AgentExecutionOutput],
        *,
        suite_name: str = "default-suite",
        label: str = "candidate",
    ) -> EvalSuiteReport:
        results: list[EvalCaseResult] = []
        metric_buckets: dict[str, list[float]] = defaultdict(list)

        for case in cases:
            with self.tracer.span(f"eval:{case.case_id}", kind=SpanKind.EVAL, attributes={"eval.suite": suite_name, "eval.label": label}) as sp:
                start = time.perf_counter()
                actual = agent_fn(case)
                wall_ms = (time.perf_counter() - start) * 1000.0
                if actual.latency_ms <= 0:
                    actual.latency_ms = round(wall_ms, 3)

                scores = [ev.evaluate(case, actual) for ev in self.evaluators]
                weights = [ev.weight for ev in self.evaluators]
                total_w = sum(weights) or 1.0
                composite = round(sum(s.score * w for s, w in zip(scores, weights, strict=True)) / total_w, 4)
                passed = all(s.passed for s in scores)
                for s in scores:
                    metric_buckets[s.metric].append(s.score)
                sp.set_attribute("eval.passed", passed)
                sp.set_attribute("eval.composite_score", composite)

            results.append(
                EvalCaseResult(
                    case_id=case.case_id,
                    passed=passed,
                    composite_score=composite,
                    latency_ms=round(actual.latency_ms, 3),
                    cost_usd=round(actual.cost_usd, 6),
                    trace_id=actual.trace_id or sp.trace_id,
                    scores=scores,
                    output_preview=actual.output_text[:200],
                    tags=case.tags,
                )
            )

        n = len(results)
        passed_cases = sum(1 for r in results if r.passed)
        comp_scores = [r.composite_score for r in results]
        latencies = [r.latency_ms for r in results]
        costs = [r.cost_usd for r in results]
        ci_low, ci_high = bootstrap_ci95(comp_scores)

        report = EvalSuiteReport(
            suite_name=suite_name,
            label=label,
            total_cases=n,
            passed_cases=passed_cases,
            pass_rate=round(passed_cases / n, 4) if n else 0.0,
            mean_score=round(sum(comp_scores) / n, 4) if n else 0.0,
            ci95_low=ci_low,
            ci95_high=ci_high,
            p50_latency_ms=percentile(latencies, 50),
            p95_latency_ms=percentile(latencies, 95),
            total_cost_usd=round(sum(costs), 6),
            avg_cost_usd=round(sum(costs) / n, 6) if n else 0.0,
            metric_averages={k: round(sum(v) / len(v), 4) for k, v in sorted(metric_buckets.items())},
            results=results,
        )
        if self.store:
            self.store.save_eval_run(report)
        return report


def compare_eval_reports(
    baseline: EvalSuiteReport,
    candidate: EvalSuiteReport,
    *,
    max_score_drop: float = 0.03,
    max_pass_rate_drop: float = 0.05,
    max_p95_latency_increase_ms: float = 500.0,
    max_cost_increase_usd: float = 0.05,
) -> RegressionReport:
    """Compare candidate against baseline and enforce CI/CD release gates."""
    pass_delta = round(candidate.pass_rate - baseline.pass_rate, 4)
    score_delta = round(candidate.mean_score - baseline.mean_score, 4)
    lat_delta = round(candidate.p95_latency_ms - baseline.p95_latency_ms, 3)
    cost_delta = round(candidate.avg_cost_usd - baseline.avg_cost_usd, 6)

    all_metrics = sorted(set(baseline.metric_averages) | set(candidate.metric_averages))
    metric_deltas = {
        m: round(candidate.metric_averages.get(m, 0.0) - baseline.metric_averages.get(m, 0.0), 4)
        for m in all_metrics
    }

    base_map = {r.case_id: r for r in baseline.results}
    regressed: list[str] = []
    improved: list[str] = []
    for r in candidate.results:
        prev = base_map.get(r.case_id)
        if not prev:
            continue
        if (prev.passed and not r.passed) or (r.composite_score - prev.composite_score < -0.05):
            regressed.append(r.case_id)
        elif (not prev.passed and r.passed) or (r.composite_score - prev.composite_score > 0.05):
            improved.append(r.case_id)

    failures: list[str] = []
    if score_delta < -max_score_drop:
        failures.append(f"Mean score regressed by {score_delta:.4f} (limit: -{max_score_drop:.4f})")
    if pass_delta < -max_pass_rate_drop:
        failures.append(f"Pass rate regressed by {pass_delta:.4f} (limit: -{max_pass_rate_drop:.4f})")
    if lat_delta > max_p95_latency_increase_ms:
        failures.append(f"p95 latency rose by {lat_delta:.1f}ms (limit: +{max_p95_latency_increase_ms:.1f}ms)")
    if cost_delta > max_cost_increase_usd:
        failures.append(f"Avg cost rose by ${cost_delta:.5f} (limit: +${max_cost_increase_usd:.5f})")

    return RegressionReport(
        baseline_run_id=baseline.run_id,
        candidate_run_id=candidate.run_id,
        passed_gate=len(failures) == 0,
        pass_rate_delta=pass_delta,
        mean_score_delta=score_delta,
        p95_latency_delta_ms=lat_delta,
        avg_cost_delta_usd=cost_delta,
        metric_deltas=metric_deltas,
        regressed_cases=regressed,
        improved_cases=improved,
        gate_failures=failures,
    )
