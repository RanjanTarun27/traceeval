"""TraceEval: OpenTelemetry GenAI Observability & Automated Evaluation Platform."""

from traceeval.drift import DriftDetector
from traceeval.evaluators import (
    AnswerRelevanceEvaluator,
    CitationValidityEvaluator,
    CostBudgetEvaluator,
    Evaluator,
    ExactMatchEvaluator,
    FaithfulnessEvaluator,
    JSONSchemaEvaluator,
    LatencyBudgetEvaluator,
    LLMJudgeEvaluator,
    NoSecretLeakEvaluator,
    RegexEvaluator,
    ToolTrajectoryEvaluator,
)
from traceeval.models import (
    DriftReport,
    EvalCase,
    EvalCaseResult,
    EvalSuiteReport,
    RegressionReport,
    Span,
    SpanKind,
    SpanStatus,
    TraceSummary,
)
from traceeval.pricing import calculate_cost_usd
from traceeval.runner import EvalRunner, compare_eval_reports
from traceeval.store import TraceStore
from traceeval.tracer import Tracer, export_otlp_json

__all__ = [
    "AnswerRelevanceEvaluator",
    "CitationValidityEvaluator",
    "CostBudgetEvaluator",
    "DriftDetector",
    "DriftReport",
    "EvalCase",
    "EvalCaseResult",
    "EvalRunner",
    "EvalSuiteReport",
    "Evaluator",
    "ExactMatchEvaluator",
    "FaithfulnessEvaluator",
    "JSONSchemaEvaluator",
    "LLMJudgeEvaluator",
    "LatencyBudgetEvaluator",
    "NoSecretLeakEvaluator",
    "RegexEvaluator",
    "RegressionReport",
    "Span",
    "SpanKind",
    "SpanStatus",
    "ToolTrajectoryEvaluator",
    "TraceStore",
    "TraceSummary",
    "Tracer",
    "calculate_cost_usd",
    "compare_eval_reports",
    "export_otlp_json",
]
__version__ = "1.0.0"
