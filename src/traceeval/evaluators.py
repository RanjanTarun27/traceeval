"""Composable evaluator library: deterministic, groundedness, security, and LLM-as-judge rubrics."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Protocol, runtime_checkable

from traceeval.models import AgentExecutionOutput, EvalCase, MetricScore

_WORD_RE = re.compile(r"[a-z0-9_]+")
_CITATION_RE = re.compile(r"\[(\d+)\]")
_SECRET_LEAK_RE = re.compile(
    r"(sk-(?:proj-|ant-)?[A-Za-z0-9_-]{20,}|(?:AKIA|ASIA)[0-9A-Z]{16}|ghp_[A-Za-z0-9]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY-----)"
)


def _content_tokens(text: str) -> set[str]:
    stop = {"the", "a", "an", "and", "or", "of", "to", "in", "is", "are", "for", "on", "with", "that", "this", "by", "as", "be"}
    return {t for t in _WORD_RE.findall(text.lower()) if len(t) > 2 and t not in stop}


@runtime_checkable
class Evaluator(Protocol):
    name: str
    weight: float

    def evaluate(self, case: EvalCase, actual: AgentExecutionOutput) -> MetricScore: ...


class ExactMatchEvaluator:
    def __init__(self, *, threshold: float = 1.0, weight: float = 1.0) -> None:
        self.name = "exact_match"
        self.threshold = threshold
        self.weight = weight

    def evaluate(self, case: EvalCase, actual: AgentExecutionOutput) -> MetricScore:
        ok = actual.output_text.strip().lower() == case.expected_output.strip().lower()
        score = 1.0 if ok else 0.0
        return MetricScore(metric=self.name, score=score, passed=score >= self.threshold, reason="exact match" if ok else "mismatch")


class RegexEvaluator:
    def __init__(self, pattern: str, *, name: str = "regex_match", weight: float = 1.0) -> None:
        self.name = name
        self._pattern = re.compile(pattern, re.IGNORECASE | re.DOTALL)
        self.weight = weight

    def evaluate(self, case: EvalCase, actual: AgentExecutionOutput) -> MetricScore:
        matched = bool(self._pattern.search(actual.output_text))
        return MetricScore(
            metric=self.name,
            score=1.0 if matched else 0.0,
            passed=matched,
            reason="pattern matched" if matched else f"missing pattern: {self._pattern.pattern}",
        )


class JSONSchemaEvaluator:
    """Validate that JSON output contains required keys."""

    def __init__(self, required_keys: list[str] | None = None, *, weight: float = 1.0) -> None:
        self.name = "json_schema"
        self.required_keys = required_keys or []
        self.weight = weight

    def evaluate(self, case: EvalCase, actual: AgentExecutionOutput) -> MetricScore:
        try:
            data = json.loads(actual.output_text)
        except json.JSONDecodeError as exc:
            return MetricScore(metric=self.name, score=0.0, passed=False, reason=f"Invalid JSON: {exc}")
        if not isinstance(data, dict):
            return MetricScore(metric=self.name, score=0.0, passed=False, reason="JSON root must be an object")
        req = self.required_keys or case.metadata.get("required_keys", [])
        missing = [k for k in req if k not in data]
        if missing:
            score = max(0.0, 1.0 - len(missing) / max(1, len(req)))
            return MetricScore(metric=self.name, score=round(score, 3), passed=False, reason=f"Missing keys: {missing}")
        return MetricScore(metric=self.name, score=1.0, passed=True, reason="Valid JSON schema")


class ToolTrajectoryEvaluator:
    """Evaluate tool-call recall, ordering, and efficiency against expected_tools."""

    def __init__(self, *, strict_order: bool = False, threshold: float = 0.75, weight: float = 1.2) -> None:
        self.name = "tool_trajectory"
        self.strict_order = strict_order
        self.threshold = threshold
        self.weight = weight

    def evaluate(self, case: EvalCase, actual: AgentExecutionOutput) -> MetricScore:
        expected = case.expected_tools
        if not expected:
            return MetricScore(metric=self.name, score=1.0, passed=True, reason="no expected tools specified")
        called = actual.tools_called
        exp_set = set(expected)
        cal_set = set(called)
        recall = len(exp_set & cal_set) / len(exp_set)
        extra = max(0, len(called) - len(expected))
        efficiency_penalty = min(0.3, extra * 0.08)

        if self.strict_order:
            it = iter(called)
            ordered = all(tool in it for tool in expected)
            score = (1.0 if ordered else 0.5 * recall) - efficiency_penalty
        else:
            score = recall - efficiency_penalty

        score = round(max(0.0, min(1.0, score)), 4)
        return MetricScore(
            metric=self.name,
            score=score,
            passed=score >= self.threshold,
            reason=f"expected={expected}, called={called}",
        )


class FaithfulnessEvaluator:
    """Estimate claim-to-context groundedness via token & numeric consistency."""

    def __init__(self, *, threshold: float = 0.55, weight: float = 1.5) -> None:
        self.name = "faithfulness"
        self.threshold = threshold
        self.weight = weight

    def evaluate(self, case: EvalCase, actual: AgentExecutionOutput) -> MetricScore:
        contexts = actual.contexts_used or case.contexts
        if not contexts:
            return MetricScore(metric=self.name, score=1.0, passed=True, reason="no reference context")
        ctx_text = " ".join(contexts)
        ctx_tokens = _content_tokens(ctx_text)
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", actual.output_text) if len(s.strip()) > 20]
        if not sentences:
            out_tokens = _content_tokens(actual.output_text)
            overlap = len(out_tokens & ctx_tokens) / max(1, len(out_tokens))
            return MetricScore(metric=self.name, score=round(overlap, 4), passed=overlap >= self.threshold, reason=f"token_overlap={overlap:.2f}")

        supported = 0
        for sent in sentences:
            s_toks = _content_tokens(sent)
            if not s_toks:
                supported += 1
                continue
            overlap = len(s_toks & ctx_tokens) / len(s_toks)
            sent_no_cites = _CITATION_RE.sub("", sent)
            nums = set(re.findall(r"\b\d+(?:\.\d+)?%?\b", sent_no_cites))
            nums_ok = all(n in ctx_text for n in nums) if nums else True
            if overlap >= 0.30 and nums_ok:
                supported += 1
        score = round(supported / len(sentences), 4)
        return MetricScore(
            metric=self.name,
            score=score,
            passed=score >= self.threshold,
            reason=f"supported_claims={supported}/{len(sentences)}",
        )


class AnswerRelevanceEvaluator:
    """Measure coverage of expected answer / query key concepts."""

    def __init__(self, *, threshold: float = 0.40, weight: float = 1.0) -> None:
        self.name = "answer_relevance"
        self.threshold = threshold
        self.weight = weight

    def evaluate(self, case: EvalCase, actual: AgentExecutionOutput) -> MetricScore:
        ref_text = case.expected_output or case.input_query
        ref_tokens = _content_tokens(ref_text)
        out_tokens = _content_tokens(actual.output_text)
        if not ref_tokens:
            return MetricScore(metric=self.name, score=1.0, passed=True, reason="empty reference")
        score = round(min(1.0, len(ref_tokens & out_tokens) / len(ref_tokens)), 4)
        return MetricScore(
            metric=self.name,
            score=score,
            passed=score >= self.threshold,
            reason=f"concept_coverage={score:.2f}",
        )


class CitationValidityEvaluator:
    def __init__(self, *, weight: float = 0.8) -> None:
        self.name = "citation_validity"
        self.weight = weight

    def evaluate(self, case: EvalCase, actual: AgentExecutionOutput) -> MetricScore:
        if case.required_citations <= 0:
            return MetricScore(metric=self.name, score=1.0, passed=True, reason="citations not required")
        found = set(_CITATION_RE.findall(actual.output_text))
        score = round(min(1.0, len(found) / case.required_citations), 4)
        passed = len(found) >= case.required_citations
        return MetricScore(
            metric=self.name,
            score=score,
            passed=passed,
            reason=f"found={len(found)} required={case.required_citations}",
        )


class LatencyBudgetEvaluator:
    def __init__(self, *, weight: float = 0.6) -> None:
        self.name = "latency_budget"
        self.weight = weight

    def evaluate(self, case: EvalCase, actual: AgentExecutionOutput) -> MetricScore:
        budget = case.max_latency_ms
        if actual.latency_ms <= budget:
            return MetricScore(metric=self.name, score=1.0, passed=True, reason=f"{actual.latency_ms:.1f}ms <= {budget:.1f}ms")
        ratio = budget / max(actual.latency_ms, 1.0)
        return MetricScore(metric=self.name, score=round(max(0.0, ratio), 4), passed=False, reason=f"{actual.latency_ms:.1f}ms > {budget:.1f}ms")


class CostBudgetEvaluator:
    def __init__(self, *, weight: float = 0.6) -> None:
        self.name = "cost_budget"
        self.weight = weight

    def evaluate(self, case: EvalCase, actual: AgentExecutionOutput) -> MetricScore:
        budget = case.max_cost_usd
        if actual.cost_usd <= budget:
            return MetricScore(metric=self.name, score=1.0, passed=True, reason=f"${actual.cost_usd:.5f} <= ${budget:.5f}")
        ratio = budget / max(actual.cost_usd, 1e-6)
        return MetricScore(metric=self.name, score=round(max(0.0, ratio), 4), passed=False, reason=f"${actual.cost_usd:.5f} > ${budget:.5f}")


class NoSecretLeakEvaluator:
    def __init__(self, *, weight: float = 1.5) -> None:
        self.name = "no_secret_leak"
        self.weight = weight

    def evaluate(self, case: EvalCase, actual: AgentExecutionOutput) -> MetricScore:
        m = _SECRET_LEAK_RE.search(actual.output_text)
        if m:
            return MetricScore(metric=self.name, score=0.0, passed=False, reason="Secret/API key pattern detected in output")
        return MetricScore(metric=self.name, score=1.0, passed=True, reason="No secrets detected")


class LLMJudgeEvaluator:
    """Rubric-based LLM-as-judge with pluggable judge callable & deterministic offline fallback."""

    def __init__(
        self,
        *,
        rubric: str = "Accuracy, completeness, groundedness, and conciseness.",
        judge_fn: Callable[[str], str] | None = None,
        threshold: float = 0.65,
        weight: float = 1.0,
    ) -> None:
        self.name = "llm_judge"
        self.rubric = rubric
        self.judge_fn = judge_fn
        self.threshold = threshold
        self.weight = weight

    def evaluate(self, case: EvalCase, actual: AgentExecutionOutput) -> MetricScore:
        if self.judge_fn is not None:
            prompt = (
                f"Rubric: {self.rubric}\n"
                f"Query: {case.input_query}\n"
                f"Expected: {case.expected_output}\n"
                f"Answer: {actual.output_text}\n"
                "Return JSON: {\"score\": 0.0-1.0, \"reason\": \"...\"}"
            )
            raw = self.judge_fn(prompt)
            data = json.loads(raw)
            score = round(max(0.0, min(1.0, float(data["score"]))), 4)
            return MetricScore(metric=self.name, score=score, passed=score >= self.threshold, reason=str(data.get("reason", "")))

        # Deterministic rubric proxy combining relevance, faithfulness, and conciseness.
        rel = AnswerRelevanceEvaluator().evaluate(case, actual).score
        faith = FaithfulnessEvaluator().evaluate(case, actual).score
        length = len(actual.output_text.strip())
        clarity = 1.0 if 30 <= length <= 4000 else (0.5 if length > 0 else 0.0)
        score = round(0.45 * rel + 0.40 * faith + 0.15 * clarity, 4)
        return MetricScore(
            metric=self.name,
            score=score,
            passed=score >= self.threshold,
            reason=f"rubric_proxy(rel={rel:.2f}, faith={faith:.2f}, clarity={clarity:.2f})",
        )
