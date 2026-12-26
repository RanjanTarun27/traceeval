"""Production monitoring, Population Stability Index (PSI) drift detection, and SLO alerts."""

from __future__ import annotations

import math

from traceeval.models import DriftMetricResult, DriftReport


def compute_psi(baseline: list[float], current: list[float], *, bins: int = 5) -> float:
    """Calculate Population Stability Index (PSI) between baseline and current distributions."""
    if len(baseline) < 2 or len(current) < 2:
        return 0.0
    lo = min(min(baseline), min(current))
    hi = max(max(baseline), max(current))
    if math.isclose(lo, hi):
        return 0.0

    width = (hi - lo) / bins
    edges = [lo + width * i for i in range(bins + 1)]
    edges[-1] = hi + 1e-9

    def _hist(values: list[float]) -> list[float]:
        counts = [0] * bins
        for v in values:
            idx = min(bins - 1, max(0, int((v - lo) / width)))
            counts[idx] += 1
        eps = 1e-4
        return [max(eps, c / len(values)) for c in counts]

    p = _hist(baseline)
    q = _hist(current)
    psi = sum((qi - pi) * math.log(qi / pi) for pi, qi in zip(p, q, strict=True))
    return round(max(0.0, psi), 4)


def _classify_psi(psi: float) -> str:
    if psi >= 0.25:
        return "drift"
    if psi >= 0.10:
        return "warning"
    return "stable"


class DriftDetector:
    """Detects distribution shift across latency, tokens, cost, and error-rate SLOs."""

    def __init__(
        self,
        *,
        max_error_rate_slo: float = 0.02,
        max_p95_latency_slo_ms: float = 2500.0,
    ) -> None:
        self.max_error_rate_slo = max_error_rate_slo
        self.max_p95_latency_slo_ms = max_p95_latency_slo_ms

    def analyze(
        self,
        *,
        baseline_latencies: list[float],
        current_latencies: list[float],
        baseline_tokens: list[float] | None = None,
        current_tokens: list[float] | None = None,
        baseline_costs: list[float] | None = None,
        current_costs: list[float] | None = None,
        current_error_rate: float = 0.0,
    ) -> DriftReport:
        series = [("latency_ms", baseline_latencies, current_latencies)]
        if baseline_tokens and current_tokens:
            series.append(("total_tokens", baseline_tokens, current_tokens))
        if baseline_costs and current_costs:
            series.append(("cost_usd", baseline_costs, current_costs))

        results: list[DriftMetricResult] = []
        worst = "stable"
        for name, base, curr in series:
            psi = compute_psi(base, curr)
            status = _classify_psi(psi)
            if status == "drift" or (status == "warning" and worst == "stable"):
                worst = status
            b_mean = sum(base) / max(1, len(base))
            c_mean = sum(curr) / max(1, len(curr))
            shift_pct = ((c_mean - b_mean) / b_mean * 100.0) if b_mean > 0 else 0.0
            results.append(
                DriftMetricResult(
                    metric=name,
                    psi=psi,
                    status=status,
                    baseline_mean=round(b_mean, 4),
                    current_mean=round(c_mean, 4),
                    shift_pct=round(shift_pct, 2),
                )
            )

        slo_alerts: list[str] = []
        if current_error_rate > self.max_error_rate_slo:
            slo_alerts.append(
                f"SLO breach: error rate {current_error_rate:.2%} > {self.max_error_rate_slo:.2%}"
            )
        if current_latencies:
            ordered = sorted(current_latencies)
            p95 = ordered[int(0.95 * (len(ordered) - 1))]
            if p95 > self.max_p95_latency_slo_ms:
                slo_alerts.append(
                    f"SLO breach: p95 latency {p95:.1f}ms > {self.max_p95_latency_slo_ms:.1f}ms"
                )
        if slo_alerts and worst == "stable":
            worst = "warning"

        return DriftReport(
            overall_status=worst,
            baseline_count=len(baseline_latencies),
            current_count=len(current_latencies),
            metrics=results,
            slo_alerts=slo_alerts,
        )
