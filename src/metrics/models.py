"""Pure data models for benchmark metrics. No I/O logic."""

import numpy as np
from pydantic import BaseModel, Field


class RequestMetrics(BaseModel):
    """Metrics for a single request."""
    ttft: float = 0.0
    tpot: float = 0.0
    latency: float = 0.0
    output_tokens: int = 0
    input_tokens: int = 0
    reasoning_tokens: int = 0
    visible_tokens: int = 0
    thinking_tpot: float = 0.0
    visible_tpot: float = 0.0
    success: bool = True
    error: str = ""


class RateMetrics(BaseModel):
    """Aggregated metrics for a specific request rate."""
    request_rate: float
    requests: list[RequestMetrics] = Field(default_factory=list)
    wall_clock_time: float = 0.0  # Total wall-clock time for this rate level

    @property
    def successful(self) -> list[RequestMetrics]:
        return [r for r in self.requests if r.success]

    @property
    def success_rate(self) -> float:
        if not self.requests:
            return 0.0
        return len(self.successful) / len(self.requests)

    @property
    def output_throughput(self) -> float:
        """Output tokens per second."""
        return self._throughput(sum(r.output_tokens for r in self.successful))

    @property
    def input_throughput(self) -> float:
        """Input tokens per second."""
        return self._throughput(sum(r.input_tokens for r in self.successful))

    @property
    def request_throughput(self) -> float:
        """Requests per second."""
        return self._throughput(len(self.successful))

    # Keep backward-compatible alias
    @property
    def throughput(self) -> float:
        return self.output_throughput

    def _throughput(self, numerator: float) -> float:
        if not self.successful or numerator == 0:
            return 0.0
        if self.wall_clock_time > 0:
            return numerator / self.wall_clock_time
        total_time = max(r.latency for r in self.successful)
        return numerator / total_time if total_time > 0 else 0.0

    def percentile(self, metric: str, p: float) -> float:
        values = [getattr(r, metric) for r in self.successful]
        if not values:
            return 0.0
        return float(np.percentile(values, p))

    def stddev(self, metric: str) -> float:
        values = [getattr(r, metric) for r in self.successful]
        if not values:
            return 0.0
        return float(np.std(values))

    def consistency_ratio(self) -> float:
        """P99/P50 latency ratio. Lower = more consistent."""
        p50 = self.percentile("latency", 50)
        p99 = self.percentile("latency", 99)
        return p99 / p50 if p50 > 0 else 0.0

    def summary(self) -> dict:
        summary = {
            "request_rate": self.request_rate,
            "total_requests": len(self.requests),
            "successful_requests": len(self.successful),
            "success_rate": self.success_rate,
            "output_throughput_tps": self.output_throughput,
            "input_throughput_tps": self.input_throughput,
            "request_throughput_rps": self.request_throughput,
            "ttft_p25": self.percentile("ttft", 25),
            "ttft_p50": self.percentile("ttft", 50),
            "ttft_p75": self.percentile("ttft", 75),
            "ttft_p90": self.percentile("ttft", 90),
            "ttft_p95": self.percentile("ttft", 95),
            "ttft_p99": self.percentile("ttft", 99),
            "tpot_p25": self.percentile("tpot", 25),
            "tpot_p50": self.percentile("tpot", 50),
            "tpot_p75": self.percentile("tpot", 75),
            "tpot_p90": self.percentile("tpot", 90),
            "tpot_p95": self.percentile("tpot", 95),
            "tpot_p99": self.percentile("tpot", 99),
            "latency_p25": self.percentile("latency", 25),
            "latency_p50": self.percentile("latency", 50),
            "latency_p75": self.percentile("latency", 75),
            "latency_p90": self.percentile("latency", 90),
            "latency_p95": self.percentile("latency", 95),
            "latency_p99": self.percentile("latency", 99),
            "tpot_stddev": self.stddev("tpot"),
            "latency_stddev": self.stddev("latency"),
            "consistency_ratio": self.consistency_ratio(),
        }
        if any(r.reasoning_tokens > 0 for r in self.successful):
            summary.update({
                "thinking_tpot_p90": self.percentile("thinking_tpot", 90),
                "visible_tpot_p90": self.percentile("visible_tpot", 90),
                "avg_reasoning_tokens": (
                    sum(r.reasoning_tokens for r in self.successful)
                    / len(self.successful)
                ) if self.successful else 0,
                "avg_visible_tokens": (
                    sum(r.visible_tokens for r in self.successful)
                    / len(self.successful)
                ) if self.successful else 0,
            })
        return summary
