"""Prometheus metrics push for Grafana visualization."""

from src.metrics import RateMetrics


def push_to_prometheus(
    results: list[RateMetrics],
    engine_name: str,
    pushgateway_url: str = "http://localhost:9091",
) -> None:
    """Push metrics to Prometheus Pushgateway for Grafana dashboard."""
    try:
        from prometheus_client import CollectorRegistry, Gauge, push_to_gateway

        registry = CollectorRegistry()

        ttft_gauge = Gauge("benchmark_ttft_p90_ms", "P90 TTFT in ms",
                          ["engine", "request_rate"], registry=registry)
        tpot_gauge = Gauge("benchmark_tpot_p90_ms", "P90 TPOT in ms",
                          ["engine", "request_rate"], registry=registry)
        throughput_gauge = Gauge("benchmark_output_throughput_tps", "Output tokens/s",
                                ["engine", "request_rate"], registry=registry)
        input_tp_gauge = Gauge("benchmark_input_throughput_tps", "Input tokens/s",
                               ["engine", "request_rate"], registry=registry)
        request_tp_gauge = Gauge("benchmark_request_throughput_rps", "Requests/s",
                                 ["engine", "request_rate"], registry=registry)
        latency_gauge = Gauge("benchmark_latency_p90_ms", "P90 latency in ms",
                              ["engine", "request_rate"], registry=registry)
        success_gauge = Gauge("benchmark_success_rate", "Success rate",
                              ["engine", "request_rate"], registry=registry)
        consistency_gauge = Gauge("benchmark_consistency_ratio", "P99/P50 latency ratio",
                                  ["engine", "request_rate"], registry=registry)
        thinking_tpot_gauge = Gauge("benchmark_thinking_tpot_p90_ms",
                                    "P90 Thinking TPOT in ms",
                                    ["engine", "request_rate"], registry=registry)
        visible_tpot_gauge = Gauge("benchmark_visible_tpot_p90_ms",
                                   "P90 Visible TPOT in ms",
                                   ["engine", "request_rate"], registry=registry)

        for r in results:
            rate_label = str(r.request_rate)
            summary = r.summary()

            ttft_gauge.labels(engine=engine_name, request_rate=rate_label).set(
                r.percentile("ttft", 90) * 1000)
            tpot_gauge.labels(engine=engine_name, request_rate=rate_label).set(
                r.percentile("tpot", 90) * 1000)
            throughput_gauge.labels(engine=engine_name, request_rate=rate_label).set(
                r.output_throughput)
            input_tp_gauge.labels(engine=engine_name, request_rate=rate_label).set(
                r.input_throughput)
            request_tp_gauge.labels(engine=engine_name, request_rate=rate_label).set(
                r.request_throughput)
            latency_gauge.labels(engine=engine_name, request_rate=rate_label).set(
                r.percentile("latency", 90) * 1000)
            success_gauge.labels(engine=engine_name, request_rate=rate_label).set(
                r.success_rate)
            consistency_gauge.labels(engine=engine_name, request_rate=rate_label).set(
                r.consistency_ratio())

            if "thinking_tpot_p90" in summary:
                thinking_tpot_gauge.labels(engine=engine_name, request_rate=rate_label).set(
                    summary["thinking_tpot_p90"] * 1000)
                visible_tpot_gauge.labels(engine=engine_name, request_rate=rate_label).set(
                    summary["visible_tpot_p90"] * 1000)

        push_to_gateway(pushgateway_url, job="llm_benchmark", registry=registry)
        print(f"Metrics pushed to Prometheus for {engine_name}")

    except ImportError:
        print("prometheus-client not installed. Skipping Grafana push.")
    except Exception as e:
        print(f"Failed to push metrics to Prometheus: {e}")
