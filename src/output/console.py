"""Console output formatting."""

from src.metrics import RateMetrics, RequestMetrics


def print_load_test_summary(
    engine_a_results: list[RateMetrics],
    engine_b_results: list[RateMetrics],
    engine_a_name: str = "Engine A",
    engine_b_name: str = "Engine B",
) -> None:
    """Print formatted load test summary table."""
    # Truncate names for table alignment
    a_label = engine_a_name[:12]
    b_label = engine_b_name[:12]

    print("\n" + "=" * 100)
    print("BENCHMARK RESULTS SUMMARY")
    print("=" * 100)
    print(f"{'Rate':>6} | {'Engine':<14} | {'P90 TPOT':>10} | {'P90 TTFT':>10} | "
          f"{'Throughput':>12} | {'P99/P50':>8} | {'Success':>8}")
    print(f"{'(r/s)':>6} | {'':<14} | {'(ms)':>10} | {'(ms)':>10} | "
          f"{'(tok/s)':>12} | {'(ratio)':>8} | {'Rate':>8}")
    print("-" * 100)

    for a, b in zip(engine_a_results, engine_b_results):
        rate = a.request_rate
        a_sum = a.summary()
        b_sum = b.summary()
        print(f"{rate:>6.1f} | {a_label:<14} | {a_sum['tpot_p90']*1000:>10.1f} | "
              f"{a_sum['ttft_p90']*1000:>10.1f} | {a_sum['output_throughput_tps']:>12.1f} | "
              f"{a_sum['consistency_ratio']:>8.2f} | {a_sum['success_rate']:>7.1%}")
        print(f"{rate:>6.1f} | {b_label:<14} | {b_sum['tpot_p90']*1000:>10.1f} | "
              f"{b_sum['ttft_p90']*1000:>10.1f} | {b_sum['output_throughput_tps']:>12.1f} | "
              f"{b_sum['consistency_ratio']:>8.2f} | {b_sum['success_rate']:>7.1%}")
        print("-" * 100)


def print_agentic_summary(
    engine_a_results: list[RequestMetrics],
    engine_b_results: list[RequestMetrics],
    engine_a_name: str = "Engine A",
    engine_b_name: str = "Engine B",
) -> None:
    """Print formatted agentic benchmark comparison."""
    a_short = engine_a_name[:16]
    b_short = engine_b_name[:16]

    print(f"\n{'='*90}")
    print("AGENTIC BENCHMARK COMPARISON (per turn)")
    print(f"{'='*90}")
    print(f"{'Turn':>4} | {'Engine':<18} | {'TTFT (ms)':>10} | {'TPOT (ms)':>10} | "
          f"{'Latency (ms)':>12} | {'Tokens':>6}")
    print("-" * 90)
    for i, (a, b) in enumerate(zip(engine_a_results, engine_b_results)):
        if a.success:
            print(f"{i+1:>4} | {a_short:<18} | {a.ttft*1000:>10.1f} | "
                  f"{a.tpot*1000:>10.1f} | {a.latency*1000:>12.1f} | {a.output_tokens:>6}")
        if b.success:
            print(f"{'':>4} | {b_short:<18} | {b.ttft*1000:>10.1f} | "
                  f"{b.tpot*1000:>10.1f} | {b.latency*1000:>12.1f} | {b.output_tokens:>6}")
        print("-" * 90)
