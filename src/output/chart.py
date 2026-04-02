"""Matplotlib chart generation."""

import matplotlib.pyplot as plt
import numpy as np

from src.metrics import RateMetrics, RequestMetrics


def generate_load_curve(
    engine_a_results: list[RateMetrics],
    engine_b_results: list[RateMetrics],
    output_path: str = "result.png",
    engine_a_name: str = "Engine A",
    engine_b_name: str = "Engine B",
    engine_a_saturation: float | None = None,
    engine_b_saturation: float | None = None,
) -> None:
    """Generate 3-panel load curve comparing two engines.

    Panel 1: P90 TPOT under load (UX: streaming speed)
    Panel 2: P90 TTFT under load (UX: response start latency)
    Panel 3: Throughput under load (Cost: tokens per second)
    """
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle(f"Inference Engine Performance: {engine_a_name} vs {engine_b_name}",
                 fontsize=14, fontweight="bold", y=1.02)

    rates = [r.request_rate for r in engine_a_results]

    # --- Panel 1: P90 TPOT (primary metric) ---
    a_tpot = [r.percentile("tpot", 90) * 1000 for r in engine_a_results]
    b_tpot = [r.percentile("tpot", 90) * 1000 for r in engine_b_results]

    ax1.plot(rates, a_tpot, "o-", color="#2563eb", linewidth=2.5,
             markersize=6, label=engine_a_name, zorder=5)
    ax1.plot(rates, b_tpot, "s--", color="#dc2626", linewidth=2,
             markersize=5, label=engine_b_name, zorder=4)
    ax1.fill_between(rates, a_tpot, b_tpot, alpha=0.1, color="#dc2626")

    if engine_b_saturation is not None:
        ax1.axvline(x=engine_b_saturation, color="#dc2626", linestyle=":",
                    alpha=0.7, label=f"Saturation ({engine_b_saturation} r/s)")
    if engine_a_saturation is not None:
        ax1.axvline(x=engine_a_saturation, color="#2563eb", linestyle=":",
                    alpha=0.7, label=f"Saturation ({engine_a_saturation} r/s)")

    ax1.set_xlabel("Request Rate (req/s)", fontsize=10)
    ax1.set_ylabel("P90 TPOT (ms)", fontsize=10)
    ax1.set_title("P90 TPOT Under Load\n(streaming speed)", fontsize=11)
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(bottom=0)

    # --- Panel 2: P90 TTFT ---
    a_ttft = [r.percentile("ttft", 90) * 1000 for r in engine_a_results]
    b_ttft = [r.percentile("ttft", 90) * 1000 for r in engine_b_results]

    ax2.plot(rates, a_ttft, "o-", color="#2563eb", linewidth=2.5,
             markersize=6, label=engine_a_name, zorder=5)
    ax2.plot(rates, b_ttft, "s--", color="#dc2626", linewidth=2,
             markersize=5, label=engine_b_name, zorder=4)
    ax2.fill_between(rates, a_ttft, b_ttft, alpha=0.1, color="#dc2626")

    ax2.set_xlabel("Request Rate (req/s)", fontsize=10)
    ax2.set_ylabel("P90 TTFT (ms)", fontsize=10)
    ax2.set_title("P90 TTFT Under Load\n(response start latency)", fontsize=11)
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(bottom=0)

    # --- Panel 3: Throughput ---
    a_tp = [r.throughput for r in engine_a_results]
    b_tp = [r.throughput for r in engine_b_results]

    ax3.plot(rates, a_tp, "o-", color="#2563eb", linewidth=2.5,
             markersize=6, label=engine_a_name, zorder=5)
    ax3.plot(rates, b_tp, "s--", color="#dc2626", linewidth=2,
             markersize=5, label=engine_b_name, zorder=4)
    ax3.fill_between(rates, a_tp, b_tp, alpha=0.1, color="#2563eb")

    ax3.set_xlabel("Request Rate (req/s)", fontsize=10)
    ax3.set_ylabel("Throughput (tokens/s)", fontsize=10)
    ax3.set_title("Throughput Under Load\n(cost efficiency)", fontsize=11)
    ax3.legend(fontsize=8)
    ax3.grid(True, alpha=0.3)
    ax3.set_ylim(bottom=0)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Graph saved to {output_path}")
    plt.close(fig)


def _extract_turn_data(results: list[RequestMetrics], metric: str, scale: float = 1.0):
    """Extract per-turn metric values, filtering failed turns."""
    turns = list(range(1, len(results) + 1))
    data = [(t, getattr(r, metric) * scale) for t, r in zip(turns, results) if r.success]
    if not data:
        return [], []
    return zip(*data)


def generate_agentic_chart(
    engine_a_results: list[RequestMetrics],
    engine_b_results: list[RequestMetrics],
    output_path: str = "result.png",
    engine_a_name: str = "Engine A",
    engine_b_name: str = "Engine B",
) -> None:
    """Generate multi-panel agentic benchmark chart.

    Panel 1: TTFT per turn (prefix caching effectiveness)
    Panel 2: TPOT per turn (decode speed stability as context grows)
    Panel 3: End-to-end latency per turn
    """
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle(f"Agentic Benchmark: {engine_a_name} vs {engine_b_name}",
                 fontsize=14, fontweight="bold", y=1.02)

    panels = [
        (ax1, "ttft", 1000, "Time to First Token (ms)",
         "TTFT per Turn\n(prefix caching effect)"),
        (ax2, "tpot", 1000, "Time Per Output Token (ms)",
         "TPOT per Turn\n(decode speed stability)"),
        (ax3, "latency", 1000, "End-to-End Latency (ms)",
         "Latency per Turn\n(total response time)"),
    ]

    for ax, metric, scale, ylabel, title in panels:
        a_turns, a_vals = _extract_turn_data(engine_a_results, metric, scale)
        b_turns, b_vals = _extract_turn_data(engine_b_results, metric, scale)

        if a_turns:
            ax.plot(a_turns, a_vals, "o-", color="#2563eb", linewidth=2.5,
                    markersize=6, label=engine_a_name, zorder=5)
        if b_turns:
            ax.plot(b_turns, b_vals, "s--", color="#dc2626", linewidth=2,
                    markersize=5, label=engine_b_name, zorder=4)

        if a_turns and b_turns and len(list(a_turns)) == len(list(b_turns)):
            ax.fill_between(a_turns, a_vals, b_vals,
                            alpha=0.1, color="#dc2626")

        ax.set_xlabel("Turn (context grows ->)", fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(title, fontsize=11)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(bottom=0)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Agentic chart saved to {output_path}")
    plt.close(fig)
