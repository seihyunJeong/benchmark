"""CSV export for benchmark results."""

import json

import pandas as pd

from src.metrics import RateMetrics, RequestMetrics


def export_csv(
    vllm_results: list[RateMetrics],
    friendli_results: list[RateMetrics],
    output_path: str = "result.csv",
    env_info: dict | None = None,
) -> None:
    """Export load test metrics to CSV."""
    rows = []
    for engine, results in [("friendli", friendli_results), ("vllm", vllm_results)]:
        for rate_result in results:
            summary = rate_result.summary()
            summary["engine"] = engine
            rows.append(summary)

    df = pd.DataFrame(rows)
    col_order = ["engine"] + [c for c in df.columns if c != "engine"]
    df = df[col_order]
    df.to_csv(output_path, index=False)

    _save_env_info(output_path, env_info)
    print(f"CSV saved to {output_path}")


def export_agentic_csv(
    engine_a_results: list[RequestMetrics],
    engine_b_results: list[RequestMetrics],
    output_path: str = "result.csv",
    env_info: dict | None = None,
    engine_a_name: str = "engine_a",
    engine_b_name: str = "engine_b",
) -> None:
    """Export agentic benchmark results to CSV."""
    # Sanitize names for column headers
    a = engine_a_name.lower().replace(" ", "_").replace("(", "").replace(")", "")
    b = engine_b_name.lower().replace(" ", "_").replace("(", "").replace(")", "")

    rows = []
    for i, (ra, rb) in enumerate(zip(engine_a_results, engine_b_results)):
        rows.append({
            "turn": i + 1,
            f"{a}_ttft_ms": ra.ttft * 1000 if ra.success else None,
            f"{b}_ttft_ms": rb.ttft * 1000 if rb.success else None,
            f"{a}_tpot_ms": ra.tpot * 1000 if ra.success else None,
            f"{b}_tpot_ms": rb.tpot * 1000 if rb.success else None,
            f"{a}_latency_ms": ra.latency * 1000 if ra.success else None,
            f"{b}_latency_ms": rb.latency * 1000 if rb.success else None,
            f"{a}_input_tokens": ra.input_tokens if ra.success else None,
            f"{b}_input_tokens": rb.input_tokens if rb.success else None,
            f"{a}_output_tokens": ra.output_tokens if ra.success else None,
            f"{b}_output_tokens": rb.output_tokens if rb.success else None,
            "ttft_speedup": (rb.ttft / ra.ttft if ra.success and rb.success and ra.ttft > 0
                             else None),
        })

    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)

    _save_env_info(output_path, env_info)
    print(f"Agentic CSV saved to {output_path}")


def _save_env_info(csv_path: str, env_info: dict | None) -> None:
    if env_info:
        env_path = csv_path.replace(".csv", "_env.json")
        with open(env_path, "w") as f:
            json.dump(env_info, f, indent=2)
        print(f"Environment info saved to {env_path}")
