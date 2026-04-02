#!/usr/bin/env python3
"""LLM Inference Engine Benchmark: Friendli Engine vs vLLM

Two benchmark modes:
1. Load test (default): Parallel Poisson requests under increasing rate.
   Measures P90 TPOT, TTFT, throughput, consistency, saturation point.
2. Agentic test (dataset: agentic): Sequential multi-turn conversation.
   Measures TTFT per turn to show prefix caching effectiveness.

Usage:
    # With YAML config (recommended)
    python src/benchmark.py --config examples/config.yaml

    # With CLI arguments
    python src/benchmark.py \\
        --friendli-endpoint https://api.friendli.ai/dedicated/v1/chat/completions \\
        --vllm-endpoint http://localhost:8000/v1/chat/completions \\
        --model meta-llama/Llama-3.3-70B-Instruct

Output:
    - result.png: Load curve (load test) or TTFT-per-turn chart (agentic)
    - result.csv: Raw metrics for further analysis
"""

import argparse
import asyncio
import platform
import os

from src.engine import Engine
from src.config_loader import load_config, build_engines
from src.dataloader import load_prompts
from src.workload import LoadTestWorkload, AgenticWorkload
from src.output import (
    generate_load_curve,
    generate_agentic_chart,
    export_csv,
    export_agentic_csv,
    print_load_test_summary,
    print_agentic_summary,
    push_to_prometheus,
)


def collect_environment_info() -> dict:
    """Automatically record environment for reproducibility."""
    info = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
    }
    try:
        import subprocess
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode == 0:
            info["gpu"] = result.stdout.strip()
    except (FileNotFoundError, subprocess.TimeoutExpired):
        info["gpu"] = "N/A (nvidia-smi not available)"
    return info


def create_run_dir() -> str:
    """Create a timestamped output directory for this run."""
    from datetime import datetime
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join("results", f"run_{timestamp}")
    os.makedirs(run_dir, exist_ok=True)
    print(f"Results directory: {run_dir}/")
    return run_dir


async def run(config: dict) -> None:
    """Main benchmark execution."""
    env_info = collect_environment_info()
    print(f"\nEnvironment: Python {env_info['python_version']} | "
          f"GPU: {env_info.get('gpu', 'N/A')}")

    engines = build_engines(config)

    # Health check: verify all engines are reachable before starting
    print("\nHealth check:")
    for engine in engines:
        await engine.health_check()
    print()

    prompts = load_prompts(
        dataset=config["dataset"],
        num_prompts=config["num_prompts"],
    )

    # Create run-specific output directory
    run_dir = create_run_dir()
    is_agentic = config["dataset"] == "agentic"
    output_graph = os.path.join(run_dir, "result.png")
    output_csv = os.path.join(run_dir, "result.csv")

    if is_agentic:
        workload = AgenticWorkload()
    else:
        lt = config["load_test"]
        workload = LoadTestWorkload(
            request_rates=lt["request_rates"],
            duration=lt["duration"],
            warmup=lt["warmup"],
        )

    result = await workload.run(engines, prompts)

    # Extract results by engine name
    name_a, name_b = engines[0].name, engines[1].name
    data_a = result.engine_results[name_a]
    data_b = result.engine_results[name_b]

    # Generate output
    if result.mode == "agentic":
        print_agentic_summary(data_a, data_b,
                              engine_a_name=name_a, engine_b_name=name_b)
        generate_agentic_chart(data_a, data_b, output_graph,
                               engine_a_name=name_a, engine_b_name=name_b)
        export_agentic_csv(data_a, data_b, output_csv, env_info,
                           engine_a_name=name_a, engine_b_name=name_b)
    else:
        sat_a = result.metadata.get(f"{name_a}_saturation")
        sat_b = result.metadata.get(f"{name_b}_saturation")
        print(f"\nSaturation point (P90 TPOT > 2x baseline):")
        print(f"  {name_a}: {f'{sat_a} req/s' if sat_a else 'Not reached'}")
        print(f"  {name_b}: {f'{sat_b} req/s' if sat_b else 'Not reached'}")

        print_load_test_summary(data_a, data_b,
                                engine_a_name=name_a, engine_b_name=name_b)
        generate_load_curve(data_a, data_b, output_graph,
                            engine_a_name=name_a, engine_b_name=name_b,
                            engine_a_saturation=sat_a, engine_b_saturation=sat_b)
        export_csv(data_a, data_b, output_csv, env_info)

        grafana = config.get("grafana", {})
        if grafana.get("enabled"):
            url = grafana.get("pushgateway_url", "http://localhost:9091")
            push_to_prometheus(data_a, name_a, url)
            push_to_prometheus(data_b, name_b, url)
            print(f"\nGrafana dashboard: http://localhost:3000")

    # Save config snapshot for reproducibility
    import shutil, json
    config_path = config.get("_config_path")
    if config_path:
        shutil.copy2(config_path, os.path.join(run_dir, "config.yaml"))
    with open(os.path.join(run_dir, "env.json"), "w") as f:
        json.dump(env_info, f, indent=2)
    print(f"\nAll results saved to {run_dir}/")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="LLM Inference Engine Benchmark: Friendli Engine vs vLLM",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # With YAML config (recommended)
  python src/benchmark.py --config examples/config.yaml

  # With CLI arguments
  python src/benchmark.py \\
    --friendli-endpoint https://api.friendli.ai/dedicated/v1/chat/completions \\
    --vllm-endpoint http://localhost:8000/v1/chat/completions \\
    --model meta-llama/Llama-3.3-70B-Instruct
        """,
    )

    # YAML config (recommended)
    parser.add_argument("--config", help="Path to YAML config file (recommended)")

    # CLI arguments (fallback when no config file)
    parser.add_argument("--friendli-endpoint",
                        help="Friendli Engine chat completions endpoint URL")
    parser.add_argument("--vllm-endpoint",
                        help="vLLM chat completions endpoint URL")
    parser.add_argument("--model",
                        help="Model name (used for both engines by default)")
    parser.add_argument("--friendli-api-key",
                        default=os.environ.get("FRIENDLI_TOKEN"),
                        help="API key for Friendli Engine (default: $FRIENDLI_TOKEN)")
    parser.add_argument("--vllm-api-key",
                        default=os.environ.get("VLLM_API_KEY"),
                        help="API key for vLLM (default: $VLLM_API_KEY)")
    parser.add_argument("--dataset", help="Dataset name or JSONL path")
    parser.add_argument("--num-prompts", type=int, help="Number of prompts")
    parser.add_argument("--request-rates", help="Comma-separated request rates")
    parser.add_argument("--duration", type=float, help="Duration per rate level (seconds)")
    parser.add_argument("--warmup", type=int, help="Warmup requests to exclude")
    parser.add_argument("--output-graph", help="Output graph path")
    parser.add_argument("--output-csv", help="Output CSV path")

    return parser.parse_args()


def build_config_from_args(args: argparse.Namespace) -> dict:
    """Build config dict from CLI arguments (fallback when no YAML)."""
    from src.config import (
        DEFAULT_REQUEST_RATES, DEFAULT_DURATION, WARMUP_REQUESTS,
        DEFAULT_DATASET, DEFAULT_NUM_PROMPTS, MATPLOTLIB_OUTPUT, CSV_OUTPUT,
    )

    if not args.friendli_endpoint or not args.vllm_endpoint or not args.model:
        raise SystemExit(
            "Error: --config or (--friendli-endpoint, --vllm-endpoint, --model) required.\n"
            "Usage: python src/benchmark.py --config examples/config.yaml"
        )

    rates = ([float(r) for r in args.request_rates.split(",")]
             if args.request_rates else list(DEFAULT_REQUEST_RATES))

    return {
        "engines": [
            {"name": "Friendli Engine", "endpoint": args.friendli_endpoint,
             "model": args.model, "api_key": args.friendli_api_key},
            {"name": "vLLM", "endpoint": args.vllm_endpoint,
             "model": args.model, "api_key": args.vllm_api_key},
        ],
        "dataset": args.dataset or DEFAULT_DATASET,
        "num_prompts": args.num_prompts or DEFAULT_NUM_PROMPTS,
        "load_test": {
            "request_rates": rates,
            "duration": args.duration or DEFAULT_DURATION,
            "warmup": args.warmup or WARMUP_REQUESTS,
        },
        "output": {
            "graph": args.output_graph or MATPLOTLIB_OUTPUT,
            "csv": args.output_csv or CSV_OUTPUT,
        },
    }


if __name__ == "__main__":
    args = parse_args()

    if args.config:
        config = load_config(args.config)
        config["_config_path"] = args.config
    else:
        config = build_config_from_args(args)

    asyncio.run(run(config))
