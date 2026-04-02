"""Load test workload: parallel Poisson requests under increasing rate."""

import asyncio
import random
import time

import aiohttp

from src.engine import Engine
from src.dataloader import Prompt
from src.metrics import send_streaming_request, RateMetrics
from src.workload.base import BaseWorkload, BenchmarkResult


class LoadTestWorkload(BaseWorkload):
    """Benchmark under increasing parallel load using Poisson arrivals.

    Measures P90 TPOT, TTFT, throughput, consistency, and saturation
    point across multiple request rates.
    """

    def __init__(
        self,
        request_rates: list[float],
        duration: float = 60.0,
        warmup: int = 5,
        saturation_threshold: float = 2.0,
    ):
        self.request_rates = request_rates
        self.duration = duration
        self.warmup = warmup
        self.saturation_threshold = saturation_threshold

    async def run(self, engines: list[Engine], prompts: list[Prompt]) -> BenchmarkResult:
        prompt_dicts = [
            {"prompt": p.text, "max_tokens": p.max_tokens, "messages": p.messages}
            for p in prompts
        ]

        # Randomize engine order for fairness
        engine_order = list(engines)
        random.shuffle(engine_order)
        order_names = [e.name for e in engine_order]
        print(f"\n[Fairness] Engine order randomized: {' → '.join(order_names)}")

        engine_results = {}
        for engine in engine_order:
            results = await self._benchmark_engine(engine, prompt_dicts)
            engine_results[engine.name] = results

        # Detect saturation points
        metadata = {}
        for engine in engines:
            sat = self._detect_saturation(engine_results[engine.name])
            metadata[f"{engine.name}_saturation"] = sat

        return BenchmarkResult(
            mode="load_test",
            engine_results=engine_results,
            metadata=metadata,
        )

    async def _benchmark_engine(
        self, engine: Engine, prompts: list[dict],
    ) -> list[RateMetrics]:
        """Run benchmark across all request rates for a single engine."""
        print(f"\n{'='*60}")
        print(f"Benchmarking: {engine.name}")
        print(f"Endpoint: {engine.endpoint}")
        print(f"Model: {engine.model}")
        print(f"{'='*60}")

        results = []
        for rate in self.request_rates:
            result = await self._run_at_rate(engine, prompts, rate)
            summary = result.summary()
            line = (f"  Rate {rate:>5.1f} r/s → "
                    f"P90 TPOT: {summary['tpot_p90']*1000:.1f}ms | "
                    f"Throughput: {summary['output_throughput_tps']:.1f} tok/s | "
                    f"Success: {summary['success_rate']:.1%}")
            if "thinking_tpot_p90" in summary:
                line += (f" | Think: {summary['thinking_tpot_p90']*1000:.1f}ms"
                         f" | Visible: {summary['visible_tpot_p90']*1000:.1f}ms")
            print(line)
            results.append(result)

        return results

    async def _run_at_rate(
        self, engine: Engine, prompts: list[dict], request_rate: float,
    ) -> RateMetrics:
        """Run load test at a specific request rate using Poisson arrivals."""
        rate_metrics = RateMetrics(request_rate=request_rate)

        # Generate Poisson arrival times
        arrival_times = []
        t = 0.0
        while t < self.duration:
            interval = random.expovariate(request_rate)
            t += interval
            if t < self.duration:
                arrival_times.append(t)

        print(f"  Rate {request_rate} req/s: "
              f"{len(arrival_times)} requests over {self.duration}s")

        connector = aiohttp.TCPConnector(limit=0)
        async with aiohttp.ClientSession(connector=connector) as session:
            # Warmup
            for i in range(self.warmup):
                p = prompts[i % len(prompts)]
                await send_streaming_request(
                    session, engine.endpoint, engine.model,
                    prompt=p["prompt"], max_tokens=p["max_tokens"],
                    api_key=engine.api_key, messages=p.get("messages"),
                )

            # Actual test with Poisson arrivals
            tasks = []
            test_start = time.perf_counter()

            for i, arrival in enumerate(arrival_times):
                delay = arrival - (time.perf_counter() - test_start)
                if delay > 0:
                    await asyncio.sleep(delay)

                p = prompts[i % len(prompts)]
                task = asyncio.create_task(
                    send_streaming_request(
                        session, engine.endpoint, engine.model,
                        prompt=p["prompt"], max_tokens=p["max_tokens"],
                        api_key=engine.api_key, messages=p.get("messages"),
                    )
                )
                tasks.append(task)

            results = await asyncio.gather(*tasks)
            test_end = time.perf_counter()

            rate_metrics.requests = list(results)
            rate_metrics.wall_clock_time = test_end - test_start

        return rate_metrics

    def _detect_saturation(
        self, results: list[RateMetrics],
    ) -> float | None:
        """Detect the request rate where P90 TPOT exceeds threshold x baseline."""
        if len(results) < 2:
            return None
        baseline = results[0].percentile("tpot", 90)
        if baseline <= 0:
            return None
        for r in results[1:]:
            if r.percentile("tpot", 90) > baseline * self.saturation_threshold:
                return r.request_rate
        return None
