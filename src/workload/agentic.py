"""Agentic workload: sequential multi-turn for prefix caching measurement."""

import aiohttp

from src.engine import Engine
from src.dataloader import Prompt
from src.metrics import send_streaming_request, RequestMetrics
from src.workload.base import BaseWorkload, BenchmarkResult


class AgenticWorkload(BaseWorkload):
    """Sequential multi-turn benchmark for prefix caching measurement.

    Unlike LoadTestWorkload (parallel Poisson), this runs turns
    SEQUENTIALLY so that each turn's prefix is cached from the
    previous turn. Measures TTFT per turn to show caching effectiveness.
    """

    async def run(self, engines: list[Engine], prompts: list[Prompt]) -> BenchmarkResult:
        prompt_dicts = [
            {"prompt": p.text, "max_tokens": p.max_tokens, "messages": p.messages}
            for p in prompts
        ]

        engine_results = {}
        for engine in engines:
            results = await self._run_sequential(engine, prompt_dicts)
            engine_results[engine.name] = results

        return BenchmarkResult(mode="agentic", engine_results=engine_results)

    async def _run_sequential(
        self, engine: Engine, prompts: list[dict],
    ) -> list[RequestMetrics]:
        """Run turns sequentially for prefix caching measurement."""
        print(f"\n{'='*60}")
        print(f"Agentic Benchmark: {engine.name}")
        print(f"Endpoint: {engine.endpoint}")
        print(f"Turns: {len(prompts)}")
        print(f"{'='*60}")

        results = []
        connector = aiohttp.TCPConnector(limit=0)
        async with aiohttp.ClientSession(connector=connector) as session:
            for i, p in enumerate(prompts):
                result = await send_streaming_request(
                    session, engine.endpoint, engine.model,
                    prompt=p["prompt"], max_tokens=p["max_tokens"],
                    api_key=engine.api_key, messages=p.get("messages"),
                )
                if result.success:
                    print(f"  Turn {i+1:>2}: TTFT {result.ttft*1000:>7.1f}ms | "
                          f"TPOT {result.tpot*1000:>6.1f}ms | "
                          f"Tokens: {result.output_tokens}")
                else:
                    print(f"  Turn {i+1:>2}: FAILED — {result.error}")
                results.append(result)

        return results
