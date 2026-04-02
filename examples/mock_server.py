#!/usr/bin/env python3
"""Mock OpenAI-compatible server for benchmark testing.

Starts two identical servers on different ports to simulate
Friendli Engine and vLLM endpoints without real GPU resources.

Usage:
    # Start mock servers
    python examples/mock_server.py

    # Then run benchmark against them
    python -m src.benchmark --config examples/config_test.yaml

Ports:
    - 18001: Simulates Friendli Engine
    - 18002: Simulates vLLM
"""

import asyncio
import json
import random

from aiohttp import web

PORT_ENGINE_A = 18001
PORT_ENGINE_B = 18002


async def chat_completions(request: web.Request) -> web.StreamResponse:
    """OpenAI-compatible /v1/chat/completions endpoint."""
    data = await request.json()
    max_tokens = min(data.get("max_tokens", 50), 20)
    stream = data.get("stream", False)
    prompt_tokens = sum(len(m.get("content", "")) // 4 for m in data.get("messages", []))

    if not stream:
        return web.json_response({
            "choices": [{"message": {"content": "This is a mock response."}}],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": max_tokens,
                "total_tokens": prompt_tokens + max_tokens,
            },
        })

    # Streaming response via SSE
    async def generate():
        for i in range(max_tokens):
            await asyncio.sleep(random.uniform(0.01, 0.03))
            chunk = {
                "choices": [{"delta": {"content": f"word{i} "}, "index": 0}],
            }
            yield f"data: {json.dumps(chunk)}\n\n"

        # Final chunk with usage
        usage_chunk = {
            "choices": [],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": max_tokens,
                "total_tokens": prompt_tokens + max_tokens,
            },
        }
        yield f"data: {json.dumps(usage_chunk)}\n\n"
        yield "data: [DONE]\n\n"

    resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
    await resp.prepare(request)
    async for line in generate():
        await resp.write(line.encode())
    return resp


async def models(request: web.Request) -> web.Response:
    """OpenAI-compatible /v1/models endpoint (health check)."""
    return web.json_response({
        "data": [{"id": "mock-model", "object": "model"}],
    })


def create_app() -> web.Application:
    app = web.Application()
    app.router.add_post("/v1/chat/completions", chat_completions)
    app.router.add_get("/v1/models", models)
    return app


async def start():
    app = create_app()
    runner_a = web.AppRunner(app)
    runner_b = web.AppRunner(app)
    await runner_a.setup()
    await runner_b.setup()

    await web.TCPSite(runner_a, "localhost", PORT_ENGINE_A).start()
    await web.TCPSite(runner_b, "localhost", PORT_ENGINE_B).start()

    print(f"Mock servers running:")
    print(f"  Engine A (Friendli): http://localhost:{PORT_ENGINE_A}/v1/chat/completions")
    print(f"  Engine B (vLLM):     http://localhost:{PORT_ENGINE_B}/v1/chat/completions")
    print(f"\nRun benchmark:")
    print(f"  python -m src.benchmark --config examples/config_test.yaml")
    print(f"\nPress Ctrl+C to stop.")

    await asyncio.Event().wait()


if __name__ == "__main__":
    try:
        asyncio.run(start())
    except KeyboardInterrupt:
        print("\nMock servers stopped.")
