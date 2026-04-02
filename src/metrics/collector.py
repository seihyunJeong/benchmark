"""HTTP-level metric collection via streaming SSE.

Uses aiohttp for C-accelerated async HTTP performance.
Includes retry logic with exponential backoff for transient failures.
"""

import asyncio
import json
import time

import aiohttp

from src.metrics.models import RequestMetrics

# Retryable errors: transient network issues, not application-level failures
_RETRYABLE_EXCEPTIONS = (
    aiohttp.ClientOSError,       # TCP connection reset (common under high load)
    aiohttp.ServerDisconnectedError,
    asyncio.TimeoutError,
    ConnectionResetError,
)

_MAX_RETRIES = 3
_BASE_DELAY = 0.5  # seconds — 0.5s → 1s → 2s


async def send_streaming_request(
    session: aiohttp.ClientSession,
    endpoint: str,
    model: str,
    prompt: str | None = None,
    max_tokens: int = 256,
    api_key: str | None = None,
    messages: list[dict] | None = None,
) -> RequestMetrics:
    """Send a single streaming chat completion request and measure metrics.

    Separates thinking tokens (reasoning_content) from visible output
    tokens (content) for reasoning model support.

    Retries on transient network errors with exponential backoff.
    Application-level errors (HTTP 4xx/5xx) are not retried.
    """
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    payload = {
        "model": model,
        "messages": messages or [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }

    last_error = None
    for attempt in range(_MAX_RETRIES):
        result = await _send_once(session, endpoint, headers, payload)
        if result.success:
            return result

        # Only retry on transient network errors, not HTTP 4xx/5xx
        if result.error.startswith("HTTP "):
            return result  # Application error — don't retry

        last_error = result.error
        if attempt < _MAX_RETRIES - 1:
            delay = _BASE_DELAY * (2 ** attempt)
            await asyncio.sleep(delay)

    metrics = RequestMetrics()
    metrics.success = False
    metrics.error = f"Failed after {_MAX_RETRIES} retries: {last_error}"
    return metrics


async def _send_once(
    session: aiohttp.ClientSession,
    endpoint: str,
    headers: dict,
    payload: dict,
) -> RequestMetrics:
    """Single attempt to send a streaming request and collect metrics."""
    metrics = RequestMetrics()

    start_time = time.perf_counter()
    first_token_time = None
    token_times = []
    thinking_times = []
    visible_times = []
    usage_tokens = None

    try:
        async with session.post(endpoint, json=payload, headers=headers) as resp:
            if resp.status != 200:
                metrics.success = False
                metrics.error = f"HTTP {resp.status}: {await resp.text()}"
                return metrics

            async for line in resp.content:
                decoded = line.decode("utf-8").strip()
                if not decoded.startswith("data: "):
                    continue
                data_str = decoded[6:]
                if data_str == "[DONE]":
                    break

                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                now = time.perf_counter()

                if "usage" in chunk:
                    usage_tokens = chunk["usage"]

                choices = chunk.get("choices", [])
                if not choices:
                    continue
                delta = choices[0].get("delta", {})

                reasoning = delta.get("reasoning_content", "")
                content = delta.get("content", "")

                if reasoning:
                    if first_token_time is None:
                        first_token_time = now
                    token_times.append(now)
                    thinking_times.append(now)
                elif content:
                    if first_token_time is None:
                        first_token_time = now
                    token_times.append(now)
                    visible_times.append(now)

    except _RETRYABLE_EXCEPTIONS as e:
        metrics.success = False
        metrics.error = f"[retryable] {e}"
        return metrics
    except Exception as e:
        metrics.success = False
        metrics.error = str(e)
        return metrics

    end_time = time.perf_counter()
    metrics.latency = end_time - start_time

    # Token counts from API usage (accurate) or chunk count (fallback)
    if usage_tokens:
        metrics.output_tokens = usage_tokens.get("completion_tokens", len(token_times))
        metrics.input_tokens = usage_tokens.get("prompt_tokens", 0)
        metrics.reasoning_tokens = usage_tokens.get("reasoning_tokens", len(thinking_times))
        metrics.visible_tokens = metrics.output_tokens - metrics.reasoning_tokens
    else:
        metrics.output_tokens = len(token_times)
        metrics.reasoning_tokens = len(thinking_times)
        metrics.visible_tokens = len(visible_times)

    if first_token_time is not None:
        metrics.ttft = first_token_time - start_time

    # TPOT: total generation time / (token count - 1)
    # Uses API-reported token count for accuracy (a single SSE chunk
    # may contain multiple tokens, so chunk count != token count).
    if len(token_times) > 1 and metrics.output_tokens > 1:
        generation_time = token_times[-1] - token_times[0]
        metrics.tpot = generation_time / (metrics.output_tokens - 1)

    if len(thinking_times) > 1 and metrics.reasoning_tokens > 1:
        thinking_time = thinking_times[-1] - thinking_times[0]
        metrics.thinking_tpot = thinking_time / (metrics.reasoning_tokens - 1)

    if len(visible_times) > 1 and metrics.visible_tokens > 1:
        visible_time = visible_times[-1] - visible_times[0]
        metrics.visible_tpot = visible_time / (metrics.visible_tokens - 1)

    return metrics
