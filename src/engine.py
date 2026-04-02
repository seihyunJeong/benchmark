"""Engine abstraction for LLM inference endpoints."""

import asyncio

import aiohttp
from pydantic import BaseModel


class Engine(BaseModel):
    """Represents an LLM inference engine endpoint."""
    name: str
    endpoint: str
    model: str
    api_key: str | None = None

    @property
    def base_url(self) -> str:
        """Extract base URL from chat completions endpoint."""
        # /v1/chat/completions → base
        return self.endpoint.rsplit("/v1/", 1)[0]

    @property
    def health_url(self) -> str:
        """Health check endpoint (OpenAI-compatible: /v1/models)."""
        return f"{self.base_url}/v1/models"

    async def health_check(
        self,
        max_retries: int = 3,
        base_delay: float = 2.0,
    ) -> bool:
        """Check if the engine is reachable before benchmarking.

        Tries /v1/models first (OpenAI standard), falls back to a minimal
        chat completion request if /v1/models is not supported (e.g.,
        FriendliAI dedicated endpoints).
        """
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        for attempt in range(max_retries):
            try:
                async with aiohttp.ClientSession() as session:
                    # Try /v1/models first
                    async with session.get(
                        self.health_url, headers=headers,
                        timeout=aiohttp.ClientTimeout(total=10),
                    ) as resp:
                        if resp.status == 200:
                            print(f"  [OK] {self.name}: healthy ({self.health_url})")
                            return True

                    # Fallback: minimal chat completion request
                    payload = {
                        "model": self.model,
                        "messages": [{"role": "user", "content": "hi"}],
                        "max_tokens": 1,
                    }
                    async with session.post(
                        self.endpoint, json=payload, headers=headers,
                        timeout=aiohttp.ClientTimeout(total=15),
                    ) as resp:
                        if resp.status == 200:
                            print(f"  [OK] {self.name}: healthy ({self.endpoint})")
                            return True
                        print(f"  [FAIL] {self.name}: HTTP {resp.status} "
                              f"(attempt {attempt + 1}/{max_retries})")

            except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                print(f"  [FAIL] {self.name}: {e} (attempt {attempt + 1}/{max_retries})")

            if attempt < max_retries - 1:
                delay = base_delay * (2 ** attempt)
                print(f"    Retrying in {delay:.0f}s...")
                await asyncio.sleep(delay)

        raise RuntimeError(
            f"{self.name} is not reachable after {max_retries} attempts. "
            f"Ensure the engine is deployed and the endpoint is correct."
        )
