"""Abstract base workload for benchmark execution strategies."""

from abc import ABC, abstractmethod

from pydantic import BaseModel, Field

from src.engine import Engine
from src.dataloader import Prompt


class BenchmarkResult(BaseModel):
    """Unified result container for all workload types."""
    mode: str                                    # "load_test" or "agentic"
    engine_results: dict = Field(default_factory=dict)  # {engine_name: results}
    metadata: dict = Field(default_factory=dict)        # Additional info

    model_config = {"arbitrary_types_allowed": True}


class BaseWorkload(ABC):
    """Base class for benchmark workload strategies.

    Subclasses implement different benchmark modes:
    - LoadTestWorkload: Parallel Poisson requests under increasing load
    - AgenticWorkload: Sequential multi-turn for prefix caching measurement
    """

    @abstractmethod
    async def run(self, engines: list[Engine], prompts: list[Prompt]) -> BenchmarkResult:
        """Execute the benchmark across all engines."""
        ...
