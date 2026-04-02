"""YAML configuration loader with environment variable substitution and validation."""

import os
import re

import yaml

from src.engine import Engine
from src.config import (
    DEFAULT_REQUEST_RATES,
    DEFAULT_DURATION,
    WARMUP_REQUESTS,
    DEFAULT_DATASET,
    DEFAULT_NUM_PROMPTS,
    MATPLOTLIB_OUTPUT,
    CSV_OUTPUT,
)


class ConfigError(Exception):
    """Raised when configuration is invalid."""


def _resolve_env_vars(value: str) -> str:
    """Replace ${VAR_NAME} with environment variable values."""
    if not isinstance(value, str):
        return value
    return re.sub(
        r'\$\{(\w+)\}',
        lambda m: os.environ.get(m.group(1), m.group(0)),
        value,
    )


def _resolve_recursive(obj):
    """Recursively resolve environment variables in a config dict."""
    if isinstance(obj, str):
        return _resolve_env_vars(obj)
    elif isinstance(obj, dict):
        return {k: _resolve_recursive(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_resolve_recursive(item) for item in obj]
    return obj


def _validate_config(config: dict) -> None:
    """Validate config structure and types. Raises ConfigError on failure."""
    # engines: required, must have at least 2
    engines = config.get("engines")
    if not engines or not isinstance(engines, list):
        raise ConfigError("'engines' must be a non-empty list.")
    if len(engines) < 2:
        raise ConfigError("At least 2 engines are required for comparison.")

    for i, engine in enumerate(engines):
        if not isinstance(engine, dict):
            raise ConfigError(f"engines[{i}] must be a dict.")
        for field in ("name", "endpoint", "model"):
            if not engine.get(field):
                raise ConfigError(f"engines[{i}].{field} is required.")
        if not isinstance(engine["endpoint"], str) or not engine["endpoint"].startswith("http"):
            raise ConfigError(
                f"engines[{i}].endpoint must be a valid HTTP URL, got: {engine['endpoint']}"
            )

    # dataset: must be a known type or file path
    dataset = config.get("dataset", "")
    valid_datasets = {"sharegpt", "dolly", "synthetic", "agentic"}
    if dataset not in valid_datasets and not dataset.endswith((".jsonl", ".json")):
        raise ConfigError(
            f"dataset must be one of {valid_datasets} or a .jsonl file path, got: '{dataset}'"
        )

    # num_prompts: positive integer
    num_prompts = config.get("num_prompts")
    if not isinstance(num_prompts, int) or num_prompts <= 0:
        raise ConfigError(f"num_prompts must be a positive integer, got: {num_prompts}")

    # load_test params
    lt = config.get("load_test", {})
    rates = lt.get("request_rates", [])
    if not isinstance(rates, list) or not all(isinstance(r, (int, float)) and r > 0 for r in rates):
        raise ConfigError(f"load_test.request_rates must be a list of positive numbers, got: {rates}")

    duration = lt.get("duration")
    if not isinstance(duration, (int, float)) or duration <= 0:
        raise ConfigError(f"load_test.duration must be a positive number, got: {duration}")

    warmup = lt.get("warmup")
    if not isinstance(warmup, int) or warmup < 0:
        raise ConfigError(f"load_test.warmup must be a non-negative integer, got: {warmup}")


def load_config(path: str) -> dict:
    """Load, validate, and return a normalized config from YAML.

    Raises ConfigError if the config is invalid.
    """
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    if not raw or not isinstance(raw, dict):
        raise ConfigError(f"Config file is empty or not a valid YAML dict: {path}")

    config = _resolve_recursive(raw)

    # Apply defaults
    config.setdefault("dataset", DEFAULT_DATASET)
    config.setdefault("num_prompts", DEFAULT_NUM_PROMPTS)

    load_test = config.setdefault("load_test", {})
    load_test.setdefault("request_rates", list(DEFAULT_REQUEST_RATES))
    load_test.setdefault("duration", DEFAULT_DURATION)
    load_test.setdefault("warmup", WARMUP_REQUESTS)

    output = config.setdefault("output", {})
    output.setdefault("graph", MATPLOTLIB_OUTPUT)
    output.setdefault("csv", CSV_OUTPUT)

    config.setdefault("grafana", {"enabled": False, "pushgateway_url": "http://localhost:9091"})

    # Validate after defaults are applied
    _validate_config(config)

    return config


def build_engines(config: dict) -> list[Engine]:
    """Build Engine objects from config."""
    return [
        Engine(
            name=entry["name"],
            endpoint=entry["endpoint"],
            model=entry["model"],
            api_key=entry.get("api_key"),
        )
        for entry in config["engines"]
    ]
