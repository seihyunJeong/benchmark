"""Benchmark configuration defaults."""

# Default request rates (requests per second) for load curve
DEFAULT_REQUEST_RATES = [1, 2, 5, 10, 20]

# Duration per rate level (seconds)
DEFAULT_DURATION = 60

# Warmup requests (excluded from measurement)
WARMUP_REQUESTS = 5

# Dataset options
SUPPORTED_DATASETS = {
    "sharegpt": "anon8231489123/ShareGPT_Vicuna_unfiltered",
    "dolly": "databricks/databricks-dolly-15k",
}
DEFAULT_DATASET = "sharegpt"
DEFAULT_NUM_PROMPTS = 200

# Synthetic dataset defaults
SYNTHETIC_INPUT_MEAN = 500
SYNTHETIC_INPUT_STD = 200
SYNTHETIC_OUTPUT_MEAN = 200
SYNTHETIC_OUTPUT_STD = 100

# Default output paths
MATPLOTLIB_OUTPUT = "result.png"
CSV_OUTPUT = "result.csv"

# Grafana settings
GRAFANA_PORT = 3000
PROMETHEUS_PORT = 9090
PUSHGATEWAY_PORT = 9091
