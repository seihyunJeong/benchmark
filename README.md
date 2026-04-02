# LLM Inference Engine Benchmark

두 추론 엔진의 성능을 비교하는 벤치마크 도구. OpenAI-compatible `/v1/chat/completions` API를 제공하는 모든 엔진/모델에서 사용 가능하다.

## Quick Start

```bash
pip install -r requirements.txt

# YAML config (recommended)
python -m src.benchmark --config examples/config.yaml

# Or with CLI arguments
python -m src.benchmark \
  --friendli-endpoint https://api.friendli.ai/dedicated/v1/chat/completions \
  --vllm-endpoint http://localhost:8000/v1/chat/completions \
  --model meta-llama/Llama-3.3-70B-Instruct \
  --friendli-api-key $FRIENDLI_TOKEN
```

### Test without Real Endpoints

```bash
# Terminal 1: Start mock servers (port 18001, 18002)
python examples/mock_server.py

# Terminal 2: Run benchmark
python -m src.benchmark --config examples/config_test.yaml          # Load test
python -m src.benchmark --config examples/config_test_agentic.yaml  # Agentic test
```

---

## What This Benchmark Demonstrates

추론 엔진을 교체하려는 고객이 실제로 궁금한 것은 세 가지이다:

**"같은 GPU로 얼마나 더 처리할 수 있는가?"** — 이것이 비용과 직결된다. Throughput(초당 토큰 생성량)이 2배면 같은 트래픽에 GPU가 절반만 필요하다. 차트의 오른쪽 패널이 이것을 보여주고, saturation point(점선)가 엔진의 실질적 최대 수용 용량을 표시한다. 엔진 간 차이는 주로 batching 전략에서 발생한다 — iteration-level scheduling은 짧은 요청이 끝나면 즉시 새 요청을 투입하여 GPU 유휴 시간을 제거한다.

```
Batch-level:       [Req A ████████████████]
                   [Req B ████        idle]  ← GPU 낭비

Iteration-level:   [Req A ████████████████]
                   [Req B ████][Req D ████]  ← GPU 가동률 극대화
```

**"트래픽이 몰려도 사용자 경험이 유지되는가?"** — 낮은 부하에서는 어떤 엔진이든 빠르다. 차이는 부하가 올라갈 때 드러난다. P90 TPOT(스트리밍 속도)와 P90 TTFT(응답 시작 대기)가 부하 증가에도 flat하게 유지되는지, 아니면 spike하는지가 핵심이다. 차트의 왼쪽 두 패널이 이것을 보여준다. Primary metric으로 P90을 택한 이유: P50은 tail을 숨기고, P99는 노이즈가 크고, mean은 극단값에 왜곡된다. P90은 10명 중 9명의 경험을 대표하면서 통계적으로 안정적이다.

```
P90 TPOT (ms)
    │          ╱ spike → UX 급격히 악화
    │        ╱
    │────────────── flat line → 안정적 UX
    └──────────────────── Request Rate (req/s)
```

**"모든 사용자에게 일관된 품질을 보장하는가?"** — 평균이나 P50이 좋아도 일부 사용자만 극단적으로 느리면 SLA 위반이다. Consistency ratio(P99/P50)가 이것을 잡아낸다. 1.0에 가까우면 거의 모든 사용자가 비슷한 속도를 경험하고, 2.0 이상이면 하위 1% 사용자가 중간값의 2배 이상 느린 경험을 하고 있다는 의미이다. 부하 증가 시 이 비율이 급등하는 엔진은 "평균은 빠르지만 일부 사용자가 고통받는" 상태이다. Success rate와 함께 콘솔 summary 표에서 확인할 수 있다.

---

## Design Decisions

### a) Dataset: 왜 ShareGPT인가

추론 엔진 성능 비교에는 다양한 길이 분포를 가진 실제 대화가 필요하다. ShareGPT는 이 조건을 충족하면서 vLLM 커뮤니티의 표준 데이터셋이므로 결과의 비교 가능성이 높다. Agentic 모드는 코딩 에이전트 워크로드를 시뮬레이션하여 prefix caching 효율을 측정한다.

| 선택지 | 채택 | 이유 |
|--------|------|------|
| **ShareGPT** | **기본값** | 실제 대화, 다양한 길이 분포, vLLM 표준 |
| **Agentic** | 대안 | 20턴 코딩 에이전트, prefix caching 측정 |
| Dolly | 대안 | instruction 기반. FriendliAI 공식 벤치마크와 결과 비교 시 사용 |
| Synthetic | 대안 | 입출력 길이를 직접 제어. prefill-heavy vs decode-heavy 시나리오 테스트 |
| MMLU / HumanEval | 미채택 | 정확도 벤치마크, 성능 측정에 부적합 |

### b) Visualization: 왜 Load Curve인가

Bar chart는 단일 부하에서의 비교만 보여주는데, 낮은 부하에서는 두 엔진 모두 비슷하게 빠르다. 프로덕션에서 중요한 것은 "트래픽이 몰릴 때 어떻게 되는가"이며, load curve만이 이것을 보여준다. 단일 이미지(`result.png`)에 3개의 연관 패널을 포함하여 one figure, one file, one conclusion으로 성능 차이를 전달한다.

이 3개를 하나의 figure에 배치한 이유: P90 TPOT(사용자 체감 속도), P90 TTFT(응답 시작 대기), Throughput(비용 효율)은 각각 UX와 비용이라는 고객의 두 가지 핵심 관심사를 커버한다. Consistency ratio와 Success rate는 부하별 단일 숫자이므로 콘솔 summary 표와 CSV에서 확인한다.

이 시각화가 성능 차이를 효과적으로 전달하는 이유: 부하가 낮을 때는 두 엔진 모두 비슷하게 빠르므로 bar chart로는 차이가 드러나지 않는다. Load curve는 부하 증가에 따라 한 엔진은 flat하게 유지되고 다른 엔진은 spike하는 패턴을 한눈에 보여준다. Saturation point(점선)는 각 엔진이 감당할 수 있는 최대 트래픽을 x축 위치로 즉시 비교할 수 있게 하며, 이 차이가 곧 필요한 GPU 수의 차이로 직결된다.

- **Load test**: 3패널 (P90 TPOT + P90 TTFT + Throughput) under increasing request rate
- **Agentic**: 3패널 (TTFT + TPOT + Latency) per turn as context grows

### c) Methodology: 왜 Open-Loop Poisson인가

Closed-loop(응답 완료 후 다음 요청)는 빠른 엔진의 throughput 장점을 숨기고, uniform interval은 실제 트래픽의 bursty 패턴을 반영하지 못한다. Poisson arrivals는 독립적 사용자의 요청 도착 패턴과 일치한다 (queuing theory 표준).

공정성 보장: 동일 프롬프트/순서, 엔진 실행 순서 랜덤화, warmup 제외, health check, percentile 기반 통계, 환경 정보 자동 기록.

---

<details>
<summary><strong>How to Read the Results</strong></summary>

### Load Curve (3-panel)

| Panel | 메트릭 | 판단 기준 |
|-------|--------|---------|
| 왼쪽 | P90 TPOT | Flat = 안정, Spike = 불안정 |
| 가운데 | P90 TTFT | 낮을수록 좋음. Prefix caching 효과 반영 |
| 오른쪽 | Throughput | 높을수록 좋음. 직접적 비용 효율 |

Saturation point(점선)이 더 오른쪽에 있을수록 더 높은 트래픽을 감당할 수 있다.

### Agentic Chart (3-panel)

| Panel | 메트릭 | 의미 |
|-------|--------|------|
| 왼쪽 | TTFT per turn | 턴이 진행될수록 TTFT 감소 → prefix caching 작동 |
| 가운데 | TPOT per turn | Context 성장과 무관하게 일정해야 정상 |
| 오른쪽 | Latency per turn | E2E 응답 시간 |

Consistency ratio(P99/P50)와 Success rate는 콘솔 summary 표에서 확인. CSV에 모든 raw 데이터 export.

</details>

<details>
<summary><strong>Configuration & YAML Schema</strong></summary>

### YAML Config (recommended)

```yaml
engines:
  - name: Friendli Engine
    endpoint: https://api.friendli.ai/dedicated/v1/chat/completions
    model: meta-llama/Llama-3.3-70B-Instruct
    api_key: ${FRIENDLI_TOKEN}
  - name: vLLM
    endpoint: http://localhost:8000/v1/chat/completions
    model: meta-llama/Llama-3.3-70B-Instruct

dataset: sharegpt
num_prompts: 200

load_test:
  request_rates: [1, 2, 5, 10, 20]
  duration: 60
  warmup: 5
```

환경변수 `${VAR_NAME}` 문법 지원. Config는 각 run의 결과 폴더에 자동 복사.

### Schema Reference

**engines** (required, 최소 2개):

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `name` | string | Yes | 엔진 이름 (차트/콘솔/CSV에 표시) |
| `endpoint` | string (URL) | Yes | `/v1/chat/completions` endpoint |
| `model` | string | Yes | 모델 이름 또는 endpoint ID |
| `api_key` | string | No | API key. `${ENV_VAR}` 지원 |

**dataset** (default: `sharegpt`): `sharegpt`, `dolly`, `synthetic`, `agentic`, 또는 `.jsonl` 경로

**load_test** (agentic 모드에서 무시):

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `request_rates` | list[number] | [1,2,5,10,20] | 양수 리스트 (req/s) |
| `duration` | number | 60 | 각 rate 단계 지속 시간 (초) |
| `warmup` | integer | 5 | 측정 제외 warmup 요청 수 |

**output** (optional):

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `graph` | string | result.png | 차트 출력 파일명 (run 폴더 내) |
| `csv` | string | result.csv | CSV 출력 파일명 |

**grafana** (optional): `enabled: true` + `pushgateway_url`

### CLI Arguments (fallback)

`--config` 없이 사용 시: `--friendli-endpoint`, `--vllm-endpoint`, `--model` (필수) + `--dataset`, `--request-rates`, `--duration`, `--warmup` (선택)

</details>

<details>
<summary><strong>Project Structure</strong></summary>

```
q4/
├── src/
│   ├── benchmark.py            # Entry point (CLI + orchestration)
│   ├── engine.py               # Engine model (health check, retry)
│   ├── config.py               # Default constants
│   ├── config_loader.py        # YAML loading + validation + env var substitution
│   ├── dataloader.py           # Dataset loading (ShareGPT, Dolly, Synthetic, Agentic)
│   ├── metrics/
│   │   ├── models.py           # RequestMetrics, RateMetrics (pydantic)
│   │   └── collector.py        # SSE streaming metric collection + retry
│   ├── workload/
│   │   ├── base.py             # BaseWorkload ABC + BenchmarkResult
│   │   ├── load_test.py        # Poisson parallel load test
│   │   └── agentic.py          # Sequential prefix caching test
│   └── output/
│       ├── chart.py            # matplotlib (3-panel charts)
│       ├── csv_export.py       # CSV export
│       ├── console.py          # Console summary tables
│       └── prometheus.py       # Grafana push
├── examples/
│   ├── config*.yaml            # Example configs (production + test)
│   └── mock_server.py          # OpenAI-compatible mock server
├── results/                    # Timestamped run directories (auto-created)
├── docker-compose.yml          # Grafana + Prometheus (optional)
└── grafana/                    # Dashboard provisioning
```

</details>

<details>
<summary><strong>Technical Choices</strong></summary>

| Component | Choice | Rationale |
|---|---|---|
| HTTP client | **aiohttp** | C-accelerated HTTP parsing (llhttp) |
| Data models | **pydantic** | Runtime type validation |
| Config | **YAML** | Env var substitution, validated on load |
| Load generation | **Poisson** | Realistic bursty traffic |
| Primary metric | **P90 TPOT** | Industry standard |
| Token counting | **API usage field** | `stream_options.include_usage` |
| Thinking tokens | **reasoning_content** | Reasoning model support |
| Resilience | **Health check + retry** | Exponential backoff |
| Results | **Timestamped dirs** | Run isolation + config snapshot |
| Visualization | **matplotlib** + **Grafana** | Zero-infra default + interactive optional |

</details>

---

**가정**: 두 엔진이 이미 배포되어 있고, OpenAI-compatible `/v1/chat/completions` API를 제공한다.

**Scope**: Latency, throughput, prefix caching 효율을 측정한다. Multi-LoRA serving과 quantization 차이는 측정하지 않는다.
