# Qwen4 v3 streaming performance with GuideLLM

One stream reached **224.7 output tokens/s** on the RX 9070 XT. Increasing concurrency to eight changed aggregate throughput by less than 1% and raised median time to first token from **65 ms to 3.78 s**. For latency-sensitive clients, keep one generation active per engine. The [chat handler](../src/server/http_api.cpp#L2412) holds the engine mutex through generation, so overlapping requests wait for earlier ones to finish.

## Results

All **480 measured requests** completed successfully. The [summary CSV](guidellm.csv) and server counters agree on 55,271 generated tokens. Engram reported 100% RAM hits and zero NVMe reads.

### Synchronous profile

GuideLLM sent each request after the previous one finished. The timestamps confirm zero overlap across all 96 requests. Request bodies matched the one-stream concurrent runs in the same order. Output lengths varied, and throughput differed by −1.0% on short prompts and +0.8% on long prompts.

| Input tokens | Requests | Mean output tokens | Output tok/s | TTFT p50 / p95 (ms) | Latency p50 / p95 (s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 279 | 64 | 118.2 | 222.5 | 66 / 67 | 0.56 / 0.62 |
| 2,071 | 32 | 110.7 | 132.9 | 390 / 391 | 0.86 / 0.97 |

### Concurrent profile

| Input tokens | MTP | Streams | Requests | Mean output tokens | Output tok/s | TTFT p50 / p95 (ms) | Latency p50 / p95 (s) |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 279 | Auto | 1 | 64 | 113.5 | 224.7 | 65 / 66 | 0.55 / 0.62 |
| 279 | Auto | 2 | 64 | 115.3 | 224.0 | 608 / 679 | 1.08 / 1.19 |
| 279 | Auto | 4 | 64 | 116.6 | 223.7 | 1,695 / 1,815 | 2.16 / 2.33 |
| 279 | Auto | 8 | 64 | 117.8 | 223.8 | 3,779 / 3,989 | 4.22 / 4.47 |
| 279 | Off | 1 | 64 | 114.6 | 150.1 | 66 / 67 | 0.84 / 0.84 |
| 2,071 | Auto | 1 | 32 | 109.0 | 131.8 | 388 / 390 | 0.87 / 0.95 |
| 2,071 | Auto | 4 | 32 | 115.6 | 135.6 | 2,957 / 3,117 | 3.39 / 3.61 |

**Speculative decoding improved single-stream throughput by 49.7%** on the same 64 short prompts. Adaptive multi-token prediction (MTP) reduced median inter-token latency from 6.11 to 3.92 ms with little change in TTFT. The engine accepted 57.0% of draft tokens across the short sweep. With `use_speculative_decode=false`, the draft counter stayed unchanged.

Longer prompts increased single-stream median TTFT by 323 ms. Median inter-token latency barely changed, from 3.92 to 3.94 ms. The longer prompts spent more time in prefill. The four-stream run also generated longer answers on average, spreading prefill time across more output tokens.

## Method

- Engine `b45135d`, `Qwen4-35B-A3B-EXL3-v3-16GB`, RX 9070 XT 16 GB, Core Ultra 5 230F, 22 GiB RAM, HIP 7.16.26385. Each profile used a fresh server with a 327,680-token context, HIP graphs, batched prefill and synchronous Engram preload. Vision, reasoning and prefix reuse were off.
- [GuideLLM](https://github.com/vllm-project/guidellm) 0.9.0 ran locally against streaming `/v1/chat/completions`. Both profiles excluded eight warmup requests. Each row represents one run. Treat p95 as descriptive given the sample sizes.
- Synthetic text targets were 256 or 2,048 input tokens and up to 128 output tokens. The table uses server-reported counts including chat formatting. The server allows early stops. GuideLLM and sampling seeds were 42. Temperature was 0.7, top-p 0.8, top-k 20 and presence penalty 1.5.
- Time to first token (TTFT) includes queueing and prefill. Latency covers the full response. Throughput divides all generated tokens by elapsed benchmark time. The [five-task CLI evaluation](README.md#live-generation) measures decode alone on different prompts. These synthetic tests measure serving performance only.

## Reproduce

Build the server and set `MODEL_DIR` to the local checkpoint directory in both shells. Start a dedicated server in the first shell.

```bash
QWEN4_ENGRAM_RAM=sync ./build/qwen4_server --load-weights \
  --model-dir "$MODEL_DIR" --model-name "$(basename "$MODEL_DIR")" \
  --ctx 327680 --no-vision --no-prefix-cache --effort off \
  --host 127.0.0.1 --port 18081
```

In the second shell, run the [benchmark script](../scripts/bench_guidellm.py) from the repository root. Choose a fresh output directory for each run.

```bash
uv venv --python 3.12 build/guidellm-env
uv pip install --python build/guidellm-env/bin/python --torch-backend cpu \
  'guidellm[perf]==0.9.0' 'transformers==5.27.1' 'faker==40.69.0'
source build/guidellm-env/bin/activate
python scripts/bench_guidellm.py "$MODEL_DIR" build/guidellm-run
```

For the sequential baseline, restart the server with the same flags and run the synchronous profile.

```bash
python scripts/bench_guidellm.py "$MODEL_DIR" build/guidellm-sync --profile synchronous
```

Each workload directory contains GuideLLM JSON, CSV and HTML reports and server metrics before and after the run. The runner checks streaming request and completion token totals against `/v1/metrics` before writing `summary.csv`. Stop the server after benchmarking to release the GPU.
