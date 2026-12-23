# Qwen4-HIP Benchmarks on AMD Radeon RX 9070 XT

Single-source benchmark report for `qwen4_server` on **AMD Radeon RX 9070 XT 16 GB (`gfx1201`)**. Core decode, prefill sweep, context scaling, VRAM, agent reuse, context-limit branching, and Vision/ROCm 10.2 feature metrics are freshly measured on **ROCm 10.2.0** (`05fb4a9`); historical reference suites (`LongBench v2`, `GuideLLM`, `OMP tool paths`, and `startup`) retain their checked-in ROCm 10.1 measurements for continuity.

## Test System & Summary

| Component | Specification |
| :--- | :--- |
| **GPU** | AMD Radeon RX 9070 XT (`gfx1201`, RDNA 4, 64 CUs / 32 WGPs, 15.92 GiB GDDR6, 640 GB/s) |
| **CPU / Host RAM** | Intel Core Ultra 5 230F (10C) · 22 GiB system RAM |
| **NVMe Storage** | Samsung SSD 990 EVO Plus 2 TB NVMe (`9.83 GiB` Trellis Engram, `O_DIRECT` RAM preload) |
| **OS / Software** | Ubuntu 26.04.1 LTS (`x86_64`, Linux `7.0.0-56-generic`) · **ROCm 10.2.0 (`HIP 7.17.26434`, `hipBLASLt 1.5.0`, `rocBLAS 5.8.0`, `rocPRIM 4.8.0`, `rocJPEG 1.13.0`)** · AMD Clang 24 |
| **Checkpoints** | [`Qwen4-35B-A3B-EXL3-v3-16GB`](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-16GB) (`2.5 bpw` `mul1`) & [`Cyber-Frost-35B-EXL3-v2-16GB`](https://huggingface.co/Mia-AiLab/Cyber-Frost-35B-EXL3-v2-16GB) |

| Benchmark | Baseline (`b45135d`) | Current (ROCm 10.2) | Change |
| :--- | ---: | ---: | ---: |
| Qwen4 v3 live decode, sampled / greedy (`--eval`) | 344.1 / 343.6 tok/s | **351.4 / 346.3 tok/s** | **+2.1% / +0.8%** |
| Cyber-Frost v2 live decode, sampled / greedy (`--eval`) | 344.0 / 346.6 tok/s | **345.0 / 349.7 tok/s** | **+0.3% / +0.9%** |
| 33,738-token cold HTTP prefill (`Vision`, 8 slots) | 7,663 ms (4,403 tok/s) | **6,294 ms (5,360 tok/s)** | **+21.7%** |
| 327,440-token cold HTTP prefill (320K limit, `Vision`) | 69.19 s (ROCm 10.1) | **62.86 s (5,209 tok/s)** | **+10.1% (−6.33 s)** |
| 1-token warm extension at 33,738 tokens | 8.98 ms | **9.78 ms** | flat |
| 128K shared-repo new question TTFT (warm cache) | 27.9 s | **0.55–0.59 s** | **47–51× faster** |
| Concurrent serving, 4 short streams (GuideLLM) | 226.7 tok/s · 1,680 ms TTFT | **322.5 tok/s · 72.9 ms TTFT** | **+42.3% · 23× TTFT** |
| Interleaved agent branches, alternating turns | 831.9 ms TTFT | **40.4 ms TTFT** | **21× faster** |
| Vision ViT 256×256 layer-streamed / 2048×1536 JPEG | 44.69 ms / 120.21 ms | **31.84 ms / 5.31 ms** | **1.40× / 22.6×** |
| OMP read-tool path accuracy (`high` / `low` / `off`) | 227 / 218 / 230 of 256 | **256 / 254 / 255 of 256** | **+11.3 / +14.1 / +9.8 pp** |
| Free VRAM at 320K (`Vision`, `batch=1` / `batch=4`) | 1.42 GiB / — | **1.28 GiB / 1.03 GiB** | +0.04 GiB vs ROCm 10.1 |

---

## 1. Single-Stream Decode & Quantization Fidelity

![Live speculative decode throughput and 8K-320K cold prefill scaling](figures/01_overview_decode_and_prefill.png)

### Live Speculative Decode (`--eval`, 320K context)

Each row reports the median of three fresh processes running the built-in five-task evaluation suite with `QWEN4_ENGRAM_RAM=sync`, `--no-vision`, and prefix reuse disabled (`data`: [live-decode.csv](data/live-decode.csv)). Decode throughput excludes prefill and the first token. All current runs produced 100% deterministic token counts and acceptance across launches (`100.0%` Engram RAM hit rate, `0` NVMe reads).

| Model & Mode | Baseline (`b45135d`) | Current (ROCm 10.2) | Gain | Range (3 runs) | Acceptance | 47-tok Algebra TTFT |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: |
| Qwen4 v3 · Sampled | 344.1 tok/s | **351.4 tok/s** | **+2.1%** | 351.1–351.6 | 84.4% | 31.5 ms |
| Qwen4 v3 · Greedy | 343.6 tok/s | **346.3 tok/s** | **+0.8%** | 346.2–346.5 | 82.1% | 31.4 ms |
| Cyber-Frost v2 · Sampled | 344.0 tok/s | **345.0 tok/s** | **+0.3%** | 345.0–345.1 | 83.6% | 31.5 ms |
| Cyber-Frost v2 · Greedy | 346.6 tok/s | **349.7 tok/s** | **+0.9%** | 349.6–349.9 | 83.8% | 31.5 ms |

Speedups over `b45135d` come from specializing single-token routed experts in speculative verification batches (`moe_grouped.hip`), sampling MTP shortlist drafts directly from the selected 128 blocks, unifying split-K reduction order (`exl3_gemv.hip`), and separating variable-length speculative RNG draws (`sampling.hip`).

### Quantization Fidelity & Reference Quality

Reference fidelity and competition suite numbers ([quality-fidelity.json](data/quality-fidelity.json)):

- **Upstream BF16 Fidelity (`128,946` held-out tokens):**
  - `Qwen4-35B-A3B-EXL3-v3-16GB` (`2.5 bpw`, `12.03 GiB` GPU weights): **0.03576 KL**, **94.49% Top-1 agreement**, **1.9850 vs. 1.9880 BF16 PPL**.
  - `Cyber-Frost-35B-EXL3-v2-16GB`: **0.0320 KL**, **94.14% Top-1 agreement**.
- **Competition Suite Reference (`xhigh` reasoning, EXL3 v1 baseline):** **90.0%** AIME 2025, **86.0%** GPQA Diamond, **63.3%** LiveCodeBench v6.

---

## 2. Long-Context Prefill, Context Scaling & VRAM Budget

![Context scaling from 4K to 320K and 320K VRAM headroom across serving modes](figures/02_context_scaling_and_vram.png)

### HTTP Cold Prefill & 1-Token Warm Extension

Measured via `scripts/bench_prefix_cache.py` on Qwen4 v3 with Vision enabled and 8 prefix-cache slots ([prefill-sweep.csv](data/prefill-sweep.csv)). Doubling prefill chunks from 512 → 2,048 rows, widening routed MoE prefill tiles to 64 rows, batching 96 QSA indexer queries, and accelerating 2,048-row Hyper-Connection down-projections with ROCm 10.2 `hipBLASLt 1.5.0` INT8 TN Origami (`QWEN4_HC_ORIGAMI=1`) cut cold prefill latency across every multi-kilotoken prompt:

| Prompt Tokens | Cold TTFT (`b45135d`) | Cold TTFT (Current) | Effective Prefill (Current) | Gain | 1-Token Warm Extension |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4,282 | 970.4 ms | **817.6 ms** | 5,237 tok/s | +18.7% | 11.20 ms |
| 8,281 | 1,890.7 ms | **1,503.2 ms** | 5,509 tok/s | +25.8% | 10.97 ms |
| 16,737 | 3,814.1 ms | **3,235.9 ms** | 5,172 tok/s | +17.9% | 10.67 ms |
| 33,738 | 7,662.7 ms | **6,294.3 ms** | **5,360 tok/s** | **+21.7%** | **9.78 ms** |

### 8K–320K LongBench v2 Sweep & Shared-Repository Question Reuse

Across 84 matched cold prompts spanning 8K to 320K (code repository QA & literary QA, `off`/`high`/`xhigh`, [longbench-cold-baseline.jsonl](data/longbench-cold-baseline.jsonl) vs. [longbench-cold-current.jsonl](data/longbench-cold-current.jsonl)), upgrading prefill from 1,024 to 2,048 rows and QSA indexing from 32 to 96 queries improved median paired cold prefill by **+7.9%** (range +6.7% to +9.6%):

| Input Budget | Effective Prefill (1024 → 2048 rows) | First Streamed Delta |
| ---: | ---: | ---: |
| 8K | 4,838 → **5,209 tok/s** | 1.70 → **1.58 s** |
| 32K | 4,796 → **5,177 tok/s** | 6.85 → **6.34 s** |
| 128K | 4,708 → **5,083 tok/s** | 27.87 → **25.81 s** |
| 256K | 4,602 → **4,983 tok/s** | 57.01 → **52.65 s** |
| 320K | 4,561 → **4,935 tok/s** | 71.78 → **66.34 s** |

When a follow-up prompt asks a **different question on the same long repository** ([longbench-reuse-baseline.jsonl](data/longbench-reuse-baseline.jsonl) vs. [longbench-reuse-current.jsonl](data/longbench-reuse-current.jsonl)), preserving one interior chunk checkpoint inside the long user message eliminates re-prefilling the shared source tree:

| Source Tokens | Client | Prefilled Tokens (Before → After) | Cached | Engine First-Token Latency | Speedup |
| ---: | :--- | ---: | ---: | ---: | ---: |
| 32K | OMP | 33,289 → **2,569** | 93.3% | 6.90 → **0.53 s** | **13.0×** |
| 32K | DSH | 33,368 → **2,650** | 92.6% | 6.96 → **0.57 s** | **12.1×** |
| 128K | OMP | 131,592 → **2,566** | 98.1% | 27.86 → **0.55 s** | **50.7×** |
| 128K | DSH | 131,667 → **2,645** | 98.0% | 27.95 → **0.59 s** | **47.2×** |

### Fixed-Position 4K–320K Scaling & 16 GB VRAM Headroom

Fixed-position HIP Graph microbenchmark timed 5 tokens before the allocated context cap (`--no-vision`, [context-scaling.csv](data/context-scaling.csv)):

| Context Window | M=1 Decode | MTP Draft | M=4 Verify | K=3 Step Total | Free VRAM (`--no-vision`) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4K | 158.9 tok/s (6.29 ms) | 0.39 ms | 7.50 ms | 8.66 ms | 3.40 GiB |
| 16K | 158.0 tok/s (6.33 ms) | 0.39 ms | 7.52 ms | 8.68 ms | 3.29 GiB |
| 32K | 157.9 tok/s (6.33 ms) | 0.39 ms | 7.51 ms | 8.67 ms | 3.20 GiB |
| 64K | 157.3 tok/s (6.36 ms) | 0.39 ms | 7.54 ms | 8.71 ms | 3.00 GiB |
| 128K | 155.0 tok/s (6.45 ms) | 0.40 ms | 7.60 ms | 8.79 ms | 2.59 GiB |
| 256K | 152.0 tok/s (6.58 ms) | 0.41 ms | 7.74 ms | 8.96 ms | 1.77 GiB |
| 320K | 150.6 tok/s (6.64 ms) | 0.42 ms | 7.79 ms | 9.04 ms | 1.37 GiB |

At the full **327,680-token** allocation on 15.92 GiB GDDR6 ([vram-modes.csv](data/vram-modes.csv)):

| Serving Configuration (320K Context) | Loaded VRAM Used | Free After Load | Free During Layer-Streamed Vision |
| :--- | ---: | ---: | ---: |
| Text-only (`--no-vision`, `batch=1`) | 14.55 GiB | **1.37 GiB** | — |
| Vision enabled (`batch=1`, default) | 14.64 GiB | **1.28 GiB** | **~1.22 GiB** (58.5 MiB transient) |
| Vision + `--continuous-batch 4` | 14.89 GiB | **1.03 GiB** | **~0.97 GiB** (58.5 MiB transient) |

Migrating the Vision encoder from `rocBLAS` to direct `hipBLASLt 1.5.0` recovered ~30–40 MiB of loaded VRAM headroom (`1.24 → 1.28 GiB` at `batch=1`, `1.00 → 1.03 GiB` at `batch=4`). All three modes leave comfortable headroom on 16 GiB cards.

---

## 3. Concurrent HTTP Serving (GuideLLM Continuous Batching)

![GuideLLM continuous batching throughput and p95 latency](figures/03_concurrent_serving.png)

Measured on the standalone server using **GuideLLM 0.9.0** against streaming `/v1/chat/completions` (`--no-vision --no-prefix-cache --effort off`, seed 42, 128-token output cap, 64 short / 32 long requests per level, [guidellm-batching.csv](data/guidellm-batching.csv)). All **768 measured requests** completed with zero errors and exact token agreement against `/v1/metrics`.

| Mean Input | Streams | Throughput (`batch=1` → `4`) | Median TTFT (`batch=1` → `4`) | Median ITL (`batch=1` → `4`) | p95 Completion (`batch=1` → `4`) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 279 tok | 1 | 226.6 → 226.2 tok/s | 65.2 → 65.8 ms | 3.89 → 3.89 ms | 0.63 → 0.63 s |
| 279 tok | 2 | 226.8 → 230.2 tok/s | 614.7 → **70.4 ms** | 3.90 → 7.94 ms | 1.18 → **1.14 s** |
| 279 tok | 4 | 226.7 → **322.5 tok/s (+42.3%)** | 1,680.2 → **72.9 ms** | 3.90 → 11.42 ms | 2.27 → **1.66 s** |
| 279 tok | 8 | 226.6 → **323.4 tok/s (+42.7%)** | 3,845.9 → **1,531.8 ms** | 3.90 → 11.47 ms | 4.50 → **3.24 s** |
| 2,071 tok | 1 | 145.1 → 144.9 tok/s | 327.7 → 328.5 ms | 3.98 → 3.98 ms | 0.87 → 0.87 s |
| 2,071 tok | 4 | 145.4 → **173.1 tok/s (+19.1%)** | 2,663.5 → **336.3 ms** | 3.98 → 18.55 ms | 3.30 → 3.33 s |

- **Speculative decoding control (`batch=1`, 1 stream, 279 tok):** Disabling MTP (`use_speculative_decode=false`) reduced throughput from **226.6 to 149.9 tok/s** (**+51.1%** gain from adaptive MTP), raising median ITL from 3.89 to 6.11 ms.
- **Batching trade-off:** `--continuous-batch 4` dramatically cuts queueing TTFT and boosts aggregate throughput (+42% on 4 short streams, +19% on 4 long streams) while keeping single-stream latency unchanged (lone requests still use MTP speculative decoding). Once a second request joins, grouped decode trades per-stream ITL (3.9 → 11.4 ms) for shared weight bandwidth; keep `--continuous-batch 1` for single-tenant lowest per-stream latency.

---

## 4. Agent Workloads: Prefix Reuse, Tokenization & Startup

![Interleaved agent TTFT and OMP read-tool path accuracy](figures/04_agent_reuse_and_accuracy.png)

### Interleaved Branches & Long Chat Histories

`scripts/bench_agent_latency.py` alternates two coding branches sharing the same tool schema, then sends a cold 48-turn history and follow-up ([agent-interleaved.csv](data/agent-interleaved.csv)). Fixing prefix eviction (recent-window protection for fresh turns), bounding chat checkpoints, and matching Qwen4's native tokenizer cut alternating TTFT by **21×**:

| Request Pattern | Baseline (`b45135d`, 2 slots) | Current (8 slots) | Cached / Total Tokens |
| :--- | ---: | ---: | ---: |
| First branch (cold) | 756.5 ms | **495.7 ms** | 0 / 2,684 (was 2,913) |
| Second branch (shared tools) | 744.4 ms | **179.7 ms** | 2,033 / 2,684 |
| Median of next 4 alternating calls | 831.9 ms | **40.4 ms** | 2,666 / 2,708–2,732 |
| Cold 48-turn history (1,364 tok) | 2,960.5 ms | **260.4 ms** | 3 snapshots (was 99) |
| History follow-up | 51.2 ms | **29.5 ms** | 1,346 / 1,381 |

### Tokenizer Parity & Tool-Path Accuracy

Aligning the native pre-tokenizer and `ignore_merges` handling with Hugging Face `tokenizers` 0.23.3 matched **257,531** vocabulary/code/contraction inputs plus **26,277** multilingual/path cases bit-for-bit (e.g., `only.txt` now encodes as 2 tokens instead of 3, `lib/foo_bar.cpp` as 4 instead of 7). On `scripts/bench_omp_tool_paths.py` (16 file paths × 16 seeds = 256 trials per effort, [agent-tool-paths.csv](data/agent-tool-paths.csv)):

| Reasoning Effort | Correct (`b45135d` → Current) | Median Engine Latency (`b45135d` → Current) |
| :--- | ---: | ---: |
| `high` | 227/256 (88.7%) → **256/256 (100.0%)** | 235 → **189 ms** |
| `low` | 218/256 (85.2%) → **254/256 (99.2%)** | 224 → **181 ms** |
| `off` | 230/256 (89.8%) → **255/256 (99.6%)** | 149 → **88 ms** |

### Near-Limit Context Branching, Cold Startup & Scoped Lease Reuse

- **Branching at 320K (`scripts/bench_agent_context.py`, [agent-context-limit.csv](data/agent-context-limit.csv)):** After a 327,440-token prompt (**62.86 s** cold at **5,209 tok/s**, 6.33 s / **+10.1%** faster than 69.19 s on ROCm 10.1; 32K prompt: **5.99 s** vs 6.59 s, **+10.0%**), three 327,658-token branches each reused 327,443 tokens via CoW page recycling and reached first output in **95.0–95.7 ms**, followed by a clean cold recovery request.
- **Cold worker startup ([agent-startup.csv](data/agent-startup.csv)):** Overlapping tokenizer load with HIP init, unmapping uploaded shards, and asynchronous Engram preload reduced median launch-to-ready time from **8.41 s to 5.55 s** and estimated launch-to-first-token from **9.44 s to 6.49 s**.

---

## 5. ROCm 10.2 Vision & Hardware Acceleration

Measured on `gfx1201` with ROCm 10.2.0 (`hipBLASLt 1.5.0`, `rocJPEG 1.13.0`, [rocm102-features.csv](data/rocm102-features.csv)):

| Operation | Before (ROCm 10.1 / CPU) | ROCm 10.2 | Speedup | Implementation |
| :--- | ---: | ---: | ---: | :--- |
| Vision ViT cold encode (`128×128` PNG, first call) | 446.00 ms | **319.96 ms** | **1.39×** | `hipBLASLt 1.5.0` fused `BIAS+Res` / `GELU_BIAS` + plan cache |
| Vision ViT warm encode (`128×128` pJPEG) | 29.95 ms | **24.00 ms** | **1.25×** | 81 fewer kernel launches/image, bit-exact stream vs whole-tower |
| Vision ViT `256×256` (64 tok, layer-streamed) | 44.69 ms | **31.84 ms** | **1.40×** | 58.52 MiB transient VRAM (`max_abs=0.000000`, `cos=1.0000000`) |
| Vision ViT `1024×768` (768 tok, layer-streamed) | 435.06 ms | **425.63 ms** | **1.02×** | 58.52 MiB transient VRAM (`max_abs=0.000000`, `cos=1.0000000`) |
| `HC_down` prefill `M=2048` (`[2048×8192×256]`) | 0.360 ms | **0.110 ms** | **3.28×** | `hipBLASLt 1.5.0` INT8 TN Origami + fused SiLU dequant (`0` extra VRAM) |
| `2048×1536` Baseline JPEG decode | 120.21 ms | **5.31 ms** | **22.6×** | `rocJPEG 1.13.0` VCN hardware decode + `rocJpegGetDecoderCaps` |

---

## 6. Reproduce

### Offline Validation & Figure Generation (No GPU Required)

```bash
uv run scripts/plot_benchmarks.py
python3 tests/test_longbench.py
```

### Live GPU Benchmarks (Standalone `qwen4_server`)

Set `MODEL_DIR` to the local `Qwen4-35B-A3B-EXL3-v3-16GB` checkpoint:

```bash
# 1. Live decode evaluation (run 3x each for medians)
QWEN4_ENGRAM_RAM=sync ./build/qwen4_server --load-weights --model-dir "$MODEL_DIR" \
  --ctx 327680 --no-vision --prefix-cache-slots 8 --eval
QWEN4_ENGRAM_RAM=sync ./build/qwen4_server --load-weights --model-dir "$MODEL_DIR" \
  --ctx 327680 --no-vision --prefix-cache-slots 8 --eval --greedy

# 2. Fixed-position 4K..320K microbenchmark & 320K Vision VRAM check
for ctx in 4096 16384 32768 65536 131072 262144 327680; do
  QWEN4_ENGRAM_RAM=sync ./build/qwen4_server --load-weights --model-dir "$MODEL_DIR" \
    --ctx "$ctx" --no-vision --benchmark
done
QWEN4_ENGRAM_RAM=sync ./build/qwen4_server --load-weights --model-dir "$MODEL_DIR" \
  --ctx 327680 --continuous-batch 4 --multimodal-benchmark

# 3. Prefix-cache sweep & agent workloads (start server in shell 1, run scripts in shell 2)
QWEN4_ENGRAM_RAM=sync ./build/qwen4_server --load-weights --model-dir "$MODEL_DIR" \
  --model-name qwen4 --ctx 327680 --prefix-cache-slots 8 --host 127.0.0.1 --port 18091

python3 scripts/bench_prefix_cache.py --port 18091
python3 scripts/bench_agent_latency.py --port 18091
python3 scripts/bench_agent_context.py --port 18091

# 4. Concurrent serving with GuideLLM 0.9.0 (--continuous-batch 1 and 4)
QWEN4_ENGRAM_RAM=sync ./build/qwen4_server --load-weights --model-dir "$MODEL_DIR" \
  --model-name "$(basename "$MODEL_DIR")" --ctx 327680 --no-vision --no-prefix-cache \
  --effort off --continuous-batch 4 --host 127.0.0.1 --port 18081

python scripts/bench_guidellm.py "$MODEL_DIR" build/guidellm-batch4 --target http://127.0.0.1:18081
```
