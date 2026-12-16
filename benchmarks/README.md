# Inference Speed & Quality Benchmarks

## RX 9070 XT EXL3 v3 / v2 inference update

These measurements compare engine `300fae4` running `Qwen4-35B-A3B-EXL3-v3-16GB` (`2.5 bpw` `mul1`, INT8 Hyper-Connections, and 100% RAM-resident GPU-decoded trellis Engram) against the previously published `2ccdff6` release running `Qwen4-35B-A3B-EXL3-16GB` (`2.67 bpw` `mcg` + `38.15 GiB` NVMe BF16 `engram.bin`) on the same RX 9070 XT with the default 327,680-token context allocation. Each figure is the median of three separate processes with prefix reuse disabled. Decode throughput excludes prefill and the first generated token of each prompt.

| Metric | Prior (`2ccdff6`, EXL3 v1) | Current (`300fae4`, EXL3 v3) | Change |
| --- | ---: | ---: | ---: |
| Greedy decode | 267.5 tok/s | **307.2 tok/s** | **+14.8%** |
| Sampled decode | 261.2 tok/s | **306.1 tok/s** | **+17.2%** |
| Greedy draft acceptance | 83.4% | 82.5% | −0.9 points |
| Sampled draft acceptance | 81.3% | **84.2%** | **+2.9 points** |
| Time to first token, 47-token algebra prompt, greedy | 52.8 ms | **38.5 ms** | **−27.1%** |
| Raw single-token decode (4K / 320K) | 138.5 / 124.9 tok/s | **164.2 / 141.5 tok/s** | **+18.6% / +13.3%** |
| Free VRAM at 320K (Vision ON, post-HTTP sweep) | 1.05 GiB | **1.49 GiB** | **+0.44 GiB** |
| Checkpoint disk footprint (incl. Engram/MTP/Vision) | ~52 GiB (with 38.15 GiB `engram.bin`) | **23.56 GiB** (`9.83 GiB` trellis Engram) | **−55%** |

Across the three runs, `Qwen4-35B-A3B-EXL3-v3-16GB` ranged from `307.0` to `307.3 tok/s` greedy and `306.0` to `308.3 tok/s` sampled, with `100.0%` Engram RAM hits and `0` NVMe reads in every run. `Cyber-Frost-35B-EXL3-v2-16GB` (with the lossless `4 bpw` `mul1` Qwen4-v3 MTP override replacing its 1-step fine-tuned draft head) reached **309.0 tok/s** greedy (`308.9–309.1`) and **305.6 tok/s** sampled (`305.2–305.9`).

The [measurement file](inference.json) contains the individual runs used in the charts. The [plotting script](../scripts/plot_benchmarks.py) regenerates six 2400 × 1350 PNGs. Sections 1–4 use the fresh `300fae4` performance and verification results, Section 5 retains the historical v1 competition suites, and Section 6 presents the upstream EXL3 v3 / v2 BF16 fidelity data alongside the historical 50-task effort suite.

## Testbed & Reproducibility Profile

| Component | Exact Specification |
| :--- | :--- |
| **GPU** | AMD Radeon RX 9070 XT (`gfx1201`, RDNA 4, 64 CUs / 32 WGPs, 15.92 GiB GDDR6, 640 GB/s) |
| **CPU / Host RAM** | Intel Core Ultra 5 230F (10C) · 22 GiB system RAM (`14.33 GiB` steady-state server RSS) |
| **NVMe Storage** | Samsung SSD 990 EVO Plus 2 TB NVMe (`9.83 GiB` `ngram_embedding.safetensors`, `1.84 s` `O_DIRECT` preload at `5.74 GB/s`) |
| **OS / Kernel** | Linux `7.0.0-44-generic` (`x86_64`) |
| **ROCm / Compiler** | **ROCm 10.1.0 (`HIP 7.16.26385`)** · AMD Clang `24.0.0` |
| **Checkpoints** | [`Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-16GB`](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-16GB) (`2.5 bpw` `mul1`, `12.03 GiB` GPU weights) & [`Mia-AiLab/Cyber-Frost-35B-EXL3-v2-16GB`](https://huggingface.co/Mia-AiLab/Cyber-Frost-35B-EXL3-v2-16GB) (`+ 4 bpw` `mul1` Qwen4-v3 MTP) |
| **Engine** | `300fae4` with `mul1`/`mcg` EXL3, INT8 HC, GPU trellis Engram (100% RAM-resident), INT4 paged KV, adaptive MTP partial commits, and grouped WMMA prefill |

## 1. Speed and quality overview

![Qwen4 EXL3 v3 live throughput and historical quality results](01_hero_speed_and_quality.png)

The five-prompt evaluation runs one request at a time with prefix reuse disabled. Moving from `2ccdff6` (`EXL3 v1`) to `300fae4` (`EXL3 v3` + INT8 Hyper-Connections + 100% RAM-resident GPU-decoded trellis Engram) lifted live throughput by **+14.8%** greedy (`267.5 → 307.2 tok/s`) and **+17.2%** sampled (`261.2 → 306.1 tok/s`), while cutting 47-token algebra TTFT from `52.8 ms` to `38.5 ms` (`−27.1%`).

## 2. Context length, prefill and time to first token

![Context scaling for raw and projected decode, HTTP prefill and cached latency](02_speed_context_and_prefill.png)

### 2.1 Decode and VRAM sweep

For each row, `QWEN4_ENGRAM_RAM=sync ./build/qwen4_server --load-weights --no-vision --benchmark --ctx <N>` waits for the `~1.8 s` Engram RAM preload to complete and places the decode step five tokens before the end of the allocated window. Raw decode, draft, and verification latencies are measured. The three-token step time combines three draft calls and one four-row verification batch. The last three columns project throughput under fixed conditional acceptance rates.

| Context | Free VRAM | Raw decode | Raw time | Draft | Verify 4 | Step | 70% | 80% | 100% |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4K | 3.74 GiB | 164.2 tok/s | 6.09 ms | 0.80 ms | 7.09 ms | 9.49 ms | 267.0 tok/s | 311.2 tok/s | 421.6 tok/s |
| 16K | 3.63 GiB | 162.0 tok/s | 6.17 ms | 0.81 ms | 7.12 ms | 9.54 ms | 265.5 tok/s | 309.4 tok/s | 419.2 tok/s |
| 32K | 3.54 GiB | 160.8 tok/s | 6.22 ms | 0.81 ms | 7.19 ms | 9.63 ms | 263.2 tok/s | 306.7 tok/s | 415.6 tok/s |
| 64K | 3.34 GiB | 158.1 tok/s | 6.32 ms | 0.82 ms | 7.34 ms | 9.81 ms | 258.3 tok/s | 301.1 tok/s | 407.9 tok/s |
| 128K | 2.93 GiB | 153.2 tok/s | 6.53 ms | 0.84 ms | 7.64 ms | 10.15 ms | 249.5 tok/s | 290.7 tok/s | 393.9 tok/s |
| 256K | 2.12 GiB | 145.1 tok/s | 6.89 ms | 0.87 ms | 8.16 ms | 10.77 ms | 235.1 tok/s | 274.0 tok/s | 371.2 tok/s |
| 320K | 1.71 GiB | 141.5 tok/s | 7.07 ms | 0.89 ms | 8.42 ms | 11.08 ms | 228.7 tok/s | 266.5 tok/s | 361.1 tok/s |

Raw throughput declines `13.8%` over the 80-fold context increase (`164.2 → 141.5 tok/s`), remaining **+13.3% faster at 320K** than the prior `2ccdff6` baseline (`124.9 tok/s`). Thirty layers retain fixed-size DeltaNet state. Above 2K tokens, the ten full-attention layers use QSA to select the top 512 compressed blocks.

### 2.2 HTTP prompt processing

The [prefix-cache benchmark](../scripts/bench_prefix_cache.py) uses `POST /v1/completions` against a fresh server with the 320K window and vision enabled (after the `1.84 s` background Engram preload completes). It warms the engine once, then sends seven synthetic technical reports. Each pair consists of one uncached prompt and a follow-up with one additional token. The results use server timings and exclude network latency. Cold prefill throughput divides the prompt token count by time to first token (TTFT).

| Prompt tokens | Cold prefill | Cold TTFT | Cached TTFT | Cold / cached | Cold decode |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 504 | 5,203.5 tok/s | 96.86 ms | 10.83 ms | 8.9× | 250.3 tok/s |
| 1,036 | 4,650.2 tok/s | 222.79 ms | 10.83 ms | 20.6× | 239.4 tok/s |
| 2,104 | 4,742.4 tok/s | 443.65 ms | 10.79 ms | 41.1× | 238.8 tok/s |
| 4,282 | 4,082.9 tok/s | 1,048.76 ms | 10.72 ms | 97.9× | 249.8 tok/s |
| 8,281 | 4,035.5 tok/s | 2,052.03 ms | 10.66 ms | 192.4× | 258.0 tok/s |
| 16,737 | 4,051.1 tok/s | 4,131.44 ms | 10.09 ms | 409.6× | 213.5 tok/s |
| 33,738 | 4,049.8 tok/s | 8,330.70 ms | 8.61 ms | 967.4× | 228.5 tok/s |

All seven follow-ups hit Tier 1 snapshots, reusing **66,682** prompt tokens. The server reported an average restore time of **0.034 ms** and **100.0%** Engram RAM hits (`1,114,944 / 1,114,944` lookups, `0` NVMe reads) across the sweep. Sampling used temperature `0.7`, top-p `0.8`, top-k `20`, and presence penalty `1.5`, with a 96-token output limit.

## 3. Live workloads and speculative decoding

![Live workload throughput, fixed-depth projections and measured step times](03_speed_workloads_and_speculative.png)

### 3.1 Five-task evaluation

Each cell gives median decode throughput and median draft acceptance over three fresh processes with `QWEN4_ENGRAM_RAM=sync` and `--no-vision --eval --ctx 327680`. Overall figures use the per-run `EVAL SUMMARY`, which accounts for each task's generated token count and decode time.

| Task | Qwen4 v3 greedy | Qwen4 v3 sampled | Cyber-Frost v2 greedy | Cyber-Frost v2 sampled |
| :--- | ---: | ---: | ---: | ---: |
| Factual QA | 226.7 tok/s (60.0%) | 249.9 tok/s (71.4%) | 238.4 tok/s (69.2%) | 234.9 tok/s (69.2%) |
| Multi-step math | 313.3 tok/s (84.5%) | 290.9 tok/s (79.7%) | 329.6 tok/s (90.3%) | 328.1 tok/s (93.8%) |
| Python code | 290.8 tok/s (76.3%) | 289.0 tok/s (77.9%) | 279.7 tok/s (71.4%) | 278.6 tok/s (72.5%) |
| XML tool call | 327.5 tok/s (96.7%) | 322.4 tok/s (96.7%) | 353.4 tok/s (100.0%) | 348.2 tok/s (100.0%) |
| Algebra (low effort) | 333.4 tok/s (89.7%) | 341.3 tok/s (94.1%) | 343.2 tok/s (92.0%) | 333.7 tok/s (91.4%) |
| **Overall** | **307.2 tok/s (82.5%)** | **306.1 tok/s (84.2%)** | **309.0 tok/s (82.1%)** | **305.6 tok/s (83.0%)** |

Run-to-run spread was tight across all four modes: Qwen4 v3 `307.0–307.3` greedy and `306.0–308.3` sampled; Cyber-Frost v2 `308.9–309.1` greedy and `305.2–305.9` sampled.

### 3.2 Step cost at 320K

At position `327,675`, raw decode took **7.07 ms** and a four-row verification batch took **8.42 ms** (`1.19×` raw decode). The benchmark estimates **11.08 ms** for three drafts (`0.89 ms` each) plus verification. At a constant conditional acceptance rate $a$, expected tokens per step are $1+a+a^2+a^3$. The live engine adapts draft depth dynamically and keeps verified prefix tokens on partial rejection.

## 4. Memory and verification

![Measured VRAM, projected FP16 use, server footprint and numerical checks](04_memory_scaling_and_specs.png)

### 4.1 Text-only VRAM after model load

The ten main attention layers and the MTP layer each store two KV heads with 256 elements for each key and value. INT4 uses 18 bytes per group of 32 elements (`6,336` bytes per token across all eleven layers), and the QSA index adds `396` bytes per token. The FP16 projection replaces only the KV payload with `22,528` bytes per token while keeping the QSA index and other allocations unchanged.

| Context | Measured used | Measured free | Projected with FP16 KV |
| ---: | ---: | ---: | ---: |
| 4,096 | 12.18 GiB | 3.74 GiB | 12.24 GiB |
| 16,384 | 12.29 GiB | 3.63 GiB | 12.54 GiB |
| 32,768 | 12.38 GiB | 3.54 GiB | 12.87 GiB |
| 65,536 | 12.58 GiB | 3.34 GiB | 13.57 GiB |
| 131,072 | 12.99 GiB | 2.93 GiB | 14.97 GiB |
| 262,144 | 13.80 GiB | 2.12 GiB | 17.75 GiB |
| 327,680 | 14.21 GiB | 1.71 GiB | 19.15 GiB |

### 4.2 Vision-enabled server & host RAM footprint

After the 15-request HTTP sweep, `/health` reported **1.49 GiB free out of 15.92 GiB** (`14.43 GiB` used — `0.44 GiB` more headroom than the prior `2ccdff6` v1 release). The allocated 320K window accounts for `1.93 GiB` of INT4 KV and `0.12 GiB` of QSA index storage; weights, scratch buffers, and runtime allocations account for the remaining `12.38 GiB`.

On the host side, releasing uploaded GPU shard pages (`MADV_DONTNEED` + `POSIX_FADV_DONTNEED`) before preloading the `9.83 GiB` trellis Engram table via `O_DIRECT` keeps steady-state server RSS at **14.33 GiB** while holding all `160,003,584` Engram rows plus the `0.83 GiB` pinned BF16 vision tower (`58.52 MiB` transient streaming VRAM) in RAM with zero OS page-cache duplication.

### 4.3 Verification for `300fae4`

All ten C++ test/benchmark binaries passed (`test_exl3_parity` verified on both `Qwen4-35B-A3B-EXL3-v3-16GB` and `Cyber-Frost-35B-EXL3-v2-16GB`):

- EXL3 `mul1` and `mcg` (`2 / 2.5 / 3 / 4 / 5 / 6 / 8 bpw`) GEMV and WMMA kernels matched reference dequantization with zero mismatches on both active checkpoints.
- Native RDNA 4 GPU trellis Engram decoding (`engram_decode_mul1_k4_fp16`) matched reference bit for bit (`max_abs=0.000000`, `rel_l2=0.000000`).
- Load-time INT8 Hyper-Connections (`HC_INT8_DOWN`, `HC_INT8_UP_FUSED`, `HC_INT8_UP_WMMA`) and all 24 partial speculative commit rejection states passed parity checks.
- Stochastic verification measured maximum total variation distance `0.0116`; QSA Top-512 selection measured maximum relative L2 error `2.652e-04`.
- Layer-streamed Vision matched whole-tower output bit for bit (`max_abs=0.000000`, `cos=1.0000000`) at `256 × 256` and `1024 × 768` (`58.52 MiB` vs `851.77 MiB`).

---

## 5. Frontier Quality Benchmarks & Test-Time Compute Scaling (Historical v1 Suite)

![Frontier Quality Benchmarks & Test-Time Compute Scaling](05_quality_frontier_efforts.png)

Section 5 preserves the competition-suite results published with the earlier **Qwen4-35B-A3B-EXL3-16GB (`550992c508`, v1)** checkpoint using the exact dynamic QSA Indexer (`--ctx 65536` for `xhigh`) and official Qwen4 sampling parameters. These long-running competition suites were not rerun for `300fae4` / EXL3 v3 (which improves held-out KL vs BF16 by `−14.3%` over v2; see Section 6):
- **`off`:** `temperature=0.7`, `top_p=0.80`, `top_k=20`, `presence_penalty=1.5` (`max_tokens=2048`)
- **`low` / `high` / `xhigh`:** `temperature=1.0`, `top_p=0.95`, `top_k=20`, `presence_penalty=0.0` (`max_tokens=6144 / 16384 / 32768`)

| Effort | Max Tokens | AIME 2025 (`30/30`) | GPQA Diamond (`50` MCQ) | LiveCodeBench v6 (`30`) | Combined (`110`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`off`** | `2,048` | `13/30` (`43.3%`) | `37/50` (`74.0%`) | `12/30` (`40.0%` · `8E/4M/0H`) | `62/110` (`56.4%`) |
| **`low`** | `6,144` | `17/30` (`56.7%`) | `40/50` (`80.0%`) | `14/30` (`46.7%` · `8E/5M/1H`) | `71/110` (`64.5%`) |
| **`high`** *(w/ QSA)* | `16,384` | `22/30` (`73.3%`) | `42/50` (`84.0%`) | `18/30` (`60.0%` · `10E/6M/2H`) | `82/110` (`74.5%`) |
| **`xhigh`** *(w/ QSA)* | `32,768` | **`27/30` (`90.0%`)** | **`43/50` (`86.0%`)** | **`19/30` (`63.3%` · `10E/7M/2H`)** | **`89/110` (`80.9%`)** |

### `xhigh` Non-Truncated Accuracy & Token Usage

| Suite (`xhigh`, `32K` budget) | Overall Score | Non-Truncated Accuracy | Truncated | Avg Think Tokens | Avg Total Tokens |
| :--- | :---: | :---: | :---: | ---: | ---: |
| **AIME 2025 (`30`)** | `27/30` (`90.0%`) | **`27/28` (`96.4%`)** | `2` | `7,774` | `8,501` |
| **GPQA Diamond (`50`)** | `43/50` (`86.0%`) | **`43/48` (`89.6%`)** | `2` | `3,499` | `3,871` |
| **LiveCodeBench v6 (`30`)** | `19/30` (`63.3%`) | **`19/25` (`76.0%`)** | `5` | `10,960` | `11,421` |

---

## 6. EXL3 v3 / v2 Quantization Fidelity vs. BF16 & Multi-Domain Suite

![EXL3 v3 / v2 Quantization Fidelity vs. BF16 & Domain Accuracy](06_quality_domains_and_quant_fidelity.png)

### 6.1 EXL3 v3 (Qwen4) & EXL3 v2 (Cyber-Frost) Pareto vs. Exact BF16

Upstream full-vocabulary teacher-forced evaluations against exact `Qwen/Qwen4-35B-A3B` BF16 (`123` held-out 4K conversations, `128,946` scored assistant tokens) and `Blackfrost-AI/Cyber-Frost-35B` BF16 (`60` held-out conversations, `59,937` scored assistant tokens):

| Tier | Routed BPW | GPU Text Weights | Total Disk | Qwen4 v3 KL ↓ | Qwen4 v3 Top-1 ↑ | Qwen4 Sparse `>2K` KL ↓ | Cyber-Frost v2 KL ↓ | Cyber-Frost v2 Top-1 ↑ |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `12GB` | `2.0` | `10.15 GiB` | `21.68 GiB` | `0.06111` | `92.73%` | `0.04193` | `0.0556` | `92.28%` |
| **`16GB` (this target)** | **`2.5`** | **`12.03 GiB`** | **`23.56 GiB`** | **`0.03576`** | **`94.49%`** | **`0.02428`** | **`0.0320`** | **`94.14%`** |
| `3.0bpw` | `3.0` | `13.90 GiB` | `25.43 GiB` | `0.02274` | `95.48%` | `0.01601` | — | — |
| `3.5bpw` | `3.5` | `15.78 GiB` | `27.31 GiB` | `0.01751` | `96.09%` | `0.01317` | — | — |
| `24GB` | `4.0` | `17.65 GiB` | `29.18 GiB` | `0.01375` | `96.65%` | `0.00954` | `0.0118` | `96.55%` |

### 6.2 11-Domain BF16 Fidelity (`Qwen4-35B-A3B-EXL3-v3-16GB`, `128,946` Scored Tokens)

| Domain | Scored Tokens | Default KL ↓ | Top-1 Agreement ↑ | Quant PPL (Drift vs. BF16) |
| :--- | ---: | ---: | ---: | ---: |
| Parallel Tool Calls | `6,109` | `0.02083` | `97.66%` | `1.3524` (`−0.88%`) |
| Code Editing | `13,420` | `0.02507` | `96.64%` | `1.6362` (`−0.16%`) |
| Mathematics | `26,820` | `0.02652` | `95.65%` | `1.5664` (`+0.06%`) |
| Multi-Step Tools | `9,423` | `0.02928` | `92.68%` | `2.0612` (`−0.68%`) |
| Code Generation | `23,425` | `0.02930` | `94.16%` | `2.1609` (`−0.03%`) |
| General Chat | `13,472` | `0.03921` | `92.73%` | `2.7442` (`+0.06%`) |
| Single Tool Calls | `5,719` | `0.03975` | `97.90%` | `1.2916` (`−0.69%`) |
| Short Chat | `6,803` | `0.05209` | `93.93%` | `2.5192` (`+1.31%`) |
| Tool Abstention | `8,586` | `0.05243` | `91.50%` | `2.5921` (`−0.01%`) |
| Agentic Coding | `5,035` | `0.05666` | `96.21%` | `1.6511` (`−4.13%`) |
| Multi-Turn Chat | `10,134` | `0.06201` | `91.56%` | `2.9625` (`+0.91%`) |
| **Overall** | **`128,946`** | **`0.03576`** (`−14.3%` vs v2) | **`94.49%`** | **`1.9850`** (`−0.15%` vs `1.9880`) |

### 6.3 50-Task Multi-Domain Effort Suite (`200` Runs, Historical v1 Suite)

| Effort | Math (`18`) | Logic (`12`) | Code (`12`) | Tool/JSON (`8`) | Overall (`50`) | Avg Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | ---: |
| **`off`** | `16/18` (`88.9%`) | `12/12` (`100.0%`) | `10/12` (`83.3%`) | `8/8` (`100.0%`) | `46/50` (`92.0%`) | `382` |
| **`low`** | `17/18` (`94.4%`) | `12/12` (`100.0%`) | `9/12` (`75.0%`) | `8/8` (`100.0%`) | `46/50` (`92.0%`) | `433` |
| **`high`** | `18/18` (`100.0%`) | `12/12` (`100.0%`) | `9/12` (`75.0%`) | `8/8` (`100.0%`) | `47/50` (`94.0%`) | `682` |
| **`xhigh`** | **`18/18` (`100.0%`)** | **`12/12` (`100.0%`)** | **`11/12` (`91.7%`)** | **`8/8` (`100.0%`)** | **`49/50` (`98.0%`)** | `672` |

---

## Reproducing measurements and charts

Set `MODEL_DIR` to the local checkpoint directory (`Qwen4-35B-A3B-EXL3-v3-16GB`). For one-shot CLI `--benchmark` and `--eval` commands, `QWEN4_ENGRAM_RAM=sync` waits for the `~1.8 s` `O_DIRECT` trellis Engram preload to complete before timing so results reflect steady-state server speed without background DMA contention. Repeat the live evaluation with `Cyber-Frost-35B-EXL3-v2-16GB` for its comparison columns.

```bash
for ctx in 4096 16384 32768 65536 131072 262144 327680; do
    QWEN4_ENGRAM_RAM=sync ./build/qwen4_server --load-weights --model-dir "$MODEL_DIR" --no-vision --benchmark --ctx "$ctx"
done

for run in 1 2 3; do
    QWEN4_ENGRAM_RAM=sync ./build/qwen4_server --load-weights --model-dir "$MODEL_DIR" --no-vision --eval --ctx 327680 --greedy
    QWEN4_ENGRAM_RAM=sync ./build/qwen4_server --load-weights --model-dir "$MODEL_DIR" --no-vision --eval --ctx 327680
done

# Start a fresh server for the cache sweep (default async preload finishes in ~1.8 s).
./build/qwen4_server --load-weights --model-dir "$MODEL_DIR" --ctx 327680 --host 127.0.0.1 --port 8080
```

In another terminal (after waiting ~3 s for the background Engram preload to finish), run the cache sweep and read the server's final memory counters:

```bash
python3 scripts/bench_prefix_cache.py --port 8080
curl -fsS http://127.0.0.1:8080/health
```

The plotting command reads `benchmarks/inference.json` and runs independently of the server:

```bash
uv run --with matplotlib --with pillow python3 scripts/plot_benchmarks.py
```

The historical quality suites have separate runners for a server with the relevant evaluation datasets available:

```bash
python3 scripts/eval_thinking_efforts.py --host 127.0.0.1 --port 8080 --efforts off,low,high,xhigh
python3 scripts/eval_competition_suites.py --host 127.0.0.1 --port 8080 --suites aime25,gpqa,lcb --efforts off,low,high,xhigh
```
