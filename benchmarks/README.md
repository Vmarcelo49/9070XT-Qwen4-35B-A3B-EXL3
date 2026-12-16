# Inference Speed & Quality Benchmarks

## 1. Qwen4 and Cyber-Frost on the RX 9070 XT

See the [GuideLLM streaming benchmark](guidellm.md) for client latency, HTTP throughput at 1–8 concurrent streams, and the effect of speculative decoding on Qwen4 v3.

The [individual measurements](gfx1201-shortlist.json) compare the optimized build with `4b94a5a` on the same RX 9070 XT (16 GB, gfx1201), Core Ultra 5 230F and 22 GiB RAM with ROCm 10.1. Both builds used the same local Qwen4 EXL3 v3 and Cyber-Frost EXL3 v2 checkpoints. Engram recorded 100% RAM hits and zero NVMe reads during every evaluation.

![Measured decode throughput on both checkpoints and historical Qwen4 quality scores](01_hero_speed_and_quality.png)

### Live generation

Rates and acceptance are medians of three fresh processes. The [built-in evaluation](../src/server/qwen4_server.cpp) runs five prompts with prefix reuse disabled. Decode timing excludes prefill and the first generated token. Context allocation was 327,680 tokens. Actual input lengths were 43, 66, 70, 246 and 47 tokens.

| Model and mode | Baseline tok/s | Optimized tok/s | Gain | Optimized range | Median acceptance, both builds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen4 v3 greedy | 307.7 | **343.6** | +11.7% | 341.1–343.7 | 82.5% |
| Qwen4 v3 sampled | 306.1 | **344.1** | +12.4% | 343.9–345.6 | 84.2% |
| Cyber-Frost v2 greedy | 309.5 | **346.6** | +12.0% | 346.1–346.6 | 82.1% |
| Cyber-Frost v2 sampled | 305.7 | **344.0** | +12.5% | 343.6–344.2 | 83.0% |

The 47-token algebra prompt reached its first token in **31.2 ms** on Qwen4 greedy, down from 38.5 ms. Cyber-Frost greedy went from 38.6 to 31.3 ms. These five prompts measure speed. Generated text varied across runs, including in greedy mode. No new broad quality evaluation was performed.

### What changed

- The draft head ranks 1,940 vocabulary blocks using one sign bit per rotated coefficient and an INT8 input. It rescores 128 blocks (16,384 tokens) with the original EXL3 projection. The sampler exports the proposal probabilities used for rejection correction. Target verification still evaluates the entire vocabulary.
- The sign index costs 60.6 MiB of VRAM. Set `QWEN4_MTP_SHORTLIST=0` for full-head drafting. The loader skips indexing for incompatible heads, insufficient VRAM and `--no-speculative`.
- The sparse attention indexer batches page reads. It bounds the top-512 cutoff with pooled maxima, ranks survivors at full precision, breaks ties by ascending ID and falls back to the general selector for large candidate sets. Sparse prefill overlaps KV reads with computation.
- Wave32 matrix operations distribute narrow hyper-connection and expert-router projections over more workgroups during prefill.

### Test system

| Component | Exact Specification |
| :--- | :--- |
| **GPU** | AMD Radeon RX 9070 XT (`gfx1201`, RDNA 4, 64 CUs / 32 WGPs, 15.92 GiB GDDR6, 640 GB/s) |
| **CPU / Host RAM** | Intel Core Ultra 5 230F (10C) · 22 GiB system RAM |
| **NVMe Storage** | Samsung SSD 990 EVO Plus 2 TB NVMe (`9.83 GiB` `ngram_embedding.safetensors`, synchronous `O_DIRECT` preload) |
| **OS / Kernel** | Linux `7.0.0-44-generic` (`x86_64`) |
| **ROCm / Compiler** | **ROCm 10.1.0 (`HIP 7.16.26385`)** · AMD Clang `24.0.0` |
| **Checkpoints** | [`Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-16GB`](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-16GB) (`2.5 bpw` `mul1`, `12.03 GiB` GPU weights) & [`Mia-AiLab/Cyber-Frost-35B-EXL3-v2-16GB`](https://huggingface.co/Mia-AiLab/Cyber-Frost-35B-EXL3-v2-16GB) (`+ 4 bpw` `mul1` Qwen4-v3 MTP) |
| **Engine** | Qwen4-HIP with `mul1`/`mcg` EXL3, INT8 HC, GPU trellis Engram (100% RAM-resident), INT4 paged KV, adaptive MTP partial commits, and grouped WMMA prefill |

## 2. Context length, prefill and time to first token

![Measured single-token decode and cold prefill on both builds, with cached and cold latency on the optimized build](02_speed_context_and_prefill.png)

### 2.1 Fixed-position Qwen4 measurements

One benchmark invocation per build and window timed repeated calls five tokens before the end of the allocated context. The cache starts empty. Single-token decode at 320K improved **9.2%**. At 4K it was essentially unchanged. Draft latency fell by more than half at both endpoints.

| Window | Baseline tok/s | Optimized tok/s | Draft | Verify four | Baseline step | Optimized step |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4K | 164.0 | 163.7 | 0.37 ms | 7.08 ms | 9.47 ms | 8.20 ms |
| 16K | 161.9 | 161.8 | 0.38 ms | 7.10 ms | 9.55 ms | 8.25 ms |
| 32K | 160.7 | 161.4 | 0.38 ms | 7.10 ms | 9.63 ms | 8.25 ms |
| 64K | 157.6 | 160.9 | 0.39 ms | 7.13 ms | 9.81 ms | 8.28 ms |
| 128K | 153.2 | 159.2 | 0.39 ms | 7.19 ms | 10.16 ms | 8.37 ms |
| 256K | 145.0 | 156.1 | 0.41 ms | 7.32 ms | 10.78 ms | 8.54 ms |
| 320K | 141.6 | 154.6 | 0.41 ms | 7.38 ms | 11.07 ms | 8.61 ms |

Draft and verification times are for the optimized build. The combined step adds three draft calls and one verification batch using unrounded timings. The [raw data](gfx1201-shortlist.json) also includes projections at 70%, 80% and 100% conditional draft acceptance.

### 2.2 HTTP prompt processing

The [prefix-cache benchmark](../scripts/bench_prefix_cache.py) ran once per build on a fresh server with vision enabled and 320K allocated. After a warm-up request it sent seven uncached prompts, each followed by a fully cached prefix plus one token. The server reported time to first token (TTFT), excluding network latency. Cold prefill divides the number of prompt tokens by cold TTFT.

| Tokens | Baseline cold | Optimized cold | Baseline cached | Optimized cached | Optimized cold prefill |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 504 | 99.87 ms | 94.52 ms | 10.83 ms | 10.85 ms | 5,332.3 tok/s |
| 1,036 | 222.52 ms | 213.32 ms | 10.85 ms | 10.73 ms | 4,856.6 tok/s |
| 2,104 | 443.70 ms | 416.02 ms | 10.78 ms | 10.80 ms | 5,057.5 tok/s |
| 4,282 | 1,049.36 ms | 970.00 ms | 10.80 ms | 10.80 ms | 4,414.4 tok/s |
| 8,281 | 2,052.69 ms | 1,890.36 ms | 10.56 ms | 10.87 ms | 4,380.7 tok/s |
| 16,737 | 4,129.39 ms | 3,812.89 ms | 10.03 ms | 10.03 ms | 4,389.6 tok/s |
| 33,738 | 8,319.91 ms | 7,666.02 ms | 8.73 ms | 8.76 ms | 4,401.0 tok/s |

The optimized build restored all seven prefixes from Tier 1 snapshots, averaging 0.036 ms per restore. Both builds recorded 100% Engram RAM hits. Sampling used temperature 0.7, top-p 0.8, top-k 20, presence penalty 1.5 and a 96-token output limit.

A separate greedy retrieval check placed a phrase and number among 1,200 station reports. Both builds returned the exact pair from the 38,205-token prompt. Time to first token fell from 9.53 to 8.76 seconds in that single comparison.

## 3. Live workloads and speculative decoding

![Live workload throughput, fixed-depth projections and latency comparisons at 320K](03_speed_workloads_and_speculative.png)

### 3.1 Five-task evaluation

Each cell gives median decode throughput and median draft acceptance over three fresh processes with `QWEN4_ENGRAM_RAM=sync` and `--no-vision --eval --ctx 327680`. Overall figures use the per-run `EVAL SUMMARY`, which accounts for each task's generated token count and decode time.

| Task | Qwen4 v3 greedy | Qwen4 v3 sampled | Cyber-Frost v2 greedy | Cyber-Frost v2 sampled |
| :--- | ---: | ---: | ---: | ---: |
| Factual QA | 251.9 tok/s (60.0%) | 282.1 tok/s (71.4%) | 268.9 tok/s (69.2%) | 265.2 tok/s (69.2%) |
| Multi-step math | 352.4 tok/s (84.5%) | 327.6 tok/s (79.7%) | 371.1 tok/s (90.3%) | 369.7 tok/s (93.8%) |
| Python code | 324.1 tok/s (76.3%) | 324.0 tok/s (77.9%) | 313.3 tok/s (71.4%) | 312.8 tok/s (72.5%) |
| XML tool call | 369.1 tok/s (96.7%) | 364.3 tok/s (96.7%) | 397.9 tok/s (100.0%) | 392.5 tok/s (100.0%) |
| Algebra (low effort) | 373.2 tok/s (89.7%) | 384.1 tok/s (94.1%) | 384.8 tok/s (92.0%) | 376.4 tok/s (91.4%) |
| **Overall** | **343.6 tok/s (82.5%)** | **344.1 tok/s (84.2%)** | **346.6 tok/s (82.1%)** | **344.0 tok/s (83.0%)** |

### 3.2 Step cost at 320K

At position 327,675, single-token decode took **6.47 ms** and four-token verification took **7.38 ms**. One draft fell from 0.89 to 0.41 ms. Three drafts plus verification fell from **11.07 to 8.61 ms** (22.2%). At constant conditional acceptance $a$, a fixed three-token draft yields $1+a+a^2+a^3$ expected tokens per step. The live engine adapts draft depth and keeps verified prefix tokens after partial rejection.

## 4. Memory and verification

![Measured VRAM, projected FP16 use, server footprint and numerical checks](04_memory_scaling_and_specs.png)

### 4.1 Text-only VRAM after model load

The ten main attention layers and the MTP layer each store two KV heads with 256 elements for each key and value. INT4 uses 18 bytes per group of 32 elements (`6,336` bytes per token across all eleven layers), and the QSA index adds `396` bytes per token. The FP16 projection replaces only the KV payload with `22,528` bytes per token while keeping the QSA index and other allocations unchanged.

| Context | Measured used | Measured free | Projected with FP16 KV |
| ---: | ---: | ---: | ---: |
| 4,096 | 12.25 GiB | 3.67 GiB | 12.31 GiB |
| 16,384 | 12.36 GiB | 3.56 GiB | 12.61 GiB |
| 32,768 | 12.45 GiB | 3.47 GiB | 12.94 GiB |
| 65,536 | 12.65 GiB | 3.27 GiB | 13.64 GiB |
| 131,072 | 13.06 GiB | 2.86 GiB | 15.04 GiB |
| 262,144 | 13.87 GiB | 2.05 GiB | 17.82 GiB |
| 327,680 | 14.28 GiB | 1.64 GiB | 19.22 GiB |

### 4.2 Vision-enabled server

After the 15-request sweep, `/health` reported **1.42 GiB free out of 15.92 GiB**. The baseline had 1.49 GiB free. Of 14.50 GiB in use, INT4 KV accounts for 1.93 GiB and the QSA index for 0.12 GiB. The remaining 12.45 GiB includes the 60.6 MiB draft index, weights, scratch space and runtime allocations. The 9.83 GiB Engram table and 0.83 GiB pinned BF16 vision tower reside in host RAM.

### 4.3 Verification

All ten C++ test and benchmark programs completed successfully, including real checkpoint parity for both models. Shared-GPU contention checks also passed.

- Draft tests checked exact EXL3 logits on retained blocks, masked sampling, probability normalization and graph replay.
- QSA tests verified ties, partial vectors and wide cutoff buckets. Sparse prefill on shuffled pages matched sequential decode within 0.000350 relative L2 error.
- Stochastic verification measured a maximum total variation distance of 0.0116. INT8 hyper-connection checks covered both prefill tile sizes and partial tiles.
- GPU trellis Engram decoding matched the reference bit for bit. Layer-streamed vision matched the whole-tower output at 256 × 256 and 1024 × 768.

### Historical comparison with EXL3 v1

The [archived measurements](inference.json) compare engine `300fae4` running `Qwen4-35B-A3B-EXL3-v3-16GB` (`2.5 bpw` `mul1`, INT8 Hyper-Connections, and 100% RAM-resident GPU-decoded trellis Engram) against the previously published `2ccdff6` release running `Qwen4-35B-A3B-EXL3-16GB` (`2.67 bpw` `mcg` + `38.15 GiB` NVMe BF16 `engram.bin`) on the same RX 9070 XT with the default 327,680-token context allocation. Live decode figures are medians of three separate processes with prefix reuse disabled. Decode throughput excludes prefill and the first generated token of each prompt.

| Metric | Prior (`2ccdff6`, EXL3 v1) | Later release (`300fae4`, EXL3 v3) | Change |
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

Set `MODEL_DIR` to the local `Qwen4-35B-A3B-EXL3-v3-16GB` directory. Repeat the live evaluation with `Cyber-Frost-35B-EXL3-v2-16GB`. The synchronous preload finishes before timing begins. Run the same commands at `4b94a5a` for the baseline.

```bash
export QWEN4_ENGRAM_RAM=sync
for ctx in 4096 16384 32768 65536 131072 262144 327680; do
    ./build/qwen4_server --load-weights --model-dir "$MODEL_DIR" --no-vision --benchmark --ctx "$ctx"
done

for run in 1 2 3; do
    ./build/qwen4_server --load-weights --model-dir "$MODEL_DIR" --no-vision --eval --ctx 327680 --greedy
    ./build/qwen4_server --load-weights --model-dir "$MODEL_DIR" --no-vision --eval --ctx 327680
done

# Start a fresh server for the cache sweep.
./build/qwen4_server --load-weights --model-dir "$MODEL_DIR" --ctx 327680 --host 127.0.0.1 --port 8080
```

Once the server is ready, run the cache sweep and read the final memory counters in a second terminal.

```bash
python3 scripts/bench_prefix_cache.py --port 8080
curl -fsS http://127.0.0.1:8080/health
```

The [plotting script](../scripts/plot_benchmarks.py) reads [the current benchmark data](gfx1201-shortlist.json) and renders six 2400 × 1350 PNGs without a running server. The quality and fidelity figures retain their original sources.

```bash
uv run --with matplotlib --with pillow python3 scripts/plot_benchmarks.py
```

The historical quality suites have separate runners and require the corresponding datasets.

```bash
python3 scripts/eval_thinking_efforts.py --host 127.0.0.1 --port 8080 --efforts off,low,high,xhigh
python3 scripts/eval_competition_suites.py --host 127.0.0.1 --port 8080 --suites aime25,gpqa,lcb --efforts off,low,high,xhigh
```
