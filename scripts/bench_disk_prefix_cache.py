#!/usr/bin/env python3
"""Real-weights NVMe Tier-2 Prefix & Recurrent Checkpoint Cache Benchmark.

Measures on Qwen4-35B-A3B-EXL3-v3-16GB (RX 9070 XT + Samsung 990 EVO Plus):
  1. Real-weights MTP bit-exact greedy parity (L=256->300 branch & 4K extension)
  2. 4K / 16K / 32K Cold Prefill vs Tier-1 RAM vs Tier-2 NVMe SSD restore TTFT
  3. Optional 128K (--with-128k) with --kv-host-layers -1 & bounded engram cache
  4. Interleaved Session A <-> Session B switching under 32K VRAM pool (A+B > 32K)
  5. Cross-restart warm 32K restore latency
"""

import argparse
import http.client
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path


DEFAULT_MODEL_DIR = "/home/bobmaster/.local/share/models/qwen4-v3/Qwen4-35B-A3B-EXL3-v3-16GB"
DEFAULT_CACHE_DIR = "build/bench_disk_cache_nvme"


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def make_document(tag: str, approx_tokens: int) -> str:
    # Each line below is roughly ~41 Qwen4 tokens
    lines = [f"# Technical Specification Document: {tag}\n"]
    n_lines = max(1, approx_tokens // 42)
    topics = ("storage", "scheduler", "memory", "network", "compiler", "renderer", "database")
    for i in range(n_lines):
        t = topics[(i + hash(tag)) % len(topics)]
        lat = (73 * i + 19) % 250 + 5
        bw = (31 * i + 7) % 90 + 10
        lines.append(
            f"Sample {i:04d} [{tag}/{t}]: median latency {lat} ms at {bw}% utilization; "
            f"queue depth steady compared to baseline release under identical load profile.\n"
        )
    return "".join(lines)


class ServerProc:
    def __init__(self, binary: str, model_dir: str, ctx: int, cache_dir: str | None,
                 extra_args: list[str] | None = None, engram_mb: int = 8192):
        self.port = find_free_port()
        cmd = [
            binary,
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "--load-weights",
            "--model-dir", model_dir,
            "--ctx", str(ctx),
            "--no-vision",
        ]
        if cache_dir:
            cmd += ["--disk-cache-dir", cache_dir, "--disk-cache-gb", "16"]
        else:
            cmd += ["--no-disk-cache"]
        if extra_args:
            cmd += extra_args
        env = dict(os.environ)
        env["QWEN4_ENGRAM_RAM"] = "sync"
        env["QWEN4_ENGRAM_CACHE_MB"] = str(engram_mb)
        self.proc = subprocess.Popen(
            cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        self._wait_ready()

    def _wait_ready(self, timeout: float = 180.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.proc.poll() is not None:
                out = self.proc.stdout.read() if self.proc.stdout else ""
                raise RuntimeError(f"qwen4_server exited early ({self.proc.returncode}):\n{out}")
            try:
                h = self.get_json("/health", timeout=2.0)
                if h.get("status") == "ok":
                    return
            except Exception:
                time.sleep(0.3)
        raise TimeoutError("Timed out waiting for qwen4_server /health")

    def get_json(self, path: str, timeout: float = 30.0) -> dict:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            conn.request("GET", path)
            r = conn.getresponse()
            raw = r.read()
            if r.status != 200:
                raise RuntimeError(f"GET {path} -> {r.status}: {raw[:200]}")
            return json.loads(raw)
        finally:
            conn.close()

    def complete(self, prompt: str, max_tokens: int = 16, use_prefix_cache: bool = True,
                 temperature: float = 0.0, timeout: float = 300.0) -> dict:
        payload = {
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "presence_penalty": 0.0,
            "repetition_penalty": 1.0,
            "use_prefix_cache": use_prefix_cache,
        }
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            conn.request("POST", "/v1/completions", json.dumps(payload),
                         {"Content-Type": "application/json"})
            r = conn.getresponse()
            raw = r.read()
            if r.status != 200:
                raise RuntimeError(f"POST /v1/completions -> {r.status}: {raw[:200]}")
            return json.loads(raw)
        finally:
            conn.close()

    def close(self):
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()


def trim_to_tokens(srv: ServerProc, text: str, target_tok: int) -> str:
    # Quick iterative trim via /v1/completions? No, measure with 1-token cold or binary search
    # Estimate using actual prompt_tokens reported by server with max_tokens=1
    r = srv.complete(text, max_tokens=1, use_prefix_cache=False)
    n = r["usage"]["prompt_tokens"]
    if n <= target_tok:
        return text
    ratio = target_tok / float(n)
    cut = int(len(text) * ratio)
    # Cut at newline boundary so subsequent suffix doesn't BPE-merge with trailing space
    nl = text.rfind("\n", 0, cut)
    if nl > 0:
        return text[:nl + 1]
    while cut > 0 and text[cut - 1] not in (" ", "\n"):
        cut -= 1
    return text[:cut].rstrip(" ")


def run_benchmark(args):
    cache_dir = Path(args.cache_dir)
    if cache_dir.exists():
        shutil.rmtree(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    print("=== 1. Building Real-Weights Test Prompts & Measuring Cold vs Tier-1 vs Tier-2 ===")
    results = {}

    # Phase A: Save 4K, 16K, 32K prefixes & measure Cold + Tier-1 RAM
    sizes = [
        ("4K", 4096),
        ("16K", 16384),
        ("32K", 32000),  # fits cleanly inside 32768 with suffix + decode headroom
    ]
    prompts = {}
    t2_4k_text = None
    t2_4k_spec = None
    t2_4k_cached = None
    t2_4k_replay = None
    ext_suffix = "Final Question: Summarize the three biggest bottlenecks above in one sentence.\nAnswer:"
    ext_suffix_t2 = "Follow-up Question: State the primary latency driver above in one concise sentence.\nAnswer:"
    dummy_flush = "Flush live GPU state. " * 20

    srv = ServerProc(args.binary, args.model_dir, 32768, str(cache_dir))
    try:
        # Warm up GPU/HIP graphs
        srv.complete("Warmup prompt. " * 30, max_tokens=8, use_prefix_cache=False)

        for label, target in sizes:
            raw = make_document(f"bench_{label}", target)
            p = trim_to_tokens(srv, raw, target)
            prompts[label] = p

            # Cold prefill on p
            r_cold = srv.complete(p, max_tokens=16 if label == "4K" else 8, use_prefix_cache=True)
            ptoks = r_cold["usage"]["prompt_tokens"]
            cold_ms = r_cold["timings"]["ttft_ms"]

            # Flush Tier-0 live GPU state using a short unrelated prompt so next hit comes from Tier-1 RAM
            srv.complete(dummy_flush, max_tokens=2, use_prefix_cache=True)
            r_t1 = srv.complete(p + ext_suffix, max_tokens=24 if label == "4K" else 4, use_prefix_cache=True)
            t1_ms = r_t1["timings"]["ttft_ms"]
            t1_tier = r_t1["timings"]["cache_tier"]

            results[label] = {
                "tokens": ptoks,
                "cold_ms": cold_ms,
                "tier1_ms": t1_ms,
                "tier1_tier": t1_tier,
                "tier2_ms": None,
                "tier2_tier": None,
                "parity_ok": None,
            }
            print(f"  [{label}] prompt={ptoks} tok | cold={cold_ms:.1f} ms | tier1={t1_ms:.1f} ms ({t1_tier})", flush=True)

        # Save real-weights branch parity test (L=256 -> L=300)
        branch_base = "Token sequence alpha beta gamma delta. " * 45
        b_a = branch_base + " BRANCH_A_START " + ("x " * 40)
        b_b = branch_base + " BRANCH_B_START " + ("y " * 40)
        cold_ba = srv.complete(b_a + " END", max_tokens=16, use_prefix_cache=False)["choices"][0]["text"]
        cold_bb = srv.complete(b_b + " END", max_tokens=16, use_prefix_cache=False)["choices"][0]["text"]
        srv.complete(b_a, max_tokens=4, use_prefix_cache=True)
        srv.complete(b_b, max_tokens=4, use_prefix_cache=True)
        m = srv.get_json("/v1/metrics")["prefix_cache"]
        print(f"  [DISK AFTER PHASE A] active={m['disk_snapshots_active']} saved={m['disk_snapshots_saved']} "
              f"blocks={m['disk_superblocks_active']} used={m['disk_bytes_used']/1048576.0:.1f} MiB", flush=True)
    finally:
        srv.close()

    # Phase B: Cold server restart -> measure pure Tier-2 NVMe restore latency & greedy parity!
    print("\n=== 2. Cross-Restart Warm Tier-2 NVMe Restore & Bit-Exact Parity ===")
    srv = ServerProc(args.binary, args.model_dir, 32768, str(cache_dir))
    try:
        # Check L=256->300 style real-weights branch parity
        rb_a = srv.complete(b_a + " END", max_tokens=16, use_prefix_cache=True)
        rb_b = srv.complete(b_b + " END", max_tokens=16, use_prefix_cache=True)
        ba_ok = (rb_a["choices"][0]["text"] == cold_ba)
        bb_ok = (rb_b["choices"][0]["text"] == cold_bb)
        print(f"  Branch A: tier={rb_a['timings']['cache_tier']} parity={'OK' if ba_ok else 'MISMATCH'}")
        print(f"  Branch B: tier={rb_b['timings']['cache_tier']} parity={'OK' if bb_ok else 'MISMATCH'}")

        for label, _ in sizes:
            p = prompts[label]
            r_t2 = srv.complete(p + ext_suffix_t2, max_tokens=48 if label == "4K" else 4, use_prefix_cache=True)
            t2_ms = r_t2["timings"]["ttft_ms"]
            t2_tier = r_t2["timings"]["cache_tier"]
            t2_cached = r_t2["usage"]["prompt_tokens_details"]["cached_tokens"]
            results[label]["tier2_ms"] = t2_ms
            results[label]["tier2_tier"] = t2_tier
            results[label]["tier2_cached"] = t2_cached
            if label == "4K":
                t2_4k_text = r_t2["choices"][0]["text"]
                t2_4k_spec = (r_t2["timings"]["speculative_accepted"], r_t2["timings"]["speculative_drafted"])
                t2_4k_cached = t2_cached
                t2_4k_replay = r_t2["timings"]["continuation_replayed"]
            spd = results[label]["cold_ms"] / t2_ms if t2_ms > 0 else 0.0
            print(f"  [{label}] cold={results[label]['cold_ms']:.1f} ms | tier1={results[label]['tier1_ms']:.1f} ms | "
                  f"tier2={t2_ms:.1f} ms ({t2_tier}, cached={t2_cached}) | speedup={spd:.1f}x",
                  flush=True)
        m2 = srv.get_json("/v1/metrics")["prefix_cache"]
        print(f"  [TIER-2 METRICS] hits={m2['tier2_disk_hits']} avg_disk_restore_ms={m2['avg_disk_restore_ms']:.2f} "
              f"corrupt={m2['disk_corruption_fallbacks']}", flush=True)
    finally:
        srv.close()

    # Phase C: Interleaved Multi-Agent Session A <-> Session B under 32K VRAM Pool (each ~22K)
    print("\n=== 3. Interleaved Session A <-> Session B (22K each in 32K VRAM Pool) ===")
    srv_tmp = ServerProc(args.binary, args.model_dir, 32768, None)
    try:
        # 4K parity check: compare cross-restart Tier-2 NVMe vs pure --no-disk-cache Tier-1 RAM
        # at the exact same truncation boundary (p_4k) and chunking, with no continuation replay.
        p4k = prompts["4K"]
        srv_tmp.complete(p4k, max_tokens=16, use_prefix_cache=True)
        srv_tmp.complete(dummy_flush, max_tokens=2, use_prefix_cache=True)
        r_t1_4k = srv_tmp.complete(p4k + ext_suffix_t2, max_tokens=48, use_prefix_cache=True)
        t1_4k_text = r_t1_4k["choices"][0]["text"]
        t1_4k_spec = (r_t1_4k["timings"]["speculative_accepted"], r_t1_4k["timings"]["speculative_drafted"])
        t1_4k_cached = r_t1_4k["usage"]["prompt_tokens_details"]["cached_tokens"]
        t1_4k_replay = r_t1_4k["timings"]["continuation_replayed"]
        text_ok = (t2_4k_text == t1_4k_text)
        spec_ok = (t2_4k_spec == t1_4k_spec)
        boundary_ok = (t2_4k_cached == t1_4k_cached) and (not t2_4k_replay) and (not t1_4k_replay)
        results["4K"]["parity_ok"] = text_ok and spec_ok and boundary_ok
        results["4K"]["tier1_parity_cached"] = t1_4k_cached
        results["4K"]["spec_parity"] = {"tier1": list(t1_4k_spec), "tier2": list(t2_4k_spec)}
        print(f"  [4K T1 vs T2 PARITY] cached={t1_4k_cached}/{t2_4k_cached} replay={t1_4k_replay}/{t2_4k_replay} "
              f"spec={t1_4k_spec[0]}/{t1_4k_spec[1]} vs {t2_4k_spec[0]}/{t2_4k_spec[1]} "
              f"text={'OK' if text_ok else 'DIFF'}", flush=True)
        if not text_ok:
            print(f"    [4K DIFF] tier1={t1_4k_text!r}\n              tier2={t2_4k_text!r}", flush=True)

        sess_a = trim_to_tokens(srv_tmp, make_document("AGENT_SESSION_ALPHA", 22500), 22000)
        sess_b = trim_to_tokens(srv_tmp, make_document("AGENT_SESSION_BETA", 22500), 22000)
        turn_sfx = lambda k: f"Turn {k}: reply with one word.\n"

        # Baseline (--no-disk-cache)
        srv_tmp.complete(sess_a, max_tokens=2, use_prefix_cache=True)
        srv_tmp.complete(sess_b, max_tokens=2, use_prefix_cache=True)
        base_ttfts = []
        for k in range(2):
            base_ttfts.append(srv_tmp.complete(sess_a + turn_sfx(k), max_tokens=4, use_prefix_cache=True)["timings"]["ttft_ms"])
            base_ttfts.append(srv_tmp.complete(sess_b + turn_sfx(k), max_tokens=4, use_prefix_cache=True)["timings"]["ttft_ms"])
        base_m = srv_tmp.get_json("/v1/metrics")["prefix_cache"]
    finally:
        srv_tmp.close()

    interleave_dir = cache_dir / "interleave"
    srv_t2 = ServerProc(args.binary, args.model_dir, 32768, str(interleave_dir))
    try:
        srv_t2.complete(sess_a, max_tokens=2, use_prefix_cache=True)
        srv_t2.complete(sess_b, max_tokens=2, use_prefix_cache=True)
        t2_ttfts = []
        t2_tiers = []
        for k in range(2):
            ra = srv_t2.complete(sess_a + turn_sfx(k), max_tokens=4, use_prefix_cache=True)
            rb = srv_t2.complete(sess_b + turn_sfx(k), max_tokens=4, use_prefix_cache=True)
            t2_ttfts += [ra["timings"]["ttft_ms"], rb["timings"]["ttft_ms"]]
            t2_tiers += [ra["timings"]["cache_tier"], rb["timings"]["cache_tier"]]
        t2_m = srv_t2.get_json("/v1/metrics")["prefix_cache"]
    finally:
        srv_t2.close()

    avg_base = sum(base_ttfts) / len(base_ttfts)
    avg_t2 = sum(t2_ttfts) / len(t2_ttfts)
    print(f"  Baseline (--no-disk-cache): avg_TTFT={avg_base:.1f} ms | hits={base_m['prefix_hits']}/{base_m['total_requests']}")
    print(f"  Tier-2 NVMe:                avg_TTFT={avg_t2:.1f} ms | speedup={avg_base/avg_t2:.1f}x | "
          f"tier2_hits={t2_m['tier2_disk_hits']} | tiers={t2_tiers}")

    # Phase D: Optional 128K benchmark (--kv-host-layers -1 with smaller engram cache to fit 22 GiB RAM)
    if args.with_128k:
        print("\n=== 4. 128K Context NVMe Restore Benchmark (--kv-host-layers -1, engram=4096 MiB) ===")
        dir_128 = cache_dir / "ctx128k"
        srv_128 = ServerProc(args.binary, args.model_dir, 131072, str(dir_128),
                             extra_args=["--kv-host-layers", "-1"], engram_mb=4096)
        try:
            p128 = trim_to_tokens(srv_128, make_document("CTX_128K_DOC", 122000), 120000)
            rc = srv_128.complete(p128, max_tokens=4, use_prefix_cache=True, timeout=600.0)
            cold128_ms = rc["timings"]["ttft_ms"]
            ptoks128 = rc["usage"]["prompt_tokens"]
            print(f"  [128K] saved prompt={ptoks128} tok | cold={cold128_ms:.1f} ms", flush=True)
        finally:
            srv_128.close()

        srv_128b = ServerProc(args.binary, args.model_dir, 131072, str(dir_128),
                              extra_args=["--kv-host-layers", "-1"], engram_mb=4096)
        try:
            rt = srv_128b.complete(p128 + ext_suffix_t2, max_tokens=4, use_prefix_cache=True, timeout=180.0)
            t2_128_ms = rt["timings"]["ttft_ms"]
            t2_128_tier = rt["timings"]["cache_tier"]
            print(f"  [128K] tier2={t2_128_ms:.1f} ms ({t2_128_tier}) | speedup={cold128_ms/t2_128_ms:.1f}x", flush=True)
            results["128K"] = {
                "tokens": ptoks128,
                "cold_ms": cold128_ms,
                "tier2_ms": t2_128_ms,
                "tier2_tier": t2_128_tier,
                "speedup": cold128_ms / t2_128_ms if t2_128_ms > 0 else 0.0,
            }
        finally:
            srv_128b.close()

    if not args.keep_cache and cache_dir.exists():
        shutil.rmtree(cache_dir)

    print("\n=== SUMMARY JSON ===")
    print(json.dumps({
        "sizes": results,
        "interleave_32k": {
            "baseline_avg_ttft_ms": avg_base,
            "tier2_avg_ttft_ms": avg_t2,
            "speedup": avg_base / avg_t2 if avg_t2 > 0 else 0.0,
            "tier2_tiers": t2_tiers,
        },
        "branch_parity_ok": ba_ok and bb_ok,
    }, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--binary", default="build/qwen4_server")
    ap.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    ap.add_argument("--cache-dir", default=DEFAULT_CACHE_DIR)
    ap.add_argument("--with-128k", action="store_true")
    ap.add_argument("--keep-cache", action="store_true")
    run_benchmark(ap.parse_args())
