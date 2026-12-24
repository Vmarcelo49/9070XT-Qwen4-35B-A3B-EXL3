#!/usr/bin/env -S uv run --script
# /// script
# dependencies = ["matplotlib==3.11.2", "pillow==13.0.0"]
# ///
"""Validate checked-in benchmark measurements and render the four report figures."""

import csv
from math import isclose
from pathlib import Path
from statistics import median

from longbench_results import REUSE_SIZES, SIZES, load, load_reuse, matched, summary

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "benchmarks" / "data"
FIGURES = ROOT / "benchmarks" / "figures"

INK = "#0f172a"
MUTED = "#475569"
GRID = "#e2e8f0"
BASE_COLOR = "#64748b"
CURR_COLOR = "#0d7c66"
ACCENT = "#1d4ed8"
WARN = "#d97706"
BG_SOFT = "#f8fafc"


def read_csv(name):
    with (DATA / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def make_figure(title, subtitle, footer, *, nrows=1, ncols=2, height=5.8,
                left=0.08, right=0.96, bottom=0.17, top=0.76, wspace=0.22, hspace=0.35,
                gridspec_kw=None):
    fig, axes = plt.subplots(nrows, ncols, figsize=(12.4, height), dpi=180,
                             gridspec_kw=gridspec_kw)
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=left, right=right, bottom=bottom, top=top,
                        wspace=wspace, hspace=hspace)
    fig.text(0.04, 1 - 0.38 / height, title, fontsize=19, weight="bold", color=INK)
    fig.text(0.04, 1 - 0.72 / height, subtitle, fontsize=11.5, color=MUTED)
    fig.text(0.04, 0.20 / height, footer, fontsize=10, color=MUTED)
    for ax in (axes.flat if hasattr(axes, "flat") else [axes]):
        ax.set_facecolor("white")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(GRID)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(length=0, colors=MUTED, labelsize=10.5, pad=6)
        ax.set_axisbelow(True)
    return fig, axes


def save_figure(fig, filename, legend_ax=None, legend_ncol=2):
    FIGURES.mkdir(parents=True, exist_ok=True)
    if legend_ax is not None:
        handles, labels = legend_ax.get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper left",
                   bbox_to_anchor=(0.04, 1 - 0.94 / fig.get_figheight()),
                   ncol=legend_ncol, frameon=False, borderaxespad=0, borderpad=0,
                   fontsize=11, labelcolor=INK)
    fig.savefig(FIGURES / filename)
    plt.close(fig)


def plot_01_overview():
    """Hero figure: live decode throughput (left) + 8K-320K prefill & 128K reuse (right)."""
    live = read_csv("live-decode.csv")
    cold = matched(load(DATA / "longbench-cold-baseline.jsonl"),
                   load(DATA / "longbench-cold-current.jsonl"), "sha256")
    reuse = matched(load_reuse(DATA / "longbench-reuse-baseline.jsonl"),
                    load_reuse(DATA / "longbench-reuse-current.jsonl"), "question_sha256")

    fig, axes = make_figure(
        "Qwen4-HIP Performance on AMD Radeon RX 9070 XT (16 GB)",
        "327,680-token context   /   ROCm 10.2   /   100% RAM-resident GPU-decoded Trellis Engram",
        "Left: median of 3 fresh --eval runs per model and mode. Right: LongBench v2 cold prefill (12 requests/size) and 128K warm question reuse.",
        height=6.0, left=0.075, right=0.965, bottom=0.15, top=0.75, wspace=0.26,
        gridspec_kw={"width_ratios": [1.05, 1.0]},
    )

    # Panel A: Live single-stream decode throughput
    ax = axes[0]
    ax.set_title("Live speculative decode  ·  tokens/s", loc="left",
                 fontsize=12.5, weight="bold", color=INK, pad=12)
    groups = [
        ("Qwen4 v3", "sampled", "Qwen4 v3\nSampled"),
        ("Qwen4 v3", "greedy", "Qwen4 v3\nGreedy"),
        ("Cyber-Frost v2", "sampled", "Cyber-Frost v2\nSampled"),
        ("Cyber-Frost v2", "greedy", "Cyber-Frost v2\nGreedy"),
    ]
    x = list(range(len(groups)))
    base_vals, curr_vals = [], []
    for model, mode, _ in groups:
        b = [float(r["decode_tps"]) for r in live if r["build"] == "baseline" and r["model"] == model and r["mode"] == mode]
        c = [float(r["decode_tps"]) for r in live if r["build"] == "current" and r["model"] == model and r["mode"] == mode]
        if len(b) != 3 or len(c) != 3:
            raise ValueError(f"live-decode.csv: expected 3 runs for {model} {mode}")
        base_vals.append(median(b))
        curr_vals.append(median(c))

    w = 0.34
    b_bars = ax.bar([i - w / 2 for i in x], base_vals, width=w, color=BASE_COLOR, label="Baseline (b45135d)")
    c_bars = ax.bar([i + w / 2 for i in x], curr_vals, width=w, color=CURR_COLOR, label="Current")
    ax.bar_label(b_bars, fmt="%.1f", padding=4, fontsize=9.5, color=BASE_COLOR, weight="bold")
    ax.bar_label(c_bars, fmt="%.1f", padding=4, fontsize=9.5, color=CURR_COLOR, weight="bold")
    for i, (bv, cv) in enumerate(zip(base_vals, curr_vals)):
        gain = 100.0 * (cv / bv - 1.0)
        ax.text(i + w / 2, cv + 12.5, f"+{gain:.1f}%", ha="center", va="bottom",
                fontsize=9, color=CURR_COLOR, weight="bold")
    ax.set_xticks(x, [g[2] for g in groups])
    ax.set_ylim(280, 385)
    ax.set_yticks([280, 300, 320, 340, 360, 380])
    ax.grid(axis="y", color=GRID)

    # Panel B: Long-context cold prefill 8K..320K + inset annotation for 128K changed-question reuse
    ax = axes[1]
    ax.set_title("Long-context cold prefill  ·  tokens/s (8K–320K)", loc="left",
                 fontsize=12.5, weight="bold", color=INK, pad=12)
    sx = list(range(len(SIZES)))
    b_pre = [summary(cold[0], n, "prefill") for n in SIZES]
    c_pre = [summary(cold[1], n, "prefill") for n in SIZES]
    ax.plot(sx, b_pre, "s--", color=BASE_COLOR, lw=2.0, ms=6, label="1024-row prefill")
    ax.plot(sx, c_pre, "o-", color=CURR_COLOR, lw=2.4, ms=6.5, label="2048-row prefill + QSA-96")
    ax.fill_between(sx, b_pre, c_pre, color=CURR_COLOR, alpha=0.08)
    for idx in (0, 4, 6):
        ax.annotate(f"{c_pre[idx]:,.0f}", (idx, c_pre[idx]), xytext=(0, 8),
                    textcoords="offset points", ha="center", fontsize=9.5,
                    color=CURR_COLOR, weight="bold")
        ax.annotate(f"{b_pre[idx]:,.0f}", (idx, b_pre[idx]), xytext=(0, -14),
                    textcoords="offset points", ha="center", fontsize=9,
                    color=BASE_COLOR)
    ax.text(0.98, 0.92, "2048-row prefill + QSA-96", transform=ax.transAxes,
            ha="right", va="top", fontsize=9.5, color=CURR_COLOR, weight="bold")
    ax.text(0.98, 0.42, "1024-row prefill", transform=ax.transAxes,
            ha="right", va="top", fontsize=9, color=BASE_COLOR)
    ax.set_xticks(sx, [f"{n}K" for n in SIZES])
    ax.set_ylim(4350, 5450)
    ax.yaxis.set_major_formatter("{x:,.0f}")
    ax.grid(axis="y", color=GRID)

    # Callout box for 128K shared-repo question reuse
    omp_b = reuse[0][128, "omp", "changed"]["ttft_ms"] / 1000
    omp_c = reuse[1][128, "omp", "changed"]["ttft_ms"] / 1000
    dsh_b = reuse[0][128, "dsh", "changed"]["ttft_ms"] / 1000
    dsh_c = reuse[1][128, "dsh", "changed"]["ttft_ms"] / 1000
    callout = (
        "Same 128K repo, new question (warm cache):\n"
        f"Engine TTFT: {omp_b:.1f} s → {omp_c:.2f} s ({omp_b / omp_c:.0f}× faster, 98% cached)\n"
        f"DSH client:  {dsh_b:.1f} s → {dsh_c:.2f} s ({dsh_b / dsh_c:.0f}× faster)"
    )
    ax.text(0.03, 0.06, callout, transform=ax.transAxes, fontsize=9, color=INK,
            va="bottom", ha="left", linespacing=1.4,
            bbox=dict(boxstyle="round,pad=0.5", facecolor=BG_SOFT, edgecolor=CURR_COLOR, lw=1.0))

    save_figure(fig, "01_overview_decode_and_prefill.png", legend_ax=axes[0], legend_ncol=2)


def plot_02_context_and_vram():
    """Context scaling 4K-320K (left) + 16 GB VRAM budget across serving modes (right)."""
    ctx = read_csv("context-scaling.csv")
    vram = read_csv("vram-modes.csv")

    fig, axes = make_figure(
        "Context Scaling (4K–320K) and 16 GB VRAM Headroom",
        "Qwen4 EXL3 v3   /   AMD Radeon RX 9070 XT (15.92 GiB)   /   Fixed-position HIP Graph microbenchmark",
        "Left: M=1 decode and K=3 speculative step time 5 tokens before context limit (--no-vision). Right: 320K VRAM at steady state and with layer-streamed Vision.",
        height=6.0, left=0.075, right=0.955, bottom=0.16, top=0.74, wspace=0.40,
        gridspec_kw={"width_ratios": [1.05, 1.0]},
    )

    # Panel A: 4K..320K M=1 tok/s and K=3 step ms
    ax = axes[0]
    ax.set_title("Decode rate & K=3 step latency vs. context window", loc="left",
                 fontsize=12.5, weight="bold", color=INK, pad=12)
    curr = [r for r in ctx if r["build"] == "current"]
    base = [r for r in ctx if r["build"] == "baseline"]
    if len(curr) != 7 or len(base) != 7:
        raise ValueError("context-scaling.csv: expected 7 context sizes per build")

    x = list(range(len(curr)))
    labels = [f"{int(r['context_tokens']) // 1024}K" for r in curr]
    c_tps = [float(r["decode_tps"]) for r in curr]
    b_tps = [float(r["decode_tps"]) for r in base]
    c_step = [float(r["step3_ms"]) for r in curr]

    l1, = ax.plot(x, c_tps, "o-", color=CURR_COLOR, lw=2.4, ms=6.5, label="M=1 decode, current (tok/s)")
    l2, = ax.plot(x, b_tps, "s--", color=BASE_COLOR, lw=1.8, ms=5.5, label="M=1 decode, b45135d (tok/s)")
    for idx in (0, 4, 6):
        ax.annotate(f"{c_tps[idx]:.1f}", (idx, c_tps[idx]), xytext=(0, 8),
                    textcoords="offset points", ha="center", fontsize=9.5,
                    color=CURR_COLOR, weight="bold")
    ax.set_xticks(x, labels)
    ax.set_ylim(142, 172)
    ax.set_ylabel("M=1 decode (tok/s)", color=CURR_COLOR, weight="bold", fontsize=10.5)
    ax.grid(axis="y", color=GRID)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["left"].set_visible(False)
    ax2.spines["right"].set_color(GRID)
    ax2.spines["bottom"].set_visible(False)
    ax2.tick_params(length=0, colors=ACCENT, labelsize=10, pad=6)
    l3, = ax2.plot(x, c_step, "^:", color=ACCENT, lw=2.0, ms=6, label="K=3 spec step, current (ms)")
    ax2.set_ylim(7.2, 9.8)
    ax2.set_ylabel("K=3 step (ms)", color=ACCENT, weight="bold", fontsize=10.5)
    ax2.annotate(f"{c_step[0]:.2f} ms", (0, c_step[0]), xytext=(4, -15),
                 textcoords="offset points", ha="left", fontsize=9,
                 color=ACCENT, weight="bold")
    ax2.annotate(f"{c_step[6]:.2f} ms", (6, c_step[6]), xytext=(-4, 9),
                 textcoords="offset points", ha="right", fontsize=9,
                 color=ACCENT, weight="bold")

    # Panel B: 320K VRAM breakdown stacked horizontal bars
    ax = axes[1]
    ax.set_title("320K VRAM footprint & free headroom (15.92 GiB)", loc="left",
                 fontsize=12, weight="bold", color=INK, pad=12)
    y = list(range(len(vram)))
    used = [float(r["used_loaded_gib"]) for r in vram]
    vis_t = [float(r["vision_stream_transient_gib"]) for r in vram]
    free_rt = [float(r["free_runtime_gib"]) for r in vram]
    short_labels = ["Text-only\n(batch=1)", "Vision\n(batch=1)", "Vision\n(batch=4)"]

    ax.barh(y, used, height=0.46, color=BASE_COLOR, label="Weights + 320K KV + buffers")
    ax.barh(y, vis_t, left=used, height=0.46, color=WARN, label="Vision layer-stream (0.06 GiB)")
    ax.barh(y, free_rt, left=[u + v for u, v in zip(used, vis_t)], height=0.46,
            color="#d1fae5", edgecolor=CURR_COLOR, lw=1.2, label="Free VRAM headroom")

    for i, (u, v, fr) in enumerate(zip(used, vis_t, free_rt)):
        ax.text(u / 2, i, f"{u:.2f} GiB", ha="center", va="center",
                color="white", fontsize=10, weight="bold")
        ax.text(16.25, i, f"{fr:.2f} GiB free", ha="left", va="center",
                color=CURR_COLOR, fontsize=10, weight="bold")

    ax.set_yticks(y, short_labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 20.6)
    ax.set_ylim(2.55, -0.55)
    ax.set_xticks([0, 4, 8, 12, 16])
    ax.set_xlabel("GiB", color=MUTED, fontsize=10.5)
    ax.axvline(15.92, color=INK, lw=1.1, ls="--", alpha=0.6)
    ax.text(15.65, 2.46, "15.92 GiB cap", ha="right", va="bottom", fontsize=8.8, color=MUTED)
    ax.grid(axis="x", color=GRID)

    handles = [l1, l2, l3]
    labels_leg = [h.get_label() for h in handles]
    fig.legend(handles, labels_leg, loc="upper left",
               bbox_to_anchor=(0.04, 1 - 0.94 / fig.get_figheight()),
               ncol=3, frameon=False, borderaxespad=0, borderpad=0,
               fontsize=10.5, labelcolor=INK)
    save_figure(fig, "02_context_scaling_and_vram.png")


def plot_03_concurrent_serving():
    """GuideLLM continuous batching (batch=1 vs batch=4) on consolidated HEAD."""
    rows_raw = read_csv("guidellm-batching.csv")
    loads = [
        ("short", 1, "279 tok · 1 stream"),
        ("short", 2, "279 tok · 2 streams"),
        ("short", 4, "279 tok · 4 streams"),
        ("short", 8, "279 tok · 8 streams"),
        ("long", 1, "2,071 tok · 1 stream"),
        ("long", 4, "2,071 tok · 4 streams"),
    ]
    idx_map = {(int(r["max_decode_batch"]), r["workload"], int(r["streams"])): r for r in rows_raw}
    for b in (1, 4):
        for wl, s, _ in loads:
            r = idx_map[b, wl, s]
            if int(r["errored"]) or int(r["incomplete"]):
                raise ValueError(f"Failed GuideLLM request in {r}")
            if not isclose(int(r["output_tokens"]) / float(r["duration_s"]),
                           float(r["output_tokens_s"]), abs_tol=0.05):
                raise ValueError(f"Throughput mismatch in {r}")

    fig, axes = make_figure(
        "Standalone Server Concurrent Serving (GuideLLM 0.9.0)",
        "Qwen4 EXL3 v3   /   RX 9070 XT   /   --continuous-batch 1 vs. 4   /   Prefix cache off, 128-token output cap",
        "All 768 measured requests completed with zero errors (seed 42, thinking off). Single-stream without MTP: 149.9 tok/s vs. 226.6 tok/s with MTP (+51%).",
        height=6.3, left=0.175, right=0.96, bottom=0.14, top=0.77, wspace=0.16,
    )

    positions = [i + (0.45 if wl == "long" else 0.0) for i, (wl, _, _) in enumerate(loads)]
    panels = [
        ("output_tokens_s", "Aggregate output throughput  ·  tokens/s", 385, [0, 100, 200, 300], ".1f"),
        ("latency_p95_s", "End-to-end completion time  ·  p95 (seconds)", 5.2, [0, 1, 2, 3, 4, 5], ".2f"),
    ]
    for ax, (metric, title, xmax, xticks, fmt) in zip(axes, panels):
        ax.set_title(title, loc="left", fontsize=12, weight="bold", color=INK, pad=12)
        ax.set_xlim(0, xmax)
        ax.set_ylim(positions[-1] + 0.58, -0.58)
        ax.set_xticks(xticks)
        ax.set_yticks([])
        ax.grid(axis="x", color=GRID)
        ax.axhline(3.72, color=GRID, lw=1.2)
        for j, (batch, label, color) in enumerate([(1, "Serial (--continuous-batch 1)", BASE_COLOR),
                                                   (4, "Continuous batch (--continuous-batch 4)", CURR_COLOR)]):
            vals = [float(idx_map[batch, wl, s][metric]) for wl, s, _ in loads]
            bars = ax.barh([p + (j - 0.5) * 0.36 for p in positions], vals, height=0.31,
                           color=color, label=label)
            ax.bar_label(bars, fmt=lambda v, f=fmt: format(v, f), padding=5,
                         fontsize=10, color=color, weight="bold")

    for p, (_, _, lbl) in zip(positions, loads):
        axes[0].text(-0.04, p, lbl, transform=axes[0].get_yaxis_transform(),
                     va="center", ha="right", color=MUTED, fontsize=10.5)
    axes[0].text(-0.04, -0.76, "Input · Concurrency", transform=axes[0].get_yaxis_transform(),
                 ha="right", color=INK, weight="bold", fontsize=11)

    save_figure(fig, "03_concurrent_serving.png", legend_ax=axes[0], legend_ncol=2)


def plot_04_agent_reuse_and_accuracy():
    """Interleaved agent prefix reuse TTFT (left) + tokenizer tool-path accuracy (right)."""
    inter = read_csv("agent-interleaved.csv")
    paths = read_csv("agent-tool-paths.csv")

    fig, axes = make_figure(
        "Agent Workloads: Prefix Reuse and Tool-Path Tokenization",
        "Qwen4 EXL3 v3   /   RX 9070 XT   /   Standalone server measurements",
        "Left: bench_agent_latency.py (2-slot baseline vs. 8-slot current, Vision enabled). Right: 256 seeded OMP read-tool trials per reasoning level (16 paths × 16 seeds).",
        height=5.9, left=0.075, right=0.96, bottom=0.16, top=0.75, wspace=0.25,
    )

    # Panel A: Interleaved agent TTFT (ms)
    ax = axes[0]
    ax.set_title("Interleaved branches & 48-turn history  ·  TTFT (ms)", loc="left",
                 fontsize=12, weight="bold", color=INK, pad=12)

    def get_ttft(build, case):
        return [float(r["ttft_ms"]) for r in inter if r["build"] == build and r["case"] == case]

    categories = [
        ("Branch 1\n(cold)", "alpha-0"),
        ("Branch 2\n(same tools)", "beta-0"),
        ("Alternating\n(med. of 4)", ("alpha-1", "beta-1", "alpha-2", "beta-2")),
        ("Cold 48-turn\nhistory", "history"),
    ]
    b_ms, c_ms = [], []
    for _, key in categories:
        if isinstance(key, tuple):
            b_ms.append(median([get_ttft("baseline", k)[0] for k in key]))
            c_ms.append(median([get_ttft("current", k)[0] for k in key]))
        else:
            b_ms.append(get_ttft("baseline", key)[0])
            c_ms.append(get_ttft("current", key)[0])

    x = list(range(len(categories)))
    w = 0.35
    bb = ax.bar([i - w / 2 for i in x], b_ms, width=w, color=BASE_COLOR, label="Baseline (b45135d)")
    cb = ax.bar([i + w / 2 for i in x], c_ms, width=w, color=CURR_COLOR, label="Current")
    ax.bar_label(bb, fmt="%.0f", padding=4, fontsize=9.5, color=BASE_COLOR, weight="bold")
    ax.bar_label(cb, fmt="%.0f", padding=4, fontsize=9.5, color=CURR_COLOR, weight="bold")
    for i, (bv, cv) in enumerate(zip(b_ms, c_ms)):
        if bv / cv >= 4.0:
            ax.text(i + w / 2, cv + 235, f"{bv / cv:.0f}×", ha="center", va="bottom",
                    fontsize=9.5, color=CURR_COLOR, weight="bold")
    ax.set_xticks(x, [c[0] for c in categories])
    ax.set_ylim(0, 3350)
    ax.yaxis.set_major_formatter("{x:,.0f}")
    ax.grid(axis="y", color=GRID)

    # Panel B: Tool-path accuracy (%) and median latency annotation
    ax = axes[1]
    ax.set_title("OMP read-tool path accuracy  ·  % of 256 trials", loc="left",
                 fontsize=12, weight="bold", color=INK, pad=12)
    efforts = ["high", "low", "off"]
    b_acc, c_acc, b_lat, c_lat = [], [], [], []
    for eff in efforts:
        br = [r for r in paths if r["revision"] == "b45135d" and r["effort"] == eff]
        cr = [r for r in paths if r["revision"] == "17d8c97" and r["effort"] == eff]
        if len(br) != 16 or len(cr) != 16:
            raise ValueError(f"agent-tool-paths.csv: expected 16 paths for effort={eff}")
        b_ok = sum(int(r["correct"]) for r in br)
        c_ok = sum(int(r["correct"]) for r in cr)
        b_n = sum(int(r["samples"]) for r in br)
        c_n = sum(int(r["samples"]) for r in cr)
        b_acc.append(100.0 * b_ok / b_n)
        c_acc.append(100.0 * c_ok / c_n)
        b_lat.append(float(br[0]["overall_median_engine_ms"]))
        c_lat.append(float(cr[0]["overall_median_engine_ms"]))

    xe = list(range(len(efforts)))
    bb2 = ax.bar([i - w / 2 for i in xe], b_acc, width=w, color=BASE_COLOR)
    cb2 = ax.bar([i + w / 2 for i in xe], c_acc, width=w, color=CURR_COLOR)
    ax.bar_label(bb2, fmt="%.1f%%", padding=4, fontsize=9.5, color=BASE_COLOR, weight="bold")
    ax.bar_label(cb2, fmt="%.1f%%", padding=4, fontsize=9.5, color=CURR_COLOR, weight="bold")
    for i, (bl, cl) in enumerate(zip(b_lat, c_lat)):
        ax.text(i, 76.5, f"med. latency\n{bl:.0f} → {cl:.0f} ms", ha="center", va="bottom",
                fontsize=9, color=MUTED,
                bbox=dict(boxstyle="round,pad=0.3", facecolor=BG_SOFT, edgecolor=GRID, lw=0.8))
    ax.set_xticks(xe, [f"Thinking {e}" for e in efforts])
    ax.set_ylim(75, 105)
    ax.set_yticks([80, 85, 90, 95, 100])
    ax.grid(axis="y", color=GRID)

    save_figure(fig, "04_agent_reuse_and_accuracy.png", legend_ax=axes[0], legend_ncol=2)


def plot_05_tier2_nvme_and_offload():
    """Tier-2 NVMe SSD prefix cache TTFT (left) + 512K/offload/NVMe Engram modes (right)."""
    t2 = read_csv("tier2-disk-cache.csv")
    off = read_csv("memory-offload.csv")

    fig, axes = make_figure(
        "Tier-2 NVMe Prefix Cache and Host-RAM / NVMe Offload",
        "Qwen4 EXL3 v3   /   AMD Radeon RX 9070 XT (16 GB)   /   Samsung SSD 990 EVO Plus",
        "Left: cross-restart Tier-2 NVMe restore vs. cold prefill (log scale, 0 corruption fallbacks). Right: live --eval decode and free VRAM across offload modes.",
        height=6.2, left=0.17, right=0.96, bottom=0.19, top=0.75, wspace=0.50,
        gridspec_kw={"width_ratios": [1.05, 1.0]},
    )

    # Panel A: Tier-2 NVMe prefix cache restore TTFT (ms, log scale)
    ax = axes[0]
    ax.set_title("Tier-2 NVMe restore TTFT  ·  ms (log scale)", loc="left",
                 fontsize=12, weight="bold", color=INK, pad=12)
    t2_labels = [
        "4K (3,864 tok)",
        "16K (15,901 tok)",
        "32K (31,017 tok)",
        "128K (119,993 tok)",
        "Interleaved 22K×2\n(32K pool)",
    ]
    y = list(range(len(t2)))
    cold_ms = [float(r["cold_or_baseline_ms"]) for r in t2]
    tier2_ms = [float(r["tier2_ms"]) for r in t2]
    speedups = [float(r["speedup"]) for r in t2]

    h = 0.34
    ax.barh([i - h / 2 for i in y], cold_ms, height=h, color=BASE_COLOR, label="Cold / no-disk baseline")
    ax.barh([i + h / 2 for i in y], tier2_ms, height=h, color=CURR_COLOR, label="Tier-2 NVMe restore")
    ax.set_xscale("log")
    ax.set_xlim(30, 180000)
    ax.set_xticks([50, 200, 1000, 5000, 25000])
    ax.set_xticklabels(["50", "200", "1k", "5k", "25k"])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_yticks(y, t2_labels)
    ax.invert_yaxis()
    ax.grid(axis="x", color=GRID)

    for i, (cm, tm, sp) in enumerate(zip(cold_ms, tier2_ms, speedups)):
        cm_lbl = f"{cm / 1000:.2f} s" if cm >= 1000 else f"{cm:.0f} ms"
        ax.text(cm * 1.15, i - h / 2, cm_lbl, va="center", ha="left",
                fontsize=8.8, color=BASE_COLOR, weight="bold")
        ax.text(tm * 1.15, i + h / 2, f"{tm:.0f} ms ({sp:.1f}×)", va="center", ha="left",
                fontsize=8.8, color=CURR_COLOR, weight="bold")

    # Panel B: Offload & 512K scaling (decode throughput + free VRAM annotation)
    ax = axes[1]
    ax.set_title("Offload & NVMe Engram  ·  live decode (tok/s)", loc="left",
                 fontsize=12, weight="bold", color=INK, pad=12)
    off_map = {r["mode"]: r for r in off}
    modes = [
        ("320K all-VRAM (ref)", "320K All-VRAM\n(ref, RAM Engram)", CURR_COLOR),
        ("512K KV host + 80K ring", "512K KV host\n+ 80K ring", ACCENT),
        ("320K NVMe Engram (2 GiB)", "320K NVMe Engram\n(s3fifo 2 GiB)", "#0f766e"),
        ("320K expert RAM (3 GiB)", "320K Expert RAM\n(3 GiB offloaded)", WARN),
    ]
    oy = list(range(len(modes)))
    tps_vals = [float(off_map[k]["live_eval_tps"]) for k, _, _ in modes]
    vram_vals = [float(off_map[k]["free_vram_gib"]) for k, _, _ in modes]
    colors = [c for _, _, c in modes]

    ax.barh(oy, tps_vals, height=0.52, color=colors)
    ax.set_yticks(oy, [lbl for _, lbl, _ in modes])
    ax.invert_yaxis()
    ax.set_xlim(0, 505)
    ax.set_xticks([0, 100, 200, 300, 400])
    ax.set_xlabel("Live --eval speculative decode (tok/s)", color=MUTED, fontsize=10)
    ax.grid(axis="x", color=GRID)

    for i, (tps, fv) in enumerate(zip(tps_vals, vram_vals)):
        ax.text(tps - 12, i, f"{tps:.1f} tok/s", va="center", ha="right",
                fontsize=9.5, color="white", weight="bold")
        ax.text(495, i, f"{fv:.2f} GiB free", va="center", ha="right",
                fontsize=8.6, color=CURR_COLOR, weight="bold",
                bbox=dict(boxstyle="round,pad=0.25", facecolor=BG_SOFT, edgecolor=GRID, lw=0.8))

    # Note 512K no-ring M=1 comparison & NVMe prefill parity
    nr = off_map["512K KV host (no ring)"]
    rr = off_map["512K KV host + 80K ring"]
    s3 = off_map["320K NVMe Engram (2 GiB)"]
    ref = off_map["320K all-VRAM (ref)"]
    note = (
        f"512K M=1: {nr['m1_decode_tps']} (no ring, {nr['free_vram_gib']} GiB free) "
        f"→ {rr['m1_decode_tps']} tok/s (+80K ring)  ·  "
        f"33K prefill: {float(s3['cold_33k_prefill_tok_s']):,.0f} vs. {float(ref['cold_33k_prefill_tok_s']):,.0f} tok/s"
    )
    fig.text(0.54, 0.50 / fig.get_figheight(), note, fontsize=8.4, color=MUTED,
             ha="center", va="bottom")

    save_figure(fig, "05_tier2_nvme_and_offload.png", legend_ax=axes[0], legend_ncol=2)


if __name__ == "__main__":
    plot_01_overview()
    plot_02_context_and_vram()
    plot_03_concurrent_serving()
    plot_04_agent_reuse_and_accuracy()
    plot_05_tier2_nvme_and_offload()
    print("Rendered 5 figures in benchmarks/figures/")
