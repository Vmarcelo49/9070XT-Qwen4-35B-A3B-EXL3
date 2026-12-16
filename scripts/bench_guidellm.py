#!/usr/bin/env python3
"""Run GuideLLM 0.9.0 against a dedicated, already running qwen4_server."""

import argparse
import csv
import json
import os
import subprocess
from pathlib import Path
from urllib.request import urlopen


def snapshot(target, path):
    with urlopen(target + "/v1/metrics", timeout=10) as response:
        path.write_bytes(response.read())


def run(directory, target, model_dir, streams, count, prompt, speculative=True):
    """Use the synchronous profile when streams is None, otherwise sweep the given levels."""
    directory.mkdir()
    body = dict(seed=42, temperature=0.7, reasoning_effort="off")
    if not speculative:
        body["use_speculative_decode"] = False
    backend = dict(kind="openai_http", target=target, model=model_dir.name,
                   request_format="/v1/chat/completions", extras=dict(body=body))
    env = dict(os.environ, HF_HUB_OFFLINE="1", OMP_NUM_THREADS="1",
               TOKENIZERS_PARALLELISM="false", GUIDELLM__DEFAULT_RESULTS_DIR=str(directory.absolute()))
    profile = "synchronous" if streams is None else "concurrent"
    overrides = [] if streams is None else ["--override", "profile.streams", streams]
    snapshot(target, directory / "before.json")
    subprocess.run([
        "guidellm", "run", "--disable-progress",
        "--backend", json.dumps(backend),
        "--tokenizer", json.dumps(dict(kind="hf_auto", model=str(model_dir))),
        "--seed", "kind=static,value=42",
        "--profile", f"kind={profile},prefetch=start", *overrides,
        "--constraint", f"kind=max_requests,count={count}",
        "--data-loader", f"kind=pytorch,prefetch_factor=16,samples={count}",
        "--data", f"kind=synthetic_text,prompt_tokens={prompt},output_tokens=128",
        "--output", "kind=json", "--output", "kind=csv", "--output", "kind=html",
    ], cwd=directory, check=True, env=env)
    snapshot(target, directory / "after.json")
    rows = summarize(directory, speculative)
    levels = [1] if streams is None else [int(n) for n in streams.split(",")]
    if [(row["profile"], row["streams"]) for row in rows] != [(profile, n) for n in levels]:
        raise RuntimeError(f"{directory}: expected {profile} at concurrency levels {levels}")
    if any(row["successful"] != count for row in rows):
        raise RuntimeError(f"{directory}: expected {count} successful requests per level")
    return rows


def summarize(directory, speculative=True):
    report = json.loads((directory / "benchmarks.json").read_text())
    before = json.loads((directory / "before.json").read_text())
    after = json.loads((directory / "after.json").read_text())
    drafted = after["engine"]["speculative_drafted"] - before["engine"]["speculative_drafted"]
    if (drafted > 0) != speculative:
        raise RuntimeError(f"{directory}: unexpected number of speculative drafts ({drafted})")
    rows = []
    for bench in report["benchmarks"]:
        metrics = bench["metrics"]
        counts = metrics["request_totals"]
        if counts["successful"] != counts["total"]:
            raise RuntimeError(f"{directory}: unsuccessful requests {counts}")
        ttft = metrics["time_to_first_token_ms"]["successful"]
        latency = metrics["request_latency"]["successful"]
        strategy = bench["config"]["strategy"]
        rows.append(dict(
            workload=directory.name, profile=strategy["type_"],
            streams=strategy["max_concurrency"],
            successful=counts["successful"], errored=counts["errored"], incomplete=counts["incomplete"],
            duration_s=bench["duration"],
            input_tokens_mean=metrics["prompt_token_count"]["successful"]["mean"],
            output_tokens_mean=metrics["output_token_count"]["successful"]["mean"],
            output_tokens=int(metrics["output_token_count"]["successful"]["total_sum"]),
            requests_s=metrics["requests_per_second"]["successful"]["mean"],
            output_tokens_s=metrics["output_tokens_per_second"]["successful"]["mean"],
            ttft_p50_ms=ttft["median"], ttft_p95_ms=ttft["percentiles"]["p95"],
            itl_p50_ms=metrics["inter_token_latency_ms"]["successful"]["median"],
            latency_p50_s=latency["median"], latency_p95_s=latency["percentiles"]["p95"],
        ))
    for counter, column in [("requests_total", "successful"), ("requests_streaming", "successful"),
                            ("completion_tokens_total", "output_tokens")]:
        if after[counter] - before[counter] != sum(row[column] for row in rows):
            raise RuntimeError(f"{directory}: {counter} differs between GuideLLM and server")
    return rows


def write_summary(output, rows):
    with (output / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path, help="Local checkpoint with the served model ID as its name")
    parser.add_argument("output", type=Path, help="New directory for raw reports and summary.csv")
    parser.add_argument("--target", default="http://127.0.0.1:18081")
    parser.add_argument("--profile", choices=["concurrent", "synchronous"], default="concurrent")
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    model = args.model_dir.absolute()
    target = args.target.rstrip("/")
    if args.profile == "synchronous":
        run(args.output / "warmup", target, model, None, 8, 256)
        results = run(args.output / "short", target, model, None, 64, 256)
        results += run(args.output / "long", target, model, None, 32, 2048)
    else:
        run(args.output / "warmup", target, model, "1,2", 4, 256)
        results = run(args.output / "short", target, model, "1,2,4,8", 64, 256)
        results += run(args.output / "long", target, model, "1,4", 32, 2048)
        results += run(args.output / "no_mtp", target, model, "1", 64, 256, speculative=False)
    write_summary(args.output, results)
    print(args.output / "summary.csv")
