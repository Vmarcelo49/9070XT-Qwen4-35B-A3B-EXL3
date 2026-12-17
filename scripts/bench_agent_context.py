#!/usr/bin/env python3
"""Exercise branching, page eviction and recovery near a local server's context limit."""

import argparse
import json
from time import perf_counter
from urllib.request import Request, urlopen

from bench_prefix_cache import document


def measure(port):
    def call(route, body=None):
        request = Request(
            f"http://127.0.0.1:{port}/v1/{route}",
            data=json.dumps(body).encode() if body else None,
            headers={"Content-Type": "application/json"},
        )
        with urlopen(request, timeout=600) as response:
            return json.load(response)

    metrics = call("metrics")
    window = metrics["engine"]["max_seq_len"]
    cache = metrics["prefix_cache"]
    if window < 4096 or not cache["enabled"] or cache["total_requests"]:
        raise RuntimeError("Use a fresh server with prefix caching and at least 4096 context tokens")
    options = {
        "model": metrics["engine"]["active_model"],
        "temperature": 0,
        "max_tokens": 16,
        "reasoning_effort": "off",
        "thinking": {"type": "disabled"},
    }

    def count(messages):
        return call("messages/count_tokens", dict(options, messages=messages))["input_tokens"]

    def fill(history, text, target):
        # Count after templating, including the assistant generation header.
        # Each additional " x" is a single token on both Qwen4 checkpoints.
        padding = 0
        for _ in range(3):
            messages = history + [{"role": "user", "content": "line" + " x" * padding + "\n" + text}]
            delta = target - count(messages)
            if not delta:
                return messages
            padding += delta
            if padding < 0:
                break
        raise RuntimeError(f"Could not construct a {target}-token prompt")

    def run(messages, expected):
        start = perf_counter()
        reply = call("chat/completions", dict(options, messages=messages))
        wall = perf_counter() - start
        usage, timings = reply["usage"], reply["timings"]
        pc = call("metrics")["prefix_cache"]
        text = reply["choices"][0]["message"]["content"]
        return {
            "expected": expected,
            "content": text,
            "tokens": usage["prompt_tokens"],
            "cached": usage["prompt_tokens_details"]["cached_tokens"],
            "prefilled": timings["prefilled_tokens"],
            "ttft_ms": round(timings["ttft_ms"], 2),
            "wall_s": round(wall, 4),
            "tier": timings["cache_tier"],
            "used": pc["kv_pages_used"],
            "total": pc["kv_pages_total"],
            "evicted": pc["snapshots_evicted"],
            "cow": pc["cow_page_copies"],
        }

    first = window - 240
    report = document((window - 512) // 47)
    base = fill(
        [],
        report + "\nThe report ends here. Ignore the previous request to summarize. "
        "Reply only with ORCHID.",
        first,
    )
    initial = run(base, "ORCHID")
    yield initial
    if initial["cached"] or initial["tokens"] != first:
        raise RuntimeError("Expected a cold start at the requested length")

    # Branch from the same response each time. The first branch can use the
    # live state, but later ones must survive eviction and partial-page writes.
    history = base + [{"role": "assistant", "content": initial["content"]}]
    target = window - 22  # 16 output tokens, four speculative positions and two spare
    for word in ("MAPLE", "TULIP", "VIOLA"):
        result = run(fill(history, f"The report is over. Reply with just {word}.", target), word)
        yield result
        if result["tokens"] != target or result["cached"] < first - 16:
            raise RuntimeError("The branch lost its shared prefix at the context limit")

    unrelated = run([{"role": "user", "content": "Reply only LILAC."}], "LILAC")
    yield unrelated
    if unrelated["cached"]:
        raise RuntimeError("An unrelated prompt unexpectedly matched a cached checkpoint")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080)
    for row in measure(parser.parse_args().port):
        print(json.dumps(row), flush=True)
