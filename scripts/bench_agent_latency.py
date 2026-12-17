#!/usr/bin/env python3
"""Measure prefill, cache reuse and snapshot churn on a fresh local Qwen4 server."""
import argparse
import json
from time import perf_counter
from urllib.request import Request, urlopen


def workload(turns):
    tools = [dict(type="function", function=dict(
        name=f"read_{i}", description=f"Read part {i} of a report. " * 10,
        parameters=dict(type="object", properties=dict(path=dict(type="string")))))
        for i in range(6)]
    shared = [dict(role="system", content="You are a coding assistant. Follow project conventions. " * 100)]
    shared += [dict(role="system", content=f"Rule {i}: keep changes small and tested. " * 6)
               for i in range(4)]
    branches = {}
    for tag in ("alpha", "beta"):
        branches[tag] = shared + [
            dict(role="user", content=f"Inspect project {tag}. " + "Read the test report below. " * 100),
            dict(role="assistant", content="Ready."),
        ]
    for i in range(3):
        for tag, history in branches.items():
            history.append(dict(role="user", content=f"For {tag} reply only with OK {i}."))
            yield f"{tag}-{i}", history.copy(), tools
            history.append(dict(role="assistant", content=f"OK {i}"))
    history = [dict(role="system", content="You are an assistant for the new project.")]
    for i in range(turns):
        history += [dict(role="user", content=f"Check the status of the test {i}."),
                    dict(role="assistant", content=f"Test {i} passed.")]
    history.append(dict(role="user", content="Say OK."))
    yield "history", history.copy(), []
    history.extend([dict(role="assistant", content="OK"), dict(role="user", content="Say OK again.")])
    yield "follow-up", history, []


def measure(port, turns):
    url = f"http://127.0.0.1:{port}/v1"

    def call(route, data=None):
        req = Request(url + route, data=json.dumps(data).encode() if data else None,
                      headers={"Content-Type": "application/json"})
        with urlopen(req, timeout=180) as response:
            return json.load(response)

    opts = dict(max_tokens=1, temperature=0.7, reasoning_effort="off", seed=42)
    call("/chat/completions", dict(messages=[dict(role="user", content="Hi")], **opts))
    prev = call("/metrics")["prefix_cache"]
    for name, messages, tools in workload(turns):
        start = perf_counter()
        reply = call("/chat/completions", dict(messages=messages, tools=tools, **opts))
        elapsed = (perf_counter() - start) * 1000
        pc = call("/metrics")["prefix_cache"]
        usage, timing = reply["usage"], reply["timings"]
        yield dict(case=name, slots=pc["max_snapshots"], tokens=usage["prompt_tokens"],
                   cached=usage["prompt_tokens_details"]["cached_tokens"],
                   prefilled=timing["prefilled_tokens"], ttft_ms=round(timing["ttft_ms"], 2),
                   elapsed_ms=round(elapsed, 2), tier=timing["cache_tier"],
                   saved=pc["snapshots_saved"] - prev["snapshots_saved"],
                   evicted=pc["snapshots_evicted"] - prev["snapshots_evicted"])
        prev = pc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--turns", type=int, default=48)
    args = parser.parse_args()
    for result in measure(args.port, args.turns):
        print(json.dumps(result), flush=True)
