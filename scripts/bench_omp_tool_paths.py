#!/usr/bin/env python3
"""Measure exact read-tool arguments on seeded OMP prompts without executing tools."""
import argparse
import hashlib
import json
from http.server import HTTPServer
from statistics import median
from threading import Thread
from urllib.request import Request, urlopen

from test_omp_effort import Recorder
from test_omp_integration import OmpSandbox, resolve_omp_binary

PATHS = (
    "only.txt", "report0.txt", "README.md", "status.txt", "src/index.ts", "app.py",
    "my-file.tsx", "test_api_cache_perf.cpp", "lib/foo_bar.cpp", "test-file-01.js",
    "docs/gateway.md", "logs/2026-11-04.log", "setup.cfg", "data/setup-1.json",
    "CMakeLists.txt", "test_model.py",
)


def capture(thinking):
    # Only the local recorder sees the CLI. It returns HTTP 400, so no
    # generated tool call reaches the agent or touches the filesystem.
    with HTTPServer(("127.0.0.1", 0), Recorder) as recorder:
        recorder.requests = []
        url = f"http://127.0.0.1:{recorder.server_port}"
        sandbox = OmpSandbox(resolve_omp_binary(None), url, url + "/v1", "qwen4")
        thread = Thread(target=recorder.serve_forever, daemon=True)
        thread.start()
        try:
            sandbox.run_cli(["--model", "local-oai-comp/qwen4", "--offline", "--no-session", "--no-title",
                             "--no-tools", "--tools", "read,grep,glob,edit,write,bash", "--thinking", thinking,
                             "-p", "Reply OK."], timeout=20)
        finally:
            recorder.shutdown()
            thread.join()
            sandbox.cleanup()
    [(path, body)] = recorder.requests
    if path != "/v1/chat/completions" or len(body.get("tools", [])) != 6:
        raise RuntimeError("Expected a Chat Completions request with the six coding tools")
    body.pop("stream_options", None)
    body.pop("max_completion_tokens", None)
    body.update(stream=False, max_tokens=256)
    # OMP includes its working directory in the system prompt. Pin just the
    # random sandbox path so a pair of runs uses the same input with each seed.
    sandbox_path = json.dumps(str(sandbox.tmp_dir))[1:-1]
    return json.loads(json.dumps(body).replace(sandbox_path, "/tmp/omp_benchmark"))


def measure(args):
    body = capture(args.thinking)
    body["model"] = args.model
    template_hash = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    url = f"http://127.0.0.1:{args.port}/v1/chat/completions"

    def call(text, seed):
        user = body["messages"][-1]
        if isinstance(user["content"], str):
            user["content"] = text
        else:
            user["content"][-1]["text"] = text
        request = Request(url, data=json.dumps(dict(body, seed=seed)).encode(),
                          headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=120) as response:
            return json.load(response)

    call("Reply with only ACK without using tools.", 91)
    times = []
    correct = 0
    for index, name in enumerate(PATHS):
        query = (f"Call the read tool once on path `{name}` in the current directory. "
                 "Return just the word from the file. Do not use other tools.")
        failed = []
        for sample in range(args.samples):
            seed = args.seed + index * args.samples + sample
            result = call(query, seed)
            times.append(result["timings"]["total_ms"])
            calls = result["choices"][0]["message"].get("tool_calls") or []
            fn = calls[0]["function"] if len(calls) == 1 else {}
            try:
                fields = json.loads(fn.get("arguments", "{}"))
            except ValueError:
                fields = {}
            path = fields.get("path") if isinstance(fields, dict) else None
            if fn.get("name") == "read" and path in (name, "./" + name):
                correct += 1
            else:
                failed.append(seed)
        print(json.dumps({"path": name, "samples": args.samples, "failed_seeds": failed}), flush=True)
    print(json.dumps({"thinking": args.thinking, "template_sha256": template_hash,
                      "first_seed": args.seed, "correct": correct, "total": len(times),
                      "median_engine_ms": round(median(times), 2)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--model", default="qwen4")
    parser.add_argument("--thinking", choices=["off", "low", "high", "xhigh"], default="low")
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--seed", type=int, default=405)
    options = parser.parse_args()
    if options.samples < 1:
        parser.error("--samples must be positive")
    measure(options)
