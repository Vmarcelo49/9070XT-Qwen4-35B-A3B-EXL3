"""Exercise overlapping HTTP generations on one HIP engine, optionally with real weights."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import http.client
import json
import os
import re
import subprocess
import tempfile
import threading
import time


@contextmanager
def server(binary, model_dir, *options):
    args = [binary, "--host", "127.0.0.1", "--port", "0", "--model-name", "qwen4",
            "--ctx", "8192", "--prefix-cache-slots", "4", "--no-vision",
            "--continuous-batch", "4", *options]
    if model_dir:
        args.extend(["--load-weights", "--model-dir", model_dir])
    with tempfile.TemporaryFile() as log:
        proc = subprocess.Popen(args, stdout=log, stderr=log, env=dict(os.environ, QWEN4_ENGRAM_RAM="async"))
        try:
            deadline = time.monotonic() + 100
            while time.monotonic() < deadline and proc.poll() is None:
                data = os.pread(log.fileno(), 1 << 20, 0)
                match = re.search(rb"server listening on http://127.0.0.1:(\d+)", data)
                if match:
                    yield int(match[1])
                    return
                time.sleep(0.05)
            raise RuntimeError(os.pread(log.fileno(), 1 << 20, 0).decode()[-1024:])
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                    raise
            assert proc.returncode == 0, proc.returncode


def request(port, route, body=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    try:
        if body is None:
            conn.request("GET", route)
        else:
            conn.request("POST", route, json.dumps(body), {"Content-Type": "application/json"})
        reply = conn.getresponse()
        raw = reply.read()
        assert reply.status == 200, (route, reply.status, raw[:256])
        if body and body.get("stream"):
            return raw
        return json.loads(raw)
    finally:
        conn.close()


def overlap(port, items):
    start = threading.Barrier(len(items), timeout=10)

    def run(args):
        start.wait()
        return request(port, *args)

    with ThreadPoolExecutor(len(items)) as pool:
        return list(pool.map(run, items))


def chat(i, size=32):
    text = f"Write {12+i} Python examples of list comprehensions. Include full code."
    return "/v1/chat/completions", dict(
        model="qwen4", messages=[dict(role="user", content=text)], max_tokens=size,
        temperature=0, presence_penalty=0, seed=15 + i, reasoning_effort="off", use_prefix_cache=False)


def check_batch(port):
    def metrics():
        return request(port, "/v1/metrics")["engine"]

    assert metrics()["max_decode_batch"] == 4
    tasks = [chat(i, n) for i, n in enumerate([48, 15, 28, 37, 29, 12])]
    # Exercise different page offsets, the sparse indexer and a full batch refill.
    tasks[0][1]["messages"][0]["content"] += "\n" + "sample text " * 1100
    tasks[2][1].update(temperature=0.7, top_k=20, presence_penalty=1.2)
    serial = [request(port, *task) for task in tasks]
    assert all(r["timings"]["batched_decode_tokens"] == 0 for r in serial)
    replies = overlap(port, tasks)
    for i, (one, batch) in enumerate(zip(serial, replies)):
        assert one["choices"][0]["message"] == batch["choices"][0]["message"], i
        assert one["usage"]["completion_tokens"] == batch["usage"]["completion_tokens"], i
    total = sum(r["timings"]["batched_decode_tokens"] for r in replies)
    assert total == metrics()["batched_decode_tokens"] > 0

    # A second decoder may restore a non-aligned prefix while the first is
    # extending it. A later single request must still see the original state.
    route, base = chat(6, 1)
    base.update(use_prefix_cache=True)
    request(port, route, base)
    repeated = overlap(port, [(route, dict(base, max_tokens=n)) for n in (24, 28, 32, 36)])
    assert all(r["usage"]["prompt_tokens_details"]["cached_tokens"] > 0 for r in repeated)
    follow = request(port, route, dict(base, max_tokens=24))
    assert repeated[0]["choices"][0]["message"] == follow["choices"][0]["message"]

    # Include the streaming adapters in one batch and check each terminal event.
    streaming = [
        (route, dict(chat(7)[1], stream=True)),
        ("/v1/responses", dict(model="qwen4", input="Explain a Python loop.", max_output_tokens=32,
                               stream=True, reasoning=dict(effort="off"))),
        ("/v1/messages", dict(model="qwen4", messages=chat(8)[1]["messages"], max_tokens=32, stream=True)),
    ]
    before = metrics()["batched_decode_tokens"]
    stream_replies = overlap(port, streaming)
    for raw, marker in zip(stream_replies, (b"[DONE]", b"response.completed", b"message_stop")):
        assert marker in raw or (marker == b"response.completed" and b"response.incomplete" in raw), raw[-256:]
    assert metrics()["batched_decode_tokens"] > before
    print(f"PASS serial parity, refill, shared prompt and streaming APIs ({total} overlapping tokens)")


def check_speculative(port, real):
    # A lone request should use the original MTP loop, including after a
    # potentially disconnected stream has yielded its state to another job.
    def single():
        result = request(port, *chat(9, 32))
        timing = result["timings"]
        assert timing["batched_decode_tokens"] == 0
        if real:
            assert timing["speculative_drafted"] > 0
        return result["choices"][0]["message"]

    baseline = single()
    route, body = chat(11, 256)
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    try:
        conn.request("POST", route, json.dumps(dict(body, stream=True)), {"Content-Type": "application/json"})
        with conn.getresponse() as stream:
            assert stream.status == 200
            for line in stream:
                if b'"delta"' in line and b'"role"' not in line:
                    break
            else:
                raise AssertionError("stream stopped before producing a token")
            assert request(port, "/health")["status"] == "ok"
            running = request(port, "/v1/metrics")
            assert running["requests_total"] == 1
            assert running["engine"]["max_seq_len"] == 8192
            joined = request(port, *chat(12, 12))
            assert joined["timings"]["batched_decode_tokens"] > 0
    finally:
        conn.close()
    # Wait for the server to observe the disconnect before checking the single path.
    deadline = time.monotonic() + 10
    while request(port, "/v1/metrics")["requests_total"] < 3:
        assert time.monotonic() < deadline, "disconnected request did not retire"
        time.sleep(0.02)
    assert baseline == single()
    print("PASS speculative decode, late arrival and client disconnect")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="build/qwen4_server")
    parser.add_argument("--model-dir")
    args = parser.parse_args()
    with server(args.binary, args.model_dir, "--no-speculative") as port:
        check_batch(port)
    with server(args.binary, args.model_dir) as port:
        check_speculative(port, bool(args.model_dir))
