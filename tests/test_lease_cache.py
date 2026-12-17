"""Exercise the private scheduler protocol on a real worker, with or without weights."""
import argparse
from contextlib import contextmanager
import http.client
import json
import os
import secrets
import socket
import subprocess


@contextmanager
def worker(binary, model_dir, scoped):
    args = [binary, "--host", "127.0.0.1", "--port", "0", "--model-name", "qwen4",
            "--ctx", "8192", "--prefix-cache-slots", "8", "--no-vision"]
    if model_dir:
        args += ["--load-weights", "--model-dir", model_dir]
    parent, child = socket.socketpair()
    with parent, child, parent.makefile("rb") as events:
        parent.settimeout(90)
        env = dict(os.environ, QWEN4_LEASE_FD=str(child.fileno()), QWEN4_ENGRAM_RAM="sync")
        if scoped:
            env["QWEN4_LEASE_SCOPED"] = "1"
        else:
            env.pop("QWEN4_LEASE_SCOPED", None)
        proc = subprocess.Popen(args, env=env, pass_fds=(child.fileno(),))
        child.close()
        try:
            yield parent, events
            parent.shutdown(socket.SHUT_WR)
            assert proc.wait(timeout=15) == 0
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()


@contextmanager
def lease(worker_io, scope=""):
    control, events = worker_io
    key = secrets.token_hex(32)
    control.sendall((key + scope).encode("ascii"))
    port = int(events.readline())

    def request(path, body=None, status=200):
        client = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        try:
            headers = {"Authorization": "Bearer " + key, "Content-Type": "application/json"}
            if body is None:
                client.request("GET", path, headers=headers)
            else:
                client.request("POST", path, json.dumps(body), headers)
            reply = client.getresponse()
            raw = reply.read()
            assert reply.status == status, (reply.status, path, raw[:100])
            return json.loads(raw)
        finally:
            client.close()

    yield request
    control.sendall(b"!")
    assert events.readline() == b"OK\n"


def exercise(binary, model_dir, scoped):
    messages = [{"role": "system", "content": "Answer briefly. " * 70},
                {"role": "user", "content": "Reply with OK."}]
    body = dict(model="qwen4", messages=messages, temperature=0, presence_penalty=0,
                reasoning_effort="off", max_tokens=4)
    a, b, anonymous = "a"*64, "b"*64, "0"*64
    cases = [(a, False), (a, True), (b, False), (a, False), (anonymous, False),
             (anonymous, False), (a, False)] if scoped else [("", False), ("", False)]
    with worker(binary, model_dir, scoped) as io:
        conversation = None
        for scope, hit in cases:
            with lease(io, scope) as request:
                metrics = request("/v1/metrics")
                assert metrics["requests_total"] == 0
                assert bool(metrics["prefix_cache"]["active_snapshots"]) == hit
                if not hit:
                    assert metrics["tokenizer_cache"]["entries"] == 0
                    assert metrics["prefix_cache"]["total_requests"] == 0
                if conversation:
                    request("/v1/conversations/" + conversation, status=404)
                else:
                    conversation = request("/v1/conversations", {})["id"]
                result = request("/v1/chat/completions", body)
                usage = result["usage"]
                cached = usage["prompt_tokens_details"]["cached_tokens"]
                assert (cached == usage["prompt_tokens"] if hit else cached == 0), usage
                print(f"scoped={scoped} expected_hit={hit} cached={cached}/{usage['prompt_tokens']}")
                if hit:
                    follow = messages + [dict(role="assistant", content="OK"),
                                         dict(role="user", content="Say OK again.")]
                    r = request("/v1/chat/completions", dict(body, messages=follow, temperature=0.7))
                    assert r["usage"]["prompt_tokens_details"]["cached_tokens"] > 50


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="build/qwen4_server")
    parser.add_argument("--model-dir")
    args = parser.parse_args()
    for scoped in (False, True):
        exercise(args.binary, args.model_dir, scoped)
