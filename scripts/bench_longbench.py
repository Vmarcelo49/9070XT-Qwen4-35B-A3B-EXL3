"""Capture first-turn agent requests and replay LongBench v2 inputs on a warm worker."""

import argparse
import asyncio
from contextlib import asynccontextmanager
import hashlib
from http.server import HTTPServer
import json
from pathlib import Path
from queue import Queue
import re
import secrets
import subprocess
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic
from unittest.mock import patch

import httpx
from tokenizers import Tokenizer

from gateway import api
from gateway.keys import Store
from inference.language.runtime import verify
from tools import bench_agent_clients
from tools.check_agent_profiles import Chat, commands

from longbench_results import CAP, ITEMS, counters, load, plan, target_tokens


def load_sources(directory):
    def verified(name, digest):
        raw = (directory / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"Unexpected {name} revision")
        return raw.decode()

    template = verified("0shot_cot.txt", "6cc33d92fd8f611662b756c1f10f302c541ca005b58c46d5f3188ac3a939bfe8")
    dataset = json.loads(verified("data.json", "15d61c22d92c96900b3c4948b6aeea218d3214b676a65df48e7b8555604c7fe2"))
    return template, {item["_id"]: item for item in dataset}


def load_inputs(directory, tokenizer):
    template, dataset = load_sources(directory)
    inputs = {}
    for domain, item_id in ITEMS.items():
        item = dataset[item_id]
        text = template.replace("$DOC$", item["context"].strip()).replace("$Q$", item["question"].strip())
        for letter in "ABCD":
            text = text.replace(f"$C_{letter}$", item["choice_" + letter].strip())
        inputs[domain] = tokenizer.encode(text, add_special_tokens=False).ids
        if len(inputs[domain]) < 327680:
            raise ValueError("Source too short")
    return inputs


def truncate(tokenizer, ids, n):
    # LongBench v2 pred.py keeps the head and tail of the formatted prompt.
    half = n // 2
    return tokenizer.decode(ids[:half] + ids[-half:]).strip()


def matched_prompt(tokenizer, ids, n, digest):
    # Temporary CLI paths can shift calibration by a few tokens. Recover
    # the exact original head/tail cut within the length tolerance.
    for step in range(0, 33, 2):
        for offset in ((step, -step) if step else (0,)):
            text = truncate(tokenizer, ids, n + offset)
            if hashlib.sha256(text.encode()).hexdigest() == digest:
                return text
    raise ValueError(f"Cannot reproduce prompt {digest} near {n} tokens")


def prepare(client, effort, root, port, key):
    work, env, _, cmd = commands(client, root, port, key)
    if client == "omp":
        config = root / "home/.omp/agent/models.yml"
        cmd += ["--thinking", effort]
    else:
        config = root / "provider.yml"
        cmd += ["-"]
    text = re.sub(r"contextWindow: \d+", "contextWindow: 327680", config.read_text())
    text = re.sub(r"maxTokens: \d+", f"maxTokens: {CAP}", text)
    text = re.sub(r"reasoningEffort: .*", f'reasoningEffort: "{effort}"', text)
    # DSH expects a named reasoning level here. The request mode is set above.
    text = re.sub(r"reasoning: (high|low)", "reasoning: high", text)
    config.write_text(text)
    return work, env, cmd


def capture(client, mode, root, text):
    # The CLIs see a local ACK. Replay only their first turn, never invoke their tools.
    with HTTPServer(("127.0.0.1", 0), Chat) as server:
        server.calls = Queue()
        thread = Thread(target=server.serve_forever, args=(.01,), daemon=True)
        thread.start()
        try:
            work, env, cmd = prepare(client, mode, root, server.server_port, "offline-example")
            result = subprocess.run(cmd, cwd=work, env=env, input=text, text=True,
                                    capture_output=True, timeout=45)
        finally:
            server.shutdown()
            thread.join()
        if result.returncode or server.calls.qsize() != 1:
            raise RuntimeError(result.stderr[-300:])
        path, body, _ = server.calls.get()
        if path != "/v1/chat/completions" or not body["stream"] or body["model"] != "qwen4":
            raise ValueError("Unexpected CLI request")
        return body


async def measure(root, keys, args, tokenizer, inputs):
    def issue():
        kid = keys.change("request", owner="bench", purpose="loopback", scopes=["qwen4:chat", "context.long"])
        return keys.change("issue", kid)

    release = verify("qwen4").name
    engine = api.engine
    streams, wire, metrics = [], [], []

    def valid_utf8(raw):
        try:
            raw.decode()
            return True
        except UnicodeDecodeError:
            return False

    class ObserverJSON:
        # Some SSE frames contain only part of a UTF-8 character. Recover the
        # metadata for timing without changing bytes forwarded by the gateway.
        @staticmethod
        def loads(raw):
            try:
                return json.loads(raw)
            except UnicodeDecodeError:
                return json.loads(raw.decode("utf-8", errors="replace"))

    async def inspect(request):
        if request.method == "POST":
            body = json.loads(request.content)
            if body.get("stream"):
                intact = any(query in part.get("text", "") for msg in body["messages"] if msg["role"] == "user"
                             for part in msg["content"] if isinstance(part, dict))
                effort = "off" if body.get("enable_thinking") is False else body.get("reasoning_effort")
                wire.append((intact, effort, body.get("max_completion_tokens")))

    @asynccontextmanager
    async def observed(*a, **kw):
        async with engine(*a, **kw) as client:

            async def snapshot():
                # Read counters under the same exclusive engine lease as this request.
                reply = await client.request("GET", "/v1/metrics", content=b"{}")
                reply.raise_for_status()
                metrics.append(counters(reply.json()))

            await snapshot()
            client.event_hooks["request"].append(inspect)
            yield client
            await snapshot()

    async def launch(client, mode, text, *, near_limit=False):
        nonlocal query
        query = text
        streams.clear()
        wire.clear()
        metrics.clear()
        with TemporaryDirectory(dir=root) as d:
            body = await asyncio.to_thread(capture, client, mode, Path(d), text)
        # DSH estimates prose length differently and can leave only one
        # completion token near the window. Control the replay budget only.
        native_cap = body["max_completion_tokens"]
        if native_cap != CAP:
            if client != "dsh" or not near_limit or not 0 < native_cap < CAP:
                raise ValueError(f"Unexpected client token cap {native_cap}")
            body["max_completion_tokens"] = CAP
        headers = {"Authorization": "Bearer " + issue()}
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", timeout=210, trust_env=False) as conn:
            start = monotonic()
            reply = await conn.post("/v1/chat/completions", headers=headers, json=body)
            elapsed = round(1000 * (monotonic() - start))
            reply.raise_for_status()
        events = [line[6:] for line in reply.content.split(b"\n") if line.startswith(b"data: {")]
        invalid_frames = sum(not valid_utf8(event) for event in events)
        finish = [c["finish_reason"] for event in events
                  for c in ObserverJSON.loads(event).get("choices", []) if c.get("finish_reason")]
        if len(finish) != 1:
            raise ValueError(f"Unexpected finish reasons: {finish}")
        if len(metrics) != 2 or wire != [(True, mode, CAP)] or len(streams) != 1:
            raise RuntimeError((wire, metrics, streams))
        req, = streams
        count, tokens, ttft, decode = (b - a for a, b in zip(*metrics))
        if (count != 1 or req["cached"] or tokens != req["out"] or tokens < 2
                or ttft <= 0 or decode <= 0 or req["tools"] != (6 if client == "omp" else 13)):
            raise ValueError((req, metrics))
        return dict(release=release, native_cap=native_cap, invalid_frames=invalid_frames,
                    tools=req["tools"], prompt=req["prompt"], cached=req["cached"],
                    output=tokens, engine_ttft_ms=round(ttft, 3), gateway_first_ms=req["ttft_ms"],
                    decode_ms=round(decode, 3), wall_ms=elapsed, finish=finish[0],
                    sha256=hashlib.sha256(text.encode()).hexdigest())

    query = ""
    reference = load(args.match) if args.match else {}
    done = set()
    expected = set(plan())
    if args.output.exists():
        for line in args.output.read_text().splitlines():
            row = json.loads(line)
            if row["release"] != release:
                raise ValueError("Cannot resume with a different build")
            cell = tuple(row[k] for k in ("context_k", "domain", "effort", "client"))
            if cell in done or cell not in expected:
                raise ValueError(f"Duplicate or unexpected measurement {cell}")
            if reference and row["sha256"] != reference[cell]["sha256"]:
                raise ValueError(f"Cannot resume with a different prompt {cell}")
            done.add(cell)
    if done == expected:
        return
    with (patch.object(api, "engine", observed),
          patch.object(bench_agent_clients, "json", ObserverJSON),
          args.output.open("a") as out):
        async with bench_agent_clients.local_gateway(root, keys, streams) as port:
            async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", timeout=180, trust_env=False) as conn:
                warmup = await conn.post("/v1/chat/completions", headers={"Authorization": "Bearer " + issue()},
                                         json={"model": "qwen4", "messages": [{"role": "user", "content": "ACK"}],
                                               "enable_thinking": False, "max_tokens": 12, "temperature": 0})
                warmup.raise_for_status()
            await asyncio.sleep(3.5)
            overhead = {}
            for size, domain, mode, client in plan():
                if (size, domain, mode, client) in done:
                    continue
                if (client, mode) not in overhead:
                    probe = await launch(client, mode, truncate(tokenizer, inputs["code"], 2048))
                    overhead[client, mode] = probe["prompt"] - 2048
                    print("Calibration", client, mode, overhead[client, mode], flush=True)
                target = target_tokens(size)
                n = target - overhead[client, mode]
                if reference:
                    digest = reference[size, domain, mode, client]["sha256"]
                    text = matched_prompt(tokenizer, inputs[domain], n, digest)
                else:
                    text = truncate(tokenizer, inputs[domain], n)
                data = await launch(client, mode, text, near_limit=(size == 320))
                if abs(data["prompt"] - target) > 32:
                    raise ValueError(f"Prompt length outside tolerance for {target}: {data}")
                row = dict(context_k=size, domain=domain, effort=mode, client=client, **data)
                print(json.dumps(row), file=out, flush=True)
                print(size, domain, mode, client, data["prompt"], data["output"],
                      data["engine_ttft_ms"], data["decode_ms"], data["finish"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--match", type=Path, help="Reproduce user text hashes from a complete prior sweep")
    parser.add_argument("--tokenizer", default="build/tokenizer.json")
    args = parser.parse_args()
    tokenizer = Tokenizer.from_file(args.tokenizer)
    inputs = load_inputs(args.directory, tokenizer)
    with TemporaryDirectory() as temp:
        root = Path(temp)
        keys = Store(root / "store", secrets.token_bytes(32))
        try:
            asyncio.run(measure(root, keys, args, tokenizer, inputs))
        finally:
            keys.db.close()
