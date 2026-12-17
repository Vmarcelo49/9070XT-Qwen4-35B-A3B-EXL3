"""Replay two published LongBench v2 questions on the same NumPy source tree."""

import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import secrets
from tempfile import TemporaryDirectory

import httpx
from tokenizers import Tokenizer

from bench_longbench import Store, bench_agent_clients, capture, load_sources, verify
from longbench_results import CLIENTS, REUSE_SIZES

IDS = ("66fb77e7bb02136c067c7db1", "66fa5fbcbb02136c067c6959")


def prompts(directory, tokenizer):
    template, items = load_sources(directory)
    doc = items[IDS[0]]["context"]
    if doc != items[IDS[1]]["context"]:
        raise ValueError("Expected a shared repository")
    # Keep the same document slice for both questions, including the same cut point.
    head = tokenizer.encode(doc[:500000], add_special_tokens=False).ids
    tail = tokenizer.encode(doc[-500000:], add_special_tokens=False).ids
    for size in REUSE_SIZES:
        half = size * 512
        if min(len(head), len(tail)) < half:
            raise ValueError("Insufficient source tokens")
        source = tokenizer.decode(head[:half] + tail[-half:])
        pair = []
        for item_id in IDS:
            item = items[item_id]
            text = template.replace("$DOC$", source).replace("$Q$", item["question"].strip())
            for letter in "ABCD":
                text = text.replace(f"$C_{letter}$", item["choice_" + letter].strip())
            pair.append(text)
        yield size, pair


async def measure(root, keys, pairs, output, check_changed):
    def issue():
        kid = keys.change("request", owner="bench", purpose="loopback", scopes=["qwen4:chat", "context.long"])
        return {"Authorization": "Bearer " + keys.change("issue", kid)}

    release = verify("qwen4").name
    async with bench_agent_clients.local_gateway(root, keys, []) as port:
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", timeout=210, trust_env=False) as conn:
            async def send(headers, body):
                res = await conn.post("/v1/chat/completions", headers=headers, json=body)
                res.raise_for_status()
                return res.json()

            await send(issue(), dict(model="qwen4", messages=[dict(role="user", content="ACK")], max_tokens=4))
            await asyncio.sleep(3.5)
            for size, (a, b) in pairs:
                for client in CLIENTS:
                    headers = issue()
                    with TemporaryDirectory(dir=root) as d:
                        body = await asyncio.to_thread(capture, client, "high", Path(d), a)
                    body.pop("stream_options", None)
                    body.update(stream=False, temperature=0, max_completion_tokens=8)
                    field, = [part for msg in body["messages"] if msg["role"] == "user"
                              for part in msg["content"] if isinstance(part, dict) and a in part.get("text", "")]
                    original = field["text"]
                    for turn, text in (("first", a), ("changed", b), ("return", a)):
                        field["text"] = original.replace(a, text)
                        response = await send(headers, body)
                        t, u = response["timings"], response["usage"]
                        digest = hashlib.sha256(json.dumps(response["choices"], sort_keys=True).encode()).hexdigest()
                        row = dict(release=release, source_k=size, client=client, turn=turn,
                                   prompt=u["prompt_tokens"], cached=u["prompt_tokens_details"]["cached_tokens"],
                                   prefilled=t["prefilled_tokens"], tier=t["cache_tier"], ttft_ms=t["ttft_ms"],
                                   question_sha256=hashlib.sha256(text.encode()).hexdigest(), output_sha256=digest)
                        print(json.dumps(row), file=output, flush=True)
                        print(size, client, turn, row["cached"], row["prefilled"], row["ttft_ms"], flush=True)
                        if turn == "changed":
                            warm_choices = response["choices"]
                    if check_changed:
                        # Run after the timed sequence. A new scope clears the prefix cache.
                        field["text"] = original.replace(a, b)
                        control = await send(issue(), body)
                        if control["usage"]["prompt_tokens_details"]["cached_tokens"] != 0:
                            raise ValueError("Expected a cold replay")
                        if control["choices"] != warm_choices:
                            raise ValueError(f"Changed question differs on cold replay at {size}K {client}")
                        print(size, client, "changed question matches cold replay", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tokenizer", default="build/tokenizer.json")
    parser.add_argument("--check-changed", action="store_true",
                        help="Verify the second question against a cold replay after each sequence")
    args = parser.parse_args()
    pairs = list(prompts(args.directory, Tokenizer.from_file(args.tokenizer)))
    with TemporaryDirectory() as tmp, args.output.open("x") as out:
        root = Path(tmp)
        keys = Store(root / "store", secrets.token_bytes(32))
        try:
            asyncio.run(measure(root, keys, pairs, out, args.check_changed))
        finally:
            keys.db.close()
