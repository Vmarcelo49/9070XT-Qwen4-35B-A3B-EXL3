"""LongBench v2 serving sweep design and offline result validation."""

import argparse
from collections import Counter
import itertools
import json
from math import isfinite
from pathlib import Path
import random
from statistics import median

ITEMS = {"code": "66fa208bbb02136c067c5fc1", "prose": "66ebd2475a08c7b9b35e0155"}
SIZES = (8, 16, 32, 64, 128, 256, 320)
MODES = ("off", "high", "xhigh")
CLIENTS = ("omp", "dsh")
CAP = 512
REUSE_SIZES = (32, 128)
TURNS = ("first", "changed", "return")


def plan():
    rng = random.Random(42)
    for size in SIZES:
        cells = list(itertools.product(ITEMS, MODES))
        rng.shuffle(cells)
        for i, (domain, mode) in enumerate(cells):
            for name in CLIENTS[::1 if i % 2 else -1]:
                yield size, domain, mode, name


def counters(metrics):
    total = metrics["completion_tokens_total"]
    return (metrics["requests_total"], total, metrics["avg_ttft_ms"] * metrics["requests_total"],
            1000 * total / metrics["avg_decode_tok_s"] if total else 0)


def target_tokens(size):
    return min(size * 1024, 327680 - CAP - 20)


def metrics(row):
    """Invert the measured durations, excluding the first token from decode."""
    return dict(prefill=row["prompt"] * 1000 / row["engine_ttft_ms"],
                first=row["gateway_first_ms"] / 1000,
                decode=(row["output"] - 1) * 1000 / row["decode_ms"])


def load(path):
    data = {}
    expected = set(plan())
    for line in path.read_text().splitlines():
        row = json.loads(line)
        key = tuple(row[k] for k in ("context_k", "domain", "effort", "client"))
        if key not in expected or key in data:
            raise ValueError(f"Unexpected or duplicate measurement {key}")
        size, _, _, name = key
        ttft, first, decode, wall = (row[k] for k in ("engine_ttft_ms", "gateway_first_ms",
                                                       "decode_ms", "wall_ms"))
        if row["native_cap"] != CAP and not (
                name == "dsh" and size == 320 and 0 < row["native_cap"] < CAP):
            raise ValueError(f"Unexpected output cap {key}")
        if (abs(row["prompt"] - target_tokens(size)) > 32 or row["cached"] != 0
                or row["tools"] != (6 if name == "omp" else 13)
                or not 2 <= row["output"] <= CAP or row["prompt"] + row["output"] > 327680
                or not all(isfinite(t) and t > 0 for t in (ttft, first, decode, wall))
                or ttft > first + 1 or first > wall + 1 or ttft + decode > wall + 1
                or row["finish"] not in ("length", "tool_calls", "stop")):
            raise ValueError(f"Invalid measurement {key}")
        data[key] = dict(row, **metrics(row))
    if expected != data.keys():
        raise ValueError(f"Missing {len(expected - data.keys())} measurements")
    if len({row["release"] for row in data.values()}) != 1:
        raise ValueError("Mixed engine releases")
    return data


def load_reuse(path):
    data = {}
    expected = set(itertools.product(REUSE_SIZES, CLIENTS, TURNS))
    for line in path.read_text().splitlines():
        row = json.loads(line)
        key = row["source_k"], row["client"], row["turn"]
        if key not in expected or key in data:
            raise ValueError(f"Unexpected or duplicate reuse measurement {key}")
        if (row["prompt"] != row["cached"] + row["prefilled"]
                or min(row["cached"], row["prefilled"]) < 0
                or not key[0] * 1024 < row["prompt"] < key[0] * 1024 + 8192
                or not isfinite(row["ttft_ms"]) or row["ttft_ms"] <= 0
                or (key[2] == "first" and row["cached"])
                or (key[2] == "changed" and not row["prefilled"])):
            raise ValueError(f"Invalid reuse counters {key}")
        data[key] = row
    if data.keys() != expected or len({r["release"] for r in data.values()}) != 1:
        raise ValueError("Incomplete or mixed-release reuse run")
    for size, client in itertools.product(REUSE_SIZES, CLIENTS):
        first, changed, replay = (data[size, client, turn] for turn in TURNS)
        if (first["question_sha256"] == changed["question_sha256"]
                or any(first[k] != replay[k] for k in ("question_sha256", "prompt", "output_sha256"))):
            raise ValueError(f"Invalid question sequence or greedy replay mismatch at {size}K {client}")
    return data


def matched(before, after, field):
    for key, row in before.items():
        if row[field] != after[key][field]:
            raise ValueError(f"Different benchmark inputs for {key}")
    return before, after


def summary(data, size, metric, domain=None):
    return median(row[metric] for (n, item, _, _), row in data.items()
                  if n == size and (domain is None or item == domain))


def table(data):
    print("| Input | CLI | Prefill tok/s | First delta (s) | Code off | High | Xhigh | Prose off | High | Xhigh |")
    print("| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for size, client in itertools.product(SIZES, CLIENTS):
        rows = [data[size, domain, mode, client] for domain in ITEMS for mode in MODES]
        prefill = median(r["prefill"] for r in rows)
        first = median(r["first"] for r in rows)
        print(f"| {size}K | {client.upper()} | {prefill:,.0f} | {first:.2f} | " +
              " | ".join(f"{r['decode']:.1f}" for r in rows) + " |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    data = load(parser.parse_args().records)
    table(data)
    print(Counter(r["finish"] for r in data.values()))
