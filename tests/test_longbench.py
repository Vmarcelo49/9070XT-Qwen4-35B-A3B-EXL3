"""Check the offline serving measurements and schedule without a GPU."""

from collections import Counter
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from longbench_results import CAP, SIZES, counters, load, load_reuse, matched, metrics, plan, target_tokens


class ServingSweep(unittest.TestCase):
    def test_schedule_and_budget(self):
        cells = list(plan())
        self.assertEqual(len(cells), 84)
        self.assertEqual(len(set(cells)), len(cells))
        for a, b in zip(cells[::2], cells[1::2], strict=True):
            self.assertEqual(a[:3], b[:3])
            self.assertNotEqual(a[3], b[3])
        for size in SIZES:
            first = Counter(c[3] for c in cells[::2] if c[0] == size)
            self.assertEqual(first, {"omp": 3, "dsh": 3})
            self.assertLessEqual(target_tokens(size) + CAP + 4, 327680)

    def test_engine_counters(self):
        # The engine telemetry includes the first token in its numerator.
        before = counters(dict(requests_total=1, completion_tokens_total=20,
                               avg_ttft_ms=200, avg_decode_tok_s=100))
        after = counters(dict(requests_total=2, completion_tokens_total=121,
                              avg_ttft_ms=600, avg_decode_tok_s=121 / .7))
        count, total, ttft, decode = (b - a for a, b in zip(before, after))
        self.assertEqual((count, total, ttft), (1, 101, 1000))
        rates = metrics(dict(engine_ttft_ms=ttft, decode_ms=decode,
                             gateway_first_ms=1020, prompt=5000, output=total))
        self.assertAlmostEqual(rates["decode"], 200)
        self.assertEqual((rates["prefill"], rates["first"]), (5000, 1.02))

    def test_saved_runs(self):
        source = ROOT / "benchmarks/data/longbench-cold-baseline.jsonl"
        self.assertEqual(len(load(source)), 84)
        lines = source.read_text().splitlines()
        with TemporaryDirectory() as d:
            path = Path(d) / "test.jsonl"
            first = json.loads(lines[0])
            for bad in [lines[:-1], lines + lines[:1],
                        [json.dumps(dict(first, native_cap=1)), *lines[1:]],
                        [json.dumps(dict(first, cached=1)), *lines[1:]],
                        [json.dumps(dict(first, decode_ms=0)), *lines[1:]]]:
                path.write_text("\n".join(bad))
                with self.assertRaises(ValueError):
                    load(path)

    def test_question_reuse(self):
        paths = [ROOT / f"benchmarks/data/longbench-reuse-{tag}.jsonl" for tag in ("baseline", "current")]
        before, after = matched(*(load_reuse(p) for p in paths), "question_sha256")
        for key, row in after.items():
            if key[-1] == "changed":
                self.assertGreater(row["cached"], before[key]["cached"])
                self.assertEqual(row["tier"], "tier1_snapshot")
            if key[-1] == "return":
                self.assertEqual(row["prefilled"], 0)
        lines = paths[1].read_text().splitlines()
        with TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.jsonl"
            for updates in (dict(prefilled=0), dict(ttft_ms=-1), dict(output_sha256="different")):
                first = dict(json.loads(lines[0]), **updates)
                bad.write_text("\n".join([json.dumps(first), *lines[1:]]))
                with self.assertRaises(ValueError):
                    load_reuse(bad)

    def test_matched_sweeps(self):
        old = load(ROOT / "benchmarks/data/longbench-cold-baseline.jsonl")
        new = load(ROOT / "benchmarks/data/longbench-cold-current.jsonl")
        for rows, rev in zip(matched(old, new, "sha256"), ("17d8c97", "cf0d625")):
            self.assertEqual({r["release"] for r in rows.values()}, {"qwen4-" + rev})
        new[next(iter(new))]["sha256"] = "different"
        with self.assertRaises(ValueError):
            matched(old, new, "sha256")


if __name__ == "__main__":
    unittest.main()
