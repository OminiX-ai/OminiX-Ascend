"""Verify the 128-position GLM-5.4 loop window and audit the saved comparisons."""

from collections import defaultdict
import csv
from pathlib import Path

here = Path(__file__).resolve().parent
lengths = [1152, 2305, 4095, 4097, 6145, 8191, 8209]


def read(name):
    with (here / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def check_capacity():
    width, chunk, page = 128, 1024, 128
    slots = ((chunk + width - 2) // page + 1) * page
    assert slots == 9 * page
    # A launch writes the whole chunk before the first query reads.
    # Its union of live second-pass positions is a contiguous interval.
    # Check every phase of a wrap at the largest and smallest query sizes.
    for phase in range(slots):
        start = slots + phase
        for rows in (1, 2, 4, 127, 128, 129, chunk - 1, chunk):
            live = range(start - width + 1, start + rows)
            assert len({i % slots for i in live}) == len(live)
    # Eight pages collide when the newest row is already written.
    assert (2 * chunk - 1) % (8 * page) == (chunk - 1) % (8 * page)
    return slots // page


def check_outputs():
    attention = read("attention")
    assert len(attention) == 14
    assert all(int(r["mismatched_bf16"]) == 0 for r in attention)
    assert sum(int(r["output_bytes"]) for r in attention) == 26443776
    assert max(int(r["sequence"]) for r in attention) == 32768
    oracle = read("oracle")
    assert len(oracle) == 14
    assert sum(int(r["values"]) for r in oracle) == 1933312
    assert min(float(r["min_head_cosine"]) for r in oracle) > 0.99999
    assert max(float(r["max_abs"]) for r in oracle) < 0.004

    rows = read("generation")
    assert len(rows) == 98
    paired = defaultdict(dict)
    reference = {}
    for r in rows:
        trial, length = int(r["trial"]), int(r["prompt"])
        assert r["case"] == f"warehouse_{length}"
        assert int(r["graph"]) == int(trial != 0)
        assert int(r["k"]) == (0, 0, 3, 3, 0, 0, 3)[trial]
        assert r["retrieved_exact"] == r["layout_matches"] == r["exact"] == "1"
        assert int(r["generated"]) == 5 and r["eos"] == "1"
        key = length, trial
        assert r["run"] not in paired[key]
        digest = bytes.fromhex(r["token_sha256"])
        assert len(digest) == 32
        assert reference.setdefault(length, digest) == digest
        paired[key][r["run"]] = digest
    assert set(paired) == {(p, i) for p in lengths for i in range(7)}
    for pair in paired.values():
        assert len(pair) == 2 and len(set(pair.values())) == 1

    values = read("arena")
    assert len(values) == 32
    assert all(0 < int(r["observed_peak"]) <= int(r["reserved_bytes"]) for r in values)
    for r in read("summary"):
        pages = 68 if r["layout"] == "full" else 9
        assert int(r["extra_bytes_per_rank"]) == pages * 28 * 128 * (512 + 64) * 2
        assert int(r["extra_pages_per_layer"]) == pages
        assert r["graph_runs"] == r["layout_matches"] == r["greedy_matches"] == "21"


def check_index_padding():
    # This is a negative control. Do not treat compacted indices as a valid optimization.
    shapes = read("short_cases")
    summary = read("short_indices")
    assert len(shapes) == 297 and summary[0]["scope"] == "all"
    groups = defaultdict(list)
    for i, r in enumerate(shapes):
        banks, heads, b, q, s, k, short, n, changed = (
            int(r[f]) for f in "banks heads b q s k short bytes mismatches".split()
        )
        assert int(r["case"]) == i and 0 < q <= s <= 2048
        assert k == 2048 + 128 * (banks - 1)
        assert short == ((s + 127) // 128 + banks - 1) * 128
        assert n == 3 * b * q * heads * 512 * 2 and 0 <= changed <= n // 2
        assert (changed == 0) == (float(r["max_abs"]) == float(r["relative_l2"]) == 0)
        if short == k:
            assert changed == 0
        span = "1-512" if s <= 512 else "513-1920" if s <= 1920 else "1921-2048"
        groups[f"h{heads}_banks{banks}_s{span}"].append(r)
    groups["all"] = shapes
    assert len(groups) == len(summary) == 10
    for r in summary:
        items = groups.pop(r["scope"])
        bad = [int(x["mismatches"]) for x in items]
        assert int(r["cases"]) == len(items)
        assert int(r["tested_bytes"]) == sum(int(x["bytes"]) for x in items)
        assert int(r["changed_bf16"]) == sum(bad)
        assert int(r["exact"]) == bad.count(0)
    assert int(summary[0]["exact"]) == 248


if __name__ == "__main__":
    assert check_capacity() == 9
    check_outputs()
    check_index_padding()
    print("Verified 14 attention pairs, 14 numerical checks, 49 generation pairs and 297 index controls.")
