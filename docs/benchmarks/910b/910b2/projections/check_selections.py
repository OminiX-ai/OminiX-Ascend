"""Recompute the selective W8A8 result from eight process launches."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

here = Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError("enable assertions to check timing and output records")


def read(name):
    with (here / name).open() as f:
        return list(csv.DictReader(f))


runs = read("select_runs.csv")
order = [0, 3, 12, 1, 1, 12, 3, 0]
assert [int(r["mask"]) for r in runs] == order
assert len({r["sha256"] for r in runs}) == 1
for i, r in enumerate(runs):
    assert int(r["launch"]) == i
    assert [
        int(r[k]) for k in ("layers", "dp", "shapes", "generation_cases", "bytes")
    ] == [78, 1, 9, 4, 91165096]
    assert r["graph"] == r["mtp"] == "true"

times = defaultdict(dict)
shapes = set()
for r in read("select_samples.csv"):
    i = int(r["launch"])
    assert order[i] == int(r["mask"])
    assert (int(r["layers"]), int(r["dp"])) == (78, 1)
    assert r["phase"] in ("prefill", "greedy")
    if r["phase"] == "prefill":
        continue
    shape = tuple(map(int, (r["batch"], r["q_len"], r["tokens"])))
    shapes.add(shape)
    repeat = int(r["repeat"])
    assert int(r["iterations"]) == 4 and 1 <= repeat <= 7 and float(r["ms"]) > 0
    assert repeat not in times[i, shape]
    times[i, shape][repeat] = float(r["ms"])
assert len(shapes) == 9 and len(times) == 72
assert all(len(v) == 7 for v in times.values())


def latency(mask, shape):
    return median(
        v
        for i, bits in enumerate(order)
        if bits == mask
        for v in times[i, shape].values()
    )


for mask, wins, ratio in [(1, 0, 0.985212), (3, 2, 0.987148), (12, 2, 0.997316)]:
    speed = [latency(0, shape) / latency(mask, shape) for shape in shapes]
    assert sum(x > 1 for x in speed) == wins and abs(median(speed) - ratio) < 1.0e-6
    print(f"mask={mask} faster={wins}/9 median={median(speed):.6f}")
