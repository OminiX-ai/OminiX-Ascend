"""Recompute the B2 GLM schedule comparison from the paired prefill calls."""

import csv
from collections import defaultdict
from math import isfinite
from pathlib import Path
from statistics import median


def read(name):
    with Path(__file__).with_name(name + ".csv").open() as f:
        return list(csv.DictReader(f))


def check_calls():
    calls = iter(read("glm_prefill_samples"))
    table = iter(read("glm_prefill"))
    summary = {(r["run"], int(r["id"])): r for r in read("glm_schedules")}
    assert len(summary) == 24
    ratios = defaultdict(list)
    for run, dp in [("yp217", 1), ("yt217", 2)]:
        previous = []
        for i in range(7):
            ms = [[] for _ in range(8)]
            shape = set()
            for trial in range(18):
                offset = (i + max(0, trial - 1) // 2) % 8
                order = [(offset + j) % 8 for j in range(8)]
                if trial % 2 == 0:
                    order.reverse()
                for pos, j in enumerate(order):
                    r = next(calls)
                    assert r["run"] == run
                    assert [
                        int(r[f]) for f in ("dp", "case", "arm", "trial", "position")
                    ] == [dp, i, j, trial, pos]
                    shape.add((int(r["b"]), int(r["t"])))
                    value = float(r["ms"])
                    assert value > 0 and isfinite(value)
                    check = trial in (0, 17)
                    assert r["compared_full"] == str(int(check))
                    if not check:
                        ms[j].append(value)
            ((b, t),) = shape
            assert 1 <= b * t <= 1024
            previous.append(median(ms[1]) / median(ms[5]))
            for j, samples in enumerate(ms):
                r = next(table)
                assert r["run"] == run and r["kernel"] == summary[run, j]["schedule"]
                assert [
                    int(r[f]) for f in ("dp", "case", "b", "t", "arm", "trials")
                ] == [dp, i, b, t, j, 16]
                assert int(r["capacity"]) == (
                    b * t * 8 if dp == 1 else ((b * t + 3) // 4) * 64
                )
                ref = ms[0]
                metrics = {
                    "elapsed_ms": median(samples),
                    "speedup": median(ref) / median(samples),
                    "total_speedup": sum(ref) / sum(samples),
                    "first": median(ref[:8]) / median(samples[:8]),
                    "second": median(ref[8:]) / median(samples[8:]),
                    "faster": sum(x > y for x, y in zip(ref, samples)),
                }
                for key, v in metrics.items():
                    assert abs(float(r[key]) - v) < 1.0e-6
                for scope in (run, "combined"):
                    ratios[scope, j].append(metrics)
        assert min(previous) > 1
        print(run, "vs short-sequence schedule", round(median(previous), 6))
    assert next(calls, None) is None and next(table, None) is None
    for key, group in ratios.items():
        r = summary[key]
        speed = [x["speedup"] for x in group]
        assert int(r["shapes"]) == len(group) and int(r["trials"]) == 16 * len(group)
        assert int(r["wins"]) == sum(x > 1 for x in speed)
        assert int(r["both_halves"]) == sum(
            min(x["first"], x["second"]) > 1 for x in group
        )
        assert int(r["pairs"]) == sum(x["faster"] for x in group)
        assert abs(float(r["median"]) - median(speed)) < 1.0e-6
    assert summary["combined", 5]["both_halves"] == "14"
    assert summary["combined", 5]["pairs"] == "208"


def check_products():
    rows = read("glm_recheck")
    assert len(rows) == 10 and not any(int(x["failed_blocks"]) for x in rows)
    assert sum(int(x["calls"]) for x in rows) == 1448496
    assert sum(int(x["bytes_compared"]) for x in rows) == 925618503680
    assert all(
        int(x["bytes_compared"]) == int(x["assignments"]) * int(x["n"]) * 2
        for x in rows
    )
    isolated = read("glm_sweep")
    for name, n in [("probe225", 980), ("draft225", 310)]:
        assert sum(int(r["cases"]) for r in isolated if r["version"] == name) == n


if __name__ == "__main__":
    check_calls()
    check_products()
    print("Verified 2,016 prefill calls and 1,448,496 live projection checks.")
