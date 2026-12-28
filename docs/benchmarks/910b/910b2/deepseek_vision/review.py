"""Recompute the DeepSeek 910B2 vision checks from the accompanying measurements."""
import csv
from collections import Counter, defaultdict
from math import isclose
from pathlib import Path
from statistics import median
import sys

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent


def read(name):
    with (ROOT / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def close(value, reference, tolerance=0.000011):
    assert isclose(float(value), reference, rel_tol=1e-10, abs_tol=tolerance), (value, reference)


def by_shape(rows, keys=("width", "height")):
    cases = defaultdict(list)
    for r in rows:
        cases[tuple(r[k] for k in keys)].append(r)
    return cases


def operators():
    raw = read("production/kernels")
    assert Counter(r["op"] for r in raw) == dict(
        softmax=162, q=12, k=12, v=12, merge=12, down=24, ffn=17)
    assert sum(int(r["elements"]) for r in raw) == 1_387_006_512
    assert all(int(r["different"]) == 0 for r in raw)
    for folder, errors in [("both_padded", 4538), ("scores", 0)]:
        cases = [{k: int(v) for k, v in r.items()} for r in read(folder + "/cases")]
        assert [(r["patches"], r["rows"]) for r in cases] == [
            (n, q) for n in range(1500, 9217) for q in (128, n % 128) if q]
        for r in cases:
            assert r["stride"] == (r["patches"] + 63) // 64 * 64
            assert r["probs"] == 16 * r["rows"] * r["patches"]
            assert r["elements"] == 1024 * r["rows"]
            assert r["prob_errors"] == r.get("tail_errors", 0) == 0
        changes = [r for r in cases if r["different"]]
        counts = {k: sum(r[k] for r in cases)
                  for k in ("probs", "elements", "different", "prob_errors")}
        assert counts["probs"] == 126_887_978_208 and counts["elements"] == 1_514_903_552
        assert counts["different"] == errors
        counts.update(cases=len(cases), changed_cases=len(changes), lengths=7717,
                      changed_lengths=len({r["patches"] for r in changes}))
        assert counts["changed_lengths"] == (416 if errors else 0)
        saved, = read(folder + "/summary")
        assert counts == {k: int(v) for k, v in saved.items()}
    print("251 kernel checks and 15,373 full/last attention tile pairs matched.")


def encoder():
    seen = {}
    timings = {}
    ratios = []
    wins = comparisons = checked = 0
    for suffix, size in [("", 7), ("_extra", 7), ("_more", 10), ("_odd", 12)]:
        folder = "workspace" + suffix
        runs = by_shape(read(folder + "/samples"))
        summaries = by_shape(read(folder + "/summary"))
        assert runs.keys() == summaries.keys() and len(runs) == size
        arms, n = (["0", "7"], 4) if suffix else (["0", "3", "7"], 6)
        for shape, group in runs.items():
            assert shape not in seen
            ref = group[0]
            digest = ref["embedding_sha256"]
            assert len(digest) == 64 and int(digest, 16)
            seen[shape] = digest
            assert 1500 <= int(ref["patches"]) <= 9216
            assert int(ref["bytes"]) == 10240 * int(ref["rows"])
            for r in group + summaries[shape]:
                assert all(r[k] == ref[k] for k in list(ref)[:8])
            sample = {(r["arm"], int(r["trial"])): r for r in group}
            assert len(group) == len(sample) == (n + 1) * len(arms)
            checked += (len(group) - 1) * int(ref["bytes"])
            for i in range(n + 1):
                assert sorted(int(sample[a, i]["position"]) for a in arms) == list(range(len(arms)))
            assert [r["arm"] for r in summaries[shape]] == arms
            for row in summaries[shape]:
                arm = row["arm"]
                data = [sample[arm, i] for i in range(1, n + 1)]
                assert set(Counter(r["position"] for r in data).values()) == {n // len(arms)}
                measured = [float(r["ms"]) for r in data]
                assert min(measured) > 0 and int(row["trials"]) == n
                if arm == "0":
                    base = measured
                ratio = median(base) / median(measured)
                faster = sum(x > y for x, y in zip(base, measured))
                timings[shape, arm] = median(measured)
                close(row["median_ms"], median(measured))
                close(row["speedup"], ratio)
                assert int(row["faster"]) == faster
                if arm == "7":
                    comparisons += n
                    wins += faster
                    ratios.append(ratio)
    assert len(seen) == len(ratios) == 36 and comparisons == 158
    peak = read("arena")
    assert len(peak) == 36 and len(by_shape(peak)) == 36
    assert sum(bool(r["separate_bytes"]) for r in peak) == 7
    for r in peak:
        shape = r["width"], r["height"]
        assert seen[shape] == r["sha256"]
        assert 0 < int(r["shared_bytes"]) < int(r["base_bytes"])
        if r["separate_bytes"]:
            assert int(r["shared_bytes"]) < int(r["separate_bytes"]) < int(r["base_bytes"])
        for k, a in [("base", "0"), ("separate", "3"), ("shared", "7")]:
            if (shape, a) in timings:
                close(r[k + "_ms"], timings[shape, a])
            else:
                assert k == "separate" and not r["separate_bytes"] and not r["separate_ms"]
    print(f"Encoder across 36 sizes, median {median(ratios):.4f}x. "
          f"Faster {wins}/{comparisons} paired trials. Compared {checked:,} bytes.")
    print(f"Range {min(ratios):.4f}x to {max(ratios):.4f}x.")


def cpu():
    fields = ("width", "height", "threads")
    samples = by_shape(read("cpu/samples"), fields)
    summary = by_shape(read("cpu/summary"), fields)
    assert samples.keys() == summary.keys() and len(samples) == 39
    speed = defaultdict(list)
    for key, group in samples.items():
        r, = summary[key]
        assert [(int(d["trial"]), int(d["mode"])) for d in group] == [
            (t, i) for t in range(9) for i in ((1, 0) if t % 2 else (0, 1))]
        for d in group:
            assert d["patches"] == r["patches"] and int(d["patch_bytes"]) == 3528 * int(r["patches"])
            close(d["total_ms"], float(d["prepare_ms"]) + float(d["convert_ms"]))
        x, y = ([float(d["total_ms"]) for d in group[2:] if d["mode"] == mode] for mode in "01")
        close(r["base_ms"], median(x))
        close(r["candidate_ms"], median(y))
        ratio = median(x) / median(y)
        close(r["ratio"], ratio)
        assert sum(a > b for a, b in zip(x, y)) == int(r["wins"])
        speed[int(key[2])].append(ratio)
    assert sorted(speed) == [1, 8, 24] and all(len(v) == 13 for v in speed.values())
    print("CPU RGB through BF16", {n: round(median(v), 4) for n, v in speed.items()})


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with Python assertions enabled.")
    cpu()
    encoder()
    operators()
