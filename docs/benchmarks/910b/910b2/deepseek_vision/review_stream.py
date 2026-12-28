"""Check exported image request timings and control for prefill/cache history."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median
import sys

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
ORDER = ["off294a", "on294b", "on294c", "off294d"]
KEYS = "trial size seed image_sha256 request_kind body_bytes prompt cached generated finish output_sha256".split()
TIMES = "headers_ms ttft_ms total_ms".split()


def read(name):
    with (ROOT / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def close(a, b):
    assert abs(float(a) - b) <= 0.000051, (a, b)


def by_run(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["run"]].append(r)
        h, t, e = [float(r[k]) for k in TIMES]
        assert 0 < h <= t <= e and 0 < int(r["generated"]) <= 24
        assert len(r["output_sha256"]) == 64 and int(r["output_sha256"], 16)
    return groups


def vision():
    folder = "http_aligned/"
    raw = by_run(read(folder + "requests"))
    pairs = read(folder + "paired")
    assert list(raw) == ORDER and all(len(s) == 37 for s in raw.values()) and len(pairs) == 37
    assert [s["request_kind"] for s in pairs] == ["warmup"] + ["new", "image_cache", "prefix_cache"] * 12
    for p, rows in zip(pairs, zip(*raw.values())):
        assert all(all(p[k] == r[k] for k in KEYS) for r in rows)
        prompt = int(p["prompt"])
        expected = (prompt - 1) // 256 * 256 if p["request_kind"] == "prefix_cache" else 0
        assert int(p["cached"]) == expected
        for t in TIMES:
            a, b, c, d = [float(r[t]) for r in rows]
            close(p["base_" + t], (a + d) / 2)
            close(p["new_" + t], (b + c) / 2)
            close(p["pair1_" + t], a / b)
            close(p["pair2_" + t], d / c)
    summary = read(folder + "summary")
    assert len(summary) == 15
    for r in summary:
        rows = [x for x in pairs if x["request_kind"] == r["phase"] and r["size"] in (x["size"], "all")]
        assert len(rows) == int(r["count"]) > 0
        for t in TIMES:
            a, b = [[float(x[side + t]) for x in rows] for side in ("base_", "new_")]
            close(r["base_" + t], median(a))
            close(r["new_" + t], median(b))
            close(r["speedup_" + t], sum(a) / sum(b))
            assert sum(x > y for x, y in zip(a, b)) == int(r["wins_" + t])
    history = read(folder + "history")
    assert len(history) == 4 * 12
    for block in range(4):
        for r, x, y in zip(history[block * 12:][:12], pairs[2::3], pairs[3::3]):
            assert r["run"] == ORDER[block]
            assert (r["first_output"], r["repeat_output"]) == (x["output_sha256"], y["output_sha256"])
            assert int(r["same_output"]) == int(r["first_output"] == r["repeat_output"])
    print("All 37 positions matched across four launches with identical request histories.")


def split():
    for folder, counts in [("split/", [14, 17, 17, 24]), ("split_k0/", [13, 24])]:
        groups = by_run(read(folder + "requests"))
        assert len(groups) == len(counts)
        records = [r for r in read(folder + "summary") if r["kind"] == "all"]
        assert len(records) == len(groups)
        reference = next(iter(groups.values()))
        for r, eq in zip(records, counts):
            rows = groups[r["run"]]
            assert len(rows) == 72
            assert [v["request_sha256"] for v in rows] == [v["request_sha256"] for v in reference]
            a, b, c = [rows[i::3] for i in range(3)]
            assert all(x["request_sha256"] == y["request_sha256"] == z["request_sha256"] and
                       x["cached"] == "0" and y["cached"] == z["cached"] and
                       y["output_sha256"] == z["output_sha256"] for x, y, z in zip(a, b, c))
            assert sum(int(x["cached"]) > 0 for x in b) == int(r["real_hits"]) == 21
            assert sum(x["output_sha256"] == y["output_sha256"] for x, y in zip(a, b)) == eq == int(r["cold_vs_hit"])
            for name, sample in [("cold", a), ("hit", b), ("repeat", c)]:
                for t in ("ttft_ms", "total_ms", "generated"):
                    close(r[name + "_" + t], sum(float(x[t]) for x in sample))
    print("Six prefill schedules, 432 completions. 144/144 second and third outputs matched.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with Python assertions enabled.")
    split()
    vision()
