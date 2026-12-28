"""Pool measurements from two mirrored DeepSeek runs at fixed token histories."""
import csv
import math
from pathlib import Path
import sys


def read(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def save(p, rows):
    with p.open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    root = Path(sys.argv[1])
    targets = ("default_step", "final_step")
    digests = [read(root / d / "digests.csv") for d in targets]
    for rows in digests:
        assert len(rows) == 6
        assert [r["arm"] for r in rows] == ["base", "new", "base", "new", "new", "base"]
        for i, r in enumerate(rows):
            counts = tuple(int(r[k]) for k in ("greedy", "logits", "draft_ids"))
            assert counts == ((175, 22624000, 525) if i < 2 else (455, 0, 0))
            assert len(bytes.fromhex(r["sha256"])) == 32
    for start, stop in [(0, 2), (2, 6)]:
        assert len({r["sha256"] for run in digests for r in run[start:stop]}) == 1
    raw = [read(root / d / "steps.csv") for d in targets]
    assert len(raw[0]) == len(raw[1]) == 455
    assert all(a[k] == b[k] for a,b in zip(*raw) for k in ("case", "prefix", "step", "token", "phase"))
    for data in raw:
        for i, record in enumerate(data):
            case, step = divmod(i, 65)
            assert int(record["case"]) == case and int(record["step"]) == step
            assert int(record["prefix"]) == [18, 125, 509, 1021, 2045, 4093, 17][case]
            expected = "prefill" if step == 0 else "capture" if (case, step) in ((0, 1), (2, 4), (3, 5)) else "replay"
            assert record["phase"] == expected
            assert all(0 < float(record[k]) < math.inf for k in ["a0", "a3", "b1", "b2"])
    comparisons = []
    summary = []
    for phase in ["all", "prefill", "capture", "replay", "decode", "first_request", "later_requests",
                  "first_prefill", "first_capture", "first_replay"]:
        before, after = [], []
        for tag, data in zip(targets, raw):
            records = [r for r in data if phase in ("all", r["phase"]) or
                       phase == "decode" and r["phase"] != "prefill" or
                       phase == "first_request" and r["case"] == "0" or
                       phase == "first_" + r["phase"] and r["case"] == "0" or
                       phase == "later_requests" and r["case"] != "0"]
            for i, (arm_a, arm_b) in enumerate([("a0","b1"), ("a3","b2")]):
                t = sum(float(r[arm_a]) for r in records)
                u = sum(float(r[arm_b]) for r in records)
                before.append(t)
                after.append(u)
                comparisons.append(dict(group=tag, phase=phase, pair=i, steps=len(records),
                                        original_ms=t, selected_ms=u, saved_ms=t-u, ratio=t/u))
        n = len(records)
        a = sum(before) / 4
        b = sum(after) / 4
        if phase == "all":
            gain = a - b
        ratios = [x / y for x,y in zip(before,after)]
        stats = dict(phase=phase, steps=n, pairs=len(ratios), base_ms=a, new_ms=b, saved_ms=a-b,
                     base_tps=n*1000/a, new_tps=n*1000/b, ratio=a/b, time_reduction_pct=100*(1-b/a),
                     min_ratio=min(ratios), max_ratio=max(ratios), savings_share_pct=100*(a-b)/gain)
        print(phase, *(round(stats[k], 3) for k in ["base_ms","new_ms","base_tps","new_tps","ratio","savings_share_pct"]))
        summary.append(stats)
    assert abs(sum(r["savings_share_pct"] for r in summary[1:4]) - 100) < 1e-6
    for k in ["base_ms", "new_ms", "saved_ms"]:
        assert abs(sum(r[k] for r in summary[-3:]) - summary[5][k]) < 1e-6
    series = []
    for tokens in range(1, 66):
        times = []
        for data in raw:
            for a, b in [("a0","b1"), ("a3","b2")]:
                times.append(tuple(sum(float(row[key]) for row in data[:tokens]) for key in (a,b)))
        base, new = [sum(x)/4 for x in zip(*times)]
        series.append(dict(tokens=tokens, base_ms=base, new_ms=new, saved_ms=base-new,
                           change_pct=100*(new/base-1), faster_pairs=sum(a>b for a,b in times)))
    for k in ["base_ms", "new_ms", "saved_ms"]:
        assert abs(series[-1][k] - summary[5][k]) < 1e-6
    save(root / "first_tokens.csv", series)
    save(root / "step_pairs.csv", comparisons)
    save(root / "step_pool.csv", summary)


if __name__ == "__main__":
    main()
