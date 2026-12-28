"""Inputs for the vision workspace and request-level factor comparison."""
from collections import defaultdict
from statistics import mean, median

ORDER = ["00", "11", "01", "10", "10", "01", "11", "00"]
IDENTITY = "trial size seed image_sha256 request_kind body_bytes prompt cached generated finish output_sha256".split()
TIMES = ["ttft_ms", "total_ms"]


def check(value, reference):
    assert abs(float(value)-reference) < 1.e-5, (value, reference)


def workspace(csv):
    rows = csv("vision/arena")
    assert len(rows) == len({(r["width"], r["height"]) for r in rows}) == 36
    assert sum(int(r["trials"]) for r in rows) == 158
    expected = {}
    wins = 0
    for name in ["workspace", "workspace_extra", "workspace_more", "workspace_odd"]:
        for r in csv("vision/" + name + "/summary"):
            expected[r["width"], r["height"], r["arm"]] = r
            if r["arm"] == "7":
                wins += int(r["faster"])
    ratios, savings = [], []
    for r in rows:
        for field, arm in [("base_ms", "0"), ("shared_ms", "7")]:
            s = expected[r["width"], r["height"], arm]
            check(s["median_ms"], float(r[field]))
            assert s["embedding_sha256"] == r["sha256"] and s["rows"] == r["tokens"]
        ratios.append(float(r["base_ms"])/float(r["shared_ms"]))
        savings.append(100*(1-float(r["shared_bytes"])/float(r["base_bytes"])))
    assert wins == 158 and min(ratios) > 1
    scan, = csv("vision/scores/summary")
    assert int(scan["lengths"]) == 7717 and int(scan["cases"]) == 15373
    assert int(scan["prob_errors"]) == int(scan["different"]) == 0
    return dict(rows=rows, ratio=median(ratios), saved=median(savings), wins=wins)


def check_factor(csv, directory, draft):
    path = "vision/" + directory + "/"
    versions = csv(path + "programs")
    assert [r["arm"] for r in versions] == ORDER
    for r in versions:
        a, b = map(int, r["arm"])
        assert r["flags"] == f"text_off={1-a} vision_off={1-b} cpu_serial={1-b} draft={draft}"
    for k in ["service","images","text"]:
        assert len({r[k] for r in versions}) == 1
    runs = defaultdict(list)
    for r in csv(path + "requests"):
        runs[r["tag"]].append(r)
        assert 0 < float(r["headers_ms"]) <= float(r["ttft_ms"]) <= float(r["total_ms"])
        assert 0 < int(r["generated"]) <= 65
    assert list(runs) == [r["tag"] for r in versions]
    for run, arm in zip(runs.values(), ORDER):
        assert len(run) == 49 and {r["arm"] for r in run} == {arm}
        assert [r["request_kind"] for r in run] == ["warmup"] + ["new","image_cache","prefix_cache"]*12 + ["text"]*12
    for position in zip(*runs.values()):
        assert all(len({r[k] for r in position}) == 1 for k in IDENTITY)
        r = position[0]
        expected = (int(r["prompt"])-1)//256*256 if r["request_kind"] == "prefix_cache" else 0
        assert expected == int(r["cached"])
    events = csv(path+"captures")
    starts = csv(path+"startup")
    for r in starts:
        t = runs[r["tag"]][0]
        check(r["ttft_ms"], float(t["ttft_ms"]))
        check(r["total_ms"], float(t["total_ms"]))
        e = [v for v in events if v["tag"] == r["tag"]]
        assert len(e) == int(r["captures"]) and e[0]["index"] == "0"
        assert r["relation"] == e[0]["relation"]
        check(r["first_graph_ms"], float(e[0]["capture_ms"]))
        for v in e:
            begin = float(v["begin_from_ttft_ms"])
            end = float(v["end_from_ttft_ms"])
            assert abs(end-begin-float(v["capture_ms"])) < 0.01
            assert v["relation"] == ("after" if begin>1 else "before" if end < -1 else "overlap")
    summaries = [r for r in csv(path+"summary") if r["metric"] in TIMES]
    for r in summaries:
        values = []
        for rows in runs.values():
            sample = [x for x in rows if x["request_kind"] == r["kind"] and r["size"] in ("all",x["size"])]
            assert len(sample) == int(r["count"])
            assert sum(int(t["generated"]) for t in sample) == int(r["tokens"])
            values.append(mean(float(x[r["metric"]]) for x in sample))
        n, b, v, t = [(x+y)/2 for x,y in zip(values[:4], values[4:][::-1])]
        for k, val in [("base_ms", n), ("optimized_ms", b), ("vision_only_ms", v), ("text_only_ms", t),
                       ("vision_saved_ms", (n-v+t-b)/2), ("text_saved_ms", (n-t+v-b)/2),
                       ("total_saved_ms", n-b), ("change_pct", 100*(b/n-1)),
                       ("first_saved_ms", values[0]-values[1]), ("second_saved_ms", values[-1]-values[-2])]:
            check(r[k], val)
    assert len(starts) == 8 and len(summaries) == 44
    return dict(k=draft, path=path, summary=summaries, starts=starts, captures=len(events),
                service=versions[0]["service"])


def measure_factors(csv, measure):
    folders = [("factor", 0), ("factor_k5", 5)]
    items = [check_factor(csv, path, k) for path, k in folders
             if (measure / "vision" / path / "summary.csv").exists()]
    if items:
        assert len({d["service"] for d in items}) == 1
    return items


def main():
    import argparse
    import csv
    from pathlib import Path
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path,nargs="?",default=Path(__file__).resolve().parent)
    a = cli.parse_args()
    def read(name):
        with (a.root/(name.removeprefix("vision/")+".csv")).open() as f:
            return list(csv.DictReader(f))
    if not __debug__:
        raise SystemExit("Run with Python assertions enabled.")
    w=workspace(read)
    print("Measured sizes",len(w["rows"]),"faster comparisons",w["wins"])
    digests=set()
    for folder,k in [("factor",0),("factor_k5",5)]:
        if not (a.root/folder/"summary.csv").is_file():
            continue
        data=check_factor(read,folder,k)
        digests.add(data["service"])
        after=sum(r["relation"]=="after" for r in data["starts"])
        print("K",k,"first capture after first content",after,"of 8")
        for r in data["summary"]:
            if r["size"]=="all" or r["kind"]=="new" and r["size"]=="1920x1080":
                print(r["kind"],r["size"],r["metric"],
                      *(round(float(r[key]),1) for key in
                        ["base_ms","optimized_ms","text_saved_ms","vision_saved_ms"]))
    assert len(digests)==1


if __name__=="__main__":
    main()
