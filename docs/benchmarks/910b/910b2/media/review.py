"""Check audio and media summaries against per-process records. Python standard library only."""
import csv
from pathlib import Path
from statistics import median, mean
import sys


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def check(x,y):
    assert abs(float(x)-float(y)) < 0.00002, (x,y)


def same_bytes(data, keys):
    for key in keys:
        hashes={r[key] for r in data}
        assert len(hashes)==1 and len(bytes.fromhex(hashes.pop()))==32


def audio(d):
    def load(name):
        return read(d/("h3_audio_"+name+".csv"))

    host = load("host")
    assert len(host)==2*11*135 and all(r["differences"]=="0" for r in host)
    base = {r["threads"]:r for r in load("summary")}
    assert set(base)=={"1","8"}
    for threads, row in base.items():
        group = [r for r in host if r["threads"]==threads]
        results = []
        names = None
        for i in range(1,12):
            t = [r for r in group if int(r["iteration"])==i]
            current = {r["name"] for r in t}
            if names is None:
                names = current
            assert len(t)==len(current)==135 and current==names
            assert sum(int(r["bytes"]) for r in t)==int(row["bytes_per_iteration"])==129580912
            results.append([sum(float(r[k]) for r in t)/1000 for k in ("old_us","new_us")])
        a,b = [median(values) for values in zip(*results)]
        check(row["original_ms"],a)
        check(row["packed_ms"],b)
        check(row["speedup"],a/b)
        assert int(row["faster_repeats"])==sum(x>y for x,y in results)
    records = load("branch")
    assert len(records)==22
    stages = load("branch_summary")
    assert len(stages)==6
    for seconds, length in [(2,93),(5,207)]:
        group = [r for r in records if int(r["seconds"])==seconds]
        assert [int(r["iteration"]) for r in group] == list(range(-1,10))
        for r in group:
            assert int(r["latent_steps"])==length and int(r["checked_bytes"])==6400*length
            for k in ("packed","original"):
                check(r[k+"_total_ms"],float(r[k+"_decode_ms"])+float(r[k+"_load_ms"]))
        for row in [v for v in stages if int(v["seconds"])==seconds]:
            a,b=[[float(r[s+"_"+row["stage"]]) for r in group[1:]] for s in ("original","packed")]
            check(row["original"],median(a))
            check(row["packed"],median(b))
            check(row["ratio"],median(a)/median(b))
            assert len(a)==int(row["pairs"])==10 and int(row["faster"])==sum(x>y for x,y in zip(a,b))
    print("CPU tensor checks", len(host),"stereo samples compared in bytes",sum(int(x["checked_bytes"]) for x in records))
    if not (d/"h3_audio_processes.csv").exists():
        return {}
    files = load("files")
    names = [k for k in files[0] if k.endswith("_sha256")]
    raw = load("processes")
    assert len(names)==5 and len(files)==len(raw)==24
    for r in raw:
        check(r["audio_ms"],sum(float(r[k]) for k in ("prepare_ms","decode_ms","report_gap_ms")))
        assert float(r["report_gap_ms"])>=-0.051
    assert [r["tag"] for r in files]==[r["tag"] for r in raw]
    assert len({r["tag"] for r in files})==24
    summary = load("process_summary")
    assert len(summary)==14
    hashes = {}
    for size, order in [("768x448","BAABABBABAAB"),("1344x768","ABBABAABABBA")]:
        group = [r for r in raw if r["size"]==size]
        assert "".join(r["arm"] for r in group)==order
        h = [x for x,y in zip(files,raw) if y["size"]==size]
        same_bytes(h,names)
        hashes[size]={k:h[0][k] for k in names}
        for row in [v for v in summary if v["size"]==size]:
            a,b = [[float(v[row["metric"]]) for v in group if v["arm"]==arm] for arm in "AB"]
            assert len(a)==len(b)==int(row["pairs"])==6
            for k, answer in [("original",median(a)),("packed",median(b)),("mean_original",mean(a)),
                              ("mean_packed",mean(b)),("ratio",median(a)/median(b)),
                              ("median_paired_change_pct",median(100*(y/x-1) for x,y in zip(a,b)))]:
                check(row[k],answer)
            assert int(row["faster"])==sum(x>y for x,y in zip(a,b))
    print("H3 timed process checks",len(files),"files per process",len(names))
    return hashes


def media(root, hashes):
    records=read(root/"summary.csv")
    for model in {r["model"] for r in records}:
        table=read(root/(model+".csv"))
        for size in {r["workload"] for r in table}:
            data=[r for r in table if r["workload"]==size]
            assert "".join(r["arm"] for r in data)=="ABBA"
            keys=[k for k in data[0] if k.endswith("_sha256")]
            same_bytes(data,keys)
            assert len(keys)==(5 if model=="video" else 2)
            if model=="video" and hashes:
                assert hashes[size]=={k:data[0][k] for k in keys}
            if model=="image":
                samples=read(root/"image_times.csv")
                for r in data:
                    times=[s for s in samples if s["tag"]==r["tag"]]
                    count = 8 if size=="1024x1024" else 4
                    assert len(times)==1+int(r["warm_count"])==1+count
                    assert [int(x["iteration"]) for x in times]==list(range(1,count+2))
                    check(r["first_ms"],times[0]["e2e_ms"])
                    check(r["load_plus_first_s"],float(r["load_s"])+float(r["first_ms"])/1000)
                    for k in ("e2e_ms","encode_ms","dit_ms","step_ms","vae_ms"):
                        check(r[k],median(float(t[k]) for t in times[1:]))
            matched = [r for r in records if r["model"]==model and r["size"]==size]
            assert len(matched)=={"video":5,"image":8,"speech":7}[model]
            for s in matched:
                a,b,c,d=[float(row[s["metric"]]) for row in data]
                check(s["control"],(a+d)/2)
                check(s["optimized"],(b+c)/2)
                check(s["pair1"],a/b)
                check(s["pair2"],d/c)
                check(s["ratio"],(a+d)/(b+c))
                check(s["time_change_pct"],100*((b+c)/(a+d)-1))
            print(model,size,len(matched),"metrics checked")
    return records


if __name__=="__main__":
    base=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent
    h=audio(base/"audio"/"chosen")
    media(base/"media330",h)
