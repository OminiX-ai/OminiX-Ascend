"""Reconstruct the 910B2 speech, image, video and Mistral comparisons."""

import csv
from collections import defaultdict
from math import isclose, isfinite
from pathlib import Path
from statistics import median

BASE = Path(__file__).resolve().parent / "910b2"


def data(file, count):
    with (BASE / (file + ".csv")).open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == count and all(None not in r.values() for r in rows)
    return rows


def pair(name, a, b):
    assert isfinite(a) and isfinite(b) and min(a, b) > 0
    print(f"{name}   {a:g} -> {b:g}   {a / b:.4f}x")


def speech():
    rows = data("speech_final", 4)
    assert [r["side"] for r in rows] == ["base", "candidate", "candidate", "base"]
    for key in ("transcripts_sha256", "wavs_sha256"):
        (digest,) = set(r[key] for r in rows)
        assert len(bytes.fromhex(digest)) == 32
    for col in [
        "asr_ready_s",
        "asr_14_s",
        "tts_load_s",
        "batch_8_ms",
        "warm_ttfa_ms",
        "warm_stream_ms",
    ]:
        pair(
            col,
            *(
                median(float(r[col]) for r in rows if r["side"] == side)
                for side in ("base", "candidate")
            ),
        )


def images():
    runs = defaultdict(list)
    for r in data("image_load", 28):
        assert [
            r[k] for k in ("checkpoint", "tp", "sp", "width", "height", "steps")
        ] == ["Turbo", "1", "8", "2048", "2048", "8"]
        runs[int(r["process"])].append(r)
    times = defaultdict(list)
    for i, expected in enumerate(["stock", "optimized", "optimized", "stock"], 1):
        group = runs[i]
        assert {r["variant"] for r in group} == {expected}
        assert [int(r["request"]) for r in group] == list(range(1, 8))
        (load,) = {float(r["load_ms"]) for r in group}
        times[expected, "load_ms"].append(load)
        times[expected, "warm_ms"].append(median(float(r["e2e_ms"]) for r in group[1:]))
    for metric in ("load_ms", "warm_ms"):
        pair(
            "Turbo 2K " + metric,
            *(median(times[side, metric]) for side in ["stock", "optimized"]),
        )
    # The three non-square PNGs changed as expected. Their upstream
    # latents stayed fixed. The tail checks use independent references.
    shapes = defaultdict(dict)
    for r in data("image_model", 104):
        if not r["final_latent_sha256"]:
            continue
        shape = tuple(int(r[name]) for name in ("width", "height"))
        assert r["build"] not in shapes[shape]
        shapes[shape][r["build"]] = tuple(
            bytes.fromhex(r[f"final_{key}_sha256"]) for key in ["latent", "png"]
        )
    assert set(shapes) == {(1024, 1024), (896, 640), (672, 544), (1152, 768)}
    for (width, height), paired in shapes.items():
        before, after = paired["original"], paired["candidate"]
        assert all(len(x) == 32 for x in (*before, *after))
        assert before[0] == after[0]
        assert (before[1] == after[1]) == (width == height)
    checks = data("vae", 45)
    assert all(int(r["differences"]) == 0 for r in checks)
    assert sum(r["reference"] in ("cpu", "padded") for r in checks) == 18
    for r in data("image_layout", 10):
        assert r["fresh_match"] == "1"
        assert all(
            len(bytes.fromhex(r[f + "_sha256"])) == 32 for f in ["latent", "png"]
        )


def h3():
    rows = data("h3_samples", 15)
    assert all(r["matched_files"] == "5" for r in rows)
    groups = set()
    for r in data("h3_timings", 32):
        if r["metric"] != "wall_s":
            continue
        group = r["group"]
        groups.add(group)
        subset = [x for x in rows if x["run"].startswith("h40" + group)]
        assert (
            "".join("A" if x["arm"] == "stock" else "B" for x in subset) == r["order"]
        )
        a, b = [
            median(float(x["wall_s"]) for x in subset if x["arm"] == side)
            for side in ("stock", "candidate")
        ]
        assert isclose(a, float(r["stock"])) and isclose(b, float(r["candidate"]))
        assert isclose(a / b, float(r["ratio"]), abs_tol=1e-6)
        pair("H3 wall_s " + group, a, b)
    assert groups == set("cblf")


def mistral():
    rows = data("mistral_arena", 18)
    for variant, mib in [("separate", 2740.5), ("shared", 1344)]:
        ranks = [r for r in rows if r["tp"] == "8" and r["variant"] == variant]
        assert {int(r["rank"]) for r in ranks} == set(range(8))
        assert all(int(x["scratch_tensor_bytes"]) == mib * (1 << 20) for x in ranks)
    rows = data("mistral_graph", 4)
    assert all(int(x["different_logits"]) == 0 for x in rows)
    for policy in ("0", "8"):
        assert (
            sum(int(x["logit_rows"]) for x in rows if x["gemv_max_m"] == policy) == 546
        )
    for name, n in [("mxfp4", 65), ("gemv", 14), ("cache", 135)]:
        rows = data("mistral_" + name, n)
        assert all(r["differences"] == "0" and int(r["bytes"]) > 0 for r in rows)
        if name == "cache":
            rows = [
                r for r in rows if r["kernel"] == "gather_kv" and r["indexed"] == "1"
            ]
            assert len(rows) == 27
        ratio = median(float(r["speedup"]) for r in rows)
        print(f"Mistral {name}   {len(rows)} cases   {ratio:.4f}x median")


if __name__ == "__main__":
    speech()
    images()
    h3()
    mistral()
