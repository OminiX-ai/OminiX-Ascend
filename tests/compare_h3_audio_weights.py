"""Run a CPU-only comparison over the H3 AudioVAE decoder checkpoint."""

import argparse
from pathlib import Path
import json
import subprocess
import tempfile
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("--trials", type=int, default=7)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--cxx", default="g++")
    a = p.parse_args()
    if not 1 <= a.threads <= 128 or not 1 <= a.trials <= 31:
        p.error("need 1 to 128 threads and 1 to 31 trials")
    with a.weights.open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        assert 0 < size < 64 * 1024 * 1024
        header = json.loads(f.read(size))
    start = 8 + size
    total = a.weights.stat().st_size
    names = sorted(
        k
        for k in header
        if k.startswith(("dec_in_proj.", "decoder.")) and k.endswith(".weight_v")
    )
    assert names
    tasks = []
    for name in names:
        v = header[name]
        g = header[name[:-1] + "g"]
        rows, ci, k = v["shape"]
        assert v["dtype"] == g["dtype"] == "F32" and min(rows, ci, k) > 0
        for t, n in [(g, rows), (v, rows * ci * k)]:
            lo, hi = t["data_offsets"]
            assert 0 <= lo < hi and hi + start <= total and hi - lo == n * 4
        tasks.append(
            f"{name} {rows} {ci * k} {start + v['data_offsets'][0]} {start + g['data_offsets'][0]}\n"
        )
    with tempfile.TemporaryDirectory() as td:
        import os

        env = dict(os.environ, OMP_NUM_THREADS=str(a.threads))
        binary = Path(td) / "compare_audio"
        source = Path(__file__).with_suffix(".cpp")
        subprocess.run(
            [a.cxx, "-std=c++17", "-O3", "-fopenmp", str(source), "-o", str(binary)],
            check=True,
        )
        print(len(tasks), "weights", file=sys.stderr)
        subprocess.run(
            [str(binary), str(a.weights), str(a.trials)],
            env=env,
            input="".join(tasks),
            text=True,
            check=True,
        )


if __name__ == "__main__":
    main()
