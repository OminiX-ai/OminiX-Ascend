#!/usr/bin/env python3
"""Exercise F8_E4M3 × E8M0 to transposed BF16 with signed zeros and guarded buffers."""

import argparse
from pathlib import Path
from statistics import median
import time

import numpy as np
from compare_model_aiv import Buffers, Device


def make(n, k, group, pattern):
    rng = np.random.default_rng(271228 + n + k + group + pattern)
    p = np.arange(128)
    mag = np.where(p < 8, p / 512.0, (1.0 + p % 8 / 8.0) * 2.0 ** (p // 8 - 7)).astype(
        "<f4"
    )
    mag[-1] = 0.0
    lut = np.concatenate([mag, -mag])
    w = rng.integers(0, 256, size=(n, k), dtype="B")
    s = np.exp2(rng.integers(-28, 10, size=(n // 32, k // 32)).astype("<f4"))
    if pattern == 1:
        w[:] = (np.arange(n * k, dtype="u4") % 256).reshape(n, k)
        s.fill(1.0)
    if pattern == 2:
        w[:] = rng.choice(
            np.array([0, 1, 126, 127, 128, 129, 254, 255], dtype="B"), w.shape
        )
        s[:] = rng.choice(np.array([0.0, 1.0, 2.0**-96, 2.0**96], dtype="<f4"), s.shape)
    # The product of an E4M3 number and a power of two in this range is
    # exactly representable in BF16. Compare bits, including the sign of 0.
    out = np.empty((n, k), dtype="<u2")
    for j in range(0, n, 256):
        a = w[j : j + 256]
        rows = a.shape[0]
        x = (
            lut[a].reshape(rows // 32, 32, k // 32, 32)
            * s[j // 32 : (j + rows) // 32, None, :, None]
        )
        bits = x.reshape(rows, k).view("<u4")
        if np.any(bits & 65535):
            raise AssertionError("non-exact reference")
        out[j : j + rows] = (bits >> 16).astype("<u2")
    exp = out.reshape(-1, group or 16, k).transpose(0, 2, 1).copy()
    return w, s, lut, exp


def check(d, fns, n, k, g, p, trials):
    w, s, lut, expected = make(n, k, g, p)
    with Buffers(d) as b:
        src, scale, ptr = b.input(w), b.input(s), b.input(lut)
        sizes = [z for z in fns if k % z == 0]
        times = {z: [] for z in sizes}
        diffs = {}
        runs = {}
        for z in sizes:
            out, read = b.output(expected.nbytes, int(z == 256))
            op = d.launch(fns[z], 48, [src, scale, ptr, out, n, k, g])
            op(1)
            diff = np.flatnonzero(read().view("<u2") != expected.ravel())
            diffs[z] = len(diff)
            if len(diff):
                j = diff[0]
                print(
                    "difference",
                    n,
                    k,
                    g,
                    p,
                    z,
                    j,
                    hex(read().view("<u2")[j]),
                    hex(expected.ravel()[j]),
                    file=__import__("sys").stderr,
                )
            runs[z] = op, read
        inner = max(1, min(32, 16_777_216 // w.nbytes))
        for i in range(trials):
            for z in sizes if i % 2 == 0 else reversed(sizes):
                start = time.perf_counter_ns()
                runs[z][0](inner)
                times[z].append((time.perf_counter_ns() - start) * 1.0e-3 / inner)
        for z in sizes:
            diffs[z] += np.count_nonzero(runs[z][1]().view("<u2") != expected.ravel())
            print(
                n,
                k,
                g,
                p,
                z,
                expected.nbytes,
                diffs[z],
                trials,
                inner,
                round(median(times[z]), 4),
                sep=",",
                flush=True,
            )
        return sum(diffs.values())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("elf", type=Path)
    p.add_argument("--device", type=int, default=7)
    p.add_argument("--trials", type=int, default=13)
    p.add_argument("--tune", action="store_true")
    a = p.parse_args()
    if a.trials <= 0:
        p.error("trials must be positive")
    print("rows,cols,group_n,pattern,tile,bytes,diff,trials,repeats,us")
    issues = 0
    with Device(a.device) as d:
        elf = d.load(a.elf)
        if a.tune:
            fs = {
                z: d.function(elf, "dsv41_fp8_bf16_" + str(z)) for z in (128, 256, 512)
            }
        else:
            fs = {256: d.function(elf, "dsv41_fp8_bf16")}
        for n, k, g in [
            (32, 256, 0),
            (32, 512, 32),
            (96, 1024, 32),
            (384, 5120, 0),
            (2048, 4096, 1024),
            (512, 5120, 0),
            (1280, 5120, 0),
            (5120, 1024, 0),
            (5120, 2048, 0),
            (4096, 1280, 0),
            (2304, 5120, 0),
            (5120, 2304, 0),
            (8192, 4096, 1024),
            (5120, 15360, 0),
        ]:
            for pat in range(3) if n <= 384 else [0]:
                issues += check(d, fs, n, k, g, pat, a.trials)
    if issues:
        raise AssertionError(str(issues) + " BF16 differences")
