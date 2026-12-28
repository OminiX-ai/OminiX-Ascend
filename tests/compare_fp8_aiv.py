#!/usr/bin/env python3
"""Verify in-place FP8 -> W8A8 loading and the blocked INT8 transpose on one NPU."""

import argparse
import ctypes as c
from pathlib import Path
from statistics import median
import time
import sys
import numpy as np
from compare_model_aiv import Device, Buffers


def make_inputs(n, k, g, row0, pattern):
    rng = np.random.default_rng(1221 + n + k + row0 + pattern)
    table = np.arange(256, dtype=np.int32)
    u = table & 127
    lut = np.where(u < 8, u / 512.0, (1 + (u % 8) / 8.0) * 2.0 ** (u // 8 - 7))
    lut[u == 127] = 0
    lut = np.where(table & 128, -lut, lut).astype("<f4")
    count = (n + row0 + g - 1) // g
    pitch = (k // g + 7) // 8 * 8
    scales = np.zeros((count, pitch), dtype="<f4")
    if g == 32:
        scales[:, : k // g] = np.exp2(
            rng.integers(-18, 10, (count, k // g)).astype("f")
        )
    else:
        scales[:, : k // g] = np.exp2(rng.uniform(-18, 10, (count, k // g))).astype("f")
    raw = rng.integers(0, 256, size=(n, k), dtype="B")
    if pattern == 1:
        # Every representable E4M3 code and exact half-way products in both signs.
        raw[:] = (np.arange(n * k).reshape(n, k) % 256).astype("B")
        scales.fill(1.0)
        raw[0] = 0
        raw[1, ::2] = 128
        raw[1, 1::2] = 255
        for i in range(4, n):
            val = 1 + (i % 125)
            raw[i, ::4] = val
            raw[i, 1::4] = val + 128
            raw[i, 2::4] = max(val - 8, 0)
            raw[i, 3::4] = 128 + max(val - 8, 0)
    if pattern == 2:
        scales.fill(0.0)
        raw.fill(127)
    if pattern == 3:
        raw[:] = rng.choice(
            np.array([8, 3, 6, 7, 128, 136, 131, 134, 135], dtype="B"), raw.shape
        )
        scales.fill(1.0)
    if pattern == 4:
        scales[:, :] = np.float32(7.2375e-4)
        raw[::2, :] = 0
        raw[::2, 0] = 1
        raw[1::2, 1] = 254
    if pattern == 5:
        # Large and small positive FP32 scales, plus exact zeros.
        scales[:, :] = rng.choice(
            np.array([0.0, 1.0e-25, 1.0e25, 1.0e-6, 1.0], dtype="<f4"), scales.shape
        )
    return lut, scales, raw


def reference(raw, lut, scales, g, row0):
    n, k = raw.shape
    q = np.empty((n, k), "i1")
    scale = np.empty(n, "<f4")
    for pos in range(0, n, 128):
        lo = raw[pos : pos + 128]
        m = len(lo)
        coeff = scales[(np.arange(m) + pos + row0) // g, : k // g]
        x = (lut[lo].reshape(m, -1, g) * coeff[:, :, None]).reshape(m, k)
        high = np.abs(x).max(axis=1)
        scale[pos : pos + m] = high / np.float32(127)
        inv = np.divide(np.float32(127), high, where=high > 0, out=np.zeros_like(high))
        z = x * inv[:, None]
        a = abs(z)
        whole = np.floor(a)
        nearest = np.copysign(whole + (a - whole >= 0.5), z)
        q[pos : pos + m] = np.clip(nearest, -127, 127).astype("i1")
    return q, scale, q.reshape(-1, 32, k).transpose(0, 2, 1).copy()


def run(d, ops, n, k, g, first, pattern, trials):
    lut, coef, raw = make_inputs(n, k, g, first, pattern)
    ref = reference(raw, lut, coef, g, first)
    with Buffers(d) as b:
        x, read_x = b.output(n * k, 0)
        s, read_s = b.output(4 * n, 1)
        y, read_y = b.output(n * k, 1)
        quant = d.launch(
            ops[0], 48, [x, b.input(coef), b.input(lut), s, n, k, g, first]
        )
        pack = d.launch(ops[1], 48, [x, y, n, k])

        def reset():
            d.call(
                "aclrtMemcpy",
                c.c_void_p(x),
                c.c_size_t(n * k),
                c.c_void_p(raw.ctypes.data),
                c.c_size_t(n * k),
                1,
            )

        reset()
        quant(1)
        pack(1)

        def verify():
            results = []
            for name, read, expected in zip(
                ("q", "s", "nz"), (read_x, read_s, read_y), ref
            ):
                a = read().view(expected.dtype)
                e = expected.ravel()
                z = (
                    np.flatnonzero(a != e)
                    if name != "s"
                    else np.flatnonzero(a.view("u4") != e.view("u4"))
                )
                if len(z):
                    j = z[0]
                    print(
                        name,
                        "first",
                        n,
                        k,
                        g,
                        first,
                        pattern,
                        j,
                        a[j],
                        e[j],
                        file=sys.stderr,
                        flush=True,
                    )
                results.append(len(z))
            return results

        diff = verify()
        times = [[], []]
        for _ in range(trials):
            reset()
            for seq, op in zip(times, (quant, pack)):
                start = time.perf_counter_ns()
                op(1)
                seq.append((time.perf_counter_ns() - start) / 1e3)
        if diff != verify():
            raise AssertionError("different results after repeated calls")
        print(
            g,
            n,
            k,
            first,
            pattern,
            n * (2 * k + 4),
            *diff,
            trials,
            *(round(median(x), 3) for x in times),
            sep=",",
            flush=True,
        )
        return sum(diff)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("elf", type=Path)
    ap.add_argument("--device", type=int, default=7)
    ap.add_argument("--trials", type=int, default=9)
    ap.add_argument("--small", action="store_true")
    a = ap.parse_args()
    if a.trials < 1:
        ap.error("--trials must be positive")
    print(
        "group,rows,cols,first,pattern,bytes,quant_diff,scale_diff,nz_diff,trials,quant_us,nz_us"
    )
    diffs = 0
    with Device(a.device) as d:
        elf = d.load(a.elf)
        ops = [d.function(elf, x) for x in ("fp8_to_i8", "fp8_pack_nz")]
        for g in (32, 128):
            for n, k, first in (
                (32, 128, 0),
                (96, 640, g - 1),
                (544, 256, g // 2),
                (512, 1280, 0),
                (320, 6144, 0),
            ):
                for pat in range(6):
                    diffs += run(d, ops, n, k, g, first, pat, a.trials)
            if not a.small:
                # Exercise every accepted column count, including partial 1024-wide tiles.
                for k in range(128, 6145, 128):
                    diffs += run(
                        d,
                        ops,
                        32 + 32 * (k // 128 % 5),
                        k,
                        g,
                        (k // 128 * 13) % g,
                        0,
                        a.trials,
                    )
                shapes = (
                    [
                        (4096, 1280),
                        (2304, 5120),
                        (5120, 2304),
                        (4096, 1024),
                        (1024, 5120),
                        (5120, 1024),
                    ]
                    if g == 32
                    else [
                        (2048, 6144),
                        (576, 6144),
                        (2048, 2048),
                        (128, 6144),
                        (4096, 2048),
                        (6144, 256),
                        (6144, 4096),
                        (6144, 2048),
                    ]
                )
                for n, k in shapes:
                    diffs += run(d, ops, n, k, g, 0, 0, a.trials)
    if diffs:
        raise AssertionError(str(diffs) + " changed quantities")
