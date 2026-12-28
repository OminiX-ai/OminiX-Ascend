#!/usr/bin/env python3
"""Validate the H3 text encoder weight transpose on complete 16-bit code spaces."""

import argparse
import statistics
import time
from pathlib import Path

import numpy as np
from compare_model_aiv import Buffers, Device
from compare_moe_dispatch_aiv import launch


def convert(words, dtype):
    # The host encoder truncates toward zero, flushes subnormals and
    # saturates infinities and NaNs with the original sign.
    if dtype == "BF16":
        f32 = words.astype(np.uint32) << 16
    else:
        with np.errstate(invalid="ignore"):
            f32 = words.view(np.float16).astype(np.float32).view(np.uint32)
    sign = (f32 >> 16) & 0x8000
    e = (f32 >> 23) & 255
    normal = ((e - 112) << 10) | ((f32 >> 13) & 1023)
    out = np.where(e <= 112, 0, np.where(e >= 143, 0x7BFF, normal))
    return (out | sign).astype(np.uint16)


def case(dev, fn, rows, cols, dtype, trials):
    rng = np.random.default_rng(905 + rows + cols)
    x = rng.integers(0, 65536, size=(rows, cols), dtype=np.uint16)
    codes = np.arange(65536, dtype=np.uint16)
    if x.size >= codes.size:
        x.flat[: codes.size] = codes
    if dtype == "raw":
        table = rng.permutation(codes)
    else:
        table = convert(codes, dtype)
    expected = np.ascontiguousarray(table[x].T)
    order = np.arange(4096, dtype=np.uint32).reshape(64, 64).T * 2
    with Buffers(dev) as mem:
        src = mem.input(x)
        lut = mem.input(table[codes ^ 0x8000])
        offsets = mem.input(order)
        dst, read = mem.output(x.nbytes, 1)

        def run():
            launch(dev, fn, min(x.size // 4096, 48), [src, lut, offsets, dst, rows, cols])

        def verify():
            dev.sync()
            got = read().view(np.uint16).reshape(expected.shape)
            np.testing.assert_array_equal(got, expected)

        run()
        verify()
        repeats = max(4, min(64, 120000000 // x.nbytes))
        samples = []
        for _ in range(trials):
            start = time.perf_counter()
            for _ in range(repeats):
                run()
            dev.sync()
            samples.append((time.perf_counter() - start) * 1e6 / repeats)
        verify()
        print(
            f"text_kn,{dtype},{rows},{cols},{x.nbytes},0,{trials},{repeats},{statistics.median(samples):.3f}"
        )


def split(dev, fn, rows, width, ranks, trials):
    rng = np.random.default_rng(1419 + rows + width + ranks)
    x = rng.integers(0, 65536, (rows, ranks, width), dtype=np.uint16)
    expect = x.swapaxes(0, 1)
    with Buffers(dev) as mem:
        src = mem.input(x)
        dst, read = mem.output(x.nbytes, 1)
        run = dev.launch(fn, 48, [src, dst, rows, width, ranks])

        def verify():
            got = read().view(np.uint16).reshape(expect.shape)
            np.testing.assert_array_equal(got, expect)

        run(1)
        verify()
        reps = max(4, min(64, 120000000 // x.nbytes))
        samples = []
        for _ in range(trials):
            start = time.perf_counter()
            run(reps)
            samples.append((time.perf_counter() - start) * 1e6 / reps)
        verify()
        print(
            f"text_split_{ranks},raw,{rows},{width},{x.nbytes},0,{trials},{reps},{statistics.median(samples):.3f}"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("binary", type=Path)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--trials", type=int, default=9)
    args = p.parse_args()
    if args.trials < 1:
        p.error("--trials must be positive")
    print("kernel,dtype,rows,cols,bytes,differences,trials,launches,us")
    with Device(args.device) as dev:
        obj = dev.load(args.binary)
        fn = dev.function(obj, "h3_text_weight_kn")
        for dtype in ("raw", "BF16", "F16"):
            for rows, cols in [
                (64, 64),
                (64, 192),
                (256, 256),
                (64, 3136),
                (3136, 64),
                (1024, 5120),
                (128, 5120),
                (5120, 1024),
                (3200, 5120),
                (5120, 3200),
            ]:
                case(dev, fn, rows, cols, dtype, args.trials)

        fn = dev.function(obj, "h3_text_split_k")
        for rows, width, ranks in [
            (1, 16, 1),
            (3, 128, 8),
            (15, 256, 2),
            (16, 1536, 4),
            (17, 1536, 4),
            (19, 3200, 8),
            (64, 3200, 8),
            (640, 1024, 8),
            (640, 3200, 8),
            (2, 49152, 2),
            (63, 704, 3),
            (97, 384, 16),
            (513, 1024, 8),
        ]:
            split(dev, fn, rows, width, ranks, args.trials)
