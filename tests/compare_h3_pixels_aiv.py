"""Check FP16 lookup against all code words and measure the decoder byte packing step."""

import argparse
import statistics
import time
from pathlib import Path

import numpy as np
from compare_model_aiv import Buffers, Device
from compare_moe_dispatch_aiv import launch


def check(dev, fn, rows, frames, trials):
    rng = np.random.default_rng(75 + rows)
    plane = frames * 256
    x = rng.integers(0, 65536, size=(rows, 3, plane), dtype="u2")
    if rows * plane >= 65536:
        x[: 65536 // plane, :, :] = np.arange(65536, dtype="u2").reshape(-1, 1, plane)
    lut = rng.integers(0, 256, size=(3, 65536), dtype="u1")
    expected = np.empty_like(x, dtype="u1")
    for ch in range(3):
        expected[:, ch] = lut[ch, x[:, ch] ^ 0x8000]
    with Buffers(dev) as mem:
        src = mem.input(x)
        lookup = mem.input(lut.astype("f2"))
        out, read = mem.output(expected.size, 1)

        def run():
            launch(dev, fn, min(rows, 16) * 3, [src, lookup, out, rows, frames])

        def verify():
            dev.sync()
            got = read().reshape(expected.shape)
            if not np.array_equal(got, expected):
                flat = (got != expected).reshape(-1)
                idx = np.flatnonzero(flat)[:4]
                raise ValueError(
                    (rows, frames, int(flat.sum()), idx, got.flat[idx], expected.flat[idx])
                )

        run()
        verify()
        n = max(4, min(48, 90000000 // expected.size))
        t = []
        for _ in range(trials):
            start = time.perf_counter()
            for __ in range(n):
                run()
            dev.sync()
            t.append((time.perf_counter() - start) * 1e6 / n)
        verify()
        print(f"pixels,{rows},{frames},{expected.size},0,{trials},{n},{statistics.median(t):.3f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("binary", type=Path)
    p.add_argument("--device", type=int, default=1)
    p.add_argument("--trials", type=int, default=9)
    args = p.parse_args()
    print("kernel,rows,frames,bytes,differences,trials,launches,us")
    with Device(args.device) as dev:
        fn = dev.function(dev.load(args.binary), "h3_dwd_pixels")
        for f in (1, 4):
            for r in (1, 13, 16, 17, 63, 127, 256, 509, 1344, 4032, 5040, 15749):
                check(dev, fn, r, f, args.trials)
