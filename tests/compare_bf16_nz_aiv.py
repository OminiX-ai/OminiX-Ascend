#!/usr/bin/env python3
"""Check the bit-preserving BF16 to NZ transpose against NumPy on Ascend."""

import argparse
from pathlib import Path
from statistics import median
import time
import numpy as np

from compare_model_aiv import Buffers, Device


def check(dev, fn, rows, cols, trials):
    # Span all 65,536 bit patterns, including both signs of zero and NaNs.
    source = np.arange(rows * cols, dtype="<u2").reshape(rows, cols)
    rng = np.random.default_rng(rows * 7919 + cols)
    rng.shuffle(source.reshape(-1))
    expected = source.reshape(-1, 16, cols).transpose(0, 2, 1).ravel()
    reps = max(1, min(40, 16777216 // source.nbytes))
    with Buffers(dev) as b:
        src = b.input(source)
        for side in range(2):
            dst, read = b.output(source.nbytes, side)
            op = dev.launch(fn, 48, [src, dst, rows, cols])
            op(1)
            np.testing.assert_array_equal(read().view("<u2"), expected)
        times = []
        for _ in range(trials):
            start = time.perf_counter_ns()
            op(reps)
            times.append((time.perf_counter_ns() - start) * 1e-3 / reps)
        np.testing.assert_array_equal(read().view("<u2"), expected)
        print(
            rows,
            cols,
            source.nbytes,
            trials,
            reps,
            round(median(times), 4),
            sep=",",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("elf", type=Path)
    parser.add_argument("--device", type=int, default=7)
    parser.add_argument("--trials", type=int, default=13)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    print("rows,cols,bytes,trials,repeats,us")
    with Device(args.device) as dev:
        fn = dev.function(dev.load(args.elf), "bf16_pack_nz")
        for rows in (16, 48, 256):
            for cols in (
                16,
                32,
                48,
                512,
                1008,
                1024,
                1040,
                1056,
                2032,
                2176,
                16368,
                16384,
            ):
                check(dev, fn, rows, cols, args.trials)
        for cols in (5120, 6144):
            stripe = 16777216 // cols // 16 * 16
            for rows in (
                stripe,
                (129280 // 4 if cols == 5120 else 154880 // 4) % stripe,
                (129280 // 8 if cols == 5120 else 154880 // 8) % stripe,
            ):
                check(dev, fn, rows, cols, args.trials)


if __name__ == "__main__":
    main()
