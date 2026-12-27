#!/usr/bin/env python3
"""Compare every FP32 (value, tile index) with an independent host scan.

Timings cover the device kernel, while the byte counts compare the two
readout sizes. Use the native benchmark to include transfer and host time.
"""
import argparse
from pathlib import Path
import statistics
import time

import numpy as np

from compare_model_aiv import Buffers, Device


def expected_pairs(x):
    clean = np.where(np.isnan(x), np.float32(-np.inf), x)
    idx = clean.argmax(axis=1)
    values = clean[np.arange(len(x)), idx]
    return np.column_stack([values.view(np.uint32), idx.astype(np.uint32)])


def test(dev, fn, x, label, trials):
    tiles, width = x.shape
    ref = expected_pairs(x)
    with Buffers(dev) as mem:
        ptr = mem.input(x)
        launches = max(2, min(100, 2048 // tiles))
        times = []
        for side in (0, 1):
            out, read = mem.output(tiles * 8, side)
            run = dev.launch(fn, min(48, tiles), [ptr, out, tiles, width])
            run(1)
            np.testing.assert_array_equal(read().view('I').reshape(-1, 2), ref)
            if side == 1 and label != 'edges':
                for _ in range(trials):
                    start = time.perf_counter()
                    run(launches)
                    times.append((time.perf_counter() - start) * 1.e6 / launches)
            else:
                run(5)
            np.testing.assert_array_equal(read().view('I').reshape(-1, 2), ref)
    cost = f'{statistics.median(times):.3f}' if times else ''
    print(f'{label},{tiles},{width},{x.nbytes},{ref.nbytes},0,{len(times)},{cost}', flush=True)


def edges(width):
    x = np.full((24, width), -np.inf, dtype='f')
    x[1].fill(np.nan)
    x[2, -1] = -np.finfo('f').max
    x[3, -1] = np.inf
    x[4, ::2] = np.nan
    x[4, -1] = 10.
    x[5, 17::53] = np.inf
    x[5, 1] = np.nan
    x[6, :2] = [-0., 0.]
    x[7, 1::2] = 0.
    x[7, -2] = -0.
    bits = x.view('I')
    bits[8, 16:20] = [1, 0x80000001, 33, 128]
    bits[9, 16:20] = [0x80000005, 0x80000001, 0x80000002, 0x80000004]
    bits[10, 1:4] = [0x7f800001, 0x7fc00000, 0x7fffffff]
    bits[10, -1] = 0x3f800000
    bits[11, 1:4] = [0x80000001, 0x80000000, 0x80000000]
    x[12].fill(3.25)
    x[13, 63:66] = 1.25
    x[14, 0] = x[14, -1] = -1.
    x[15, 127] = x[15, 128] = 9.
    rng = np.random.default_rng(392 + width)
    bits[16:] = rng.integers(0, 2**32, size=bits[16:].shape, dtype=np.uint32)
    return x


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--trials', type=int, default=11)
    args = parser.parse_args()
    print('case,tiles,width,logit_bytes,pair_bytes,differences,trials,kernel_us')
    with Device(args.device) as dev:
        binary = dev.load(args.candidate / 'mistral5_aiv_kernels.elf')
        fn = dev.function(binary, 'm5_argmax_tiles_f32')
        for width in (512, 1024, 2048, 4096, 8192):
            test(dev, fn, edges(width), 'edges', args.trials)
            for rows, vocab in [(1, 32768), (4, 32768), (6, 32768), (16, 32768),
                                (31, 32768), (128, 32768), (1, 262144), (4, 65536)]:
                x = np.random.default_rng(184 + rows).standard_normal((rows, vocab), dtype=np.float32)
                x[0, 5] = x[0, -1] = 53.
                test(dev, fn, x.reshape(-1, width), f'{rows}x{vocab}', args.trials)


if __name__ == '__main__':
    main()
