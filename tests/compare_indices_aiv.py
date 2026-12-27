#!/usr/bin/env python3
"""Validate causal sparse index rows against the original and NumPy."""
import argparse
from pathlib import Path

import numpy as np

from compare_model_aiv import Buffers, Device, measure


def check_dense(dev, bins, args):
    symbol = 'glm53_fill_dense_sparse_indices'
    funcs = [dev.function(lib, symbol) for lib in bins]
    for cols in (8, 32, 72, 512, 2048, 4096):
        for rows in (1, 8, 48, 49, 256, 2048):
            rng = np.random.default_rng(31 + rows + cols)
            pos = rng.integers(-2, cols + 5, size=rows, dtype=np.int32)
            cases = [-1, 0, 6, 7, 8, 63, 64, cols-2, cols-1, cols, 1000000]
            if rows > 1:
                pos[:len(cases)] = cases[:rows]
            idx = np.arange(cols, dtype=np.int32)
            expect = np.where(idx <= pos[:, None], idx, np.int32(-1))

            def validate(data):
                np.testing.assert_array_equal(data.view(np.int32).reshape(rows, cols), expect)

            with Buffers(dev) as mem:
                inp = mem.input(pos)
                ops, reads = [], []
                for side, fn in enumerate(funcs):
                    dst, read = mem.output(rows * cols * 4, side)
                    ops.append(dev.launch(fn, min(rows, 48), [inp, dst, rows, cols]))
                    reads.append(read)
                measure(f'{symbol},{rows},{cols},dense', ops, reads,
                        max(2, min(80, 262144 // (rows * cols))), args.trials, validate)


def check_tails(dev, lib, args):
    # The original only supports widths aligned to eight. Validate short
    # rows and INT32_MAX directly against NumPy without timing them.
    symbol = 'glm53_fill_dense_sparse_indices'
    fn = dev.function(lib, symbol)
    for cols in (1, 7, 9, 129, 2047, 4095):
        rows = 253
        pos = np.resize(np.array([-1, 0, 6, 7, 8, 63, cols-2, cols-1, 2**31-1], np.int32), rows)
        idx = np.arange(cols, dtype=np.int32)
        expect = np.where(idx <= pos[:, None], idx, np.int32(-1))
        with Buffers(dev) as mem:
            dst, read = mem.output(expect.nbytes + 32, 1)
            op = dev.launch(fn, min(rows, 48), [mem.input(pos), dst, rows, cols])
            op(3)
            data = read()
            np.testing.assert_array_equal(data[-32:], 0xa5)
            np.testing.assert_array_equal(data[:-32].view(np.int32).reshape(rows, cols), expect)
            print(f'{symbol},{rows},{cols},numpy,{expect.nbytes},0,0,3,,,')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--trials', type=int, default=11)
    parser.add_argument('--group', choices=['all', 'dense'], default='all')
    args = parser.parse_args()
    if args.trials < 1:
        parser.error('--trials must be positive')
    print('kernel,rows,columns,mode,bytes,differences,trials,launches,base_us,new_us,speedup')
    with Device(args.device) as dev:
        bins = [dev.load(root / 'glm53_aiv_kernels.elf') for root in (args.baseline, args.candidate)]
        check_dense(dev, bins, args)
        check_tails(dev, bins[1], args)


if __name__ == '__main__':
    main()
