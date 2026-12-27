#!/usr/bin/env python3
"""Check DeepSeek C2 gated pooling, optional step buffers and carry gathers."""
import argparse
from pathlib import Path

import numpy as np

from compare_model_aiv import Buffers, Device, bits, measure
from compare_qli_aiv import bf16


def check_c2(dev, bins, args):
    symbol = 'dsv41_fused_c2_pool_norm'
    funcs = [dev.function(lib, symbol) for lib in bins]
    for rows in (1, 4, 6, 24, 48, 49, 96, 192, 256, 385, 768, 2048):
        rng = np.random.default_rng(717 + rows)
        kvg = rng.standard_normal((rows, 1024), dtype=np.float32)
        kvg[::9, 512:] *= 256
        carry = [rng.standard_normal((131, 512), dtype=np.float32) for _ in range(2)]
        gamma = bf16(rng.standard_normal(512, dtype=np.float32))
        if rows > 1:
            kvg[1] = 0
            carry[0][0] = 0
        for cat in (0, 1):
            idx = rng.integers(0, 131, size=rows, dtype=np.int32) + cat * rows
            if cat:
                idx[1::2] = np.arange(0, rows - 1, 2, dtype=np.int32)
            if rows > 1:
                idx[1] = cat * rows
            for save in (0, 1):
                eps = 1e-20 if cat else 1e-6

                def validate(data):
                    if save:
                        steps = data[:-1024*rows].view(np.float32).reshape(2, rows, 512)
                        np.testing.assert_array_equal(steps[0], kvg[:, :512])
                        np.testing.assert_array_equal(steps[1], kvg[:, 512:])
                    if rows > 1:
                        np.testing.assert_array_equal(data[-1024*rows:].view(np.uint16)
                                                      .reshape(rows, 512)[1] & 0x7fff, 0)

                with Buffers(dev) as mem:
                    inp = [mem.input(v) for v in (kvg, *carry, idx, gamma)]
                    ops, reads = [], []
                    for side, fn in enumerate(funcs):
                        out = [mem.output(rows * 2048, side) for _ in range(2 * save)]
                        out.append(mem.output(rows * 1024, side))
                        ptrs = ([] if save else [0, 0]) + [p for p, _ in out]
                        values = inp + ptrs + [rows, cat, bits(eps)]
                        ops.append(dev.launch(fn, min(rows, 48), values))
                        reads.append(lambda outputs=out: np.concatenate([read() for _, read in outputs]))
                    measure(f'{symbol},{rows},{cat},{save}', ops, reads,
                            max(3, min(96, 12288 // rows)), args.trials, validate)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--trials', type=int, default=11)
    parser.add_argument('--group', choices=['all', 'c2'], default='all')
    args = parser.parse_args()
    if args.trials < 1:
        parser.error('--trials must be positive')
    print('kernel,rows,cat,save,bytes,differences,trials,launches,base_us,new_us,speedup')
    with Device(args.device) as dev:
        bins = [dev.load(root / 'dsv41_aiv_kernels.elf') for root in (args.baseline, args.candidate)]
        check_c2(dev, bins, args)


if __name__ == '__main__':
    main()
