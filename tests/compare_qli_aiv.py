#!/usr/bin/env python3
"""Compare DeepSeek and GLM lightning indexer preparation on one device.

Pass two directories containing dsv41_aiv_kernels.elf and
glm53_aiv_kernels.elf from the corresponding Cargo build output.
"""
import argparse
from pathlib import Path

import numpy as np

from compare_model_aiv import Buffers, Device, bits, measure


def bf16(x):
    raw = np.ascontiguousarray(x, np.float32).view(np.uint32)
    return ((raw + 0x7fff + ((raw >> 16) & 1)) >> 16).astype(np.uint16)


def check_prep(dev, bins, args, glm):
    symbol = 'glm53_fused_qli_q_prep' if glm else 'dsv41_fused_qli_prep'
    funcs = [dev.function(b, symbol) for b in bins]
    for rows, pad in [(1, 0), (1, 1), (6, 0), (16, 1), (32, 0), (48, 1),
                      (49, 0), (192, 1), (512, 0), (820, 0), (1020, 0), (2048, 1)]:
        rng = np.random.default_rng(4200 + rows)
        q = bf16(rng.standard_normal((rows, 32, 128), dtype=np.float32))
        if rows == 49:
            q[0, 0, :] = 0
        q[0, 1, :] = bf16(np.linspace(-1.e-5, 1.e-5, 128))
        q[0, 2, :] = bf16(np.linspace(-1000, 1000, 128))
        iw = bf16(rng.standard_normal((rows, 32), dtype=np.float32))
        phase = rng.uniform(-5., 5., (rows, 32)).astype(np.float32)
        if not glm:
            phase = np.repeat(phase, 2, axis=1)
        if rows == 1020:
            # Every nonnegative finite BF16 magnitude as a head maximum.
            # Include half the maximum to expose 63.5 ties in the quantizer.
            phase.fill(0)
            peaks = np.arange(0x7f80, dtype=np.uint16).reshape(rows, 32)
            q.fill(0)
            q[:, :, 0] = q[:, :, 64] = peaks
            half = (np.maximum(peaks.astype(np.int32) - 128, 0)).astype(np.uint16)
            q[:, :, 1] = q[:, :, 65] = half
            q[:, :, 2] = q[:, :, 66] = half | np.uint16(0x8000)
        heads = 64 if pad else 32
        size = rows * heads

        def validate(raw):
            data = raw[:size*128].reshape(rows, heads, 128)
            scales, weights = raw[size*128:].view(np.float16).reshape(2, rows, heads)
            if any(np.any(a[:, 32:]) for a in (data, scales, weights)):
                raise AssertionError('nonzero padding in query, scale or indexer weight')
            if rows in (49, 1020) and (np.any(data[0, 0]) or scales[0, 0] != 0):
                raise AssertionError('zero-valued query changed')

        with Buffers(dev) as mem:
            inputs = [mem.input(v) for v in (q, np.cos(phase), np.sin(phase), iw)]
            ops, reads = [], []
            for side, fn in enumerate(funcs):
                outs = [mem.output(n * size, side) for n in (128, 2, 2)]
                values = inputs + [p for p, _ in outs] + [rows, pad, bits(0.08838835)]
                ops.append(dev.launch(fn, min(48, rows), values))
                reads.append(lambda outs=outs: np.concatenate([r() for _, r in outs]))
            label = f'{symbol},{rows},{heads}'
            measure(label, ops, reads, max(2, min(64, 2048 // rows)), args.trials, validate)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--trials', type=int, default=11)
    parser.add_argument('--model', choices=['all', 'dsv41', 'glm53'], default='all')
    args = parser.parse_args()
    if args.trials < 1:
        parser.error('--trials must be positive')
    print('kernel,rows,heads,bytes,differences,trials,launches,base_us,new_us,speedup')
    with Device(args.device) as dev:
        for model in ['dsv41', 'glm53']:
            if args.model in ('all', model):
                elf = model + '_aiv_kernels.elf'
                bins = [dev.load(root / elf) for root in (args.baseline, args.candidate)]
                check_prep(dev, bins, args, model == 'glm53')


if __name__ == '__main__':
    main()
