#!/usr/bin/env python3
"""Paired vocabulary reductions and independent BF16 tail/tie checks."""
import argparse
from pathlib import Path
import numpy as np

from compare_model_aiv import Buffers, Device, measure
from compare_qli_aiv import bf16


def f32(raw):
    return (raw.astype(np.uint32) << 16).view(np.float32)


def check(dev, bins, args, markov):
    symbol = 'dsv41_fused_markov_local_argmax' if markov else 'glm53_fused_cast_f32_argmax'
    funcs = [dev.function(b, symbol) for b in bins]
    offset, drafts = (32320, 5) if markov else (0, 1)
    cases = [(1, 32320), (6, 32320), (32, 32320), (49, 32320), (8, 19392),
             (16, 64640), (64, 16384), (32, 12288), (8, 4096), (8, 32)]
    if args.group == 'edges':
        cases = []
    if args.group != 'paired':
        cases += [(5, v) for v in [1, 7, 15, 65, 4095, 4097, 12289, 16383, 16385, 32321, 64641]]
    for rows, width in cases:
        paired = width % 16 == 0
        rng = np.random.default_rng(149 + width + rows)
        step = width % drafts
        raw = bf16(rng.standard_normal((rows, drafts, width), dtype=np.float32))
        bias = bf16(rng.standard_normal((rows, width), dtype=np.float32)) if markov else None
        logits = raw[:, step]
        # Last-column peak and multiple equal maxima across tiles.
        logits[0, -1] = 0x4300
        if rows > 1:
            logits[1, min(2, width-1)] = logits[1, -1] = 0x4300
            if markov:
                bias[1] = 0
        if not paired:
            logits[2] = 0xff80  # the whole row is masked
            logits[3] = 0xff70  # below the previous -1e38 initializer
            logits[4] = 0x3f80
            if markov:
                bias[2:] = 0
        expected = f32(logits)
        if markov:
            expected = f32(bf16(expected + f32(bias)))

        def validate(data):
            vals = data[:rows*4].view(np.float32)
            idx = data[rows*4:rows*8].view(np.int32)
            np.testing.assert_array_equal(vals, np.max(expected, axis=1))
            np.testing.assert_array_equal(idx, np.argmax(expected, axis=1) + offset)
            if not markov:
                np.testing.assert_array_equal(data[rows*8:].view(np.float32).reshape(rows, width), expected)

        with Buffers(dev) as mem:
            src = mem.input(raw)
            if markov:
                b = mem.input(bias)
            ops, reads = [], []
            for side, fn in enumerate(funcs):
                if not paired and not side:
                    continue
                outputs = [mem.output(rows * 4, side) for _ in range(2)]
                val, ix = (ptr for ptr, _ in outputs)
                if markov:
                    params = [src, b, val, ix, rows, width, drafts, step, offset]
                else:
                    outputs.append(mem.output(rows * width * 4, side))
                    params = [src, outputs[2][0], val, ix, rows, width]
                ops.append(dev.launch(fn, min(48, rows), params))
                reads.append(lambda out=outputs: np.concatenate([f() for _, f in out]))
            if paired:
                label = f'{symbol},{rows},{width},paired'
                measure(label, ops, reads, max(4, min(80, 16384000 // (rows*width))),
                        args.trials, validate)
            else:
                for _ in range(2):
                    ops[0](1)
                    data = reads[0]()
                    validate(data)
                print(f'{symbol},{rows},{width},host,{data.size},0,0,0,,,', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--trials', type=int, default=11)
    parser.add_argument('--group', choices=['all', 'paired', 'edges'], default='all')
    args = parser.parse_args()
    if args.trials < 1:
        parser.error('--trials must be positive')
    print('kernel,rows,width,reference,bytes,differences,trials,launches,base_us,new_us,speedup')
    with Device(args.device) as dev:
        for model in ('dsv41', 'glm53'):
            bins = [dev.load(root / (model + '_aiv_kernels.elf')) for root in (args.baseline, args.candidate)]
            check(dev, bins, args, model == 'dsv41')


if __name__ == '__main__':
    main()
