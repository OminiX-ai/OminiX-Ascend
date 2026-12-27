#!/usr/bin/env python3
"""Check the DeepSeek four-stream residual and Engram kernels on one 910B.

Pass two directories containing the dsv41_aiv_kernels.elf Cargo artifacts.
"""
import argparse
import ctypes as c
from pathlib import Path
import numpy as np

from compare_model_aiv import Buffers, Device, bits, measure
from compare_qli_aiv import bf16


def check_mhc(dev, bins, args):
    symbols = ('dsv41_fused_mhc_collapse', 'dsv41_fused_mhc_collapse_norm',
               'dsv41_fused_mhc_post_collapse_norm')
    funcs = [[dev.function(b, name) for b in bins] for name in symbols]
    d = 5120
    eps = bits(1e-6)
    for rows in (1, 2, 6, 16, 32, 48, 49, 97, 256, 512, 1024):
        rng = np.random.default_rng(773 + rows)
        hidden = bf16(rng.standard_normal((rows, 4, d), dtype=np.float32))
        gamma = bf16(rng.uniform(.3, 1.2, d))
        h_out = bf16(rng.standard_normal((rows, d), dtype=np.float32))
        h_post = rng.uniform(-2, 2, (rows, 4)).astype(np.float32)
        pre_mix = rng.uniform(-1, 1, (rows, 4)).astype(np.float32)
        res = rng.uniform(-.5, 1, (rows, 4, 4)).astype(np.float32)
        if rows > 1:
            # Identity, cancellation and a true zero scale.
            h_post[0] = 0
            res[0] = np.eye(4)
            pre_mix[0] = [1, 0, 0, 0]
            h_post[1] = res[1] = 0
        if rows > 2:
            hidden[2, 1] = hidden[2, 0]
            pre_mix[2] = [1, -1, 0, 0]
        blocks = min(48, rows)
        size = rows * d
        with Buffers(dev) as mem:
            src, hr, hout, hp, pm, g = [mem.input(v) for v in
                                        (hidden, res, h_out, h_post, pre_mix, gamma)]
            for stage, quant in ((0, False), (1, False), (2, False), (2, True)):
                if args.group == 'post' and stage != 2:
                    continue
                if args.group == 'collapse' and stage == 2:
                    continue
                ops, reads = [], []
                for side, fn in enumerate(funcs[stage]):
                    outputs = [mem.output(2 * size, side)]
                    norm = outputs[0][0]
                    if stage == 0:
                        values = [src, pm, norm, rows]
                    elif stage == 1:
                        values = [src, pm, g, norm, rows, eps]
                    else:
                        outputs.insert(0, mem.output(8 * size, side))
                        if quant:
                            outputs += [mem.output(size, side), mem.output(rows * 4, side)]
                        dest = [ptr for ptr, _ in outputs]
                        if not quant:
                            dest.extend([0, 0])
                        values = [src, hr, hout, hp, pm, g] + dest + [rows, int(quant), eps]
                    ops.append(dev.launch(fn, blocks, values))
                    reads.append(lambda outs=outputs: np.concatenate([r() for _, r in outs]))
                measure(f'{symbols[stage]},{rows},{int(quant)}', ops, reads,
                        max(2, min(80, 2048 // rows)), args.trials)
                if stage == 2:
                    # Recompute collapse and normalization from the actual
                    # BF16 hidden output using the unfused reference.
                    y, fetch = mem.output(2 * size, 0)
                    dev.launch(funcs[1][0], blocks, [dest[0], pm, g, y, rows, eps])(1)
                    np.testing.assert_array_equal(outputs[1][1](), fetch())
                    if rows > 1:
                        nxt = outputs[0][1]().view(np.uint16).reshape(rows, 4, d)
                        np.testing.assert_array_equal(nxt[0], hidden[0])
                        if np.any(nxt[1] & 0x7fff):
                            raise AssertionError('expected an all-zero residual')
                        if quant and outputs[3][1]().view(np.float32)[1] != 0:
                            raise AssertionError('expected a zero scale')


def check_engram(dev, bins, args):
    for rotate in (False, True):
        symbol = 'dsv41_fused_engram_gate' + ('_quarot' if rotate else '')
        funcs = [dev.function(b, symbol) for b in bins]
        for rows in (1, 6, 12, 13, 48, 97, 256, 512):
            rng = np.random.default_rng(1124 + rows)
            hidden = bf16(rng.standard_normal((rows, 4, 5120), dtype=np.float32))
            kv = bf16(rng.standard_normal((rows, 5, 5120), dtype=np.float32))
            weights = rng.standard_normal((4, 5120), dtype=np.float32)
            if rotate:
                orig = rng.uniform(-.2, .2, (32, 32)).astype(np.float32)
            else:
                orig = rng.standard_normal((rows, 4, 5120), dtype=np.float32)
            mask = np.ones(rows, np.float32)
            mask[3::7] = 0
            if rows > 4:
                kv[1, :4] = 0
                hidden[2] = 0
                mask[4] = .25

            def validate(data):
                result = data.view(np.uint16).reshape(hidden.shape)
                np.testing.assert_array_equal(result[mask == 0], hidden[mask == 0])

            with Buffers(dev) as mem:
                saved = mem.input(hidden)
                src = [mem.input(v) for v in (orig, kv, weights, mask)]
                ops, reads, reset = [], [], []
                for side, fn in enumerate(funcs):
                    ptr, read = mem.output(hidden.nbytes, side)
                    reset.append(lambda p=ptr: dev.call('aclrtMemcpy', c.c_void_p(p), c.c_size_t(hidden.nbytes),
                                                       c.c_void_p(saved), c.c_size_t(hidden.nbytes), 3))
                    values = [ptr] + src + [rows, bits(1e-6)]
                    ops.append(dev.launch(fn, min(48, rows * 4), values))
                    reads.append(read)
                measure(f'{symbol},{rows},0', ops, reads, max(2, min(50, 1024 // rows)),
                        args.trials, validate, reset)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--trials', type=int, default=11)
    parser.add_argument('--group', choices=['all', 'post', 'collapse', 'engram'], default='all')
    args = parser.parse_args()
    if args.trials < 1:
        parser.error('--trials must be positive')
    print('kernel,rows,quant,bytes,differences,trials,launches,base_us,new_us,speedup')
    with Device(args.device) as dev:
        bins = [dev.load(root / 'dsv41_aiv_kernels.elf') for root in (args.baseline, args.candidate)]
        if args.group in ('all', 'engram'):
            check_engram(dev, bins, args)
        if args.group != 'engram':
            check_mhc(dev, bins, args)


if __name__ == '__main__':
    main()
