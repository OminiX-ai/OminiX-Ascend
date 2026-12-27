#!/usr/bin/env python3
"""Paired H3 video attention tests. Byte-compare outputs, padding and prefixes."""
import argparse
from pathlib import Path

import numpy as np

from compare_model_aiv import Buffers, Device, bits, measure


def merge(dev, libs, args):
    symbol = 'h3_sol_merge_two_lse_f16'
    funcs = [dev.function(lib, symbol) for lib in libs]
    # Include the 640x384, 768x448 and 1344x768 H3 clip layouts.
    shapes = [(1, 1, 8, 0, 0), (1, 1, 16, 3, 15), (2, 7, 72, 4, 24),
              (3, 7, 31, 17, 5), (7, 2, 64, 0, 0), (7, 7, 128, 64, 0),
              (7, 22, 240, 298, 0), (7, 17, 336, 240, 0), (7, 37, 1008, 468, 0)]
    for heads, chunks, bq, prefix, trim in shapes:
        total = heads * chunks * bq
        length = chunks * bq - trim + prefix
        nk = (length + 63) // 64
        n_pad = (nk + 63) & -64
        rng = np.random.default_rng(153 + total)
        for mode in (range(4) if total < 10000 else (3,)):
            has_tail = mode & 1
            has_omit = mode >> 1
            tail = nk-1 if has_tail else -1
            args_host = [heads, chunks, bq, prefix, length, n_pad, tail, has_omit,
                         bits(1.0 / np.sqrt(128)), bits(np.log(length % 64 or 1))]

            def output(read, poison):
                y = read().reshape(heads, length, 256)
                if np.any(y[:, :prefix] != poison):
                    raise AssertionError('prefix changed')
                return y[:, prefix:].flatten()

            with Buffers(dev) as mem:
                def tensor(rows):
                    return mem.input(rng.standard_normal((rows, 128), dtype=np.float32).astype(np.float16))

                def logits(offset):
                    # The original rounds the final DMA count to 8 floats.
                    arr = rng.standard_normal(total + 8, dtype=np.float32)
                    arr *= np.float32(1.3)
                    arr += np.float32(offset)
                    arr[::37] *= np.float32(120)
                    return mem.input(arr)

                t = [tensor(total), tensor(heads * n_pad), tensor(heads * n_pad)] if has_tail else [0]*3
                t += [tensor(total), logits(3.3)]
                t += [tensor(total), logits(-1.5)] if has_omit else [0, 0]
                ops, reads = [], []
                for side, fn in enumerate(funcs):
                    dst, read = mem.output(heads * length * 256, side)
                    ops.append(dev.launch(fn, min(48, heads * chunks * ((bq + 15)//16)),
                                          t + [dst] + args_host))
                    reads.append(lambda r=read, p=0xa5 if side else 0x5a: output(r, p))
                label = f'{symbol},{heads},{chunks},{bq},{prefix},{length},{mode}'
                measure(label, ops, reads, max(2, min(64, 100000 // total)), args.trials)


def route(dev, libs, args):
    symbol = 'h3_sol_route_topk_f16'
    funcs = [dev.function(lib, symbol) for lib in libs]
    for heads, chunks, keys, k in ((1, 1, 1, 1), (1, 7, 11, 9), (7, 8, 63, 9),
                                    (7, 12, 64, 1), (7, 13, 65, 64), (7, 22, 88, 14),
                                    (7, 17, 93, 14), (7, 20, 128, 30), (7, 24, 193, 29),
                                    (2, 7, 191, 8), (7, 12, 256, 32), (2, 36, 513, 65),
                                    (7, 37, 591, 89), (7, 48, 807, 121), (7, 54, 1024, 154),
                                    (1, 7, 1023, 1001)):
        pad = (keys + 63) & -64
        n = heads * chunks
        omitted = keys - k
        ts, os = (k + 7) & -8, max(8, (omitted + 7) & -8)
        rng = np.random.default_rng(18 + keys)
        scale = np.float32(1 / np.sqrt(128))
        for mode in range(3):
            values = rng.standard_normal((heads, chunks, pad), dtype=np.float32).astype(np.float16)
            boost = np.zeros((chunks, pad), dtype=np.float32)
            if mode == 0:
                boost[:, :min(3, k)] = 4e4
                if omitted:
                    boost[:, keys-1] = -1e9
                for j in range(chunks):
                    boost[j, max(3, (j * keys) // chunks):min(keys-1, (j+1)*keys//chunks)] = 3e4
            elif mode == 1:
                values[:] = 0
            else:
                values[:] = np.rint(values)
            boost[:, keys:] = -2e30
            scores = (values.astype(np.float32)*scale + boost).reshape(n, pad)
            ordered = np.argsort(-scores[:, :keys], kind='stable', axis=1)
            best = np.sort(ordered[:, :k], axis=1)
            rest = np.sort(ordered[:, k:], axis=1)

            def validate(data):
                y = data.view(np.int32)
                ti = y[:n*ts].reshape(n, ts)
                np.testing.assert_array_equal(ti[:, :k], best)
                np.testing.assert_array_equal(ti[:, k:], 0)
                if omitted:
                    oi = y[n*ts:].reshape(n, os)
                    np.testing.assert_array_equal(oi[:, :omitted], rest)
                    np.testing.assert_array_equal(oi[:, omitted:], 0)

            with Buffers(dev) as mem:
                x = [mem.input(t) for t in (values, boost)]
                ops, reads = [], []
                for side, fn in enumerate(funcs):
                    top, rt = mem.output(n*ts*4, side)
                    omit, ro = mem.output(n*os*4, side)
                    values_host = x+[top, omit, heads, chunks, keys, pad, k, omitted, bits(scale)]
                    ops.append(dev.launch(fn, min(48, n), values_host))
                    reads.append((lambda a=rt,b=ro: np.concatenate([a(), b()])) if omitted else rt)
                label = f'{symbol},{heads},{chunks},{keys},{k},{omitted},{mode}'
                measure(label, ops, reads, max(2, min(64, 3000 // k)), args.trials, validate)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--trials', type=int, default=11)
    parser.add_argument('--group', choices=['all', 'merge', 'route'], default='all')
    args = parser.parse_args()
    if args.trials < 1:
        parser.error('--trials must be positive')
    print('kernel,heads,chunks,block_or_keys,prefix_or_topk,length_or_omitted,mode,bytes,differences,trials,launches,base_us,new_us,speedup')
    with Device(args.device) as dev:
        bins = [dev.load(p / 'minimax_h3/h3_aiv_kernels_elf.h') for p in (args.baseline, args.candidate)]
        if args.group != 'merge':
            route(dev, bins, args)
        if args.group != 'route':
            merge(dev, bins, args)


if __name__ == '__main__':
    main()
