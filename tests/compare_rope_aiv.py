#!/usr/bin/env python3
"""Check rotary embeddings, transposed queries and sparse cache writes.

The two directories each contain the private ELF emitted by Cargo.
Use the same CANN environment as compare_qli_aiv.py.
"""
import argparse
from pathlib import Path

import numpy as np

from compare_model_aiv import Buffers, Device, bits, measure
from compare_qli_aiv import bf16


def trig(rng, rows):
    phase = rng.uniform(-10., 10., (rows, 32)).astype(np.float32)
    phase[0] = 0
    return np.cos(phase), np.sin(phase)


def check_keys(dev, bins, args, qli):
    symbol = 'glm53_fused_qli_k_norm_rope_scatter' if qli else 'glm53_fused_kv_norm_rope_scatter'
    funcs = [dev.function(b, symbol) for b in bins]
    for rows in (1, 4, 32, 48, 49, 128, 257, 1024, 2048):
        rng = np.random.default_rng(719 + rows)
        slots = rng.permutation(rows).astype(np.int32)
        slots[5::11] = -1
        unused = np.ones(rows, bool)
        unused[slots[slots >= 0]] = False
        if qli:
            raw = bf16(rng.standard_normal((rows, 128), dtype=np.float32))
            params = [rng.standard_normal(128, dtype=np.float32) for _ in range(2)]
            sizes = (128, 2)
        else:
            raw = bf16(rng.standard_normal((rows, 576), dtype=np.float32))
            params = [bf16(rng.standard_normal(512, dtype=np.float32))]
            sizes = (1024, 128)
        if rows > 1:
            raw[1].fill(0)

        def read_cache(outs, side):
            # The negative slots must not write. Normalize only these holes
            # after checking their original, side-specific sentinel bytes.
            parts = []
            for _, fetch in outs:
                data = fetch().reshape(rows, -1)
                if np.any(data[unused] != (0xa5 if side else 0x5a)):
                    raise AssertionError('write to an unused cache slot')
                data[unused] = 0
                parts.append(data.ravel())
            if not qli:
                # At phase zero RoPE must turn interleaved pairs into halves.
                value = parts[1].view(np.uint16).reshape(rows, 64)[slots[0]]
                expect = raw[0, 512:].reshape(32, 2).T.ravel()
                np.testing.assert_array_equal(value, expect)
            return np.concatenate(parts)

        with Buffers(dev) as mem:
            inp = [mem.input(v) for v in (raw, *params, *trig(rng, rows), slots)]
            ops, reads = [], []
            for side, fn in enumerate(funcs):
                outs = [mem.output(rows * size, side) for size in sizes]
                values = inp + [p for p, _ in outs] + [rows, bits(1e-6)]
                ops.append(dev.launch(fn, min(48, rows), values))
                reads.append(lambda o=outs, s=side: read_cache(o, s))
            measure(f'{symbol},{rows},1,scatter', ops, reads, min(80, 8192 // rows), args.trials)


def check_queries(dev, bins, args):
    symbol = 'glm53_fused_q_rope_concat'
    funcs = [dev.function(b, symbol) for b in bins]
    for rows, heads in [(1, 1), (1, 8), (1, 16), (4, 16), (6, 8), (11, 4),
                        (48, 8), (49, 17), (193, 32), (512, 8), (1024, 16), (2048, 8), (6145, 2)]:
        rng = np.random.default_rng(384 + heads + rows)
        raw = bf16(rng.standard_normal((rows, heads, 256), dtype=np.float32))
        prefix = bf16(rng.standard_normal((rows, heads, 512), dtype=np.float32))
        count = heads * rows
        for mode in ('concat', 'transpose', 'rope'):
            concat = mode == 'concat'

            def validate(data):
                out = data.view(np.uint16)
                if mode == 'transpose':
                    np.testing.assert_array_equal(out[count*64:].reshape(heads, rows, 192),
                                                  raw[:, :, :192].transpose(1, 0, 2))
                    out = out[:count*64]
                y = out.reshape(rows, heads, -1)
                if concat:
                    np.testing.assert_array_equal(y[:, :, :512], prefix)
                expect = raw[0, :, 192:].reshape(heads, 32, 2).transpose(0, 2, 1)
                np.testing.assert_array_equal(y[0, :, -64:], expect.reshape(heads, 64))

            with Buffers(dev) as mem:
                inp = [mem.input(v) for v in (raw, *trig(rng, rows))]
                pre = mem.input(prefix) if concat else 0
                ops, reads = [], []
                for side, fn in enumerate(funcs):
                    outputs = [mem.output(2 * count * (576 if concat else 64), side)]
                    if mode == 'transpose':
                        outputs.append(mem.output(2 * count * 192, side))
                        pre = outputs[-1][0]
                    values = [pre] + inp + [outputs[0][0], rows, heads, int(concat)]
                    ops.append(dev.launch(fn, min(48, count), values))
                    reads.append(lambda o=outputs: np.concatenate([read() for _, read in o]))
                measure(f'{symbol},{rows},{heads},{mode}', ops, reads,
                        max(2, min(64, 8192 // count)), args.trials, validate)


def check_deepseek(dev, bins, args):
    name = 'dsv41_fused_kv_norm_rope_scatter'
    funcs = [dev.function(lib, name) for lib in bins]
    for rows in (1, 2, 4, 6, 8, 16, 32, 47, 48, 49, 65, 96, 257, 512, 1024, 2048, 8192):
        rng = np.random.default_rng(941 + rows)
        cache_rows = rows + 16
        for layout in (0, 1):
            flat = (np.arange(rows, dtype=np.int32) + 7 if not layout else
                    rng.permutation(cache_rows)[:rows].astype(np.int32))
            if layout and rows > 2:
                flat[1::5] = -1
            unused = np.ones(cache_rows, bool)
            unused[flat[flat >= 0]] = False
            raw = bf16(rng.standard_normal((rows, 512), dtype=np.float32))
            if rows > 2:
                raw[2] = 0
            gamma = bf16(rng.uniform(-2., 2., 512).astype('f'))
            co, si = [np.repeat(v, 2, axis=1) for v in trig(rng, rows)]
            if rows == 1:
                phase = rng.uniform(-3., 3., 32).astype('f')
                co[:] = np.repeat(np.cos(phase), 2)
                si[:] = np.repeat(np.sin(phase), 2)
            with Buffers(dev) as buf:
                inputs = [buf.input(x) for x in (raw, gamma, co, si, flat)]
                ops, reads = [], []
                for side, fn in enumerate(funcs):
                    out, read = buf.output(cache_rows * 1024, side)
                    ops.append(dev.launch(fn, min(rows, 48), inputs + [out, rows, bits(1.e-6)]))

                    def read_cache(fetch=read, mark=0xa5 if side else 0x5a):
                        data = fetch().reshape(cache_rows, 1024)
                        np.testing.assert_array_equal(data[unused], mark)
                        return data[~unused].reshape(-1)

                    reads.append(read_cache)
                label = f'{name},{rows},1,{layout}'
                measure(label, ops, reads, max(3, min(96, 32000 // rows)), args.trials)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--trials', type=int, default=11)
    parser.add_argument('--group', choices=['all', 'keys', 'queries', 'deepseek'], default='all')
    args = parser.parse_args()
    if args.trials < 1:
        parser.error('--trials must be positive')
    print('kernel,rows,heads,mode,bytes,differences,trials,launches,base_us,new_us,speedup')
    with Device(args.device) as dev:
        if args.group in ('all', 'deepseek'):
            bins = [dev.load(root / 'dsv41_aiv_kernels.elf') for root in (args.baseline, args.candidate)]
            check_deepseek(dev, bins, args)
            if args.group == 'deepseek':
                return
        bins = [dev.load(root / 'glm53_aiv_kernels.elf') for root in (args.baseline, args.candidate)]
        if args.group != 'keys':
            check_queries(dev, bins, args)
        if args.group != 'queries':
            check_keys(dev, bins, args, False)
            check_keys(dev, bins, args, True)


if __name__ == '__main__':
    main()
