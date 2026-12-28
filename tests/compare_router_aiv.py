#!/usr/bin/env python3
"""Paired expert selection, normalization and packed exchange tests."""
import argparse
from pathlib import Path

import numpy as np

from compare_model_aiv import Buffers, Device, bits, measure
from compare_qli_aiv import bf16


def inputs(rows, experts, half, glm, mode):
    rng = np.random.default_rng(1931 + rows + experts)
    x = rng.standard_normal((rows, experts), dtype=np.float32)
    bias = rng.uniform(-0.18, 0.18, size=experts).astype('f')
    if mode == 'ties':
        bias.fill(0)
        x[:] = np.round(x)
        x[0].fill(0)
        x[1::3] = np.where(np.arange(experts) % 7 == 3, 4., -4.)
    if mode == 'extreme':
        x *= np.float32(140.)
        x[0].fill(-110.)
    return ((x.astype(np.float16) if half else x) if glm else bf16(x)), bias


def check_selected(ids, weights, scale, experts):
    if np.any(ids < 0) or np.any(ids >= experts):
        raise AssertionError('expert index outside the table')
    if np.any(np.diff(np.sort(ids, axis=1), axis=1) == 0):
        raise AssertionError('an expert was selected twice')
    if np.any(~np.isfinite(weights)) or np.any(weights < 0):
        raise AssertionError('invalid routing weights')
    # DeepSeek softplus can underflow to zero. GLM includes an epsilon
    # in the normalization. Only compare sums for ordinary inputs.
    if scale is not None:
        np.testing.assert_allclose(weights.sum(axis=1), np.float32(scale), rtol=2e-6)


def standalone(dev, libs, args, glm):
    symbol = 'glm53_fused_router_sigmoid' if glm else 'dsv41_fused_router'
    funcs = [dev.function(b, symbol) for b in libs]
    dims = [(256, 8)] if glm else [(384, 6), (128, 3)]
    tails = [(1, 1), (13, 3), (31, 7), (53, 4), (381, 6), (511, 8)]
    # The original 95c7817e0 truncates some expert counts on input.
    # Direct comparisons require a reference with that DMA issue fixed.
    direct = args.group in ('unaligned', 'widths')
    if args.group == 'widths':
        cases = [(n, min(n, 1 + n % 8)) for n in range(1, 513)]
    elif args.group in ('unaligned', 'tail'):
        cases = tails
    else:
        cases = dims + [(96, 1), (112, 4), (192, 2), (512, 8)] + tails
    for experts, k in cases:
        lengths = (1, 4, 6, 24, 48, 49, 128, 256, 512, 2048) if (experts, k) in dims else (3, 97)
        tail = not direct and (experts, k) in tails
        if args.group == 'widths':
            lengths = (410,)
        elif args.group == 'unaligned':
            lengths = (3, 97, 384, 1536)
        elif tail:
            lengths = (97,)
        for rows in lengths:
            for mode in (('random', 'ties', 'extreme') if rows in (3, 48, 97, 512) else ('random',)):
                for flags in ((0, 1, 2, 3) if glm else (0,)):
                    half = bool(flags & 1)
                    mw_half = bool(flags & 2)
                    mask = glm and (rows % 2 == 0 or half or mw_half)
                    full = not mask or (rows % 3 == 0)
                    first, last = experts//4, experts//2
                    scale = 2.5 if glm else 1.5
                    x, bias = inputs(rows, experts, half, glm, mode)
                    sizes = [rows*k*4] + ([rows*k*4] if full else []) + ([rows*k*2] if mask else [])

                    def validate(data):
                        ids = data[:sizes[0]].view(np.int32).reshape(rows, k)
                        if full:
                            w = data[sizes[0]:2*sizes[0]].view(np.float32).reshape(rows, k)
                            check_selected(ids, w, None if mode == 'extreme' else scale, experts)
                        if mask:
                            mw = data[-sizes[-1]:].view(np.uint16).reshape(rows, k)
                            outside = (ids < first) | (ids >= last)
                            np.testing.assert_array_equal(mw[outside], 0)
                            if full:
                                v = w.astype(np.float16).view(np.uint16) if mw_half else bf16(w)
                                np.testing.assert_array_equal(mw[~outside], v[~outside])

                    with Buffers(dev) as mem:
                        inp = [mem.input(x), mem.input(bias)]
                        # Old row DMA can truncate non-aligned expert counts.
                        # Exclude the padded columns from ranking with their bias.
                        padded = (experts + 15) // 16 * 16
                        if tail:
                            pad = padded - experts
                            ref = [mem.input(np.pad(x, ((0, 0), (0, pad)), 'constant')),
                                   mem.input(np.pad(bias, (0, pad), 'constant', constant_values=-1.e20))]
                        ops, reads = [], []
                        for side, fn in enumerate(funcs):
                            outs = [mem.output(s, side) for s in sizes]
                            ptrs = [outs[0][0], outs[1][0] if full else 0]
                            if glm:
                                ptrs += [outs[-1][0] if mask else 0]
                            use_pad = tail and not side
                            strides = [rows, padded if use_pad else experts, k] + ([first, last] if glm else [])
                            values = (ref if use_pad else inp) + ptrs + strides + [bits(scale) | (flags << 32)]
                            ops.append(dev.launch(fn, min(48, rows), values))
                            reads.append(lambda o=outs: np.concatenate([read() for _, read in o]))
                        label = f'{symbol},{rows},{experts},k{k}-f{flags}-{mode}'
                        if tail:
                            label += '-padded'
                        if direct:
                            label += '-' + args.group
                        launches = 2 if args.group == 'widths' else min(80, 16384 // rows)
                        measure(label, ops, reads, launches, args.trials, validate)


def pack(dev, libs, args, glm):
    specs = [('glm53_fused_router_pack_ep8_bf16', 256, 8, 12288, 12352)] if glm else [
        ('dsv41_fused_router_pack_ep8_i8', 384, 6, 5120, 5184),
        ('dsv41_fused_router_pack_ep8_bf16_384', 384, 6, 10240, 10304),
        ('dsv41_fused_router_pack_ep8_bf16', 128, 3, 10240, 10272)]
    for symbol, experts, k, width, packet in specs:
        funcs = [dev.function(b, symbol) for b in libs]
        i8 = width == 5120
        for rows in (1, 4, 6, 24, 48, 49, 128, 257, 512, 1024, 2048):
            rng = np.random.default_rng(501 + rows)
            raw = rng.integers(0, 256, size=(rows, width), dtype=np.uint8)
            row_sc = rng.uniform(0.01, 0.1, size=rows).astype('f')
            for mode in (('random', 'ties') if rows in (1, 48, 257) else ('random',)):
                for half in ((0, 1) if glm else (0,)):
                    x, bias = inputs(rows, experts, half, glm, mode)
                    scale = 2.5 if glm else 1.5
                    with Buffers(dev) as mem:
                        inp = [mem.input(t) for t in (x, bias, raw)]
                        if i8:
                            inp.append(mem.input(row_sc))
                        ops, reads = [], []
                        for side, fn in enumerate(funcs):
                            dst, read = mem.output(rows * packet, side)
                            values = inp + [dst, rows, bits(scale) | (half << 32)]
                            ops.append(dev.launch(fn, min(48, rows), values))
                            reads.append(read)

                        def validate(data):
                            p = data.reshape(rows, packet)
                            np.testing.assert_array_equal(p[:, :width], raw)
                            if i8:
                                np.testing.assert_array_equal(np.ascontiguousarray(p[:, width:width+4]).view(np.float32)[:, 0], row_sc)
                            meta = np.ascontiguousarray(p[:, width + 4*int(i8):])
                            ids = np.ascontiguousarray(meta[:, :k*4]).view(np.int32)
                            weights = np.ascontiguousarray(meta[:, k*4:2*k*4]).view(np.float32)
                            check_selected(ids, weights, scale, experts)
                            np.testing.assert_array_equal(meta[:, 2*k*4:], 0)

                        label = f'{symbol},{rows},{experts},k{k}-f{half}-{mode}'
                        measure(label, ops, reads, max(2, min(80, 8192 // rows)), args.trials, validate)


def unpack(dev, libs, args, glm):
    specs = [('glm53_fused_unpack_mask_ep8_bf16', 256, 8, 12288, 12352)] if glm else [
        ('dsv41_fused_unpack_mask_i8', 384, 6, 5120, 5184),
        ('dsv41_fused_unpack_mask_bf16_384', 384, 6, 10240, 10304),
        ('dsv41_fused_unpack_mask_bf16', 128, 3, 10240, 10272)]
    for symbol, experts, k, width, packet in specs:
        funcs = [dev.function(b, symbol) for b in libs]
        i8 = width == 5120
        for rows in (1, 4, 8, 32, 48, 49, 96, 128, 257, 384, 385, 512, 768, 1024, 2048, 4097):
            rng = np.random.default_rng(334 + rows)
            raw = rng.integers(0, 256, size=(rows, packet), dtype=np.uint8)
            meta = raw.view(np.int32)[:, width//4:]
            scale = rng.uniform(1e-6, 0.8, size=rows).astype('f')
            if i8:
                meta[:, 0] = scale.view(np.int32)
                meta = meta[:, 1:]
            first = (rows % 8)*(experts//8)
            last = first + experts//8
            ids = rng.integers(-1, experts+1, size=(rows, k), dtype=np.int32)
            ids[0, :3] = (first, last-1, last)
            meta[:, :k] = ids
            w = rng.uniform(0., 2.5, size=(rows, k)).astype('f')
            # Both round-to-even ties and values directly on the mask edge.
            w[0, :2] = (1.00390625, 1.01171875)
            meta[:, k:2*k] = w.view(np.int32)
            w[(ids < first) | (ids >= last)] = 0.
            for half in ((0, 1) if glm else (0,)):
                out = [raw[:, :width]] + ([scale] if i8 else []) + [ids, w.astype('e') if half else bf16(w)]
                expected = np.concatenate([np.ascontiguousarray(v).view(np.uint8).ravel() for v in out])

                def validate(data):
                    np.testing.assert_array_equal(data, expected)

                with Buffers(dev) as mem:
                    ptr = mem.input(raw)
                    ops, reads = [], []
                    for side, fn in enumerate(funcs):
                        outs = [mem.output(v.nbytes, side) for v in out]
                        values = [ptr] + [p for p, _ in outs] + [rows, first | (half << 32), last]
                        ops.append(dev.launch(fn, min(48, rows), values))
                        reads.append(lambda o=outs: np.concatenate([read() for _, read in o]))
                    label = f'{symbol},{rows},{experts},k{k}-f{half}-rank{rows%8}'
                    measure(label, ops, reads, max(2, min(80, 8192 // rows)), args.trials, validate)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--trials', type=int, default=11)
    parser.add_argument('--group', default='all',
                        choices=['all', 'ds', 'glm', 'standalone', 'pack', 'unpack', 'tail',
                                 'unaligned', 'widths'],
                        help='unaligned and widths require a reference with correct input tails, e.g. 401851563')
    args = parser.parse_args()
    if args.trials < 1:
        parser.error('--trials must be positive')
    print('kernel,rows,experts,mode,bytes,differences,trials,launches,base_us,new_us,speedup')
    with Device(args.device) as dev:
        for group, stem in (('ds', 'dsv41'), ('glm', 'glm53')):
            if args.group in ('ds', 'glm') and args.group != group:
                continue
            libs = [dev.load(root / (stem+'_aiv_kernels.elf')) for root in (args.baseline, args.candidate)]
            if args.group not in ('pack', 'unpack'):
                standalone(dev, libs, args, group == 'glm')
            if args.group not in ('standalone', 'unpack', 'tail', 'unaligned', 'widths'):
                pack(dev, libs, args, group == 'glm')
            if args.group not in ('standalone', 'pack', 'tail', 'unaligned', 'widths'):
                unpack(dev, libs, args, group == 'glm')


if __name__ == '__main__':
    main()
